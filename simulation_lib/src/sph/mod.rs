//! # Core SPH simulation
//!
//! Contains the simulated system, the information of the individual samples
//! and provides the methods for propagating the system in time.
pub mod acceleration;
pub mod boundary_handling;
pub mod fluid;
pub mod integration_schemes;
pub mod kernel;
mod quantities;
pub mod setup;

use std::sync::Arc;

use acceleration::AccelerationScheme;
use bincode::{Decode, Encode};
use dyn_clone::DynClone;
use fluid::*;
use integration_schemes::IntegrationScheme;
use kernel::KernelFn;
use nalgebra::Point3;
use quantities::get_volume;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::measurement::{Measurement, MeasurementParameters};
use crate::neighbor_search::{NeighborList, NeighborSearch};
use crate::render_info::{
    BoundaryCapabilities, BoundaryVisualization, ScalarFluidQuantity, ScalarSensorPlaneQuantity,
};
use crate::sph::acceleration::helpers::gravity::GravityMode;
use crate::sph::boundary_handling::{
    BoundaryCheckpoint, BoundaryFeature, BoundaryHandling, SerBoundaryCheckpoint,
};
use crate::sph::quantities::{
    get_boundary_volume_contribution, get_contact_cell_friction_norm, get_contact_cell_pressure,
    get_density, get_density_error, get_kinetic_energy, get_pressure,
    get_rigid_body_intersection_volume_density, get_signed_distance_gradient_azimuth,
    get_signed_distance_gradient_norm, get_signed_distance_gradient_polar,
    get_signed_distance_to_closest_boundary, get_speed,
};
use crate::utilities::triangle_mesh::RenderMesh;
use crate::utilities::vector;

pub trait SPHSystem: DynClone + Send {
    fn time(&self) -> f64;
    fn time_steps_propagated(&self) -> u64;

    /// Step forward in time one time increment.
    ///
    /// This includes calculating all parameters of the system at the next point in time.
    fn step_forward_in_time(&mut self);

    /// Measure (physical) quantities at current time step
    fn take_measurement(&self) -> Measurement;

    fn get_fluid_ids(&self) -> Vec<u32>;
    fn get_fluid_pos(&self) -> Vec<[f32; 3]>;
    fn get_fluid_checkpoint(&self) -> FluidCheckpoint;
    fn get_quantity_of_fluid_samples(&self, quantity: &ScalarFluidQuantity) -> Vec<f32>;
    fn get_quantity_at_positions(
        &mut self,
        quantity: &ScalarSensorPlaneQuantity,
        positions: &[[f32; 3]],
    ) -> Vec<f32>;

    fn get_fluid_surface(&self) -> Vec<(u32, RenderMesh)>;

    fn get_boundary_visualization(&self, selector: &BoundaryVisualization)
    -> BoundaryVisualization;
    fn get_boundary_checkpoint(&self) -> BoundaryCheckpoint;

    /// Capability report of the boundary handling this system runs with.
    fn boundary_capabilities(&self) -> BoundaryCapabilities;

    fn continue_from_checkpoint(&mut self, checkpoint: Arc<SystemCheckpoint>);
}

dyn_clone::clone_trait_object!(SPHSystem);

///  3D implementation of a physical system to be simulated
#[derive(Debug, Clone)]
pub struct System<
    K: KernelFn,
    I: IntegrationScheme,
    A: AccelerationScheme,
    N: NeighborSearch,
    B: BoundaryHandling,
> {
    /// Time step number
    time_steps_propagated: u64,
    /// Properties of the system
    parameters: SystemParameters,
    properties: CurrentSystemProperties,
    /// Static parameter echo from the parameter file, threaded into every
    /// [`Measurement`] row as run provenance.
    measurement_parameters: MeasurementParameters,
    /// Collection of all fluid samples
    fluid: Fluid,
    /// Collection of all boundary (not moving) samples
    boundary: B,
    _kernel_fn: std::marker::PhantomData<K>,
    integrator: I,
    acceleration_scheme: A,
    neighbor_search: N,
}

impl<
    K: KernelFn + Clone + 'static,
    I: IntegrationScheme + Clone + 'static,
    A: AccelerationScheme + Clone + 'static,
    N: NeighborSearch + Clone + 'static,
    B: BoundaryHandling + Clone + 'static,
> SPHSystem for System<K, I, A, N, B>
{
    fn time(&self) -> f64 {
        #[cfg(not(feature = "cfl_time_step"))]
        {
            let steps_since_offset = self.time_steps_propagated - self.parameters.time_offset_steps;
            return self.parameters.time_offset
                + (steps_since_offset as f64) * self.parameters.time_increment;
        }
        #[cfg(feature = "cfl_time_step")]
        return self.parameters.current_time;
    }

    fn time_steps_propagated(&self) -> u64 {
        self.time_steps_propagated
    }

    /// Step forward in time one time increment.
    ///
    /// This includes calculating all parameters of the system at the next point in time.
    fn step_forward_in_time(&mut self) {
        // measure wall clock time for time step
        let start = std::time::Instant::now();

        self.integrator
            .integrate(&mut self.fluid, self.parameters.time_increment);
        if let Some(motion) = self.boundary.rigid_body_motion() {
            motion.step_forward_in_time(self.parameters.time_increment);
        }

        self.time_steps_propagated += 1;
        // Advance elapsed physical time by the step just taken.
        #[cfg(feature = "cfl_time_step")]
        {
            self.parameters.current_time += self.parameters.time_increment;
        }
        // Update
        self.update();
        // measure wall clock time for time step
        self.properties.time_step_wall_clock_time = start.elapsed().as_secs_f64();
    }

    /// Measure (physical) quantities at current time step
    fn take_measurement(&self) -> Measurement {
        // if cfg!(feature = "logging") {
        //     tracing::debug!(
        //         "{}, {}",
        //         self.properties.average_density, self.properties.rest_density
        //     );
        //     let max_speed = self.calc_max_speed();
        //     let cfl_coeff = max_speed * self.properties.time_increment
        //         / self.properties.rest_density_grid_spacing;
        //     tracing::debug!(
        //         "time: {}, cfl coefficient: {}, max speed: {}",
        //         self.time(),
        //         cfl_coeff,
        //         max_speed
        //     );
        // }

        let solver_info = self.acceleration_scheme.measurement_info();
        // Static provenance: the parameter file echo, constant over the run.
        let mp = &self.measurement_parameters;

        Measurement {
            // ── physical quantities (per time step) ──
            time: self.time(),
            number_of_fluid_particles: self.fluid.len() as u32,
            fluid_density: self.properties.average_density,
            fluid_density_error: self.calc_average_mass_density_error(),
            fluid_volume_error: self.calc_average_volume_error(),
            fluid_kinetic_energy: self.calc_average_kinetic_energy(),
            fluid_depth: self.properties.fluid_depth,
            // ── solver diagnostics (last step) ──
            fluid_predicted_volume_error: solver_info.fluid_predicted_volume_error,
            contact_volume_error: solver_info.contact_volume_error,
            contact_friction_error: solver_info.contact_friction_error,
            total_solver_iterations: solver_info.total_solver_iterations,
            fluid_solver_iterations: solver_info.fluid_solver_iterations,
            rigid_body_contact_solver_iterations: solver_info
                .rigid_body_contact_solver_iterations,
            time_step_wall_clock_time: self.properties.time_step_wall_clock_time,
            // ── static configuration echo ──
            stiffness: mp.stiffness,
            relaxation_factor: mp.relaxation_factor,
            boundary_friction_coefficient: mp.boundary_friction_coefficient,
            target_fluid_volume_error: mp.target_fluid_volume_error,
            target_contact_volume_error: mp.target_contact_volume_error,
            target_contact_friction_error: mp.target_contact_friction_error,
            fluid_viscosity: self.parameters.fluid_viscosity,
            boundary_viscosity: self.parameters.boundary_viscosity,
            rest_density_grid_spacing: self.parameters.rest_density_grid_spacing,
            kernel_support_radius: self.parameters.kernel_support_radius,
            cubic_serendipity_cell_size: mp.cubic_serendipity_cell_size,
            gauss_legendre_quadrature_degree: mp.gauss_legendre_quadrature_degree,
            contact_handling_gauss_legendre_quadrature_degree: mp
                .contact_handling_gauss_legendre_quadrature_degree,
            contact_cell_size_factor: mp.contact_cell_size_factor,
            time_increment: self.parameters.time_increment,
            acceleration_scheme: mp.acceleration_scheme.clone(),
            pressure_lcp_solver: mp.pressure_lcp_solver.clone(),
            contact_solver: mp.contact_solver.clone(),
            boundary_handling: mp.boundary_handling.clone(),
            kernel_function: mp.kernel_function.clone(),
            integration_scheme: mp.integration_scheme.clone(),
        }
    }

    fn get_fluid_ids(&self) -> Vec<u32> {
        self.fluid.fluid_id.clone()
    }

    fn get_fluid_pos(&self) -> Vec<[f32; 3]> {
        self.fluid
            .position
            .iter()
            .map(|pos| [pos.x as f32, pos.y as f32, pos.z as f32])
            .collect()
    }

    fn get_fluid_checkpoint(&self) -> FluidCheckpoint {
        self.fluid.clone().into()
    }

    fn get_quantity_of_fluid_samples(&self, quantity: &ScalarFluidQuantity) -> Vec<f32> {
        match quantity {
            ScalarFluidQuantity::Speed => self
                .fluid
                .velocity
                .iter()
                .map(|vel| vel.norm() as f32)
                .collect(),
            ScalarFluidQuantity::Volume => {
                self.fluid.volume.iter().map(|vol| *vol as f32).collect()
            }
            ScalarFluidQuantity::Density => self
                .fluid
                .volume
                .iter()
                .zip(&self.fluid.mass)
                .map(|(vol, mass)| (*mass / *vol) as f32)
                .collect(),
            ScalarFluidQuantity::DensityError => self
                .fluid
                .volume
                .iter()
                .zip(&self.fluid.rest_volume)
                .map(|(vol, rest_vol)| {
                    if *vol < *rest_vol {
                        (100. * (*rest_vol / *vol - 1.)) as f32
                    } else {
                        0.
                    }
                })
                .collect(),
            ScalarFluidQuantity::Pressure => {
                self.fluid.pressure.iter().map(|p| *p as f32).collect()
            }
            ScalarFluidQuantity::KineticEnergy => self
                .fluid
                .velocity
                .iter()
                .zip(&self.fluid.mass)
                .map(|(vel, mass)| (0.5 * *mass * vel.norm_squared()) as f32)
                .collect(),
        }
    }

    fn get_quantity_at_positions(
        &mut self,
        quantity: &ScalarSensorPlaneQuantity,
        positions: &[[f32; 3]],
    ) -> Vec<f32> {
        let mut neighbor_list = NeighborList::new(positions.len());
        let positions: &Vec<Point3<f64>> = &positions
            .iter()
            .map(|pos| Point3::new(pos[0] as f64, pos[1] as f64, pos[2] as f64))
            .collect();
        self.neighbor_search.rebuild_neighbor_list(
            self.parameters.kernel_support_radius,
            positions,
            &self.fluid.position,
            &mut neighbor_list,
        );
        self.boundary.rebuild_neighbor_list::<K>(
            &mut self.neighbor_search,
            self.parameters.kernel_support_radius,
            positions,
            self.parameters.kernel_support_radius,
        );
        let mut q = vec![0.; positions.len()];
        match quantity {
            ScalarSensorPlaneQuantity::Speed => {
                get_speed::<K>(
                    &mut q,
                    positions,
                    &neighbor_list,
                    &self.fluid.position,
                    &self.fluid.velocity,
                    &self.fluid.volume,
                    &self.boundary,
                    &self.parameters,
                );
                q.iter().map(|speed| *speed as f32).collect()
            }
            ScalarSensorPlaneQuantity::Volume => {
                get_volume::<K>(
                    &mut q,
                    positions,
                    &neighbor_list,
                    &self.fluid.position,
                    &self.fluid.rest_volume,
                    &self.boundary,
                    &self.parameters,
                );
                q.iter().map(|vol| *vol as f32).collect()
            }
            ScalarSensorPlaneQuantity::Density => {
                get_density::<K>(
                    &mut q,
                    positions,
                    &neighbor_list,
                    &self.fluid.position,
                    &self.fluid.mass,
                    // &self.boundary,
                    &self.parameters,
                );
                q.iter().map(|speed| *speed as f32).collect()
            }
            ScalarSensorPlaneQuantity::DensityError => {
                get_density_error::<K>(
                    &mut q,
                    positions,
                    &neighbor_list,
                    &self.fluid.position,
                    &self.fluid.mass,
                    &self.fluid.rest_volume,
                    &self.parameters,
                );
                q.iter().map(|speed| *speed as f32).collect()
            }
            ScalarSensorPlaneQuantity::Pressure => {
                get_pressure::<K>(
                    &mut q,
                    positions,
                    &neighbor_list,
                    &self.fluid.position,
                    &self.fluid.volume,
                    &self.fluid.pressure,
                    // &self.boundary,
                    &self.parameters,
                );
                q.iter().map(|speed| *speed as f32).collect()
            }
            ScalarSensorPlaneQuantity::KineticEnergy => {
                get_kinetic_energy::<K>(
                    &mut q,
                    positions,
                    &neighbor_list,
                    &self.fluid.position,
                    &self.fluid.velocity,
                    &self.fluid.volume,
                    &self.fluid.mass,
                    // &self.boundary,
                    &self.parameters,
                );
                q.iter().map(|speed| *speed as f32).collect()
            }
            ScalarSensorPlaneQuantity::SignedDistanceToClosestBoundary => {
                get_signed_distance_to_closest_boundary(&mut q, positions, &self.boundary);
                q.iter().map(|speed| *speed as f32).collect()
            }
            ScalarSensorPlaneQuantity::SignedDistanceGradientNorm => {
                get_signed_distance_gradient_norm(&mut q, positions, &self.boundary);
                q.iter().map(|speed| *speed as f32).collect()
            }
            ScalarSensorPlaneQuantity::SignedDistanceGradientPolar => {
                get_signed_distance_gradient_polar(&mut q, positions, &self.boundary);
                q.iter().map(|angle| *angle as f32).collect()
            }
            ScalarSensorPlaneQuantity::SignedDistanceGradientAzimuth => {
                get_signed_distance_gradient_azimuth(&mut q, positions, &self.boundary);
                q.iter().map(|angle| *angle as f32).collect()
            }
            ScalarSensorPlaneQuantity::BoundaryVolumeContribution => {
                get_boundary_volume_contribution::<K>(
                    &mut q,
                    positions,
                    &self.fluid.rest_volume,
                    &self.boundary,
                    &self.parameters,
                );
                q.iter().map(|speed| *speed as f32).collect()
            }
            ScalarSensorPlaneQuantity::RigidBodyIntersectionVolumeDensity => {
                get_rigid_body_intersection_volume_density(&mut q, positions, &self.boundary);
                q.iter().map(|speed| *speed as f32).collect()
            }
            ScalarSensorPlaneQuantity::ContactCellPressure => {
                get_contact_cell_pressure(&mut q, positions, &self.boundary);
                q.iter().map(|speed| *speed as f32).collect()
            }
            ScalarSensorPlaneQuantity::ContactCellFrictionNorm => {
                get_contact_cell_friction_norm(&mut q, positions, &self.boundary);
                q.iter().map(|speed| *speed as f32).collect()
            }
        }
    }

    fn get_fluid_surface(&self) -> Vec<(u32, RenderMesh)> {
        // TODO: support inhomogeneous rest volumes
        self.fluid.reconstruct_surfaces(
            self.parameters.rest_density_grid_spacing,
            self.fluid.rest_volume[0],
            self.parameters.kernel_support_radius,
        )
    }

    fn get_boundary_visualization(
        &self,
        selector: &BoundaryVisualization,
    ) -> BoundaryVisualization {
        self.boundary.get_visualization(selector)
    }

    fn get_boundary_checkpoint(&self) -> BoundaryCheckpoint {
        // Read through the `&self` twin probe: a handling without moving
        // bodies has no dynamic state to checkpoint.
        self.boundary
            .rigid_body_motion_ref()
            .map(|motion| motion.get_checkpoint())
            .unwrap_or_default()
    }

    fn boundary_capabilities(&self) -> BoundaryCapabilities {
        // The three capability flags come from the composite's probes; the
        // SDF flag is derived from the per-object `sdf_query()` probes —
        // the same source the sensor helpers consume — so an empty
        // handling reports no SDF.
        BoundaryCapabilities {
            boundary_handling: B::NAME.to_string(),
            rigid_body_motion: self.boundary.supports(BoundaryFeature::RigidBodyMotion),
            rigid_contact: self.boundary.supports(BoundaryFeature::RigidContact),
            contact_diagnostics: self.boundary.supports(BoundaryFeature::ContactDiagnostics),
            signed_distance_query: self.boundary.iter().any(|b| b.sdf_query().is_some()),
        }
    }

    fn continue_from_checkpoint(&mut self, checkpoint: Arc<SystemCheckpoint>) {
        self.time_steps_propagated = checkpoint.get_time_steps_propagated();
        #[cfg(feature = "cfl_time_step")]
        {
            self.parameters.current_time = checkpoint.get_current_time();
        }
        self.fluid = checkpoint.get_fluid().clone().into();
        self.fluid.resize_slots(
            I::POSITION_SLOTS,
            I::VELOCITY_SLOTS,
            A::position_slots(),
            A::velocity_slots(),
            A::acceleration_slots(),
        );
        let boundary_state = checkpoint.get_boundary();
        match self.boundary.rigid_body_motion() {
            Some(motion) => motion.restore_from_checkpoint(boundary_state),
            None => {
                // A handling without moving bodies has no dynamic state to
                // restore. Skipping silently is correct for an empty
                // checkpoint; a checkpoint that *does* carry dynamic state
                // indicates a scene/setup change and is warned about
                // rather than silently dropped.
                let has_dynamic_state = !boundary_state.dynamic_states.iter().all(Option::is_none);
                if has_dynamic_state {
                    #[cfg(feature = "logging")]
                    tracing::warn!(
                        "Boundary checkpoint with dynamic boundary state ignored: \
                         the boundary handling has no moving-body capability."
                    );
                }
            }
        }
        self.update();
    }
}

impl<
    K: KernelFn + Clone + 'static,
    I: IntegrationScheme + Clone + 'static,
    A: AccelerationScheme + Clone + 'static,
    N: NeighborSearch + Clone + 'static,
    B: BoundaryHandling + Clone + 'static,
> System<K, I, A, N, B>
{
    pub fn new_boxed(constructor: setup::SystemConstructor<K, I, A, N, B>) -> Box<dyn SPHSystem> {
        let mut system = Self {
            fluid: constructor.fluid,
            boundary: constructor.boundary,
            time_steps_propagated: constructor.initial_time_steps_propagated,
            parameters: constructor.system_parameters,
            properties: CurrentSystemProperties::default(),
            measurement_parameters: constructor.measurement_parameters,
            _kernel_fn: std::marker::PhantomData,
            integrator: constructor.integrator,
            acceleration_scheme: constructor.acceleration_scheme,
            neighbor_search: constructor.neighbor_search,
        };
        system.fluid.resize_slots(
            I::POSITION_SLOTS,
            I::VELOCITY_SLOTS,
            A::position_slots(),
            A::velocity_slots(),
            A::acceleration_slots(),
        );
        #[cfg(feature = "cfl_time_step")]
        {
            system.parameters.current_time = constructor.initial_current_time;
        }
        #[cfg(not(feature = "cfl_time_step"))]
        {
            system.parameters.time_offset = constructor.initial_current_time;
            system.parameters.time_offset_steps = constructor.initial_time_steps_propagated;
        }
        // Update uniform grid
        system.update();
        Box::new(system) as Box<dyn SPHSystem>
    }

    /// Calculate 2-norm of maximum velocity of any particle
    fn calc_max_speed(&self) -> f64 {
        #[cfg(not(feature = "parallel"))]
        {
            self.fluid
                .velocity
                .iter()
                .map(|vel| vel.norm())
                .fold(0.0_f64, f64::max)
        }
        #[cfg(feature = "parallel")]
        {
            self.fluid
                .velocity
                .par_iter()
                .map(|vel| vel.norm())
                .reduce(|| 0.0_f64, f64::max)
        }
    }

    /// Calculate average mass density for all fluid particles
    fn calc_average_mass_density(&self) -> f64 {
        #[cfg(not(feature = "parallel"))]
        let (total_mass_density, count) = {
            self.fluid
                .volume
                .iter()
                .zip(&self.fluid.mass)
                .zip(&self.fluid.rest_volume)
                .map(|((volume, mass), rest_vol)| {
                    if *volume < *rest_vol {
                        mass / volume
                    } else {
                        mass / rest_vol
                    }
                })
                .fold((0.0_f64, 0_u64), |(sum, cnt), d| (sum + d, cnt + 1))
        };
        #[cfg(feature = "parallel")]
        let (total_mass_density, count) = self
            .fluid
            .volume
            .par_iter()
            .zip(&self.fluid.mass)
            .zip(&self.fluid.rest_volume)
            .map(|((volume, mass), rest_vol)| {
                if *volume < *rest_vol {
                    mass / volume
                } else {
                    mass / rest_vol
                }
            })
            .fold(
                || (0.0_f64, 0_u64),
                |(sum, cnt), mass_density| (sum + mass_density, cnt + 1),
            )
            .reduce(
                || (0.0, 0),
                |(sum_a, cnt_a), (sum_b, cnt_b)| (sum_a + sum_b, cnt_a + cnt_b),
            );
        if count > 0 {
            total_mass_density / count as f64
        } else {
            0.0
        }
    }

    /// Calculate average mass density error over all fluid particles
    fn calc_average_mass_density_error(&self) -> f64 {
        #[cfg(not(feature = "parallel"))]
        let (total_mass_density_error, count) = {
            self.fluid
                .volume
                .iter()
                .zip(&self.fluid.rest_volume)
                .map(|(volume, rest_vol)| {
                    if *volume < *rest_vol {
                        rest_vol / volume
                    } else {
                        1.
                    }
                })
                .fold((0.0_f64, 0_u64), |(sum, cnt), d| (sum + d, cnt + 1))
        };
        #[cfg(feature = "parallel")]
        let (total_mass_density_error, count) = self
            .fluid
            .volume
            .par_iter()
            .zip(&self.fluid.rest_volume)
            .map(|(volume, rest_vol)| {
                if *volume < *rest_vol {
                    rest_vol / volume
                } else {
                    1.
                }
            })
            .fold(
                || (0.0_f64, 0_u64),
                |(sum, cnt), mass_density_error| (sum + mass_density_error, cnt + 1),
            )
            .reduce(
                || (0.0, 0),
                |(sum_a, cnt_a), (sum_b, cnt_b)| (sum_a + sum_b, cnt_a + cnt_b),
            );
        if count > 0 {
            100. * (total_mass_density_error / count as f64 - 1.)
        } else {
            0.0
        }
    }

    /// Calculate average kinetic energy over all fluid particles
    fn calc_average_kinetic_energy(&self) -> f64 {
        #[cfg(not(feature = "parallel"))]
        let (total_energy, count) = {
            self.fluid
                .velocity
                .iter()
                .zip(self.fluid.mass.iter())
                .map(|(vel, mass)| 0.5 * mass * vel.norm_squared())
                .fold((0.0_f64, 0_u64), |(sum, cnt), energy| {
                    (sum + energy, cnt + 1)
                })
        };
        #[cfg(feature = "parallel")]
        let (total_energy, count) = self
            .fluid
            .velocity
            .par_iter()
            .zip(&self.fluid.mass)
            .map(|(vel, mass)| 0.5 * mass * vel.norm_squared())
            .fold(
                || (0.0_f64, 0_u64),
                |(sum, cnt), energy| (sum + energy, cnt + 1),
            )
            .reduce(
                || (0.0, 0),
                |(sum_a, cnt_a), (sum_b, cnt_b)| (sum_a + sum_b, cnt_a + cnt_b),
            );
        if count > 0 {
            total_energy / count as f64
        } else {
            0.0
        }
    }

    /// Calculate the average one-sided volume compression error of all fluid
    /// particles, in percent of their rest volume: like the pressure LCP,
    /// only compression violates the incompressibility constraint, so
    /// expanded samples contribute nothing.
    fn calc_average_volume_error(&self) -> f64 {
        mean_compression_volume_error(&self.fluid.volume, &self.fluid.rest_volume)
    }

    // fn save_pressure_profile(&self) -> Result<(), Box<dyn Error>> {
    //     let mut bin_daten: HashMap<i32, (f64, u32)> = HashMap::new();

    //     for particle in &self.particles {
    //         if particle.is_enabled() {
    //             let rounded: f64 = particle.pos_now().z.round();
    //             let bin = rounded as i32;
    //             let entry = bin_daten.entry(bin).or_insert((0.0, 0));
    //             entry.0 += particle.pressure();
    //             entry.1 += 1;
    //         }
    //     }

    //     let file = File::create(format!("pressure_profile_at_time_{}.csv", self.time()))?;
    //     let mut writer = csv::Writer::from_writer(file);

    //     writer.write_record(["Bin", "Average", "Count"])?;

    //     // Sort
    //     let mut sorted_bins: Vec<_> = bin_daten.into_iter().collect();
    //     sorted_bins.sort_by_key(|k| k.0);

    //     for (bin, (summe, anzahl)) in sorted_bins {
    //         let average = summe / anzahl as f64;
    //         writer.write_record(&[
    //             bin.to_string(),
    //             format!("{}", average),
    //             anzahl.to_string(),
    //         ])?;
    //     }

    //     writer.flush()?;
    //     Ok(())
    // }

    // fn save_kinetic_energy_profile(&self) -> Result<(), Box<dyn Error>> {
    //     let mut bin_daten: HashMap<i32, (f64, u32)> = HashMap::new();

    //     for particle in &self.particles {
    //         if particle.is_enabled() {
    //             let kin_energy = 1./2.*particle.mass()*particle.vel_now(id).norm_squared();
    //             let rounded: f64 = particle.pos_now().z.round();
    //             let bin = rounded as i32;
    //             let entry = bin_daten.entry(bin).or_insert((0.0, 0));
    //             entry.0 += kin_energy;
    //             entry.1 += 1;
    //         }
    //     }

    //     let file = File::create(format!("kin_energy_profile_at_time_{}.csv", self.time()))?;
    //     let mut writer = csv::Writer::from_writer(file);

    //     writer.write_record(["Bin", "Average", "Count"])?;

    //     // Sort
    //     let mut sorted_bins: Vec<_> = bin_daten.into_iter().collect();
    //     sorted_bins.sort_by_key(|k| k.0);

    //     for (bin, (summe, anzahl)) in sorted_bins {
    //         let average = summe / anzahl as f64;
    //         writer.write_record(&[
    //             bin.to_string(),
    //             format!("{}", average),
    //             anzahl.to_string(),
    //         ])?;
    //     }

    //     writer.flush()?;
    //     Ok(())
    // }

    /// Update particle properties and uniform grid
    fn update(&mut self) {
        // drop irrelevant particles, i.e. particles below threshold
        self.fluid
            .drop_samples_below(self.parameters.disable_particles_below);
        // set new cfl time step conditionally
        #[cfg(feature = "cfl_time_step")]
        {
            let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
            for b in self.boundary.iter() {
                let s = b.max_surface_speed();
                if s > s1 {
                    s2 = s1;
                    s1 = s;
                } else if s > s2 {
                    s2 = s;
                }
            }
            let max_fluid_speed = self.calc_max_speed();
            self.parameters.set_cfl_time_step(max_fluid_speed, s1, s2);
        }
        #[cfg(all(feature = "logging", not(feature = "cfl_time_step")))]
        {
            let max_speed = self.calc_max_speed();
            tracing::debug!(
                "cfl number: {}",
                self.parameters.time_increment * max_speed
                    / self.parameters.rest_density_grid_spacing
            );
        }
        // update neighbors of fluid particles
        self.fluid.rebuild_neighbor_list(
            &mut self.neighbor_search,
            self.parameters.kernel_support_radius,
        );
        self.boundary.rebuild_neighbor_list::<K>(
            &mut self.neighbor_search,
            self.parameters.kernel_support_radius,
            &self.fluid.position,
            self.parameters.kernel_support_radius,
        );
        // compute volume
        get_volume::<K>(
            &mut self.fluid.volume,
            &self.fluid.position,
            &self.fluid.neighbor_list,
            &self.fluid.position,
            &self.fluid.rest_volume,
            &self.boundary,
            &self.parameters,
        );
        // calculate new accelerations
        self.acceleration_scheme.set_acceleration::<K>(
            &mut self.fluid,
            &mut self.boundary,
            &self.parameters,
            &mut self.properties,
        );
        // update properties
        self.properties
            .set_average_density(self.calc_average_mass_density());
        self.properties.set_fluid_depth(
            self.boundary
                .get_fluid_depth(&self.fluid.rest_volume_by_id()),
        );
        // // take and store additional measurements
        // if self.time() >= 2.0 && self.time() < 2.1 {
        //     let _ = self.save_pressure_profile();
        //     let _ = self.save_kinetic_energy_profile();
        // }
    }
}

/// Information about the system at the current time
#[derive(Debug, Clone, Default)]
pub struct CurrentSystemProperties {
    average_density: f64,
    /// Rest depth of the fluid column (vertical distance between the
    /// fluid's free surface at rest and the lowest interior point of the
    /// defining boundary's cavity). Refreshed per step in [`Self::set_fluid_depth`]
    /// from the boundary handling's scene-level `fluid_depth` model;
    /// `0.` = unknown/undefined. Feeds
    /// [`Measurement::fluid_depth`](crate::measurement::Measurement::fluid_depth).
    fluid_depth: f64,
    /// wall clock time passed calculating current time step
    time_step_wall_clock_time: f64,
}

impl CurrentSystemProperties {
    fn set_fluid_depth(&mut self, fluid_depth: f64) {
        self.fluid_depth = fluid_depth;
    }

    fn set_average_density(&mut self, average_density: f64) {
        self.average_density = average_density;
    }
}

/// Simulation parameters of a to be simulated system
#[derive(Debug, Clone)]
pub struct SystemParameters {
    pub time_increment: f64,
    /// Accumulated time at the point `time_steps_propagated` was last reset
    /// (e.g. when resuming from a saved state). Added to the step-based
    /// estimate in `time()` so a changed `time_increment` between runs only
    /// affects time accounted for *after* the resume point, not retroactively.
    #[cfg(not(feature = "cfl_time_step"))]
    pub time_offset: f64,
    /// `time_steps_propagated` value at which `time_offset` was captured.
    #[cfg(not(feature = "cfl_time_step"))]
    pub time_offset_steps: u64,
    #[cfg(feature = "cfl_time_step")]
    pub current_time: f64,
    #[cfg(feature = "cfl_time_step")]
    pub max_time_increment: f64,
    #[cfg(feature = "cfl_time_step")]
    pub cfl_number: f64,
    #[cfg(feature = "cfl_time_step")]
    pub cfl_number_rigid: f64,
    /// Grid spacing when particles are ordered in a cubic grid at rest density
    pub rest_density_grid_spacing: f64,
    /// Kernel support radius
    pub kernel_support_radius: f64,
    pub cubic_serendipity_cell_size: f64,
    pub fluid_viscosity: f64,
    pub boundary_viscosity: f64,
    pub boundary_pressure_acceleration_weighting: f64,
    /// disable particles below this threshold
    pub disable_particles_below: f64,
    pub gravity_mode: GravityMode,
}

impl SystemParameters {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        #[cfg(not(feature = "cfl_time_step"))] time_increment: f64,
        #[cfg(feature = "cfl_time_step")] max_time_increment: f64,
        #[cfg(feature = "cfl_time_step")] cfl_number: f64,
        #[cfg(feature = "cfl_time_step")] cfl_number_rigid: f64,
        rest_density_grid_spacing: f64,
        kernel_support_radius: f64,
        discretizaton_cell_size: f64,
        disable_particles_below: f64,
        fluid_viscosity: f64,
        boundary_viscosity: f64,
        boundary_pressure_acceleration_weighting: f64,
        gravity_mode: GravityMode,
    ) -> Self {
        Self {
            #[cfg(not(feature = "cfl_time_step"))]
            time_increment,
            #[cfg(not(feature = "cfl_time_step"))]
            time_offset: 0.,
            #[cfg(not(feature = "cfl_time_step"))]
            time_offset_steps: 0,
            #[cfg(feature = "cfl_time_step")]
            time_increment: 0.,
            #[cfg(feature = "cfl_time_step")]
            current_time: 0.,
            #[cfg(feature = "cfl_time_step")]
            max_time_increment,
            #[cfg(feature = "cfl_time_step")]
            cfl_number,
            #[cfg(feature = "cfl_time_step")]
            cfl_number_rigid,
            kernel_support_radius,
            disable_particles_below,
            rest_density_grid_spacing,
            cubic_serendipity_cell_size: discretizaton_cell_size,
            fluid_viscosity,
            boundary_viscosity,
            boundary_pressure_acceleration_weighting,
            gravity_mode,
        }
    }

    #[cfg(feature = "cfl_time_step")]
    fn set_cfl_time_step(&mut self, v_fluid: f64, v_body_1: f64, v_body_2: f64) {
        let dt_fluid = self.cfl_number * self.rest_density_grid_spacing / (v_fluid + v_body_1);
        let dt_rigid = self.cfl_number_rigid
            * self.cubic_serendipity_cell_size
            * self.rest_density_grid_spacing
            / (v_body_1 + v_body_2);
        self.time_increment = self.max_time_increment.min(dt_fluid).min(dt_rigid);
    }
}

// pub struct Checkpointy<B: BoundaryHandling> {
pub struct SystemCheckpoint {
    time_steps_propagated: u64,
    /// Accumulated physical time, i.e. `system.time()` at capture time.
    ///
    /// Stored unconditionally (regardless of `cfl_time_step`) purely so that
    /// [`SerSystemCheckpoint`] — which always needs it — can be produced from
    /// this type via a total `From` conversion. Restoring it in
    /// [`SPHSystem::continue_from_checkpoint`] remains conditional, since
    /// without `cfl_time_step` `time()` is a pure function of
    /// `time_steps_propagated` and needs no explicit restore.
    current_time: f64,
    fluid: FluidCheckpoint,
    boundary: BoundaryCheckpoint,
}

// impl<B: BoundaryHandling> Checkpointy<B> {
impl SystemCheckpoint {
    pub fn from_sph_system(system: &dyn SPHSystem) -> Self {
        Self {
            time_steps_propagated: system.time_steps_propagated(),
            current_time: system.time(),
            fluid: system.get_fluid_checkpoint(),
            boundary: system.get_boundary_checkpoint(),
        }
    }

    pub fn get_time_steps_propagated(&self) -> u64 {
        self.time_steps_propagated
    }

    pub fn get_current_time(&self) -> f64 {
        self.current_time
    }

    pub fn get_fluid(&self) -> &FluidCheckpoint {
        &self.fluid
    }

    pub fn get_boundary(&self) -> &BoundaryCheckpoint {
        &self.boundary
    }
}

/// Serializable, on-disk representation of a full system state — fluid and boundary
/// dynamics — suitable for saving via [`Simulation::save_state`] and resuming a
/// simulation across separate program runs via `--state`.
///
/// Assumes the scene file used on load defines the same boundaries (same order,
/// count and static/dynamic kind) as when this state was saved; only geometry-
/// independent dynamic state is restored, analogous to [`Checkpoint::restore`].
#[derive(Debug, Clone, Serialize, Deserialize, Encode, Decode)]
pub struct SerSystemCheckpoint {
    pub time_steps_propagated: u64,
    /// Accumulated physical time at save time. Stored unconditionally (even
    /// without `cfl_time_step`) so resuming with a *different* `time_increment`
    /// than was used originally doesn't retroactively distort the time already
    /// simulated — see `SystemParameters::time_offset`.
    pub current_time: f64,
    pub fluid: SerFluidCheckpoint,
    pub boundary: SerBoundaryCheckpoint,
}

impl From<SystemCheckpoint> for SerSystemCheckpoint {
    fn from(checkpoint: SystemCheckpoint) -> Self {
        Self {
            time_steps_propagated: checkpoint.time_steps_propagated,
            current_time: checkpoint.current_time,
            fluid: checkpoint.fluid.into(),
            boundary: checkpoint.boundary.into(),
        }
    }
}

impl From<SerSystemCheckpoint> for SystemCheckpoint {
    fn from(ser: SerSystemCheckpoint) -> Self {
        Self {
            time_steps_propagated: ser.time_steps_propagated,
            current_time: ser.current_time,
            fluid: ser.fluid.into(),
            boundary: ser.boundary.into(),
        }
    }
}

/// Mean of the per-sample one-sided volume compression error
/// `100 · (rest_volume − volume)/rest_volume` clamped at zero, in percent.
///
/// Expanded samples (`volume ≥ rest_volume`) contribute nothing — like the
/// pressure LCP's violation measure, only compression counts as an error. An
/// empty input yields `0`.
fn mean_compression_volume_error(volume: &[f64], rest_volume: &[f64]) -> f64 {
    debug_assert_eq!(volume.len(), rest_volume.len());
    #[cfg(not(feature = "parallel"))]
    let (total_error, count) = {
        volume
            .iter()
            .zip(rest_volume)
            .fold((0.0_f64, 0_u64), |(sum, cnt), (vol, rest_vol)| {
                (sum + (100. * (rest_vol - vol) / rest_vol).max(0.), cnt + 1)
            })
    };
    #[cfg(feature = "parallel")]
    let (total_error, count) = volume
        .par_iter()
        .zip(rest_volume)
        .fold(
            || (0.0_f64, 0_u64),
            |(sum, cnt), (vol, rest_vol)| {
                (sum + (100. * (rest_vol - vol) / rest_vol).max(0.), cnt + 1)
            },
        )
        .reduce(
            || (0.0, 0),
            |(sum_a, cnt_a), (sum_b, cnt_b)| (sum_a + sum_b, cnt_a + cnt_b),
        );
    if count > 0 {
        total_error / count as f64
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::Vector3;

    use super::*;

    // ─── Fixtures / helpers ─────────────────────────────────────────────

    fn make_test_params(rest_density_grid_spacing: f64) -> SystemParameters {
        #[cfg(not(feature = "cfl_time_step"))]
        {
            SystemParameters::new(
                0.001,
                rest_density_grid_spacing,
                0.1,
                4.0,
                -100.0,
                0.0,
                0.0,
                0.0,
                GravityMode::default(),
            )
        }
        #[cfg(feature = "cfl_time_step")]
        {
            SystemParameters::new(
                0.5,
                0.4,
                0.4,
                rest_density_grid_spacing,
                0.1,
                4.0,
                -100.0,
                0.0,
                0.0,
                0.0,
                GravityMode::default(),
            )
        }
    }

    // ─── CurrentSystemProperties ────────────────────────────────────────

    #[test]
    fn current_system_properties_default_is_all_zero() {
        let props = CurrentSystemProperties::default();
        assert_eq!(props.average_density, 0.0);
        assert_eq!(props.fluid_depth, 0.0);
        assert_eq!(props.time_step_wall_clock_time, 0.0);
    }

    #[test]
    fn set_fluid_depth_updates_the_field() {
        let mut props = CurrentSystemProperties::default();
        props.set_fluid_depth(3.5);
        assert_eq!(props.fluid_depth, 3.5);
    }

    #[test]
    fn update_sets_average_density_and_leaves_other_fields_untouched() {
        let mut props = CurrentSystemProperties::default();
        props.set_fluid_depth(2.0);
        props.set_average_density(998.2);
        assert_eq!(props.average_density, 998.2);
        assert_eq!(props.fluid_depth, 2.0);
    }

    #[test]
    fn new_defaults_gravity_mode_to_uniform() {
        let params = make_test_params(0.05);
        assert_eq!(params.gravity_mode, GravityMode::Uniform);
    }

    // ─── SystemParameters::new ──────────────────────────────────────────

    #[cfg(not(feature = "cfl_time_step"))]
    #[test]
    fn new_without_cfl_time_step_sets_time_increment_directly_and_zeroes_the_offset() {
        let params = SystemParameters::new(
            0.002,
            0.05,
            0.1,
            4.0,
            -100.,
            0.01,
            0.02,
            1.0,
            GravityMode::default(),
        );
        assert_eq!(params.time_increment, 0.002);
        assert_eq!(params.time_offset, 0.0);
        assert_eq!(params.time_offset_steps, 0);
    }

    #[cfg(feature = "cfl_time_step")]
    #[test]
    fn new_with_cfl_time_step_starts_time_increment_and_current_time_at_zero() {
        let params = SystemParameters::new(
            0.5,
            0.4,
            0.4,
            0.05,
            0.1,
            4.0,
            -100.,
            0.01,
            0.02,
            1.0,
            GravityMode::default(),
        );
        assert_eq!(params.time_increment, 0.0);
        assert_eq!(params.current_time, 0.0);
        assert_eq!(params.max_time_increment, 0.5);
        assert_eq!(params.cfl_number, 0.4);
    }

    // ─── SystemParameters::set_cfl_time_step ────────────────────────────

    #[cfg(feature = "cfl_time_step")]
    #[test]
    fn set_cfl_time_step_is_limited_by_the_cfl_condition_when_particles_move_fast() {
        let mut params = SystemParameters::new(
            1.0,
            0.5,
            0.5,
            0.05,
            0.1,
            4.0,
            -100.,
            0.,
            0.,
            0.,
            GravityMode::default(),
        );
        params.set_cfl_time_step(10.0, 0., 0.);
        let expected = (0.5_f64 * 0.05 / 10.0).min(1.0);
        assert!((params.time_increment - expected).abs() < 1e-12);
        assert!(
            params.time_increment < 1.0,
            "expected the CFL-limited step to be the binding constraint here"
        );
    }

    #[cfg(feature = "cfl_time_step")]
    #[test]
    fn set_cfl_time_step_is_capped_by_max_time_increment_when_particles_move_slowly() {
        let mut params = SystemParameters::new(
            0.001,
            0.5,
            0.5,
            0.05,
            0.1,
            4.0,
            -100.,
            0.,
            0.,
            0.,
            GravityMode::default(),
        );
        params.set_cfl_time_step(0.0001, 0., 0.); // very slow -> CFL-limited step would be huge
        assert_eq!(
            params.time_increment, 0.001,
            "expected max_time_increment to be the binding constraint here"
        );
    }

    // ─── SystemCheckpoint ────────────────────────────────────────────────

    fn make_test_checkpoint() -> SystemCheckpoint {
        SystemCheckpoint {
            time_steps_propagated: 42,
            current_time: 12.5,
            fluid: FluidCheckpoint {
                fluid_id: vec![0, 0],
                position: vec![Point3::new(1.0, 2.0, 3.0), Point3::new(4.0, 5.0, 6.0)],
                velocity: vec![Vector3::new(0.1, 0.0, 0.0), Vector3::zeros()],
                mass: vec![1.0, 1.5],
                rest_volume: vec![1.0, 1.5],
                integrator_position_slots: vec![],
                integrator_velocity_slots: vec![],
            },
            boundary: BoundaryCheckpoint {
                dynamic_states: vec![None],
            },
        }
    }

    #[test]
    fn system_checkpoint_getters_return_exactly_what_was_constructed() {
        let checkpoint = make_test_checkpoint();
        assert_eq!(checkpoint.get_time_steps_propagated(), 42);
        assert_eq!(checkpoint.get_current_time(), 12.5);
        assert_eq!(checkpoint.get_fluid().fluid_id, vec![0, 0]);
        assert_eq!(checkpoint.get_boundary().dynamic_states.len(), 1);
    }

    #[test]
    fn system_checkpoint_round_trips_through_ser_system_checkpoint() {
        let checkpoint = make_test_checkpoint();
        let ser: SerSystemCheckpoint = checkpoint.into();

        assert_eq!(ser.time_steps_propagated, 42);
        assert_eq!(ser.current_time, 12.5);
        assert_eq!(ser.fluid.fluid_id, vec![0, 0]);
        assert_eq!(ser.fluid.position, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert_eq!(ser.boundary.dynamic_states.len(), 1);

        let restored: SystemCheckpoint = ser.into();
        assert_eq!(restored.get_time_steps_propagated(), 42);
        assert_eq!(restored.get_current_time(), 12.5);
        assert_eq!(restored.get_fluid().position, checkpoint_positions());
    }

    fn checkpoint_positions() -> Vec<Point3<f64>> {
        vec![Point3::new(1.0, 2.0, 3.0), Point3::new(4.0, 5.0, 6.0)]
    }

    // ─── mean_compression_volume_error ──────────────────────────────────

    #[test]
    fn mean_compression_volume_error_is_zero_for_uncompressed_samples() {
        let rest = [1.0, 2.0, 4.0];
        let at_rest = rest;
        let expanded = [1.5, 2.5, 8.0];

        assert_eq!(mean_compression_volume_error(&at_rest, &rest), 0.);
        // Expansion does not contribute, like the LCP violation measure.
        assert_eq!(mean_compression_volume_error(&expanded, &rest), 0.);
    }

    #[test]
    fn mean_compression_volume_error_averages_compression_in_percent() {
        let rest = [2.0, 2.0];
        // One sample compressed to half its rest volume (-100 %), one at
        // rest: the mean spreads over *all* samples.
        let volumes = [1.0, 2.0];

        assert!(
            (mean_compression_volume_error(&volumes, &rest) - 25.).abs() < 1e-12,
            "mean must average over all samples, compressed or not"
        );

        // All samples compressed by the same relative amount: the error is
        // relative to each sample's *own* rest volume.
        let differently_sized = [1.9, 3.8];
        let rest_differently_sized = [2.0, 4.0];
        assert!(
            (mean_compression_volume_error(&differently_sized, &rest_differently_sized) - 5.).abs()
                < 1e-12
        );
    }

    #[test]
    fn mean_compression_volume_error_is_zero_on_empty_input() {
        assert_eq!(mean_compression_volume_error(&[], &[]), 0.);
    }
}
