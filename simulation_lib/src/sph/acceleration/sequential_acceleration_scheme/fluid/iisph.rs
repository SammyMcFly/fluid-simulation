//! Implicit imcompressible SPH (IISPH) pressure solver
use nalgebra::Vector3;
#[cfg(feature = "parallel")]
use rayon::iter::IndexedParallelIterator;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

use crate::iteration::FeatureIter;
use crate::iteration::FeatureIterMut;
use crate::iteration::zip_enumerate_mut;
use crate::sph::CurrentSystemProperties;
use crate::sph::SystemParameters;
use crate::sph::acceleration::SolverMeasurementInfo;
use crate::sph::acceleration::helpers::gravity::add_gravity_acceleration;
use crate::sph::acceleration::helpers::reset_acceleration;
use crate::sph::acceleration::helpers::set_pred_vel_by_applying_acc;
use crate::sph::acceleration::helpers::sph_pressure_acceleration::add_pressure_acceleration;
use crate::sph::acceleration::helpers::sph_viscosity_acceleration::add_viscosity_acceleration;
use crate::sph::acceleration::sequential_acceleration_scheme::fluid::FluidSolver;
use crate::sph::boundary_handling::{BoundaryHandling, RequestMode};
use crate::sph::fluid::{Fluid, Len};
use crate::sph::kernel::KernelFn;
use crate::sph::setup::input::Parameters;
use crate::utilities::vector;

#[derive(Clone)]
pub struct IISPH {
    // pub solver_iterations: u32,
    /// Target density error as fraction of the rest density, not percent.
    pub target_density_error: f64,
    pub relaxation_factor: f64,
    pub min_diagonal_element: f64,
    // Scratch buffers
    s_f: Vec<f64>,
    a_ff: Vec<f64>,
    pub pressure_acc_f: Vec<Vector3<f64>>,

    pub last_solver_iterations: u32,
    /// Predicted density error as fraction of the rest density, not percent.
    pub predicted_density_error: f64,
}

impl IISPH {
    const POSITION_SLOTS: usize = 1; // kept alive only for the currently-dead `with_pred_positions=true` path
    const VELOCITY_SLOTS: usize = 1; // live: written by `set_pred_vel_by_applying_acc`, read by `set_source_term_vp`/`set_diagonal_element`
}

#[allow(dead_code)]
pub enum TerminationCondition {
    AfterIteration(u32),
    TargetDensityError(f64),
}

impl FluidSolver for IISPH {
    fn new(params: &Parameters) -> Self {
        Self {
            target_density_error: params.target_fluid_volume_error / 100.,
            relaxation_factor: params.relaxation_factor,
            min_diagonal_element: params.min_diagonal_element,
            s_f: Vec::new(),
            a_ff: Vec::new(),
            pressure_acc_f: Vec::new(),
            last_solver_iterations: u32::default(),
            predicted_density_error: f64::default(),
        }
    }

    fn position_slots() -> usize {
        Self::POSITION_SLOTS
    }

    fn velocity_slots() -> usize {
        Self::VELOCITY_SLOTS
    }

    fn set_acceleration<K: KernelFn>(
        &mut self,
        fluid: &mut Fluid,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
        _properties: &mut CurrentSystemProperties,
    ) {
        // reset acceleration
        reset_acceleration(fluid);
        // add gravity acceleration
        add_gravity_acceleration(
            &fluid.position,
            boundary,
            params.gravity_mode,
            &mut fluid.acceleration,
        );
        // add viscosity acceleration
        let forces_onto_boundary = add_viscosity_acceleration::<K>(
            &fluid.position,
            &fluid.velocity,
            &fluid.mass,
            &fluid.volume,
            &fluid.neighbor_list,
            boundary,
            params,
            &mut fluid.acceleration,
        );
        if let Some(motion) = boundary.rigid_body_motion() {
            for force in forces_onto_boundary {
                motion.add_force(&force);
            }
        }

        self.resize_scratch(fluid.len());
        // solve pressure equation system
        {
            // set predicted velocity by applying non-pressure acceleration
            set_pred_vel_by_applying_acc(fluid, params, false);
            // set source term
            Self::set_source_term_vp::<K>(self, fluid, boundary, params, false);
            // self.set_source_term_vde();
            // println!("s_f: {}", self.particles[200].s_f);
            // solve pressure equation system
            self.resolve_pressure_globally::<K>(
                fluid,
                boundary,
                params,
                false,
                // TerminationCondition::AfterIteration(params.solver_iterations),
                TerminationCondition::TargetDensityError(self.target_density_error),
                true,
            );
        }
        // add pressure acceleration (compute from pressure)
        let forces_onto_boundary = add_pressure_acceleration::<K>(
            &fluid.position,
            &fluid.mass,
            &fluid.volume,
            &fluid.pressure,
            &fluid.neighbor_list,
            boundary,
            params,
            false,
            &mut fluid.acceleration,
        );
        if let Some(motion) = boundary.rigid_body_motion() {
            for force in forces_onto_boundary {
                motion.add_force(&force);
            }
        }
    }

    /// Return solver-specific measurement data.
    ///
    /// The reported merit is IISPH's inner density residual (not a volume
    /// error): within `Measurement` it shares the LCP family's
    /// `fluid_predicted_volume_error` column, which over-commits slightly for
    /// IISPH but keeps the CSV schema uniform across schemes.
    fn measurement_info(&self) -> SolverMeasurementInfo {
        SolverMeasurementInfo {
            fluid_solver_iterations: self.last_solver_iterations,
            fluid_predicted_volume_error: self.predicted_density_error * 100.,
            ..Default::default()
        }
    }
}

impl IISPH {
    pub fn resize_scratch(&mut self, len: usize) {
        self.s_f.resize(len, 0.0);
        self.a_ff.resize(len, 0.0);
        self.pressure_acc_f.resize(len, Vector3::zeros());
    }

    /// Calculate source term for velocity divergence eliminating linear equation system for pressure
    pub fn set_source_term_vde<K: KernelFn>(
        &mut self,
        fluid: &Fluid,
        boundary: &impl BoundaryHandling,
        params: &SystemParameters,
    ) {
        // compute source term s_f of pressure linear equation system
        self.s_f
            .feature_iter_mut()
            .enumerate()
            .for_each(|(id, id_s_f)| {
                let mut accu = 0.;
                for &f_neighbor in fluid.neighbor_list.get_neighbors(id) {
                    let r_vec = vector(&fluid.position[f_neighbor], &fluid.position[id]);
                    accu -= params.time_increment
                        * fluid.volume[f_neighbor]
                        * (fluid.solver_velocity_slots[0][id]
                            - fluid.solver_velocity_slots[0][f_neighbor])
                            .dot(&K::kernel_gradient(&r_vec, params.kernel_support_radius));
                }
                for b in boundary.iter() {
                    for &b_neighbor in b.get_neighbors(id, RequestMode::Normal) {
                        let r_vec = vector(b.neighbor_position(b_neighbor), &fluid.position[id]);
                        accu -= params.time_increment
                            * b.neighbor_volume(b_neighbor)
                            * (fluid.solver_velocity_slots[0][id]
                                - *b.neighbor_velocity(b_neighbor))
                            .dot(&K::kernel_gradient(&r_vec, params.kernel_support_radius));
                    }
                }
                *id_s_f = accu;
                // if i == 200 {
                //     println!("source term vel.div.: {}", particle.s_f[id]);
                // }
            });
    }

    /// Calculate source term for volume preserving linear equation system for pressure
    pub fn set_source_term_vp<K: KernelFn>(
        &mut self,
        fluid: &Fluid,
        boundary: &impl BoundaryHandling,
        params: &SystemParameters,
        with_pred_positions: bool,
    ) {
        // compute source term s_f of pressure linear equation system
        self.s_f
            .feature_iter_mut()
            .enumerate()
            .for_each(|(id, id_s_f)| {
                let mut accu = 1. - fluid.rest_volume[id] / fluid.volume[id];
                for &f_neighbor in fluid.neighbor_list.get_neighbors(id) {
                    // select positions
                    let particle_pos = if with_pred_positions {
                        fluid.solver_position_slots[0][id]
                    } else {
                        fluid.position[id]
                    };
                    let fluid_neighbor_pos = if with_pred_positions {
                        fluid.solver_position_slots[0][f_neighbor]
                    } else {
                        fluid.position[f_neighbor]
                    };

                    let r_vec = vector(&fluid_neighbor_pos, &particle_pos);
                    accu -= params.time_increment
                        * fluid.volume[f_neighbor]
                        * (fluid.solver_velocity_slots[0][id]
                            - fluid.solver_velocity_slots[0][f_neighbor])
                            .dot(&K::kernel_gradient(&r_vec, params.kernel_support_radius));
                }
                for b in boundary.iter() {
                    for &b_neighbor in b.get_neighbors(id, RequestMode::Normal) {
                        // select position
                        let particle_pos = if with_pred_positions {
                            fluid.solver_position_slots[0][id]
                        } else {
                            fluid.position[id]
                        };

                        let r_vec = vector(b.neighbor_position(b_neighbor), &particle_pos);
                        accu -= params.time_increment
                            * b.neighbor_volume(b_neighbor)
                            * (fluid.solver_velocity_slots[0][id]
                                - *b.neighbor_velocity(b_neighbor))
                            .dot(&K::kernel_gradient(&r_vec, params.kernel_support_radius));
                    }
                }
                *id_s_f = accu;
                // if i == 200 {
                //     println!("source term vol.pre.: {}", particle.s_f[id]);
                // }
            });
    }

    /// compute diagonal element A_ff
    fn set_diagonal_element<K: KernelFn>(
        &mut self,
        fluid: &mut Fluid,
        boundary: &impl BoundaryHandling,
        params: &SystemParameters,
        with_pred_positions: bool,
    ) {
        // compute diagonal element A_ff
        self.a_ff
            .feature_iter_mut()
            .enumerate()
            .for_each(|(id, id_a_ff)| {
                // calc intermediate variables
                let mut sum_fluid = Vector3::zeros();
                let mut sum_fluid2 = 0.;
                for &f_neighbor in fluid.neighbor_list.get_neighbors(id) {
                    // select positions
                    let particle_pos = if with_pred_positions {
                        fluid.solver_position_slots[0][id]
                    } else {
                        fluid.position[id]
                    };
                    let fluid_neighbor_pos = if with_pred_positions {
                        fluid.solver_position_slots[0][f_neighbor]
                    } else {
                        fluid.position[f_neighbor]
                    };

                    let r_vec = vector(&fluid_neighbor_pos, &particle_pos);
                    sum_fluid += fluid.volume[f_neighbor]
                        * K::kernel_gradient(&r_vec, params.kernel_support_radius);

                    sum_fluid2 -= params.time_increment.powi(2)
                        * fluid.volume[id]
                        * fluid.volume[f_neighbor].powi(2)
                        / fluid.mass[f_neighbor]
                        * K::kernel_gradient(&r_vec, params.kernel_support_radius).norm_squared();
                }
                let mut sum_boundary = Vector3::zeros();
                for b in boundary.iter() {
                    for &b_neighbor in b.get_neighbors(id, RequestMode::Normal) {
                        // select position
                        let particle_pos = if with_pred_positions {
                            fluid.solver_position_slots[0][id]
                        } else {
                            fluid.position[id]
                        };

                        let r_vec = vector(b.neighbor_position(b_neighbor), &particle_pos);
                        sum_boundary += b.neighbor_volume(b_neighbor)
                            * K::kernel_gradient(&r_vec, params.kernel_support_radius);
                    }
                }
                // select weighting
                let weighting = params.boundary_pressure_acceleration_weighting;
                // calc intermediate variable c_f
                let c_f = -fluid.volume[id] / fluid.mass[id]
                    * (sum_fluid + 2. * weighting * sum_boundary);
                // use intermediate variables to calc a_ff
                *id_a_ff = params.time_increment.powi(2) * c_f.dot(&(sum_fluid + sum_boundary))
                    + sum_fluid2;
            });
    }

    fn initialize(&mut self, fluid: &mut Fluid, clamp_pressure: bool) {
        fluid
            .pressure
            .feature_iter_mut()
            .enumerate()
            .for_each(|(id, id_pressure)| {
                // initialize pressure with fixed result of first self iteration
                // Update pressure
                if self.a_ff[id] > self.min_diagonal_element
                    || self.a_ff[id] < -self.min_diagonal_element
                {
                    let p_next_iter = self.relaxation_factor * self.s_f[id] / self.a_ff[id];
                    if clamp_pressure {
                        *id_pressure = p_next_iter.max(0.);
                    } else {
                        *id_pressure = p_next_iter;
                    }
                } else {
                    *id_pressure = 0.;
                }
                if self.a_ff[id] > 0. {
                    tracing::error!("id_a_ff: {}", self.a_ff[id]);
                }
                assert!(self.a_ff[id] <= 0., "a_ff: {}", self.a_ff[id]);
                // debug_assert!(self.a_ff[id] <= 0., "self.a_ff: {}", self.a_ff[id]);
            });
    }

    fn converged(
        predicted_density_error: f64,
        termination_condition: &TerminationCondition,
        solver_iteration: u32,
    ) -> bool {
        match termination_condition {
            TerminationCondition::AfterIteration(number) => solver_iteration > *number,
            TerminationCondition::TargetDensityError(tde) => {
                let min_solver_iterations = 2;
                let max_solver_iteration = 5000;
                (solver_iteration > min_solver_iterations && predicted_density_error < *tde)
                    || solver_iteration >= max_solver_iteration
            }
        }
    }

    /// Globally calculate pressure by solving a linear equation system at current time
    /// and update respective particles' fields
    ///
    /// For the implementation the following document was closedly followed:
    /// Notes on  Ihmsen et al. ”Implicit Incompressible SPH” by  Matthias Teschner, University of Freiburg
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_pressure_globally<K: KernelFn>(
        &mut self,
        fluid: &mut Fluid,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
        with_pred_positions: bool,
        termination_condition: TerminationCondition,
        clamp_pressure: bool,
    ) {
        if fluid.is_empty() {
            return;
        }
        // compute diagonal element A_ff
        self.set_diagonal_element::<K>(fluid, boundary, params, with_pred_positions);
        // Set initial guess
        self.initialize(fluid, clamp_pressure);
        // Solve linear equation system until a sufficiently accurate result is obtained
        let mut solver_iteration = 0;
        let mut predicted_density_error = f64::INFINITY;
        while !Self::converged(
            predicted_density_error,
            &termination_condition,
            solver_iteration,
        ) {
            // compute intermediate pressure acceleration
            let position_base = if with_pred_positions {
                &mut fluid.solver_position_slots[0]
            } else {
                &mut fluid.position
            };
            add_pressure_acceleration::<K>(
                position_base,
                &fluid.mass,
                &fluid.volume,
                &fluid.pressure,
                &fluid.neighbor_list,
                boundary,
                params,
                true,
                &mut self.pressure_acc_f,
            );

            // perform self iteration for all fluid particles
            let mut pred_density_errors: Vec<f64> = vec![0.0; fluid.len()];
            zip_enumerate_mut!(
                mut [fluid.pressure, pred_density_errors],
                ref [
                    pos_now = fluid.position,
                    pos_pred = fluid.solver_position_slots[0],
                    pressure_acc_f = self.pressure_acc_f,
                    volume = fluid.volume,
                    f_neighbors = fluid.neighbor_list,
                    boundary = boundary,
                    s_f = self.s_f,
                    a_ff = self.a_ff,
                ],
                |id, id_pressure, id_pred_density_errors| {
                    // calculate the divergence of the velocity change due to the pressure acceleration: a_dot_p_f
                    let mut a_dot_p_f = 0.;
                    for &neighbor in f_neighbors.get_neighbors(id) {
                        // select positions
                        let particle_pos = if with_pred_positions {
                            pos_pred[id]
                        } else {
                            pos_now[id]
                        };
                        let fluid_neighbor_pos = if with_pred_positions {
                            pos_pred[neighbor]
                        } else {
                            pos_now[neighbor]
                        };

                        let r_vec = vector(
                            &fluid_neighbor_pos,
                            &particle_pos,
                        );
                        a_dot_p_f += params.time_increment.powi(2)
                            * volume[neighbor]
                            * (pressure_acc_f[id] - pressure_acc_f[neighbor])
                                .dot(&K::kernel_gradient(
                                    &r_vec,
                                    params.kernel_support_radius,
                                ));
                    }
                    for b in boundary.iter() {
                        for &b_neighbor in b.get_neighbors(id, RequestMode::Normal) {
                            // select positions
                            let particle_pos = if with_pred_positions {
                                pos_pred[id]
                            } else {
                                pos_now[id]
                            };

                            let r_vec = vector(
                                b.neighbor_position(b_neighbor),
                                &particle_pos,
                            );
                            a_dot_p_f += params.time_increment.powi(2)
                                * b.neighbor_volume(b_neighbor)
                                * pressure_acc_f[id]
                                    .dot(&K::kernel_gradient(
                                        &r_vec,
                                        params.kernel_support_radius,
                                    ));
                        }
                    }
                    // Update pressure
                    if a_ff[id] < -self.min_diagonal_element {
                        // || particle.a_ff[id] > params.min_diagonal_element {
                        let p_next_iter = *id_pressure
                            + self.relaxation_factor * (s_f[id] - a_dot_p_f)
                                / a_ff[id];
                        // particle.set_pressure(p_next_iter.max(0.));
                        if clamp_pressure {
                            *id_pressure = p_next_iter.max(0.);
                        } else {
                            *id_pressure = p_next_iter;
                        }
                    }
                    // Calculate and send absolute value of predicted density error
                    // if particle.s_f[id] < 0. {
                    if (s_f[id] < 0. && clamp_pressure)
                        || (!clamp_pressure
                            && a_ff[id] < -self.min_diagonal_element)
                    {
                        *id_pred_density_errors = (a_dot_p_f - s_f[id]).abs();
                    } else {
                        *id_pred_density_errors = 0.;
                    }
                }
            );
            // accumulate average_predicted_density_error
            let total_error: f64 = pred_density_errors.feature_iter().sum();
            let count = pred_density_errors.len();
            predicted_density_error = if count > 0 {
                total_error / count as f64
            } else {
                0.0
            };
            #[cfg(feature = "logging")]
            tracing::debug!("solver_iteration {}", solver_iteration);
            #[cfg(feature = "logging")]
            tracing::debug!(
                "average_relative_predicted_density_error (%): {}",
                predicted_density_error * 100.
            );

            solver_iteration += 1;
            #[cfg(feature = "logging")]
            if solver_iteration == 100 {
                tracing::warn!("Number of global pressure self iterations >= 100");
            }
        }
        #[cfg(feature = "logging")]
        tracing::debug!("final number of self iterations: {solver_iteration} (+1)");
        #[cfg(feature = "logging")]
        tracing::debug!(
            "final average_relative_predicted_density_error (%): {}",
            predicted_density_error * 100.
        );

        self.last_solver_iterations = solver_iteration;
        self.predicted_density_error = predicted_density_error;
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::Point3;
    use parry3d_f64::math::Vec3;
    use parry3d_f64::shape::{TriMesh, TriMeshFlags};
    #[cfg(feature = "parallel")]
    use rayon::iter::IndexedParallelIterator;

    use super::*;
    use crate::iteration::FeatureIterMut;
    use crate::neighbor_search::{NeighborList, NeighborSearch, SpatialHashing};
    use crate::sph::acceleration::helpers::gravity::GravityMode;
    use crate::sph::boundary_handling::{
        Boundary, BoundaryConstructionError, BoundaryFeature, BoundaryHandling, RequestMode,
        RigidBodyMotionHandling, VolumeMapBoundary,
    };
    use crate::sph::kernel::CubicBSpline3D;
    use crate::utilities::vector;

    // ─── Fixtures ─────────────────────────────────────────────────────

    fn make_system_params(
        dt: f64,
        kernel_support_radius: f64,
        rest_density_grid_spacing: f64,
        boundary_pressure_acceleration_weighting: f64,
    ) -> SystemParameters {
        #[cfg(not(feature = "cfl_time_step"))]
        {
            SystemParameters::new(
                dt,
                rest_density_grid_spacing,
                kernel_support_radius,
                4.0,
                -1e9,
                0.0,
                0.0,
                boundary_pressure_acceleration_weighting,
                GravityMode::default(),
            )
        }
        #[cfg(feature = "cfl_time_step")]
        {
            let mut p = SystemParameters::new(
                0.4,
                0.4,
                0.4,
                rest_density_grid_spacing,
                kernel_support_radius,
                4.0,
                -1e9,
                0.0,
                0.0,
                boundary_pressure_acceleration_weighting,
                GravityMode::default(),
            );
            p.time_increment = dt;
            p
        }
    }

    fn make_solver(
        target_density_error: f64,
        relaxation_factor: f64,
        min_diagonal_element: f64,
    ) -> IISPH {
        IISPH {
            target_density_error,
            relaxation_factor,
            min_diagonal_element,
            s_f: Vec::new(),
            a_ff: Vec::new(),
            pressure_acc_f: Vec::new(),
            last_solver_iterations: 0,
            predicted_density_error: 0.0,
        }
    }

    fn cube_trimesh(side: f64) -> TriMesh {
        let h = side / 2.0;
        let positions = vec![
            Vec3::new(h, h, h),
            Vec3::new(h, h, -h),
            Vec3::new(h, -h, h),
            Vec3::new(h, -h, -h),
            Vec3::new(-h, h, h),
            Vec3::new(-h, h, -h),
            Vec3::new(-h, -h, h),
            Vec3::new(-h, -h, -h),
        ];
        let indices: Vec<[u32; 3]> = vec![
            [4, 2, 0],
            [2, 7, 3],
            [6, 5, 7],
            [1, 7, 5],
            [0, 3, 1],
            [4, 1, 5],
            [4, 6, 2],
            [2, 6, 7],
            [6, 4, 5],
            [1, 3, 7],
            [0, 2, 3],
            [4, 0, 1],
        ];
        // Production flags (`utilities/triangle_mesh.rs`): they give the
        // TriMesh pseudo-normals, without which parry's volume containment
        // degenerates to an on-surface test and `add_samples` would return
        // boundary points instead of a volume lattice.
        TriMesh::with_flags(
            positions,
            indices,
            TriMeshFlags::ORIENTED
                | TriMeshFlags::MERGE_DUPLICATE_VERTICES
                | TriMeshFlags::FIX_INTERNAL_EDGES,
        )
        .expect("valid cube mesh")
    }

    fn fluid_with_at_least(min_n: usize) -> Fluid {
        let mesh = cube_trimesh(4.0);
        let mut fluid = Fluid::new();
        fluid
            .add_samples(&mesh, 0, 1000.0, 0.5)
            .expect("fixture samples a volume");
        assert!(fluid.len() >= min_n);
        fluid
    }

    /// Mirrors what `System::new_boxed` does via the active fluid solver's `position_slots()`/
    /// `velocity_slots()` before any solver method runs on a `Fluid`. `IISPH`
    /// declares `POSITION_SLOTS = 1`/`VELOCITY_SLOTS = 1`, so every test below
    /// that touches `fluid.solver_position_slots`/`solver_velocity_slots`
    /// (directly, or via `set_diagonal_element`/`set_source_term_vde`/
    /// `set_source_term_vp`) needs this -- those methods index into these pools
    /// unconditionally, even when `with_pred_positions == false`.
    fn with_solver_slots(mut fluid: Fluid) -> Fluid {
        fluid.resize_slots(0, 0, 1, 1, 0);
        fluid
    }

    fn build_fluid_neighbor_list(positions: &[Point3<f64>], radius: f64) -> NeighborList {
        let mut ns = SpatialHashing::new(radius);
        let mut nl = NeighborList::new(positions.len());
        ns.rebuild_neighbor_list(radius, positions, positions, &mut nl);
        nl
    }

    /// Minimal `BoundaryHandling` for the boundary-contribution tests:
    /// a single static boundary sample that is reported as the only
    /// boundary neighbor of every fluid id.

    #[derive(Clone, Default)]
    struct Entry {
        pos: Point3<f64>,
        vol: f64,
    }
    impl Boundary for Entry {
        fn center_of_mass(&self) -> Option<Point3<f64>> {
            None
        }
        fn mass(&self) -> Option<f64> {
            unimplemented!()
        }
        fn inv_inertia_world(&self) -> Option<nalgebra::Matrix3<f64>> {
            unimplemented!()
        }
        fn body_velocity_at(&self, _position: &Point3<f64>) -> Vector3<f64> {
            unimplemented!()
        }
        fn calculate_predicted_velocities(&mut self, _time_increment: f64) {
            unimplemented!()
        }
        fn predicted_velocity(&self) -> Vector3<f64> {
            unimplemented!()
        }
        fn predicted_angular_velocity(&self) -> Vector3<f64> {
            unimplemented!()
        }
        fn add_force(&mut self, _force: &crate::sph::boundary_handling::ForceOntoBoundary) {
            unimplemented!()
        }
        fn reset_extra_force(&mut self) {
            unimplemented!()
        }
        fn add_extra_force(&mut self, _force: &crate::sph::boundary_handling::ForceOntoBoundary) {
            unimplemented!()
        }
        fn max_surface_speed(&self) -> f64 {
            unimplemented!()
        }
        fn get_neighbors(&self, _id: usize, _mode: RequestMode) -> &[usize] {
            &[0]
        }
        fn neighbor_position(&self, _id: usize) -> &Point3<f64> {
            &self.pos
        }
        fn neighbor_velocity(&self, _id: usize) -> &Vector3<f64> {
            static ZERO: Vector3<f64> = Vector3::new(0.0, 0.0, 0.0);
            &ZERO
        }
        fn neighbor_volume(&self, _id: usize) -> f64 {
            self.vol
        }
        fn neighbor_contribution_gradients(&self, _id: usize) -> &[Vector3<f64>] {
            unimplemented!()
        }
    }
    #[derive(Clone, Default)]
    struct SingleBoundary(Vec<Entry>);
    impl BoundaryHandling for SingleBoundary {
        const NAME: &'static str = "SingleBoundary";

        fn new() -> Self {
            Self::default()
        }
        fn is_empty(&self) -> bool {
            self.0.is_empty()
        }
        // ─── Optional capabilities ────────────────────────────────────
        // The mock advertises exactly what the coupling helpers probe:
        // rigid-body motion. The contact-protocol and contact-diagnostics
        // probes keep their `None` defaults; SDF support derives from the
        // per-object probes (absent here).
        fn supports(&self, feature: BoundaryFeature) -> bool {
            matches!(feature, BoundaryFeature::RigidBodyMotion)
        }

        fn rigid_body_motion(&mut self) -> Option<&mut dyn RigidBodyMotionHandling> {
            Some(self)
        }

        fn rigid_body_motion_ref(&self) -> Option<&dyn RigidBodyMotionHandling> {
            Some(self)
        }

        fn add_static_boundary(
            &mut self,
            _m: &mut crate::utilities::triangle_mesh::MeshContainer,
            _b: &crate::sph::setup::input::StaticBoundaryDef,
            _r: f64,
            _k: f64,
            _progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
        ) -> Result<(), BoundaryConstructionError> {
            unimplemented!("not exercised by iisph tests")
        }
        fn initialize<K: KernelFn>(&mut self, _n: &mut impl NeighborSearch, _k: f64, _w: f64) {}
        fn rebuild_neighbor_list<K: KernelFn>(
            &mut self,
            _n: &mut impl NeighborSearch,
            _r: f64,
            _p: &[Point3<f64>],
            _s: f64,
        ) {
        }
        fn iter(&self) -> impl Iterator<Item = &dyn Boundary> + '_ {
            self.0.iter().map(|b| b as &dyn Boundary)
        }
        fn iter_mut(&mut self) -> impl Iterator<Item = &mut dyn Boundary> + '_ {
            self.0.iter_mut().map(|b| b as &mut dyn Boundary)
        }
        #[cfg(feature = "parallel")]
        fn feature_iter(&self) -> impl IndexedParallelIterator<Item = &dyn Boundary> + '_ {
            self.0.feature_iter().map(|b| b as &dyn Boundary)
        }
        #[cfg(not(feature = "parallel"))]
        fn feature_iter(&self) -> impl IndexedParallelIterator<Item = &dyn Boundary> + '_ {
            self.0.feature_iter().map(|b| b as &dyn Boundary)
        }
        #[cfg(feature = "parallel")]
        fn feature_iter_mut(
            &mut self,
        ) -> impl IndexedParallelIterator<Item = &mut dyn Boundary> + '_ {
            self.0.feature_iter_mut().map(|b| b as &mut dyn Boundary)
        }
        #[cfg(not(feature = "parallel"))]
        fn feature_iter_mut(
            &mut self,
        ) -> impl IndexedParallelIterator<Item = &mut dyn Boundary> + '_ {
            self.0.feature_iter_mut().map(|b| b as &mut dyn Boundary)
        }
        fn get_visualization(
            &self,
            _s: &crate::render_info::BoundaryVisualization,
        ) -> crate::render_info::BoundaryVisualization {
            unimplemented!()
        }
    }
    impl RigidBodyMotionHandling for SingleBoundary {
        fn add_dynamic_boundary(
            &mut self,
            _m: &mut crate::utilities::triangle_mesh::MeshContainer,
            _b: &crate::sph::setup::input::DynamicBoundaryDef,
            _r: f64,
            _k: f64,
            _progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
        ) -> Result<(), BoundaryConstructionError> {
            unimplemented!("not exercised by iisph tests")
        }
        fn calculate_pred_velocities(&mut self, _time_increment: f64) {
            unimplemented!()
        }

        fn add_force(&mut self, _force: &crate::sph::boundary_handling::ForceOntoBoundary) {}
        fn reset_extra_forces(&mut self) {
            unimplemented!()
        }
        fn add_extra_force(&mut self, _force: &crate::sph::boundary_handling::ForceOntoBoundary) {
            unimplemented!()
        }
        fn commit_extra_force_and_torque_and_reset(&mut self) {
            unimplemented!()
        }
        fn step_forward_in_time(&mut self, _dt: f64) {}
        fn get_checkpoint(&self) -> crate::sph::boundary_handling::BoundaryCheckpoint {
            Default::default()
        }
        fn restore_from_checkpoint(
            &mut self,
            _s: &crate::sph::boundary_handling::BoundaryCheckpoint,
        ) {
        }
    }

    // ─── resize_scratch ─────────────────────────────────────────────────

    #[test]
    fn resize_scratch_grows_all_three_buffers() {
        let mut solver = make_solver(0.01, 0.5, 1e-9);
        solver.resize_scratch(5);
        assert_eq!(solver.s_f.len(), 5);
        assert_eq!(solver.a_ff.len(), 5);
        assert_eq!(solver.pressure_acc_f.len(), 5);
        assert!(solver.s_f.iter().all(|&v| v == 0.0));
        assert!(solver.a_ff.iter().all(|&v| v == 0.0));
        assert!(solver.pressure_acc_f.iter().all(|v| *v == Vector3::zeros()));
    }

    #[test]
    fn resize_scratch_shrinks_all_three_buffers() {
        let mut solver = make_solver(0.01, 0.5, 1e-9);
        solver.resize_scratch(5);
        solver.resize_scratch(2);
        assert_eq!(solver.s_f.len(), 2);
        assert_eq!(solver.a_ff.len(), 2);
        assert_eq!(solver.pressure_acc_f.len(), 2);
    }

    // ─── set_source_term_vde ────────────────────────────────────────────

    #[test]
    fn set_source_term_vde_matches_manual_formula_with_boundary() {
        let h = 1.0;
        let dt = 0.05;
        let dx = 0.3;
        let params = make_system_params(dt, h, dx, 0.0);
        let mut solver = make_solver(0.01, 0.5, 1e-9);
        solver.resize_scratch(1);

        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        for v in fluid.volume.iter_mut() {
            *v = dx.powi(3);
        }
        // Park the particle far outside the sampled cube so it has no fluid
        // neighbors within `h`: the "no neighbors" premise below. The source
        // term methods read neighbors from the fluid's own list, so it must
        // be rebuilt after moving.
        fluid.position[0] = Point3::new(10_000.0, 0.0, 0.0);
        fluid.solver_velocity_slots[0][0] = Vector3::new(1.0, 0.0, 0.0);
        fluid.volume[0] = 0.02;
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

        let boundary_pos = Point3::new(fluid.position[0].x + 0.2, 0.0, 0.0);
        let boundary_vol = 0.01;
        let boundary = SingleBoundary(vec![Entry {
            pos: boundary_pos,
            vol: boundary_vol,
        }]);

        solver.set_source_term_vde::<CubicBSpline3D>(&fluid, &boundary, &params);

        // The parked particle has no fluid neighbors, so only the boundary
        // term contributes. Manual formula:
        //   s_f = -dt * V_b * (v_i - v_b) . grad W(b - x_i)
        let r_vec = vector(&boundary_pos, &fluid.position[0]);
        let expected = -dt
            * boundary_vol
            * (fluid.solver_velocity_slots[0][0] - Vector3::zeros())
                .dot(&CubicBSpline3D::kernel_gradient(&r_vec, h));
        assert!((solver.s_f[0] - expected).abs() < 1e-9);
        // The particle moves straight towards the boundary -> non-degenerate.
        assert!(expected.abs() > 1e-12);
    }

    #[test]
    fn set_source_term_vde_matches_manual_formula_for_fluid_neighbors() {
        let h = 1.0;
        let dt = 0.05;
        let params = make_system_params(dt, h, 0.3, 0.0);
        let mut solver = make_solver(0.01, 0.5, 1e-9);

        let mut fluid = with_solver_slots(fluid_with_at_least(2));
        fluid.position[0] = Point3::new(0.0, 0.0, 0.0);
        fluid.position[1] = Point3::new(0.3, 0.0, 0.0);
        fluid.solver_velocity_slots[0][0] = Vector3::new(1.0, 0.0, 0.0);
        fluid.solver_velocity_slots[0][1] = Vector3::new(-1.0, 0.0, 0.0);
        fluid.volume[0] = 0.02;
        fluid.volume[1] = 0.02;
        solver.resize_scratch(fluid.len());

        // Production reads the fluid's own neighbor list, so the list built
        // here must be assigned to it.
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);
        let boundary: VolumeMapBoundary = VolumeMapBoundary::default();

        solver.set_source_term_vde::<CubicBSpline3D>(&fluid, &boundary, &params);

        let mut expected = 0.0;
        for &j in fluid.neighbor_list.get_neighbors(0) {
            let r_vec = vector(&fluid.position[j], &fluid.position[0]);
            expected -= dt
                * fluid.volume[j]
                * (fluid.solver_velocity_slots[0][0] - fluid.solver_velocity_slots[0][j])
                    .dot(&CubicBSpline3D::kernel_gradient(&r_vec, h));
        }
        assert!((solver.s_f[0] - expected).abs() < 1e-9);
    }

    // ─── set_source_term_vp ─────────────────────────────────────────────

    #[test]
    fn set_source_term_vp_includes_the_volume_deviation_term() {
        let h = 1.0;
        let dt = 0.05;
        let dx = 0.3;
        let params = make_system_params(dt, h, dx, 0.0);
        let mut solver = make_solver(0.01, 0.5, 1e-9);

        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        for v in fluid.volume.iter_mut() {
            *v = dx.powi(3);
        }
        fluid.position[0] = Point3::origin();
        fluid.solver_velocity_slots[0][0] = Vector3::zeros();
        fluid.volume[0] = dx.powi(3) * 0.5; // compressed
        solver.resize_scratch(fluid.len());
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

        let boundary: VolumeMapBoundary = VolumeMapBoundary::default();

        solver.set_source_term_vp::<CubicBSpline3D>(&fluid, &boundary, &params, false);

        // The particle sits at the cube's center, so it does have background
        // neighbors -- but every predicted velocity (its own included) is
        // zero, so the divergence part vanishes and only the volume-deviation
        // term remains. `rest_volume` is set by `Fluid::add_samples` from the
        // sampling spacing (0.5), not from `dx`.
        let expected = 1.0 - fluid.rest_volume[0] / fluid.volume[0];
        assert!((solver.s_f[0] - expected).abs() < 1e-9);
    }

    #[test]
    fn set_source_term_vp_with_pred_positions_uses_position_pred() {
        let h = 1.0;
        let dt = 0.05;
        let dx = 0.3;
        let params = make_system_params(dt, h, dx, 0.0);
        let mut solver = make_solver(0.01, 0.5, 1e-9);

        let mut fluid = with_solver_slots(fluid_with_at_least(2));
        // Real positions far apart (not neighbors); predicted positions close.
        fluid.position[0] = Point3::new(0.0, 0.0, 0.0);
        fluid.position[1] = Point3::new(1000.0, 0.0, 0.0);
        fluid.solver_position_slots[0][0] = Point3::new(0.0, 0.0, 0.0);
        fluid.solver_position_slots[0][1] = Point3::new(0.3, 0.0, 0.0);
        fluid.solver_velocity_slots[0][0] = Vector3::new(1.0, 0.0, 0.0);
        fluid.solver_velocity_slots[0][1] = Vector3::new(0.0, 0.0, 0.0);
        fluid.volume[0] = dx.powi(3);
        fluid.volume[1] = dx.powi(3);
        // rest_volume == volume for the two particles: the volume-deviation
        // term vanishes, so any nonzero source term must come from the
        // divergence evaluated at the PREDICTED positions.
        fluid.rest_volume[0] = dx.powi(3);
        fluid.rest_volume[1] = dx.powi(3);
        solver.resize_scratch(fluid.len());

        // With `with_pred_positions == true` production pairs the fluid's
        // own neighbor list with the predicted positions, so the list must
        // be built from the predicted slot. A list built from the real
        // positions (1000 apart) would be empty.
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.solver_position_slots[0], h);
        assert!(!fluid.neighbor_list.get_neighbors(0).is_empty());
        let boundary: VolumeMapBoundary = VolumeMapBoundary::default();

        solver.set_source_term_vp::<CubicBSpline3D>(&fluid, &boundary, &params, true);

        // Manual formula over the predicted-position neighbor list. The
        // background samples' slots sit exactly at particle 0's predicted
        // position (origin), where the kernel gradient -- and their volume
        // -- is zero, so only particle 1 effectively contributes.
        let mut expected = 1.0 - fluid.rest_volume[0] / fluid.volume[0];
        for &j in fluid.neighbor_list.get_neighbors(0) {
            let r_vec = vector(
                &fluid.solver_position_slots[0][j],
                &fluid.solver_position_slots[0][0],
            );
            expected -= dt
                * fluid.volume[j]
                * (fluid.solver_velocity_slots[0][0] - fluid.solver_velocity_slots[0][j])
                    .dot(&CubicBSpline3D::kernel_gradient(&r_vec, h));
        }
        assert!((solver.s_f[0] - expected).abs() < 1e-9);
        assert!(expected.abs() > 1e-9);
    }

    // ─── set_diagonal_element ───────────────────────────────────────────

    #[test]
    fn set_diagonal_element_is_zero_for_an_isolated_particle() {
        let h = 1.0;
        let dt = 0.05;
        let dx = 0.3;
        let params = make_system_params(dt, h, dx, 0.0);
        let mut solver = make_solver(0.01, 0.5, 1e-9);

        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        for v in fluid.volume.iter_mut() {
            *v = dx.powi(3);
        }
        // Park the particle far outside the sampled cube: with no fluid
        // neighbors within `h` both kernel sums stay empty and the diagonal
        // element is exactly zero. The neighbor list must be rebuilt from
        // the moved positions.
        fluid.position[0] = Point3::new(10_000.0, 0.0, 0.0);
        fluid.volume[0] = dx.powi(3);
        fluid.mass[0] = 0.5;
        solver.resize_scratch(fluid.len());
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

        let boundary: VolumeMapBoundary = VolumeMapBoundary::default();

        solver.set_diagonal_element::<CubicBSpline3D>(&mut fluid, &boundary, &params, false);

        assert_eq!(solver.a_ff[0], 0.0);
    }

    #[test]
    fn set_diagonal_element_matches_manual_formula_with_a_boundary_neighbor() {
        let h = 1.0;
        let dt = 0.05;
        let dx = 0.3;
        let weighting = 0.5;
        let params = make_system_params(dt, h, dx, weighting);
        let mut solver = make_solver(0.01, 0.5, 1e-9);

        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        for v in fluid.volume.iter_mut() {
            *v = dx.powi(3);
        }
        // Park the particle outside the cube: no fluid neighbors, so only
        // the single mock boundary sample below contributes to the diagonal
        // element. Rebuild the list from the positions production reads.
        fluid.position[0] = Point3::new(10_000.0, 0.0, 0.0);
        fluid.volume[0] = dx.powi(3);
        fluid.mass[0] = 0.5;
        solver.resize_scratch(fluid.len());
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

        let boundary_pos = Point3::new(fluid.position[0].x + 0.2, 0.0, 0.0);
        let boundary_vol = 0.01;
        let boundary = SingleBoundary(vec![Entry {
            pos: boundary_pos,
            vol: boundary_vol,
        }]);

        solver.set_diagonal_element::<CubicBSpline3D>(&mut fluid, &boundary, &params, false);

        let r_vec = vector(&boundary_pos, &fluid.position[0]);
        let sum_boundary = boundary_vol * CubicBSpline3D::kernel_gradient(&r_vec, h);
        let c_f = -fluid.volume[0] / fluid.mass[0] * (2.0 * weighting * sum_boundary);
        let expected = dt.powi(2) * c_f.dot(&sum_boundary);

        assert!((solver.a_ff[0] - expected).abs() < 1e-9);
        assert!(
            solver.a_ff[0] <= 0.0,
            "a_ff must be non-positive: {}",
            solver.a_ff[0]
        );
    }

    // ─── initialize ─────────────────────────────────────────────────────

    #[test]
    fn initialize_sets_zero_pressure_when_diagonal_is_near_zero() {
        let mut solver = make_solver(0.01, 0.5, 1e-6);
        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        solver.resize_scratch(fluid.len()); // fixed: was resize_scratch(1)
        solver.s_f[0] = -5.0;
        solver.a_ff[0] = 0.0; // within [-min_diag, min_diag]

        solver.initialize(&mut fluid, true);

        assert_eq!(fluid.pressure[0], 0.0);
    }

    #[test]
    fn initialize_clamps_negative_pressure_to_zero_when_clamp_pressure_is_true() {
        let mut solver = make_solver(0.01, 0.5, 1e-9);
        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        solver.resize_scratch(fluid.len()); // fixed: was resize_scratch(1)
        solver.s_f[0] = 1.0;
        solver.a_ff[0] = -2.0;

        solver.initialize(&mut fluid, true);

        assert_eq!(fluid.pressure[0], 0.0);
    }

    #[test]
    fn initialize_allows_negative_pressure_when_clamp_pressure_is_false() {
        let mut solver = make_solver(0.01, 0.5, 1e-9);
        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        solver.resize_scratch(fluid.len()); // fixed: was resize_scratch(1)
        solver.s_f[0] = 1.0;
        solver.a_ff[0] = -2.0;

        solver.initialize(&mut fluid, false);

        let expected = solver.relaxation_factor * solver.s_f[0] / solver.a_ff[0];
        assert!((fluid.pressure[0] - expected).abs() < 1e-9);
        assert!(fluid.pressure[0] < 0.0);
    }

    #[test]
    fn initialize_matches_manual_formula_when_positive() {
        let mut solver = make_solver(0.01, 0.5, 1e-9);
        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        solver.resize_scratch(fluid.len()); // fixed: was resize_scratch(1)
        solver.s_f[0] = -1.0;
        solver.a_ff[0] = -2.0;

        solver.initialize(&mut fluid, true);

        let expected = solver.relaxation_factor * solver.s_f[0] / solver.a_ff[0];
        assert!(expected > 0.0);
        assert!((fluid.pressure[0] - expected).abs() < 1e-9);
    }

    // ─── converged ──────────────────────────────────────────────────────
    // `converged` answers "the solver may stop now";
    // `resolve_pressure_globally` runs its loop body while `!converged(...)`
    // with `solver_iteration` counting the sweeps already completed.
    // NOTE: the strict `>` comparisons below mean `AfterIteration(n)` stops
    // after n+1 sweeps and `min_solver_iterations = 2` enforces three sweeps
    // -- an off-by-one relative to the names, kept as production behaves
    // here and flagged in the test report.

    #[test]
    fn converged_after_iteration_permits_stopping_only_past_the_bound() {
        // Anywhere up to and including the bound -> keep solving.
        for iteration in 0..=3 {
            assert!(!IISPH::converged(
                0.0,
                &TerminationCondition::AfterIteration(3),
                iteration,
            ));
        }
        // Strictly past the bound -> stop.
        assert!(IISPH::converged(
            0.0,
            &TerminationCondition::AfterIteration(3),
            4,
        ));
        // AfterIteration(0) hence still performs one sweep.
        assert!(!IISPH::converged(
            0.0,
            &TerminationCondition::AfterIteration(0),
            0,
        ));
        assert!(IISPH::converged(
            0.0,
            &TerminationCondition::AfterIteration(0),
            1,
        ));
    }

    #[test]
    fn converged_target_density_error_enforces_a_minimum_number_of_sweeps() {
        // Below the minimum the error value is ignored: solving continues
        // even with an already-tiny predicted error.
        for iteration in 0..=2 {
            assert!(!IISPH::converged(
                0.0,
                &TerminationCondition::TargetDensityError(1.0),
                iteration,
            ));
        }
    }

    #[test]
    fn converged_target_density_error_stops_once_below_target_past_the_minimum() {
        // Error still above the target -> keep solving.
        assert!(!IISPH::converged(
            2.0,
            &TerminationCondition::TargetDensityError(1.0),
            3,
        ));
        // Below the target and past the minimum -> stop.
        assert!(IISPH::converged(
            0.5, // below target
            &TerminationCondition::TargetDensityError(1.0),
            3,
        ));
        // The absolute cap (5000) stops the solver even if the target is
        // never reached.
        assert!(IISPH::converged(
            1.0,
            &TerminationCondition::TargetDensityError(1.0),
            5000,
        ));
    }
}
