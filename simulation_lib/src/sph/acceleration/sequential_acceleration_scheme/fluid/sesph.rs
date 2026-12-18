//! State equation SPH (SESPH) or weakly compressible SPH (WCSPH) pressure solver
#[cfg(feature = "parallel")]
use rayon::iter::IndexedParallelIterator;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

use crate::iteration::FeatureIterMut;
use crate::sph::CurrentSystemProperties;
use crate::sph::SystemParameters;
use crate::sph::acceleration::helpers::gravity::add_gravity_acceleration;
use crate::sph::acceleration::helpers::reset_acceleration;
use crate::sph::acceleration::helpers::sph_pressure_acceleration::add_pressure_acceleration;
use crate::sph::acceleration::helpers::sph_viscosity_acceleration::add_viscosity_acceleration;
use crate::sph::acceleration::sequential_acceleration_scheme::fluid::FluidSolver;
use crate::sph::boundary_handling::BoundaryHandling;
use crate::sph::fluid::Fluid;
use crate::sph::kernel::KernelFn;
use crate::sph::setup::input::Parameters;

#[derive(Clone)]
pub struct SESPH {
    stiffness: f64,
}

impl FluidSolver for SESPH {
    fn new(params: &Parameters) -> Self {
        Self {
            stiffness: params.stiffness,
        }
    }

    // Calculate and update pressure for all particles for the current point in time.
    ///
    /// Function uses a state equation to calculate the pressure locally.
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
        // calculate pressure
        {
            fluid
                .pressure
                .feature_iter_mut()
                .enumerate()
                .for_each(|(id, id_pressure)| {
                    // select density
                    let id_volume = fluid.volume[id];
                    // calc pressure with state equation
                    *id_pressure =
                        self.stiffness * f64::max(fluid.rest_volume[id] / id_volume - 1., 0.);
                    // #[cfg(feature = "logging")]
                    // tracing::debug!("pressure: {}", pressure);
                });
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

    // `measurement_info` stays at the trait default (all-zero): the state
    // equation is not iterative and its `stiffness` is configuration, echoed
    // into measurements by `MeasurementParameters` instead of per-step
    // diagnostics.
}
