//! State equation SPH (SESPH) or weakly compressible SPH (WCSPH) pressure solver
use crate::iteration::zip_enumerate_mut;
use crate::sph::CurrentSystemProperties;
use crate::sph::SystemParameters;
use crate::sph::boundary_handling::BoundaryHandling;
use crate::sph::fluid::Fluid;
use crate::sph::kernel::KernelFn;
use crate::sph::pressure_solver::add_pressure_acceleration;
use crate::sph::pressure_solver::{PressureSolver, SolverMeasurementInfo};
use crate::sph::setup::input::Parameters;

#[derive(Clone)]
pub struct SESPH {
    stiffness: f64,
}

impl PressureSolver for SESPH {
    fn new(params: &Parameters) -> Self {
        Self {
            stiffness: params.stiffness,
        }
    }

    // Calculate and update pressure for all particles for the current point in time.
    ///
    /// Function uses a state equation to calculate the pressure locally.
    fn solve_and_add_acceleration<K: KernelFn>(
        &mut self,
        fluid: &mut Fluid,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
        _properties: &mut CurrentSystemProperties,
    ) {
        {
            zip_enumerate_mut!(
                mut [fluid.pressure],
                ref [
                    volume = fluid.volume,
                    rest_volume = fluid.rest_volume,
                ],
                |id, id_pressure| {
                    // select density
                    let id_volume = volume[id];
                    // calc pressure with state equation
                    *id_pressure = self.stiffness
                        * f64::max(rest_volume[id] / id_volume - 1., 0.);
                    // #[cfg(feature = "logging")]
                    // tracing::debug!("pressure: {}", pressure);
                }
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
        for force in forces_onto_boundary {
            boundary.add_force(&force);
        }
    }

    fn measurement_info(&self) -> SolverMeasurementInfo {
        SolverMeasurementInfo {
            stiffness: self.stiffness,
            ..Default::default()
        }
    }
}
