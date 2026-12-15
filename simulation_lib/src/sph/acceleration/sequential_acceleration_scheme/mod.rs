//! Sequential acceleration scheme module
pub mod boundary_contact;
pub mod fluid;

use crate::{
    lcp_solver::LcpSolverVariant,
    sph::{
        CurrentSystemProperties, SystemParameters,
        acceleration::{
            AccelerationScheme, SolverMeasurementInfo,
            sequential_acceleration_scheme::{
                boundary_contact::BoundaryContactSolver, fluid::FluidSolver,
            },
        },
        boundary_handling::BoundaryHandling,
        fluid::Fluid,
        kernel::KernelFn,
        setup::input::Parameters,
    },
};

#[derive(Debug, Default, Clone)]
pub struct SequentialAccelerationScheme<F: FluidSolver, C: BoundaryContactSolver> {
    fluid_solver: F,
    boundary_contact_solver: C,
}

impl<F: FluidSolver, C: BoundaryContactSolver> AccelerationScheme
    for SequentialAccelerationScheme<F, C>
{
    fn new(params: &Parameters) -> Self {
        Self {
            fluid_solver: F::new(params),
            boundary_contact_solver: C::new(params),
        }
    }

    fn position_slots() -> usize {
        F::position_slots()
    }
    fn velocity_slots() -> usize {
        F::velocity_slots()
    }
    fn acceleration_slots() -> usize {
        F::acceleration_slots()
    }
    fn manages_own_integration() -> bool {
        F::manages_own_integration()
    }
    fn supports_dynamic_boundaries() -> bool {
        F::supports_dynamic_boundaries()
    }

    /// Whether the scheme solves rigid-rigid contact is a property of
    /// its boundary contact stage `C`, not of its fluid solver `F`.
    fn solves_rigid_contact() -> bool {
        C::solves_rigid_contact()
    }

    /// Selects the LCP solver variant. Solvers without an LCP solve ignore it.
    fn set_lcp_solver(&mut self, variant: LcpSolverVariant) {
        self.fluid_solver.set_lcp_solver(variant);
        self.boundary_contact_solver.set_lcp_solver(variant);
    }

    /// Compute and set all accelerations.
    fn set_acceleration<K: KernelFn>(
        &mut self,
        fluid: &mut Fluid,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
        properties: &mut CurrentSystemProperties,
    ) {
        self.fluid_solver
            .set_acceleration::<K>(fluid, boundary, params, properties);
        self.boundary_contact_solver
            .set_acceleration::<K>(boundary, params, properties);
    }

    /// Return solver-specific measurement data
    fn measurement_info(&self) -> SolverMeasurementInfo {
        self.fluid_solver.measurement_info()
        // todo
    }
}
