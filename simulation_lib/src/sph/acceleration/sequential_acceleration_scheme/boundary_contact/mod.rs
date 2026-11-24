//! Boundary contact solver module
mod boundary_contact_lcp_solver;

use serde::Deserialize;

use crate::{
    lcp_solver::LcpSolverVariant,
    sph::{
        CurrentSystemProperties, SystemParameters, acceleration::SolverMeasurementInfo,
        boundary_handling::BoundaryHandling, kernel::KernelFn, setup::input::Parameters,
    },
};
pub use boundary_contact_lcp_solver::BoundaryContactLcpSolver;

#[derive(Debug, Clone, Copy, Deserialize)]
pub enum BoundaryContactSolverVariant {
    BoundaryContactLcpSolver,
}

pub trait BoundaryContactSolver: Send + Sync + Clone {
    fn new(params: &Parameters) -> Self;

    // Selects the LCP solver variant. Solvers without an LCP solve ignore it.
    fn set_lcp_solver(&mut self, _variant: LcpSolverVariant) {}

    /// Compute and set all accelerations and set it as fluid samples'
    /// accelerations. This includes non-pressure accelerations
    /// (gravity, viscosity), as well as pressure acceleration
    /// and rigid contact handling.
    fn set_acceleration<K: KernelFn>(
        &mut self,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
        properties: &mut CurrentSystemProperties,
    );

    /// Return solver-specific measurement data
    fn measurement_info(&self) -> SolverMeasurementInfo {
        SolverMeasurementInfo::default()
    }
}
