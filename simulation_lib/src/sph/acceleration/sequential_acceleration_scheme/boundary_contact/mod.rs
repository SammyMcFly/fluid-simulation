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

impl std::fmt::Display for BoundaryContactSolverVariant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Variant names match the `boundary_contact_solver` TOML key verbatim.
        match self {
            Self::BoundaryContactLcpSolver => write!(f, "BoundaryContactLcpSolver"),
        }
    }
}

pub trait BoundaryContactSolver: Send + Sync + Clone {
    fn new(params: &Parameters) -> Self;

    /// Whether this stage structurally solves rigid-rigid contact —
    /// the declaration sequential schemes pass on as
    /// [`AccelerationScheme::solves_rigid_contact`](crate::sph::acceleration::AccelerationScheme::solves_rigid_contact),
    /// from which `SystemConstructor::new` derives the scene-dependent
    /// pairing requirement at setup time. Defaults to `false`.
    const SOLVES_RIGID_CONTACT: bool = false;

    fn solves_rigid_contact() -> bool {
        Self::SOLVES_RIGID_CONTACT
    }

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
