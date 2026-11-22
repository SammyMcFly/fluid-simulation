//! Pressure solver algorithm module
pub mod helpers;
mod iisph;
mod iisph_optimized_source_term;
mod lcpsph;
mod sesph;
mod sesph_with_splitting;

pub use iisph::IISPH;
pub use iisph_optimized_source_term::IISPHwOST;
pub use lcpsph::LCPSPH;
pub use sesph::SESPH;
pub use sesph_with_splitting::SESPHwSplitting;

use crate::lcp_solver::LcpSolverVariant;
use crate::sph::CurrentSystemProperties;
use crate::sph::SystemParameters;
use crate::sph::boundary_handling::BoundaryHandling;
use crate::sph::fluid::Fluid;
use crate::sph::kernel::KernelFn;
use crate::sph::setup::input::Parameters;

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub enum PressureSolverVariant {
    SESPH,
    SESPHwSplitting,
    IISPH,
    IISPHwOST,
    LCPSPH,
}

pub trait AccelerationScheme: Send + Sync + Clone {
    /// Number of `Fluid::solver_position_slots` this solver requires.
    const POSITION_SLOTS: usize = 0;
    /// Number of `Fluid::solver_velocity_slots` this solver requires.
    const VELOCITY_SLOTS: usize = 0;
    /// Number of `Fluid::solver_velocity_slots` this solver requires.
    const ACCELERATION_SLOTS: usize = 0;

    /// Whether this solver stages its final result into `Fluid`'s generic
    /// `solver_position_slots`/`solver_velocity_slots` for a paired
    /// `IntegrationScheme` to commit (via `COMMITS_SOLVER_PREDICTION`),
    /// rather than only ever writing `fluid.acceleration`. Checked in
    /// `SystemConstructor::new`.
    const MANAGES_OWN_INTEGRATION: bool = false;

    /// Whether this solver correctly supports two-way coupling with
    /// *dynamic* (rigid-body) boundaries.
    ///
    /// Defaults to `true`; override to `false` for solvers with this
    /// limitation. Checked in `SystemConstructor::new`, which refuses to
    /// build a system pairing such a solver with a scene that defines at
    /// least one dynamic boundary.
    const SUPPORTS_DYNAMIC_BOUNDARIES: bool = true;

    fn new(params: &Parameters) -> Self;

    /// Selects the LCP solver variant. Solvers without an LCP solve ignore it.
    fn set_lcp_solver(&mut self, _variant: LcpSolverVariant) {}

    /// Compute acceleration and add it to fluid samples' and boundaries'
    /// accelerations. This includes non-pressure accelerations
    /// (gravity, viscosity), as well as pressure acceleration
    /// and rigid contact handling.
    fn set_acceleration<K: KernelFn>(
        &mut self,
        fluid: &mut Fluid,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
        properties: &mut CurrentSystemProperties,
    );

    /// Return solver-specific measurement data
    fn measurement_info(&self) -> SolverMeasurementInfo {
        SolverMeasurementInfo::default()
    }
}

#[derive(Debug, Clone, Default)]
pub struct SolverMeasurementInfo {
    pub stiffness: f64,
    /// Target density error in percent of the rest density, not a fraction.
    pub target_density_error: f64,
    pub solver_iterations: u32,
    pub relaxation_factor: f64,
    /// Predicted density error in percent of the rest density, not a fraction.
    pub predicted_density_error: f64,
}
