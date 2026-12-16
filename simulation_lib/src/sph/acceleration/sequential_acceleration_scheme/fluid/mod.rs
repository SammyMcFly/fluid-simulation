mod iisph;
mod iisph_optimized_source_term;
mod lcpsph;
mod sesph;
mod sesph_with_splitting;

use serde::Deserialize;

pub use iisph::{IISPH, TerminationCondition};
pub use iisph_optimized_source_term::IISPHwOST;
pub use lcpsph::LCPSPH;
pub use sesph::SESPH;
pub use sesph_with_splitting::SESPHwSplitting;

use crate::{
    lcp_solver::LcpSolverVariant,
    sph::{
        CurrentSystemProperties, SystemParameters, acceleration::SolverMeasurementInfo,
        boundary_handling::BoundaryHandling, fluid::Fluid, kernel::KernelFn,
        setup::input::Parameters,
    },
};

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

#[derive(Debug, Clone, Copy, Deserialize)]
pub enum FluidSolverVariant {
    SESPH,
    SESPHwSplitting,
    IISPH,
    IISPHwOST,
    LCPSPH,
}

impl std::fmt::Display for FluidSolverVariant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Variant names match the `fluid_solver` TOML key verbatim.
        match self {
            Self::SESPH => write!(f, "SESPH"),
            Self::SESPHwSplitting => write!(f, "SESPHwSplitting"),
            Self::IISPH => write!(f, "IISPH"),
            Self::IISPHwOST => write!(f, "IISPHwOST"),
            Self::LCPSPH => write!(f, "LCPSPH"),
        }
    }
}

pub trait FluidSolver: Send + Sync + Clone {
    fn new(params: &Parameters) -> Self;

    fn position_slots() -> usize {
        POSITION_SLOTS
    }
    fn velocity_slots() -> usize {
        VELOCITY_SLOTS
    }
    fn acceleration_slots() -> usize {
        ACCELERATION_SLOTS
    }
    fn manages_own_integration() -> bool {
        MANAGES_OWN_INTEGRATION
    }
    fn supports_dynamic_boundaries() -> bool {
        SUPPORTS_DYNAMIC_BOUNDARIES
    }

    // Selects the LCP solver variant. Solvers without an LCP solve ignore it.
    fn set_lcp_solver(&mut self, _variant: LcpSolverVariant) {}

    /// Compute and set all accelerations and set it as fluid samples'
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
