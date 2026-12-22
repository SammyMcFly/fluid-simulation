//! Acceleration scheme module
pub mod helpers;
mod mononlithic_lcpsph;
pub mod sequential_acceleration_scheme;

use serde::Deserialize;

use crate::lcp_solver::LcpSolverVariant;
use crate::sph::CurrentSystemProperties;
use crate::sph::SystemParameters;
use crate::sph::acceleration::sequential_acceleration_scheme::boundary_contact::BoundaryContactSolverVariant;
use crate::sph::acceleration::sequential_acceleration_scheme::fluid::FluidSolverVariant;
use crate::sph::boundary_handling::BoundaryHandling;
use crate::sph::fluid::Fluid;
use crate::sph::kernel::KernelFn;
use crate::sph::setup::input::Parameters;
pub use mononlithic_lcpsph::MonolithicLCPSPH;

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

/// Whether this scheme structurally solves rigid-rigid contact.
///
/// Not in itself a boundary requirement: contact pairs always involve
/// at least one dynamic boundary (the broad phase skips static-static
/// pairs), so `SystemConstructor::new` derives the actual pairing
/// requirement from this declaration: a contact-solving scheme paired
/// with a scene that defines dynamic boundaries needs the handling's
/// `BoundaryFeature::RigidContact` capability. On scenes without
/// dynamic boundaries, the same scheme runs against a handling lacking
/// that capability, with the contact side degrading to an empty one.
/// Defaults to `false`; override to `true` for solvers with a
/// rigid-rigid contact stage.
const SOLVES_RIGID_CONTACT: bool = false;

#[derive(Debug, Clone, Copy, Deserialize)]
pub enum AccelerationSchemeVariant {
    Sequential {
        fluid_solver: FluidSolverVariant,
        boundary_contact_solver: BoundaryContactSolverVariant,
    },
    MonolithicLCPSPH,
}

impl std::fmt::Display for AccelerationSchemeVariant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            // The nested stage names are part of the string so that merged
            // sweep data distinguishes sequential sub-variants:
            // `Sequential(LCPSPH, BoundaryContactLcpSolver)`.
            Self::Sequential {
                fluid_solver,
                boundary_contact_solver,
            } => write!(f, "Sequential({fluid_solver}, {boundary_contact_solver})"),
            Self::MonolithicLCPSPH => write!(f, "MonolithicLCPSPH"),
        }
    }
}

pub trait AccelerationScheme: Send + Sync + Clone {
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

    /// Whether this scheme structurally solves rigid-rigid contact —
    /// see `SOLVES_RIGID_CONTACT` for the scene-dependent pairing
    /// semantics derived from this declaration.
    fn solves_rigid_contact() -> bool {
        SOLVES_RIGID_CONTACT
    }

    /// Selects the LCP solver variant. Solvers without an LCP solve ignore it.
    fn set_fluid_lcp_solver(&mut self, _variant: LcpSolverVariant) {}
    fn set_contact_ncp_solver(&mut self, _variant: LcpSolverVariant) {}

    /// Compute and set all accelerations.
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

/// Solver diagnostics of the most recent solve, surfaced into
/// [`Measurement`](crate::measurement::Measurement) rows.
///
/// Static configuration (stiffness, relaxation factor, targets, ...) is no
/// longer reported by the solvers — it is echoed verbatim from the parameter
/// file via [`MeasurementParameters`](crate::measurement::MeasurementParameters)
/// and therefore available for *every* scheme, not just the ones that happen
/// to store the value. Only quantities that genuinely change per time step
/// live here.
#[derive(Debug, Clone, Default)]
pub struct SolverMeasurementInfo {
    /// Total number of solver iterations of the last solve. For the
    /// monolithic scheme this is the shared count of the coupled fluid +
    /// contact loop; for sequential schemes it is the sum of both stages.
    pub total_solver_iterations: u32,
    /// Iterations spent on the fluid pressure solve.
    pub fluid_solver_iterations: u32,
    /// Iterations spent on the rigid-body contact solve.
    pub rigid_body_contact_solver_iterations: u32,
    /// Final volume-error merit of the fluid pressure solve, in percent of a
    /// fluid sample's rest volume (LCP family) resp. a density residual
    /// (IISPH family) — directly comparable against
    /// [`MeasurementParameters::target_fluid_volume_error`].
    pub fluid_predicted_volume_error: f64,
    /// Final volume-error merit of the rigid-body contact solve, in percent
    /// of a fluid sample's rest volume — directly comparable against
    /// [`MeasurementParameters::target_contact_volume_error`].
    pub contact_volume_error: f64,
    /// Final friction merit of the rigid-body contact solve, in units of
    /// velocity — directly comparable against
    /// [`MeasurementParameters::target_contact_friction_error`].
    pub contact_friction_error: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sph::acceleration::sequential_acceleration_scheme::SequentialAccelerationScheme;
    use crate::sph::acceleration::sequential_acceleration_scheme::boundary_contact::BoundaryContactLcpSolver;
    use crate::sph::acceleration::sequential_acceleration_scheme::boundary_contact::BoundaryContactSolver;
    use crate::sph::acceleration::sequential_acceleration_scheme::fluid::LCPSPH;

    /// The declarations behind the setup-time pairing gate in
    /// `SystemConstructor::new`: exactly the schemes with a rigid-rigid
    /// contact stage declare `solves_rigid_contact()`. The default in
    /// the other direction (no declaration ⇒ `false`) is exercised by
    /// every fluid solver, none of which carries a contact stage.
    #[test]
    fn contact_solving_schemes_declares_solves_rigid_contact() {
        assert!(MonolithicLCPSPH::solves_rigid_contact());
        assert!(BoundaryContactLcpSolver::solves_rigid_contact());
        // The sequential scheme inherits the declaration from its
        // boundary contact stage, not from its fluid solver.
        assert!(<SequentialAccelerationScheme<
            LCPSPH,
            BoundaryContactLcpSolver,
        >>::solves_rigid_contact());
    }
}
