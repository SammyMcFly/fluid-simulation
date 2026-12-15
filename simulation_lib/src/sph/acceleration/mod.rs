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
    fn set_lcp_solver(&mut self, _variant: LcpSolverVariant) {}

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
