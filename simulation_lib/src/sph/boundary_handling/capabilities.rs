//! Optional capability traits a boundary handling (or a single boundary
//! object) may implement, probed via `BoundaryHandling`/`Boundary` rather
//! than being structural requirements.
//!
//! Absent capabilities are *not* errors: consumers skip them (e.g. the
//! sensor-plane quantities are not offered), and impossible configurations
//! are rejected at setup.
//!
//! Capability hierarchy, compiler-enforced via supertraits: rigid-rigid
//! contact presupposes moving bodies, and contact diagnostics presuppose a
//! solvable contact problem —
//!
//! [`RigidBodyMotionHandling`] ← [`RigidBodyContactProtocol`] ←
//! [`ContactInspectable`] — while [`SignedDistanceQueryable`] is
//! deliberately orthogonal to that chain (an implicit distance field
//! neither presupposes nor implies moving bodies).
//!
//! Absence becomes *exact* (not merely tolerable) for the rigid-contact
//! chain through [`EmptyRigidContact`], the null object over an empty
//! contact problem: the setup gate guarantees scenes that cannot produce
//! contact pairs (fewer than two boundary bodies, or none dynamic) have
//! no rigid-rigid contact to solve. The monolithic scheme runs its
//! coupled solve against the stand-in there without any physics loss;
//! the sequential contact stage has no fluid half to keep alive and
//! simply skips itself.

use nalgebra::{Point3, Vector3};

use crate::sph::boundary_handling::{
    BoundaryCheckpoint, BoundaryConstructionError, ContactLcpMerit, ContactLcpResiduals,
    ContactLcpVariables, ForceOntoBoundary, RigidBodyMotionHandling,
};
use crate::sph::setup::input::DynamicBoundaryDef;
use crate::utilities::discretization::EvaluationError;
use crate::utilities::triangle_mesh::MeshContainer;

/// Features a boundary handling may provide. Single vocabulary used by
/// setup validation and the runtime capability report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryFeature {
    /// Construction of dynamic boundaries, two-way fluid-boundary coupling,
    /// integrated body motion, predicted velocities and checkpoints.
    RigidBodyMotion,
    /// Rigid-rigid frictional contact LCP protocol. Presupposes
    /// [`BoundaryFeature::RigidBodyMotion`] (supertrait-bound).
    RigidContact,
    /// Read-only contact queries for the sensor plane. Presupposes
    /// [`BoundaryFeature::RigidContact`] (supertrait-bound).
    ContactDiagnostics,
    /// Per-object signed distance evaluation.
    SignedDistanceQuery,
}

/// Solver protocol between `BoundaryContactLcpSolver`/`MonolithicLCPSPH`
/// and a boundary handling with a frozen-quadrature-cell rigid-rigid
/// contact model. Implemented ONLY by `VolumeMapBoundary`; not a
/// structural requirement of being a boundary handling (ex-
/// `ContactLcpResolvable`, minus the body-motion and diagnostics methods
/// that moved to [`RigidBodyMotionHandling`]/[`ContactInspectable`]).
///
/// The supertrait bound encodes that rigid contact presupposes moving
/// bodies: through a single acquired probe, the solver can also call every
/// motion method on the same object.
pub trait RigidBodyContactProtocol: RigidBodyMotionHandling + Send + Sync {
    /// Build contact cells and precompute their geometry and diagonals.
    /// Called once per time step, before the iterative solve.
    fn prepare_contact_lcp(&mut self, time_increment: f64);

    fn contact_count(&self) -> usize;

    /// Add the contact forces for the supplied iterate to the bodies'
    /// extra-force accumulators. Does NOT reset them.
    fn add_contact_forces(&mut self, variables: &ContactLcpVariables);

    /// Evaluate contact residuals using the bodies' current trial velocities.
    fn contact_residuals(&self, output: &mut ContactLcpResiduals);

    /// Calculate candidates from the supplied iterate and residuals.
    fn contact_jacobi_step(
        &self,
        variables: &ContactLcpVariables,
        residuals: &ContactLcpResiduals,
        friction_coefficient: f64,
        relaxation_factor: f64,
    ) -> ContactLcpVariables;

    /// Validate/project an extrapolated friction candidate using the
    /// pressure iterate from which the Jacobi candidate was computed.
    fn accept_contact_friction(
        &self,
        cell: usize,
        pressure: f64,
        candidate: Vector3<f64>,
        friction_coefficient: f64,
    ) -> Option<Vector3<f64>>;

    /// Return separate convergence measurements.
    fn contact_merit(
        &mut self,
        variables: &ContactLcpVariables,
        residuals: &ContactLcpResiduals,
        merits: &mut ContactLcpMerit,
        friction_coefficient: f64,
    );
}

/// Read-only contact queries for the sensor plane (debug tooling), a read
/// view on the live, *solvable* contact problem — hence the supertrait
/// bound on [`RigidBodyContactProtocol`].
pub trait ContactInspectable: RigidBodyContactProtocol + Send + Sync {
    /// Pointwise evaluation of the contact integrand of `ContactCell::build`
    /// (`s_a * s_b` with `s = CONTACT_SDF_SCALING * phi + h`), summed over
    /// all body pairs (skipping static-static).
    fn get_intersection_volume_density_at(&self, position: &Point3<f64>) -> f64;
    /// Maximum pressure over all contact cells whose bounds contain the
    /// position (0 if none).
    fn get_contact_cell_pressure_at(&self, position: &Point3<f64>) -> f64;
    /// Norm of the friction iterate of the containing contact cell with
    /// the largest pressure (0 if none).
    fn get_contact_cell_friction_norm_at(&self, position: &Point3<f64>) -> f64;
}

/// Per-object signed-distance queries.
///
/// Optional capability of a single boundary object, probed via
/// [`crate::sph::boundary_handling::Boundary::sdf_query`]. Absent (`None`,
/// the default) means this boundary object has no notion of a signed
/// distance field — SDF-based sensor-plane quantities then simply do not
/// include it instead of panicking.
pub trait SignedDistanceQueryable: Send + Sync {
    fn signed_distance_at(&self, position: &Point3<f64>) -> Result<f64, EvaluationError>;

    fn signed_distance_gradient_at(
        &self,
        position: &Point3<f64>,
    ) -> Result<Vector3<f64>, EvaluationError>;
}

/// Null object of the rigid-body capability chain: a
/// [`RigidBodyContactProtocol`] over an *empty* contact problem.
///
/// Contact-solving acceleration schemes acquire it as the stand-in when
/// a boundary handling has no `RigidBodyContactProtocol` probe: with
/// zero contact unknowns, the coupled solve degenerates to its fluid
/// half (`MonolithicLCPSPH`) or the contact stage skips itself
/// (`BoundaryContactLcpSolver`). That is exact rather than degraded in
/// every configuration the setup gate lets through: the rigid-contact
/// capability is only a *pairing requirement* for scenes that actually
/// define dynamic boundaries (contact pairs always involve at least one
/// dynamic body — the broad phase skips static-static pairs), so on
/// static-only scenes the stand-in represents precisely the contact
/// problem those scenes have: none. An absent probe on a scene *with*
/// dynamic bodies means `SystemConstructor::new` was bypassed; solvers
/// warn and stay on the stand-in rather than dropping the solve.
///
/// Deliberately not a
/// [`BoundaryHandling`](super::BoundaryHandling): it implements only the
/// capability traits, so it can never take the place of a real handling
/// and carries no obligations under the `supports`/probe coherence
/// model.
#[derive(Debug, Default, Clone, Copy)]
pub struct EmptyRigidContact;

impl RigidBodyMotionHandling for EmptyRigidContact {
    /// Only reachable by bypassing `SystemConstructor::new`: boundary
    /// construction goes through the real handling, never through this
    /// solver-internal stand-in.
    fn add_dynamic_boundary(
        &mut self,
        _mesh: &mut MeshContainer,
        _boundary: &DynamicBoundaryDef,
        _rest_density_grid_spacing: f64,
        _kernel_support_radius: f64,
        _discretizaton_cell_size: f64,
        _progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<(), BoundaryConstructionError> {
        unimplemented!("EmptyRigidContact only represents already-constructed scenes")
    }

    fn add_force(&mut self, _force: &ForceOntoBoundary) {}

    fn reset_extra_forces(&mut self) {}

    fn add_extra_force(&mut self, _force: &ForceOntoBoundary) {}

    fn commit_extra_force_and_torque_and_reset(&mut self) {}

    fn calculate_pred_velocities(&mut self, _time_increment: f64) {}

    fn step_forward_in_time(&mut self, _time_increment: f64) {}

    fn get_checkpoint(&self) -> BoundaryCheckpoint {
        // No moving bodies represented: every boundary handled by an
        // empty stand-in is static, and static boundaries contribute
        // `None` states.
        BoundaryCheckpoint::default()
    }

    fn restore_from_checkpoint(&mut self, state: &BoundaryCheckpoint) {
        debug_assert!(
            state.dynamic_states.iter().all(Option::is_none),
            "EmptyRigidContact asked to restore dynamic state it cannot represent"
        );
    }
}

impl RigidBodyContactProtocol for EmptyRigidContact {
    fn prepare_contact_lcp(&mut self, _time_increment: f64) {}

    fn contact_count(&self) -> usize {
        0
    }

    fn add_contact_forces(&mut self, _variables: &ContactLcpVariables) {}

    fn contact_residuals(&self, output: &mut ContactLcpResiduals) {
        // Honor the size invariant the real implementation asserts on:
        // zero cells => zero-length residual outputs, never stale data.
        output.volume_error.clear();
        output.tangential_velocity.clear();
    }

    fn contact_jacobi_step(
        &self,
        _variables: &ContactLcpVariables,
        _residuals: &ContactLcpResiduals,
        _friction_coefficient: f64,
        _relaxation_factor: f64,
    ) -> ContactLcpVariables {
        ContactLcpVariables::default()
    }

    fn accept_contact_friction(
        &self,
        _cell: usize,
        _pressure: f64,
        _candidate: Vector3<f64>,
        _friction_coefficient: f64,
    ) -> Option<Vector3<f64>> {
        // Only ever invoked per candidate contact cell (from inside
        // `NncgBlock::extrapolate` over the friction iterate), and there
        // are no cells here; a defensive reject for stray callers.
        None
    }

    fn contact_merit(
        &mut self,
        _variables: &ContactLcpVariables,
        _residuals: &ContactLcpResiduals,
        merits: &mut ContactLcpMerit,
        _friction_coefficient: f64,
    ) {
        // Zero, not stale: `converged()` evaluates these every round,
        // and a zero contact merit means "trivially satisfied".
        *merits = ContactLcpMerit::default();
    }
}
