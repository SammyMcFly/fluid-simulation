//! Optional capability traits a boundary handling (or a single boundary
//! object) may implement, probed via `BoundaryHandling`/`Boundary` rather
//! than being structural requirements.
//!
//! Absent capabilities are *not* errors: consumers skip them (e.g. the
//! sensor-plane quantities are not offered), and impossible configurations
//! are rejected at setup. This is the "capability model" laid out in
//! `boundary-handling-capability-model.md`.
//!
//! Capability hierarchy, compiler-enforced via supertraits: rigid-rigid
//! contact presupposes moving bodies, and contact diagnostics presuppose a
//! solvable contact problem —
//!
//! [`RigidBodyMotionHandling`] ← [`RigidContactProtocol`] ←
//! [`ContactInspectable`] — while [`SignedDistanceQueryable`] is
//! deliberately orthogonal to that chain (an implicit distance field
//! neither presupposes nor implies moving bodies).

use nalgebra::{Point3, Vector3};

use crate::sph::boundary_handling::{
    ContactLcpMerit, ContactLcpResiduals, ContactLcpVariables, RigidBodyMotionHandling,
};
use crate::utilities::discretization::EvaluationError;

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
/// bound on [`RigidContactProtocol`].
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
