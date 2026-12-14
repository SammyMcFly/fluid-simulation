//! Optional capability traits a boundary handling (or a single boundary
//! object) may implement, probed via `BoundaryHandling`/`Boundary` rather
//! than being structural requirements.
//!
//! Absent capabilities are *not* errors: consumers skip them (e.g. the
//! sensor-plane quantities are not offered), and impossible configurations
//! are rejected at setup. This is the "capability model" laid out in
//! `boundary-handling-capability-model.md`.

use nalgebra::Point3;

use crate::utilities::discretization::EvaluationError;

/// Per-object signed-distance queries.
///
/// Optional capability of a single boundary object, probed via
/// [`crate::sph::boundary_handling::Boundary::sdf_query`]. Absent (`None`,
/// the default) means this boundary object has no notion of a signed
/// distance field — SDF-based sensor-plane quantities then simply do not
/// include it instead of panicking.
pub trait SignedDistanceQueryable: Send + Sync {
    fn signed_distance_at(&self, position: &Point3<f64>) -> Result<f64, EvaluationError>;

    fn signed_distance_gradient_norm_at(
        &self,
        position: &Point3<f64>,
    ) -> Result<f64, EvaluationError>;
}
