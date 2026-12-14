//! Boundary handling module
mod capabilities;
mod rigid_body_motion;
mod static_sample_boundary;
mod volume_map_boundary;

use bincode::{Decode, Encode};
use nalgebra::{Matrix3, Point3, Vector3};
#[cfg(feature = "parallel")]
use rayon::iter::IndexedParallelIterator;
pub use capabilities::SignedDistanceQueryable;
pub use rigid_body_motion::{
    RigidBodyMotion, RigidBodyMotionCheckpoint, SerRigidBodyMotionCheckpoint,
};
use serde::{Deserialize, Serialize};
pub use static_sample_boundary::StaticSampleBoundary;
pub use volume_map_boundary::VolumeMapBoundary;

use crate::{
    neighbor_search::NeighborSearch,
    render_info::BoundaryVisualization,
    sph::{
        kernel::KernelFn,
        setup::input::{DynamicBoundaryDef, StaticBoundaryDef},
    },
    utilities::triangle_mesh::MeshContainer,
};

/// Errors that can occur while constructing a boundary
/// (`BoundaryHandling::add_static_boundary`/`add_dynamic_boundary`).
#[derive(Debug, thiserror::Error)]
pub enum BoundaryConstructionError {
    /// The mesh is not a closed, consistently oriented 2-manifold.
    #[error(
        "Mesh of boundary {boundary_id} is not closed/consistently oriented \
             ({open_edges} open and {bad_edges} non-manifold/inconsistent edges)."
    )]
    InvalidMesh {
        boundary_id: u32,
        open_edges: usize,
        bad_edges: usize,
    },
    /// parry3d rejected the mesh topology.
    #[error("Mesh of boundary {boundary_id} could not be built: {message}")]
    MeshBuild { boundary_id: u32, message: String },
    /// Construction was interrupted via the progress callback.
    #[error("Boundary construction was interrupted via the progress callback.")]
    Interrupted,
}

#[derive(Debug, Deserialize)]
pub enum BoundaryHandlingVariant {
    StaticSampleBoundary,
    VolumeMapBoundary,
}

pub trait BoundaryHandling:
    DynamicBoundaryHandling + ContactLcpResolvable + Send + Sync + Clone
{
    fn new() -> Self;

    fn is_empty(&self) -> bool;

    fn add_static_boundary(
        &mut self,
        mesh: &mut MeshContainer,
        boundary: &StaticBoundaryDef,
        rest_density_grid_spacing: f64,
        kernel_support_radius: f64,
        discretizaton_cell_size: f64,
        progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<(), BoundaryConstructionError>;

    fn add_dynamic_boundary(
        &mut self,
        mesh: &mut MeshContainer,
        boundary: &DynamicBoundaryDef,
        rest_density_grid_spacing: f64,
        kernel_support_radius: f64,
        discretizaton_cell_size: f64,
        progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<(), BoundaryConstructionError>;

    fn initialize<K: KernelFn>(
        &mut self,
        neighbor_search: &mut impl NeighborSearch,
        kernel_support_radius: f64,
        boundary_rest_volume_weighting: f64,
    );

    fn rebuild_neighbor_list<K: KernelFn>(
        &mut self,
        neighbor_search: &mut impl NeighborSearch,
        search_range: f64,
        positions: &[Point3<f64>],
        kernel_support_radius: f64,
    );

    fn iter(&self) -> impl Iterator<Item = &dyn Boundary> + '_;

    fn iter_mut(&mut self) -> impl Iterator<Item = &mut dyn Boundary> + '_;

    #[cfg(feature = "parallel")]
    fn feature_iter(&self) -> impl IndexedParallelIterator<Item = &dyn Boundary> + '_;

    #[cfg(not(feature = "parallel"))]
    fn feature_iter(&self) -> impl Iterator<Item = &dyn Boundary> + '_;

    #[cfg(feature = "parallel")]
    fn feature_iter_mut(&mut self) -> impl IndexedParallelIterator<Item = &mut dyn Boundary> + '_;

    #[cfg(not(feature = "parallel"))]
    fn feature_iter_mut(&mut self) -> impl Iterator<Item = &mut dyn Boundary> + '_;

    fn get_visualization(&self, selector: &BoundaryVisualization) -> BoundaryVisualization;
}

pub trait DynamicBoundaryHandling {
    fn add_force(&mut self, force: &ForceOntoBoundary);

    fn reset_extra_forces(&mut self);

    fn add_extra_force(&mut self, force: &ForceOntoBoundary);

    fn commit_extra_force_and_torque_and_reset(&mut self);

    fn step_forward_in_time(&mut self, time_increment: f64);

    fn get_fluid_depth(&self, fluid_volume: f64) -> f64;

    /// Captures the dynamic state of all boundaries for later restoration via
    /// [`Self::restore_from_checkpoint`].
    fn get_checkpoint(&self) -> BoundaryCheckpoint;

    /// Restores the dynamic state of all boundaries from a previously captured
    /// [`BoundaryCheckpointState`].
    ///
    /// The static geometry (sample count, mesh) must already match; this only
    /// overwrites position, velocity and rigid-body state. Also recomputes
    /// `position`/`velocity` from the restored rigid-body pose so both stay
    /// consistent.
    fn restore_from_checkpoint(&mut self, state: &BoundaryCheckpoint);
}

pub trait Boundary: Send + Sync {
    fn is_dynamic(&self) -> bool {
        self.center_of_mass().is_some()
    }

    fn center_of_mass(&self) -> Option<Point3<f64>>;

    /// Total body mass.
    fn mass(&self) -> Option<f64>;

    /// World-frame inverse inertia tensor at the current orientation.
    fn inv_inertia_world(&self) -> Option<Matrix3<f64>>;

    fn body_velocity_at(&self, position: &Point3<f64>) -> Vector3<f64>;

    fn calculate_predicted_velocities(&mut self, time_increment: f64);

    fn predicted_velocity(&self) -> Vector3<f64>;

    fn predicted_angular_velocity(&self) -> Vector3<f64>;

    fn add_force(&mut self, force: &ForceOntoBoundary);

    fn add_extra_force(&mut self, force: &ForceOntoBoundary);

    fn reset_extra_force(&mut self);

    fn max_surface_speed(&self) -> f64;

    fn get_neighbors(&self, id: usize, mode: RequestMode) -> &[usize];

    fn neighbor_position(&self, id: usize) -> &Point3<f64>;

    fn neighbor_velocity(&self, id: usize) -> &Vector3<f64>;

    fn neighbor_volume(&self, id: usize) -> f64;

    /// Gradienten G_f, ausgerichtet an `get_neighbors(id, RequestMode::Normal)`.
    fn neighbor_contribution_gradients(&self, id: usize) -> &[Vector3<f64>];

    /// Signed-distance queries, if this boundary object disposes over an
    /// implicit distance field. Absent (`None`, the default) means this
    /// object has no SDF — SDF-based sensor-plane quantities then skip it
    /// instead of panicking.
    fn sdf_query(&self) -> Option<&dyn SignedDistanceQueryable> {
        None
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub enum RequestMode {
    #[default]
    Normal,
    ViscosityAcceleration,
}

pub struct ForceOntoBoundary {
    pub id: usize,
    pub force: Vector3<f64>,
    pub force_location: Point3<f64>,
}

/// Contact unknowns for one solver iterate.
#[derive(Debug, Clone, Default)]
pub struct ContactLcpVariables {
    pub pressure: Vec<f64>,
    pub friction: Vec<Vector3<f64>>,
}

/// Residuals evaluated using the current fluid and contact forces.
#[derive(Debug, Clone, Default)]
pub struct ContactLcpResiduals {
    pub volume_error: Vec<f64>,
    pub tangential_velocity: Vec<Vector3<f64>>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ContactLcpMerit {
    pub pressure: f64,
    pub friction: f64,
}

pub trait ContactLcpResolvable: Send + Sync {
    /// Build contact cells and precompute their geometry and diagonals.
    /// Called once per time step, before the iterative solve.
    fn prepare_contact_lcp(&mut self, time_increment: f64);

    fn contact_count(&self) -> usize;

    /// Add the contact forces for the supplied iterate to the bodies'
    /// extra-force accumulators. Does NOT reset them.
    fn add_contact_forces(&mut self, variables: &ContactLcpVariables);

    fn calculate_pred_velocities(&mut self, time_increment: f64);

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

    fn get_intersection_volume_density_at(&self, position: &Point3<f64>) -> f64;
    fn get_contact_cell_pressure_at(&self, position: &Point3<f64>) -> f64;
    fn get_contact_cell_friction_norm_at(&self, position: &Point3<f64>) -> f64;
}

/// Snapshot of the dynamic state of all boundaries in a [`BoundaryHandling`]
/// implementation, sufficient to resume rigid-body motion and fluid–boundary
/// coupling from a specific point in time.
///
/// Static boundaries contribute `None`: their geometry, sample positions and volume
/// never change, so nothing needs to be captured for them.
#[derive(Debug, Clone, Default)]
pub struct BoundaryCheckpoint {
    /// One entry per boundary, in the same order as the boundaries are stored
    /// internally (matching [`BoundaryHandling::iter`]).
    pub dynamic_states: Vec<Option<RigidBodyMotionCheckpoint>>,
}

/// Serializable counterpart to [`BoundaryCheckpoint`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, Encode, Decode)]
pub struct SerBoundaryCheckpoint {
    pub dynamic_states: Vec<Option<SerRigidBodyMotionCheckpoint>>,
}

impl From<BoundaryCheckpoint> for SerBoundaryCheckpoint {
    fn from(s: BoundaryCheckpoint) -> Self {
        Self {
            dynamic_states: s
                .dynamic_states
                .into_iter()
                .map(|d| d.map(Into::into))
                .collect(),
        }
    }
}

impl From<SerBoundaryCheckpoint> for BoundaryCheckpoint {
    fn from(s: SerBoundaryCheckpoint) -> Self {
        Self {
            dynamic_states: s
                .dynamic_states
                .into_iter()
                .map(|d| d.map(Into::into))
                .collect(),
        }
    }
}
