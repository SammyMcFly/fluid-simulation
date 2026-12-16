//! Boundary handling module
mod capabilities;
mod fluid_depth;
mod rigid_body_motion;
mod static_sample_boundary;
mod volume_map_boundary;

use std::collections::BTreeMap;

use bincode::{Decode, Encode};
pub use capabilities::{
    BoundaryFeature, ContactInspectable, EmptyRigidContact, RigidBodyContactProtocol,
    SignedDistanceQueryable,
};
pub use fluid_depth::{FluidDepthError, FluidDepthModel};
use nalgebra::{Matrix3, Point3, Vector3};
#[cfg(feature = "parallel")]
use rayon::iter::IndexedParallelIterator;
pub use rigid_body_motion::{
    RigidBodyMotion, RigidBodyMotionCheckpoint, SerRigidBodyMotionCheckpoint,
};
use serde::{Deserialize, Serialize};
pub use static_sample_boundary::StaticSampleBoundary;
pub use volume_map_boundary::{VmParameters, VolumeMapBoundary};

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

impl std::fmt::Display for BoundaryHandlingVariant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Variant names match the `boundary_handling` TOML key verbatim.
        match self {
            Self::StaticSampleBoundary => write!(f, "StaticSampleBoundary"),
            Self::VolumeMapBoundary => write!(f, "VolumeMapBoundary"),
        }
    }
}

pub trait BoundaryHandling: Send + Sync + Clone {
    const NAME: &'static str;

    fn new() -> Self;

    /// Configures implementation-specific numerical parameters before any
    /// boundaries are added.
    ///
    /// Called exactly once by the setup with the values from the
    /// `[parameters]` section of the parameter file. The default is a
    /// no-op, so handlings without numerical knobs (and all test doubles)
    /// need not care; `VolumeMapBoundary` overrides it to store the
    /// quadrature degrees and contact-cell size factor it needs both while
    /// discretizing added boundaries and later, per time step, while
    /// generating contact cells.
    fn configure(&mut self, _numerics: &VmParameters) {}

    fn is_empty(&self) -> bool;

    fn add_static_boundary(
        &mut self,
        mesh: &mut MeshContainer,
        boundary: &StaticBoundaryDef,
        rest_density_grid_spacing: f64,
        kernel_support_radius: f64,
        progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<(), BoundaryConstructionError>;

    // NOTE: `add_dynamic_boundary` lives on the `RigidBodyMotionHandling`
    // capability trait (probed via `rigid_body_motion`): constructing dynamic
    // boundaries only makes sense for a handling with moving bodies. The
    // construction path in `SystemConstructor::new` therefore doubles as
    // the setup-time enforcement point.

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

    /// Name of this concrete handling, reachable through `dyn BoundaryHandling`
    /// for logging. Mirrors [`Self::NAME`].
    fn name(&self) -> &'static str {
        Self::NAME
    }

    /// Rest depth of the fluid column given the per-phase (`fluid_id` →
    /// rest volume) volumes of the active fluid samples: the vertical
    /// distance (world frame, along `-z`) between the fluid's free surface
    /// at rest and the lowest interior point of the defining boundary's
    /// cavity.
    ///
    /// A scene-level property, independent of boundary dynamics: it is
    /// declared in the scene via `fluid_depth` on the (at most one)
    /// boundary that encloses the fluid — see
    /// [`FluidDepthDef`](crate::sph::setup::input::FluidDepthDef) — and
    /// resolved into the [`FluidDepthModel`] stored via
    /// [`Self::set_fluid_depth_model`]. Default: unknown (`0.`).
    fn get_fluid_depth(&self, _fluid_volumes: &BTreeMap<u32, f64>) -> f64 {
        0.
    }

    /// Stores the resolved scene-level [`FluidDepthModel`] on this
    /// handling — the setup-time sink for the boundary handling's fluid
    /// depth. Called by `SystemConstructor::new` after the scene-level
    /// rules (uniqueness, static-only, uniform gravity) have been
    /// validated. Default no-op: a handling that does not override this
    /// reports fluid depth `0.` instead of storing a definition.
    fn set_fluid_depth_model(&mut self, _model: FluidDepthModel) {}

    // ─── Optional capabilities ──────────────────────────────────────────
    //
    // Only the structural core above is a requirement of being a boundary
    // handling. Everything optional is probed; every probe must agree with
    // `supports` (coherence is unit-tested). Default: a bare handling
    // supports nothing optional.

    /// Whether this handling provides the given optional feature. The
    /// default derives the SDF answer from the per-object probes; everything
    /// else defaults to `false`.
    fn supports(&self, feature: BoundaryFeature) -> bool {
        match feature {
            BoundaryFeature::SignedDistanceQuery => self.iter().any(|b| b.sdf_query().is_some()),
            _ => false,
        }
    }

    /// Moving bodies: construction of dynamic boundaries, two-way force
    /// coupling, predicted velocities, integrated stepping, checkpoints.
    /// Absent ⇒ the scene must not define dynamic boundaries (enforced at
    /// construction); consumers early-return.
    fn rigid_body_motion(&mut self) -> Option<&mut dyn RigidBodyMotionHandling> {
        None
    }

    /// Read-only twin of [`Self::rigid_body_motion`], for the `&self`
    /// access paths the mutating probe cannot serve (e.g.
    /// `SPHSystem::get_boundary_checkpoint`). Must return `Some` exactly
    /// when the mutating probe does.
    fn rigid_body_motion_ref(&self) -> Option<&dyn RigidBodyMotionHandling> {
        None
    }

    /// Rigid-rigid contact protocol (presupposes moving bodies). Absent ⇒
    /// a contact-solving scheme is rejected at setup; the solver also
    /// no-ops defensively with a warning.
    fn rigid_contact(&mut self) -> Option<&mut dyn RigidBodyContactProtocol> {
        None
    }

    /// Read-only contact diagnostics for the sensor plane (presupposes the
    /// contact protocol). Absent ⇒ the contact quantities are not offered.
    fn contact_inspection(&self) -> Option<&dyn ContactInspectable> {
        None
    }
}

/// Moving-boundary capability: construction of dynamic boundaries, two-way
/// fluid–boundary force coupling, predicted-velocity bookkeeping, rigid-body
/// integration, and boundary checkpoints.
///
/// A handling without this capability has no moving bodies at all: dynamic
/// scene entries are rejected at construction (see
/// `SystemConstructor::new`), force-coupling consumers early-return, and
/// there is no dynamic state to checkpoint.
pub trait RigidBodyMotionHandling: Send + Sync {
    /// Construct a dynamic boundary. Moved here from the composite trait:
    /// only a handling with moving bodies can construct them.
    fn add_dynamic_boundary(
        &mut self,
        mesh: &mut MeshContainer,
        boundary: &DynamicBoundaryDef,
        rest_density_grid_spacing: f64,
        kernel_support_radius: f64,
        progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<(), BoundaryConstructionError>;

    fn add_force(&mut self, force: &ForceOntoBoundary);

    fn reset_extra_forces(&mut self);

    fn add_extra_force(&mut self, force: &ForceOntoBoundary);

    fn commit_extra_force_and_torque_and_reset(&mut self);

    /// Predicted velocities of all moving bodies for the supplied time
    /// increment. Moved here from the rigid contact protocol: it is
    /// body-motion bookkeeping that the contact loop shares.
    fn calculate_pred_velocities(&mut self, time_increment: f64);

    fn step_forward_in_time(&mut self, time_increment: f64);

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

#[cfg(test)]
mod tests {
    use super::*;

    /// Invariants every `BoundaryHandling` implementation must satisfy:
    /// - the twin motion probes (`&mut`/`&self`) agree,
    /// - `supports(feature)` ⇔ the corresponding probe returns `Some`,
    /// - the SDF claim is the per-object probe consensus,
    /// - the capability hierarchy (diagnostics ⇒ contact ⇒ motion) is
    ///   reflected by the probes. The implementation side is
    ///   compiler-enforced via supertraits; the *probes* must still agree.
    fn assert_capability_coherence<B: BoundaryHandling>(boundary: &mut B) {
        let motion = boundary.rigid_body_motion().is_some();
        assert_eq!(
            boundary.rigid_body_motion_ref().is_some(),
            motion,
            "`rigid_body_motion` and `rigid_body_motion_ref` probes disagree"
        );

        // `supports` ⇔ probe presence, per feature.
        let contact = boundary.rigid_contact().is_some();
        let inspection = boundary.contact_inspection().is_some();
        assert_eq!(
            boundary.supports(BoundaryFeature::RigidBodyMotion),
            motion,
            "`supports(RigidBodyMotion)` disagrees with the motion probe"
        );
        assert_eq!(
            boundary.supports(BoundaryFeature::RigidContact),
            contact,
            "`supports(RigidContact)` disagrees with the contact probe"
        );
        assert_eq!(
            boundary.supports(BoundaryFeature::ContactDiagnostics),
            inspection,
            "`supports(ContactDiagnostics)` disagrees with the inspection probe"
        );
        assert_eq!(
            boundary.supports(BoundaryFeature::SignedDistanceQuery),
            boundary.iter().any(|b| b.sdf_query().is_some()),
            "`supports(SignedDistanceQuery)` disagrees with the per-object SDF probes"
        );

        // Hierarchy reflection through the probes.
        assert!(
            !inspection | contact,
            "contact_inspection probe present without rigid_contact probe"
        );
        assert!(
            !contact | motion,
            "rigid_contact probe present without rigid_body_motion probe"
        );
    }

    #[test]
    fn static_sample_boundary_capability_probes_cohere() {
        let mut boundary = StaticSampleBoundary::new();
        assert_capability_coherence(&mut boundary);

        assert!(boundary.supports(BoundaryFeature::RigidBodyMotion));
        assert!(!boundary.supports(BoundaryFeature::RigidContact));
        assert!(!boundary.supports(BoundaryFeature::ContactDiagnostics));
        assert!(!boundary.supports(BoundaryFeature::SignedDistanceQuery));
    }

    #[test]
    fn volume_map_boundary_capability_probes_cohere() {
        let mut boundary: VolumeMapBoundary = VolumeMapBoundary::new();
        assert_capability_coherence(&mut boundary);

        assert!(boundary.supports(BoundaryFeature::RigidBodyMotion));
        assert!(boundary.supports(BoundaryFeature::RigidContact));
        assert!(boundary.supports(BoundaryFeature::ContactDiagnostics));
        // Empty handling: no boundary objects yet ⇒ no SDF claim, even
        // though every `BoundaryType` carries one once constructed.
        assert!(!boundary.supports(BoundaryFeature::SignedDistanceQuery));
    }

    // ─── EmptyRigidContact: the capability-chain null object ──────────

    /// The stand-in behind the contact solvers' degraded mode: every
    /// protocol/motion method must be callable, produce zero-sized or
    /// zero-valued outputs (never stale data), and be observationally
    /// identical to a real capability over zero contact cells.
    #[test]
    fn empty_rigid_contact_is_an_empty_contact_problem() {
        let mut empty = EmptyRigidContact;

        assert_eq!(empty.contact_count(), 0);

        // Residual outputs are cleared to the zero-cell size, even when
        // handed stale data of the wrong length.
        let mut residuals = ContactLcpResiduals {
            volume_error: vec![42.; 3],
            tangential_velocity: vec![Vector3::new(1., 2., 3.); 3],
        };
        empty.contact_residuals(&mut residuals);
        assert!(residuals.volume_error.is_empty());
        assert!(residuals.tangential_velocity.is_empty());

        // Merits are zeroed, never stale: `converged()` evaluates these
        // every round, and zero means "trivially satisfied".
        let mut merits = ContactLcpMerit {
            pressure: 7.,
            friction: 9.,
        };
        empty.contact_merit(
            &ContactLcpVariables::default(),
            &ContactLcpResiduals::default(),
            &mut merits,
            0.5,
        );
        assert_eq!(merits.pressure, 0.);
        assert_eq!(merits.friction, 0.);

        // A Jacobi candidate over zero cells carries zero unknowns.
        let step = empty.contact_jacobi_step(
            &ContactLcpVariables::default(),
            &ContactLcpResiduals::default(),
            0.5,
            0.5,
        );
        assert!(step.pressure.is_empty());
        assert!(step.friction.is_empty());

        // Friction candidates are rejected: there are no cells whose
        // cone could accept them.
        assert_eq!(
            empty.accept_contact_friction(0, 0., Vector3::zeros(), 0.5),
            None
        );

        // The motion-side surface: benign no-ops and an empty checkpoint.
        let variables = ContactLcpVariables::default();
        empty.prepare_contact_lcp(0.01);
        empty.reset_extra_forces();
        empty.add_contact_forces(&variables);
        empty.calculate_pred_velocities(0.01);
        empty.step_forward_in_time(0.01);
        empty.add_force(&ForceOntoBoundary {
            id: 0,
            force: Vector3::zeros(),
            force_location: Point3::origin(),
        });
        empty.add_extra_force(&ForceOntoBoundary {
            id: 0,
            force: Vector3::zeros(),
            force_location: Point3::origin(),
        });
        empty.commit_extra_force_and_torque_and_reset();
        assert!(empty.get_checkpoint().dynamic_states.is_empty());
        empty.restore_from_checkpoint(&BoundaryCheckpoint::default());

        // All of the above works through the capability-object types
        // the solvers hold, too.
        let protocol: &dyn RigidBodyContactProtocol = &empty;
        assert_eq!(protocol.contact_count(), 0);
    }
}
