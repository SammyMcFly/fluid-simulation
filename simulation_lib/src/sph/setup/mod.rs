//! Module for scene building and parameter importing
//!
//!
pub mod input;

use std::collections::HashMap;
use std::path::PathBuf;

use input::{FluidDepthDef, Parameters, Procedures, Scene, StaticBoundaryDef};

use crate::measurement::MeasurementParameters;
use crate::neighbor_search::NeighborSearch;
use crate::neighbor_search::*;
use crate::sph::acceleration::AccelerationScheme;
use crate::sph::acceleration::helpers::gravity::GravityMode;
use crate::sph::acceleration::sequential_acceleration_scheme::boundary_contact::*;
use crate::sph::acceleration::sequential_acceleration_scheme::fluid::*;
use crate::sph::acceleration::sequential_acceleration_scheme::*;
use crate::sph::acceleration::*;
use crate::sph::boundary_handling::*;
use crate::sph::boundary_handling::{BoundaryConstructionError, BoundaryHandling};
use crate::sph::fluid::{Fluid, Len};
use crate::sph::integration_schemes::IntegrationScheme;
use crate::sph::integration_schemes::*;
use crate::sph::kernel::*;
use crate::sph::{SPHSystem, SerSystemCheckpoint, System};
use crate::sph::{SystemCheckpoint, SystemParameters};
use crate::utilities::triangle_mesh::{MeshHandle, MeshLibrary};

/// Errors that can occur while building a system from [`Parameters`](super::input::Parameters)
/// / [`Scene`](super::input::Scene) and constructing the concrete `System<...>`.
#[derive(Debug, thiserror::Error)]
pub enum SetupError {
    /// The saved `--state` file could not be read.
    #[error("failed to read saved state file: {0}")]
    Io(#[from] std::io::Error),

    /// The saved `--state` file's contents are not valid RON, or don't match
    /// the expected [`SerSystemCheckpoint`](crate::sph::SerSystemCheckpoint)
    /// structure.
    #[error("failed to parse saved state file: {0}")]
    Ron(#[from] ron::de::SpannedError),

    #[error(transparent)]
    Mesh(#[from] crate::utilities::triangle_mesh::MeshError),

    /// A [[fluid]] region could not be volume-sampled: its mesh was
    /// built without pseudo-normal data, or no grid node of
    /// `rest_density_grid_spacing` fell inside it.
    #[error(transparent)]
    Sampling(#[from] crate::utilities::sampling::SamplingError),

    /// A `mesh` key in `[[fluid]]`, `[[boundary.static]]` or
    /// `[[boundary.dynamic]]` does not match any key in `Scene::meshes`.
    #[error("mesh '{0}' is referenced but not defined in [meshes]")]
    UnknownMesh(String),

    /// A `fluid_id` in `[[fluid]]` does not match any [`Fluid::id`](super::input::Fluid::id)
    /// in `Parameters::fluid`.
    #[error(
        "fluid id {0} is referenced by a [[fluid]] entry but not defined in \
         [[parameters.fluid]]"
    )]
    UndefinedFluidId(u32),

    #[error(
        "pairing mismatch between pressure solver and integration scheme: exactly one \
     of them expects to hand off/receive a predicted position and velocity via \
     `Fluid`'s solver/integrator slots. Pair a solver with \
     `MANAGES_OWN_INTEGRATION == true` (e.g. IISPHwOST) with a scheme that has \
     `COMMITS_SOLVER_PREDICTION == true` (e.g. TakePredicted), and vice versa"
    )]
    IncompatibleIntegrationPairing,

    /// The selected [`Procedures::acceleration_scheme`](input::Procedures::acceleration_scheme)
    /// does not correctly support two-way coupling with dynamic boundaries
    /// (see `AccelerationScheme::SUPPORTS_DYNAMIC_BOUNDARIES`),
    /// but the scene defines at least one `[[boundary.dynamic]]` entry.
    #[error(
        "the selected acceleration scheme does not support dynamic boundaries, but \
         the scene defines at least one; choose a different acceleration_scheme or \
         remove the dynamic boundary/boundaries"
    )]
    IncompatibleDynamicBoundary,

    /// The selected boundary handling does not provide an optional
    /// capability that the selected configuration requires — e.g. a
    /// contact-solving acceleration scheme combined with a boundary
    /// handling that has no rigid-rigid contact model.
    #[error(
        "the selected boundary handling {boundary_handling} does not support {feature:?}; \
         choose a different boundary_handling or a configuration that does not \
         require this feature"
    )]
    BoundaryFeatureUnsupported {
        feature: BoundaryFeature,
        boundary_handling: String,
    },

    /// The scene can produce rigid-rigid contact pairs (at least two
    /// boundary bodies with at least one dynamic), but the selected
    /// [`Procedures::acceleration_scheme`](input::Procedures::acceleration_scheme)
    /// declares no rigid-contact machinery (see
    /// [`AccelerationScheme::solves_rigid_contact`]),
    /// so those pairs would go unsolved and bodies could interpenetrate.
    #[error(
        "the scene can produce rigid-rigid contact pairs, but the selected \
         acceleration scheme does not solve rigid-rigid contact; choose a scheme \
         with a rigid-contact stage or remove the dynamic boundaries"
    )]
    RigidContactUnsupportedByScheme,

    /// The scene declares `fluid_depth` on more than one boundary; at
    /// most one boundary — the one enclosing the fluid — may define it.
    #[error(
        "fluid_depth is defined by boundaries {boundaries:?}; at most one boundary may \
         define it — the one enclosing the fluid"
    )]
    AmbiguousFluidDepth { boundaries: Vec<u32> },

    /// The scene declares `fluid_depth` on a `[[boundary.dynamic]]` entry.
    ///
    /// A volume→depth relation is not pose-invariant under rigid motion:
    /// tipping the container changes the world-frame depth without
    /// changing the fluid volume, so the definition must live on a static
    /// boundary.
    #[error(
        "fluid_depth is not supported on dynamic boundary {boundary_id} (not pose-invariant); \
         declare it on a static boundary instead"
    )]
    FluidDepthOnDynamicBoundary { boundary_id: u32 },

    /// The scene declares `fluid_depth` under a non-uniform gravity mode,
    /// where a scalar rest depth along world `-z` is meaningless.
    #[error(
        "fluid_depth is only meaningful with uniform (=-z) gravity, not the configured \
         gravity_mode"
    )]
    FluidDepthUnsupportedGravity,

    /// The `fluid_depth` definition on `boundary_id` could not be resolved:
    /// a parameter outside its domain, or an unfillable cavity mesh for
    /// `fill_curve`. The message mirrors
    /// [`FluidDepthError`](crate::sph::boundary_handling::FluidDepthError).
    #[error("invalid fluid_depth definition on boundary {boundary_id}: {message}")]
    InvalidFluidDepth { boundary_id: u32, message: String },

    /// A boundary's per-boundary `cubic_serendipity_cell_size` override is
    /// not a finite positive number.
    #[error(
        "invalid cubic_serendipity_cell_size override ({value}) on boundary {boundary_id}: \
         must be a finite positive number"
    )]
    InvalidBoundaryCellSize { boundary_id: u32, value: f64 },

    #[error("Construction was interrupted via the progress callback.")]
    Interrupted(#[from] BoundaryConstructionError),
}

/// Validates every per-boundary `cubic_serendipity_cell_size` override in
/// the scene before any mesh work: an override must be finite and positive.
/// Pure (scene-only) so the validation can be tested without assembling
/// meshes or a system.
fn validate_boundary_cell_sizes(scene: &Scene) -> Result<(), SetupError> {
    let overrides = scene
        .boundary
        .statics
        .iter()
        .map(|b| (b.boundary_id, b.cubic_serendipity_cell_size))
        .chain(
            scene
                .boundary
                .dynamic
                .iter()
                .map(|b| (b.boundary_id, b.cubic_serendipity_cell_size)),
        );
    for (boundary_id, override_value) in overrides {
        if let Some(value) = override_value
            && (!value.is_finite() || value <= 0.0)
        {
            return Err(SetupError::InvalidBoundaryCellSize { boundary_id, value });
        }
    }
    Ok(())
}

/// Validates the scene's `fluid_depth` declaration and hands back the
/// unique defining static boundary, without touching any mesh:
///
/// - a definition on a dynamic boundary is rejected (a volume→depth
///   relation is not pose-invariant under rigid motion),
/// - a definition is only meaningful under uniform (`-z`) gravity,
/// - at most one boundary may define it — in practice, the one enclosing
///   the whole fluid.
///
/// Returns `Ok(None)` when no boundary declares it ⇒ fluid depth `0.`
/// (unknown). Pure (scene-only) so the full validation matrix can be
/// tested without assembling meshes or a system.
fn fluid_depth_definer(
    scene: &Scene,
) -> Result<Option<(&StaticBoundaryDef, &FluidDepthDef)>, SetupError> {
    if let Some(def) = scene
        .boundary
        .dynamic
        .iter()
        .find(|b| b.fluid_depth.is_some())
    {
        return Err(SetupError::FluidDepthOnDynamicBoundary {
            boundary_id: def.boundary_id,
        });
    }

    let mut definers = scene
        .boundary
        .statics
        .iter()
        .filter(|b| b.fluid_depth.is_some());
    let definer = match (definers.next(), definers.next()) {
        (None, _) => return Ok(None),
        (Some(definer), None) => definer,
        (Some(_), Some(_)) => {
            return Err(SetupError::AmbiguousFluidDepth {
                boundaries: scene
                    .boundary
                    .statics
                    .iter()
                    .filter(|b| b.fluid_depth.is_some())
                    .map(|b| b.boundary_id)
                    .collect(),
            });
        }
    };
    if !matches!(scene.gravity_mode, GravityMode::Uniform) {
        return Err(SetupError::FluidDepthUnsupportedGravity);
    }

    let def = definer
        .fluid_depth
        .as_ref()
        .expect("the definers filter guarantees a present definition");
    Ok(Some((definer, def)))
}

/// Reborrows an `Option<&mut dyn FnMut(f64)>` for a single call, without
/// consuming the original. Written as an explicit function rather than
/// `opt.as_mut().map(|cb| &mut **cb)` -- the latter is known to trip up
/// lifetime inference when reborrowing through a `dyn Trait` behind a
/// double reference from inside a closure; an explicit function with a
/// named lifetime avoids the issue entirely.
fn reborrow_progress<'a>(
    cb: &'a mut Option<&mut dyn FnMut(f32) -> bool>,
) -> Option<&'a mut dyn FnMut(f32) -> bool> {
    match cb {
        Some(cb) => Some(&mut **cb),
        None => None,
    }
}

pub struct SystemConstructor<
    K: KernelFn,
    I: IntegrationScheme,
    A: AccelerationScheme,
    N: NeighborSearch,
    B: BoundaryHandling,
> {
    // pub config: Config,
    pub fluid: Fluid,
    pub boundary: B,
    pub system_parameters: SystemParameters,
    /// Static parameter echo from the parameter file, threaded into every
    /// measured row as run provenance.
    pub measurement_parameters: MeasurementParameters,
    /// Time step counter to resume from when loading a saved `--state` file;
    /// `0` when sampling fresh fluid/boundary geometry from the scene.
    pub initial_time_steps_propagated: u64,
    /// Accumulated physical time to resume from when loading a saved `--state`
    /// file; `0.` when sampling fresh geometry.
    pub initial_current_time: f64,
    _kernel_fn: std::marker::PhantomData<K>,
    pub integrator: I,
    pub acceleration_scheme: A,
    pub neighbor_search: N,
}

impl<
    K: KernelFn,
    I: IntegrationScheme,
    A: AccelerationScheme,
    N: NeighborSearch,
    B: BoundaryHandling,
> SystemConstructor<K, I, A, N, B>
{
    pub fn new(
        procs: &Procedures,
        params: &Parameters,
        scene: &Scene,
        sample_state_file_path: Option<&str>,
        progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<Self, SetupError> {
        let integrator = I::default();
        let mut acceleration_scheme: A = A::new(params);
        acceleration_scheme.set_fluid_lcp_solver(procs.fluid_lcp_solver);
        acceleration_scheme.set_contact_ncp_solver(procs.contact_ncp_solver);
        let mut neighbor_search = N::new(params.kernel_support_radius);

        // load triangle meshes
        let mut meshes = MeshLibrary::default();
        let mut index_map = HashMap::new();
        for (i, mesh) in scene.meshes.keys().enumerate() {
            meshes.load_obj(scene.meshes.get(mesh).unwrap())?;
            index_map.insert(mesh.clone(), i);
        }

        // load fluid samples
        let fluid_rest_densities: HashMap<u32, f64> = params
            .fluid
            .iter()
            .map(|f| (f.id, f.rest_density))
            .collect();
        let saved_checkpoint: Option<SystemCheckpoint> =
            if let Some(file_path) = sample_state_file_path {
                let content = std::fs::read_to_string(file_path)?;
                let ser_state: SerSystemCheckpoint = ron::from_str(&content)?;
                Some(ser_state.into())
            } else {
                None
            };

        let fluid = if let Some(checkpoint) = &saved_checkpoint {
            checkpoint.get_fluid().clone().into()
        } else {
            let mut fluid = Fluid::new();
            for f in &scene.fluid {
                // select mesh
                let mut mesh = meshes
                    .get_mesh_container(MeshHandle {
                        idx: *index_map
                            .get(&f.mesh)
                            .ok_or_else(|| SetupError::UnknownMesh(f.mesh.clone()))?,
                        mesh_id: f.fluid_id,
                    })
                    .clone();
                // apply transformation
                mesh.transform(&f.translation, &f.rotation_euler_deg, &f.scale);

                fluid.add_samples(
                    mesh.trimesh(),
                    f.fluid_id,
                    *fluid_rest_densities
                        .get(&f.fluid_id)
                        .ok_or(SetupError::UndefinedFluidId(f.fluid_id))?,
                    params.rest_density_grid_spacing,
                )?;
            }
            if fluid.is_empty() {
                tracing::warn!("No fluid is present in simulation.");
            };
            fluid
        };
        #[cfg(feature = "logging")]
        tracing::info!("Number of fluid samples present: {}", fluid.len());

        // Validate the scene's boundary-level overrides and fluid-depth
        // declaration before any boundary mesh work: invalid values and
        // dynamic-boundary/gravity/uniqueness violations must fail fast,
        // not after sampled/discretized meshes were built.
        validate_boundary_cell_sizes(scene)?;
        // The returned definer is not consumed here — the statics loop
        // below re-identifies the (unique) definer by the `fluid_depth`
        // key so it can resolve the model from the already transformed
        // mesh clone it hands to the handling.
        fluid_depth_definer(scene)?;

        // Resolved fluid-depth model of the scene's unique `fluid_depth`
        // definer; full once its boundary's mesh has been transformed by
        // `add_static_boundary` below, stored on the handling after the
        // setup validations.
        let mut fluid_depth_model: Option<FluidDepthModel> = None;

        // load boundary
        let mut boundary = {
            let mut boundary = B::new();
            boundary.configure(&VmParameters {
                cubic_serendipity_cell_size: params.cubic_serendipity_cell_size,
                volume_map_quadrature_degree: params.gauss_legendre_quadrature_degree,
                contact_quadrature_degree: params.contact_handling_gauss_legendre_quadrature_degree,
                contact_cell_size_factor: params.contact_cell_size_factor,
                cache_dir: params.volume_map_cache.as_ref().map(PathBuf::from),
            });
            let mut progress_cb = progress_cb;
            for b in &scene.boundary.statics {
                // select mesh
                let mut mesh = meshes
                    .get_mesh_container(MeshHandle {
                        idx: *index_map
                            .get(&b.mesh)
                            .ok_or_else(|| SetupError::UnknownMesh(b.mesh.clone()))?,
                        mesh_id: b.boundary_id,
                    })
                    .clone();

                boundary.add_static_boundary(
                    &mut mesh,
                    b,
                    params.rest_density_grid_spacing,
                    params.kernel_support_radius,
                    reborrow_progress(&mut progress_cb),
                )?;

                // Resolve the scene's `fluid_depth` definition (validated
                // unique above) against the boundary's *now transformed*
                // mesh — the same clone the handling just consumed.
                if let Some(def) = b.fluid_depth.as_ref() {
                    let model = FluidDepthModel::build(def, &mut mesh).map_err(|e| {
                        SetupError::InvalidFluidDepth {
                            boundary_id: b.boundary_id,
                            message: e.to_string(),
                        }
                    })?;
                    // Uniqueness was validated by `fluid_depth_definer`;
                    // a second definition would be a bug there, not a
                    // reason to fail the setup here.
                    if fluid_depth_model.replace(model).is_some() {
                        tracing::warn!(
                            "fluid_depth model built twice; the scene-level \
                             uniqueness validation should have rejected this"
                        );
                    }
                }
            }
            // The probe doubles as the setup-time enforcement of the
            // RigidBodyMotion capability — but only when the scene
            // actually defines moving bodies: constructing a dynamic
            // boundary needs the capability, an all-static scene does
            // not (the same demand-gating as the rigid-contact checks
            // below). Hoisted in front of the loop so it probes once;
            // the `if` bounds the borrowed protocol explicitly.
            if !scene.boundary.dynamic.is_empty() {
                let Some(motion) = boundary.rigid_body_motion() else {
                    return Err(SetupError::BoundaryFeatureUnsupported {
                        feature: BoundaryFeature::RigidBodyMotion,
                        boundary_handling: B::NAME.into(),
                    });
                };
                for b in &scene.boundary.dynamic {
                    // select mesh
                    let mut mesh = meshes
                        .get_mesh_container(MeshHandle {
                            idx: *index_map
                                .get(&b.mesh)
                                .ok_or_else(|| SetupError::UnknownMesh(b.mesh.clone()))?,
                            mesh_id: b.boundary_id,
                        })
                        .clone();

                    motion.add_dynamic_boundary(
                        &mut mesh,
                        b,
                        params.rest_density_grid_spacing,
                        params.kernel_support_radius,
                        reborrow_progress(&mut progress_cb),
                    )?;
                }
            }
            if boundary.is_empty() {
                tracing::warn!("No boundary is present in simulation.");
            };
            boundary
        };
        boundary.initialize::<K>(
            &mut neighbor_search,
            params.kernel_support_radius,
            params.boundary_rest_volume_weighting,
        );

        if A::manages_own_integration() != I::COMMITS_SOLVER_PREDICTION {
            return Err(SetupError::IncompatibleIntegrationPairing);
        }

        // Reject scheme/boundary combinations known to produce incorrect
        // fluid-boundary coupling — see `AccelerationScheme::SUPPORTS_DYNAMIC_BOUNDARIES`.
        if !A::supports_dynamic_boundaries() && boundary.iter().any(|b| b.is_dynamic()) {
            return Err(SetupError::IncompatibleDynamicBoundary);
        }

        // Reject configurations that could never solve the rigid-rigid
        // contact this scene can produce. Contact pairs exist exactly
        // when there are at least two boundary bodies with at least one
        // dynamic one (the broad phase skips static-static pairs, and a
        // lone body has no partner). Solving them needs both halves —
        // the scheme's contact-solving machinery and the handling's
        // rigid-contact protocol — so each is rejected under its own
        // error, naming the half that is missing. With no pairs
        // possible, the contact side legitimately degenerates to an
        // empty one (sequential: the contact stage no-ops; monolithic:
        // `EmptyRigidContact`).
        let needs_rigid_contact =
            boundary.iter().any(|b| b.is_dynamic()) && boundary.iter().count() > 1;
        if needs_rigid_contact && !boundary.supports(BoundaryFeature::RigidContact) {
            return Err(SetupError::BoundaryFeatureUnsupported {
                feature: BoundaryFeature::RigidContact,
                boundary_handling: B::NAME.into(),
            });
        }
        if needs_rigid_contact && !A::solves_rigid_contact() {
            return Err(SetupError::RigidContactUnsupportedByScheme);
        }

        // Store the scene-level fluid-depth model on the handling, grouped
        // with the other validations. No handler state coupling — the model
        // is a pure lookup table — and checkpoint resume needs no extra
        // work: boundaries are rebuilt from the scene, the model with them.
        if let Some(model) = fluid_depth_model {
            boundary.set_fluid_depth_model(model);
        }

        // If resuming from a saved state, overwrite the boundary's dynamic state
        // (pose/velocity) with the saved one. Done AFTER `initialize()` so that,
        // for `StaticSampleBoundary`, neighbor lists and pseudo volumes are already
        // computed relative to the scene's initial pose before being
        // overwritten.
        if let Some(checkpoint) = &saved_checkpoint {
            // A handling without moving bodies has no dynamic state to
            // restore; a checkpoint that does carry dynamic state is
            // warned about rather than silently dropped.
            match boundary.rigid_body_motion() {
                Some(motion) => motion.restore_from_checkpoint(checkpoint.get_boundary()),
                None => {
                    let boundary_state = checkpoint.get_boundary();
                    if !boundary_state.dynamic_states.iter().all(Option::is_none) {
                        tracing::warn!(
                            "Boundary checkpoint with dynamic boundary state ignored: \
                             the boundary handling has no moving-body capability."
                        );
                    }
                }
            }
        }

        let initial_time_steps_propagated = saved_checkpoint
            .as_ref()
            .map(SystemCheckpoint::get_time_steps_propagated)
            .unwrap_or(0);
        let initial_current_time = saved_checkpoint
            .as_ref()
            .map(SystemCheckpoint::get_current_time)
            .unwrap_or(0.);

        // init system properties
        let system_parameters = SystemParameters {
            #[cfg(not(feature = "cfl_time_step"))]
            time_increment: params.time_increment,
            #[cfg(not(feature = "cfl_time_step"))]
            time_offset: 0.,
            #[cfg(not(feature = "cfl_time_step"))]
            time_offset_steps: 0,
            #[cfg(feature = "cfl_time_step")]
            time_increment: 0.,
            #[cfg(feature = "cfl_time_step")]
            current_time: 0.,
            #[cfg(feature = "cfl_time_step")]
            max_time_increment: params.max_time_increment,
            #[cfg(feature = "cfl_time_step")]
            cfl_number: params.cfl_number,
            #[cfg(feature = "cfl_time_step")]
            cfl_number_rigid: params.cfl_number_rigid,
            rest_density_grid_spacing: params.rest_density_grid_spacing,
            kernel_support_radius: params.kernel_support_radius,
            cubic_serendipity_cell_size: params.cubic_serendipity_cell_size,
            fluid_viscosity: params.fluid_viscosity,
            boundary_viscosity: params.boundary_viscosity,
            boundary_pressure_acceleration_weighting: params
                .boundary_pressure_acceleration_weighting,
            disable_particles_below: params.disable_particles_below,
            gravity_mode: scene.gravity_mode,
        };

        // init measurement provenance
        let measurement_parameters = MeasurementParameters::new(procs, params);

        let constructor = Self {
            fluid,
            boundary,
            system_parameters,
            measurement_parameters,
            initial_time_steps_propagated,
            initial_current_time,
            _kernel_fn: std::marker::PhantomData,
            integrator,
            acceleration_scheme,
            neighbor_search,
        };
        // create simulation system
        Ok(constructor)
    }
}

macro_rules! create {
    ($procs:expr, $params:expr, $scene:expr, $state:expr, $cb:expr, $K:ty, $I:ty, $A:ty, $N:ty, $B:ty) => {{
        let constructor =
            SystemConstructor::<$K, $I, $A, $N, $B>::new($procs, $params, $scene, $state, $cb)?;
        let system = System::<$K, $I, $A, $N, $B>::new_boxed(constructor);
        Ok(system)
    }};
}

pub fn new_boxed_system3d(
    procs: &Procedures,
    params: &Parameters,
    scene: &Scene,
    state: Option<&str>,
    progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
) -> Result<Box<dyn SPHSystem>, SetupError> {
    // Nest macros to build the cartesian product without writing each combination
    macro_rules! with_boundary {
        ($K:ty, $I:ty, $A:ty, $N:ty) => {
            match procs.boundary_handling {
                BoundaryHandlingVariant::StaticSampleBoundary => {
                    create!(
                        procs,
                        params,
                        scene,
                        state,
                        progress_cb,
                        $K,
                        $I,
                        $A,
                        $N,
                        StaticSampleBoundary
                    )
                }
                BoundaryHandlingVariant::VolumeMapBoundary => {
                    create!(
                        procs,
                        params,
                        scene,
                        state,
                        progress_cb,
                        $K,
                        $I,
                        $A,
                        $N,
                        VolumeMapBoundary
                    )
                }
            }
        };
    }

    macro_rules! with_neighbor {
        ($K:ty, $I:ty, $A:ty) => {
            match procs.neighbor_search {
                NeighborSearchVariant::SpatialHashing => with_boundary!($K, $I, $A, SpatialHashing),
            }
        };
    }

    macro_rules! with_contact {
        ($K:ty, $I:ty, $F:ty, $c:expr) => {
            match $c {
                BoundaryContactSolverVariant::BoundaryContactLcpSolver => with_neighbor!(
                    $K,
                    $I,
                    SequentialAccelerationScheme<$F, BoundaryContactLcpSolver>
                ),
            }
        };
    }

    macro_rules! with_acc_scheme {
        ($K:ty, $I:ty) => {
            match procs.acceleration_scheme {
                AccelerationSchemeVariant::Sequential {
                    fluid_solver,
                    boundary_contact_solver: contact,
                } => match fluid_solver {
                    FluidSolverVariant::SESPH => with_contact!($K, $I, SESPH, contact),
                    FluidSolverVariant::SESPHwSplitting => {
                        with_contact!($K, $I, SESPHwSplitting, contact)
                    }
                    FluidSolverVariant::IISPH => with_contact!($K, $I, IISPH, contact),
                    FluidSolverVariant::IISPHwOST => with_contact!($K, $I, IISPHwOST, contact),
                    FluidSolverVariant::LCPSPH => {
                        with_contact!($K, $I, LCPSPH, contact)
                    }
                },
                AccelerationSchemeVariant::MonolithicLCPSPH => {
                    with_neighbor!($K, $I, MonolithicLCPSPH)
                }
            }
        };
    }

    macro_rules! with_integrator {
        ($K:ty) => {
            match procs.integration_scheme {
                IntegrationSchemeVariant::ExplicitEuler => with_acc_scheme!($K, ExplicitEuler),
                IntegrationSchemeVariant::EulerCromer => with_acc_scheme!($K, EulerCromer),
                IntegrationSchemeVariant::Verlet => with_acc_scheme!($K, Verlet),
                IntegrationSchemeVariant::TakePredicted => with_acc_scheme!($K, TakePredicted),
            }
        };
    }

    match procs.kernel_function {
        KernelFnVariant::CubicBSpline3D => with_integrator!(CubicBSpline3D),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use parry3d_f64::math::Vec3;
    use parry3d_f64::shape::{TriMesh, TriMeshFlags};

    use super::*;
    use crate::sph::GravityMode;

    fn cube_trimesh(side: f64) -> TriMesh {
        let h = side / 2.0;
        let positions = vec![
            Vec3::new(h, h, h),
            Vec3::new(h, h, -h),
            Vec3::new(h, -h, h),
            Vec3::new(h, -h, -h),
            Vec3::new(-h, h, h),
            Vec3::new(-h, h, -h),
            Vec3::new(-h, -h, h),
            Vec3::new(-h, -h, -h),
        ];
        let indices: Vec<[u32; 3]> = vec![
            [4, 2, 0],
            [2, 7, 3],
            [6, 5, 7],
            [1, 7, 5],
            [0, 3, 1],
            [4, 1, 5],
            [4, 6, 2],
            [2, 6, 7],
            [6, 4, 5],
            [1, 3, 7],
            [0, 2, 3],
            [4, 0, 1],
        ];
        // Production flags (`utilities/triangle_mesh.rs`): they give the
        // TriMesh pseudo-normals, without which parry's volume containment
        // degenerates to an on-surface test and `add_samples` would return
        // boundary points instead of a volume lattice.
        TriMesh::with_flags(
            positions,
            indices,
            TriMeshFlags::ORIENTED
                | TriMeshFlags::MERGE_DUPLICATE_VERTICES
                | TriMeshFlags::FIX_INTERNAL_EDGES,
        )
        .expect("valid cube mesh")
    }

    fn make_solver_params() -> Parameters {
        Parameters {
            buffer_length_limit: 10,
            #[cfg(not(feature = "cfl_time_step"))]
            time_increment: 0.001,
            #[cfg(feature = "cfl_time_step")]
            max_time_increment: 0.001,
            #[cfg(feature = "cfl_time_step")]
            cfl_number: 0.4,
            #[cfg(feature = "cfl_time_step")]
            cfl_number_rigid: 0.4,
            fluid: vec![],
            rest_density_grid_spacing: 0.3,
            kernel_support_radius: 1.0,
            cubic_serendipity_cell_size: 4.,
            disable_particles_below: -1e9,
            fluid_viscosity: 0.0,
            boundary_viscosity: 0.0,
            boundary_friction_coefficient: 1.5,
            boundary_pressure_acceleration_weighting: 0.0,
            boundary_rest_volume_weighting: 0.0,
            stiffness: 0.0,
            target_fluid_volume_error: 0.01,
            target_contact_volume_error: 0.001,
            target_contact_friction_error: 1e-3,
            relaxation_factor: 0.5,
            min_diagonal_element: 1e-9,

            // boundary discretization knobs (defaults = old hard-coded values)
            gauss_legendre_quadrature_degree: 30,
            contact_handling_gauss_legendre_quadrature_degree: 4,
            contact_cell_size_factor: 0.5,
            volume_map_cache: None,
        }
    }

    /// Mirrors the construction in `SystemConstructor::new` exactly, so the
    /// `SystemParameters::new` argument order/feature-gating here can't
    /// silently drift out of sync with the real code path.
    fn make_system_params(params: &Parameters) -> SystemParameters {
        SystemParameters::new(
            #[cfg(not(feature = "cfl_time_step"))]
            params.time_increment,
            #[cfg(feature = "cfl_time_step")]
            params.max_time_increment,
            #[cfg(feature = "cfl_time_step")]
            params.cfl_number,
            #[cfg(feature = "cfl_time_step")]
            params.cfl_number_rigid,
            params.rest_density_grid_spacing,
            params.kernel_support_radius,
            params.cubic_serendipity_cell_size,
            params.disable_particles_below,
            params.fluid_viscosity,
            params.boundary_viscosity,
            params.boundary_pressure_acceleration_weighting,
            GravityMode::default(),
        )
    }

    /// Regression test for a panic where `System::continue_from_checkpoint`
    /// reassigned `self.fluid` from a checkpoint -- which always resets all
    /// four scratch slot pools to empty via the `FluidCheckpoint -> Fluid`
    /// conversion, since checkpoint data intentionally excludes solver/
    /// integrator-local scratch state -- without re-calling `resize_slots`
    /// afterward. The subsequent `self.update()` call then indexed into an
    /// empty `solver_position_slots`/`solver_velocity_slots` and panicked
    /// with "index out of bounds: the len is 0 but the index is 0".
    ///
    /// Uses `IISPH` specifically because it declares nonzero
    /// `POSITION_SLOTS`/`VELOCITY_SLOTS`, making it index-panic if the
    /// pools are left unsized -- a solver with the trait's default `0`
    /// slots would never have exercised this bug in the first place.
    ///
    /// Builds a `SystemConstructor` directly via struct literal rather than
    /// through `SystemConstructor::new` (which requires real scene/mesh
    /// files on disk) -- legal here specifically because this test module
    /// is a descendant of `sph::setup`, giving it access to the private
    /// `_kernel_fn` field.
    #[test]
    fn continue_from_checkpoint_resizes_slots_before_first_update() {
        let mesh = cube_trimesh(4.0);
        let mut fluid = Fluid::new();
        fluid
            .add_samples(&mesh, 0, 1000.0, 0.5)
            .expect("fixture samples a volume");
        assert!(
            !fluid.is_empty(),
            "fixture must sample at least one particle"
        );

        let params = make_solver_params();
        let system_parameters = make_system_params(&params);
        let procs = make_procs(
            AccelerationSchemeVariant::Sequential {
                fluid_solver: FluidSolverVariant::IISPH,
                boundary_contact_solver: BoundaryContactSolverVariant::BoundaryContactLcpSolver,
            },
            BoundaryHandlingVariant::VolumeMapBoundary,
        );

        let constructor = SystemConstructor::<
            CubicBSpline3D,
            ExplicitEuler,
            SequentialAccelerationScheme<IISPH, BoundaryContactLcpSolver>,
            SpatialHashing,
            VolumeMapBoundary,
        > {
            fluid,
            boundary: VolumeMapBoundary::new(),
            system_parameters,
            measurement_parameters: MeasurementParameters::new(&procs, &params),
            initial_time_steps_propagated: 0,
            initial_current_time: 0.0,
            _kernel_fn: std::marker::PhantomData,
            integrator: ExplicitEuler,
            acceleration_scheme:
                SequentialAccelerationScheme::<IISPH, BoundaryContactLcpSolver>::new(&params),
            neighbor_search: SpatialHashing::new(params.kernel_support_radius),
        };

        let mut system = System::new_boxed(constructor);

        // A checkpoint of the just-constructed system: identical physical
        // state, but exercises the exact `FluidCheckpoint -> Fluid`
        // round-trip that empties the slot pools.
        let checkpoint = Arc::new(SystemCheckpoint::from_sph_system(&*system));

        // Must not panic -- this is the actual regression check.
        system.continue_from_checkpoint(checkpoint);

        // Confirms the system is left fully usable afterward, not just that
        // the one call inside `continue_from_checkpoint` survived.
        system.step_forward_in_time();
    }

    // ─── Setup gate: rigid-contact capability is scene-dependent ────────

    use crate::lcp_solver::LcpSolverVariant;
    use crate::sph::setup::input::{
        BoundaryDefs, DynamicBoundaryDef, Light, StaticBoundaryDef, VertexNormalRenderOption,
    };

    type SequentialLcp = SequentialAccelerationScheme<LCPSPH, BoundaryContactLcpSolver>;

    fn make_procs(
        acceleration_scheme: AccelerationSchemeVariant,
        boundary_handling: BoundaryHandlingVariant,
    ) -> Procedures {
        Procedures {
            kernel_function: KernelFnVariant::CubicBSpline3D,
            integration_scheme: IntegrationSchemeVariant::ExplicitEuler,
            acceleration_scheme,
            neighbor_search: NeighborSearchVariant::SpatialHashing,
            boundary_handling,
            contact_ncp_solver: LcpSolverVariant::default(),
            fluid_lcp_solver: LcpSolverVariant::default(),
        }
    }

    fn empty_scene() -> Scene {
        Scene {
            gravity_mode: GravityMode::default(),
            light: Light {
                position: [0., 0., 0.],
            },
            meshes: HashMap::new(),
            fluid: vec![],
            boundary: BoundaryDefs::default(),
        }
    }

    /// Writes the unit cube as a loadable OBJ (the same winding as
    /// `cube_face_normals_outwards.obj`) into `file_name` under the temp
    /// directory and returns the path — `SystemConstructor::new` loads
    /// meshes by file path, like a scene file would.
    fn write_cube_obj(file_name: &str) -> String {
        let path = std::env::temp_dir().join(file_name);
        let contents = "\
            o Cube\n\
            v 1.0 1.0 1.0\n\
            v 1.0 1.0 -1.0\n\
            v 1.0 -1.0 1.0\n\
            v 1.0 -1.0 -1.0\n\
            v -1.0 1.0 1.0\n\
            v -1.0 1.0 -1.0\n\
            v -1.0 -1.0 1.0\n\
            v -1.0 -1.0 -1.0\n\
            f 5 3 1\n\
            f 3 8 4\n\
            f 7 6 8\n\
            f 2 8 6\n\
            f 1 4 2\n\
            f 5 2 6\n\
            f 5 7 3\n\
            f 3 7 8\n\
            f 7 5 6\n\
            f 2 4 8\n\
            f 1 3 4\n\
            f 5 1 2\n";
        std::fs::write(&path, contents).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn scene_with_dynamic_boundary(file_name: &str) -> Scene {
        let mut scene = empty_scene();
        scene
            .meshes
            .insert("cube".into(), write_cube_obj(file_name));
        scene.boundary.dynamic.push(DynamicBoundaryDef {
            mesh: "cube".into(),
            boundary_id: 0,
            density: 1.0,
            translation: [0., 0., 0.],
            rotation_euler_deg: [0., 0., 0.],
            velocity: [0., 0., 0.],
            angular_velocity: [0., 0., 0.],
            scale: [1., 1., 1.],
            render_vertex_normals: VertexNormalRenderOption::default(),
            fluid_depth: None,
            cubic_serendipity_cell_size: None,
        });
        scene
    }

    /// A dynamic cube plus a static floor below it (the same cube mesh):
    /// two boundary bodies with at least one dynamic — the scene shape
    /// that can actually produce rigid-rigid contact pairs.
    fn scene_with_contact_pair(file_name: &str) -> Scene {
        let mut scene = scene_with_dynamic_boundary(file_name);
        scene.boundary.statics.push(StaticBoundaryDef {
            mesh: "cube".into(),
            boundary_id: 1,
            translation: [0., -3., 0.],
            rotation_euler_deg: [0., 0., 0.],
            scale: [1., 1., 1.],
            render_vertex_normals: VertexNormalRenderOption::default(),
            fluid_depth: None,
            cubic_serendipity_cell_size: None,
        });
        scene
    }

    fn sequential_procs(boundary_handling: BoundaryHandlingVariant) -> Procedures {
        make_procs(
            AccelerationSchemeVariant::Sequential {
                fluid_solver: FluidSolverVariant::LCPSPH,
                boundary_contact_solver: BoundaryContactSolverVariant::BoundaryContactLcpSolver,
            },
            boundary_handling,
        )
    }

    /// Static-only scenes have no rigid-rigid contact to solve (contact
    /// pairs always involve at least one dynamic body), so even a
    /// contact-solving scheme must pair with a handling that lacks the
    /// rigid contact capability — the pairing that used to be rejected
    /// unconditionally, ruling `StaticSampleBoundary` out entirely.
    #[test]
    fn static_only_scene_pairs_contact_schemes_with_a_contactless_handling() {
        let params = make_solver_params();
        let scene = empty_scene();

        let procs = sequential_procs(BoundaryHandlingVariant::StaticSampleBoundary);
        let result = SystemConstructor::<
            CubicBSpline3D,
            ExplicitEuler,
            SequentialLcp,
            SpatialHashing,
            StaticSampleBoundary,
        >::new(&procs, &params, &scene, None, None);
        assert!(
            result.is_ok(),
            "static-only scene with a contactless handling must construct: {:?}",
            result.err()
        );

        let procs = make_procs(
            AccelerationSchemeVariant::MonolithicLCPSPH,
            BoundaryHandlingVariant::StaticSampleBoundary,
        );
        let result = SystemConstructor::<
            CubicBSpline3D,
            ExplicitEuler,
            MonolithicLCPSPH,
            SpatialHashing,
            StaticSampleBoundary,
        >::new(&procs, &params, &scene, None, None);
        assert!(
            result.is_ok(),
            "static-only scene with a contactless handling must construct: {:?}",
            result.err()
        );

        // A fluid solver that additionally lacks two-way boundary coupling
        // becomes usable too: its own limitation only concerns dynamic
        // boundaries, which a static-only scene does not define. Before
        // the scene-aware gate this configuration could not be built at
        // all.
        let procs = make_procs(
            AccelerationSchemeVariant::Sequential {
                fluid_solver: FluidSolverVariant::IISPHwOST,
                boundary_contact_solver: BoundaryContactSolverVariant::BoundaryContactLcpSolver,
            },
            BoundaryHandlingVariant::StaticSampleBoundary,
        );
        let result = SystemConstructor::<
            CubicBSpline3D,
            TakePredicted,
            SequentialAccelerationScheme<IISPHwOST, BoundaryContactLcpSolver>,
            SpatialHashing,
            StaticSampleBoundary,
        >::new(&procs, &params, &scene, None, None);
        assert!(
            result.is_ok(),
            "static-only scene with a contactless handling and a no-coupling \
             fluid solver must construct: {:?}",
            result.err()
        );
    }

    /// The flip side of the relaxed gate: a scene with a dynamic cube
    /// above a static floor can produce contact pairs, so pairing it
    /// with a handling that lacks the rigid contact protocol must be
    /// rejected — those pairs would silently go unsolved, with the
    /// bodies interpenetrating behind a `logging`-gated warn at best.
    #[test]
    fn dynamic_scene_requires_the_rigid_contact_capability_of_a_contact_solving_scheme() {
        let params = make_solver_params();
        let scene = scene_with_contact_pair("setup_gate_pair_static_sample.obj");

        let procs = sequential_procs(BoundaryHandlingVariant::StaticSampleBoundary);
        let result = SystemConstructor::<
            CubicBSpline3D,
            ExplicitEuler,
            SequentialLcp,
            SpatialHashing,
            StaticSampleBoundary,
        >::new(&procs, &params, &scene, None, None);
        let Err(SetupError::BoundaryFeatureUnsupported { feature, .. }) = result else {
            panic!(
                "expected BoundaryFeatureUnsupported for a dynamic scene on a contactless handling"
            );
        };
        assert_eq!(feature, BoundaryFeature::RigidContact);
    }

    /// With both halves present — a scheme that solves rigid contact
    /// and a handling that provides the protocol — even a pair-capable
    /// scene constructs; the gate must not over-block capable pairings.
    /// Uses a deliberately coarse discretization (`dx =
    /// rest_density_grid_spacing * cubic_serendipity_cell_size`): unit-test
    /// speed matters more than SDF fidelity here — the gate only inspects
    /// capability probes, not field quality.
    #[test]
    fn dynamic_scene_still_constructs_with_a_contact_capable_handling() {
        let mut params = make_solver_params();
        params.rest_density_grid_spacing = 2.0;
        params.cubic_serendipity_cell_size = 4.0;
        params.kernel_support_radius = 1.0;
        let scene = scene_with_contact_pair("setup_gate_pair_volume_map.obj");

        let procs = sequential_procs(BoundaryHandlingVariant::VolumeMapBoundary);
        let result = SystemConstructor::<
            CubicBSpline3D,
            ExplicitEuler,
            SequentialLcp,
            SpatialHashing,
            VolumeMapBoundary,
        >::new(&procs, &params, &scene, None, None);
        assert!(
            result.is_ok(),
            "capable handling on a dynamic scene must construct: {:?}",
            result.err()
        );
    }

    /// A single dynamic body has no neighbor to pair with (the broad
    /// phase needs a second body), so the scene cannot produce contact
    /// pairs — the empty contact side of a contactless handling is
    /// exact, and the gate must not reject the pairing. Before the
    /// pair-aware gate this configuration was rejected even though the
    /// contact solve would have had nothing to do.
    #[test]
    fn lone_dynamic_boundary_needs_no_rigid_contact() {
        let params = make_solver_params();
        let scene = scene_with_dynamic_boundary("setup_gate_lone_dynamic.obj");

        let procs = sequential_procs(BoundaryHandlingVariant::StaticSampleBoundary);
        let result = SystemConstructor::<
            CubicBSpline3D,
            ExplicitEuler,
            SequentialLcp,
            SpatialHashing,
            StaticSampleBoundary,
        >::new(&procs, &params, &scene, None, None);
        assert!(
            result.is_ok(),
            "a lone dynamic body with a contactless handling must construct: {:?}",
            result.err()
        );
    }

    // ─── fluid_depth_definer: scene-level validation ───────────────────

    fn static_def_with_fluid_depth(
        boundary_id: u32,
        fluid_depth: FluidDepthDef,
    ) -> StaticBoundaryDef {
        StaticBoundaryDef {
            mesh: "unused".into(),
            boundary_id,
            translation: [0., 0., 0.],
            rotation_euler_deg: [0., 0., 0.],
            scale: [1., 1., 1.],
            render_vertex_normals: VertexNormalRenderOption::default(),
            fluid_depth: Some(fluid_depth),
            cubic_serendipity_cell_size: None,
        }
    }

    #[test]
    fn fluid_depth_definer_returns_none_without_a_declaration() {
        assert!(matches!(fluid_depth_definer(&empty_scene()), Ok(None)));
    }

    #[test]
    fn fluid_depth_definer_ignores_gravity_without_a_declaration() {
        // The gravity check only matters once a boundary declares
        // fluid_depth — radial scene-level gravity alone must not fail.
        let mut scene = empty_scene();
        scene.gravity_mode = GravityMode::Radial {
            center: [0., 0., 0.],
        };
        assert!(matches!(fluid_depth_definer(&scene), Ok(None)));
    }

    #[test]
    fn fluid_depth_on_a_dynamic_boundary_is_rejected_first() {
        // A dynamic definition wins over the gravity check and even over
        // a simultaneously declared static definer: the dynamic rejection
        // is checked first.
        let mut scene = empty_scene();
        scene.boundary.dynamic.push(DynamicBoundaryDef {
            mesh: "unused".into(),
            boundary_id: 7,
            density: 1000.,
            translation: [0., 0., 0.],
            rotation_euler_deg: [0., 0., 0.],
            velocity: [0., 0., 0.],
            angular_velocity: [0., 0., 0.],
            scale: [1., 1., 1.],
            render_vertex_normals: VertexNormalRenderOption::default(),
            fluid_depth: Some(FluidDepthDef::Constant { depth: 1. }),
            cubic_serendipity_cell_size: None,
        });
        scene.boundary.statics.push(static_def_with_fluid_depth(
            0,
            FluidDepthDef::Constant { depth: 1. },
        ));
        scene.gravity_mode = GravityMode::Radial {
            center: [0., 0., 0.],
        };

        assert!(matches!(
            fluid_depth_definer(&scene),
            Err(SetupError::FluidDepthOnDynamicBoundary { boundary_id: 7 })
        ));
    }

    #[test]
    fn fluid_depth_with_two_static_definers_is_ambiguous() {
        // Ambiguity is reported before the gravity check.
        let mut scene = empty_scene();
        scene.boundary.statics.push(static_def_with_fluid_depth(
            3,
            FluidDepthDef::Constant { depth: 1. },
        ));
        scene
            .boundary
            .statics
            .push(static_def_with_fluid_depth(5, FluidDepthDef::FillCurve));
        scene.gravity_mode = GravityMode::Radial {
            center: [0., 0., 0.],
        };

        let Err(SetupError::AmbiguousFluidDepth { boundaries }) = fluid_depth_definer(&scene)
        else {
            panic!("two static definers must be rejected as ambiguous");
        };
        assert_eq!(boundaries, vec![3, 5]);
    }

    #[test]
    fn fluid_depth_under_radial_gravity_is_unsupported() {
        let mut scene = empty_scene();
        scene
            .boundary
            .statics
            .push(static_def_with_fluid_depth(0, FluidDepthDef::FillCurve));
        scene.gravity_mode = GravityMode::Radial {
            center: [1., 2., 3.],
        };

        assert!(matches!(
            fluid_depth_definer(&scene),
            Err(SetupError::FluidDepthUnsupportedGravity)
        ));
    }

    #[test]
    fn unique_static_definer_is_returned_with_its_definition() {
        // A second static boundary *without* a definition must not make
        // the declaration ambiguous — only definers count.
        let mut scene = empty_scene();
        scene.boundary.statics.push(static_def_with_fluid_depth(
            4,
            FluidDepthDef::Constant { depth: 2.5 },
        ));
        scene.boundary.statics.push(StaticBoundaryDef {
            mesh: "unused".into(),
            boundary_id: 9,
            translation: [0., 0., 0.],
            rotation_euler_deg: [0., 0., 0.],
            scale: [1., 1., 1.],
            render_vertex_normals: VertexNormalRenderOption::default(),
            fluid_depth: None,
            cubic_serendipity_cell_size: None,
        });

        let (definer, def) = fluid_depth_definer(&scene)
            .expect("a unique static definer under uniform gravity must be accepted")
            .expect("the unique-definer branch returns Some");
        assert_eq!(definer.boundary_id, 4);
        assert!(matches!(def, FluidDepthDef::Constant { depth: 2.5 }));
    }

    // ─── fluid_depth: construction wiring (model store + measurement) ──

    /// Standard constructor setup of an all-static scene whose sole
    /// boundary declares `fluid_depth`: cube mesh + the given definition.
    fn fluid_depth_scene(file_name: &str, fluid_depth: FluidDepthDef) -> Scene {
        let mut scene = empty_scene();
        scene
            .meshes
            .insert("cube".into(), write_cube_obj(file_name));
        let mut def = static_def_with_fluid_depth(0, fluid_depth);
        def.mesh = "cube".into();
        scene.boundary.statics.push(def);
        scene
    }

    #[test]
    fn fluid_depth_constant_flows_into_measurements() {
        // Full chain: scene definition → definer validation → model build
        // → store on the handling → per-step probe in `update()` →
        // `Measurement::fluid_depth`. The constant variant ignores the
        // (here: empty) rest volumes, so the asserted 3.0 can only come
        // from the stored model.
        let params = make_solver_params();
        let scene = fluid_depth_scene(
            "setup_fluid_depth_e2e.obj",
            FluidDepthDef::Constant { depth: 3.0 },
        );
        let procs = sequential_procs(BoundaryHandlingVariant::StaticSampleBoundary);

        let constructor = SystemConstructor::<
            CubicBSpline3D,
            ExplicitEuler,
            SequentialLcp,
            SpatialHashing,
            StaticSampleBoundary,
        >::new(&procs, &params, &scene, None, None)
        .expect("a scene with a valid fluid_depth definition must construct");

        let mut system = System::<
            CubicBSpline3D,
            ExplicitEuler,
            SequentialLcp,
            SpatialHashing,
            StaticSampleBoundary,
        >::new_boxed(constructor);
        system.step_forward_in_time();
        assert_eq!(system.take_measurement().fluid_depth, 3.0);
    }

    #[test]
    fn fluid_depth_fill_curve_model_is_stored_on_the_handling() {
        // Probes the constructor's store path with the mesh-bound
        // variant: the model must have been built from the boundary's
        // (untransformed) cube mesh and be retrievable through the
        // handling. The side-2 cube has cross-section 4, so V = 4 must
        // invert to depth 1 exactly.
        let params = make_solver_params();
        let scene = fluid_depth_scene("setup_fluid_depth_store.obj", FluidDepthDef::FillCurve);
        let procs = sequential_procs(BoundaryHandlingVariant::StaticSampleBoundary);

        let constructor = SystemConstructor::<
            CubicBSpline3D,
            ExplicitEuler,
            SequentialLcp,
            SpatialHashing,
            StaticSampleBoundary,
        >::new(&procs, &params, &scene, None, None)
        .expect("fill_curve against a closed cube must construct");

        let volumes = std::collections::BTreeMap::from([(0u32, 4.0)]);
        assert_eq!(constructor.boundary.get_fluid_depth(&volumes), 1.0);
    }

    #[test]
    fn invalid_fluid_depth_parameter_fails_construction() {
        // Parameter-domain errors surface as `InvalidFluidDepth` naming
        // the defining boundary, not as a panic mid-construction.
        let params = make_solver_params();
        let scene = fluid_depth_scene(
            "setup_fluid_depth_invalid.obj",
            FluidDepthDef::Constant { depth: -1.0 },
        );
        let procs = sequential_procs(BoundaryHandlingVariant::StaticSampleBoundary);

        let result = SystemConstructor::<
            CubicBSpline3D,
            ExplicitEuler,
            SequentialLcp,
            SpatialHashing,
            StaticSampleBoundary,
        >::new(&procs, &params, &scene, None, None);

        assert!(matches!(
            result,
            Err(SetupError::InvalidFluidDepth { boundary_id: 0, .. })
        ));
    }

    // ─── validate_boundary_cell_sizes ──────────────────────────────────

    fn static_def_with_cell_size(boundary_id: u32, value: Option<f64>) -> StaticBoundaryDef {
        StaticBoundaryDef {
            mesh: "unused".into(),
            boundary_id,
            translation: [0., 0., 0.],
            rotation_euler_deg: [0., 0., 0.],
            scale: [1., 1., 1.],
            render_vertex_normals: VertexNormalRenderOption::default(),
            fluid_depth: None,
            cubic_serendipity_cell_size: value,
        }
    }

    fn dynamic_def_with_cell_size(boundary_id: u32, value: Option<f64>) -> DynamicBoundaryDef {
        DynamicBoundaryDef {
            mesh: "unused".into(),
            boundary_id,
            density: 1000.,
            translation: [0., 0., 0.],
            rotation_euler_deg: [0., 0., 0.],
            velocity: [0., 0., 0.],
            angular_velocity: [0., 0., 0.],
            scale: [1., 1., 1.],
            render_vertex_normals: VertexNormalRenderOption::default(),
            fluid_depth: None,
            cubic_serendipity_cell_size: value,
        }
    }

    #[test]
    fn valid_boundary_cell_size_overrides_are_accepted() {
        let mut scene = empty_scene();
        scene
            .boundary
            .statics
            .push(static_def_with_cell_size(0, Some(1.5)));
        scene
            .boundary
            .statics
            .push(static_def_with_cell_size(0, None));
        scene
            .boundary
            .dynamic
            .push(dynamic_def_with_cell_size(1, Some(0.5)));
        assert!(validate_boundary_cell_sizes(&scene).is_ok());
    }

    #[test]
    fn invalid_boundary_cell_size_overrides_are_rejected() {
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut static_scene = empty_scene();
            static_scene
                .boundary
                .statics
                .push(static_def_with_cell_size(3, Some(value)));
            assert!(matches!(
                validate_boundary_cell_sizes(&static_scene),
                Err(SetupError::InvalidBoundaryCellSize {
                    boundary_id: 3,
                    ..
                })
            ));

            let mut dynamic_scene = empty_scene();
            dynamic_scene
                .boundary
                .dynamic
                .push(dynamic_def_with_cell_size(7, Some(value)));
            assert!(matches!(
                validate_boundary_cell_sizes(&dynamic_scene),
                Err(SetupError::InvalidBoundaryCellSize {
                    boundary_id: 7,
                    ..
                })
            ));
        }
    }
}
