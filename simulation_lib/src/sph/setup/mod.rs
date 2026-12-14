//! Module for scene building and parameter importing
//!
//!
pub mod input;

use std::collections::HashMap;

use input::{Parameters, Procedures, Scene};

use crate::neighbor_search::NeighborSearch;
use crate::neighbor_search::*;
use crate::sph::acceleration::AccelerationScheme;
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

    /// The selected [`Procedures::pressure_solver`](super::input::Procedures::pressure_solver)
    /// does not correctly support two-way coupling with dynamic boundaries
    /// (see [`PressureSolver::SUPPORTS_DYNAMIC_BOUNDARIES`](crate::sph::pressure_solver::PressureSolver::SUPPORTS_DYNAMIC_BOUNDARIES)),
    /// but the scene defines at least one `[[boundary.dynamic]]` entry.
    #[error(
        "the selected pressure solver does not support dynamic boundaries, but the \
         scene defines at least one; choose a different pressure_solver or remove the \
         dynamic boundary/boundaries"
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

    #[error("Construction was interrupted via the progress callback.")]
    Interrupted(#[from] BoundaryConstructionError),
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
        let mut pressure_solver: A = A::new(params);
        pressure_solver.set_lcp_solver(procs.pressure_lcp_solver);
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
                );
            }
            if fluid.is_empty() {
                tracing::warn!("No fluid is present in simulation.");
            };
            fluid
        };

        // load boundary
        let mut boundary = {
            let mut boundary = B::new();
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
                    params.discretization_cell_size,
                    reborrow_progress(&mut progress_cb),
                )?;
            }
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

                // The probe doubles as the setup-time enforcement of the
                // RigidBodyMotion capability: a handling without moving
                // bodies cannot construct dynamic boundaries at all.
                let Some(motion) = boundary.rigid_body_motion() else {
                    return Err(SetupError::BoundaryFeatureUnsupported {
                        feature: BoundaryFeature::RigidBodyMotion,
                        boundary_handling: B::NAME.into(),
                    });
                };
                motion.add_dynamic_boundary(
                    &mut mesh,
                    b,
                    params.rest_density_grid_spacing,
                    params.kernel_support_radius,
                    params.discretization_cell_size,
                    reborrow_progress(&mut progress_cb),
                )?;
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

        // Reject pressure-solver/boundary combinations known to produce incorrect
        // fluid-boundary coupling — see `PressureSolver::SUPPORTS_DYNAMIC_BOUNDARIES`.
        if !A::supports_dynamic_boundaries() && boundary.iter().any(|b| b.is_dynamic()) {
            return Err(SetupError::IncompatibleDynamicBoundary);
        }

        // Reject boundary-handling/scheme combinations that could never
        // run: every current acceleration scheme executes the rigid-rigid
        // contact solve, which requires the boundary handling's rigid
        // contact capability (previously, such pairings panicked in the
        // first time step).
        let needs_rigid_contact = match procs.acceleration_scheme {
            AccelerationSchemeVariant::Sequential { .. } => true,
            AccelerationSchemeVariant::MonolithicLCPSPH => true,
        };
        if needs_rigid_contact && !boundary.supports(BoundaryFeature::RigidContact) {
            return Err(SetupError::BoundaryFeatureUnsupported {
                feature: BoundaryFeature::RigidContact,
                boundary_handling: B::NAME.into(),
            });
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
            discretizaton_cell_size: params.discretization_cell_size,
            fluid_viscosity: params.fluid_viscosity,
            boundary_viscosity: params.boundary_viscosity,
            boundary_pressure_acceleration_weighting: params
                .boundary_pressure_acceleration_weighting,
            disable_particles_below: params.disable_particles_below,
            gravity_mode: scene.gravity_mode,
        };

        let constructor = Self {
            fluid,
            boundary,
            system_parameters,
            initial_time_steps_propagated,
            initial_current_time,
            _kernel_fn: std::marker::PhantomData,
            integrator,
            acceleration_scheme: pressure_solver,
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
    use parry3d_f64::shape::TriMesh;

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
        TriMesh::new(positions, indices).expect("valid cube mesh")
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
            discretization_cell_size: 4.,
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
            params.discretization_cell_size,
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
        fluid.add_samples(&mesh, 0, 1000.0, 0.5);
        assert!(
            !fluid.is_empty(),
            "fixture must sample at least one particle"
        );

        let params = make_solver_params();
        let system_parameters = make_system_params(&params);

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
}
