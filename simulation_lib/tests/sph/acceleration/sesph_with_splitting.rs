//! Integration tests for `SESPHwSplitting`, exercising only its public
//! API (`AccelerationScheme::new`, `set_acceleration`,
//! `measurement_info`, `resize_scratch`). The private `stiffness`/
//! `density_pred` fields and the private `calc_predicted_density` method
//! are covered separately in this module's own internal test block.

use nalgebra::{Point3, Vector3};
use parry3d_f64::math::Vec3;
use parry3d_f64::shape::{TriMesh, TriMeshFlags};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use simulation_lib::neighbor_search::{NeighborList, NeighborSearch, SpatialHashing};
use simulation_lib::render_info::BoundaryVisualization;
use simulation_lib::sph::CurrentSystemProperties;
use simulation_lib::sph::SystemParameters;
use simulation_lib::sph::acceleration::helpers::gravity::GravityMode;
use simulation_lib::sph::acceleration::sequential_acceleration_scheme::fluid::{
    FluidSolver, SESPHwSplitting,
};
use simulation_lib::sph::boundary_handling::{
    Boundary, BoundaryCheckpoint, BoundaryConstructionError, BoundaryFeature, BoundaryHandling,
    ForceOntoBoundary, RequestMode, RigidBodyMotionHandling, VolumeMapBoundary,
};
use simulation_lib::sph::fluid::{Fluid, Len};
use simulation_lib::sph::kernel::{CubicBSpline3D, KernelFn};
use simulation_lib::sph::setup::input::{DynamicBoundaryDef, Parameters, StaticBoundaryDef};
use simulation_lib::utilities::triangle_mesh::MeshContainer;
use simulation_lib::utilities::vector;

// ─── Fixtures / helpers ─────────────────────────────────────────────────

fn make_solver_params(stiffness: f64) -> Parameters {
    Parameters {
        buffer_length_limit: 100,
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
        disable_particles_below: -1e9,
        fluid_viscosity: 0.0,
        boundary_viscosity: 0.0,
        boundary_pressure_acceleration_weighting: 0.0,
        boundary_rest_volume_weighting: 0.0,
        stiffness,
        target_fluid_volume_error: 0.0,
        relaxation_factor: 0.0,
        min_diagonal_element: 0.0,

        // boundary discretization knobs (defaults = old hard-coded values)
        cubic_serendipity_cell_size: 4.0,
        boundary_friction_coefficient: 1.5,
        target_contact_volume_error: 1e-5,
        target_contact_friction_error: 1e-3,
        gauss_legendre_quadrature_degree: 30,
        contact_handling_gauss_legendre_quadrature_degree: 4,
        contact_cell_size_factor: 0.5,
        volume_map_cache: None,
    }
}

/// `time_increment` is a private field on `SystemParameters` and — unlike
/// `rest_volume`, which can be reconstructed via
/// `rest_density_grid_spacing.powi(3)` — has NO publicly derivable value
/// under the `cfl_time_step` feature: freshly constructed
/// `SystemParameters` always start at `time_increment == 0.0` there, with
/// no public way to change it (only the private `set_cfl_time_step`,
/// called from `System::update`, ever does). `dt` is therefore honored
/// only when built WITHOUT that feature; tests needing an exact, nonzero
/// `dt` to independently derive an expected value are gated accordingly.
fn make_system_params(
    dt: f64,
    kernel_support_radius: f64,
    rest_density_grid_spacing: f64,
    boundary_pressure_acceleration_weighting: f64,
) -> SystemParameters {
    #[cfg(not(feature = "cfl_time_step"))]
    {
        SystemParameters::new(
            dt,
            rest_density_grid_spacing,
            kernel_support_radius,
            4.0, // cubic_serendipity_cell_size
            -1e9,
            0.0,
            0.0,
            boundary_pressure_acceleration_weighting,
            GravityMode::default(),
        )
    }
    #[cfg(feature = "cfl_time_step")]
    {
        let _ = dt;
        SystemParameters::new(
            0.4, // max_time_increment
            0.4, // cfl_number
            0.4, // cfl_number_rigid
            rest_density_grid_spacing,
            kernel_support_radius,
            4.0, // cubic_serendipity_cell_size
            -1e9,
            0.0,
            0.0,
            boundary_pressure_acceleration_weighting,
            GravityMode::default(),
        )
    }
}

/// Mirrors `SystemParameters::new`'s private `rest_volume` computation
/// (`rest_density_grid_spacing.powi(3)`), since `rest_volume` itself is a
/// private field not accessible from this external test file.
fn rest_volume_for(rest_density_grid_spacing: f64) -> f64 {
    rest_density_grid_spacing.powi(3)
}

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
    // Production builds every triangle mesh with these flags
    // (`utilities/triangle_mesh.rs`): they give the TriMesh
    // pseudo-normals, without which parry's `contains_local_point`
    // degenerates to an on-surface epsilon test. `add_samples` would
    // then only return grid nodes lying exactly ON the boundary —
    // 32 co-planar points for spacing 0.5, zero points for any
    // spacing that is not exactly representable in binary (e.g. 0.3).
    TriMesh::with_flags(
        positions,
        indices,
        TriMeshFlags::ORIENTED
            | TriMeshFlags::MERGE_DUPLICATE_VERTICES
            | TriMeshFlags::FIX_INTERNAL_EDGES,
    )
    .expect("valid cube mesh")
}

fn fluid_with_at_least(min_n: usize) -> Fluid {
    let mesh = cube_trimesh(4.0);
    let mut fluid = Fluid::new();
    // 0.3 = the rest_density_grid_spacing every test passes into
    // `make_system_params`. Production pressure computations read
    // `fluid.rest_volume` (set here from this spacing), not the params
    // struct, so the sampling spacing must match `rest_volume_for(0.3)`.
    fluid
        .add_samples(&mesh, 0, 1000.0, 0.3)
        .expect("fixture samples a volume");
    assert!(fluid.len() >= min_n);
    fluid
}

/// Mirrors what `System::new_boxed` does via the active fluid solver's `position_slots()`/
/// `velocity_slots()` before any solver method runs on a `Fluid`. `IISPH`
/// declares `POSITION_SLOTS = 1`/`VELOCITY_SLOTS = 1`, so every test below
/// that touches `fluid.solver_position_slots`/`solver_velocity_slots`
/// (directly, or via `set_diagonal_element`/`set_source_term_vde`/
/// `set_source_term_vp`) needs this -- those methods index into these pools
/// unconditionally, even when `with_pred_positions == false`.
fn with_solver_slots(mut fluid: Fluid) -> Fluid {
    fluid.resize_slots(0, 0, 0, 1, 0);
    fluid
}

fn build_fluid_neighbor_list(positions: &[Point3<f64>], radius: f64) -> NeighborList {
    let mut ns = SpatialHashing::new(radius);
    let mut neighbor_list = NeighborList::new(positions.len());
    ns.rebuild_neighbor_list(radius, positions, positions, &mut neighbor_list);
    neighbor_list
}

fn dummy_properties() -> CurrentSystemProperties {
    CurrentSystemProperties::default()
}

// ─── Mock boundary (same pattern as SESPH/IISPH external test suites) ──

#[derive(Clone)]
struct MockSample {
    position: Point3<f64>,
    velocity: Vector3<f64>,
    volume: f64,
}

#[derive(Clone, Default)]
struct MockBoundaryEntry {
    samples: Vec<MockSample>,
    neighbors_normal: Vec<Vec<usize>>,
    neighbors_viscosity: Vec<Vec<usize>>,
    center_of_mass: Option<Point3<f64>>,
    /// Boundary mass, probed by `add_gravity_acceleration` (Uniform mode
    /// calls `mass()` on every boundary to turn acceleration into force).
    /// `None` => massless, no gravitational force (static boundaries).
    mass: Option<f64>,
    /// Per fluid id: the precomputed `V_b * grad W` contribution gradient
    /// for each neighbor in `neighbors_normal`, mirroring what real
    /// handings store during `rebuild_neighbor_list`. Production consumes
    /// these instead of recomputing `V_b * kernel_gradient`.
    contribution_gradients: Vec<Vec<Vector3<f64>>>,
}

impl Boundary for MockBoundaryEntry {
    fn get_neighbors(&self, id: usize, mode: RequestMode) -> &[usize] {
        let list = match mode {
            RequestMode::Normal => &self.neighbors_normal,
            RequestMode::ViscosityAcceleration => &self.neighbors_viscosity,
        };
        list.get(id).map(|v| v.as_slice()).unwrap_or(&[])
    }
    fn neighbor_position(&self, id: usize) -> &Point3<f64> {
        &self.samples[id].position
    }
    fn neighbor_velocity(&self, id: usize) -> &Vector3<f64> {
        &self.samples[id].velocity
    }
    fn neighbor_volume(&self, id: usize) -> f64 {
        self.samples[id].volume
    }
    fn neighbor_contribution_gradients(&self, id: usize) -> &[Vector3<f64>] {
        self.contribution_gradients
            .get(id)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
    fn center_of_mass(&self) -> Option<Point3<f64>> {
        self.center_of_mass
    }
    fn mass(&self) -> Option<f64> {
        self.mass
    }
    fn inv_inertia_world(&self) -> Option<nalgebra::Matrix3<f64>> {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
    fn body_velocity_at(&self, _position: &Point3<f64>) -> Vector3<f64> {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
    fn calculate_predicted_velocities(&mut self, _time_increment: f64) {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
    fn predicted_velocity(&self) -> Vector3<f64> {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
    fn predicted_angular_velocity(&self) -> Vector3<f64> {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
    fn add_force(&mut self, _force: &ForceOntoBoundary) {
        // Gravity (Uniform mode) is registered at the *entry* level;
        // this mock deliberately discards it. The two-way pressure
        // reaction is what gets recorded at the handling level.
    }
    fn add_extra_force(&mut self, _force: &ForceOntoBoundary) {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
    fn reset_extra_force(&mut self) {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
    fn max_surface_speed(&self) -> f64 {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
}

#[derive(Debug, Clone, Copy)]
struct RecordedForce {
    _id: usize,
    force: Vector3<f64>,
    _force_location: Point3<f64>,
}

#[derive(Clone, Default)]
struct MockBoundary {
    entries: Vec<MockBoundaryEntry>,
    recorded_forces: Vec<RecordedForce>,
}

impl BoundaryHandling for MockBoundary {
    const NAME: &'static str = "MockBoundary";

    fn new() -> Self {
        Self::default()
    }
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    fn add_static_boundary(
        &mut self,
        _mesh: &mut MeshContainer,
        _boundary: &StaticBoundaryDef,
        _r: f64,
        _k: f64,
        _progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<(), BoundaryConstructionError> {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
    // The mock advertises exactly what set_acceleration probes:
    // rigid-body motion (force delivery). Everything else keeps its
    // `None`/`false` default.
    fn supports(&self, feature: BoundaryFeature) -> bool {
        matches!(feature, BoundaryFeature::RigidBodyMotion)
    }
    fn rigid_body_motion(&mut self) -> Option<&mut dyn RigidBodyMotionHandling> {
        Some(self)
    }
    fn rigid_body_motion_ref(&self) -> Option<&dyn RigidBodyMotionHandling> {
        Some(self)
    }
    fn initialize<K: KernelFn>(&mut self, _n: &mut impl NeighborSearch, _k: f64, _w: f64) {}
    fn rebuild_neighbor_list<K: KernelFn>(
        &mut self,
        _n: &mut impl NeighborSearch,
        _r: f64,
        _p: &[Point3<f64>],
        _s: f64,
    ) {
        unimplemented!("test fixtures set up neighbors directly, not via search")
    }
    fn iter(&self) -> impl Iterator<Item = &dyn Boundary> + '_ {
        self.entries.iter().map(|b| b as &dyn Boundary)
    }
    fn iter_mut(&mut self) -> impl Iterator<Item = &mut dyn Boundary> + '_ {
        self.entries.iter_mut().map(|b| b as &mut dyn Boundary)
    }
    #[cfg(feature = "parallel")]
    fn feature_iter(&self) -> impl IndexedParallelIterator<Item = &dyn Boundary> + '_ {
        self.entries.par_iter().map(|b| b as &dyn Boundary)
    }
    #[cfg(not(feature = "parallel"))]
    fn feature_iter(&self) -> impl Iterator<Item = &dyn Boundary> + '_ {
        self.entries.iter().map(|b| b as &dyn Boundary)
    }
    #[cfg(feature = "parallel")]
    fn feature_iter_mut(&mut self) -> impl IndexedParallelIterator<Item = &mut dyn Boundary> + '_ {
        self.entries.par_iter_mut().map(|b| b as &mut dyn Boundary)
    }
    #[cfg(not(feature = "parallel"))]
    fn feature_iter_mut(&mut self) -> impl Iterator<Item = &mut dyn Boundary> + '_ {
        self.entries.iter_mut().map(|b| b as &mut dyn Boundary)
    }
    fn get_visualization(&self, _s: &BoundaryVisualization) -> BoundaryVisualization {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
}

impl RigidBodyMotionHandling for MockBoundary {
    fn add_dynamic_boundary(
        &mut self,
        _mesh: &mut MeshContainer,
        _boundary: &DynamicBoundaryDef,
        _r: f64,
        _k: f64,
        _progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<(), BoundaryConstructionError> {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
    fn add_force(&mut self, force: &ForceOntoBoundary) {
        self.recorded_forces.push(RecordedForce {
            _id: force.id,
            force: force.force,
            _force_location: force.force_location,
        });
    }
    fn reset_extra_forces(&mut self) {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
    fn add_extra_force(&mut self, _force: &ForceOntoBoundary) {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
    fn commit_extra_force_and_torque_and_reset(&mut self) {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
    fn calculate_pred_velocities(&mut self, _time_increment: f64) {
        unimplemented!("not exercised by SESPHwSplitting tests")
    }
    fn step_forward_in_time(&mut self, _dt: f64) {}
    fn get_checkpoint(&self) -> BoundaryCheckpoint {
        BoundaryCheckpoint::default()
    }
    fn restore_from_checkpoint(&mut self, _s: &BoundaryCheckpoint) {}
}

// ─── new / measurement_info ─────────────────────────────────────────────

#[test]
fn measurement_info_is_all_zero_after_construction() {
    // The state equation is solved directly (not iteratively) and reports
    // no residual, so a fresh SESPHwSplitting surfaces the default
    // (all-zero) diagnostics. Its `stiffness` is configuration, not a
    // per-step diagnostic — it is echoed into measurements by
    // `MeasurementParameters`.
    let solver = SESPHwSplitting::new(&make_solver_params(500.0));
    let info = solver.measurement_info();
    assert_eq!(info.total_solver_iterations, 0);
    assert_eq!(info.fluid_solver_iterations, 0);
    assert_eq!(info.rigid_body_contact_solver_iterations, 0);
    assert_eq!(info.fluid_predicted_volume_error, 0.0);
    assert_eq!(info.contact_volume_error, 0.0);
    assert_eq!(info.contact_friction_error, 0.0);
}

// ─── resize_scratch ─────────────────────────────────────────────────────

#[test]
fn resize_scratch_does_not_panic_and_is_idempotent_with_solve_and_add_acceleration() {
    // `resize_scratch` itself has no publicly-observable state (the
    // resized buffer, `density_pred`, is private) — its only externally
    // checkable effect is that calling it manually beforehand doesn't
    // break a subsequent `solve_and_add_acceleration` call (which resizes
    // it again internally to the same length).
    let h = 1.0;
    let params = make_system_params(0.05, h, 0.3, 0.0);
    let mut solver = SESPHwSplitting::new(&make_solver_params(500.0));

    let mut fluid = with_solver_slots(fluid_with_at_least(1));
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    fluid.position[0] = Point3::origin();
    fluid.velocity[0] = Vector3::zeros();
    fluid.mass[0] = 0.5;
    fluid.acceleration[0] = Vector3::zeros();
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

    solver.resize_scratch(fluid.len());
    solver.resize_scratch(fluid.len()); // calling it twice must also be harmless

    let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
    let mut properties = dummy_properties();

    solver.set_acceleration::<CubicBSpline3D>(&mut fluid, &mut boundary, &params, &mut properties);

    assert!(fluid.pressure[0].is_finite());
}

// ─── solve_and_add_acceleration: contract checks ────────────────────────

// `solve_and_add_acceleration_on_an_isolated_particle_yields_zero_pressure`
// and `..._matches_manual_formula_for_a_compressed_pair` lived here as
// integration tests; they now exist 1:1 (same names, same contracts) in
// the module's internal test block of
// `sequential_acceleration_scheme/fluid/sesph_with_splitting.rs`.

#[test]
fn solve_and_add_acceleration_includes_boundary_contribution_without_reaction_force_for_static_boundaries()
 {
    let h = 1.0;
    let weighting = 0.5;
    let params = make_system_params(0.05, h, 0.3, weighting);
    let mut solver = SESPHwSplitting::new(&make_solver_params(500.0));

    let mut fluid = with_solver_slots(fluid_with_at_least(1));
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    fluid.position[0] = Point3::origin();
    fluid.velocity[0] = Vector3::zeros();
    fluid.mass[0] = 0.5;
    fluid.acceleration[0] = Vector3::zeros();
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

    let boundary_pos = Point3::new(0.2, 0.0, 0.0);
    // Production consumes the precomputed V_b * grad W contribution.
    let boundary_grad =
        0.01 * CubicBSpline3D::kernel_gradient(&vector(&boundary_pos, &fluid.position[0]), h);
    let mut boundary = MockBoundary::default();
    boundary.entries.push(MockBoundaryEntry {
        samples: vec![MockSample {
            position: boundary_pos,
            velocity: Vector3::zeros(),
            volume: 0.01,
        }],
        neighbors_normal: vec![vec![0]],
        center_of_mass: None, // static
        contribution_gradients: vec![vec![boundary_grad]],
        ..Default::default()
    });
    let mut properties = dummy_properties();

    solver.set_acceleration::<CubicBSpline3D>(&mut fluid, &mut boundary, &params, &mut properties);

    assert!(
        boundary.recorded_forces.is_empty(),
        "a static boundary must not receive a reaction force"
    );
}

// `solve_and_add_acceleration_registers_newtons_third_law_reaction_
// force_on_dynamic_boundaries` lived here as an integration test; the
// module's `solve_and_add_acceleration_registers_reaction_force_only_for_
// dynamic_boundaries` now covers the same contract (mirror formula,
// third-law balance, exactly one registration) in
// `sequential_acceleration_scheme/fluid/sesph_with_splitting.rs`.

// ─── Trait bounds / basic usability ─────────────────────────────────────

fn assert_implements_fluid_solver<T: FluidSolver>() {}

#[test]
fn sesph_with_splitting_implements_fluid_solver_and_is_cloneable() {
    assert_implements_fluid_solver::<SESPHwSplitting>();
    let solver = SESPHwSplitting::new(&make_solver_params(100.0));
    let cloned = solver.clone();
    assert_eq!(
        cloned.measurement_info().fluid_predicted_volume_error,
        solver.measurement_info().fluid_predicted_volume_error
    );
}
