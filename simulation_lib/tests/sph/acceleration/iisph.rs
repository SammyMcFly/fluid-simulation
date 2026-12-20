//! Integration tests for `IISPH`, exercising only its public API.
//! Private fields (`s_f`, `a_ff`) and private methods
//! (`set_diagonal_element`, `initialize`, `continue_solving`) are covered
//! separately in `iisph`'s own internal test module.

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
use simulation_lib::sph::acceleration::sequential_acceleration_scheme::fluid::TerminationCondition;
use simulation_lib::sph::acceleration::sequential_acceleration_scheme::fluid::{
    FluidSolver, IISPH,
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

fn make_solver_params(
    target_density_error: f64,
    relaxation_factor: f64,
    min_diagonal_element: f64,
) -> Parameters {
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
        stiffness: 0.0,
        target_fluid_volume_error: target_density_error,
        relaxation_factor,
        min_diagonal_element,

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
        // `time_increment` is private and can only be set indirectly by the
        // private `set_cfl_time_step` (called from `System::update()`),
        // which isn't reachable from this external test file. Under this
        // build, freshly constructed `SystemParameters` always start at
        // `time_increment == 0.0` — `dt` therefore cannot be honored here.
        // Tests that need an exact, nonzero `dt` to compute an independently
        // derived expected value are gated with
        // `#[cfg(not(feature = "cfl_time_step"))]` below.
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
/// declares `POSITION_SLOTS = 1`/`VELOCITY_SLOTS = 1` (see
/// `sequential_acceleration_scheme/fluid/iisph.rs`), so every test that calls
/// `set_source_term_vp`, `set_diagonal_element`, `resolve_pressure_globally`,
/// or `solve_and_add_acceleration` needs this — those methods index
/// `fluid.solver_position_slots[0]`/`solver_velocity_slots[0]`
/// unconditionally, even when `with_pred_positions == false`.
fn with_solver_slots(mut fluid: Fluid) -> Fluid {
    fluid.resize_slots(0, 0, 1, 1, 0);
    fluid
}

fn dummy_properties() -> CurrentSystemProperties {
    CurrentSystemProperties::default()
}

fn build_fluid_neighbor_list(positions: &[Point3<f64>], radius: f64) -> NeighborList {
    let mut ns = SpatialHashing::new(radius);
    let mut neighbor_list = NeighborList::new(positions.len());
    ns.rebuild_neighbor_list(radius, positions, positions, &mut neighbor_list);
    neighbor_list
}

// ─── Mock boundary (same pattern as the SESPH test suite) ──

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
        unimplemented!("not exercised by IISPH tests")
    }
    fn body_velocity_at(&self, _position: &Point3<f64>) -> Vector3<f64> {
        unimplemented!("not exercised by IISPH tests")
    }
    fn calculate_predicted_velocities(&mut self, _time_increment: f64) {
        unimplemented!("not exercised by IISPH tests")
    }
    fn predicted_velocity(&self) -> Vector3<f64> {
        unimplemented!("not exercised by IISPH tests")
    }
    fn predicted_angular_velocity(&self) -> Vector3<f64> {
        unimplemented!("not exercised by IISPH tests")
    }
    fn add_force(&mut self, _force: &ForceOntoBoundary) {
        // Gravity (Uniform mode) is registered at the *entry* level;
        // this mock deliberately discards it. The two-way pressure
        // reaction is what gets recorded at the handling level.
    }
    fn add_extra_force(&mut self, _force: &ForceOntoBoundary) {
        unimplemented!("not exercised by IISPH tests")
    }
    fn reset_extra_force(&mut self) {
        unimplemented!("not exercised by IISPH tests")
    }
    fn max_surface_speed(&self) -> f64 {
        unimplemented!("not exercised by IISPH tests")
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
        unimplemented!("not exercised by IISPH tests")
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
        unimplemented!("not exercised by IISPH tests")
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
        unimplemented!("not exercised by IISPH tests")
    }
    fn add_force(&mut self, force: &ForceOntoBoundary) {
        self.recorded_forces.push(RecordedForce {
            _id: force.id,
            force: force.force,
            _force_location: force.force_location,
        });
    }
    fn reset_extra_forces(&mut self) {
        unimplemented!("not exercised by IISPH tests")
    }
    fn add_extra_force(&mut self, _force: &ForceOntoBoundary) {
        unimplemented!("not exercised by IISPH tests")
    }
    fn commit_extra_force_and_torque_and_reset(&mut self) {
        unimplemented!("not exercised by IISPH tests")
    }
    fn calculate_pred_velocities(&mut self, _time_increment: f64) {
        unimplemented!("not exercised by IISPH tests")
    }
    fn step_forward_in_time(&mut self, _dt: f64) {}
    fn get_checkpoint(&self) -> BoundaryCheckpoint {
        BoundaryCheckpoint::default()
    }
    fn restore_from_checkpoint(&mut self, _s: &BoundaryCheckpoint) {}
}

// ─── new / measurement_info ─────────────────────────────────────────────

#[test]
fn new_copies_solver_parameters_from_parameters() {
    let solver = IISPH::new(&make_solver_params(0.05, 0.6, 1e-7));
    // `IISPH::new` stores the target as a *fraction* of the rest density
    // (the parameter file's percent value divided by 100).
    assert_eq!(solver.target_density_error, 0.0005);
    assert_eq!(solver.relaxation_factor, 0.6);
    assert_eq!(solver.min_diagonal_element, 1e-7);
    assert_eq!(solver.last_solver_iterations, 0);
    assert_eq!(solver.predicted_density_error, 0.0);
    assert!(solver.pressure_acc_f.is_empty());
}

#[test]
fn measurement_info_reflects_current_solver_state() {
    let mut solver = IISPH::new(&make_solver_params(0.05, 0.6, 1e-7));
    solver.last_solver_iterations = 7;
    solver.predicted_density_error = 0.03;

    let info = solver.measurement_info();
    // `SolverMeasurementInfo` carries *diagnostics* only — iterations and
    // the final residual (reported in *percent* of the rest density; the
    // solver's own fields store fractions). A fluid solver without a
    // contact stage reports zeros for the contact columns, and
    // configuration like the target/relaxation factor is no longer
    // surfaced here (it is echoed by `MeasurementParameters`).
    assert_eq!(info.fluid_solver_iterations, 7);
    assert_eq!(info.total_solver_iterations, 0);
    assert_eq!(info.rigid_body_contact_solver_iterations, 0);
    assert_eq!(info.fluid_predicted_volume_error, 3.0);
    assert_eq!(info.contact_volume_error, 0.0);
    assert_eq!(info.contact_friction_error, 0.0);
}

// ─── resize_scratch: publicly observable via pressure_acc_f ─────────────

#[test]
fn resize_scratch_resizes_the_public_pressure_acc_f_buffer() {
    let mut solver = IISPH::new(&make_solver_params(0.01, 0.5, 1e-9));
    solver.resize_scratch(4);
    assert_eq!(solver.pressure_acc_f.len(), 4);
    solver.resize_scratch(2);
    assert_eq!(solver.pressure_acc_f.len(), 2);
}

// ─── TerminationCondition: black-box control over iteration count ───────

#[test]
fn resolve_pressure_globally_after_iteration_zero_still_performs_one_sweep() {
    // `converged(AfterIteration(n), iteration)` only returns once
    // `iteration > n`, and the loop checks it *before* each sweep — so
    // `AfterIteration(0)` cannot skip the loop entirely; it pins the
    // one-sweep minimum (see the module tests pinning `converged`).
    let h = 1.0;
    let params = make_system_params(0.05, h, 0.3, 0.0);
    let mut solver = IISPH::new(&make_solver_params(0.01, 0.5, 1e-9));

    let mut fluid = with_solver_slots(fluid_with_at_least(1));
    // Park the background lattice away so particle 0 is the only active
    // sample at the origin, then rebuild the neighbor list to match.
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    fluid.position[0] = Point3::origin();
    fluid.volume[0] = rest_volume_for(0.3);
    fluid.mass[0] = 0.5;
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);
    solver.resize_scratch(fluid.len());

    let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();

    solver.set_source_term_vp::<CubicBSpline3D>(&fluid, &boundary, &params, false);
    solver.resolve_pressure_globally::<CubicBSpline3D>(
        &mut fluid,
        &mut boundary,
        &params,
        false,
        TerminationCondition::AfterIteration(0),
        true,
    );

    assert_eq!(solver.last_solver_iterations, 1);
}

#[test]
fn resolve_pressure_globally_after_iteration_runs_one_more_than_the_bound() {
    // `converged(AfterIteration(n), iteration)` only returns once
    // `iteration > n`, checked before each sweep: `AfterIteration(3)`
    // therefore performs four sweeps, not three.
    let h = 1.0;
    let params = make_system_params(0.05, h, 0.3, 0.0);
    let mut solver = IISPH::new(&make_solver_params(0.01, 0.5, 1e-9));

    let mut fluid = with_solver_slots(fluid_with_at_least(1));
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    fluid.position[0] = Point3::origin();
    fluid.volume[0] = rest_volume_for(0.3) * 0.5;
    fluid.mass[0] = 0.5;
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);
    solver.resize_scratch(fluid.len());

    let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();

    solver.set_source_term_vp::<CubicBSpline3D>(&fluid, &boundary, &params, false);
    solver.resolve_pressure_globally::<CubicBSpline3D>(
        &mut fluid,
        &mut boundary,
        &params,
        false,
        TerminationCondition::AfterIteration(3),
        true,
    );

    assert_eq!(solver.last_solver_iterations, 4);
}

// ─── resolve_pressure_globally: pressure clamping (end-to-end, exact) ────

#[test]
fn resolve_pressure_globally_clamps_negative_pressure_to_zero_on_expansion() {
    // Isolated fluid particle + one static boundary neighbor is the only
    // way to get a_ff != 0 without also needing a second fluid particle.
    // `AfterIteration(0)` performs exactly one Jacobi sweep after
    // `initialize`; both clamp the pressure to zero whenever it would go
    // negative, so the expansion case stays at zero throughout.
    let h = 1.0;
    let weighting = 0.5;
    let params = make_system_params(0.05, h, 0.3, weighting);
    let mut solver = IISPH::new(&make_solver_params(0.01, 0.5, 1e-9));

    let mut fluid = with_solver_slots(fluid_with_at_least(1));
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    fluid.position[0] = Point3::origin();
    fluid.velocity[0] = Vector3::zeros();
    fluid.solver_velocity_slots[0][0] = Vector3::zeros();
    fluid.acceleration[0] = Vector3::zeros();
    fluid.volume[0] = rest_volume_for(0.3) * 2.0; // expanded -> s_f > 0
    fluid.mass[0] = 0.5;
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);
    solver.resize_scratch(fluid.len());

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
        center_of_mass: None,
        contribution_gradients: vec![vec![boundary_grad]],
        ..Default::default()
    });

    solver.set_source_term_vp::<CubicBSpline3D>(&fluid, &boundary, &params, false);
    solver.resolve_pressure_globally::<CubicBSpline3D>(
        &mut fluid,
        &mut boundary,
        &params,
        false,
        TerminationCondition::AfterIteration(0),
        true, // clamp_pressure
    );

    assert_eq!(
        fluid.pressure[0], 0.0,
        "expansion should never produce negative pressure when clamp_pressure is true"
    );
}

#[cfg(not(feature = "cfl_time_step"))]
#[test]
fn resolve_pressure_globally_matches_manual_formula_on_compression() {
    let h = 1.0;
    let weighting = 0.5;
    let dt = 0.05;
    let params = make_system_params(dt, h, 0.3, weighting);
    let mut solver = IISPH::new(&make_solver_params(0.01, 0.5, 1e-9));

    let mut fluid = with_solver_slots(fluid_with_at_least(1));
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    fluid.position[0] = Point3::origin();
    fluid.velocity[0] = Vector3::zeros();
    fluid.solver_velocity_slots[0][0] = Vector3::zeros();
    fluid.acceleration[0] = Vector3::zeros();
    let volume = rest_volume_for(0.3) * 0.5; // compressed -> s_f < 0
    fluid.volume[0] = volume;
    fluid.mass[0] = 0.5;
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);
    solver.resize_scratch(fluid.len());

    let boundary_pos = Point3::new(0.2, 0.0, 0.0);
    let boundary_vol = 0.01;
    // Production consumes the precomputed V_b * grad W contribution.
    let boundary_grad = boundary_vol
        * CubicBSpline3D::kernel_gradient(&vector(&boundary_pos, &fluid.position[0]), h);
    let mut boundary = MockBoundary::default();
    boundary.entries.push(MockBoundaryEntry {
        samples: vec![MockSample {
            position: boundary_pos,
            velocity: Vector3::zeros(),
            volume: boundary_vol,
        }],
        neighbors_normal: vec![vec![0]],
        center_of_mass: None,
        contribution_gradients: vec![vec![boundary_grad]],
        ..Default::default()
    });

    solver.set_source_term_vp::<CubicBSpline3D>(&fluid, &boundary, &params, false);
    solver.resolve_pressure_globally::<CubicBSpline3D>(
        &mut fluid,
        &mut boundary,
        &params,
        false,
        TerminationCondition::AfterIteration(0),
        true,
    );

    let r_vec = vector(&boundary_pos, &fluid.position[0]);
    let sum_boundary = boundary_vol * CubicBSpline3D::kernel_gradient(&r_vec, h);
    let c_f = -fluid.mass[0].recip() * fluid.volume[0] * (2.0 * weighting * sum_boundary);
    let a_ff = dt.powi(2) * c_f.dot(&sum_boundary);
    let s_f = 1.0 - rest_volume_for(0.3) / volume;
    // `initialize` assigns p = relaxation * s_f / a_ff (clamped at 0);
    // the single Jacobi sweep afterwards (all `AfterIteration(0)` ever
    // buys) adds relaxation * (s_f - a_dot_p_f) / a_ff, and in this
    // fixture a_dot_p_f == a_ff * p — so the closed form of one
    // initialize pass plus one Jacobi sweep is
    // (1 - relaxation) * p_0 + relaxation * s_f / a_ff (still clamped).
    let omega = 0.5; // relaxation_factor requested via make_solver_params
    let p_after_initialize = (omega * s_f / a_ff).max(0.0);
    let expected_pressure = ((1.0 - omega) * p_after_initialize + omega * s_f / a_ff).max(0.0);

    assert!(
        (fluid.pressure[0] - expected_pressure).abs() < 1e-9,
        "expected {expected_pressure}, got {}",
        fluid.pressure[0]
    );
    assert!(
        fluid.pressure[0] > 0.0,
        "compression should yield positive pressure"
    );
}

// ─── solve_and_add_acceleration: end-to-end contract checks ─────────────

#[test]
fn solve_and_add_acceleration_on_an_isolated_particle_at_rest_volume_is_a_noop() {
    // An isolated particle (no fluid or boundary neighbors) can never get
    // a nonzero diagonal element, so regardless of the termination
    // condition it always ends up with zero pressure and therefore zero
    // pressure acceleration — the pre-existing acceleration must survive
    // untouched.
    let h = 1.0;
    let params = make_system_params(0.05, h, 0.3, 0.0);
    let mut solver = IISPH::new(&make_solver_params(0.01, 0.5, 1e-9));

    let mut fluid = with_solver_slots(fluid_with_at_least(1));
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    for v in fluid.volume.iter_mut() {
        *v = rest_volume_for(0.3);
    }

    fluid.position[0] = Point3::origin();
    fluid.velocity[0] = Vector3::zeros();
    fluid.volume[0] = rest_volume_for(0.3);
    fluid.mass[0] = 0.5;
    let preexisting = Vector3::new(0.0, 0.0, -9.81);
    fluid.acceleration[0] = preexisting;
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

    let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
    let mut properties = dummy_properties();

    solver.set_acceleration::<CubicBSpline3D>(&mut fluid, &mut boundary, &params, &mut properties);

    assert_eq!(fluid.pressure[0], 0.0);
    assert_eq!(fluid.acceleration[0], preexisting);
    // `converged` only lets `TargetDensityError` stop once
    // `solver_iteration > 2`, so even a from-the-start-converged system
    // performs exactly three sweeps (see `converged`'s pinned contract).
    assert_eq!(solver.last_solver_iterations, 3);
    assert_eq!(solver.predicted_density_error, 0.0);
}

#[test]
fn solve_and_add_acceleration_registers_reaction_force_exactly_once_on_a_dynamic_boundary() {
    // Even though `resolve_pressure_globally` internally probes an
    // intermediate pressure field over multiple CG iterations, only the
    // FINAL `add_pressure_acceleration` call (with `custom_target ==
    // None`) at the end of `solve_and_add_acceleration` may register a
    // reaction force — not once per iteration.
    let h = 1.0;
    let weighting = 1.0;
    let params = make_system_params(0.05, h, 0.3, weighting);
    let mut solver = IISPH::new(&make_solver_params(0.01, 0.5, 1e-9));

    let mut fluid = with_solver_slots(fluid_with_at_least(1));
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    for v in fluid.volume.iter_mut() {
        *v = rest_volume_for(0.3);
    }

    fluid.position[0] = Point3::origin();
    fluid.velocity[0] = Vector3::zeros();
    fluid.volume[0] = rest_volume_for(0.3) * 0.5;
    fluid.mass[0] = 0.5;
    fluid.acceleration[0] = Vector3::zeros();
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

    let boundary_pos = Point3::new(0.2, 0.0, 0.0);
    // Production consumes the precomputed V_b * grad W contribution; the
    // dynamic entry's mass is probed by `add_gravity_acceleration`.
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
        center_of_mass: Some(Point3::new(5.0, 0.0, 0.0)), // dynamic
        mass: Some(2.0),
        contribution_gradients: vec![vec![boundary_grad]],
        ..Default::default()
    });
    let mut properties = dummy_properties();

    solver.set_acceleration::<CubicBSpline3D>(&mut fluid, &mut boundary, &params, &mut properties);

    assert_eq!(
        boundary.recorded_forces.len(),
        1,
        "expected exactly one reaction force, not one per CG iteration"
    );
    // Newton's third law at the boundary: gravity (Uniform, -z) has to be
    // subtracted first — it never reaches the reaction recording (it is
    // registered at the *entry* level, which this mock discards).
    let gravity = Vector3::new(0.0, 0.0, -9.81);
    let a_from_boundary = fluid.acceleration[0] - gravity;
    let force_on_fluid = fluid.mass[0] * a_from_boundary;
    assert!((boundary.recorded_forces[0].force - (-force_on_fluid)).norm() < 1e-9);
}

// ─── Trait bounds / basic usability ─────────────────────────────────────

fn assert_implements_fluid_solver<T: FluidSolver>() {}

#[test]
fn iisph_implements_fluid_solver_and_is_cloneable() {
    assert_implements_fluid_solver::<IISPH>();
    let mut solver = IISPH::new(&make_solver_params(0.02, 0.5, 1e-9));
    solver.last_solver_iterations = 3;
    let cloned = solver.clone();
    assert_eq!(cloned.last_solver_iterations, 3);
}
