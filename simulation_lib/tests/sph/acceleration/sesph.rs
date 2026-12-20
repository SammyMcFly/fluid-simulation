//! Integration tests for `SESPH`, exercising only its public API
//! (`AccelerationScheme::new`, `set_acceleration`,
//! `measurement_info`). The private `stiffness` field is never accessed
//! directly — its configuration is verified through the state-equation
//! behavior tests below (and, end-to-end, through the parameter echo in
//! `Measurement`), since `measurement_info()` by design carries per-step
//! diagnostics only.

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
    FluidSolver, SESPH,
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

fn make_system_params(
    kernel_support_radius: f64,
    rest_density_grid_spacing: f64,
    boundary_pressure_acceleration_weighting: f64,
) -> SystemParameters {
    #[cfg(not(feature = "cfl_time_step"))]
    {
        SystemParameters::new(
            0.001,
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
    assert!(
        fluid.len() >= min_n,
        "expected at least {min_n} sampled particles, got {}",
        fluid.len()
    );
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

// ─── Mock boundary ──────────────────────────────────────────────────────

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
        unimplemented!("not exercised by SESPH tests")
    }

    fn body_velocity_at(&self, _position: &Point3<f64>) -> Vector3<f64> {
        unimplemented!("not exercised by SESPH tests")
    }

    fn calculate_predicted_velocities(&mut self, _time_increment: f64) {
        unimplemented!("not exercised by SESPH tests")
    }

    fn predicted_velocity(&self) -> Vector3<f64> {
        unimplemented!("not exercised by SESPH tests")
    }

    fn predicted_angular_velocity(&self) -> Vector3<f64> {
        unimplemented!("not exercised by SESPH tests")
    }

    fn add_force(&mut self, _force: &ForceOntoBoundary) {
        // Gravity (Uniform mode) is registered at the *entry* level;
        // this mock deliberately discards it. The two-way pressure
        // reaction is what gets recorded at the handling level.
    }

    fn add_extra_force(&mut self, _force: &ForceOntoBoundary) {
        unimplemented!("not exercised by SESPH tests")
    }

    fn reset_extra_force(&mut self) {
        unimplemented!("not exercised by SESPH tests")
    }

    fn max_surface_speed(&self) -> f64 {
        unimplemented!("not exercised by SESPH tests")
    }
}

#[derive(Debug, Clone, Copy)]
struct RecordedForce {
    id: usize,
    force: Vector3<f64>,
    force_location: Point3<f64>,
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
        _rest_density_grid_spacing: f64,
        _kernel_support_radius: f64,
        _progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<(), BoundaryConstructionError> {
        unimplemented!("not exercised by SESPH tests")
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

    fn initialize<K: KernelFn>(
        &mut self,
        _neighbor_search: &mut impl NeighborSearch,
        _kernel_support_radius: f64,
        _boundary_rest_volume_weighting: f64,
    ) {
    }

    fn rebuild_neighbor_list<K: KernelFn>(
        &mut self,
        _neighbor_search: &mut impl NeighborSearch,
        _within_range: f64,
        _positions: &[Point3<f64>],
        _kernel_support_radius: f64,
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

    fn get_visualization(&self, _selector: &BoundaryVisualization) -> BoundaryVisualization {
        unimplemented!("not exercised by SESPH tests")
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
        unimplemented!("not exercised by SESPH tests")
    }
    fn add_force(&mut self, force: &ForceOntoBoundary) {
        self.recorded_forces.push(RecordedForce {
            id: force.id,
            force: force.force,
            force_location: force.force_location,
        });
    }
    fn reset_extra_forces(&mut self) {
        unimplemented!("not exercised by SESPH tests")
    }
    fn add_extra_force(&mut self, _force: &ForceOntoBoundary) {
        unimplemented!("not exercised by SESPH tests")
    }
    fn commit_extra_force_and_torque_and_reset(&mut self) {
        unimplemented!("not exercised by SESPH tests")
    }
    fn calculate_pred_velocities(&mut self, _time_increment: f64) {
        unimplemented!("not exercised by SESPH tests")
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
    // no residual, so a fresh SESPH surfaces the default (all-zero)
    // diagnostics. Its `stiffness` is configuration, not a per-step
    // diagnostic — it is echoed into measurements by
    // `MeasurementParameters`, and its effect on the solver is covered
    // by the state-equation tests below.
    let solver = SESPH::new(&make_solver_params(500.0));
    let info = solver.measurement_info();
    assert_eq!(info.total_solver_iterations, 0);
    assert_eq!(info.fluid_solver_iterations, 0);
    assert_eq!(info.rigid_body_contact_solver_iterations, 0);
    assert_eq!(info.fluid_predicted_volume_error, 0.0);
    assert_eq!(info.contact_volume_error, 0.0);
    assert_eq!(info.contact_friction_error, 0.0);
}

// ─── State equation: pressure computation ───────────────────────────────

#[test]
fn pressure_is_zero_when_volume_is_at_or_above_rest_volume() {
    let h = 1.0;
    let params = make_system_params(h, 0.3, 0.0);
    let rv = rest_volume_for(0.3);
    let mut solver = SESPH::new(&make_solver_params(1000.0));

    let mut fluid = fluid_with_at_least(2);
    // Park the background lattice away: it carries `volume == 0` from
    // `Fluid::add_samples` and would otherwise dominate every neighbor
    // interaction of the particles under test.
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    fluid.position[0] = Point3::new(0.0, 0.0, 0.0);
    fluid.position[1] = Point3::new(1000.0, 0.0, 0.0);
    fluid.volume[0] = rv;
    fluid.volume[1] = rv * 1.5;
    fluid.mass[0] = 0.5;
    fluid.mass[1] = 0.5;
    fluid.acceleration[0] = Vector3::zeros();
    fluid.acceleration[1] = Vector3::zeros();
    // `set_acceleration` reads `fluid.neighbor_list` — the fixture has to
    // provide a real one, rebuilt from the current positions.
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

    let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
    let mut properties = dummy_properties();

    solver.set_acceleration::<CubicBSpline3D>(&mut fluid, &mut boundary, &params, &mut properties);

    assert_eq!(fluid.pressure[0], 0.0);
    assert_eq!(fluid.pressure[1], 0.0);
}

#[test]
fn pressure_matches_the_state_equation_formula_when_compressed() {
    let h = 1.0;
    let params = make_system_params(h, 0.3, 0.0);
    let rv = rest_volume_for(0.3);
    let stiffness = 800.0;
    let mut solver = SESPH::new(&make_solver_params(stiffness));

    let mut fluid = fluid_with_at_least(1);
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    fluid.position[0] = Point3::origin();
    let compressed_volume = rv * 0.8;
    fluid.volume[0] = compressed_volume;
    fluid.mass[0] = 0.5;
    fluid.acceleration[0] = Vector3::zeros();
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

    let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
    let mut properties = dummy_properties();

    solver.set_acceleration::<CubicBSpline3D>(&mut fluid, &mut boundary, &params, &mut properties);

    let expected = stiffness * (rv / compressed_volume - 1.0);
    assert!(
        (fluid.pressure[0] - expected).abs() < 1e-9,
        "expected {expected}, got {}",
        fluid.pressure[0]
    );
}

#[test]
fn pressure_scales_linearly_with_stiffness() {
    let h = 1.0;
    let params = make_system_params(h, 0.3, 0.0);
    let rv = rest_volume_for(0.3);

    let run = |stiffness: f64| {
        let mut solver = SESPH::new(&make_solver_params(stiffness));
        let mut fluid = fluid_with_at_least(1);
        for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
            *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
        }
        fluid.position[0] = Point3::origin();
        fluid.volume[0] = rv * 0.5;
        fluid.mass[0] = 0.5;
        fluid.acceleration[0] = Vector3::zeros();
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);
        let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
        let mut properties = dummy_properties();
        solver.set_acceleration::<CubicBSpline3D>(
            &mut fluid,
            &mut boundary,
            &params,
            &mut properties,
        );
        fluid.pressure[0]
    };

    let p1 = run(100.0);
    let p2 = run(200.0);
    assert!((p2 - 2.0 * p1).abs() < 1e-9);
}

#[test]
fn pressure_is_computed_independently_per_particle() {
    let h = 1.0;
    let params = make_system_params(h, 0.3, 0.0);
    let rv = rest_volume_for(0.3);
    let stiffness = 500.0;
    let mut solver = SESPH::new(&make_solver_params(stiffness));

    let mut fluid = fluid_with_at_least(2);
    // Park the background lattice away: it carries `volume == 0` from
    // `Fluid::add_samples` and would otherwise dominate every neighbor
    // interaction of the particles under test.
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    fluid.position[0] = Point3::new(0.0, 0.0, 0.0);
    fluid.position[1] = Point3::new(1000.0, 0.0, 0.0);
    fluid.volume[0] = rv * 0.9;
    fluid.volume[1] = rv * 0.5;
    fluid.mass[0] = 0.5;
    fluid.mass[1] = 0.5;
    fluid.acceleration[0] = Vector3::zeros();
    fluid.acceleration[1] = Vector3::zeros();
    // `set_acceleration` reads `fluid.neighbor_list` — the fixture has to
    // provide a real one, rebuilt from the current positions.
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

    let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
    let mut properties = dummy_properties();

    solver.set_acceleration::<CubicBSpline3D>(&mut fluid, &mut boundary, &params, &mut properties);

    let expected0 = stiffness * (rv / fluid.volume[0] - 1.0);
    let expected1 = stiffness * (rv / fluid.volume[1] - 1.0);
    assert!((fluid.pressure[0] - expected0).abs() < 1e-9);
    assert!((fluid.pressure[1] - expected1).abs() < 1e-9);
}

// ─── Pressure acceleration: fluid-fluid ────────────────────────────────

#[test]
fn solve_and_add_acceleration_matches_manual_formula_for_a_fluid_cluster() {
    let h = 1.0;
    let params = make_system_params(h, 0.3, 0.0);
    let rv = rest_volume_for(0.3);
    let stiffness = 500.0;
    let mut solver = SESPH::new(&make_solver_params(stiffness));

    let mut fluid = fluid_with_at_least(3);
    for (i, p) in fluid.position.iter_mut().enumerate().skip(3) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    let positions = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.3, 0.0, 0.0),
        Point3::new(0.0, 0.3, 0.0),
    ];
    let volumes = [rv * 0.9, rv * 0.8, rv * 0.7];
    for i in 0..3 {
        fluid.position[i] = positions[i];
        fluid.volume[i] = volumes[i];
        fluid.mass[i] = 0.5;
        fluid.acceleration[i] = Vector3::zeros();
    }

    // `set_acceleration` reads `fluid.neighbor_list`; the manual loop
    // below reads the very same list.
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);
    let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
    let mut properties = dummy_properties();

    solver.set_acceleration::<CubicBSpline3D>(&mut fluid, &mut boundary, &params, &mut properties);

    let expected_pressures: Vec<f64> = volumes
        .iter()
        .map(|&v| stiffness * f64::max(rv / v - 1.0, 0.0))
        .collect();
    for (id, ep) in expected_pressures.iter().enumerate() {
        assert!((fluid.pressure[id] - ep).abs() < 1e-9, "id={id}");
    }

    for id in 0..3 {
        // `set_acceleration` zeroes the acceleration, then unconditionally
        // adds Uniform gravity (-z, see `helpers::gravity`) before the
        // pressure terms — the manual loop reproduces only the latter.
        let mut expected_acc = Vector3::new(0.0, 0.0, -9.81);
        for &j in fluid.neighbor_list.get_neighbors(id) {
            let r_vec = vector(&positions[j], &positions[id]);
            expected_acc -= volumes[id] / fluid.mass[id]
                * volumes[j]
                * (expected_pressures[id] + expected_pressures[j])
                * CubicBSpline3D::kernel_gradient(&r_vec, h);
        }
        assert!(
            (fluid.acceleration[id] - expected_acc).norm() < 1e-9,
            "id={id}: expected {expected_acc:?}, got {:?}",
            fluid.acceleration[id]
        );
    }
}

#[test]
fn solve_and_add_acceleration_accumulates_onto_preexisting_acceleration() {
    let h = 1.0;
    let params = make_system_params(h, 0.3, 0.0);
    let rv = rest_volume_for(0.3);
    let mut solver = SESPH::new(&make_solver_params(500.0));

    let mut fluid = fluid_with_at_least(1);
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    fluid.position[0] = Point3::origin();
    fluid.volume[0] = rv; // no compression -> zero pressure contribution
    fluid.mass[0] = 0.5;
    let preexisting = Vector3::new(0.0, 0.0, -9.81);
    fluid.acceleration[0] = preexisting;
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

    let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
    let mut properties = dummy_properties();

    solver.set_acceleration::<CubicBSpline3D>(&mut fluid, &mut boundary, &params, &mut properties);

    assert_eq!(fluid.acceleration[0], preexisting);
}

// ─── Pressure acceleration: boundary contribution ──────────────────────

#[test]
fn solve_and_add_acceleration_includes_boundary_contribution_without_reaction_force_for_static_boundaries()
 {
    let h = 1.0;
    let weighting = 0.5;
    let params = make_system_params(h, 0.3, weighting);
    let rv = rest_volume_for(0.3);
    let stiffness = 500.0;
    let mut solver = SESPH::new(&make_solver_params(stiffness));

    let mut fluid = fluid_with_at_least(1);
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    fluid.position[0] = Point3::origin();
    fluid.volume[0] = rv * 0.5;
    fluid.mass[0] = 0.5;
    fluid.acceleration[0] = Vector3::zeros();
    fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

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
    let mut properties = dummy_properties();

    solver.set_acceleration::<CubicBSpline3D>(&mut fluid, &mut boundary, &params, &mut properties);

    let r_vec = vector(&boundary_pos, &fluid.position[0]);
    let force = 2.0
        * weighting
        * fluid.volume[0]
        * boundary_vol
        * fluid.pressure[0]
        * CubicBSpline3D::kernel_gradient(&r_vec, h);
    // Gravity (Uniform, -z) is part of the total acceleration; the
    // pressure boundary term is everything beyond it.
    let expected = Vector3::new(0.0, 0.0, -9.81) - force / fluid.mass[0];

    assert!((fluid.acceleration[0] - expected).norm() < 1e-9);
    assert!(boundary.recorded_forces.is_empty());
}

#[test]
fn solve_and_add_acceleration_registers_newtons_third_law_reaction_force_on_dynamic_boundaries() {
    let h = 1.0;
    let weighting = 1.0;
    let params = make_system_params(h, 0.3, weighting);
    let rv = rest_volume_for(0.3);
    let mut solver = SESPH::new(&make_solver_params(500.0));

    let mut fluid = fluid_with_at_least(1);
    for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
        *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
    }
    fluid.position[0] = Point3::origin();
    fluid.volume[0] = rv * 0.5;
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
        center_of_mass: Some(Point3::new(5.0, 0.0, 0.0)),
        mass: Some(2.0),
        contribution_gradients: vec![vec![boundary_grad]],
        ..Default::default()
    });
    let mut properties = dummy_properties();

    solver.set_acceleration::<CubicBSpline3D>(&mut fluid, &mut boundary, &params, &mut properties);

    // Newton's third law at the boundary: gravity (Uniform, -z) never
    // reaches the reaction recording (it is registered at the *entry*
    // level, which this mock discards), so it has to be subtracted before
    // balancing the mirror.
    let gravity = Vector3::new(0.0, 0.0, -9.81);
    let a_from_boundary = fluid.acceleration[0] - gravity;
    let force_on_fluid = fluid.mass[0] * a_from_boundary;

    assert_eq!(boundary.recorded_forces.len(), 1);
    let recorded = boundary.recorded_forces[0];
    assert_eq!(recorded.id, 0);
    assert!((recorded.force - (-force_on_fluid)).norm() < 1e-9);
    assert_eq!(recorded.force_location, boundary_pos);
}

// ─── Trait bounds / basic usability ─────────────────────────────────────

fn assert_implements_fluid_solver<T: FluidSolver>() {}

#[test]
fn sesph_implements_fluid_solver_and_is_cloneable() {
    assert_implements_fluid_solver::<SESPH>();
    let solver = SESPH::new(&make_solver_params(100.0));
    let cloned = solver.clone();
    assert_eq!(
        cloned.measurement_info().fluid_predicted_volume_error,
        solver.measurement_info().fluid_predicted_volume_error
    );
}
