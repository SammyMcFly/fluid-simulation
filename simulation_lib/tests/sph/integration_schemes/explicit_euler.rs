//! Integration tests for `ExplicitEuler`, exercising only its public API.
//!
//! Contrasts directly with `EulerCromer`: here the position update must use
//! the *old* velocity (from the start of the step), not the newly updated
//! one — that's the defining difference between plain explicit Euler and
//! semi-implicit (Euler-Cromer) integration.

use nalgebra::{Point3, Vector3};
use parry3d_f64::math::Vec3;
use parry3d_f64::shape::{TriMesh, TriMeshFlags};
use simulation_lib::sph::fluid::{Fluid, Len};
use simulation_lib::sph::integration_schemes::{ExplicitEuler, IntegrationScheme};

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

fn fluid_with_at_least(min_n: usize) -> Fluid {
    let mesh = cube_trimesh(4.0);
    let mut fluid = Fluid::new();
    fluid
        .add_samples(&mesh, 0, 1000.0, 0.5)
        .expect("fixture samples a volume");
    assert!(
        fluid.len() >= min_n,
        "expected at least {min_n} sampled particles, got {}",
        fluid.len()
    );
    fluid
}

fn set_particle_state(
    fluid: &mut Fluid,
    id: usize,
    position: Point3<f64>,
    velocity: Vector3<f64>,
    acceleration: Vector3<f64>,
) {
    fluid.position[id] = position;
    fluid.velocity[id] = velocity;
    fluid.acceleration[id] = acceleration;
}

fn assert_point_approx(actual: Point3<f64>, expected: Point3<f64>, eps: f64) {
    assert!(
        (actual - expected).norm() < eps,
        "expected {expected:?}, got {actual:?}"
    );
}

fn assert_vector_approx(actual: Vector3<f64>, expected: Vector3<f64>, eps: f64) {
    assert!(
        (actual - expected).norm() < eps,
        "expected {expected:?}, got {actual:?}"
    );
}

// ─── Basic explicit-Euler formula ──────────────────────────────────────────

#[test]
fn single_particle_matches_explicit_euler_update() {
    let mut fluid = fluid_with_at_least(1);
    let pos0 = Point3::new(1.0, 2.0, 3.0);
    let vel0 = Vector3::new(0.5, -0.5, 1.0);
    let acc0 = Vector3::new(2.0, 0.0, -9.81);
    set_particle_state(&mut fluid, 0, pos0, vel0, acc0);

    let dt = 0.1;
    let expected_pos = pos0 + dt * vel0;
    let expected_vel = vel0 + dt * acc0;

    let mut scheme = ExplicitEuler;
    scheme.integrate(&mut fluid, dt);

    assert_point_approx(fluid.position[0], expected_pos, 1e-9);
    assert_vector_approx(fluid.velocity[0], expected_vel, 1e-9);
}

// ─── The defining "fully explicit" property ───────────────────────────────

#[test]
fn position_update_uses_the_old_velocity_not_the_new_one() {
    // This is what distinguishes plain explicit Euler from Euler-Cromer
    // (semi-implicit Euler): position must be advanced using the velocity
    // from the *start* of the step, not the velocity already updated with
    // the current acceleration. With acc != 0 the two schemes diverge, so
    // this pins down which one is actually implemented here.
    let mut fluid = fluid_with_at_least(1);
    let pos0 = Point3::new(0.0, 0.0, 0.0);
    let vel0 = Vector3::new(1.0, 0.0, 0.0);
    let acc0 = Vector3::new(10.0, 0.0, 0.0);
    set_particle_state(&mut fluid, 0, pos0, vel0, acc0);

    let dt = 1.0;
    let explicit_euler_pos = pos0 + dt * vel0; // = (1, 0, 0), expected
    let semi_implicit_pos = pos0 + dt * (vel0 + dt * acc0); // = (11, 0, 0), NOT expected

    let mut scheme = ExplicitEuler;
    scheme.integrate(&mut fluid, dt);

    assert_point_approx(fluid.position[0], explicit_euler_pos, 1e-9);
    assert!(
        (fluid.position[0] - semi_implicit_pos).norm() > 1e-6,
        "result matches semi-implicit Euler, not plain explicit Euler: {:?}",
        fluid.position[0]
    );
}

// ─── Degenerate cases ───────────────────────────────────────────────────────

#[test]
fn zero_acceleration_reduces_to_straight_line_motion() {
    let mut fluid = fluid_with_at_least(1);
    let pos0 = Point3::new(0.0, 0.0, 0.0);
    let vel0 = Vector3::new(2.0, -1.0, 0.5);
    set_particle_state(&mut fluid, 0, pos0, vel0, Vector3::zeros());

    let dt = 0.3;
    let mut scheme = ExplicitEuler;
    scheme.integrate(&mut fluid, dt);

    assert_vector_approx(fluid.velocity[0], vel0, 1e-9);
    assert_point_approx(fluid.position[0], pos0 + dt * vel0, 1e-9);
}

#[test]
fn zero_time_step_leaves_position_and_velocity_unchanged() {
    let mut fluid = fluid_with_at_least(1);
    let pos0 = Point3::new(4.0, -2.0, 1.0);
    let vel0 = Vector3::new(1.0, 2.0, 3.0);
    let acc0 = Vector3::new(-5.0, 0.0, 9.81);
    set_particle_state(&mut fluid, 0, pos0, vel0, acc0);

    let mut scheme = ExplicitEuler;
    scheme.integrate(&mut fluid, 0.0);

    assert_eq!(fluid.velocity[0], vel0);
    assert_eq!(fluid.position[0], pos0);
}

// ─── Contract: acceleration is read, never modified ────────────────────────

#[test]
fn integrate_does_not_modify_acceleration() {
    let mut fluid = fluid_with_at_least(1);
    let acc0 = Vector3::new(3.0, -4.0, 5.0);
    set_particle_state(&mut fluid, 0, Point3::origin(), Vector3::zeros(), acc0);

    let mut scheme = ExplicitEuler;
    scheme.integrate(&mut fluid, 0.05);

    assert_eq!(fluid.acceleration[0], acc0);
}

// ─── Contract: no `Fluid`-level scratch slots required ─────────────────────

#[test]
fn explicit_euler_requires_no_integrator_slots() {
    // Unlike `Verlet` (which needs one persistent position slot to hold
    // x(t-1) across calls), `ExplicitEuler`'s update is purely local per
    // particle — the pre-step position/velocity are captured inside
    // `integrate` itself (`let pos_prev = *id_pos_now;`) and never need to
    // survive in a `Fluid`-owned buffer. This is what lets
    // `POSITION_SLOTS`/`VELOCITY_SLOTS` stay at the `IntegrationScheme`
    // trait's default of `0`.
    assert_eq!(ExplicitEuler::POSITION_SLOTS, 0);
    assert_eq!(ExplicitEuler::VELOCITY_SLOTS, 0);
}

#[test]
fn integrate_works_without_resize_slots_ever_being_called() {
    // Corollary of the above, made explicit: every test in this file
    // already relies on this implicitly (none of them call
    // `Fluid::resize_slots`) — this test just states the contract directly,
    // so a future change that accidentally makes `integrate` depend on a
    // sized slot pool fails loudly here instead of only in some other
    // scheme's test file.
    let mut fluid = fluid_with_at_least(1);
    assert!(fluid.integrator_position_slots.is_empty());
    assert!(fluid.integrator_velocity_slots.is_empty());

    set_particle_state(
        &mut fluid,
        0,
        Point3::new(1.0, 1.0, 1.0),
        Vector3::new(0.2, 0.3, 0.4),
        Vector3::new(1.0, 0.0, 0.0),
    );

    let mut scheme = ExplicitEuler;
    scheme.integrate(&mut fluid, 0.1); // must not panic
}

// ─── Multiple particles are independent ────────────────────────────────────

#[test]
fn multiple_particles_are_updated_independently() {
    let mut fluid = fluid_with_at_least(2);

    let pos_a = Point3::new(0.0, 0.0, 0.0);
    let vel_a = Vector3::new(1.0, 0.0, 0.0);
    let acc_a = Vector3::new(1.0, 0.0, 0.0);
    set_particle_state(&mut fluid, 0, pos_a, vel_a, acc_a);

    let pos_b = Point3::new(5.0, 5.0, 5.0);
    let vel_b = Vector3::new(0.0, -2.0, 0.0);
    let acc_b = Vector3::new(0.0, 0.0, 3.0);
    set_particle_state(&mut fluid, 1, pos_b, vel_b, acc_b);

    let dt = 0.2;
    let mut scheme = ExplicitEuler;
    scheme.integrate(&mut fluid, dt);

    assert_point_approx(fluid.position[0], pos_a + dt * vel_a, 1e-9);
    assert_vector_approx(fluid.velocity[0], vel_a + dt * acc_a, 1e-9);
    assert_point_approx(fluid.position[1], pos_b + dt * vel_b, 1e-9);
    assert_vector_approx(fluid.velocity[1], vel_b + dt * acc_b, 1e-9);
}

// ─── Multi-step composition ────────────────────────────────────────────────

#[test]
fn repeated_steps_under_constant_acceleration_match_the_manual_recurrence() {
    let mut fluid = fluid_with_at_least(1);
    let g = Vector3::new(0.0, 0.0, -9.81);
    set_particle_state(&mut fluid, 0, Point3::origin(), Vector3::zeros(), g);

    let dt = 0.01;
    let steps = 5;

    let mut expected_pos = Point3::origin();
    let mut expected_vel = Vector3::zeros();
    for _ in 0..steps {
        expected_pos += dt * expected_vel; // uses velocity from BEFORE this step's update
        expected_vel += dt * g;
    }

    let mut scheme = ExplicitEuler;
    for _ in 0..steps {
        scheme.integrate(&mut fluid, dt);
    }

    assert_vector_approx(fluid.velocity[0], expected_vel, 1e-9);
    assert_point_approx(fluid.position[0], expected_pos, 1e-9);
}

// ─── Trait bounds / basic usability ─────────────────────────────────────────

fn assert_impls_integration_scheme<T: IntegrationScheme>() {}

#[test]
fn explicit_euler_implements_integration_scheme_default_and_clone() {
    assert_impls_integration_scheme::<ExplicitEuler>();
    let scheme = ExplicitEuler;
    let _cloned = scheme.clone();
}
