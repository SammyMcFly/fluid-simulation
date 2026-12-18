//! Acceleration helper functions and structs module
pub mod contact_lcp;
pub mod fluid_lcp;
pub mod gravity;
pub mod sph_pressure_acceleration;
pub mod sph_viscosity_acceleration;

use nalgebra::Vector3;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

use crate::{
    iteration::{FeatureIterMut, zip_enumerate_mut},
    sph::{SystemParameters, fluid::Fluid},
};

/// reset acceleration, i. e. set it to 0.
pub fn reset_acceleration(fluid: &mut Fluid) {
    fluid
        .acceleration
        .feature_iter_mut()
        .for_each(|id_acceleration| {
            *id_acceleration = Vector3::zeros();
        });
}

/// calculate and set predicted velocity due to currently set acceleration
pub fn set_pred_vel_by_applying_acc(
    fluid: &mut Fluid,
    params: &SystemParameters,
    to_pred_vel: bool,
) {
    zip_enumerate_mut!(
        mut [fluid.solver_velocity_slots[0]],
        ref [
            vel_now = fluid.velocity,
            acceleration = fluid.acceleration,
        ],
        |id, id_velocity_pred| {
            // select velocity
            let base_vel = if to_pred_vel {
                *id_velocity_pred
            } else {
                vel_now[id]
            };
            let vel = base_vel + params.time_increment * acceleration[id];
            *id_velocity_pred = vel;
        }
    );
}

#[cfg(test)]
mod tests {
    use parry3d_f64::math::Vec3;
    use parry3d_f64::shape::{TriMesh, TriMeshFlags};

    use super::*;
    use crate::sph::acceleration::helpers::gravity::GravityMode;
    use crate::sph::acceleration::helpers::reset_acceleration;
    use crate::sph::fluid::{Fluid, Len};

    // ─── Fixtures / helpers ─────────────────────────────────────────────

    /// Builds a `Fluid` with at least `min_n` sampled particles via the
    /// public `add_samples` API. The sampled positions/velocities/etc. are
    /// irrelevant — every test overwrites the fields it cares about by
    /// index before calling the function under test.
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

    /// Builds `SystemParameters` with explicit control over every field
    /// these tests actually touch, correctly setting `time_increment`
    /// regardless of whether the `cfl_time_step` feature is enabled (under
    /// that feature, `SystemParameters::new` always starts `time_increment`
    /// at `0.0`, so it must be overwritten afterwards via direct field
    /// access — legal here since this test module is a descendant of `sph`).
    fn make_params(
        time_increment: f64,
        kernel_support_radius: f64,
        rest_density_grid_spacing: f64,
        boundary_pressure_acceleration_weighting: f64,
    ) -> SystemParameters {
        #[cfg(not(feature = "cfl_time_step"))]
        let params = SystemParameters::new(
            time_increment,
            rest_density_grid_spacing,
            kernel_support_radius,
            4.0,
            -1e9,
            0.0,
            0.0,
            boundary_pressure_acceleration_weighting,
            GravityMode::default(),
        );
        #[cfg(feature = "cfl_time_step")]
        let mut params = SystemParameters::new(
            0.4,
            0.5,
            0.5,
            rest_density_grid_spacing,
            kernel_support_radius,
            4.0,
            -1e9,
            0.0,
            0.0,
            boundary_pressure_acceleration_weighting,
            GravityMode::default(),
        );
        #[cfg(feature = "cfl_time_step")]
        {
            params.time_increment = time_increment;
        }
        params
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

    /// Mirrors what `System::new_boxed` does via the active fluid solver's `position_slots()`/
    /// `velocity_slots()` before any solver method runs on a `Fluid`.
    fn with_solver_slots(mut fluid: Fluid) -> Fluid {
        fluid.resize_slots(0, 0, 1, 1, 0);
        fluid
    }

    // ─── reset_acceleration ─────────────────────────────────────────────

    #[test]
    fn reset_acceleration_zeroes_all_particles() {
        let mut fluid = fluid_with_at_least(3);
        fluid.acceleration[0] = Vector3::new(1.0, 2.0, 3.0);
        fluid.acceleration[1] = Vector3::new(-1.0, 0.0, 5.0);
        fluid.acceleration[2] = Vector3::new(0.5, 0.5, 0.5);

        reset_acceleration(&mut fluid);

        for a in &fluid.acceleration {
            assert_eq!(*a, Vector3::zeros());
        }
    }

    #[test]
    fn reset_acceleration_on_empty_fluid_does_not_panic() {
        let mut fluid = Fluid::new();
        reset_acceleration(&mut fluid);
        assert!(fluid.acceleration.is_empty());
    }

    // ─── set_pred_vel_by_applying_acc ────────────────────────────────────

    #[test]
    fn set_pred_vel_from_velocity_matches_formula_and_ignores_stale_pred() {
        let dt = 0.1;
        let params = make_params(dt, 1.0, 0.3, 0.0);
        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        fluid.velocity[0] = Vector3::new(1.0, 2.0, 3.0);
        fluid.acceleration[0] = Vector3::new(0.0, 0.0, -9.81);
        // Deliberately stale garbage: with `to_pred_vel == false`, this must
        // be fully overwritten, never read from.
        fluid.solver_velocity_slots[0][0] = Vector3::new(999.0, 999.0, 999.0);

        set_pred_vel_by_applying_acc(&mut fluid, &params, false);

        let expected = fluid.velocity[0] + dt * fluid.acceleration[0];
        assert!((fluid.solver_velocity_slots[0][0] - expected).norm() < 1e-12);
    }

    #[test]
    fn set_pred_vel_from_pred_vel_compounds_across_repeated_calls() {
        // With `to_pred_vel == true`, each call reads the CURRENT
        // `velocity_pred` (not `velocity`) as the base — so calling this
        // twice in a row must compound: v_pred_2 = v_pred_1 + dt*acc, not
        // reset back to `velocity + dt*acc` each time.
        let dt = 0.1;
        let params = make_params(dt, 1.0, 0.3, 0.0);
        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        fluid.velocity[0] = Vector3::new(5.0, 5.0, 5.0); // must be ignored entirely
        fluid.acceleration[0] = Vector3::new(1.0, 0.0, 0.0);
        fluid.solver_velocity_slots[0][0] = Vector3::new(0.0, 0.0, 0.0);

        set_pred_vel_by_applying_acc(&mut fluid, &params, true);
        assert!((fluid.solver_velocity_slots[0][0] - Vector3::new(dt, 0.0, 0.0)).norm() < 1e-12);

        set_pred_vel_by_applying_acc(&mut fluid, &params, true);
        assert!(
            (fluid.solver_velocity_slots[0][0] - Vector3::new(2.0 * dt, 0.0, 0.0)).norm() < 1e-12
        );
    }

    #[test]
    fn set_pred_vel_with_zero_acceleration_leaves_the_base_velocity_unchanged() {
        let params = make_params(0.1, 1.0, 0.3, 0.0);
        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        let v = Vector3::new(2.0, -1.0, 0.5);
        fluid.velocity[0] = v;
        fluid.acceleration[0] = Vector3::zeros();

        set_pred_vel_by_applying_acc(&mut fluid, &params, false);
        assert!((fluid.solver_velocity_slots[0][0] - v).norm() < 1e-12);
    }

    #[test]
    fn set_pred_vel_updates_every_particle_independently() {
        let dt = 0.1;
        let params = make_params(dt, 1.0, 0.3, 0.0);
        let mut fluid = with_solver_slots(fluid_with_at_least(2));
        fluid.velocity[0] = Vector3::new(1.0, 0.0, 0.0);
        fluid.acceleration[0] = Vector3::new(1.0, 0.0, 0.0);
        fluid.velocity[1] = Vector3::new(0.0, 2.0, 0.0);
        fluid.acceleration[1] = Vector3::new(0.0, 1.0, 0.0);

        set_pred_vel_by_applying_acc(&mut fluid, &params, false);

        assert!(
            (fluid.solver_velocity_slots[0][0] - Vector3::new(1.0 + dt, 0.0, 0.0)).norm() < 1e-12
        );
        assert!(
            (fluid.solver_velocity_slots[0][1] - Vector3::new(0.0, 2.0 + dt, 0.0)).norm() < 1e-12
        );
    }
}
