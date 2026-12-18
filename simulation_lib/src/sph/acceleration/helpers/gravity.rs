//! Gravity (acceleration) module
use nalgebra::{Point3, Vector3};
#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use serde::Deserialize;

use crate::iteration::FeatureIterMut;
use crate::sph::boundary_handling::BoundaryHandling;
use crate::sph::boundary_handling::ForceOntoBoundary;
use crate::sph::vector;

/// Small regularization term (relative to the squared distance) to avoid a
/// singular/unstable acceleration for particles very close to the
/// gravitation center -- same style of softening already used for the
/// denominator in `add_viscosity_acceleration`.
const GRAVITATION_SOFTENING: f64 = 1e-4;

/// Selects the physical model used by `add_gravity_acceleration`.
///
/// ```toml
/// [parameters]
/// gravity_mode = { type = "Uniform" }
/// # or:
/// gravity_mode = { type = "Radial", center = [0.0, 0.0, 0.0] }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum GravityMode {
    /// Constant `-z` acceleration, uniform for every particle/boundary
    /// regardless of position. Default -- preserves the previously-only-
    /// available behavior for existing scene files.
    #[default]
    Uniform,
    /// Radial attraction toward a fixed center point, softened near the
    /// center via [`GRAVITATION_SOFTENING`] to avoid a singular
    /// acceleration. Boundaries without a center of mass (static
    /// boundaries) are skipped entirely rather than pulled toward the
    /// center.
    Radial {
        /// World-space position of the attraction center, as `[x, y, z]`.
        center: [f64; 3],
    },
}

/// Add gravity acceleration to all fluid samples and dynamic boundaries,
/// according to `mode`.
pub fn add_gravity_acceleration<B: BoundaryHandling>(
    fluid_positon: &[Point3<f64>],
    boundary: &mut B,
    mode: GravityMode,
    acceleration_target: &mut [Vector3<f64>],
) {
    let strength_of_gravity = 9.81;
    match mode {
        GravityMode::Uniform => {
            acceleration_target
                .feature_iter_mut()
                .for_each(|id_acceleration| {
                    *id_acceleration += Vector3::new(0.0, 0.0, -strength_of_gravity);
                });
            boundary.feature_iter_mut().for_each(|b| {
                if let (Some(mass), Some(com)) = (b.mass(), b.center_of_mass()) {
                    b.add_force(&ForceOntoBoundary {
                        id: 0, // placeholder
                        force: mass * Vector3::new(0.0, 0.0, -strength_of_gravity),
                        force_location: com,
                    });
                }
            });
        }
        GravityMode::Radial { center } => {
            let gravitation_center = Point3::new(center[0], center[1], center[2]);
            acceleration_target
                .feature_iter_mut()
                .enumerate()
                .for_each(|(id, id_acceleration)| {
                    let direction = vector(&fluid_positon[id], &gravitation_center);
                    let dist = (direction.norm_squared() + GRAVITATION_SOFTENING).sqrt();
                    *id_acceleration += strength_of_gravity * direction / dist;
                });
            boundary.feature_iter_mut().for_each(|b| {
                if let Some(cm) = b.center_of_mass() {
                    let direction = vector(&cm, &gravitation_center);
                    let dist = (direction.norm_squared() + GRAVITATION_SOFTENING).sqrt();
                    if let (Some(mass), Some(com)) = (b.mass(), b.center_of_mass()) {
                        b.add_force(&ForceOntoBoundary {
                            id: 0, // placeholder
                            force: mass * strength_of_gravity * direction / dist,
                            force_location: com,
                        });
                    }
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::Point3;
    use parry3d_f64::math::Vec3;
    use parry3d_f64::shape::{TriMesh, TriMeshFlags};

    use super::*;
    use crate::iteration::FeatureIter;
    use crate::neighbor_search::NeighborSearch;
    use crate::render_info::BoundaryVisualization;
    use crate::sph::boundary_handling::{
        Boundary, BoundaryCheckpoint, BoundaryConstructionError, BoundaryFeature, RequestMode,
        RigidBodyMotionHandling, VolumeMapBoundary,
    };
    use crate::sph::fluid::{Fluid, Len};
    use crate::sph::kernel::KernelFn;
    use crate::sph::setup::input::{DynamicBoundaryDef, StaticBoundaryDef};
    use crate::utilities::triangle_mesh::MeshContainer;

    // ─── Fixtures / helpers ─────────────────────────────────────────────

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

    /// Mirrors what `System::new_boxed` does via the active fluid solver's `position_slots()`/
    /// `velocity_slots()` before any solver method runs on a `Fluid`.
    /// `SESPHwSplitting` declares `POSITION_SLOTS = 0`/`VELOCITY_SLOTS = 1` --
    /// only the predicted-velocity slot is used (by `calc_predicted_density`,
    /// and, via `set_pred_vel_by_applying_acc`, by `solve_and_add_acceleration`
    /// itself).
    fn _with_solver_slots(mut fluid: Fluid) -> Fluid {
        fluid.resize_slots(0, 0, 0, 1, 0);
        fluid
    }

    // ─── Mock boundary: full manual control over samples/neighbors, and
    // captures forces/accelerations registered onto it for assertions.
    // Needed because `VolumeMapBoundary`'s internal `boundary` field is
    // private, and `add_dynamic_boundary` requires the full (expensive)
    // mesh-discretization pipeline just to get a dynamic boundary at all.

    #[derive(Clone)]
    struct MockSample {
        position: Point3<f64>,
        velocity: Vector3<f64>,
        volume: f64,
    }

    #[derive(Clone)]
    struct MockBoundaryEntry {
        samples: Vec<MockSample>,
        neighbors_normal: Vec<Vec<usize>>,
        neighbors_viscosity: Vec<Vec<usize>>,
        /// `None` => static boundary (no reaction forces expected).
        /// `Some(..)` => dynamic boundary (`Boundary::is_dynamic`'s default
        /// impl derives directly from this).
        center_of_mass: Option<Point3<f64>>,
        /// Boundary mass; `add_gravity_acceleration` probes `mass()` on every
        /// boundary to turn the gravitational acceleration into a force.
        /// `None` => massless, no gravitational force.
        mass: Option<f64>,
        /// Recorded via `Boundary::add_force`, purely for test assertions --
        /// production registers `mass * g` as a force, not an acceleration.
        recorded_forces: Vec<RecordedForce>,
    }

    impl Default for MockBoundaryEntry {
        fn default() -> Self {
            Self {
                samples: Vec::new(),
                neighbors_normal: Vec::new(),
                neighbors_viscosity: Vec::new(),
                center_of_mass: None,
                mass: None,
                recorded_forces: Vec::new(),
            }
        }
    }

    impl Boundary for MockBoundaryEntry {
        fn center_of_mass(&self) -> Option<Point3<f64>> {
            self.center_of_mass
        }
        fn mass(&self) -> Option<f64> {
            self.mass
        }
        fn inv_inertia_world(&self) -> Option<nalgebra::Matrix3<f64>> {
            unimplemented!()
        }
        fn body_velocity_at(&self, _position: &Point3<f64>) -> Vector3<f64> {
            unimplemented!()
        }
        fn calculate_predicted_velocities(&mut self, _time_increment: f64) {
            unimplemented!()
        }
        fn predicted_velocity(&self) -> Vector3<f64> {
            unimplemented!()
        }
        fn predicted_angular_velocity(&self) -> Vector3<f64> {
            unimplemented!()
        }
        fn add_force(&mut self, force: &ForceOntoBoundary) {
            self.recorded_forces.push(RecordedForce {
                id: force.id,
                force: force.force,
                force_location: force.force_location,
            });
        }
        fn reset_extra_force(&mut self) {}
        fn add_extra_force(&mut self, _force: &ForceOntoBoundary) {}
        fn max_surface_speed(&self) -> f64 {
            unimplemented!()
        }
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
        fn neighbor_contribution_gradients(&self, _id: usize) -> &[Vector3<f64>] {
            unimplemented!()
        }
    }

    /// Verbatim copy of a `ForceOntoBoundary`'s fields (which itself has no
    /// `Clone`/`Debug`), captured for test assertions.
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
        // ─── Optional capabilities ────────────────────────────────────────
        // The mock advertises exactly what the coupling helpers probe:
        // rigid-body motion. The contact-protocol and contact-diagnostics
        // probes keep their `None` defaults; SDF support derives from the
        // per-object probes (absent here).
        fn supports(&self, feature: BoundaryFeature) -> bool {
            matches!(feature, BoundaryFeature::RigidBodyMotion)
        }

        fn rigid_body_motion(&mut self) -> Option<&mut dyn RigidBodyMotionHandling> {
            Some(self)
        }

        fn rigid_body_motion_ref(&self) -> Option<&dyn RigidBodyMotionHandling> {
            Some(self)
        }

        fn add_static_boundary(
            &mut self,
            _mesh: &mut MeshContainer,
            _boundary: &StaticBoundaryDef,
            _rest_density_grid_spacing: f64,
            _kernel_support_radius: f64,
            _progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
        ) -> Result<(), BoundaryConstructionError> {
            unimplemented!("not exercised by non_pressure_accelerations tests")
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
            self.entries.feature_iter().map(|b| b as &dyn Boundary)
        }
        #[cfg(not(feature = "parallel"))]
        fn feature_iter(&self) -> impl Iterator<Item = &dyn Boundary> + '_ {
            self.entries.feature_iter().map(|b| b as &dyn Boundary)
        }
        #[cfg(feature = "parallel")]
        fn feature_iter_mut(
            &mut self,
        ) -> impl IndexedParallelIterator<Item = &mut dyn Boundary> + '_ {
            self.entries
                .feature_iter_mut()
                .map(|b| b as &mut dyn Boundary)
        }
        #[cfg(not(feature = "parallel"))]
        fn feature_iter_mut(&mut self) -> impl Iterator<Item = &mut dyn Boundary> + '_ {
            self.entries
                .feature_iter_mut()
                .map(|b| b as &mut dyn Boundary)
        }
        fn get_visualization(&self, _selector: &BoundaryVisualization) -> BoundaryVisualization {
            unimplemented!("not exercised by non_pressure_accelerations tests")
        }
    }
    impl RigidBodyMotionHandling for MockBoundary {
        fn add_dynamic_boundary(
            &mut self,
            _mesh: &mut MeshContainer,
            _boundary: &DynamicBoundaryDef,
            _rest_density_grid_spacing: f64,
            _kernel_support_radius: f64,
            _progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
        ) -> Result<(), BoundaryConstructionError> {
            unimplemented!("not exercised by non_pressure_accelerations tests")
        }
        fn calculate_pred_velocities(&mut self, _time_increment: f64) {
            unimplemented!()
        }

        fn add_force(&mut self, force: &ForceOntoBoundary) {
            self.recorded_forces.push(RecordedForce {
                id: force.id,
                force: force.force,
                force_location: force.force_location,
            });
        }
        fn reset_extra_forces(&mut self) {
            unimplemented!()
        }
        fn add_extra_force(&mut self, _force: &ForceOntoBoundary) {
            unimplemented!()
        }
        fn commit_extra_force_and_torque_and_reset(&mut self) {
            unimplemented!()
        }
        fn step_forward_in_time(&mut self, _dt: f64) {}
        fn get_checkpoint(&self) -> BoundaryCheckpoint {
            BoundaryCheckpoint::default()
        }
        fn restore_from_checkpoint(&mut self, _state: &BoundaryCheckpoint) {}
    }
    // ─── add_gravity_acceleration: fluid particles ─────────────────────

    #[test]
    fn gravity_pulls_a_single_particle_toward_the_origin() {
        // Mirrors the softened attraction formula: `direction` points from
        // the particle toward the gravitation center, magnitude
        // regularized by a small softening term (hard-coded here as
        // `1e-4`, matching the private `GRAVITATION_SOFTENING` constant —
        // update this test if that constant's value ever changes).
        let mut fluid = fluid_with_at_least(1);
        let pos = Point3::new(2.0, 0.0, 0.0);
        fluid.position[0] = pos;
        fluid.acceleration[0] = Vector3::zeros();

        let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
        add_gravity_acceleration(
            &fluid.position,
            &mut boundary,
            GravityMode::Radial {
                center: [0.0, 0.0, 0.0],
            },
            &mut fluid.acceleration,
        );

        let direction = vector(&pos, &Point3::origin());
        let dist = (direction.norm_squared() + 1e-4).sqrt();
        let expected = 9.81 * direction / dist;

        assert!((fluid.acceleration[0] - expected).norm() < 1e-9);
    }

    #[test]
    fn add_gravity_acceleration_adds_to_existing_acceleration_rather_than_overwriting() {
        let mut fluid_a = fluid_with_at_least(1);
        fluid_a.position[0] = Point3::new(1.0, 0.0, 0.0);
        fluid_a.acceleration[0] = Vector3::zeros();
        let mut boundary_a: VolumeMapBoundary = VolumeMapBoundary::default();
        add_gravity_acceleration(
            &fluid_a.position,
            &mut boundary_a,
            GravityMode::Radial {
                center: [0.0, 0.0, 0.0],
            },
            &mut fluid_a.acceleration,
        );
        let gravity_only = fluid_a.acceleration[0];

        let mut fluid_b = fluid_with_at_least(1);
        fluid_b.position[0] = Point3::new(1.0, 0.0, 0.0);
        let pre_existing = Vector3::new(3.0, -2.0, 1.0);
        fluid_b.acceleration[0] = pre_existing;
        let mut boundary_b: VolumeMapBoundary = VolumeMapBoundary::default();
        add_gravity_acceleration(
            &fluid_b.position,
            &mut boundary_b,
            GravityMode::Radial {
                center: [0.0, 0.0, 0.0],
            },
            &mut fluid_b.acceleration,
        );

        assert!((fluid_b.acceleration[0] - (pre_existing + gravity_only)).norm() < 1e-9);
    }

    #[test]
    fn gravity_acceleration_stays_finite_exactly_at_the_gravitation_center() {
        // Regression test for exactly the hazard the softening term
        // guards against: a particle placed exactly at the gravitation
        // center must not produce NaN/inf.
        let mut fluid = fluid_with_at_least(1);
        fluid.position[0] = Point3::origin();
        fluid.acceleration[0] = Vector3::zeros();

        let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
        add_gravity_acceleration(
            &fluid.position,
            &mut boundary,
            GravityMode::Radial {
                center: [0.0, 0.0, 0.0],
            },
            &mut fluid.acceleration,
        );

        assert!(fluid.acceleration[0].iter().all(|c| c.is_finite()));
        // direction == 0 exactly, so 0/dist == 0 regardless of dist.
        assert_eq!(fluid.acceleration[0], Vector3::zeros());
    }

    #[test]
    fn gravity_acts_independently_on_each_particle() {
        let mut fluid = fluid_with_at_least(2);
        fluid.position[0] = Point3::new(1.0, 0.0, 0.0);
        fluid.position[1] = Point3::new(0.0, 2.0, 0.0);
        fluid.acceleration[0] = Vector3::zeros();
        fluid.acceleration[1] = Vector3::zeros();

        let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
        add_gravity_acceleration(
            &fluid.position,
            &mut boundary,
            GravityMode::Radial {
                center: [0.0, 0.0, 0.0],
            },
            &mut fluid.acceleration,
        );

        assert!(fluid.acceleration[0].dot(&Vector3::new(1.0, 0.0, 0.0)) < 0.0);
        assert!(fluid.acceleration[1].dot(&Vector3::new(0.0, 1.0, 0.0)) < 0.0);
    }

    // ─── add_gravity_acceleration: boundaries ───────────────────────────

    #[test]
    fn gravity_registers_a_force_onto_dynamic_boundaries_toward_the_origin() {
        let mut fluid = Fluid::new(); // no fluid particles needed for this check
        let mut boundary = MockBoundary::default();
        boundary.entries.push(MockBoundaryEntry {
            center_of_mass: Some(Point3::new(3.0, 0.0, 0.0)),
            mass: Some(2.0),
            ..Default::default()
        });

        add_gravity_acceleration(
            &fluid.position,
            &mut boundary,
            GravityMode::Radial {
                center: [0.0, 0.0, 0.0],
            },
            &mut fluid.acceleration,
        );

        assert_eq!(boundary.entries[0].recorded_forces.len(), 1);
        let recorded = boundary.entries[0].recorded_forces[0];
        // Force of gravity on 2 kg at (3,0,0), applied at the boundary's
        // center of mass and softened exactly like the fluid term:
        //   F = m * g * direction / sqrt(|direction|^2 + softening)
        let m = 2.0;
        let direction = vector(&Point3::new(3.0, 0.0, 0.0), &Point3::origin());
        let dist = (direction.norm_squared() + 1e-4).sqrt();
        let expected_force = m * 9.81 * direction / dist;
        assert!((recorded.force - expected_force).norm() < 1e-9);
        assert_eq!(recorded.force_location, Point3::new(3.0, 0.0, 0.0));
    }

    #[test]
    fn gravity_registers_no_force_onto_boundaries_without_a_center_of_mass() {
        // Static boundaries report `center_of_mass() == None`; the loop
        // must skip them entirely rather than registering a force with some
        // default/zero center of mass.
        let mut fluid = Fluid::new();
        let mut boundary = MockBoundary::default();
        boundary.entries.push(MockBoundaryEntry {
            center_of_mass: None,
            mass: Some(2.0), // a mass alone must not trigger a registration
            ..Default::default()
        });

        add_gravity_acceleration(
            &fluid.position,
            &mut boundary,
            GravityMode::Radial {
                center: [0.0, 0.0, 0.0],
            },
            &mut fluid.acceleration,
        );

        assert!(boundary.entries[0].recorded_forces.is_empty());
    }

    // ─── GravityMode ─────────────────────────────────────────────────────

    #[test]
    fn gravity_mode_default_is_uniform() {
        assert_eq!(GravityMode::default(), GravityMode::Uniform);
    }

    #[test]
    fn gravity_uniform_mode_applies_constant_downward_acceleration_regardless_of_position() {
        let mut fluid = fluid_with_at_least(2);
        fluid.position[0] = Point3::new(5.0, 0.0, 0.0);
        fluid.position[1] = Point3::new(-3.0, 7.0, 2.0);
        fluid.acceleration[0] = Vector3::zeros();
        fluid.acceleration[1] = Vector3::zeros();

        let mut boundary = MockBoundary::default();
        boundary.entries.push(MockBoundaryEntry {
            center_of_mass: Some(Point3::new(100.0, 0.0, 0.0)), // dynamic, far away
            mass: Some(2.0),
            ..Default::default()
        });

        add_gravity_acceleration(
            &fluid.position,
            &mut boundary,
            GravityMode::Uniform,
            &mut fluid.acceleration,
        );

        let expected = Vector3::new(0.0, 0.0, -9.81);
        assert_eq!(fluid.acceleration[0], expected);
        assert_eq!(fluid.acceleration[1], expected);
        // Under Uniform mode every boundary with *both* a mass and a center
        // of mass receives the gravitational force `m * g` applied at its
        // center of mass -- unlike Radial mode, which skips boundaries
        // without a center of mass already (see
        // `gravity_registers_no_force_onto_boundaries_without_a_center_of_mass`).
        assert_eq!(boundary.entries[0].recorded_forces.len(), 1);
        assert_eq!(boundary.entries[0].recorded_forces[0].force, 2.0 * expected);
    }
}
