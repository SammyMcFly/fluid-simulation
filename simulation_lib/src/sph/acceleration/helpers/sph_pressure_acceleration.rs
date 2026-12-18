//! Pressure acceleration module
use nalgebra::{Point3, Vector3};

use crate::iteration::flat_collect_mut;
use crate::neighbor_search::NeighborList;
use crate::sph::SystemParameters;
use crate::sph::boundary_handling::ForceOntoBoundary;
use crate::sph::boundary_handling::{BoundaryHandling, RequestMode};
use crate::sph::kernel::KernelFn;
use crate::utilities::vector;

/// Locally calculate pressure acceleration according to
/// - Colagrossi and Landrini 2003
/// - Price et al. 2012
/// - Band et al. 2018
///
/// and add it to respective samples.
///
/// The function return the mirrored force that act on the boundary.
#[allow(clippy::too_many_arguments)]
pub fn add_pressure_acceleration<K: KernelFn>(
    fluid_positon: &[Point3<f64>],
    fluid_mass: &[f64],
    fluid_volume: &[f64],
    fluid_pressure: &[f64],
    fluid_neighbors: &NeighborList,
    boundary: &impl BoundaryHandling,
    params: &SystemParameters,
    overwrite_target: bool,
    acceleration_target: &mut Vec<Vector3<f64>>,
) -> Vec<ForceOntoBoundary> {
    // compute pressure acceleration
    flat_collect_mut!(
        mut [acceleration_target],
        ref [
            f_positons = fluid_positon,
            f_mass = fluid_mass,
            f_volume = fluid_volume,
            f_pressure = fluid_pressure,
            f_neighbors = fluid_neighbors,
            boundary = boundary,
        ],
        |id, target_acceleration, forces_onto_b| {
            let mut accu = Vector3::zeros();

            for &f_neighbor in f_neighbors.get_neighbors(id) {
                let r_vec = vector(&f_positons[f_neighbor], &f_positons[id]);
                accu -= f_volume[id] / f_mass[id]
                    * f_volume[f_neighbor]
                    * (f_pressure[id] + f_pressure[f_neighbor])
                    * K::kernel_gradient(&r_vec, params.kernel_support_radius);
            }

            for (i, b) in boundary.iter().enumerate() {
                for (&b_neighbor, &b_neighbor_contr_grad) in b.get_neighbors(id, RequestMode::Normal).iter().zip(b.neighbor_contribution_gradients(id)) {
                    let weighting = params.boundary_pressure_acceleration_weighting;
                    let force = weighting
                        * 2.
                        * f_volume[id] * f_pressure[id] * b_neighbor_contr_grad;

                    if b.is_dynamic() {
                        forces_onto_b.push(ForceOntoBoundary {
                            id: i,
                            force,
                            force_location: *b.neighbor_position(b_neighbor),
                        });
                    }
                    accu -= force / f_mass[id];
                }
            }

            if overwrite_target {
                *target_acceleration = accu;
            } else {
                *target_acceleration += accu;
            }
        }
    )
}

/// Locally calculate pressure acceleration according to
/// - Treumann 2026
///
/// and add it to respective fluid samples.
///
/// The function returns the mirrored forces that act on the boundary.
#[allow(clippy::too_many_arguments)]
pub fn add_pressure_acceleration2<K: KernelFn>(
    fluid_position: &[Point3<f64>],
    fluid_mass: &[f64],
    fluid_rest_volume: &[f64],
    fluid_pressure: &[f64],
    fluid_neighbors: &NeighborList,
    boundary: &mut impl BoundaryHandling,
    params: &SystemParameters,
    overwrite_target: bool,
    acceleration_target: &mut Vec<Vector3<f64>>,
) -> Vec<ForceOntoBoundary> {
    // compute pressure acceleration
    flat_collect_mut!(
        mut [acceleration_target],
        ref [
            f_position = fluid_position,
            f_mass = fluid_mass,
            f_rest_volume = fluid_rest_volume,
            f_pressure = fluid_pressure,
            f_neighbors = fluid_neighbors,
            boundary = boundary,
        ],
        |id, id_acceleration, forces_onto_b| {
            let mut accu = Vector3::zeros();

            for &f_neighbor in f_neighbors.get_neighbors(id) {
                let r_vec = vector(&f_position[f_neighbor], &f_position[id]);
                accu -= f_rest_volume[id] * f_rest_volume[f_neighbor] / f_mass[id]
                    * (f_pressure[id] + f_pressure[f_neighbor])
                    * K::kernel_gradient(&r_vec, params.kernel_support_radius);
            }

            for (b_id, boundary) in boundary.iter().enumerate() {
                for &b_neighbor_contr_grad in boundary.neighbor_contribution_gradients(id) {
                    let force = f_rest_volume[id] * f_pressure[id] * b_neighbor_contr_grad;

                    if boundary.is_dynamic() {
                        forces_onto_b.push(ForceOntoBoundary {
                            id: b_id,
                            force,
                            force_location: f_position[id],
                        });
                    }
                    accu -= force / f_mass[id];
                }
            }

            if overwrite_target {
                *id_acceleration = accu;
            } else {
                *id_acceleration += accu;
            }
        }
    )
}

#[cfg(test)]
mod tests {
    use nalgebra::{Point3, Vector3};
    use parry3d_f64::math::Vec3;
    use parry3d_f64::shape::{TriMesh, TriMeshFlags};
    #[cfg(feature = "parallel")]
    use rayon::iter::{IndexedParallelIterator, ParallelIterator};

    use super::*;
    use crate::iteration::{FeatureIter, FeatureIterMut};
    use crate::neighbor_search::{NeighborList, NeighborSearch, SpatialHashing};
    use crate::render_info::BoundaryVisualization;
    use crate::sph::acceleration::helpers::gravity::GravityMode;
    use crate::sph::boundary_handling::{
        Boundary, BoundaryCheckpoint, BoundaryConstructionError, BoundaryFeature,
        RigidBodyMotionHandling, VolumeMapBoundary,
    };
    use crate::sph::fluid::{Fluid, Len};
    use crate::sph::kernel::CubicBSpline3D;
    use crate::sph::setup::input::{DynamicBoundaryDef, StaticBoundaryDef};
    use crate::utilities::triangle_mesh::MeshContainer;

    // ─── Fixtures / helpers ─────────────────────────────────────────────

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
    fn with_solver_slots(mut fluid: Fluid) -> Fluid {
        fluid.resize_slots(0, 0, 1, 1, 0);
        fluid
    }

    fn build_fluid_neighbor_list(positions: &[Point3<f64>], radius: f64) -> NeighborList {
        let mut ns = SpatialHashing::new(radius);
        let mut neighbor_list = NeighborList::new(positions.len());
        ns.rebuild_neighbor_list(radius, positions, positions, &mut neighbor_list);
        neighbor_list
    }

    // ─── Mock boundary, scoped to this test module (see `non_pressure_
    // accelerations`'s test suite for the identical pattern and rationale:
    // `VolumeMapBoundary`'s internals are private, and constructing a real
    // dynamic boundary requires the full mesh-discretization pipeline).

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
        /// Per fluid id: the precomputed `V_b * ∇W` contribution gradient
        /// for each entry of [`Self::neighbors_normal`], mirroring what the
        /// real handlings store during `rebuild_neighbor_list` (see
        /// `StaticSampleBoundary`). Production consumes these instead of
        /// recomputing `V_b * kernel_gradient` inline, so the tests must
        /// supply them to keep asserting against the manual formula.
        contribution_gradients: Vec<Vec<Vector3<f64>>>,
        center_of_mass: Option<Point3<f64>>,
    }

    impl Boundary for MockBoundaryEntry {
        fn center_of_mass(&self) -> Option<Point3<f64>> {
            self.center_of_mass
        }
        fn mass(&self) -> Option<f64> {
            unimplemented!()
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
        fn add_force(&mut self, _force: &ForceOntoBoundary) {}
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
        fn neighbor_contribution_gradients(&self, id: usize) -> &[Vector3<f64>] {
            self.contribution_gradients
                .get(id)
                .map(|v| v.as_slice())
                .unwrap_or(&[])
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
            unimplemented!("not exercised by acceleration tests")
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
            unimplemented!("not exercised by acceleration tests")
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
            unimplemented!("not exercised by acceleration tests")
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
        fn step_forward_in_time(&mut self, _dt: f64) {
            unimplemented!()
        }
        fn get_checkpoint(&self) -> BoundaryCheckpoint {
            BoundaryCheckpoint::default()
        }
        fn restore_from_checkpoint(&mut self, _state: &BoundaryCheckpoint) {
            unimplemented!()
        }
    }
    // ─── add_pressure_acceleration: fluid-fluid contribution ─────────────

    #[test]
    fn add_pressure_acceleration_matches_manual_formula_and_accumulates_by_default() {
        let h = 1.0;
        let dx = 0.3;
        let params = make_params(0.1, h, dx, 0.0);

        let mut fluid = with_solver_slots(fluid_with_at_least(3));
        let positions = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.3, 0.0, 0.0),
            Point3::new(0.0, 0.3, 0.0),
        ];
        let pressures = [100.0, 150.0, 80.0];
        let volumes = [0.02, 0.025, 0.03];
        let masses = [0.5, 0.5, 0.5];
        let preexisting_acc = Vector3::new(0.0, 0.0, -9.81);
        for i in 0..3 {
            fluid.position[i] = positions[i];
            fluid.pressure[i] = pressures[i];
            fluid.volume[i] = volumes[i];
            fluid.mass[i] = masses[i];
            fluid.acceleration[i] = preexisting_acc; // must be ADDED to, not overwritten
        }

        // The helpers read fluid-fluid neighbors from the fluid's own list —
        // mirroring `System`, which populates it via `Fluid::rebuild_neighbor_list`
        // before the solver stages run. The `Fluid` fixture starts with the
        // default (empty) list, which would panic on `get_neighbors` for any
        // id beyond a single particle.
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);
        let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
        let forces_onto_boundary = add_pressure_acceleration::<CubicBSpline3D>(
            &fluid.position,
            &fluid.mass,
            &fluid.volume,
            &fluid.pressure,
            &fluid.neighbor_list,
            &boundary,
            &params,
            false,
            &mut fluid.acceleration,
        );
        for force in forces_onto_boundary {
            boundary.add_force(&force);
        }

        for id in 0..3 {
            let mut expected = preexisting_acc;
            // The cube fixture contributes many background particles as
            // neighbors of the three test particles. They enter the kernel
            // sum with zero volume (see `Fluid::add_samples`), adding zero
            // pressure force — so reading the values from the fluid (rather
            // than the small local arrays above) keeps this manual formula
            // correct for those background ids.
            for &j in fluid.neighbor_list.get_neighbors(id) {
                let r_vec = vector(&fluid.position[j], &fluid.position[id]);
                expected -= fluid.volume[id] / fluid.mass[id]
                    * fluid.volume[j]
                    * (fluid.pressure[id] + fluid.pressure[j])
                    * CubicBSpline3D::kernel_gradient(&r_vec, h);
            }
            assert!(
                (fluid.acceleration[id] - expected).norm() < 1e-9,
                "id={id}: expected {expected:?}, got {:?}",
                fluid.acceleration[id]
            );
        }
    }

    #[test]
    fn add_pressure_acceleration_with_overwrite_discards_preexisting_acceleration() {
        let h = 1.0;
        let params = make_params(0.1, h, 0.3, 0.0);
        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        fluid.position[0] = Point3::origin();
        fluid.pressure[0] = 0.0; // no neighbors -> zero contribution
        fluid.volume[0] = 0.02;
        fluid.mass[0] = 0.5;
        fluid.acceleration[0] = Vector3::new(42.0, 42.0, 42.0); // must be discarded
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

        let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
        let forces_onto_boundary = add_pressure_acceleration::<CubicBSpline3D>(
            &fluid.position,
            &fluid.mass,
            &fluid.volume,
            &fluid.pressure,
            &fluid.neighbor_list,
            &boundary,
            &params,
            true,
            &mut fluid.acceleration,
        );
        for force in forces_onto_boundary {
            boundary.add_force(&force);
        }

        assert_eq!(fluid.acceleration[0], Vector3::zeros());
    }

    #[test]
    fn add_pressure_acceleration_with_pred_positions_uses_position_pred_for_fluid_particles() {
        let h = 1.0;
        let params = make_params(0.1, h, 0.3, 0.0);
        let mut fluid = with_solver_slots(fluid_with_at_least(2));

        // Real (`position`) values placed far apart -> would NOT be
        // neighbors within `h`; predicted (`position_pred`) values placed
        // close together -> ARE neighbors. This forces any accidental use
        // of `position` instead of `position_pred` to produce a
        // detectably different (near-zero) result.
        fluid.position[0] = Point3::new(0.0, 0.0, 0.0);
        fluid.position[1] = Point3::new(1000.0, 0.0, 0.0);
        fluid.solver_position_slots[0][0] = Point3::new(0.0, 0.0, 0.0);
        fluid.solver_position_slots[0][1] = Point3::new(0.3, 0.0, 0.0);
        fluid.pressure[0] = 100.0;
        fluid.pressure[1] = 100.0;
        fluid.volume[0] = 0.02;
        fluid.volume[1] = 0.02;
        fluid.mass[0] = 0.5;
        fluid.mass[1] = 0.5;
        fluid.acceleration[0] = Vector3::zeros();
        fluid.acceleration[1] = Vector3::zeros();

        // Neighbor search must itself be built on the predicted positions
        // to find this pair as neighbors — mirroring how a real caller
        // would need to re-run the neighbor search on predicted positions
        // before calling with `with_pred_positions = true`.
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.solver_position_slots[0], h);
        assert!(!fluid.neighbor_list.get_neighbors(0).is_empty());

        let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
        let forces_onto_boundary = add_pressure_acceleration::<CubicBSpline3D>(
            &fluid.solver_position_slots[0],
            &fluid.mass,
            &fluid.volume,
            &fluid.pressure,
            &fluid.neighbor_list,
            &boundary,
            &params,
            true,
            &mut fluid.acceleration,
        );
        for force in forces_onto_boundary {
            boundary.add_force(&force);
        }

        assert!(
            fluid.acceleration[0].norm() > 1e-6,
            "expected a nonzero contribution computed from position_pred, got {:?}",
            fluid.acceleration[0]
        );
    }

    // ─── add_pressure_acceleration: boundary contribution ────────────────

    #[test]
    fn add_pressure_acceleration_boundary_contribution_matches_manual_formula() {
        let h = 1.0;
        let dx = 0.3;
        let weighting = 0.5;
        let params = make_params(0.1, h, dx, weighting);

        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        fluid.position[0] = Point3::origin();
        fluid.pressure[0] = 200.0;
        fluid.volume[0] = 0.02;
        fluid.mass[0] = 0.5;
        fluid.acceleration[0] = Vector3::zeros();
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

        let boundary_pos = Point3::new(0.2, 0.0, 0.0);
        let boundary_vol = 0.01;
        let mut boundary = MockBoundary::default();
        boundary.entries.push(MockBoundaryEntry {
            samples: vec![MockSample {
                position: boundary_pos,
                velocity: Vector3::zeros(),
                volume: boundary_vol,
            }],
            neighbors_normal: vec![vec![0]],
            contribution_gradients: vec![vec![
                boundary_vol
                    * CubicBSpline3D::kernel_gradient(
                        &vector(&boundary_pos, &fluid.position[0]),
                        h,
                    ),
            ]],
            center_of_mass: None, // static
            ..Default::default()
        });

        let forces_onto_boundary = add_pressure_acceleration::<CubicBSpline3D>(
            &fluid.position,
            &fluid.mass,
            &fluid.volume,
            &fluid.pressure,
            &fluid.neighbor_list,
            &boundary,
            &params,
            true,
            &mut fluid.acceleration,
        );
        for force in forces_onto_boundary {
            boundary.add_force(&force);
        }

        let r_vec = vector(&boundary_pos, &fluid.position[0]);
        let force = 2.0
            * weighting
            * fluid.volume[0]
            * boundary_vol
            * fluid.pressure[0]
            * CubicBSpline3D::kernel_gradient(&r_vec, h);
        let expected = -force / fluid.mass[0];

        assert!((fluid.acceleration[0] - expected).norm() < 1e-9);
        assert!(
            boundary.recorded_forces.is_empty(),
            "a static boundary must not receive a reaction force"
        );
    }

    #[test]
    fn add_pressure_acceleration_registers_newtons_third_law_reaction_force_on_dynamic_boundaries()
    {
        let h = 1.0;
        let weighting = 1.0;
        let params = make_params(0.1, h, 0.3, weighting);

        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        fluid.position[0] = Point3::origin();
        fluid.pressure[0] = 150.0;
        fluid.volume[0] = 0.02;
        fluid.mass[0] = 0.5;
        fluid.acceleration[0] = Vector3::zeros();
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

        let boundary_pos = Point3::new(0.2, 0.0, 0.0);
        let mut boundary = MockBoundary::default();
        boundary.entries.push(MockBoundaryEntry {
            samples: vec![MockSample {
                position: boundary_pos,
                velocity: Vector3::zeros(),
                volume: 0.01,
            }],
            neighbors_normal: vec![vec![0]],
            contribution_gradients: vec![vec![
                0.01 * CubicBSpline3D::kernel_gradient(
                    &vector(&boundary_pos, &fluid.position[0]),
                    h,
                ),
            ]],
            center_of_mass: Some(Point3::new(5.0, 0.0, 0.0)), // dynamic
            ..Default::default()
        });

        let forces_onto_boundary = add_pressure_acceleration::<CubicBSpline3D>(
            &fluid.position,
            &fluid.mass,
            &fluid.volume,
            &fluid.pressure,
            &fluid.neighbor_list,
            &boundary,
            &params,
            true,
            &mut fluid.acceleration,
        );
        for force in forces_onto_boundary {
            boundary.add_force(&force);
        }

        // The force felt BY the fluid from this boundary pair is
        // `mass[0] * acceleration[0]` (only contribution present here); by
        // Newton's third law, the registered reaction force onto the
        // boundary must be exactly its negation.
        let force_on_fluid = fluid.mass[0] * fluid.acceleration[0];

        assert_eq!(boundary.recorded_forces.len(), 1);
        let recorded = boundary.recorded_forces[0];
        assert_eq!(recorded.id, 0);
        assert!((recorded.force - (-force_on_fluid)).norm() < 1e-9);
        assert_eq!(recorded.force_location, boundary_pos);
    }

    #[test]
    fn add_pressure_acceleration_with_a_custom_target_never_registers_boundary_forces() {
        // This is the key contract enabling IISPH-style CG iterations to
        // probe an intermediate pressure field (via `custom_target`)
        // without leaking premature reaction forces onto dynamic
        // boundaries — only the final, committed call (`custom_target ==
        // None`) may do that.
        let h = 1.0;
        let params = make_params(0.1, h, 0.3, 1.0);

        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        fluid.position[0] = Point3::origin();
        fluid.pressure[0] = 150.0;
        fluid.volume[0] = 0.02;
        fluid.mass[0] = 0.5;
        fluid.acceleration[0] = Vector3::new(7.0, 7.0, 7.0); // must stay untouched
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

        let boundary_pos = Point3::new(0.2, 0.0, 0.0);
        let mut boundary = MockBoundary::default();
        boundary.entries.push(MockBoundaryEntry {
            samples: vec![MockSample {
                position: boundary_pos,
                velocity: Vector3::zeros(),
                volume: 0.01,
            }],
            neighbors_normal: vec![vec![0]],
            contribution_gradients: vec![vec![
                0.01 * CubicBSpline3D::kernel_gradient(
                    &vector(&boundary_pos, &fluid.position[0]),
                    h,
                ),
            ]],
            center_of_mass: Some(Point3::new(5.0, 0.0, 0.0)), // dynamic
            ..Default::default()
        });

        let mut custom_target = vec![Vector3::zeros(); fluid.len()];
        add_pressure_acceleration::<CubicBSpline3D>(
            &fluid.position,
            &fluid.mass,
            &fluid.volume,
            &fluid.pressure,
            &fluid.neighbor_list,
            &boundary,
            &params,
            true,
            &mut custom_target,
        );

        assert!(
            custom_target[0].norm() > 1e-6,
            "expected a nonzero contribution actually written into custom_target"
        );
        assert_eq!(
            fluid.acceleration[0],
            Vector3::new(7.0, 7.0, 7.0),
            "fluid.acceleration must be untouched when writing into a custom_target"
        );
        assert!(
            boundary.recorded_forces.is_empty(),
            "no reaction force must be registered while probing via a custom_target"
        );
    }

    #[test]
    fn add_pressure_acceleration_can_mirror_forces_even_with_a_custom_target() {
        // Demonstrates that `mirror_forces_onto_boundary` is now decoupled from
        // `custom_target` -- unlike before this change, a caller probing into a
        // custom buffer can still opt into force mirroring if it wants to.
        let h = 1.0;
        let weighting = 1.0;
        let params = make_params(0.1, h, 0.3, weighting);

        let mut fluid = fluid_with_at_least(1);
        fluid.position[0] = Point3::origin();
        fluid.pressure[0] = 150.0;
        fluid.volume[0] = 0.02;
        fluid.mass[0] = 0.5;
        fluid.acceleration[0] = Vector3::zeros();
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

        let boundary_pos = Point3::new(0.2, 0.0, 0.0);
        let mut boundary = MockBoundary::default();
        boundary.entries.push(MockBoundaryEntry {
            samples: vec![MockSample {
                position: boundary_pos,
                velocity: Vector3::zeros(),
                volume: 0.01,
            }],
            neighbors_normal: vec![vec![0]],
            contribution_gradients: vec![vec![
                0.01 * CubicBSpline3D::kernel_gradient(
                    &vector(&boundary_pos, &fluid.position[0]),
                    h,
                ),
            ]],
            center_of_mass: Some(Point3::new(5.0, 0.0, 0.0)), // dynamic
            ..Default::default()
        });

        let mut custom_target = vec![Vector3::zeros(); fluid.len()];
        let forces_onto_boundary = add_pressure_acceleration::<CubicBSpline3D>(
            &fluid.position,
            &fluid.mass,
            &fluid.volume,
            &fluid.pressure,
            &fluid.neighbor_list,
            &boundary,
            &params,
            true,
            &mut custom_target,
        );
        for force in forces_onto_boundary {
            boundary.add_force(&force);
        }

        assert_eq!(
            boundary.recorded_forces.len(),
            1,
            "mirroring must now work regardless of custom_target"
        );
    }

    #[test]
    fn add_pressure_acceleration_boundary_term_always_uses_current_position_never_pred() {
        // Unlike the fluid-fluid term, the LOCAL particle's position does
        // switch between `position`/`position_pred` based on
        // `with_pred_positions` — but the boundary neighbor's own position
        // (`b.position(...)`) has no predicted counterpart at all and is
        // always used as-is. This pins down that asymmetry explicitly.
        let h = 1.0;
        let params = make_params(0.1, h, 0.3, 1.0);

        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        fluid.position[0] = Point3::new(0.2, 0.0, 0.0);
        fluid.solver_position_slots[0][0] = Point3::new(0.2, 0.0, 0.0); // identical on purpose
        fluid.pressure[0] = 150.0;
        fluid.volume[0] = 0.02;
        fluid.mass[0] = 0.5;
        fluid.acceleration[0] = Vector3::zeros();
        // Production reads positions from the solver slot, so the list must
        // be built from it as well (the other particles' slot entries are
        // `origin`, but their volume is zero — see `add_samples` — so they
        // contribute nothing).
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.solver_position_slots[0], h);

        let boundary_pos = Point3::new(0.0, 0.0, 0.0);
        let mut boundary = MockBoundary::default();
        boundary.entries.push(MockBoundaryEntry {
            samples: vec![MockSample {
                position: boundary_pos,
                velocity: Vector3::zeros(),
                volume: 0.01,
            }],
            neighbors_normal: vec![vec![0]],
            contribution_gradients: vec![vec![
                0.01 * CubicBSpline3D::kernel_gradient(
                    &vector(&boundary_pos, &fluid.position[0]),
                    h,
                ),
            ]],
            center_of_mass: None,
            ..Default::default()
        });

        let forces_onto_boundary = add_pressure_acceleration::<CubicBSpline3D>(
            &fluid.solver_position_slots[0],
            &fluid.mass,
            &fluid.volume,
            &fluid.pressure,
            &fluid.neighbor_list,
            &boundary,
            &params,
            true,
            &mut fluid.acceleration,
        );
        for force in forces_onto_boundary {
            boundary.add_force(&force);
        }

        let r_vec = vector(&boundary_pos, &fluid.position[0]);
        let force = 2.0
            * params.boundary_pressure_acceleration_weighting
            * fluid.volume[0]
            * 0.01
            * fluid.pressure[0]
            * CubicBSpline3D::kernel_gradient(&r_vec, h);
        let expected = -force / fluid.mass[0];

        assert!((fluid.acceleration[0] - expected).norm() < 1e-9);
    }
}
