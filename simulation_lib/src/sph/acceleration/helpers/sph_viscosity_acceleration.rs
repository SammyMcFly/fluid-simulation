//! Acceleration module
use nalgebra::{Point3, Vector3};

use crate::iteration::flat_collect_mut;
use crate::neighbor_search::NeighborList;
use crate::sph::SystemParameters;
use crate::sph::boundary_handling::BoundaryHandling;
use crate::sph::boundary_handling::ForceOntoBoundary;
use crate::sph::boundary_handling::RequestMode;
use crate::sph::kernel::KernelFn;
use crate::sph::vector;

/// Calculate viscosity acceleration at current time and add it to respective fluid samples.
///
/// The function return the mirrored forces that act on the boundary.
#[allow(clippy::too_many_arguments)]
pub fn add_viscosity_acceleration<K: KernelFn>(
    fluid_positon: &[Point3<f64>],
    fluid_velocity: &[Vector3<f64>],
    fluid_mass: &[f64],
    fluid_volume: &[f64],
    fluid_neighbors: &NeighborList,
    boundary: &impl BoundaryHandling,
    params: &SystemParameters,
    acceleration_target: &mut Vec<Vector3<f64>>,
) -> Vec<ForceOntoBoundary> {
    flat_collect_mut!(
        mut [acceleration_target],
        ref [
            f_positon = fluid_positon,
            f_velocity = fluid_velocity,
            f_mass = fluid_mass,
            f_volume = fluid_volume,
            f_neighbors = fluid_neighbors,
            boundary = boundary
        ],
        |id, id_acceleration, forces_onto_b| {
            let mut accu = Vector3::zeros();
            // add viscostiy acceleration from other moving particles
            for &f_neighbor in f_neighbors.get_neighbors(id) {
                let r_vec = vector(
                    &f_positon[f_neighbor],
                    &f_positon[id],
                );
                accu += params.fluid_viscosity
                    * 2.
                    * (3. + 2.)
                    * f_volume[f_neighbor]
                    * (f_velocity[id] - f_velocity[f_neighbor])
                        .dot(&(f_positon[id] - f_positon[f_neighbor]))
                    / ((f_positon[id] - f_positon[f_neighbor])
                        .norm_squared()
                        + 0.01 * params.rest_density_grid_spacing.powi(2))
                    * K::kernel_gradient(
                        &r_vec,
                        params.kernel_support_radius,
                    );
            }
            // add viscostiy acceleration contribution from boundary
            for (i, b) in boundary.iter().enumerate() {
                for &b_neighbor in b.get_neighbors(id, RequestMode::ViscosityAcceleration) {
                    let r_vec = vector(
                        b.neighbor_position(b_neighbor),
                        &f_positon[id],
                    );
                    let acceleration = params.boundary_viscosity
                        * 2.
                        * (3. + 2.)
                        * b.neighbor_volume(b_neighbor)
                        * (f_velocity[id] - *b.neighbor_velocity(b_neighbor))
                            .dot(
                                &(f_positon[id]
                                    - *b.neighbor_position(b_neighbor)),
                            )
                        / ((f_positon[id]
                            - *b.neighbor_position(b_neighbor))
                        .norm_squared()
                            + 0.01 * params.rest_density_grid_spacing.powi(2))
                        * K::kernel_gradient(
                            &r_vec,
                            params.kernel_support_radius,
                        );
                    let force = f_mass[id] * acceleration;
                    if b.is_dynamic() {
                        forces_onto_b.push(ForceOntoBoundary {
                            id: i,
                            force: -force,
                            force_location: *b.neighbor_position(b_neighbor),
                        });
                    }
                    accu += acceleration;
                }
            }
            *id_acceleration += accu;
        }
    )
}

#[cfg(test)]
mod tests {
    use nalgebra::Point3;
    use parry3d_f64::math::Vec3;
    use parry3d_f64::shape::TriMesh;
    #[cfg(feature = "parallel")]
    use rayon::iter::IndexedParallelIterator;

    use super::*;
    use crate::iteration::FeatureIter;
    use crate::neighbor_search::{NeighborList, NeighborSearch, SpatialHashing};
    use crate::render_info::BoundaryVisualization;
    use crate::sph::acceleration::helpers::gravity::GravityMode;
    use crate::sph::boundary_handling::{
        Boundary, BoundaryCheckpoint, BoundaryConstructionError, BoundaryFeature,
        ContactInspectable, ContactLcpMerit, ContactLcpResiduals, ContactLcpVariables,
        RigidBodyMotionHandling, RigidContactProtocol, VolumeMapBoundary,
    };
    use crate::sph::fluid::{Fluid, Len};
    use crate::sph::kernel::CubicBSpline3D;
    use crate::sph::setup::input::{DynamicBoundaryDef, StaticBoundaryDef};
    use crate::utilities::triangle_mesh::MeshContainer;

    // ─── Fixtures / helpers ─────────────────────────────────────────────

    fn make_params(
        fluid_viscosity: f64,
        boundary_viscosity: f64,
        kernel_support_radius: f64,
        rest_density_grid_spacing: f64,
    ) -> SystemParameters {
        #[cfg(not(feature = "cfl_time_step"))]
        {
            SystemParameters::new(
                0.001,
                rest_density_grid_spacing,
                kernel_support_radius,
                4.0,
                -1e9,
                fluid_viscosity,
                boundary_viscosity,
                0.0,
                GravityMode::default(),
            )
        }
        #[cfg(feature = "cfl_time_step")]
        {
            SystemParameters::new(
                0.01,
                0.4,
                0.4,
                rest_density_grid_spacing,
                kernel_support_radius,
                4.0,
                -1e9,
                fluid_viscosity,
                boundary_viscosity,
                0.0,
                GravityMode::default(),
            )
        }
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
        TriMesh::new(positions, indices).expect("valid cube mesh")
    }

    /// Builds a `Fluid` with at least `min_n` sampled particles via the
    /// public `add_samples` API. The sampled positions/velocities/etc. are
    /// irrelevant — every test overwrites the fields it cares about by
    /// index before calling the function under test.
    fn fluid_with_at_least(min_n: usize) -> Fluid {
        let mesh = cube_trimesh(4.0);
        let mut fluid = Fluid::new();
        fluid.add_samples(&mesh, 0, 1000.0, 0.5);
        assert!(
            fluid.len() >= min_n,
            "expected at least {min_n} sampled particles, got {}",
            fluid.len()
        );
        fluid
    }

    /// Mirrors what `System::new_boxed` does via `PressureSolver::POSITION_SLOTS`/
    /// `VELOCITY_SLOTS` before any solver method runs on a `Fluid`.
    /// `SESPHwSplitting` declares `POSITION_SLOTS = 0`/`VELOCITY_SLOTS = 1` --
    /// only the predicted-velocity slot is used (by `calc_predicted_density`,
    /// and, via `set_pred_vel_by_applying_acc`, by `solve_and_add_acceleration`
    /// itself).
    fn _with_solver_slots(mut fluid: Fluid) -> Fluid {
        fluid.resize_slots(0, 0, 0, 1, 0);
        fluid
    }

    fn build_fluid_neighbor_list(positions: &[Point3<f64>], radius: f64) -> NeighborList {
        let mut ns = SpatialHashing::new(radius);
        let mut neighbor_list = NeighborList::new(positions.len());
        ns.rebuild_neighbor_list(radius, positions, positions, &mut neighbor_list);
        neighbor_list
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
        /// Recorded via `Boundary::add_acceleration`, purely for test
        /// assertions — the real `RigidBodyMotion`'s force accumulator
        /// isn't inspectable from outside `boundary_handling`.
        _accumulated_acceleration: Vector3<f64>,
    }

    impl Default for MockBoundaryEntry {
        fn default() -> Self {
            Self {
                samples: Vec::new(),
                neighbors_normal: Vec::new(),
                neighbors_viscosity: Vec::new(),
                center_of_mass: None,
                _accumulated_acceleration: Vector3::zeros(),
            }
        }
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
        // The mock advertises every non-SDF capability so that tests
        // exercise the same code paths as the real handlings; SDF support
        // derives from the per-object probes (absent here).
        fn supports(&self, feature: BoundaryFeature) -> bool {
            matches!(
                feature,
                BoundaryFeature::RigidBodyMotion
                    | BoundaryFeature::RigidContact
                    | BoundaryFeature::ContactDiagnostics
            )
        }

        fn rigid_body_motion(&mut self) -> Option<&mut dyn RigidBodyMotionHandling> {
            Some(self)
        }

        fn rigid_body_motion_ref(&self) -> Option<&dyn RigidBodyMotionHandling> {
            Some(self)
        }

        fn rigid_contact(&mut self) -> Option<&mut dyn RigidContactProtocol> {
            Some(self)
        }

        fn contact_inspection(&self) -> Option<&dyn ContactInspectable> {
            Some(self)
        }

        fn add_static_boundary(
            &mut self,
            _mesh: &mut MeshContainer,
            _boundary: &StaticBoundaryDef,
            _rest_density_grid_spacing: f64,
            _kernel_support_radius: f64,
            _discretization_cell_size: f64,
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
            use rayon::iter::ParallelIterator;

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
            use rayon::iter::ParallelIterator;

            use crate::iteration::FeatureIterMut;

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
            _discretizaton_cell_size: f64,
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

    impl RigidContactProtocol for MockBoundary {
        fn prepare_contact_lcp(&mut self, _time_increment: f64) {
            unimplemented!()
        }
        fn contact_count(&self) -> usize {
            unimplemented!()
        }
        fn add_contact_forces(&mut self, _variables: &ContactLcpVariables) {
            unimplemented!()
        }
        fn contact_residuals(&self, _output: &mut ContactLcpResiduals) {
            unimplemented!()
        }
        fn contact_jacobi_step(
            &self,
            _variables: &ContactLcpVariables,
            _residuals: &ContactLcpResiduals,
            _friction_coefficient: f64,
            _relaxation_factor: f64,
        ) -> ContactLcpVariables {
            unimplemented!()
        }
        fn accept_contact_friction(
            &self,
            _cell: usize,
            _pressure: f64,
            _candidate: Vector3<f64>,
            _friction_coefficient: f64,
        ) -> Option<Vector3<f64>> {
            unimplemented!()
        }
        fn contact_merit(
            &mut self,
            _variables: &ContactLcpVariables,
            _residuals: &ContactLcpResiduals,
            _merits: &mut ContactLcpMerit,
            _friction_coefficient: f64,
        ) {
            unimplemented!()
        }
    }

    impl ContactInspectable for MockBoundary {
        fn get_intersection_volume_density_at(&self, _position: &Point3<f64>) -> f64 {
            unimplemented!()
        }
        fn get_contact_cell_pressure_at(&self, _position: &Point3<f64>) -> f64 {
            unimplemented!()
        }
        fn get_contact_cell_friction_norm_at(&self, _position: &Point3<f64>) -> f64 {
            unimplemented!()
        }
    }

    // ─── add_viscosity_acceleration: fluid-fluid ────────────────────────

    #[test]
    fn add_viscosity_acceleration_matches_manual_formula_for_fluid_fluid_pairs() {
        let h = 1.0;
        let dx = 0.3;
        let params = make_params(5.0, 5.0, h, dx);

        let mut fluid = fluid_with_at_least(3);
        let positions = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.3, 0.0, 0.0),
            Point3::new(0.0, 0.3, 0.0),
        ];
        let velocities = [
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
        ];
        let volumes = [0.02, 0.025, 0.03];
        for i in 0..3 {
            fluid.position[i] = positions[i];
            fluid.velocity[i] = velocities[i];
            fluid.volume[i] = volumes[i];
            fluid.mass[i] = 0.5;
            fluid.acceleration[i] = Vector3::zeros();
        }

        let neighbor_list = build_fluid_neighbor_list(&fluid.position, h);
        let boundary: VolumeMapBoundary = VolumeMapBoundary::default();
        add_viscosity_acceleration::<CubicBSpline3D>(
            &fluid.position,
            &fluid.velocity,
            &fluid.mass,
            &fluid.volume,
            &fluid.neighbor_list,
            &boundary,
            &params,
            &mut fluid.acceleration,
        );

        for id in 0..3 {
            let mut expected = Vector3::zeros();
            for &j in neighbor_list.get_neighbors(id) {
                let r_vec = vector(&positions[j], &positions[id]);
                expected += params.fluid_viscosity
                    * 2.0
                    * (3.0 + 2.0)
                    * volumes[j]
                    * (velocities[id] - velocities[j]).dot(&(positions[id] - positions[j]))
                    / ((positions[id] - positions[j]).norm_squared() + 0.01 * dx.powi(2))
                    * CubicBSpline3D::kernel_gradient(&r_vec, h);
            }
            assert!((fluid.acceleration[id] - expected).norm() < 1e-9, "id={id}");
        }
    }

    #[test]
    fn identical_velocities_produce_zero_fluid_fluid_viscosity_acceleration() {
        // No relative motion between neighbors -> no shear -> no viscous
        // force, regardless of proximity or viscosity strength.
        let h = 1.0;
        let params = make_params(5.0, 5.0, h, 0.3);
        let mut fluid = fluid_with_at_least(2);
        fluid.position[0] = Point3::new(0.0, 0.0, 0.0);
        fluid.position[1] = Point3::new(0.3, 0.0, 0.0);
        let v = Vector3::new(2.0, -1.0, 0.5);
        fluid.velocity[0] = v;
        fluid.velocity[1] = v;
        fluid.volume[0] = 0.02;
        fluid.volume[1] = 0.02;
        fluid.acceleration[0] = Vector3::zeros();
        fluid.acceleration[1] = Vector3::zeros();

        let boundary: VolumeMapBoundary = VolumeMapBoundary::default();
        add_viscosity_acceleration::<CubicBSpline3D>(
            &fluid.position,
            &fluid.velocity,
            &fluid.mass,
            &fluid.volume,
            &fluid.neighbor_list,
            &boundary,
            &params,
            &mut fluid.acceleration,
        );

        assert!(fluid.acceleration[0].norm() < 1e-12);
        assert!(fluid.acceleration[1].norm() < 1e-12);
    }

    #[test]
    fn viscosity_acceleration_scales_linearly_with_fluid_viscosity_parameter() {
        let h = 1.0;
        let dx = 0.3;

        let run = |mu: f64| {
            let params = make_params(mu, mu, h, dx);
            let mut fluid = fluid_with_at_least(2);
            fluid.position[0] = Point3::new(0.0, 0.0, 0.0);
            fluid.position[1] = Point3::new(0.3, 0.0, 0.0);
            fluid.velocity[0] = Vector3::new(1.0, 0.0, 0.0);
            fluid.velocity[1] = Vector3::new(-1.0, 0.0, 0.0);
            fluid.volume[0] = 0.02;
            fluid.volume[1] = 0.02;
            fluid.acceleration[0] = Vector3::zeros();
            fluid.acceleration[1] = Vector3::zeros();

            let boundary: VolumeMapBoundary = VolumeMapBoundary::default();
            add_viscosity_acceleration::<CubicBSpline3D>(
                &fluid.position,
                &fluid.velocity,
                &fluid.mass,
                &fluid.volume,
                &fluid.neighbor_list,
                &boundary,
                &params,
                &mut fluid.acceleration,
            );
            fluid.acceleration[0]
        };

        let a1 = run(2.0);
        let a2 = run(4.0);
        assert!((a2 - 2.0 * a1).norm() < 1e-9);
    }

    #[test]
    fn add_viscosity_acceleration_with_no_boundaries_only_applies_fluid_fluid_terms() {
        let h = 1.0;
        let params = make_params(5.0, 5.0, h, 0.3);
        let mut fluid = fluid_with_at_least(1);
        fluid.position[0] = Point3::origin();
        fluid.velocity[0] = Vector3::new(1.0, 0.0, 0.0);
        fluid.volume[0] = 0.02;
        fluid.acceleration[0] = Vector3::zeros();

        let boundary: VolumeMapBoundary = VolumeMapBoundary::default();
        add_viscosity_acceleration::<CubicBSpline3D>(
            &fluid.position,
            &fluid.velocity,
            &fluid.mass,
            &fluid.volume,
            &fluid.neighbor_list,
            &boundary,
            &params,
            &mut fluid.acceleration,
        );

        assert_eq!(fluid.acceleration[0], Vector3::zeros());
    }

    // ─── add_viscosity_acceleration: boundary contribution ──────────────

    #[test]
    fn add_viscosity_acceleration_includes_boundary_contribution() {
        let h = 1.0;
        let dx = 0.3;
        let params = make_params(0.0, 5.0, h, dx); // isolate the boundary term

        let mut fluid = fluid_with_at_least(1);
        fluid.position[0] = Point3::new(0.0, 0.0, 0.0);
        fluid.velocity[0] = Vector3::new(1.0, 0.0, 0.0);
        fluid.volume[0] = 0.02;
        fluid.mass[0] = 0.5;
        fluid.acceleration[0] = Vector3::zeros();

        let boundary_pos = Point3::new(0.2, 0.0, 0.0);
        let boundary_vol = 0.01;
        let mut boundary = MockBoundary::default();
        boundary.entries.push(MockBoundaryEntry {
            samples: vec![MockSample {
                position: boundary_pos,
                velocity: Vector3::zeros(),
                volume: boundary_vol,
            }],
            neighbors_viscosity: vec![vec![0]],
            neighbors_normal: vec![vec![]],
            center_of_mass: None, // static -> no reaction force expected
            ..Default::default()
        });

        add_viscosity_acceleration::<CubicBSpline3D>(
            &fluid.position,
            &fluid.velocity,
            &fluid.mass,
            &fluid.volume,
            &fluid.neighbor_list,
            &boundary,
            &params,
            &mut fluid.acceleration,
        );

        let r_vec = vector(&boundary_pos, &fluid.position[0]);
        let expected = params.boundary_viscosity
            * 2.0
            * (3.0 + 2.0)
            * boundary_vol
            * (fluid.velocity[0] - Vector3::zeros()).dot(&(fluid.position[0] - boundary_pos))
            / ((fluid.position[0] - boundary_pos).norm_squared() + 0.01 * dx.powi(2))
            * CubicBSpline3D::kernel_gradient(&r_vec, h);

        assert!((fluid.acceleration[0] - expected).norm() < 1e-9);
    }

    #[test]
    fn add_viscosity_acceleration_registers_newtons_third_law_reaction_force_on_dynamic_boundaries()
    {
        let h = 1.0;
        let dx = 0.3;
        let params = make_params(0.0, 5.0, h, dx);

        let mut fluid = fluid_with_at_least(1);
        fluid.position[0] = Point3::new(0.0, 0.0, 0.0);
        fluid.velocity[0] = Vector3::new(1.0, 0.0, 0.0);
        fluid.volume[0] = 0.02;
        fluid.mass[0] = 0.5;
        fluid.acceleration[0] = Vector3::zeros();

        let boundary_pos = Point3::new(0.2, 0.0, 0.0);
        let mut boundary = MockBoundary::default();
        boundary.entries.push(MockBoundaryEntry {
            samples: vec![MockSample {
                position: boundary_pos,
                velocity: Vector3::zeros(),
                volume: 0.01,
            }],
            neighbors_viscosity: vec![vec![0]],
            neighbors_normal: vec![vec![]],
            center_of_mass: Some(Point3::new(5.0, 0.0, 0.0)), // dynamic
            ..Default::default()
        });

        let forces_onto_boundary = add_viscosity_acceleration::<CubicBSpline3D>(
            &fluid.position,
            &fluid.velocity,
            &fluid.mass,
            &fluid.volume,
            &fluid.neighbor_list,
            &boundary,
            &params,
            &mut fluid.acceleration,
        );
        for f in forces_onto_boundary {
            boundary.add_force(&f);
        }

        // Force felt by the fluid particle (boundary-only, since
        // fluid_viscosity == 0.0 here). Newton's third law demands the
        // registered reaction force be exactly its negation.
        let force_on_fluid = fluid.mass[0] * fluid.acceleration[0];

        assert_eq!(boundary.recorded_forces.len(), 1);
        let recorded = boundary.recorded_forces[0];
        assert_eq!(recorded.id, 0);
        assert!((recorded.force - (-force_on_fluid)).norm() < 1e-9);
        assert_eq!(recorded.force_location, boundary_pos);
    }

    #[test]
    fn add_viscosity_acceleration_handles_multiple_fluid_particles_independently() {
        let h = 1.0;
        let dx = 0.3;
        let params = make_params(0.0, 5.0, h, dx);

        let mut fluid = fluid_with_at_least(2);
        fluid.position[0] = Point3::new(0.0, 0.0, 0.0);
        fluid.position[1] = Point3::new(0.0, 1.0, 0.0);
        fluid.velocity[0] = Vector3::new(1.0, 0.0, 0.0);
        fluid.velocity[1] = Vector3::new(0.0, 1.0, 0.0);
        fluid.volume[0] = 0.02;
        fluid.volume[1] = 0.02;
        fluid.mass[0] = 0.5;
        fluid.mass[1] = 0.5;
        fluid.acceleration[0] = Vector3::zeros();
        fluid.acceleration[1] = Vector3::zeros();

        let mut boundary = MockBoundary::default();
        boundary.entries.push(MockBoundaryEntry {
            samples: vec![
                MockSample {
                    position: Point3::new(0.2, 0.0, 0.0),
                    velocity: Vector3::zeros(),
                    volume: 0.01,
                },
                MockSample {
                    position: Point3::new(0.0, 1.2, 0.0),
                    velocity: Vector3::zeros(),
                    volume: 0.01,
                },
            ],
            neighbors_viscosity: vec![vec![0], vec![1]],
            neighbors_normal: vec![vec![], vec![]],
            center_of_mass: Some(Point3::new(10.0, 0.0, 0.0)),
            ..Default::default()
        });

        add_viscosity_acceleration::<CubicBSpline3D>(
            &fluid.position,
            &fluid.velocity,
            &fluid.mass,
            &fluid.volume,
            &fluid.neighbor_list,
            &boundary,
            &params,
            &mut fluid.acceleration,
        );

        assert!(
            fluid.acceleration[0].x.abs() > 1e-12,
            "particle 0 should feel a boundary viscosity effect along x"
        );
        assert!(
            fluid.acceleration[1].y.abs() > 1e-12,
            "particle 1 should feel a boundary viscosity effect along y"
        );
        assert_eq!(boundary.recorded_forces.len(), 2);
    }
}
