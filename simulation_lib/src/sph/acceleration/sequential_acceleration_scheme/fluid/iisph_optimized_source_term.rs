//! Implicit imcompressible SPH (SESPH) pressure solver with "optimized source term"
//!
//! Unlike every other `FluidSolver` in this crate, `solve_and_add_acceleration`
//! runs TWO separate global pressure solves per call (EQS1, EQS2), each time
//! pressure is applied via `add_pressure_acceleration` with `custom_target == None`.
//!
//! The actual position/velocity update happens within this solver by computing into
//! solver_position_slots[0]/solver_velocity_slots[0] — the field for the predicted position
//! and velocity. No real IntegrationScheme involvement needed; pair with
//! IntegrationSchemeVariant::TakePredicted.
//!
//! # Limitation: no support for dynamic boundaries
//! To function correctly with this solver, dynamic boundaries will need to be able
//! to update positions and velocities separately. Additionally, support for predicted
//! positions and velocities will need to be added.
//!
//! To prevent silent failures, the combination of this solver running with dynamic
//! boundaries is guarded from running.
use nalgebra::Matrix3;
#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};

use crate::iteration::{FeatureIterMut, zip_enumerate_mut};
use crate::sph::CurrentSystemProperties;
use crate::sph::SystemParameters;
use crate::sph::acceleration::SolverMeasurementInfo;
use crate::sph::acceleration::helpers::gravity::add_gravity_acceleration;
use crate::sph::acceleration::helpers::sph_pressure_acceleration::add_pressure_acceleration;
use crate::sph::acceleration::helpers::sph_viscosity_acceleration::add_viscosity_acceleration;
use crate::sph::acceleration::helpers::{reset_acceleration, set_pred_vel_by_applying_acc};
use crate::sph::acceleration::sequential_acceleration_scheme::fluid::iisph::TerminationCondition;
use crate::sph::acceleration::sequential_acceleration_scheme::fluid::{FluidSolver, IISPH};
use crate::sph::boundary_handling::{BoundaryHandling, RequestMode};
use crate::sph::fluid::{Fluid, Len};
use crate::sph::kernel::KernelFn;
use crate::sph::setup::input::Parameters;
use crate::utilities::{Outer, vector};

#[derive(Clone)]
pub struct IISPHwOST {
    inner: IISPH,
}

impl IISPHwOST {
    const POSITION_SLOTS: usize = 1;
    const VELOCITY_SLOTS: usize = 1;
    const MANAGES_OWN_INTEGRATION: bool = true;
    const SUPPORTS_DYNAMIC_BOUNDARIES: bool = false;
}

impl FluidSolver for IISPHwOST {
    fn new(params: &Parameters) -> Self {
        Self {
            inner: IISPH::new(params),
        }
    }

    fn position_slots() -> usize {
        Self::POSITION_SLOTS
    }

    fn velocity_slots() -> usize {
        Self::VELOCITY_SLOTS
    }

    fn manages_own_integration() -> bool {
        Self::MANAGES_OWN_INTEGRATION
    }

    fn supports_dynamic_boundaries() -> bool {
        Self::SUPPORTS_DYNAMIC_BOUNDARIES
    }

    fn set_acceleration<K: KernelFn>(
        &mut self,
        fluid: &mut Fluid,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
        _properties: &mut CurrentSystemProperties,
    ) {
        // reset acceleration
        reset_acceleration(fluid);
        // add gravity acceleration
        add_gravity_acceleration(
            &fluid.position,
            boundary,
            params.gravity_mode,
            &mut fluid.acceleration,
        );
        // add viscosity acceleration
        let forces_onto_boundary = add_viscosity_acceleration::<K>(
            &fluid.position,
            &fluid.velocity,
            &fluid.mass,
            &fluid.volume,
            &fluid.neighbor_list,
            boundary,
            params,
            &mut fluid.acceleration,
        );
        if let Some(motion) = boundary.rigid_body_motion() {
            for force in forces_onto_boundary {
                motion.add_force(&force);
            }
        }

        self.inner.resize_scratch(fluid.len());
        // solve EQS1
        {
            // set predicted velocity by applying non-pressure acceleration
            set_pred_vel_by_applying_acc(fluid, params, false);
            // set source term
            self.inner.set_source_term_vde::<K>(fluid, boundary, params);
            // self.set_source_term_vp(false);
            // solve pressure equation system
            self.inner.resolve_pressure_globally::<K>(
                fluid,
                boundary,
                params,
                false,
                TerminationCondition::AfterIteration(3),
                // TerminationCondition::TargetDensityError(params.target_density_error),
                true,
            );
            // set acceleration to pressure acceleration with pressure from EQS1
            let forces_onto_boundary = add_pressure_acceleration::<K>(
                &fluid.position,
                &fluid.mass,
                &fluid.volume,
                &fluid.pressure,
                &fluid.neighbor_list,
                boundary,
                params,
                true,
                &mut fluid.acceleration,
            );
            if let Some(motion) = boundary.rigid_body_motion() {
                for force in forces_onto_boundary {
                    motion.add_force(&force);
                }
            }
        }
        // println!("pressure acc eq1: {}", self.particles[200].acc());
        // set predicted velocity and positions
        {
            // set predicted velocity
            set_pred_vel_by_applying_acc(fluid, params, true);
            // set predicted position
            fluid.solver_position_slots[0]
                .feature_iter_mut()
                .enumerate()
                .for_each(|(id, id_position_pred)| {
                    *id_position_pred = fluid.position[id]
                        + params.time_increment * fluid.solver_velocity_slots[0][id];
                });
        }
        // solve EQS2
        {
            // set source term
            self.inner
                .set_source_term_vp::<K>(fluid, boundary, params, false);
            // solve pressure equation system
            self.inner.resolve_pressure_globally::<K>(
                fluid,
                boundary,
                params,
                false,
                TerminationCondition::TargetDensityError(self.inner.target_density_error),
                true,
            );
            // set acceleration to pressure acceleration with pressure from EQS2
            let forces_onto_boundary = add_pressure_acceleration::<K>(
                &fluid.position,
                &fluid.mass,
                &fluid.volume,
                &fluid.pressure,
                &fluid.neighbor_list,
                boundary,
                params,
                true,
                &mut fluid.acceleration,
            );
            if let Some(motion) = boundary.rigid_body_motion() {
                for force in forces_onto_boundary {
                    motion.add_force(&force);
                }
            }
        }
        // write new positions and resampled velocities to predicted velocity and position field of each particle
        {
            zip_enumerate_mut!(
                mut [fluid.solver_position_slots[0], self.inner.pressure_acc_f],
                ref [
                    pos_now = fluid.position,
                    vel_pred = fluid.solver_velocity_slots[0],
                    acceleration = fluid.acceleration,
                    volume = fluid.volume,
                    f_neighbors = fluid.neighbor_list,
                    boundary = boundary,
                ],
                |id, id_position_pred, id_pressure_acc_f| {
                    // calculate new position and store it intermediately
                    let new_pos = *id_position_pred
                        + params.time_increment.powi(2) * acceleration[id]; // TODO uncomment
                    // calculate and set velocity gradient (Jacobian) as predicted velocity
                    let mut jac_vel = Matrix3::zeros();
                    for &f_neighbor in f_neighbors.get_neighbors(id) {
                        let r_vec = vector(
                            &pos_now[f_neighbor],
                            &pos_now[id],
                        );
                        jac_vel -= volume[f_neighbor]
                            * (vel_pred[id] - vel_pred[f_neighbor]).outer(
                                &K::kernel_gradient(
                                    &r_vec,
                                    params.kernel_support_radius,
                                ),
                            );
                    }
                    for b in boundary.iter() {
                        for &b_neighbor in b.get_neighbors(id, RequestMode::Normal) {
                            let r_vec = vector(
                                b.neighbor_position(b_neighbor),
                                &pos_now[id],
                            );
                            jac_vel -= b.neighbor_volume(b_neighbor)
                                * (vel_pred[id]
                                    - b.neighbor_velocity(b_neighbor))
                                .outer(&K::kernel_gradient(
                                    &r_vec,
                                    params.kernel_support_radius,
                                ));
                        }
                    }
                    // calculate new velocity and intermediately store it as pressure_acc_f to avoid race condition on .vel().pred()
                    // particle.pressure_acc_f[id] = vel_pred[id] + jac_vel*(new_pos - pos_pred[id]); // original "optimized source term" approach
                    // particle.pressure_acc_f[id] = vel_pred[id] + jac_vel*(new_pos - pos_pred[id]) + params.time_increment*particle.acc(); // TODO test
                    // particle.pressure_acc_f[id] = vel_pred[id]; // TODO test
                    *id_pressure_acc_f =
                        vel_pred[id] + params.time_increment * acceleration[id]; // DFSPH approach
                    // store new position in predicted position
                    *id_position_pred = new_pos;
                }
            );
            // move velocity from pressure_acc_f to predicted velocity
            fluid.solver_velocity_slots[0]
                .feature_iter_mut()
                .enumerate()
                .for_each(|(id, id_vel_pred)| {
                    *id_vel_pred = self.inner.pressure_acc_f[id];
                });
        }
        // pressure acceleration is applied to particle movement implicitly
        // resulting in the velocity and position predictions
        // Those predicted positions and velocities are commited to in the TakePredicted
        // integration scheme, which is the mandatory pairing with this solver type.
        std::mem::swap(
            &mut fluid.integrator_position_slots[0],
            &mut fluid.solver_position_slots[0],
        );
        std::mem::swap(
            &mut fluid.integrator_velocity_slots[0],
            &mut fluid.solver_velocity_slots[0],
        );
    }

    /// Return solver-specific measurement data.
    ///
    /// The reported merit is the inner IISPH density residual (not a volume
    /// error): within `Measurement` it shares the LCP family's
    /// `fluid_predicted_volume_error` column, which over-commits slightly for
    /// IISPH but keeps the CSV schema uniform across schemes.
    fn measurement_info(&self) -> SolverMeasurementInfo {
        SolverMeasurementInfo {
            fluid_solver_iterations: self.inner.last_solver_iterations,
            fluid_predicted_volume_error: self.inner.predicted_density_error * 100.,
            ..Default::default()
        }
    }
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
    use crate::sph::acceleration::helpers::gravity::GravityMode;
    use crate::sph::boundary_handling::{
        Boundary, BoundaryCheckpoint, BoundaryConstructionError, BoundaryFeature,
        ForceOntoBoundary, RigidBodyMotionHandling, VolumeMapBoundary,
    };
    use crate::sph::kernel::CubicBSpline3D;

    // ─── Fixtures / helpers ─────────────────────────────────────────────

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
            cubic_serendipity_cell_size: 1.0,
            disable_particles_below: -1e9,
            fluid_viscosity: 0.0,
            boundary_viscosity: 0.0,
            boundary_pressure_acceleration_weighting: 0.0,
            boundary_rest_volume_weighting: 0.0,
            stiffness: 0.0,
            target_fluid_volume_error: target_density_error,
            relaxation_factor,
            min_diagonal_element,
            boundary_friction_coefficient: 1.5,
            target_contact_volume_error: 1e-5,
            target_contact_friction_error: 1e-3,

            // boundary discretization knobs (defaults = old hard-coded values)
            gauss_legendre_quadrature_degree: 30,
            contact_handling_gauss_legendre_quadrature_degree: 4,
            contact_cell_size_factor: 0.5,
            volume_map_cache: None,
        }
    }

    /// Directly overwrites the private `time_increment` field — legal here
    /// since this test module is a descendant of `sph`.
    fn make_system_params(
        dt: f64,
        kernel_support_radius: f64,
        rest_density_grid_spacing: f64,
        boundary_pressure_acceleration_weighting: f64,
    ) -> SystemParameters {
        #[cfg(not(feature = "cfl_time_step"))]
        let mut params = SystemParameters::new(
            dt,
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
            0.4,
            0.4,
            rest_density_grid_spacing,
            kernel_support_radius,
            4.0,
            -1e9,
            0.0,
            0.0,
            boundary_pressure_acceleration_weighting,
            GravityMode::default(),
        );
        params.time_increment = dt;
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
        assert!(fluid.len() >= min_n);
        fluid
    }

    /// Mirrors what `System::new_boxed` does via the active fluid solver's `position_slots()`/
    /// `velocity_slots()` before any solver method runs on a `Fluid`. `IISPH`
    /// declares `POSITION_SLOTS = 1`/`VELOCITY_SLOTS = 1` (see
    /// `iisph.rs`), so every test that calls
    /// `set_source_term_vp`, `set_diagonal_element`, `resolve_pressure_globally`,
    /// or `solve_and_add_acceleration` needs this — those methods index
    /// `fluid.solver_position_slots[0]`/`solver_velocity_slots[0]`
    /// unconditionally, even when `with_pred_positions == false`.
    fn with_solver_slots(mut fluid: Fluid) -> Fluid {
        fluid.resize_slots(1, 1, 1, 1, 0); // integrator: 1/1, solver: 1/1
        fluid
    }

    /// Builds the fluid's neighbor list from the positions the pipelines
    /// under test read: production consumes `fluid.neighbor_list`, so the
    /// rebuilt list has to be assigned to it (`Fluid::add_samples` leaves a
    /// fresh-but-empty list behind that the solvers never rebuild for you).
    fn build_fluid_neighbor_list(positions: &[Point3<f64>], radius: f64) -> NeighborList {
        let mut ns = SpatialHashing::new(radius);
        let mut nl = NeighborList::new(positions.len());
        ns.rebuild_neighbor_list(radius, positions, positions, &mut nl);
        nl
    }

    // ─── Mock boundary (scoped to this test module) ─────────────────────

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
        /// `None` => massless, no gravitational force.
        mass: Option<f64>,
        /// Per fluid id: the precomputed `V_b * grad W` contribution gradient
        /// for each entry of [`Self::neighbors_normal`], mirroring what real
        /// handings store during `rebuild_neighbor_list`. Production
        /// consumes these instead of recomputing `V_b * kernel_gradient`.
        contribution_gradients: Vec<Vec<Vector3<f64>>>,
    }

    impl Boundary for MockBoundaryEntry {
        fn center_of_mass(&self) -> Option<Point3<f64>> {
            self.center_of_mass
        }
        fn mass(&self) -> Option<f64> {
            self.mass
        }
        fn inv_inertia_world(&self) -> Option<Matrix3<f64>> {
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
        _id: usize,
        _force: Vector3<f64>,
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
            _mesh: &mut crate::utilities::triangle_mesh::MeshContainer,
            _boundary: &crate::sph::setup::input::StaticBoundaryDef,
            _r: f64,
            _k: f64,
            _progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
        ) -> Result<(), BoundaryConstructionError> {
            unimplemented!("not exercised by IISPHwOST tests")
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
        fn get_visualization(
            &self,
            _s: &crate::render_info::BoundaryVisualization,
        ) -> crate::render_info::BoundaryVisualization {
            unimplemented!("not exercised by IISPHwOST tests")
        }
    }
    impl RigidBodyMotionHandling for MockBoundary {
        fn add_dynamic_boundary(
            &mut self,
            _mesh: &mut crate::utilities::triangle_mesh::MeshContainer,
            _boundary: &crate::sph::setup::input::DynamicBoundaryDef,
            _r: f64,
            _k: f64,
            _progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
        ) -> Result<(), BoundaryConstructionError> {
            unimplemented!("not exercised by IISPHwOST tests")
        }
        fn calculate_pred_velocities(&mut self, _time_increment: f64) {
            unimplemented!()
        }

        fn add_force(&mut self, force: &ForceOntoBoundary) {
            self.recorded_forces.push(RecordedForce {
                _id: force.id,
                _force: force.force,
                _force_location: force.force_location,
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
        fn restore_from_checkpoint(&mut self, _s: &BoundaryCheckpoint) {
            unimplemented!()
        }
    }
    // ─── new / measurement_info ─────────────────────────────────────────

    #[test]
    fn new_delegates_to_inner_iisph_with_matching_fields() {
        let solver = IISPHwOST::new(&make_solver_params(0.02, 0.6, 1e-7));
        // `Parameters` carries the target as PERCENT; `IISPH` stores it as a
        // FRACTION of the rest density (divide by 100) -- see the field's
        // doc comment and `IISPH::new`.
        assert_eq!(solver.inner.target_density_error, 0.02 / 100.0);
        assert_eq!(solver.inner.relaxation_factor, 0.6);
        assert_eq!(solver.inner.min_diagonal_element, 1e-7);
    }

    #[test]
    fn measurement_info_surfaces_inner_fields() {
        let mut solver = IISPHwOST::new(&make_solver_params(0.02, 0.6, 1e-7));
        solver.inner.last_solver_iterations = 4;
        // Stored as a fraction of the rest density; `measurement_info`
        // surfaces fractions as PERCENT (multiplies by 100).
        solver.inner.predicted_density_error = 0.03;

        let info = solver.measurement_info();
        // Diagnostics only: configuration (target, relaxation factor) is
        // no longer surfaced here — it is echoed from the parameter file
        // by `MeasurementParameters`.
        assert_eq!(info.fluid_solver_iterations, 4);
        assert_eq!(info.total_solver_iterations, 0);
        assert_eq!(info.rigid_body_contact_solver_iterations, 0);
        assert!((info.fluid_predicted_volume_error - 3.0).abs() < 1e-12); // 0.03 fraction -> 3 percent
        assert_eq!(info.contact_volume_error, 0.0);
        assert_eq!(info.contact_friction_error, 0.0);
    }

    // ─── Fully deterministic end-to-end trace: an isolated particle ─────
    //
    // With zero fluid and zero boundary neighbors throughout, every pressure
    // term in both EQS1 and EQS2 vanishes exactly, making the full two-stage
    // pipeline hand-computable:
    //   - pressure ends at 0.0 (isolated -> a_ff == 0 -> `initialize` yields 0)
    //   - fluid.acceleration ends at 0.0 — NOT the preexisting acceleration
    //     `g` set before the call, because BOTH `add_pressure_acceleration`
    //     calls inside this solver use `overwrite == true` with
    //     `custom_target == None`, discarding whatever was in
    //     `fluid.acceleration` beforehand. This deviates from the
    //     `FluidSolver::solve_and_add_acceleration` trait's documented
    //     contract ("non-pressure accelerations already accumulated ...")
    //     — apparently intentional here, since the actual position/velocity
    //     update happens via `position_pred`/`velocity_pred`, meant to be
    //     paired with `IntegrationSchemeVariant::TakePredicted` (see
    //     `Procedures::integration_scheme`'s doc comment).
    //   - velocity_pred ends at `velocity + dt * g` (plain explicit-Euler,
    //     since no pressure correction ever applies to an isolated particle)
    //   - position_pred ends at `position + dt * (velocity + dt * g)`

    #[test]
    fn solve_and_add_acceleration_on_an_isolated_particle_matches_the_exact_hand_derivation() {
        let h = 1.0;
        let dt = 0.05;
        let params = make_system_params(dt, h, 0.3, 0.0);
        let mut solver = IISPHwOST::new(&make_solver_params(0.01, 0.5, 1e-9));

        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        // Isolate EVERY particle, not just the one under test: both EQS
        // stages solve over all sampled particles, so any background
        // neighbor pair would (a) break the "zero fluid/boundary neighbors"
        // premise of the hand derivation and (b) keep EQS2's density error
        // above target for particles whose volume differs from the rest
        // volume (the cube fixture samples at spacing 0.5).
        for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
            *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
        }
        for i in 0..fluid.len() {
            fluid.volume[i] = fluid.rest_volume[i];
        }
        let pos0 = Point3::new(1.0, 2.0, 3.0);
        let vel0 = Vector3::new(0.5, 0.0, 0.0);
        let g = Vector3::new(0.0, 0.0, -9.81);
        fluid.position[0] = pos0;
        fluid.velocity[0] = vel0;
        fluid.mass[0] = 0.5;
        fluid.acceleration[0] = g; // preexisting acceleration, expected to be discarded
        fluid.neighbor_list = build_fluid_neighbor_list(&fluid.position, h);

        let mut boundary: VolumeMapBoundary = VolumeMapBoundary::default();
        let mut properties = CurrentSystemProperties::default();

        solver.set_acceleration::<CubicBSpline3D>(
            &mut fluid,
            &mut boundary,
            &params,
            &mut properties,
        );

        assert_eq!(fluid.pressure[0], 0.0);
        assert_eq!(
            fluid.acceleration[0],
            Vector3::zeros(),
            "acceleration must be overwritten to zero, not retain the preexisting gravity g"
        );

        let expected_vel_pred = vel0 + dt * g;
        assert!(
            (fluid.integrator_velocity_slots[0][0] - expected_vel_pred).norm() < 1e-9,
            "expected {expected_vel_pred:?}, got {:?}",
            fluid.integrator_velocity_slots[0][0]
        );

        let expected_pos_pred = pos0 + dt * expected_vel_pred;
        assert!(
            (fluid.integrator_position_slots[0][0] - expected_pos_pred).norm() < 1e-9,
            "expected {expected_pos_pred:?}, got {:?}",
            fluid.integrator_position_slots[0][0]
        );
    }

    // ─── Dynamic boundary: force registered twice per call ─────────────

    #[test]
    fn solve_and_add_acceleration_registers_a_reaction_force_once_per_stage_on_dynamic_boundaries()
    {
        // Unlike the other pressure solvers (which call `add_pressure_
        // acceleration` with `custom_target == None` exactly once), this
        // solver commits pressure TWICE per call — once for EQS1, once for
        // EQS2 — so a dynamic boundary neighbor present throughout receives
        // TWO separate reaction-force registrations, not one.
        let h = 1.0;
        let weighting = 1.0;
        let dx = 0.3;
        let params = make_system_params(0.05, h, dx, weighting);
        let mut solver = IISPHwOST::new(&make_solver_params(0.01, 0.5, 1e-9));

        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        // Isolate the particle under test from the background cube (see the
        // isolated-particle test above); the neighbor list must be rebuilt
        // from the moved positions.
        for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
            *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
        }
        for i in 0..fluid.len() {
            fluid.volume[i] = fluid.rest_volume[i];
        }
        fluid.position[0] = Point3::origin();
        fluid.velocity[0] = Vector3::zeros();
        fluid.mass[0] = 0.5;
        fluid.volume[0] = fluid.rest_volume[0] * 0.5; // compressed -> nonzero pressure likely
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
            mass: Some(2.0), // probed by `add_gravity_acceleration` (Uniform mode)
            ..Default::default()
        });
        let mut properties = CurrentSystemProperties::default();

        solver.set_acceleration::<CubicBSpline3D>(
            &mut fluid,
            &mut boundary,
            &params,
            &mut properties,
        );

        assert_eq!(
            boundary.recorded_forces.len(),
            2,
            "expected one force registration for EQS1's pressure and one for EQS2's"
        );
    }

    #[test]
    fn solve_and_add_acceleration_registers_no_reaction_force_for_static_boundaries() {
        let h = 1.0;
        let weighting = 1.0;
        let dx = 0.3;
        let params = make_system_params(0.05, h, dx, weighting);
        let mut solver = IISPHwOST::new(&make_solver_params(0.01, 0.5, 1e-9));

        let mut fluid = with_solver_slots(fluid_with_at_least(1));
        // Same isolation as in the dynamic-boundary test above.
        for (i, p) in fluid.position.iter_mut().enumerate().skip(1) {
            *p = Point3::new(10_000.0 + 1000.0 * i as f64, 0.0, 0.0);
        }
        for i in 0..fluid.len() {
            fluid.volume[i] = fluid.rest_volume[i];
        }
        fluid.position[0] = Point3::origin();
        fluid.velocity[0] = Vector3::zeros();
        fluid.mass[0] = 0.5;
        fluid.volume[0] = fluid.rest_volume[0] * 0.5;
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
            // The boundary term must be *active* (a real gradient --
            // production consumes the precomputed `V_b * grad W`) while
            // still registering no force, since the boundary is static.
            contribution_gradients: vec![vec![
                0.01 * CubicBSpline3D::kernel_gradient(
                    &vector(&boundary_pos, &fluid.position[0]),
                    h,
                ),
            ]],
            center_of_mass: None, // static
            ..Default::default()
        });
        let mut properties = CurrentSystemProperties::default();

        solver.set_acceleration::<CubicBSpline3D>(
            &mut fluid,
            &mut boundary,
            &params,
            &mut properties,
        );

        assert!(boundary.recorded_forces.is_empty());
    }
}
