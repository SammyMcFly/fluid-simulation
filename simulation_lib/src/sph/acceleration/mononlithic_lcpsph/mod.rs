//! Linear complementarity problem SPH (LCPSPH) solver

#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};

use crate::iteration::FeatureIterMut;
use crate::lcp_solver::{
    BetaJoinRule, JointNncg, LcpSolver, LcpSolverVariant, NncgBlock, TerminationCondition,
    converged,
};
use crate::sph::CurrentSystemProperties;
use crate::sph::SystemParameters;
use crate::sph::acceleration::helpers::contact_lcp::{ContactIterate, accept_contact_pressure};
use crate::sph::acceleration::helpers::fluid_lcp::{FluidIterate, FluidProblem};
use crate::sph::acceleration::helpers::gravity::add_gravity_acceleration;
use crate::sph::acceleration::helpers::reset_acceleration;
use crate::sph::acceleration::helpers::sph_viscosity_acceleration::add_viscosity_acceleration;
use crate::sph::acceleration::{AccelerationScheme, SolverMeasurementInfo};
use crate::sph::boundary_handling::{
    BoundaryHandling, EmptyRigidContact, RigidBodyContactProtocol,
};
use crate::sph::fluid::{Fluid, Len};
use crate::sph::kernel::KernelFn;
use crate::sph::setup::input::Parameters;

#[derive(Debug, Default, Clone)]
pub struct MonolithicLCPSPH {
    joint: JointNncg<3>,

    /// Target fluid volume/density error as fraction of the fluid rest volume/density, not percent.
    target_fluid_volume_error: f64,
    /// Target conctact volume error as fraction of the rest volume/density, not percent.
    target_contact_volume_error: f64,
    /// Target friction error.
    target_contact_friction_error: f64,
    boundary_friction_coefficient: f64,
    relaxation_factor: f64,
    min_diagonal_element: f64,

    fluid_lcp: FluidProblem,
    fluid_iterate: FluidIterate,

    boundary_contact_iterate: ContactIterate,

    pub last_solver_iterations: u32,
    /// Predicted density error as fraction of the rest density, not percent.
    pub predicted_density_error: f64,
    /// Final contact volume-error merit of the last coupled solve, as a
    /// fraction of a fluid sample's rest volume (not percent).
    pub last_contact_volume_error: f64,
    /// Final contact friction merit of the last coupled solve, in units of
    /// velocity.
    pub last_contact_friction_error: f64,
}

impl MonolithicLCPSPH {
    const VELOCITY_SLOTS: usize = 1; // live: written by `set_pred_vel_by_applying_acc`, read by `set_source_term_vp`/`set_diagonal_element`
    const ACCELERATION_SLOTS: usize = 1;
    const FREEZE_PRESSURE_WHEN_CONVERGED: bool = true;
    const USE_UPDATED_PRESSURE_FOR_FRICTION_CONE: bool = true;
    const BETA_JOIN_RULE: BetaJoinRule = BetaJoinRule::Sum;
}

impl AccelerationScheme for MonolithicLCPSPH {
    fn new(params: &Parameters) -> Self {
        let mut solver = Self {
            target_fluid_volume_error: params.target_fluid_volume_error / 100.,
            target_contact_volume_error: params.target_contact_volume_error / 100.,
            target_contact_friction_error: params.target_contact_friction_error,
            boundary_friction_coefficient: params.boundary_friction_coefficient,
            relaxation_factor: params.relaxation_factor,
            min_diagonal_element: params.min_diagonal_element,
            ..Default::default()
        };
        solver.set_fluid_lcp_solver(LcpSolverVariant::default());
        solver.set_contact_ncp_solver(LcpSolverVariant::default());
        solver.joint.rule = Self::BETA_JOIN_RULE;
        solver
    }

    fn velocity_slots() -> usize {
        Self::VELOCITY_SLOTS
    }

    fn acceleration_slots() -> usize {
        Self::ACCELERATION_SLOTS
    }

    /// This scheme structurally solves rigid-rigid contact inside its
    /// coupled LCP: the fluid pressure, contact pressure and contact
    /// friction unknowns are accelerated as one system. The setup gate
    /// derives the pairing requirement from this (see
    /// [`AccelerationScheme::SOLVES_RIGID_CONTACT`]).
    fn solves_rigid_contact() -> bool {
        true
    }

    fn set_fluid_lcp_solver(&mut self, variant: LcpSolverVariant) {
        self.fluid_iterate.set_lcp_solver(variant);
    }

    fn set_contact_ncp_solver(&mut self, variant: LcpSolverVariant) {
        self.boundary_contact_iterate.set_lcp_solver(variant);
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
        // solve pressure equation system
        self.solve_lcp::<K>(
            fluid,
            boundary,
            params,
            TerminationCondition::WithFBTolerance(self.target_fluid_volume_error),
            TerminationCondition::WithFBTolerance(self.target_contact_volume_error),
            TerminationCondition::WithFBTolerance(self.target_contact_friction_error),
        );
        // commit extra force
        fluid
            .acceleration
            .feature_iter_mut()
            .zip(fluid.solver_acceleration_slots[0].feature_iter_mut())
            .for_each(|(id_acc, id_extra_acc)| {
                *id_acc += *id_extra_acc;
            });
        if let Some(motion) = boundary.rigid_body_motion() {
            motion.commit_extra_force_and_torque_and_reset();
        }
    }

    /// Return solver-specific measurement data.
    ///
    /// The monolithic scheme iterates fluid and contact unknowns in one
    /// coupled loop, so all three iteration counts coincide; the sequential
    /// scheme is the only one where they differ.
    fn measurement_info(&self) -> SolverMeasurementInfo {
        SolverMeasurementInfo {
            total_solver_iterations: self.last_solver_iterations,
            fluid_solver_iterations: self.last_solver_iterations,
            rigid_body_contact_solver_iterations: self.last_solver_iterations,
            fluid_predicted_volume_error: self.predicted_density_error * 100.,
            contact_volume_error: self.last_contact_volume_error * 100.,
            contact_friction_error: self.last_contact_friction_error,
        }
    }
}

impl MonolithicLCPSPH {
    /// The rigid-contact side of the coupled solve: the boundary
    /// handling's real capability, or [`EmptyRigidContact`] in its
    /// absence — an *empty* contact problem (zero unknowns), which
    /// makes the coupled solve degenerate to the pure fluid LCP instead
    /// of being dropped.
    ///
    /// Legality of the absence is not decided here but at setup
    /// (`SystemConstructor::new` demands both halves — the scheme's
    /// `AccelerationScheme::solves_rigid_contact` machinery and the
    /// handling's protocol — exactly when the scene can produce
    /// contact pairs, i.e. at least two boundary bodies with at
    /// least one dynamic): scenes without pair potential have no
    /// rigid-rigid contact to solve (the broad phase skips
    /// static-static pairs and a lone body has no partner), so the
    /// stand-in is exact there, while an absent probe on a scene
    /// *with* pair potential means setup was bypassed — `solve_lcp`
    /// warns once and stays on the stand-in.
    ///
    /// Probed at each call site and chained into the single use, so
    /// every protocol reference expires with its own statement — the
    /// interleaved fluid helpers borrow `boundary` too, so a single
    /// reference could not span them anyway. Probe answers are
    /// constant per handling type (guarded by the capability-coherence
    /// unit tests), so the repeated probes always resolve to the same
    /// side.
    fn contact_side<'a>(
        boundary: &'a mut impl BoundaryHandling,
        empty: &'a mut EmptyRigidContact,
    ) -> &'a mut dyn RigidBodyContactProtocol {
        boundary.rigid_contact().unwrap_or(empty)
    }

    pub fn solve_lcp<K: KernelFn>(
        &mut self,
        fluid: &mut Fluid,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
        termination_condition_fluid_pressure: TerminationCondition,
        termination_condition_contact_pressure: TerminationCondition,
        termination_condition_contact_friction: TerminationCondition,
    ) {
        // Fluid and rigid-contact LCPs are solved as one coupled system;
        // its boundary side is the handling's rigid contact capability —
        // or `EmptyRigidContact` (via `contact_side`) in its absence.
        if boundary.rigid_contact().is_none() {
            #[cfg(feature = "logging")]
            tracing::warn!(
                handling = boundary.name(),
                "monolithic LCP-SPH running against a boundary handling without \
                 rigid contact capability; the contact side of the coupled solve \
                 is empty"
            );
        }
        let mut empty = EmptyRigidContact;

        Self::contact_side(boundary, &mut empty).prepare_contact_lcp(params.time_increment);
        let n_b = Self::contact_side(boundary, &mut empty).contact_count();
        let n_f = fluid.len();
        if n_f == 0 && n_b == 0 {
            // Nothing was solved this step: report an empty solve instead of
            // the previous step's stale diagnostics.
            self.last_solver_iterations = 0;
            self.predicted_density_error = 0.;
            self.last_contact_volume_error = 0.;
            self.last_contact_friction_error = 0.;
            return;
        }
        self.fluid_lcp
            .prepare::<K>(fluid, boundary, params, self.min_diagonal_element);

        let fluid_pr = &self.fluid_lcp;
        let fluid_it = &mut self.fluid_iterate;
        let bound_it = &mut self.boundary_contact_iterate;

        fluid_it.reset(n_f);
        bound_it.reset(n_b);

        // ── Start solver ──
        fluid.pressure.feature_iter_mut().for_each(|id_pressure| {
            *id_pressure = 0.;
        });
        fluid_it.reset_force::<K>(fluid);
        fluid_it.init_velocity::<K>(fluid, params);

        Self::contact_side(boundary, &mut empty).reset_extra_forces();
        // add_contact_forces with the initial (zero) iterate is a no-op.
        Self::contact_side(boundary, &mut empty).calculate_pred_velocities(params.time_increment);
        fluid_it.init_residual::<K>(fluid, boundary, params);
        Self::contact_side(boundary, &mut empty).contact_residuals(&mut bound_it.contact_residuals);

        let p1 = fluid_pr.jacobi_step(&fluid.pressure, fluid_it, self.relaxation_factor);
        let contact_vars_start = Self::contact_side(boundary, &mut empty).contact_jacobi_step(
            &bound_it.contact_variables,
            &bound_it.contact_residuals,
            self.boundary_friction_coefficient,
            self.relaxation_factor,
        );

        let grad_norm_sq_f_pres = fluid_it.block_pressure.start(&mut fluid.pressure, &p1);
        let grad_norm_sq_b_pres = bound_it.block_pressure.start(
            &mut bound_it.contact_variables.pressure,
            &contact_vars_start.pressure,
        );
        let grad_norm_sq_b_fric = bound_it.block_friction.start(
            &mut bound_it.contact_variables.friction,
            &contact_vars_start.friction,
        );

        self.joint.start([
            grad_norm_sq_f_pres,
            grad_norm_sq_b_pres,
            grad_norm_sq_b_fric,
        ]);

        Self::contact_side(boundary, &mut empty).reset_extra_forces();
        fluid_it.update_extra_force_and_pred_velocity::<K>(fluid, boundary, params);
        Self::contact_side(boundary, &mut empty).add_contact_forces(&bound_it.contact_variables);
        Self::contact_side(boundary, &mut empty).calculate_pred_velocities(params.time_increment);
        fluid_it.update_volume_error::<K>(fluid, boundary, params);
        Self::contact_side(boundary, &mut empty).contact_residuals(&mut bound_it.contact_residuals);

        // ── LcpSolver loop ──
        let contact_volume_scale = 1.0 / params.rest_density_grid_spacing.powi(3);
        let mut solver_iteration = 0;
        Self::contact_side(boundary, &mut empty).contact_merit(
            &bound_it.contact_variables,
            &bound_it.contact_residuals,
            &mut bound_it.contact_merits,
            self.boundary_friction_coefficient,
        );
        let mut fluid_pressure_converged = converged(
            fluid_it.fb_pressure(fluid_pr, &fluid.pressure),
            &termination_condition_fluid_pressure,
            solver_iteration,
        );
        let mut contact_pressure_converged = converged(
            bound_it.contact_merits.pressure * contact_volume_scale, // convert volume error from units of volume to units of params.rest_density_grid_spacing^3
            &termination_condition_contact_pressure,
            solver_iteration,
        );
        while !(fluid_pressure_converged
            && contact_pressure_converged
            && converged(
                bound_it.contact_merits.friction,
                &termination_condition_contact_friction,
                solver_iteration,
            ))
        {
            let fluid_pressure_jacobi =
                fluid_pr.jacobi_step(&fluid.pressure, fluid_it, self.relaxation_factor);
            let contact_vars_jacobi = Self::contact_side(boundary, &mut empty).contact_jacobi_step(
                &bound_it.contact_variables,
                &bound_it.contact_residuals,
                self.boundary_friction_coefficient,
                self.relaxation_factor,
            );

            let (grad_f_pres, grad_norm_sq_f_pres) =
                NncgBlock::gradient(&fluid.pressure, &fluid_pressure_jacobi);
            let (grad_b_pres, grad_norm_sq_b_pres) = NncgBlock::gradient(
                &bound_it.contact_variables.pressure,
                &contact_vars_jacobi.pressure,
            );
            let (grad_b_fric, grad_norm_sq_b_fric) = NncgBlock::gradient(
                &bound_it.contact_variables.friction,
                &contact_vars_jacobi.friction,
            );

            let pressure_frozen = fluid_pressure_converged
                && contact_pressure_converged
                && Self::FREEZE_PRESSURE_WHEN_CONVERGED;
            let beta = self.joint.advance([
                if pressure_frozen {
                    0.
                } else {
                    grad_norm_sq_f_pres
                },
                if pressure_frozen {
                    0.
                } else {
                    grad_norm_sq_b_pres
                },
                grad_norm_sq_b_fric,
            ]);

            // friction first: its cone uses the old p
            if !Self::USE_UPDATED_PRESSURE_FOR_FRICTION_CONE {
                // scope for mut ref of contact
                let contact = Self::contact_side(boundary, &mut empty);
                let p_old = &bound_it.contact_variables.pressure;
                bound_it.block_friction.step(
                    &mut bound_it.contact_variables.friction,
                    &contact_vars_jacobi.friction,
                    &grad_b_fric,
                    beta,
                    false,
                    |i, candidate| {
                        contact.accept_contact_friction(
                            i,
                            p_old[i],
                            candidate,
                            self.boundary_friction_coefficient,
                        )
                    },
                );
            }
            fluid_it.block_pressure.step(
                &mut fluid.pressure,
                &fluid_pressure_jacobi,
                &grad_f_pres,
                beta,
                pressure_frozen,
                |_, candidate| FluidProblem::accept_pressure(candidate),
            );
            bound_it.block_pressure.step(
                &mut bound_it.contact_variables.pressure,
                &contact_vars_jacobi.pressure,
                &grad_b_pres,
                beta,
                pressure_frozen,
                |_, candidate| accept_contact_pressure(candidate),
            );
            // friction last: its cone uses the new p
            if Self::USE_UPDATED_PRESSURE_FOR_FRICTION_CONE {
                // scope for mut ref of contact
                let contact = Self::contact_side(boundary, &mut empty);
                let p_old = &bound_it.contact_variables.pressure;
                bound_it.block_friction.step(
                    &mut bound_it.contact_variables.friction,
                    &contact_vars_jacobi.friction,
                    &grad_b_fric,
                    beta,
                    false,
                    |i, candidate| {
                        contact.accept_contact_friction(
                            i,
                            p_old[i],
                            candidate,
                            self.boundary_friction_coefficient,
                        )
                    },
                );
            }

            Self::contact_side(boundary, &mut empty).reset_extra_forces();
            fluid_it.update_extra_force_and_pred_velocity::<K>(fluid, boundary, params);
            Self::contact_side(boundary, &mut empty)
                .add_contact_forces(&bound_it.contact_variables);
            Self::contact_side(boundary, &mut empty)
                .calculate_pred_velocities(params.time_increment);
            fluid_it.update_volume_error::<K>(fluid, boundary, params);
            Self::contact_side(boundary, &mut empty)
                .contact_residuals(&mut bound_it.contact_residuals);

            Self::contact_side(boundary, &mut empty).contact_merit(
                &bound_it.contact_variables,
                &bound_it.contact_residuals,
                &mut bound_it.contact_merits,
                self.boundary_friction_coefficient,
            );

            fluid_pressure_converged = converged(
                fluid_it.fb_pressure(fluid_pr, &fluid.pressure),
                &termination_condition_fluid_pressure,
                solver_iteration,
            );
            contact_pressure_converged = converged(
                bound_it.contact_merits.pressure * contact_volume_scale, // convert volume error from units of volume to units of params.rest_density_grid_spacing^3
                &termination_condition_contact_pressure,
                solver_iteration,
            );

            solver_iteration += 1;
        }
        #[cfg(feature = "logging")]
        tracing::info!("final solver_iteration: {}", solver_iteration);

        self.last_solver_iterations = solver_iteration;
        self.predicted_density_error = fluid_it.fb_pressure(fluid_pr, &fluid.pressure);
        // `contact_merits` always holds the merits of the final iterate —
        // they are evaluated before the loop for the convergence check and
        // re-evaluated at the end of every loop body. The volume merit is
        // scaled from absolute volume to a fraction of a fluid sample's rest
        // volume (`rest_density_grid_spacing^3`), matching the scale of
        // the stored `target_contact_volume_error`.
        self.last_contact_volume_error = bound_it.contact_merits.pressure * contact_volume_scale;
        self.last_contact_friction_error = bound_it.contact_merits.friction;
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
    use crate::sph::GravityMode;
    use crate::sph::boundary_handling::{
        Boundary, BoundaryCheckpoint, BoundaryConstructionError, BoundaryFeature,
        ForceOntoBoundary, RigidBodyMotionHandling,
    };
    use crate::sph::kernel::CubicBSpline3D;
    use crate::sph::setup::input::{DynamicBoundaryDef, Parameters, StaticBoundaryDef};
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

    /// Matches the setup-test fixture: kernel support radius 1.0, fixed
    /// time increment 0.001 (feature-gated like `SystemParameters`).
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
            rest_density_grid_spacing: 0.5,
            kernel_support_radius: 1.0,
            cubic_serendipity_cell_size: 4.,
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

            // boundary discretization knobs (defaults = old hard-coded values)
            gauss_legendre_quadrature_degree: 30,
            contact_handling_gauss_legendre_quadrature_degree: 4,
            contact_cell_size_factor: 0.5,
            volume_map_cache: None,
        }
    }

    fn make_system_params(dt: f64) -> SystemParameters {
        #[cfg(not(feature = "cfl_time_step"))]
        let mut params = SystemParameters::new(
            dt,
            0.5,
            1.0,
            4.0,
            -1e9,
            0.0,
            0.0,
            0.0,
            GravityMode::default(),
        );
        #[cfg(feature = "cfl_time_step")]
        let mut params = SystemParameters::new(
            0.4,
            0.4,
            0.4,
            0.5,
            1.0,
            4.0,
            -1e9,
            0.0,
            0.0,
            0.0,
            GravityMode::default(),
        );
        // The `cfl_time_step` configuration leaves `time_increment` at 0
        // until the first step; this test solves directly, so pin it.
        params.time_increment = dt;
        params
    }

    /// A cube-sampled fluid with rest volumes established and the
    /// `MonolithicLCPSPH` slot counts sized, as `System::new_boxed`
    /// would have done before the solver runs.
    fn fluid_cube_with_solver_slots() -> Fluid {
        let mesh = cube_trimesh(2.0);
        let mut fluid = Fluid::new();
        fluid
            .add_samples(&mesh, 0, 1000.0, 0.5)
            .expect("fixture samples a volume");
        // `add_samples` leaves `volume` at 0 (live values are established
        // from kernel sums by the system each step); give every sample
        // its rest volume so `1 - rest/volume` starts at exactly 0.
        for (volume, rest_volume) in fluid.volume.iter_mut().zip(&fluid.rest_volume) {
            *volume = *rest_volume;
        }
        fluid.resize_slots(0, 0, 0, 1, 1);
        fluid
    }

    fn reload_neighbors(fluid: &mut Fluid) {
        let mut ns = SpatialHashing::new(1.0);
        let mut nl = NeighborList::new(fluid.len());
        ns.rebuild_neighbor_list(1.0, &fluid.position, &fluid.position, &mut nl);
        fluid.neighbor_list = nl;
    }

    // ─── Mock boundary: motion-capable, contact-incapable ───────────────
    //
    // The shape of `StaticSampleBoundary` that the empty-contact
    // fallback must serve: it advertises `RigidBodyMotionHandling` (so
    // the fluid–boundary force probes resolve) but has no rigid contact
    // protocol (empty entries ⇒ the neighbor/coupling loops never run).

    #[derive(Clone)]
    struct NoopBoundaryObject;

    impl Boundary for NoopBoundaryObject {
        fn center_of_mass(&self) -> Option<Point3<f64>> {
            None
        }
        fn mass(&self) -> Option<f64> {
            unimplemented!("not exercised by MonolithicLCPSPH tests")
        }
        fn inv_inertia_world(&self) -> Option<nalgebra::Matrix3<f64>> {
            unimplemented!("not exercised by MonolithicLCPSPH tests")
        }
        fn body_velocity_at(&self, _position: &Point3<f64>) -> Vector3<f64> {
            unimplemented!("not exercised by MonolithicLCPSPH tests")
        }
        fn calculate_predicted_velocities(&mut self, _time_increment: f64) {
            unimplemented!("not exercised by MonolithicLCPSPH tests")
        }
        fn predicted_velocity(&self) -> Vector3<f64> {
            unimplemented!("not exercised by MonolithicLCPSPH tests")
        }
        fn predicted_angular_velocity(&self) -> Vector3<f64> {
            unimplemented!("not exercised by MonolithicLCPSPH tests")
        }
        fn add_force(&mut self, _force: &ForceOntoBoundary) {}
        fn add_extra_force(&mut self, _force: &ForceOntoBoundary) {}
        fn reset_extra_force(&mut self) {}
        fn max_surface_speed(&self) -> f64 {
            unimplemented!("not exercised by MonolithicLCPSPH tests")
        }
        fn get_neighbors(
            &self,
            _id: usize,
            _mode: crate::sph::boundary_handling::RequestMode,
        ) -> &[usize] {
            &[]
        }
        fn neighbor_position(&self, _id: usize) -> &Point3<f64> {
            unimplemented!("not exercised by MonolithicLCPSPH tests")
        }
        fn neighbor_velocity(&self, _id: usize) -> &Vector3<f64> {
            unimplemented!("not exercised by MonolithicLCPSPH tests")
        }
        fn neighbor_volume(&self, _id: usize) -> f64 {
            unimplemented!("not exercised by MonolithicLCPSPH tests")
        }
        fn neighbor_contribution_gradients(&self, _id: usize) -> &[Vector3<f64>] {
            unimplemented!("not exercised by MonolithicLCPSPH tests")
        }
    }

    #[derive(Clone, Default)]
    struct MotionOnlyBoundary {
        entries: Vec<NoopBoundaryObject>,
    }

    impl BoundaryHandling for MotionOnlyBoundary {
        const NAME: &'static str = "MotionOnlyBoundary";

        fn new() -> Self {
            Self::default()
        }

        fn is_empty(&self) -> bool {
            self.entries.is_empty()
        }

        // ─── Optional capabilities: motion only; the contact-protocol
        // and diagnostics probes keep their `None` defaults.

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
            unimplemented!("not exercised by MonolithicLCPSPH tests")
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
            _search_range: f64,
            _positions: &[Point3<f64>],
            _kernel_support_radius: f64,
        ) {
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
            _selector: &crate::render_info::BoundaryVisualization,
        ) -> crate::render_info::BoundaryVisualization {
            unimplemented!("not exercised by MonolithicLCPSPH tests")
        }
    }

    impl RigidBodyMotionHandling for MotionOnlyBoundary {
        fn add_dynamic_boundary(
            &mut self,
            _mesh: &mut MeshContainer,
            _boundary: &DynamicBoundaryDef,
            _rest_density_grid_spacing: f64,
            _kernel_support_radius: f64,
            _progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
        ) -> Result<(), BoundaryConstructionError> {
            unimplemented!("not exercised by MonolithicLCPSPH tests")
        }

        fn calculate_pred_velocities(&mut self, _time_increment: f64) {}

        fn add_force(&mut self, _force: &ForceOntoBoundary) {}

        fn reset_extra_forces(&mut self) {}

        fn add_extra_force(&mut self, _force: &ForceOntoBoundary) {}

        fn commit_extra_force_and_torque_and_reset(&mut self) {}

        fn step_forward_in_time(&mut self, _time_increment: f64) {}

        fn get_checkpoint(&self) -> BoundaryCheckpoint {
            BoundaryCheckpoint::default()
        }

        fn restore_from_checkpoint(&mut self, _state: &BoundaryCheckpoint) {}
    }

    // ─── The regression: an absent contact capability must not kill the
    // fluid half of the coupled solve ───────────────────────────────────

    /// Regression test: `solve_lcp` used to bail entirely when the
    /// boundary handling has no rigid contact capability — dropping the
    /// *fluid* pressure half of the coupled solve (zero iterations,
    /// pressures left at their initial values), where an empty contact
    /// side must instead degenerate the coupled solve to the pure fluid
    /// LCP.
    #[test]
    fn solve_lcp_degenerates_to_the_fluid_lcp_without_the_contact_capability() {
        let params = make_solver_params();
        let mut solver = MonolithicLCPSPH::new(&params);
        let system_params = make_system_params(0.001);

        // An isolated approaching pair on top of the cube-sampled cloud:
        // far away from everything else (their kernels see only each
        // other), with head-on velocities so the predicted configuration
        // is compressed — negative volume error, and hence positive
        // pressure after the first Jacobi candidate.
        let mut fluid = fluid_cube_with_solver_slots();
        fluid.position[0] = Point3::new(8., 8., 8.);
        fluid.position[1] = Point3::new(8.5, 8., 8.);
        fluid.velocity[0] = Vector3::new(0.1, 0., 0.);
        fluid.velocity[1] = Vector3::new(-0.1, 0., 0.);
        reload_neighbors(&mut fluid);

        let mut boundary = MotionOnlyBoundary::default();
        let mut properties = CurrentSystemProperties::default();

        solver.set_acceleration::<CubicBSpline3D>(
            &mut fluid,
            &mut boundary,
            &system_params,
            &mut properties,
        );

        // The coupled loop ran (the early bail-out used to leave the
        // iteration count at 0); three iterations is the mandatory
        // warm-up built into `converged`.
        assert!(
            solver.last_solver_iterations >= 3,
            "coupled solve did not run; iterations = {}",
            solver.last_solver_iterations
        );

        // The pressure LCP produced actual pressure for the compressed
        // pair (the early bail-out used to leave pressures at 0).
        assert!(
            fluid.pressure.iter().any(|&p| p > 0.),
            "no positive pressure after the coupled solve"
        );

        // And nothing went non-finite on the empty contact side.
        assert!(fluid.pressure.iter().all(|p| p.is_finite()));
        assert!(
            fluid
                .solver_acceleration_slots
                .iter()
                .flat_map(|slot| slot.iter())
                .all(|a| a.norm().is_finite())
        );
        assert!(solver.predicted_density_error.is_finite());

        // The degenerated solve reports its diagnostics through
        // `measurement_info`: the fluid half ran (iterations and a finite
        // fluid merit), the empty contact half contributes exactly zeros
        // — no contact cells, hence no contact volume error or friction.
        let info = solver.measurement_info();
        assert!(info.total_solver_iterations >= 3);
        assert_eq!(info.fluid_solver_iterations, info.total_solver_iterations);
        assert_eq!(
            info.rigid_body_contact_solver_iterations,
            info.total_solver_iterations
        );
        assert!(info.fluid_predicted_volume_error.is_finite());
        assert_eq!(info.contact_volume_error, 0.0);
        assert_eq!(info.contact_friction_error, 0.0);
    }

    /// The both-sides-empty early return must not leak the diagnostics of
    /// an earlier step into the next measurement row: an empty system
    /// reports an empty solve (all zeros).
    #[test]
    fn solve_lcp_reports_zeros_when_fluid_and_contact_sides_are_both_empty() {
        let params = make_solver_params();
        let mut solver = MonolithicLCPSPH::new(&params);
        let system_params = make_system_params(0.001);

        // Seed the diagnostics with the non-zero values a previous step
        // with a non-empty problem could have left behind.
        solver.last_solver_iterations = 12;
        solver.predicted_density_error = 0.042;
        solver.last_contact_volume_error = 0.042;
        solver.last_contact_friction_error = 0.042;

        // Neither side has any unknown: no fluid particles, and a
        // boundary handling whose contact side `contact_count()`s empty.
        let mut empty_fluid = Fluid::new();
        let mut boundary = MotionOnlyBoundary::default();

        solver.solve_lcp::<CubicBSpline3D>(
            &mut empty_fluid,
            &mut boundary,
            &system_params,
            TerminationCondition::WithFBTolerance(1e-3),
            TerminationCondition::WithFBTolerance(1e-3),
            TerminationCondition::WithFBTolerance(1e-3),
        );

        assert_eq!(solver.last_solver_iterations, 0);
        assert_eq!(solver.predicted_density_error, 0.);
        assert_eq!(solver.last_contact_volume_error, 0.);
        assert_eq!(solver.last_contact_friction_error, 0.);
    }
}
