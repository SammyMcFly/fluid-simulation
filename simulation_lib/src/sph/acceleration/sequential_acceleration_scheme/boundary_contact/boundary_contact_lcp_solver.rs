//! Boundary contact solver module

use crate::lcp_solver::{
    BetaJoinRule, JointNncg, LcpSolver, LcpSolverVariant, NncgBlock, TerminationCondition,
    converged,
};
use crate::sph::CurrentSystemProperties;
use crate::sph::SystemParameters;
use crate::sph::acceleration::SolverMeasurementInfo;
use crate::sph::acceleration::helpers::contact_lcp::{ContactIterate, accept_contact_pressure};
use crate::sph::acceleration::sequential_acceleration_scheme::boundary_contact::BoundaryContactSolver;
use crate::sph::boundary_handling::BoundaryHandling;
use crate::sph::kernel::KernelFn;
use crate::sph::setup::input::Parameters;

#[derive(Debug, Default, Clone)]
pub struct BoundaryContactLcpSolver {
    joint: JointNncg<2>,

    /// Target volume/density error as fraction of the rest density, not percent.
    target_contact_volume_error: f64,
    /// Target friction error.
    target_contact_friction_error: f64,
    boundary_friction_coefficient: f64,
    relaxation_factor: f64,

    boundary_contact_iterate: ContactIterate,

    /// Iterations of the last contact solve.
    last_solver_iterations: u32,
    /// Final contact volume-error merit of the last solve, as a fraction of a
    /// fluid sample's rest volume (not percent).
    last_contact_volume_error: f64,
    /// Final contact friction merit of the last solve, in units of velocity.
    last_contact_friction_error: f64,
}

impl BoundaryContactLcpSolver {
    const FREEZE_PRESSURE_WHEN_CONVERGED: bool = true;
    const USE_UPDATED_PRESSURE_FOR_FRICTION_CONE: bool = true;
    const BETA_JOIN_RULE: BetaJoinRule = BetaJoinRule::Weighted;
}

impl BoundaryContactSolver for BoundaryContactLcpSolver {
    fn new(params: &Parameters) -> Self {
        let mut solver = Self {
            target_contact_volume_error: params.target_contact_volume_error / 100.,
            target_contact_friction_error: params.target_contact_friction_error,
            boundary_friction_coefficient: params.boundary_friction_coefficient,
            relaxation_factor: params.relaxation_factor,
            ..Default::default()
        };
        solver.set_lcp_solver(LcpSolverVariant::default());
        solver
    }

    /// This stage solves the rigid-rigid contact LCP; hence the derived
    /// pairing requirement at setup (see
    /// [`BoundaryContactSolver::SOLVES_RIGID_CONTACT`]).
    const SOLVES_RIGID_CONTACT: bool = true;

    // Selects the LCP solver variant. Solvers without an LCP solve ignore it.
    fn set_lcp_solver(&mut self, variant: LcpSolverVariant) {
        self.boundary_contact_iterate.set_lcp_solver(variant);

        self.joint.rule = Self::BETA_JOIN_RULE;
    }

    /// Compute and set all accelerations and set it as fluid samples'
    /// accelerations. This includes non-pressure accelerations
    /// (gravity, viscosity), as well as pressure acceleration
    /// and rigid contact handling.
    fn set_acceleration<K: KernelFn>(
        &mut self,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
        _properties: &mut CurrentSystemProperties,
    ) {
        self.solve(
            boundary,
            params.time_increment,
            params.rest_density_grid_spacing,
            TerminationCondition::WithFBTolerance(self.target_contact_volume_error),
            TerminationCondition::WithFBTolerance(self.target_contact_friction_error),
        );
    }

    /// Return solver-specific measurement data: the diagnostics of this
    /// stage's last contact solve. A stage that skipped (no rigid-contact
    /// capability, or no contact cells) reports zeros.
    fn measurement_info(&self) -> SolverMeasurementInfo {
        SolverMeasurementInfo {
            rigid_body_contact_solver_iterations: self.last_solver_iterations,
            contact_volume_error: self.last_contact_volume_error * 100.,
            contact_friction_error: self.last_contact_friction_error,
            ..Default::default()
        }
    }
}

impl BoundaryContactLcpSolver {
    /// Solves the rigid-rigid contact pressure LCP for all currently
    /// active cells via NNCG-accelerated Jacobi iteration (Probst &
    /// Teschner, Algorithm 2, extended with the SDF-quadrature-based
    /// `V_c^err`), and commits the resulting contact forces/torques onto
    /// the involved `RigidBodyMotion`s.
    ///
    /// Note: this only *adds* to `motion.force`/`motion.torque` — it does
    /// NOT call `step_forward_in_time`. The caller (`step_forward_in_time`
    /// of this `BoundaryHandling` impl) must still integrate afterwards.
    pub fn solve(
        &mut self,
        boundary: &mut impl BoundaryHandling,
        time_increment: f64,
        rest_density_grid_spacing: f64,
        termination_condition_contact_pressure: TerminationCondition,
        termination_condition_contact_friction: TerminationCondition,
    ) {
        // Reset the diagnostics of the previous step before touching the
        // contact problem: an empty or skipped solve reports zeros, not the
        // stale merits of the step before.
        self.last_solver_iterations = 0;
        self.last_contact_volume_error = 0.;
        self.last_contact_friction_error = 0.;

        // This stage solves nothing but rigid-rigid contact, so a
        // handling without the rigid-contact capability leaves it with
        // literally nothing to do — skip the stage. (The monolithic
        // solver cannot skip: there the fluid half must still be
        // solved, so the absence degenerates through
        // `EmptyRigidContact`.) Setup guarantees absence only on
        // scenes that cannot produce contact pairs — every pair needs
        // a dynamic partner (the broad phase skips static-static
        // pairs) and a lone body has no partner at all — so the skip
        // drops exactly an empty contact problem, the same one from
        // which a capability with zero contact cells exits via
        // `n == 0` just below. An absent probe on a scene that can
        // produce pairs means setup was bypassed; warn (defense in
        // depth).
        let Some(contact) = boundary.rigid_contact() else {
            #[cfg(feature = "logging")]
            tracing::warn!(
                handling = boundary.name(),
                "boundary contact stage skipped: the boundary handling has no \
                 rigid contact capability"
            );
            return;
        };

        contact.prepare_contact_lcp(time_increment);
        let n = contact.contact_count();
        if n == 0 {
            return;
        }

        let bound_it = &mut self.boundary_contact_iterate;

        bound_it.reset(n);

        // ── Start: erster Jacobi-Schritt mit p = 0 ──
        contact.reset_extra_forces();
        contact.add_contact_forces(&bound_it.contact_variables);
        contact.calculate_pred_velocities(time_increment);
        contact.contact_residuals(&mut bound_it.contact_residuals);

        let contact_vars_start = contact.contact_jacobi_step(
            &bound_it.contact_variables,
            &bound_it.contact_residuals,
            self.boundary_friction_coefficient,
            self.relaxation_factor,
        );

        let grad_norm_sq_pressure = bound_it.block_pressure.start(
            &mut bound_it.contact_variables.pressure,
            &contact_vars_start.pressure,
        );
        let grad_norm_sq_friction = bound_it.block_friction.start(
            &mut bound_it.contact_variables.friction,
            &contact_vars_start.friction,
        );
        self.joint
            .start([grad_norm_sq_pressure, grad_norm_sq_friction]);

        contact.reset_extra_forces();
        contact.add_contact_forces(&bound_it.contact_variables);
        contact.calculate_pred_velocities(time_increment);
        contact.contact_residuals(&mut bound_it.contact_residuals);

        // ── LcpSolver loop ──
        let contact_volume_scale = 1.0 / rest_density_grid_spacing.powi(3);
        let mut solver_iteration = 0;
        contact.contact_merit(
            &bound_it.contact_variables,
            &bound_it.contact_residuals,
            &mut bound_it.contact_merits,
            self.boundary_friction_coefficient,
        );
        let mut contact_pressure_converged = converged(
            bound_it.contact_merits.pressure * contact_volume_scale, // convert volume error from units of volume to units of params.rest_density_grid_spacing^3
            &termination_condition_contact_pressure,
            solver_iteration,
        );
        while !(contact_pressure_converged
            && converged(
                bound_it.contact_merits.friction,
                &termination_condition_contact_friction,
                solver_iteration,
            ))
        {
            let contact_vars_jacobi = contact.contact_jacobi_step(
                &bound_it.contact_variables,
                &bound_it.contact_residuals,
                self.boundary_friction_coefficient,
                self.relaxation_factor,
            );

            let (grad_pressure, norm_sq_pressure) = NncgBlock::gradient(
                &bound_it.contact_variables.pressure,
                &contact_vars_jacobi.pressure,
            );
            let (grad_friction, norm_sq_friction) = NncgBlock::gradient(
                &bound_it.contact_variables.friction,
                &contact_vars_jacobi.friction,
            );

            let pressure_frozen =
                contact_pressure_converged && Self::FREEZE_PRESSURE_WHEN_CONVERGED;
            let beta = self.joint.advance([
                if pressure_frozen {
                    0.
                } else {
                    norm_sq_pressure
                },
                norm_sq_friction,
            ]);

            // friction first: its cone uses the old p
            if !Self::USE_UPDATED_PRESSURE_FOR_FRICTION_CONE {
                let p_old = &bound_it.contact_variables.pressure;
                bound_it.block_friction.step(
                    &mut bound_it.contact_variables.friction,
                    &contact_vars_jacobi.friction,
                    &grad_friction,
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
            bound_it.block_pressure.step(
                &mut bound_it.contact_variables.pressure,
                &contact_vars_jacobi.pressure,
                &grad_pressure,
                beta,
                pressure_frozen,
                |_, candidate| accept_contact_pressure(candidate),
            );
            // friction last: its cone uses the new p
            if Self::USE_UPDATED_PRESSURE_FOR_FRICTION_CONE {
                let p_old = &bound_it.contact_variables.pressure;
                bound_it.block_friction.step(
                    &mut bound_it.contact_variables.friction,
                    &contact_vars_jacobi.friction,
                    &grad_friction,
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

            contact.reset_extra_forces();
            contact.add_contact_forces(&bound_it.contact_variables);
            contact.calculate_pred_velocities(time_increment);
            contact.contact_residuals(&mut bound_it.contact_residuals);

            contact.contact_merit(
                &bound_it.contact_variables,
                &bound_it.contact_residuals,
                &mut bound_it.contact_merits,
                self.boundary_friction_coefficient,
            );

            contact_pressure_converged = converged(
                bound_it.contact_merits.pressure * contact_volume_scale, // convert volume error from units of volume to units of params.rest_density_grid_spacing^3
                &termination_condition_contact_pressure,
                solver_iteration,
            );

            solver_iteration += 1;
        }

        self.last_solver_iterations = solver_iteration;
        // `contact_merits` always holds the merits of the final iterate —
        // they are evaluated before the loop for the convergence check and
        // re-evaluated at the end of every loop body. The volume merit is
        // scaled from absolute volume to a fraction of a fluid sample's rest
        // volume (`rest_density_grid_spacing^3`), matching the scale of the
        // stored `target_contact_volume_error`.
        self.last_contact_volume_error = bound_it.contact_merits.pressure * contact_volume_scale;
        self.last_contact_friction_error = bound_it.contact_merits.friction;

        // #[cfg(feature = "logging")]
        // for (i, b) in boundary.iter().enumerate() {
        //     if let Some(m) = b.motion() {
        //         let f = m.extra_force();
        //         let t = m.extra_torque();
        //         let mut f_p = Vector3::zeros();
        //         for (c, p) in problem.cells.iter().zip(&iterate.p) {
        //             if c.body_a == i {
        //                 f_p += *p * c.f_a;
        //             }
        //             if c.body_b == i {
        //                 f_p += *p * c.f_b;
        //             }
        //         }
        //         let n_cells = problem
        //             .cells
        //             .iter()
        //             .filter(|c| c.body_a == i || c.body_b == i)
        //             .count();
        //         let p_max = self
        //             .contact_variables
        //             .pressure
        //             .iter()
        //             .cloned()
        //             .fold(0.0, f64::max);
        //         tracing::debug!(
        //             body = i,
        //             f = ?f.as_slice(),
        //             torque = ?t.as_slice(),
        //             f_pressure = ?f_p.as_slice(),
        //             weight = m.mass() * 9.81, // adapt to your gravity
        //             n_cells,
        //             p_max,
        //             iterations = solver_iteration,
        //             "CONTACT-WRENCH"
        //         );
        //     }
        // }
        // tracing::info!("final solver_iteration: {}", solver_iteration);
        contact.commit_extra_force_and_torque_and_reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sph::boundary_handling::StaticSampleBoundary;

    fn make_params() -> Parameters {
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

    /// The stage must skip itself cleanly when the handling has no
    /// rigid-contact capability — the configuration setup allows
    /// exactly on scenes that cannot produce contact pairs.
    /// `StaticSampleBoundary` is motion-capable but contactless: no
    /// stand-in, no panic, and no solver state sized for a fabricated
    /// contact problem.
    #[test]
    fn solve_skips_the_stage_without_the_rigid_contact_capability() {
        let mut solver = BoundaryContactLcpSolver::new(&make_params());
        let mut boundary = StaticSampleBoundary::new();

        solver.solve(
            &mut boundary,
            0.001,
            0.5,
            TerminationCondition::WithFBTolerance(1e-3),
            TerminationCondition::WithFBTolerance(1e-3),
        );

        // The stage exited before touching any solver state: the
        // iterate was never sized for a contact problem.
        assert!(
            solver
                .boundary_contact_iterate
                .contact_variables
                .pressure
                .is_empty()
        );

        // A skipped stage reports an empty contact solve: all-zero
        // diagnostics, never stale values from an earlier step.
        let info = solver.measurement_info();
        assert_eq!(info.rigid_body_contact_solver_iterations, 0);
        assert_eq!(info.contact_volume_error, 0.0);
        assert_eq!(info.contact_friction_error, 0.0);
    }

    /// A contact-capable handling without contact cells (an empty
    /// `VolumeMapBoundary`, zero bodies added) exits through the `n == 0`
    /// check — and, like the capability skip above, must leave the
    /// diagnostics at zero.
    #[test]
    fn solve_reports_zeros_for_a_contact_capable_boundary_without_cells() {
        use crate::collision_detection::BvhBroadPhase;
        use crate::sph::boundary_handling::VolumeMapBoundary;

        let mut solver = BoundaryContactLcpSolver::new(&make_params());
        let mut boundary = VolumeMapBoundary::<BvhBroadPhase>::new();

        solver.solve(
            &mut boundary,
            0.001,
            0.5,
            TerminationCondition::WithFBTolerance(1e-3),
            TerminationCondition::WithFBTolerance(1e-3),
        );

        let info = solver.measurement_info();
        assert_eq!(info.rigid_body_contact_solver_iterations, 0);
        assert_eq!(info.contact_volume_error, 0.0);
        assert_eq!(info.contact_friction_error, 0.0);
    }
}
