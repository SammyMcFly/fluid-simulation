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
}

impl BoundaryContactSolver for BoundaryContactLcpSolver {
    fn new(params: &Parameters) -> Self {
        Self {
            target_contact_volume_error: params.target_contact_volume_error / 100.,
            target_contact_friction_error: params.target_contact_friction_error,
            boundary_friction_coefficient: params.boundary_friction_coefficient,
            relaxation_factor: params.relaxation_factor,
            ..Default::default()
        }
    }

    // Selects the LCP solver variant. Solvers without an LCP solve ignore it.
    fn set_lcp_solver(&mut self, variant: LcpSolverVariant) {
        self.boundary_contact_iterate.set_lcp_solver(variant);

        let rule = BetaJoinRule::Sum;
        self.joint.rule = rule;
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
            TerminationCondition::WithFBTolerance(self.target_contact_volume_error),
            TerminationCondition::WithFBTolerance(self.target_contact_friction_error),
        );
    }

    /// Return solver-specific measurement data
    fn measurement_info(&self) -> SolverMeasurementInfo {
        unimplemented!()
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
        termination_condition_contact_pressure: TerminationCondition,
        termination_condition_contact_friction: TerminationCondition,
    ) {
        boundary.prepare_contact_lcp(time_increment);
        let n = boundary.contact_count();
        if n == 0 {
            return;
        }

        let bound_it = &mut self.boundary_contact_iterate;

        bound_it.reset(n);

        // ── Start: erster Jacobi-Schritt mit p = 0 ──
        boundary.reset_extra_forces();
        boundary.add_contact_forces(&bound_it.contact_variables);
        boundary.calculate_pred_velocities(time_increment);
        boundary.contact_residuals(&mut bound_it.contact_residuals);

        let contact_vars_start = boundary.contact_jacobi_step(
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

        boundary.reset_extra_forces();
        boundary.add_contact_forces(&bound_it.contact_variables);
        boundary.calculate_pred_velocities(time_increment);
        boundary.contact_residuals(&mut bound_it.contact_residuals);

        // ── LcpSolver loop ──
        let mut solver_iteration = 0;
        boundary.contact_merit(
            &bound_it.contact_variables,
            &bound_it.contact_residuals,
            &mut bound_it.contact_merits,
            self.boundary_friction_coefficient,
        );
        while !(converged(
            bound_it.contact_merits.pressure,
            &termination_condition_contact_pressure,
            solver_iteration,
        ) && converged(
            bound_it.contact_merits.friction,
            &termination_condition_contact_friction,
            solver_iteration,
        )) {
            let pressure_ok = converged(
                bound_it.contact_merits.pressure,
                &termination_condition_contact_pressure,
                solver_iteration,
            );
            let contact_vars_jacobi = boundary.contact_jacobi_step(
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

            let beta = self.joint.advance([norm_sq_pressure, norm_sq_friction]);

            // friction first: its cone uses the old p
            {
                let p_old = &bound_it.contact_variables.pressure;
                bound_it.block_friction.step(
                    &mut bound_it.contact_variables.friction,
                    &contact_vars_jacobi.friction,
                    &grad_friction,
                    beta,
                    false,
                    |i, candidate| {
                        boundary.accept_contact_friction(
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
                pressure_ok,
                |_, candidate| accept_contact_pressure(candidate),
            );

            // match (self.solver, step) {
            //     (LcpSolverVariant::ProjectedJacobi, ..) | (.., JointStep::Reset) => {
            //         bound_it.block_friction.fall_back(
            //             &mut bound_it.contact_variables.friction,
            //             &contact_vars_jacobi.friction,
            //         );
            //         if pressure_ok {
            //             bound_it.block_pressure.freeze()
            //         } else {
            //             bound_it.block_pressure.fall_back(
            //                 &mut bound_it.contact_variables.pressure,
            //                 &contact_vars_jacobi.pressure,
            //             );
            //         }
            //     }
            //     (
            //         LcpSolverVariant::NncgClamp | LcpSolverVariant::NncgReset,
            //         JointStep::Extrapolate(beta),
            //     ) => {
            //         {
            //             let p_old = &bound_it.contact_variables.pressure;
            //             bound_it.block_friction.extrapolate(
            //                 &mut bound_it.contact_variables.friction,
            //                 &contact_vars_jacobi.friction,
            //                 &grad_friction,
            //                 beta,
            //                 |i, candidate| {
            //                     boundary.accept_contact_friction(
            //                         i,
            //                         p_old[i],
            //                         candidate,
            //                         friction_coefficient,
            //                     )
            //                 },
            //             );
            //         }
            //         if pressure_ok {
            //             bound_it.block_pressure.freeze()
            //         } else {
            //             bound_it.block_pressure.extrapolate(
            //                 &mut bound_it.contact_variables.pressure,
            //                 &contact_vars_jacobi.pressure,
            //                 &grad_pressure,
            //                 beta,
            //                 |_, candidate| (candidate >= 0.0).then_some(candidate),
            //             );
            //         }
            //     }
            // }

            boundary.reset_extra_forces();
            boundary.add_contact_forces(&bound_it.contact_variables);
            boundary.calculate_pred_velocities(time_increment);
            boundary.contact_residuals(&mut bound_it.contact_residuals);

            boundary.contact_merit(
                &bound_it.contact_variables,
                &bound_it.contact_residuals,
                &mut bound_it.contact_merits,
                self.boundary_friction_coefficient,
            );

            solver_iteration += 1;
        }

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
        boundary.commit_extra_force_and_torque_and_reset();
    }
}
