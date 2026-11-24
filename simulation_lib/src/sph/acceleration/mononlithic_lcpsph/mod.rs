//! Linear complementarity problem SPH (LCPSPH) solver

#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};

use crate::iteration::FeatureIterMut;
use crate::lcp_solver::{BetaJoinRule, JointNncg, LcpSolver, LcpSolverVariant, NncgBlock};
use crate::sph::CurrentSystemProperties;
use crate::sph::SystemParameters;
use crate::sph::acceleration::helpers::contact_lcp::ContactIterate;
use crate::sph::acceleration::helpers::fluid_lcp::{FluidIterate, FluidProblem};
use crate::sph::acceleration::helpers::gravity::add_gravity_acceleration;
use crate::sph::acceleration::helpers::reset_acceleration;
use crate::sph::acceleration::helpers::sph_viscosity_acceleration::add_viscosity_acceleration;
use crate::sph::acceleration::{AccelerationScheme, SolverMeasurementInfo};
use crate::sph::boundary_handling::BoundaryHandling;
use crate::sph::fluid::{Fluid, Len};
use crate::sph::kernel::KernelFn;
use crate::sph::setup::input::Parameters;

#[allow(dead_code)]
pub enum TerminationCondition {
    AfterIteration(u32),
    WithFBTolerance(f64),
}

#[derive(Debug, Default, Clone)]
pub struct MonolithicLCPSPH {
    joint: JointNncg<3>,

    /// Target volume/density error as fraction of the rest density, not percent.
    target_volume_error: f64,
    /// Target friction error.
    target_friction_error: f64,
    boundary_friction_coefficient: f64,
    relaxation_factor: f64,
    min_diagonal_element: f64,

    fluid_lcp: FluidProblem,
    fluid_iterate: FluidIterate,

    boundary_contact_iterate: ContactIterate,

    pub last_solver_iterations: u32,
    /// Predicted density error as fraction of the rest density, not percent.
    pub predicted_density_error: f64,
}

impl MonolithicLCPSPH {
    const VELOCITY_SLOTS: usize = 1; // live: written by `set_pred_vel_by_applying_acc`, read by `set_source_term_vp`/`set_diagonal_element`
    const ACCELERATION_SLOTS: usize = 1;
}

impl AccelerationScheme for MonolithicLCPSPH {
    fn new(params: &Parameters) -> Self {
        let mut solver = Self {
            target_volume_error: params.target_volume_error / 100.,
            target_friction_error: params.target_friction_error,
            boundary_friction_coefficient: params.boundary_friction_coefficient,
            relaxation_factor: params.relaxation_factor,
            min_diagonal_element: params.min_diagonal_element,
            ..Default::default()
        };
        solver.set_lcp_solver(LcpSolverVariant::default());
        solver
    }

    fn velocity_slots() -> usize {
        Self::VELOCITY_SLOTS
    }

    fn acceleration_slots() -> usize {
        Self::ACCELERATION_SLOTS
    }

    fn set_lcp_solver(&mut self, variant: LcpSolverVariant) {
        self.fluid_iterate.set_lcp_solver(variant);
        self.boundary_contact_iterate.set_lcp_solver(variant);

        let rule = BetaJoinRule::Sum;
        self.joint.rule = rule;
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
        for force in forces_onto_boundary {
            boundary.add_force(&force);
        }
        // solve pressure equation system
        self.solve_lcp::<K>(
            fluid,
            boundary,
            params,
            TerminationCondition::WithFBTolerance(self.target_volume_error),
            TerminationCondition::WithFBTolerance(self.target_friction_error),
        );
        // commit extra force
        fluid
            .acceleration
            .feature_iter_mut()
            .zip(fluid.solver_acceleration_slots[0].feature_iter_mut())
            .for_each(|(id_acc, id_extra_acc)| {
                *id_acc += *id_extra_acc;
            });
        boundary.commit_extra_force_and_torque_and_reset();
    }

    fn measurement_info(&self) -> SolverMeasurementInfo {
        SolverMeasurementInfo {
            target_density_error: self.target_volume_error * 100.,
            solver_iterations: self.last_solver_iterations,
            relaxation_factor: self.relaxation_factor,
            predicted_density_error: self.predicted_density_error * 100.,
            ..Default::default()
        }
    }
}

impl MonolithicLCPSPH {
    const ITERATION_WARN_LIMIT: u32 = 100;

    fn converged(
        convergence_measurement: f64,
        termination_condition: &TerminationCondition,
        solver_iteration: u32,
    ) -> bool {
        match termination_condition {
            TerminationCondition::AfterIteration(number) => solver_iteration > *number,
            TerminationCondition::WithFBTolerance(fb_tolerance) => {
                let min_solver_iterations = 2;
                let max_solver_iteration = 5000;
                (solver_iteration > min_solver_iterations
                    && convergence_measurement < *fb_tolerance)
                    || solver_iteration >= max_solver_iteration
            }
        }
    }

    pub fn solve_lcp<K: KernelFn>(
        &mut self,
        fluid: &mut Fluid,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
        termination_condition_pressure: TerminationCondition,
        termination_condition_friction: TerminationCondition,
    ) {
        boundary.prepare_contact_lcp(params.time_increment);
        let n_b = boundary.contact_count();
        let n_f = fluid.len();
        if n_f == 0 && n_b == 0 {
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

        boundary.reset_extra_forces();
        // boundary.add_contact_forces(&bound_it.contact_variables); // noop
        boundary.calculate_pred_velocities();
        fluid_it.init_residual::<K>(fluid, boundary, params);
        boundary.contact_residuals(&mut bound_it.contact_residuals);

        let p1 = fluid_pr.jacobi_step(&fluid.pressure, fluid_it, self.relaxation_factor);
        let contact_vars_start = boundary.contact_jacobi_step(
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

        boundary.reset_extra_forces();
        fluid_it.update_extra_force_and_pred_velocity::<K>(fluid, boundary, params);
        boundary.add_contact_forces(&bound_it.contact_variables);
        boundary.calculate_pred_velocities();
        fluid_it.update_volume_error::<K>(fluid, boundary, params);
        boundary.contact_residuals(&mut bound_it.contact_residuals);

        // ── LcpSolver loop ──
        let mut solver_iteration = 0;
        boundary.contact_merit(
            &bound_it.contact_variables,
            &bound_it.contact_residuals,
            &mut bound_it.contact_merits,
            self.boundary_friction_coefficient,
        );
        while !(Self::converged(
            fluid_it.fb_pressure(fluid_pr, &fluid.pressure),
            &termination_condition_pressure,
            solver_iteration,
        ) && Self::converged(
            bound_it.contact_merits.pressure,
            &termination_condition_pressure,
            solver_iteration,
        ) && Self::converged(
            bound_it.contact_merits.friction,
            &termination_condition_friction,
            solver_iteration,
        )) {
            let fluid_pressure_ok = Self::converged(
                fluid_it.fb_pressure(fluid_pr, &fluid.pressure),
                &termination_condition_pressure,
                solver_iteration,
            );
            let boundary_pressure_ok = Self::converged(
                bound_it.contact_merits.pressure,
                &termination_condition_pressure,
                solver_iteration,
            );
            let fluid_pressure_jacobi =
                fluid_pr.jacobi_step(&fluid.pressure, fluid_it, self.relaxation_factor);
            let contact_vars_jacobi = boundary.contact_jacobi_step(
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

            let beta = self.joint.advance([
                grad_norm_sq_f_pres,
                grad_norm_sq_b_pres,
                grad_norm_sq_b_fric,
            ]);

            // friction first: its cone uses the old p
            {
                let p_old = &bound_it.contact_variables.pressure;
                bound_it.block_friction.step(
                    &mut bound_it.contact_variables.friction,
                    &contact_vars_jacobi.friction,
                    &grad_b_fric,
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
            fluid_it.block_pressure.step(
                &mut fluid.pressure,
                &fluid_pressure_jacobi,
                &grad_f_pres,
                beta,
                fluid_pressure_ok && boundary_pressure_ok,
                |_, candidate| (candidate >= 0.0).then_some(candidate),
            );
            bound_it.block_pressure.step(
                &mut bound_it.contact_variables.pressure,
                &contact_vars_jacobi.pressure,
                &grad_b_pres,
                beta,
                fluid_pressure_ok && boundary_pressure_ok,
                |_, candidate| (candidate >= 0.0).then_some(candidate),
            );
            // match (self.solver_variant, step) {
            //     (LcpSolverVariant::ProjectedJacobi, ..) | (.., JointStep::Reset) => {
            //         bound_it.block_friction.fall_back(
            //             &mut bound_it.contact_variables.friction,
            //             &contact_vars_jacobi.friction,
            //         );
            //         if fluid_pressure_ok && boundary_pressure_ok {
            //             fluid_it.block_pressure.freeze();
            //             bound_it.block_pressure.freeze();
            //         } else {
            //             fluid_it
            //                 .block_pressure
            //                 .fall_back(&mut fluid.pressure, &fluid_pressure_jacobi);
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
            //                 &grad_b_fric,
            //                 beta,
            //                 |i, candidate| {
            //                     boundary.accept_contact_friction(
            //                         i,
            //                         p_old[i],
            //                         candidate,
            //                         self.boundary_friction_coefficient,
            //                     )
            //                 },
            //             );
            //         }
            //         if fluid_pressure_ok && boundary_pressure_ok {
            //             fluid_it.block_pressure.freeze();
            //             bound_it.block_pressure.freeze();
            //         } else {
            //             fluid_it.block_pressure.extrapolate(
            //                 &mut fluid.pressure,
            //                 &fluid_pressure_jacobi,
            //                 &grad_f_pres,
            //                 beta,
            //                 |_, candidate| (candidate >= 0.0).then_some(candidate),
            //             );
            //             bound_it.block_pressure.extrapolate(
            //                 &mut bound_it.contact_variables.pressure,
            //                 &contact_vars_jacobi.pressure,
            //                 &grad_b_pres,
            //                 beta,
            //                 |_, candidate| (candidate >= 0.0).then_some(candidate),
            //             );
            //         }
            //     }
            // }

            boundary.reset_extra_forces();
            fluid_it.update_extra_force_and_pred_velocity::<K>(fluid, boundary, params);
            boundary.add_contact_forces(&bound_it.contact_variables);
            boundary.calculate_pred_velocities();
            fluid_it.update_volume_error::<K>(fluid, boundary, params);
            boundary.contact_residuals(&mut bound_it.contact_residuals);

            boundary.contact_merit(
                &bound_it.contact_variables,
                &bound_it.contact_residuals,
                &mut bound_it.contact_merits,
                self.boundary_friction_coefficient,
            );

            solver_iteration += 1;
            if solver_iteration == Self::ITERATION_WARN_LIMIT {
                tracing::warn!("Solver exceeded {} iterations", Self::ITERATION_WARN_LIMIT);
            }
        }
        #[cfg(feature = "logging")]
        tracing::info!("final solver_iteration: {}", solver_iteration);

        self.last_solver_iterations = solver_iteration;
        self.predicted_density_error = fluid_it.fb_pressure(fluid_pr, &fluid.pressure);
    }
}
