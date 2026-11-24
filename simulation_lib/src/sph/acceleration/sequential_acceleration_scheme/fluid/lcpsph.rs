//! Linear complementarity problem SPH (LCPSPH) solver
#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};

use crate::iteration::FeatureIterMut;
use crate::lcp_solver::{BetaJoinRule, JointNncg, LcpSolver, LcpSolverVariant, NncgBlock};
use crate::sph::CurrentSystemProperties;
use crate::sph::SystemParameters;
use crate::sph::acceleration::SolverMeasurementInfo;
use crate::sph::acceleration::helpers::fluid_lcp::{FluidIterate, FluidProblem};
use crate::sph::acceleration::helpers::gravity::add_gravity_acceleration;
use crate::sph::acceleration::helpers::reset_acceleration;
use crate::sph::acceleration::helpers::sph_viscosity_acceleration::add_viscosity_acceleration;
use crate::sph::acceleration::sequential_acceleration_scheme::fluid::FluidSolver;
use crate::sph::boundary_handling::BoundaryHandling;
use crate::sph::fluid::{Fluid, Len};
use crate::sph::kernel::KernelFn;
use crate::sph::setup::input::Parameters;

#[allow(dead_code)]
pub enum TerminationCondition {
    AfterIteration(u32),
    TargetDensityError(f64),
}

#[derive(Clone)]
pub struct LCPSPH {
    joint: JointNncg<1>,

    /// Target density error as fraction of the rest density, not percent.
    pub target_density_error: f64,
    pub relaxation_factor: f64,
    pub min_diagonal_element: f64,

    fluid_lcp: FluidProblem,
    fluid_iterate: FluidIterate,

    pub last_solver_iterations: u32,
    /// Predicted density error as fraction of the rest density, not percent.
    pub predicted_density_error: f64,
}

impl LCPSPH {
    const VELOCITY_SLOTS: usize = 1; // live: written by `set_pred_vel_by_applying_acc`, read by `set_source_term_vp`/`set_diagonal_element`
    const ACCELERATION_SLOTS: usize = 1;
}

impl FluidSolver for LCPSPH {
    fn new(params: &Parameters) -> Self {
        Self {
            joint: JointNncg::default(),
            target_density_error: params.target_volume_error / 100.,
            relaxation_factor: params.relaxation_factor,
            min_diagonal_element: params.min_diagonal_element,
            fluid_lcp: FluidProblem::default(),
            fluid_iterate: FluidIterate::default(),
            last_solver_iterations: u32::default(),
            predicted_density_error: f64::default(),
        }
    }

    fn velocity_slots() -> usize {
        Self::VELOCITY_SLOTS
    }

    fn acceleration_slots() -> usize {
        Self::ACCELERATION_SLOTS
    }

    fn set_lcp_solver(&mut self, variant: LcpSolverVariant) {
        self.fluid_iterate.set_lcp_solver(variant);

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
            // TerminationCondition::AfterIteration(params.solver_iterations),
            TerminationCondition::TargetDensityError(self.target_density_error),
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
            target_density_error: self.target_density_error * 100.,
            solver_iterations: self.last_solver_iterations,
            relaxation_factor: self.relaxation_factor,
            predicted_density_error: self.predicted_density_error * 100.,
            ..Default::default()
        }
    }
}

impl LCPSPH {
    fn converged(
        convergence_measurement: f64,
        termination_condition: &TerminationCondition,
        solver_iteration: u32,
    ) -> bool {
        // println!(
        //     "convergence_measurement: {}, tolerance: {}, solver_iteration: {}",
        //     convergence_measurement, tolerance, solver_iteration
        // );
        match termination_condition {
            TerminationCondition::AfterIteration(number) => solver_iteration > *number,
            TerminationCondition::TargetDensityError(tde) => {
                let min_solver_iterations = 2;
                let max_solver_iteration = 5000;
                (solver_iteration > min_solver_iterations && convergence_measurement < *tde)
                    || solver_iteration >= max_solver_iteration
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn solve_lcp<K: KernelFn>(
        &mut self,
        fluid: &mut Fluid,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
        termination_condition: TerminationCondition,
    ) {
        let n = fluid.len();
        if n == 0 {
            return;
        }
        self.fluid_lcp
            .prepare::<K>(fluid, boundary, params, self.min_diagonal_element);

        let fluid_pr = &self.fluid_lcp;
        let fluid_it = &mut self.fluid_iterate;

        fluid_it.reset(n);

        // ── Start solver ──
        fluid.pressure.feature_iter_mut().for_each(|id_pressure| {
            *id_pressure = 0.;
        });
        boundary.reset_extra_forces();
        fluid_it.reset_force::<K>(fluid);
        fluid_it.init_velocity::<K>(fluid, params);
        boundary.feature_iter_mut().for_each(|id_b| {
            id_b.calculate_predicted_velocities(params.time_increment);
        });
        fluid_it.init_residual::<K>(fluid, boundary, params);

        assert!(
            fluid_it.volume_error.iter().all(|v| v.is_finite()),
            "NaN/Inf in v_err"
        );

        let p1 = fluid_pr.jacobi_step(&fluid.pressure, fluid_it, self.relaxation_factor);
        let grad_norm_sq = fluid_it.block_pressure.start(&mut fluid.pressure, &p1);
        self.joint.start([grad_norm_sq]);

        boundary.reset_extra_forces();
        fluid_it.update_extra_force_and_pred_velocity::<K>(fluid, boundary, params);
        boundary.calculate_pred_velocities();
        fluid_it.update_volume_error::<K>(fluid, boundary, params);

        // ── LcpSolver loop ──
        let mut solver_iteration = 0;
        while !Self::converged(
            fluid_it.fb_pressure(fluid_pr, &fluid.pressure),
            &termination_condition,
            solver_iteration,
        ) {
            // let merit: f64 = self
            //     .v_err
            //     .iter()
            //     .map(|v| v.min(0.0).powi(2))
            //     .sum::<f64>()
            //     .sqrt();
            // tracing::info!(solver_iteration, merit, "merit");
            let p_jacobi = fluid_pr.jacobi_step(&fluid.pressure, fluid_it, self.relaxation_factor);

            let (grad_p, norm_sq_p) = NncgBlock::gradient(&fluid.pressure, &p_jacobi);

            let beta = self.joint.advance([norm_sq_p]);

            fluid_it.block_pressure.step(
                &mut fluid.pressure,
                &p_jacobi,
                &grad_p,
                beta,
                false,
                |_, candidate| (candidate >= 0.0).then_some(candidate),
            );

            boundary.reset_extra_forces();
            fluid_it.update_extra_force_and_pred_velocity::<K>(fluid, boundary, params);
            boundary.calculate_pred_velocities();
            fluid_it.update_volume_error::<K>(fluid, boundary, params);

            // #[cfg(feature = "logging")]
            // if solver_iteration < 5 || solver_iteration % 100 == 0 {
            //     let mut vmax = 0.0_f64;
            //     let mut imax = usize::MAX;
            //     for id in 0..n {
            //         let err = it.v_err[id]; // Konvention: err = 1 - V/V0
            //         let compression = (-err).max(0.0); // nur V < V0 ist ein Fehler
            //         if compression > vmax {
            //             vmax = compression;
            //             imax = id;
            //         }
            //     }
            //     if imax != usize::MAX {
            //         let nb: usize = boundary
            //             .iter()
            //             .map(|b| b.get_neighbors(imax, RequestMode::Normal).len())
            //             .sum();
            //         tracing::info!(
            //             solver_iteration,
            //             imax,
            //             vmax,
            //             p = fluid.pressure[imax],
            //             a_ff = problem.diagonal[imax],
            //             nb = nb,
            //             "WORST"
            //         );
            //     }
            // }

            solver_iteration += 1;
        }
        #[cfg(feature = "logging")]
        tracing::info!("final solver_iteration: {}", solver_iteration);

        self.last_solver_iterations = solver_iteration;
        self.predicted_density_error = fluid_it.fb_pressure(fluid_pr, &fluid.pressure);
    }
}
