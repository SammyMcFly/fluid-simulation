//! Linear complementarity problem SPH (LCPSPH) solver
mod fluid_pressure;

use fluid_pressure::{FluidIterate, FluidProblem, FluidScratch};

use crate::iteration::zip_enumerate_mut;
use crate::lcp_solver::{LcpSolver, LcpSolverVariant};
use crate::sph::CurrentSystemProperties;
use crate::sph::SystemParameters;
use crate::sph::boundary_handling::BoundaryHandling;
use crate::sph::fluid::{Fluid, Len};
use crate::sph::kernel::KernelFn;
use crate::sph::pressure_solver::add_pressure_acceleration2;
use crate::sph::pressure_solver::{PressureSolver, SolverMeasurementInfo};
use crate::sph::setup::input::Parameters;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[allow(dead_code)]
pub enum TerminationCondition {
    AfterIteration(u32),
    TargetDensityError(f64),
}

#[derive(Clone)]
pub struct LCPSPH {
    /// Target density error as fraction of the rest density, not percent.
    pub target_density_error: f64,
    pub relaxation_factor: f64,
    pub min_diagonal_element: f64,

    problem: FluidProblem,
    iterate: FluidIterate,
    scratch: FluidScratch,

    pub last_solver_iterations: u32,
    /// Predicted density error as fraction of the rest density, not percent.
    pub predicted_density_error: f64,
}

impl PressureSolver for LCPSPH {
    const POSITION_SLOTS: usize = 1; // kept alive only for the currently-dead `with_pred_positions=true` path
    const VELOCITY_SLOTS: usize = 1; // live: written by `set_pred_vel_by_applying_acc`, read by `set_source_term_vp`/`set_diagonal_element`

    const SUPPORTS_DYNAMIC_BOUNDARIES: bool = false;

    fn new(params: &Parameters) -> Self {
        Self {
            target_density_error: params.target_density_error / 100.,
            relaxation_factor: params.relaxation_factor,
            min_diagonal_element: params.min_diagonal_element,
            problem: FluidProblem::default(),
            iterate: FluidIterate::with_solver(LcpSolverVariant::NncgReset),
            scratch: FluidScratch::default(),
            last_solver_iterations: u32::default(),
            predicted_density_error: f64::default(),
        }
    }

    fn set_lcp_solver(&mut self, variant: LcpSolverVariant) {
        self.iterate.set_solver(variant);
    }

    fn solve_and_add_acceleration<K: KernelFn>(
        &mut self,
        fluid: &mut Fluid,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
        _properties: &mut CurrentSystemProperties,
    ) {
        // solve pressure equation system
        {
            // solve pressure equation system
            self.resolve_pressure_globally::<K>(
                fluid,
                boundary,
                params,
                // TerminationCondition::AfterIteration(params.solver_iterations),
                TerminationCondition::TargetDensityError(self.target_density_error),
            );
        }
        // add pressure acceleration (compute from pressure)
        // Commit: fold the converged contact pressure into each body's
        // force/torque accumulator. The subsequent `step_forward_in_time`
        // call (in the caller) integrates this together with whatever
        // explicit forces were already accumulated this step.
        add_pressure_acceleration2::<K>(None, fluid, boundary, params, false, false, true);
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
        termination_condition: &TerminationCondition,
        solver_iteration: u32,
        convergence_measurement: f64,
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

    /// Globally calculate pressure by solving a linear equation system at current time
    /// and update respective particles' fields
    ///
    /// For the implementation the following document was closedly followed:
    /// Notes on  Ihmsen et al. ”Implicit Incompressible SPH” by  Matthias Teschner, University of Freiburg
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_pressure_globally<K: KernelFn>(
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

        self.problem.prepare::<K>(
            fluid,
            boundary,
            params,
            self.min_diagonal_element,
            self.relaxation_factor,
        );
        let problem = &self.problem;
        let it = &mut self.iterate;
        let scratch = &mut self.scratch;
        it.reset(n);
        scratch.reset(n);

        // ── Start solver ──
        it.update_residuals::<K>(problem, fluid, boundary, params, scratch);
        assert!(it.v_err.iter().all(|v| v.is_finite()), "NaN/Inf in v_err");

        zip_enumerate_mut!(
            mut [fluid.pressure],
            ref [],
            |_id, id_pressure| {
                *id_pressure = 0.;
            }
        );
        let p1 = problem.jacobi_step(&fluid.pressure, it);
        it.solver.start(&mut fluid.pressure, p1);

        it.update_residuals::<K>(problem, fluid, boundary, params, scratch);

        // ── LcpSolver loop ──
        let mut solver_iteration = 0;
        while !Self::converged(
            &termination_condition,
            solver_iteration,
            it.fb_pressure(problem, &fluid.pressure),
        ) {
            // let merit: f64 = self
            //     .v_err
            //     .iter()
            //     .map(|v| v.min(0.0).powi(2))
            //     .sum::<f64>()
            //     .sqrt();
            // tracing::info!(solver_iteration, merit, "merit");
            let p_jacobi = problem.jacobi_step(&fluid.pressure, it);
            it.solver
                .step(&mut fluid.pressure, p_jacobi, false, |_, candidate| {
                    (candidate >= 0.0).then_some(candidate)
                });

            it.update_residuals::<K>(problem, fluid, boundary, params, scratch);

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
        self.predicted_density_error = it.fb_pressure(problem, &fluid.pressure);
    }
}
