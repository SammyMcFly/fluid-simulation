//! Linear complementarity problem SPH (LCPSPH) solver
mod fluid_pressure;

use crate::iteration::FeatureIterMut;
use crate::lcp_solver::{LcpSolver, LcpSolverVariant};
use crate::sph::CurrentSystemProperties;
use crate::sph::SystemParameters;
use crate::sph::acceleration::helpers::gravity::add_gravity_acceleration;
use crate::sph::acceleration::helpers::reset_acceleration;
use crate::sph::acceleration::helpers::viscosity_acceleration::add_viscosity_acceleration;
use crate::sph::acceleration::{AccelerationScheme, SolverMeasurementInfo};
use crate::sph::boundary_handling::BoundaryHandling;
use crate::sph::fluid::{Fluid, Len};
use crate::sph::kernel::KernelFn;
use crate::sph::setup::input::Parameters;

use fluid_pressure::{FluidIterate, FluidProblem};
use nalgebra::Vector3;
#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};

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

    pub last_solver_iterations: u32,
    /// Predicted density error as fraction of the rest density, not percent.
    pub predicted_density_error: f64,
}

impl AccelerationScheme for LCPSPH {
    const VELOCITY_SLOTS: usize = 1; // live: written by `set_pred_vel_by_applying_acc`, read by `set_source_term_vp`/`set_diagonal_element`
    const ACCELERATION_SLOTS: usize = 1;

    fn new(params: &Parameters) -> Self {
        Self {
            target_density_error: params.target_density_error / 100.,
            relaxation_factor: params.relaxation_factor,
            min_diagonal_element: params.min_diagonal_element,
            problem: FluidProblem::default(),
            iterate: FluidIterate::with_solver(LcpSolverVariant::NncgReset),
            last_solver_iterations: u32::default(),
            predicted_density_error: f64::default(),
        }
    }

    fn set_lcp_solver(&mut self, variant: LcpSolverVariant) {
        self.iterate.set_solver(variant);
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
        self.resolve_pressure_globally::<K>(
            fluid,
            boundary,
            params,
            // TerminationCondition::AfterIteration(params.solver_iterations),
            TerminationCondition::TargetDensityError(self.target_density_error),
        );
        fluid
            .acceleration
            .feature_iter_mut()
            .zip(fluid.solver_acceleration_slots[0].feature_iter_mut())
            .for_each(|(id_acc, id_extra_acc)| {
                *id_acc += *id_extra_acc;
                *id_extra_acc = Vector3::zeros();
            });
        boundary.commit_extra_force_and_torque();
        boundary.solve_contact_lcp(params.time_increment);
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
        it.reset(n);
        fluid.solver_acceleration_slots[0].clear();
        fluid.solver_acceleration_slots[0].resize(n, Vector3::zeros());

        // ── Start solver ──
        fluid.pressure.feature_iter_mut().for_each(|id_pressure| {
            *id_pressure = 0.;
        });

        it.init_residuals::<K>(problem, fluid, boundary, params);
        assert!(it.v_err.iter().all(|v| v.is_finite()), "NaN/Inf in v_err");

        let p1 = problem.jacobi_step(&fluid.pressure, it);
        it.solver.start(&mut fluid.pressure, p1);

        it.update_residuals::<K>(problem, fluid, boundary, params);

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

            it.update_residuals::<K>(problem, fluid, boundary, params);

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
