//! Implicit imcompressible SPH (SESPH) pressure self
use crate::iteration::{flat_collect, zip_enumerate_mut};
use crate::sph::CurrentSystemProperties;
use crate::sph::SystemParameters;
use crate::sph::boundary_handling::{BoundaryHandling, RequestMode};
use crate::sph::fluid::{Fluid, Len};
use crate::sph::kernel::KernelFn;
use crate::sph::pressure_solver::add_pressure_acceleration;
use crate::sph::pressure_solver::add_pressure_acceleration2;
use crate::sph::pressure_solver::{PressureSolver, SolverMeasurementInfo};
use crate::sph::setup::input::Parameters;
use crate::utilities::filtered_mean_fischer_burmeister;
use crate::utilities::vector;

use nalgebra::Vector3;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[allow(dead_code)]
pub enum TerminationCondition {
    AfterIteration(u32),
    TargetDensityError(f64),
}

#[derive(Clone)]
pub struct LCPSPH {
    // pub solver_iterations: u32,
    pub target_density_error: f64,
    pub relaxation_factor: f64,
    pub min_diagonal_element: f64,
    // Scratch buffers
    diagonal: Vec<f64>,
    v_err: Vec<f64>,
    s_p: Vec<f64>, // NNCG-search direction
    extra_acceleration: Vec<Vector3<f64>>,

    pub last_solver_iterations: u32,
    pub predicted_density_error: f64,
}

impl PressureSolver for LCPSPH {
    const POSITION_SLOTS: usize = 1; // kept alive only for the currently-dead `with_pred_positions=true` path
    const VELOCITY_SLOTS: usize = 1; // live: written by `set_pred_vel_by_applying_acc`, read by `set_source_term_vp`/`set_diagonal_element`

    fn new(params: &Parameters) -> Self {
        Self {
            target_density_error: params.target_density_error,
            relaxation_factor: params.relaxation_factor,
            min_diagonal_element: params.min_diagonal_element,
            diagonal: Vec::new(),
            v_err: Vec::new(),
            s_p: Vec::new(),
            extra_acceleration: Vec::new(),
            last_solver_iterations: u32::default(),
            predicted_density_error: f64::default(),
        }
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
            // set source term
            // self.set_source_term_vde();
            // println!("s_f: {}", self.particles[200].s_f);
            // solve pressure equation system
            self.resolve_pressure_globally::<K>(
                fluid,
                boundary,
                params,
                false,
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

        for id in 0..fluid.len() {
            let a = fluid.acceleration[id].norm();
            if a > 1.0e3 {
                let nb: usize = boundary
                    .iter()
                    .map(|b| b.get_neighbors(id, RequestMode::Normal).len())
                    .sum();
                tracing::error!(id, acc = a, p = fluid.pressure[id], vol = fluid.volume[id],
                    rest = fluid.rest_volume[id], pos = ?fluid.position[id], nb, "BIG ACCELERATION");
            }
        }
    }

    fn measurement_info(&self) -> SolverMeasurementInfo {
        SolverMeasurementInfo {
            target_density_error: self.target_density_error,
            solver_iterations: self.last_solver_iterations,
            relaxation_factor: self.relaxation_factor,
            predicted_density_error: self.predicted_density_error,
            ..Default::default()
        }
    }
}

impl LCPSPH {
    pub fn clear_scratch(&mut self) {
        self.diagonal.clear();
        self.v_err.clear();
        self.s_p.clear();
        self.extra_acceleration.clear();
    }

    pub fn resize_scratch(&mut self, len: usize) {
        self.diagonal.resize(len, 0.);
        self.v_err.resize(len, 0.);
        self.s_p.resize(len, 0.);
        self.extra_acceleration.resize(len, Vector3::zeros());
    }

    // fn converged(
    //     termination_condition: &TerminationCondition,
    //     solver_iteration: u32,
    //     predicted_density_error: f64,
    // ) -> bool {
    //     match termination_condition {
    //         TerminationCondition::AfterIteration(number) => solver_iteration > *number,
    //         TerminationCondition::TargetDensityError(tde) => {
    //             let min_solver_iterations = 2;
    //             let max_solver_iteration = u32::MAX;
    //             // let max_solver_iteration = 100;
    //             (solver_iteration > min_solver_iterations && predicted_density_error < *tde)
    //                 || solver_iteration > max_solver_iteration
    //         }
    //     }
    // }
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
                let max_solver_iteration = u32::MAX;
                let max_solver_iteration = 2000;
                // let max_solver_iteration = 100;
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
        with_pred_positions: bool,
        termination_condition: TerminationCondition,
    ) {
        let n = fluid.len();
        if n == 0 {
            return;
        }

        self.clear_scratch();
        self.resize_scratch(n);

        compute_diagonal2::<K>(
            fluid,
            boundary,
            params,
            params.time_increment,
            &mut self.diagonal,
        );
        {
            let mut shown = 0;
            for id in 0..n {
                let vb: f64 = boundary
                    .iter()
                    .map(|b| {
                        b.get_neighbors(id, RequestMode::Normal)
                            .iter()
                            .map(|&k| b.volume(k))
                            .sum::<f64>()
                    })
                    .sum();
                if vb > 0.0 && shown < 5 {
                    shown += 1;
                    tracing::info!(
                        id,
                        vb,
                        ratio_vb_v0 = vb / fluid.rest_volume[id],
                        a_ff = self.diagonal[id],
                        p = fluid.pressure[id],
                        "BOUNDARY-DIAG"
                    );
                }
            }
            for id in 0..n {
                let mut sf = Vector3::zeros();
                for &nb in fluid.neighbor_list.get_neighbors(id) {
                    let r = vector(&fluid.position[nb], &fluid.position[id]);
                    sf += fluid.rest_volume[nb]
                        * K::kernel_gradient(&r, params.kernel_support_radius);
                }
                let mut sb = Vector3::zeros();
                for b in boundary.iter() {
                    for &bn in b.get_neighbors(id, RequestMode::Normal) {
                        let r = vector(b.position(bn), &fluid.position[id]);
                        sb += b.volume(bn) * K::kernel_gradient(&r, params.kernel_support_radius);
                    }
                }
                if sb.norm() > 0.0 {
                    tracing::info!(
                        id,
                        ratio = sf.norm() / sb.norm(),
                        "fluid/boundary gradient balance"
                    );
                }
            }
        }

        add_pressure_acceleration2::<K>(
            Some(&mut self.extra_acceleration),
            fluid,
            boundary,
            params,
            with_pred_positions,
            true,
            false,
        );
        compute_trial_velocities(fluid, params.time_increment, &self.extra_acceleration);
        predicted_volume_error::<K>(
            fluid,
            boundary,
            params,
            params.time_increment,
            &mut self.v_err,
        );
        assert!(self.v_err.iter().all(|v| v.is_finite()), "NaN/Inf in v_err");

        let p1 = projected_jacobi(
            fluid,
            &self.diagonal,
            &self.v_err,
            self.min_diagonal_element,
            self.relaxation_factor,
        );
        let mut grad_p: Vec<f64> = p1
            .iter()
            .zip(&fluid.pressure)
            .map(|(n, o)| -(n - o))
            .collect();
        self.s_p = grad_p.iter().map(|g| -g).collect();
        fluid.pressure = p1;
        let mut prev_grad_p_norm_squared: f64 = grad_p.iter().map(|g| g * g).sum();

        add_pressure_acceleration2::<K>(
            Some(&mut self.extra_acceleration),
            fluid,
            boundary,
            params,
            with_pred_positions,
            true,
            false,
        );
        compute_trial_velocities(fluid, params.time_increment, &self.extra_acceleration);
        predicted_volume_error::<K>(
            fluid,
            boundary,
            params,
            params.time_increment,
            &mut self.v_err,
        );

        let mut preconditioned_p = vec![0.0; n];
        preconditioned_p
            .iter_mut()
            .zip(fluid.pressure.iter().zip(self.diagonal.iter()))
            .for_each(|(pp, (p, a_ff_f))| *pp = p * a_ff_f.max(self.min_diagonal_element));

        let mut solver_iteration = 0;
        while !Self::converged(
            &termination_condition,
            solver_iteration,
            filtered_mean_fischer_burmeister(&preconditioned_p, &self.v_err, |pp, ve| {
                pp > 0. || ve < 0.
            }),
        ) {
            // let merit: f64 = self
            //     .v_err
            //     .iter()
            //     .map(|v| v.min(0.0).powi(2))
            //     .sum::<f64>()
            //     .sqrt();
            // tracing::info!(solver_iteration, merit, "merit");
            let p_jacobi = projected_jacobi(
                fluid,
                &self.diagonal,
                &self.v_err,
                self.min_diagonal_element,
                self.relaxation_factor,
            );
            grad_p = p_jacobi
                .iter()
                .zip(&fluid.pressure)
                .map(|(n, o)| -(n - o))
                .collect();
            let grad_p_norm_squared: f64 = grad_p.iter().map(|g| g * g).sum();

            {
                let beta = grad_p_norm_squared / prev_grad_p_norm_squared.max(f64::MIN_POSITIVE);
                // let beta = 1.1;
                // tracing::info!("beta: {}", beta);
                if beta > 1.0 {
                    // tracing::info!("NNCG reset at iteration: {}", solver_iteration);
                    self.s_p = vec![0.0; n];
                    fluid.pressure = p_jacobi;
                } else {
                    // self.p = p_jacobi
                    //     .iter()
                    //     .zip(&self.s)
                    //     .map(|(r, si)| r + beta * si)
                    //     .collect();
                    // self.s = grad
                    //     .iter()
                    //     .zip(&self.s)
                    //     .map(|(g, si)| beta * si - g)
                    //     .collect();
                    let p_nncg: Vec<f64> = p_jacobi
                        .iter()
                        .zip(&self.s_p)
                        .map(|(p_jacobi, search_direction)| p_jacobi + beta * search_direction)
                        .collect();

                    // let mut n_fallback = 0usize;
                    // for p in &p_nncg {
                    //     if *p < 0.0 {
                    //         n_fallback += 1;
                    //         // ... existing fallback logic
                    //     }
                    // }
                    // tracing::info!(solver_iteration, n_fallback, beta, "nncg step");

                    // Pressure
                    //
                    // Apply proximal operator: Clamp to set of allowed pressure (p_c >= 0)

                    // Per-contact feasibility: only the contacts that actually overshoot fall
                    // back to the plain projected-Jacobi value (with their own search direction
                    // zeroed); the rest keep the accelerated step and conjugate direction.
                    let mut p_out = vec![0.0; n];
                    let mut s_p_out = vec![0.0; n];
                    zip_enumerate_mut!(
                        mut [p_out, s_p_out],
                        ref [p_jacobi = p_jacobi, p_nncg = p_nncg, grad = grad_p, s_prev = self.s_p, beta_ref = beta],
                        |i, p_out, s_p_out| {
                            if p_nncg[i] < 0.0 {
                                *p_out = p_jacobi[i];
                                // *p_out = 0.0;
                                *s_p_out = 0.0;
                            } else {
                                *p_out = p_nncg[i];
                                *s_p_out = *beta_ref * s_prev[i] - grad[i];
                            }
                        }
                    );

                    self.s_p = s_p_out;
                    fluid.pressure = p_out;
                }

                //                 let beta = (grad_p_norm_squared / prev_grad_p_norm_squared.max(f64::MIN_POSITIVE))
                //                     .clamp(0.0, 1.0);
                //                 // let beta = 0.;
                //
                //                 let p_nncg: Vec<f64> = p_jacobi
                //                     .iter()
                //                     .zip(&self.s_p)
                //                     .map(|(p_jacobi, search_direction)| p_jacobi + beta * search_direction)
                //                     .collect();
                //
                //                 // let mut n_fallback = 0usize;
                //                 // for p in &p_nncg {
                //                 //     if *p < 0.0 {
                //                 //         n_fallback += 1;
                //                 //         // ... existing fallback logic
                //                 //     }
                //                 // }
                //                 // tracing::info!(solver_iteration, n_fallback, beta, "nncg step");
                //
                //                 // Pressure
                //                 //
                //                 // Apply proximal operator: Clamp to set of allowed pressure (p_c >= 0)
                //                 //
                //                 // Per-contact feasibility: only the contacts that actually overshoot fall
                //                 // back to the plain projected-Jacobi value (with their own search direction
                //                 // zeroed); the rest keep the accelerated step and conjugate direction.
                //                 let mut p_out = vec![0.0; n];
                //                 let mut s_out = vec![0.0; n];
                //                 for_each_mut!(
                //                     mut [p_out, s_out],
                //                     ref [p_jacobi = p_jacobi, p_nncg = p_nncg, grad = grad_p, s_prev = self.s_p, beta_ref = beta],
                //                     |i, p_out, s_out| {
                //                         if p_nncg[i] < 0.0 {
                //                             // *p_out = p_jacobi[i];
                //                             *p_out = 0.0;
                //                             *s_out = 0.0;
                //                         } else {
                //                             *p_out = p_nncg[i];
                //                             *s_out = *beta_ref * s_prev[i] - grad[i];
                //                         }
                //                     }
                //                 );
                //
                //                 self.p = p_out;
                //                 self.s_p = s_out;
            }
            prev_grad_p_norm_squared = grad_p_norm_squared;
            // let min_pressure = self.p.iter().copied().fold(f64::INFINITY, f64::min);
            // tracing::info!(min_pressure, "Minimum pressure after NNCG extrapolation");

            add_pressure_acceleration2::<K>(
                Some(&mut self.extra_acceleration),
                fluid,
                boundary,
                params,
                with_pred_positions,
                true,
                false,
            );
            compute_trial_velocities(fluid, params.time_increment, &self.extra_acceleration);
            predicted_volume_error::<K>(
                fluid,
                boundary,
                params,
                params.time_increment,
                &mut self.v_err,
            );
            // #[cfg(feature = "logging")]
            // if let Some(id) = TARGET_PARTICLE_ID {
            //     if self.target_step_for_detailed_log == Some(current_global_step) {
            //         crate::debug_log::log_row(&format!(
            //             "{},{},{:.9},{:.9},{:.9},{:.9}",
            //             solver_iteration,
            //             id,
            //             self.diagonal[id],
            //             self.v_err[id],
            //             fluid.pressure[id],
            //             self.extra_acceleration[id].norm(),
            //         ));
            //     }
            // }

            preconditioned_p
                .iter_mut()
                .zip(fluid.pressure.iter().zip(self.diagonal.iter()))
                .for_each(|(pp, (p, a_ff_f))| *pp = p * a_ff_f.max(self.min_diagonal_element));

            #[cfg(feature = "logging")]
            if solver_iteration < 5 || solver_iteration % 100 == 0 {
                let mut vmax = 0.0_f64;
                let mut imax = usize::MAX;
                for id in 0..n {
                    let err = self.v_err[id]; // Konvention: err = 1 - V/V0
                    let compression = (-err).max(0.0); // nur V < V0 ist ein Fehler
                    if compression > vmax {
                        vmax = compression;
                        imax = id;
                    }
                }
                if imax != usize::MAX {
                    let nb: usize = boundary
                        .iter()
                        .map(|b| b.get_neighbors(imax, RequestMode::Normal).len())
                        .sum();
                    tracing::info!(
                        solver_iteration,
                        imax,
                        vmax,
                        p = fluid.pressure[imax],
                        a_ff = self.diagonal[imax],
                        nb = nb,
                        "WORST"
                    );
                }
            }

            solver_iteration += 1;
        }
        #[cfg(feature = "logging")]
        tracing::info!("final solver_iteration: {}", solver_iteration);

        self.last_solver_iterations = solver_iteration;
        self.predicted_density_error =
            filtered_mean_fischer_burmeister(&preconditioned_p, &self.v_err, |pp, ve| {
                pp > 0. || ve < 0.
            });
    }
}

fn compute_diagonal<K: KernelFn>(
    fluid: &mut Fluid,
    boundary: &mut impl BoundaryHandling,
    params: &SystemParameters,
    time_increment: f64,
    diagonal: &mut [f64],
) {
    let mut d_p_f_v_f = vec![Vector3::zeros(); fluid.len()];
    zip_enumerate_mut!(
        mut [d_p_f_v_f],
        ref [fluid = fluid, boundary = boundary],
        |id, rep| {
            let mut accu = Vector3::zeros();
            for &neighbor in fluid.neighbor_list.get_neighbors(id) {
                let r_vec = vector(&fluid.position[neighbor], &fluid.position[id]);
                accu -= fluid.volume[id] * fluid.volume[neighbor] * K::kernel_gradient(&r_vec, params.kernel_support_radius);
            }

            for b in boundary.iter() {
                for &boundary_neighbor in b.get_neighbors(id, RequestMode::Normal) {
                    let weighting = params.boundary_pressure_acceleration_weighting;
                    let r_vec = vector(b.position(boundary_neighbor), &fluid.position[id]);
                    accu -= 2. * weighting * fluid.volume[id] * b.volume(boundary_neighbor) * K::kernel_gradient(&r_vec, params.kernel_support_radius);
                }
            }
            *rep = time_increment / fluid.mass[id] * accu;
        }
    );
    // let mut d_p_f_F_fk = vec![Vector3::zeros(); fluid.len()];
    // for_each_mut!(
    //     mut [d_p_f_F_fk],
    //     ref [fluid = fluid],
    //     |id, rep| {
    //         for &neighbor in fluid.neighbor_list.get_neighbors(id) {
    //             let r_vec = vector(&fluid.position[neighbor], &fluid.position[id]);
    //             *rep -= fluid.volume[id] * fluid.volume[neighbor] * K::kernel_gradient(&r_vec, params.kernel_support_radius);
    //         }
    //     }
    // );
    zip_enumerate_mut!(
        mut [diagonal],
        ref [fluid = fluid, boundary = boundary, d_p_f_v_f = d_p_f_v_f],
        |id, a_ff| {
            let mut accu = 0.;

            for &neighbor in fluid.neighbor_list.get_neighbors(id) {
                let r_vec = vector(&fluid.position[neighbor], &fluid.position[id]);
                accu += (d_p_f_v_f[id] - time_increment / fluid.mass[neighbor] * fluid.volume[id] * fluid.volume[neighbor] * K::kernel_gradient(&r_vec, params.kernel_support_radius)).dot(&K::kernel_gradient(&r_vec, params.kernel_support_radius));
            }

            for b in boundary.iter() {
                for &boundary_neighbor in b.get_neighbors(id, RequestMode::Normal) {
                    let r_vec = vector(b.position(boundary_neighbor), &fluid.position[id]);
                    accu += (d_p_f_v_f[id]
                        // - time_increment / fluid.mass[neighbor] * fluid.volume[id] * fluid.volume[neighbor] * K::kernel_gradient(&r_vec, params.kernel_support_radius)
                        ).dot(&K::kernel_gradient(&r_vec, params.kernel_support_radius));
                }
            }
            *a_ff = - fluid.rest_volume[id] * time_increment * accu;
            let n_boundary: usize = boundary.iter()
                .map(|b| b.get_neighbors(id, RequestMode::Normal).len())
                .sum();
            #[cfg(feature = "logging")]
            if (*a_ff <= 0.0 || a_ff.abs() < 1e-12) && n_boundary > 0 {
                tracing::warn!(
                    id, a_ff = *a_ff, n_fluid_neighbors = fluid.neighbor_list.get_neighbors(id).len(), n_boundary_neighbors = n_boundary,
                    "suspiciously small/negative diagonal element"
                );
            }
        }
    )
}

fn compute_diagonal2<K: KernelFn>(
    fluid: &mut Fluid,
    boundary: &mut impl BoundaryHandling,
    params: &SystemParameters,
    time_increment: f64,
    diagonal: &mut [f64],
) {
    let mut d_p_f_v_f = vec![Vector3::zeros(); fluid.len()];
    zip_enumerate_mut!(
        mut [d_p_f_v_f],
        ref [fluid = fluid, boundary = boundary],
        |id, rep| {
            let mut accu = Vector3::zeros();
            for &neighbor in fluid.neighbor_list.get_neighbors(id) {
                let r_vec = vector(&fluid.position[neighbor], &fluid.position[id]);
                accu -= fluid.rest_volume[id] * fluid.rest_volume[id] * K::kernel_gradient(&r_vec, params.kernel_support_radius);
            }

            for b in boundary.iter() {
                for &boundary_neighbor in b.get_neighbors(id, RequestMode::Normal) {
                    let weighting = params.boundary_pressure_acceleration_weighting;
                    let r_vec = vector(b.position(boundary_neighbor), &fluid.position[id]);
                    accu -= weighting * fluid.rest_volume[id] * b.volume(boundary_neighbor) * K::kernel_gradient(&r_vec, params.kernel_support_radius); // fluid.rest_volume[id]
                }
            }
            *rep = time_increment / fluid.mass[id] * accu;
        }
    );
    // let mut d_p_f_F_fk = vec![Vector3::zeros(); fluid.len()];
    // for_each_mut!(
    //     mut [d_p_f_F_fk],
    //     ref [fluid = fluid],
    //     |id, rep| {
    //         for &neighbor in fluid.neighbor_list.get_neighbors(id) {
    //             let r_vec = vector(&fluid.position[neighbor], &fluid.position[id]);
    //             *rep -= fluid.volume[id] * fluid.volume[neighbor] * K::kernel_gradient(&r_vec, params.kernel_support_radius);
    //         }
    //     }
    // );
    zip_enumerate_mut!(
        mut [diagonal],
        ref [fluid = fluid, boundary = boundary, d_p_f_v_f = d_p_f_v_f],
        |id, a_ff| {
            let mut accu = 0.;

            for &neighbor in fluid.neighbor_list.get_neighbors(id) {
                let r_vec = vector(&fluid.position[neighbor], &fluid.position[id]);
                accu += fluid.rest_volume[id] * (d_p_f_v_f[id] - time_increment / fluid.mass[neighbor] * fluid.rest_volume[id] * fluid.rest_volume[id] * K::kernel_gradient(&r_vec, params.kernel_support_radius)).dot(&K::kernel_gradient(&r_vec, params.kernel_support_radius));
            }

            for b in boundary.iter() {
                for &boundary_neighbor in b.get_neighbors(id, RequestMode::Normal) {
                    let r_vec = vector(b.position(boundary_neighbor), &fluid.position[id]);
                    accu += b.volume(boundary_neighbor) * (d_p_f_v_f[id]
                        // - time_increment / fluid.mass[neighbor] * fluid.volume[id] * fluid.volume[neighbor] * K::kernel_gradient(&r_vec, params.kernel_support_radius)
                        ).dot(&K::kernel_gradient(&r_vec, params.kernel_support_radius));
                }
            }
            *a_ff = - time_increment * accu;
        }
    )
}

fn compute_trial_velocities(
    fluid: &mut Fluid,
    time_increment: f64,
    extra_acceleration: &[Vector3<f64>],
) {
    zip_enumerate_mut!(
        mut [fluid.solver_velocity_slots[0]],
        ref [velocity = fluid.velocity, acceleration = fluid.acceleration, extra_acc = extra_acceleration, dt_ref = time_increment],
        |id, v_trial_id| {
            *v_trial_id = velocity[id] + *dt_ref * acceleration[id] + *dt_ref * extra_acc[id];
        }
    );
}

#[inline]
fn predicted_volume_error<K: KernelFn>(
    fluid: &Fluid,
    boundary: &impl BoundaryHandling,
    params: &SystemParameters,
    time_increment: f64,
    v_err: &mut [f64],
) {
    zip_enumerate_mut!(
        mut [v_err],
        ref [fluid = fluid, boundary = boundary],
        |id, v_err| {
            let mut accu = 0.;

            for &neighbor in fluid.neighbor_list.get_neighbors(id) {
                let r_vec = vector(&fluid.position[neighbor], &fluid.position[id]);
                accu +=  fluid.rest_volume[neighbor]
                    * (fluid.solver_velocity_slots[0][id] - fluid.solver_velocity_slots[0][neighbor]).dot(&K::kernel_gradient(&r_vec, params.kernel_support_radius));
            }

            for b in boundary.iter() {
                for &boundary_neighbor in b.get_neighbors(id, RequestMode::Normal) {
                    let r_vec = vector(b.position(boundary_neighbor), &fluid.position[id]);
                    accu +=  b.volume(boundary_neighbor)
                        * (fluid.solver_velocity_slots[0][id] - b.velocity(boundary_neighbor)).dot(&K::kernel_gradient(&r_vec, params.kernel_support_radius));
                }
            }
            *v_err = 1. - fluid.rest_volume[id] / fluid.volume[id]
                - time_increment * accu;
        }
    );
}

/// Projected relaxed Jacobi step (p_f^{k+1} = max(0, p_f^k + α_f·V_f^err)),
/// with the `n_max` normalization needed since a contact cell couples
/// *two* bodies rather than linking a single particle to one body.
fn projected_jacobi(
    fluid: &Fluid,
    diagonal: &[f64],
    v_err: &[f64],
    min_diagonal_element: f64,
    relaxation: f64,
) -> Vec<f64> {
    flat_collect!(
        ref [diagonal, v_err],
        ref [fluid = fluid],
        |id, a_ff, v_err_f, new_pressures| {
            let alpha = relaxation / a_ff.max(min_diagonal_element);

            // apply proximal operator -> clamp to set of allowed pressure
            new_pressures.push((fluid.pressure[id] - alpha * v_err_f).max(0.0));

            // // Mirrors IISPH::resolve_pressure_globally's update condition:
            // // only correct pressure when the diagonal is sufficiently far from
            // // zero/singular. Otherwise leave pressure unchanged rather than
            // // computing an unstably large step size via a.max(min_diagonal_element).
            // if *a_ff > min_diagonal_element {
            //     let alpha = relaxation / a_ff;
            //     new_pressures.push((fluid.pressure[id] - alpha * v_err_f).max(0.0));
            // } else {
            //     new_pressures.push(fluid.pressure[id].max(0.0));
            // }
        }
    )
}
