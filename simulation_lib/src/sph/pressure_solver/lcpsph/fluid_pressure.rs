//! Fluid pressure LCP of LCPSPH: problem data, iterate and residual evaluation
use crate::iteration::{flat_collect, zip_enumerate_mut};
use crate::lcp_solver::{AnyLcpSolver, LcpSolver, LcpSolverVariant};
use crate::sph::SystemParameters;
use crate::sph::boundary_handling::{BoundaryHandling, RequestMode};
use crate::sph::fluid::{Fluid, Len};
use crate::sph::kernel::KernelFn;
use crate::sph::pressure_solver::add_pressure_acceleration2;
use crate::utilities::{filtered_mean_fischer_burmeister, vector};

use nalgebra::Vector3;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Data that is fixed during the solve of one time step.
#[derive(Debug, Default, Clone)]
pub struct FluidProblem {
    pub(super) diagonal: Vec<f64>,
    pub(super) time_increment: f64,
    pub(super) min_diagonal_element: f64,
    relaxation: f64,
}

impl FluidProblem {
    /// Computes the diagonal `a_ff` for the current configuration.
    pub fn prepare<K: KernelFn>(
        &mut self,
        fluid: &Fluid,
        boundary: &impl BoundaryHandling,
        params: &SystemParameters,
        min_diagonal_element: f64,
        relaxation: f64,
    ) {
        self.time_increment = params.time_increment;
        self.min_diagonal_element = min_diagonal_element;
        self.relaxation = relaxation;
        self.diagonal.clear();
        self.diagonal.resize(fluid.len(), 0.);
        compute_diagonal2::<K>(
            fluid,
            boundary,
            params,
            self.time_increment,
            &mut self.diagonal,
        );
    }

    /// Projected relaxed Jacobi step: p_f^{k+1} = max(0, p_f^k - α_f · V_f^err)
    pub fn jacobi_step(&self, pressure: &[f64], iterate: &FluidIterate) -> Vec<f64> {
        let diagonal = &self.diagonal[..];
        let v_err = &iterate.v_err[..];
        let min_diagonal_element = self.min_diagonal_element;
        let relaxation = self.relaxation;
        flat_collect!(
            ref [diagonal, v_err],
            ref [pressure = pressure],
            |id, a_ff, v_err_f, new_pressures| {
                let alpha = relaxation / a_ff.max(min_diagonal_element);
                // apply proximal operator -> clamp to set of allowed pressure
                new_pressures.push((pressure[id] - alpha * v_err_f).max(0.0));
            }
        )
    }
}

/// Per-body-independent iteration state of the pressure LCP.
/// The pressure itself lives in `Fluid::pressure`.
#[derive(Debug, Default, Clone)]
pub struct FluidIterate {
    pub(super) v_err: Vec<f64>,
    pub(super) solver: AnyLcpSolver<f64>,
    pub(super) fb_pressure: Vec<f64>,
}

impl FluidIterate {
    pub fn with_solver(variant: LcpSolverVariant) -> Self {
        Self {
            v_err: Vec::new(),
            solver: AnyLcpSolver::new(variant),
            fb_pressure: Vec::new(),
        }
    }

    pub fn set_solver(&mut self, variant: LcpSolverVariant) {
        self.solver = AnyLcpSolver::new(variant);
    }

    /// Resets `v_err` and the solver state. The solver variant is kept.
    pub fn reset(&mut self, len: usize) {
        self.v_err.clear();
        self.v_err.resize(len, 0.);
        self.solver.reset(len);
        self.fb_pressure.clear();
        self.fb_pressure.resize(len, 0.);
    }

    /// Re-evaluates the residual `v_err` for the current `fluid.pressure`:
    /// pressure acceleration → trial velocities → predicted volume error.
    pub fn update_residuals<K: KernelFn>(
        &mut self,
        problem: &FluidProblem,
        fluid: &mut Fluid,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
        scratch: &mut FluidScratch,
    ) {
        add_pressure_acceleration2::<K>(
            Some(&mut scratch.extra_acceleration),
            fluid,
            boundary,
            params,
            false, // with_pred_positions
            true,  // overwrite
            false, // mirror_forces_onto_boundary
        );
        compute_trial_velocities(fluid, problem.time_increment, &scratch.extra_acceleration);
        predicted_volume_error::<K>(
            fluid,
            boundary,
            params,
            problem.time_increment,
            &mut self.v_err,
        );
    }

    /// Mean Fischer-Burmeister merit of the preconditioned pressure LCP.
    pub fn fb_pressure(&mut self, problem: &FluidProblem, pressure: &[f64]) -> f64 {
        self.fb_pressure = pressure
            .iter()
            .zip(&problem.diagonal)
            .map(|(p, a_ff)| p * a_ff.max(problem.min_diagonal_element))
            .collect();
        filtered_mean_fischer_burmeister(&self.fb_pressure, &self.v_err, |pp, ve| {
            pp > 0. || ve < 0.
        })
    }
}

/// Scratch shared between residual evaluations.
#[derive(Debug, Default, Clone)]
pub struct FluidScratch {
    pub(super) extra_acceleration: Vec<Vector3<f64>>,
}

impl FluidScratch {
    pub fn reset(&mut self, len: usize) {
        self.extra_acceleration.clear();
        self.extra_acceleration.resize(len, Vector3::zeros());
    }
}

fn compute_diagonal2<K: KernelFn>(
    fluid: &Fluid,
    boundary: &impl BoundaryHandling,
    params: &SystemParameters,
    time_increment: f64,
    diagonal: &mut [f64],
) {
    let mut kappa = vec![Vector3::zeros(); fluid.len()];
    let mut term_2 = vec![0.; fluid.len()];
    let mut term_3 = vec![0.; fluid.len()];
    zip_enumerate_mut!(
        mut [kappa, term_2, term_3],
        ref [fluid = fluid, boundary = boundary],
        |id, id_kappa, id_t2, id_t3| {
            let mut accu = Vector3::zeros();
            let mut accu2 = 0.;
            let mut accu3 = 0.;
            for &f_neighbor in fluid.neighbor_list.get_neighbors(id) {
                let r_vec = vector(&fluid.position[f_neighbor], &fluid.position[id]);
                accu += fluid.rest_volume[f_neighbor] * K::kernel_gradient(&r_vec, params.kernel_support_radius);
                accu2 += fluid.rest_volume[f_neighbor] * fluid.rest_volume[f_neighbor] / fluid.mass[f_neighbor] * K::kernel_gradient(&r_vec, params.kernel_support_radius).norm_squared();
            }
            for b in boundary.iter() {
                for &b_neighbor_contr_grad in b.contribution_gradients(id) {
                    accu += b_neighbor_contr_grad;
                    if b.is_dynamic() {
                        let r_f_cross_g_f = (fluid.position[id] - b.center_of_mass().unwrap()).cross(&b_neighbor_contr_grad);
                        accu3 += b_neighbor_contr_grad.norm_squared() / b.mass().unwrap() + r_f_cross_g_f.dot(&(b.inv_inertia_world().unwrap() * r_f_cross_g_f));
                    }
                }
            }
            *id_kappa = accu;
            *id_t2 = accu2;
            *id_t3 = accu3;
        }
    );
    zip_enumerate_mut!(
        mut [diagonal],
        ref [fluid = fluid, kappa = kappa, term_2 = term_2],
        |id, a_ff| {
            *a_ff = time_increment.powi(2) * fluid.rest_volume[id] * (kappa[id].norm_squared() / fluid.mass[id] + term_2[id] + term_3[id]);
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

            for &f_neighbor in fluid.neighbor_list.get_neighbors(id) {
                let r_vec = vector(&fluid.position[f_neighbor], &fluid.position[id]);
                accu +=  fluid.rest_volume[f_neighbor]
                    * (fluid.solver_velocity_slots[0][id] - fluid.solver_velocity_slots[0][f_neighbor]).dot(&K::kernel_gradient(&r_vec, params.kernel_support_radius));
            }

            for b in boundary.iter() {
                for b_neighbor_contr_grad in b.contribution_gradients(id) {
                    accu += (fluid.solver_velocity_slots[0][id] - b.body_velocity_at(&fluid.position[id])).dot(b_neighbor_contr_grad);
                }
            }
            *v_err = 1. - fluid.rest_volume[id] / fluid.volume[id]
                - time_increment * accu;
        }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jacobi_step_projects_and_keeps_fixed_point() {
        let problem = FluidProblem {
            diagonal: vec![2.0, 2.0],
            time_increment: 1e-3,
            min_diagonal_element: 1e-35,
            relaxation: 0.5,
        };
        let iterate = FluidIterate {
            v_err: vec![0.0, 1.0],
            ..Default::default()
        };
        // alpha = 0.5 / 2 = 0.25
        let out = problem.jacobi_step(&[1.0, 0.1], &iterate);
        assert_eq!(out[0], 1.0); // v_err = 0 → Fixpunkt
        assert_eq!(out[1], 0.0); // 0.1 - 0.25 < 0 → auf 0 geklemmt
    }
}
