//! Fluid pressure LCP of LCPSPH: problem data, iterate and residual evaluation
use crate::iteration::{FeatureIterMut, flat_collect, zip_enumerate_mut};
use crate::lcp_solver::{AnyLcpSolver, LcpSolver, LcpSolverVariant};
use crate::sph::SystemParameters;
use crate::sph::acceleration::helpers::pressure_acceleration::add_pressure_acceleration2;
use crate::sph::boundary_handling::BoundaryHandling;
use crate::sph::fluid::{Fluid, Len};
use crate::sph::kernel::KernelFn;
use crate::utilities::{filtered_mean_fischer_burmeister, vector};

use nalgebra::Vector3;
#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};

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

    pub fn init_residuals<K: KernelFn>(
        &mut self,
        problem: &FluidProblem,
        fluid: &mut Fluid,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
    ) {
        fluid.solver_acceleration_slots[0]
            .feature_iter_mut()
            .for_each(|id_acc| {
                *id_acc = Vector3::zeros();
            });
        boundary.reset_extra_forces();
        compute_trial_velocities(
            &fluid.velocity,
            &fluid.acceleration,
            &fluid.solver_acceleration_slots[0],
            boundary,
            problem.time_increment,
            &mut fluid.solver_velocity_slots[0],
        );
        predicted_volume_error::<K>(
            fluid,
            boundary,
            params,
            problem.time_increment,
            &mut self.v_err,
        );
    }

    /// Re-evaluates the residual `v_err` for the current `fluid.pressure`:
    /// pressure acceleration → trial velocities → predicted volume error.
    pub fn update_residuals<K: KernelFn>(
        &mut self,
        problem: &FluidProblem,
        fluid: &mut Fluid,
        boundary: &mut impl BoundaryHandling,
        params: &SystemParameters,
    ) {
        // add extra forces
        let forces_onto_boundary = add_pressure_acceleration2::<K>(
            &fluid.position,
            &fluid.mass,
            &fluid.rest_volume,
            &fluid.pressure,
            &fluid.neighbor_list,
            boundary,
            params,
            true,
            &mut fluid.solver_acceleration_slots[0],
        );
        boundary.reset_extra_forces();
        for force in forces_onto_boundary {
            boundary.add_extra_force(&force);
        }
        // compute predicted velocities
        compute_trial_velocities(
            &fluid.velocity,
            &fluid.acceleration,
            &fluid.solver_acceleration_slots[0],
            boundary,
            problem.time_increment,
            &mut fluid.solver_velocity_slots[0],
        );
        // compute predicted volume error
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
                let g_k: Vector3<f64> = b.neighbor_contribution_gradients(id).iter().sum();
                accu += g_k;
                if let (Some(m), Some(com), Some(inv_i)) =
                        (b.mass(), b.center_of_mass(), b.inv_inertia_world())
                    {
                        let tau = (fluid.position[id] - com).cross(&g_k);
                        accu3 += g_k.norm_squared() / m + tau.dot(&(inv_i * tau));
                    }
            }
            *id_kappa = accu;
            *id_t2 = accu2;
            *id_t3 = accu3;
        }
    );
    diagonal
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, a_ff)| {
            *a_ff = time_increment.powi(2)
                * fluid.rest_volume[id]
                * (kappa[id].norm_squared() / fluid.mass[id] + term_2[id] + term_3[id]);
        });
}

fn compute_trial_velocities(
    fluid_velocity: &[Vector3<f64>],
    fluid_acceleration: &[Vector3<f64>],
    fluid_extra_acceleration: &[Vector3<f64>],
    boundary: &mut impl BoundaryHandling,
    time_increment: f64,
    velocity_target: &mut [Vector3<f64>],
) {
    velocity_target
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, id_v_trial)| {
            *id_v_trial = fluid_velocity[id]
                + time_increment * fluid_acceleration[id]
                + time_increment * fluid_extra_acceleration[id];
        });
    boundary.feature_iter_mut().for_each(|id_b| {
        id_b.calculate_predicted_velocities(time_increment);
    });
}

#[inline]
fn predicted_volume_error<K: KernelFn>(
    fluid: &Fluid,
    boundary: &impl BoundaryHandling,
    params: &SystemParameters,
    time_increment: f64,
    v_err: &mut [f64],
) {
    v_err
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, v_err)| {
            let mut accu = 0.;

            for &f_neighbor in fluid.neighbor_list.get_neighbors(id) {
                let r_vec = vector(&fluid.position[f_neighbor], &fluid.position[id]);
                accu += fluid.rest_volume[f_neighbor]
                    * (fluid.solver_velocity_slots[0][id]
                        - fluid.solver_velocity_slots[0][f_neighbor])
                        .dot(&K::kernel_gradient(&r_vec, params.kernel_support_radius));
            }

            for b in boundary.iter() {
                let trial_velocity_at = if b.is_dynamic() {
                    b.predicted_velocity()
                        + b.predicted_angular_velocity()
                            .cross(&(fluid.position[id] - b.center_of_mass().unwrap()))
                } else {
                    Vector3::zeros()
                };
                for b_neighbor_contr_grad in b.neighbor_contribution_gradients(id) {
                    accu += (fluid.solver_velocity_slots[0][id] - trial_velocity_at)
                        .dot(b_neighbor_contr_grad);
                }
            }
            *v_err = 1. - fluid.rest_volume[id] / fluid.volume[id] - time_increment * accu;
        });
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
