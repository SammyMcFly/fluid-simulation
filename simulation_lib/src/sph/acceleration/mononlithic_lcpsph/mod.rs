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
use crate::sph::boundary_handling::{BoundaryHandling, RigidBodyContactProtocol};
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
}

impl MonolithicLCPSPH {
    const VELOCITY_SLOTS: usize = 1; // live: written by `set_pred_vel_by_applying_acc`, read by `set_source_term_vp`/`set_diagonal_element`
    const ACCELERATION_SLOTS: usize = 1;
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

    fn measurement_info(&self) -> SolverMeasurementInfo {
        SolverMeasurementInfo {
            target_density_error: self.target_fluid_volume_error * 100.,
            solver_iterations: self.last_solver_iterations,
            relaxation_factor: self.relaxation_factor,
            predicted_density_error: self.predicted_density_error * 100.,
            ..Default::default()
        }
    }
}

impl MonolithicLCPSPH {
    /// Re-acquire the rigid-contact protocol for one chained call inside
    /// [`Self::solve_lcp`]: the interleaved fluid helpers also borrow
    /// `boundary`, so a probe cannot span them and must be re-taken at
    /// each contiguous protocol region. Past the entry probe the
    /// capability is a validated invariant (probe answers are constant
    /// per handling type, guarded by the capability-coherence unit
    /// tests); absence would mean an incoherent implementation, so
    /// require it instead of silently half-solving.
    fn require_rigid_contact(
        boundary: &mut impl BoundaryHandling,
    ) -> &mut dyn RigidBodyContactProtocol {
        boundary
            .rigid_contact()
            .expect("rigid contact capability validated at solve_lcp entry")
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
        // its boundary side is carried by the rigid contact protocol.
        // Setup rejects this scheme for handlings without the capability,
        // so an absent probe means a bypassed setup: warn and skip the
        // solve instead of leaving it half-solved. The probe is re-taken
        // below at each contiguous protocol region — the interleaved fluid
        // helpers borrow `boundary`, so a single probe cannot span them.
        let Some(contact) = boundary.rigid_contact() else {
            #[cfg(feature = "logging")]
            tracing::warn!(
                handling = boundary.name(),
                "monolithic LCP-SPH selected, but the boundary handling has no \
                 rigid contact capability; skipping the coupled solve"
            );
            return;
        };
        contact.prepare_contact_lcp(params.time_increment);
        let n_b = contact.contact_count();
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

        if let Some(contact) = boundary.rigid_contact() {
            contact.reset_extra_forces();
            // add_contact_forces with the initial (zero) iterate is a no-op.
            contact.calculate_pred_velocities(params.time_increment);
        }
        fluid_it.init_residual::<K>(fluid, boundary, params);
        if let Some(contact) = boundary.rigid_contact() {
            contact.contact_residuals(&mut bound_it.contact_residuals);
        }

        let p1 = fluid_pr.jacobi_step(&fluid.pressure, fluid_it, self.relaxation_factor);
        let contact_vars_start = Self::require_rigid_contact(boundary).contact_jacobi_step(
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

        if let Some(contact) = boundary.rigid_contact() {
            contact.reset_extra_forces();
        }
        fluid_it.update_extra_force_and_pred_velocity::<K>(fluid, boundary, params);
        if let Some(contact) = boundary.rigid_contact() {
            contact.add_contact_forces(&bound_it.contact_variables);
            contact.calculate_pred_velocities(params.time_increment);
        }
        fluid_it.update_volume_error::<K>(fluid, boundary, params);
        if let Some(contact) = boundary.rigid_contact() {
            contact.contact_residuals(&mut bound_it.contact_residuals);
        }

        // ── LcpSolver loop ──
        let contact_volume_scale = 1.0 / params.rest_density_grid_spacing.powi(3);
        let mut solver_iteration = 0;
        if let Some(contact) = boundary.rigid_contact() {
            contact.contact_merit(
                &bound_it.contact_variables,
                &bound_it.contact_residuals,
                &mut bound_it.contact_merits,
                self.boundary_friction_coefficient,
            );
        }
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
            let contact_vars_jacobi = Self::require_rigid_contact(boundary).contact_jacobi_step(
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

            let pressure_frozen = fluid_pressure_converged && contact_pressure_converged;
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
            if let Some(contact) = boundary.rigid_contact() {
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

            if let Some(contact) = boundary.rigid_contact() {
                contact.reset_extra_forces();
            }
            fluid_it.update_extra_force_and_pred_velocity::<K>(fluid, boundary, params);
            if let Some(contact) = boundary.rigid_contact() {
                contact.add_contact_forces(&bound_it.contact_variables);
                contact.calculate_pred_velocities(params.time_increment);
            }
            fluid_it.update_volume_error::<K>(fluid, boundary, params);
            if let Some(contact) = boundary.rigid_contact() {
                contact.contact_residuals(&mut bound_it.contact_residuals);
            }

            if let Some(contact) = boundary.rigid_contact() {
                contact.contact_merit(
                    &bound_it.contact_variables,
                    &bound_it.contact_residuals,
                    &mut bound_it.contact_merits,
                    self.boundary_friction_coefficient,
                );
            }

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
    }
}
