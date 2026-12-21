//! Boundary contact solver module

use nalgebra::Vector3;

use crate::lcp_solver::AnyLcpSolver;
use crate::lcp_solver::LcpSolver;
use crate::lcp_solver::LcpSolverVariant;
use crate::sph::boundary_handling::ContactLcpMerit;
use crate::sph::boundary_handling::ContactLcpResiduals;
use crate::sph::boundary_handling::ContactLcpVariables;

pub fn accept_contact_pressure(candidate: f64) -> Option<f64> {
    Some(candidate.max(0.))
    // (candidate >= 0.0).then_some(candidate)
}

#[derive(Debug, Default, Clone)]
pub struct ContactIterate {
    pub contact_variables: ContactLcpVariables,
    pub contact_residuals: ContactLcpResiduals,
    pub contact_merits: ContactLcpMerit,

    pub block_pressure: AnyLcpSolver<f64>,
    pub block_friction: AnyLcpSolver<Vector3<f64>>,
}

impl ContactIterate {
    pub fn reset(&mut self, len: usize) {
        self.contact_variables.pressure.clear();
        self.contact_variables.pressure.resize(len, 0.);
        self.contact_variables.friction.clear();
        self.contact_variables
            .friction
            .resize(len, Vector3::zeros());
        self.contact_residuals.volume_error.clear();
        self.contact_residuals.volume_error.resize(len, 0.);
        self.contact_residuals.tangential_velocity.clear();
        self.contact_residuals
            .tangential_velocity
            .resize(len, Vector3::zeros());

        self.block_pressure.reset(len);
        self.block_friction.reset(len);
    }

    pub fn set_lcp_solver(&mut self, variant: LcpSolverVariant) {
        self.block_pressure = AnyLcpSolver::new(variant);
        self.block_friction = AnyLcpSolver::new(variant);
    }
}
