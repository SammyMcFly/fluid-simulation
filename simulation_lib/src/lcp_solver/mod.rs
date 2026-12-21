//! LCP solver trait
mod nncg_accept;
mod nncg_clamp;
mod nncg_reset;
mod projected_jacobi;

use std::{
    fmt::Debug,
    ops::{Add, Mul, Neg, Sub},
};

use nalgebra::Vector3;
pub use nncg_accept::NncgAccept;
pub use nncg_clamp::NncgClamp;
pub use nncg_reset::NncgReset;
pub use projected_jacobi::ProjectedJacobi;
use serde::Deserialize;

use crate::iteration::zip_enumerate_mut;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
pub enum LcpSolverVariant {
    /// Projected Jacobi without additional acceleration.
    ProjectedJacobi,
    /// NNCG, beta = ratio. Accept beta > 1 as valid.
    NncgAccept,
    /// NNCG, beta = clamp(ratio, 0, 1).
    NncgClamp,
    /// NNCG, beta = ratio. If beta > 1, fall back to Jacobi step.
    #[default]
    NncgReset,
}

impl std::fmt::Display for LcpSolverVariant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Variant names match the `contact_ncp_solver`/`fluid_lcp_solver`
        // TOML keys verbatim.
        match self {
            Self::ProjectedJacobi => write!(f, "ProjectedJacobi"),
            Self::NncgAccept => write!(f, "NncgAccept"),
            Self::NncgClamp => write!(f, "NncgClamp"),
            Self::NncgReset => write!(f, "NncgReset"),
        }
    }
}

pub trait LcpSolver<T: BlockValue>: Debug + Clone + Default {
    fn reset(&mut self, len: usize);
    /// Erster Schritt: reiner Jacobi-Schritt, initialisiert den Zustand.
    fn start(&mut self, x: &mut [T], x_jacobi: &[T]) -> f64;
    /// `frozen`: x bleibt unverändert, die Suchrichtung wird verworfen.
    fn step<F>(
        &mut self,
        x: &mut [T],
        x_jacobi: &[T],
        grad: &[T],
        beta: f64,
        frozen: bool,
        accept: F,
    ) where
        F: Fn(usize, T) -> Option<T> + Sync;
}

#[allow(dead_code)]
pub enum TerminationCondition {
    AfterIteration(u32),
    WithFBTolerance(f64),
}

pub fn converged(
    convergence_measurement: f64,
    termination_condition: &TerminationCondition,
    solver_iteration: u32,
) -> bool {
    match termination_condition {
        TerminationCondition::AfterIteration(number) => solver_iteration > *number,
        TerminationCondition::WithFBTolerance(tol) => {
            let min_solver_iterations = 2;
            let max_solver_iteration = 5000;
            if solver_iteration == max_solver_iteration {
                tracing::warn!("Solver exceeded {} iterations limit", max_solver_iteration);
            }
            (solver_iteration > min_solver_iterations && convergence_measurement < *tol)
                || solver_iteration >= max_solver_iteration
        }
    }
}

/// Wertetyp eines Blocks (Skalar oder Vektor).
pub trait BlockValue:
    Copy
    + Default
    + Debug
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Neg<Output = Self>
    + Mul<f64, Output = Self>
{
    fn norm_sq(&self) -> f64;
}

impl BlockValue for f64 {
    fn norm_sq(&self) -> f64 {
        self * self
    }
}

impl BlockValue for Vector3<f64> {
    fn norm_sq(&self) -> f64 {
        self.dot(self)
    }
}

#[derive(Debug, Clone)]
pub enum AnyLcpSolver<T> {
    ProjectedJacobi(ProjectedJacobi<T>),
    NncgAccept(NncgAccept<T>),
    NncgClamp(NncgClamp<T>),
    NncgReset(NncgReset<T>),
}

impl<T: BlockValue> AnyLcpSolver<T> {
    pub fn new(variant: LcpSolverVariant) -> Self {
        match variant {
            LcpSolverVariant::ProjectedJacobi => Self::ProjectedJacobi(Default::default()),
            LcpSolverVariant::NncgAccept => Self::NncgAccept(Default::default()),
            LcpSolverVariant::NncgClamp => Self::NncgClamp(Default::default()),
            LcpSolverVariant::NncgReset => Self::NncgReset(Default::default()),
        }
    }
}

impl<T: BlockValue> Default for AnyLcpSolver<T> {
    fn default() -> Self {
        Self::new(LcpSolverVariant::default())
    }
}

impl<T: BlockValue> LcpSolver<T> for AnyLcpSolver<T> {
    fn reset(&mut self, len: usize) {
        match self {
            Self::ProjectedJacobi(s) => s.reset(len),
            Self::NncgAccept(s) => s.reset(len),
            Self::NncgClamp(s) => s.reset(len),
            Self::NncgReset(s) => s.reset(len),
        }
    }
    fn start(&mut self, x: &mut [T], x_jacobi: &[T]) -> f64 {
        match self {
            Self::ProjectedJacobi(s) => s.start(x, x_jacobi),
            Self::NncgAccept(s) => s.start(x, x_jacobi),
            Self::NncgClamp(s) => s.start(x, x_jacobi),
            Self::NncgReset(s) => s.start(x, x_jacobi),
        }
    }
    fn step<F>(
        &mut self,
        x: &mut [T],
        x_jacobi: &[T],
        grad: &[T],
        beta: f64,
        frozen: bool,
        accept: F,
    ) where
        F: Fn(usize, T) -> Option<T> + Sync,
    {
        match self {
            Self::ProjectedJacobi(s) => s.step(x, x_jacobi, grad, beta, frozen, accept),
            Self::NncgAccept(s) => s.step(x, x_jacobi, grad, beta, frozen, accept),
            Self::NncgClamp(s) => s.step(x, x_jacobi, grad, beta, frozen, accept),
            Self::NncgReset(s) => s.step(x, x_jacobi, grad, beta, frozen, accept),
        }
    }
}

/// Search direction of ONE block (p_f, p_c or lambda). Holds no beta.
#[derive(Debug, Clone, Default)]
pub struct NncgBlock<T> {
    s: Vec<T>,
}

impl<T: BlockValue> NncgBlock<T> {
    pub fn reset(&mut self, len: usize) {
        self.s.clear();
        self.s.resize(len, T::default());
    }

    /// grad = x - x_jacobi and ||grad||^2
    pub fn gradient(x: &[T], x_jacobi: &[T]) -> (Vec<T>, f64) {
        let grad: Vec<T> = x.iter().zip(x_jacobi).map(|(o, n)| *o - *n).collect();
        let norm_sq = grad.iter().map(|g| g.norm_sq()).sum();
        (grad, norm_sq)
    }

    /// First step: s = -grad, x = x_jacobi. Returns ||grad||^2.
    pub fn start(&mut self, x: &mut [T], x_jacobi: &[T]) -> f64 {
        let (grad, norm_sq) = Self::gradient(x, x_jacobi);
        self.s = grad.iter().map(|g| -*g).collect();
        x.copy_from_slice(x_jacobi);
        norm_sq
    }

    /// Discard the search direction, keep x (block is frozen).
    pub fn freeze(&mut self) {
        self.s.fill(T::default());
    }

    /// Discard the search direction and take the Jacobi step.
    pub fn fall_back(&mut self, x: &mut [T], x_jacobi: &[T]) {
        self.s.fill(T::default());
        x.copy_from_slice(x_jacobi);
    }

    pub fn extrapolate<F>(&mut self, x: &mut [T], x_jacobi: &[T], grad: &[T], beta: f64, accept: F)
    where
        F: Fn(usize, T) -> Option<T> + Sync,
    {
        zip_enumerate_mut!(
            mut [x, self.s],
            ref [x_jacobi = x_jacobi, grad = grad, accept = accept, beta_ref = beta],
            |i, x_i, s_i| {
                match accept(i, x_jacobi[i] + *s_i * *beta_ref) {
                    Some(v) => {
                        *x_i = v;
                        *s_i = *s_i * *beta_ref - grad[i];
                    }
                    None => {
                        *x_i = x_jacobi[i];
                        *s_i = T::default();
                    }
                }
            }
        );
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum BetaJoinRule {
    /// Fletcher-Reeves on the joint vector: sum of norms.
    #[default]
    Sum,
    /// Mean of the per-block ratios (degenerate blocks excluded).
    Mean,
    /// Fletcher-Reeves with weights w_i = 1 / ||g_i^0||^2.
    Weighted,
}

/// Owns beta and the history of gradient norms for N blocks.
#[derive(Debug, Clone)]
pub struct JointNncg<const N: usize> {
    pub rule: BetaJoinRule,
    prev: [f64; N],
    weights: [f64; N],
}

impl<const N: usize> Default for JointNncg<N> {
    fn default() -> Self {
        Self {
            rule: BetaJoinRule::default(),
            prev: [0.; N],
            weights: [1.; N],
        }
    }
}

impl<const N: usize> JointNncg<N> {
    const EPS: f64 = 1e-300;

    pub fn new(rule: BetaJoinRule) -> Self {
        Self {
            rule,
            ..Default::default()
        }
    }

    /// Call once per time step with the norms returned by `NncgBlock::start`.
    pub fn start(&mut self, norms: [f64; N]) {
        self.prev = norms;
        for (norm, weight) in self.prev.iter().zip(self.weights.iter_mut()) {
            *weight = if *norm > Self::EPS { 1. / *norm } else { 0. };
        }
    }

    /// Call with the norms of the current gradients (including frozen blocks!).
    pub fn advance(&mut self, norms: [f64; N]) -> f64 {
        let beta = match self.rule {
            BetaJoinRule::Sum => {
                let (n, p): (f64, f64) = (norms.iter().sum(), self.prev.iter().sum());
                n / p.max(f64::MIN_POSITIVE)
            }
            BetaJoinRule::Weighted => {
                let n: f64 = (0..N).map(|i| self.weights[i] * norms[i]).sum();
                let p: f64 = (0..N).map(|i| self.weights[i] * self.prev[i]).sum();
                n / p.max(f64::MIN_POSITIVE)
            }
            BetaJoinRule::Mean => {
                let (mut sum, mut count) = (0., 0usize);
                for (norm, norm_prev) in norms.iter().zip(self.prev.iter()) {
                    if *norm_prev > Self::EPS {
                        sum += *norm / *norm_prev;
                        count += 1;
                    }
                }
                if count == 0 { 0. } else { sum / count as f64 }
            }
        };
        self.prev = norms;

        beta
        // match self.policy {
        //     BetaPolicy::Reset if beta > 1.0 => JointStep::Reset,
        //     BetaPolicy::Reset => JointStep::Extrapolate(beta),
        //     BetaPolicy::Clamp => JointStep::Extrapolate(beta.clamp(0., 1.)),
        // }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The monolithic solver runs its contact blocks over zero-length
    /// unknowns whenever the contact side is empty (a scene that cannot
    /// produce contact pairs; see `EmptyRigidContact`); the sequential
    /// contact stage takes an early exit instead. All block/joint
    /// machinery must tolerate the empty run: no panics, zero gradient
    /// norms, a degenerate `beta` of 0.
    #[test]
    fn nncg_machinery_tolerates_empty_blocks() {
        let x: Vec<f64> = vec![];
        let x_jacobi: Vec<f64> = vec![];

        let (grad, norm_sq) = NncgBlock::<f64>::gradient(&x, &x_jacobi);
        assert!(grad.is_empty());
        assert_eq!(norm_sq, 0.);

        let mut block = NncgBlock::<f64>::default();
        block.reset(0);
        let norm_sq = block.start(&mut Vec::<f64>::new(), &x_jacobi);
        assert_eq!(norm_sq, 0.);

        let mut joint = JointNncg::<3>::default();
        joint.start([0., 0., 0.]);
        assert_eq!(joint.advance([0., 0., 0.]), 0.);

        // A full solver round on empty unknowns must not panic, for
        // every variant the solvers can select.
        for variant in [
            LcpSolverVariant::ProjectedJacobi,
            LcpSolverVariant::NncgClamp,
            LcpSolverVariant::NncgReset,
        ] {
            let mut solver = AnyLcpSolver::<f64>::new(variant);
            solver.reset(0);
            let mut x: Vec<f64> = vec![];
            assert_eq!(solver.start(&mut x, &[]), 0.);
            solver.step(&mut x, &[], &[], 0., false, |_, candidate| Some(candidate));
            assert!(x.is_empty());
        }

        // An empty block is trivially converged, but only after the
        // mandatory warm-up iterations built into `converged` — this is
        // why empty-contact solves report >= 3 iterations.
        assert!(!converged(
            0.,
            &TerminationCondition::WithFBTolerance(1e-3),
            0
        ));
        assert!(converged(
            0.,
            &TerminationCondition::WithFBTolerance(1e-3),
            3
        ));
    }
}
