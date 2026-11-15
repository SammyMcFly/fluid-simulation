//! LCP solver trait
mod nncg_clamp;
mod nncg_reset;
mod projected_jacobi;

pub use nncg_clamp::NncgClamp;
pub use nncg_reset::NncgReset;
pub use projected_jacobi::ProjectedJacobi;

use crate::iteration::zip_enumerate_mut;

use nalgebra::Vector3;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    fmt::Debug,
    ops::{Add, Mul, Neg, Sub},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
pub enum LcpSolverVariant {
    /// Reines projiziertes Jacobi, keine Beschleunigung.
    ProjectedJacobi,
    /// NNCG, beta = clamp(ratio, 0, 1).
    #[default]
    NncgClamp,
    /// NNCG, beta = ratio. If beta > 1, fall back to Jacobi step.
    NncgReset,
}

pub trait LcpSolver<T: BlockValue>: Debug + Clone + Default {
    fn reset(&mut self, len: usize);
    /// Erster Schritt: reiner Jacobi-Schritt, initialisiert den Zustand.
    fn start(&mut self, x: &mut [T], x_jacobi: Vec<T>);
    /// `frozen`: x bleibt unverändert, die Suchrichtung wird verworfen.
    fn step<F>(&mut self, x: &mut [T], x_jacobi: Vec<T>, frozen: bool, accept: F)
    where
        F: Fn(usize, T) -> Option<T> + Sync;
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

/// Laufzeitwahl ohne zusätzlichen Typparameter.
#[derive(Debug, Clone)]
pub enum AnyLcpSolver<T> {
    ProjectedJacobi(ProjectedJacobi<T>),
    NncgClamp(NncgClamp<T>),
    NncgReset(NncgReset<T>),
}

impl<T: BlockValue> AnyLcpSolver<T> {
    pub fn new(variant: LcpSolverVariant) -> Self {
        match variant {
            LcpSolverVariant::ProjectedJacobi => Self::ProjectedJacobi(Default::default()),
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
            Self::NncgClamp(s) => s.reset(len),
            Self::NncgReset(s) => s.reset(len),
        }
    }
    fn start(&mut self, x: &mut [T], x_jacobi: Vec<T>) {
        match self {
            Self::ProjectedJacobi(s) => s.start(x, x_jacobi),
            Self::NncgClamp(s) => s.start(x, x_jacobi),
            Self::NncgReset(s) => s.start(x, x_jacobi),
        }
    }
    fn step<F>(&mut self, x: &mut [T], x_jacobi: Vec<T>, frozen: bool, accept: F)
    where
        F: Fn(usize, T) -> Option<T> + Sync,
    {
        match self {
            Self::ProjectedJacobi(s) => s.step(x, x_jacobi, frozen, accept),
            Self::NncgClamp(s) => s.step(x, x_jacobi, frozen, accept),
            Self::NncgReset(s) => s.step(x, x_jacobi, frozen, accept),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct NncgCore<T> {
    s: Vec<T>,
    prev_grad_norm_sq: f64,
}

impl<T: BlockValue> NncgCore<T> {
    pub fn reset(&mut self, len: usize) {
        self.s.clear();
        self.s.resize(len, T::default());
        self.prev_grad_norm_sq = 0.0;
    }

    fn gradient(x: &[T], x_jacobi: &[T]) -> (Vec<T>, f64) {
        let grad: Vec<T> = x.iter().zip(x_jacobi).map(|(o, n)| *o - *n).collect();
        let norm_sq = grad.iter().map(|g| g.norm_sq()).sum();
        (grad, norm_sq)
    }

    pub fn start(&mut self, x: &mut [T], x_jacobi: Vec<T>) {
        let (grad, norm_sq) = Self::gradient(x, &x_jacobi);
        self.s = grad.iter().map(|g| -*g).collect();
        self.prev_grad_norm_sq = norm_sq;
        x.copy_from_slice(&x_jacobi);
    }

    /// Berechnet Gradient und Verhältnis und merkt sich die neue Norm.
    pub fn advance(&mut self, x: &[T], x_jacobi: &[T]) -> (Vec<T>, f64) {
        let (grad, norm_sq) = Self::gradient(x, x_jacobi);
        let ratio = norm_sq / self.prev_grad_norm_sq.max(f64::MIN_POSITIVE);
        self.prev_grad_norm_sq = norm_sq;
        (grad, ratio)
    }

    /// Suchrichtung verwerfen, x bleibt.
    pub fn freeze(&mut self) {
        self.s.fill(T::default());
    }

    /// Suchrichtung verwerfen und den Jacobi-Schritt übernehmen.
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
                        *s_i = *s_i * *beta_ref - grad[i];
                        *x_i = v;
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
