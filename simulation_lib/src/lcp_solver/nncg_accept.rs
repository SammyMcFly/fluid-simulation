//! NNCG with beta = ratio. Accept beta > 1.
use crate::lcp_solver::NncgBlock;

use super::{BlockValue, LcpSolver};

/// NNCG with beta = ratio.
#[derive(Debug, Clone, Default)]
pub struct NncgAccept<T>(NncgBlock<T>);

impl<T: BlockValue> LcpSolver<T> for NncgAccept<T> {
    fn reset(&mut self, len: usize) {
        self.0.reset(len);
    }
    fn start(&mut self, x: &mut [T], x_jacobi: &[T]) -> f64 {
        self.0.start(x, x_jacobi)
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
        if frozen {
            self.0.freeze();
            return;
        }
        self.0.extrapolate(x, x_jacobi, grad, beta, accept);
    }
}
