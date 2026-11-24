use std::marker::PhantomData;

use crate::lcp_solver::NncgBlock;

use super::{BlockValue, LcpSolver};

#[derive(Debug, Clone, Default)]
pub struct ProjectedJacobi<T>(PhantomData<T>);

impl<T: BlockValue> LcpSolver<T> for ProjectedJacobi<T> {
    fn reset(&mut self, _len: usize) {}
    fn start(&mut self, x: &mut [T], x_jacobi: &[T]) -> f64 {
        let (_, norm_sq) = NncgBlock::gradient(x, x_jacobi);
        x.copy_from_slice(x_jacobi);
        norm_sq
    }
    fn step<F>(
        &mut self,
        x: &mut [T],
        x_jacobi: &[T],
        _grad: &[T],
        _beta: f64,
        frozen: bool,
        _accept: F,
    ) where
        F: Fn(usize, T) -> Option<T> + Sync,
    {
        if !frozen {
            x.copy_from_slice(x_jacobi);
        }
    }
}
