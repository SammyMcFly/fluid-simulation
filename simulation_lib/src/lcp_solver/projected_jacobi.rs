use std::marker::PhantomData;

use super::{BlockValue, LcpSolver};

#[derive(Debug, Clone, Default)]
pub struct ProjectedJacobi<T>(PhantomData<T>);

impl<T: BlockValue> LcpSolver<T> for ProjectedJacobi<T> {
    fn reset(&mut self, _len: usize) {}
    fn start(&mut self, x: &mut [T], x_jacobi: Vec<T>) {
        x.copy_from_slice(&x_jacobi);
    }
    fn step<F>(&mut self, x: &mut [T], x_jacobi: Vec<T>, frozen: bool, _accept: F)
    where
        F: Fn(usize, T) -> Option<T> + Sync,
    {
        if !frozen {
            x.copy_from_slice(&x_jacobi);
        }
    }
}
