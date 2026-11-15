//! NNCG mit beta = clamp(ratio, 0, 1).
use super::{BlockValue, LcpSolver, NncgCore};

/// NNCG mit beta = clamp(ratio, 0, 1).
#[derive(Debug, Clone, Default)]
pub struct NncgClamp<T>(NncgCore<T>);

impl<T: BlockValue> LcpSolver<T> for NncgClamp<T> {
    fn reset(&mut self, len: usize) {
        self.0.reset(len);
    }
    fn start(&mut self, x: &mut [T], x_jacobi: Vec<T>) {
        self.0.start(x, x_jacobi);
    }
    fn step<F>(&mut self, x: &mut [T], x_jacobi: Vec<T>, frozen: bool, accept: F)
    where
        F: Fn(usize, T) -> Option<T> + Sync,
    {
        let (grad, ratio) = self.0.advance(x, &x_jacobi);
        if frozen {
            self.0.freeze();
            return;
        }
        self.0
            .extrapolate(x, &x_jacobi, &grad, ratio.clamp(0.0, 1.0), accept);
    }
}
