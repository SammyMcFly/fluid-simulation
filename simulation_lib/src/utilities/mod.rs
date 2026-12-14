//! Utilities module
pub mod discretization;
pub mod sampling;
pub mod triangle_mesh;

use nalgebra::{Matrix3, Point3, UnitQuaternion, Vector3};
use num_traits::Zero;

use crate::iteration::fold_reduce;

/// Create a vector from location 'from' towards location 'towards'
#[inline]
pub fn vector(from: &Point3<f64>, towards: &Point3<f64>) -> Vector3<f64> {
    towards - from
}

#[inline]
pub fn ball_volume(radius: f64) -> f64 {
    4.0 / 3.0 * std::f64::consts::PI * radius.powi(3)
}

pub fn euler_deg_to_quaternion(euler_deg: [f64; 3]) -> UnitQuaternion<f64> {
    let [rx, ry, rz] = euler_deg.map(f64::to_radians);
    UnitQuaternion::from_euler_angles(rx, ry, rz)
}

pub fn fischer_burmeister(a: f64, b: f64) -> f64 {
    a + b - (a.powi(2) + b.powi(2)).sqrt()
}

pub fn mean_fischer_burmeister(a: &[f64], b: &[f64]) -> f64 {
    assert!(a.len() == b.len(), "a and b do not have the same length");
    let len = a.len() as f64;
    if len == 0. {
        return 0.;
    }
    let sum = fold_reduce!(
        ref [a, b],
        ref [],
        init = 0.,
        reduce = |a, b| a + b,
        |_i, a_i, b_i, sum| {
            sum += (*a_i + *b_i - (a_i.powi(2) + b_i.powi(2)).sqrt()).abs();
        }
    );
    sum / len
}

pub fn max_fischer_burmeister(a: &[f64], b: &[f64]) -> f64 {
    assert!(a.len() == b.len(), "a and b do not have the same length");
    fold_reduce!(
        ref [a, b],
        ref [],
        init = 0.,
        reduce = |a, b| a.max(b),
        |_i, a_i, b_i, previous_worst_fb| {
            let new_fb = (*a_i + *b_i - (a_i.powi(2) + b_i.powi(2)).sqrt()).abs();
            previous_worst_fb = new_fb.max(previous_worst_fb);
        }
    )
}

/// Mean |φ_FB| over the cells selected by `mask`. Returns 0 if no cell is selected.
pub fn masked_mean_fischer_burmeister(a: &[f64], b: &[f64], mask: &[bool]) -> f64 {
    assert!(a.len() == b.len() && a.len() == mask.len());
    let (sum, count) = a.iter().zip(b).zip(mask).filter(|(_, m)| **m).fold(
        (0.0, 0usize),
        |(s, c), ((a_i, b_i), _)| {
            (
                s + (a_i + b_i - (a_i * a_i + b_i * b_i).sqrt()).abs(),
                c + 1,
            )
        },
    );
    if count == 0 { 0.0 } else { sum / count as f64 }
}

pub fn filtered_mean_fischer_burmeister(
    a: &[f64],
    b: &[f64],
    filter: impl Fn(f64, f64) -> bool + Sync,
) -> f64 {
    assert_eq!(a.len(), b.len(), "a and b do not have the same length");
    let (sum, len) = fold_reduce!(
        ref [a, b],
        ref [],
        init = (0., 0.),
        reduce = |a, b| (a.0 + b.0, a.1 + b.1),
        |_i, a_i, b_i, sum_len| {
            if filter(*a_i, *b_i) {
                sum_len.0 += (*a_i + *b_i - (a_i.powi(2) + b_i.powi(2)).sqrt()).abs();
                sum_len.1 += 1.;
            }
        }
    );
    if len == 0. {
        return 0.;
    }
    sum / len
}

pub trait Outer {
    type OuterProductType;
    fn outer(&self, other: &Self) -> Self::OuterProductType;
}

impl<N: Copy + std::ops::Mul<N, Output = N> + Zero> Outer for Vector3<N> {
    type OuterProductType = Matrix3<N>;

    fn outer(&self, other: &Self) -> Self::OuterProductType {
        Matrix3::new(
            self[0] * other[0],
            self[0] * other[1],
            self[0] * other[2],
            self[1] * other[0],
            self[1] * other[1],
            self[1] * other[2],
            self[2] * other[0],
            self[2] * other[1],
            self[2] * other[2],
        )
    }
}
