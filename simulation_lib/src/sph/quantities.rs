//! Volume calculation module
use nalgebra::{Point3, Vector3};
#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};

use crate::iteration::{FeatureIterMut, zip_enumerate_mut};
use crate::neighbor_search::NeighborList;
use crate::sph::SystemParameters;
use crate::sph::boundary_handling::{BoundaryHandling, RequestMode};
use crate::sph::kernel::KernelFn;
use crate::utilities::vector;

/// Calculate and set volume for all positions at the current point in time
pub fn get_volume<K: KernelFn>(
    volume: &mut Vec<f64>,
    position_eval: &Vec<Point3<f64>>,
    neighboring_samples: &NeighborList,
    sample_positions: &Vec<Point3<f64>>,
    rest_volume: &Vec<f64>,
    boundary: &impl BoundaryHandling,
    params: &SystemParameters,
) {
    let rest_vol = params.rest_density_grid_spacing.powi(3); // TODO: support inhomogeneous rest volumes
    zip_enumerate_mut!(
        mut [volume],
        ref [
            position_eval = position_eval,
            f_neighbors = neighboring_samples,
            sample_positions = sample_positions,
            rest_volume = rest_volume,
            boundary = boundary,
        ],
        |id, id_volume| {
            let mut accu = 0.;
            // add volume for every neighbor
            for &f_neighbor in f_neighbors.get_neighbors(id) {
                let r_vec = vector(
                    &sample_positions[f_neighbor],
                    &position_eval[id],
                );
                accu += rest_volume[f_neighbor]
                    * K::kernel_function(
                        &r_vec,
                        params.kernel_support_radius,
                    );
            }
            // add volume contribution from boundary
            for b in boundary.iter() {
                for &b_neighbor in b.get_neighbors(id, RequestMode::Normal) {
                    let r_vec = vector(
                        b.neighbor_position(b_neighbor),
                        &position_eval[id],
                    );
                    accu += b.neighbor_volume(b_neighbor)
                        * K::kernel_function(
                            &r_vec,
                            params.kernel_support_radius,
                        );
                }
            }
            *id_volume = rest_vol / accu;
        }
    );
}

/// Calculate and set speed for all positions at the current point in time
#[allow(clippy::too_many_arguments)]
pub fn get_speed<K: KernelFn>(
    speed: &mut Vec<f64>,
    position_eval: &Vec<Point3<f64>>,
    neighboring_samples: &NeighborList,
    sample_positions: &Vec<Point3<f64>>,
    sample_velocities: &Vec<Vector3<f64>>,
    sample_volumes: &Vec<f64>,
    boundary: &impl BoundaryHandling,
    params: &SystemParameters,
) {
    zip_enumerate_mut!(
        mut [speed],
        ref [
            pos_now_eval = position_eval,
            f_neighbors = neighboring_samples,
            sample_positions = sample_positions,
            sample_velocities = sample_velocities,
            sample_volumes = sample_volumes,
            boundary = boundary,
            params = params,
        ],
        |id, id_speed| {
            let mut accu = Vector3::zeros();
            // add velocity for every neighbor
            for &f_neighbor in f_neighbors.get_neighbors(id) {
                let r_vec = vector(
                    &pos_now_eval[id],
                    &sample_positions[f_neighbor],
                );
                accu += sample_velocities[f_neighbor]
                    * sample_volumes[f_neighbor]
                    * K::kernel_function(
                        &r_vec,
                        params.kernel_support_radius,
                    );
            }
            // add contribution from boundary
            for b in boundary.iter() {
                for &b_neighbor in b.get_neighbors(id, RequestMode::Normal) {
                    let r_vec = vector(
                        &pos_now_eval[id],
                        b.neighbor_position(b_neighbor),
                    );
                    accu += *b.neighbor_velocity(b_neighbor)
                        * b.neighbor_volume(b_neighbor)
                        * K::kernel_function(
                            &r_vec,
                            params.kernel_support_radius,
                        );
                }
            }
            *id_speed = accu.norm();
        }
    );
}

/// Calculate and set density for all positions at the current point in time
pub fn get_density<K: KernelFn>(
    density: &mut Vec<f64>,
    position_eval: &Vec<Point3<f64>>,
    neighboring_samples: &NeighborList,
    sample_positions: &Vec<Point3<f64>>,
    sample_masses: &Vec<f64>,
    // boundary: &impl BoundaryHandling,
    params: &SystemParameters,
) {
    zip_enumerate_mut!(
        mut [density],
        ref [
            position_eval = position_eval,
            f_neighbors = neighboring_samples,
            sample_positions = sample_positions,
            sample_masses = sample_masses,
            // boundary = boundary,
            params = params,
        ],
        |id, id_density| {
            let mut accu = 0.;
            // add volume for every neighbor
            for &f_neighbor in f_neighbors.get_neighbors(id) {
                let r_vec = vector(
                    &position_eval[id],
                    &sample_positions[f_neighbor],
                );
                accu += sample_masses[f_neighbor]
                    * K::kernel_function(
                        &r_vec,
                        params.kernel_support_radius,
                    );
            }
            // // add contribution from boundary
            // for &b_neighbor in boundary.get_neighbors(id) {
            //     let r_vec = vector(
            //         &position_eval[id],
            //         boundary.pos_now(b_neighbor),
            //     );
            //     accu += *boundary.density(b_neighbor)
            //         *boundary.volume(b_neighbor)
            //         * K::kernel_function(
            //             &r_vec,
            //             params.kernel_support_radius,
            //         );
            // }
            *id_density = accu;
        }
    );
}

/// Calculate and set density for all positions at the current point in time
pub fn get_density_error<K: KernelFn>(
    density_err: &mut [f64],
    position_eval: &[Point3<f64>],
    neighboring_samples: &NeighborList,
    sample_positions: &[Point3<f64>],
    sample_volumes: &[f64],
    rest_volume: &[f64],
    // boundary: &impl BoundaryHandling,
    params: &SystemParameters,
) {
    zip_enumerate_mut!(
        mut [density_err],
        ref [
            position_eval = position_eval,
            f_neighbors = neighboring_samples,
            sample_positions = sample_positions,
            sample_volumes = sample_volumes,
            // boundary = boundary,
            params = params,
        ],
        |id, id_density_err| {
            let mut accu = 0.;
            // add volume for every neighbor
            for &f_neighbor in f_neighbors.get_neighbors(id) {
                let r_vec = vector(
                    &position_eval[id],
                    &sample_positions[f_neighbor],
                );
                let err = if sample_volumes[f_neighbor] < rest_volume[f_neighbor] {
                    rest_volume[f_neighbor] / sample_volumes[f_neighbor] - 1.
                } else {
                    continue;
                };
                accu += err
                    * sample_volumes[f_neighbor]
                    * K::kernel_function(
                        &r_vec,
                        params.kernel_support_radius,
                    );
            }
            // // add contribution from boundary
            // for &b_neighbor in boundary.get_neighbors(id) {
            //     let r_vec = vector(
            //         &position_eval[id],
            //         boundary.pos_now(b_neighbor),
            //     );
            //     accu += *boundary.density(b_neighbor)
            //         *boundary.volume(b_neighbor)
            //         * K::kernel_function(
            //             &r_vec,
            //             params.kernel_support_radius,
            //         );
            // }
            *id_density_err = 100. * accu;
        }
    );
}

/// Calculate and set speed for all positions at the current point in time
pub fn get_pressure<K: KernelFn>(
    pressure: &mut Vec<f64>,
    position_eval: &Vec<Point3<f64>>,
    neighboring_samples: &NeighborList,
    sample_positions: &Vec<Point3<f64>>,
    sample_volumes: &Vec<f64>,
    sample_pressure: &Vec<f64>,
    // boundary: &impl BoundaryHandling,
    params: &SystemParameters,
) {
    zip_enumerate_mut!(
        mut [pressure],
        ref [
            pos_now_eval = position_eval,
            f_neighbors = neighboring_samples,
            sample_positions = sample_positions,
            sample_volumes = sample_volumes,
            sample_pressure = sample_pressure,
            // boundary = boundary,
            params = params,
        ],
        |id, id_pressure| {
            let mut accu = 0.;
            // add velocity for every neighbor
            for &f_neighbor in f_neighbors.get_neighbors(id) {
                let r_vec = vector(
                    &pos_now_eval[id],
                    &sample_positions[f_neighbor],
                );
                accu += sample_pressure[f_neighbor]
                    * sample_volumes[f_neighbor]
                    * K::kernel_function(
                        &r_vec,
                        params.kernel_support_radius,
                    );
            }
            // // add contribution from boundary
            // for &b_neighbor in boundary.get_neighbors(id) {
            //     let r_vec = vector(
            //         &pos_now_eval[id],
            //         boundary.pos_now(b_neighbor),
            //     );
            //     accu += *boundary.vel_now(b_neighbor)
            //         * *boundary.volume(b_neighbor)
            //         * K::kernel_function(
            //             &r_vec,
            //             params.kernel_support_radius,
            //         );
            // }
            *id_pressure = accu;
        }
    );
}

/// Calculate and set speed for all positions at the current point in time
#[allow(clippy::too_many_arguments)]
pub fn get_kinetic_energy<K: KernelFn>(
    kinetic_energy: &mut Vec<f64>,
    position_eval: &Vec<Point3<f64>>,
    neighboring_samples: &NeighborList,
    sample_positions: &Vec<Point3<f64>>,
    sample_velocities: &Vec<Vector3<f64>>,
    sample_volumes: &Vec<f64>,
    sample_masses: &Vec<f64>,
    // boundary: &impl BoundaryHandling,
    params: &SystemParameters,
) {
    zip_enumerate_mut!(
        mut [kinetic_energy],
        ref [
            pos_now_eval = position_eval,
            f_neighbors = neighboring_samples,
            sample_positions = sample_positions,
            sample_velocities = sample_velocities,
            sample_volumes = sample_volumes,
            sample_masses = sample_masses,
            // boundary = boundary,
            params = params,
        ],
        |id, id_kinetic_energy| {
            let mut accu = 0.;
            // add velocity for every neighbor
            for &f_neighbor in f_neighbors.get_neighbors(id) {
                let r_vec = vector(
                    &pos_now_eval[id],
                    &sample_positions[f_neighbor],
                );
                accu += 0.5 * sample_masses[f_neighbor]
                    * sample_velocities[f_neighbor].norm_squared()
                    * sample_volumes[f_neighbor]
                    * K::kernel_function(
                        &r_vec,
                        params.kernel_support_radius,
                    );
            }
            // // add contribution from boundary
            // for &b_neighbor in boundary.get_neighbors(id) {
            //     let r_vec = vector(
            //         &pos_now_eval[id],
            //         boundary.pos_now(b_neighbor),
            //     );
            //     accu += 0.5 * boundary.density(b_neighbor)
            //         * boundary.vel_now(b_neighbor).norm_squared()
            //         * boundary.volume(b_neighbor).powi(2)
            //         * K::kernel_function(
            //                 &r_vec,
            //             params.kernel_support_radius,
            //         );
            // }
            *id_kinetic_energy = accu;
        }
    );
}

/// Calculate and set minimum signed distance to the closest boundary that
/// disposes over a signed distance field for all positions at the current
/// point in time. Boundary objects without one (`sdf_query() == None`) are
/// skipped instead of panicking.
#[allow(clippy::too_many_arguments)]
pub fn get_signed_distance_to_closest_boundary(
    signed_distance: &mut [f64],
    position_eval: &[Point3<f64>],
    boundary: &impl BoundaryHandling,
) {
    signed_distance
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, id_sd)| {
            let mut min_sd: f64 = 10.;
            for b in boundary.iter() {
                if let Some(sdf) = b.sdf_query()
                    && let Ok(sd_to_b) = sdf.signed_distance_at(&position_eval[id])
                {
                    min_sd = min_sd.min(sd_to_b);
                }
            }
            *id_sd = min_sd;
        });
}

/// Calculate and set signed distance gradient norm regarding the closest
/// SDF-capable boundary for all positions at the current point in time.
/// Boundary objects without an SDF are skipped instead of panicking.
#[allow(clippy::too_many_arguments)]
pub fn get_signed_distance_gradient_norm(
    sd_gradient_norm: &mut [f64],
    position_eval: &[Point3<f64>],
    boundary: &impl BoundaryHandling,
) {
    sd_gradient_norm
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, id_sdgn)| {
            let mut min_sd: f64 = 10.;
            let mut sdgn: f64 = 0.;
            for b in boundary.iter() {
                let Some(sdf) = b.sdf_query() else {
                    continue;
                };
                let Ok(sd_to_b) = sdf.signed_distance_at(&position_eval[id]) else {
                    continue;
                };
                if sd_to_b < min_sd {
                    min_sd = sd_to_b;
                    sdgn = sdf
                        .signed_distance_gradient_at(&position_eval[id])
                        .map(|s| s.norm())
                        .unwrap_or(sdgn);
                }
            }
            *id_sdgn = sdgn;
        });
}

/// Degenerate-gradient norm below which the gradient's *direction* is
/// considered undefined. Matches the threshold under which
/// `volume_map_boundary` refuses to use an SDF gradient entirely
/// (`DiscardReason::SdfGradientDegenerate`); the direction quantities
/// yield NaN in exactly that regime instead of an arbitrary angle.
const SDGRADIENT_DEGENERATE_NORM: f64 = 1e-6;

/// Polar angle (inclination from the world z axis, in radians) of the
/// signed distance gradient direction. NaN if the gradient is degenerate
/// (norm below [`SDGRADIENT_DEGENERATE_NORM`]).
fn signed_distance_gradient_polar_angle(gradient: Vector3<f64>) -> f64 {
    let norm = gradient.norm();
    if norm < SDGRADIENT_DEGENERATE_NORM {
        f64::NAN
    } else {
        (gradient.z / norm).clamp(-1., 1.).acos()
    }
}

/// Azimuth angle (around the world z axis, in radians, in `[0, 2π)`) of
/// the signed distance gradient direction. NaN if the gradient is
/// degenerate (norm below [`SDGRADIENT_DEGENERATE_NORM`]).
fn signed_distance_gradient_azimuth_angle(gradient: Vector3<f64>) -> f64 {
    if gradient.norm() < SDGRADIENT_DEGENERATE_NORM {
        f64::NAN
    } else {
        gradient
            .y
            .atan2(gradient.x)
            .rem_euclid(2.0 * std::f64::consts::PI)
    }
}

/// Calculate and set the polar angle (inclination from the world z axis,
/// in radians) of the signed distance gradient direction regarding the
/// closest SDF-capable boundary for all positions at the current point in
/// time. Boundary objects without an SDF are skipped instead of panicking.
pub fn get_signed_distance_gradient_polar(
    sd_gradient_polar: &mut [f64],
    position_eval: &[Point3<f64>],
    boundary: &impl BoundaryHandling,
) {
    sd_gradient_polar
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, id_sdgp)| {
            let mut min_sd: f64 = 10.;
            let mut sdgp: f64 = 0.;
            for b in boundary.iter() {
                let Some(sdf) = b.sdf_query() else {
                    continue;
                };
                let Ok(sd_to_b) = sdf.signed_distance_at(&position_eval[id]) else {
                    continue;
                };
                if sd_to_b < min_sd {
                    min_sd = sd_to_b;
                    sdgp = sdf
                        .signed_distance_gradient_at(&position_eval[id])
                        .map(signed_distance_gradient_polar_angle)
                        .unwrap_or(sdgp);
                }
            }
            *id_sdgp = sdgp;
        });
}

/// Calculate and set the azimuth angle (around the world z axis, in
/// radians) of the signed distance gradient direction regarding the
/// closest SDF-capable boundary for all positions at the current point in
/// time. Boundary objects without an SDF are skipped instead of panicking.
pub fn get_signed_distance_gradient_azimuth(
    sd_gradient_azimuth: &mut [f64],
    position_eval: &[Point3<f64>],
    boundary: &impl BoundaryHandling,
) {
    sd_gradient_azimuth
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, id_sdgaz)| {
            let mut min_sd: f64 = 10.;
            let mut sdgaz: f64 = 0.;
            for b in boundary.iter() {
                let Some(sdf) = b.sdf_query() else {
                    continue;
                };
                let Ok(sd_to_b) = sdf.signed_distance_at(&position_eval[id]) else {
                    continue;
                };
                if sd_to_b < min_sd {
                    min_sd = sd_to_b;
                    sdgaz = sdf
                        .signed_distance_gradient_at(&position_eval[id])
                        .map(signed_distance_gradient_azimuth_angle)
                        .unwrap_or(sdgaz);
                }
            }
            *id_sdgaz = sdgaz;
        });
}

/// Calculate and set boundary volume contribution
/// for all positions at the current point in time
#[allow(clippy::too_many_arguments)]
pub fn get_boundary_volume_contribution<K: KernelFn>(
    volume_contribution: &mut [f64],
    position_eval: &[Point3<f64>],
    boundary: &impl BoundaryHandling,
    params: &SystemParameters,
) {
    volume_contribution
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, id_vc)| {
            let mut accu = 0.;
            // add volume contribution from boundary
            for b in boundary.iter() {
                for &b_neighbor in b.get_neighbors(id, RequestMode::Normal) {
                    let r_vec = vector(b.neighbor_position(b_neighbor), &position_eval[id]);
                    accu += b.neighbor_volume(b_neighbor)
                        * K::kernel_function(&r_vec, params.kernel_support_radius);
                }
            }
            *id_vc = accu;
        });
}

/// Calculate and set the rigid-body intersection volume density for all
/// positions at the current point in time. Without the contact-diagnostics
/// capability the positions fill `f64::NAN` — invariant defense; the
/// quantity is not offered by the UI.
#[allow(clippy::too_many_arguments)]
pub fn get_rigid_body_intersection_volume_density(
    intersec_vol_density: &mut [f64],
    position_eval: &[Point3<f64>],
    boundary: &impl BoundaryHandling,
) {
    intersec_vol_density
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, id_vd)| {
            *id_vd = boundary
                .contact_inspection()
                .map(|c| c.get_intersection_volume_density_at(&position_eval[id]))
                .unwrap_or(f64::NAN);
        });
}

/// Calculate and set the contact-cell pressure for all positions at the
/// current point in time. Without the contact-diagnostics capability the
/// positions fill `f64::NAN` — invariant defense; the quantity is not
/// offered by the UI.
#[allow(clippy::too_many_arguments)]
pub fn get_contact_cell_pressure(
    intersec_vol_density: &mut [f64],
    position_eval: &[Point3<f64>],
    boundary: &impl BoundaryHandling,
) {
    intersec_vol_density
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, id_vd)| {
            *id_vd = boundary
                .contact_inspection()
                .map(|c| c.get_contact_cell_pressure_at(&position_eval[id]))
                .unwrap_or(f64::NAN);
        });
}

/// Calculate and set the contact-cell friction magnitude for all positions
/// at the current point in time. Without the contact-diagnostics
/// capability the positions fill `f64::NAN` — invariant defense; the
/// quantity is not offered by the UI.
#[allow(clippy::too_many_arguments)]
pub fn get_contact_cell_friction_norm(
    intersec_vol_density: &mut [f64],
    position_eval: &[Point3<f64>],
    boundary: &impl BoundaryHandling,
) {
    intersec_vol_density
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, id_vd)| {
            *id_vd = boundary
                .contact_inspection()
                .map(|c| c.get_contact_cell_friction_norm_at(&position_eval[id]))
                .unwrap_or(f64::NAN);
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iteration::FeatureIter;
    use crate::neighbor_search::{NeighborSearch, SpatialHashing};
    use crate::sph::GravityMode;
    use crate::sph::boundary_handling::{
        Boundary, BoundaryConstructionError, ForceOntoBoundary, SignedDistanceQueryable,
        VolumeMapBoundary,
    };
    use crate::sph::kernel::CubicBSpline3D;
    use crate::sph::setup::input::StaticBoundaryDef;
    use crate::utilities::discretization::EvaluationError;
    use crate::utilities::triangle_mesh::MeshContainer;

    // ─── Fixtures / helpers ─────────────────────────────────────────────

    fn make_params(kernel_support_radius: f64, rest_density_grid_spacing: f64) -> SystemParameters {
        #[cfg(not(feature = "cfl_time_step"))]
        {
            SystemParameters::new(
                0.001,
                rest_density_grid_spacing,
                kernel_support_radius,
                -1e9,
                4.0,
                0.0,
                0.0,
                1.0,
                GravityMode::default(),
            )
        }
        #[cfg(feature = "cfl_time_step")]
        {
            SystemParameters::new(
                0.01,
                0.4,
                0.4,
                rest_density_grid_spacing,
                kernel_support_radius,
                4.0,
                -1e9,
                0.0,
                0.0,
                1.0,
                GravityMode::default(),
            )
        }
    }

    /// A `BoundaryHandling` instance with zero boundaries — used to isolate
    /// the pure fluid-fluid contribution in every test below. Populating a
    /// real boundary with actual samples (via `find_boundary_samples`) is
    /// out of scope here and is covered by `volume_map_boundary`'s own test
    /// suite; what's verified here is only that the boundary-iteration code
    /// path is correctly wired and contributes exactly zero when empty.
    fn empty_boundary() -> VolumeMapBoundary {
        VolumeMapBoundary::default()
    }

    fn build_neighbor_list(
        eval_positions: &[Point3<f64>],
        sample_positions: &[Point3<f64>],
        support_radius: f64,
    ) -> NeighborList {
        let mut ns = SpatialHashing::new(support_radius);
        let mut neighbor_list = NeighborList::new(eval_positions.len());
        ns.rebuild_neighbor_list(
            support_radius,
            eval_positions,
            sample_positions,
            &mut neighbor_list,
        );
        neighbor_list
    }

    /// `kernel_function` is radially symmetric, so the argument order of
    /// the difference vector doesn't matter — this sidesteps depending on
    /// `crate::utilities::vector`'s exact sign convention.
    fn kernel_weight(a: &Point3<f64>, b: &Point3<f64>, h: f64) -> f64 {
        CubicBSpline3D::kernel_function(&(a - b), h)
    }

    /// Builds a cubic lattice of points at spacing `dx`, covering
    /// `[-radius, radius]` along every axis (inclusive), centered at the
    /// origin — used for the "recovers rest density" sanity checks below.
    fn cubic_lattice(radius: f64, dx: f64) -> Vec<Point3<f64>> {
        let steps = (radius / dx).round() as i64;
        let mut points = Vec::new();
        for ix in -steps..=steps {
            for iy in -steps..=steps {
                for iz in -steps..=steps {
                    points.push(Point3::new(ix as f64 * dx, iy as f64 * dx, iz as f64 * dx));
                }
            }
        }
        points
    }

    // ─── get_volume ───────────────────────────────────────────────────────

    #[test]
    fn get_volume_matches_manual_formula_for_a_small_cluster() {
        let h = 1.0;
        let dx = 0.3;
        let params = make_params(h, dx);
        let boundary = empty_boundary();

        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.3, 0.0, 0.0),
            Point3::new(0.0, 0.3, 0.0),
        ];
        let rest_volumes = vec![dx.powi(3), dx.powi(3), dx.powi(3)];
        let neighbor_list = build_neighbor_list(&positions, &positions, h);

        let mut volume = vec![0.0; positions.len()];
        get_volume::<CubicBSpline3D>(
            &mut volume,
            &positions,
            &neighbor_list,
            &positions,
            &rest_volumes,
            &boundary,
            &params,
        );

        for id in 0..positions.len() {
            let accu: f64 = neighbor_list
                .get_neighbors(id)
                .iter()
                .map(|&j| rest_volumes[j] * kernel_weight(&positions[j], &positions[id], h))
                .sum();
            let expected = rest_volumes[0] / accu;
            assert!(
                (volume[id] - expected).abs() < 1e-9,
                "id={id}: expected {expected}, got {}",
                volume[id]
            );
        }
    }

    #[test]
    fn get_volume_of_a_completely_isolated_particle_is_infinite() {
        // Documents a real edge case: with zero neighbor contributions, the
        // denominator `accu` is exactly 0.0, so the division produces
        // `+inf` rather than a well-defined volume. This is the actual,
        // current behavior — flagged here explicitly rather than silently
        // relied upon.
        let h = 0.1;
        let dx = 0.05;
        let params = make_params(h, dx);
        let boundary = empty_boundary();

        let eval_positions = vec![Point3::new(0.0, 0.0, 0.0)];
        let sample_positions = vec![Point3::new(1000.0, 1000.0, 1000.0)];
        let rest_volumes = vec![dx.powi(3)];
        let neighbor_list = build_neighbor_list(&eval_positions, &sample_positions, h);
        assert!(neighbor_list.get_neighbors(0).is_empty());

        let mut volume = vec![0.0];
        get_volume::<CubicBSpline3D>(
            &mut volume,
            &eval_positions,
            &neighbor_list,
            &sample_positions,
            &rest_volumes,
            &boundary,
            &params,
        );

        assert!(volume[0].is_infinite());
    }

    #[test]
    fn get_volume_supports_evaluation_at_points_distinct_from_the_samples() {
        // Mirrors real usage from `System::get_quantity_at_positions`:
        // `position_eval` can be an arbitrary query point set, entirely
        // distinct from `sample_positions`.
        let h = 1.0;
        let dx = 0.3;
        let params = make_params(h, dx);
        let boundary = empty_boundary();

        let sample_positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.3, 0.0, 0.0)];
        let eval_positions = vec![Point3::new(0.15, 0.0, 0.0)];

        let rest_volumes = vec![dx.powi(3), dx.powi(3)];
        let neighbor_list = build_neighbor_list(&eval_positions, &sample_positions, h);
        assert!(!neighbor_list.get_neighbors(0).is_empty());

        let mut volume = vec![0.0];
        get_volume::<CubicBSpline3D>(
            &mut volume,
            &eval_positions,
            &neighbor_list,
            &sample_positions,
            &rest_volumes,
            &boundary,
            &params,
        );

        let accu: f64 = neighbor_list
            .get_neighbors(0)
            .iter()
            .map(|&j| rest_volumes[j] * kernel_weight(&sample_positions[j], &eval_positions[0], h))
            .sum();
        assert!((volume[0] - rest_volumes[0] / accu).abs() < 1e-9);
    }

    #[test]
    fn get_volume_on_empty_input_does_not_panic() {
        let params = make_params(1.0, 0.3);
        let boundary = empty_boundary();
        let positions: Vec<Point3<f64>> = Vec::new();
        let rest_volumes = Vec::new();
        let neighbor_list = build_neighbor_list(&positions, &positions, 1.0);
        let mut volume: Vec<f64> = Vec::new();

        get_volume::<CubicBSpline3D>(
            &mut volume,
            &positions,
            &neighbor_list,
            &positions,
            &rest_volumes,
            &boundary,
            &params,
        );

        assert!(volume.is_empty());
    }

    // ─── Physical sanity check: rest-spacing lattice recovers rest values ──

    #[test]
    fn get_density_of_a_uniform_lattice_at_rest_spacing_approximates_rest_density() {
        // The defining physical contract of the SPH density estimator: for
        // a fluid sampled at its own rest spacing, evaluating density at
        // the center of a sufficiently large, densely packed neighborhood
        // should recover something close to the nominal rest density.
        let h = 0.2;
        let dx: f64 = 0.05; // h / dx == 4
        let rest_density = 1000.0;
        let rest_volume = dx.powi(3);
        let mass = rest_density * rest_volume;

        let positions = cubic_lattice(h, dx);
        let masses = vec![mass; positions.len()];
        let params = make_params(h, dx);

        let eval_positions = vec![Point3::origin()];
        let neighbor_list = build_neighbor_list(&eval_positions, &positions, h);

        let mut density = vec![0.0];
        get_density::<CubicBSpline3D>(
            &mut density,
            &eval_positions,
            &neighbor_list,
            &positions,
            &masses,
            &params,
        );

        let relative_error = (density[0] - rest_density).abs() / rest_density;
        assert!(
            relative_error < 0.15,
            "density estimate {} deviates from rest density {rest_density} by {:.1}%",
            density[0],
            relative_error * 100.0
        );
    }

    #[test]
    fn get_volume_of_a_uniform_lattice_at_rest_spacing_approximates_rest_volume() {
        // Analogous sanity check via the SPH partition-of-unity property
        // (Σ_j V_j W_ij ≈ 1 for a densely, evenly sampled neighborhood).
        let h = 0.2;
        let dx = 0.05;
        let params = make_params(h, dx);
        let boundary = empty_boundary();

        let positions = cubic_lattice(h, dx);
        let eval_positions = vec![Point3::origin()];
        // `rest_volume` is indexed by *sample* id inside the neighbor sum
        // (and by eval id in the final quotient), so it must carry one
        // entry per lattice sample -- not one per eval point.
        let rest_volumes = vec![dx.powi(3); positions.len()];
        let neighbor_list = build_neighbor_list(&eval_positions, &positions, h);

        let mut volume = vec![0.0];
        get_volume::<CubicBSpline3D>(
            &mut volume,
            &eval_positions,
            &neighbor_list,
            &positions,
            &rest_volumes,
            &boundary,
            &params,
        );

        let rest_volume = dx.powi(3);
        let relative_error = (volume[0] - rest_volume).abs() / rest_volume;
        assert!(
            relative_error < 0.15,
            "volume estimate {} deviates from rest volume {rest_volume} by {:.1}%",
            volume[0],
            relative_error * 100.0
        );
    }

    // ─── get_speed ──────────────────────────────────────────────────────

    #[test]
    fn get_speed_matches_manual_formula() {
        let h = 1.0;
        let params = make_params(h, 0.3);
        let boundary = empty_boundary();

        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.4, 0.0, 0.0),
            Point3::new(0.0, 0.4, 0.0),
        ];
        let velocities = vec![
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 2.0, 0.0),
            Vector3::new(0.0, 0.0, 3.0),
        ];
        let volumes = vec![0.02, 0.03, 0.025];
        let neighbor_list = build_neighbor_list(&positions, &positions, h);

        let mut speed = vec![0.0; positions.len()];
        get_speed::<CubicBSpline3D>(
            &mut speed,
            &positions,
            &neighbor_list,
            &positions,
            &velocities,
            &volumes,
            &boundary,
            &params,
        );

        for id in 0..positions.len() {
            let accu: Vector3<f64> = neighbor_list
                .get_neighbors(id)
                .iter()
                .map(|&j| {
                    velocities[j] * volumes[j] * kernel_weight(&positions[id], &positions[j], h)
                })
                .fold(Vector3::zeros(), |acc, v| acc + v);
            assert!((speed[id] - accu.norm()).abs() < 1e-9, "id={id}");
        }
    }

    // ─── get_density_error ──────────────────────────────────────────────

    #[test]
    fn get_density_error_ignores_neighbors_at_or_above_rest_volume() {
        let h = 1.0;
        let dx = 0.3;
        let params = make_params(h, dx);
        let rest_volume = dx.powi(3);

        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.2, 0.0, 0.0),
            Point3::new(0.0, 0.2, 0.0),
        ];
        let volumes = vec![rest_volume, rest_volume * 1.5, rest_volume * 0.5];
        let rest_volumes = vec![dx.powi(3), dx.powi(3), dx.powi(3)];
        let neighbor_list = build_neighbor_list(&positions, &positions, h);

        let mut density_err = vec![0.0; positions.len()];
        get_density_error::<CubicBSpline3D>(
            &mut density_err,
            &positions,
            &neighbor_list,
            &positions,
            &volumes,
            &rest_volumes,
            &params,
        );

        let mut expected = 0.0;
        for &j in neighbor_list.get_neighbors(0) {
            if volumes[j] < rest_volume {
                let err = rest_volume / volumes[j] - 1.0;
                expected += err * volumes[j] * kernel_weight(&positions[0], &positions[j], h);
            }
        }
        expected *= 100.0;

        assert!((density_err[0] - expected).abs() < 1e-9);
    }

    // ─── get_pressure ───────────────────────────────────────────────────

    #[test]
    fn get_pressure_matches_manual_formula() {
        let h = 1.0;
        let params = make_params(h, 0.3);

        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.3, 0.0, 0.0),
            Point3::new(0.0, 0.3, 0.0),
        ];
        let volumes = vec![0.02, 0.025, 0.03];
        let pressures = vec![100.0, 200.0, 50.0];
        let neighbor_list = build_neighbor_list(&positions, &positions, h);

        let mut pressure = vec![0.0; positions.len()];
        get_pressure::<CubicBSpline3D>(
            &mut pressure,
            &positions,
            &neighbor_list,
            &positions,
            &volumes,
            &pressures,
            &params,
        );

        for id in 0..positions.len() {
            let expected: f64 = neighbor_list
                .get_neighbors(id)
                .iter()
                .map(|&j| {
                    pressures[j] * volumes[j] * kernel_weight(&positions[id], &positions[j], h)
                })
                .sum();
            assert!((pressure[id] - expected).abs() < 1e-9, "id={id}");
        }
    }

    // ─── get_kinetic_energy ─────────────────────────────────────────────

    #[test]
    fn get_kinetic_energy_matches_manual_formula() {
        let h = 1.0;
        let params = make_params(h, 0.3);

        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.3, 0.0, 0.0),
            Point3::new(0.0, 0.3, 0.0),
        ];
        let velocities = vec![
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 2.0, 0.0),
            Vector3::new(1.0, 1.0, 0.0),
        ];
        let volumes = vec![0.02, 0.025, 0.03];
        let masses = vec![0.5, 0.6, 0.7];
        let neighbor_list = build_neighbor_list(&positions, &positions, h);

        let mut kinetic_energy = vec![0.0; positions.len()];
        get_kinetic_energy::<CubicBSpline3D>(
            &mut kinetic_energy,
            &positions,
            &neighbor_list,
            &positions,
            &velocities,
            &volumes,
            &masses,
            &params,
        );

        for id in 0..positions.len() {
            let expected: f64 = neighbor_list
                .get_neighbors(id)
                .iter()
                .map(|&j| {
                    0.5 * masses[j]
                        * velocities[j].norm_squared()
                        * volumes[j]
                        * kernel_weight(&positions[id], &positions[j], h)
                })
                .sum();
            assert!((kinetic_energy[id] - expected).abs() < 1e-9, "id={id}");
        }
    }

    // ─── Mock boundary: SDF probes for the gradient quantities ──────────
    //
    // The signed-distance-gradient quantities only consume two bits of
    // the boundary stack: iteration (`BoundaryHandling::iter`) and the
    // per-object SDF probes (`Boundary::sdf_query`). Everything else is
    // unreachable from these tests and therefore `unimplemented!` — the
    // same mock shape as in `acceleration::helpers`' and
    // `monolithic_lcpsph`'s test suites.

    /// Field shapes the gradient quantities have to distinguish.
    #[derive(Clone)]
    enum MockSdf {
        /// Analytic sphere SDF: sd = |p - center| - radius, gradient =
        /// unit vector from the center to p. Exact, so angle assertions
        /// can be derived from the geometry by hand.
        Sphere { center: Point3<f64>, radius: f64 },
        /// Valid signed distance, degenerate zero gradient -> the
        /// direction quantities must yield NaN.
        ZeroGradient { signed_distance: f64 },
        /// Valid signed distance, gradient evaluation fails -> the
        /// quantities keep the previous value (`unwrap_or`), analog to
        /// `get_signed_distance_gradient_norm`.
        FailingGradient { signed_distance: f64 },
    }

    impl SignedDistanceQueryable for MockSdf {
        fn signed_distance_at(&self, position: &Point3<f64>) -> Result<f64, EvaluationError> {
            match self {
                Self::Sphere { center, radius } => Ok((position - center).norm() - radius),
                Self::ZeroGradient { signed_distance }
                | Self::FailingGradient { signed_distance } => Ok(*signed_distance),
            }
        }

        fn signed_distance_gradient_at(
            &self,
            position: &Point3<f64>,
        ) -> Result<Vector3<f64>, EvaluationError> {
            match self {
                Self::Sphere { center, .. } => {
                    let offset = position - center;
                    Ok(offset / offset.norm())
                }
                Self::ZeroGradient { .. } => Ok(Vector3::zeros()),
                Self::FailingGradient { .. } => Err(EvaluationError::OutOfBounds),
            }
        }
    }

    #[derive(Clone)]
    struct MockSdfBoundaryObject {
        /// `None` => SDF-less boundary object: must be skipped by the
        /// gradient quantities without panicking.
        sdf: Option<MockSdf>,
    }

    impl Boundary for MockSdfBoundaryObject {
        fn center_of_mass(&self) -> Option<Point3<f64>> {
            None
        }
        fn mass(&self) -> Option<f64> {
            unimplemented!("not exercised by gradient-quantity tests")
        }
        fn inv_inertia_world(&self) -> Option<nalgebra::Matrix3<f64>> {
            unimplemented!("not exercised by gradient-quantity tests")
        }
        fn body_velocity_at(&self, _position: &Point3<f64>) -> Vector3<f64> {
            unimplemented!("not exercised by gradient-quantity tests")
        }
        fn calculate_predicted_velocities(&mut self, _time_increment: f64) {
            unimplemented!("not exercised by gradient-quantity tests")
        }
        fn predicted_velocity(&self) -> Vector3<f64> {
            unimplemented!("not exercised by gradient-quantity tests")
        }
        fn predicted_angular_velocity(&self) -> Vector3<f64> {
            unimplemented!("not exercised by gradient-quantity tests")
        }
        fn add_force(&mut self, _force: &ForceOntoBoundary) {}
        fn add_extra_force(&mut self, _force: &ForceOntoBoundary) {}
        fn reset_extra_force(&mut self) {}
        fn max_surface_speed(&self) -> f64 {
            unimplemented!("not exercised by gradient-quantity tests")
        }
        fn get_neighbors(&self, _id: usize, _mode: RequestMode) -> &[usize] {
            &[]
        }
        fn neighbor_position(&self, _id: usize) -> &Point3<f64> {
            unimplemented!("not exercised by gradient-quantity tests")
        }
        fn neighbor_velocity(&self, _id: usize) -> &Vector3<f64> {
            unimplemented!("not exercised by gradient-quantity tests")
        }
        fn neighbor_volume(&self, _id: usize) -> f64 {
            unimplemented!("not exercised by gradient-quantity tests")
        }
        fn neighbor_contribution_gradients(&self, _id: usize) -> &[Vector3<f64>] {
            unimplemented!("not exercised by gradient-quantity tests")
        }
        fn sdf_query(&self) -> Option<&dyn SignedDistanceQueryable> {
            self.sdf
                .as_ref()
                .map(|sdf| sdf as &dyn SignedDistanceQueryable)
        }
    }

    #[derive(Clone, Default)]
    struct MockSdfBoundary {
        entries: Vec<MockSdfBoundaryObject>,
    }

    impl BoundaryHandling for MockSdfBoundary {
        const NAME: &'static str = "MockSdfBoundary";

        fn new() -> Self {
            Self::default()
        }

        fn is_empty(&self) -> bool {
            self.entries.is_empty()
        }

        // Optional capabilities keep their defaults: `supports` derives
        // the SDF answer from the per-object probes; the rigid-body
        // motion and contact probes stay `None`.

        fn add_static_boundary(
            &mut self,
            _mesh: &mut MeshContainer,
            _boundary: &StaticBoundaryDef,
            _rest_density_grid_spacing: f64,
            _kernel_support_radius: f64,
            _progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
        ) -> Result<(), BoundaryConstructionError> {
            unimplemented!("not exercised by gradient-quantity tests")
        }

        fn initialize<K: KernelFn>(
            &mut self,
            _neighbor_search: &mut impl NeighborSearch,
            _kernel_support_radius: f64,
            _boundary_rest_volume_weighting: f64,
        ) {
        }

        fn rebuild_neighbor_list<K: KernelFn>(
            &mut self,
            _neighbor_search: &mut impl NeighborSearch,
            _search_range: f64,
            _positions: &[Point3<f64>],
            _kernel_support_radius: f64,
        ) {
        }

        fn iter(&self) -> impl Iterator<Item = &dyn Boundary> + '_ {
            self.entries.iter().map(|b| b as &dyn Boundary)
        }

        fn iter_mut(&mut self) -> impl Iterator<Item = &mut dyn Boundary> + '_ {
            self.entries.iter_mut().map(|b| b as &mut dyn Boundary)
        }

        #[cfg(feature = "parallel")]
        fn feature_iter(&self) -> impl IndexedParallelIterator<Item = &dyn Boundary> + '_ {
            self.entries.feature_iter().map(|b| b as &dyn Boundary)
        }

        #[cfg(not(feature = "parallel"))]
        fn feature_iter(&self) -> impl Iterator<Item = &dyn Boundary> + '_ {
            self.entries.feature_iter().map(|b| b as &dyn Boundary)
        }

        #[cfg(feature = "parallel")]
        fn feature_iter_mut(
            &mut self,
        ) -> impl IndexedParallelIterator<Item = &mut dyn Boundary> + '_ {
            self.entries
                .feature_iter_mut()
                .map(|b| b as &mut dyn Boundary)
        }

        #[cfg(not(feature = "parallel"))]
        fn feature_iter_mut(&mut self) -> impl Iterator<Item = &mut dyn Boundary> + '_ {
            self.entries
                .feature_iter_mut()
                .map(|b| b as &mut dyn Boundary)
        }

        fn get_visualization(
            &self,
            _selector: &crate::render_info::BoundaryVisualization,
        ) -> crate::render_info::BoundaryVisualization {
            unimplemented!("not exercised by gradient-quantity tests")
        }
    }

    // ─── get_signed_distance_gradient_polar / get_signed_distance_gradient_azimuth ──

    /// Reads both angle quantities at `positions` against `boundary`
    /// and returns `(polar, azimuth)` per position.
    fn gradient_angles(
        positions: &[Point3<f64>],
        boundary: &MockSdfBoundary,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut polar = vec![0.; positions.len()];
        get_signed_distance_gradient_polar(&mut polar, positions, boundary);
        let mut azimuth = vec![0.; positions.len()];
        get_signed_distance_gradient_azimuth(&mut azimuth, positions, boundary);
        (polar, azimuth)
    }

    #[test]
    fn gradient_angles_match_position_directions_for_a_sphere_sdf() {
        // A sphere's analytic SDF gradient is the unit vector from the
        // sphere's center to the evaluation point, so both angle
        // quantities must reproduce that direction — here for an
        // off-axis center, pinning that the angles are taken from the
        // gradient (not from the bare position).
        let center = Point3::new(2., 0., -1.);
        let boundary = MockSdfBoundary {
            entries: vec![MockSdfBoundaryObject {
                sdf: Some(MockSdf::Sphere {
                    center,
                    radius: 0.5,
                }),
            }],
        };

        let cases = [
            // (point, expected polar angle, expected azimuth angle)
            (Point3::new(4., 0., -1.), std::f64::consts::FRAC_PI_2, 0.),
            (
                Point3::new(2., 2., -1.),
                std::f64::consts::FRAC_PI_2,
                std::f64::consts::FRAC_PI_2,
            ),
            (
                Point3::new(2., 1., 1.),
                (2.0_f64 / 5.0_f64.sqrt()).acos(),
                std::f64::consts::FRAC_PI_2,
            ),
            (
                Point3::new(0., -2., -1.),
                std::f64::consts::FRAC_PI_2,
                // atan2(-2, -2) = -3π/4, mapped onto [0, 2π) -> 5π/4.
                1.25 * std::f64::consts::PI,
            ),
        ];

        for &(point, expected_polar, expected_azimuth) in &cases {
            let (polar, azimuth) = gradient_angles(&[point], &boundary);
            assert!(
                (polar[0] - expected_polar).abs() < 1e-12,
                "point {point:?}: polar {} != {expected_polar}",
                polar[0]
            );
            assert!(
                (azimuth[0] - expected_azimuth).abs() < 1e-12,
                "point {point:?}: azimuth {} != {expected_azimuth}",
                azimuth[0]
            );
        }
    }

    #[test]
    fn gradient_angles_select_the_closest_sdf_boundary_and_skip_sdf_less_boundaries() {
        // One SDF-less object followed by two sphere SDFs at different
        // centers: the angles must come from the closest SDF-capable
        // boundary (sphere B), with the SDF-less object skipped without
        // panicking.
        let boundary = MockSdfBoundary {
            entries: vec![
                MockSdfBoundaryObject { sdf: None },
                MockSdfBoundaryObject {
                    sdf: Some(MockSdf::Sphere {
                        center: Point3::new(0., 0., 0.),
                        radius: 1.,
                    }),
                },
                MockSdfBoundaryObject {
                    sdf: Some(MockSdf::Sphere {
                        center: Point3::new(5., 0., 0.),
                        radius: 0.5,
                    }),
                },
            ],
        };

        // Distance to sphere A's surface: |p| - 1 = sqrt(17) - 1 ≈ 3.12.
        // Distance to sphere B's surface: |p - (5,0,0)| - 0.5 = sqrt(2) - 0.5 ≈
        // 0.91 — B is closer, so the angles are those of (p - center_B)
        // = (-1, 0, 1)/sqrt(2): polar π/4, azimuth π.
        let point = Point3::new(4., 0., 1.);
        let (polar, azimuth) = gradient_angles(&[point], &boundary);

        assert!((polar[0] - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
        assert!((azimuth[0] - std::f64::consts::PI).abs() < 1e-12);
    }

    #[test]
    fn gradient_angles_yield_nan_for_degenerate_gradients_and_keep_the_previous_value_on_failure() {
        let positions = [Point3::new(0., 0., 0.)];

        // Degenerate zero gradient: no direction exists — NaN, in the
        // same norm regime `volume_map_boundary` discards boundaries as
        // `SdfGradientDegenerate` — instead of an arbitrary angle.
        let boundary = MockSdfBoundary {
            entries: vec![MockSdfBoundaryObject {
                sdf: Some(MockSdf::ZeroGradient {
                    signed_distance: 0.25,
                }),
            }],
        };
        let (polar, azimuth) = gradient_angles(&positions, &boundary);
        assert!(polar[0].is_nan(), "polar must be NaN, got {}", polar[0]);
        assert!(
            azimuth[0].is_nan(),
            "azimuth must be NaN, got {}",
            azimuth[0]
        );

        // Failing gradient evaluation: the previous value is kept
        // (`unwrap_or`), exactly like `get_signed_distance_gradient_norm`.
        let boundary = MockSdfBoundary {
            entries: vec![MockSdfBoundaryObject {
                sdf: Some(MockSdf::FailingGradient {
                    signed_distance: 0.25,
                }),
            }],
        };
        let (polar, azimuth) = gradient_angles(&positions, &boundary);
        assert_eq!(polar[0], 0.);
        assert_eq!(azimuth[0], 0.);
    }
}
