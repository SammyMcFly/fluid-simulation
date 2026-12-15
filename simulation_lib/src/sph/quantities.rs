//! Volume calculation module
use nalgebra::{Point3, Vector3};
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
            *id_volume = rest_volume[id] / accu;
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

/// Calculate and set boundary volume contribution
/// for all positions at the current point in time
#[allow(clippy::too_many_arguments)]
pub fn get_boundary_volume_contribution<K: KernelFn>(
    volume_contribution: &mut [f64],
    position_eval: &[Point3<f64>],
    rest_volume: &[f64],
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
            *id_vc = rest_volume[0] / accu; // TODO: support inhomogeneous rest volumes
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
    use crate::neighbor_search::{NeighborSearch, SpatialHashing};
    use crate::sph::GravityMode;
    use crate::sph::boundary_handling::VolumeMapBoundary;
    use crate::sph::kernel::CubicBSpline3D;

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
}
