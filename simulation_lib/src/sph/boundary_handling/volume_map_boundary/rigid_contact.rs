//! Rigid contact handling for VolumeMapsBoundary
use std::collections::HashMap;
use std::sync::OnceLock;

use gauss_quad::GaussLegendre;
use nalgebra::{Matrix3, Point3, Vector3};
#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};

use crate::collision_detection::BoundingVolume;
use crate::collision_detection::WorldAABB;
use crate::iteration::{flat_collect, FeatureIter, FeatureIterMut};
use crate::sph::boundary_handling::volume_map_boundary::{
    cubic_extension_fn, cubic_extension_fn_derivative, BoundaryType,
    BOUNDARY_SIGNED_DISTANCE_MARGIN,
};
use crate::sph::boundary_handling::{Boundary, ContactLcpVariables};
use crate::utilities::{filtered_mean_fischer_burmeister, masked_mean_fischer_burmeister, Outer};

/// Scaling applied to the signed distances in the contact integrand:
/// `s = γ*(CONTACT_SDF_SCALING · φ + kernel_support_radius)`. Shared between
/// the contact-cell quadrature in `ContactCell::build` and the pointwise
/// debug evaluation in
/// `VolumeMapBoundary::get_intersection_volume_density_at`.
pub(super) const CONTACT_SDF_SCALING: f64 = 2.0;

const MIN_DIAGONAL_ELEMENT: f64 = 1e-35;

/// Cells whose pressure compliance is below this fraction of the largest compliance
/// of the same body pair are dropped.
const MIN_RELATIVE_COMPLIANCE: f64 = 1e-6;
/// Cells whose |f_a| is below this fraction of the largest |f_a| of the same
/// body pair are dropped.
const MIN_RELATIVE_NORMAL_SENSITIVITY: f64 = 1e-4;

#[derive(Debug, Default, Clone)]
pub struct ContactProblem {
    pub(super) cells: Vec<ContactCell>,
    pub(super) body_cell_index: BodyCellIndex,
    pub(super) n_bodies: usize,
    pub(super) time_increment: f64,

    // convergence measures
    pub(super) fb_pressure: Vec<f64>,
    pub(super) tangential_velocity_norm: Vec<f64>,
    pub(super) fb_friction: Vec<f64>, // preconditioned deviation from maximum dissipation

    /// Last iterate applied via `add_contact_forces`. After a solve this is
    /// the accepted solution of the most recent time step; dimensions always
    /// match `cells` once set. Read by debug-visualization queries.
    pub(super) pressure: Vec<f64>,
    pub(super) friction: Vec<Vector3<f64>>,
}

impl ContactProblem {
    /// = generate_contact_cells + compute_diagonal + prune_degenerate_cells
    ///
    /// Contact-cell size (in units of `kernel_support_radius`) and the
    /// quadrature degree of the contact cells are configured from the
    /// outside (see `VolumeMapBoundary::generate_contact_cells`), so they no
    /// longer exist as constants here.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        boundaries: &[BoundaryType],
        pairs: &[(usize, usize)],
        kernel_support_radius: f64,
        contact_cell_size_factor: f64,
        contact_quadrature_degree: usize,
        time_increment: f64,
    ) {
        let mut active_cells = {
            // Cheap, sequential: build the flat (body_a, body_b, SubCell) task list.
            // No SDF evaluation happens yet, so sequential cost here is negligible.
            let mut tasks: Vec<(usize, usize, SubCell)> = Vec::new();
            for (body_a, body_b) in pairs {
                let margin = BOUNDARY_SIGNED_DISTANCE_MARGIN * kernel_support_radius;
                let aabb_a = boundaries[*body_a].world_aabb(margin);
                let aabb_b = boundaries[*body_b].world_aabb(margin);
                let Some(overlap) = aabb_a.intersection(&aabb_b) else {
                    continue;
                };
                let cell_size = kernel_support_radius * contact_cell_size_factor;
                for sub_cell in subdivide_overlap(&overlap, cell_size) {
                    tasks.push((*body_a, *body_b, sub_cell));
                }
            }

            // Expensive part (SDF + gradient quadrature, incl. the pruning check):
            // runs in parallel over the FLAT task list -- much better load
            // balancing than parallelizing over `pairs` directly.
            flat_collect!(
                ref [tasks],
                ref [boundaries = boundaries, ksr = kernel_support_radius,
                     degree = contact_quadrature_degree],
                |_id, task, active_cells| {
                    let (body_a, body_b, sub_cell) = task;
                    let center = sub_cell.from + (sub_cell.to - sub_cell.from) * 0.5;
                    let half_diag = (sub_cell.to - sub_cell.from).norm() * 0.5;

                    // Safety factor accounts for the discretized SDF not perfectly satisfying
                    // the eikonal condition (interpolation can locally overshoot ‖∇d‖ ≈ 1,
                    // observed up to ~2x elsewhere in this codebase — see find_boundary_samples).
                    const GRADIENT_OVERSHOOT_SAFETY_FACTOR: f64 = 2.0;
                    let bound = GRADIENT_OVERSHOOT_SAFETY_FACTOR * half_diag;

                    // No early return/continue: both SDF lookups and the pruning
                    // check are threaded through nested `if let`/`if` instead, so
                    // this closure body works unchanged whether it's the body of
                    // `.for_each(...)` (sequential) or `.fold(...)` (parallel) --
                    // see note on why a bare `return;` is NOT safe here.
                    if let (Ok(phi_a_center), Ok(phi_b_center)) = (
                        boundaries[*body_a].signed_distance(&center),
                        boundaries[*body_b].signed_distance(&center),
                    ) {
                        // A contact cell can only contribute if it dips below BOTH
                        // surfaces (phi < 0 for both) somewhere inside it — s_a/s_b
                        // are exactly zero whenever phi_a/phi_b >= 0, independent
                        // of kernel_support_radius.
                        if phi_a_center - bound < 0. && phi_b_center - bound < 0.
                            && let Some(cell) = ContactCell::build(
                                *body_a,
                                *body_b,
                                sub_cell,
                                boundaries,
                                *ksr,
                                *degree,
                            )
                        {
                            active_cells.push(cell);
                        }
                    }
                }
            )
        };
        compute_diagonal(&mut active_cells, boundaries, time_increment);
        Self::prune_degenerate_cells(&mut active_cells);

        let n_bodies = boundaries.len();
        let body_cell_index = BodyCellIndex::build(&active_cells, n_bodies);

        self.cells = active_cells;
        self.body_cell_index = body_cell_index;
        self.n_bodies = n_bodies;
        self.time_increment = time_increment;
        self.reset(self.cells.len());
    }

    /// Removes numerically degenerate contact cells (tiny `a_cc_pressure` or `|f_a|`).
    /// Requires `compute_diagonal` to have run. The reference maximum is taken per
    /// body pair, because `a_cc` scales with 1/mass and differs a lot between pairs.
    fn prune_degenerate_cells(cells: &mut Vec<ContactCell>) {
        if cells.is_empty() {
            return;
        }
        let mut max_per_pair: HashMap<(usize, usize), (f64, f64)> = HashMap::new();
        for c in cells.iter() {
            let entry = max_per_pair
                .entry((c.body_a, c.body_b))
                .or_insert((0.0, 0.0));
            entry.0 = entry.0.max(c.diag_pressure);
            entry.1 = entry.1.max(c.f_a.norm());
        }

        let before = cells.len();
        cells.retain(|c| {
            let (max_a_cc, max_f) = max_per_pair[&(c.body_a, c.body_b)];
            c.diag_pressure > MIN_RELATIVE_COMPLIANCE * max_a_cc
                && c.f_a.norm() > MIN_RELATIVE_NORMAL_SENSITIVITY * max_f
        });

        #[cfg(feature = "logging")]
        if cells.len() != before {
            tracing::debug!(
                removed = before - cells.len(),
                kept = cells.len(),
                "pruned degenerate cells"
            );
        }
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn reset(&mut self, len: usize) {
        self.fb_pressure.clear();
        self.fb_pressure.resize(len, 0.);
        self.tangential_velocity_norm.clear();
        self.tangential_velocity_norm.resize(len, 0.);
        self.fb_friction.clear();
        self.fb_friction.resize(len, 0.);
        // Drop the cached iterate: it belonged to the previous time step's
        // cells, which have just been regenerated.
        self.pressure.clear();
        self.friction.clear();
    }

    pub(super) fn set_applied_iterate(&mut self, variables: &ContactLcpVariables) {
        self.pressure.clone_from(&variables.pressure);
        self.friction.clone_from(&variables.friction);
    }

    /// Maximum cell pressure over all cells whose bounds contain `position`
    /// (0 if the position lies in no cell).
    pub fn max_pressure_at(&self, position: &Point3<f64>) -> f64 {
        self.cells
            .iter()
            .zip(&self.pressure)
            .filter(|(cell, _)| cell.bounds.contains(position))
            .map(|(_, p)| *p)
            .fold(0., f64::max)
    }

    /// Maximum friction norm ‖λ_c‖ over all cells containing `position`.
    pub fn max_friction_norm_at(&self, position: &Point3<f64>) -> f64 {
        self.cells
            .iter()
            .zip(&self.friction)
            .filter(|(cell, _)| cell.bounds.contains(position))
            .map(|(_, lambda)| lambda.norm())
            .fold(0., f64::max)
    }

    /// Calculate projected relaxed Jacobi step (p_jacobi, lambda_jacobi)
    /// with the `n_max` normalization needed since a contact cell couples
    /// *two* bodies rather than linking a single particle to one body.
    pub fn projected_jacobi_step(
        &self,
        pressure: &[f64],
        volume_error: &[f64],
        friction: &[Vector3<f64>],
        tangential_velocity: &[Vector3<f64>],
        relaxation_factor: f64,
        friction_coefficient: f64,
    ) -> (Vec<f64>, Vec<Vector3<f64>>) {
        let mut n_active = vec![0u32; self.n_bodies];
        // n_active
        //     .feature_iter_mut()
        //     .enumerate()
        //     .for_each(|(body, n)| {
        //         *n = self
        //             .body_cell_index
        //             .entries_for(body)
        //             .iter()
        //             .filter(|&&(cell_idx, _)| {
        //                 volume_error[cell_idx] < 0.0 || pressure[cell_idx] > 0.0
        //             })
        //             .count() as u32;
        //     });
        n_active
            .feature_iter_mut()
            .enumerate()
            .for_each(|(body, n)| {
                *n = self.body_cell_index.entries_for(body).len() as u32;
            });

        (
            self.cells
                .feature_iter()
                .zip(pressure.feature_iter().zip(volume_error.feature_iter()))
                .map(|(cell, (&p_c, &verr_c))| {
                    let n_max = n_active[cell.body_a].max(n_active[cell.body_b]).max(1) as f64;
                    let alpha =
                        relaxation_factor / n_max / cell.diag_pressure.max(MIN_DIAGONAL_ELEMENT);

                    // apply proximal operator -> clamp to set of allowed pressure
                    (p_c - alpha * verr_c).max(0.0)
                })
                .collect(),
            self.cells
                .feature_iter()
                .enumerate()
                .zip(
                    friction
                        .feature_iter()
                        .zip(tangential_velocity.feature_iter()),
                )
                .map(|((cell_idx, cell), (&lambda_c, &v_tang_c))| {
                    let n_max = n_active[cell.body_a].max(n_active[cell.body_b]).max(1) as f64;
                    // let alpha = relaxation / n_max / cell.a_cc_friction.max(min_diagonal_element);
                    let lambda_max_mag =
                        friction_coefficient * pressure[cell_idx] * cell.f_a.norm();

                    // λ*
                    // apply proximal operator -> project and clamp to friction cone (projection is not necessary here, as v_tang_c is in the tangetial plane by construction)
                    let lambda_c_star_raw =
                        -v_tang_c / cell.diag_friction.max(MIN_DIAGONAL_ELEMENT);
                    let lambda_c_star_raw_norm = lambda_c_star_raw.norm();
                    let lambda_c_star = if lambda_c_star_raw_norm > lambda_max_mag {
                        lambda_max_mag * lambda_c_star_raw / lambda_c_star_raw_norm
                    } else {
                        lambda_c_star_raw
                    };

                    // λ_{l+1}
                    // apply proximal operator -> project and clamp to friction cone (projection is not necessary here, as v_tang_c is in the tangetial plane by construction)
                    let lambda_c_new = lambda_c + relaxation_factor / n_max * lambda_c_star;
                    let lambda_c_new_norm = lambda_c_new.norm();
                    if lambda_c_new_norm > lambda_max_mag {
                        lambda_max_mag * lambda_c_new / lambda_c_new_norm
                    } else {
                        lambda_c_new
                    }
                })
                .collect(),
        )
    }

    pub fn accept_contact_friction(
        &self,
        cell: usize,
        pressure: f64,
        candidate: Vector3<f64>,
        friction_coefficient: f64,
    ) -> Option<Vector3<f64>> {
        let tangential = self.cells[cell].tangential_projection * candidate;
        let max_mag = friction_coefficient * pressure * self.cells[cell].f_a.norm();
        // let tangential_norm = tangential.norm();
        // if tangential_norm <= max_mag {
        //     Some(tangential)
        // } else {
        //     Some(max_mag * tangential / tangential_norm)
        // }
        (tangential.norm() <= max_mag).then_some(tangential)
    }

    pub fn fb_pressure(&mut self, pressure: &[f64], volume_error: &[f64]) -> f64 {
        self.fb_pressure
            .iter_mut()
            .zip(pressure.iter().zip(self.cells.iter()))
            .for_each(|(pp, (p, cell))| *pp = p * cell.diag_pressure.max(MIN_DIAGONAL_ELEMENT));
        // `a = p * a_cc`, so `a > 0` <=> `p > 0`. Cells with p = 0 and verr >= 0
        // contribute exactly 0 and are excluded from the mean.
        filtered_mean_fischer_burmeister(&self.fb_pressure, volume_error, |pp, ve| {
            pp > 0. || ve < 0.
        })
    }

    pub fn fb_friction(
        &mut self,
        pressure: &[f64],
        friction: &[Vector3<f64>],
        tangential_velocity: &[Vector3<f64>],
        friction_coefficient: f64,
    ) -> f64 {
        self.tangential_velocity_norm
            .iter_mut()
            .zip(tangential_velocity.iter())
            .for_each(|(v_t_n, v_t)| *v_t_n = v_t.norm());
        self.fb_friction
            .iter_mut()
            .zip(self.cells.iter().zip(pressure.iter().zip(friction.iter())))
            .for_each(|(dev, (cell, (p, lambda)))| {
                *dev = cell.diag_friction.max(MIN_DIAGONAL_ELEMENT)
                    * (friction_coefficient * p * cell.f_a.norm() - lambda.norm());
            });
        // For p = 0 the cone has radius 0, hence lambda = 0 and the FB term is exactly 0.
        let mask: Vec<bool> = pressure.iter().map(|&p| p > 0.).collect();
        masked_mean_fischer_burmeister(&self.tangential_velocity_norm, &self.fb_friction, &mask)
    }
}

/// For each body, the set of active contact cells touching it (as either
/// body_a or body_b), built once per timestep right after
/// `generate_contact_cells`. Reused, unchanged, across every subsequent
/// Jacobi/NNCG iteration -- turns the per-iteration scatter-add in
/// `accumulate_extra_forces`/`projected_jacobi` into an embarrassingly
/// parallel per-body gather.
#[derive(Debug, Default, Clone)]
pub struct BodyCellIndex {
    /// Flattened (cell_index, is_body_a) pairs.
    entries: Vec<(usize, bool)>,
    /// `offsets[body] .. offsets[body + 1]` indexes into `entries`.
    offsets: Vec<usize>,
}

impl BodyCellIndex {
    pub fn build(active_cells: &[ContactCell], n_bodies: usize) -> Self {
        let mut per_body: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n_bodies];
        for (cell_idx, cell) in active_cells.iter().enumerate() {
            per_body[cell.body_a].push((cell_idx, true));
            per_body[cell.body_b].push((cell_idx, false));
        }
        let mut entries = Vec::with_capacity(active_cells.len() * 2);
        let mut offsets = Vec::with_capacity(n_bodies + 1);
        offsets.push(0);
        for list in &per_body {
            entries.extend_from_slice(list);
            offsets.push(entries.len());
        }
        Self { entries, offsets }
    }

    #[inline]
    fn entries_for(&self, body: usize) -> &[(usize, bool)] {
        &self.entries[self.offsets[body]..self.offsets[body + 1]]
    }
}

#[derive(Debug, Clone)]
pub struct SubCell {
    pub from: Point3<f64>,
    pub to: Point3<f64>,
}

impl SubCell {
    /// Whether the given world-space point lies inside this sub-cell, treated
    /// half-open per axis (`from` inclusive, `to` exclusive): the tiling
    /// produced by `subdivide_overlap` is gapless and overlap-free, so every
    /// point of the pair-overlap region belongs to exactly one cell.
    pub fn contains(&self, p: &Point3<f64>) -> bool {
        self.from.x <= p.x
            && p.x < self.to.x
            && self.from.y <= p.y
            && p.y < self.to.y
            && self.from.z <= p.z
            && p.z < self.to.z
    }
}

pub fn subdivide_overlap(overlap: &WorldAABB, target_cell_size: f64) -> Vec<SubCell> {
    let extent = overlap.max - overlap.min;
    let n = [
        ((extent.x / target_cell_size).ceil() as usize).max(1),
        ((extent.y / target_cell_size).ceil() as usize).max(1),
        ((extent.z / target_cell_size).ceil() as usize).max(1),
    ];
    let cell_size = Vector3::new(
        extent.x / n[0] as f64,
        extent.y / n[1] as f64,
        extent.z / n[2] as f64,
    );

    let mut cells = Vec::with_capacity(n[0] * n[1] * n[2]);
    for iz in 0..n[2] {
        for iy in 0..n[1] {
            for ix in 0..n[0] {
                let from = overlap.min
                    + Vector3::new(
                        ix as f64 * cell_size.x,
                        iy as f64 * cell_size.y,
                        iz as f64 * cell_size.z,
                    );
                cells.push(SubCell {
                    from,
                    to: from + cell_size,
                });
            }
        }
    }
    cells
}

#[derive(Debug, Clone)]
pub struct ContactCell {
    pub body_a: usize,
    pub body_b: usize,
    /// World-space bounds of the sub-cell this contact was generated from.
    /// Frozen for the entire solve of this time step (like `quad_points`);
    /// used by the debug visualization queries of `ContactProblem`.
    pub bounds: SubCell,
    /// Frozen for the entire solve of this time step.
    quad_points: Vec<QuadPointData>,
    /// `V_c(t)`, computed once at generation time.
    volume: f64,
    // Calculated once per timestep by `compute_diagonal`:
    volume_center: Point3<f64>,
    pub f_a: Vector3<f64>,
    tau_a_u: Vector3<f64>,
    pub f_b: Vector3<f64>,
    tau_b_u: Vector3<f64>,
    pub tangential_projection: Matrix3<f64>,
    pub diag_pressure: f64,
    pub diag_friction: f64,
}

impl ContactCell {
    /// Evaluates both SDFs at the quadrature points of a single sub-cell,
    /// builds a [`ContactCell`] if the overlap is non-trivial, or returns
    /// `None` otherwise. Quadrature points with no overlap contribution
    /// (`s_a == 0 || s_b == 0`) are discarded, not stored.
    pub fn build(
        body_a: usize,
        body_b: usize,
        sub: &SubCell,
        boundaries: &[BoundaryType],
        kernel_support_radius: f64,
        quadrature_degree: usize,
    ) -> Option<Self> {
        let mut v_c = 0.0;
        let mut quad_points = Vec::with_capacity(quadrature_degree.pow(3));

        for (x_g, w_g) in quadrature_points(&sub.from, &sub.to, quadrature_degree) {
            let Ok(phi_a) = boundaries[body_a].signed_distance(&x_g) else {
                continue;
            };
            let Ok(phi_b) = boundaries[body_b].signed_distance(&x_g) else {
                continue;
            };

            let s_a = cubic_extension_fn(
                CONTACT_SDF_SCALING * phi_a + kernel_support_radius,
                kernel_support_radius,
            );
            let s_b = cubic_extension_fn(
                CONTACT_SDF_SCALING * phi_b + kernel_support_radius,
                kernel_support_radius,
            );
            if s_a <= 0.0 || s_b <= 0.0 {
                continue;
            }

            let Ok(grad_a) = boundaries[body_a].signed_distance_gradient(&x_g) else {
                tracing::warn!(
                    "SDF gradient unavailable at a point with S > 0; dropping contact cell"
                );
                return None;
            };
            let Ok(grad_b) = boundaries[body_b].signed_distance_gradient(&x_g) else {
                tracing::warn!(
                    "SDF gradient unavailable at a point with S > 0; dropping contact cell"
                );
                return None;
            };

            v_c += w_g * s_a.max(0.) * s_b.max(0.);
            quad_points.push(QuadPointData {
                pos: x_g,
                weight: w_g,
                grad_phi_a_world: grad_a,
                grad_phi_b_world: grad_b,
                s_a,
                s_b,
                s_prime_a: CONTACT_SDF_SCALING
                    * cubic_extension_fn_derivative(
                        CONTACT_SDF_SCALING * phi_a + kernel_support_radius,
                        kernel_support_radius,
                    ),
                s_prime_b: CONTACT_SDF_SCALING
                    * cubic_extension_fn_derivative(
                        CONTACT_SDF_SCALING * phi_b + kernel_support_radius,
                        kernel_support_radius,
                    ),
            });
        }

        const MIN_OVERLAP_FRACTION: f64 = 1e-12;
        let sub_cell_volume = (sub.to - sub.from).product();

        if v_c <= MIN_OVERLAP_FRACTION * sub_cell_volume || quad_points.is_empty() {
            return None;
        }

        Some(Self {
            body_a,
            body_b,
            bounds: sub.clone(),
            quad_points,
            volume: v_c,
            volume_center: Point3::origin(),
            f_a: Vector3::zeros(),
            tau_a_u: Vector3::zeros(),
            f_b: Vector3::zeros(),
            tau_b_u: Vector3::zeros(),
            tangential_projection: Matrix3::identity(),
            diag_pressure: 0.0,
            diag_friction: 0.0,
        })
    }
}

/// All quantities derivable purely from geometry at a single quadrature
/// point, cached once per time step — positions are frozen for the
/// entire solve, only velocities vary across Jacobi/NNCG iterations.
#[derive(Debug, Clone, Copy)]
struct QuadPointData {
    pos: Point3<f64>,
    weight: f64,
    grad_phi_a_world: Vector3<f64>,
    grad_phi_b_world: Vector3<f64>,
    s_a: f64,
    s_b: f64,
    s_prime_a: f64,
    s_prime_b: f64,
}

fn gauss_nodes_weights(order: usize) -> &'static (Vec<f64>, Vec<f64>) {
    static CACHE: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    CACHE.get_or_init(|| {
        let quad = GaussLegendre::new(order.try_into().unwrap());
        let nodes: Vec<f64> = quad.nodes().copied().collect();
        let weights: Vec<f64> = quad.weights().copied().collect();
        (nodes, weights)
    })
}

fn quadrature_points(
    from: &Point3<f64>,
    to: &Point3<f64>,
    degree: usize,
) -> Vec<(Point3<f64>, f64)> {
    let half = (to - from) * 0.5;
    let center = from + half;

    let (nodes, weights) = gauss_nodes_weights(degree);
    let n = nodes.len();

    let mut out = Vec::with_capacity(n * n * n);
    for i in 0..n {
        let (nx, wx) = (nodes[i], weights[i]);
        for j in 0..n {
            let (ny, wy) = (nodes[j], weights[j]);
            for k in 0..n {
                let (nz, wz) = (nodes[k], weights[k]);
                let pos = center + Vector3::new(nx * half.x, ny * half.y, nz * half.z);
                let weight = wx * wy * wz * half.x * half.y * half.z;
                out.push((pos, weight));
            }
        }
    }
    out
}

/// Precomputes the unit sensitivity vectors `f_A, τ_A^u, f_B, τ_B^u` and
/// the diagonal element `a_cc` for a single contact cell. Called once per
/// time step, before any Jacobi iteration.
pub fn compute_diagonal(
    active_cells: &mut [ContactCell],
    boundaries: &[BoundaryType],
    time_increment: f64,
) {
    active_cells.feature_iter_mut().for_each(|cell| {
        let com_a = boundaries[cell.body_a].motion().map(|m| m.center_of_mass());
        let com_b = boundaries[cell.body_b].motion().map(|m| m.center_of_mass());

        let mut x_c_times_v_c = Point3::origin();
        let mut f_a = Vector3::zeros();
        let mut tau_a_u = Vector3::zeros();
        let mut tau_b_u = Vector3::zeros();

        for qp in &cell.quad_points {
            let w_g = qp.weight * qp.s_a * qp.s_b;
            x_c_times_v_c += w_g * qp.pos.coords;

            let d_g = 0.5
                * qp.weight
                * (qp.s_prime_a * qp.s_b * qp.grad_phi_a_world
                    - qp.s_prime_b * qp.s_a * qp.grad_phi_b_world);
            f_a += d_g;
            if let Some(c) = com_a {
                tau_a_u += (qp.pos - c).cross(&d_g);
            }

            if let Some(c) = com_b {
                tau_b_u -= (qp.pos - c).cross(&d_g);
            }
        }

        cell.volume_center = x_c_times_v_c / cell.volume;
        cell.f_a = f_a;
        cell.tau_a_u = tau_a_u;
        cell.f_b = -f_a;
        cell.tau_b_u = tau_b_u;
        let normal_a = cell.f_a / cell.f_a.norm().max(1e-15);
        cell.tangential_projection = Matrix3::identity() - normal_a.outer(&normal_a);

        // A static body (motion() == None) contributes zero compliance —
        // equivalent to infinite mass / zero inverse inertia.
        let term_a = boundaries[cell.body_a]
            .motion()
            .map(|m| f_a.dot(&f_a) / m.mass() + tau_a_u.dot(&(m.inv_inertia_world() * tau_a_u)))
            .unwrap_or(0.0);
        let term_b = boundaries[cell.body_b]
            .motion()
            .map(|m| f_a.dot(&f_a) / m.mass() + tau_b_u.dot(&(m.inv_inertia_world() * tau_b_u)))
            .unwrap_or(0.0);

        cell.diag_pressure = time_increment * time_increment * (term_a + term_b);
        // tracing::info!("a_cc: {}", cell.a_cc);

        let term_a = boundaries[cell.body_a]
            .motion()
            .map(|m| {
                Matrix3::identity() / m.mass()
                    - (cell.volume_center - m.center_of_mass()).cross_matrix()
                        * m.inv_inertia_world()
                        * (cell.volume_center - m.center_of_mass()).cross_matrix()
            })
            .unwrap_or(Matrix3::zeros());
        let term_b = boundaries[cell.body_b]
            .motion()
            .map(|m| {
                Matrix3::identity() / m.mass()
                    - (cell.volume_center - m.center_of_mass()).cross_matrix()
                        * m.inv_inertia_world()
                        * (cell.volume_center - m.center_of_mass()).cross_matrix()
            })
            .unwrap_or(Matrix3::zeros());

        cell.diag_friction =
            1. / 3. * (time_increment * cell.tangential_projection * (term_a + term_b)).trace();
        // 0.5 * (time_increment * cell.tangential_projection * (term_a + term_b)).trace();
    });
}

/// Accumulates, per body, the total contact force/torque implied by the
/// current pressure iterate `p` across all active cells touching that
/// body (as either `body_a` or `body_b`).
pub fn accumulate_extra_forces(
    active_cells: &[ContactCell],
    body_cell_index: &BodyCellIndex,
    p: &[f64],
    lambda: &[Vector3<f64>],
    boundaries: &mut [BoundaryType],
) {
    boundaries
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, boundary)| {
            let mut f = Vector3::zeros();
            let mut t = Vector3::zeros();
            let com = boundary.motion().map(|m| m.center_of_mass());

            for &(cell_idx, is_a) in body_cell_index.entries_for(id) {
                let c = &active_cells[cell_idx];
                let p_c = p[cell_idx];
                let lambda_c = lambda[cell_idx];

                if is_a {
                    f += p_c * c.f_a + lambda_c;
                    if let Some(ref com) = com {
                        t += p_c * c.tau_a_u + (c.volume_center - com).cross(&lambda_c);
                    }
                } else {
                    f += p_c * c.f_b - lambda_c;
                    if let Some(ref com) = com {
                        t += p_c * c.tau_b_u - (c.volume_center - com).cross(&lambda_c);
                    }
                }
            }

            if let Some(motion) = boundary.motion_mut() {
                motion.add_extra_force_and_torque(f, t);
            }
        });
}

/// `V_c^err(t+Δt) = -V_c(t) - Δt·V̇_c(t+Δt)` for a single cell, given the
/// per-body additional contact force/torque implied by the current
/// pressure iterate.
#[inline]
pub fn predicted_volume_error(
    boundaries: &[BoundaryType],
    active_cells: &[ContactCell],
    time_increment: f64,
    v_err: &mut [f64],
) {
    v_err
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, id_v_err)| {
            *id_v_err = -active_cells[id].volume
                + time_increment
                    * (boundaries[active_cells[id].body_a]
                        .predicted_velocity()
                        .dot(&active_cells[id].f_a)
                        + boundaries[active_cells[id].body_a]
                            .predicted_angular_velocity()
                            .dot(&active_cells[id].tau_a_u)
                        + boundaries[active_cells[id].body_b]
                            .predicted_velocity()
                            .dot(&active_cells[id].f_b)
                        + boundaries[active_cells[id].body_b]
                            .predicted_angular_velocity()
                            .dot(&active_cells[id].tau_b_u));
        });
}

/// `v_c^tang(t+Δt)` for a single cell.
#[inline]
pub fn predicted_tangential_velocity(
    boundaries: &[BoundaryType],
    active_cells: &[ContactCell],
    v_tang: &mut [Vector3<f64>],
) {
    v_tang
        .feature_iter_mut()
        .enumerate()
        .for_each(|(id, id_v_tang)| {
            let cell = &active_cells[id];
            let point_velocity = |body: usize| -> Vector3<f64> {
                match boundaries[body].motion() {
                    Some(motion) => {
                        motion.predicted_velocity()
                            + motion
                                .predicted_angular_velocity()
                                .cross(&(cell.volume_center - motion.center_of_mass()))
                    }
                    None => Vector3::zeros(),
                }
            };
            *id_v_tang = cell.tangential_projection
                * (point_velocity(cell.body_a) - point_velocity(cell.body_b));
        });
}
