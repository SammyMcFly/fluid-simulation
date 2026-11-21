//! Rigid contact handling for VolumeMapsBoundary
use crate::collision_detection::BoundingVolume;
use crate::iteration::flat_collect;
use crate::lcp_solver::{AnyLcpSolver, LcpSolver, LcpSolverVariant};
use crate::sph::boundary_handling::volume_map_boundary::{
    BoundaryType, cubic_extension_fn, cubic_extension_fn_derivative,
};
use crate::utilities::{Outer, mean_fischer_burmeister};
use crate::{collision_detection::WorldAABB, iteration::zip_enumerate_mut};

use gauss_quad::GaussLegendre;
use nalgebra::{Matrix3, Point3, Vector3};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::OnceLock;

const CONTACT_HANDLING_GAUSS_LEGENDRE_QUADRATURE_DEGREE: usize = 8;
/// Target contact-cell size, expressed as a multiple of
/// `kernel_support_radius`.
const CONTACT_CELL_SIZE_FACTOR: f64 = 0.5;

pub const FRICTION_COEFFICIENT: f64 = 1.5;

const RELAXATION: f64 = 0.5;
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
    body_cell_index: BodyCellIndex,
    n_bodies: usize,
    time_increment: f64,
}

impl ContactProblem {
    /// = generate_contact_cells + compute_diagonal + prune_degenerate_cells
    pub fn prepare(
        boundaries: &[BoundaryType],
        pairs: &[(usize, usize)],
        kernel_support_radius: f64,
        time_increment: f64,
    ) -> Self {
        let mut active_cells = {
            // Cheap, sequential: build the flat (body_a, body_b, SubCell) task list.
            // No SDF evaluation happens yet, so sequential cost here is negligible.
            let mut tasks: Vec<(usize, usize, SubCell)> = Vec::new();
            for (body_a, body_b) in pairs {
                let aabb_a = boundaries[*body_a].world_aabb();
                let aabb_b = boundaries[*body_b].world_aabb();
                let Some(overlap) = aabb_a.intersection(&aabb_b) else {
                    continue;
                };
                let cell_size = kernel_support_radius * CONTACT_CELL_SIZE_FACTOR;
                for sub_cell in subdivide_overlap(&overlap, cell_size) {
                    tasks.push((*body_a, *body_b, sub_cell));
                }
            }

            // Expensive part (SDF + gradient quadrature, incl. the pruning check):
            // runs in parallel over the FLAT task list -- much better load
            // balancing than parallelizing over `pairs` directly.
            flat_collect!(
                ref [tasks],
                ref [boundaries = boundaries, ksr = kernel_support_radius],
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
                                CONTACT_HANDLING_GAUSS_LEGENDRE_QUADRATURE_DEGREE,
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

        Self {
            cells: active_cells,
            body_cell_index,
            n_bodies,
            time_increment,
        }
    }

    pub fn len(&self) -> usize {
        self.cells.len()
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
            entry.0 = entry.0.max(c.a_cc_pressure);
            entry.1 = entry.1.max(c.f_a.norm());
        }

        let before = cells.len();
        cells.retain(|c| {
            let (max_a_cc, max_f) = max_per_pair[&(c.body_a, c.body_b)];
            c.a_cc_pressure > MIN_RELATIVE_COMPLIANCE * max_a_cc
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

    /// Calculate projected_jacobi step, provides (p_jacobi, lambda_jacobi)
    pub fn jacobi_step(&self, iterate: &ContactIterate) -> (Vec<f64>, Vec<Vector3<f64>>) {
        projected_jacobi(
            &self.cells,
            &self.body_cell_index,
            &iterate.p,
            &iterate.v_err,
            &iterate.lambda,
            &iterate.v_tang,
            self.n_bodies,
            MIN_DIAGONAL_ELEMENT,
            RELAXATION,
            FRICTION_COEFFICIENT,
        )
    }
}

/// Per contact cell variables, which define an iteration
#[derive(Debug, Default, Clone)]
pub struct ContactIterate {
    pub(super) p: Vec<f64>,     // p_c^k
    pub(super) v_err: Vec<f64>, // V_c^err(p_c^k)
    pub(super) solver_p: AnyLcpSolver<f64>,
    pub(super) fb_p: Vec<f64>,

    pub(super) lambda: Vec<Vector3<f64>>, // lambda_c^k
    pub(super) v_tang: Vec<Vector3<f64>>, // v_c^tang(lambda_c^k)
    pub(super) solver_lambda: AnyLcpSolver<Vector3<f64>>,
    pub(super) v_tang_norm: Vec<f64>,
    pub(super) fb_lambda: Vec<f64>, // preconditioned deviation from maximum dissipation
}

impl ContactIterate {
    pub fn set_solver(&mut self, variant: LcpSolverVariant) {
        self.solver_p = AnyLcpSolver::new(variant);
        self.solver_lambda = AnyLcpSolver::new(variant);
    }

    pub fn reset(&mut self, len: usize) {
        self.p.clear();
        self.p.resize(len, 0.);
        self.v_err.clear();
        self.v_err.resize(len, 0.);
        self.solver_p.reset(len);
        self.fb_p.clear();
        self.fb_p.resize(len, 0.);
        self.lambda.clear();
        self.lambda.resize(len, Vector3::zeros());
        self.v_tang.clear();
        self.v_tang.resize(len, Vector3::zeros());
        self.solver_lambda.reset(len);
        self.v_tang_norm.clear();
        self.v_tang_norm.resize(len, 0.);
        self.fb_lambda.clear();
        self.fb_lambda.resize(len, 0.);
    }

    /// Calculate sequentially:
    /// - extra forces
    /// - trial velocities
    /// - predicted volume error
    /// - predicted tangential velocity
    ///
    pub fn update_residuals(
        &mut self,
        problem: &ContactProblem,
        boundaries: &[BoundaryType],
        body: &mut BodyScratch,
    ) {
        accumulate_extra_forces(
            &problem.cells,
            &problem.body_cell_index,
            &self.p,
            &self.lambda,
            boundaries,
            &mut body.extra_force,
            &mut body.extra_torque,
        );
        compute_trial_velocities(
            boundaries,
            problem.time_increment,
            &body.extra_force,
            &body.extra_torque,
            &mut body.v_trial,
            &mut body.omega_trial,
        );
        predicted_volume_error(
            &problem.cells,
            problem.time_increment,
            &body.v_trial,
            &body.omega_trial,
            &mut self.v_err,
        );
        predicted_tangential_velocity(
            &problem.cells,
            boundaries,
            &body.v_trial,
            &body.omega_trial,
            &mut self.v_tang,
        );
    }

    pub fn fb_pressure(&mut self, problem: &ContactProblem) -> f64 {
        self.fb_p
            .iter_mut()
            .zip(self.p.iter().zip(problem.cells.iter()))
            .for_each(|(pp, (p, cell))| *pp = p * cell.a_cc_pressure.max(MIN_DIAGONAL_ELEMENT));
        mean_fischer_burmeister(&self.fb_p, &self.v_err)
    }

    pub fn fb_friction(&mut self, problem: &ContactProblem) -> f64 {
        self.v_tang_norm
            .iter_mut()
            .zip(self.v_tang.iter())
            .for_each(|(v_t_n, v_t)| *v_t_n = v_t.norm());
        self.fb_lambda
            .iter_mut()
            .zip(
                problem
                    .cells
                    .iter()
                    .zip(self.p.iter().zip(self.lambda.iter())),
            )
            .for_each(|(dev, (cell, (p, lambda)))| {
                *dev = cell.a_cc_friction.max(MIN_DIAGONAL_ELEMENT)
                    * (FRICTION_COEFFICIENT * p * cell.f_a.norm() - lambda.norm());
            });
        mean_fischer_burmeister(&self.v_tang_norm, &self.fb_lambda)
    }
}

/// Per rigid body variables
#[derive(Debug, Default, Clone)]
pub struct BodyScratch {
    pub(super) extra_force: Vec<Vector3<f64>>,
    pub(super) extra_torque: Vec<Vector3<f64>>,
    v_trial: Vec<Vector3<f64>>,
    omega_trial: Vec<Vector3<f64>>,
}

impl BodyScratch {
    pub fn reset(&mut self, len: usize) {
        self.extra_force.clear();
        self.extra_force.resize(len, Vector3::zeros());
        self.extra_torque.clear();
        self.extra_torque.resize(len, Vector3::zeros());
        self.v_trial.clear();
        self.v_trial.resize(len, Vector3::zeros());
        self.omega_trial.clear();
        self.omega_trial.resize(len, Vector3::zeros());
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
    pub a_cc_pressure: f64,
    pub a_cc_friction: f64,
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
        let scaling = 2.0;

        for (x_g, w_g) in quadrature_points(&sub.from, &sub.to, quadrature_degree) {
            let Ok(phi_a) = boundaries[body_a].signed_distance(&x_g) else {
                continue;
            };
            let Ok(phi_b) = boundaries[body_b].signed_distance(&x_g) else {
                continue;
            };

            let s_a = cubic_extension_fn(
                scaling * phi_a + kernel_support_radius,
                kernel_support_radius,
            );
            let s_b = cubic_extension_fn(
                scaling * phi_b + kernel_support_radius,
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
                s_prime_a: scaling
                    * cubic_extension_fn_derivative(
                        scaling * phi_a + kernel_support_radius,
                        kernel_support_radius,
                    ),
                s_prime_b: scaling
                    * cubic_extension_fn_derivative(
                        scaling * phi_b + kernel_support_radius,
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
            quad_points,
            volume: v_c,
            volume_center: Point3::origin(),
            f_a: Vector3::zeros(),
            tau_a_u: Vector3::zeros(),
            f_b: Vector3::zeros(),
            tau_b_u: Vector3::zeros(),
            tangential_projection: Matrix3::identity(),
            a_cc_pressure: 0.0,
            a_cc_friction: 0.0,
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
    zip_enumerate_mut!(
        mut [active_cells],
        ref [boundaries = boundaries],
        |_id, cell| {
            let com_a = boundaries[cell.body_a].motion().map(|m| m.center_of_mass());
            let com_b = boundaries[cell.body_b].motion().map(|m| m.center_of_mass());

            let mut x_c_times_v_c = Point3::origin();
            let mut f_a = Vector3::zeros();
            let mut tau_a_u = Vector3::zeros();
            let mut tau_b_u = Vector3::zeros();

            for qp in &cell.quad_points {
                let w_g = qp.weight * qp.s_a * qp.s_b;
                x_c_times_v_c += w_g * qp.pos.coords;

                let d_g = 0.5 * qp.weight * (qp.s_prime_a * qp.s_b * qp.grad_phi_a_world - qp.s_prime_b * qp.s_a * qp.grad_phi_b_world);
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
            cell.f_b = - f_a;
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

            cell.a_cc_pressure = time_increment * time_increment * (term_a + term_b);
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

            cell.a_cc_friction =
                1. / 3. * (time_increment * cell.tangential_projection * (term_a + term_b)).trace();
        }
    );
}

/// Accumulates, per body, the total contact force/torque implied by the
/// current pressure iterate `p` across all active cells touching that
/// body (as either `body_a` or `body_b`).
pub fn accumulate_extra_forces(
    active_cells: &[ContactCell],
    body_cell_index: &BodyCellIndex,
    p: &[f64],
    lambda: &[Vector3<f64>],
    boundaries: &[BoundaryType],
    extra_force: &mut [Vector3<f64>],
    extra_torque: &mut [Vector3<f64>],
) {
    zip_enumerate_mut!(
        mut [extra_force, extra_torque],
        ref [cells = active_cells, p = p, lambda = lambda, boundaries = boundaries, idx = body_cell_index],
        |body, force, torque| {
            let mut f = Vector3::zeros();
            let mut t = Vector3::zeros();
            for &(cell_idx, is_a) in idx.entries_for(body) {
                let c = &cells[cell_idx];
                let com_a = boundaries[c.body_a].motion().map(|m| m.center_of_mass());
                let com_b = boundaries[c.body_b].motion().map(|m| m.center_of_mass());
                let p_c = p[cell_idx];
                let lambda_c = lambda[cell_idx];
                if is_a {
                    f += p_c * c.f_a + lambda_c;
                    if let Some(com_a) = com_a {
                        t += p_c * c.tau_a_u + (c.volume_center - com_a).cross(&lambda_c);
                    }
                } else {
                    f += p_c * c.f_b - lambda_c;
                    if let Some(com_b) = com_b {
                        t += p_c * c.tau_b_u - (c.volume_center - com_b).cross(&lambda_c);
                    }
                }
            }
            *force = f;
            *torque = t;
        }
    );
}

pub fn compute_trial_velocities(
    boundaries: &[BoundaryType],
    time_increment: f64,
    extra_force: &[Vector3<f64>],
    extra_torque: &[Vector3<f64>],
    v_trial: &mut [Vector3<f64>],
    omega_trial: &mut [Vector3<f64>],
) {
    zip_enumerate_mut!(
        mut [v_trial, omega_trial],
        ref [boundary = boundaries, extra_force = extra_force, extra_torque = extra_torque, dt_ref = time_increment],
        |id, v, omega| {
            let (vv, oo) = match boundary[id].motion() {
                None => (Vector3::zeros(), Vector3::zeros()),
                Some(m) => (
                    m.trial_velocity(*dt_ref, &extra_force[id]),
                    m.trial_angular_velocity(*dt_ref, &extra_torque[id]),
                ),
            };
            *v = vv;
            *omega = oo;
        }
    );
}

/// `V_c^err(t+Δt) = -V_c(t) - Δt·V̇_c(t+Δt)` for a single cell, given the
/// per-body additional contact force/torque implied by the current
/// pressure iterate.
#[inline]
pub fn predicted_volume_error(
    active_cells: &[ContactCell],
    time_increment: f64,
    trial_velocity: &[Vector3<f64>],
    trial_angular_velocity: &[Vector3<f64>],
    v_err: &mut [f64],
) {
    zip_enumerate_mut!(
        mut [v_err],
        ref [cells = active_cells, v_trial = trial_velocity, omega_trial = trial_angular_velocity],
        |id, v_err| {
            *v_err = -cells[id].volume
                + time_increment
                    * (v_trial[cells[id].body_a].dot(&cells[id].f_a)
                        + omega_trial[cells[id].body_a].dot(&cells[id].tau_a_u)
                        + v_trial[cells[id].body_b].dot(&cells[id].f_b)
                        + omega_trial[cells[id].body_b].dot(&cells[id].tau_b_u));
        }
    );
}

/// `v_c^tang(t+Δt)` for a single cell.
#[inline]
pub fn predicted_tangential_velocity(
    active_cells: &[ContactCell],
    boundaries: &[BoundaryType],
    trial_velocity: &[Vector3<f64>],
    trial_angular_velocity: &[Vector3<f64>],
    v_tang: &mut [Vector3<f64>],
) {
    zip_enumerate_mut!(
        mut [v_tang],
        ref [cells = active_cells, v_trial = trial_velocity, omega_trial = trial_angular_velocity, boundaries = boundaries],
        |id, v_tang| {
            let cell = &cells[id];
            let point_velocity = |body: usize| -> Vector3<f64> {
                match boundaries[body].motion() {
                    Some(m) => {
                        v_trial[body]
                            + omega_trial[body].cross(&(cell.volume_center - m.center_of_mass()))
                    }
                    None => Vector3::zeros(),
                }
            };
            *v_tang = cell.tangential_projection
                * (point_velocity(cell.body_a) - point_velocity(cell.body_b));
        }
    );
}

/// Projected relaxed Jacobi step (p_c^{k+1} = max(0, p_c^k + α_c·V_c^err)),
/// with the `n_max` normalization needed since a contact cell couples
/// *two* bodies rather than linking a single particle to one body.
pub fn projected_jacobi(
    active_cells: &[ContactCell],
    body_cell_index: &BodyCellIndex,
    p: &[f64],
    v_err: &[f64],
    lambda: &[Vector3<f64>],
    v_tang: &[Vector3<f64>],
    n_bodies: usize,
    min_diagonal_element: f64,
    relaxation: f64,
    friction_coefficient: f64,
) -> (Vec<f64>, Vec<Vector3<f64>>) {
    let mut n_active = vec![0u32; n_bodies];
    zip_enumerate_mut!(
        mut [n_active],
        ref [idx = body_cell_index, p = p, v_err = v_err],
        |body, n| {
            *n = idx.entries_for(body)
                .iter()
                .filter(|&&(cell_idx, _)| v_err[cell_idx] < 0.0 || p[cell_idx] > 0.0)
                .count() as u32;
        }
    );

    (
        active_cells
            .iter()
            .zip(p.iter().zip(v_err.iter()))
            .map(|(cell, (&p_c, &verr_c))| {
                let n_max = n_active[cell.body_a].max(n_active[cell.body_b]).max(1) as f64;
                let alpha = relaxation / n_max / cell.a_cc_pressure.max(min_diagonal_element);

                // apply proximal operator -> clamp to set of allowed pressure
                (p_c - alpha * verr_c).max(0.0)
            })
            .collect(),
        active_cells
            .iter()
            .enumerate()
            .zip(lambda.iter().zip(v_tang.iter()))
            .map(|((cell_idx, cell), (&lambda_c, &v_tang_c))| {
                let n_max = n_active[cell.body_a].max(n_active[cell.body_b]).max(1) as f64;
                // let alpha = relaxation / n_max / cell.a_cc_friction.max(min_diagonal_element);
                let lambda_max_mag = friction_coefficient * p[cell_idx] * cell.f_a.norm();

                // λ*
                // apply proximal operator -> project and clamp to friction cone (projection is not necessary here, as v_tang_c is in the tangetial plane by construction)
                let lambda_c_star_raw = -v_tang_c / cell.a_cc_friction.max(min_diagonal_element);
                let lambda_c_star_raw_norm = lambda_c_star_raw.norm();
                let lambda_c_star = if lambda_c_star_raw_norm > lambda_max_mag {
                    lambda_max_mag * lambda_c_star_raw / lambda_c_star_raw_norm
                } else {
                    lambda_c_star_raw
                };

                // λ_{l+1}
                // apply proximal operator -> project and clamp to friction cone (projection is not necessary here, as v_tang_c is in the tangetial plane by construction)
                let lambda_c_new = lambda_c + relaxation / n_max * lambda_c_star;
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
