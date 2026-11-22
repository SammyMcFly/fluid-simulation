//! Implicit frictional boundary handling via volume maps
mod rigid_contact;

use std::slice::SliceIndex;

use nalgebra::{Isometry3, Matrix3, Point3, Vector3};
use parry3d_f64::mass_properties::MassProperties;
use parry3d_f64::math::Pose;
use parry3d_f64::query::PointQuery;
use parry3d_f64::shape::{Shape, TriMesh};
#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rigid_contact::{ContactIterate, ContactProblem, FRICTION_COEFFICIENT};

use crate::collision_detection::{BroadPhaseCD, BroadPhaseProxy, BvhBroadPhase, WorldAABB};
use crate::iteration::{FeatureIter, FeatureIterMut, zip_enumerate_mut};
use crate::lcp_solver::{LcpSolver, LcpSolverVariant};
use crate::neighbor_search::NeighborSearch;
use crate::render_info::{
    BoundaryMeshColoring, BoundarySampleColoring, BoundaryVisualization, RenderPose,
};
use crate::sph::boundary_handling::volume_map_boundary::rigid_contact::{
    BodyScratch, ContactIterate, ContactProblem, FRICTION_COEFFICIENT,
};
use crate::sph::boundary_handling::{
    Boundary, BoundaryCheckpoint, BoundaryConstructionError, BoundaryHandling, ForceOntoBoundary,
    RequestMode, RigidBodyMotion, RigidBodyMotionCheckpoint,
};
use crate::sph::kernel::{CubicBSpline3D, KernelFn};
use crate::sph::setup::input::{DynamicBoundaryDef, StaticBoundaryDef};
use crate::utilities::discretization::{
    CubicSerendipityDiscretization, DiscretizationError, EvaluationError,
    gauss_legendre_integrate_ball,
};
use crate::utilities::triangle_mesh::{MeshContainer, RenderMesh};
use crate::utilities::{euler_deg_to_quaternion, vector};

fn ball_volume(radius: f64) -> f64 {
    4.0 / 3.0 * std::f64::consts::PI * radius.powi(3)
}

#[derive(Debug, Default, Clone)]
pub struct VolumeMapBoundary<B: BroadPhaseCD = BvhBroadPhase> {
    boundaries: Vec<BoundaryType>,
    broad_phase: B,
    rest_density_grid_spacing: f64,
    kernel_support_radius: f64,
    contact_problem: ContactProblem,
    contact_iterate: ContactIterate,
}

impl<B: BroadPhaseCD> VolumeMapBoundary<B> {
    const GAUSS_LEGENDRE_QUADRATURE_DEGREE: usize = 30;

    const ITERATIONS_WARN_LIMIT: u32 = 100;

    const FB_TOLERANCE_PRESSURE: f64 = 1e-5;
    const FB_TOLERANCE_FRICTION: f64 = 1e-3;

    fn distance(signed_distance: f64, kernel_support_radius: f64) -> f64 {
        // // d1
        // let depth = 0.0;
        // signed_distance.abs() + depth * kernel_support_radius

        // // d2
        // let depth = 0.125;
        // (signed_distance + depth * kernel_support_radius).max(0.5 * kernel_support_radius)

        // d3
        let depth = 0.0;
        let sd_shift = 0.25;
        ((signed_distance + sd_shift * kernel_support_radius)
            .max(0.)
            .powi(4)
            + (0.5 * kernel_support_radius - depth * kernel_support_radius).powi(4))
        .powf(0.25)
            + depth * kernel_support_radius
    }

    fn distance_derivative(signed_distance: f64, kernel_support_radius: f64) -> f64 {
        // // d1
        // signed_distance.signum()

        // // d2
        // let depth = 0.125;
        // if signed_distance > (0.5 - depth) * kernel_support_radius {
        //     1.
        // } else {
        //     0.
        // }

        // d3
        let depth = 0.0;
        let sd_shift = 0.25;
        (signed_distance + sd_shift * kernel_support_radius)
            .max(0.)
            .powi(3)
            / ((signed_distance + sd_shift * kernel_support_radius)
                .max(0.)
                .powi(4)
                + (0.5 * kernel_support_radius - depth * kernel_support_radius).powi(4))
            .powf(0.75)
    }

    /// Generates fresh contact cells for the current configuration.
    ///
    /// Per cell, this evaluates both SDFs at a small set of fixed
    /// quadrature points (never re-queried after this call — positions
    /// are frozen for the entire Jacobi/NNCG solve of this time step) and
    /// caches everything needed to build the pressure LCP.
    fn generate_contact_cells(&mut self, time_increment: f64) {
        let proxies: Vec<BroadPhaseProxy<WorldAABB>> = self
            .boundaries
            .iter()
            .map(|b| BroadPhaseProxy {
                bounding_volume: b.world_aabb(),
                is_dynamic: b.is_dynamic(),
            })
            .collect();
        let pairs = self.broad_phase.colliding_pairs(&proxies);

        self.contact_problem = ContactProblem::prepare(
            &self.boundaries,
            &pairs,
            self.kernel_support_radius,
            time_increment,
        );

        self.contact_iterate.reset(self.contact_problem.len());
        self.reset_extra_forces();
    }

    fn converged(convergence_measurement: f64, tolerance: f64, solver_iteration: u32) -> bool {
        // println!(
        //     "convergence_measurement: {}, tolerance: {}, solver_iteration: {}",
        //     convergence_measurement, tolerance, solver_iteration
        // );
        if solver_iteration == Self::ITERATIONS_WARN_LIMIT {
            tracing::warn!("Solver exceeded {} iterations", Self::ITERATIONS_WARN_LIMIT);
        }
        if convergence_measurement < tolerance {
            return true;
        }
        false
    }

    /// Solves the rigid-rigid contact pressure LCP for all currently
    /// active cells via NNCG-accelerated Jacobi iteration (Probst &
    /// Teschner, Algorithm 2, extended with the SDF-quadrature-based
    /// `V_c^err`), and commits the resulting contact forces/torques onto
    /// the involved `RigidBodyMotion`s.
    ///
    /// Note: this only *adds* to `motion.force`/`motion.torque` — it does
    /// NOT call `step_forward_in_time`. The caller (`step_forward_in_time`
    /// of this `BoundaryHandling` impl) must still integrate afterwards.
    fn solve_for_p_c(&mut self, fb_tolerance_pressure: f64, fb_tolerance_friction: f64) {
        let problem = &self.contact_problem;
        let iterate = &mut self.contact_iterate;
        let n = problem.len();
        if n == 0 {
            return;
        }

        // ── Start: erster Jacobi-Schritt mit p = 0 ──
        iterate.reset(n);
        iterate.update_residuals(problem, &mut self.boundaries);
        let (p1, lambda1) = problem.jacobi_step(iterate);

        iterate.solver_p.start(&mut iterate.p, p1);
        iterate.solver_lambda.start(&mut iterate.lambda, lambda1);

        iterate.update_residuals(problem, &mut self.boundaries);

        // ── LcpSolver loop ──
        let mut solver_iteration = 0;
        while !(Self::converged(
            iterate.fb_pressure(problem),
            fb_tolerance_pressure,
            solver_iteration,
        ) && Self::converged(
            iterate.fb_friction(problem),
            fb_tolerance_friction,
            solver_iteration,
        )) {
            let pressure_ok = Self::converged(
                iterate.fb_pressure(problem),
                fb_tolerance_pressure,
                solver_iteration,
            );
            // let merit: f64 = self
            //     .v_err
            //     .iter()
            //     .map(|v| v.min(0.0).powi(2))
            //     .sum::<f64>()
            //     .sqrt();
            // tracing::info!(solver_iteration, merit, "merit");
            let (p_jacobi, lambda_jacobi) = problem.jacobi_step(iterate);

            // Friction first: friction cone uses the old p.
            {
                let p_old = &iterate.p;
                let cells = &problem.cells;
                iterate.solver_lambda.step(
                    &mut iterate.lambda,
                    lambda_jacobi,
                    false,
                    |i, candidate| {
                        let tangential = cells[i].tangential_projection * candidate;
                        let max_mag = FRICTION_COEFFICIENT * p_old[i] * cells[i].f_a.norm();
                        (tangential.norm() <= max_mag).then_some(tangential)
                    },
                );
            }
            iterate
                .solver_p
                .step(&mut iterate.p, p_jacobi, pressure_ok, |_, candidate| {
                    (candidate >= 0.0).then_some(candidate)
                });

            iterate.update_residuals(problem, &mut self.boundaries);

            solver_iteration += 1;
        }

        #[cfg(feature = "logging")]
        for (i, b) in self.boundaries.iter().enumerate() {
            if let Some(m) = b.motion() {
                let f = m.extra_force();
                let t = m.extra_torque();
                let mut f_p = Vector3::zeros();
                for (c, p) in problem.cells.iter().zip(&iterate.p) {
                    if c.body_a == i {
                        f_p += *p * c.f_a;
                    }
                    if c.body_b == i {
                        f_p += *p * c.f_b;
                    }
                }
                let n_cells = problem
                    .cells
                    .iter()
                    .filter(|c| c.body_a == i || c.body_b == i)
                    .count();
                let p_max = iterate.p.iter().cloned().fold(0.0, f64::max);
                tracing::debug!(
                    body = i,
                    f = ?f.as_slice(),
                    torque = ?t.as_slice(),
                    f_pressure = ?f_p.as_slice(),
                    weight = m.mass() * 9.81, // adapt to your gravity
                    n_cells,
                    p_max,
                    iterations = solver_iteration,
                    "CONTACT-WRENCH"
                );
            }
        }
        // tracing::info!("final solver_iteration: {}", solver_iteration);
        self.commit_extra_force_and_torque();
    }
}

impl<B: BroadPhaseCD> BoundaryHandling for VolumeMapBoundary<B> {
    fn new() -> Self {
        Self::default()
    }

    fn set_contact_solver(&mut self, variant: LcpSolverVariant) {
        self.contact_iterate.set_solver(variant);
    }

    fn is_empty(&self) -> bool {
        self.boundaries.is_empty()
    }

    fn add_static_boundary(
        &mut self,
        mesh: &mut MeshContainer,
        boundary: &StaticBoundaryDef,
        rest_density_grid_spacing: f64,
        kernel_support_radius: f64,
        progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<(), BoundaryConstructionError> {
        mesh.transform(
            &boundary.translation,
            &boundary.rotation_euler_deg,
            &boundary.scale,
        );
        let trimesh = mesh.trimesh();
        let dx = rest_density_grid_spacing * 4.; // TODO
        let fields = DiscretizedBoundaryFields::new(
            trimesh,
            dx,
            kernel_support_radius,
            Self::GAUSS_LEGENDRE_QUADRATURE_DEGREE,
            progress_cb,
        )
        .map_err(|_| BoundaryConstructionError::Interrupted)?;

        let local_aabb = trimesh.local_aabb();
        let bounding_box = LocalAABB {
            center: Point3::new(
                local_aabb.center().x,
                local_aabb.center().y,
                local_aabb.center().z,
            ),
            half_extents: Vector3::new(
                local_aabb.half_extents().x,
                local_aabb.half_extents().y,
                local_aabb.half_extents().z,
            ),
        };

        let boundary = BoundaryType::StaticBoundary {
            signed_distance_field: fields.signed_distance_field,
            volume_map: fields.volume_map,
            render_mesh: mesh.render_mesh(boundary.render_vertex_normals).clone(),
            render_mesh_id: boundary.boundary_id,
            boundary_neighbor_list: NeighborList::default(),
            boundary_neighbor_list_viscosity: NeighborList::default(),
            bounding_box,
        };
        self.rest_density_grid_spacing = rest_density_grid_spacing;
        self.kernel_support_radius = kernel_support_radius;
        self.boundaries.push(boundary);
        Ok(())
    }

    fn add_dynamic_boundary(
        &mut self,
        mesh: &mut MeshContainer,
        boundary: &DynamicBoundaryDef,
        rest_density_grid_spacing: f64,
        kernel_support_radius: f64,
        progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<(), BoundaryConstructionError> {
        mesh.transform(&[0., 0., 0.], &[0., 0., 0.], &boundary.scale);
        let trimesh = mesh.trimesh();
        // calc local center of mass, total mass and inertia tensor
        let mass_props: MassProperties = trimesh.mass_properties(boundary.density);
        // translate the mesh such that its local center of mass lies in the origin
        mesh.transform(
            &[
                -mass_props.local_com[0],
                -mass_props.local_com[1],
                -mass_props.local_com[2],
            ],
            &[0., 0., 0.],
            &[1., 1., 1.],
        );
        let trimesh = mesh.trimesh();
        // calc position of the center of mass in the global coordinate system
        let orientation = euler_deg_to_quaternion(boundary.rotation_euler_deg);
        let local_com_vec = Vector3::new(
            mass_props.local_com[0],
            mass_props.local_com[1],
            mass_props.local_com[2],
        );
        let global_center_of_mass = Point3::from(Vector3::from(boundary.translation))
            + orientation.transform_vector(&local_com_vec);
        // discretize the mesh
        let dx = rest_density_grid_spacing * 4.; // TODO
        let fields = DiscretizedBoundaryFields::new(
            trimesh,
            dx,
            kernel_support_radius,
            Self::GAUSS_LEGENDRE_QUADRATURE_DEGREE,
            progress_cb,
        )
        .map_err(|_| BoundaryConstructionError::Interrupted)?;

        let local_aabb = trimesh.local_aabb();
        let bounding_box = LocalAABB {
            center: Point3::new(
                local_aabb.center().x,
                local_aabb.center().y,
                local_aabb.center().z,
            ),
            half_extents: Vector3::new(
                local_aabb.half_extents().x,
                local_aabb.half_extents().y,
                local_aabb.half_extents().z,
            ),
        };

        let boundary = BoundaryType::DynamicBoundary {
            signed_distance_field: fields.signed_distance_field,
            volume_map: fields.volume_map,
            render_mesh: mesh.render_mesh(boundary.render_vertex_normals).clone(),
            render_mesh_id: boundary.boundary_id,
            state: Box::new(RigidBodyMotion::new(
                mass_props.mass(),
                nalgebra::Matrix3::from(mass_props.reconstruct_inertia_matrix().to_cols_array_2d()),
                nalgebra::Matrix3::from(
                    mass_props
                        .reconstruct_inverse_inertia_matrix()
                        .to_cols_array_2d(),
                ),
                global_center_of_mass,
                orientation,
                Vector3::from(boundary.velocity),
                Vector3::from(boundary.angular_velocity),
            )),
            boundary_neighbor_list: NeighborList::default(),
            boundary_neighbor_list_viscosity: NeighborList::default(),
            bounding_box,
        };
        self.rest_density_grid_spacing = rest_density_grid_spacing;
        self.kernel_support_radius = kernel_support_radius;
        self.boundaries.push(boundary);
        Ok(())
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
        search_range: f64,
        positions: &[Point3<f64>],
        kernel_support_radius: f64,
    ) {
        let num_samples = positions.len();

        #[derive(Clone, Copy, Debug)]
        enum DiscardReason {
            SdfOutOfRange,         // sd >= search_range
            SdfEvalFailed,         // Serendipity-Auswertung Err (Out of Bounds)
            SdfGradientDegenerate, // ‖∇Φ‖ ≈ 0
            VolumeZero,            // V <= 0 oder Volume-Map-Fehler
        }

        for b in &mut self.boundaries {
            struct PerParticleNeighbors {
                pos: Vec<Point3<f64>>,
                vel: Vec<Vector3<f64>>,
                vol: Vec<f64>,
                contr_grad: Vec<Vector3<f64>>,
                v_pos: Vec<Point3<f64>>,
                v_vel: Vec<Vector3<f64>>,
                v_vol: Vec<f64>,
                discard: Option<(DiscardReason, f64)>, // Grund + sd (falls bekannt)
                grad_norm: Option<(f64, f64)>,         // (sd, ‖∇Φ‖)
            }

            let results: Vec<PerParticleNeighbors> = positions
                .feature_iter()
                .map(|pos| {
                    let mut r = PerParticleNeighbors {
                        pos: Vec::new(),
                        vel: Vec::new(),
                        vol: Vec::new(),
                        contr_grad: Vec::new(),
                        v_pos: Vec::new(),
                        v_vel: Vec::new(),
                        v_vol: Vec::new(),
                        discard: None,
                        grad_norm: None,
                    };

                    let signed_distance = match b.signed_distance(pos) {
                        Ok(sd) if sd < search_range => sd,
                        Ok(sd) => {
                            r.discard = Some((DiscardReason::SdfOutOfRange, sd));
                            return r;
                        }
                        Err(_) => {
                            r.discard = Some((DiscardReason::SdfEvalFailed, f64::NAN));
                            return r;
                        }
                    };

                    let signed_distance_gradient = match b.signed_distance_gradient(pos) {
                        Ok(sdg) => sdg,
                        Err(_) => {
                            r.discard = Some((DiscardReason::SdfEvalFailed, signed_distance));
                            return r;
                        }
                    };
                    r.grad_norm = Some((signed_distance, signed_distance_gradient.norm()));
                    if signed_distance_gradient.norm() < 1e-6 {
                        r.discard = Some((DiscardReason::SdfGradientDegenerate, signed_distance));
                        return r;
                    }

                    let v_max = ball_volume(kernel_support_radius);
                    let (volume, volume_gradient) =
                        match (b.volume_map_value(pos), b.volume_map_gradient(pos)) {
                            // kein Beitrag (oder Interpolationsfehler) -> kein Nachbar
                            (Ok(v), Ok(g)) if v > 0. => {
                                if v >= v_max {
                                    (v_max, Vector3::zeros()) // Clamp excessive volumes due to cubic serendipity interpolation: value constant -> gradient 0
                                } else {
                                    (v, g)
                                }
                            }
                            _ => {
                                r.discard = Some((DiscardReason::VolumeZero, f64::NAN));
                                return r;
                            }
                        };

                    let point_on_boundary = pos
                        - signed_distance_gradient / signed_distance_gradient.norm()
                            * Self::distance(signed_distance, kernel_support_radius);

                    let r_vec = vector(&point_on_boundary, pos);
                    let d = r_vec.norm();
                    let dw_dd =
                        K::kernel_gradient(&Vector3::new(d, 0., 0.), kernel_support_radius).x;
                    let contr_grad = K::kernel_function(&r_vec, kernel_support_radius)
                        * volume_gradient
                        + volume
                            * dw_dd
                            * Self::distance_derivative(signed_distance, kernel_support_radius)
                            * signed_distance_gradient;

                    r.pos.push(point_on_boundary);
                    r.vel.push(b.body_velocity_at(&point_on_boundary));
                    r.vol.push(volume);
                    r.contr_grad.push(contr_grad);

                    #[cfg(feature = "logging")]
                    tracing::debug!(
                        "pos: {}, sd: {}, sdg: {:?}, vol: {}, point_ob: {:?}",
                        pos,
                        signed_distance,
                        signed_distance_gradient,
                        volume,
                        point_on_boundary
                    );

                    let vec_p_to_boundary = point_on_boundary - pos;
                    let mut vec_temp = Vector3::new(1., 0., 0.);
                    if (vec_p_to_boundary / vec_p_to_boundary.norm())
                        .dot(&vec_temp)
                        .abs()
                        > 0.9
                    {
                        vec_temp = Vector3::new(0., 1., 0.);
                    }
                    let t1 = vec_p_to_boundary.cross(&vec_temp);
                    let t2 = vec_p_to_boundary.cross(&t1);
                    let t1 = t1 / t1.norm();
                    let t2 = t2 / t2.norm();
                    let d = 0.5 * search_range;

                    let p_visc_1 = point_on_boundary + d * t1;
                    let p_visc_2 = point_on_boundary - d * t1;
                    let p_visc_3 = point_on_boundary + d * t2;
                    let p_visc_4 = point_on_boundary - d * t2;

                    r.v_pos
                        .extend_from_slice(&[p_visc_1, p_visc_2, p_visc_3, p_visc_4]);
                    r.v_vel.extend(&[
                        b.body_velocity_at(&p_visc_1),
                        b.body_velocity_at(&p_visc_2),
                        b.body_velocity_at(&p_visc_3),
                        b.body_velocity_at(&p_visc_4),
                    ]);
                    r.v_vol.extend_from_slice(&[0.25 * volume; 4]);

                    r
                })
                .collect();

            #[cfg(feature = "logging")]
            {
                let (mut gmin, mut gmax, mut n) = (f64::INFINITY, 0.0_f64, 0usize);
                for (r, pos) in results.iter().zip(positions) {
                    if let Some((sd, g)) = r.grad_norm
                        && sd < search_range
                    {
                        // Wandnähe = im Kernel-Support
                        gmin = gmin.min(g);
                        gmax = gmax.max(g);
                        n += 1;
                        if !(0.5..2.0).contains(&g) {
                            tracing::warn!(sd, grad_norm = g, ?pos, "eikonal deviation");
                        }
                    }
                }
                tracing::debug!(n, gmin, gmax, "grad norm near wall");
            }

            // Sequential write-back
            b.boundary_neighbor_list_mut()
                .rebuild(num_samples, 0, |nl| {
                    let (
                        neighbor_pos,
                        neighbor_vel,
                        neighbor_vol,
                        neighbor_contr_grad,
                        neighbor_indices,
                    ) = nl.neighbors_mut();
                    for (i, r) in results.iter().enumerate() {
                        for (j, (((pos, vel), vol), contr_grad)) in r
                            .pos
                            .iter()
                            .zip(&r.vel)
                            .zip(&r.vol)
                            .zip(&r.contr_grad)
                            .enumerate()
                        {
                            neighbor_pos[i].push(*pos);
                            neighbor_vel[i].push(*vel);
                            neighbor_vol[i].push(*vol);
                            neighbor_contr_grad[i].push(*contr_grad);
                            neighbor_indices[i].push(j);
                        }
                    }
                });

            let len = b.boundary_neighbor_list().len();

            b.boundary_neighbor_list_viscosity_mut()
                .rebuild(num_samples, len, |nl| {
                    let (
                        neighbor_v_pos,
                        neighbor_v_vel,
                        neighbor_v_vol,
                        _neighbor_v_contr_grad,
                        neighbor_v_indices,
                    ) = nl.neighbors_mut();
                    for (i, r) in results.iter().enumerate() {
                        for j in 0..(r.v_pos.len() / 4) {
                            let base = 4 * j;
                            for k in 0..4 {
                                neighbor_v_pos[i].push(r.v_pos[base + k]);
                                neighbor_v_vel[i].push(r.v_vel[base + k]);
                                neighbor_v_vol[i].push(r.v_vol[base + k]);
                            }
                            neighbor_v_indices[i].extend_from_slice(&[
                                base,
                                base + 1,
                                base + 2,
                                base + 3,
                            ]);
                        }
                    }
                });
        }
    }

    fn iter(&self) -> impl Iterator<Item = &dyn Boundary> + '_ {
        self.boundaries.iter().map(|b| b as &dyn Boundary)
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = &mut dyn Boundary> + '_ {
        self.boundaries.iter_mut().map(|b| b as &mut dyn Boundary)
    }

    #[cfg(feature = "parallel")]
    fn feature_iter(&self) -> impl IndexedParallelIterator<Item = &dyn Boundary> + '_ {
        self.boundaries.feature_iter().map(|b| b as &dyn Boundary)
    }

    #[cfg(not(feature = "parallel"))]
    fn feature_iter(&self) -> impl Iterator<Item = &dyn Boundary> + '_ {
        self.boundaries.feature_iter().map(|b| b as &dyn Boundary)
    }

    #[cfg(feature = "parallel")]
    fn feature_iter_mut(&mut self) -> impl IndexedParallelIterator<Item = &mut dyn Boundary> + '_ {
        self.boundaries
            .feature_iter_mut()
            .map(|b| b as &mut dyn Boundary)
    }

    #[cfg(not(feature = "parallel"))]
    fn feature_iter_mut(&mut self) -> impl Iterator<Item = &mut dyn Boundary> + '_ {
        self.boundaries
            .feature_iter_mut()
            .map(|b| b as &mut dyn Boundary)
    }

    fn add_force(&mut self, force: &ForceOntoBoundary) {
        if let Some(b) = self.boundaries.get_mut(force.id) {
            b.add_force(force);
        }
    }

    fn reset_extra_forces(&mut self) {
        self.boundaries.feature_iter_mut().for_each(|id_b| {
            id_b.reset_extra_force();
        });
    }

    fn add_extra_force(&mut self, force: &ForceOntoBoundary) {
        if let Some(b) = self.boundaries.get_mut(force.id) {
            b.add_extra_force(force);
        }
    }

    fn commit_extra_force_and_torque(&mut self) {
        self.boundaries.feature_iter_mut().for_each(|id_b| {
            id_b.commit_extra_force_and_torque();
        });
    }

    fn solve_contact_lcp(&mut self, time_increment: f64) {
        // Rigid-rigid contact: it adds to forces and torques to bodies due to contact handling.
        self.generate_contact_cells(time_increment);
        self.solve_for_p_c(Self::FB_TOLERANCE_PRESSURE, Self::FB_TOLERANCE_FRICTION);
    }

    fn step_forward_in_time(&mut self, time_increment: f64) {
        self.boundaries.feature_iter_mut().for_each(|id_b| {
            id_b.step_forward_in_time(time_increment);
        });
    }

    fn get_fluid_depth(&self, _fluid_volume: f64) -> f64 {
        0.
    }

    fn get_visualization(&self, selector: &BoundaryVisualization) -> BoundaryVisualization {
        match selector {
            BoundaryVisualization::TriangleMesh { coloring, .. } => {
                let coloring = match coloring {
                    BoundaryMeshColoring::Original => BoundaryMeshColoring::Original,
                    BoundaryMeshColoring::Uniform => BoundaryMeshColoring::Uniform,
                    BoundaryMeshColoring::BoundaryId { .. } => {
                        let ids = self
                            .boundaries
                            .feature_iter()
                            .map(|b| b.render_mesh_id())
                            .collect::<Vec<_>>();
                        let max_id = *ids.iter().max().unwrap_or(&0);
                        BoundaryMeshColoring::BoundaryId { ids, max_id }
                    }
                };
                BoundaryVisualization::TriangleMesh {
                    meshes: self
                        .boundaries
                        .feature_iter()
                        .map(|b| (b.render_mesh_local().clone(), b.render_pose()))
                        .collect(),
                    coloring,
                }
            }
            BoundaryVisualization::Samples { .. } => {
                tracing::error!("Cannot provide samples as there are none.");
                BoundaryVisualization::Samples {
                    positions: vec![],
                    coloring: BoundarySampleColoring::Uniform,
                }
            }
        }
    }

    fn get_checkpoint(&self) -> BoundaryCheckpoint {
        BoundaryCheckpoint {
            dynamic_states: self
                .boundaries
                .iter()
                .map(BoundaryType::checkpoint_state)
                .collect(),
        }
    }

    fn restore_from_checkpoint(&mut self, state: &BoundaryCheckpoint) {
        if self.boundaries.len() != state.dynamic_states.len() {
            #[cfg(feature = "logging")]
            tracing::warn!(
                "Boundary checkpoint has {} entries, but {} boundaries exist; \
                     skipping boundary restore.",
                state.dynamic_states.len(),
                self.boundaries.len()
            );
            return;
        }
        for (boundary, saved) in self.boundaries.iter_mut().zip(&state.dynamic_states) {
            boundary.restore_from_checkpoint(saved);
        }
    }
}

// ─── Discretized boundary fields and helper structs ------------------------

struct DiscretizedBoundaryFields {
    signed_distance_field: CubicSerendipityDiscretization,
    volume_map: CubicSerendipityDiscretization,
}

impl DiscretizedBoundaryFields {
    fn symmetric_domain(
        center: Point3<f64>,
        half_extents: Vector3<f64>,
        padding: f64,
        dx: f64,
    ) -> (Point3<f64>, Point3<f64>) {
        let n = |h: f64| (2.0 * (h + padding) / dx).ceil().max(1.0);
        let half =
            Vector3::new(n(half_extents.x), n(half_extents.y), n(half_extents.z)) * (0.5 * dx);
        (center - half, center + half)
    }

    /// Create new [`DiscretizedBoundaryFields`] from the given mesh and grid spacing.
    ///
    /// # Note on grid resolution
    ///
    /// Pruning operates node-based (sampling the 32 serendipity nodes per
    /// cell), not analytically. For at least one node to fall inside the
    /// relevant band (`±padding_sd`, or volume > 0), the node spacing
    /// (`dx / 3`) must be significantly smaller than both the band width and
    /// the smallest relevant object dimension. Otherwise, a cell that is
    /// actually affected can be discarded entirely by mistake (see the
    /// `is_empty()` check below for the runtime safeguard).
    ///
    /// Concretely: if `dx` is too coarse relative to `padding_sd` (or
    /// `padding_vm`) and the mesh's own size, every node of a cell can end up
    /// lying outside the padding band even though the surface geometrically
    /// passes right through that cell — causing the entire cell (and
    /// potentially the entire field) to be pruned as "outside", with no
    /// boundary samples ever being produced from it.
    fn new(
        trimesh: &TriMesh,
        dx: f64,
        kernel_support_radius: f64,
        quadrature_degree: usize,
        progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<Self, DiscretizationError> {
        #[cfg(feature = "logging")]
        tracing::info!("Start cubic serendipity discretization.");
        let identity = Pose::identity();
        let aabb = trimesh.aabb(&identity);
        let aabb_min = Point3::new(aabb.mins.x, aabb.mins.y, aabb.mins.z);
        let aabb_max = Point3::new(aabb.maxs.x, aabb.maxs.y, aabb.maxs.z);

        let padding_sd = 3.1 * kernel_support_radius; // addition of dx / 6. for volume maps gradient is not necessary as the additionally necessary region has volume 0 and failed signed distance function evaluation will be treated as volume 0
        let sd_field = TriangleMeshWrapper::new(trimesh);

        let center = Point3::from((aabb_min.coords + aabb_max.coords) * 0.5);
        let half_extents = (aabb_max - aabb_min) * 0.5;
        let (x_min, x_max) = Self::symmetric_domain(center, half_extents, padding_sd, dx);

        let sdfn = CubicSerendipityDiscretization::new(
            x_min,
            x_max,
            Some(-padding_sd),
            Some(padding_sd),
            dx,
            &|p| sd_field.signed_distance(p),
            None,
        )?;
        if sdfn.is_empty() {
            let [nx, ny, nz] = sdfn.cell_count();
            let node_spacing = sdfn.node_spacing();
            panic!(
                "Signed-distance field is completely empty after discretization: \
                 no interpolation node fell inside the padding band ±{padding_sd} \
                 around the mesh AABB [{aabb_min} .. {aabb_max}]. \
                 Grid: {nx}x{ny}x{nz} cell(s), dx = {dx}, node spacing = dx/3 = {node_spacing}. \
                 The node spacing must be small relative to the padding band width \
                 and the mesh's own size (roughly node_spacing <= padding / 2) for \
                 at least one node to survive pruning. \
                 Reduce `rest_density_grid_spacing` (dx) or increase `kernel_support_radius`."
            );
        }
        let sd_field_wrapped = SDFnWrapper::new(&sdfn);

        #[cfg(feature = "logging")]
        tracing::info!("Finished cubic serendipity discretization.");
        #[cfg(feature = "logging")]
        tracing::info!("Start volume integration.");

        let padding_vm = 2.1 * kernel_support_radius + dx / 6.0; // add dx / 6.0 so that the central difference can be evaluated with h = dx / 6.0

        let center = Point3::from((aabb_min.coords + aabb_max.coords) * 0.5);
        let half_extents = (aabb_max - aabb_min) * 0.5;
        let (x_min, x_max) = Self::symmetric_domain(center, half_extents, padding_vm, dx);

        let ball_vol = ball_volume(kernel_support_radius);
        let vm = CubicSerendipityDiscretization::new(
            x_min,
            x_max,
            None,
            None,
            dx,
            &|p| {
                sd_field_wrapped
                    .volume(p, kernel_support_radius, quadrature_degree)
                    .map(|v| v.clamp(0.0, ball_vol))
            },
            progress_cb,
        )?;
        if vm.is_empty() {
            let [nx, ny, nz] = vm.cell_count();
            let node_spacing = vm.node_spacing();
            panic!(
                "Volume map is completely empty after discretization: \
                 no interpolation node fell inside the padding band ±{padding_vm} \
                 around the mesh AABB [{aabb_min} .. {aabb_max}]. \
                 Grid: {nx}x{ny}x{nz} cell(s), dx = {dx}, node spacing = dx/3 = {node_spacing}. \
                 Reduce `rest_density_grid_spacing` (dx) or increase `kernel_support_radius`."
            );
        }

        #[cfg(feature = "logging")]
        tracing::info!("Finished volume integration.");

        Ok(DiscretizedBoundaryFields {
            signed_distance_field: sdfn,
            volume_map: vm,
        })
    }
}

struct TriangleMeshWrapper<'a> {
    boundary: &'a TriMesh,
    // max_dist: f64,
}

impl<'a> TriangleMeshWrapper<'a> {
    fn new(
        boundary: &'a TriMesh,
        // max_dist: f64,
    ) -> Self {
        Self {
            boundary,
            // max_dist,
        }
    }

    fn signed_distance(&self, point: &Point3<f64>) -> Result<f64, EvaluationError> {
        let pt = glam::DVec3::new(point.x, point.y, point.z);
        let (proj, feature) = self.boundary.project_local_point_and_get_feature(pt);
        let diff = pt - glam::DVec3::new(proj.point.x, proj.point.y, proj.point.z);
        let dist = diff.length();

        // Outward normal vector of feature:
        let n = self
            .boundary
            .feature_normal(feature)
            .expect("Could not get pseudo normal");
        if diff.dot(glam::DVec3::new(n.x, n.y, n.z)) < 0.0 {
            Ok(-dist)
        } else {
            Ok(dist)
        }
    }
}

struct SDFnWrapper<'a> {
    sdfn: &'a CubicSerendipityDiscretization,
    // max_dist: f64,
}

impl<'a> SDFnWrapper<'a> {
    fn new(sdfn: &'a CubicSerendipityDiscretization) -> Self {
        Self { sdfn }
    }

    fn volume(
        &self,
        point: &Point3<f64>,
        kernel_support_radius: f64,
        quadrature_degree: usize,
    ) -> Result<f64, EvaluationError> {
        let sd_center = match self.sdfn.function(point) {
            Ok(v) => v,
            Err(_) => return Ok(0.0), // pruned cell → outside band → treat as volume 0
        };

        // All points in the ball are farther away from the boundary than kernel support and therefore for all point the cubic_extension_fn is 0 → integral is exactly 0
        if sd_center >= 2.0 * kernel_support_radius {
            return Ok(0.0);
        }

        // For all points in the ball the cubic_extension_fn is 1 → integrand is the complete ball volume
        if sd_center <= -kernel_support_radius {
            return Ok(4.0 / 3.0 * std::f64::consts::PI * kernel_support_radius.powi(3));
        }

        gauss_legendre_integrate_ball(
            &|p| match self.sdfn.function(p) {
                Ok(sd) => Ok(cubic_extension_fn(sd, kernel_support_radius)),
                Err(e) => Err(e),
            },
            point,
            kernel_support_radius,
            quadrature_degree,
        )
    }
}

fn cubic_extension_fn(signed_distance: f64, kernel_support_radius: f64) -> f64 {
    if signed_distance >= kernel_support_radius {
        return 0.;
    }
    if signed_distance <= 0. {
        return 1.;
    }
    let r_vec = Vector3::new(signed_distance, 0., 0.);
    CubicBSpline3D::kernel_function(&r_vec, kernel_support_radius)
        / CubicBSpline3D::kernel_function(&Vector3::zeros(), kernel_support_radius)
}

/// `d/dx` of [`cubic_extension_fn`], i.e. `γ*'(x)`.
///
/// Derived in closed form from the known Monaghan cubic spline shape
/// (verified against Bender et al.'s `γ*` definition — Eq. 13), rather
/// than relying on an assumed derivative method on `CubicBSpline3D`.
fn cubic_extension_fn_derivative(signed_distance: f64, kernel_support_radius: f64) -> f64 {
    if signed_distance >= kernel_support_radius || signed_distance <= 0.0 {
        return 0.0;
    }
    let r_vec = Vector3::new(signed_distance, 0., 0.);
    CubicBSpline3D::kernel_gradient(&r_vec, kernel_support_radius).x
        / CubicBSpline3D::kernel_function(&Vector3::zeros(), kernel_support_radius)
}

// ─── Boundaries ───────────────────────────────────────────────

#[derive(Debug, Clone)]
pub enum BoundaryType {
    /// Static boundary
    StaticBoundary {
        signed_distance_field: CubicSerendipityDiscretization,
        volume_map: CubicSerendipityDiscretization,
        render_mesh: RenderMesh,
        render_mesh_id: u32,
        boundary_neighbor_list: NeighborList,
        boundary_neighbor_list_viscosity: NeighborList,
        bounding_box: LocalAABB,
    },
    /// Dynamic boundary: performs rigid-body motion with two-way coupling with fluid
    DynamicBoundary {
        signed_distance_field: CubicSerendipityDiscretization,
        volume_map: CubicSerendipityDiscretization,
        render_mesh: RenderMesh,
        render_mesh_id: u32,
        state: Box<RigidBodyMotion>,
        boundary_neighbor_list: NeighborList,
        boundary_neighbor_list_viscosity: NeighborList,
        bounding_box: LocalAABB,
    },
}

#[derive(Debug, Clone)]
pub struct LocalAABB {
    pub center: Point3<f64>,
    pub half_extents: Vector3<f64>,
}

impl Boundary for BoundaryType {
    fn center_of_mass(&self) -> Option<Point3<f64>> {
        match self {
            Self::StaticBoundary { .. } => None,
            Self::DynamicBoundary { state, .. } => Some(state.center_of_mass()),
        }
    }

    fn mass(&self) -> Option<f64> {
        match self {
            Self::StaticBoundary { .. } => None,
            Self::DynamicBoundary { state, .. } => Some(state.mass()),
        }
    }

    fn inv_inertia_world(&self) -> Option<Matrix3<f64>> {
        match self {
            Self::StaticBoundary { .. } => None,
            Self::DynamicBoundary { state, .. } => Some(state.inv_inertia_world()),
        }
    }

    /// Velocity at a point on the boundary.
    fn body_velocity_at(&self, position: &Point3<f64>) -> Vector3<f64> {
        match self {
            Self::StaticBoundary { .. } => Vector3::zeros(),
            Self::DynamicBoundary { state, .. } => state.velocity_at(position),
        }
    }

    fn calculate_predicted_velocities(&mut self, time_increment: f64) {
        match self {
            Self::StaticBoundary { .. } => {}
            Self::DynamicBoundary { state, .. } => {
                state.calcululate_predicted_velocities(time_increment)
            }
        }
    }

    fn predicted_velocity(&self) -> Vector3<f64> {
        match self {
            Self::StaticBoundary { .. } => Vector3::zeros(),
            Self::DynamicBoundary { state, .. } => state.predicted_velocity(),
        }
    }

    fn predicted_angular_velocity(&self) -> Vector3<f64> {
        match self {
            Self::StaticBoundary { .. } => Vector3::zeros(),
            Self::DynamicBoundary { state, .. } => state.predicted_angular_velocity(),
        }
    }

    fn add_force(&mut self, force: &ForceOntoBoundary) {
        match self {
            Self::StaticBoundary { .. } => {}
            Self::DynamicBoundary { state, .. } => {
                state.add_force(force);
            }
        }
    }

    fn add_extra_force(&mut self, force: &ForceOntoBoundary) {
        match self {
            Self::StaticBoundary { .. } => {}
            Self::DynamicBoundary { state, .. } => {
                state.add_extra_force(force);
            }
        }
    }

    fn reset_extra_force(&mut self) {
        match self {
            Self::StaticBoundary { .. } => {}
            Self::DynamicBoundary { state, .. } => {
                state.reset_extra_forces();
            }
        }
    }

    fn get_neighbors(&self, id: usize, mode: RequestMode) -> &[usize] {
        match mode {
            RequestMode::Normal => self.boundary_neighbor_list().get_neighbors(id),
            RequestMode::ViscosityAcceleration => {
                self.boundary_neighbor_list_viscosity().get_neighbors(id)
            }
        }
    }

    fn neighbor_position(&self, id: usize) -> &Point3<f64> {
        let num_neighbors = self.boundary_neighbor_list().len();
        if id < num_neighbors {
            self.boundary_neighbor_list().pos_now(id)
        } else {
            self.boundary_neighbor_list_viscosity()
                .pos_now(id - num_neighbors)
        }
    }

    fn neighbor_velocity(&self, id: usize) -> &Vector3<f64> {
        let num_neighbors = self.boundary_neighbor_list().len();
        if id < num_neighbors {
            self.boundary_neighbor_list().vel_now(id)
        } else {
            self.boundary_neighbor_list_viscosity()
                .vel_now(id - num_neighbors)
        }
    }

    fn neighbor_volume(&self, id: usize) -> f64 {
        let num_neighbors = self.boundary_neighbor_list().len();
        if id < num_neighbors {
            *self.boundary_neighbor_list().volume(id)
        } else {
            *self
                .boundary_neighbor_list_viscosity()
                .volume(id - num_neighbors)
        }
    }

    fn neighbor_contribution_gradients(&self, id: usize) -> &[Vector3<f64>] {
        self.boundary_neighbor_list().contr_grads_of(id)
    }
}

impl BoundaryType {
    /// Current pose mapping body/local frame -> world frame.
    /// Identity for static boundaries, since their fields are already
    /// baked into world space at construction time.
    fn pose(&self) -> Isometry3<f64> {
        match self {
            Self::StaticBoundary { .. } => Isometry3::identity(),
            Self::DynamicBoundary { state, .. } => state.pose(),
        }
    }

    fn motion(&self) -> Option<&RigidBodyMotion> {
        match self {
            Self::StaticBoundary { .. } => None,
            Self::DynamicBoundary { state, .. } => Some(state),
        }
    }

    fn motion_mut(&mut self) -> Option<&mut RigidBodyMotion> {
        match self {
            Self::StaticBoundary { .. } => None,
            Self::DynamicBoundary { state, .. } => Some(state),
        }
    }

    /// Signed distance at a WORLD-space point.
    fn signed_distance(&self, p_world: &Point3<f64>) -> Result<f64, EvaluationError> {
        match self {
            Self::StaticBoundary {
                signed_distance_field,
                ..
            } => signed_distance_field.function(p_world),
            Self::DynamicBoundary {
                signed_distance_field,
                state,
                ..
            } => {
                let p_local = state.world_to_local(p_world);
                signed_distance_field.function(&p_local)
            }
        }
    }

    /// Signed distance gradient at a WORLD-space point, returned in WORLD coords.
    fn signed_distance_gradient(
        &self,
        p_world: &Point3<f64>,
    ) -> Result<Vector3<f64>, EvaluationError> {
        match self {
            Self::StaticBoundary {
                signed_distance_field,
                ..
            } => signed_distance_field.gradient(p_world),
            Self::DynamicBoundary {
                signed_distance_field,
                state,
                ..
            } => {
                let p_local = state.world_to_local(p_world);
                let grad_local = signed_distance_field.gradient(&p_local)?;
                Ok(state.local_to_world_vector(&grad_local))
            }
        }
    }

    /// Volume-map value at a WORLD-space point.
    fn volume_map_value(&self, p_world: &Point3<f64>) -> Result<f64, EvaluationError> {
        match self {
            Self::StaticBoundary { volume_map, .. } => volume_map.function(p_world),
            Self::DynamicBoundary {
                volume_map, state, ..
            } => {
                let p_local = state.world_to_local(p_world);
                volume_map.function(&p_local)
            }
        }
    }

    /// Volume gradient at a WORLD-space point, returned in WORLD coords.
    fn volume_map_gradient(&self, p_world: &Point3<f64>) -> Result<Vector3<f64>, EvaluationError> {
        match self {
            Self::StaticBoundary { volume_map, .. } => volume_map.gradient(p_world),
            Self::DynamicBoundary {
                volume_map, state, ..
            } => {
                let p_local = state.world_to_local(p_world);
                let grad_local = volume_map.gradient(&p_local)?;
                Ok(state.local_to_world_vector(&grad_local))
            }
        }
    }

    /// Render mesh in body-frame (for static boundaries == world space).
    fn render_mesh_local(&self) -> &RenderMesh {
        match self {
            Self::StaticBoundary { render_mesh, .. } => render_mesh,
            Self::DynamicBoundary { render_mesh, .. } => render_mesh,
        }
    }

    fn render_pose(&self) -> RenderPose {
        RenderPose::from(self.pose())
    }

    fn render_mesh_id(&self) -> u32 {
        match self {
            Self::StaticBoundary { render_mesh_id, .. } => *render_mesh_id,
            Self::DynamicBoundary { render_mesh_id, .. } => *render_mesh_id,
        }
    }

    fn _render_mesh_id_mut(&mut self) -> &mut u32 {
        match self {
            Self::StaticBoundary { render_mesh_id, .. } => render_mesh_id,
            Self::DynamicBoundary { render_mesh_id, .. } => render_mesh_id,
        }
    }

    fn boundary_neighbor_list(&self) -> &NeighborList {
        match self {
            Self::StaticBoundary {
                boundary_neighbor_list,
                ..
            } => boundary_neighbor_list,
            Self::DynamicBoundary {
                boundary_neighbor_list,
                ..
            } => boundary_neighbor_list,
        }
    }

    fn boundary_neighbor_list_mut(&mut self) -> &mut NeighborList {
        match self {
            Self::StaticBoundary {
                boundary_neighbor_list,
                ..
            } => boundary_neighbor_list,
            Self::DynamicBoundary {
                boundary_neighbor_list,
                ..
            } => boundary_neighbor_list,
        }
    }

    fn boundary_neighbor_list_viscosity(&self) -> &NeighborList {
        match self {
            Self::StaticBoundary {
                boundary_neighbor_list_viscosity,
                ..
            } => boundary_neighbor_list_viscosity,
            Self::DynamicBoundary {
                boundary_neighbor_list_viscosity,
                ..
            } => boundary_neighbor_list_viscosity,
        }
    }

    fn boundary_neighbor_list_viscosity_mut(&mut self) -> &mut NeighborList {
        match self {
            Self::StaticBoundary {
                boundary_neighbor_list_viscosity,
                ..
            } => boundary_neighbor_list_viscosity,
            Self::DynamicBoundary {
                boundary_neighbor_list_viscosity,
                ..
            } => boundary_neighbor_list_viscosity,
        }
    }

    fn commit_extra_force_and_torque(&mut self) {
        match self {
            Self::StaticBoundary { .. } => {}
            Self::DynamicBoundary { state, .. } => {
                state.commit_extra_force_and_torque();
            }
        }
    }

    fn step_forward_in_time(&mut self, time_increment: f64) {
        match self {
            Self::StaticBoundary { .. } => {}
            Self::DynamicBoundary { state, .. } => {
                state.step_forward_in_time(time_increment);
            }
        }
    }

    fn checkpoint_state(&self) -> Option<RigidBodyMotionCheckpoint> {
        match self {
            Self::StaticBoundary { .. } => None,
            Self::DynamicBoundary { state, .. } => Some(state.get_checkpoint()),
        }
    }

    fn restore_from_checkpoint(&mut self, saved: &Option<RigidBodyMotionCheckpoint>) {
        match (self, saved) {
            (Self::DynamicBoundary { state, .. }, Some(saved)) => {
                state.restore_from_checkpoint(saved);
                // No cached `position`/`velocity` to refresh here: `find_boundary_samples`
                // recomputes boundary samples fresh from `signed_distance_field` /
                // `volume_map` via `state.world_to_local(...)` on every call, so the
                // restored `state` alone is sufficient.
            }
            (Self::StaticBoundary { .. }, None) => {}
            // Mismatch between the checkpoint and the current boundary setup
            // (e.g. scene changed between saving and resuming): ignore rather
            // than panic, but this indicates a stale checkpoint.
            _ => {
                #[cfg(feature = "logging")]
                tracing::warn!(
                    "Boundary checkpoint entry does not match boundary type \
                         (static vs. dynamic); skipping restore for this boundary."
                );
            }
        }
    }

    pub fn world_aabb(&self) -> WorldAABB {
        match self {
            BoundaryType::StaticBoundary { bounding_box, .. } => WorldAABB {
                min: bounding_box.center - (bounding_box.half_extents),
                max: bounding_box.center + (bounding_box.half_extents),
            },
            BoundaryType::DynamicBoundary {
                state,
                bounding_box,
                ..
            } => {
                let pose = state.pose(); // Isometry3: aktuelle Rotation + Translation
                let r = pose.rotation.to_rotation_matrix();

                // Komponentenweises |R| angewendet auf die lokalen Halbextents (Arvos Methode)
                let abs_r = r.matrix().abs();
                let world_half_extents = abs_r * (bounding_box.half_extents);

                let world_center = pose.transform_point(&Point3::from(bounding_box.center));

                WorldAABB {
                    min: world_center - world_half_extents,
                    max: world_center + world_half_extents,
                }
            }
        }
    }
}

// ─── NeighborList ───────────────────────────────────────────────

use neighbor_list::NeighborList;

mod neighbor_list {
    use super::*;

    /// Per-boundary list of fluid samples treated as neighbors, alongside
    /// their interpolated position/velocity/volume on the boundary surface.
    ///
    /// The only way to (re)populate this list is [`NeighborList::rebuild`],
    /// which resizes, clears, fills and flattens atomically — `resize`,
    /// `clear` and `flatten` are private to this module.
    #[derive(Debug, Clone, Default)]
    pub struct NeighborList {
        positions: Vec<Point3<f64>>,
        velocities: Vec<Vector3<f64>>,
        volumes: Vec<f64>,
        contr_grads: Vec<Vector3<f64>>,
        /// Flat neighbor list
        indices: Vec<usize>,
        /// Index list to point to start of the neighbor list of each sample
        offsets: Vec<usize>,
        /// Unflattened neighbor list which is necessary since there can exist many boundaries
        unflattened_positions: Vec<Vec<Point3<f64>>>,
        unflattened_velocities: Vec<Vec<Vector3<f64>>>,
        unflattened_volumes: Vec<Vec<f64>>,
        unflattened_contr_grads: Vec<Vec<Vector3<f64>>>,
        unflattened_indices: Vec<Vec<usize>>,
    }

    /// Transient handle granting mutable access to a [`NeighborList`]'s
    /// unflattened per-sample buffers — see [`super::NeighborList`]'s
    /// module-level counterpart in `neighbor_search` for the rationale.
    pub struct NeighborListBuilder<'a> {
        positions: &'a mut Vec<Vec<Point3<f64>>>,
        velocities: &'a mut Vec<Vec<Vector3<f64>>>,
        volumes: &'a mut Vec<Vec<f64>>,
        contr_grads: &'a mut Vec<Vec<Vector3<f64>>>,
        indices: &'a mut Vec<Vec<usize>>,
    }

    impl<'a> NeighborListBuilder<'a> {
        pub fn neighbors_mut(
            &mut self,
        ) -> (
            &mut Vec<Vec<Point3<f64>>>,
            &mut Vec<Vec<Vector3<f64>>>,
            &mut Vec<Vec<f64>>,
            &mut Vec<Vec<Vector3<f64>>>,
            &mut Vec<Vec<usize>>,
        ) {
            (
                self.positions,
                self.velocities,
                self.volumes,
                self.contr_grads,
                self.indices,
            )
        }
    }

    impl NeighborList {
        /// Total number of flattened neighbor entries across all samples in
        /// this list — i.e. the length of `positions`/`velocities`/`volumes`/
        /// `indices`, NOT the number of samples. Used by `BoundaryType::pos_now`/
        /// `vel_now`/`volume` as the offset separating this list's entries from
        /// a second list's (`boundary_neighbor_list` vs.
        /// `boundary_neighbor_list_viscosity`) in a combined global index space.
        ///
        /// Not to be confused with `neighbor_search::NeighborList::num_samples`,
        /// which counts samples rather than flattened entries.
        pub fn len(&self) -> usize {
            self.positions.len()
        }

        fn resize(&mut self, len: usize) {
            self.unflattened_positions.resize(len, Vec::new());
            self.unflattened_velocities.resize(len, Vec::new());
            self.unflattened_volumes.resize(len, Vec::new());
            self.unflattened_contr_grads.resize(len, Vec::new());
            self.unflattened_indices.resize(len, Vec::new());
        }

        fn clear(&mut self) {
            self.positions.clear();
            self.velocities.clear();
            self.volumes.clear();
            self.contr_grads.clear();
            self.indices.clear();
            self.offsets.clear();
            zip_enumerate_mut!(
                mut [self.unflattened_indices, self.unflattened_positions, self.unflattened_velocities, self.unflattened_volumes, self.unflattened_contr_grads],
                ref [],
                |_id, id_index, id_pos, id_vel, id_vol, id_con| {
                    id_index.clear();
                    id_pos.clear();
                    id_vel.clear();
                    id_vol.clear();
                    id_con.clear();
                }
            );
        }

        /// Flatten neighbor list
        fn flatten(&mut self, global_offset: usize) {
            self.positions.clear();
            self.velocities.clear();
            self.volumes.clear();
            self.contr_grads.clear();
            self.indices.clear();
            self.offsets.clear();

            let total_neighbors: usize = self.unflattened_indices.iter().map(|v| v.len()).sum();
            let num_particles = self.unflattened_indices.len();

            self.positions.reserve(total_neighbors);
            self.velocities.reserve(total_neighbors);
            self.volumes.reserve(total_neighbors);
            self.contr_grads.reserve(total_neighbors);
            self.indices.reserve(total_neighbors);
            self.offsets.reserve(num_particles + 1);

            self.offsets.push(0);
            if self.unflattened_contr_grads.is_empty() {
                // allow it to work without contr_grads
                for (((nbr_pos, nbr_vel), nbr_vol), idcs) in self
                    .unflattened_positions
                    .iter()
                    .zip(&self.unflattened_velocities)
                    .zip(&self.unflattened_volumes)
                    .zip(&self.unflattened_indices)
                {
                    let offset_bc_of_previous_samples_neighbors = self.positions.len();
                    self.positions.extend_from_slice(nbr_pos);
                    self.velocities.extend_from_slice(nbr_vel);
                    self.volumes.extend_from_slice(nbr_vol);
                    for &local_idx in idcs {
                        self.indices.push(
                            global_offset + offset_bc_of_previous_samples_neighbors + local_idx,
                        );
                    }
                    self.offsets.push(self.indices.len());
                }
            } else {
                for ((((nbr_pos, nbr_vel), nbr_vol), nbr_con), idcs) in self
                    .unflattened_positions
                    .iter()
                    .zip(&self.unflattened_velocities)
                    .zip(&self.unflattened_volumes)
                    .zip(&self.unflattened_contr_grads)
                    .zip(&self.unflattened_indices)
                {
                    let offset_bc_of_previous_samples_neighbors = self.positions.len();
                    self.positions.extend_from_slice(nbr_pos);
                    self.velocities.extend_from_slice(nbr_vel);
                    self.volumes.extend_from_slice(nbr_vol);
                    self.contr_grads.extend_from_slice(nbr_con);
                    for &local_idx in idcs {
                        self.indices.push(
                            global_offset + offset_bc_of_previous_samples_neighbors + local_idx,
                        );
                    }
                    self.offsets.push(self.indices.len());
                }
            }
        }

        /// Rebuilds this neighbor list from scratch for `num_samples` samples.
        ///
        /// `fill` receives `&mut self` to populate the per-sample buffers via
        /// [`Self::neighbors_mut`]. Resizing, clearing, filling and flattening
        /// happen atomically within this single call — an insane, intermediate
        /// state is never observable from outside this method, so `get_neighbors`
        /// /`pos_now`/`vel_now`/`volume` can only ever see a fully flattened,
        /// consistent list.
        pub fn rebuild(
            &mut self,
            num_samples: usize,
            global_offset: usize,
            fill: impl FnOnce(&mut NeighborListBuilder<'_>),
        ) {
            self.resize(num_samples);
            self.clear();
            let mut builder = NeighborListBuilder {
                positions: &mut self.unflattened_positions,
                velocities: &mut self.unflattened_velocities,
                volumes: &mut self.unflattened_volumes,
                contr_grads: &mut self.unflattened_contr_grads,
                indices: &mut self.unflattened_indices,
            };
            fill(&mut builder);
            self.flatten(global_offset);
        }

        /// Get indices of neighbor of sample with identifier 'id'
        pub fn get_neighbors(&self, id: usize) -> &[usize] {
            &self.indices[self.offsets[id]..self.offsets[id + 1]]
        }

        pub fn pos_now<I>(&self, id: I) -> &I::Output
        where
            I: SliceIndex<[Point3<f64>]>,
        {
            &self.positions[id]
        }

        pub fn vel_now<I>(&self, id: I) -> &I::Output
        where
            I: SliceIndex<[Vector3<f64>]>,
        {
            &self.velocities[id]
        }

        pub fn volume<I>(&self, id: I) -> &I::Output
        where
            I: SliceIndex<[f64]>,
        {
            &self.volumes[id]
        }

        pub fn contr_grads_of(&self, id: usize) -> &[Vector3<f64>] {
            &self.contr_grads[self.offsets[id]..self.offsets[id + 1]]
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        // ─── Helper functions ───────────────────────────────────────────────

        fn pos(x: f64, y: f64, z: f64) -> Point3<f64> {
            Point3::new(x, y, z)
        }

        fn vel(x: f64, y: f64, z: f64) -> Vector3<f64> {
            Vector3::new(x, y, z)
        }

        // ─── Construction / empty-state tests ────────────────────────────────

        #[test]
        fn default_is_empty() {
            let nl = NeighborList::default();
            assert_eq!(nl.len(), 0);
        }

        #[test]
        fn rebuild_from_default_grows_correctly() {
            // Mirrors actual production usage in `find_boundary_samples`:
            // `NeighborList::default()` is held across time steps, and the
            // first real call is `rebuild` growing it to the current sample
            // count.
            let mut nl = NeighborList::default();
            nl.rebuild(2, 0, |b| {
                let (positions, velocities, volumes, contr_grad, indices) = b.neighbors_mut();
                positions[0] = vec![pos(1., 0., 0.)];
                velocities[0] = vec![vel(0.1, 0., 0.)];
                volumes[0] = vec![0.5];
                contr_grad[0] = vec![Vector3::zeros()];
                indices[0] = vec![0];
            });

            assert_eq!(nl.len(), 1);
            assert_eq!(nl.get_neighbors(0), &[0]);
            assert_eq!(*nl.pos_now(0), pos(1., 0., 0.));
            assert_eq!(*nl.vel_now(0), vel(0.1, 0., 0.));
            assert_eq!(*nl.volume(0), 0.5);
            // Particle 1 has no neighbors
            assert_eq!(nl.get_neighbors(1), &[]);
        }

        // ─── flatten: ordering / consistency ─────────────────────────────────

        #[test]
        fn flatten_empty_list() {
            let mut nl = NeighborList::default();
            nl.rebuild(3, 0, |_| {
                // fill does nothing — no sample has any neighbors
            });

            assert_eq!(nl.len(), 0);
            for i in 0..3 {
                assert_eq!(nl.get_neighbors(i), &[]);
            }
        }

        #[test]
        fn rebuild_single_particle_with_neighbor() {
            let mut nl = NeighborList::default();
            nl.rebuild(1, 0, |b| {
                let (positions, velocities, volumes, contr_grad, indices) = b.neighbors_mut();
                positions[0] = vec![pos(2., 3., 4.)];
                velocities[0] = vec![vel(0.5, 0.6, 0.7)];
                volumes[0] = vec![1.25];
                contr_grad[0] = vec![Vector3::zeros()];
                indices[0] = vec![0];
            });

            assert_eq!(nl.get_neighbors(0), &[0]);
            assert_eq!(*nl.pos_now(0), pos(2., 3., 4.));
            assert_eq!(*nl.vel_now(0), vel(0.5, 0.6, 0.7));
            assert_eq!(*nl.volume(0), 1.25);
        }

        #[test]
        fn rebuild_multiple_particles_preserves_order() {
            let mut nl = NeighborList::default();
            nl.rebuild(2, 0, |b| {
                let (positions, velocities, volumes, contr_grad, indices) = b.neighbors_mut();
                positions[0] = vec![pos(1., 0., 0.), pos(2., 0., 0.)];
                velocities[0] = vec![vel(0.1, 0., 0.), vel(0.2, 0., 0.)];
                volumes[0] = vec![0.1, 0.2];
                contr_grad[0] = vec![Vector3::zeros()];
                indices[0] = vec![0, 1];

                positions[1] = vec![pos(9., 0., 0.)];
                velocities[1] = vec![vel(0.9, 0., 0.)];
                volumes[1] = vec![0.9];
                contr_grad[1] = vec![Vector3::zeros()];
                indices[1] = vec![0];
            });

            // Particle 0's two neighbors keep their relative order
            assert_eq!(*nl.pos_now(0), pos(1., 0., 0.));
            assert_eq!(*nl.pos_now(1), pos(2., 0., 0.));
            // Particle 1's single neighbor is appended after particle 0's data
            assert_eq!(*nl.pos_now(2), pos(9., 0., 0.));
            assert_eq!(*nl.volume(2), 0.9);
        }

        // ─── flatten: global_offset semantics (unique to volume_map_boundary) ───────

        #[test]
        fn flatten_applies_global_offset_uniformly() {
            // `global_offset` is added uniformly to every stored index, so
            // `id - global_offset` must always yield a valid index into this
            // list's own `pos_now`/`vel_now`/`volume` — this is exactly the
            // invariant `BoundaryType::pos_now`/`vel_now`/`volume` rely on when
            // dispatching between `boundary_neighbor_list` and
            // `boundary_neighbor_list_viscosity` by comparing `id` against the
            // first list's `len()`.
            let global_offset = 100;
            let mut nl = NeighborList::default();
            nl.rebuild(1, global_offset, |b| {
                let (positions, velocities, volumes, contr_grad, indices) = b.neighbors_mut();
                positions[0] = vec![pos(5., 5., 5.)];
                velocities[0] = vec![vel(1., 1., 1.)];
                volumes[0] = vec![0.42];
                contr_grad[0] = vec![Vector3::zeros()];
                indices[0] = vec![0];
            });

            let stored_id = nl.get_neighbors(0)[0];
            assert_eq!(stored_id, global_offset);

            let local_id = stored_id - global_offset;
            assert_eq!(*nl.pos_now(local_id), pos(5., 5., 5.));
            assert_eq!(*nl.vel_now(local_id), vel(1., 1., 1.));
            assert_eq!(*nl.volume(local_id), 0.42);
        }

        #[test]
        fn flatten_accumulates_offset_across_particles() {
            // The trickiest part of `flatten`'s bookkeeping: a later particle's
            // local neighbor index (0, 1, 2, ...) must be shifted by the number
            // of neighbor entries already flattened for *earlier* particles in
            // this same list — not just by `global_offset`. Particle 0 has 2
            // neighbors (occupying flat slots 0 and 1), so particle 1's first
            // neighbor (local index 0) must land at flat slot 2.
            let mut nl = NeighborList::default();
            nl.rebuild(2, 0, |b| {
                let (positions, velocities, volumes, contr_grad, indices) = b.neighbors_mut();
                positions[0] = vec![pos(1., 0., 0.), pos(2., 0., 0.)];
                velocities[0] = vec![vel(0., 0., 0.), vel(0., 0., 0.)];
                volumes[0] = vec![0., 0.];
                contr_grad[0] = vec![Vector3::zeros()];
                indices[0] = vec![0, 1];

                positions[1] = vec![pos(9., 9., 9.)];
                velocities[1] = vec![vel(0., 0., 0.)];
                volumes[1] = vec![0.];
                contr_grad[1] = vec![Vector3::zeros()];
                indices[1] = vec![0]; // local index 0 within particle 1's own data
            });

            assert_eq!(nl.get_neighbors(0), &[0, 1]);
            assert_eq!(nl.get_neighbors(1), &[2]);
            assert_eq!(*nl.pos_now(2), pos(9., 9., 9.));
        }

        // ─── resize / clear (direct access, same module as production code) ─

        #[test]
        fn resize_grows() {
            let mut nl = NeighborList::default();
            nl.rebuild(2, 0, |b| {
                let (positions, _, _, _, indices) = b.neighbors_mut();
                positions[0] = vec![pos(1., 0., 0.)];
                indices[0] = vec![0];
            });

            nl.resize(5);

            assert_eq!(nl.unflattened_indices.len(), 5);
            // Existing data preserved
            assert_eq!(nl.unflattened_indices[0], vec![0]);
            // New entries are empty
            for i in 2..5 {
                assert!(nl.unflattened_indices[i].is_empty());
                assert!(nl.unflattened_positions[i].is_empty());
            }
        }

        #[test]
        fn resize_shrinks() {
            let mut nl = NeighborList::default();
            nl.rebuild(5, 0, |b| {
                let (positions, _, _, _, indices) = b.neighbors_mut();
                positions[0] = vec![pos(1., 0., 0.)];
                indices[0] = vec![0];
            });

            nl.resize(2);

            assert_eq!(nl.unflattened_indices.len(), 2);
            assert_eq!(nl.unflattened_positions[0], vec![pos(1., 0., 0.)]);
        }

        #[test]
        fn clear_resets_all_unflattened_data() {
            let mut nl = NeighborList::default();
            nl.rebuild(2, 0, |b| {
                let (positions, velocities, volumes, contr_grad, indices) = b.neighbors_mut();
                positions[0] = vec![pos(1., 0., 0.)];
                velocities[0] = vec![vel(1., 0., 0.)];
                volumes[0] = vec![1.];
                contr_grad[0] = vec![Vector3::zeros()];
                indices[0] = vec![0];
            });

            nl.clear();

            assert!(nl.unflattened_positions.iter().all(|v| v.is_empty()));
            assert!(nl.unflattened_velocities.iter().all(|v| v.is_empty()));
            assert!(nl.unflattened_volumes.iter().all(|v| v.is_empty()));
            assert!(nl.unflattened_indices.iter().all(|v| v.is_empty()));
        }

        // ─── rebuild: shrink/grow and no-stale-data guarantees ──────────────

        #[test]
        fn rebuild_shrink_then_grow_has_no_stale_data() {
            // `resize` truncates when shrinking rather than caching removed
            // elements, so growing back must yield fresh, empty slots — not
            // stale data from before the shrink.
            let mut nl = NeighborList::default();
            nl.rebuild(3, 0, |b| {
                let (positions, _, _, _, indices) = b.neighbors_mut();
                for i in 0..3 {
                    positions[i] = vec![pos(i as f64, 0., 0.)];
                    indices[i] = vec![0];
                }
            });

            nl.rebuild(1, 0, |b| {
                let (positions, _, _, _, indices) = b.neighbors_mut();
                positions[0] = vec![pos(99., 0., 0.)];
                indices[0] = vec![0];
            });

            nl.rebuild(3, 0, |b| {
                let (positions, _, _, _, indices) = b.neighbors_mut();
                positions[0] = vec![pos(42., 0., 0.)];
                indices[0] = vec![0];
                // slots 1, 2 intentionally left untouched by `fill`
            });

            assert_eq!(nl.get_neighbors(0), &[0]);
            assert_eq!(*nl.pos_now(0), pos(42., 0., 0.));
            for i in 1..3 {
                assert_eq!(
                    nl.get_neighbors(i),
                    &[],
                    "slot {i} should be empty, not stale"
                );
            }
        }

        #[test]
        fn rebuild_fill_noop_clears_previous_data() {
            let mut nl = NeighborList::default();
            nl.rebuild(2, 0, |b| {
                let (positions, _, _, _, indices) = b.neighbors_mut();
                positions[0] = vec![pos(1., 0., 0.)];
                indices[0] = vec![0];
            });

            nl.rebuild(2, 0, |_| {
                // fill does nothing
            });

            assert_eq!(nl.get_neighbors(0), &[]);
            assert_eq!(nl.get_neighbors(1), &[]);
            assert_eq!(nl.len(), 0);
        }

        #[test]
        fn rebuild_called_twice_replaces_data() {
            let mut nl = NeighborList::default();
            nl.rebuild(1, 0, |b| {
                let (positions, velocities, volumes, contr_grad, indices) = b.neighbors_mut();
                positions[0] = vec![pos(1., 0., 0.)];
                velocities[0] = vec![vel(1., 0., 0.)];
                volumes[0] = vec![1.];
                contr_grad[0] = vec![Vector3::zeros()];
                indices[0] = vec![0];
            });

            nl.rebuild(1, 0, |b| {
                let (positions, velocities, volumes, contr_grad, indices) = b.neighbors_mut();
                positions[0] = vec![pos(2., 0., 0.), pos(3., 0., 0.)];
                velocities[0] = vec![vel(2., 0., 0.), vel(3., 0., 0.)];
                volumes[0] = vec![2., 3.];
                contr_grad[0] = vec![Vector3::zeros(), Vector3::zeros()];
                indices[0] = vec![0, 1];
            });

            assert_eq!(nl.get_neighbors(0), &[0, 1]);
            assert_eq!(*nl.pos_now(0), pos(2., 0., 0.));
            assert_eq!(*nl.pos_now(1), pos(3., 0., 0.));
        }

        // ─── data-consistency & range-indexing tests ─────────────────────────

        #[test]
        fn get_data_length_consistency() {
            let mut nl = NeighborList::default();
            nl.rebuild(4, 0, |b| {
                let (positions, velocities, volumes, contr_grad, indices) = b.neighbors_mut();
                positions[0] = vec![pos(1., 0., 0.), pos(2., 0., 0.), pos(3., 0., 0.)];
                velocities[0] = vec![vel(0., 0., 0.); 3];
                volumes[0] = vec![0.; 3];
                contr_grad[0] = vec![Vector3::zeros()];
                indices[0] = vec![0, 1, 2];

                positions[2] = vec![pos(4., 0., 0.); 4];
                velocities[2] = vec![vel(0., 0., 0.); 4];
                volumes[2] = vec![0.; 4];
                contr_grad[2] = vec![Vector3::zeros()];
                indices[2] = vec![0, 1, 2, 3];
            });

            let total: usize = (0..4).map(|i| nl.get_neighbors(i).len()).sum();
            assert_eq!(total, nl.positions.len());
            assert_eq!(total, nl.velocities.len());
            assert_eq!(total, nl.volumes.len());
            assert_eq!(total, nl.indices.len());
            assert_eq!(nl.offsets.len(), 5); // num_particles + 1
        }

        #[test]
        fn pos_now_vel_now_volume_support_range_indexing() {
            // `pos_now`/`vel_now`/`volume` are generic over `SliceIndex`, not
            // just `usize` — used by callers that want a contiguous slice
            // rather than a single element.
            let mut nl = NeighborList::default();
            nl.rebuild(1, 0, |b| {
                let (positions, velocities, volumes, contr_grad, indices) = b.neighbors_mut();
                positions[0] = vec![pos(1., 0., 0.), pos(2., 0., 0.), pos(3., 0., 0.)];
                velocities[0] = vec![vel(1., 0., 0.), vel(2., 0., 0.), vel(3., 0., 0.)];
                volumes[0] = vec![1., 2., 3.];
                contr_grad[0] = vec![Vector3::zeros()];
                indices[0] = vec![0, 1, 2];
            });

            assert_eq!(nl.pos_now(0..2), &[pos(1., 0., 0.), pos(2., 0., 0.)]);
            assert_eq!(nl.vel_now(1..3), &[vel(2., 0., 0.), vel(3., 0., 0.)]);
            assert_eq!(nl.volume(..), &[1., 2., 3.]);
        }

        #[test]
        fn large_neighbor_list() {
            let n = 1000;
            let mut nl = NeighborList::default();
            nl.rebuild(n, 0, |b| {
                let (positions, velocities, volumes, contr_grad, indices) = b.neighbors_mut();
                for i in 0..n {
                    positions[i] = vec![pos(i as f64, 0., 0.)];
                    velocities[i] = vec![vel(0., 0., 0.)];
                    volumes[i] = vec![1.0];
                    contr_grad[0] = vec![Vector3::zeros()];
                    indices[i] = vec![0];
                }
            });

            assert_eq!(nl.len(), n);
            for i in 0..n {
                assert_eq!(nl.get_neighbors(i), &[i]);
                assert_eq!(*nl.pos_now(i), pos(i as f64, 0., 0.));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::UnitQuaternion;
    use parry3d_f64::{math::Vec3, shape::TriMeshFlags};

    use super::*;

    // ─── ball_volume ────────────────────────────────────────────────

    #[test]
    fn ball_volume_zero_radius_is_zero() {
        assert_eq!(ball_volume(0.0), 0.0);
    }

    #[test]
    fn ball_volume_unit_radius() {
        let expected = 4.0 / 3.0 * std::f64::consts::PI;
        assert!((ball_volume(1.0) - expected).abs() < 1e-12);
    }

    #[test]
    fn ball_volume_scales_with_cube_of_radius() {
        // V(2r) = 8 * V(r), a basic sanity check on the r^3 scaling.
        let r = 0.7;
        assert!((ball_volume(2.0 * r) - 8.0 * ball_volume(r)).abs() < 1e-9);
    }

    // ─── cubic_extension_fn ─────────────────────────────────────────
    //
    // Deliberately tests only qualitative, kernel-formula-independent
    // properties (boundary values, monotonicity, continuity) rather than
    // exact numeric values — the precise `CubicBSpline3D::kernel_function`
    // polynomial isn't something I've verified in this conversation, so
    // hardcoding expected magnitudes here would risk asserting values I
    // can't actually justify.

    #[test]
    fn cubic_extension_fn_is_one_at_and_below_zero() {
        assert_eq!(cubic_extension_fn(0.0, 1.0), 1.0);
        assert_eq!(cubic_extension_fn(-0.5, 1.0), 1.0);
    }

    #[test]
    fn cubic_extension_fn_is_zero_at_and_beyond_support_radius() {
        assert_eq!(cubic_extension_fn(1.0, 1.0), 0.0);
        assert_eq!(cubic_extension_fn(1.5, 1.0), 0.0);
    }

    #[test]
    fn cubic_extension_fn_is_monotonically_decreasing_in_between() {
        let h = 1.0;
        let v1 = cubic_extension_fn(0.1 * h, h);
        let v2 = cubic_extension_fn(0.5 * h, h);
        let v3 = cubic_extension_fn(0.9 * h, h);
        assert!(v1 > v2, "{v1} should be > {v2}");
        assert!(v2 > v3, "{v2} should be > {v3}");
        assert!(v3 > 0.0 && v3 < 1.0);
    }

    #[test]
    fn cubic_extension_fn_approaches_zero_continuously_near_support_radius() {
        // Standard cubic B-spline SPH kernels vanish smoothly at their
        // compact support radius, so the ratio-based value just inside `h`
        // should already be close to the `0.0` returned for `sd >= h`.
        let h = 1.0;
        let just_inside = cubic_extension_fn(h - 1e-6, h);
        assert!(
            just_inside < 1e-3,
            "expected near-zero continuity at h, got {just_inside}"
        );
    }

    // ─── TriangleMeshWrapper::signed_distance ───────────────────────

    /// Cube of side length 2 centered at the origin, outward-facing
    /// winding — the same fixture used for `SampleBoundary` tests.
    fn cube_trimesh() -> TriMesh {
        let positions = vec![
            Vec3::new(1., 1., 1.),
            Vec3::new(1., 1., -1.),
            Vec3::new(1., -1., 1.),
            Vec3::new(1., -1., -1.),
            Vec3::new(-1., 1., 1.),
            Vec3::new(-1., 1., -1.),
            Vec3::new(-1., -1., 1.),
            Vec3::new(-1., -1., -1.),
        ];
        let indices: Vec<[u32; 3]> = vec![
            [4, 2, 0],
            [2, 7, 3],
            [6, 5, 7],
            [1, 7, 5],
            [0, 3, 1],
            [4, 1, 5],
            [4, 6, 2],
            [2, 6, 7],
            [6, 4, 5],
            [1, 3, 7],
            [0, 2, 3],
            [4, 0, 1],
        ];
        TriMesh::with_flags(
            positions,
            indices,
            TriMeshFlags::ORIENTED
                | TriMeshFlags::MERGE_DUPLICATE_VERTICES
                | TriMeshFlags::FIX_INTERNAL_EDGES,
        )
        .expect("valid cube mesh")
    }

    #[test]
    fn signed_distance_outside_is_positive_and_matches_face_distance() {
        let mesh = cube_trimesh();
        let wrapper = TriangleMeshWrapper::new(&mesh);
        let sd = wrapper.signed_distance(&Point3::new(2., 0., 0.)).unwrap();
        assert!((sd - 1.0).abs() < 1e-9);
    }

    #[test]
    fn signed_distance_inside_is_negative() {
        let mesh = cube_trimesh();
        let wrapper = TriangleMeshWrapper::new(&mesh);
        let sd = wrapper.signed_distance(&Point3::origin()).unwrap();
        assert!((sd - (-1.0)).abs() < 1e-9);
    }

    #[test]
    fn signed_distance_on_surface_is_near_zero() {
        let mesh = cube_trimesh();
        let wrapper = TriangleMeshWrapper::new(&mesh);
        let sd = wrapper.signed_distance(&Point3::new(1., 0., 0.)).unwrap();
        assert!(sd.abs() < 1e-9);
    }
    // ─── SDFnWrapper::volume ──────────────────────────────────────────
    //
    // Built directly via `CubicSerendipityDiscretization::new`'s public API
    // with a single cell (dx == domain size) and a CONSTANT signed-distance
    // function, rather than through a real mesh + AABB + padding pipeline.
    // This is deliberately fast (32 node evaluations to build the field) and
    // makes `volume()`'s three branches exactly predictable: a constant
    // field is reproduced EXACTLY everywhere by the discretization's
    // partition-of-unity property, so `sd_center` is known precisely.

    fn constant_sdfn(value: f64) -> CubicSerendipityDiscretization {
        CubicSerendipityDiscretization::new(
            Point3::new(-1., -1., -1.),
            Point3::new(1., 1., 1.),
            None,
            None,
            2.0, // dx == domain size -> single cell
            &move |_p: &Point3<f64>| Ok(value),
            None,
        )
        .unwrap()
    }

    #[test]
    fn sdfn_wrapper_volume_returns_zero_fully_outside_support() {
        let sdfn = constant_sdfn(0.5); // signed distance uniformly 0.5 (far outside)
        let wrapper = SDFnWrapper::new(&sdfn);
        let h = 0.1; // 2h = 0.2 <= 0.5 -> fast "fully outside" path
        let v = wrapper.volume(&Point3::origin(), h, 5).unwrap();
        assert_eq!(v, 0.0);
    }

    #[test]
    fn sdfn_wrapper_volume_returns_full_ball_when_fully_inside_support() {
        let sdfn = constant_sdfn(-0.5); // signed distance uniformly -0.5 (well inside)
        let wrapper = SDFnWrapper::new(&sdfn);
        let h = 0.1; // -h = -0.1 >= -0.5 -> fast "fully inside" path
        let v = wrapper.volume(&Point3::origin(), h, 5).unwrap();
        let expected = ball_volume(h);
        assert!((v - expected).abs() < 1e-12);
    }

    #[test]
    fn sdfn_wrapper_volume_integrates_via_quadrature_on_surface() {
        // sd = 0.0 uniformly: `cubic_extension_fn` is exactly 1.0 everywhere
        // (the `sd <= 0.` branch), so this exercises the real quadrature
        // code path while the expected result is still fully predictable —
        // the full ball volume, same as the "fully inside" fast path, just
        // computed the expensive way.
        let sdfn = constant_sdfn(0.0);
        let wrapper = SDFnWrapper::new(&sdfn);
        let h = 0.1; // 0.0 is neither >= 2h (0.2) nor <= -h (-0.1) -> quadrature
        let v = wrapper.volume(&Point3::origin(), h, 6).unwrap();
        let expected = ball_volume(h);
        assert!(
            (v - expected).abs() / expected < 1e-4,
            "expected ≈{expected}, got {v}"
        );
    }

    #[test]
    fn sdfn_wrapper_volume_treats_out_of_bounds_center_as_zero() {
        // A point far outside the sdfn's domain ([-1,1]^3) makes the initial
        // `sdfn.function(point)` lookup for `sd_center` return
        // `Err(OutOfBounds)`. Per the `// pruned cell → outside band → treat
        // as 0` comment, `volume()` treats this as "outside the support
        // band" and returns `Ok(0.0)` — it does NOT propagate the error.
        let sdfn = constant_sdfn(0.0);
        let wrapper = SDFnWrapper::new(&sdfn);
        let v = wrapper.volume(&Point3::new(100., 0., 0.), 0.1, 5).unwrap();
        assert_eq!(v, 0.0);
    }

    #[test]
    fn sdfn_wrapper_volume_propagates_error_when_integration_sphere_exceeds_domain() {
        // Contrasts with the previous test: here the CENTER lookup succeeds
        // (point is inside the domain), but the quadrature samples points
        // within radius `h` of it — some of which fall outside the domain
        // because the point is close to its boundary. Unlike the center
        // lookup, this error IS propagated, not converted to `Ok(0.0)`.
        let sdfn = constant_sdfn(0.0);
        let wrapper = SDFnWrapper::new(&sdfn);
        let h = 0.5; // large enough that the sphere exceeds the [-1,1]^3 domain
        let result = wrapper.volume(&Point3::new(0.95, 0., 0.), h, 5);
        assert!(matches!(result, Err(EvaluationError::OutOfBounds)));
    }

    // ─── BoundaryType: Normal-/Viscosity-Index-Offset-Konsistenz ────

    #[test]
    fn boundary_index_offset_is_consistent() {
        // Weißbox-Test: baut ein `BoundaryType::StaticBoundary` direkt
        // (ohne teure `add_static_boundary`-Diskretisierung) mit einem
        // linearen SDF (von der Serendipity-Interpolation nahezu exakt
        // reproduziert) und einem konstanten, positiven Volume-Map-Feld,
        // sodass ein einzelner Fluidpartikel nahe der Ebene sd(x)=0
        // zuverlässig sowohl Normal- als auch Viscosity-Nachbarn erzeugt.
        let sd_field = CubicSerendipityDiscretization::new(
            Point3::new(-1., -1., -1.),
            Point3::new(1., 1., 1.),
            None,
            None,
            2.0,                        // einzelne Zelle
            &|p: &Point3<f64>| Ok(p.x), // Ebene bei x = 0
            None,
        )
        .unwrap();
        let volume_map = CubicSerendipityDiscretization::new(
            Point3::new(-1., -1., -1.),
            Point3::new(1., 1., 1.),
            Some(0.),
            None,
            2.0,
            &|_p: &Point3<f64>| Ok(1.0),
            None,
        )
        .unwrap();

        let mut vm: VolumeMapBoundary = VolumeMapBoundary {
            boundaries: vec![BoundaryType::StaticBoundary {
                signed_distance_field: sd_field,
                volume_map,
                render_mesh: RenderMesh::default(), // ggf. anpassen, s. Hinweis unten
                render_mesh_id: 0,
                boundary_neighbor_list: NeighborList::default(),
                boundary_neighbor_list_viscosity: NeighborList::default(),
                bounding_box: LocalAABB {
                    center: Point3::origin(),
                    half_extents: Vector3::zeros(),
                },
            }],
            broad_phase: Default::default(),
            rest_density_grid_spacing: 0.0,
            kernel_support_radius: 0.2,
            contact_problem: ContactProblem::default(),
            contact_iterate: ContactIterate::default(),
        };

        let within_range = 0.5;
        let kernel_support_radius = 0.2;
        let mut ns = crate::neighbor_search::SpatialHashing::new(within_range);
        let positions = vec![Point3::new(0.1, 0.0, 0.0)];

        vm.rebuild_neighbor_list::<CubicBSpline3D>(
            &mut ns,
            within_range,
            &positions,
            kernel_support_radius,
        );

        let boundary = &vm.boundaries[0];
        let n_normal = boundary.boundary_neighbor_list().len();
        let n_visc = boundary.boundary_neighbor_list_viscosity().len();
        assert!(n_normal > 0, "expected at least one normal neighbor sample");
        assert!(
            n_visc > 0,
            "expected at least one viscosity neighbor sample"
        );

        for id in 0..positions.len() {
            for &nb in boundary.get_neighbors(id, RequestMode::Normal) {
                assert!(nb < n_normal, "Normal index {nb} >= {n_normal}");
                let _ = boundary.neighbor_volume(nb);
                let _ = boundary.neighbor_position(nb);
            }
            for &nb in boundary.get_neighbors(id, RequestMode::ViscosityAcceleration) {
                assert!(
                    (n_normal..n_normal + n_visc).contains(&nb),
                    "Viscosity index {nb} not in [{n_normal}, {})",
                    n_normal + n_visc
                );
                let _ = boundary.neighbor_volume(nb);
                let _ = boundary.neighbor_position(nb);
            }
        }
    }

    #[test]
    fn viscosity_neighbor_velocities_are_computed_per_point_not_hardcoded_to_zero() {
        // Regression test for a bug where the four viscosity-neighbor sample
        // points (`p_visc_1..4`) were correctly positioned via named `let`
        // bindings, but `r.v_vel` was populated with
        // `std::iter::repeat_n(Vector3::zero(), 4)` instead of actually
        // evaluating `b.velocity_at(&p_visc_i)` at each point
        // -- silently zeroing every boundary-viscosity velocity, regardless of
        // the boundary's actual motion.
        //
        // Requires a `DynamicBoundary`: for `StaticBoundary`,
        // `velocity_at_point_on_boundary` always returns `Vector3::zero()`
        // unconditionally, so the CORRECT result there is indistinguishable
        // from the bug -- a static fixture would pass under both the buggy and
        // fixed code.
        //
        // Uses BOTH nonzero linear and angular velocity so that (a) an
        // all-zero regression is caught immediately by the per-point equality
        // check below, and (b) a more subtle variant -- e.g. accidentally
        // evaluating `velocity_at_point_on_boundary(&point_on_boundary)` once
        // and reusing it for all four samples instead of each point's own --
        // is also caught, since the four sample points sit at geometrically
        // distinct offsets and nonzero angular velocity makes at least some of
        // their expected velocities differ.
        let sd_field = CubicSerendipityDiscretization::new(
            Point3::new(-1., -1., -1.),
            Point3::new(1., 1., 1.),
            None,
            None,
            2.0,
            &|p: &Point3<f64>| Ok(p.x), // plane at x = 0
            None,
        )
        .unwrap();
        let volume_map = CubicSerendipityDiscretization::new(
            Point3::new(-1., -1., -1.),
            Point3::new(1., 1., 1.),
            Some(0.),
            None,
            2.0,
            &|_p: &Point3<f64>| Ok(1.0),
            None,
        )
        .unwrap();

        let linear_velocity = Vector3::new(1.0, 0.0, 0.0);
        let angular_velocity = Vector3::new(0.0, 0.0, 2.0);
        let center_of_mass = Point3::origin();

        // Identity inertia tensors + identity orientation make the DERIVED
        // `angular_velocity()` (used internally by `velocity_at_point`) equal
        // the raw input `angular_velocity` exactly -- see
        // `RigidBodyMotion::update_derived_variables`: with R = I and
        // I_body = I_body_inv = identity, `inertia_tensor_inv_world` collapses
        // to identity too, so no distortion needs to be accounted for below.
        let state = RigidBodyMotion::new(
            1.0,
            nalgebra::Matrix3::identity(),
            nalgebra::Matrix3::identity(),
            center_of_mass,
            UnitQuaternion::identity(),
            linear_velocity,
            angular_velocity,
        );

        let mut vm: VolumeMapBoundary = VolumeMapBoundary {
            boundaries: vec![BoundaryType::DynamicBoundary {
                signed_distance_field: sd_field,
                volume_map,
                render_mesh: RenderMesh::default(),
                render_mesh_id: 0,
                state: Box::new(state),
                boundary_neighbor_list: NeighborList::default(),
                boundary_neighbor_list_viscosity: NeighborList::default(),
                bounding_box: LocalAABB {
                    center: Point3::new(0.0, 0.0, 0.0),
                    half_extents: Vector3::new(0.0, 0.0, 0.0),
                },
            }],
            broad_phase: Default::default(),
            rest_density_grid_spacing: 0.0,
            kernel_support_radius: 0.0,
            contact_problem: ContactProblem::default(),
            contact_iterate: ContactIterate::default(),
        };

        let within_range = 0.5;
        let kernel_support_radius = 0.2;
        let mut ns = crate::neighbor_search::SpatialHashing::new(within_range);
        let positions = vec![Point3::new(0.1, 0.0, 0.0)];

        vm.rebuild_neighbor_list::<CubicBSpline3D>(
            &mut ns,
            within_range,
            &positions,
            kernel_support_radius,
        );

        let boundary = &vm.boundaries[0];
        let n_normal = boundary.boundary_neighbor_list().len();
        let n_visc = boundary.boundary_neighbor_list_viscosity().len();
        assert_eq!(
            n_visc, 4,
            "expected exactly 4 viscosity sample points (p_visc_1..4) for the \
             single fluid particle in range"
        );

        // Independently recompute the expected velocity at each viscosity
        // sample's ACTUAL reported position, via the standard rigid-body
        // kinematics formula `v_p = v_cm + omega x (p - r_cm)` -- exactly what
        // `velocity_at_point_on_boundary(&p_visc_i)` should evaluate to for
        // each point. Comparing against the ACTUAL returned `pos` (rather than
        // hand-derived expected positions) makes this assertion independent of
        // any signed-distance-field interpolation imprecision -- both sides of
        // the comparison use the same `pos`, so only the VELOCITY computation
        // is actually being tested.
        let expected_velocity_at =
            |p: &Point3<f64>| linear_velocity + angular_velocity.cross(&(p - center_of_mass));

        let mut velocities = Vec::with_capacity(n_visc);
        for local_id in 0..n_visc {
            let global_id = n_normal + local_id;
            let pos = *boundary.neighbor_position(global_id);
            let vel = *boundary.neighbor_velocity(global_id);
            let expected = expected_velocity_at(&pos);

            assert!(
                (vel - expected).norm() < 1e-9,
                "viscosity sample {local_id} at {pos:?}: expected velocity {expected:?}, got {vel:?} \
                 -- this is exactly the symptom of hardcoding v_vel to Vector3::zero()"
            );
            velocities.push(vel);
        }

        // Direct symptom of the original bug: every sample's velocity was
        // hardcoded to exactly zero, regardless of the boundary's actual motion.
        assert!(
            velocities.iter().any(|v| v.norm() > 1e-6),
            "all viscosity sample velocities are ~zero -- looks like the \
             std::iter::repeat_n(Vector3::zero(), 4) regression"
        );

        // With nonzero angular velocity and geometrically distinct sample
        // points, the velocities must not all coincide -- guards against a
        // subtler variant that assigns one point's velocity to all four
        // samples instead of each one evaluating its own position.
        let first = velocities[0];
        assert!(
            velocities.iter().any(|v| (v - first).norm() > 1e-9),
            "all four viscosity sample velocities are identical despite nonzero \
             angular velocity and distinct sample positions -- expected each \
             p_visc_i to get its OWN velocity_at_point_on_boundary(&p_visc_i)"
        );
    }

    #[test]
    fn cube_contact_gradient_has_no_lateral_bias() {
        let mesh = cube_trimesh(); // side 2, centered at the origin
        let (dx, h) = (0.35, 0.2);
        let f = DiscretizedBoundaryFields::new(&mesh, dx, h, 4, None).unwrap();
        let n = 41;
        let c = |t: usize| -1.3 + 2.6 * t as f64 / (n as f64 - 1.0); // symmetric about 0
        let (mut sx, mut sy, mut sabs) = (0.0, 0.0, 0.0);
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let p = Point3::new(c(i), c(j), c(k));
                    let (Ok(phi), Ok(g)) = (
                        f.signed_distance_field.function(&p),
                        f.signed_distance_field.gradient(&p),
                    ) else {
                        continue;
                    };
                    // same weight as s_prime in build_contact_cell (scaling = 2)
                    let w = 2.0 * cubic_extension_fn_derivative(2.0 * phi + h, h);
                    sx += w * g.x;
                    sy += w * g.y;
                    sabs += (w * g.x).abs() + (w * g.y).abs();
                }
            }
        }
        assert!(
            (sx.abs() + sy.abs()) < 1e-6 * sabs,
            "lateral bias: sx={sx}, sy={sy}"
        );
    }
}

mod rigid_contact {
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
                    let lambda_c_star_raw =
                        -v_tang_c / cell.a_cc_friction.max(min_diagonal_element);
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
}
