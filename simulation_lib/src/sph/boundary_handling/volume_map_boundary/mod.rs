//! Implicit frictional boundary handling via volume maps
mod field_cache;
mod rigid_contact;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::slice::SliceIndex;
use std::sync::Arc;

use field_cache::FieldCache;
use nalgebra::{Isometry3, Matrix3, Point3, Vector3};
use parry3d_f64::mass_properties::MassProperties;
use parry3d_f64::math::Pose;
use parry3d_f64::query::PointQuery;
use parry3d_f64::shape::{Shape, TriMesh};
#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};

use crate::collision_detection::{BroadPhaseCD, BroadPhaseProxy, BvhBroadPhase, WorldAABB};
use crate::iteration::{FeatureIter, FeatureIterMut, zip_enumerate_mut};
use crate::neighbor_search::NeighborSearch;
use crate::render_info::{
    BoundaryMeshColoring, BoundarySampleColoring, BoundaryVisualization, RenderPose,
};
use crate::sph::boundary_handling::volume_map_boundary::rigid_contact::{
    CONTACT_SDF_SCALING, accumulate_extra_forces, predicted_tangential_velocity,
    predicted_volume_error,
};
use crate::sph::boundary_handling::{
    Boundary, BoundaryCheckpoint, BoundaryConstructionError, BoundaryFeature, BoundaryHandling,
    ContactInspectable, ContactLcpMerit, ContactLcpResiduals, ContactLcpVariables, FluidDepthModel,
    ForceOntoBoundary, RequestMode, RigidBodyContactProtocol, RigidBodyMotion,
    RigidBodyMotionCheckpoint, RigidBodyMotionHandling, SignedDistanceQueryable,
};
use crate::sph::kernel::{CubicBSpline3D, KernelFn};
use crate::sph::setup::input::{DynamicBoundaryDef, StaticBoundaryDef};
use crate::utilities::discretization::{
    CubicSerendipityDiscretization, DiscretizationError, EvaluationError,
    gauss_legendre_integrate_ball,
};
use crate::utilities::triangle_mesh::{MeshContainer, RenderMesh, count_topology_defects};
use crate::utilities::{ball_volume, euler_deg_to_quaternion, vector};
use rigid_contact::ContactProblem;

/// Positive signed-distance margin (in units of the kernel support radius).
///
/// Volume-map quadrature at a center with signed distance just below `2h`
/// reaches up to `3h` on the positive side, so the SDF is stored out to this
/// value. It also determines the spatial padding for outward-facing meshes,
/// whose solid lies inside the mesh AABB.
const BOUNDARY_SIGNED_DISTANCE_POSITIVE_MARGIN: f64 = 3.1;

/// Negative signed-distance margin magnitude (in units of the kernel support
/// radius).
///
/// Volume-map quadrature at a center with signed distance just above `-h`
/// reaches down to `-2h` on the negative side. It also determines the spatial
/// padding for inward-facing meshes (whose solid lies outside the mesh AABB)
/// and the AABB inflation for contact generation.
const BOUNDARY_SIGNED_DISTANCE_NEGATIVE_MARGIN: f64 = 2.1;

/// Volume map parameters
#[derive(Debug, Clone, PartialEq)]
pub struct VmParameters {
    /// Cell size of cubic serendipity field discretization of
    /// signed distance field and volume map.
    pub cubic_serendipity_cell_size: f64,

    /// Degree of the Gauss–Legendre quadrature rule used to build volume
    /// maps and signed-distance fields (`VolumeMapBoundary`).
    ///
    /// Higher degrees resolve the boundary geometry more accurately but
    /// make the setup more expensive. Must be at least `1`.
    pub volume_map_quadrature_degree: usize,

    /// Degree of the Gauss–Legendre quadrature rule used to integrate the
    /// rigid contact cells (`VolumeMapBoundary`).
    ///
    /// Higher degrees integrate the contact pressure more accurately at
    /// higher cost per contact solve. Must be at least `1`.
    pub contact_quadrature_degree: usize,

    /// Edge length of the rigid contact cells, in units of the kernel
    /// support radius (`VolumeMapBoundary`).
    ///
    /// Smaller cells resolve the contact pressure distribution more finely
    /// at the cost of more contact unknowns per solve. Should be positive.
    pub contact_cell_size_factor: f64,

    /// Optional directory for the persistent field cache
    /// (`volume_map_cache` parameter key).
    ///
    /// When set, the discretized signed-distance fields and volume maps of
    /// all boundaries are stored on disk, content-addressed, and reused by
    /// later simulations with identical geometry and discretization
    /// parameters — set it to skip the expensive Gauss–Legendre setup on
    /// restarts. `None` (the default) keeps everything in memory only:
    /// identical objects within a scene still share their fields, but
    /// nothing persists between runs.
    ///
    /// The path is resolved relative to the working directory the
    /// simulation is started from.
    pub cache_dir: Option<PathBuf>,
}

impl Default for VmParameters {
    fn default() -> Self {
        Self {
            cubic_serendipity_cell_size: 4.0,
            volume_map_quadrature_degree: 30,
            contact_quadrature_degree: 4,
            contact_cell_size_factor: 0.5,
            cache_dir: None,
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct VolumeMapBoundary<B: BroadPhaseCD = BvhBroadPhase> {
    boundaries: Vec<BoundaryType>,
    broad_phase: B,
    rest_density_grid_spacing: f64,
    kernel_support_radius: f64,
    /// Discretization cell size, quadrature degrees and contact-cell
    /// size factor configured via [`BoundaryHandling::configure`]. `Default`
    /// reproduces the previously hard-coded values, so an unconfigured handling keeps
    /// its old behavior.
    numerics: VmParameters,
    /// Content-addressed cache for the discretized fields: shares one set of
    /// fields between identical objects of a scene (memory tier) and,
    /// when [`VmParameters::cache_dir`] is set, persists them across
    /// simulations (disk tier). See [`field_cache`] for the key definition
    /// and the failure semantics.
    field_cache: FieldCache,
    contact_problem: ContactProblem,
    /// Resolved scene-level fluid-depth model (the `fluid_depth` TOML key,
    /// `None` when no boundary declares it). See
    /// [`BoundaryHandling::get_fluid_depth`].
    fluid_depth: Option<FluidDepthModel>,
}

impl<B: BroadPhaseCD> VolumeMapBoundary<B> {
    fn distance(signed_distance: f64, kernel_support_radius: f64) -> f64 {
        // // d1
        // let depth = 0.0;
        // signed_distance.abs() + depth * kernel_support_radius

        // // d2
        // let depth = 0.125;
        // (signed_distance + depth * kernel_support_radius).max(0.5 * kernel_support_radius)

        // d3
        // let depth = 0.25; // can be unstable
        let depth = 0.125; // can be unstable
        // let depth = 0.;
        // let sd_shift = 0.25; // can be unstable
        let sd_shift = 0.125;
        // let sd_shift = 0.0;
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
        // let depth = 0.25; // can be unstable
        let depth = 0.125; // can be unstable
        // let depth = 0.;
        // let sd_shift = 0.25; // can be unstable
        let sd_shift = 0.125;
        // let sd_shift = 0.0;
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
        let margin = BOUNDARY_SIGNED_DISTANCE_NEGATIVE_MARGIN * self.kernel_support_radius;
        let proxies: Vec<BroadPhaseProxy<WorldAABB>> = self
            .boundaries
            .iter()
            .map(|b| BroadPhaseProxy {
                bounding_volume: b.world_aabb(margin),
                is_dynamic: b.is_dynamic(),
            })
            .collect();
        let pairs = self.broad_phase.colliding_pairs(&proxies);

        self.contact_problem.prepare(
            &self.boundaries,
            &pairs,
            self.kernel_support_radius,
            self.numerics.contact_cell_size_factor,
            self.numerics.contact_quadrature_degree,
            time_increment,
        );
    }
}

impl<B: BroadPhaseCD> BoundaryHandling for VolumeMapBoundary<B> {
    const NAME: &'static str = "VolumeMapBoundary";

    fn new() -> Self {
        Self::default()
    }

    fn configure(&mut self, numerics: &VmParameters) {
        self.numerics = numerics.clone();
        self.field_cache.set_dir(numerics.cache_dir.clone());
    }

    fn is_empty(&self) -> bool {
        self.boundaries.is_empty()
    }

    fn get_fluid_depth(&self, fluid_volumes: &BTreeMap<u32, f64>) -> f64 {
        self.fluid_depth
            .as_ref()
            .map_or(0., |model| model.depth(fluid_volumes))
    }

    fn set_fluid_depth_model(&mut self, model: FluidDepthModel) {
        // A second store contradicts the scene-level uniqueness validation
        // in `SystemConstructor::new`; never a reason to fail a simulation
        // that far in, so warn and let the latest declaration win.
        if self.fluid_depth.replace(model).is_some() {
            tracing::warn!(
                "fluid_depth model stored twice on VolumeMapBoundary; \
                           the scene-level uniqueness check should have rejected this"
            );
        }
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
        let trimesh = mesh
            .try_trimesh()
            .map_err(|e| BoundaryConstructionError::MeshBuild {
                boundary_id: boundary.boundary_id,
                message: e.to_string(),
            })?;
        let (open_edges, bad_edges) = count_topology_defects(trimesh);
        if open_edges + bad_edges > 0 {
            tracing::warn!(
                boundary_id = boundary.boundary_id,
                open_edges,
                bad_edges,
                "static boundary mesh is not closed/consistently oriented: the SDF sign \
                 is discontinuous beyond the open rim and the volume map is only a \
                 one-sided slab; expect leaks"
            );
        }
        let bounding_box = LocalAABB::build(trimesh);

        let cell_size_factor = boundary
            .cubic_serendipity_cell_size
            .unwrap_or(self.numerics.cubic_serendipity_cell_size);
        let dx = rest_density_grid_spacing * cell_size_factor;
        let fields = self
            .field_cache
            .get_or_build(
                trimesh,
                bounding_box.faces_inward,
                dx,
                kernel_support_radius,
                self.numerics.volume_map_quadrature_degree,
                progress_cb,
            )
            .map_err(|_| BoundaryConstructionError::Interrupted)?;

        let boundary = BoundaryType::StaticBoundary {
            fields,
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

            // #[cfg(feature = "logging")]
            // {
            //     let (mut gmin, mut gmax, mut n) = (f64::INFINITY, 0.0_f64, 0usize);
            //     for (r, pos) in results.iter().zip(positions) {
            //         if let Some((sd, g)) = r.grad_norm
            //             && sd < search_range
            //         {
            //             // Wandnähe = im Kernel-Support
            //             gmin = gmin.min(g);
            //             gmax = gmax.max(g);
            //             n += 1;
            //             if !(0.5..2.0).contains(&g) {
            //                 tracing::warn!(sd, grad_norm = g, ?pos, "eikonal deviation");
            //             }
            //         }
            //     }
            //     tracing::debug!(n, gmin, gmax, "grad norm near wall");
            // }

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

    // ─── Optional capabilities ────────────────────────────────────────
    // Volume maps carry moving bodies AND the frozen-quadrature-cell
    // rigid-rigid contact model, whose live problem also offers the
    // read-only contact diagnostics. The SDF feature follows the
    // per-object probes: an empty handling holds no SDF yet, while every
    // object it can hold (`BoundaryType`) carries a signed-distance field.
    fn supports(&self, feature: BoundaryFeature) -> bool {
        match feature {
            BoundaryFeature::SignedDistanceQuery => self.iter().any(|b| b.sdf_query().is_some()),
            _ => true,
        }
    }

    fn rigid_body_motion(&mut self) -> Option<&mut dyn RigidBodyMotionHandling> {
        Some(self)
    }

    fn rigid_body_motion_ref(&self) -> Option<&dyn RigidBodyMotionHandling> {
        Some(self)
    }

    fn rigid_contact(&mut self) -> Option<&mut dyn RigidBodyContactProtocol> {
        Some(self)
    }

    fn contact_inspection(&self) -> Option<&dyn ContactInspectable> {
        Some(self)
    }
}

impl<B: BroadPhaseCD> RigidBodyMotionHandling for VolumeMapBoundary<B> {
    /// Construct a dynamic (rigid-body) volume-map boundary. Moved here
    /// from the composite trait: only a handling with moving bodies can
    /// construct them.
    fn add_dynamic_boundary(
        &mut self,
        mesh: &mut MeshContainer,
        boundary: &DynamicBoundaryDef,
        rest_density_grid_spacing: f64,
        kernel_support_radius: f64,
        progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<(), BoundaryConstructionError> {
        mesh.transform(&[0., 0., 0.], &[0., 0., 0.], &boundary.scale);
        let trimesh = mesh
            .try_trimesh()
            .map_err(|e| BoundaryConstructionError::MeshBuild {
                boundary_id: boundary.boundary_id,
                message: e.to_string(),
            })?;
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
        let trimesh = mesh
            .try_trimesh()
            .map_err(|e| BoundaryConstructionError::MeshBuild {
                boundary_id: boundary.boundary_id,
                message: e.to_string(),
            })?;
        let (open_edges, bad_edges) = count_topology_defects(trimesh);
        if open_edges + bad_edges > 0 {
            return Err(BoundaryConstructionError::InvalidMesh {
                boundary_id: boundary.boundary_id,
                open_edges,
                bad_edges,
            });
        }
        let bounding_box = LocalAABB::build(trimesh);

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
        let cell_size_factor = boundary
            .cubic_serendipity_cell_size
            .unwrap_or(self.numerics.cubic_serendipity_cell_size);
        let dx = rest_density_grid_spacing * cell_size_factor;
        let fields = self
            .field_cache
            .get_or_build(
                trimesh,
                bounding_box.faces_inward,
                dx,
                kernel_support_radius,
                self.numerics.volume_map_quadrature_degree,
                progress_cb,
            )
            .map_err(|_| BoundaryConstructionError::Interrupted)?;

        let boundary = BoundaryType::DynamicBoundary {
            fields,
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

    /// Predicted velocities of all moving bodies for the supplied time
    /// increment. Moved here from the rigid contact protocol: it is
    /// body-motion bookkeeping that the contact loop shares.
    fn calculate_pred_velocities(&mut self, time_increment: f64) {
        self.boundaries.feature_iter_mut().for_each(|id_b| {
            id_b.calculate_predicted_velocities(time_increment);
        });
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

    fn commit_extra_force_and_torque_and_reset(&mut self) {
        self.boundaries.feature_iter_mut().for_each(|id_b| {
            id_b.commit_extra_force_and_torque_and_reset();
        });
    }

    fn step_forward_in_time(&mut self, time_increment: f64) {
        self.boundaries.feature_iter_mut().for_each(|id_b| {
            id_b.step_forward_in_time(time_increment);
        });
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

impl<B: BroadPhaseCD> RigidBodyContactProtocol for VolumeMapBoundary<B> {
    fn prepare_contact_lcp(&mut self, time_increment: f64) {
        self.generate_contact_cells(time_increment);
    }

    fn contact_count(&self) -> usize {
        self.contact_problem.cells.len()
    }

    fn add_contact_forces(&mut self, variables: &ContactLcpVariables) {
        assert_eq!(variables.pressure.len(), self.contact_problem.len());
        assert_eq!(variables.friction.len(), self.contact_problem.len());
        self.contact_problem.set_applied_iterate(variables);
        accumulate_extra_forces(
            &self.contact_problem.cells,
            &self.contact_problem.body_cell_index,
            &variables.pressure,
            &variables.friction,
            &mut self.boundaries,
        );
    }

    fn contact_residuals(&self, output: &mut ContactLcpResiduals) {
        assert_eq!(output.volume_error.len(), self.contact_problem.len());
        assert_eq!(output.tangential_velocity.len(), self.contact_problem.len());

        predicted_volume_error(
            &self.boundaries,
            &self.contact_problem.cells,
            self.contact_problem.time_increment,
            &mut output.volume_error,
        );
        predicted_tangential_velocity(
            &self.boundaries,
            &self.contact_problem.cells,
            &mut output.tangential_velocity,
        );
    }

    fn contact_jacobi_step(
        &self,
        variables: &ContactLcpVariables,
        residuals: &ContactLcpResiduals,
        friction_coefficient: f64,
        relaxation_factor: f64,
    ) -> ContactLcpVariables {
        let (pressure, friction) = self.contact_problem.projected_jacobi_step(
            &variables.pressure,
            &residuals.volume_error,
            &variables.friction,
            &residuals.tangential_velocity,
            relaxation_factor,
            friction_coefficient,
        );
        ContactLcpVariables { pressure, friction }
    }

    fn accept_contact_friction(
        &self,
        cell: usize,
        pressure: f64,
        candidate: Vector3<f64>,
        friction_coefficient: f64,
    ) -> Option<Vector3<f64>> {
        self.contact_problem.accept_contact_friction(
            cell,
            pressure,
            candidate,
            friction_coefficient,
        )
    }

    fn contact_merit(
        &mut self,
        variables: &ContactLcpVariables,
        residuals: &ContactLcpResiduals,
        merits: &mut ContactLcpMerit,
        friction_coefficient: f64,
    ) {
        merits.pressure = self
            .contact_problem
            .fb_pressure(&variables.pressure, &residuals.volume_error);
        merits.friction = self.contact_problem.fb_friction(
            &variables.pressure,
            &variables.friction,
            &residuals.tangential_velocity,
            friction_coefficient,
        )
    }
}

impl<B: BroadPhaseCD> ContactInspectable for VolumeMapBoundary<B> {
    /// Pointwise evaluation of the contact integrand of `ContactCell::build`
    /// (`s_a · s_b`, with `s = γ*(CONTACT_SDF_SCALING·φ + kernel_support_radius)`), summed over
    /// all overlapping body pairs. Non-zero only inside the smooth transition
    /// band or interior common to both bodies of a pair.
    ///
    /// Static-static pairs never generate contact cells (the broad phase skips
    /// them), so they do not contribute here either; failed SDF evaluations
    /// (position outside the discretized band) contribute nothing, exactly
    /// like quadrature points in `ContactCell::build`. Unlike the contact-cell
    /// queries below, this is evaluated fresh from the SDFs at the current
    /// body poses, not from frozen cells of the last solve.
    fn get_intersection_volume_density_at(&self, position: &Point3<f64>) -> f64 {
        let kernel_support_radius = self.kernel_support_radius;
        let mut accu = 0.;

        for body_a in 0..self.boundaries.len() {
            for body_b in (body_a + 1)..self.boundaries.len() {
                if !self.boundaries[body_a].is_dynamic() && !self.boundaries[body_b].is_dynamic() {
                    continue;
                }

                let Ok(phi_a) = self.boundaries[body_a].signed_distance(position) else {
                    continue;
                };
                let Ok(phi_b) = self.boundaries[body_b].signed_distance(position) else {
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
                accu += s_a.max(0.) * s_b.max(0.);
            }
        }
        accu
    }

    /// Maximum contact-cell pressure over all cells whose bounds contain the
    /// position (bounds frozen from the most recent solve; `0.` outside every
    /// cell).
    fn get_contact_cell_pressure_at(&self, position: &Point3<f64>) -> f64 {
        self.contact_problem.max_pressure_at(position)
    }

    /// Maximum contact-cell friction magnitude ‖λ_c‖ over all cells whose bounds
    /// contain the position (bounds frozen from the most recent solve; `0.`
    /// outside every cell).
    fn get_contact_cell_friction_norm_at(&self, position: &Point3<f64>) -> f64 {
        self.contact_problem.max_friction_norm_at(position)
    }
}

// ─── Discretized boundary fields and helper structs ------------------------

/// The two cubic serendipity fields of a boundary: its signed-distance field
/// and its volume map.
///
/// Hidden behind an [`Arc`] inside [`BoundaryType`]: the fields are immutable
/// after construction and content-addressed (see [`field_cache`]), so
/// identical objects of a scene (and, with the disk tier enabled, identical
/// geometries across simulations) share one allocation.
#[derive(Debug, Clone, Default)]
pub(crate) struct DiscretizedBoundaryFields {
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
    /// relevant band (`[-negative_margin, +positive_margin]`, or volume > 0),
    /// the node spacing (`dx / 3`) must be significantly smaller than both
    /// the band width and the smallest relevant object dimension. Otherwise,
    /// a cell that is actually affected can be discarded entirely by mistake
    /// (see the `is_empty()` check below for the runtime safeguard).
    ///
    /// Concretely: if `dx` is too coarse relative to the SDF margin (or
    /// `padding_vm`) and the mesh's own size, every node of a cell can end up
    /// lying outside the padding band even though the surface geometrically
    /// passes right through that cell — causing the entire cell (and
    /// potentially the entire field) to be pruned as "outside", with no
    /// boundary samples ever being produced from it.
    fn new(
        trimesh: &TriMesh,
        faces_inward: bool,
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

        let positive_margin_sd = BOUNDARY_SIGNED_DISTANCE_POSITIVE_MARGIN * kernel_support_radius;
        let negative_margin_sd = BOUNDARY_SIGNED_DISTANCE_NEGATIVE_MARGIN * kernel_support_radius;
        let upper_limit_sd = positive_margin_sd;
        let lower_limit_sd = -negative_margin_sd;
        let padding_vm = negative_margin_sd + dx / 6.0; // add dx / 6.0 so that the central difference can be evaluated with h = dx / 6.0
        let sd_field = TriangleMeshWrapper::new(trimesh);

        let center = Point3::from((aabb_min.coords + aabb_max.coords) * 0.5);
        let half_extents = (aabb_max - aabb_min) * 0.5;
        // Inward-facing meshes have their solid on the negative-SDF side
        // outside the mesh AABB, so the field domain must extend outward on
        // that side far enough to cover the volume-map grid. Outward-facing
        // meshes need the full positive margin to cover the quadrature reach
        // beyond the volume-map band.
        let spatial_padding = if faces_inward {
            padding_vm
        } else {
            positive_margin_sd
        };
        let (x_min, x_max) = Self::symmetric_domain(center, half_extents, spatial_padding, dx);

        let sdfn = CubicSerendipityDiscretization::new(
            x_min,
            x_max,
            Some(lower_limit_sd),
            Some(upper_limit_sd),
            dx,
            &|p| sd_field.signed_distance(p),
            None,
        )?;
        if sdfn.is_empty() {
            let [nx, ny, nz] = sdfn.cell_count();
            let node_spacing = sdfn.node_spacing();
            panic!(
                "Signed-distance field is completely empty after discretization: \
                 no interpolation node fell inside the padding band \
                 [{lower_limit_sd}, {upper_limit_sd}] \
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
        /// Shared, immutable SDF and volume map of this boundary
        /// (world-space discretization, see [`DiscretizedBoundaryFields`]).
        fields: Arc<DiscretizedBoundaryFields>,
        render_mesh: RenderMesh,
        render_mesh_id: u32,
        boundary_neighbor_list: NeighborList,
        boundary_neighbor_list_viscosity: NeighborList,
        bounding_box: LocalAABB,
    },
    /// Dynamic boundary: performs rigid-body motion with two-way coupling with fluid
    DynamicBoundary {
        /// Shared, immutable SDF and volume map of this boundary
        /// (body-local discretization — pose lives in `state`).
        fields: Arc<DiscretizedBoundaryFields>,
        render_mesh: RenderMesh,
        render_mesh_id: u32,
        state: Box<RigidBodyMotion>,
        boundary_neighbor_list: NeighborList,
        boundary_neighbor_list_viscosity: NeighborList,
        bounding_box: LocalAABB,
    },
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
                state.reset_extra_forces_and_pred_vel();
            }
        }
    }

    fn max_surface_speed(&self) -> f64 {
        match self {
            Self::StaticBoundary { .. } => 0.0,
            Self::DynamicBoundary {
                state,
                bounding_box,
                ..
            } => {
                let r_max = bounding_box.center.coords.norm() + bounding_box.half_extents.norm();
                state.velocity_at_cm().norm() + state.angular_velocity().norm() * r_max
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

    fn sdf_query(&self) -> Option<&dyn SignedDistanceQueryable> {
        Some(self as &dyn SignedDistanceQueryable)
    }
}

impl SignedDistanceQueryable for BoundaryType {
    fn signed_distance_at(&self, position: &Point3<f64>) -> Result<f64, EvaluationError> {
        self.signed_distance(position)
    }

    fn signed_distance_gradient_at(
        &self,
        position: &Point3<f64>,
    ) -> Result<Vector3<f64>, EvaluationError> {
        self.signed_distance_gradient(position)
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
            Self::StaticBoundary { fields, .. } => fields.signed_distance_field.function(p_world),
            Self::DynamicBoundary { fields, state, .. } => {
                let p_local = state.world_to_local(p_world);
                fields.signed_distance_field.function(&p_local)
            }
        }
    }

    /// Signed distance gradient at a WORLD-space point, returned in WORLD coords.
    fn signed_distance_gradient(
        &self,
        p_world: &Point3<f64>,
    ) -> Result<Vector3<f64>, EvaluationError> {
        match self {
            Self::StaticBoundary { fields, .. } => fields.signed_distance_field.gradient(p_world),
            Self::DynamicBoundary { fields, state, .. } => {
                let p_local = state.world_to_local(p_world);
                let grad_local = fields.signed_distance_field.gradient(&p_local)?;
                Ok(state.local_to_world_vector(&grad_local))
            }
        }
    }

    /// Volume-map value at a WORLD-space point.
    fn volume_map_value(&self, p_world: &Point3<f64>) -> Result<f64, EvaluationError> {
        match self {
            Self::StaticBoundary { fields, .. } => fields.volume_map.function(p_world),
            Self::DynamicBoundary { fields, state, .. } => {
                let p_local = state.world_to_local(p_world);
                fields.volume_map.function(&p_local)
            }
        }
    }

    /// Volume gradient at a WORLD-space point, returned in WORLD coords.
    fn volume_map_gradient(&self, p_world: &Point3<f64>) -> Result<Vector3<f64>, EvaluationError> {
        match self {
            Self::StaticBoundary { fields, .. } => fields.volume_map.gradient(p_world),
            Self::DynamicBoundary { fields, state, .. } => {
                let p_local = state.world_to_local(p_world);
                let grad_local = fields.volume_map.gradient(&p_local)?;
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

    fn commit_extra_force_and_torque_and_reset(&mut self) {
        match self {
            Self::StaticBoundary { .. } => {}
            Self::DynamicBoundary { state, .. } => {
                state.commit_extra_force_and_torque_and_reset();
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

    /// World-space AABB used for broad-phase contact detection.
    ///
    /// `margin` inflates the box only for inward-facing meshes (solid outside
    /// the mesh AABB); for outward-facing meshes the solid is inside the AABB,
    /// so no inflation is needed and no extra pairs/sub-cells are generated.
    pub fn world_aabb(&self, margin: f64) -> WorldAABB {
        match self {
            BoundaryType::StaticBoundary { bounding_box, .. } => {
                let pad = if bounding_box.faces_inward {
                    margin
                } else {
                    0.0
                };
                let half = bounding_box.half_extents + Vector3::repeat(pad);
                WorldAABB {
                    min: bounding_box.center - half,
                    max: bounding_box.center + half,
                }
            }
            BoundaryType::DynamicBoundary {
                state,
                bounding_box,
                ..
            } => {
                let pose = state.pose(); // Isometry3: aktuelle Rotation + Translation
                let abs_r = pose.rotation.to_rotation_matrix().matrix().abs();
                let pad = if bounding_box.faces_inward {
                    margin
                } else {
                    0.0
                };
                // Inflate in the local frame *before* rotating, so the margin is
                // exact in every direction.
                let local_half = bounding_box.half_extents + Vector3::repeat(pad);
                // Komponentenweises |R| angewendet auf die lokalen Halbextents (Arvos Methode)
                let world_half_extents = abs_r * local_half;
                let world_center = pose.transform_point(&Point3::from(bounding_box.center));

                WorldAABB {
                    min: world_center - world_half_extents,
                    max: world_center + world_half_extents,
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct LocalAABB {
    pub center: Point3<f64>,
    pub half_extents: Vector3<f64>,
    /// `true` if the mesh normals point inward, i.e. the solid lies *outside*
    /// the mesh AABB (containers). Only then is the AABB inflated for
    /// contact generation, see `BoundaryType::world_aabb`.
    pub faces_inward: bool,
}

impl LocalAABB {
    /// Detects whether the mesh normals point inward (solid outside the AABB).
    ///
    /// Probes the signed distance at one point just outside the AABB: that point
    /// is outside the mesh geometrically, so `sd < 0` can only happen if the
    /// normals point inward. Requires a closed, consistently oriented mesh.
    fn detect_faces_inward(trimesh: &TriMesh) -> bool {
        let aabb = trimesh.local_aabb();
        let c = aabb.center();
        let probe = Point3::new(aabb.maxs.x + 1.0, c.y, c.z);
        TriangleMeshWrapper::new(trimesh)
            .signed_distance(&probe)
            .map(|sd| sd < 0.0)
            .unwrap_or(false)
    }

    /// Builds the local AABB incl. the `faces_inward` flag. `face_inward_override`
    /// (from the scene file) takes precedence over the automatic detection.
    fn build(trimesh: &TriMesh) -> LocalAABB {
        let aabb = trimesh.local_aabb();
        let faces_inward = Self::detect_faces_inward(trimesh);
        LocalAABB {
            center: Point3::new(aabb.center().x, aabb.center().y, aabb.center().z),
            half_extents: Vector3::new(
                aabb.half_extents().x,
                aabb.half_extents().y,
                aabb.half_extents().z,
            ),
            faces_inward,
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

    // ─── configure / numerics ──────────────────────────────────────

    #[test]
    fn defaults_reproduce_the_previous_hard_coded_values() {
        let numerics = VmParameters::default();
        assert_eq!(numerics.volume_map_quadrature_degree, 30);
        assert_eq!(numerics.contact_quadrature_degree, 4);
        assert_eq!(numerics.contact_cell_size_factor, 0.5);
    }

    #[test]
    fn configure_stores_the_numerics() {
        let numerics = VmParameters {
            cubic_serendipity_cell_size: 4.0,
            volume_map_quadrature_degree: 12,
            contact_quadrature_degree: 2,
            contact_cell_size_factor: 0.25,
            cache_dir: None,
        };
        let mut vm: VolumeMapBoundary = VolumeMapBoundary::default();
        vm.configure(&numerics);
        assert_eq!(vm.numerics, numerics);

        // and the previous value is replaced, not merged
        let next = VmParameters {
            volume_map_quadrature_degree: 7,
            ..numerics
        };
        vm.configure(&next);
        assert_eq!(vm.numerics, next);
    }

    // ─── field-cache wiring: identical objects share their fields ──────

    /// `MeshContainer` holding an outward-facing cube of side 2 centered at
    /// the origin — the raw-mesh counterpart of [`cube_trimesh`]. Fresh per
    /// call, like the setup hands a fresh container clone to each boundary.
    fn cube_mesh_container() -> MeshContainer {
        use crate::utilities::triangle_mesh::LoadedMesh;

        let positions = vec![
            Point3::new(1., 1., 1.),
            Point3::new(1., 1., -1.),
            Point3::new(1., -1., 1.),
            Point3::new(1., -1., -1.),
            Point3::new(-1., 1., 1.),
            Point3::new(-1., 1., -1.),
            Point3::new(-1., -1., 1.),
            Point3::new(-1., -1., -1.),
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
        MeshContainer::new(LoadedMesh {
            positions,
            normals: Vec::new(),
            indices,
        })
    }

    /// Spacing/h and numerics tuned for a fast but real discretization of
    /// the side-2 cube: `dx = 0.3 * 3.0 = 0.9` → a 4³ cell domain.
    const FIELD_TEST_SPACING: f64 = 0.3;
    const FIELD_TEST_H: f64 = 0.2;

    fn vm_with_field_test_numerics() -> VolumeMapBoundary {
        let mut vm: VolumeMapBoundary = BoundaryHandling::new();
        vm.configure(&VmParameters {
            cubic_serendipity_cell_size: 3.0,
            volume_map_quadrature_degree: 2,
            contact_quadrature_degree: 2,
            contact_cell_size_factor: 0.5,
            cache_dir: None,
        });
        vm
    }

    fn dynamic_def(boundary_id: u32, density: f64, translation: [f64; 3]) -> DynamicBoundaryDef {
        DynamicBoundaryDef {
            mesh: "cube".into(),
            boundary_id,
            density,
            translation,
            rotation_euler_deg: [0., 0., 0.],
            velocity: [0., 0., 0.],
            angular_velocity: [0., 0., 0.],
            scale: [1., 1., 1.],
            render_vertex_normals: crate::sph::setup::input::VertexNormalRenderOption::FaceNormals,
            fluid_depth: None,
            cubic_serendipity_cell_size: None,
        }
    }

    fn static_def(boundary_id: u32, translation: [f64; 3]) -> StaticBoundaryDef {
        use crate::sph::setup::input::VertexNormalRenderOption;

        StaticBoundaryDef {
            mesh: "cube".into(),
            boundary_id,
            translation,
            rotation_euler_deg: [0., 0., 0.],
            scale: [1., 1., 1.],
            render_vertex_normals: VertexNormalRenderOption::FaceNormals,
            fluid_depth: None,
            cubic_serendipity_cell_size: None,
        }
    }

    fn boundary_fields(b: &BoundaryType) -> &Arc<DiscretizedBoundaryFields> {
        let (fields, _) = match b {
            BoundaryType::StaticBoundary { fields, .. } => (fields, ()),
            BoundaryType::DynamicBoundary { fields, .. } => (fields, ()),
        };
        fields
    }

    #[test]
    fn identical_dynamic_boundaries_share_fields() {
        let mut vm = vm_with_field_test_numerics();
        vm.add_dynamic_boundary(
            &mut cube_mesh_container(),
            &dynamic_def(0, 10.0, [1.0, 0.0, 0.0]),
            FIELD_TEST_SPACING,
            FIELD_TEST_H,
            None,
        )
        .unwrap();
        vm.add_dynamic_boundary(
            &mut cube_mesh_container(),
            &dynamic_def(1, 10.0, [9.0, 4.0, 2.0]),
            FIELD_TEST_SPACING,
            FIELD_TEST_H,
            None,
        )
        .unwrap();

        assert!(
            Arc::ptr_eq(
                boundary_fields(&vm.boundaries[0]),
                boundary_fields(&vm.boundaries[1])
            ),
            "two identical dynamic bodies (same mesh/scale, different id/pose) \
             must share one field allocation"
        );
    }

    #[test]
    fn identical_dynamic_boundaries_with_different_density_share_fields() {
        // `local_com` of parry's mass properties is the geometric centroid
        // (density-independent), so the COM-recentered trimesh — and with it
        // the cache key — is identical regardless of density; only mass and
        // inertia (rebuilt per boundary, cheap) differ. If this property
        // ever breaks, density must join the cache key.
        let mut vm = vm_with_field_test_numerics();
        vm.add_dynamic_boundary(
            &mut cube_mesh_container(),
            &dynamic_def(0, 10.0, [0.0, 0.0, 0.0]),
            FIELD_TEST_SPACING,
            FIELD_TEST_H,
            None,
        )
        .unwrap();
        vm.add_dynamic_boundary(
            &mut cube_mesh_container(),
            &dynamic_def(1, 1000.0, [0.0, 0.0, 0.0]),
            FIELD_TEST_SPACING,
            FIELD_TEST_H,
            None,
        )
        .unwrap();

        assert!(
            Arc::ptr_eq(
                boundary_fields(&vm.boundaries[0]),
                boundary_fields(&vm.boundaries[1])
            ),
            "identical geometry with different density must share fields \
             (COM recentering is density-independent)"
        );
    }

    #[test]
    fn identical_statics_share_fields_only_for_identical_poses() {
        let mut vm = vm_with_field_test_numerics();
        vm.add_static_boundary(
            &mut cube_mesh_container(),
            &static_def(0, [0.0, 0.0, 0.0]),
            FIELD_TEST_SPACING,
            FIELD_TEST_H,
            None,
        )
        .unwrap();
        vm.add_static_boundary(
            &mut cube_mesh_container(),
            &static_def(0, [0.0, 0.0, 0.0]),
            FIELD_TEST_SPACING,
            FIELD_TEST_H,
            None,
        )
        .unwrap();
        vm.add_static_boundary(
            &mut cube_mesh_container(),
            &static_def(1, [4.0, 0.0, 0.0]),
            FIELD_TEST_SPACING,
            FIELD_TEST_H,
            None,
        )
        .unwrap();

        assert!(
            Arc::ptr_eq(
                boundary_fields(&vm.boundaries[0]),
                boundary_fields(&vm.boundaries[1])
            ),
            "identical statics at identical poses must share one field set"
        );
        assert!(
            !Arc::ptr_eq(
                boundary_fields(&vm.boundaries[0]),
                boundary_fields(&vm.boundaries[2])
            ),
            "statics at different poses bake their world transform into the \
             fields and cannot share (documented limitation)"
        );
    }

    #[test]
    fn per_boundary_cell_size_override_controls_discretization_step() {
        // Global factor is 3.0 (see `vm_with_field_test_numerics`).
        let mut vm = vm_with_field_test_numerics();

        let mut overridden_static = static_def(0, [0.0, 0.0, 0.0]);
        overridden_static.cubic_serendipity_cell_size = Some(1.5);
        vm.add_static_boundary(
            &mut cube_mesh_container(),
            &overridden_static,
            FIELD_TEST_SPACING,
            FIELD_TEST_H,
            None,
        )
        .unwrap();
        vm.add_static_boundary(
            &mut cube_mesh_container(),
            &static_def(1, [0.0, 0.0, 0.0]),
            FIELD_TEST_SPACING,
            FIELD_TEST_H,
            None,
        )
        .unwrap();

        let mut overridden_dynamic = dynamic_def(2, 10.0, [0.0, 0.0, 0.0]);
        overridden_dynamic.cubic_serendipity_cell_size = Some(2.0);
        vm.add_dynamic_boundary(
            &mut cube_mesh_container(),
            &overridden_dynamic,
            FIELD_TEST_SPACING,
            FIELD_TEST_H,
            None,
        )
        .unwrap();

        let dx = |b: &BoundaryType| boundary_fields(b).signed_distance_field.to_snapshot().dx;
        assert_eq!(dx(&vm.boundaries[0]), FIELD_TEST_SPACING * 1.5);
        assert_eq!(dx(&vm.boundaries[1]), FIELD_TEST_SPACING * 3.0);
        assert_eq!(dx(&vm.boundaries[2]), FIELD_TEST_SPACING * 2.0);
        assert!(
            !Arc::ptr_eq(
                boundary_fields(&vm.boundaries[0]),
                boundary_fields(&vm.boundaries[1])
            ),
            "different cell sizes must not share cached fields"
        );
    }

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
                fields: Arc::new(DiscretizedBoundaryFields {
                    signed_distance_field: sd_field,
                    volume_map,
                }),
                render_mesh: RenderMesh::default(), // ggf. anpassen, s. Hinweis unten
                render_mesh_id: 0,
                boundary_neighbor_list: NeighborList::default(),
                boundary_neighbor_list_viscosity: NeighborList::default(),
                bounding_box: LocalAABB {
                    center: Point3::origin(),
                    half_extents: Vector3::zeros(),
                    faces_inward: false,
                },
            }],
            broad_phase: Default::default(),
            rest_density_grid_spacing: 0.0,
            kernel_support_radius: 0.2,
            numerics: VmParameters::default(),
            field_cache: FieldCache::default(),
            contact_problem: ContactProblem::default(),
            fluid_depth: None,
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
                fields: Arc::new(DiscretizedBoundaryFields {
                    signed_distance_field: sd_field,
                    volume_map,
                }),
                render_mesh: RenderMesh::default(),
                render_mesh_id: 0,
                state: Box::new(state),
                boundary_neighbor_list: NeighborList::default(),
                boundary_neighbor_list_viscosity: NeighborList::default(),
                bounding_box: LocalAABB {
                    center: Point3::new(0.0, 0.0, 0.0),
                    half_extents: Vector3::new(0.0, 0.0, 0.0),
                    faces_inward: false,
                },
            }],
            broad_phase: Default::default(),
            rest_density_grid_spacing: 0.0,
            kernel_support_radius: 0.0,
            numerics: VmParameters::default(),
            field_cache: FieldCache::default(),
            contact_problem: ContactProblem::default(),
            fluid_depth: None,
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
        let f = DiscretizedBoundaryFields::new(&mesh, false, dx, h, 4, None).unwrap();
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

    #[test]
    fn detect_faces_inward_distinguishes_winding() {
        let outward = cube_trimesh();
        assert!(!LocalAABB::detect_faces_inward(&outward));

        // Flip winding of every triangle -> inward-facing
        let positions: Vec<Vec3> = outward.vertices().to_vec();
        let indices: Vec<[u32; 3]> = outward
            .indices()
            .iter()
            .map(|t| [t[0], t[2], t[1]])
            .collect();
        let inward = TriMesh::with_flags(
            positions,
            indices,
            TriMeshFlags::ORIENTED
                | TriMeshFlags::MERGE_DUPLICATE_VERTICES
                | TriMeshFlags::FIX_INTERNAL_EDGES,
        )
        .expect("valid cube mesh");
        assert!(LocalAABB::detect_faces_inward(&inward));
    }

    #[test]
    fn inward_facing_field_covers_margin_outside_aabb() {
        let outward = cube_trimesh();
        let positions: Vec<Vec3> = outward.vertices().to_vec();
        let indices: Vec<[u32; 3]> = outward
            .indices()
            .iter()
            .map(|t| [t[0], t[2], t[1]])
            .collect();
        let mesh = TriMesh::with_flags(
            positions,
            indices,
            TriMeshFlags::ORIENTED
                | TriMeshFlags::MERGE_DUPLICATE_VERTICES
                | TriMeshFlags::FIX_INTERNAL_EDGES,
        )
        .unwrap();
        let faces_inward = LocalAABB::detect_faces_inward(&mesh);
        assert!(
            faces_inward,
            "flipped cube must be detected as inward-facing"
        );

        let (dx, h) = (0.35, 0.2);
        let f = DiscretizedBoundaryFields::new(&mesh, faces_inward, dx, h, 4, None).unwrap();
        let snapshot = f.signed_distance_field.to_snapshot();
        let required_padding = BOUNDARY_SIGNED_DISTANCE_NEGATIVE_MARGIN * h;
        for axis in 0..3 {
            assert!(
                snapshot.x_min[axis] <= -1.0 - required_padding,
                "axis {axis}: domain min {} does not extend beyond the AABB by {required_padding}",
                snapshot.x_min[axis]
            );
            assert!(
                snapshot.x_max[axis] >= 1.0 + required_padding,
                "axis {axis}: domain max {} does not extend beyond the AABB by {required_padding}",
                snapshot.x_max[axis]
            );
        }

        // Point 0.1 outside the wall: negative SDF (in the solid, which for
        // an inward-facing container lies outside the AABB) and partial
        // volume-map value because the kernel ball overlaps the cavity.
        let p_out = Point3::new(-1.0 - 0.1, 0.0, 0.0);
        let sd = f
            .signed_distance_field
            .function(&p_out)
            .expect("SDF must cover the negative margin outside an inward-facing AABB");
        assert!((sd + 0.1).abs() < 1e-3, "expected sd ≈ -0.1, got {sd}");
        let vm = f
            .volume_map
            .function(&p_out)
            .expect("volume map must cover the negative margin outside an inward-facing AABB");
        assert!(
            vm > 0.0 && vm < ball_volume(h),
            "expected partial ball volume at the wall, got {vm}"
        );
    }

    #[test]
    fn inward_cube_gradient_norm_wall_vs_ridge() {
        let outward = cube_trimesh(); // side 2, centered at the origin
        let positions: Vec<Vec3> = outward.vertices().to_vec();
        let indices: Vec<[u32; 3]> = outward
            .indices()
            .iter()
            .map(|t| [t[0], t[2], t[1]])
            .collect();
        let mesh = TriMesh::with_flags(
            positions,
            indices,
            TriMeshFlags::ORIENTED
                | TriMeshFlags::MERGE_DUPLICATE_VERTICES
                | TriMeshFlags::FIX_INTERNAL_EDGES,
        )
        .unwrap();

        let (dx, h) = (0.35, 0.2);
        let f = DiscretizedBoundaryFields::new(&mesh, true, dx, h, 4, None).unwrap();
        let exact = TriangleMeshWrapper::new(&mesh);

        for d in [0.1, 0.2, 0.3, 0.5] {
            let wall = Point3::new(-1.0 + d, 0.0, 0.0); // single wall
            let ridge = Point3::new(-1.0 + d, -1.0 + d, 0.0); // two walls equidistant
            for (name, p) in [("wall", wall), ("ridge", ridge)] {
                let sd = f.signed_distance_field.function(&p).unwrap();
                let g = f.signed_distance_field.gradient(&p).unwrap().norm();
                let sd_ex = exact.signed_distance(&p).unwrap();
                println!("{name} d={d}: sd={sd:.3} (exact {sd_ex:.3}), |grad|={g:.3}");
            }
        }
    }
}
