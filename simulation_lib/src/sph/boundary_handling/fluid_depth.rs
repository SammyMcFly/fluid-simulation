//! Scene-level fluid-depth model: the relation between the active fluid
//! samples' rest volume and the rest depth of the fluid column.
//!
//! [`FluidDepthDef`](crate::sph::setup::input::FluidDepthDef) is the
//! deserialized scene surface (TOML, declared on the boundary that encloses
//! the fluid); [`FluidDepthModel`] is its resolved, executable counterpart,
//! built once at system construction from the defining boundary's
//! transformed mesh, stored on the boundary handling via
//! [`BoundaryHandling::set_fluid_depth_model`] and queried per time step
//! via
//! [`BoundaryHandling::get_fluid_depth`](crate::sph::boundary_handling::BoundaryHandling::get_fluid_depth)
//! to feed [`Measurement::fluid_depth`](crate::measurement::Measurement::fluid_depth).
//!
//! Semantics, pinned: the returned depth is the vertical distance (world
//! frame, along `-z`) between the fluid's free surface at rest and the
//! lowest interior point of the defining boundary's cavity. `0.` = unknown
//! (no definition, or a handling that stores no model).
//!
//! The variants split the work by what is *computable*: [`FillCurve`]
//! covers the corpus standard — one closed container mesh — with no user
//! math at all; [`Constant`] and [`Linear`] cover what a fill curve cannot
//! compute: scenes without a closed cavity (nominal depth) and composite
//! containers (exact `V/A`, where no single closed cavity exists to sample).
//!
//! [`FillCurve`]: FluidDepthModel::FillCurve
//! [`Constant`]: FluidDepthModel::Constant
//! [`Linear`]: FluidDepthModel::Linear

use std::collections::BTreeMap;

use parry3d_f64::math::Vec3;
use parry3d_f64::query::PointQuery;

use crate::sph::setup::input::FluidDepthDef;
use crate::utilities::triangle_mesh::{MeshContainer, MeshError};

/// Errors that can occur while resolving an [`FluidDepthDef`] into a
/// [`FluidDepthModel`] at construction time.
///
/// Scene-level rules that are inspectable without touching the mesh (the
/// dynamic-boundary and gravity restrictions) are enforced one level up, in
/// `SystemConstructor`, as `SetupError` variants — they do not surface
/// through this type.
#[derive(Debug, thiserror::Error)]
pub enum FluidDepthError {
    /// `fill_curve`: parry3d could not build the mesh topology.
    ///
    /// Practically unreachable through the setup path — the boundary
    /// handling consumes the same [`MeshContainer`] first and rejects or
    /// warns about broken meshes before the fluid-depth model is built —
    /// but [`MeshContainer::try_trimesh`] is fallible, so the variant keeps
    /// the signature honest.
    #[error("fill_curve: mesh could not be built: {0}")]
    Mesh(#[from] MeshError),
    /// `fill_curve`: the mesh bounds no cavity at the sampling resolution —
    /// either it is not closed (a plane, an open patch), or its cavity is
    /// smaller than one voxel.
    #[error("fill_curve: mesh has no interior samples at the sampling resolution")]
    EmptyInterior,
    /// `constant`/`linear`: a parameter outside its documented domain.
    #[error("invalid fluid_depth parameter: {0}")]
    InvalidParameter(String),
}

/// Resolved, executable counterpart of [`FluidDepthDef`].
///
/// Built exactly once per system construction (the fluid's rest volume is
/// constant during a run, but the per-step lookup is a cheap table search —
/// and per-step evaluation conveniently stays correct when fluid samples
/// are dropped or the scene is reloaded).
#[derive(Debug, Clone)]
pub enum FluidDepthModel {
    /// A fixed rest depth.
    Constant { depth: f64 },
    /// `depth = V_total / cross_section` for a vertical-walled tank.
    Linear { cross_section: f64 },
    /// Monotone fill curve sampled from the defining boundary's cavity:
    /// one entry per z-layer of interior probes — `(height above the
    /// cavity's lowest sampled layer, cumulative interior volume up to
    /// that height)`, prepended by a `(0., 0.)` anchor.
    FillCurve { table: Vec<(f64, f64)> },
}

impl FluidDepthModel {
    /// Per-axis sampling budget for the `fill_curve` voxelization of the
    /// defining mesh's cavity.
    ///
    /// The accuracy knob: the depth error of a table lookup is bounded by
    /// roughly one layer height (`z-extent / n_z`, where `n_z` is the
    /// z-axis cell count — `64` for the longest axis of the mesh,
    /// proportionally fewer along shorter ones, but at least
    /// `FILL_CURVE_MIN_RESOLUTION`): half a cell from the midpoint
    /// sampling of the floor/meniscus layers, plus up to half a cell from
    /// the interpolation between layers. Raising the budget is linearly
    /// more one-time setup probes (`<= 64³ ≈ 262k` point projections) and
    /// does not affect the per-step lookup cost.
    const FILL_CURVE_RESOLUTION: usize = 64;
    /// Lower clamp for the per-axis budget so a flat-but-finite dimension
    /// still gets a meaningful number of layers.
    const FILL_CURVE_MIN_RESOLUTION: usize = 4;

    /// Resolves the scene definition against the defining boundary's
    /// transformed mesh. `FillCurve` samples the mesh's cavity; the other
    /// variants ignore the mesh but are validated against their domains.
    pub fn build(def: &FluidDepthDef, mesh: &mut MeshContainer) -> Result<Self, FluidDepthError> {
        match def {
            FluidDepthDef::FillCurve => Ok(Self::FillCurve {
                table: Self::build_fill_curve(mesh)?,
            }),

            FluidDepthDef::Constant { depth } => {
                if *depth < 0. {
                    return Err(FluidDepthError::InvalidParameter(format!(
                        "depth = {depth}, but constant.depth must be >= 0"
                    )));
                }
                Ok(Self::Constant { depth: *depth })
            }

            FluidDepthDef::Linear { cross_section } => {
                if *cross_section <= 0. {
                    return Err(FluidDepthError::InvalidParameter(format!(
                        "cross_section = {cross_section}, but linear.cross_section must be > 0"
                    )));
                }
                Ok(Self::Linear {
                    cross_section: *cross_section,
                })
            }
        }
    }

    /// Rest depth of the fluid column for the given per-phase rest volumes
    /// of the active fluid samples.
    ///
    /// The variants consume only the total so far; the per-phase map is the
    /// pinned multiphase probe signature, kept so that a future variant
    /// interpreting per-phase data does not churn the trait again. Never
    /// panics; returns `0.` when the model carries no data.
    pub fn depth(&self, fluid_volumes: &BTreeMap<u32, f64>) -> f64 {
        let total: f64 = fluid_volumes.values().sum();
        match self {
            Self::Constant { depth } => *depth,
            Self::Linear { cross_section } => total / cross_section,
            Self::FillCurve { table } => {
                let Some(&(full_height, capacity)) = table.last() else {
                    // Unreachable through `build` (it rejects empty
                    // curves), but the lookup must stay total.
                    return 0.;
                };
                if total <= 0. {
                    return 0.;
                }
                if total >= capacity {
                    return full_height;
                }
                // The table is monotonically increasing in both components;
                // find the layer bracketing `total` and interpolate
                // linearly within it.
                match table.binary_search_by(|&(_, v)| v.total_cmp(&total)) {
                    Ok(idx) => table[idx].0,
                    Err(idx) => {
                        let Some(&(h_lower, v_lower)) =
                            idx.checked_sub(1).and_then(|i| table.get(i))
                        else {
                            // Below the zero-volume anchor: no fluid.
                            return 0.;
                        };
                        let Some(&(h_upper, v_upper)) = table.get(idx) else {
                            // Above every entry contradicts `total < capacity`;
                            // fall back to the honest answer.
                            return full_height;
                        };
                        // Zero-volume layers (an hourglass neck, say) produce
                        // duplicate volumes; jump to the layer top.
                        if v_upper <= v_lower {
                            return h_upper;
                        }
                        h_lower + (total - v_lower) / (v_upper - v_lower) * (h_upper - h_lower)
                    }
                }
            }
        }
    }

    /// Samples the cavity of the (already transformed) mesh on an adaptive
    /// voxel grid and returns the monotone fill-curve table described on
    /// [`FluidDepthModel::FillCurve`].
    fn build_fill_curve(mesh: &mut MeshContainer) -> Result<Vec<(f64, f64)>, FluidDepthError> {
        let trimesh = mesh.try_trimesh()?;

        let aabb = trimesh.local_aabb();
        let extents = aabb.extents();
        let diagonal = extents.length();
        if !(diagonal > 0. && diagonal.is_finite()) {
            // Degenerate/empty AABB: flat patch, collapsed mesh, no
            // volume anywhere.
            return Err(FluidDepthError::EmptyInterior);
        }
        // A cavity needs positive extent along every axis: a quad (or an
        // infinitely thin box) can bound no volume, and probing exactly on
        // its surface plane would make the containment test decide the
        // boundary case, not the cavity.
        if !(extents.x > 0. && extents.y > 0. && extents.z > 0.) {
            return Err(FluidDepthError::EmptyInterior);
        }

        // Orientation calibration. parry's angle-weighted pseudo-normal
        // containment test ("inside" = the pseudo-normal side, see
        // `TriMeshFlags::ORIENTED`) presumes *outward* normals — but this
        // repo's containers deliberately carry *inward* normals
        // (`cube_face_normals_inwards.obj`, `sphere_face_normals_inwards.obj`),
        // which flips the classification wholesale. One probe far beyond
        // the bounding sphere is exterior for any winding of a closed
        // mesh; its class pins the convention, and the cavity is the other
        // class.
        let exterior_probe = aabb.center() + Vec3::new(0., 0., diagonal);
        let exterior_is_solid_class = trimesh.contains_local_point(exterior_probe);
        let in_cavity =
            |point: Vec3| trimesh.contains_local_point(point) != exterior_is_solid_class;

        // Adaptive per-axis budget: at most `FILL_CURVE_RESOLUTION` cells
        // along the longest axis, proportionally fewer along shorter ones.
        let cells_along = |dim: f64| {
            (((dim / diagonal) * Self::FILL_CURVE_RESOLUTION as f64).ceil() as usize)
                .clamp(Self::FILL_CURVE_MIN_RESOLUTION, Self::FILL_CURVE_RESOLUTION)
        };
        let (nx, ny, nz) = (
            cells_along(extents.x),
            cells_along(extents.y),
            cells_along(extents.z),
        );
        let (dx, dy, dz) = (
            extents.x / nx as f64,
            extents.y / ny as f64,
            extents.z / nz as f64,
        );
        let cell_volume = dx * dy * dz;

        // One voxel-center probe per cell; count cavity hits per z-layer.
        let mut layer_counts: Vec<u64> = Vec::with_capacity(nz);
        for k in 0..nz {
            let z = aabb.mins.z + (k as f64 + 0.5) * dz;
            let mut count = 0u64;
            for i in 0..nx {
                let x = aabb.mins.x + (i as f64 + 0.5) * dx;
                for j in 0..ny {
                    let y = aabb.mins.y + (j as f64 + 0.5) * dy;
                    if in_cavity(Vec3::new(x, y, z)) {
                        count += 1;
                    }
                }
            }
            layer_counts.push(count);
        }

        // No interior hits at all: not a cavity-bounding mesh at this
        // resolution (or a degenerate one).
        let Some(lowest) = layer_counts.iter().position(|&count| count > 0) else {
            return Err(FluidDepthError::EmptyInterior);
        };

        // Monotone table: cumulative interior volume below the top of each
        // layer, heights measured above the bottom of the lowest interior
        // layer — the cavity's deepest sampled extent, so the depth is a
        // cavity-relative quantity, not an AABB-relative one.
        let mut table: Vec<(f64, f64)> = Vec::with_capacity(nz - lowest + 1);
        table.push((0., 0.));
        let mut cumulative_volume = 0.;
        for (k, &count) in layer_counts.iter().enumerate().skip(lowest) {
            cumulative_volume += count as f64 * cell_volume;
            let height_above_cavity_bottom = (k + 1 - lowest) as f64 * dz;
            table.push((height_above_cavity_bottom, cumulative_volume));
        }
        Ok(table)
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::Point3;

    use super::*;
    use crate::utilities::triangle_mesh::LoadedMesh;

    // ─── Fixtures ────────────────────────────────────────────────────

    /// Cube `[-h, h]³` as a closed, consistently oriented trimesh — the
    /// same 8-vertex/12-triangle table the setup tests use, verified
    /// outward-oriented. `invert` flips every triangle (the corpus's
    /// `*_inwards.obj` pattern).
    fn cube_mesh(side: f64, invert: bool) -> MeshContainer {
        let h = side / 2.0;
        let positions: Vec<Point3<f64>> = vec![
            Point3::new(h, h, h),
            Point3::new(h, h, -h),
            Point3::new(h, -h, h),
            Point3::new(h, -h, -h),
            Point3::new(-h, h, h),
            Point3::new(-h, h, -h),
            Point3::new(-h, -h, h),
            Point3::new(-h, -h, -h),
        ];
        let mut indices: Vec<[u32; 3]> = vec![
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
        if invert {
            indices.iter_mut().for_each(|tri| tri.reverse());
        }
        MeshContainer::new(LoadedMesh {
            positions,
            normals: Vec::new(),
            indices,
        })
    }

    /// Octahedron `|x| + |y| + |z| <= a` — a closed curved container whose
    /// fill curve has a known closed form, unlike a cube.
    fn octahedron_mesh(a: f64) -> MeshContainer {
        let positions: Vec<Point3<f64>> = vec![
            Point3::new(0., 0., a),  // 0: top
            Point3::new(0., 0., -a), // 1: bottom
            Point3::new(0., a, 0.),  // 2
            Point3::new(a, 0., 0.),  // 3
            Point3::new(0., -a, 0.), // 4
            Point3::new(-a, 0., 0.), // 5
        ];
        let indices: Vec<[u32; 3]> = vec![
            [0, 3, 2],
            [0, 2, 5],
            [0, 5, 4],
            [0, 4, 3],
            [1, 2, 3],
            [1, 5, 2],
            [1, 4, 5],
            [1, 3, 4],
        ];
        MeshContainer::new(LoadedMesh {
            positions,
            normals: Vec::new(),
            indices,
        })
    }

    fn volumes(entries: &[(u32, f64)]) -> BTreeMap<u32, f64> {
        entries.iter().copied().collect()
    }

    /// Analytic fill volume of the octahedron `|x|+|y|+|z| <= a` below
    /// height `y` (bottom at `-a`), from the cross-section area
    /// `A(t) = 2·(a - |t|)²` for `|t| <= a`.
    fn octahedron_volume_below(a: f64, y: f64) -> f64 {
        debug_assert!(y >= -a && y <= a);
        if y <= 0. {
            (2. / 3.) * (a + y).powi(3)
        } else {
            (2. / 3.) * (2. * a.powi(3) - (a - y).powi(3))
        }
    }

    // ─── build: constant / linear ────────────────────────────────────

    #[test]
    fn constant_builds_and_passes_through() {
        let model = FluidDepthModel::build(
            &FluidDepthDef::Constant { depth: 3.5 },
            &mut cube_mesh(2., false),
        )
        .unwrap();
        assert_eq!(model.depth(&volumes(&[(0, 42.)])), 3.5);
        // depth ignores the volumes entirely, including empty ones
        assert_eq!(model.depth(&BTreeMap::new()), 3.5);
    }

    #[test]
    fn constant_rejects_negative_depth() {
        let err = FluidDepthModel::build(
            &FluidDepthDef::Constant { depth: -0.1 },
            &mut cube_mesh(2., false),
        )
        .unwrap_err();
        assert!(matches!(err, FluidDepthError::InvalidParameter(_)));
    }

    #[test]
    fn linear_divides_total_volume_over_all_phases() {
        let model = FluidDepthModel::build(
            &FluidDepthDef::Linear { cross_section: 4. },
            &mut cube_mesh(2., false),
        )
        .unwrap();
        // per-phase volumes must sum before dividing
        assert_eq!(model.depth(&volumes(&[(0, 8.), (1, 8.)])), 4.);
        assert_eq!(model.depth(&volumes(&[(3, 10.)])), 2.5);
        // zero fluid -> zero depth
        assert_eq!(model.depth(&BTreeMap::new()), 0.);
    }

    #[test]
    fn linear_rejects_nonpositive_cross_section() {
        for cross_section in [0., -1.] {
            let err = FluidDepthModel::build(
                &FluidDepthDef::Linear { cross_section },
                &mut cube_mesh(2., false),
            )
            .unwrap_err();
            assert!(matches!(err, FluidDepthError::InvalidParameter(_)));
        }
    }

    // ─── build: fill_curve ───────────────────────────────────────────

    #[test]
    fn fill_curve_on_outward_cube_is_volume_over_cross_section() {
        // Midpoint sampling makes a flat-faced cube exact up to floating
        // point: every probe center of `[-1,1]³` is interior, so each
        // layer contributes cross-section × dz and the interpolated
        // relation is the true line `depth(V) = V / 4`. Only the binary
        // roundoff of the layer bookkeeping (dz = 2 / 37) deviates.
        let model =
            FluidDepthModel::build(&FluidDepthDef::FillCurve, &mut cube_mesh(2., false)).unwrap();
        const EPS: f64 = 1e-9; // far below the ~dz ≈ 0.054 accuracy bound
        assert!((model.depth(&volumes(&[(0, 4.)])) - 1.).abs() <= EPS);
        assert!((model.depth(&volumes(&[(0, 2.)])) - 0.5).abs() <= EPS);
        assert!((model.depth(&volumes(&[(0, 6.75)])) - 1.6875).abs() <= EPS);
    }

    #[test]
    fn fill_curve_orientation_is_calibrated_not_assumed() {
        // The corpus's containers are `*_inwards.obj`; the calibration probe
        // must produce the *same* fill curve for the inverted winding.
        let outward =
            FluidDepthModel::build(&FluidDepthDef::FillCurve, &mut cube_mesh(2., false)).unwrap();
        let inward =
            FluidDepthModel::build(&FluidDepthDef::FillCurve, &mut cube_mesh(2., true)).unwrap();

        assert_eq!(
            outward.depth(&volumes(&[(0, 4.)])),
            inward.depth(&volumes(&[(0, 4.)]))
        );
        assert_eq!(
            outward.depth(&volumes(&[(0, 2.)])),
            inward.depth(&volumes(&[(0, 2.)]))
        );
    }

    #[test]
    fn fill_curve_clamps_below_and_above_capacity() {
        let model =
            FluidDepthModel::build(&FluidDepthDef::FillCurve, &mut cube_mesh(2., false)).unwrap();

        // Capacity of the side-2 cube is its volume, 8 (up to the same
        // ULP roundoff); the clamp must saturate at the cavity height.
        assert_eq!(model.depth(&volumes(&[(0, 0.)])), 0.);
        assert_eq!(model.depth(&BTreeMap::new()), 0.);
        const EPS: f64 = 1e-9;
        assert!((model.depth(&volumes(&[(0, 8.)])) - 2.).abs() <= EPS);
        // overfill a container: the depth saturates at the cavity height
        assert!((model.depth(&volumes(&[(0, 100.)])) - 2.).abs() <= EPS);
    }

    #[test]
    fn fill_curve_table_is_monotone_with_zero_anchor() {
        let FluidDepthModel::FillCurve { table } =
            FluidDepthModel::build(&FluidDepthDef::FillCurve, &mut cube_mesh(2., false)).unwrap()
        else {
            panic!("fill_curve on a cube must resolve to a FillCurve model");
        };

        assert_eq!(table.first(), Some(&(0., 0.)));
        let mut last = (0., 0.);
        for &(h, v) in table.iter().skip(1) {
            assert!(h > last.0, "heights must strictly increase");
            assert!(v >= last.1, "volumes must never decrease");
            last = (h, v);
        }
    }

    #[test]
    fn fill_curve_on_octahedron_matches_closed_form_within_resolution() {
        // Curved container with known fill relation `A(t) = 2(a-|t|)^2`;
        // depth error is bounded by roughly one layer height — here
        // z-extent / n_z with n_z ≈ 37 cells along z on the diagonal-
        // scaled grid (equal extents ⇒ n_z ≈ 64/√3), i.e. ≈ 4/37 ≈ 0.108 —
        // plus the floor/meniscus midpoint bias at the tips: budget 2.5
        // layer heights.
        let a = 2.;
        let model =
            FluidDepthModel::build(&FluidDepthDef::FillCurve, &mut octahedron_mesh(a)).unwrap();
        let tolerance = 2.5 * (2. * a) / 37.;

        for target_depth in [0.5, 1.0, 3.0, 3.5] {
            let y = target_depth - a;
            let v = octahedron_volume_below(a, y);
            let depth = model.depth(&volumes(&[(0, v)]));
            assert!(
                (depth - target_depth).abs() <= tolerance,
                "depth {depth} for volume {v} misses analytic {target_depth} by more than {tolerance}"
            );
        }
    }

    #[test]
    fn fill_curve_on_flat_patch_reports_empty_interior() {
        // A flat quad: the degenerate AABB (zero extent) can't bound a
        // cavity.
        let positions: Vec<Point3<f64>> = vec![
            Point3::new(0., 0., 0.),
            Point3::new(1., 0., 0.),
            Point3::new(0., 1., 0.),
            Point3::new(1., 1., 0.),
        ];
        let mut mesh = MeshContainer::new(LoadedMesh {
            positions,
            normals: Vec::new(),
            indices: vec![[0, 1, 2], [1, 3, 2]],
        });
        let err = FluidDepthModel::build(&FluidDepthDef::FillCurve, &mut mesh).unwrap_err();
        assert!(matches!(err, FluidDepthError::EmptyInterior));
    }
}
