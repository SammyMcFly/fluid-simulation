//! Input module
//!
//! Deserialization of the two TOML files that drive a simulation run:
//!
//! | File | Sections | Entry point |
//! |------|----------|-------------|
//! | Parameter file | `[procedures]`, `[parameters]` | [`ParameterFile::from_file`] |
//! | Scene file | `[light]`, `[meshes]`, `[[fluid]]`, `[boundary]` | [`Scene::from_file`] |
//!
//! Both files are deserialized as a whole, so unknown top-level sections are rejected
//! along with unknown keys.
//!
//! Cross-references between the two files are resolved by id and by name:
//!
//! - [`FluidDef::fluid_id`] must match some [`Fluid::id`] in [`Parameters::fluid`].
//! - [`FluidDef::mesh`], [`StaticBoundaryDef::mesh`] and [`DynamicBoundaryDef::mesh`]
//!   must be keys of [`Scene::meshes`].
//!
//! All configuration structs use `#[serde(deny_unknown_fields)]`: an unrecognized key
//! is an error naming the offending key and the valid alternatives for its table.
//! Keys whose presence depends on a cargo feature are diagnosed separately, with a
//! message naming the required flag rather than reporting an unknown field.

use std::collections::HashMap;

use serde::Deserialize;
use serde::de::{self, Deserializer, SeqAccess, Visitor};

use crate::lcp_solver::LcpSolverVariant;
use crate::neighbor_search::NeighborSearchVariant;
use crate::sph::GravityMode;
use crate::sph::acceleration::AccelerationSchemeVariant;
use crate::sph::boundary_handling::{BoundaryHandlingVariant, VmParameters};
use crate::sph::integration_schemes::IntegrationSchemeVariant;
use crate::sph::kernel::KernelFnVariant;

/// Errors that can occur while loading and validating the parameter or scene
/// configuration files.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The file could not be read (missing, permissions, ...).
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// The file's contents are not valid TOML, or don't match the expected
    /// structure (missing/unknown fields, wrong types, ...).
    #[error("TOML error: {0}")]
    Toml(#[from] toml::de::Error),

    /// A key in `[parameters]` is only meaningful with a `cfl_time_step`
    /// feature configuration different from the one this binary was built
    /// with.
    #[error("{0}")]
    FeatureMismatch(String),
}

/// Full contents of the parameter file: both sections in one document.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParameterFile {
    /// Algorithm selection from `[procedures]`.
    pub procedures: Procedures,

    /// Numerical parameters from `[parameters]`.
    pub parameters: Parameters,
}

impl ParameterFile {
    /// Reads and validates the parameter file at `file_path`.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be read, is not valid TOML, is missing a top-level
    /// section, contains an unknown key or section, or configures a time-stepping
    /// mode unsupported by this build.
    pub fn from_file(file_path: &str) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(file_path)?;

        // Diagnose feature mismatches before the derived impl reports them as
        // unknown or missing fields.
        let document: toml::Table = toml::from_str(&text)?;
        check_time_step_keys(&document)?;

        // Deserialize from the source text so that TOML errors retain their spans.
        Ok(toml::from_str(&text)?)
    }
}

/// Algorithm selection, read from the `[procedures]` section of the parameter file.
///
/// Every field is required and selects one implementation used to instantiate the
/// generic simulation system. Values in TOML are the enum variant names.
///
/// ```toml
/// [procedures]
/// kernel_function    = "CubicBSpline3D"
/// integration_scheme = "EulerCromer"
/// acceleration_scheme = "MonolithicLCPSPH"
/// neighbor_search    = "SpatialHashing"
/// boundary_handling  = "StaticSampleBoundary"
/// ```
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Procedures {
    /// Smoothing kernel used for all SPH interpolations.
    ///
    /// Its support radius is configured separately via
    /// [`Parameters::kernel_support_radius`].
    pub kernel_function: KernelFnVariant,

    /// Time integration scheme advancing particle velocities and positions.
    ///
    /// Choose a scheme consistent with the selected [`Self::acceleration_scheme`]: solvers
    /// that already produce an integrated predicted state are meant to be paired with
    /// [`IntegrationSchemeVariant::TakePredicted`].
    pub integration_scheme: IntegrationSchemeVariant,

    /// Acceleration scheme that determines how accelerations are calculated
    /// and how contacts are resolved: either the `"MonolithicLCPSPH"` unit
    /// variant or a `Sequential` combination of a fluid solver and a
    /// boundary contact solver.
    ///
    /// State-equation solvers are governed by [`Parameters::stiffness`]; iterative
    /// solvers by [`Parameters::target_fluid_volume_error`],
    /// [`Parameters::relaxation_factor`] and [`Parameters::min_diagonal_element`].
    pub acceleration_scheme: AccelerationSchemeVariant,

    /// Acceleration structure used to find neighboring particles.
    ///
    /// Cell sizing is derived from [`Parameters::kernel_support_radius`].
    pub neighbor_search: NeighborSearchVariant,

    /// Strategy for handling fluid–boundary interaction.
    ///
    /// Sampling-based variants use [`Parameters::rest_density_grid_spacing`] and
    /// [`Parameters::boundary_rest_volume_weighting`].
    pub boundary_handling: BoundaryHandlingVariant,

    /// LCP solver variant for the rigid-rigid contact solve
    /// (`VolumeMapBoundary`). Ignored by other boundary handlings.
    ///
    /// One of `"ProjectedJacobi"`, `"NncgClamp"`, `"NncgReset"`.
    /// Defaults to `NncgClamp` when omitted.
    #[serde(default)]
    pub contact_ncp_solver: LcpSolverVariant,

    /// LCP solver variant for the fluid pressure solve (`LCPSPH` fluid
    /// solver). Ignored by fluid solvers that solve no LCP.
    ///
    /// Defaults to `NncgClamp` when omitted.
    #[serde(default)]
    pub fluid_lcp_solver: LcpSolverVariant,
}

/// Numerical parameters, read from the `[parameters]` section of the parameter file.
///
/// Apart from the boundary discretization knobs carrying explicit serde defaults below,
/// none of the fields have defaults: **every** field present in the current build
/// must appear in the file. Which time-stepping fields exist depends on the
/// `cfl_time_step` feature (see [`Self::time_increment`] versus
/// [`Self::max_time_increment`], [`Self::cfl_number`] and [`Self::cfl_number_rigid`]).
///
/// Solver-specific fields must be supplied regardless of which acceleration scheme
/// [`Procedures::acceleration_scheme`] selects; unused ones are ignored at run time.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    /// Maximum number of simulated time steps buffered between the simulation worker
    /// and the frontend.
    ///
    /// Acts as backpressure: once the buffer is full the worker stalls instead of
    /// running ahead and growing memory without bound.
    pub buffer_length_limit: usize,

    /// Fixed simulation time step.
    ///
    /// Only present when the crate is built **without** the `cfl_time_step` feature;
    /// otherwise use [`Self::max_time_increment`] and [`Self::cfl_number`].
    #[cfg(not(feature = "cfl_time_step"))]
    pub time_increment: f64,

    /// Upper bound for the adaptive time step.
    ///
    /// Only present with the `cfl_time_step` feature; the step actually taken is the
    /// smaller of this value and the CFL-limited step derived from
    /// [`Self::cfl_number`].
    #[cfg(feature = "cfl_time_step")]
    pub max_time_increment: f64,

    /// Courant–Friedrichs–Lewy safety factor limiting the adaptive time step relative
    /// to the maximum particle velocity and the kernel support radius.
    ///
    /// Only present with the `cfl_time_step` feature. Smaller values are more
    /// conservative.
    #[cfg(feature = "cfl_time_step")]
    pub cfl_number: f64,
    #[cfg(feature = "cfl_time_step")]
    pub cfl_number_rigid: f64,

    /// Spacing of the regular grid used to sample geometry into particles and to
    /// compute rest volumes.
    ///
    /// Together with the fluid rest density this determines particle masses, and it
    /// should be chosen consistently with [`Self::kernel_support_radius`].
    pub rest_density_grid_spacing: f64,

    /// Support radius of the smoothing kernel selected by
    /// [`Procedures::kernel_function`].
    ///
    /// Also sizes the cells of the neighbor search: larger values mean more neighbors
    /// per particle, smoother fields and higher cost per step.
    pub kernel_support_radius: f64,

    /// Volume Map cubic serendipity discretization cell size in
    /// units of rest_density_grid_spacing.
    ///
    /// Used for every boundary that does not override it via
    /// [`StaticBoundaryDef::cubic_serendipity_cell_size`] or
    /// [`DynamicBoundaryDef::cubic_serendipity_cell_size`].
    pub cubic_serendipity_cell_size: f64,

    /// Height threshold below which particles are deactivated.
    ///
    /// Particles that leave the domain (for example through a leaking boundary) fall
    /// past this level and are excluded from further computation instead of degrading
    /// performance indefinitely.
    pub disable_particles_below: f64,

    /// Artificial viscosity coefficient for fluid–fluid interaction.
    ///
    /// Damps relative motion between neighboring fluid particles; larger values give
    /// a more viscous, more stable but less lively fluid.
    pub fluid_viscosity: f64,

    /// Artificial viscosity coefficient for fluid–boundary interaction.
    ///
    /// Controls the amount of friction at walls: `0.0` approximates a free-slip
    /// boundary, larger values approach no-slip.
    pub boundary_viscosity: f64,

    /// Friction coefficient of boundary that determines the
    /// amount of Coulomb friction between colliding dynamic boundaries.
    pub boundary_friction_coefficient: f64,

    /// Weighting of the boundary contribution to the pressure acceleration of fluid
    /// particles.
    ///
    /// `1.0` applies the boundary term unmodified; lower values soften the repulsion
    /// at walls, higher values stiffen it.
    pub boundary_pressure_acceleration_weighting: f64,

    /// Scaling factor applied to the computed rest volumes of boundary samples.
    ///
    /// Compensates for over- or under-estimated boundary volumes produced by the
    /// sampling in [`Procedures::boundary_handling`], which otherwise show up as
    /// density errors near walls.
    pub boundary_rest_volume_weighting: f64,

    /// Stiffness constant of the state equation.
    ///
    /// Used by state-equation pressure solvers: higher values enforce
    /// incompressibility more strongly but require a smaller time step. Ignored by
    /// iterative solvers.
    pub stiffness: f64,

    // /// Number of iterations to perform in the iterative pressure solver.
    // solver_iterations: u32,
    /// Volume/density error at which an iterative pressure solver is considered converged,
    /// in percent of a fluid sample's rest volume/density (e.g. `0.01` means 0.01 %).
    ///
    /// Ignored by state-equation solvers.
    pub target_fluid_volume_error: f64,

    /// Volume error at which an iterative pressure solver that solves the
    /// rigid contact problem is considered converged, in percent of a fluid sample's
    /// rest volume (e.g. `0.01` means 0.01 %).
    pub target_contact_volume_error: f64,

    /// Friction error at which an iterative pressure solver is considered converged,
    /// in units of velocity.
    pub target_contact_friction_error: f64,

    /// Relaxation factor of the iterative pressure solver's update.
    ///
    /// Values below `1.0` under-relax and improve stability; values that are too large
    /// can make the iteration diverge. Ignored by state-equation solvers.
    pub relaxation_factor: f64,

    /// Lower bound on the magnitude of the system matrix diagonal in the iterative
    /// pressure solver.
    ///
    /// Guards against division by near-zero diagonal elements, which occur for
    /// particles with too few neighbors (free surface, isolated droplets). Ignored by
    /// state-equation solvers.
    pub min_diagonal_element: f64,

    /// Degree of the Gauss–Legendre quadrature rule used to build volume maps
    /// and signed-distance fields of boundary meshes.
    ///
    /// Only consumed by `VolumeMapBoundary`; ignored by sampling-based
    /// boundary handlings. Higher degrees resolve the boundary geometry more
    /// accurately but make the setup more expensive. Must be at least `1`.
    /// Defaults to `30` when omitted.
    #[serde(default = "default_gauss_legendre_quadrature_degree")]
    pub gauss_legendre_quadrature_degree: usize,

    /// Degree of the Gauss–Legendre quadrature rule used to integrate the
    /// rigid contact cells of the rigid-rigid contact problem.
    ///
    /// Only consumed by `VolumeMapBoundary` with at least two boundaries, one
    /// of them dynamic (i.e. when rigid contact can occur); ignored otherwise.
    /// Higher degrees integrate the contact pressure more accurately at a
    /// higher cost per contact solve. Must be at least `1`. Defaults to `4`
    /// when omitted.
    #[serde(default = "default_contact_handling_gauss_legendre_quadrature_degree")]
    pub contact_handling_gauss_legendre_quadrature_degree: usize,

    /// Edge length of the rigid contact cells, in units of
    /// [`Self::kernel_support_radius`].
    ///
    /// Only consumed by `VolumeMapBoundary` with rigid contact (see
    /// [`Self::contact_handling_gauss_legendre_quadrature_degree`]); smaller
    /// values resolve the contact pressure distribution more finely at the
    /// cost of more contact unknowns per solve. Should be positive.
    /// Defaults to `0.5` when omitted.
    #[serde(default = "default_contact_cell_size_factor")]
    pub contact_cell_size_factor: f64,

    /// Directory of the persistent volume-map field cache.
    ///
    /// Only consumed by `VolumeMapBoundary`: when set, the discretized
    /// signed-distance fields and volume maps of all boundaries are stored
    /// under this directory, content-addressed by mesh geometry and the
    /// discretization parameters above, and reused by later simulations
    /// with identical inputs instead of being rebuilt. Identical objects
    /// within one scene share their fields regardless of this setting.
    ///
    /// Resolution is relative to the working directory the simulation was
    /// started from. Omit the key (the default) to keep everything in
    /// memory only.
    #[serde(default)]
    pub volume_map_cache: Option<String>,

    /// Fluid phases available in the simulation, given as `[[parameters.fluid]]`
    /// entries.
    ///
    /// Each [`Fluid::id`] can be referenced by [`FluidDef::fluid_id`] in the scene
    /// file; several entries with different rest densities enable multi-fluid scenes.
    pub fluid: Vec<FluidProperties>,
}

/// Definition of a single fluid phase, given as a `[[parameters.fluid]]` entry.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FluidProperties {
    /// Identifier of this fluid phase.
    ///
    /// Referenced by [`FluidDef::fluid_id`] in the scene file. Ids are expected to be
    /// unique across [`Parameters::fluid`].
    pub id: u32,

    /// Rest density of this fluid phase.
    ///
    /// Together with [`Parameters::rest_density_grid_spacing`] it determines the mass
    /// of the particles sampled for this phase.
    pub rest_density: f64,
}

/// Contents of the scene file: lighting, mesh assets and the geometry placed in the
/// simulation domain.
///
/// Unlike [`Parameters`], the keys of this struct sit at the top level of the file.
///
/// ```toml
/// [light]
/// position = [5.0, 8.0, 5.0]
///
/// [meshes]
/// container = "assets/container.obj"
/// drop      = "assets/sphere.obj"
///
/// [[fluid]]
/// mesh     = "drop"
/// fluid_id = 0
///
/// [[boundary.static]]
/// mesh        = "container"
/// boundary_id = 0
/// ```
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    /// Physical model used for gravity.
    ///
    /// `Uniform` applies a constant downward acceleration to every particle and
    /// dynamic boundary, independent of position -- the behavior always used
    /// before this field existed. `Radial` instead attracts everything toward
    /// a fixed center point, with the same `9.81` strength, falling off with
    /// distance and softened near the center to avoid a singular acceleration.
    /// Static boundaries (no center of mass) are unaffected by `Radial`.
    ///
    /// Defaults to `Uniform` when omitted, so existing parameter files that
    /// predate this field keep working unmodified.
    ///
    /// ```toml
    /// [parameters]
    /// gravity_mode = { type = "Uniform" }
    /// # or:
    /// gravity_mode = { type = "Radial", center = [0.0, 0.0, 0.0] }
    /// ```
    #[serde(default)]
    pub gravity_mode: GravityMode,

    /// Light source used when rendering the scene.
    pub light: Light,

    /// Mesh assets as a map from name to file path.
    ///
    /// The names are referenced by [`FluidDef::mesh`], [`StaticBoundaryDef::mesh`] and
    /// [`DynamicBoundaryDef::mesh`], so a mesh reused several times is declared once.
    /// Relative paths are resolved against the process working directory.
    pub meshes: HashMap<String, String>,

    /// Fluid volumes to sample with particles, given as `[[fluid]]` entries.
    ///
    /// Defaults to empty, which yields a simulation without fluid.
    #[serde(default)]
    pub fluid: Vec<FluidDef>,

    /// Static and dynamic boundary geometry.
    ///
    /// Defaults to empty, which yields an unbounded domain.
    #[serde(default)]
    pub boundary: BoundaryDefs,
}

impl Scene {
    /// Reads and deserializes the scene file at `file_path`.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be read, is not valid TOML, is missing `[light]` or
    /// `[meshes]`, or contains an unknown key or section. Mesh names and fluid ids are
    /// *not* validated here.
    pub fn from_file(file_path: &str) -> Result<Self, ConfigError> {
        // Read the scene file
        let config: Self = toml::from_str(&std::fs::read_to_string(file_path)?)?;
        Ok(config)
    }
}

/// Light source of the scene, given as the `[light]` section.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Light {
    /// World-space position of the point light as `[x, y, z]`.
    pub position: [f64; 3],
}

/// Placement of a fluid volume, given as a `[[fluid]]` entry.
///
/// The referenced mesh is sampled with particles using
/// [`Parameters::rest_density_grid_spacing`]; the transform is applied to the mesh
/// before sampling.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FluidDef {
    /// Name of the mesh to sample, as declared in [`Scene::meshes`].
    pub mesh: String,

    /// Fluid phase assigned to the sampled particles.
    ///
    /// Must match a [`Fluid::id`] in [`Parameters::fluid`].
    pub fluid_id: u32,

    /// Translation applied to the mesh as `[x, y, z]`. Defaults to `[0.0, 0.0, 0.0]`.
    #[serde(default)]
    pub translation: [f64; 3],

    /// Rotation applied to the mesh as Euler angles in **degrees**.
    /// Defaults to `[0.0, 0.0, 0.0]`.
    #[serde(default)]
    pub rotation_euler_deg: [f64; 3],

    /// Scaling applied to the mesh, defaulting to `[1.0, 1.0, 1.0]`.
    ///
    /// Accepts either a single number for uniform scaling or an array of three
    /// numbers: `scale = 2.0` is equivalent to `scale = [2.0, 2.0, 2.0]`.
    #[serde(default = "default_scale", deserialize_with = "deserialize_scale")]
    pub scale: [f64; 3],
}

/// Boundary geometry of the scene, given as the `[boundary]` section.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryDefs {
    /// Immobile boundaries, given as `[[boundary.static]]` entries.
    ///
    /// Named `static` in TOML because the Rust identifier is a keyword.
    #[serde(default, rename = "static")]
    pub statics: Vec<StaticBoundaryDef>,

    /// Movable boundaries, given as `[[boundary.dynamic]]` entries.
    #[serde(default)]
    pub dynamic: Vec<DynamicBoundaryDef>,
}

/// Placement of a static boundary, given as a `[[boundary.static]]` entry.
///
/// Static boundaries are sampled once during setup and never move, so their neighbor
/// information can be reused across time steps.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StaticBoundaryDef {
    /// Name of the boundary mesh, as declared in [`Scene::meshes`].
    pub mesh: String,

    /// Identifier of this boundary, used to distinguish boundaries in measurements
    /// and rendering.
    pub boundary_id: u32,

    /// Translation applied to the mesh as `[x, y, z]`. Defaults to `[0.0, 0.0, 0.0]`.
    #[serde(default)]
    pub translation: [f64; 3],

    /// Rotation applied to the mesh as Euler angles in **degrees**.
    /// Defaults to `[0.0, 0.0, 0.0]`.
    #[serde(default)]
    pub rotation_euler_deg: [f64; 3],

    /// Scaling applied to the mesh, defaulting to `[1.0, 1.0, 1.0]`.
    ///
    /// Accepts a single number for uniform scaling or an array of three numbers.
    #[serde(default = "default_scale", deserialize_with = "deserialize_scale")]
    pub scale: [f64; 3],

    /// How vertex normals of this mesh are derived for shading.
    ///
    /// Defaults to [`VertexNormalRenderOption::FaceNormals`].
    #[serde(default)]
    pub render_vertex_normals: VertexNormalRenderOption,

    /// How the rest depth of the fluid column follows from the fluid's rest
    /// volume, if **this** boundary is responsible for the fluid depth.
    ///
    /// Optional; at most one boundary in the scene may define it (enforced
    /// at construction). See [`FluidDepthDef`] for semantics and variants.
    #[serde(default)]
    pub fluid_depth: Option<FluidDepthDef>,

    /// Per-boundary override of
    /// [`Parameters::cubic_serendipity_cell_size`] for this boundary's
    /// volume-map/SDF discretization, in units of `rest_density_grid_spacing`.
    ///
    /// Optional; when omitted, the global parameter applies. Only consumed
    /// by `VolumeMapBoundary` (ignored by sampling-based handlings). Must be
    /// finite and positive. Must be set on the scene entry rather than
    /// keyed by `boundary_id`, since several entries may share one id.
    #[serde(default)]
    pub cubic_serendipity_cell_size: Option<f64>,
}

/// Dynamic boundary that acts as a rigid body, given as a `[[boundary.dynamic]]` entry.
///
/// Same fields as [`StaticBoundaryDef`], but the geometry is capable of performing rigid body
/// movemnts during the simulation interacting with the simulated fluid.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicBoundaryDef {
    /// Name of the boundary mesh, as declared in [`Scene::meshes`].
    pub mesh: String,

    /// Identifier of this boundary, used to distinguish boundaries in measurements
    /// and rendering.
    pub boundary_id: u32,

    /// Density of the rigid body which is used to calculate the total mass
    /// and the inertia tensor.
    pub density: f64,

    /// Initial translation applied to the mesh as `[x, y, z]`.
    /// Defaults to `[0.0, 0.0, 0.0]`.
    #[serde(default)]
    pub translation: [f64; 3],

    /// Initial rotation around the center of mass of the mesh applied to the mesh as Euler angles in **degrees**.
    /// Defaults to `[0.0, 0.0, 0.0]`.
    #[serde(default)]
    pub rotation_euler_deg: [f64; 3],

    /// Initial linear velocity of rigid body.
    /// Defaults to `[0.0, 0.0, 0.0]`.
    #[serde(default)]
    pub velocity: [f64; 3],

    /// Initial angular velocity of rigid body.
    /// Defaults to `[0.0, 0.0, 0.0]`.
    #[serde(default)]
    pub angular_velocity: [f64; 3],

    /// Scaling applied to the mesh, defaulting to `[1.0, 1.0, 1.0]`.
    ///
    /// Accepts a single number for uniform scaling or an array of three numbers.
    #[serde(default = "default_scale", deserialize_with = "deserialize_scale")]
    pub scale: [f64; 3],

    /// How vertex normals of this mesh are derived for shading.
    ///
    /// Defaults to [`VertexNormalRenderOption::FaceNormals`].
    #[serde(default)]
    pub render_vertex_normals: VertexNormalRenderOption,

    /// How the rest depth of the fluid column follows from the fluid's rest
    /// volume, if **this** boundary is responsible for the fluid depth.
    ///
    /// Parses symmetrically to [`StaticBoundaryDef::fluid_depth`] so the
    /// error is a clear setup-time rejection rather than a checkout-time
    /// `deny_unknown_fields` surprise — but dynamic definitions are
    /// **rejected at construction**: a volume→depth relation is not
    /// pose-invariant under rigid motion. Declare it on a static boundary.
    #[serde(default)]
    pub fluid_depth: Option<FluidDepthDef>,

    /// Per-boundary override of
    /// [`Parameters::cubic_serendipity_cell_size`] for this boundary's
    /// volume-map/SDF discretization, in units of `rest_density_grid_spacing`.
    ///
    /// Optional; when omitted, the global parameter applies. Only consumed
    /// by `VolumeMapBoundary` (ignored by sampling-based handlings). Must be
    /// finite and positive. Must be set on the scene entry rather than
    /// keyed by `boundary_id`, since several entries may share one id.
    #[serde(default)]
    pub cubic_serendipity_cell_size: Option<f64>,
}

/// Method used to derive vertex normals of a boundary mesh for shading.
#[derive(Debug, Default, Copy, Clone, Deserialize)]
pub enum VertexNormalRenderOption {
    /// Use the normal of each face, giving faceted shading with hard edges.
    ///
    /// Suitable for boxes and other flat-sided geometry.
    #[default]
    FaceNormals,

    /// Average adjacent face normals weighted by their incident angles, giving smooth
    /// shading.
    ///
    /// Suitable for curved geometry such as spheres and cylinders.
    AngleWeightedPseudoNormals,
}

/// How the rest depth of the fluid column follows from the fluid's rest
/// volume, declared in the scene on the boundary that encloses the fluid —
/// the user decides which boundary is responsible; in practice that is the
/// boundary enclosing the whole fluid.
///
/// A scene-level property consumed by
/// [`BoundaryHandling::get_fluid_depth`](crate::sph::boundary_handling::BoundaryHandling::get_fluid_depth):
/// the depth of free-surface rise in the defining boundary's cavity given
/// the active samples' total rest volume. **At most one boundary per scene
/// may define it** (enforced at system construction, along with the rules
/// below). Absent everywhere ⇒ depth `0.` = unknown.
///
/// ```toml
/// [[boundary.static]]
/// mesh = "container"
/// fluid_depth = "fill_curve"                                # from this boundary's own mesh
/// # alternatives:
/// fluid_depth = { constant = { depth = 3.0 } }              # nominal/pinned depth
/// fluid_depth = { linear = { cross_section = 100.0 } }      # depth = V_total / A
/// ```
///
/// Only meaningful with uniform (`-z`) gravity: a definition on a dynamic
/// boundary is rejected at construction (a volume→depth relation is not
/// pose-invariant under rigid motion), and so is a definition combined
/// with `GravityMode::Radial`.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum FluidDepthDef {
    /// Precompute a monotone height→cumulative-volume table from this
    /// boundary's transformed mesh — i.e. its closed cavity — and derive
    /// the depth by table inversion. No user math required; exact within
    /// the table's sampling resolution.
    FillCurve,
    /// A fixed depth, e.g. the nominal depth of a fluid block in a scene
    /// without a closed container, or an exact analytic reference value
    /// against which a `fill_curve` can be cross-checked.
    Constant {
        /// Rest depth of the fluid column. Must be `>= 0`.
        depth: f64,
    },
    /// `depth = V_total / cross_section` — a vertical-walled tank. Also the
    /// only option for a container composed of several boundary meshes
    /// (no single closed cavity exists to `fill_curve` against).
    Linear {
        /// Horizontal cross-section area of the container. Must be `> 0`.
        cross_section: f64,
    },
}

/// Keys of `[parameters]` that belong to the *other* `cfl_time_step` configuration,
/// paired with the diagnostic shown when one of them is encountered.
///
/// Without this check such a key produces either `unknown field ...` or a
/// `missing field ...` error for its counterpart, neither of which mentions the
/// feature flag that actually causes the mismatch.
#[cfg(feature = "cfl_time_step")]
const INACTIVE_TIME_STEP_KEYS: &[(&str, &str)] = &[(
    "time_increment",
    "`time_increment` configures a fixed time step, but this binary was built with \
     the `cfl_time_step` feature. Use `max_time_increment` and `cfl_number` instead, \
     or rebuild without the feature.",
)];

/// See the `cfl_time_step` variant of this constant.
#[cfg(not(feature = "cfl_time_step"))]
const INACTIVE_TIME_STEP_KEYS: &[(&str, &str)] = &[
    (
        "max_time_increment",
        "`max_time_increment` requires the `cfl_time_step` feature, which this binary \
         was built without. Use `time_increment` instead, or rebuild with \
         `--features cfl_time_step`.",
    ),
    (
        "cfl_number",
        "`cfl_number` requires the `cfl_time_step` feature, which this binary was \
         built without. Use `time_increment` instead, or rebuild with \
         `--features cfl_time_step`.",
    ),
];

/// Rejects `[parameters]` keys that are only meaningful in the other
/// `cfl_time_step` configuration.
///
/// # Errors
///
/// Returns a message naming the offending key and the required feature flag.
fn check_time_step_keys(document: &toml::Table) -> Result<(), ConfigError> {
    let Some(parameters) = document.get("parameters").and_then(toml::Value::as_table) else {
        return Ok(());
    };

    for (key, diagnostic) in INACTIVE_TIME_STEP_KEYS {
        if parameters.contains_key(*key) {
            return Err(ConfigError::FeatureMismatch((*diagnostic).to_string()));
        }
    }

    Ok(())
}

/// Default for the `scale` fields: no scaling.
fn default_scale() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

// Defaults of the boundary-handling discretization knobs. All sourced from
// `VmParameters::default()` so the parameter file defaults and the defaults
// of a directly constructed (unconfigured) boundary handling can never
// drift apart.

/// Default of [`Parameters::gauss_legendre_quadrature_degree`].
fn default_gauss_legendre_quadrature_degree() -> usize {
    VmParameters::default().volume_map_quadrature_degree
}

/// Default of [`Parameters::contact_handling_gauss_legendre_quadrature_degree`].
fn default_contact_handling_gauss_legendre_quadrature_degree() -> usize {
    VmParameters::default().contact_quadrature_degree
}

/// Default of [`Parameters::contact_cell_size_factor`].
fn default_contact_cell_size_factor() -> f64 {
    VmParameters::default().contact_cell_size_factor
}

/// Deserializes a scale factor from either a single number or an array of three
/// numbers.
///
/// A scalar `s` is expanded to `[s, s, s]`, so both `scale = 2.0` and
/// `scale = [2.0, 2.0, 2.0]` are accepted.
fn deserialize_scale<'de, D>(deserializer: D) -> Result<[f64; 3], D::Error>
where
    D: Deserializer<'de>,
{
    struct ScaleVisitor;

    impl<'de> Visitor<'de> for ScaleVisitor {
        type Value = [f64; 3];

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(f, "a number or an array of 3 numbers")
        }

        fn visit_f64<E: de::Error>(self, v: f64) -> Result<[f64; 3], E> {
            if v < 0.0 {
                return Err(de::Error::invalid_value(
                    de::Unexpected::Float(v),
                    &"a non-negative scale factor",
                ));
            }
            Ok([v, v, v])
        }

        fn visit_i64<E: de::Error>(self, v: i64) -> Result<[f64; 3], E> {
            if v < 0 {
                return Err(de::Error::invalid_value(
                    de::Unexpected::Signed(v),
                    &"a non-negative scale factor",
                ));
            }
            Ok([v as f64, v as f64, v as f64])
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<[f64; 3], A::Error> {
            let x = seq
                .next_element::<f64>()?
                .ok_or_else(|| de::Error::invalid_length(0, &self))?;
            let y = seq
                .next_element::<f64>()?
                .ok_or_else(|| de::Error::invalid_length(1, &self))?;
            let z = seq
                .next_element::<f64>()?
                .ok_or_else(|| de::Error::invalid_length(2, &self))?;
            for (axis, v) in [("x", x), ("y", y), ("z", z)] {
                if v < 0.0 {
                    return Err(de::Error::invalid_value(
                        de::Unexpected::Float(v),
                        &format!("a non-negative scale factor for {axis}").as_str(),
                    ));
                }
            }
            Ok([x, y, z])
        }
    }

    deserializer.deserialize_any(ScaleVisitor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_field_is_rejected() {
        let err =
            toml::from_str::<Light>("position = [0.0, 0.0, 0.0]\ncolour = \"red\"").unwrap_err();
        assert!(err.to_string().contains("unknown field"), "{err}");
    }

    #[test]
    fn unknown_section_is_rejected() {
        let err = toml::from_str::<Scene>(
            "[light]\nposition = [0.0, 0.0, 0.0]\n[meshes]\n[rendering]\nsamples = 4",
        )
        .unwrap_err();
        assert!(err.to_string().contains("unknown field"), "{err}");
    }

    #[test]
    fn inactive_time_step_key_names_the_feature() {
        #[cfg(feature = "cfl_time_step")]
        let document: toml::Table = toml::from_str("[parameters]\ntime_increment = 0.001").unwrap();
        #[cfg(not(feature = "cfl_time_step"))]
        let document: toml::Table = toml::from_str("[parameters]\ncfl_number = 0.4").unwrap();

        let err = check_time_step_keys(&document).unwrap_err();
        assert!(err.to_string().contains("cfl_time_step"), "{err}");
    }

    // ─── default_scale ──────────────────────────────────────────────────

    #[test]
    fn default_scale_is_no_scaling() {
        assert_eq!(default_scale(), [1.0, 1.0, 1.0]);
    }

    // ─── deserialize_scale ──────────────────────────────────────────────
    //
    // Tested via a minimal wrapper struct using the exact same
    // `#[serde(deserialize_with = "deserialize_scale")]` attribute as the
    // real `FluidDef`/`StaticBoundaryDef`/`DynamicBoundaryDef` — this is
    // possible here (but not from an external test file) because
    // `deserialize_scale` is private.

    #[derive(Debug, Deserialize)]
    struct ScaleWrapper {
        #[serde(deserialize_with = "deserialize_scale")]
        scale: [f64; 3],
    }

    #[test]
    fn deserialize_scale_accepts_a_scalar_float() {
        let w: ScaleWrapper = toml::from_str("scale = 2.0").unwrap();
        assert_eq!(w.scale, [2.0, 2.0, 2.0]);
    }

    #[test]
    fn deserialize_scale_accepts_a_scalar_integer() {
        // TOML integers deserialize as i64, exercising `visit_i64` rather
        // than `visit_f64`.
        let w: ScaleWrapper = toml::from_str("scale = 2").unwrap();
        assert_eq!(w.scale, [2.0, 2.0, 2.0]);
    }

    #[test]
    fn deserialize_scale_rejects_a_negative_scalar_float() {
        assert!(toml::from_str::<ScaleWrapper>("scale = -1.0").is_err());
    }

    #[test]
    fn deserialize_scale_rejects_a_negative_scalar_integer() {
        assert!(toml::from_str::<ScaleWrapper>("scale = -1").is_err());
    }

    #[test]
    fn deserialize_scale_accepts_an_explicit_array_of_three() {
        let w: ScaleWrapper = toml::from_str("scale = [1.0, 2.0, 3.0]").unwrap();
        assert_eq!(w.scale, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn deserialize_scale_rejects_an_array_that_is_too_short() {
        let err = toml::from_str::<ScaleWrapper>("scale = [1.0, 2.0]").unwrap_err();
        assert!(
            err.to_string().contains("invalid length") || err.to_string().is_empty(),
            "{err}"
        );
    }

    #[test]
    fn deserialize_scale_rejects_a_negative_array_element() {
        assert!(toml::from_str::<ScaleWrapper>("scale = [1.0, -2.0, 3.0]").is_err());
        assert!(toml::from_str::<ScaleWrapper>("scale = [-1.0, 2.0, 3.0]").is_err());
        assert!(toml::from_str::<ScaleWrapper>("scale = [1.0, 2.0, -3.0]").is_err());
    }

    #[test]
    fn deserialize_scale_silently_accepts_extra_array_elements() {
        // `visit_seq` only ever calls `next_element` three times and never
        // checks whether the sequence is exhausted afterwards — so a
        // fourth (or further) element is simply never read, not rejected.
        // Documents this permissive behavior explicitly rather than
        // asserting an invented "should reject trailing elements" contract
        // this function doesn't actually implement.
        let w: ScaleWrapper = toml::from_str("scale = [1.0, 2.0, 3.0, 4.0]").unwrap();
        assert_eq!(w.scale, [1.0, 2.0, 3.0]);
    }

    // ─── FluidDepthDef deserialization (wire format) ───────────────────
    //
    // Pinned to the snake_case variant tags agreed in the scene-format
    // plan (`fill_curve` / `constant` / `linear`), *not* to the PascalCase
    // Rust variant names — unlike e.g. `render_vertex_normals` values,
    // this key is new in the same revision that defines it, so no
    // backwards compatibility keeps any other spelling alive.

    /// Minimal full TOML text of a `[[boundary.static]]` entry carrying
    /// the given `fluid_depth` line(s).
    fn static_boundary_toml(fluid_depth: &str) -> String {
        format!("mesh = \"cube\"\nboundary_id = 0\n{fluid_depth}")
    }

    #[test]
    fn fluid_depth_fill_curve_parses_from_a_bare_string() {
        let def: StaticBoundaryDef =
            toml::from_str(&static_boundary_toml("fluid_depth = \"fill_curve\"")).unwrap();
        assert!(matches!(def.fluid_depth, Some(FluidDepthDef::FillCurve)));
    }

    #[test]
    fn fluid_depth_constant_and_linear_parse_from_tables() {
        let def: StaticBoundaryDef = toml::from_str(&static_boundary_toml(
            "fluid_depth = { constant = { depth = 3.0 } }",
        ))
        .unwrap();
        assert!(matches!(
            def.fluid_depth,
            Some(FluidDepthDef::Constant { depth: 3.0 })
        ));

        let def: StaticBoundaryDef = toml::from_str(&static_boundary_toml(
            "fluid_depth = { linear = { cross_section = 12.5 } }",
        ))
        .unwrap();
        assert!(matches!(
            def.fluid_depth,
            Some(FluidDepthDef::Linear {
                cross_section: 12.5
            })
        ));
    }

    #[test]
    fn fluid_depth_is_absent_by_default() {
        let def: StaticBoundaryDef = toml::from_str(&static_boundary_toml("")).unwrap();
        assert!(def.fluid_depth.is_none());
    }

    #[test]
    fn fluid_depth_rejects_unknown_and_pascal_cased_variants() {
        // `formula` was the dropped fourth variant — must be a hard
        // error, never a silent ignore.
        let err =
            toml::from_str::<StaticBoundaryDef>(&static_boundary_toml("fluid_depth = \"formula\""))
                .unwrap_err();
        assert!(err.to_string().contains("unknown variant"), "{err}");

        // The wire format is snake_case; the Rust variant name must not
        // parse (and thereby cannot keep working by accident).
        let err = toml::from_str::<StaticBoundaryDef>(&static_boundary_toml(
            "fluid_depth = \"FillCurve\"",
        ))
        .unwrap_err();
        assert!(err.to_string().contains("unknown variant"), "{err}");
    }

    #[test]
    fn fluid_depth_rejects_unknown_and_missing_fields() {
        // deny_unknown_fields: a typo'd `depth` key must not be silently
        // swallowed.
        let err = toml::from_str::<StaticBoundaryDef>(&static_boundary_toml(
            "fluid_depth = { constant = { deph = 3.0 } }",
        ))
        .unwrap_err();
        let message = err.to_string();
        assert!(message.contains("unexpected keys"), "{message}");
        assert!(message.contains("deph"), "{message}");

        // the mandatory `depth` cannot be defaulted away — the message
        // must name the missing key
        let err = toml::from_str::<StaticBoundaryDef>(&static_boundary_toml(
            "fluid_depth = { constant = {} }",
        ))
        .unwrap_err();
        let message = err.to_string();
        assert!(message.contains("depth"), "{message}");
    }

    #[test]
    fn fluid_depth_parses_symmetrically_on_dynamic_boundaries() {
        // The key must parse on `[[boundary.dynamic]]` too — it is
        // *rejected later, at construction* (not pose-invariant), rather
        // than tripping `deny_unknown_fields` here with a confusing
        // "unknown field" message.
        let def: DynamicBoundaryDef = toml::from_str(
            "mesh = \"cube\"\nboundary_id = 0\ndensity = 1000.0\nfluid_depth = \"fill_curve\"",
        )
        .unwrap();
        assert!(matches!(def.fluid_depth, Some(FluidDepthDef::FillCurve)));
    }

    // ─── check_time_step_keys: additional coverage ─────────────────────

    #[test]
    fn check_time_step_keys_ok_when_no_parameters_section_exists() {
        let document: toml::Table = toml::from_str("[procedures]\n").unwrap();
        assert!(check_time_step_keys(&document).is_ok());
    }

    #[test]
    fn check_time_step_keys_ok_when_parameters_section_has_no_offending_keys() {
        let document: toml::Table =
            toml::from_str("[parameters]\nbuffer_length_limit = 10\n").unwrap();
        assert!(check_time_step_keys(&document).is_ok());
    }

    #[cfg(not(feature = "cfl_time_step"))]
    #[test]
    fn check_time_step_keys_flags_each_inactive_key_individually() {
        // Without `cfl_time_step`, BOTH `max_time_increment` and
        // `cfl_number` are inactive; verify each is individually detected
        // (not just whichever happens to be first in the const array).
        for key in ["max_time_increment", "cfl_number"] {
            let document: toml::Table =
                toml::from_str(&format!("[parameters]\n{key} = 0.4\n")).unwrap();
            let err = check_time_step_keys(&document).unwrap_err();
            let message = err.to_string();
            assert!(
                message.contains(key),
                "expected message to mention '{key}': {message}"
            );
            assert!(message.contains("cfl_time_step"), "{message}");
        }
    }

    #[cfg(not(feature = "cfl_time_step"))]
    #[test]
    fn check_time_step_keys_reports_the_first_matching_key_when_several_are_present() {
        // The scan returns on the first match, so if a file mistakenly
        // sets BOTH inactive keys, only the first one (in
        // `INACTIVE_TIME_STEP_KEYS`'s declared order) is named.
        let document: toml::Table =
            toml::from_str("[parameters]\nmax_time_increment = 0.4\ncfl_number = 0.5\n").unwrap();
        let err = check_time_step_keys(&document).unwrap_err();
        assert!(err.to_string().contains("max_time_increment"), "{err}");
    }

    // ─── boundary discretization knobs ──────────────────────────────────

    /// Time-step keys required by the current build.
    #[cfg(not(feature = "cfl_time_step"))]
    fn time_step_toml() -> &'static str {
        "time_increment = 0.001\n"
    }

    /// Time-step keys required by the current build.
    #[cfg(feature = "cfl_time_step")]
    fn time_step_toml() -> &'static str {
        "max_time_increment = 0.02\ncfl_number = 0.4\ncfl_number_rigid = 0.2\n"
    }

    /// `[parameters]` document with every *required* key, but none of the
    /// optional boundary discretization knobs.
    fn parameters_text_without_discretization_knobs() -> String {
        format!(
            "buffer_length_limit = 100\n\
             {}\
             rest_density_grid_spacing = 0.05\n\
             kernel_support_radius = 0.1\n\
             cubic_serendipity_cell_size = 4.0\n\
             disable_particles_below = -100.0\n\
             fluid_viscosity = 0.01\n\
             boundary_viscosity = 0.01\n\
             boundary_friction_coefficient = 0.5\n\
             boundary_pressure_acceleration_weighting = 1.0\n\
             boundary_rest_volume_weighting = 1.0\n\
             stiffness = 500.0\n\
             target_fluid_volume_error = 0.01\n\
             target_contact_volume_error = 0.001\n\
             target_contact_friction_error = 1e-3\n\
             relaxation_factor = 0.5\n\
             min_diagonal_element = 1e-9\n\
             fluid = []\n",
            time_step_toml()
        )
    }

    #[test]
    fn discretization_knobs_default_to_the_previous_hard_coded_values() {
        let text = parameters_text_without_discretization_knobs();
        let parameters: Parameters = toml::from_str(&text).unwrap();

        // `VmParameters::default()` is the single source these
        // serde defaults draw from; the literals pin it to exactly the
        // values that used to be hard-coded
        // (`GAUSS_LEGENDRE_QUADRATURE_DEGREE` etc.).
        assert_eq!(parameters.gauss_legendre_quadrature_degree, 30);
        assert_eq!(
            parameters.contact_handling_gauss_legendre_quadrature_degree,
            4
        );
        assert_eq!(parameters.contact_cell_size_factor, 0.5);
    }

    #[test]
    fn discretization_knobs_are_parsed_when_present() {
        let text = format!(
            "{}gauss_legendre_quadrature_degree = 42\n\
             contact_handling_gauss_legendre_quadrature_degree = 3\n\
             contact_cell_size_factor = 1.2\n",
            parameters_text_without_discretization_knobs()
        );
        let parameters: Parameters = toml::from_str(&text).unwrap();

        assert_eq!(parameters.gauss_legendre_quadrature_degree, 42);
        assert_eq!(
            parameters.contact_handling_gauss_legendre_quadrature_degree,
            3
        );
        assert_eq!(parameters.contact_cell_size_factor, 1.2);
    }

    #[test]
    fn discretization_knob_defaults_stay_in_sync_with_the_boundary_handling_defaults() {
        let defaults = VmParameters::default();
        assert_eq!(
            default_gauss_legendre_quadrature_degree(),
            defaults.volume_map_quadrature_degree
        );
        assert_eq!(
            default_contact_handling_gauss_legendre_quadrature_degree(),
            defaults.contact_quadrature_degree
        );
        assert_eq!(
            default_contact_cell_size_factor(),
            defaults.contact_cell_size_factor
        );
    }

    // ─── per-boundary cubic_serendipity_cell_size override ──────────────

    #[test]
    fn boundary_cell_size_override_is_absent_by_default() {
        let stat: StaticBoundaryDef = toml::from_str("mesh = \"cube\"\nboundary_id = 0").unwrap();
        assert_eq!(stat.cubic_serendipity_cell_size, None);

        let dyn_def: DynamicBoundaryDef =
            toml::from_str("mesh = \"cube\"\nboundary_id = 1\ndensity = 900.0").unwrap();
        assert_eq!(dyn_def.cubic_serendipity_cell_size, None);
    }

    #[test]
    fn boundary_cell_size_override_is_parsed_on_static_and_dynamic_entries() {
        let stat: StaticBoundaryDef =
            toml::from_str("mesh = \"cube\"\nboundary_id = 0\ncubic_serendipity_cell_size = 1.5")
                .unwrap();
        assert_eq!(stat.cubic_serendipity_cell_size, Some(1.5));

        let dyn_def: DynamicBoundaryDef = toml::from_str(
            "mesh = \"cube\"\nboundary_id = 1\ndensity = 900.0\ncubic_serendipity_cell_size = 2.5",
        )
        .unwrap();
        assert_eq!(dyn_def.cubic_serendipity_cell_size, Some(2.5));
    }
}
