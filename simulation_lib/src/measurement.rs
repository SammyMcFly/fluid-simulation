//! Record states or measurements of the simulation system
//!
//!
use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use bincode::{Decode, Encode};
use serde::{Deserialize, Serialize};

use crate::sph::setup::input::{Parameters, Procedures};

/// Errors that can occur while creating or saving a [`MeasurementSeries`].
#[derive(Debug, thiserror::Error)]
pub enum MeasurementError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("CSV serialization error: {0}")]
    Csv(#[from] csv::Error),

    /// No unique file name could be found after exhausting the `_#N` suffix
    /// range (`N` up to `u16::MAX`).
    #[error("file '{0}' and all numbered variants already exist")]
    NoUniqueFileName(PathBuf),
}

#[derive(Debug, Clone, Copy, Default)]
pub enum RecordingStatus {
    #[default]
    None,
    NotStarted,
    InProgress,
    Finished,
}

impl RecordingStatus {
    pub fn advance_to_next_state(&mut self) {
        match self {
            Self::NotStarted => *self = Self::InProgress,
            Self::InProgress => *self = Self::Finished,
            Self::Finished => panic!("Called advance_to_next_state on RecordingStatus::Finished"),
            _ => panic!("Called advance_to_next_state on RecordingStatus::None"),
            // _ => panic!("Called advance_to_next_state on RecordingStatus::None or RecordingStatus::Finished"),
        }
    }
    pub fn is_active(&self) -> bool {
        matches!(self, RecordingStatus::InProgress)
    }
    pub fn is_finished(&self) -> bool {
        matches!(self, RecordingStatus::Finished)
    }
}

/// Static, run-level configuration echoed into every [`Measurement`] row.
///
/// Filled once at setup from the parameter file so that each measured row
/// carries its full provenance: measurement files of a parameter sweep can be
/// merged without external bookkeeping about which run used which
/// configuration. The values are the configured inputs verbatim — a value for
/// a solver that ignores it is still echoed (it documents what was configured,
/// not what was consumed).
///
/// Fields that are *not* echoed here either already live in
/// [`SystemParameters`](crate::sph::SystemParameters) (grid spacing, kernel
/// support radius, viscosities, time increment — see [`Measurement`]) or are
/// scene-dependent (geometry, fluid phases), and hence not part of the flat
/// parameter echo.
#[derive(Debug, Clone, Default)]
pub struct MeasurementParameters {
    // ── solver and contact numerics (`[parameters]` echo) ──
    /// Stiffness constant of the state equation (`stiffness`).
    pub stiffness: f64,
    /// Relaxation factor of the iterative pressure solver (`relaxation_factor`).
    pub relaxation_factor: f64,
    /// Coulomb friction coefficient between dynamic boundaries
    /// (`boundary_friction_coefficient`).
    pub boundary_friction_coefficient: f64,
    /// Convergence threshold of the fluid pressure solve
    /// (`target_fluid_volume_error`), in percent of a fluid sample's rest volume.
    pub target_fluid_volume_error: f64,
    /// Convergence threshold of the contact pressure solve
    /// (`target_contact_volume_error`), in percent of a fluid sample's rest volume.
    pub target_contact_volume_error: f64,
    /// Convergence threshold of the contact friction solve
    /// (`target_contact_friction_error`), in units of velocity.
    pub target_contact_friction_error: f64,
    /// Cell size of the volume map's cubic serendipity discretization
    /// (`cubic_serendipity_cell_size`), in units of the rest density grid spacing.
    pub cubic_serendipity_cell_size: f64,
    /// Gauss–Legendre quadrature degree for volume maps and signed-distance
    /// fields (`gauss_legendre_quadrature_degree`).
    pub gauss_legendre_quadrature_degree: usize,
    /// Gauss–Legendre quadrature degree for the rigid contact cells
    /// (`contact_handling_gauss_legendre_quadrature_degree`).
    pub contact_handling_gauss_legendre_quadrature_degree: usize,
    /// Edge length of the rigid contact cells
    /// (`contact_cell_size_factor`), in units of the kernel support radius.
    pub contact_cell_size_factor: f64,

    // ── procedure selections (`[procedures]` echo) ──
    /// Name of the acceleration scheme, including nested stage names for
    /// sequential schemes, e.g. `MonolithicLCPSPH` or
    /// `Sequential(LCPSPH, BoundaryContactLcpSolver)`.
    pub acceleration_scheme: String,
    /// Name of the LCP solver variant of the fluid pressure solve
    /// (`fluid_lcp_solver`).
    pub fluid_lcp_solver: String,
    /// Name of the LCP solver variant of the rigid contact solve
    /// (`contact_ncp_solver`).
    pub contact_ncp_solver: String,
    /// Name of the boundary handling strategy (`boundary_handling`).
    pub boundary_handling: String,
    /// Name of the smoothing kernel (`kernel_function`).
    pub kernel_function: String,
    /// Name of the time integration scheme (`integration_scheme`).
    pub integration_scheme: String,
}

impl MeasurementParameters {
    /// Echoes the parameter file's `[procedures]` and `[parameters]`
    /// sections into the static measurement provenance.
    pub fn new(procs: &Procedures, params: &Parameters) -> Self {
        Self {
            stiffness: params.stiffness,
            relaxation_factor: params.relaxation_factor,
            boundary_friction_coefficient: params.boundary_friction_coefficient,
            target_fluid_volume_error: params.target_fluid_volume_error,
            target_contact_volume_error: params.target_contact_volume_error,
            target_contact_friction_error: params.target_contact_friction_error,
            cubic_serendipity_cell_size: params.cubic_serendipity_cell_size,
            gauss_legendre_quadrature_degree: params.gauss_legendre_quadrature_degree,
            contact_handling_gauss_legendre_quadrature_degree: params
                .contact_handling_gauss_legendre_quadrature_degree,
            contact_cell_size_factor: params.contact_cell_size_factor,
            acceleration_scheme: procs.acceleration_scheme.to_string(),
            fluid_lcp_solver: procs.fluid_lcp_solver.to_string(),
            contact_ncp_solver: procs.contact_ncp_solver.to_string(),
            boundary_handling: procs.boundary_handling.to_string(),
            kernel_function: procs.kernel_function.to_string(),
            integration_scheme: procs.integration_scheme.to_string(),
        }
    }
}

/// One row of measured quantities, taken once per time step and serialized to
/// CSV (the field order is the CSV column order).
///
/// The row combines three kinds of data:
/// 1. **Physical quantities** of the fluid phase (per time step),
/// 2. **Solver diagnostics** of the pressure/contact solve of the last step,
/// 3. a **static configuration echo** — constant for a whole run, emitted via
///    [`MeasurementParameters`] — plus the per-step time increment, which
///    equals the configured value for fixed time stepping and the CFL-limited
///    step actually taken under the `cfl_time_step` feature.
#[derive(Debug, Clone, Default, Serialize, Deserialize, Encode, Decode)]
pub struct Measurement {
    // ── physical quantities of the fluid phase (per time step) ──
    /// Simulated (physical) time in seconds.
    pub time: f64,
    /// Number of active fluid samples.
    pub number_of_fluid_particles: u32,
    /// Average mass density of the fluid in kg/m³.
    pub fluid_density: f64,
    /// Average one-sided mass-density error over all fluid particles, in
    /// percent of the rest density: mean of `100 · (rest_volume/volume − 1)`
    /// over compressed samples; expanded samples contribute nothing (`0`
    /// means no compression on average).
    pub fluid_density_error: f64,
    /// Average one-sided volume compression error of the fluid in percent of a
    /// sample's rest volume: mean of `100 · (rest_volume − volume)/rest_volume`
    /// clamped at zero. Expanded samples do not contribute.
    pub fluid_volume_error: f64,
    /// Average kinetic energy of the fluid in J.
    pub fluid_kinetic_energy: f64,
    /// Average pressure of the fluid.
    pub fluid_pressure: f64,
    /// Rest depth of the fluid column, from the scene-level `fluid_depth`
    /// definition on the boundary enclosing the fluid; `0` = unknown
    /// (no definition). Measured in length units, **not** in particles.
    pub fluid_depth: f64,

    // ── solver diagnostics (per time step) ──
    /// Volume-error merit of the fluid pressure solve at termination, in
    /// percent of a sample's rest volume (IISPH family: density residual).
    pub fluid_predicted_volume_error: f64,
    /// Volume-error merit of the rigid-body contact solve at termination, in
    /// percent of a fluid sample's rest volume. Zero when the scene produces
    /// no contact pairs.
    pub contact_volume_error: f64,
    /// Friction merit of the rigid-body contact solve at termination, in
    /// units of velocity. Zero when the scene produces no contact pairs.
    pub contact_friction_error: f64,
    /// Total solver iterations of the last step (monolithic: shared coupled
    /// count; sequential: sum of both stages).
    pub total_solver_iterations: u32,
    /// Iterations spent on the fluid pressure solve of the last step.
    pub fluid_solver_iterations: u32,
    /// Iterations spent on the rigid-body contact solve of the last step.
    pub rigid_body_contact_solver_iterations: u32,
    /// Wall clock time of the last complete time step in seconds.
    pub time_step_wall_clock_time: f64,

    // ── static configuration echo (constant over a run) ──
    /// Stiffness constant of the state equation (`stiffness`).
    pub stiffness: f64,
    /// Relaxation factor of the iterative pressure solver (`relaxation_factor`).
    pub relaxation_factor: f64,
    /// Coulomb friction coefficient between dynamic boundaries
    /// (`boundary_friction_coefficient`).
    pub boundary_friction_coefficient: f64,
    /// Convergence threshold of the fluid pressure solve, in percent of a
    /// fluid sample's rest volume (`target_fluid_volume_error`).
    pub target_fluid_volume_error: f64,
    /// Convergence threshold of the contact pressure solve, in percent of a
    /// fluid sample's rest volume (`target_contact_volume_error`).
    pub target_contact_volume_error: f64,
    /// Convergence threshold of the contact friction solve, in units of
    /// velocity (`target_contact_friction_error`).
    pub target_contact_friction_error: f64,
    /// Artificial viscosity coefficient fluid–fluid (`fluid_viscosity`).
    pub fluid_viscosity: f64,
    /// Artificial viscosity coefficient fluid–boundary (`boundary_viscosity`).
    pub boundary_viscosity: f64,
    /// Grid spacing of the regular sampling grid (`rest_density_grid_spacing`).
    pub rest_density_grid_spacing: f64,
    /// Support radius of the smoothing kernel (`kernel_support_radius`).
    pub kernel_support_radius: f64,
    /// Cell size of the volume map's cubic serendipity discretization
    /// (`cubic_serendipity_cell_size`), in units of the grid spacing above.
    pub cubic_serendipity_cell_size: f64,
    /// Gauss–Legendre quadrature degree for volume maps and signed-distance
    /// fields (`gauss_legendre_quadrature_degree`).
    pub gauss_legendre_quadrature_degree: usize,
    /// Gauss–Legendre quadrature degree for the rigid contact cells
    /// (`contact_handling_gauss_legendre_quadrature_degree`).
    pub contact_handling_gauss_legendre_quadrature_degree: usize,
    /// Edge length of the rigid contact cells (`contact_cell_size_factor`), in
    /// units of the kernel support radius above.
    pub contact_cell_size_factor: f64,
    /// Time step size in seconds: the configured fixed step, or the
    /// CFL-limited step actually taken under the `cfl_time_step` feature.
    pub time_increment: f64,
    /// Name of the acceleration scheme, including nested stage names for
    /// sequential schemes (`acceleration_scheme`).
    pub acceleration_scheme: String,
    /// Name of the LCP solver variant of the fluid pressure solve
    /// (`fluid_lcp_solver`).
    pub fluid_lcp_solver: String,
    /// Name of the LCP solver variant of the rigid contact solve
    /// (`contact_ncp_solver`).
    pub contact_ncp_solver: String,
    /// Name of the boundary handling strategy (`boundary_handling`).
    pub boundary_handling: String,
    /// Name of the smoothing kernel (`kernel_function`).
    pub kernel_function: String,
    /// Name of the time integration scheme (`integration_scheme`).
    pub integration_scheme: String,
}

#[derive(Debug, Clone, Default)]
pub struct MeasurementSeries {
    /// Container for intermediate storage of measurements
    queue: VecDeque<Measurement>,
    /// File path to store measurement series to
    file_path: PathBuf,
}

impl MeasurementSeries {
    pub fn new(file_path: &str) -> Result<Self, MeasurementError> {
        let file_path = std::path::Path::new(&file_path);
        let parent = file_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));

        if !parent.exists() {
            std::fs::create_dir_all(parent)?;
            #[cfg(feature = "logging")]
            tracing::info!("Created directory: {}", parent.display());
        }

        let file_path_parent = std::fs::canonicalize(parent)?;
        let mut global_file_path =
            file_path_parent.join(file_path.file_name().expect("No final component found."));

        if global_file_path.exists() {
            let immutable_global_file_path = global_file_path.clone();
            let mut counter: u16 = 2;
            while global_file_path.exists() {
                // modify file name with added number to make it unique
                let path = Path::new(&immutable_global_file_path);
                let stem = path.file_stem().unwrap().to_string_lossy();
                let ext = path.extension().unwrap_or_default().to_string_lossy();
                if counter == u16::MAX {
                    #[cfg(feature = "logging")]
                    tracing::error!(
                        "File '{}' and all files with the following pattern already exists: {}",
                        format!("{}.{}", stem, ext),
                        format!("{}_#123.{}", stem, ext),
                    );
                    return Err(MeasurementError::NoUniqueFileName(
                        immutable_global_file_path,
                    ));
                }
                let new_filename = format!("{}_#{}.{}", stem, counter, ext);
                global_file_path = global_file_path.with_file_name(new_filename);
                counter += 1;
            }
        }

        Ok(Self {
            queue: VecDeque::default(),
            file_path: global_file_path,
        })
    }
    pub fn get_path(&self) -> PathBuf {
        self.file_path.clone()
    }
    pub fn push_back(&mut self, value: Measurement) {
        self.queue.push_back(value);
    }
    pub fn save(&self) -> Result<(), MeasurementError> {
        if self.queue.is_empty() {
            #[cfg(feature = "logging")]
            tracing::warn!("Saving empty measurement series!");
        }
        let file = std::fs::File::create(self.file_path.clone())?;
        let mut wtr = csv::Writer::from_writer(file);
        for measurement in &self.queue {
            wtr.serialize(measurement)?;
        }
        wtr.flush()?;
        Ok(())
    }
}
