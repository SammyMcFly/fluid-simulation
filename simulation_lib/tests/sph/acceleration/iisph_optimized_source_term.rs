//! Integration tests for `IISPHwOST`, exercising only its public API.
//! The single private field (`inner: IISPH`) and any deeper reproduction
//! of intermediate CG state are covered separately in this module's own
//! internal test block, since only `IISPH`'s already-public fields would
//! be observable externally through `measurement_info()` anyway.
//!
//! The three `solve_and_add_acceleration` end-to-end tests that used to
//! live here (isolated particle, reaction force once per stage on dynamic
//! boundaries, no reaction for static boundaries) now exist 1:1 — same
//! names, same contracts — in the internal test block of
//! `sequential_acceleration_scheme/fluid/iisph_optimized_source_term.rs`.

use simulation_lib::sph::acceleration::sequential_acceleration_scheme::fluid::{
    FluidSolver, IISPHwOST,
};
use simulation_lib::sph::setup::input::Parameters;

// ─── Fixtures / helpers (see internal test module for full derivation
// comments) ────────────────────────────────────────────────────────────

fn make_solver_params(
    target_density_error: f64,
    relaxation_factor: f64,
    min_diagonal_element: f64,
) -> Parameters {
    Parameters {
        buffer_length_limit: 100,
        #[cfg(not(feature = "cfl_time_step"))]
        time_increment: 0.001,
        #[cfg(feature = "cfl_time_step")]
        max_time_increment: 0.001,
        #[cfg(feature = "cfl_time_step")]
        cfl_number: 0.4,
        #[cfg(feature = "cfl_time_step")]
        cfl_number_rigid: 0.4,
        fluid: vec![],
        rest_density_grid_spacing: 0.3,
        kernel_support_radius: 1.0,
        disable_particles_below: -1e9,
        fluid_viscosity: 0.0,
        boundary_viscosity: 0.0,
        boundary_pressure_acceleration_weighting: 0.0,
        boundary_rest_volume_weighting: 0.0,
        stiffness: 0.0,
        target_fluid_volume_error: target_density_error,
        relaxation_factor,
        min_diagonal_element,

        // boundary discretization knobs (defaults = old hard-coded values)
        cubic_serendipity_cell_size: 4.0,
        boundary_friction_coefficient: 1.5,
        target_contact_volume_error: 1e-5,
        target_contact_friction_error: 1e-3,
        gauss_legendre_quadrature_degree: 30,
        contact_handling_gauss_legendre_quadrature_degree: 4,
        contact_cell_size_factor: 0.5,
        volume_map_cache: None,
    }
}

// ─── measurement_info ─────────────────────────────────────────────────

#[test]
fn measurement_info_surfaces_diagnostics_of_a_fresh_unsolved_solver() {
    let solver = IISPHwOST::new(&make_solver_params(0.02, 0.6, 1e-7));
    let info = solver.measurement_info();
    // Freshly constructed -> no solve yet -> all-zero diagnostics.
    // Configuration (target, relaxation factor) is not surfaced here; it
    // is echoed from the parameter file by `MeasurementParameters`.
    assert_eq!(info.total_solver_iterations, 0);
    assert_eq!(info.fluid_solver_iterations, 0);
    assert_eq!(info.rigid_body_contact_solver_iterations, 0);
    assert_eq!(info.fluid_predicted_volume_error, 0.0);
    assert_eq!(info.contact_volume_error, 0.0);
    assert_eq!(info.contact_friction_error, 0.0);
}

// ─── Trait bounds / basic usability ─────────────────────────────────

fn assert_implements_fluid_solver<T: FluidSolver>() {}

#[test]
fn iisph_wost_implements_fluid_solver_and_is_cloneable() {
    assert_implements_fluid_solver::<IISPHwOST>();
    let solver = IISPHwOST::new(&make_solver_params(0.02, 0.5, 1e-9));
    let cloned = solver.clone();
    assert_eq!(
        cloned.measurement_info().fluid_predicted_volume_error,
        solver.measurement_info().fluid_predicted_volume_error
    );
}
