//! Integration tests for the acceleration-scheme public API: the
//! `AccelerationSchemeVariant` enum, the `AccelerationScheme` trait's
//! default `measurement_info` method, and `SolverMeasurementInfo`.
//!
//! The concrete solvers (`IISPH`, `IISPHwOST`, `SESPH`, `SESPHwSplitting`)
//! are only checked here for actually implementing the `PressureSolver`
//! trait (a compile-time smoke test) — their internal convergence
//! behavior is not covered, since their source wasn't available to derive
//! meaningful behavioral tests from.
mod iisph;
mod iisph_optimized_source_term;
mod sesph;
mod sesph_with_splitting;

use serde::de::value::{Error as ValueError, StrDeserializer};
use serde::de::{Deserialize, IntoDeserializer};
use simulation_lib::sph::acceleration::sequential_acceleration_scheme::boundary_contact::BoundaryContactLcpSolver;
use simulation_lib::sph::acceleration::sequential_acceleration_scheme::boundary_contact::BoundaryContactSolverVariant;
use simulation_lib::sph::acceleration::sequential_acceleration_scheme::fluid::{
    FluidSolver, FluidSolverVariant, IISPH, IISPHwOST, SESPH, SESPHwSplitting,
};
use simulation_lib::sph::acceleration::sequential_acceleration_scheme::SequentialAccelerationScheme;
use simulation_lib::sph::acceleration::{
    AccelerationScheme, AccelerationSchemeVariant, MonolithicLCPSPH, SolverMeasurementInfo,
};
use simulation_lib::sph::boundary_handling::BoundaryHandling;
use simulation_lib::sph::fluid::Fluid;
use simulation_lib::sph::kernel::KernelFn;
use simulation_lib::sph::setup::input::Parameters;
use simulation_lib::sph::CurrentSystemProperties;
use simulation_lib::sph::SystemParameters;

// ─── SolverMeasurementInfo ─────────────────────────────────────────────

#[test]
fn solver_measurement_info_default_is_all_zero() {
    let info = SolverMeasurementInfo::default();
    assert_eq!(info.stiffness, 0.0);
    assert_eq!(info.target_density_error, 0.0);
    assert_eq!(info.solver_iterations, 0);
    assert_eq!(info.relaxation_factor, 0.0);
    assert_eq!(info.predicted_density_error, 0.0);
}

// ─── PressureSolverVariant: Deserialize contract ───────────────────────

fn deserialize_variant(name: &str) -> Result<AccelerationSchemeVariant, ValueError> {
    let de: StrDeserializer<'_, ValueError> = name.into_deserializer();
    AccelerationSchemeVariant::deserialize(de)
}

#[test]
fn acceleration_scheme_variant_deserializes_the_documented_unit_variant_name() {
    assert!(matches!(
        deserialize_variant("MonolithicLCPSPH"),
        Ok(AccelerationSchemeVariant::MonolithicLCPSPH)
    ));
}

#[test]
fn acceleration_scheme_variant_deserializes_the_sequential_table_form() {
    // The `[procedures.acceleration_scheme.Sequential]` form accepted in
    // the parameter file (see params.toml) is the externally-tagged enum
    // table; parse exactly that fragment.
    let variant: AccelerationSchemeVariant = toml::from_str(
        r#"Sequential = { fluid_solver = "IISPH", boundary_contact_solver = "BoundaryContactLcpSolver" }"#,
    )
    .expect("expected the Sequential table form to deserialize");
    assert!(matches!(
        variant,
        AccelerationSchemeVariant::Sequential {
            fluid_solver: FluidSolverVariant::IISPH,
            boundary_contact_solver: BoundaryContactSolverVariant::BoundaryContactLcpSolver,
        }
    ));
}

#[test]
fn pressure_solver_variant_rejects_legacy_and_unknown_names() {
    // The pre-rename flat names are no longer variants of the scheme enum;
    // they must be rejected, exactly like any unknown name.
    assert!(deserialize_variant("SESPH").is_err());
    assert!(deserialize_variant("IISPHwOST").is_err());
    assert!(deserialize_variant("NotARealSolver").is_err());
}

// ─── PressureSolver trait: default `measurement_info` ──────────────────

/// Minimal trait implementer used purely to exercise `PressureSolver`'s
/// default `measurement_info` method in isolation, without depending on
/// any concrete solver's (unknown-to-this-test) internal logic.
#[derive(Clone)]
struct NoOpSolver;

impl AccelerationScheme for NoOpSolver {
    fn new(_params: &Parameters) -> Self {
        NoOpSolver
    }

    fn set_acceleration<K: KernelFn>(
        &mut self,
        _fluid: &mut Fluid,
        _boundary: &mut impl BoundaryHandling,
        _params: &SystemParameters,
        _properties: &mut CurrentSystemProperties,
    ) {
        // Intentionally does nothing: only `measurement_info`'s default
        // implementation is under test here.
    }
}

#[test]
fn pressure_solver_default_measurement_info_matches_solver_measurement_info_default() {
    let solver = NoOpSolver;
    let info = solver.measurement_info();
    let default_info = SolverMeasurementInfo::default();

    assert_eq!(info.stiffness, default_info.stiffness);
    assert_eq!(info.target_density_error, default_info.target_density_error);
    assert_eq!(info.solver_iterations, default_info.solver_iterations);
    assert_eq!(info.relaxation_factor, default_info.relaxation_factor);
    assert_eq!(
        info.predicted_density_error,
        default_info.predicted_density_error
    );
}

// ─── Concrete solvers actually implement the trait (compile-time smoke
// tests) ─────────────────────────────────────────────────────────────────

fn assert_implements_fluid_solver<T: FluidSolver>() {}
fn assert_implements_acceleration_scheme<T: AccelerationScheme>() {}

#[test]
fn concrete_solvers_and_composites_implement_their_traits() {
    // `FluidSolver: Send + Sync + Clone` for the four fluid solvers;
    // `AccelerationScheme: Send + Sync + Clone` for the sequential
    // composite and the monolithic scheme.
    assert_implements_fluid_solver::<IISPH>();
    assert_implements_fluid_solver::<IISPHwOST>();
    assert_implements_fluid_solver::<SESPH>();
    assert_implements_fluid_solver::<SESPHwSplitting>();
    assert_implements_acceleration_scheme::<
        SequentialAccelerationScheme<IISPH, BoundaryContactLcpSolver>,
    >();
    assert_implements_acceleration_scheme::<MonolithicLCPSPH>();
}
