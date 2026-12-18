//! Integration tests for the acceleration-scheme public API: the
//! `AccelerationSchemeVariant` enum, the `AccelerationScheme` trait's
//! default `measurement_info` method, and `SolverMeasurementInfo`.
//!
//! The concrete solvers (`IISPH`, `IISPHwOST`, `SESPH`, `SESPHwSplitting`)
//! are only checked here for actually implementing the `FluidSolver`
//! trait (a compile-time smoke test) — their internal convergence
//! behavior is not covered, since their source wasn't available to derive
//! meaningful behavioral tests from.
mod iisph;
mod iisph_optimized_source_term;
mod sesph;
mod sesph_with_splitting;

use serde::de::value::{Error as ValueError, StrDeserializer};
use serde::de::{Deserialize, IntoDeserializer};
use simulation_lib::sph::CurrentSystemProperties;
use simulation_lib::sph::SystemParameters;
use simulation_lib::sph::acceleration::sequential_acceleration_scheme::SequentialAccelerationScheme;
use simulation_lib::sph::acceleration::sequential_acceleration_scheme::boundary_contact::BoundaryContactLcpSolver;
use simulation_lib::sph::acceleration::sequential_acceleration_scheme::boundary_contact::BoundaryContactSolver;
use simulation_lib::sph::acceleration::sequential_acceleration_scheme::boundary_contact::BoundaryContactSolverVariant;
use simulation_lib::sph::acceleration::sequential_acceleration_scheme::fluid::{
    FluidSolver, FluidSolverVariant, IISPH, IISPHwOST, SESPH, SESPHwSplitting,
};
use simulation_lib::sph::acceleration::{
    AccelerationScheme, AccelerationSchemeVariant, MonolithicLCPSPH, SolverMeasurementInfo,
};
use simulation_lib::sph::boundary_handling::BoundaryHandling;
use simulation_lib::sph::fluid::Fluid;
use simulation_lib::sph::kernel::KernelFn;
use simulation_lib::sph::setup::input::Parameters;

// ─── SolverMeasurementInfo ─────────────────────────────────────────────

#[test]
fn solver_measurement_info_default_is_all_zero() {
    let info = SolverMeasurementInfo::default();
    assert_eq!(info.total_solver_iterations, 0);
    assert_eq!(info.fluid_solver_iterations, 0);
    assert_eq!(info.rigid_body_contact_solver_iterations, 0);
    assert_eq!(info.fluid_predicted_volume_error, 0.0);
    assert_eq!(info.contact_volume_error, 0.0);
    assert_eq!(info.contact_friction_error, 0.0);
}

// ─── AccelerationSchemeVariant: Deserialize contract ─────────────────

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
fn acceleration_scheme_variant_rejects_legacy_and_unknown_names() {
    // The pre-rename flat names are no longer variants of the scheme enum;
    // they must be rejected, exactly like any unknown name.
    assert!(deserialize_variant("SESPH").is_err());
    assert!(deserialize_variant("IISPHwOST").is_err());
    assert!(deserialize_variant("NotARealSolver").is_err());
}

// ─── AccelerationScheme trait: default `measurement_info` ─────────────

/// Minimal trait implementer used purely to exercise `AccelerationScheme`'s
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
fn acceleration_scheme_default_measurement_info_matches_solver_measurement_info_default() {
    let solver = NoOpSolver;
    let info = solver.measurement_info();
    let default_info = SolverMeasurementInfo::default();

    assert_eq!(
        info.total_solver_iterations,
        default_info.total_solver_iterations
    );
    assert_eq!(
        info.fluid_solver_iterations,
        default_info.fluid_solver_iterations
    );
    assert_eq!(
        info.rigid_body_contact_solver_iterations,
        default_info.rigid_body_contact_solver_iterations
    );
    assert_eq!(
        info.fluid_predicted_volume_error,
        default_info.fluid_predicted_volume_error
    );
    assert_eq!(info.contact_volume_error, default_info.contact_volume_error);
    assert_eq!(
        info.contact_friction_error,
        default_info.contact_friction_error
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

// ─── Sequential scheme: measurement_info merge ───────────────────────────

/// Minimal fluid stage with fixed diagnostics, used to pin how the
/// sequential scheme merges the two stages' `measurement_info`s.
#[derive(Clone, Default)]
struct FixedFluidStage;

impl FluidSolver for FixedFluidStage {
    fn new(_params: &Parameters) -> Self {
        FixedFluidStage
    }

    fn set_acceleration<K: KernelFn>(
        &mut self,
        _fluid: &mut Fluid,
        _boundary: &mut impl BoundaryHandling,
        _params: &SystemParameters,
        _properties: &mut CurrentSystemProperties,
    ) {
    }

    fn measurement_info(&self) -> SolverMeasurementInfo {
        SolverMeasurementInfo {
            fluid_solver_iterations: 3,
            fluid_predicted_volume_error: 2.5,
            ..Default::default()
        }
    }
}

/// Minimal contact stage with fixed diagnostics, see
/// [`FixedFluidStage`].
#[derive(Clone, Default)]
struct FixedContactStage;

impl BoundaryContactSolver for FixedContactStage {
    fn new(_params: &Parameters) -> Self {
        FixedContactStage
    }

    fn set_acceleration<K: KernelFn>(
        &mut self,
        _boundary: &mut impl BoundaryHandling,
        _params: &SystemParameters,
        _properties: &mut CurrentSystemProperties,
    ) {
    }

    fn measurement_info(&self) -> SolverMeasurementInfo {
        SolverMeasurementInfo {
            rigid_body_contact_solver_iterations: 4,
            contact_volume_error: 1.25,
            contact_friction_error: 0.5,
            ..Default::default()
        }
    }
}

#[test]
fn sequential_scheme_measurement_info_merges_both_stages() {
    let scheme = SequentialAccelerationScheme::<FixedFluidStage, FixedContactStage>::default();
    let info = scheme.measurement_info();

    // Each diagnostic comes from its own stage ...
    assert_eq!(info.fluid_solver_iterations, 3);
    assert_eq!(info.rigid_body_contact_solver_iterations, 4);
    assert_eq!(info.fluid_predicted_volume_error, 2.5);
    assert_eq!(info.contact_volume_error, 1.25);
    assert_eq!(info.contact_friction_error, 0.5);
    // ... and the total is the *sum* of both stages — unlike the
    // monolithic scheme, which reports its shared coupled-loop count.
    assert_eq!(info.total_solver_iterations, 7);
}
