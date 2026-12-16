//! Integration schemes
pub mod euler_cromer;
pub mod explicit_euler;
pub mod take_predicted;
pub mod verlet;

pub use euler_cromer::EulerCromer;
pub use explicit_euler::ExplicitEuler;
use serde::Deserialize;
pub use take_predicted::TakePredicted;
pub use verlet::Verlet;

use crate::sph::fluid::Fluid;

#[derive(Debug, Deserialize)]
pub enum IntegrationSchemeVariant {
    ExplicitEuler,
    EulerCromer,
    Verlet,
    TakePredicted,
}

impl std::fmt::Display for IntegrationSchemeVariant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Variant names match the `integration_scheme` TOML key verbatim.
        match self {
            Self::ExplicitEuler => write!(f, "ExplicitEuler"),
            Self::EulerCromer => write!(f, "EulerCromer"),
            Self::Verlet => write!(f, "Verlet"),
            Self::TakePredicted => write!(f, "TakePredicted"),
        }
    }
}

pub trait IntegrationScheme: Send + Sync + Default + Clone {
    /// Number of `Fluid::integrator_position_slots` this scheme requires.
    const POSITION_SLOTS: usize = 0;

    /// Number of `Fluid::integrator_velocity_slots` this scheme requires.
    const VELOCITY_SLOTS: usize = 0;

    /// Whether this scheme commits a `PressureSolver`'s staged prediction
    /// (in `Fluid::integrator_position_slots`/`integrator_velocity_slots`)
    /// as the new `position`/`velocity` — as opposed to computing the new
    /// state itself from `fluid.acceleration`. Set `true` only for schemes
    /// meant to pair with a `PressureSolver` that declares
    /// `MANAGES_OWN_INTEGRATION == true`. Checked in `SystemConstructor::new`.
    const COMMITS_SOLVER_PREDICTION: bool = false;

    /// Advance positions and velocities by one time step.
    ///
    /// Contract: acceleration has already been computed before this is called.
    fn integrate(&mut self, fluid: &mut Fluid, dt: f64);
}
