//! # Physics based simulation backend
//!
//! Contains all necessary components to initialize a scene, simulate the trajectories
//! of its containing samples by propagating the system time and taking measurements
//! at the simulation.
pub mod collision_detection;
pub mod lcp_solver;
pub mod measurement;
pub mod neighbor_search;
pub mod render_info;
pub mod sph;
pub mod utilities;

mod iteration;
