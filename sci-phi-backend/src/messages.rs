use simulation_lib::render_info::{BoundaryCapabilities, SimulationParameters, TimeStepInfo};

/// Messages sent from the worker thread to the UI
#[derive(Debug, Clone)]
pub enum WorkerMessage {
    TimeStepReady(Box<TimeStepInfo>),
    SimulationLoaded(SimulationParameters),
    FinishedReloading(SimulationParameters),
    /// Capability report of the boundary handling of the loaded simulation
    SystemCapabilities(BoundaryCapabilities),
    ContinuedFromCheckpoint,
    ReportProgress(usize, ProgressType, f32),
    ReachedStartTime,
    ReachedFinishTime,
    SavedState,
    SavedMeasurement,
    Error(String),
}

#[derive(Debug, Clone)]
pub enum ProgressType {
    VolumeMapInitialization,
    RestoreTimeStepFromCheckpoint,
}
