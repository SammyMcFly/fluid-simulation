# Sci-PHi

A physics-based **Smoothed Particle Hydrodynamics (SPH)** fluid simulation framework written in Rust, featuring 3D visualization, recording, and playback.

## Overview

This workspace implements a 3D SPH fluid solver with an interactive wgpu-based renderer. The simulation runs on a dedicated worker thread while the frontend handles rendering and user input. Simulations can be recorded and replayed with the included player application.

The following image shows the user interface of `sci-phi` and a simulation of two fluids with different rest densities contained in a ball.

<div align="center">
  <img src="./sci-phi/img/ui.png" alt="ui" style="max-width: 100%; height: auto;" />
</div>

## Workspace Crates

| Crate | Type | Purpose | Docs |
|-------|------|---------|------|
| [`simulation_lib`](./simulation_lib) | lib | SPH physics core: kernels, integration and acceleration schemes, fluid and rigid-contact LCP solvers, neighbor search, boundary handling, measurements, surface reconstruction | [README](./simulation_lib/README.md) |
| [`rendering_lib`](./rendering_lib) | lib | wgpu/iced viewport: `SimulationViewport`, particle impostors, surface meshes, sensor planes, colormaps, screenshots | [README](./rendering_lib/README.md) |
| [`sci-phi-backend`](./sci-phi-backend) | lib | Worker loop for live simulation: simulation composition, checkpoints, recording, channel API | [README](./sci-phi-backend/README.md) |
| [`sci-phi`](./sci-phi) | bin | Main frontend (libcosmic): UI, camera & visualization controls, CLI | [README](./sci-phi/README.md) |
| [`sci-phi-player-backend`](./sci-phi-player-backend) | lib | Stateless worker loop for playback: recording parsing, screenshot export, channel API | [README](./sci-phi-player-backend/README.md) |
| [`sci-phi-player`](./sci-phi-player) | bin | Playback frontend for recorded simulations | [README](./sci-phi-player/README.md) |

### Dependency graph

```text
  sci-phi (bin)                        sci-phi-player (bin)
      │  │                                  │  │
      │  └──► sci-phi-backend               │  └──► sci-phi-player-backend
      │              │                      │                │
      └──► rendering_lib ◄──────────────────┘                │
                   │                                         │
                   └──────────► simulation_lib ◄─────────────┘
```

`rendering_lib` knows nothing about any frontend or backend crate: screenshot jobs are
delegated to the respective `WorkerCommand` enum through the generic
`ScreenshotCommand` trait.

## Related Tools

| Tool | Description |
|------|-------------|
| [`rusty_measurement_runner`](https://github.com/SammyMcFly/fluid-simulation-automation) | Automates parameter sweeps by executing `sci-phi` across predefined combinations of simulation parameters |
| [`rusty_plotter`](https://github.com/SammyMcFly/fluid-simulation-plotting) | Visualizes `.csv` measurement outputs as 2D/3D plots for analysis and comparison |

### Workflow

```
     sci-phi ──► .csv measurement files ──► rusty_plotter ──► plots (.png / .svg)
        ▲
        │
rusty_measurement_runner (automates parameter sweeps)
```

The `.csv` measurement files are produced by the `--measurement-file` flag.

## Architecture

The simulation core is generic over five traits:

```text
System<K: KernelFn, I: IntegrationScheme, A: AccelerationScheme, N: NeighborSearch, B: BoundaryHandling>
```

| Trait | Responsibility | Examples |
|-------|---------------|----------|
| `KernelFn` | SPH smoothing kernel (W, ∇W) | `CubicBSpline3D` |
| `IntegrationScheme` | Time integration of positions/velocities | `EulerCromer`, `Verlet`, `TakePredicted` |
| `AccelerationScheme` | Compute fluid accelerations and boundary forces, including pressure and, where supported, rigid contact | `SequentialAccelerationScheme<LCPSPH, BoundaryContactLcpSolver>`, `MonolithicLCPSPH` |
| `NeighborSearch` | Neighbor queries in O(n·k) | `SpatialHashing` |
| `BoundaryHandling` | Boundary geometry, fluid-boundary interaction, and rigid-body state | `StaticSampleBoundary`, `VolumeMapBoundary` |

The sequential acceleration scheme combines a fluid solver and a
boundary-contact solver. The monolithic scheme solves fluid pressure,
rigid-contact pressure, and contact friction together.

For details see [`simulation_lib/README.md`](./simulation_lib/README.md);
for the rendering side see [`rendering_lib/README.md`](./rendering_lib/README.md).

## Features

### Physics

- **SPH Fluid Simulation** with pluggable kernel functions (`KernelFn`)
  - Cubic B-spline kernel (`CubicBSpline3D`)
- **Acceleration Schemes** (`AccelerationScheme`)
  - Sequential scheme (`SequentialAccelerationScheme<F, C>`):
    - Fluid solvers: `SESPH`, `SESPHwSplitting`, `IISPH`, `IISPHwOST`,
      and `LCPSPH`
    - Boundary-contact solver: `BoundaryContactLcpSolver`
  - Monolithic fluid and rigid-contact LCP solver (`MonolithicLCPSPH`)
- **Rigid-Contact Handling**
  - SDF-based contact volumes and quadrature cells for volume-map boundaries
  - Pressure-based contact response and implicit friction
  - Projected Jacobi and NNCG-based iteration
- **Integration Schemes** (trait: `IntegrationScheme`)
  - Euler–Cromer (`EulerCromer`)
  - Explicit Euler (`ExplicitEuler`)
  - Verlet (`Verlet`)
  - Accept predicted state (`TakePredicted`) — used by `IISPHwOST`
- **Gravity** — uniform or radial acceleration
- **Viscosity** — artificial viscosity for fluid–fluid and fluid–boundary interactions
- **Boundary Handling** (`BoundaryHandling`)
  - Static or dynamic sampled boundaries (`StaticSampleBoundary`)
  - Static or dynamic implicit volume-map boundaries (`VolumeMapBoundary`)
  - Dynamic rigid-body motion with fluid-boundary force and torque coupling
- **Adaptive Time Stepping** via CFL condition (feature: `cfl_time_step`)

### Rendering

- 3D particle visualization via **wgpu** (see [`rendering_lib`](./rendering_lib/README.md))
- libcosmic UI
- Instanced billboard-sphere rendering with Phong lighting
- Interactive camera (orbit, pan, zoom) with smooth per-frame
  updates (~60 Hz `CameraTick`) and one-click camera reset
- Configurable fluid visualization options:
  - Samples with color mapping by scalar fields (e.g. velocity/pressure/density)
  - Reconstructed surface
  - Sensor plane for scalar field visualization
- Configurable boundary visualization options:
  - Triangle mesh (original, uniform, or colored by boundary ID)
  - Samples (uniform or colored by boundary ID), only available for the explicitly sampled `StaticSampleBoundary`
- Cross-section axis-aligned cut planes on all three axes for interior
  inspection
- Simulation info (time step, particle count, …)
  and playback controls (play/pause, step forward/back)
- Screenshots to `.png` at any time from the top bar
- Offline rendering mode: writes a `.png` per frame to a
  user-supplied `rendering_dir`, with optional
  `exit_when_finished` for batch/CI runs (assemble into
  video with e.g. `ffmpeg`)
<!--- Persistent view/visualization settings via the COSMIC
  config system (per `APP_ID`)-->
- Multi-threaded architecture: rendering on the UI thread,
  simulation on a worker thread communicating over
  `crossbeam` channels

### Performance

- **Neighbor Search** algorithms (trait: `NeighborSearch`) for O(n·k) neighbor search
  (k = average neighbors per particle; optimal when `cell_size ≈ search_range`)
  - Spatial Hashing with Uniform Grid with `rustc_hash::FxHashMap` for fast grid lookups
 <!--  - Octree -->
- **Broad-Phase Collision Detection** for rigid bodies using bounding volumes
  and a BVH-based or naive implementation
- **Parallelization** with Rayon (feature: `parallel`)
- **Structure-of-Arrays (SoA)** particle layout for cache-efficient iteration

- Dedicated worker thread keeps UI responsive

### Recording & Playback

- Full simulation state serialization via `serde` + `bincode`/`ron`, including dynamic boundary rigid-body state, for saving/resuming a simulation (`--state`)
- Record time step data to binary files

- Replay recordings with `sci-phi-player`: play forward/backward, make incremental time steps
- Measurement export to `.csv`

## Feature Flags

**Note:** The acceleration scheme and integration scheme are selected at run
time via the parameter file. LCP solver variants can also be selected where
supported by the chosen scheme.

| Feature | Description |
|---------|-------------|
| `parallel` | Parallelize particle loops with Rayon |
| `cfl_time_step` | Adaptive time stepping based on CFL condition |
| `logging` | Enable `tracing`-based structured logging |

**Note:** The acceleration scheme and integration scheme are selected at run
time via the parameter file. For the sequential scheme, the fluid solver and
boundary-contact solver are selected separately. The configured LCP solver
variant is passed to the selected acceleration scheme.

## Getting Started

### Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) (edition 2021+)
- A GPU with Vulkan, Metal, or DX12 support (for wgpu rendering)

### Build

```bash

### Build the entire workspace

cargo build --release

### Build with specific features

cargo build --release -p sci-phi --features "parallel,cfl_time_step"
```

### Run the Simulation

```bash
cargo run --release -p sci-phi -- params.toml --scene scene.toml
```

### Run the Player

```bash
cargo run --release -p sci-phi-player -- recording.bin
```

### Testing

```bash

### Run all tests

cargo test

### Run tests for a specific crate

cargo test -p simulation_lib

### Run tests with output visible

cargo test -- --nocapture

### Run tests matching a pattern

cargo test neighbor_search

```

<!--### sci-phi-player

```bash
cargo run --release -p sci-phi-player -- [OPTIONS] [RECORDING]
```

| Option | Short | Description |
|--------|-------|-------------|
| `recording` | | Path to a simulation recording binary file |
| `--resume` | `-r` | Start playback immediately |
| `--rendering-dir <DIR>` | | Export rendered frames as `.png` |
| `--start-time <T>` | `-s` | Begin playback at time T |
| `--finish-time <T>` | `-f` | Pause playback at time T |
| `--log <LEVEL>` | `-l` | Log level (default: `INFO`) |-->

## Dependencies

| Crate | Purpose |
|-------|---------|
| `nalgebra` | Linear algebra (Vector3, Matrix3) |
| `cgmath` / `glam` | Linear algebra for graphics |
| `libcosmic` | UI framework with wgpu reexport for rendering |
| `clap` | CLI argument parsing |
| `crossbeam` | Thread communication channels |
| `serde` / `bincode` / `toml` / `tobj` / `ron` / `csv` / `image` | Serialization and file I/O |
| `rayon` | Data parallelism |
| `rustc-hash` | Fast hashing for spatial grid |
| `parry3d-f64` | Triangle mesh handling |
| `splashsurf_lib` | Surface reconstruction |
| `gauss-quad` | Gaussian quadrature for numerical integration |
| `tracing` / `tracing-subscriber` | Structured logging |
| `rfd` | Native file dialogs |
| `i18n-embed` / `i18n-embed-fl` | Localization |
| `thiserror` | Error handling |
| `dyn-clone` | Dynamic cloning of trait objects |
| `bytemuck` | GPU buffer data casting |
| `num-traits` | Generic numeric handling |
| `pollster` | Blocking on async wgpu operations |
| `tokio` / `open` / `rust-embed` | libcosmic runtime dependencies |

<!-- ## License

*Add your license information here.* -->
