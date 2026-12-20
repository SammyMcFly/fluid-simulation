# simulation_lib

Physics-based SPH (Smoothed Particle Hydrodynamics) fluid simulation backend. 
The crate provides components for configuring a scene, advancing a simulation, 
recording measurements, and producing renderable output for a UI or renderer.

## Overview

The simulation system is generic over its numerical components: kernel function,
integration scheme, acceleration scheme, neighbor search, and boundary handling.
A concrete system is assembled from TOML scene and parameter configurations and
exposed through the object-safe `SPHSystem` trait.

Acceleration schemes compute gravity, viscosity, pressure, and, where supported,
rigid-body contact forces. The LCP-based schemes include sequential and
monolithic approaches to fluid and rigid-contact solving.

## Module structure

| Module | Purpose |
|--------|---------|
| `sph` | Core simulation: `SPHSystem`, generic `System<K, I, A, N, B>`, system parameters, properties, and checkpoints |
| `sph::fluid` | Fluid sample data, scratch slots, fluid checkpoints, and surface reconstruction |
| `sph::kernel` | SPH kernel functions, including `KernelFn` and `CubicBSpline3D` |
| `sph::acceleration` | Acceleration schemes and helpers for gravity, viscosity, pressure, and rigid-body contact. The `SequentialAccelerationScheme` combines a fluid solver and a boundary-contact solver; `MonolithicLCPSPH` solves their constraints together. |
| `sph::boundary_handling` | Sampled and volume-map boundary representations, rigid-body motion, boundary checkpoints, and contact-LCP interfaces |
| `sph::integration_schemes` | Time integration schemes |
| `sph::quantities` | Volume estimation and interpolation of fluid quantities |
| `sph::setup` | TOML configuration loading and generic system construction |
| `neighbor_search` | `NeighborSearch`, `NeighborList`, and `SpatialHashing` |
| `collision_detection` | Bounding volumes and broad-phase collision detection |
| `lcp_solver` | Projected Jacobi and NNCG-related solver components |
| `render_info` | Visualization and render data exchanged with the frontend |
| `measurement` | Simulation measurements and recording |
| `utilities` | Discretization, quadrature, sampling, triangle-mesh utilities, and numerical helpers |
| `iteration` | Helpers and macros for sequential or feature-gated parallel iteration |

## Architecture

### Generic system composition

The core simulation type is generic over five numerical components:

```rust
System<K, I, A, N, B>
```

| Parameter | Trait | Description | Implementations or configured variants |
|-----------|-------|----|----------------------------------------|
| `K` | `KernelFn` | SPH kernel | `CubicBSpline3D` |
| `I` | `IntegrationScheme` | Time integration | `ExplicitEuler`, `EulerCromer`, `Verlet`, `TakePredicted` |
| `A` | `AccelerationScheme` | Acceleration computation scheme | `Sequential`, `MonolithicLCPSPH` |
| `N` | `NeighborSearch` | Neighbor search variant | `SpatialHashing` |
| `B` | `BoundaryHandling` | Boundary handling variant| `StaticSampleBoundary`, `VolumeMapBoundary` |

The acceleration scheme is selected using `AccelerationSchemeVariant`:

- `Sequential` combines a `FluidSolverVariant` with a
  `BoundaryContactSolverVariant` in `SequentialAccelerationScheme<F, C>`.
  Available fluid solver variants are `SESPH`, `SESPHwSplitting`, `IISPH`,
  `IISPHwOST`, and `LCPSPH`. The contact solver variant is
  `BoundaryContactLcpSolver`.
- `MonolithicLCPSPH` solves fluid pressure, rigid-contact pressure, and contact
  friction together in one iterative solve.

`System<K, I, A, N, B>` implements the object-safe, cloneable `SPHSystem`
trait. Consumers can hold a `Box<dyn SPHSystem>` without knowing its concrete
generic types.

Dynamic boundaries use `RigidBodyMotion` to store body state and accumulated
forces and torques. `VolumeMapBoundary` provides SDF-based rigid-rigid contact
handling. Its discretized fields (signed-distance field and volume map per
boundary) are content-addressed: identical objects in a scene share one field
set, and with the optional `volume_map_cache` parameter they are additionally
persisted on disk and reused by later simulations with unchanged geometry and
discretization parameters (see `volume_map_boundary::field_cache`).

### Generic system composition

The core simulation type is generic over five numerical components:

```rust
System<K, I, A, N, B>
```

| Parameter | Trait | Implementations or configured variants |
|-----------|-------|----------------------------------------|
| `K` | `KernelFn` | `CubicBSpline3D` |
| `I` | `IntegrationScheme` | `ExplicitEuler`, `EulerCromer`, `Verlet`, `TakePredicted` |
| `A` | `AccelerationScheme` | `SESPH`, `SESPHwSplitting`, `IISPH`, `IISPHwOST`, `SeqLCPSPH`, `MonolithicLCPSPH` |
| `N` | `NeighborSearch` | `SpatialHashing` |
| `B` | `BoundaryHandling` | `StaticSampleBoundary`, `VolumeMapBoundary` |

`System<K, I, A, N, B>` implements the object-safe, cloneable `SPHSystem` trait.
Consumers can hold a `Box<dyn SPHSystem>` without knowing its concrete generic
types.

Both boundary representations support dynamic rigid-body boundaries.
`RigidBodyMotion` stores body state and accumulated forces and torques. Its time
integration advances linear and angular motion and updates orientation using a
quaternion rotation.

`VolumeMapBoundary` also provides SDF-based rigid-rigid contact handling.
The sequential LCP scheme solves fluid pressure and rigid contact separately.
The monolithic LCP scheme combines fluid pressure, rigid-contact pressure, and
contact friction in one iterative solve.

Rigid-rigid contact support is a *scene-dependent* pairing requirement,
checked in `SystemConstructor::new`: a scene can produce contact pairs only
with at least two boundary bodies of which at least one is dynamic (the
broad phase never pairs two static bodies), and only then must *both*
halves exist — the scheme must declare
`AccelerationScheme::solves_rigid_contact` (`Sequential` variants with
`BoundaryContactLcpSolver`, and `MonolithicLCPSPH`) and the handling must
expose the `RigidBodyContactProtocol` capability (only `VolumeMapBoundary`
does). Scenes without pair potential pair with any handling: their contact
side degenerates to an empty one (an early-out in the sequential contact
stage, `EmptyRigidContact` in the monolithic solve).

### Fluid depth

A scene may declare how the rest depth of the fluid column follows from
the fluid's rest volume, on at most one `[[boundary.static]]` entry — in
practice the boundary enclosing the fluid:

```toml
[[boundary.static]]
mesh = "container"
fluid_depth = "fill_curve"                               # volume→depth from this boundary's own mesh
# alternatives:
# fluid_depth = { constant = { depth = 3.0 } }           # pinned nominal depth
# fluid_depth = { linear = { cross_section = 100.0 } }   # depth = V_total / A
```

Definitions on dynamic boundaries, definitions under non-uniform gravity,
and a second declaring boundary are rejected at construction. The resolved
depth is evaluated once per time step and exposed via
`Measurement::fluid_depth` (`0` = undefined).

### Assembly from configuration

`setup::new_boxed_system3d` selects concrete implementations from the
deserialized `Procedures` configuration and constructs a matching `System`,
returned as a `Box<dyn SPHSystem>`.

```text
Procedures (from TOML)
    |
    +-- kernel function
    +-- integration scheme
    +-- acceleration scheme
    +-- neighbor search
    +-- boundary handling
    |
    v
SystemConstructor<K, I, A, N, B>
    |
    v
System<K, I, A, N, B> -> Box<dyn SPHSystem>
```
For `AccelerationSchemeVariant::Sequential`, the selected fluid and
boundary-contact solvers determine the concrete
`SequentialAccelerationScheme<F, C>` type. For `MonolithicLCPSPH`, the
monolithic scheme is selected directly.

The configured `fluid_lcp_solver` is passed to the acceleration scheme.
The sequential scheme forwards it to both component solvers; solvers that do
not use an LCP solver ignore it.

`Parameters` and `Scene` provide numerical settings and the scene graph.
`SystemConstructor` uses them to sample fluid particles and construct boundary
representations. If a saved state is supplied, it restores fluid samples, dynamic
boundary state, and elapsed time and step count.

### Time step pipeline
Each call to `SPHSystem::step_forward_in_time` advances the fluid and boundary
state and then updates quantities for the next step:

```text

1. Integrate fluid positions and velocities using the current acceleration.
2. Integrate dynamic boundaries using their accumulated forces and torques.

3. Advance the time-step counter.
4. Update the system:

   a. Drop fluid samples below the configured threshold.
   b. Select the next CFL time step, if enabled.
   c. Rebuild fluid-fluid and fluid-boundary neighbor lists.
   d. Recompute fluid sample volumes.
   e. Run AccelerationScheme::set_acceleration:

      - reset fluid accelerations;
      - add gravity and viscosity;

      - solve for pressure and, depending on the scheme, rigid contact;
      - accumulate resulting forces and torques.

   f. Update system properties.
```

The exact solve in step 4e depends on the selected acceleration scheme. In the
monolithic LCP scheme, each iteration combines fluid-pressure and contact
contributions before evaluating fluid and contact residuals.

For LCP-based schemes, the reported `predicted_density_error` is based on a
Fischer-Burmeister convergence metric. It is not a direct measurement of the
physical density error.

### Data flow to the frontend

```text
SPHSystem::take_measurement()    -> Measurement
SPHSystem::get_fluid_surface()   -> Vec<(u32, RenderMesh)>
SPHSystem boundary visualization -> BoundaryVisualization
                |
                v
TimeStepInfo bundles measurement and visualization data
                |
                v
Sent to the frontend
```

### Checkpointing and state persistence

Two related mechanisms snapshot fluid and dynamic boundary state:

- **`SystemCheckpoint`** is an in-memory snapshot used to restore a system
  within the same process. It includes fluid data, dynamic boundary state, the
  step count, and elapsed simulation time.
- **`SerSystemCheckpoint`** is the serializable counterpart. It can be written
  to and read from a RON state file. Restoring boundary state assumes that the
  scene defines matching boundaries in the same order and with the same
  static/dynamic kinds.

Dynamic rigid-body state is represented by `RigidBodyMotionCheckpoint` and its
serializable counterpart, `SerRigidBodyMotionCheckpoint`.

## Features

| Feature | Default | Description |
|---------|---------|-------------|
| `logging` | Yes | Enables `tracing` log statements |
| `parallel` | Yes | Enables Rayon-based parallel iteration in the iteration helpers and simulation code |
| `cfl_time_step` | No | Uses an adaptive CFL-based time step instead of a fixed time increment |

## Dependencies

| Crate | Purpose |
|-------|---------|
| `nalgebra` | Linear algebra: points, vectors, matrices, quaternions, and transformations |
| `glam` | Interoperability with `parry3d-f64` point queries |
| `parry3d-f64` | Triangle meshes, bounding boxes, geometric queries, and mass properties |
| `splashsurf_lib` | Fluid surface reconstruction |
| `num-traits` | Generic numeric traits |
| `gauss-quad` | Gauss-Legendre quadrature |
| `rustc-hash` | Hash map used by spatial hashing |
| `crossbeam` | Workspace threading infrastructure |
| `serde` | Configuration and checkpoint serialization |
| `tobj` | OBJ/MTL triangle-mesh loading |
| `ron` | Serializable state files |
| `csv` | Measurement recording |
| `toml` | Scene and parameter configuration |
| `bincode` | Binary serialization |
| `bytemuck` | Casting render data into GPU buffer bytes |
| `thiserror` | Error type definitions |
| `dyn-clone` | Cloning `Box<dyn SPHSystem>` trait objects |
| `tracing` | Structured logging |
| `rayon` | Parallel iteration |

## Usage

```rust
use simulation_lib::sph::setup::input::{ParameterFile, Scene};
use simulation_lib::sph::setup::new_boxed_system3d;

fn main() -> Result<(), Box> {
    let config = ParameterFile::from_file("params.toml")?;
    let scene = Scene::from_file("scene.toml")?;

    // Optional arguments: saved-state path and progress callback.
    let mut system = new_boxed_system3d(
        &config.procedures,
        &config.parameters,
        &scene,
        None,
        None,
    )?;

    system.step_forward_in_time();

    let measurement = system.take_measurement();
    println!(
        "time: {}, density error: {}%",
        measurement.time, measurement.density_error
    );
    Ok(())
}
```

### Testing

Tests are split into two categories, matching the visibility of what they exercise:


- **Internal unit tests** (`#[cfg(test)] mod tests` inside the module itself) — used

  wherever a module has private fields, private helper functions, or invariants that
  can only be observed by reaching into its internals (e.g. `NeighborList`'s flattening
  logic, `MeshContainer`'s cache invalidation, `IISPH`'s diagonal-element computation,
  `RigidBodyMotion`'s cached derived-state consistency).

- **External integration tests** (`tests/*.rs`) — exercise only the public API, the way

  a downstream crate (e.g. `sci-phi-backend`) would use it. Used for modules whose
  entire surface is public (e.g. `boundary_handling`'s trait definitions,
  `integration_schemes`, `kernel`), and for end-to-end tests that assemble a full
  `System` via `setup::new_boxed_system3d`.

Run the full suite:

```bash
cargo test
```

Also test the adaptive time-step and non-default-feature configurations:

```bash
cargo test --features cfl_time_step
cargo test --no-default-features   # exercises the sequential (non-rayon) `for_each!` path
```

Run ignored tests explicitly (Gauss-Legendre volume-map quadrature in `VolumeMapBoundary`, `splashsurf_lib`
surface reconstruction):

```bash
cargo test -- --ignored
```

<!--#### Coverage overview

| Area | Status |
|------|--------|
| `sph::kernel` | ✅ Kernel contract (default methods) + `CubicBSpline3D` (normalization, monotonicity, compact support) |
| `sph::boundary_handling` | ✅ Module-level types (traits, checkpoints); `VolumeMapBoundary`, `StaticSampleBoundary` individually |
| `sph::boundary_handling::rigid_body_motion` | ✅ Cached derived-state consistency (`inertia_tensor_inv_world`, `angular_velocity`) across `new`, `update_derived`, `step_forward_in_time`, `restore_from_checkpoint` |
| `sph::acceleration` | ✅ Shared helpers (`add_pressure_acceleration`, `set_pred_vel_by_applying_acc`) + the concrete schemes and fluid solvers |
| `integration_schemes` | ✅ All schemes (`ExplicitEuler`, `EulerCromer`, `Verlet`, `TakePredicted`) |
| `neighbor_search` | ✅ `NeighborList`, `SpatialHashing` (hashing, cell lookup, collision-free range) |
| `sph::non_pressure_accelerations`, `sph::quantities` | ✅ Formula-level checks against independently derived expected values |
| `sph` (`System`, `SPHSystem`, checkpoints) | ✅ End-to-end via `setup::new_boxed_system3d`; `SystemParameters`/`CurrentSystemProperties` internals |
| `setup` / `setup::input` | ✅ TOML (de)serialization, cross-reference validation, full system construction (success + failure paths) |
| `utilities::triangle_mesh`, `utilities::sampling`, `utilities::discretization` | ✅ |
| `fluid` (surface reconstruction), `measurement` | ✅ core logic; surface reconstruction covered only by an `#[ignore]`d smoke test |
| `render_info` | ✅ `SimulationParameters`/bincode round trips, `RenderPose` conversion, visualization dispatch logic (`FluidVisualization`/`FluidSampleColoring`/`BoundaryVisualization`) |-->
