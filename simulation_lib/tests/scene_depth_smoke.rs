//! THROWAWAY-cum-opt-in smoke probe for the scene-level `fluid_depth`
//! feature.
//!
//! Loads the repo-root example scene (`../scene.toml`) through the real
//! `Scene::from_file` + `ParameterFile::from_file` path, constructs a full
//! system, steps once and checks that `Measurement::fluid_depth` left
//! zero. Ignored by default because it depends on the *current* geometry
//! of the example scene (asserts a window around the analytic cap depth
//! for a cube_7 fluid inside the sphere_20 container) and costs a full
//! VolumeMapBoundary construction; run it explicitly with
//!
//! ```text
//! cargo test -p simulation_lib --test scene_depth_smoke -- --ignored --nocapture
//! ```
//!
//! Analytic expectation: the fluid is a `cube_out` of half-extent 7
//! (volume 14³ = 2744) inside the `sphere_in` container of radius 20.
//! A spherical cap of volume 2744 in a radius-20 sphere reaches
//! `d² · (60 - d) · π/3 = 2744` ⇒ depth ≈ 7.03 above the cavity's lowest
//! point. With the fill-curve grid resolving z into ~37 layers (diagonal-
//! scaled), the table's depth error is a couple of layer heights
//! (~±1.1), so the assert window is generous around 7.

use simulation_lib::sph::setup::input::{ParameterFile, Scene};
use simulation_lib::sph::setup::new_boxed_system3d;

fn repo_root(rel: &str) -> String {
    format!("{}/../{rel}", env!("CARGO_MANIFEST_DIR"))
}

/// Path of a temp-file copy of `../scene.toml` with every
/// `fluid_depth` key stripped — the old-scenes compatibility shape.
fn stripped_scene_file() -> String {
    let text = std::fs::read_to_string(repo_root("scene.toml"))
        .expect("repo-root scene.toml must be readable");
    let mut document: toml::Table =
        toml::from_str(&text).expect("scene.toml must parse into a TOML document");
    let statics = document
        .get_mut("boundary")
        .and_then(|b| b.as_table_mut())
        .and_then(|b| b.get_mut("static"))
        .and_then(|s| s.as_array_mut())
        .expect("scene.toml must carry [[boundary.static]] entries");
    for static_boundary in statics.iter_mut() {
        static_boundary
            .as_table_mut()
            .expect("each [[boundary.static]] entry must be a table")
            .remove("fluid_depth");
    }
    let stripped = toml::to_string_pretty(&document).expect("stripped document must re-serialize");
    let path = std::env::temp_dir().join(format!("scene_depth_smoke_{}.toml", std::process::id()));
    std::fs::write(&path, stripped).expect("temp scene file must be writable");
    path.to_string_lossy().into_owned()
}

#[test]
#[ignore = "operational smoke probe: asserts a window around the analytic sphere-cap \
            depth of the *current* example scene geometry; run explicitly via \
            -- --ignored --nocapture"]
fn example_scene_fluid_depth_leaves_zero() {
    let parameter_file =
        ParameterFile::from_file(&repo_root("params.toml")).expect("params.toml must load");

    // ── with the definition: depth must be plausible for the geometry ──
    let scene = Scene::from_file(&repo_root("scene.toml"))
        .expect("example scene with fluid_depth = \"fill_curve\" must parse");
    let mut system = new_boxed_system3d(
        &parameter_file.procedures,
        &parameter_file.parameters,
        &scene,
        None,
        None,
    )
    .expect("example scene with fluid_depth = \"fill_curve\" must construct");
    system.step_forward_in_time();
    let depth_with = system.take_measurement().fluid_depth;
    eprintln!("fluid_depth (with fluid_depth = \"fill_curve\"): {depth_with}");
    assert!(
        (5.0..9.0).contains(&depth_with),
        "depth {depth_with} misses the analytic cap depth ≈ 7.03 by more than the \
         fill-curve resolution"
    );

    // ── without the definition: the unknown sentinel ──
    let scene = Scene::from_file(&stripped_scene_file())
        .expect("the stripped scene (old-scenes shape) must still parse");
    let mut system = new_boxed_system3d(
        &parameter_file.procedures,
        &parameter_file.parameters,
        &scene,
        None,
        None,
    )
    .expect("old-shape scene must still construct");
    system.step_forward_in_time();
    let depth_without = system.take_measurement().fluid_depth;
    eprintln!("fluid_depth (definition stripped): {depth_without}");
    assert_eq!(depth_without, 0.0);
}
