#![allow(dead_code)]
// P6.7 benchmark harness expands a 512-system ordered chain macro.
#![recursion_limit = "1024"]

mod app;
mod asset_database;
mod asset_importer;
mod asset_storage;
mod assets;
mod assets_ui;
mod atomic_file;
mod benchmark;
mod camera;
mod commands;
mod content_browser;
mod core;
mod dock;
mod ecs;
mod editor;
mod events;
mod feedback;
mod frustum;
mod gltf_importer;
mod icons;
mod input;
mod p574_validation;
mod p67_bench;
mod performance;
mod performance_graph;
mod project_paths;
mod quality;
mod renderer;
mod runtime;
mod scene;
#[cfg(test)]
pub(crate) mod test_support;
mod time;
mod transform;
mod ui;
mod ui_new;
mod viewport;

// Re-export AssetData from assets module for other modules
pub use crate::assets::AssetData;

fn main() -> Result<(), winit::error::EventLoopError> {
    // P6.7 Stage A: CPU-only runtime scheduler benchmark and audit CLI.
    if let Some(mode) = std::env::var_os("P67_BENCH") {
        let _ = mode;
        std::process::exit(p67_bench::run_cli());
    }
    // P5.7.4 Stage B: separate main-thread delete-lifecycle validation CLI.
    if std::env::var_os("P574_BASELINE").as_deref()
        == Some(std::ffi::OsStr::new("delete-integration"))
    {
        std::process::exit(p574_validation::run_cli());
    }
    // P5.7.4 Stage C: separate main-thread draw-suppression/recovery CLI.
    if std::env::var_os("P574_BASELINE").as_deref()
        == Some(std::ffi::OsStr::new("draw-suppression"))
    {
        std::process::exit(p574_validation::run_draw_suppression_cli());
    }
    // P5.5.0/P5.5.3: real-GPU benchmark/validation modes on the main thread
    // (winit requires it). P55_BASELINE=surface selects the production main
    // surface path; P55_BASELINE=fallback runs injected fallback checks;
    // any other value keeps the original offscreen viewport baseline.
    if let Some(mode) = std::env::var_os("P55_BASELINE") {
        let code = match mode.to_str() {
            Some("surface") => benchmark::run_p55_surface_validation_cli(),
            Some("fallback") => benchmark::run_p55_fallback_validation_cli(),
            Some("churn") => benchmark::run_p55_churn_cli(),
            Some("ramp-down") => benchmark::run_p55_ramp_down_cli(),
            _ => benchmark::run_p55_baseline_cli(),
        };
        std::process::exit(code);
    }
    app::run()
}
