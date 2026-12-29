//! P5.7.4 Stage B production delete-lifecycle validation runner.
//!
//! This is a deliberately separate, minimal validation counter for the
//! main-thread real-GPU CLI (`P574_BASELINE=delete-integration`). It is not
//! the `#[cfg(test)]` P5.7.3 `[gpu-check]` reporter and does not change it.

use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default)]
pub(crate) struct AdapterRecord {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor: u32,
    pub device: u32,
}

#[derive(Clone, Debug)]
struct CheckRecord {
    id: String,
    status: &'static str,
    reason: String,
}

pub(crate) struct ValidationReporter {
    output_dir: PathBuf,
    runner: &'static str,
    stage: &'static str,
    result_stem: &'static str,
    adapter: Option<AdapterRecord>,
    checks: Vec<CheckRecord>,
}

impl ValidationReporter {
    pub(crate) fn new(output_dir: PathBuf) -> Self {
        Self {
            output_dir,
            runner: "p574-stage-b-delete-integration",
            stage: "P5.7.4 Stage B",
            result_stem: "p574-stage-b-delete-integration",
            adapter: None,
            checks: Vec::new(),
        }
    }

    pub(crate) fn new_stage_c(output_dir: PathBuf) -> Self {
        Self {
            output_dir,
            runner: "p574-stage-c-draw-suppression",
            stage: "P5.7.4 Stage C",
            result_stem: "p574-stage-c-draw-suppression",
            adapter: None,
            checks: Vec::new(),
        }
    }

    pub(crate) fn set_adapter(&mut self, adapter: AdapterRecord) {
        self.adapter = Some(adapter);
    }

    pub(crate) fn run<F>(&mut self, id: &str, check: F)
    where
        F: FnOnce() -> Result<(), String>,
    {
        let outcome = catch_unwind(AssertUnwindSafe(check));
        let (status, reason) = match outcome {
            Ok(Ok(())) => ("pass", "completed".to_string()),
            Ok(Err(error)) => ("fail", error),
            Err(payload) => {
                let text = if let Some(text) = payload.downcast_ref::<&str>() {
                    (*text).to_string()
                } else if let Some(text) = payload.downcast_ref::<String>() {
                    text.clone()
                } else {
                    "non-string panic payload".to_string()
                };
                ("fail", format!("panic: {text}"))
            }
        };
        self.push(id, status, reason);
    }

    pub(crate) fn fail(&mut self, id: &str, reason: impl Into<String>) {
        self.push(id, "fail", reason.into());
    }

    #[allow(dead_code)]
    pub(crate) fn skip(&mut self, id: &str, reason: impl Into<String>) {
        self.push(id, "skip", reason.into());
    }

    fn push(&mut self, id: &str, status: &'static str, reason: String) {
        println!("[p574-check] status={status} id={id} reason=\"{reason}\"");
        self.checks.push(CheckRecord {
            id: id.to_string(),
            status,
            reason,
        });
    }

    pub(crate) fn finish(&self) -> i32 {
        let pass = self
            .checks
            .iter()
            .filter(|check| check.status == "pass")
            .count();
        let fail = self
            .checks
            .iter()
            .filter(|check| check.status == "fail")
            .count();
        let skip = self
            .checks
            .iter()
            .filter(|check| check.status == "skip")
            .count();
        let run = pass + fail;
        let total = run + skip;
        let adapter_json = match &self.adapter {
            Some(adapter) => serde_json::json!({
                "name": adapter.name,
                "backend": adapter.backend,
                "device_type": adapter.device_type,
                "vendor": format!("0x{:04x}", adapter.vendor),
                "device": format!("0x{:04x}", adapter.device),
                "vendor_id": adapter.vendor,
                "device_id": adapter.device,
            }),
            None => serde_json::Value::Null,
        };
        let checks_json: Vec<serde_json::Value> = self
            .checks
            .iter()
            .map(|check| {
                serde_json::json!({
                    "id": check.id,
                    "status": check.status,
                    "reason": check.reason,
                })
            })
            .collect();
        let document = serde_json::json!({
            "runner": self.runner,
            "stage": self.stage,
            "adapter": adapter_json,
            "counts": {
                "run": run,
                "pass": pass,
                "fail": fail,
                "skip": skip,
                "total": total,
            },
            "checks": checks_json,
        });
        let json_path = self.output_dir.join(format!("{}.json", self.result_stem));
        let log_path = self.output_dir.join(format!("{}.log", self.result_stem));
        let json = serde_json::to_string_pretty(&document)
            .unwrap_or_else(|error| format!("{{\"serialization_error\":\"{error}\"}}"));
        if let Err(error) = std::fs::write(&json_path, &json) {
            eprintln!(
                "[p574-check] failed to write {}: {error}",
                json_path.display()
            );
        }
        let mut log = String::new();
        for check in &self.checks {
            log.push_str(&format!(
                "[p574-check] status={} id={} reason=\"{}\"\n",
                check.status, check.id, check.reason
            ));
        }
        if let Some(adapter) = &self.adapter {
            log.push_str(&format!(
                "[p574-adapter] name=\"{}\" backend={} device_type={} vendor=0x{:04x} device=0x{:04x}\n",
                adapter.name,
                adapter.backend,
                adapter.device_type,
                adapter.vendor,
                adapter.device
            ));
        } else {
            log.push_str("[p574-adapter] none\n");
        }
        log.push_str(&format!(
            "[p574-summary] run={run} pass={pass} fail={fail} skip={skip} total={total}\n"
        ));
        if let Err(error) = std::fs::write(&log_path, &log) {
            eprintln!(
                "[p574-check] failed to write {}: {error}",
                log_path.display()
            );
        }
        println!(
            "[p574-summary] run={run} pass={pass} fail={fail} skip={skip} total={total} json=\"{}\"",
            json_path.display()
        );
        if run == 0 || fail > 0 || skip > 0 {
            1
        } else {
            0
        }
    }
}

fn write_png(path: &Path) -> Result<(), String> {
    let image: image::ImageBuffer<image::Rgba<u8>, Vec<u8>> =
        image::ImageBuffer::from_pixel(2, 2, image::Rgba([0, 255, 0, 255]));
    image
        .save(path)
        .map_err(|error| format!("failed to write fixture png {}: {error}", path.display()))
}

fn write_two_mesh_buffer(dir: &Path) -> Result<(), String> {
    let mut bin = Vec::new();
    for point in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for component in point {
            bin.extend_from_slice(&component.to_le_bytes());
        }
    }
    let path = dir.join("data.bin");
    std::fs::write(&path, bin)
        .map_err(|error| format!("failed to write fixture buffer {}: {error}", path.display()))
}

/// Write the expanded two-mesh glTF (`MeshB` + `MatB` present) into `dir`
/// and return the source path.
pub(crate) fn write_expanded_fixture(dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|error| error.to_string())?;
    write_two_mesh_buffer(dir)?;
    let tex_path = dir.join("tex.png");
    write_png(&tex_path)?;
    let document = serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 2]}],
        "nodes": [
            {"name": "NodeA", "mesh": 0, "children": [1]},
            {"name": "NodeB", "mesh": 1},
            {"name": "NodeC", "mesh": 1}
        ],
        "meshes": [
            {"name": "MeshA", "primitives": [
                {"attributes": {"POSITION": 0}, "material": 0},
                {"attributes": {"POSITION": 0}}
            ]},
            {"name": "MeshB", "primitives": [
                {"attributes": {"POSITION": 0}, "material": 1}
            ]}
        ],
        "materials": [
            {
                "name": "MatA",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1, 1, 1, 1],
                    "baseColorTexture": {"index": 0}
                }
            },
            {
                "name": "MatB",
                "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 1, 1]}
            }
        ],
        "textures": [{"source": 0}],
        "images": [{"uri": "tex.png"}],
        "buffers": [{"uri": "data.bin", "byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962}],
        "accessors": [{
            "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3,
            "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]
        }]
    });
    let source = dir.join("p574_two_mesh.gltf");
    std::fs::write(&source, document.to_string()).map_err(|error| {
        format!(
            "failed to write expanded fixture {}: {error}",
            source.display()
        )
    })?;
    Ok(source)
}

/// Replace the expanded source with a one-mesh document so `MeshB`/`MatB`
/// drop from the registry on reimport.
pub(crate) fn write_shrunk_fixture(dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|error| error.to_string())?;
    let document = serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "NodeA", "mesh": 0}],
        "meshes": [{"name": "MeshA", "primitives": [
            {"attributes": {"POSITION": 0}, "material": 0}
        ]}],
        "materials": [{
            "name": "MatA",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1, 1, 1, 1],
                "baseColorTexture": {"index": 0}
            }
        }],
        "textures": [{"source": 0}],
        "images": [{"uri": "tex.png"}],
        "buffers": [{"uri": "data.bin", "byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962}],
        "accessors": [{
            "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3,
            "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]
        }]
    });
    let source = dir.join("p574_two_mesh.gltf");
    std::fs::write(&source, document.to_string()).map_err(|error| {
        format!(
            "failed to write shrunk fixture {}: {error}",
            source.display()
        )
    })?;
    Ok(source)
}

/// Corrupt the source file so a reimport fails and the pipeline must roll back.
pub(crate) fn write_corrupt_fixture(source: &Path) -> Result<(), String> {
    std::fs::write(source, "{ this is not valid glTF json").map_err(|error| {
        format!(
            "failed to write corrupt fixture {}: {error}",
            source.display()
        )
    })
}

/// Create a disposable project root under the temp output directory.
pub(crate) fn create_temp_project(output_dir: &Path) -> Result<PathBuf, String> {
    let root = output_dir.join(format!("p574-fixture-{}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).map_err(|error| {
            format!(
                "failed to clear old fixture project {}: {error}",
                root.display()
            )
        })?;
    }
    std::fs::create_dir_all(root.join("assets").join("models"))
        .map_err(|error| format!("failed to create fixture project: {error}"))?;
    std::fs::create_dir_all(root.join("assets").join("scenes"))
        .map_err(|error| format!("failed to create fixture scenes: {error}"))?;
    Ok(root)
}

pub(crate) fn run_cli() -> i32 {
    let output_dir = std::env::temp_dir().join("p574-stage-b");
    if let Err(error) = std::fs::create_dir_all(&output_dir) {
        eprintln!(
            "[p574-check] failed to create output dir {}: {error}",
            output_dir.display()
        );
        return 1;
    }
    let mut reporter = ValidationReporter::new(output_dir.clone());
    let project_root = match create_temp_project(&output_dir) {
        Ok(root) => root,
        Err(error) => {
            reporter.fail("ENV-FIXTURE", error);
            return reporter.finish();
        }
    };
    let event_loop = match winit::event_loop::EventLoop::new() {
        Ok(event_loop) => event_loop,
        Err(error) => {
            reporter.fail(
                "ENV-EVENT-LOOP",
                format!("failed to create event loop: {error}"),
            );
            let _ = std::fs::remove_dir_all(&project_root);
            return reporter.finish();
        }
    };
    let window = match event_loop.create_window(
        winit::window::Window::default_attributes()
            .with_title("P5.7.4 Stage B validation")
            .with_visible(false)
            .with_inner_size(winit::dpi::LogicalSize::new(640.0, 480.0)),
    ) {
        Ok(window) => window,
        Err(error) => {
            reporter.fail(
                "ENV-WINDOW",
                format!("failed to create hidden window: {error}"),
            );
            let _ = std::fs::remove_dir_all(&project_root);
            return reporter.finish();
        }
    };
    let paths = match crate::project_paths::ProjectPaths::from_root(&project_root) {
        Ok(paths) => paths,
        Err(error) => {
            reporter.fail(
                "ENV-PROJECT-PATHS",
                format!("failed to resolve temp project: {error}"),
            );
            let _ = std::fs::remove_dir_all(&project_root);
            return reporter.finish();
        }
    };
    let mut app = crate::app::EngineApp::new_p574_validation(window, paths);
    crate::app::run_p574_delete_integration_checks(&mut app, &mut reporter, &project_root);
    drop(app);
    if let Err(error) = std::fs::remove_dir_all(&project_root) {
        eprintln!(
            "[p574-check] warning: failed to remove fixture project {}: {error}",
            project_root.display()
        );
    }
    let code = reporter.finish();
    let mut file =
        std::fs::File::create(output_dir.join("p574-stage-b-delete-integration.exit")).ok();
    if let Some(file) = file.as_mut() {
        let _ = writeln!(file, "{code}");
    }
    code
}

/// P5.7.4 Stage C main-thread real-GPU CLI
/// (`P574_BASELINE=draw-suppression`). Uses the same production `EngineApp`
/// initialization and hidden main-thread window as Stage B, but runs the
/// draw-level suppression/recovery suite and writes separate Stage C output.
pub(crate) fn run_draw_suppression_cli() -> i32 {
    let output_dir = std::env::temp_dir().join("p574-stage-c");
    if let Err(error) = std::fs::create_dir_all(&output_dir) {
        eprintln!(
            "[p574-check] failed to create output dir {}: {error}",
            output_dir.display()
        );
        return 1;
    }
    let mut reporter = ValidationReporter::new_stage_c(output_dir.clone());
    let project_root = match create_temp_project(&output_dir) {
        Ok(root) => root,
        Err(error) => {
            reporter.fail("ENV-FIXTURE", error);
            return reporter.finish();
        }
    };
    let event_loop = match winit::event_loop::EventLoop::new() {
        Ok(event_loop) => event_loop,
        Err(error) => {
            reporter.fail(
                "ENV-EVENT-LOOP",
                format!("failed to create event loop: {error}"),
            );
            let _ = std::fs::remove_dir_all(&project_root);
            return reporter.finish();
        }
    };
    let window = match event_loop.create_window(
        winit::window::Window::default_attributes()
            .with_title("P5.7.4 Stage C validation")
            .with_visible(false)
            .with_inner_size(winit::dpi::LogicalSize::new(640.0, 480.0)),
    ) {
        Ok(window) => window,
        Err(error) => {
            reporter.fail(
                "ENV-WINDOW",
                format!("failed to create hidden window: {error}"),
            );
            let _ = std::fs::remove_dir_all(&project_root);
            return reporter.finish();
        }
    };
    let paths = match crate::project_paths::ProjectPaths::from_root(&project_root) {
        Ok(paths) => paths,
        Err(error) => {
            reporter.fail(
                "ENV-PROJECT-PATHS",
                format!("failed to resolve temp project: {error}"),
            );
            let _ = std::fs::remove_dir_all(&project_root);
            return reporter.finish();
        }
    };
    let mut app = crate::app::EngineApp::new_p574_validation(window, paths);
    crate::app::run_p574_draw_suppression_checks(&mut app, &mut reporter);
    drop(app);
    if let Err(error) = std::fs::remove_dir_all(&project_root) {
        eprintln!(
            "[p574-check] warning: failed to remove fixture project {}: {error}",
            project_root.display()
        );
    }
    let code = reporter.finish();
    let mut file =
        std::fs::File::create(output_dir.join("p574-stage-c-draw-suppression.exit")).ok();
    if let Some(file) = file.as_mut() {
        let _ = writeln!(file, "{code}");
    }
    code
}
