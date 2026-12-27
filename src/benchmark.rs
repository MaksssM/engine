//! Repeatable benchmark scenarios and result export.
//!
//! Scenarios describe scene complexity, not renderer rewrites. A run records
//! frames from the existing [`crate::performance::PerformanceMonitor`] and
//! summarizes measured wall-clock and GPU timestamp data.

use serde::Serialize;
use std::collections::HashMap;
use std::time::Instant;

use bevy_ecs::world::World;
use glam::{Mat4, Vec3};

use crate::assets::Handle;
use crate::performance::{FrameSnapshot, GpuPassTimings, PerformanceMonitor};
use crate::renderer::{MaterialAsset, MeshAsset, RenderSnapshot, Renderable, Renderer};
use crate::transform::{GlobalTransform, Transform};
use crate::viewport::ViewportCamera;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum BenchmarkScenario {
    Empty,
    Small,
    Medium,
    Large,
    MeshHeavy,
    DrawCallHeavy,
    Pbr,
}

impl BenchmarkScenario {
    pub const ALL: [Self; 7] = [
        Self::Empty,
        Self::Small,
        Self::Medium,
        Self::Large,
        Self::MeshHeavy,
        Self::DrawCallHeavy,
        Self::Pbr,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
            Self::MeshHeavy => "mesh_heavy",
            Self::DrawCallHeavy => "draw_call_heavy",
            Self::Pbr => "pbr",
        }
    }

    /// Target entity count. The caller constructs the scene; this is the
    /// deterministic size the benchmark expects.
    pub fn target_entities(self) -> u32 {
        match self {
            Self::Empty => 0,
            Self::Small => 32,
            Self::Medium => 256,
            Self::Large => 2048,
            Self::MeshHeavy => 512,
            Self::DrawCallHeavy => 4096,
            Self::Pbr => 64,
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Empty => "No renderables. Baseline frame and present cost.",
            Self::Small => "Sparse scene for per-frame overhead.",
            Self::Medium => "Typical editor scene.",
            Self::Large => "Many entities, shared meshes.",
            Self::MeshHeavy => "High triangle count, fewer objects.",
            Self::DrawCallHeavy => "Many unique mesh/material pairs.",
            Self::Pbr => "Representative PBR material mix.",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct BenchmarkResult {
    pub scenario: BenchmarkScenario,
    pub frames: usize,
    pub warmup_frames: usize,
    pub average_fps: f64,
    pub p50_frame_ms: f64,
    pub p95_frame_ms: f64,
    pub p99_frame_ms: f64,
    pub average_cpu_ms: f64,
    pub average_gpu_ms: Option<f64>,
    pub average_draw_calls: f64,
    pub average_triangles: f64,
}

impl BenchmarkResult {
    pub fn from_snapshots(
        scenario: BenchmarkScenario,
        warmup_frames: usize,
        samples: &[FrameSnapshot],
    ) -> Self {
        let frames = samples.len();
        if frames == 0 {
            return Self {
                scenario,
                frames: 0,
                warmup_frames,
                average_fps: 0.0,
                p50_frame_ms: 0.0,
                p95_frame_ms: 0.0,
                p99_frame_ms: 0.0,
                average_cpu_ms: 0.0,
                average_gpu_ms: None,
                average_draw_calls: 0.0,
                average_triangles: 0.0,
            };
        }
        let mean = |values: &[f64]| values.iter().sum::<f64>() / frames as f64;
        let mut frame_times: Vec<f64> = samples.iter().map(|s| s.frame_time_ms).collect();
        // Samples arrive in measurement order. calculate_percentile requires
        // ascending input; sorting the local copy does not mutate snapshots.
        frame_times.sort_by(f64::total_cmp);
        let cpu: Vec<f64> = samples.iter().map(|s| s.cpu_frame_time_ms).collect();
        // No GPU total metric exists (per-pass GPU timings live in
        // each snapshot's `gpu_passes`); never fabricate one here.
        let average_gpu_ms: Option<f64> = None;
        let average_fps = if frame_times.iter().sum::<f64>() > 0.0 {
            frames as f64 * 1000.0 / frame_times.iter().sum::<f64>()
        } else {
            0.0
        };
        Self {
            scenario,
            frames,
            warmup_frames,
            average_fps,
            p50_frame_ms: crate::performance::calculate_percentile(&frame_times, 0.50),
            p95_frame_ms: crate::performance::calculate_percentile(&frame_times, 0.95),
            p99_frame_ms: crate::performance::calculate_percentile(&frame_times, 0.99),
            average_cpu_ms: mean(&cpu),
            average_gpu_ms,
            average_draw_calls: samples.iter().map(|s| s.draw_calls as f64).sum::<f64>()
                / frames as f64,
            average_triangles: samples.iter().map(|s| s.triangles as f64).sum::<f64>()
                / frames as f64,
        }
    }
}

/// Collect measured frames after `warmup_frames`. Returns the samples and the
/// summary. Does not fabricate timings when the monitor is disabled.
pub fn run_scenario(
    scenario: BenchmarkScenario,
    monitor: &mut PerformanceMonitor,
    warmup_frames: usize,
    measure_frames: usize,
    mut step: impl FnMut(),
) -> BenchmarkResult {
    monitor.set_execution_mode(crate::performance::ExecutionMode::Benchmark);
    for _ in 0..warmup_frames {
        step();
    }
    monitor.clear_graph_samples();
    for _ in 0..measure_frames {
        step();
    }
    let samples: Vec<FrameSnapshot> = monitor.snapshots().iter().cloned().collect();
    BenchmarkResult::from_snapshots(scenario, warmup_frames, &samples)
}

pub fn results_to_json(results: &[BenchmarkResult]) -> String {
    let mut out = String::from("[\n");
    for (i, r) in results.iter().enumerate() {
        out.push_str(&format!(
            "  {{\"scenario\":\"{}\",\"frames\":{},\"warmup_frames\":{},\"average_fps\":{:.3},\"p50_ms\":{:.3},\"p95_ms\":{:.3},\"p99_ms\":{:.3},\"average_cpu_ms\":{:.3},\"average_gpu_ms\":{},\"average_draw_calls\":{:.2},\"average_triangles\":{:.2}}}{}",
            r.scenario.name(),
            r.frames,
            r.warmup_frames,
            r.average_fps,
            r.p50_frame_ms,
            r.p95_frame_ms,
            r.p99_frame_ms,
            r.average_cpu_ms,
            r.average_gpu_ms.map_or("null".into(), |v| format!("{v:.3}")),
            r.average_draw_calls,
            r.average_triangles,
            if i + 1 == results.len() { "\n" } else { ",\n" },
        ));
    }
    out.push(']');
    out
}

pub fn results_to_csv(results: &[BenchmarkResult]) -> String {
    let mut out = String::from(
        "scenario,frames,warmup_frames,average_fps,p50_ms,p95_ms,p99_ms,average_cpu_ms,average_gpu_ms,average_draw_calls,average_triangles\n",
    );
    for r in results {
        out.push_str(&format!(
            "{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{},{:.2},{:.2}\n",
            r.scenario.name(),
            r.frames,
            r.warmup_frames,
            r.average_fps,
            r.p50_frame_ms,
            r.p95_frame_ms,
            r.p99_frame_ms,
            r.average_cpu_ms,
            r.average_gpu_ms.map_or("".into(), |v| format!("{v:.3}")),
            r.average_draw_calls,
            r.average_triangles,
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// P5.5.0 GPU benchmark scene builder, baseline runner and frozen instancing
// contract types. See docs/performance/P55_INSTANCING_CONTRACT.md. This code
// measures the existing non-instanced submission path; it does not draw
// instanced geometry in production.
// ---------------------------------------------------------------------------

/// GPU baseline scenarios. All entities are real `Renderable` components that
/// reach the production viewport submission path (`render_scene_to_viewport`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuBenchScenario {
    Shared100,
    Shared1000,
    Shared10000,
    Diversity1000,
    Culled1000,
    /// Stress scenarios added in P5.5.5.
    MultiMesh1000,
    ManyMaterials1000,
    MixedCast1000,
    MixedReceive1000,
    ChunkBoundary,
    Culled10000,
    /// P5.6.2 transparent-path scenarios (real Blend materials).
    Blend100,
    Blend1000,
    /// Stress scenario; bounded benchmark override applies by default.
    Blend10000,
    OpaqueBlend1000,
}

impl GpuBenchScenario {
    pub const ALL: [Self; 15] = [
        Self::Shared100,
        Self::Shared1000,
        Self::Shared10000,
        Self::Diversity1000,
        Self::Culled1000,
        Self::MultiMesh1000,
        Self::ManyMaterials1000,
        Self::MixedCast1000,
        Self::MixedReceive1000,
        Self::ChunkBoundary,
        Self::Culled10000,
        Self::Blend100,
        Self::Blend1000,
        Self::Blend10000,
        Self::OpaqueBlend1000,
    ];

    /// The five historical P5.5.0-P5.5.4 scenarios (surface validation run).
    pub const CORE: [Self; 5] = [
        Self::Shared100,
        Self::Shared1000,
        Self::Shared10000,
        Self::Diversity1000,
        Self::Culled1000,
    ];

    /// P5.6.2 transparent benchmark scenarios.
    pub const P56_BLEND: [Self; 4] = [
        Self::Blend100,
        Self::Blend1000,
        Self::Blend10000,
        Self::OpaqueBlend1000,
    ];

    pub fn is_blend_scenario(self) -> bool {
        matches!(
            self,
            Self::Blend100 | Self::Blend1000 | Self::Blend10000 | Self::OpaqueBlend1000
        )
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Shared100 => "100.shared",
            Self::Shared1000 => "1000.shared",
            Self::Shared10000 => "10000.shared",
            Self::Diversity1000 => "diversity1000",
            Self::Culled1000 => "culled1000",
            Self::MultiMesh1000 => "multimesh1000",
            Self::ManyMaterials1000 => "many_materials1000",
            Self::MixedCast1000 => "mixed_cast1000",
            Self::MixedReceive1000 => "mixed_receive1000",
            Self::ChunkBoundary => "chunk_boundary",
            Self::Culled10000 => "culled10000",
            Self::Blend100 => "blend100",
            Self::Blend1000 => "blend1000",
            Self::Blend10000 => "blend10000",
            Self::OpaqueBlend1000 => "opaque_blend1000",
        }
    }

    pub fn entity_count(self) -> usize {
        match self {
            Self::Shared100 => 100,
            Self::Shared1000
            | Self::Diversity1000
            | Self::Culled1000
            | Self::MultiMesh1000
            | Self::ManyMaterials1000
            | Self::MixedCast1000
            | Self::MixedReceive1000 => 1000,
            Self::Shared10000 | Self::Culled10000 | Self::Blend10000 => 10000,
            // INSTANCE_BATCH_CHUNK + 1 forces a two-chunk batch.
            Self::ChunkBoundary => crate::renderer::INSTANCE_BATCH_CHUNK + 1,
            Self::Blend100 => 100,
            Self::Blend1000 | Self::OpaqueBlend1000 => 1000,
        }
    }

    pub fn is_culled(self) -> bool {
        matches!(self, Self::Culled1000 | Self::Culled10000)
    }

    /// Deterministic camera framing the generated grid (except culled
    /// scenarios, whose entities sit behind this camera by construction).
    pub fn camera(self) -> ViewportCamera {
        let distance = match self {
            Self::Shared100 => 40.0,
            Self::Shared1000
            | Self::Diversity1000
            | Self::MultiMesh1000
            | Self::ManyMaterials1000
            | Self::MixedCast1000
            | Self::MixedReceive1000 => 90.0,
            Self::Shared10000 => 280.0,
            Self::Culled1000 => 80.0,
            Self::ChunkBoundary => 760.0,
            Self::Culled10000 => 280.0,
            Self::Blend100 => 40.0,
            Self::Blend1000 | Self::OpaqueBlend1000 => 90.0,
            Self::Blend10000 => 280.0,
        };
        ViewportCamera {
            position: Vec3::new(0.0, 0.0, distance),
            target: Vec3::ZERO,
            fov_y: 1.0,
            near: 0.1,
            far: 2000.0,
            orthographic: false,
            ortho_scale: 10.0,
        }
    }
}

/// Deterministic centered XY grid position (spacing 3.0 world units, z = 0).
pub fn bench_grid_position(index: usize, count: usize) -> Vec3 {
    let cols = ((count as f64).sqrt().ceil() as usize).max(1);
    let rows = count.div_ceil(cols).max(1);
    let col = (index % cols) as f32;
    let row = (index / cols) as f32;
    Vec3::new(
        (col - (cols as f32 - 1.0) * 0.5) * 3.0,
        (row - (rows as f32 - 1.0) * 0.5) * 3.0,
        0.0,
    )
}

/// Build a world of real renderable entities for a GPU baseline scenario.
/// Materials are assigned round-robin (`i % materials.len()`), so shared
/// scenarios pass a single-element slice and `Diversity1000` passes four.
pub fn build_benchmark_world(
    mesh: Handle<MeshAsset>,
    materials: &[Handle<MaterialAsset>],
    scenario: GpuBenchScenario,
) -> (World, Vec<Vec3>) {
    build_benchmark_world_with_meshes(mesh, None, materials, scenario)
}

/// P5.5.5 world builder extension: `alt_mesh` supplies the second mesh for
/// `multimesh1000`; mixed cast/receive scenarios attach a `MeshRenderer`
/// component so the production snapshot path sees the per-entity flags.
pub fn build_benchmark_world_with_meshes(
    mesh: Handle<MeshAsset>,
    alt_mesh: Option<Handle<MeshAsset>>,
    materials: &[Handle<MaterialAsset>],
    scenario: GpuBenchScenario,
) -> (World, Vec<Vec3>) {
    assert!(
        !materials.is_empty(),
        "benchmark needs at least one material"
    );
    let count = scenario.entity_count();
    let camera_z = scenario.camera().position.z;
    let mut world = World::new();
    let mut positions = Vec::with_capacity(count);
    for index in 0..count {
        let mut position = bench_grid_position(index, count);
        if scenario.is_culled() {
            // Behind the scenario camera (looking at the origin from +Z).
            position.z = camera_z + 120.0;
        }
        let material = materials[index % materials.len()];
        let mesh_handle = if scenario == GpuBenchScenario::MultiMesh1000
            && index % 2 == 1
            && alt_mesh.is_some()
        {
            alt_mesh.unwrap()
        } else {
            mesh
        };
        let mesh_renderer = match scenario {
            GpuBenchScenario::MixedCast1000 => Some(crate::core::components::MeshRenderer {
                material_path: String::new(),
                cast_shadows: index % 2 == 0,
                receive_shadows: true,
            }),
            GpuBenchScenario::MixedReceive1000 => Some(crate::core::components::MeshRenderer {
                material_path: String::new(),
                cast_shadows: true,
                receive_shadows: index % 2 == 0,
            }),
            _ => None,
        };
        let mut entity = world.spawn((
            Transform::from_translation(position),
            GlobalTransform(Mat4::from_translation(position)),
            Renderable {
                mesh: mesh_handle,
                material,
            },
        ));
        if let Some(mesh_renderer) = mesh_renderer {
            entity.insert(mesh_renderer);
        }
        positions.push(position);
    }
    (world, positions)
}

/// Canonical production instance ABI lives in `renderer.rs` since P5.5.1;
/// this alias keeps benchmark call sites/tests source-compatible.
#[allow(unused_imports)]
pub use crate::renderer::InstanceRaw as P55InstanceRaw;

/// Frozen vertex attributes for [`P55InstanceRaw`], delegated to the
/// canonical renderer definition.
pub fn p55_instance_vertex_attributes() -> [wgpu::VertexAttribute; 9] {
    crate::renderer::instance_vertex_attributes()
}

/// One measured GPU benchmark frame (counters read from the renderer after
/// submission; GPU timings joined asynchronously by frame id).
#[derive(Clone, Copy, Debug)]
pub struct GpuBenchFrameSample {
    pub cpu_submit_ms: f64,
    pub draw_calls: u32,
    pub triangles: u64,
    pub candidates: u32,
    pub culled: u32,
    pub visible: u32,
    pub shadow_draw_calls: u32,
    pub shadow_instanced_batches: u32,
    pub shadow_instanced_draw_calls: u32,
    pub shadow_instanced_instances: u64,
    pub shadow_fallback_batches: u32,
    pub shadow_fallback_casters: u64,
    pub shadow_individual_draws: u32,
    pub instanced_batches: u32,
    pub instanced_objects: u64,
    pub instanced_draw_calls: u32,
    pub instanced_chunks: u32,
    pub instanced_fallback_batches: u32,
    pub instanced_fallback_objects: u64,
    pub gpu_viewport_main_ms: Option<f64>,
    pub gpu_surface_main_ms: Option<f64>,
    pub gpu_shadow_ms: Option<f64>,
    /// P5.5.5: explicit shadow-frame semantics and profiling/buffer metrics.
    pub shadow_executed: bool,
    pub shadow_cache_hit: bool,
    pub batch_prep_ns: u64,
    pub buffer_prep_ns: u64,
    pub upload_bytes: u64,
    pub visible_collect_ns: u64,
    pub shadow_fingerprint_ns: u64,
    pub shadow_state_compare_ns: u64,
    pub shadow_collect_ns: u64,
    pub shadow_encode_ns: u64,
    pub draw_encode_ns: u64,
    pub main_draw_calls: Option<u32>,
    pub viewport_draw_calls: Option<u32>,
    pub main_instance_capacity_bytes: u64,
    pub main_instance_active_bytes: u64,
    pub main_instance_reallocations: u64,
    pub main_instance_peak_bytes: u64,
    pub viewport_instance_capacity_bytes: u64,
    pub viewport_instance_active_bytes: u64,
    pub viewport_instance_reallocations: u64,
    pub viewport_instance_peak_bytes: u64,
    pub shadow_instance_capacity_bytes: u64,
    pub shadow_instance_active_bytes: u64,
    pub shadow_instance_reallocations: u64,
    pub shadow_instance_peak_bytes: u64,
    /// Total frame wall time where measurable (surface: render + present;
    /// viewport: submission call, same as CPU submit).
    pub frame_total_ms: Option<f64>,
    /// P5.6.2 transparent-path metrics for the measured call:
    /// `transparent_visible_items` = visible Blend items routed to the sorted
    /// queue; `transparent_sort_items` = items passed through the shared sort;
    /// `transparent_draw_calls` = successful Blend individual draws;
    /// `transparent_sort_ns` = CPU key-prep + sort time (gated by
    /// `perf_instrumentation`).
    pub transparent_visible_items: u32,
    pub transparent_sort_items: u32,
    pub transparent_draw_calls: u32,
    pub transparent_sort_ns: u64,
}

fn fill_renderer_perf(sample: &mut GpuBenchFrameSample, renderer: &Renderer) {
    sample.shadow_executed = renderer.shadow_pass_executed_this_frame;
    sample.shadow_cache_hit = renderer.shadow_cache_hit_this_frame;
    sample.batch_prep_ns = renderer.perf_batch_prep_ns;
    sample.buffer_prep_ns = renderer.perf_buffer_prep_ns;
    sample.upload_bytes = renderer.perf_upload_bytes;
    sample.visible_collect_ns = renderer.perf_visible_collect_ns;
    sample.shadow_fingerprint_ns = renderer.perf_shadow_fingerprint_ns;
    sample.shadow_state_compare_ns = renderer.perf_shadow_state_compare_ns;
    sample.shadow_collect_ns = renderer.perf_shadow_collect_ns;
    sample.shadow_encode_ns = renderer.perf_shadow_encode_ns;
    sample.draw_encode_ns = renderer.perf_draw_encode_ns;
    sample.transparent_sort_ns = renderer.perf_transparent_sort_ns;
    let report = renderer.instance_buffer_report();
    sample.main_instance_capacity_bytes = report.main.capacity_bytes;
    sample.main_instance_active_bytes = report.main.active_bytes;
    sample.main_instance_reallocations = report.main.reallocations;
    sample.main_instance_peak_bytes = report.main.peak_bytes;
    sample.viewport_instance_capacity_bytes = report.viewport.capacity_bytes;
    sample.viewport_instance_active_bytes = report.viewport.active_bytes;
    sample.viewport_instance_reallocations = report.viewport.reallocations;
    sample.viewport_instance_peak_bytes = report.viewport.peak_bytes;
    sample.shadow_instance_capacity_bytes = report.shadow.capacity_bytes;
    sample.shadow_instance_active_bytes = report.shadow.active_bytes;
    sample.shadow_instance_reallocations = report.shadow.reallocations;
    sample.shadow_instance_peak_bytes = report.shadow.peak_bytes;
}

/// Aggregated result for one scenario. Every field is `None`/empty-reporting
/// only when no samples exist; missing GPU passes are counted, never faked.
#[derive(Clone, Debug)]
pub struct GpuBenchScenarioResult {
    pub scenario: String,
    pub frames: usize,
    pub cpu_p50_ms: Option<f64>,
    pub cpu_p95_ms: Option<f64>,
    pub median_draw_calls: Option<u32>,
    pub median_triangles: Option<u64>,
    pub median_visible: Option<u32>,
    pub median_culled: Option<u32>,
    pub median_shadow_draw_calls: Option<u32>,
    pub median_shadow_instanced_batches: Option<u32>,
    pub median_shadow_instanced_draw_calls: Option<u32>,
    pub median_shadow_instanced_instances: Option<u64>,
    pub median_shadow_fallback_batches: Option<u32>,
    pub median_shadow_fallback_casters: Option<u64>,
    pub median_shadow_individual_draws: Option<u32>,
    pub median_instanced_batches: Option<u32>,
    pub median_instanced_objects: Option<u64>,
    pub median_instanced_draw_calls: Option<u32>,
    pub median_instanced_chunks: Option<u32>,
    pub median_instanced_fallback_batches: Option<u32>,
    pub median_instanced_fallback_objects: Option<u64>,
    pub gpu_viewport_main_p50_ms: Option<f64>,
    pub gpu_viewport_main_p95_ms: Option<f64>,
    pub gpu_viewport_samples: usize,
    pub gpu_missing_viewport: usize,
    pub gpu_surface_main_p50_ms: Option<f64>,
    pub gpu_surface_main_p95_ms: Option<f64>,
    pub gpu_surface_samples: usize,
    pub gpu_missing_surface: usize,
    pub gpu_shadow_p50_ms: Option<f64>,
    pub gpu_shadow_p95_ms: Option<f64>,
    pub gpu_shadow_samples: usize,
    pub gpu_missing_shadow: usize,
    /// P5.5.5 aggregated profiling, buffer and cache metrics.
    pub shadow_executed_frames: usize,
    pub shadow_cache_hit_frames: usize,
    pub cpu_batch_prep_p50_ms: Option<f64>,
    pub cpu_batch_prep_p95_ms: Option<f64>,
    pub cpu_buffer_prep_p50_ms: Option<f64>,
    pub cpu_buffer_prep_p95_ms: Option<f64>,
    pub upload_bytes_median: Option<u64>,
    pub visible_collect_p50_ms: Option<f64>,
    pub shadow_fingerprint_p50_ms: Option<f64>,
    pub shadow_state_compare_p50_ms: Option<f64>,
    pub shadow_collect_p50_ms: Option<f64>,
    pub shadow_encode_p50_ms: Option<f64>,
    pub draw_encode_p50_ms: Option<f64>,
    pub frame_total_p50_ms: Option<f64>,
    pub frame_total_p95_ms: Option<f64>,
    pub median_main_draw_calls: Option<u32>,
    pub median_viewport_draw_calls: Option<u32>,
    pub median_main_instance_capacity_bytes: Option<u64>,
    pub median_main_instance_active_bytes: Option<u64>,
    pub main_instance_peak_bytes: Option<u64>,
    pub main_instance_reallocations: Option<u64>,
    pub median_viewport_instance_capacity_bytes: Option<u64>,
    pub median_viewport_instance_active_bytes: Option<u64>,
    pub viewport_instance_peak_bytes: Option<u64>,
    pub viewport_instance_reallocations: Option<u64>,
    pub median_shadow_instance_capacity_bytes: Option<u64>,
    pub median_shadow_instance_active_bytes: Option<u64>,
    pub shadow_instance_peak_bytes: Option<u64>,
    pub shadow_instance_reallocations: Option<u64>,
    /// P5.6.2 transparent-path aggregates.
    pub median_transparent_visible_items: Option<u32>,
    pub median_transparent_sort_items: Option<u32>,
    pub median_transparent_draw_calls: Option<u32>,
    pub cpu_transparent_sort_p50_ms: Option<f64>,
    pub cpu_transparent_sort_p95_ms: Option<f64>,
}

fn median_option_u32(values: Vec<Option<u32>>) -> Option<u32> {
    let mut values: Vec<u32> = values.into_iter().flatten().collect();
    sorted_median_u32(&mut values)
}

fn max_option_u64(values: Vec<Option<u64>>) -> Option<u64> {
    values.into_iter().flatten().max()
}

fn percentile_ns_ms(values: &[u64]) -> (Option<f64>, Option<f64>) {
    let mut millis: Vec<f64> = values.iter().map(|ns| *ns as f64 / 1_000_000.0).collect();
    percentile_pair(&mut millis)
}

fn sorted_median_u32(values: &mut [u32]) -> Option<u32> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable();
    Some(values[values.len() / 2])
}

fn sorted_median_u64(values: &mut [u64]) -> Option<u64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable();
    Some(values[values.len() / 2])
}

fn percentile_pair(values: &mut [f64]) -> (Option<f64>, Option<f64>) {
    if values.is_empty() {
        return (None, None);
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (
        Some(crate::performance::calculate_percentile(values, 0.50)),
        Some(crate::performance::calculate_percentile(values, 0.95)),
    )
}

/// Pool measured frame samples (all repetitions) into one scenario result.
pub fn summarize_gpu_samples(
    scenario: &str,
    samples: &[GpuBenchFrameSample],
) -> GpuBenchScenarioResult {
    let frames = samples.len();
    let mut cpu: Vec<f64> = samples.iter().map(|s| s.cpu_submit_ms).collect();
    let (cpu_p50_ms, cpu_p95_ms) = percentile_pair(&mut cpu);
    let mut viewport_gpu: Vec<f64> = samples
        .iter()
        .filter_map(|s| s.gpu_viewport_main_ms)
        .collect();
    let gpu_viewport_samples = viewport_gpu.len();
    let (gpu_viewport_main_p50_ms, gpu_viewport_main_p95_ms) = percentile_pair(&mut viewport_gpu);
    let mut surface_gpu: Vec<f64> = samples
        .iter()
        .filter_map(|s| s.gpu_surface_main_ms)
        .collect();
    let gpu_surface_samples = surface_gpu.len();
    let (gpu_surface_main_p50_ms, gpu_surface_main_p95_ms) = percentile_pair(&mut surface_gpu);
    let mut shadow_gpu: Vec<f64> = samples.iter().filter_map(|s| s.gpu_shadow_ms).collect();
    let gpu_shadow_samples = shadow_gpu.len();
    let (gpu_shadow_p50_ms, gpu_shadow_p95_ms) = percentile_pair(&mut shadow_gpu);
    GpuBenchScenarioResult {
        scenario: scenario.to_string(),
        frames,
        cpu_p50_ms,
        cpu_p95_ms,
        median_draw_calls: sorted_median_u32(
            &mut samples.iter().map(|s| s.draw_calls).collect::<Vec<_>>(),
        ),
        median_triangles: sorted_median_u64(
            &mut samples.iter().map(|s| s.triangles).collect::<Vec<_>>(),
        ),
        median_visible: sorted_median_u32(
            &mut samples.iter().map(|s| s.visible).collect::<Vec<_>>(),
        ),
        median_culled: sorted_median_u32(&mut samples.iter().map(|s| s.culled).collect::<Vec<_>>()),
        median_shadow_draw_calls: sorted_median_u32(
            &mut samples
                .iter()
                .map(|s| s.shadow_draw_calls)
                .collect::<Vec<_>>(),
        ),
        median_shadow_instanced_batches: sorted_median_u32(
            &mut samples
                .iter()
                .map(|s| s.shadow_instanced_batches)
                .collect::<Vec<_>>(),
        ),
        median_shadow_instanced_draw_calls: sorted_median_u32(
            &mut samples
                .iter()
                .map(|s| s.shadow_instanced_draw_calls)
                .collect::<Vec<_>>(),
        ),
        median_shadow_instanced_instances: sorted_median_u64(
            &mut samples
                .iter()
                .map(|s| s.shadow_instanced_instances)
                .collect::<Vec<_>>(),
        ),
        median_shadow_fallback_batches: sorted_median_u32(
            &mut samples
                .iter()
                .map(|s| s.shadow_fallback_batches)
                .collect::<Vec<_>>(),
        ),
        median_shadow_fallback_casters: sorted_median_u64(
            &mut samples
                .iter()
                .map(|s| s.shadow_fallback_casters)
                .collect::<Vec<_>>(),
        ),
        median_shadow_individual_draws: sorted_median_u32(
            &mut samples
                .iter()
                .map(|s| s.shadow_individual_draws)
                .collect::<Vec<_>>(),
        ),
        median_instanced_batches: sorted_median_u32(
            &mut samples
                .iter()
                .map(|s| s.instanced_batches)
                .collect::<Vec<_>>(),
        ),
        median_instanced_objects: sorted_median_u64(
            &mut samples
                .iter()
                .map(|s| s.instanced_objects)
                .collect::<Vec<_>>(),
        ),
        median_instanced_draw_calls: sorted_median_u32(
            &mut samples
                .iter()
                .map(|s| s.instanced_draw_calls)
                .collect::<Vec<_>>(),
        ),
        median_instanced_chunks: sorted_median_u32(
            &mut samples
                .iter()
                .map(|s| s.instanced_chunks)
                .collect::<Vec<_>>(),
        ),
        median_instanced_fallback_batches: sorted_median_u32(
            &mut samples
                .iter()
                .map(|s| s.instanced_fallback_batches)
                .collect::<Vec<_>>(),
        ),
        median_instanced_fallback_objects: sorted_median_u64(
            &mut samples
                .iter()
                .map(|s| s.instanced_fallback_objects)
                .collect::<Vec<_>>(),
        ),
        gpu_viewport_main_p50_ms,
        gpu_viewport_main_p95_ms,
        gpu_viewport_samples,
        gpu_missing_viewport: frames - gpu_viewport_samples,
        gpu_surface_main_p50_ms,
        gpu_surface_main_p95_ms,
        gpu_surface_samples,
        gpu_missing_surface: frames - gpu_surface_samples,
        gpu_shadow_p50_ms,
        gpu_shadow_p95_ms,
        gpu_shadow_samples,
        gpu_missing_shadow: frames - gpu_shadow_samples,
        shadow_executed_frames: samples.iter().filter(|s| s.shadow_executed).count(),
        shadow_cache_hit_frames: samples.iter().filter(|s| s.shadow_cache_hit).count(),
        cpu_batch_prep_p50_ms: percentile_ns_ms(
            &samples.iter().map(|s| s.batch_prep_ns).collect::<Vec<_>>(),
        )
        .0,
        cpu_batch_prep_p95_ms: percentile_ns_ms(
            &samples.iter().map(|s| s.batch_prep_ns).collect::<Vec<_>>(),
        )
        .1,
        cpu_buffer_prep_p50_ms: percentile_ns_ms(
            &samples.iter().map(|s| s.buffer_prep_ns).collect::<Vec<_>>(),
        )
        .0,
        cpu_buffer_prep_p95_ms: percentile_ns_ms(
            &samples.iter().map(|s| s.buffer_prep_ns).collect::<Vec<_>>(),
        )
        .1,
        upload_bytes_median: sorted_median_u64(
            &mut samples.iter().map(|s| s.upload_bytes).collect::<Vec<_>>(),
        ),
        visible_collect_p50_ms: percentile_ns_ms(
            &samples
                .iter()
                .map(|s| s.visible_collect_ns)
                .collect::<Vec<_>>(),
        )
        .0,
        shadow_fingerprint_p50_ms: percentile_ns_ms(
            &samples
                .iter()
                .map(|s| s.shadow_fingerprint_ns)
                .collect::<Vec<_>>(),
        )
        .0,
        shadow_state_compare_p50_ms: percentile_ns_ms(
            &samples
                .iter()
                .map(|s| s.shadow_state_compare_ns)
                .collect::<Vec<_>>(),
        )
        .0,
        shadow_collect_p50_ms: percentile_ns_ms(
            &samples
                .iter()
                .map(|s| s.shadow_collect_ns)
                .collect::<Vec<_>>(),
        )
        .0,
        shadow_encode_p50_ms: percentile_ns_ms(
            &samples
                .iter()
                .map(|s| s.shadow_encode_ns)
                .collect::<Vec<_>>(),
        )
        .0,
        draw_encode_p50_ms: percentile_ns_ms(
            &samples.iter().map(|s| s.draw_encode_ns).collect::<Vec<_>>(),
        )
        .0,
        frame_total_p50_ms: {
            let mut v: Vec<f64> = samples.iter().filter_map(|s| s.frame_total_ms).collect();
            percentile_pair(&mut v).0
        },
        frame_total_p95_ms: {
            let mut v: Vec<f64> = samples.iter().filter_map(|s| s.frame_total_ms).collect();
            percentile_pair(&mut v).1
        },
        median_main_draw_calls: median_option_u32(
            samples.iter().map(|s| s.main_draw_calls).collect(),
        ),
        median_viewport_draw_calls: median_option_u32(
            samples.iter().map(|s| s.viewport_draw_calls).collect(),
        ),
        median_main_instance_capacity_bytes: sorted_median_u64(
            &mut samples
                .iter()
                .map(|s| s.main_instance_capacity_bytes)
                .collect::<Vec<_>>(),
        ),
        median_main_instance_active_bytes: sorted_median_u64(
            &mut samples
                .iter()
                .map(|s| s.main_instance_active_bytes)
                .collect::<Vec<_>>(),
        ),
        main_instance_peak_bytes: max_option_u64(
            samples
                .iter()
                .map(|s| Some(s.main_instance_peak_bytes))
                .collect(),
        ),
        main_instance_reallocations: max_option_u64(
            samples
                .iter()
                .map(|s| Some(s.main_instance_reallocations))
                .collect(),
        ),
        median_viewport_instance_capacity_bytes: sorted_median_u64(
            &mut samples
                .iter()
                .map(|s| s.viewport_instance_capacity_bytes)
                .collect::<Vec<_>>(),
        ),
        median_viewport_instance_active_bytes: sorted_median_u64(
            &mut samples
                .iter()
                .map(|s| s.viewport_instance_active_bytes)
                .collect::<Vec<_>>(),
        ),
        viewport_instance_peak_bytes: max_option_u64(
            samples
                .iter()
                .map(|s| Some(s.viewport_instance_peak_bytes))
                .collect(),
        ),
        viewport_instance_reallocations: max_option_u64(
            samples
                .iter()
                .map(|s| Some(s.viewport_instance_reallocations))
                .collect(),
        ),
        median_shadow_instance_capacity_bytes: sorted_median_u64(
            &mut samples
                .iter()
                .map(|s| s.shadow_instance_capacity_bytes)
                .collect::<Vec<_>>(),
        ),
        median_shadow_instance_active_bytes: sorted_median_u64(
            &mut samples
                .iter()
                .map(|s| s.shadow_instance_active_bytes)
                .collect::<Vec<_>>(),
        ),
        shadow_instance_peak_bytes: max_option_u64(
            samples
                .iter()
                .map(|s| Some(s.shadow_instance_peak_bytes))
                .collect(),
        ),
        shadow_instance_reallocations: max_option_u64(
            samples
                .iter()
                .map(|s| Some(s.shadow_instance_reallocations))
                .collect(),
        ),
        median_transparent_visible_items: sorted_median_u32(
            &mut samples
                .iter()
                .map(|s| s.transparent_visible_items)
                .collect::<Vec<_>>(),
        ),
        median_transparent_sort_items: sorted_median_u32(
            &mut samples
                .iter()
                .map(|s| s.transparent_sort_items)
                .collect::<Vec<_>>(),
        ),
        median_transparent_draw_calls: sorted_median_u32(
            &mut samples
                .iter()
                .map(|s| s.transparent_draw_calls)
                .collect::<Vec<_>>(),
        ),
        cpu_transparent_sort_p50_ms: percentile_ns_ms(
            &samples
                .iter()
                .map(|s| s.transparent_sort_ns)
                .collect::<Vec<_>>(),
        )
        .0,
        cpu_transparent_sort_p95_ms: percentile_ns_ms(
            &samples
                .iter()
                .map(|s| s.transparent_sort_ns)
                .collect::<Vec<_>>(),
        )
        .1,
    }
}

/// Benchmark-only forced shadow refresh (`P55_FORCE_SHADOW` set and not
/// `0`): the production shadow cache is invalidated before every frame so
/// the shadow pass actually executes (and can be timestamped) instead of
/// reusing the persistent shadow map on steady frames.
fn p55_force_shadow_enabled() -> bool {
    std::env::var_os("P55_FORCE_SHADOW").is_some_and(|value| value != "0")
}

/// P5.5.5 benchmark-only individual reference mode selector:
/// `P55_REFERENCE=individual` routes color and shadow submission through the
/// existing individual draw helpers in the same binary/renderer config.
fn p55_reference_enabled() -> bool {
    std::env::var("P55_REFERENCE").is_ok_and(|value| value.eq_ignore_ascii_case("individual"))
}

/// P5.5.5 stress-scenario materials: `count` distinct uploaded materials with
/// different base colors, so batching must create one batch per handle.
fn benchmark_many_materials(renderer: &mut Renderer, count: usize) -> Vec<Handle<MaterialAsset>> {
    use crate::gltf_importer::{AlphaMode, MaterialData};
    let mut materials = Vec::with_capacity(count);
    for index in 0..count {
        let t = index as f32 / count.max(1) as f32;
        let data = MaterialData {
            name: format!("bench_material_{index}"),
            base_color_factor: [0.2 + 0.8 * t, 0.5, 1.0 - 0.8 * t, 1.0],
            metallic_factor: 0.0,
            roughness_factor: 0.8,
            base_color_texture: None,
            metallic_roughness_texture: None,
            normal_texture: None,
            occlusion_texture: None,
            emissive_texture: None,
            emissive_factor: [0.0; 3],
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
        };
        // Unique high half (Handle::id) plus non-zero low half so the batch
        // resolution fallback path is exercised for imported-style UUIDs.
        let id = crate::asset_database::AssetId::from_u64_pair(
            0x5055_004d_0000_0000 + index as u64,
            index as u64 + 1,
        );
        materials.push(renderer.upload_material(id, 1, &data));
    }
    materials
}

/// P5.6.2 real Blend benchmark material: alpha 0.5, uploaded through the
/// production upload path so the sorted transparent pipeline is used.
fn benchmark_blend_material(renderer: &mut Renderer) -> Handle<MaterialAsset> {
    use crate::gltf_importer::{AlphaMode, MaterialData};
    let data = MaterialData {
        name: "bench_blend".to_string(),
        base_color_factor: [0.2, 0.45, 0.9, 0.5],
        metallic_factor: 0.0,
        roughness_factor: 0.8,
        base_color_texture: None,
        metallic_roughness_texture: None,
        normal_texture: None,
        occlusion_texture: None,
        emissive_texture: None,
        emissive_factor: [0.0; 3],
        alpha_mode: AlphaMode::Blend,
        alpha_cutoff: 0.5,
        double_sided: false,
        normal_scale: 1.0,
        occlusion_strength: 1.0,
    };
    let id = crate::asset_database::AssetId::from_u64_pair(0x5056_0000_0000_0001, 1);
    renderer.upload_material(id, 1, &data)
}

/// Scenario-specific repetition bounds. `chunk_boundary` keeps its existing
/// P5.5.5 env override; P5.6.2 `blend10000` is a stress scenario (10k
/// individual Blend draws per frame) with a bounded default (20 warmup / 100
/// measured / 1 rep), overridable via `P56_BLEND10000_BENCH_*`. All other
/// scenarios use the global values.
fn scenario_bounded_frames(
    scenario: GpuBenchScenario,
    warmup: u32,
    frames: u32,
    reps: u32,
) -> (u32, u32, u32) {
    match scenario {
        GpuBenchScenario::ChunkBoundary => (
            p55_env_u32("P55_CHUNK_BENCH_WARMUP", warmup),
            p55_env_u32("P55_CHUNK_BENCH_FRAMES", frames),
            p55_env_u32("P55_CHUNK_BENCH_REPS", reps),
        ),
        GpuBenchScenario::Blend10000 => (
            p55_env_u32("P56_BLEND10000_BENCH_WARMUP", 20),
            p55_env_u32("P56_BLEND10000_BENCH_FRAMES", 100),
            p55_env_u32("P56_BLEND10000_BENCH_REPS", 1),
        ),
        _ => (warmup, frames, reps),
    }
}

/// Extra P5.5.5 per-scenario JSON keys shared by the viewport and surface
/// writers. Historical baseline files are never modified by this path.
/// P5.6.2 appends transparent-path counters and the gated sort timer.
fn p55_extra_scenario_json(result: &GpuBenchScenarioResult) -> String {
    let mut json = String::new();
    json.push_str(&format!(
        "      \"transparent_visible_items\": {},\n",
        p55_opt_u32(result.median_transparent_visible_items)
    ));
    json.push_str(&format!(
        "      \"transparent_sort_items\": {},\n",
        p55_opt_u32(result.median_transparent_sort_items)
    ));
    json.push_str(&format!(
        "      \"transparent_draw_calls\": {},\n",
        p55_opt_u32(result.median_transparent_draw_calls)
    ));
    json.push_str(&format!(
        "      \"cpu_transparent_sort_p50_ms\": {},\n",
        p55_opt_f64(result.cpu_transparent_sort_p50_ms)
    ));
    json.push_str(&format!(
        "      \"cpu_transparent_sort_p95_ms\": {},\n",
        p55_opt_f64(result.cpu_transparent_sort_p95_ms)
    ));
    json.push_str(&format!(
        "      \"median_main_draw_calls\": {},\n",
        p55_opt_u32(result.median_main_draw_calls)
    ));
    json.push_str(&format!(
        "      \"median_viewport_draw_calls\": {},\n",
        p55_opt_u32(result.median_viewport_draw_calls)
    ));
    json.push_str(&format!(
        "      \"shadow_executed_frames\": {},\n",
        result.shadow_executed_frames
    ));
    json.push_str(&format!(
        "      \"shadow_cache_hit_frames\": {},\n",
        result.shadow_cache_hit_frames
    ));
    json.push_str(&format!(
        "      \"cpu_batch_prep_p50_ms\": {},\n",
        p55_opt_f64(result.cpu_batch_prep_p50_ms)
    ));
    json.push_str(&format!(
        "      \"cpu_batch_prep_p95_ms\": {},\n",
        p55_opt_f64(result.cpu_batch_prep_p95_ms)
    ));
    json.push_str(&format!(
        "      \"cpu_buffer_prep_p50_ms\": {},\n",
        p55_opt_f64(result.cpu_buffer_prep_p50_ms)
    ));
    json.push_str(&format!(
        "      \"cpu_buffer_prep_p95_ms\": {},\n",
        p55_opt_f64(result.cpu_buffer_prep_p95_ms)
    ));
    json.push_str(&format!(
        "      \"upload_bytes_median\": {},\n",
        p55_opt_u64(result.upload_bytes_median)
    ));
    json.push_str(&format!(
        "      \"visible_collect_p50_ms\": {},\n",
        p55_opt_f64(result.visible_collect_p50_ms)
    ));
    json.push_str(&format!(
        "      \"shadow_fingerprint_p50_ms\": {},\n",
        p55_opt_f64(result.shadow_fingerprint_p50_ms)
    ));
    json.push_str(&format!(
        "      \"shadow_state_compare_p50_ms\": {},\n",
        p55_opt_f64(result.shadow_state_compare_p50_ms)
    ));
    json.push_str(&format!(
        "      \"shadow_collect_p50_ms\": {},\n",
        p55_opt_f64(result.shadow_collect_p50_ms)
    ));
    json.push_str(&format!(
        "      \"shadow_encode_p50_ms\": {},\n",
        p55_opt_f64(result.shadow_encode_p50_ms)
    ));
    json.push_str(&format!(
        "      \"draw_encode_p50_ms\": {},\n",
        p55_opt_f64(result.draw_encode_p50_ms)
    ));
    json.push_str(&format!(
        "      \"frame_total_p50_ms\": {},\n",
        p55_opt_f64(result.frame_total_p50_ms)
    ));
    json.push_str(&format!(
        "      \"frame_total_p95_ms\": {},\n",
        p55_opt_f64(result.frame_total_p95_ms)
    ));
    json.push_str(&format!(
        "      \"median_main_instance_capacity_bytes\": {},\n",
        p55_opt_u64(result.median_main_instance_capacity_bytes)
    ));
    json.push_str(&format!(
        "      \"median_main_instance_active_bytes\": {},\n",
        p55_opt_u64(result.median_main_instance_active_bytes)
    ));
    json.push_str(&format!(
        "      \"main_instance_peak_bytes\": {},\n",
        p55_opt_u64(result.main_instance_peak_bytes)
    ));
    json.push_str(&format!(
        "      \"main_instance_reallocations\": {},\n",
        p55_opt_u64(result.main_instance_reallocations)
    ));
    json.push_str(&format!(
        "      \"median_viewport_instance_capacity_bytes\": {},\n",
        p55_opt_u64(result.median_viewport_instance_capacity_bytes)
    ));
    json.push_str(&format!(
        "      \"median_viewport_instance_active_bytes\": {},\n",
        p55_opt_u64(result.median_viewport_instance_active_bytes)
    ));
    json.push_str(&format!(
        "      \"viewport_instance_peak_bytes\": {},\n",
        p55_opt_u64(result.viewport_instance_peak_bytes)
    ));
    json.push_str(&format!(
        "      \"viewport_instance_reallocations\": {},\n",
        p55_opt_u64(result.viewport_instance_reallocations)
    ));
    json.push_str(&format!(
        "      \"median_shadow_instance_capacity_bytes\": {},\n",
        p55_opt_u64(result.median_shadow_instance_capacity_bytes)
    ));
    json.push_str(&format!(
        "      \"median_shadow_instance_active_bytes\": {},\n",
        p55_opt_u64(result.median_shadow_instance_active_bytes)
    ));
    json.push_str(&format!(
        "      \"shadow_instance_peak_bytes\": {},\n",
        p55_opt_u64(result.shadow_instance_peak_bytes)
    ));
    json.push_str(&format!(
        "      \"shadow_instance_reallocations\": {},\n",
        p55_opt_u64(result.shadow_instance_reallocations)
    ));
    json
}

/// Drive the production viewport submission path for one
/// scenario: `warmup` excluded frames, then `frames` measured frames, per
/// repetition; repetitions are pooled. CPU time is the `Instant` around
/// `render_scene_to_viewport` submission only (no present/composite exists
/// on the offscreen viewport path).
pub fn run_gpu_benchmark_scenario(
    renderer: &mut Renderer,
    mesh: Handle<MeshAsset>,
    alt_mesh: Option<Handle<MeshAsset>>,
    materials: &[Handle<MaterialAsset>],
    scenario: GpuBenchScenario,
    warmup: u32,
    frames: u32,
    reps: u32,
) -> GpuBenchScenarioResult {
    let camera = scenario.camera();
    let force_shadow = p55_force_shadow_enabled();
    // P5.5.5/P5.6.2: expensive stress scenarios (chunk_boundary, blend10000)
    // have bounded env overrides recorded in the JSON methodology; default
    // production values remain 60/300/3 except blend10000's bounded default.
    let (warmup, frames, reps) = scenario_bounded_frames(scenario, warmup, frames, reps);
    let mut timings: HashMap<u64, GpuPassTimings> = HashMap::new();
    let mut raw: Vec<(u64, GpuBenchFrameSample)> = Vec::new();
    let mut next_frame_id: u64 = 1;
    for _rep in 0..reps {
        let (mut world, _positions) =
            build_benchmark_world_with_meshes(mesh, alt_mesh, materials, scenario);
        let mut snapshot = RenderSnapshot::default();
        snapshot.collect_from(&mut world);
        for frame in 0..(warmup + frames) {
            let frame_id = next_frame_id;
            next_frame_id += 1;
            if force_shadow {
                renderer.invalidate_shadow_for_benchmark();
            }
            renderer.begin_gpu_frame(frame_id);
            let started = Instant::now();
            let _ = renderer.render_scene_to_viewport(&snapshot, 640, 480, &camera, frame == 0);
            let cpu_submit_ms = started.elapsed().as_secs_f64() * 1000.0;
            let mut sample = GpuBenchFrameSample {
                cpu_submit_ms,
                draw_calls: renderer.viewport_draw_calls,
                triangles: renderer.viewport_triangles,
                candidates: renderer.viewport_candidates,
                culled: renderer.viewport_culled,
                visible: renderer.viewport_visible,
                shadow_draw_calls: renderer.shadow_pass_draw_calls,
                shadow_instanced_batches: renderer.shadow_instanced_batches,
                shadow_instanced_draw_calls: renderer.shadow_instanced_draw_calls,
                shadow_instanced_instances: renderer.shadow_instanced_instances,
                shadow_fallback_batches: renderer.shadow_fallback_batches,
                shadow_fallback_casters: renderer.shadow_fallback_casters,
                shadow_individual_draws: renderer.shadow_individual_draws,
                instanced_batches: renderer.viewport_instanced_batches,
                instanced_objects: renderer.viewport_instanced_objects,
                instanced_draw_calls: renderer.viewport_instanced_draw_calls,
                instanced_chunks: renderer.viewport_instanced_chunks,
                instanced_fallback_batches: renderer.viewport_instanced_fallback_batches,
                instanced_fallback_objects: renderer.viewport_instanced_fallback_objects,
                gpu_viewport_main_ms: None,
                gpu_surface_main_ms: None,
                gpu_shadow_ms: None,
                shadow_executed: false,
                shadow_cache_hit: false,
                batch_prep_ns: 0,
                buffer_prep_ns: 0,
                upload_bytes: 0,
                visible_collect_ns: 0,
                shadow_fingerprint_ns: 0,
                shadow_state_compare_ns: 0,
                shadow_collect_ns: 0,
                shadow_encode_ns: 0,
                draw_encode_ns: 0,
                main_draw_calls: None,
                viewport_draw_calls: Some(renderer.viewport_draw_calls),
                main_instance_capacity_bytes: 0,
                main_instance_active_bytes: 0,
                main_instance_reallocations: 0,
                main_instance_peak_bytes: 0,
                viewport_instance_capacity_bytes: 0,
                viewport_instance_active_bytes: 0,
                viewport_instance_reallocations: 0,
                viewport_instance_peak_bytes: 0,
                shadow_instance_capacity_bytes: 0,
                shadow_instance_active_bytes: 0,
                shadow_instance_reallocations: 0,
                shadow_instance_peak_bytes: 0,
                frame_total_ms: Some(cpu_submit_ms),
                transparent_visible_items: renderer.viewport_transparent_visible_items,
                transparent_sort_items: renderer.viewport_transparent_sort_items,
                transparent_draw_calls: renderer.viewport_transparent_draw_calls,
                transparent_sort_ns: 0,
            };
            fill_renderer_perf(&mut sample, renderer);
            if frame >= warmup {
                let _ = &mut sample;
                raw.push((frame_id, sample));
            }
            for (id, pass_timings) in renderer.finish_gpu_frame() {
                timings.insert(id, pass_timings);
            }
        }
        // Harvest late-arriving timestamp results for this repetition
        // (P5.5.1: poll until every frame id of this rep is collected or a
        // 5 s deadline passes; the P5.5.0 break-on-empty drain lost late
        // samples, e.g. 100.shared viewport 875/900).
        let rep_last_id = next_frame_id - 1;
        let deadline = Instant::now() + std::time::Duration::from_millis(5000);
        loop {
            for (id, pass_timings) in renderer.finish_gpu_frame() {
                timings.insert(id, pass_timings);
            }
            let rep_complete = raw
                .iter()
                .filter(|(id, _)| *id <= rep_last_id)
                .all(|(id, _)| timings.contains_key(id));
            if rep_complete || Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    let mut samples: Vec<GpuBenchFrameSample> = Vec::with_capacity(raw.len());
    for (frame_id, mut sample) in raw {
        if let Some(pass_timings) = timings.get(&frame_id) {
            sample.gpu_viewport_main_ms = pass_timings.viewport_main_ms;
            sample.gpu_surface_main_ms = pass_timings.surface_main_ms;
            sample.gpu_shadow_ms = pass_timings.shadow_ms;
        }
        samples.push(sample);
    }
    summarize_gpu_samples(scenario.name(), &samples)
}

/// P5.5.3 main-surface validation mode: drives the real window surface path
/// (`Renderer::render_scene` + swapchain present) so the production main pass
/// is measured instead of the offscreen viewport pass. Same scenarios, grid
/// builder, warmup/measurement counts and timestamp drain as the viewport
/// harness. CPU time covers `render_scene` only; `present` is outside it.
/// Returns `Err` when the hidden-window surface cannot supply a frame.
pub fn run_gpu_surface_benchmark_scenario(
    renderer: &mut Renderer,
    mesh: Handle<MeshAsset>,
    alt_mesh: Option<Handle<MeshAsset>>,
    materials: &[Handle<MaterialAsset>],
    scenario: GpuBenchScenario,
    warmup: u32,
    frames: u32,
    reps: u32,
) -> Result<GpuBenchScenarioResult, String> {
    let (warmup, frames, reps) = scenario_bounded_frames(scenario, warmup, frames, reps);
    let viewport_camera = scenario.camera();
    let camera = crate::camera::Camera3D {
        fov: viewport_camera.fov_y,
        near: viewport_camera.near,
        far: viewport_camera.far,
    };
    let camera_transform = crate::transform::GlobalTransform(
        glam::Mat4::look_at_rh(
            viewport_camera.position,
            viewport_camera.target,
            glam::Vec3::Y,
        )
        .inverse(),
    );
    let force_shadow = p55_force_shadow_enabled();
    let mut timings: HashMap<u64, GpuPassTimings> = HashMap::new();
    let mut raw: Vec<(u64, GpuBenchFrameSample)> = Vec::new();
    let mut next_frame_id: u64 = 1;
    for _rep in 0..reps {
        let (mut world, _positions) =
            build_benchmark_world_with_meshes(mesh, alt_mesh, materials, scenario);
        let mut snapshot = RenderSnapshot::default();
        snapshot.collect_from(&mut world);
        renderer.set_camera(&camera, &camera_transform);
        for frame in 0..(warmup + frames) {
            let frame_id = next_frame_id;
            next_frame_id += 1;
            if force_shadow {
                renderer.invalidate_shadow_for_benchmark();
            }
            renderer.begin_gpu_frame(frame_id);
            renderer.update(&snapshot, 0.0);
            let started = Instant::now();
            let result = renderer.render_scene(&snapshot);
            let cpu_submit_ms = started.elapsed().as_secs_f64() * 1000.0;
            let (surface_frame, _view) = match result {
                Ok(pair) => pair,
                Err(error) => {
                    return Err(format!("main surface acquire/render failed: {error:?}"));
                }
            };
            let mut sample = GpuBenchFrameSample {
                cpu_submit_ms,
                draw_calls: renderer.frame_draw_calls,
                triangles: renderer.frame_triangles,
                candidates: renderer.frame_candidates,
                culled: renderer.frame_culled,
                visible: renderer.frame_visible,
                shadow_draw_calls: renderer.shadow_pass_draw_calls,
                shadow_instanced_batches: renderer.shadow_instanced_batches,
                shadow_instanced_draw_calls: renderer.shadow_instanced_draw_calls,
                shadow_instanced_instances: renderer.shadow_instanced_instances,
                shadow_fallback_batches: renderer.shadow_fallback_batches,
                shadow_fallback_casters: renderer.shadow_fallback_casters,
                shadow_individual_draws: renderer.shadow_individual_draws,
                instanced_batches: renderer.frame_instanced_batches,
                instanced_objects: renderer.frame_instanced_objects,
                instanced_draw_calls: renderer.frame_instanced_draw_calls,
                instanced_chunks: renderer.frame_instanced_chunks,
                instanced_fallback_batches: renderer.frame_instanced_fallback_batches,
                instanced_fallback_objects: renderer.frame_instanced_fallback_objects,
                gpu_viewport_main_ms: None,
                gpu_surface_main_ms: None,
                gpu_shadow_ms: None,
                shadow_executed: false,
                shadow_cache_hit: false,
                batch_prep_ns: 0,
                buffer_prep_ns: 0,
                upload_bytes: 0,
                visible_collect_ns: 0,
                shadow_fingerprint_ns: 0,
                shadow_state_compare_ns: 0,
                shadow_collect_ns: 0,
                shadow_encode_ns: 0,
                draw_encode_ns: 0,
                main_draw_calls: Some(renderer.frame_draw_calls),
                viewport_draw_calls: None,
                main_instance_capacity_bytes: 0,
                main_instance_active_bytes: 0,
                main_instance_reallocations: 0,
                main_instance_peak_bytes: 0,
                viewport_instance_capacity_bytes: 0,
                viewport_instance_active_bytes: 0,
                viewport_instance_reallocations: 0,
                viewport_instance_peak_bytes: 0,
                shadow_instance_capacity_bytes: 0,
                shadow_instance_active_bytes: 0,
                shadow_instance_reallocations: 0,
                shadow_instance_peak_bytes: 0,
                frame_total_ms: None,
                transparent_visible_items: renderer.frame_transparent_visible_items,
                transparent_sort_items: renderer.frame_transparent_sort_items,
                transparent_draw_calls: renderer.frame_transparent_draw_calls,
                transparent_sort_ns: 0,
            };
            fill_renderer_perf(&mut sample, renderer);
            surface_frame.present();
            sample.frame_total_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            if frame >= warmup {
                raw.push((frame_id, sample));
            }
            for (id, pass_timings) in renderer.finish_gpu_frame() {
                timings.insert(id, pass_timings);
            }
        }
        let rep_last_id = next_frame_id - 1;
        let deadline = Instant::now() + std::time::Duration::from_millis(5000);
        loop {
            for (id, pass_timings) in renderer.finish_gpu_frame() {
                timings.insert(id, pass_timings);
            }
            let rep_complete = raw
                .iter()
                .filter(|(id, _)| *id <= rep_last_id)
                .all(|(id, _)| timings.contains_key(id));
            if rep_complete || Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    let mut samples: Vec<GpuBenchFrameSample> = Vec::with_capacity(raw.len());
    for (frame_id, mut sample) in raw {
        if let Some(pass_timings) = timings.get(&frame_id) {
            sample.gpu_viewport_main_ms = pass_timings.viewport_main_ms;
            sample.gpu_surface_main_ms = pass_timings.surface_main_ms;
            sample.gpu_shadow_ms = pass_timings.shadow_ms;
        }
        samples.push(sample);
    }
    Ok(summarize_gpu_samples(scenario.name(), &samples))
}

/// Creates the single hidden 640x480 window used by the benchmark CLIs.
/// winit allows only one `EventLoop` per process, so multi-rep CLIs create
/// the window once and build a fresh `Renderer` per rep from it.
fn create_p55_hidden_window() -> Result<
    (
        winit::event_loop::EventLoop<()>,
        std::sync::Arc<winit::window::Window>,
    ),
    String,
> {
    let event_loop = winit::event_loop::EventLoop::new()
        .map_err(|error| format!("event loop unavailable: {error:?}"))?;
    let window = event_loop
        .create_window(
            winit::window::WindowAttributes::default()
                .with_inner_size(winit::dpi::LogicalSize::new(640.0, 480.0))
                .with_visible(false),
        )
        .map_err(|error| format!("window unavailable: {error:?}"))?;
    Ok((event_loop, std::sync::Arc::new(window)))
}

/// Shared hidden-window benchmark/validation context. The window is 640x480,
/// hidden, and backed by the same production `Renderer::new` path as the app.
fn create_p55_hidden_renderer() -> Result<
    (
        winit::event_loop::EventLoop<()>,
        std::sync::Arc<winit::window::Window>,
        Renderer,
    ),
    String,
> {
    let (event_loop, window) = create_p55_hidden_window()?;
    let renderer = pollster::block_on(Renderer::new(
        std::sync::Arc::clone(&window),
        crate::quality::QualityPreset::High,
    ))
    .map_err(|error| format!("renderer unavailable: {error:?}"))?;
    Ok((event_loop, window, renderer))
}

/// P5.5.3 main-surface validation CLI (`P55_BASELINE=surface`). Writes the
/// new validation JSON (never the historical P5.5.0/P5.5.2 baselines) and
/// returns 0 on success or 2 when no real surface measurement is possible.
pub fn run_p55_surface_validation_cli() -> i32 {
    let (_event_loop, _window, mut renderer) = match create_p55_hidden_renderer() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("P5.5.3 surface validation unavailable: {error}");
            return 2;
        }
    };
    renderer.preset_name = crate::quality::QualityPreset::High.name().to_string();
    renderer.perf_instrumentation = true;
    let reference = p55_reference_enabled();
    renderer.reference_individual = reference;
    renderer.instancing_active = !reference;
    let mesh = renderer.cube_mesh();
    let alt_mesh = renderer.sphere_mesh();
    let shared = [renderer.cube_material()];
    let diversity = [
        renderer.cube_material(),
        renderer.red_material(),
        renderer.green_material(),
        renderer.blue_material(),
    ];
    let many = benchmark_many_materials(&mut renderer, 32);
    let blend = benchmark_blend_material(&mut renderer);
    let blend_materials = [blend];
    let opaque_blend_materials = [renderer.cube_material(), blend];
    let warmup = p55_env_u32("P55_BENCH_WARMUP", 60);
    let frames = p55_env_u32("P55_BENCH_FRAMES", 300);
    let reps = p55_env_u32("P55_BENCH_REPS", 3);
    let mut scenario_results: Vec<(GpuBenchScenario, GpuBenchScenarioResult)> = Vec::new();
    // Surface validation runs the five historical core scenarios plus the
    // P5.6.2 transparent scenarios (the offscreen viewport harness covers all
    // fifteen scenarios).
    for scenario in GpuBenchScenario::CORE
        .into_iter()
        .chain(GpuBenchScenario::P56_BLEND)
    {
        let materials: &[Handle<MaterialAsset>] = match scenario {
            GpuBenchScenario::Diversity1000 => &diversity,
            GpuBenchScenario::ManyMaterials1000 => &many,
            GpuBenchScenario::Blend100
            | GpuBenchScenario::Blend1000
            | GpuBenchScenario::Blend10000 => &blend_materials,
            GpuBenchScenario::OpaqueBlend1000 => &opaque_blend_materials,
            _ => &shared,
        };
        match run_gpu_surface_benchmark_scenario(
            &mut renderer,
            mesh,
            alt_mesh,
            materials,
            scenario,
            warmup,
            frames,
            reps,
        ) {
            Ok(result) => scenario_results.push((scenario, result)),
            Err(error) => {
                eprintln!(
                    "P5.5.3 surface validation failed for {}: {error}",
                    scenario.name()
                );
                return 2;
            }
        }
    }
    let json = p55_gpu_json(&renderer, &scenario_results, GpuBenchPath::Surface);
    let out_path = match std::env::var_os("P55_BASELINE_OUT") {
        Some(value) if !value.is_empty() => std::path::PathBuf::from(value),
        _ => std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
            "docs/performance/baselines/p5.6.2-surface-{}.json",
            if reference {
                "reference-individual"
            } else {
                "production"
            }
        )),
    };
    if let Some(parent) = out_path.parent() {
        if let Err(error) = std::fs::create_dir_all(parent) {
            eprintln!(
                "P5.5.3 surface validation: cannot create {}: {error}",
                parent.display()
            );
            return 2;
        }
    }
    if let Err(error) = std::fs::write(&out_path, &json) {
        eprintln!(
            "P5.5.3 surface validation: cannot write {}: {error}",
            out_path.display()
        );
        return 2;
    }
    eprintln!(
        "P5.5.3 main surface validation written to {}",
        out_path.display()
    );
    for (_, result) in &scenario_results {
        eprintln!("{}", p55_result_summary_line(result));
    }
    0
}

/// Test-only fallback validation CLI (`P55_BASELINE=fallback`). Runs the
/// production main-surface submission path with injected recoverable CPU-side
/// failures and asserts exact draw/fallback counters before returning 0.
/// All fallback diagnostics use the production `tracing::error!` sites.
pub fn run_p55_fallback_validation_cli() -> i32 {
    use crate::renderer::InstanceFaultInjection;
    let _ = tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_target(false)
        .try_init();
    let (_event_loop, _window, mut renderer) = match create_p55_hidden_renderer() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("P5.5.3 fallback validation unavailable: {error}");
            return 2;
        }
    };
    let mesh = renderer.cube_mesh();
    let shared = [renderer.cube_material()];
    let diversity = [
        renderer.cube_material(),
        renderer.red_material(),
        renderer.green_material(),
        renderer.blue_material(),
    ];
    // (label, scenario, materials, fault, expected instanced batches/objects,
    //  expected fallback batches/objects, expected draw calls, triangles)
    let cases: [(
        &str,
        GpuBenchScenario,
        &[Handle<MaterialAsset>],
        InstanceFaultInjection,
        u32,
        u64,
        u32,
        u64,
        u32,
        u64,
    ); 3] = [
        (
            "capacity",
            GpuBenchScenario::Shared100,
            &shared,
            InstanceFaultInjection::Capacity,
            0,
            0,
            1,
            100,
            100,
            1200,
        ),
        (
            "chunk-plan",
            GpuBenchScenario::Shared100,
            &shared,
            InstanceFaultInjection::ChunkPlan,
            0,
            0,
            1,
            100,
            100,
            1200,
        ),
        (
            "batch-key-first",
            GpuBenchScenario::Diversity1000,
            &diversity,
            InstanceFaultInjection::BatchKeyFirst,
            3,
            750,
            1,
            250,
            253,
            12000,
        ),
    ];
    let mut failed = false;
    for (
        label,
        scenario,
        materials,
        fault,
        exp_batches,
        exp_objects,
        exp_fb_batches,
        exp_fb_objects,
        exp_draws,
        exp_tris,
    ) in cases
    {
        let (mut world, _positions) = build_benchmark_world(mesh, materials, scenario);
        let mut snapshot = RenderSnapshot::default();
        snapshot.collect_from(&mut world);
        let viewport_camera = scenario.camera();
        let camera = crate::camera::Camera3D {
            fov: viewport_camera.fov_y,
            near: viewport_camera.near,
            far: viewport_camera.far,
        };
        let transform = crate::transform::GlobalTransform(
            glam::Mat4::look_at_rh(
                viewport_camera.position,
                viewport_camera.target,
                glam::Vec3::Y,
            )
            .inverse(),
        );
        renderer.set_camera(&camera, &transform);
        renderer.fault_injection = fault;
        renderer.update(&snapshot, 0.0);
        let result = renderer.render_scene(&snapshot);
        let (frame, _view) = match result {
            Ok(pair) => pair,
            Err(error) => {
                eprintln!("fallback validation {label}: surface error {error:?}");
                return 2;
            }
        };
        frame.present();
        let actual = (
            renderer.frame_instanced_batches,
            renderer.frame_instanced_objects,
            renderer.frame_instanced_fallback_batches,
            renderer.frame_instanced_fallback_objects,
            renderer.frame_draw_calls,
            renderer.frame_triangles,
        );
        let expected = (
            exp_batches,
            exp_objects,
            exp_fb_batches,
            exp_fb_objects,
            exp_draws,
            exp_tris,
        );
        let ok = actual == expected;
        eprintln!(
            "fallback-case={label} ok={ok} instanced_batches={} instanced_objects={} fallback_batches={} fallback_objects={} draw_calls={} triangles={}",
            actual.0, actual.1, actual.2, actual.3, actual.4, actual.5
        );
        if !ok {
            eprintln!(
                "  expected: batches={exp_batches} objects={exp_objects} fallback_batches={exp_fb_batches} fallback_objects={exp_fb_objects} draw_calls={exp_draws} triangles={exp_tris}"
            );
            failed = true;
        }
    }

    // P5.5.4: the same injected faults must fall back to exactly-once
    // individual shadow draws in the production shadow pass. The shadow
    // cache is force-invalidated (benchmark-only) so every case encodes.
    let shadow_cases: [(
        &str,
        GpuBenchScenario,
        &[Handle<MaterialAsset>],
        InstanceFaultInjection,
        u32,
        u32,
        u64,
        u32,
        u64,
        u32,
        u32,
        u32,
    ); 3] = [
        (
            "shadow-capacity",
            GpuBenchScenario::Shared100,
            &shared,
            InstanceFaultInjection::Capacity,
            0,
            0,
            0,
            1,
            100,
            100,
            100,
            100,
        ),
        (
            "shadow-chunk-plan",
            GpuBenchScenario::Shared100,
            &shared,
            InstanceFaultInjection::ChunkPlan,
            0,
            0,
            0,
            1,
            100,
            100,
            100,
            100,
        ),
        (
            "shadow-batch-key-first",
            GpuBenchScenario::Diversity1000,
            &diversity,
            InstanceFaultInjection::BatchKeyFirst,
            3,
            3,
            750,
            1,
            250,
            250,
            253,
            1000,
        ),
    ];
    for (
        label,
        scenario,
        materials,
        fault,
        exp_batches,
        exp_draws,
        exp_instances,
        exp_fb_batches,
        exp_fb_casters,
        exp_individual,
        exp_pass_draws,
        exp_casters,
    ) in shadow_cases
    {
        let (mut world, _positions) = build_benchmark_world(mesh, materials, scenario);
        let mut snapshot = RenderSnapshot::default();
        snapshot.collect_from(&mut world);
        let viewport_camera = scenario.camera();
        let camera = crate::camera::Camera3D {
            fov: viewport_camera.fov_y,
            near: viewport_camera.near,
            far: viewport_camera.far,
        };
        let transform = crate::transform::GlobalTransform(
            glam::Mat4::look_at_rh(
                viewport_camera.position,
                viewport_camera.target,
                glam::Vec3::Y,
            )
            .inverse(),
        );
        renderer.set_camera(&camera, &transform);
        renderer.fault_injection = fault;
        renderer.invalidate_shadow_for_benchmark();
        renderer.update(&snapshot, 0.0);
        let result = renderer.render_scene(&snapshot);
        let (frame, _view) = match result {
            Ok(pair) => pair,
            Err(error) => {
                eprintln!("shadow fallback validation {label}: surface error {error:?}");
                return 2;
            }
        };
        frame.present();
        let actual = (
            renderer.shadow_instanced_batches,
            renderer.shadow_instanced_draw_calls,
            renderer.shadow_instanced_instances,
            renderer.shadow_fallback_batches,
            renderer.shadow_fallback_casters,
            renderer.shadow_individual_draws,
            renderer.shadow_pass_draw_calls,
            renderer.shadow_caster_count,
        );
        let expected = (
            exp_batches,
            exp_draws,
            exp_instances,
            exp_fb_batches,
            exp_fb_casters,
            exp_individual,
            exp_pass_draws,
            exp_casters,
        );
        let ok = actual == expected;
        eprintln!(
            "shadow-fallback-case={label} ok={ok} instanced_batches={} instanced_draws={} instanced_instances={} fallback_batches={} fallback_casters={} individual_draws={} shadow_pass_draw_calls={} shadow_caster_count={}",
            actual.0, actual.1, actual.2, actual.3, actual.4, actual.5, actual.6, actual.7
        );
        if !ok {
            eprintln!("  expected: {expected:?}");
            failed = true;
        }
    }

    if failed { 1 } else { 0 }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GpuBenchPath {
    Viewport,
    Surface,
}

fn p55_opt_f64(value: Option<f64>) -> String {
    value.map_or_else(|| "null".to_string(), |v| format!("{v:.3}"))
}

fn p55_opt_u32(value: Option<u32>) -> String {
    value.map_or_else(|| "null".to_string(), |v| v.to_string())
}

fn p55_opt_u64(value: Option<u64>) -> String {
    value.map_or_else(|| "null".to_string(), |v| v.to_string())
}

fn p55_env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(default)
}

fn p55_result_summary_line(result: &GpuBenchScenarioResult) -> String {
    format!(
        "{} frames={} cpu_p50={:?} cpu_p95={:?} draws={:?} instanced_batches={:?} instanced_objects={:?} instanced_draws={:?} fallback_batches={:?} fallback_objects={:?} shadow_draws={:?} shadow_instanced_batches={:?} shadow_instanced_draws={:?} shadow_instanced_instances={:?} shadow_fallback_casters={:?} shadow_individual_draws={:?} visible={:?} culled={:?} transparent_visible={:?} transparent_sorted={:?} transparent_draws={:?} transparent_sort_p50_ms={:?} gpu_viewport_samples={} gpu_surface_samples={} gpu_shadow_samples={}",
        result.scenario,
        result.frames,
        result.cpu_p50_ms,
        result.cpu_p95_ms,
        result.median_draw_calls,
        result.median_instanced_batches,
        result.median_instanced_objects,
        result.median_instanced_draw_calls,
        result.median_instanced_fallback_batches,
        result.median_instanced_fallback_objects,
        result.median_shadow_draw_calls,
        result.median_shadow_instanced_batches,
        result.median_shadow_instanced_draw_calls,
        result.median_shadow_instanced_instances,
        result.median_shadow_fallback_casters,
        result.median_shadow_individual_draws,
        result.median_visible,
        result.median_culled,
        result.median_transparent_visible_items,
        result.median_transparent_sort_items,
        result.median_transparent_draw_calls,
        result.cpu_transparent_sort_p50_ms,
        result.gpu_viewport_samples,
        result.gpu_surface_samples,
        result.gpu_shadow_samples
    )
}

fn p55_gpu_json(
    renderer: &Renderer,
    scenario_results: &[(GpuBenchScenario, GpuBenchScenarioResult)],
    path: GpuBenchPath,
) -> String {
    let limits = wgpu::Limits::default();
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"schema_version\": 1,\n");
    match path {
        GpuBenchPath::Surface => {
            json.push_str("  \"phase\": \"P5.6.2 main-surface performance (production render_scene surface path, core 5 + 4 P5.6 blend scenarios)\",\n");
            json.push_str(&format!(
                "  \"renderer\": \"{} ({} main surface submission path)\",\n",
                if renderer.reference_individual {
                    "individual reference"
                } else {
                    "instanced P5.5.4 production"
                },
                if renderer.reference_individual {
                    "benchmark-only individual draw"
                } else {
                    "production"
                }
            ));
        }
        GpuBenchPath::Viewport => {
            json.push_str("  \"phase\": \"P5.6.2 viewport performance (offscreen render_scene_to_viewport path, all 15 scenarios incl. P5.6 blend)\",\n");
            json.push_str(&format!(
                "  \"renderer\": \"{} ({} viewport submission path)\",\n",
                if renderer.reference_individual {
                    "individual reference"
                } else {
                    "instanced P5.5.4 production"
                },
                if renderer.reference_individual {
                    "benchmark-only individual draw"
                } else {
                    "production"
                }
            ));
        }
    }
    json.push_str(&format!(
        "  \"reference_mode\": \"{}\",\n",
        if renderer.reference_individual {
            "individual"
        } else {
            "instanced"
        }
    ));
    json.push_str(&format!(
        "  \"instancing_active\": {},\n",
        renderer.instancing_active
    ));
    json.push_str(&format!(
        "  \"forced_shadow_refresh\": {},\n",
        p55_force_shadow_enabled()
    ));
    json.push_str("  \"baseline_commit\": \"master c232de219b80aa600ad92d996b52c6998644c992 + P5.6.0-P5.6.2 uncommitted on feature/p56-transparency\",\n");
    json.push_str("  \"environment\": {\n");
    let (adapter_name, adapter_backend, adapter_driver) = match &renderer.adapter_info {
        Some(info) => (
            info.name.clone(),
            format!("{:?}", info.backend),
            info.driver.clone(),
        ),
        None => (
            "unavailable via Renderer API".to_string(),
            "unavailable via Renderer API".to_string(),
            "unavailable".to_string(),
        ),
    };
    json.push_str(&format!("    \"gpu_adapter\": \"{adapter_name}\",\n"));
    json.push_str(&format!(
        "    \"gpu_adapter_backend\": \"{adapter_backend}\",\n"
    ));
    json.push_str(&format!("    \"gpu_driver\": \"{adapter_driver}\",\n"));
    let cpu = std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unavailable".into());
    json.push_str(&format!("    \"cpu\": \"{cpu}\",\n"));
    json.push_str(&format!(
        "    \"timestamp_queries_supported\": {},\n",
        renderer.gpu_timing_supported
    ));
    json.push_str("    \"resolution\": [640, 480],\n");
    match path {
        GpuBenchPath::Surface => {
            json.push_str("    \"mode\": \"production main surface path (render_scene) on hidden 640x480 winit window, frame presented without UI\",\n");
            json.push_str(&format!(
                "    \"vsync\": \"surface present mode {:?}; present excluded from CPU submit timer\",\n",
                renderer.present_mode()
            ));
        }
        GpuBenchPath::Viewport => {
            json.push_str("    \"mode\": \"offscreen viewport path (render_scene_to_viewport), no surface present\",\n");
            json.push_str("    \"vsync\": \"n/a (offscreen; no present)\",\n");
        }
    }
    json.push_str(&format!(
        "    \"build_profile\": \"{}\",\n",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    ));
    json.push_str(&format!(
        "    \"quality_preset\": \"{}\",\n",
        renderer.preset_name
    ));
    json.push_str(&format!(
        "    \"msaa_samples\": {},\n",
        renderer.msaa_samples
    ));
    json.push_str(&format!(
        "    \"device_limits_default\": {{\"max_vertex_buffer_array_stride\": {}, \"max_buffer_size\": {}, \"max_storage_buffer_binding_size\": {}}}\n",
        limits.max_vertex_buffer_array_stride,
        limits.max_buffer_size,
        limits.max_storage_buffer_binding_size
    ));
    json.push_str("  },\n");
    json.push_str("  \"methodology\": {\n");
    let warmup = p55_env_u32("P55_BENCH_WARMUP", 60);
    let frames = p55_env_u32("P55_BENCH_FRAMES", 300);
    let reps = p55_env_u32("P55_BENCH_REPS", 3);
    json.push_str(&format!("    \"warmup_frames_per_rep\": {warmup},\n"));
    json.push_str(&format!("    \"measured_frames_per_rep\": {frames},\n"));
    json.push_str(&format!("    \"repetitions\": {reps},\n"));
    json.push_str(&format!(
        "    \"chunk_boundary_override\": \"warmup={} frames={} reps={} (only if env overrides set; applies to chunk_boundary)\",\n",
        p55_env_u32("P55_CHUNK_BENCH_WARMUP", warmup),
        p55_env_u32("P55_CHUNK_BENCH_FRAMES", frames),
        p55_env_u32("P55_CHUNK_BENCH_REPS", reps)
    ));
    json.push_str(&format!(
        "    \"blend10000_override\": \"warmup={} frames={} reps={} (bounded stress default; override with P56_BLEND10000_BENCH_*)\",\n",
        p55_env_u32("P56_BLEND10000_BENCH_WARMUP", 20),
        p55_env_u32("P56_BLEND10000_BENCH_FRAMES", 100),
        p55_env_u32("P56_BLEND10000_BENCH_REPS", 1)
    ));
    json.push_str("    \"transparent_metric\": \"transparent counters describe the sorted Blend queue (visible items, items passed to sort, successful Blend individual draws); cpu_transparent_sort_* is key-prep + sort CPU time under perf_instrumentation only, separate from cpu_submit and GPU time; Blend color draws are individual sorted draws, not instanced\",\n");
    json.push_str("    \"pooling\": \"all repetitions pooled per scenario\",\n");
    json.push_str(&format!(
        "    \"shadow_refresh\": \"{}\",\n",
        if p55_force_shadow_enabled() {
            "benchmark-forced: production shadow cache invalidated before every frame (P55_FORCE_SHADOW=1); shadow pass executes every frame"
        } else {
            "production: persistent shadow map may be reused on steady frames; shadow counters/GPU samples reflect the last actual encode"
        }
    ));
    match path {
        GpuBenchPath::Surface => {
            json.push_str("    \"cpu_metric\": \"Instant around render_scene submission call only (surface present excluded)\",\n");
            json.push_str("    \"snapshot_changed\": \"update() called before every frame; static snapshot reused (steady state)\",\n");
            json.push_str("    \"gpu_metric\": \"real per-pass GPU timestamps (surface_main/shadow), async results joined by frame id; missing samples counted, never fabricated\"\n");
        }
        GpuBenchPath::Viewport => {
            json.push_str("    \"cpu_metric\": \"Instant around render_scene_to_viewport submission call only\",\n");
            json.push_str("    \"snapshot_changed\": \"true on first frame of each scenario repetition, false afterwards (steady state)\",\n");
            json.push_str("    \"gpu_metric\": \"real per-pass GPU timestamps (viewport_main/shadow), async results joined by frame id; missing samples counted, never fabricated\"\n");
        }
    }
    json.push_str("  },\n");
    json.push_str("  \"scenarios\": [\n");
    for (index, (scenario, result)) in scenario_results.iter().enumerate() {
        json.push_str("    {\n");
        json.push_str(&format!("      \"name\": \"{}\",\n", result.scenario));
        json.push_str(&format!(
            "      \"entities\": {},\n",
            scenario.entity_count()
        ));
        json.push_str(&format!("      \"frames\": {},\n", result.frames));
        json.push_str(&format!(
            "      \"cpu_submit_p50_ms\": {},\n",
            p55_opt_f64(result.cpu_p50_ms)
        ));
        json.push_str(&format!(
            "      \"cpu_submit_p95_ms\": {},\n",
            p55_opt_f64(result.cpu_p95_ms)
        ));
        json.push_str(&format!(
            "      \"median_draw_calls\": {},\n",
            p55_opt_u32(result.median_draw_calls)
        ));
        json.push_str(&format!(
            "      \"median_triangles\": {},\n",
            p55_opt_u64(result.median_triangles)
        ));
        json.push_str(&format!(
            "      \"median_visible\": {},\n",
            p55_opt_u32(result.median_visible)
        ));
        json.push_str(&format!(
            "      \"median_culled\": {},\n",
            p55_opt_u32(result.median_culled)
        ));
        json.push_str(&format!(
            "      \"median_shadow_draw_calls\": {},\n",
            p55_opt_u32(result.median_shadow_draw_calls)
        ));
        json.push_str(&format!(
            "      \"median_shadow_instanced_batches\": {},\n",
            p55_opt_u32(result.median_shadow_instanced_batches)
        ));
        json.push_str(&format!(
            "      \"median_shadow_instanced_draw_calls\": {},\n",
            p55_opt_u32(result.median_shadow_instanced_draw_calls)
        ));
        json.push_str(&format!(
            "      \"median_shadow_instanced_instances\": {},\n",
            p55_opt_u64(result.median_shadow_instanced_instances)
        ));
        json.push_str(&format!(
            "      \"median_shadow_fallback_batches\": {},\n",
            p55_opt_u32(result.median_shadow_fallback_batches)
        ));
        json.push_str(&format!(
            "      \"median_shadow_fallback_casters\": {},\n",
            p55_opt_u64(result.median_shadow_fallback_casters)
        ));
        json.push_str(&format!(
            "      \"median_shadow_individual_draws\": {},\n",
            p55_opt_u32(result.median_shadow_individual_draws)
        ));
        json.push_str(&format!(
            "      \"median_instanced_batches\": {},\n",
            p55_opt_u32(result.median_instanced_batches)
        ));
        json.push_str(&format!(
            "      \"median_instanced_objects\": {},\n",
            p55_opt_u64(result.median_instanced_objects)
        ));
        json.push_str(&format!(
            "      \"median_instanced_draw_calls\": {},\n",
            p55_opt_u32(result.median_instanced_draw_calls)
        ));
        json.push_str(&format!(
            "      \"median_instanced_chunks\": {},\n",
            p55_opt_u32(result.median_instanced_chunks)
        ));
        json.push_str(&format!(
            "      \"median_instanced_fallback_batches\": {},\n",
            p55_opt_u32(result.median_instanced_fallback_batches)
        ));
        json.push_str(&format!(
            "      \"median_instanced_fallback_objects\": {},\n",
            p55_opt_u64(result.median_instanced_fallback_objects)
        ));
        json.push_str(&p55_extra_scenario_json(result));
        json.push_str(&format!(
            "      \"gpu_viewport_main_p50_ms\": {},\n",
            p55_opt_f64(result.gpu_viewport_main_p50_ms)
        ));
        json.push_str(&format!(
            "      \"gpu_viewport_main_p95_ms\": {},\n",
            p55_opt_f64(result.gpu_viewport_main_p95_ms)
        ));
        json.push_str(&format!(
            "      \"gpu_viewport_samples\": {},\n",
            result.gpu_viewport_samples
        ));
        json.push_str(&format!(
            "      \"gpu_missing_viewport\": {},\n",
            result.gpu_missing_viewport
        ));
        json.push_str(&format!(
            "      \"gpu_surface_main_p50_ms\": {},\n",
            p55_opt_f64(result.gpu_surface_main_p50_ms)
        ));
        json.push_str(&format!(
            "      \"gpu_surface_main_p95_ms\": {},\n",
            p55_opt_f64(result.gpu_surface_main_p95_ms)
        ));
        json.push_str(&format!(
            "      \"gpu_surface_samples\": {},\n",
            result.gpu_surface_samples
        ));
        json.push_str(&format!(
            "      \"gpu_missing_surface\": {},\n",
            result.gpu_missing_surface
        ));
        json.push_str(&format!(
            "      \"gpu_shadow_p50_ms\": {},\n",
            p55_opt_f64(result.gpu_shadow_p50_ms)
        ));
        json.push_str(&format!(
            "      \"gpu_shadow_p95_ms\": {},\n",
            p55_opt_f64(result.gpu_shadow_p95_ms)
        ));
        json.push_str(&format!(
            "      \"gpu_shadow_samples\": {},\n",
            result.gpu_shadow_samples
        ));
        json.push_str(&format!(
            "      \"gpu_missing_shadow\": {}\n",
            result.gpu_missing_shadow
        ));
        json.push_str(if index + 1 < scenario_results.len() {
            "    },\n"
        } else {
            "    }\n"
        });
    }
    json.push_str("  ]\n}\n");
    json
}

/// P5.5.0 baseline entry point for the real binary (main thread — winit
/// requires EventLoop creation there, so this cannot run inside a
/// `cargo test` worker thread). Triggered by `P55_BASELINE=1` in
/// `main.rs`. Returns the process exit code: 0 on success (JSON written),
/// 2 when no GPU/window/renderer is available (honest skip, no fake data).
pub fn run_p55_baseline_cli() -> i32 {
    use crate::quality::QualityPreset;

    let event_loop = match winit::event_loop::EventLoop::new() {
        Ok(event_loop) => event_loop,
        Err(error) => {
            eprintln!("P5.5.0 baseline unavailable: event loop: {error:?}");
            return 2;
        }
    };
    let window = match event_loop
        .create_window(winit::window::WindowAttributes::default().with_visible(false))
    {
        Ok(window) => window,
        Err(error) => {
            eprintln!("P5.5.0 baseline unavailable: window: {error:?}");
            return 2;
        }
    };
    let mut renderer = match pollster::block_on(crate::renderer::Renderer::new(
        std::sync::Arc::new(window),
        QualityPreset::High,
    )) {
        Ok(renderer) => renderer,
        Err(error) => {
            eprintln!("P5.5.0 baseline unavailable: renderer: {error:?}");
            return 2;
        }
    };
    renderer.preset_name = QualityPreset::High.name().to_string();
    renderer.perf_instrumentation = true;
    let reference = p55_reference_enabled();
    renderer.reference_individual = reference;
    renderer.instancing_active = !reference;
    let mesh = renderer.cube_mesh();
    let alt_mesh = renderer.sphere_mesh();
    let shared = [renderer.cube_material()];
    let diversity = [
        renderer.cube_material(),
        renderer.red_material(),
        renderer.green_material(),
        renderer.blue_material(),
    ];
    let many = benchmark_many_materials(&mut renderer, 32);
    let blend = benchmark_blend_material(&mut renderer);
    let blend_materials = [blend];
    let opaque_blend_materials = [renderer.cube_material(), blend];
    let warmup = p55_env_u32("P55_BENCH_WARMUP", 60);
    let frames = p55_env_u32("P55_BENCH_FRAMES", 300);
    let reps = p55_env_u32("P55_BENCH_REPS", 3);
    let mut scenario_results: Vec<(GpuBenchScenario, GpuBenchScenarioResult)> = Vec::new();
    for scenario in GpuBenchScenario::ALL {
        let materials: &[Handle<MaterialAsset>] = match scenario {
            GpuBenchScenario::Diversity1000 => &diversity,
            GpuBenchScenario::ManyMaterials1000 => &many,
            GpuBenchScenario::Blend100
            | GpuBenchScenario::Blend1000
            | GpuBenchScenario::Blend10000 => &blend_materials,
            GpuBenchScenario::OpaqueBlend1000 => &opaque_blend_materials,
            _ => &shared,
        };
        scenario_results.push((
            scenario,
            run_gpu_benchmark_scenario(
                &mut renderer,
                mesh,
                alt_mesh,
                materials,
                scenario,
                warmup,
                frames,
                reps,
            ),
        ));
    }

    fn opt_f64(value: Option<f64>) -> String {
        value.map_or_else(|| "null".to_string(), |v| format!("{v:.3}"))
    }
    fn opt_u32(value: Option<u32>) -> String {
        value.map_or_else(|| "null".to_string(), |v| v.to_string())
    }
    fn opt_u64(value: Option<u64>) -> String {
        value.map_or_else(|| "null".to_string(), |v| v.to_string())
    }
    let limits = wgpu::Limits::default();
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"schema_version\": 1,\n");
    json.push_str(&format!(
        "  \"phase\": \"{} (P5.6.2 harness, same scenarios/config; all 15 scenarios incl. P5.6 blend)\",\n",
        if p55_force_shadow_enabled() {
            "P5.6.2 viewport performance, forced shadow refresh"
        } else {
            "P5.6.2 viewport performance, steady cached shadow"
        }
    ));
    json.push_str(&format!(
        "  \"renderer\": \"{} ({} submission path)\",\n",
        if reference {
            "individual reference"
        } else {
            "instanced P5.5.4 production"
        },
        if reference {
            "benchmark-only individual draw"
        } else {
            "production"
        }
    ));
    json.push_str(&format!(
        "  \"reference_mode\": \"{}\",\n",
        if reference { "individual" } else { "instanced" }
    ));
    json.push_str(&format!(
        "  \"instancing_active\": {},\n",
        renderer.instancing_active
    ));
    json.push_str(&format!(
        "  \"forced_shadow_refresh\": {},\n",
        p55_force_shadow_enabled()
    ));
    json.push_str("  \"baseline_commit\": \"master c232de219b80aa600ad92d996b52c6998644c992 + P5.6.0-P5.6.2 uncommitted on feature/p56-transparency\",\n");
    json.push_str("  \"environment\": {\n");
    // Adapter identity comes from Renderer.adapter_info (adapter.get_info()
    // at creation, P5.5.1); fall back to an explicit unavailable marker.
    let (adapter_name, adapter_backend, adapter_driver) = match &renderer.adapter_info {
        Some(info) => (
            info.name.clone(),
            format!("{:?}", info.backend),
            info.driver.clone(),
        ),
        None => (
            "unavailable via Renderer API".to_string(),
            "unavailable via Renderer API".to_string(),
            "unavailable".to_string(),
        ),
    };
    json.push_str(&format!("    \"gpu_adapter\": \"{adapter_name}\",\n"));
    json.push_str(&format!(
        "    \"gpu_adapter_backend\": \"{adapter_backend}\",\n"
    ));
    json.push_str(&format!("    \"gpu_driver\": \"{adapter_driver}\",\n"));
    json.push_str("    \"host_gpu_note\": \"RTX 5060 Ti 8 GB (host-reported)\",\n");
    let cpu = std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unavailable".into());
    json.push_str(&format!("    \"cpu\": \"{cpu}\",\n"));
    json.push_str(&format!(
        "    \"timestamp_queries_supported\": {},\n",
        renderer.gpu_timing_supported
    ));
    json.push_str("    \"resolution\": [640, 480],\n");
    json.push_str("    \"mode\": \"offscreen viewport path (render_scene_to_viewport), no surface present\",\n");
    json.push_str("    \"vsync\": \"n/a (offscreen; no present)\",\n");
    json.push_str("    \"build_profile\": \"release (P55_BASELINE=1 on release binary)\",\n");
    json.push_str(&format!(
        "    \"quality_preset\": \"{}\",\n",
        renderer.preset_name
    ));
    json.push_str(&format!(
        "    \"msaa_samples\": {},\n",
        renderer.msaa_samples
    ));
    json.push_str(&format!(
        "    \"device_limits_default\": {{\"max_vertex_buffer_array_stride\": {}, \"max_buffer_size\": {}, \"max_storage_buffer_binding_size\": {}}}\n",
        limits.max_vertex_buffer_array_stride,
        limits.max_buffer_size,
        limits.max_storage_buffer_binding_size
    ));
    json.push_str("  },\n");
    json.push_str("  \"methodology\": {\n");
    let warmup = p55_env_u32("P55_BENCH_WARMUP", 60);
    let frames = p55_env_u32("P55_BENCH_FRAMES", 300);
    let reps = p55_env_u32("P55_BENCH_REPS", 3);
    json.push_str(&format!("    \"warmup_frames_per_rep\": {warmup},\n"));
    json.push_str(&format!("    \"measured_frames_per_rep\": {frames},\n"));
    json.push_str(&format!("    \"repetitions\": {reps},\n"));
    json.push_str(&format!(
        "    \"chunk_boundary_override\": \"warmup={} frames={} reps={} (only if env overrides set; applies to chunk_boundary)\",\n",
        p55_env_u32("P55_CHUNK_BENCH_WARMUP", warmup),
        p55_env_u32("P55_CHUNK_BENCH_FRAMES", frames),
        p55_env_u32("P55_CHUNK_BENCH_REPS", reps)
    ));
    json.push_str(&format!(
        "    \"blend10000_override\": \"warmup={} frames={} reps={} (bounded stress default; override with P56_BLEND10000_BENCH_*)\",\n",
        p55_env_u32("P56_BLEND10000_BENCH_WARMUP", 20),
        p55_env_u32("P56_BLEND10000_BENCH_FRAMES", 100),
        p55_env_u32("P56_BLEND10000_BENCH_REPS", 1)
    ));
    json.push_str("    \"transparent_metric\": \"transparent counters describe the sorted Blend queue (visible items, items passed to sort, successful Blend individual draws); cpu_transparent_sort_* is key-prep + sort CPU time under perf_instrumentation only, separate from cpu_submit and GPU time; Blend color draws are individual snapshot-independent sorted draws, not instanced\",\n");
    json.push_str(&format!(
        "    \"blend10000_override\": \"warmup={} frames={} reps={} (bounded stress default; override with P56_BLEND10000_BENCH_*)\",\n",
        p55_env_u32("P56_BLEND10000_BENCH_WARMUP", 20),
        p55_env_u32("P56_BLEND10000_BENCH_FRAMES", 100),
        p55_env_u32("P56_BLEND10000_BENCH_REPS", 1)
    ));
    json.push_str("    \"transparent_metric\": \"transparent counters describe the sorted Blend queue (visible items, items passed to sort, successful Blend individual draws); cpu_transparent_sort_* is key-prep + sort CPU time under perf_instrumentation only, separate from cpu_submit and GPU time; Blend color draws are individual sorted draws, not instanced\",\n");
    json.push_str("    \"pooling\": \"all repetitions pooled per scenario\",\n");
    json.push_str(
        "    \"cpu_metric\": \"Instant around render_scene_to_viewport submission call only\",\n",
    );
    json.push_str("    \"snapshot_changed\": \"true on first frame of each scenario repetition, false afterwards (steady state)\",\n");
    json.push_str(&format!(
        "    \"shadow_note\": \"{}\",\n",
        if p55_force_shadow_enabled() {
            "Benchmark-forced refresh (P55_FORCE_SHADOW=1): production shadow cache invalidated before every frame, so the shadow pass executes every measured frame and GPU shadow timestamps are expected; this is a benchmark-only mode, production cache semantics are unchanged"
        } else {
            "Viewport path may reuse the persistent shadow map on steady frames; shadow counters and GPU shadow samples reflect the last actual encode (production behavior), missing samples are counted not fabricated"
        }
    ));
    json.push_str("    \"gpu_metric\": \"real per-pass GPU timestamps (viewport_main/shadow), async results joined by frame id; missing samples counted\"\n");
    json.push_str("  },\n");
    json.push_str("  \"scenarios\": [\n");
    for (index, (scenario, result)) in scenario_results.iter().enumerate() {
        json.push_str("    {\n");
        json.push_str(&format!("      \"name\": \"{}\",\n", result.scenario));
        json.push_str(&format!(
            "      \"entities\": {},\n",
            scenario.entity_count()
        ));
        json.push_str(&format!("      \"frames\": {},\n", result.frames));
        json.push_str(&format!(
            "      \"cpu_submit_p50_ms\": {},\n",
            opt_f64(result.cpu_p50_ms)
        ));
        json.push_str(&format!(
            "      \"cpu_submit_p95_ms\": {},\n",
            opt_f64(result.cpu_p95_ms)
        ));
        json.push_str(&format!(
            "      \"median_draw_calls\": {},\n",
            opt_u32(result.median_draw_calls)
        ));
        json.push_str(&format!(
            "      \"median_triangles\": {},\n",
            opt_u64(result.median_triangles)
        ));
        json.push_str(&format!(
            "      \"median_visible\": {},\n",
            opt_u32(result.median_visible)
        ));
        json.push_str(&format!(
            "      \"median_culled\": {},\n",
            opt_u32(result.median_culled)
        ));
        json.push_str(&format!(
            "      \"median_shadow_draw_calls\": {},\n",
            opt_u32(result.median_shadow_draw_calls)
        ));
        json.push_str(&format!(
            "      \"median_shadow_instanced_batches\": {},\n",
            opt_u32(result.median_shadow_instanced_batches)
        ));
        json.push_str(&format!(
            "      \"median_shadow_instanced_draw_calls\": {},\n",
            opt_u32(result.median_shadow_instanced_draw_calls)
        ));
        json.push_str(&format!(
            "      \"median_shadow_instanced_instances\": {},\n",
            opt_u64(result.median_shadow_instanced_instances)
        ));
        json.push_str(&format!(
            "      \"median_shadow_fallback_batches\": {},\n",
            opt_u32(result.median_shadow_fallback_batches)
        ));
        json.push_str(&format!(
            "      \"median_shadow_fallback_casters\": {},\n",
            opt_u64(result.median_shadow_fallback_casters)
        ));
        json.push_str(&format!(
            "      \"median_shadow_individual_draws\": {},\n",
            opt_u32(result.median_shadow_individual_draws)
        ));
        json.push_str(&format!(
            "      \"median_instanced_batches\": {},\n",
            opt_u32(result.median_instanced_batches)
        ));
        json.push_str(&format!(
            "      \"median_instanced_objects\": {},\n",
            opt_u64(result.median_instanced_objects)
        ));
        json.push_str(&format!(
            "      \"median_instanced_draw_calls\": {},\n",
            opt_u32(result.median_instanced_draw_calls)
        ));
        json.push_str(&format!(
            "      \"median_instanced_chunks\": {},\n",
            opt_u32(result.median_instanced_chunks)
        ));
        json.push_str(&format!(
            "      \"median_instanced_fallback_batches\": {},\n",
            opt_u32(result.median_instanced_fallback_batches)
        ));
        json.push_str(&format!(
            "      \"median_instanced_fallback_objects\": {},\n",
            opt_u64(result.median_instanced_fallback_objects)
        ));
        json.push_str(&p55_extra_scenario_json(result));
        json.push_str(&format!(
            "      \"gpu_viewport_main_p50_ms\": {},\n",
            opt_f64(result.gpu_viewport_main_p50_ms)
        ));
        json.push_str(&format!(
            "      \"gpu_viewport_main_p95_ms\": {},\n",
            opt_f64(result.gpu_viewport_main_p95_ms)
        ));
        json.push_str(&format!(
            "      \"gpu_viewport_samples\": {},\n",
            result.gpu_viewport_samples
        ));
        json.push_str(&format!(
            "      \"gpu_missing_viewport\": {},\n",
            result.gpu_missing_viewport
        ));
        json.push_str(&format!(
            "      \"gpu_shadow_p50_ms\": {},\n",
            opt_f64(result.gpu_shadow_p50_ms)
        ));
        json.push_str(&format!(
            "      \"gpu_shadow_p95_ms\": {},\n",
            opt_f64(result.gpu_shadow_p95_ms)
        ));
        json.push_str(&format!(
            "      \"gpu_shadow_samples\": {},\n",
            result.gpu_shadow_samples
        ));
        json.push_str(&format!(
            "      \"gpu_missing_shadow\": {}\n",
            result.gpu_missing_shadow
        ));
        json.push_str(if index + 1 < scenario_results.len() {
            "    },\n"
        } else {
            "    }\n"
        });
    }
    json.push_str("  ]\n}\n");

    // P55_BASELINE_OUT writes a separate provenance-tagged file. P5.5.5
    // defaults always point at NEW files; historical P5.5.0-P5.5.4 baselines
    // are never overwritten.
    let force_shadow = p55_force_shadow_enabled();
    let out_path = match std::env::var_os("P55_BASELINE_OUT") {
        Some(value) if !value.is_empty() => std::path::PathBuf::from(value),
        _ => std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
            "docs/performance/baselines/p5.6.2-viewport-{}-{}.json",
            if reference {
                "reference-individual"
            } else {
                "production"
            },
            if force_shadow {
                "forced-shadow"
            } else {
                "steady"
            }
        )),
    };
    if let Some(parent) = out_path.parent() {
        if let Err(error) = std::fs::create_dir_all(parent) {
            eprintln!(
                "P5.5.0 baseline failed: cannot create {}: {error}",
                parent.display()
            );
            return 2;
        }
    }
    if let Err(error) = std::fs::write(&out_path, &json) {
        eprintln!(
            "P5.5.0 baseline failed: cannot write {}: {error}",
            out_path.display()
        );
        return 2;
    }
    eprintln!("P5.5.0 baseline written to {}", out_path.display());
    for (_, result) in &scenario_results {
        eprintln!(
            "{} frames={} cpu_p50={:?} draws={:?} instanced_batches={:?} instanced_objects={:?} instanced_draws={:?} shadow_draws={:?} shadow_instanced_batches={:?} shadow_instanced_draws={:?} shadow_instanced_instances={:?} shadow_individual_draws={:?} visible={:?} culled={:?} gpu_viewport_samples={} gpu_shadow_samples={}",
            result.scenario,
            result.frames,
            result.cpu_p50_ms,
            result.median_draw_calls,
            result.median_instanced_batches,
            result.median_instanced_objects,
            result.median_instanced_draw_calls,
            result.median_shadow_draw_calls,
            result.median_shadow_instanced_batches,
            result.median_shadow_instanced_draw_calls,
            result.median_shadow_instanced_instances,
            result.median_shadow_individual_draws,
            result.median_visible,
            result.median_culled,
            result.gpu_viewport_samples,
            result.gpu_shadow_samples
        );
    }
    0
}

// ---------------------------------------------------------------------------
// P5.7.3 `gpu_asset_churn` benchmark (P55_BASELINE=churn)
//
// Drives the PRODUCTION lifecycle entrypoints on a real hidden-window
// Renderer: upload_mesh/upload_material/upload_texture (replace = higher
// revision upload), invalidate_asset + re-upload (production reimport), and
// unload_asset (the exact call Editor::drain_gpu_unloads_to makes per queued
// id) followed by process_gpu_cleanup(&[]) as the next-frame equivalent.
// The App/Editor queue itself is not instantiated because this harness owns
// the Renderer directly, exactly like the P5.5 surface/fallback CLIs.
// Restoration is asserted against production GpuMemorySnapshot/live totals:
// logical tracked sizes only — 'Logical tracked sizes; not physical GPU
// allocation.' CPU time is per-cycle lifecycle overhead, not FPS.
// ---------------------------------------------------------------------------

const CHURN_KIND_MESH: usize = 0;
const CHURN_KIND_TEXTURE: usize = 1;
const CHURN_KIND_MATERIAL: usize = 2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ChurnKindOps {
    upload: u32,
    replace: u32,
    reimport: u32,
    delete: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChurnOp {
    Upload,
    Replace,
    Reimport,
}

fn churn_count_op(ops: &mut [ChurnKindOps; 3], kind: usize, op: ChurnOp) {
    match op {
        ChurnOp::Upload => ops[kind].upload += 1,
        ChurnOp::Replace => ops[kind].replace += 1,
        ChurnOp::Reimport => ops[kind].reimport += 1,
    }
}

#[derive(Debug, Default)]
struct ChurnChecks {
    passed: u32,
    failed: u32,
    skipped: u32,
    failures: Vec<String>,
}

impl ChurnChecks {
    fn expect(&mut self, condition: bool, label: String) {
        if condition {
            self.passed += 1;
        } else {
            self.failed += 1;
            if self.failures.len() < 64 {
                self.failures.push(label);
            }
        }
    }

    fn expect_eq_usize(&mut self, actual: usize, expected: usize, label: &str) {
        self.expect(
            actual == expected,
            format!("{label}: expected {expected}, got {actual}"),
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChurnConfig {
    seed: u32,
    cycles: u32,
    reps: u32,
    focused: u32,
}

fn churn_config_from_env() -> ChurnConfig {
    ChurnConfig {
        seed: p55_env_u32("P55_CHURN_SEED", 0x5733),
        cycles: p55_env_u32("P55_CHURN_CYCLES", 1000).max(1),
        reps: p55_env_u32("P55_CHURN_REPS", 3).max(1),
        focused: p55_env_u32("P55_CHURN_FOCUSED", 25),
    }
}

/// Deterministic churn asset id. Two FNV-1a streams (as in
/// `derive_sub_asset_id`) over seed/rep/cycle/slot, xor-masked with a fixed
/// P5.7.3 marker so ids cannot collide with builtin ids.
fn churn_asset_id(seed: u32, rep: u32, cycle: u32, slot: u32) -> crate::asset_database::AssetId {
    const PRIME: u64 = 0x1000_0000_01b3;
    fn mix(mut hash: u64, bytes: &[u8]) -> u64 {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
        hash
    }
    let mut lo: u64 = 0xcbf2_9ce4_8422_2325;
    let mut hi: u64 = 0x9e37_79b9_7f4a_7c15;
    for value in [seed, rep, cycle, slot, 0x5057_3303_u32] {
        let bytes = value.to_le_bytes();
        lo = mix(lo, &bytes);
        hi = mix(hi, &bytes);
    }
    crate::asset_database::AssetId::from_u64_pair(hi ^ 0x5057_3300_0000_0000, lo ^ u64::from(seed))
}

fn churn_mesh_data(cycle: u32, revision: u64) -> crate::gltf_importer::MeshData {
    use crate::gltf_importer::{MeshBounds, MeshData, MeshVertex, PrimitiveType};
    let z = revision as f32 * 0.01;
    let positions = [
        [-1.0, -1.0, z],
        [1.0, -1.0, z],
        [1.0, 1.0, z],
        [-1.0, 1.0, z],
    ];
    let vertices: Vec<MeshVertex> = positions
        .iter()
        .enumerate()
        .map(|(index, position)| MeshVertex {
            position: *position,
            normal: [0.0, 0.0, 1.0],
            tex_coords: [(index % 2) as f32, (index / 2) as f32],
            tangent: [1.0, 0.0, 0.0, 1.0],
        })
        .collect();
    let points: Vec<Vec3> = positions.iter().map(|pos| Vec3::from(*pos)).collect();
    MeshData {
        vertices,
        indices: vec![0, 1, 2, 0, 2, 3],
        primitive_type: PrimitiveType::Triangles,
        bounds: MeshBounds::from_finite_points(&points).unwrap_or(MeshBounds::EMPTY),
        name: format!("churn_mesh_{cycle}_r{revision}"),
        material: None,
    }
}

fn churn_texture_data(cycle: u32, revision: u64) -> crate::gltf_importer::TextureData {
    use crate::gltf_importer::{TextureData, TextureFormat, TextureSemantic};
    let base = cycle
        .wrapping_mul(31)
        .wrapping_add((revision as u32).wrapping_mul(17));
    let data: Vec<u8> = (0..64u32)
        .map(|index| ((base.wrapping_add(index.wrapping_mul(7))) % 256) as u8)
        .collect();
    TextureData {
        name: format!("churn_texture_{cycle}_r{revision}"),
        width: 4,
        height: 4,
        format: TextureFormat::Rgba8,
        data,
        is_srgb: true,
        sampler: crate::gltf_importer::TextureSamplerSettings::default(),
        semantic: Some(TextureSemantic::Color),
    }
}

fn churn_material_data(
    tex_id: crate::asset_database::AssetId,
    cycle: u32,
    revision: u64,
) -> crate::gltf_importer::MaterialData {
    use crate::gltf_importer::{AlphaMode, MaterialData, TextureRef};
    MaterialData {
        name: format!("churn_material_{cycle}_r{revision}"),
        base_color_factor: [0.8 + 0.05 * (revision as f32 % 3.0), 0.8, 0.7, 1.0],
        metallic_factor: 0.0,
        roughness_factor: 0.8,
        base_color_texture: Some(TextureRef {
            texture_id: tex_id,
            tex_coord: 0,
        }),
        metallic_roughness_texture: None,
        normal_texture: None,
        occlusion_texture: None,
        emissive_texture: None,
        emissive_factor: [0.0; 3],
        alpha_mode: AlphaMode::Opaque,
        alpha_cutoff: 0.5,
        double_sided: false,
        normal_scale: 1.0,
        occlusion_strength: 1.0,
    }
}

/// Live-state snapshot used for restoration assertions. Cumulative counters
/// are kept for delta reporting and monotonicity only; instance-buffer
/// retained capacity/peak/reallocations are observational (no shrink
/// policy exists or is added here).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ChurnLiveSnapshot {
    ready_mesh_count: usize,
    ready_material_count: usize,
    ready_texture_count: usize,
    ready_mesh_bytes: usize,
    ready_material_bytes: usize,
    ready_texture_bytes: usize,
    stale_mesh_count: usize,
    stale_material_count: usize,
    stale_texture_count: usize,
    stale_mesh_bytes: usize,
    stale_material_bytes: usize,
    stale_texture_bytes: usize,
    ready_mesh_vertex_bytes: Option<usize>,
    ready_mesh_index_bytes: Option<usize>,
    stale_mesh_vertex_bytes: Option<usize>,
    stale_mesh_index_bytes: Option<usize>,
    pending_count: usize,
    failed_count: usize,
    unloaded_count: usize,
    entries_total: usize,
    manager_meshes: usize,
    manager_materials: usize,
    manager_textures: usize,
    pending_model_uploads: usize,
    pending_material_rebinds: usize,
    model_transforms: usize,
    resolution_cache_len: usize,
    resolution_cache_negative_len: usize,
    tombstone_count: usize,
    model_buffer_count: usize,
    model_buffer_bytes: usize,
    cum_uploaded_meshes: usize,
    cum_uploaded_materials: usize,
    cum_uploaded_textures: usize,
    cum_reimports: usize,
    cum_cache_hits: usize,
    cum_cache_misses: usize,
    cum_failures: usize,
    inst_main_active: usize,
    inst_main_capacity: usize,
    inst_main_peak_bytes: u64,
    inst_main_reallocations: u64,
    inst_viewport_active: usize,
    inst_viewport_capacity: usize,
    inst_viewport_peak_bytes: u64,
    inst_viewport_reallocations: u64,
    inst_shadow_active: usize,
    inst_shadow_capacity: usize,
    inst_shadow_peak_bytes: u64,
    inst_shadow_reallocations: u64,
}

fn capture_churn_snapshot(renderer: &Renderer) -> ChurnLiveSnapshot {
    let snap = renderer.gpu_memory_snapshot();
    let reg = snap.registry;
    ChurnLiveSnapshot {
        ready_mesh_count: reg.ready_mesh_count,
        ready_material_count: reg.ready_material_count,
        ready_texture_count: reg.ready_texture_count,
        ready_mesh_bytes: reg.ready_mesh_bytes,
        ready_material_bytes: reg.ready_material_bytes,
        ready_texture_bytes: reg.ready_texture_bytes,
        stale_mesh_count: reg.stale_mesh_count,
        stale_material_count: reg.stale_material_count,
        stale_texture_count: reg.stale_texture_count,
        stale_mesh_bytes: reg.stale_mesh_bytes,
        stale_material_bytes: reg.stale_material_bytes,
        stale_texture_bytes: reg.stale_texture_bytes,
        ready_mesh_vertex_bytes: reg.ready_mesh_vertex_bytes,
        ready_mesh_index_bytes: reg.ready_mesh_index_bytes,
        stale_mesh_vertex_bytes: reg.stale_mesh_vertex_bytes,
        stale_mesh_index_bytes: reg.stale_mesh_index_bytes,
        pending_count: reg.pending_count,
        failed_count: reg.failed_count,
        unloaded_count: reg.unloaded_count,
        entries_total: reg.ready_total_count()
            + reg.stale_total_count()
            + reg.pending_count
            + reg.failed_count
            + reg.unloaded_count,
        manager_meshes: renderer.mesh_assets.len(),
        manager_materials: renderer.material_assets.len(),
        manager_textures: renderer.texture_assets.len(),
        pending_model_uploads: renderer.pending_model_uploads.len(),
        pending_material_rebinds: renderer.pending_material_rebinds.len(),
        model_transforms: renderer.diagnostic_model_transforms_len(),
        resolution_cache_len: renderer.diagnostic_resolution_cache_len(),
        resolution_cache_negative_len: renderer.diagnostic_resolution_cache_negative_len(),
        tombstone_count: renderer.diagnostic_unloaded_tombstone_count(),
        model_buffer_count: snap.model_buffers.count,
        model_buffer_bytes: snap.model_buffers.bytes,
        cum_uploaded_meshes: snap.uploaded_meshes,
        cum_uploaded_materials: snap.uploaded_materials,
        cum_uploaded_textures: snap.uploaded_textures,
        cum_reimports: snap.reimport_count,
        cum_cache_hits: snap.cache_hits,
        cum_cache_misses: snap.cache_misses,
        cum_failures: snap.failure_count,
        inst_main_active: snap.instances.main.active_instances,
        inst_main_capacity: snap.instances.main.capacity_instances,
        inst_main_peak_bytes: snap.instances.main.peak_bytes,
        inst_main_reallocations: snap.instances.main.reallocations,
        inst_viewport_active: snap.instances.viewport.active_instances,
        inst_viewport_capacity: snap.instances.viewport.capacity_instances,
        inst_viewport_peak_bytes: snap.instances.viewport.peak_bytes,
        inst_viewport_reallocations: snap.instances.viewport.reallocations,
        inst_shadow_active: snap.instances.shadow.active_instances,
        inst_shadow_capacity: snap.instances.shadow.capacity_instances,
        inst_shadow_peak_bytes: snap.instances.shadow.peak_bytes,
        inst_shadow_reallocations: snap.instances.shadow.reallocations,
    }
}

fn churn_push_diff(diffs: &mut Vec<String>, label: &str, expected: usize, actual: usize) {
    if expected != actual {
        diffs.push(format!("{label}: expected {expected}, got {actual}"));
    }
}

fn churn_push_opt_diff(
    diffs: &mut Vec<String>,
    label: &str,
    expected: Option<usize>,
    actual: Option<usize>,
) {
    if expected != actual {
        diffs.push(format!("{label}: expected {expected:?}, got {actual:?}"));
    }
}

/// Live-field restoration diff. Cumulative counters are checked for
/// monotonicity only. Tombstones are bounded (never required to shrink,
/// they evict at the cap) and instance retained capacity is observational.
fn churn_restoration_diff(baseline: &ChurnLiveSnapshot, after: &ChurnLiveSnapshot) -> Vec<String> {
    let mut diffs = Vec::new();
    churn_push_diff(
        &mut diffs,
        "ready_mesh_count",
        baseline.ready_mesh_count,
        after.ready_mesh_count,
    );
    churn_push_diff(
        &mut diffs,
        "ready_material_count",
        baseline.ready_material_count,
        after.ready_material_count,
    );
    churn_push_diff(
        &mut diffs,
        "ready_texture_count",
        baseline.ready_texture_count,
        after.ready_texture_count,
    );
    churn_push_diff(
        &mut diffs,
        "ready_mesh_bytes",
        baseline.ready_mesh_bytes,
        after.ready_mesh_bytes,
    );
    churn_push_diff(
        &mut diffs,
        "ready_material_bytes",
        baseline.ready_material_bytes,
        after.ready_material_bytes,
    );
    churn_push_diff(
        &mut diffs,
        "ready_texture_bytes",
        baseline.ready_texture_bytes,
        after.ready_texture_bytes,
    );
    churn_push_diff(
        &mut diffs,
        "stale_mesh_count",
        baseline.stale_mesh_count,
        after.stale_mesh_count,
    );
    churn_push_diff(
        &mut diffs,
        "stale_material_count",
        baseline.stale_material_count,
        after.stale_material_count,
    );
    churn_push_diff(
        &mut diffs,
        "stale_texture_count",
        baseline.stale_texture_count,
        after.stale_texture_count,
    );
    churn_push_diff(
        &mut diffs,
        "stale_mesh_bytes",
        baseline.stale_mesh_bytes,
        after.stale_mesh_bytes,
    );
    churn_push_diff(
        &mut diffs,
        "stale_material_bytes",
        baseline.stale_material_bytes,
        after.stale_material_bytes,
    );
    churn_push_diff(
        &mut diffs,
        "stale_texture_bytes",
        baseline.stale_texture_bytes,
        after.stale_texture_bytes,
    );
    churn_push_opt_diff(
        &mut diffs,
        "ready_mesh_vertex_bytes",
        baseline.ready_mesh_vertex_bytes,
        after.ready_mesh_vertex_bytes,
    );
    churn_push_opt_diff(
        &mut diffs,
        "ready_mesh_index_bytes",
        baseline.ready_mesh_index_bytes,
        after.ready_mesh_index_bytes,
    );
    churn_push_opt_diff(
        &mut diffs,
        "stale_mesh_vertex_bytes",
        baseline.stale_mesh_vertex_bytes,
        after.stale_mesh_vertex_bytes,
    );
    churn_push_opt_diff(
        &mut diffs,
        "stale_mesh_index_bytes",
        baseline.stale_mesh_index_bytes,
        after.stale_mesh_index_bytes,
    );
    churn_push_diff(
        &mut diffs,
        "pending_count",
        baseline.pending_count,
        after.pending_count,
    );
    churn_push_diff(
        &mut diffs,
        "failed_count",
        baseline.failed_count,
        after.failed_count,
    );
    churn_push_diff(
        &mut diffs,
        "unloaded_count",
        baseline.unloaded_count,
        after.unloaded_count,
    );
    churn_push_diff(
        &mut diffs,
        "entries_total",
        baseline.entries_total,
        after.entries_total,
    );
    churn_push_diff(
        &mut diffs,
        "manager_meshes",
        baseline.manager_meshes,
        after.manager_meshes,
    );
    churn_push_diff(
        &mut diffs,
        "manager_materials",
        baseline.manager_materials,
        after.manager_materials,
    );
    churn_push_diff(
        &mut diffs,
        "manager_textures",
        baseline.manager_textures,
        after.manager_textures,
    );
    churn_push_diff(
        &mut diffs,
        "pending_model_uploads",
        baseline.pending_model_uploads,
        after.pending_model_uploads,
    );
    churn_push_diff(
        &mut diffs,
        "pending_material_rebinds",
        baseline.pending_material_rebinds,
        after.pending_material_rebinds,
    );
    churn_push_diff(
        &mut diffs,
        "model_transforms",
        baseline.model_transforms,
        after.model_transforms,
    );
    churn_push_diff(
        &mut diffs,
        "resolution_cache_len",
        baseline.resolution_cache_len,
        after.resolution_cache_len,
    );
    churn_push_diff(
        &mut diffs,
        "resolution_cache_negative_len",
        baseline.resolution_cache_negative_len,
        after.resolution_cache_negative_len,
    );
    churn_push_diff(
        &mut diffs,
        "model_buffer_count",
        baseline.model_buffer_count,
        after.model_buffer_count,
    );
    churn_push_diff(
        &mut diffs,
        "model_buffer_bytes",
        baseline.model_buffer_bytes,
        after.model_buffer_bytes,
    );
    if after.tombstone_count > crate::renderer::MAX_UNLOADED_ASSET_TOMBSTONES {
        diffs.push(format!(
            "tombstone_count: got {}, bound {}",
            after.tombstone_count,
            crate::renderer::MAX_UNLOADED_ASSET_TOMBSTONES
        ));
    }
    for (label, before_v, after_v) in [
        (
            "cum_uploaded_meshes",
            baseline.cum_uploaded_meshes,
            after.cum_uploaded_meshes,
        ),
        (
            "cum_uploaded_materials",
            baseline.cum_uploaded_materials,
            after.cum_uploaded_materials,
        ),
        (
            "cum_uploaded_textures",
            baseline.cum_uploaded_textures,
            after.cum_uploaded_textures,
        ),
        ("cum_reimports", baseline.cum_reimports, after.cum_reimports),
        (
            "cum_cache_hits",
            baseline.cum_cache_hits,
            after.cum_cache_hits,
        ),
        (
            "cum_cache_misses",
            baseline.cum_cache_misses,
            after.cum_cache_misses,
        ),
        ("cum_failures", baseline.cum_failures, after.cum_failures),
    ] {
        if after_v < before_v {
            diffs.push(format!(
                "{label}: cumulative decreased {before_v} -> {after_v}"
            ));
        }
    }
    diffs
}

fn churn_opt_usize_json(value: Option<usize>) -> String {
    value.map_or_else(|| "null".to_string(), |v| v.to_string())
}

fn churn_snapshot_json(snap: &ChurnLiveSnapshot) -> String {
    format!(
        concat!(
            "{{",
            "\"ready_mesh_count\":{},\"ready_material_count\":{},\"ready_texture_count\":{},",
            "\"ready_mesh_bytes\":{},\"ready_material_bytes\":{},\"ready_texture_bytes\":{},",
            "\"stale_mesh_count\":{},\"stale_material_count\":{},\"stale_texture_count\":{},",
            "\"stale_mesh_bytes\":{},\"stale_material_bytes\":{},\"stale_texture_bytes\":{},",
            "\"ready_mesh_vertex_bytes\":{},\"ready_mesh_index_bytes\":{},",
            "\"stale_mesh_vertex_bytes\":{},\"stale_mesh_index_bytes\":{},",
            "\"pending_count\":{},\"failed_count\":{},\"unloaded_count\":{},\"entries_total\":{},",
            "\"manager_meshes\":{},\"manager_materials\":{},\"manager_textures\":{},",
            "\"pending_model_uploads\":{},\"pending_material_rebinds\":{},\"model_transforms\":{},",
            "\"resolution_cache_len\":{},\"resolution_cache_negative_len\":{},\"tombstone_count\":{},",
            "\"model_buffer_count\":{},\"model_buffer_bytes\":{},",
            "\"cum_uploaded_meshes\":{},\"cum_uploaded_materials\":{},\"cum_uploaded_textures\":{},",
            "\"cum_reimports\":{},\"cum_cache_hits\":{},\"cum_cache_misses\":{},\"cum_failures\":{},",
            "\"instances\":{{",
            "\"main\":{{\"active_instances\":{},\"capacity_instances\":{},\"peak_bytes\":{},\"reallocations\":{}}},",
            "\"viewport\":{{\"active_instances\":{},\"capacity_instances\":{},\"peak_bytes\":{},\"reallocations\":{}}},",
            "\"shadow\":{{\"active_instances\":{},\"capacity_instances\":{},\"peak_bytes\":{},\"reallocations\":{}}}",
            "}}",
            "}}"
        ),
        snap.ready_mesh_count,
        snap.ready_material_count,
        snap.ready_texture_count,
        snap.ready_mesh_bytes,
        snap.ready_material_bytes,
        snap.ready_texture_bytes,
        snap.stale_mesh_count,
        snap.stale_material_count,
        snap.stale_texture_count,
        snap.stale_mesh_bytes,
        snap.stale_material_bytes,
        snap.stale_texture_bytes,
        churn_opt_usize_json(snap.ready_mesh_vertex_bytes),
        churn_opt_usize_json(snap.ready_mesh_index_bytes),
        churn_opt_usize_json(snap.stale_mesh_vertex_bytes),
        churn_opt_usize_json(snap.stale_mesh_index_bytes),
        snap.pending_count,
        snap.failed_count,
        snap.unloaded_count,
        snap.entries_total,
        snap.manager_meshes,
        snap.manager_materials,
        snap.manager_textures,
        snap.pending_model_uploads,
        snap.pending_material_rebinds,
        snap.model_transforms,
        snap.resolution_cache_len,
        snap.resolution_cache_negative_len,
        snap.tombstone_count,
        snap.model_buffer_count,
        snap.model_buffer_bytes,
        snap.cum_uploaded_meshes,
        snap.cum_uploaded_materials,
        snap.cum_uploaded_textures,
        snap.cum_reimports,
        snap.cum_cache_hits,
        snap.cum_cache_misses,
        snap.cum_failures,
        snap.inst_main_active,
        snap.inst_main_capacity,
        snap.inst_main_peak_bytes,
        snap.inst_main_reallocations,
        snap.inst_viewport_active,
        snap.inst_viewport_capacity,
        snap.inst_viewport_peak_bytes,
        snap.inst_viewport_reallocations,
        snap.inst_shadow_active,
        snap.inst_shadow_capacity,
        snap.inst_shadow_peak_bytes,
        snap.inst_shadow_reallocations,
    )
}

fn churn_json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out
}

/// Historical P5.5/P5.6 baseline outputs must never be overwritten by churn.
fn churn_is_historical_baseline_path(path: &std::path::Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    name.starts_with("p5.5") || name.starts_with("p5.6")
}

fn churn_percentile(times_ms: &[f64], fraction: f64) -> Option<f64> {
    if times_ms.is_empty() {
        return None;
    }
    let mut sorted = times_ms.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(crate::performance::calculate_percentile(&sorted, fraction))
}

fn churn_fmt_opt_ms(value: Option<f64>) -> String {
    value.map_or_else(|| "null".to_string(), |v| format!("{v:.3}"))
}

fn churn_registry_revision(renderer: &Renderer, id: crate::asset_database::AssetId) -> Option<u64> {
    renderer.gpu_registry.get(id).map(|entry| entry.revision)
}

fn churn_upload_mesh(
    renderer: &mut Renderer,
    checks: &mut ChurnChecks,
    ops: &mut [ChurnKindOps; 3],
    id: crate::asset_database::AssetId,
    revision: u64,
    cycle: u32,
    op: ChurnOp,
    label: &str,
) {
    churn_count_op(ops, CHURN_KIND_MESH, op);
    let data = churn_mesh_data(cycle, revision);
    let handle = renderer.upload_mesh(id, revision, &data);
    checks.expect(
        handle.asset_id() == id,
        format!(
            "{label}: upload_mesh did not register {id} (got {})",
            handle.asset_id()
        ),
    );
    checks.expect(
        renderer.gpu_registry.is_up_to_date(id, revision),
        format!("{label}: registry not Ready at rev {revision} for {id}"),
    );
    checks.expect(
        renderer.mesh_assets.get_by_asset_id(id).is_some(),
        format!("{label}: mesh manager missing {id}"),
    );
}

fn churn_upload_texture(
    renderer: &mut Renderer,
    checks: &mut ChurnChecks,
    ops: &mut [ChurnKindOps; 3],
    id: crate::asset_database::AssetId,
    revision: u64,
    cycle: u32,
    op: ChurnOp,
    label: &str,
) -> bool {
    churn_count_op(ops, CHURN_KIND_TEXTURE, op);
    let data = churn_texture_data(cycle, revision);
    match renderer.upload_texture(id, revision, &data) {
        Ok(_) => {
            checks.expect(
                renderer.gpu_registry.is_up_to_date(id, revision),
                format!("{label}: registry not Ready at rev {revision} for {id}"),
            );
            checks.expect(
                renderer.texture_assets.get_by_asset_id(id).is_some(),
                format!("{label}: texture manager missing {id}"),
            );
            true
        }
        Err(error) => {
            checks.expect(
                false,
                format!("{label}: upload_texture({id}, rev {revision}) failed: {error}"),
            );
            false
        }
    }
}

fn churn_upload_material(
    renderer: &mut Renderer,
    checks: &mut ChurnChecks,
    ops: &mut [ChurnKindOps; 3],
    id: crate::asset_database::AssetId,
    tex_id: crate::asset_database::AssetId,
    revision: u64,
    cycle: u32,
    op: ChurnOp,
    label: &str,
) {
    churn_count_op(ops, CHURN_KIND_MATERIAL, op);
    let data = churn_material_data(tex_id, cycle, revision);
    let handle = renderer.upload_material(id, revision, &data);
    checks.expect(
        handle.asset_id() == id,
        format!(
            "{label}: upload_material did not register {id} (got {})",
            handle.asset_id()
        ),
    );
    checks.expect(
        renderer.gpu_registry.is_up_to_date(id, revision),
        format!("{label}: registry not Ready at rev {revision} for {id}"),
    );
    checks.expect(
        renderer.material_assets.get_by_asset_id(id).is_some(),
        format!("{label}: material manager missing {id}"),
    );
}

fn churn_delete(
    renderer: &mut Renderer,
    ops: &mut [ChurnKindOps; 3],
    kind: usize,
    id: crate::asset_database::AssetId,
) {
    match kind {
        CHURN_KIND_MESH => ops[CHURN_KIND_MESH].delete += 1,
        CHURN_KIND_TEXTURE => ops[CHURN_KIND_TEXTURE].delete += 1,
        _ => ops[CHURN_KIND_MATERIAL].delete += 1,
    }
    renderer.unload_asset(id);
}

fn churn_expect_restored(
    renderer: &Renderer,
    checks: &mut ChurnChecks,
    baseline: &ChurnLiveSnapshot,
    label: &str,
) {
    let after = capture_churn_snapshot(renderer);
    let diffs = churn_restoration_diff(baseline, &after);
    checks.expect(
        diffs.is_empty(),
        format!("{label}: baseline restoration diff: {}", diffs.join("; ")),
    );
}

fn churn_expect_gone(
    renderer: &Renderer,
    checks: &mut ChurnChecks,
    mesh_id: Option<crate::asset_database::AssetId>,
    tex_id: Option<crate::asset_database::AssetId>,
    mat_ids: &[crate::asset_database::AssetId],
    label: &str,
) {
    if let Some(id) = mesh_id {
        checks.expect(
            renderer.mesh_assets.get_by_asset_id(id).is_none()
                && churn_registry_revision(renderer, id).is_none(),
            format!("{label}: mesh {id} still present after unload"),
        );
    }
    if let Some(id) = tex_id {
        checks.expect(
            renderer.texture_assets.get_by_asset_id(id).is_none()
                && churn_registry_revision(renderer, id).is_none(),
            format!("{label}: texture {id} still present after unload"),
        );
    }
    for id in mat_ids {
        checks.expect(
            renderer.material_assets.get_by_asset_id(*id).is_none()
                && churn_registry_revision(renderer, *id).is_none(),
            format!("{label}: material {id} still present after unload"),
        );
    }
}

fn run_churn_mixed_cycle(
    renderer: &mut Renderer,
    checks: &mut ChurnChecks,
    ops: &mut [ChurnKindOps; 3],
    seed: u32,
    rep: u32,
    cycle: u32,
    baseline: &ChurnLiveSnapshot,
) -> Result<(), String> {
    let mesh_id = churn_asset_id(seed, rep, cycle, 0);
    let tex_id = churn_asset_id(seed, rep, cycle, 1);
    let mat_a = churn_asset_id(seed, rep, cycle, 2);
    let mat_b = churn_asset_id(seed, rep, cycle, 3);
    let label = format!("mixed cycle {cycle}");
    // Upload (rev 1). Texture first so both materials bind the real texture.
    if !churn_upload_texture(
        renderer,
        checks,
        ops,
        tex_id,
        1,
        cycle,
        ChurnOp::Upload,
        &label,
    ) {
        return Err(format!("{label}: texture upload failed"));
    }
    churn_upload_material(
        renderer,
        checks,
        ops,
        mat_a,
        tex_id,
        1,
        cycle,
        ChurnOp::Upload,
        &label,
    );
    churn_upload_material(
        renderer,
        checks,
        ops,
        mat_b,
        tex_id,
        1,
        cycle,
        ChurnOp::Upload,
        &label,
    );
    churn_upload_mesh(
        renderer,
        checks,
        ops,
        mesh_id,
        1,
        cycle,
        ChurnOp::Upload,
        &label,
    );
    // Replace (rev 2) through the same production entrypoints.
    if !churn_upload_texture(
        renderer,
        checks,
        ops,
        tex_id,
        2,
        cycle,
        ChurnOp::Replace,
        &label,
    ) {
        return Err(format!("{label}: texture replacement failed"));
    }
    churn_upload_material(
        renderer,
        checks,
        ops,
        mat_a,
        tex_id,
        2,
        cycle,
        ChurnOp::Replace,
        &label,
    );
    churn_upload_material(
        renderer,
        checks,
        ops,
        mat_b,
        tex_id,
        2,
        cycle,
        ChurnOp::Replace,
        &label,
    );
    churn_upload_mesh(
        renderer,
        checks,
        ops,
        mesh_id,
        2,
        cycle,
        ChurnOp::Replace,
        &label,
    );
    for (id, kind_label) in [
        (mesh_id, "mesh"),
        (tex_id, "texture"),
        (mat_a, "material_a"),
        (mat_b, "material_b"),
    ] {
        checks.expect_eq_usize(
            churn_registry_revision(renderer, id).unwrap_or(0) as usize,
            2,
            &format!("{label}: {kind_label} revision after replace"),
        );
    }
    // Stale-revision rejection: rev 1 must be refused for every kind.
    let rejected_mesh = renderer.upload_mesh(mesh_id, 1, &churn_mesh_data(cycle, 1));
    checks.expect(
        rejected_mesh.asset_id() != mesh_id
            && churn_registry_revision(renderer, mesh_id) == Some(2),
        format!("{label}: stale mesh rev1 was not rejected"),
    );
    let rejected_mat = renderer.upload_material(mat_a, 1, &churn_material_data(tex_id, cycle, 1));
    checks.expect(
        rejected_mat.asset_id() != mat_a && churn_registry_revision(renderer, mat_a) == Some(2),
        format!("{label}: stale material rev1 was not rejected"),
    );
    let stale_tex = renderer.upload_texture(tex_id, 1, &churn_texture_data(cycle, 1));
    checks.expect(
        stale_tex.is_err() && churn_registry_revision(renderer, tex_id) == Some(2),
        format!("{label}: stale texture rev1 was not rejected with Err"),
    );
    // Reimport: production invalidate (Ready -> Stale) then re-upload rev 3.
    for id in [tex_id, mat_a, mat_b, mesh_id] {
        renderer.invalidate_asset(id);
    }
    {
        let stale = capture_churn_snapshot(renderer);
        checks.expect_eq_usize(
            stale.stale_texture_count,
            baseline.stale_texture_count + 1,
            &format!("{label}: stale texture after invalidate"),
        );
        checks.expect_eq_usize(
            stale.stale_material_count,
            baseline.stale_material_count + 2,
            &format!("{label}: stale material after invalidate"),
        );
        checks.expect_eq_usize(
            stale.stale_mesh_count,
            baseline.stale_mesh_count + 1,
            &format!("{label}: stale mesh after invalidate"),
        );
    }
    if !churn_upload_texture(
        renderer,
        checks,
        ops,
        tex_id,
        3,
        cycle,
        ChurnOp::Reimport,
        &label,
    ) {
        return Err(format!("{label}: texture reimport failed"));
    }
    churn_upload_material(
        renderer,
        checks,
        ops,
        mat_a,
        tex_id,
        3,
        cycle,
        ChurnOp::Reimport,
        &label,
    );
    churn_upload_material(
        renderer,
        checks,
        ops,
        mat_b,
        tex_id,
        3,
        cycle,
        ChurnOp::Reimport,
        &label,
    );
    churn_upload_mesh(
        renderer,
        checks,
        ops,
        mesh_id,
        3,
        cycle,
        ChurnOp::Reimport,
        &label,
    );
    {
        let ready = capture_churn_snapshot(renderer);
        checks.expect_eq_usize(
            ready.stale_texture_count,
            baseline.stale_texture_count,
            &format!("{label}: stale texture after reimport"),
        );
        checks.expect_eq_usize(
            ready.stale_material_count,
            baseline.stale_material_count,
            &format!("{label}: stale material after reimport"),
        );
        checks.expect_eq_usize(
            ready.stale_mesh_count,
            baseline.stale_mesh_count,
            &format!("{label}: stale mesh after reimport"),
        );
    }
    // Delete via the production queue-drain sequence (unload_asset per id).
    // Texture first: both dependent materials must survive on fallback views.
    churn_delete(renderer, ops, CHURN_KIND_TEXTURE, tex_id);
    checks.expect(
        renderer.material_assets.get_by_asset_id(mat_a).is_some()
            && renderer.material_assets.get_by_asset_id(mat_b).is_some(),
        format!("{label}: shared-texture delete removed dependent materials"),
    );
    churn_delete(renderer, ops, CHURN_KIND_MATERIAL, mat_a);
    churn_delete(renderer, ops, CHURN_KIND_MATERIAL, mat_b);
    churn_delete(renderer, ops, CHURN_KIND_MESH, mesh_id);
    renderer.process_gpu_cleanup(&[]);
    churn_expect_gone(
        renderer,
        checks,
        Some(mesh_id),
        Some(tex_id),
        &[mat_a, mat_b],
        &label,
    );
    churn_expect_restored(renderer, checks, baseline, &label);
    Ok(())
}

fn run_churn_focused_mesh_cycle(
    renderer: &mut Renderer,
    checks: &mut ChurnChecks,
    ops: &mut [ChurnKindOps; 3],
    seed: u32,
    rep: u32,
    cycle: u32,
    baseline: &ChurnLiveSnapshot,
) {
    let mesh_id = churn_asset_id(seed, rep, cycle, 10);
    let label = format!("focused mesh cycle {cycle}");
    churn_upload_mesh(
        renderer,
        checks,
        ops,
        mesh_id,
        1,
        cycle,
        ChurnOp::Upload,
        &label,
    );
    churn_upload_mesh(
        renderer,
        checks,
        ops,
        mesh_id,
        2,
        cycle,
        ChurnOp::Replace,
        &label,
    );
    let rejected = renderer.upload_mesh(mesh_id, 1, &churn_mesh_data(cycle, 1));
    checks.expect(
        rejected.asset_id() != mesh_id && churn_registry_revision(renderer, mesh_id) == Some(2),
        format!("{label}: stale rev1 was not rejected"),
    );
    renderer.invalidate_asset(mesh_id);
    churn_expect_pub_stale_mesh(renderer, checks, baseline, &label);
    churn_upload_mesh(
        renderer,
        checks,
        ops,
        mesh_id,
        3,
        cycle,
        ChurnOp::Reimport,
        &label,
    );
    churn_delete(renderer, ops, CHURN_KIND_MESH, mesh_id);
    renderer.process_gpu_cleanup(&[]);
    churn_expect_gone(renderer, checks, Some(mesh_id), None, &[], &label);
    churn_expect_restored(renderer, checks, baseline, &label);
}

fn churn_expect_pub_stale_mesh(
    renderer: &Renderer,
    checks: &mut ChurnChecks,
    baseline: &ChurnLiveSnapshot,
    label: &str,
) {
    let snap = capture_churn_snapshot(renderer);
    checks.expect_eq_usize(
        snap.stale_mesh_count,
        baseline.stale_mesh_count + 1,
        &format!("{label}: stale mesh after invalidate"),
    );
}

fn run_churn_focused_texture_cycle(
    renderer: &mut Renderer,
    checks: &mut ChurnChecks,
    ops: &mut [ChurnKindOps; 3],
    seed: u32,
    rep: u32,
    cycle: u32,
    baseline: &ChurnLiveSnapshot,
) -> Result<(), String> {
    let tex_id = churn_asset_id(seed, rep, cycle, 11);
    let label = format!("focused texture cycle {cycle}");
    if !churn_upload_texture(
        renderer,
        checks,
        ops,
        tex_id,
        1,
        cycle,
        ChurnOp::Upload,
        &label,
    ) {
        return Err(format!("{label}: texture upload failed"));
    }
    if !churn_upload_texture(
        renderer,
        checks,
        ops,
        tex_id,
        2,
        cycle,
        ChurnOp::Replace,
        &label,
    ) {
        return Err(format!("{label}: texture replacement failed"));
    }
    let stale = renderer.upload_texture(tex_id, 1, &churn_texture_data(cycle, 1));
    checks.expect(
        stale.is_err() && churn_registry_revision(renderer, tex_id) == Some(2),
        format!("{label}: stale rev1 was not rejected with Err"),
    );
    renderer.invalidate_asset(tex_id);
    let snap = capture_churn_snapshot(renderer);
    checks.expect_eq_usize(
        snap.stale_texture_count,
        baseline.stale_texture_count + 1,
        &format!("{label}: stale texture after invalidate"),
    );
    if !churn_upload_texture(
        renderer,
        checks,
        ops,
        tex_id,
        3,
        cycle,
        ChurnOp::Reimport,
        &label,
    ) {
        return Err(format!("{label}: texture reimport failed"));
    }
    churn_delete(renderer, ops, CHURN_KIND_TEXTURE, tex_id);
    renderer.process_gpu_cleanup(&[]);
    churn_expect_gone(renderer, checks, None, Some(tex_id), &[], &label);
    churn_expect_restored(renderer, checks, baseline, &label);
    Ok(())
}

fn run_churn_focused_material_cycle(
    renderer: &mut Renderer,
    checks: &mut ChurnChecks,
    ops: &mut [ChurnKindOps; 3],
    seed: u32,
    rep: u32,
    cycle: u32,
    baseline: &ChurnLiveSnapshot,
) -> Result<(), String> {
    let tex_id = churn_asset_id(seed, rep, cycle, 12);
    let mat_id = churn_asset_id(seed, rep, cycle, 13);
    let label = format!("focused material cycle {cycle}");
    if !churn_upload_texture(
        renderer,
        checks,
        ops,
        tex_id,
        1,
        cycle,
        ChurnOp::Upload,
        &label,
    ) {
        return Err(format!("{label}: texture upload failed"));
    }
    churn_upload_material(
        renderer,
        checks,
        ops,
        mat_id,
        tex_id,
        1,
        cycle,
        ChurnOp::Upload,
        &label,
    );
    if !churn_upload_texture(
        renderer,
        checks,
        ops,
        tex_id,
        2,
        cycle,
        ChurnOp::Replace,
        &label,
    ) {
        return Err(format!("{label}: texture replacement failed"));
    }
    churn_upload_material(
        renderer,
        checks,
        ops,
        mat_id,
        tex_id,
        2,
        cycle,
        ChurnOp::Replace,
        &label,
    );
    renderer.invalidate_asset(tex_id);
    renderer.invalidate_asset(mat_id);
    if !churn_upload_texture(
        renderer,
        checks,
        ops,
        tex_id,
        3,
        cycle,
        ChurnOp::Reimport,
        &label,
    ) {
        return Err(format!("{label}: texture reimport failed"));
    }
    churn_upload_material(
        renderer,
        checks,
        ops,
        mat_id,
        tex_id,
        3,
        cycle,
        ChurnOp::Reimport,
        &label,
    );
    churn_delete(renderer, ops, CHURN_KIND_TEXTURE, tex_id);
    checks.expect(
        renderer.material_assets.get_by_asset_id(mat_id).is_some(),
        format!("{label}: texture delete removed dependent material"),
    );
    churn_delete(renderer, ops, CHURN_KIND_MATERIAL, mat_id);
    renderer.process_gpu_cleanup(&[]);
    churn_expect_gone(renderer, checks, None, Some(tex_id), &[mat_id], &label);
    churn_expect_restored(renderer, checks, baseline, &label);
    Ok(())
}

struct ChurnRepRecord {
    rep: u32,
    ops: [ChurnKindOps; 3],
    mixed_cpu_p50_ms: Option<f64>,
    mixed_cpu_p95_ms: Option<f64>,
    focused_cpu_p50_ms: Option<f64>,
    focused_cpu_p95_ms: Option<f64>,
    checks_passed_delta: u32,
    checks_failed_delta: u32,
    restoration_ok: bool,
    diffs: Vec<String>,
    before: ChurnLiveSnapshot,
    after: ChurnLiveSnapshot,
}

/// P5.7.3 GPU asset churn CLI (`P55_BASELINE=churn`). Returns 0 only when a
/// real adapter-backed Renderer ran every check and every rep restored the
/// live baseline exactly; returns 2 otherwise (including no adapter).
pub fn run_p55_churn_cli() -> i32 {
    let _ = tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_target(false)
        .try_init();
    let config = churn_config_from_env();
    let (_event_loop, _window, mut renderer) = match create_p55_hidden_renderer() {
        Ok(context) => context,
        Err(error) => {
            eprintln!(
                "[gpu-churn] status=FAILED adapter=unavailable checks passed=0 failed=0 skipped=1 error={error}"
            );
            eprintln!("P5.7.3 gpu_asset_churn unavailable: {error}");
            return 2;
        }
    };
    let adapter_line = match &renderer.adapter_info {
        Some(info) => format!(
            "adapter=\"{}\" backend={:?} device_type={:?} vendor=0x{:x} device=0x{:x}",
            churn_json_escape(&info.name),
            info.backend,
            info.device_type,
            info.vendor,
            info.device
        ),
        None => "adapter=unavailable backend=unavailable device_type=unavailable vendor=unavailable device=unavailable".to_string(),
    };
    let mut checks = ChurnChecks::default();
    let global_baseline = capture_churn_snapshot(&renderer);
    let mut rep_records: Vec<ChurnRepRecord> = Vec::new();
    let mut hard_error: Option<String> = None;

    for rep in 0..config.reps {
        if hard_error.is_some() {
            break;
        }
        let before = capture_churn_snapshot(&renderer);
        let start_diffs = churn_restoration_diff(&global_baseline, &before);
        checks.expect(
            start_diffs.is_empty(),
            format!(
                "rep {rep} start state differs from startup baseline: {}",
                start_diffs.join("; ")
            ),
        );
        let passed_start = checks.passed;
        let failed_start = checks.failed;
        let mut ops: [ChurnKindOps; 3] = [ChurnKindOps::default(); 3];
        let mut mixed_times: Vec<f64> = Vec::new();
        let mut focused_times: Vec<f64> = Vec::new();

        for cycle in 0..config.focused {
            let started = Instant::now();
            run_churn_focused_mesh_cycle(
                &mut renderer,
                &mut checks,
                &mut ops,
                config.seed,
                rep,
                cycle,
                &global_baseline,
            );
            focused_times.push(started.elapsed().as_secs_f64() * 1000.0);
            let started = Instant::now();
            match run_churn_focused_texture_cycle(
                &mut renderer,
                &mut checks,
                &mut ops,
                config.seed,
                rep,
                cycle,
                &global_baseline,
            ) {
                Ok(()) => {}
                Err(error) => {
                    hard_error = Some(error);
                    break;
                }
            }
            focused_times.push(started.elapsed().as_secs_f64() * 1000.0);
            let started = Instant::now();
            match run_churn_focused_material_cycle(
                &mut renderer,
                &mut checks,
                &mut ops,
                config.seed,
                rep,
                cycle,
                &global_baseline,
            ) {
                Ok(()) => {}
                Err(error) => {
                    hard_error = Some(error);
                    break;
                }
            }
            focused_times.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        if hard_error.is_none() {
            for cycle in 0..config.cycles {
                let started = Instant::now();
                match run_churn_mixed_cycle(
                    &mut renderer,
                    &mut checks,
                    &mut ops,
                    config.seed,
                    rep,
                    cycle,
                    &global_baseline,
                ) {
                    Ok(()) => mixed_times.push(started.elapsed().as_secs_f64() * 1000.0),
                    Err(error) => {
                        hard_error = Some(error);
                        break;
                    }
                }
            }
        }
        let after = capture_churn_snapshot(&renderer);
        let diffs = churn_restoration_diff(&global_baseline, &after);
        let restoration_ok = diffs.is_empty();
        checks.expect(
            restoration_ok,
            format!(
                "rep {rep} end state differs from startup baseline: {}",
                diffs.join("; ")
            ),
        );
        rep_records.push(ChurnRepRecord {
            rep,
            ops,
            mixed_cpu_p50_ms: churn_percentile(&mixed_times, 0.50),
            mixed_cpu_p95_ms: churn_percentile(&mixed_times, 0.95),
            focused_cpu_p50_ms: churn_percentile(&focused_times, 0.50),
            focused_cpu_p95_ms: churn_percentile(&focused_times, 0.95),
            checks_passed_delta: checks.passed - passed_start,
            checks_failed_delta: checks.failed - failed_start,
            restoration_ok,
            diffs,
            before,
            after,
        });
        if checks.failed > 0 && failed_start == 0 {
            // Recorded check failures already fail the run; stop here rather
            // than cascading further reps on a polluted lifecycle state.
            if hard_error.is_none() && rep + 1 < config.reps {
                hard_error = Some(format!(
                    "rep {rep} recorded failed checks; aborting remaining reps"
                ));
            }
        }
    }

    let all_restored = rep_records.iter().all(|record| record.restoration_ok)
        && rep_records.len() == config.reps as usize;
    let success = checks.failed == 0 && checks.skipped == 0 && all_restored && hard_error.is_none();

    let (adapter_name, adapter_backend, adapter_type, adapter_vendor, adapter_device) =
        match &renderer.adapter_info {
            Some(info) => (
                churn_json_escape(&info.name),
                format!("{:?}", info.backend),
                format!("{:?}", info.device_type),
                format!("0x{:x}", info.vendor),
                format!("0x{:x}", info.device),
            ),
            None => (
                "unavailable".to_string(),
                "unavailable".to_string(),
                "unavailable".to_string(),
                "unavailable".to_string(),
                "unavailable".to_string(),
            ),
        };
    let cpu_name =
        std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unavailable".to_string());
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!(
        "\"schema_version\":1,\"benchmark\":\"gpu_asset_churn\",\"phase\":\"P5.7.3\",\
         \"terminology\":\"Logical tracked sizes; not physical GPU allocation.\",\
         \"build_profile\":\"{}\",\"cpu\":\"{}\",\n",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        churn_json_escape(&cpu_name)
    ));
    json.push_str(&format!(
        "\"adapter\":{{\"name\":\"{adapter_name}\",\"backend\":\"{adapter_backend}\",\"device_type\":\"{adapter_type}\",\"vendor\":\"{adapter_vendor}\",\"device\":\"{adapter_device}\"}},\n"
    ));
    json.push_str(&format!(
        "\"settings\":{{\"seed\":{},\"cycles\":{},\"reps\":{},\"focused_per_kind_per_rep\":{},\"shared_texture_materials\":2,\"fixture\":{{\"mesh_vertices\":4,\"mesh_indices\":6,\"texture\":[4,4,\"Rgba8\"]}}}},\n",
        config.seed, config.cycles, config.reps, config.focused
    ));
    json.push_str(&format!(
        "\"methodology\":{{\"delete_path\":\"queue ids drained via Renderer::unload_asset (same call Editor::drain_gpu_unloads_to makes) then process_gpu_cleanup next-frame equivalent; App/Editor queue not instantiated (harness owns Renderer directly, as P5.5 CLIs)\",\"cpu_metric\":\"per-cycle Instant around production lifecycle calls; lifecycle overhead, not FPS or GPU frame performance\",\"restoration\":\"live Registry/manager/pending/resolution-cache/model-buffer fields must equal the startup baseline exactly; cumulative counters monotonic; tombstones bounded at 4096 and excluded from equality\"}},\n",
    ));
    json.push_str(&format!(
        "\"checks\":{{\"passed\":{},\"failed\":{},\"skipped\":{}}},\"restoration_ok\":{},\n",
        checks.passed, checks.failed, checks.skipped, all_restored
    ));
    if let Some(error) = &hard_error {
        json.push_str(&format!(
            "\"hard_error\":\"{}\",\n",
            churn_json_escape(error)
        ));
    }
    json.push_str(&format!(
        "\"baseline_snapshot\":{},\n",
        churn_snapshot_json(&global_baseline)
    ));
    json.push_str("\"reps\":[");
    for (index, record) in rep_records.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let deltas = format!(
            "\"cum_uploaded_meshes_delta\":{},\"cum_uploaded_materials_delta\":{},\"cum_uploaded_textures_delta\":{},\"cum_reimports_delta\":{},\"cum_cache_hits_delta\":{},\"cum_cache_misses_delta\":{},\"cum_failures_delta\":{}",
            record
                .after
                .cum_uploaded_meshes
                .saturating_sub(record.before.cum_uploaded_meshes),
            record
                .after
                .cum_uploaded_materials
                .saturating_sub(record.before.cum_uploaded_materials),
            record
                .after
                .cum_uploaded_textures
                .saturating_sub(record.before.cum_uploaded_textures),
            record
                .after
                .cum_reimports
                .saturating_sub(record.before.cum_reimports),
            record
                .after
                .cum_cache_hits
                .saturating_sub(record.before.cum_cache_hits),
            record
                .after
                .cum_cache_misses
                .saturating_sub(record.before.cum_cache_misses),
            record
                .after
                .cum_failures
                .saturating_sub(record.before.cum_failures),
        );
        json.push_str(&format!(
            concat!(
                "{{\"rep\":{},\"ops\":{{",
                "\"mesh\":{{\"upload\":{},\"replace\":{},\"reimport\":{},\"delete\":{}}},",
                "\"texture\":{{\"upload\":{},\"replace\":{},\"reimport\":{},\"delete\":{}}},",
                "\"material\":{{\"upload\":{},\"replace\":{},\"reimport\":{},\"delete\":{}}}}},",
                "\"cpu_ms\":{{\"mixed_p50\":{},\"mixed_p95\":{},\"focused_p50\":{},\"focused_p95\":{}}},",
                "\"checks_delta\":{{\"passed\":{},\"failed\":{}}},\"restoration_ok\":{},\"diffs\":[{}],",
                "\"cumulative_deltas\":{{{}}},\"before\":{},\"after\":{}}}"
            ),
            record.rep,
            record.ops[CHURN_KIND_MESH].upload,
            record.ops[CHURN_KIND_MESH].replace,
            record.ops[CHURN_KIND_MESH].reimport,
            record.ops[CHURN_KIND_MESH].delete,
            record.ops[CHURN_KIND_TEXTURE].upload,
            record.ops[CHURN_KIND_TEXTURE].replace,
            record.ops[CHURN_KIND_TEXTURE].reimport,
            record.ops[CHURN_KIND_TEXTURE].delete,
            record.ops[CHURN_KIND_MATERIAL].upload,
            record.ops[CHURN_KIND_MATERIAL].replace,
            record.ops[CHURN_KIND_MATERIAL].reimport,
            record.ops[CHURN_KIND_MATERIAL].delete,
            churn_fmt_opt_ms(record.mixed_cpu_p50_ms),
            churn_fmt_opt_ms(record.mixed_cpu_p95_ms),
            churn_fmt_opt_ms(record.focused_cpu_p50_ms),
            churn_fmt_opt_ms(record.focused_cpu_p95_ms),
            record.checks_passed_delta,
            record.checks_failed_delta,
            record.restoration_ok,
            record.diffs.iter().map(|d| format!("\"{}\"", churn_json_escape(d))).collect::<Vec<_>>().join(","),
            deltas,
            churn_snapshot_json(&record.before),
            churn_snapshot_json(&record.after),
        ));
    }
    json.push_str("],\n");
    json.push_str("\"limitations\":[\"Logical tracked sizes; not physical GPU allocation.\",\"Delete uses the Renderer::unload_asset drain-equivalent sequence; the Editor pending_gpu_unloads queue and App frame loop are not instantiated in this benchmark harness.\",\"The unloaded tombstone set is bounded (4096) and intentionally accumulates/evicts; it is bound-checked but excluded from equality restoration.\",\"Instance-buffer retained capacity and peak are observational; no shrink/hysteresis policy is implemented or exercised.\",\"CPU per-cycle time is lifecycle overhead (upload/replace/reimport/unload), never FPS or GPU frame performance.\",\"Single-run CPU timings are not a P5.6 regression claim; P5.6 scenarios and baselines are unchanged.\"]\n");
    json.push_str("}\n");

    let out_path = match std::env::var_os("P55_BASELINE_OUT") {
        Some(value) if !value.is_empty() => std::path::PathBuf::from(value),
        _ => std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("docs/performance/baselines/p5.7.3-gpu-asset-churn.json"),
    };
    eprintln!(
        "[gpu-churn] {} checks passed={} failed={} skipped={} restoration={} {}",
        if success {
            "status=OK"
        } else {
            "status=FAILED"
        },
        checks.passed,
        checks.failed,
        checks.skipped,
        if all_restored { "OK" } else { "FAILED" },
        adapter_line
    );
    for failure in &checks.failures {
        eprintln!("[gpu-churn] check-failed: {failure}");
    }
    if let Some(error) = &hard_error {
        eprintln!("[gpu-churn] hard-error: {error}");
    }
    if churn_is_historical_baseline_path(&out_path) {
        eprintln!(
            "[gpu-churn] refusing to write into historical baseline path {}",
            out_path.display()
        );
        return 2;
    }
    if let Some(parent) = out_path.parent() {
        if let Err(error) = std::fs::create_dir_all(parent) {
            eprintln!("[gpu-churn] cannot create {}: {error}", parent.display());
            return 2;
        }
    }
    if let Err(error) = std::fs::write(&out_path, &json) {
        eprintln!("[gpu-churn] cannot write {}: {error}", out_path.display());
        return 2;
    }
    eprintln!("[gpu-churn] written to {}", out_path.display());
    if success { 0 } else { 2 }
}

// ---------------------------------------------------------------------------
// P5.7.3 `instance_ramp_down` observational benchmark (P55_BASELINE=ramp-down)
//
// One Renderer per repetition drives the real production paths for every
// stage: render_scene_to_viewport (Viewport), render_scene + present (Main
// Surface); both encode the production shadow pass when stale (Shadow).
// Statistics come only from Renderer::instance_buffer_report(). No
// allocation-policy change of any kind: capacity retention after ramp-down
// is recorded as observed, never corrected.
// ---------------------------------------------------------------------------

pub const RAMP_STAGES: [usize; 7] = [0, 100, 1000, 10000, 1000, 100, 0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RampConfig {
    seed: u32,
    reps: u32,
    warmup: u32,
    frames: u32,
}

fn ramp_config_from_env() -> RampConfig {
    RampConfig {
        seed: p55_env_u32("P55_RAMP_SEED", 0x5733),
        reps: p55_env_u32("P55_RAMP_REPS", 3).max(1),
        warmup: p55_env_u32("P55_RAMP_WARMUP", 10),
        frames: p55_env_u32("P55_RAMP_FRAMES", 30).max(1),
    }
}

fn ramp_scenario_for_target(target: usize) -> GpuBenchScenario {
    match target {
        0 | 100 => GpuBenchScenario::Shared100,
        1000 => GpuBenchScenario::Shared1000,
        _ => GpuBenchScenario::Shared10000,
    }
}

/// Per-stage reallocations delta (computed from the cumulative production
/// counters of consecutive stages; monotonicity is checked separately).
fn ramp_realloc_delta(previous_cumulative: u64, current_cumulative: u64) -> u64 {
    current_cumulative.saturating_sub(previous_cumulative)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RampStageRecord {
    target: usize,
    entities: usize,
    main_processed: usize,
    viewport_processed: usize,
    shadow_casters: usize,
    main: crate::renderer::InstanceBufferStats,
    viewport: crate::renderer::InstanceBufferStats,
    shadow: crate::renderer::InstanceBufferStats,
    main_realloc_delta: u64,
    viewport_realloc_delta: u64,
    shadow_realloc_delta: u64,
}

/// Peak bytes are lifetime maxima in production stats: they must never
/// decrease across a ramp (including ramp-down). No shrink is required
/// or asserted for capacity.
fn ramp_peak_preserved(records: &[RampStageRecord]) -> bool {
    records.windows(2).all(|pair| {
        let (prev, cur) = (&pair[0], &pair[1]);
        cur.main.peak_bytes >= prev.main.peak_bytes
            && cur.viewport.peak_bytes >= prev.viewport.peak_bytes
            && cur.shadow.peak_bytes >= prev.shadow.peak_bytes
    })
}

fn ramp_active_matches_baseline(
    baseline: &crate::renderer::InstanceBufferReport,
    final_report: &crate::renderer::InstanceBufferReport,
) -> bool {
    final_report.main.active_instances == baseline.main.active_instances
        && final_report.viewport.active_instances == baseline.viewport.active_instances
        && final_report.shadow.active_instances == baseline.shadow.active_instances
}

/// Aggregate (min, max) capacity bytes per buffer across repetitions for
/// one stage index. Pure reporting; no allocator expectations encoded.
fn ramp_aggregate_capacity_range(
    reps: &[Vec<RampStageRecord>],
    stage_index: usize,
) -> Option<(u64, u64, u64, u64, u64, u64)> {
    let mut values: Vec<(u64, u64, u64)> = Vec::new();
    for rep in reps {
        if let Some(record) = rep.get(stage_index) {
            values.push((
                record.main.capacity_bytes,
                record.viewport.capacity_bytes,
                record.shadow.capacity_bytes,
            ));
        }
    }
    if values.is_empty() {
        return None;
    }
    let min3 = |index: usize| {
        values
            .iter()
            .map(|v| match index {
                0 => v.0,
                1 => v.1,
                _ => v.2,
            })
            .min()
            .unwrap_or(0)
    };
    let max3 = |index: usize| {
        values
            .iter()
            .map(|v| match index {
                0 => v.0,
                1 => v.1,
                _ => v.2,
            })
            .max()
            .unwrap_or(0)
    };
    Some((min3(0), max3(0), min3(1), max3(1), min3(2), max3(2)))
}

fn ramp_stats_json(stats: &crate::renderer::InstanceBufferStats, realloc_delta: u64) -> String {
    format!(
        "{{\"active_instances\":{},\"active_bytes\":{},\"capacity_instances\":{},\"capacity_bytes\":{},\"peak_bytes\":{},\"reallocations\":{},\"realloc_delta\":{}}}",
        stats.active_instances,
        stats.active_bytes,
        stats.capacity_instances,
        stats.capacity_bytes,
        stats.peak_bytes,
        stats.reallocations,
        realloc_delta
    )
}

fn ramp_stage_json(record: &RampStageRecord) -> String {
    format!(
        "{{\"target\":{},\"entities\":{},\"processed\":{{\"main\":{},\"viewport\":{},\"shadow_casters\":{}}},\"main\":{},\"viewport\":{},\"shadow\":{}}}",
        record.target,
        record.entities,
        record.main_processed,
        record.viewport_processed,
        record.shadow_casters,
        ramp_stats_json(&record.main, record.main_realloc_delta),
        ramp_stats_json(&record.viewport, record.viewport_realloc_delta),
        ramp_stats_json(&record.shadow, record.shadow_realloc_delta),
    )
}

fn ramp_report_json(stats: &crate::renderer::InstanceBufferReport) -> String {
    format!(
        "{{\"main\":{},\"viewport\":{},\"shadow\":{}}}",
        ramp_stats_json(&stats.main, 0),
        ramp_stats_json(&stats.viewport, 0),
        ramp_stats_json(&stats.shadow, 0),
    )
}

/// P5.7.3 instance ramp-down CLI (`P55_BASELINE=ramp-down`). Observational
/// only. Returns 0 only when a real adapter-backed Renderer executed every
/// stage check and every repetition's final active state returned to its
/// initial baseline; returns 2 otherwise (including no adapter).
pub fn run_p55_ramp_down_cli() -> i32 {
    let _ = tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_target(false)
        .try_init();
    let config = ramp_config_from_env();
    let mut checks = ChurnChecks::default();
    let mut rep_records: Vec<Vec<RampStageRecord>> = Vec::new();
    let mut rep_baselines: Vec<crate::renderer::InstanceBufferReport> = Vec::new();
    let mut rep_final_matches: Vec<bool> = Vec::new();
    let mut adapter_line = "adapter=unavailable".to_string();
    let mut adapter_fields: Option<(String, String, String, String, String)> = None;
    let mut hard_error: Option<String> = None;

    // winit permits one EventLoop per process (a second creation fails with
    // RecreationAttempt), so the hidden window is created once and each rep
    // builds a fresh production Renderer from it.
    let (_event_loop, window) = match create_p55_hidden_window() {
        Ok(context) => context,
        Err(error) => {
            checks.skipped += 1;
            eprintln!(
                "[ramp-down] status=FAILED adapter=unavailable checks passed={} failed={} skipped={} error={error}",
                checks.passed, checks.failed, checks.skipped
            );
            eprintln!("P5.7.3 instance_ramp_down unavailable: {error}");
            return 2;
        }
    };

    for rep in 0..config.reps {
        let mut renderer = match pollster::block_on(Renderer::new(
            std::sync::Arc::clone(&window),
            crate::quality::QualityPreset::High,
        )) {
            Ok(renderer) => renderer,
            Err(error) => {
                checks.skipped += 1;
                hard_error = Some(format!("rep {rep} renderer creation failed: {error:?}"));
                break;
            }
        };
        if let Some(info) = &renderer.adapter_info {
            adapter_line = format!(
                "adapter=\"{}\" backend={:?} device_type={:?} vendor=0x{:x} device=0x{:x}",
                churn_json_escape(&info.name),
                info.backend,
                info.device_type,
                info.vendor,
                info.device
            );
            adapter_fields = Some((
                churn_json_escape(&info.name),
                format!("{:?}", info.backend),
                format!("{:?}", info.device_type),
                format!("0x{:x}", info.vendor),
                format!("0x{:x}", info.device),
            ));
        }
        let mesh = renderer.cube_mesh();
        let materials = [renderer.cube_material()];
        let baseline_report = renderer.instance_buffer_report();
        rep_baselines.push(baseline_report);
        let mut previous_reallocs = (
            baseline_report.main.reallocations,
            baseline_report.viewport.reallocations,
            baseline_report.shadow.reallocations,
        );
        let mut records: Vec<RampStageRecord> = Vec::new();

        for &target in &RAMP_STAGES {
            if hard_error.is_some() {
                break;
            }
            let scenario = ramp_scenario_for_target(target);
            let viewport_camera = scenario.camera();
            let camera = crate::camera::Camera3D {
                fov: viewport_camera.fov_y,
                near: viewport_camera.near,
                far: viewport_camera.far,
            };
            let camera_transform = crate::transform::GlobalTransform(
                glam::Mat4::look_at_rh(
                    viewport_camera.position,
                    viewport_camera.target,
                    glam::Vec3::Y,
                )
                .inverse(),
            );
            let (mut world, _positions) = if target == 0 {
                (World::new(), Vec::new())
            } else {
                build_benchmark_world(mesh, &materials, scenario)
            };
            let entities = world
                .query::<&crate::renderer::Renderable>()
                .iter(&world)
                .count();
            let mut snapshot = RenderSnapshot::default();
            snapshot.collect_from(&mut world);
            renderer.set_camera(&camera, &camera_transform);

            let mut main_processed = 0usize;
            let mut viewport_processed = 0usize;
            let mut shadow_casters = 0usize;
            let mut viewport_stats = renderer.instance_buffer_report().viewport;
            let mut stage_error: Option<String> = None;
            for frame in 0..(config.warmup + config.frames) {
                renderer.update(&snapshot, 0.0);
                let _ = renderer.render_scene_to_viewport(
                    &snapshot,
                    640,
                    480,
                    &viewport_camera,
                    frame == 0,
                );
                viewport_processed = renderer.viewport_visible as usize;
                // Capture viewport stats before the main render: production
                // per-frame reset zeroes viewport/main active counters.
                viewport_stats = renderer.instance_buffer_report().viewport;
                match renderer.render_scene(&snapshot) {
                    Ok((surface_frame, _view)) => {
                        surface_frame.present();
                    }
                    Err(error) => {
                        stage_error = Some(format!(
                            "rep {rep} target {target} main surface render failed: {error:?}"
                        ));
                        break;
                    }
                }
                main_processed = renderer.frame_visible as usize;
                shadow_casters = renderer.shadow_caster_count as usize;
            }
            if let Some(error) = stage_error {
                hard_error = Some(error);
                break;
            }
            let report = renderer.instance_buffer_report();
            let record = RampStageRecord {
                target,
                entities,
                main_processed,
                viewport_processed,
                shadow_casters,
                main: report.main,
                viewport: viewport_stats,
                shadow: report.shadow,
                main_realloc_delta: ramp_realloc_delta(
                    previous_reallocs.0,
                    report.main.reallocations,
                ),
                viewport_realloc_delta: ramp_realloc_delta(
                    previous_reallocs.1,
                    viewport_stats.reallocations,
                ),
                shadow_realloc_delta: ramp_realloc_delta(
                    previous_reallocs.2,
                    report.shadow.reallocations,
                ),
            };
            previous_reallocs = (
                report.main.reallocations,
                viewport_stats.reallocations,
                report.shadow.reallocations,
            );
            let label = format!("rep {rep} target {target}");
            checks.expect_eq_usize(entities, target, &format!("{label}: world entities"));
            if target > 0 {
                checks.expect_eq_usize(main_processed, target, &format!("{label}: main processed"));
                checks.expect_eq_usize(
                    viewport_processed,
                    target,
                    &format!("{label}: viewport processed"),
                );
                checks.expect_eq_usize(shadow_casters, target, &format!("{label}: shadow casters"));
            } else {
                checks.expect_eq_usize(
                    main_processed,
                    0,
                    &format!("{label}: main processed at zero stage"),
                );
                checks.expect_eq_usize(
                    viewport_processed,
                    0,
                    &format!("{label}: viewport processed at zero stage"),
                );
                checks.expect_eq_usize(
                    shadow_casters,
                    0,
                    &format!("{label}: shadow casters at zero stage"),
                );
            }
            if let Some(prev) = records.last() {
                checks.expect(
                    record.main.peak_bytes >= prev.main.peak_bytes,
                    format!("{label}: main peak decreased"),
                );
                checks.expect(
                    record.viewport.peak_bytes >= prev.viewport.peak_bytes,
                    format!("{label}: viewport peak decreased"),
                );
                checks.expect(
                    record.shadow.peak_bytes >= prev.shadow.peak_bytes,
                    format!("{label}: shadow peak decreased"),
                );
                checks.expect(
                    record.main.reallocations >= prev.main.reallocations
                        && record.viewport.reallocations >= prev.viewport.reallocations
                        && record.shadow.reallocations >= prev.shadow.reallocations,
                    format!("{label}: cumulative reallocations decreased"),
                );
            }
            records.push(record);
        }

        let final_matches = records.last().is_some_and(|last| {
            let final_report = crate::renderer::InstanceBufferReport {
                main: last.main,
                viewport: last.viewport,
                shadow: last.shadow,
                bytes_written_last_frame: 0,
            };
            ramp_active_matches_baseline(&baseline_report, &final_report)
        });
        rep_final_matches.push(final_matches);
        checks.expect(
            final_matches,
            format!("rep {rep}: final active instances do not match initial baseline"),
        );
        checks.expect(
            ramp_peak_preserved(&records),
            format!("rep {rep}: peak bytes were not preserved across ramp-down"),
        );
        rep_records.push(records);
        if checks.failed > 0 {
            hard_error = hard_error.or_else(|| {
                Some(format!(
                    "rep {rep} recorded failed checks; aborting remaining reps"
                ))
            });
            break;
        }
    }

    let all_baseline_ok = rep_final_matches.len() == config.reps as usize
        && rep_final_matches.iter().all(|matches| *matches);
    let success = checks.failed == 0
        && checks.skipped == 0
        && all_baseline_ok
        && rep_records.len() == config.reps as usize
        && rep_records
            .iter()
            .all(|records| records.len() == RAMP_STAGES.len())
        && hard_error.is_none();

    let (adapter_name, adapter_backend, adapter_type, adapter_vendor, adapter_device) =
        match &adapter_fields {
            Some(values) => values.clone(),
            None => (
                "unavailable".to_string(),
                "unavailable".to_string(),
                "unavailable".to_string(),
                "unavailable".to_string(),
                "unavailable".to_string(),
            ),
        };
    let cpu_name =
        std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unavailable".to_string());
    let timestamp_unix_seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!(
        "\"schema_version\":1,\"benchmark\":\"instance_ramp_down\",\"phase\":\"P5.7.3\",\
         \"observational\":true,\"timestamp_unix_seconds\":{timestamp_unix_seconds},\
         \"terminology\":\"Logical tracked sizes; not physical GPU allocation.\",\
         \"build_profile\":\"{}\",\"cpu\":\"{}\",\n",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        churn_json_escape(&cpu_name)
    ));
    json.push_str(&format!(
        "\"adapter\":{{\"name\":\"{adapter_name}\",\"backend\":\"{adapter_backend}\",\"device_type\":\"{adapter_type}\",\"vendor\":\"{adapter_vendor}\",\"device\":\"{adapter_device}\"}},\n"
    ));
    json.push_str(&format!(
        "\"settings\":{{\"seed\":{},\"reps\":{},\"warmup_frames\":{},\"frames_per_stage\":{},\"stages\":[{}]}},\n",
        config.seed,
        config.reps,
        config.warmup,
        config.frames,
        RAMP_STAGES.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",")
    ));
    json.push_str("\"methodology\":{\"paths\":\"per frame: update + render_scene_to_viewport (Viewport) then render_scene+present (Main Surface); shadow pass encoded by production paths when stale\",\"one_renderer_per_rep\":true,\"window_reused_across_reps\":true,\"report_source\":\"Renderer::instance_buffer_report() direct production counters\",\"computed_fields\":\"capacity_bytes=capacity_instances*144 and active_bytes=active_instances*144 are computed inside the production report fn (InstanceRaw stride 144); realloc_delta is computed by this benchmark as the difference of consecutive cumulative reallocations within a rep\",\"capacity_policy\":\"unchanged production policy observed as-is; no shrink/hysteresis/recreation is applied or required\"},\n");
    json.push_str(&format!(
        "\"checks\":{{\"passed\":{},\"failed\":{},\"skipped\":{}}},\"active_baseline_ok\":{},\n",
        checks.passed, checks.failed, checks.skipped, all_baseline_ok
    ));
    if let Some(error) = &hard_error {
        json.push_str(&format!(
            "\"hard_error\":\"{}\",\n",
            churn_json_escape(error)
        ));
    }
    json.push_str("\"reps\":[");
    for (index, records) in rep_records.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let stages = records
            .iter()
            .map(ramp_stage_json)
            .collect::<Vec<_>>()
            .join(",");
        json.push_str(&format!(
            "{{\"rep\":{index},\"initial_baseline\":{},\"stages\":[{}],\"final_active_matches_baseline\":{}}}",
            ramp_report_json(&rep_baselines[index]),
            stages,
            rep_final_matches[index]
        ));
    }
    json.push_str("],\n\"aggregate_per_stage\":[");
    for (stage_index, &target) in RAMP_STAGES.iter().enumerate() {
        if stage_index > 0 {
            json.push(',');
        }
        match ramp_aggregate_capacity_range(&rep_records, stage_index) {
            Some((main_min, main_max, vp_min, vp_max, sh_min, sh_max)) => {
                json.push_str(&format!(
                    "{{\"target\":{target},\"main_capacity_bytes_min\":{main_min},\"main_capacity_bytes_max\":{main_max},\"viewport_capacity_bytes_min\":{vp_min},\"viewport_capacity_bytes_max\":{vp_max},\"shadow_capacity_bytes_min\":{sh_min},\"shadow_capacity_bytes_max\":{sh_max}}}"
                ));
            }
            None => {
                json.push_str(&format!(
                    "{{\"target\":{target},\"capacity\":\"unavailable\"}}"
                ));
            }
        }
    }
    json.push_str("],\n");
    json.push_str("\"limitations\":[\"Observational benchmark only: no allocation policy, shrink, hysteresis or renderer behavior is changed by this stage.\",\"Capacity retention after ramp-down is the observed production policy result, not a failure.\",\"capacity_bytes/active_bytes are computed in the production report as instances*144 (InstanceRaw stride); peak_bytes and reallocations are direct counters.\",\"realloc_delta per stage is computed by this benchmark from consecutive cumulative counters.\",\"Shadow active reflects the last executed shadow encode for the stage snapshot; steady frames reuse the persistent shadow map (production cache behavior).\",\"Processed instance counts may differ between Main/Viewport/Shadow due to production culling/visibility/shadow rules; this benchmark uses fully-visible grids and records actuals.\",\"CPU timing is not measured here; no FPS or P5.6 performance conclusion is drawn.\"]\n");
    json.push_str("}\n");

    let out_path = match std::env::var_os("P55_BASELINE_OUT") {
        Some(value) if !value.is_empty() => std::path::PathBuf::from(value),
        _ => std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("docs/performance/baselines/p5.7.3-instance-ramp-down.json"),
    };
    eprintln!(
        "[ramp-down] {} checks passed={} failed={} skipped={} active_baseline={} {}",
        if success {
            "status=OK"
        } else {
            "status=FAILED"
        },
        checks.passed,
        checks.failed,
        checks.skipped,
        if all_baseline_ok { "OK" } else { "FAILED" },
        adapter_line
    );
    for failure in &checks.failures {
        eprintln!("[ramp-down] check-failed: {failure}");
    }
    if let Some(error) = &hard_error {
        eprintln!("[ramp-down] hard-error: {error}");
    }
    if churn_is_historical_baseline_path(&out_path) {
        eprintln!(
            "[ramp-down] refusing to write into historical baseline path {}",
            out_path.display()
        );
        return 2;
    }
    if let Some(parent) = out_path.parent() {
        if let Err(error) = std::fs::create_dir_all(parent) {
            eprintln!("[ramp-down] cannot create {}: {error}", parent.display());
            return 2;
        }
    }
    if let Err(error) = std::fs::write(&out_path, &json) {
        eprintln!("[ramp-down] cannot write {}: {error}", out_path.display());
        return 2;
    }
    eprintln!("[ramp-down] written to {}", out_path.display());
    if success { 0 } else { 2 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::performance::ExecutionMode;
    use crate::renderer::BatchKey;

    #[test]
    fn scenario_sizes_are_deterministic() {
        assert_eq!(BenchmarkScenario::Empty.target_entities(), 0);
        assert!(
            BenchmarkScenario::DrawCallHeavy.target_entities()
                > BenchmarkScenario::Large.target_entities()
        );
    }

    #[test]
    fn empty_run_does_not_fabricate_samples() {
        let r = BenchmarkResult::from_snapshots(BenchmarkScenario::Empty, 0, &[]);
        assert_eq!(r.frames, 0);
        assert_eq!(r.average_gpu_ms, None);
    }

    #[test]
    fn unsorted_frame_times_produce_sorted_percentiles() {
        let times = [40.0, 10.0, 30.0, 20.0];
        let samples: Vec<FrameSnapshot> = times
            .into_iter()
            .enumerate()
            .map(|(index, frame_time_ms)| FrameSnapshot {
                index: index as u64,
                time_seconds: index as f64,
                mode: ExecutionMode::Benchmark,
                fps: 1000.0 / frame_time_ms,
                frame_time_ms,
                cpu_frame_time_ms: frame_time_ms,
                cpu_stages_ms: [0.0; crate::performance::CpuStage::ALL.len()],
                gpu_passes: Default::default(),
                draw_calls: 0,
                passes: 0,
                visible_objects: 0,
                triangles: 0,
                vertices: 0,
            })
            .collect();

        let result = BenchmarkResult::from_snapshots(BenchmarkScenario::Small, 0, &samples);
        assert!((result.p50_frame_ms - 25.0).abs() < 1e-9);
        assert!((result.p95_frame_ms - 38.5).abs() < 1e-9);
        assert!((result.p99_frame_ms - 39.7).abs() < 1e-9);
        assert_eq!(samples[0].frame_time_ms, 40.0);
    }

    #[test]
    fn export_contains_scenario_rows() {
        let r = BenchmarkResult::from_snapshots(BenchmarkScenario::Pbr, 2, &[]);
        let csv = results_to_csv(&[r]);
        assert!(csv.contains("pbr"));
        assert!(csv.starts_with("scenario,"));
    }

    #[test]
    fn benchmark_mode_is_set() {
        let mut m = PerformanceMonitor::new(crate::performance::DEFAULT_HISTORY);
        m.set_execution_mode(ExecutionMode::Editor);
        let _ = run_scenario(BenchmarkScenario::Small, &mut m, 0, 1, || {});
        assert_eq!(m.execution_mode(), ExecutionMode::Benchmark);
    }

    // ---- P5.5.0 builder / aggregation / frozen-contract tests ----

    fn fabricated_handles() -> (Handle<MeshAsset>, Vec<Handle<MaterialAsset>>) {
        (
            Handle::from_id(1),
            (0..4).map(|i| Handle::from_id(10 + i)).collect(),
        )
    }

    fn renderable_count(world: &mut World) -> usize {
        world.query::<&Renderable>().iter(world).count()
    }

    #[test]
    fn builder_counts_and_shared_handles() {
        let (mesh, materials) = fabricated_handles();
        let (mut world, positions) =
            build_benchmark_world(mesh, &materials[..1], GpuBenchScenario::Shared100);
        assert_eq!(renderable_count(&mut world), 100);
        assert_eq!(positions.len(), 100);
        let mut query = world.query::<&Renderable>();
        for renderable in query.iter(&world) {
            assert_eq!(renderable.mesh.id(), mesh.id());
            assert_eq!(renderable.material.id(), materials[0].id());
        }
    }

    #[test]
    fn builder_diversity_groups_are_balanced() {
        let (mesh, materials) = fabricated_handles();
        let (mut world, _) =
            build_benchmark_world(mesh, &materials, GpuBenchScenario::Diversity1000);
        assert_eq!(renderable_count(&mut world), 1000);
        let mut counts: HashMap<BatchKey, usize> = HashMap::new();
        let mut query = world.query::<&Renderable>();
        for renderable in query.iter(&world) {
            *counts
                .entry(BatchKey::new(renderable.mesh, renderable.material))
                .or_default() += 1;
        }
        assert_eq!(counts.len(), 4);
        assert!(counts.values().all(|&n| n == 250));
    }

    #[test]
    fn builder_is_deterministic() {
        let (mesh, materials) = fabricated_handles();
        let (_, a) = build_benchmark_world(mesh, &materials, GpuBenchScenario::Diversity1000);
        let (_, b) = build_benchmark_world(mesh, &materials, GpuBenchScenario::Diversity1000);
        assert_eq!(a, b);
        assert_eq!(bench_grid_position(0, 100), bench_grid_position(0, 100));
    }

    #[test]
    fn stress_scenarios_build_expected_worlds() {
        use crate::core::components::MeshRenderer;
        use crate::renderer::INSTANCE_BATCH_CHUNK;
        let (mesh, materials) = fabricated_handles();
        let alt_mesh = Handle::<MeshAsset>::from_id(4242);

        let (mut world, _) = build_benchmark_world_with_meshes(
            mesh,
            Some(alt_mesh),
            &materials[..1],
            GpuBenchScenario::MultiMesh1000,
        );
        let mut meshes = [0usize; 2];
        {
            let mut query = world.query::<&Renderable>();
            for renderable in query.iter(&world) {
                if renderable.mesh == alt_mesh {
                    meshes[1] += 1;
                } else {
                    meshes[0] += 1;
                }
            }
        }
        assert_eq!(meshes, [500, 500]);

        let (mut world, _) =
            build_benchmark_world(mesh, &materials[..1], GpuBenchScenario::MixedCast1000);
        let non_casters = {
            let mut query = world.query::<&MeshRenderer>();
            query.iter(&world).filter(|mr| !mr.cast_shadows).count()
        };
        assert_eq!(non_casters, 500);

        let (mut world, _) =
            build_benchmark_world(mesh, &materials[..1], GpuBenchScenario::MixedReceive1000);
        let non_receivers = {
            let mut query = world.query::<&MeshRenderer>();
            query.iter(&world).filter(|mr| !mr.receive_shadows).count()
        };
        assert_eq!(non_receivers, 500);

        assert_eq!(
            GpuBenchScenario::ChunkBoundary.entity_count(),
            INSTANCE_BATCH_CHUNK + 1
        );
        assert_eq!(
            crate::renderer::chunk_plan(GpuBenchScenario::ChunkBoundary.entity_count())
                .unwrap()
                .len(),
            2
        );
        let (mut world, positions) =
            build_benchmark_world(mesh, &materials[..1], GpuBenchScenario::Culled10000);
        assert_eq!(renderable_count(&mut world), 10000);
        let camera_z = GpuBenchScenario::Culled10000.camera().position.z;
        assert!(positions.iter().all(|p| p.z > camera_z));
    }

    #[test]
    fn aggregation_reports_perf_cache_and_buffer_fields() {
        let mut a = synthetic_sample(1.0, Some(2.0));
        a.shadow_executed = true;
        a.shadow_cache_hit = false;
        a.batch_prep_ns = 1_000_000;
        a.buffer_prep_ns = 500_000;
        a.upload_bytes = 1440;
        a.viewport_instance_capacity_bytes = 147456;
        a.viewport_instance_active_bytes = 14400;
        a.viewport_instance_reallocations = 1;
        a.viewport_instance_peak_bytes = 147456;
        let mut b = synthetic_sample(3.0, Some(4.0));
        b.shadow_executed = false;
        b.shadow_cache_hit = true;
        b.batch_prep_ns = 3_000_000;
        b.buffer_prep_ns = 1_500_000;
        b.upload_bytes = 2880;
        b.viewport_instance_capacity_bytes = 294912;
        b.viewport_instance_active_bytes = 28800;
        b.viewport_instance_reallocations = 2;
        b.viewport_instance_peak_bytes = 294912;
        let result = summarize_gpu_samples("stress", &[a, b]);
        assert_eq!(result.shadow_executed_frames, 1);
        assert_eq!(result.shadow_cache_hit_frames, 1);
        assert!((result.cpu_batch_prep_p50_ms.unwrap() - 2.0).abs() < 1e-9);
        assert!((result.cpu_buffer_prep_p50_ms.unwrap() - 1.0).abs() < 1e-9);
        assert_eq!(result.upload_bytes_median, Some(2880));
        assert_eq!(result.viewport_instance_reallocations, Some(2));
        assert_eq!(result.viewport_instance_peak_bytes, Some(294912));
        assert_eq!(result.median_viewport_draw_calls, Some(7));
        assert_eq!(result.median_main_draw_calls, None);
    }

    #[test]
    fn p56_blend_scenarios_have_expected_names_sizes_and_cameras() {
        assert_eq!(GpuBenchScenario::ALL.len(), 15);
        let expected = [
            (GpuBenchScenario::Blend100, "blend100", 100usize, 40.0f32),
            (GpuBenchScenario::Blend1000, "blend1000", 1000, 90.0),
            (GpuBenchScenario::Blend10000, "blend10000", 10000, 280.0),
            (
                GpuBenchScenario::OpaqueBlend1000,
                "opaque_blend1000",
                1000,
                90.0,
            ),
        ];
        for (scenario, name, entities, camera_z) in expected {
            assert!(scenario.is_blend_scenario());
            assert_eq!(scenario.name(), name);
            assert_eq!(scenario.entity_count(), entities);
            assert_eq!(scenario.camera().position.z, camera_z);
            assert!(GpuBenchScenario::P56_BLEND.contains(&scenario));
            assert!(GpuBenchScenario::ALL.contains(&scenario));
            // Transparent scenarios are not part of the historical core 5.
            assert!(!GpuBenchScenario::CORE.contains(&scenario));
        }
        assert!(
            GpuBenchScenario::ALL
                .iter()
                .filter(|scenario| scenario.is_blend_scenario())
                .count()
                == 4
        );
    }

    #[test]
    fn culled_scenario_places_entities_behind_camera() {
        let (mesh, materials) = fabricated_handles();
        let (_world, positions) =
            build_benchmark_world(mesh, &materials[..1], GpuBenchScenario::Culled1000);
        let camera_z = GpuBenchScenario::Culled1000.camera().position.z;
        assert_eq!(positions.len(), 1000);
        assert!(positions.iter().all(|p| p.z > camera_z));
    }

    fn synthetic_sample(cpu: f64, gpu: Option<f64>) -> GpuBenchFrameSample {
        GpuBenchFrameSample {
            cpu_submit_ms: cpu,
            draw_calls: 7,
            triangles: 84,
            candidates: 10,
            culled: 3,
            visible: 7,
            shadow_draw_calls: 2,
            shadow_instanced_batches: 1,
            shadow_instanced_draw_calls: 1,
            shadow_instanced_instances: 7,
            shadow_fallback_batches: 0,
            shadow_fallback_casters: 0,
            shadow_individual_draws: 0,
            instanced_batches: 1,
            instanced_objects: 7,
            instanced_draw_calls: 1,
            instanced_chunks: 1,
            instanced_fallback_batches: 0,
            instanced_fallback_objects: 0,
            gpu_viewport_main_ms: gpu,
            gpu_surface_main_ms: None,
            gpu_shadow_ms: None,
            shadow_executed: false,
            shadow_cache_hit: true,
            batch_prep_ns: 0,
            buffer_prep_ns: 0,
            upload_bytes: 0,
            visible_collect_ns: 0,
            shadow_fingerprint_ns: 0,
            shadow_state_compare_ns: 0,
            shadow_collect_ns: 0,
            shadow_encode_ns: 0,
            draw_encode_ns: 0,
            main_draw_calls: None,
            viewport_draw_calls: Some(7),
            main_instance_capacity_bytes: 0,
            main_instance_active_bytes: 0,
            main_instance_reallocations: 0,
            main_instance_peak_bytes: 0,
            viewport_instance_capacity_bytes: 0,
            viewport_instance_active_bytes: 0,
            viewport_instance_reallocations: 0,
            viewport_instance_peak_bytes: 0,
            shadow_instance_capacity_bytes: 0,
            shadow_instance_active_bytes: 0,
            shadow_instance_reallocations: 0,
            shadow_instance_peak_bytes: 0,
            frame_total_ms: Some(cpu),
            transparent_visible_items: 0,
            transparent_sort_items: 0,
            transparent_draw_calls: 0,
            transparent_sort_ns: 0,
        }
    }

    #[test]
    fn aggregation_counts_missing_gpu_samples() {
        let samples = vec![
            synthetic_sample(1.0, Some(2.0)),
            synthetic_sample(2.0, Some(4.0)),
            synthetic_sample(3.0, None),
            synthetic_sample(4.0, None),
        ];
        let result = summarize_gpu_samples("synthetic", &samples);
        assert_eq!(result.frames, 4);
        assert!((result.cpu_p50_ms.unwrap() - 2.5).abs() < 1e-9);
        assert_eq!(result.median_draw_calls, Some(7));
        assert_eq!(result.median_visible, Some(7));
        assert_eq!(result.median_culled, Some(3));
        assert_eq!(result.gpu_viewport_samples, 2);
        assert_eq!(result.gpu_missing_viewport, 2);
        assert!(result.gpu_viewport_main_p50_ms.is_some());
        assert_eq!(result.gpu_surface_samples, 0);
        assert_eq!(result.gpu_missing_surface, 4);
        assert_eq!(result.gpu_surface_main_p50_ms, None);
        assert_eq!(result.gpu_shadow_samples, 0);
        assert_eq!(result.gpu_missing_shadow, 4);
        assert_eq!(result.gpu_shadow_p50_ms, None);
        assert_eq!(result.median_shadow_draw_calls, Some(2));
        assert_eq!(result.median_shadow_instanced_batches, Some(1));
        assert_eq!(result.median_shadow_instanced_draw_calls, Some(1));
        assert_eq!(result.median_shadow_instanced_instances, Some(7));
        assert_eq!(result.median_shadow_fallback_batches, Some(0));
        assert_eq!(result.median_shadow_fallback_casters, Some(0));
        assert_eq!(result.median_shadow_individual_draws, Some(0));
    }

    #[test]
    fn aggregation_without_samples_reports_none_not_zero() {
        let result = summarize_gpu_samples("empty", &[]);
        assert_eq!(result.frames, 0);
        assert_eq!(result.cpu_p50_ms, None);
        assert_eq!(result.median_draw_calls, None);
        assert_eq!(result.gpu_viewport_main_p50_ms, None);
    }

    #[test]
    fn instance_raw_layout_is_frozen_at_144_bytes() {
        assert_eq!(std::mem::size_of::<P55InstanceRaw>(), 144);
        assert_eq!(std::mem::align_of::<P55InstanceRaw>(), 4);
        assert_eq!(std::mem::offset_of!(P55InstanceRaw, model), 0);
        assert_eq!(std::mem::offset_of!(P55InstanceRaw, normal_matrix), 64);
        assert_eq!(std::mem::offset_of!(P55InstanceRaw, object_flags), 128);
    }

    #[test]
    fn instance_vertex_attributes_match_frozen_locations() {
        let attributes = p55_instance_vertex_attributes();
        assert_eq!(attributes.len(), 9);
        for (slot, attribute) in attributes.iter().enumerate() {
            assert_eq!(attribute.shader_location, 5 + slot as u32);
            if slot < 8 {
                assert_eq!(attribute.offset, (slot as u64) * 16);
                assert_eq!(attribute.format, wgpu::VertexFormat::Float32x4);
            } else {
                assert_eq!(attribute.offset, 128);
                assert_eq!(attribute.format, wgpu::VertexFormat::Uint32x4);
            }
        }
    }

    #[test]
    fn batch_key_uses_handle_identity() {
        let mesh: Handle<MeshAsset> = Handle::from_id(1);
        let material_a: Handle<MaterialAsset> = Handle::from_id(10);
        let material_b: Handle<MaterialAsset> = Handle::from_id(11);
        let key_a = BatchKey::new(mesh, material_a);
        assert_eq!(key_a, BatchKey::new(mesh, material_a));
        assert_ne!(key_a, BatchKey::new(mesh, material_b));
        assert_eq!(key_a.mesh_id, 1);
        assert_eq!(key_a.material_id, 10);
        let mut set = std::collections::HashSet::new();
        set.insert(key_a);
        set.insert(BatchKey::new(mesh, material_b));
        assert_eq!(set.len(), 2);
    }

    #[test]
    fn scene_shaders_declare_frozen_instancing_interface() {
        // P5.5.2 contract: every scene shader variant must accept the
        // per-instance object_flags attribute (location 13, flat varying)
        // and read receive_shadows from it. vs_main forwards model_data,
        // vs_instanced forwards the instance attribute.
        let standard = include_str!("shader_standard.wgsl");
        let fast = include_str!("shader_fast.wgsl");
        let quality = include_str!("shader_quality.wgsl");
        for (name, src) in [("standard", standard), ("fast", fast), ("quality", quality)] {
            assert!(
                src.contains("@location(13) object_flags: vec4<u32>"),
                "{name} missing instanced object_flags attribute"
            );
            assert!(
                src.contains("@location(6) @interpolate(flat) object_flags: vec4<u32>"),
                "{name} missing flat object_flags varying"
            );
            assert!(
                src.contains("output.object_flags = model_data.object_flags;"),
                "{name} vs_main must forward model_data flags"
            );
            assert!(
                src.contains("output.object_flags = inst.object_flags;"),
                "{name} vs_instanced must forward instance flags"
            );
            assert!(
                src.contains("input.object_flags.x == 1u"),
                "{name} fs_main must read receive_shadows from the varying"
            );
            // P5.5.4: instanced shadow entry points sit beside the preserved
            // individual vs_shadow/vs_shadow_uv entries.
            assert!(
                src.contains("fn vs_shadow_instanced("),
                "{name} missing vs_shadow_instanced"
            );
            assert!(
                src.contains("fn vs_shadow_uv_instanced("),
                "{name} missing vs_shadow_uv_instanced"
            );
            assert!(
                src.contains("fn vs_shadow("),
                "{name} individual vs_shadow entry must be preserved"
            );
            assert!(
                src.contains("fn vs_shadow_uv("),
                "{name} individual vs_shadow_uv entry must be preserved"
            );
        }
        // fast and quality variants are byte-identical by project design.
        assert_eq!(fast, quality);
    }

    #[test]
    fn churn_ids_are_deterministic_and_unique_per_slot() {
        let a = churn_asset_id(0x5733, 0, 1, 0);
        let b = churn_asset_id(0x5733, 0, 1, 0);
        assert_eq!(a, b);
        assert_ne!(a, churn_asset_id(0x5733, 0, 1, 1));
        assert_ne!(a, churn_asset_id(0x5733, 0, 2, 0));
        assert_ne!(a, churn_asset_id(0x5733, 1, 1, 0));
        assert_ne!(a, churn_asset_id(0x5734, 0, 1, 0));
        // Focused slots must never collide with mixed-cycle slots.
        assert_ne!(a, churn_asset_id(0x5733, 0, 1, 10));
        assert_ne!(a, churn_asset_id(0x5733, 0, 1, 11));
    }

    #[test]
    fn churn_fixtures_are_deterministic_and_revision_sensitive() {
        let mesh_a = churn_mesh_data(7, 1);
        let mesh_b = churn_mesh_data(7, 1);
        assert_eq!(mesh_a.indices, mesh_b.indices);
        assert_eq!(mesh_a.vertices.len(), mesh_b.vertices.len());
        assert!(mesh_a.bounds.is_valid());
        let tex1 = churn_texture_data(7, 1);
        let tex1_again = churn_texture_data(7, 1);
        let tex2 = churn_texture_data(7, 2);
        assert_eq!(tex1.data, tex1_again.data);
        assert_eq!(tex1.data.len(), 4 * 4 * 4);
        assert_ne!(tex1.data, tex2.data);
        let tex_id = churn_asset_id(0x5733, 0, 7, 1);
        let mat = churn_material_data(tex_id, 7, 1);
        assert_eq!(mat.base_color_texture.unwrap().texture_id, tex_id);
    }

    #[test]
    fn churn_restoration_diff_detects_mutated_snapshot() {
        let mut baseline = ChurnLiveSnapshot::default();
        baseline.ready_mesh_count = 1;
        baseline.ready_mesh_bytes = 100;
        baseline.manager_meshes = 2;
        baseline.cum_uploaded_meshes = 5;
        let same = baseline.clone();
        assert!(churn_restoration_diff(&baseline, &same).is_empty());
        let mut mutated = baseline.clone();
        mutated.ready_mesh_count = 2;
        mutated.ready_mesh_bytes = 260;
        mutated.pending_model_uploads = 1;
        mutated.cum_uploaded_meshes = 6; // monotonic increase is allowed
        let diffs = churn_restoration_diff(&baseline, &mutated);
        assert_eq!(diffs.len(), 3, "diffs: {diffs:?}");
        assert!(diffs.iter().any(|d| d.contains("ready_mesh_count")));
        assert!(diffs.iter().any(|d| d.contains("pending_model_uploads")));
        let mut decreased = baseline.clone();
        decreased.cum_uploaded_meshes = 4;
        let diffs = churn_restoration_diff(&baseline, &decreased);
        assert!(
            diffs.iter().any(|d| d.contains("cum_uploaded_meshes")),
            "diffs: {diffs:?}"
        );
        let mut over_bound = baseline.clone();
        over_bound.tombstone_count = crate::renderer::MAX_UNLOADED_ASSET_TOMBSTONES + 1;
        let diffs = churn_restoration_diff(&baseline, &over_bound);
        assert!(
            diffs.iter().any(|d| d.contains("tombstone_count")),
            "diffs: {diffs:?}"
        );
    }

    #[test]
    fn churn_historical_baseline_guard() {
        assert!(churn_is_historical_baseline_path(std::path::Path::new(
            "docs/performance/baselines/p5.6.4-viewport-production-validation.json"
        )));
        assert!(churn_is_historical_baseline_path(std::path::Path::new(
            "p5.5.0-pre-instancing.json"
        )));
        assert!(!churn_is_historical_baseline_path(std::path::Path::new(
            "docs/performance/baselines/p5.7.3-gpu-asset-churn.json"
        )));
        assert!(!churn_is_historical_baseline_path(std::path::Path::new(
            "C:/Temp/p573-stage-b/smoke.json"
        )));
    }

    #[test]
    fn churn_snapshot_json_contains_live_categories() {
        let mut snap = ChurnLiveSnapshot::default();
        snap.ready_mesh_count = 1;
        snap.ready_mesh_vertex_bytes = Some(240);
        snap.ready_mesh_index_bytes = Some(12);
        let json = churn_snapshot_json(&snap);
        for key in [
            "\"ready_mesh_count\":1",
            "\"ready_material_count\"",
            "\"ready_texture_count\"",
            "\"stale_mesh_bytes\"",
            "\"ready_mesh_vertex_bytes\":240",
            "\"ready_mesh_index_bytes\":12",
            "\"stale_mesh_vertex_bytes\":null",
            "\"pending_count\"",
            "\"failed_count\"",
            "\"unloaded_count\"",
            "\"manager_meshes\"",
            "\"pending_model_uploads\"",
            "\"resolution_cache_len\"",
            "\"tombstone_count\"",
            "\"model_buffer_count\"",
            "\"cum_uploaded_textures\"",
            "\"instances\"",
        ] {
            assert!(json.contains(key), "missing {key} in {json}");
        }
    }

    #[test]
    fn churn_percentile_handles_empty_and_known_values() {
        assert_eq!(churn_percentile(&[], 0.5), None);
        let times = vec![10.0, 1.0, 3.0, 2.0];
        assert!((churn_percentile(&times, 0.5).unwrap() - 2.5).abs() < 1e-9);
        assert!((churn_percentile(&times, 0.95).unwrap() - 8.95).abs() < 1e-9);
    }

    #[test]
    fn churn_config_defaults_are_stress_scale() {
        // Env in the test process is unset for these names in practice; only
        // pin the documented defaults when parsing falls back to them.
        unsafe { std::env::remove_var("P55_CHURN_SEED") };
        unsafe { std::env::remove_var("P55_CHURN_CYCLES") };
        unsafe { std::env::remove_var("P55_CHURN_REPS") };
        unsafe { std::env::remove_var("P55_CHURN_FOCUSED") };
        let config = churn_config_from_env();
        assert_eq!(config.seed, 0x5733);
        assert_eq!(config.cycles, 1000);
        assert_eq!(config.reps, 3);
        assert_eq!(config.focused, 25);
    }

    fn ramp_test_stats(
        active_instances: usize,
        capacity_instances: usize,
        peak_bytes: u64,
        reallocations: u64,
    ) -> crate::renderer::InstanceBufferStats {
        crate::renderer::InstanceBufferStats {
            active_instances,
            active_bytes: u64::try_from(active_instances).unwrap_or(0) * 144,
            capacity_instances,
            capacity_bytes: u64::try_from(capacity_instances).unwrap_or(0) * 144,
            peak_bytes,
            reallocations,
        }
    }

    fn ramp_test_record(
        target: usize,
        active: usize,
        capacity: usize,
        peak: u64,
        reallocs: u64,
    ) -> RampStageRecord {
        let stats = ramp_test_stats(active, capacity, peak, reallocs);
        RampStageRecord {
            target,
            entities: target,
            main_processed: target,
            viewport_processed: target,
            shadow_casters: target,
            main: stats,
            viewport: stats,
            shadow: stats,
            main_realloc_delta: 0,
            viewport_realloc_delta: 0,
            shadow_realloc_delta: 0,
        }
    }

    #[test]
    fn ramp_stages_are_the_contract_sequence() {
        assert_eq!(RAMP_STAGES, [0, 100, 1000, 10000, 1000, 100, 0]);
        assert_eq!(ramp_scenario_for_target(0).entity_count(), 100);
        assert_eq!(ramp_scenario_for_target(100).entity_count(), 100);
        assert_eq!(ramp_scenario_for_target(1000).entity_count(), 1000);
        assert_eq!(ramp_scenario_for_target(10000).entity_count(), 10000);
        // Deterministic workload generation (pure grid positions).
        assert_eq!(bench_grid_position(3, 100), bench_grid_position(3, 100));
        assert_ne!(bench_grid_position(3, 100), bench_grid_position(4, 100));
    }

    #[test]
    fn ramp_realloc_delta_and_aggregation() {
        assert_eq!(ramp_realloc_delta(2, 5), 3);
        assert_eq!(ramp_realloc_delta(5, 5), 0);
        assert_eq!(ramp_realloc_delta(5, 4), 0);
        let rep_a = vec![
            ramp_test_record(0, 0, 0, 0, 0),
            ramp_test_record(10000, 10000, 16384, 2_359_296, 5),
        ];
        let rep_b = vec![
            ramp_test_record(0, 0, 0, 0, 0),
            ramp_test_record(10000, 10000, 16384, 2_359_296, 4),
        ];
        let agg = ramp_aggregate_capacity_range(&[rep_a, rep_b], 1).unwrap();
        let expected = 16384u64 * 144;
        assert_eq!(
            agg,
            (expected, expected, expected, expected, expected, expected)
        );
        assert!(ramp_aggregate_capacity_range(&[], 0).is_none());
    }

    #[test]
    fn ramp_peak_preserved_and_capacity_retention_is_observed_only() {
        // Capacity stays at the grown maximum through ramp-down while
        // active returns to zero: preservation is valid, no shrink required.
        let records = vec![
            ramp_test_record(0, 0, 0, 0, 0),
            ramp_test_record(100, 100, 1024, 147_456, 1),
            ramp_test_record(10000, 10000, 16384, 2_359_296, 5),
            ramp_test_record(1000, 1000, 16384, 2_359_296, 5),
            ramp_test_record(100, 100, 16384, 2_359_296, 5),
            ramp_test_record(0, 0, 16384, 2_359_296, 5),
        ];
        assert!(ramp_peak_preserved(&records));
        let mut decreased = records.clone();
        decreased[5].main.peak_bytes = 100;
        assert!(!ramp_peak_preserved(&decreased));
    }

    #[test]
    fn ramp_active_baseline_comparison_detects_residual() {
        let baseline = crate::renderer::InstanceBufferReport::default();
        let mut restored = crate::renderer::InstanceBufferReport::default();
        restored.main.capacity_instances = 16384;
        restored.main.capacity_bytes = 16384 * 144;
        restored.main.peak_bytes = 2_359_296;
        assert!(ramp_active_matches_baseline(&baseline, &restored));
        let mut residual = restored;
        residual.viewport.active_instances = 100;
        residual.viewport.active_bytes = 100 * 144;
        assert!(!ramp_active_matches_baseline(&baseline, &residual));
    }

    #[test]
    fn ramp_stage_json_keeps_active_capacity_peak_distinct() {
        let record = RampStageRecord {
            target: 1000,
            entities: 1000,
            main_processed: 1000,
            viewport_processed: 1000,
            shadow_casters: 1000,
            main: ramp_test_stats(1000, 1024, 147_456, 3),
            viewport: ramp_test_stats(1000, 2048, 294_912, 4),
            shadow: ramp_test_stats(1000, 4096, 589_824, 5),
            main_realloc_delta: 1,
            viewport_realloc_delta: 2,
            shadow_realloc_delta: 3,
        };
        let json = ramp_stage_json(&record);
        for fragment in [
            "\"target\":1000",
            "\"entities\":1000",
            "\"main\":{\"active_instances\":1000,\"active_bytes\":144000,\"capacity_instances\":1024,\"capacity_bytes\":147456,\"peak_bytes\":147456,\"reallocations\":3,\"realloc_delta\":1}",
            "\"viewport\":{\"active_instances\":1000,\"active_bytes\":144000,\"capacity_instances\":2048,\"capacity_bytes\":294912,\"peak_bytes\":294912,\"reallocations\":4,\"realloc_delta\":2}",
            "\"shadow\":{\"active_instances\":1000,\"active_bytes\":144000,\"capacity_instances\":4096,\"capacity_bytes\":589824,\"peak_bytes\":589824,\"reallocations\":5,\"realloc_delta\":3}",
        ] {
            assert!(json.contains(fragment), "missing {fragment} in {json}");
        }
    }

    #[test]
    fn ramp_output_guard_reuses_historical_protection() {
        assert!(churn_is_historical_baseline_path(std::path::Path::new(
            "p5.6.4-surface-production-validation.json"
        )));
        assert!(!churn_is_historical_baseline_path(std::path::Path::new(
            "p5.7.3-instance-ramp-down.json"
        )));
        assert!(!churn_is_historical_baseline_path(std::path::Path::new(
            "p5.7.3-instance-ramp-down-rerun.json"
        )));
    }
}
