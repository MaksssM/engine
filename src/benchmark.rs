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
    let event_loop = winit::event_loop::EventLoop::new()
        .map_err(|error| format!("event loop unavailable: {error:?}"))?;
    let window = event_loop
        .create_window(
            winit::window::WindowAttributes::default()
                .with_inner_size(winit::dpi::LogicalSize::new(640.0, 480.0))
                .with_visible(false),
        )
        .map_err(|error| format!("window unavailable: {error:?}"))?;
    let window = std::sync::Arc::new(window);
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
}
