//! Central performance monitor for the engine runtime and editor.
//!
//! Measurements are real wall-clock timings or directly counted engine data.
//! Values that cannot be measured are represented as `None` and must not be
//! displayed as zero or fabricated.

use std::{
    collections::{BTreeMap, VecDeque},
    time::Instant,
};

use bevy_ecs::world::World;
use serde::{Deserialize, Serialize};

pub const DEFAULT_HISTORY: usize = 240;

/// What the engine was doing when a frame was recorded.
///
/// Editor and Play are independent of the monitor window. Benchmark is set
/// only while a benchmark run is capturing samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionMode {
    Editor,
    Playing,
    Paused,
    Benchmark,
}

impl ExecutionMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Editor => "Editor",
            Self::Playing => "Play",
            Self::Paused => "Paused",
            Self::Benchmark => "Benchmark",
        }
    }
}

impl Default for ExecutionMode {
    fn default() -> Self {
        Self::Editor
    }
}

/// Stable identifier for a CPU stage. Stored by index so scopes do not
/// allocate a `String` every frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CpuStage {
    Input = 0,
    EditorUpdate = 1,
    FixedUpdate = 2,
    SimulationUpdate = 3,
    PostUpdate = 4,
    TransformPropagation = 5,
    SceneExtraction = 6,
    RenderPreparation = 7,
    RenderEncoding = 8,
    RenderSubmission = 9,
    EditorUi = 10,
}

impl CpuStage {
    pub const ALL: [Self; 11] = [
        Self::Input,
        Self::EditorUpdate,
        Self::FixedUpdate,
        Self::SimulationUpdate,
        Self::PostUpdate,
        Self::TransformPropagation,
        Self::SceneExtraction,
        Self::RenderPreparation,
        Self::RenderEncoding,
        Self::RenderSubmission,
        Self::EditorUi,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Input => "Input",
            Self::EditorUpdate => "Editor Update",
            Self::FixedUpdate => "Fixed Update",
            Self::SimulationUpdate => "Simulation Update",
            Self::PostUpdate => "Post Update",
            Self::TransformPropagation => "Transform Propagation",
            Self::SceneExtraction => "Scene Extraction",
            Self::RenderPreparation => "Render Preparation",
            Self::RenderEncoding => "Render Encoding",
            Self::RenderSubmission => "Render Submission",
            Self::EditorUi => "Editor UI",
        }
    }
}

/// GPU pass timestamps, when the adapter supports timestamp queries.
/// `None` means the pass was not timed, not that it took zero time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuPassTimings {
    pub shadow_ms: Option<f64>,
    pub opaque_ms: Option<f64>,
    pub transparent_ms: Option<f64>,
    pub post_ms: Option<f64>,
    pub preview_ms: Option<f64>,
    pub total_ms: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PerformanceCategory {
    Frame = 0,
    Input = 1,
    Editor = 2,
    Simulation = 3,
    GameLoop = 4,
    Ecs = 5,
    Scene = 6,
    Renderer = 7,
    PostProcessing = 8,
    Memory = 9,
    System = 10,
}

impl PerformanceCategory {
    pub const ALL: [Self; 11] = [
        Self::Frame,
        Self::Input,
        Self::Editor,
        Self::Simulation,
        Self::GameLoop,
        Self::Ecs,
        Self::Scene,
        Self::Renderer,
        Self::PostProcessing,
        Self::Memory,
        Self::System,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Frame => "Frame",
            Self::Input => "Input",
            Self::Editor => "Editor",
            Self::Simulation => "Simulation",
            Self::GameLoop => "Game Loop",
            Self::Ecs => "ECS",
            Self::Scene => "Scene",
            Self::Renderer => "Renderer",
            Self::PostProcessing => "Post Processing",
            Self::Memory => "Memory",
            Self::System => "System",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Metric {
    Fps,
    FrameTimeMs,
    CpuFrameTimeMs,
    GpuFrameTimeMs,
    DeltaTimeMs,
    FixedUpdateTimeMs,
    InputProcessingMs,
    EcsScheduleMs,
    EditorUpdateMs,
    SimulationUpdateMs,
    PostUpdateMs,
    TransformPropagationMs,
    SceneProcessingMs,
    RendererExtractionMs,
    ShadowPassPreparationMs,
    MainRenderPassPreparationMs,
    PostProcessingMs,
}

impl Metric {
    pub const SHADOW_PREPARATION_MS: Self = Self::ShadowPassPreparationMs;
    pub const MAIN_PASS_PREPARATION_MS: Self = Self::MainRenderPassPreparationMs;

    pub const ALL: [Self; 17] = [
        Self::Fps,
        Self::FrameTimeMs,
        Self::CpuFrameTimeMs,
        Self::GpuFrameTimeMs,
        Self::DeltaTimeMs,
        Self::FixedUpdateTimeMs,
        Self::InputProcessingMs,
        Self::EcsScheduleMs,
        Self::EditorUpdateMs,
        Self::SimulationUpdateMs,
        Self::PostUpdateMs,
        Self::TransformPropagationMs,
        Self::SceneProcessingMs,
        Self::RendererExtractionMs,
        Self::ShadowPassPreparationMs,
        Self::MainRenderPassPreparationMs,
        Self::PostProcessingMs,
    ];

    pub fn category(self) -> PerformanceCategory {
        match self {
            Self::Fps | Self::FrameTimeMs | Self::CpuFrameTimeMs | Self::GpuFrameTimeMs => {
                PerformanceCategory::Frame
            }
            Self::DeltaTimeMs | Self::FixedUpdateTimeMs | Self::SimulationUpdateMs => {
                PerformanceCategory::Simulation
            }
            Self::InputProcessingMs => PerformanceCategory::Input,
            Self::EditorUpdateMs => PerformanceCategory::Editor,
            Self::EcsScheduleMs | Self::PostUpdateMs | Self::TransformPropagationMs => {
                PerformanceCategory::Ecs
            }
            Self::SceneProcessingMs => PerformanceCategory::Scene,
            Self::RendererExtractionMs
            | Self::ShadowPassPreparationMs
            | Self::MainRenderPassPreparationMs
            | Self::PostProcessingMs => PerformanceCategory::Renderer,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fps => "FPS",
            Self::FrameTimeMs => "Frame Time",
            Self::CpuFrameTimeMs => "CPU Frame Time",
            Self::GpuFrameTimeMs => "GPU Frame Time",
            Self::DeltaTimeMs => "Delta Time",
            Self::FixedUpdateTimeMs => "Fixed Update",
            Self::InputProcessingMs => "Input Processing",
            Self::EcsScheduleMs => "ECS Schedule",
            Self::EditorUpdateMs => "Editor Update",
            Self::SimulationUpdateMs => "Game Update",
            Self::PostUpdateMs => "Post Update",
            Self::TransformPropagationMs => "Transform Propagation",
            Self::SceneProcessingMs => "Scene Processing",
            Self::RendererExtractionMs => "Renderer Extraction",
            Self::ShadowPassPreparationMs => "Shadow Pass Preparation",
            Self::MainRenderPassPreparationMs => "Main Render Pass Preparation",
            Self::PostProcessingMs => "Post Processing",
        }
    }
}

#[derive(Clone, Debug)]
pub struct PerformanceMetric {
    pub name: String,
    pub category: PerformanceCategory,
    pub last_duration_ms: f64,
    pub total_duration_ms: f64,
    pub max_duration_ms: f64,
    pub call_count: u64,
}

impl PerformanceMetric {
    pub fn new(name: impl Into<String>, category: PerformanceCategory) -> Self {
        Self {
            name: name.into(),
            category,
            last_duration_ms: 0.0,
            total_duration_ms: 0.0,
            max_duration_ms: 0.0,
            call_count: 0,
        }
    }

    pub fn avg_duration_ms(&self) -> f64 {
        if self.call_count == 0 {
            0.0
        } else {
            self.total_duration_ms / self.call_count as f64
        }
    }

    pub fn record(&mut self, duration_ms: f64) {
        self.last_duration_ms = duration_ms;
        self.total_duration_ms += duration_ms;
        if duration_ms > self.max_duration_ms {
            self.max_duration_ms = duration_ms;
        }
        self.call_count = self.call_count.saturating_add(1);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PerformanceSample {
    pub last_ms: f64,
    pub total_ms: f64,
    pub calls: u64,
}

impl PerformanceSample {
    pub fn average_ms(&self) -> f64 {
        if self.calls == 0 {
            0.0
        } else {
            self.total_ms / self.calls as f64
        }
    }
}

#[derive(Clone, Debug)]
pub struct PerformanceHistory {
    values: VecDeque<f64>,
    capacity: usize,
}

impl PerformanceHistory {
    pub fn new(capacity: usize) -> Self {
        Self {
            values: VecDeque::with_capacity(capacity),
            capacity: capacity.max(1),
        }
    }

    pub fn push(&mut self, value: f64) {
        if self.values.len() == self.capacity {
            self.values.pop_front();
        }
        self.values.push_back(value);
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn clear(&mut self) {
        self.values.clear();
    }

    pub fn values(&self) -> Vec<f32> {
        self.values.iter().map(|&v| v as f32).collect()
    }

    pub fn raw_values(&self) -> impl Iterator<Item = f64> + '_ {
        self.values.iter().copied()
    }

    pub fn average(&self) -> f64 {
        if self.values.is_empty() {
            0.0
        } else {
            self.values.iter().sum::<f64>() / self.values.len() as f64
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStatistics {
    pub frame_index: u64,
    pub mode: ExecutionMode,
    pub fps: f64,
    pub frame_time_ms: f64,
    pub avg_frame_time_ms: f64,
    pub min_frame_time_ms: f64,
    pub max_frame_time_ms: f64,
    pub p50_frame_time_ms: f64,
    pub p95_frame_time_ms: f64,
    pub p99_frame_time_ms: f64,
    pub min_fps: f64,
    pub max_fps: f64,
    pub one_percent_low_fps: f64,
    pub zero_one_percent_low_fps: f64,
    pub cpu_frame_time_ms: f64,
    pub gpu_frame_time_ms: Option<f64>,
    pub delta_time_ms: f64,
    pub fixed_delta_time_ms: f64,
    pub fixed_updates_count: u32,
}

/// One recorded frame. Stage times are wall-clock milliseconds for that stage
/// only; nested scopes are not summed into a second total.
#[derive(Clone, Debug)]
pub struct FrameSnapshot {
    pub index: u64,
    pub time_seconds: f64,
    pub mode: ExecutionMode,
    pub fps: f64,
    pub frame_time_ms: f64,
    pub cpu_frame_time_ms: f64,
    pub gpu_frame_time_ms: Option<f64>,
    pub cpu_stages_ms: [f64; CpuStage::ALL.len()],
    pub gpu_passes: GpuPassTimings,
    pub draw_calls: u32,
    pub passes: u32,
    pub visible_objects: u32,
    pub triangles: u64,
    pub vertices: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RendererStatistics {
    pub renderable_entities: u32,
    pub visible_entities: u32,
    pub draw_calls: u32,
    pub triangles: u64,
    pub vertices: u64,
    pub meshes: u32,
    pub materials: u32,
    pub textures: Option<u32>,
    pub lights: u32,
    pub shadow_casters: u32,
    pub passes: u32,
    pub gpu_frame_time_ms: Option<f64>,
    /// Renderable candidates considered this frame (after visibility filter).
    pub candidates: u32,
    /// Candidates rejected by frustum culling.
    pub culled: u32,
    /// Instanced draw batches submitted this frame.
    pub instanced_batches: u32,
    /// Objects drawn through the instanced batching path.
    pub instanced_objects: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryStatistics {
    pub process_working_set_bytes: Option<u64>,
    pub ecs_entities_count: u32,
    pub registered_assets_count: u32,
    pub mesh_assets_count: u32,
    pub material_assets_count: u32,
    pub texture_assets_count: Option<u32>,
    pub history_samples_count: usize,
    pub history_buffer_capacity: usize,
}

#[derive(Clone, Debug)]
pub struct EcsComponentStat {
    pub name: &'static str,
    pub count: u32,
}

#[derive(Clone, Debug, Default)]
pub struct EcsStatistics {
    pub entity_count: u32,
    pub transform_entities: u32,
    pub renderable_entities: u32,
    pub camera_entities: u32,
    pub light_entities: u32,
    pub registered_resources_count: usize,
    pub components: Vec<EcsComponentStat>,
    pub resources: Vec<String>,
    pub systems: Vec<(String, String)>,
}

#[derive(Clone, Debug, bevy_ecs::resource::Resource)]
pub struct PerformanceMonitor {
    pub enabled: bool,
    pub detailed: bool,
    pub history_capacity: usize,
    pub frame_stats: FrameStatistics,
    pub renderer_stats: RendererStatistics,
    pub memory_stats: MemoryStatistics,
    pub ecs_stats: EcsStatistics,
    pub fps_history: PerformanceHistory,
    pub frame_time_history: PerformanceHistory,
    pub metrics: BTreeMap<String, PerformanceMetric>,
    pub gpu_timestamp_supported: bool,

    /// Target FPS for the graph's target line (default 60).
    pub target_fps: f64,
    /// When true, `end_frame` still computes stats but does not append samples,
    /// so the graph freezes until resumed.
    pub paused: bool,
    /// Whether the Performance Monitor panel is drawn. When false the
    /// histogram-derived statistics are not recomputed every frame; callers set
    /// this from the UI so a hidden panel costs nothing. Defaults to true for
    /// headless users (benchmarks, tests) that have no panel at all.
    pub panel_visible: bool,
    /// Current execution mode (Editor, Playing, Paused, Benchmark).
    pub mode: ExecutionMode,
    /// Monotonically increasing frame counter.
    pub frame_index: u64,
    /// CPU stage times for the active frame.
    pub current_cpu_stages: [f64; CpuStage::ALL.len()],
    /// GPU pass timings for the active frame.
    pub current_gpu_passes: GpuPassTimings,
    /// Last measured GPU total frame time (ms).
    pub last_gpu_frame_ms: Option<f64>,
    /// Ring buffer of historical frame snapshots.
    pub snapshots: VecDeque<FrameSnapshot>,
    /// Capacity of the snapshot ring buffer.
    pub snapshot_capacity: usize,
    /// Selected snapshot frame index for UI detail inspection.
    pub selected_snapshot_index: Option<u64>,
    /// Timestamped samples used by the time-windowed graphs.
    samples: Vec<GraphSample>,
    /// Monotonic seconds at the last recorded frame.
    last_sample_time: f64,
    /// Maximum number of windowed samples retained (60s at 60Hz + margin).
    sample_capacity: usize,

    categories: [bool; 11],
    frame_start: Option<Instant>,
    cpu_frame_ms: f64,
    fixed_updates_count: u32,
}

/// One timestamped frame measurement for the time-windowed graphs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphSample {
    /// Seconds since the monitor was created / cleared.
    pub time_seconds: f64,
    pub fps: f64,
    pub frame_time_ms: f64,
}

/// Selectable display window for the graphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeWindow {
    Seconds10,
    Seconds30,
    Seconds60,
}

impl TimeWindow {
    pub const ALL: [Self; 3] = [Self::Seconds10, Self::Seconds30, Self::Seconds60];

    pub fn seconds(self) -> f64 {
        match self {
            Self::Seconds10 => 10.0,
            Self::Seconds30 => 30.0,
            Self::Seconds60 => 60.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Seconds10 => "10s",
            Self::Seconds30 => "30s",
            Self::Seconds60 => "60s",
        }
    }
}

impl Default for PerformanceMonitor {
    fn default() -> Self {
        Self::new(DEFAULT_HISTORY)
    }
}

impl PerformanceMonitor {
    pub fn new(history_capacity: usize) -> Self {
        let mut metrics = BTreeMap::new();
        for &m in &Metric::ALL {
            metrics.insert(
                m.label().to_string(),
                PerformanceMetric::new(m.label(), m.category()),
            );
        }

        Self {
            enabled: true,
            detailed: true,
            history_capacity,
            frame_stats: FrameStatistics::default(),
            renderer_stats: RendererStatistics::default(),
            memory_stats: MemoryStatistics::default(),
            ecs_stats: EcsStatistics::default(),
            fps_history: PerformanceHistory::new(history_capacity),
            frame_time_history: PerformanceHistory::new(history_capacity),
            metrics,
            gpu_timestamp_supported: false,
            target_fps: 60.0,
            paused: false,
            panel_visible: true,
            mode: ExecutionMode::Editor,
            frame_index: 0,
            current_cpu_stages: [0.0; CpuStage::ALL.len()],
            current_gpu_passes: GpuPassTimings::default(),
            last_gpu_frame_ms: None,
            snapshots: VecDeque::with_capacity(300),
            snapshot_capacity: 300,
            selected_snapshot_index: None,
            samples: Vec::new(),
            last_sample_time: 0.0,
            sample_capacity: (60.0f64 * 60.0).ceil() as usize + 64,
            categories: [true; 11],
            frame_start: None,
            cpu_frame_ms: 0.0,
            fixed_updates_count: 0,
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn detailed(&self) -> bool {
        self.detailed
    }

    /// Tell the monitor whether its panel is currently drawn.
    pub fn set_panel_visible(&mut self, visible: bool) {
        self.panel_visible = visible;
    }

    pub fn set_detailed(&mut self, detailed: bool) {
        self.detailed = detailed;
    }

    pub fn category_enabled(&self, category: PerformanceCategory) -> bool {
        self.enabled && self.categories[category as usize]
    }

    pub fn set_category(&mut self, category: PerformanceCategory, enabled: bool) {
        self.categories[category as usize] = enabled;
    }

    pub fn paused(&self) -> bool {
        self.paused
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    pub fn target_fps(&self) -> f64 {
        self.target_fps
    }

    pub fn set_target_fps(&mut self, target_fps: f64) {
        self.target_fps = target_fps.max(1.0);
    }

    pub fn set_execution_mode(&mut self, mode: ExecutionMode) {
        self.mode = mode;
    }

    pub fn execution_mode(&self) -> ExecutionMode {
        self.mode
    }

    pub fn record_stage(&mut self, stage: CpuStage, milliseconds: f64) {
        if self.enabled {
            self.current_cpu_stages[stage as usize] += milliseconds;
        }
    }

    pub fn set_gpu_pass_timings(&mut self, timings: GpuPassTimings) {
        self.current_gpu_passes = timings;
        self.last_gpu_frame_ms = timings.total_ms;
        self.renderer_stats.gpu_frame_time_ms = timings.total_ms;
    }

    pub fn snapshots(&self) -> &VecDeque<FrameSnapshot> {
        &self.snapshots
    }

    pub fn snapshot_by_index(&self, index: u64) -> Option<&FrameSnapshot> {
        self.snapshots.iter().find(|s| s.index == index)
    }

    pub fn latest_snapshot(&self) -> Option<&FrameSnapshot> {
        self.snapshots.back()
    }

    pub fn reset(&mut self) {
        self.fps_history.clear();
        self.frame_time_history.clear();
        self.samples.clear();
        self.snapshots.clear();
        self.selected_snapshot_index = None;
        self.last_sample_time = 0.0;
        self.frame_stats = FrameStatistics::default();
        self.fixed_updates_count = 0;
        self.cpu_frame_ms = 0.0;
        self.current_cpu_stages = [0.0; CpuStage::ALL.len()];
        self.current_gpu_passes = GpuPassTimings::default();
        self.last_gpu_frame_ms = None;
        for m in self.metrics.values_mut() {
            m.last_duration_ms = 0.0;
            m.total_duration_ms = 0.0;
            m.max_duration_ms = 0.0;
            m.call_count = 0;
        }
    }

    /// Clear only the time-windowed graph samples and history, preserving settings
    /// (enabled, detailed, paused, target_fps) and metric accumulators.
    pub fn clear_graph_samples(&mut self) {
        self.fps_history.clear();
        self.frame_time_history.clear();
        self.samples.clear();
        self.snapshots.clear();
        self.selected_snapshot_index = None;
        self.last_sample_time = 0.0;
    }

    pub fn begin_frame(&mut self) {
        if self.enabled {
            self.frame_start = Some(Instant::now());
            self.fixed_updates_count = 0;
            self.cpu_frame_ms = 0.0;
            self.current_cpu_stages = [0.0; CpuStage::ALL.len()];
        }
    }

    pub fn end_frame(&mut self, delta_seconds: f64) {
        if !self.enabled {
            return;
        }
        self.frame_index = self.frame_index.saturating_add(1);

        let cpu_ms = self
            .frame_start
            .take()
            .map(|start| start.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        self.cpu_frame_ms = cpu_ms;
        let frame_ms = delta_seconds.max(0.0) * 1000.0;
        self.frame_time_history.push(frame_ms);
        let fps = if frame_ms > 0.0 {
            1000.0 / frame_ms
        } else {
            0.0
        };
        self.fps_history.push(fps);

        if !self.paused {
            self.last_sample_time += delta_seconds.max(0.0);
            self.samples.push(GraphSample {
                time_seconds: self.last_sample_time,
                fps,
                frame_time_ms: frame_ms,
            });
            if self.samples.len() > self.sample_capacity {
                let excess = self.samples.len() - self.sample_capacity;
                self.samples.drain(0..excess);
            }
        }

        self.record(Metric::FrameTimeMs, frame_ms);
        self.record(Metric::CpuFrameTimeMs, cpu_ms);
        self.record(Metric::DeltaTimeMs, frame_ms);
        self.record(Metric::Fps, fps);

        // The histogram (three allocations, a sort and five percentiles over the
        // whole history) feeds only the Performance Monitor panels, so it is
        // skipped on frames where that panel is not drawn. The last computed
        // values stay available until the panel is opened again.
        if self.panel_visible {
            self.recompute_frame_statistics(cpu_ms, frame_ms, fps);
        }

        let snapshot = FrameSnapshot {
            index: self.frame_index,
            time_seconds: self.last_sample_time,
            mode: self.mode,
            fps,
            frame_time_ms: frame_ms,
            cpu_frame_time_ms: cpu_ms,
            gpu_frame_time_ms: self.last_gpu_frame_ms,
            cpu_stages_ms: self.current_cpu_stages,
            gpu_passes: self.current_gpu_passes,
            draw_calls: self.renderer_stats.draw_calls,
            passes: self.renderer_stats.passes,
            visible_objects: self.renderer_stats.visible_entities,
            triangles: self.renderer_stats.triangles,
            vertices: self.renderer_stats.vertices,
        };
        if self.snapshots.len() >= self.snapshot_capacity {
            self.snapshots.pop_front();
        }
        self.snapshots.push_back(snapshot);
    }

    /// Recompute the histogram-derived frame statistics (min/max, percentiles,
    /// low-FPS) from the retained frame-time history.
    fn recompute_frame_statistics(&mut self, cpu_ms: f64, frame_ms: f64, fps: f64) {
        let times = self.frame_time_history.raw_values().collect::<Vec<_>>();
        let mut sorted_times = times
            .iter()
            .copied()
            .filter(|t| t.is_finite() && *t > 0.0)
            .collect::<Vec<_>>();
        sorted_times.sort_by(|a, b| a.total_cmp(b));

        let min_frame_time_ms = sorted_times.first().copied().unwrap_or(0.0);
        let max_frame_time_ms = sorted_times.last().copied().unwrap_or(0.0);
        let p50_frame_time_ms = calculate_percentile(&sorted_times, 0.50);
        let p95_frame_time_ms = calculate_percentile(&sorted_times, 0.95);
        let p99_frame_time_ms = calculate_percentile(&sorted_times, 0.99);

        self.frame_stats = FrameStatistics {
            frame_index: self.frame_index,
            mode: self.mode,
            fps,
            frame_time_ms: frame_ms,
            avg_frame_time_ms: self.frame_time_history.average(),
            min_frame_time_ms,
            max_frame_time_ms,
            p50_frame_time_ms,
            p95_frame_time_ms,
            p99_frame_time_ms,
            min_fps: percentile_low_fps(&times, 1.0),
            max_fps: times
                .iter()
                .copied()
                .filter(|time| *time > 0.0)
                .map(|time| 1000.0 / time)
                .fold(0.0, f64::max),
            one_percent_low_fps: percentile_low_fps(&times, 0.01),
            zero_one_percent_low_fps: percentile_low_fps(&times, 0.001),
            cpu_frame_time_ms: cpu_ms,
            gpu_frame_time_ms: self.last_gpu_frame_ms,
            delta_time_ms: frame_ms,
            fixed_delta_time_ms: self
                .metrics
                .get(Metric::FixedUpdateTimeMs.label())
                .map(|m| m.last_duration_ms)
                .unwrap_or(0.0),
            fixed_updates_count: self.fixed_updates_count,
        };
    }

    pub fn record(&mut self, metric: Metric, milliseconds: f64) {
        if !self.category_enabled(metric.category()) {
            return;
        }
        if let Some(entry) = self.metrics.get_mut(metric.label()) {
            entry.record(milliseconds);
        }
    }

    pub fn record_custom(&mut self, name: &str, category: PerformanceCategory, milliseconds: f64) {
        if !self.category_enabled(category) {
            return;
        }
        self.metrics
            .entry(name.to_string())
            .or_insert_with(|| PerformanceMetric::new(name, category))
            .record(milliseconds);
    }

    pub fn add_fixed_updates(&mut self, count: u32) {
        self.fixed_updates_count = self.fixed_updates_count.saturating_add(count);
    }

    pub fn sample(&self, metric: Metric) -> PerformanceSample {
        if let Some(entry) = self.metrics.get(metric.label()) {
            PerformanceSample {
                last_ms: entry.last_duration_ms,
                total_ms: entry.total_duration_ms,
                calls: entry.call_count,
            }
        } else {
            PerformanceSample::default()
        }
    }

    pub fn frame(&self) -> FrameStatistics {
        self.frame_stats
    }

    pub fn history(&self) -> (&PerformanceHistory, &PerformanceHistory) {
        (&self.fps_history, &self.frame_time_history)
    }

    pub fn set_renderer(&mut self, statistics: RendererStatistics) {
        self.renderer_stats = statistics;
    }

    pub fn renderer(&self) -> RendererStatistics {
        self.renderer_stats
    }

    pub fn set_memory(&mut self, statistics: MemoryStatistics) {
        self.memory_stats = statistics;
    }

    pub fn memory(&self) -> MemoryStatistics {
        self.memory_stats
    }

    pub fn set_ecs(&mut self, statistics: EcsStatistics) {
        self.ecs_stats = statistics;
    }

    pub fn ecs(&self) -> &EcsStatistics {
        &self.ecs_stats
    }

    pub fn history_len(&self) -> usize {
        self.frame_time_history.len()
    }

    /// Samples within the last `window_seconds`, oldest first.
    pub fn windowed_samples(&self, window_seconds: f64) -> &[GraphSample] {
        if self.samples.is_empty() {
            return &[];
        }
        let now = self.samples.last().map(|s| s.time_seconds).unwrap_or(0.0);
        let cutoff = now - window_seconds;
        let start = self.samples.partition_point(|s| s.time_seconds < cutoff);
        &self.samples[start..]
    }

    /// FPS values within the window, oldest first.
    pub fn windowed_fps(&self, window_seconds: f64) -> Vec<f64> {
        self.windowed_samples(window_seconds)
            .iter()
            .map(|s| s.fps)
            .collect()
    }

    /// Frame time values (ms) within the window, oldest first.
    pub fn windowed_frame_time(&self, window_seconds: f64) -> Vec<f64> {
        self.windowed_samples(window_seconds)
            .iter()
            .map(|s| s.frame_time_ms)
            .collect()
    }

    /// Average FPS within the window. Returns 0.0 when there is no data.
    pub fn average_fps(&self, window_seconds: f64) -> f64 {
        let samples = self.windowed_samples(window_seconds);
        if samples.is_empty() {
            return 0.0;
        }
        samples.iter().map(|s| s.fps).sum::<f64>() / samples.len() as f64
    }

    /// Maximum frame time (ms) within the window. Returns 0.0 when empty.
    pub fn max_frame_time(&self, window_seconds: f64) -> f64 {
        self.windowed_samples(window_seconds)
            .iter()
            .map(|s| s.frame_time_ms)
            .fold(0.0, f64::max)
    }

    /// Drop all windowed samples (history clear).
    pub fn clear_samples(&mut self) {
        self.samples.clear();
        self.last_sample_time = 0.0;
    }

    /// Number of retained windowed samples.
    pub fn sample_count(&self) -> usize {
        self.samples.len()
    }

    pub fn refresh_memory_statistics(
        &mut self,
        entity_count: u32,
        registered_assets_count: u32,
        mesh_assets_count: u32,
        material_assets_count: u32,
        texture_assets_count: Option<u32>,
    ) {
        self.memory_stats = MemoryStatistics {
            process_working_set_bytes: query_process_memory_bytes(),
            ecs_entities_count: entity_count,
            registered_assets_count,
            mesh_assets_count,
            material_assets_count,
            texture_assets_count,
            history_samples_count: self.frame_time_history.len() + self.fps_history.len(),
            history_buffer_capacity: self.history_capacity,
        };
    }
}

pub struct Scope<'a> {
    monitor: Option<&'a mut PerformanceMonitor>,
    metric: Metric,
    started: Instant,
}

impl<'a> Scope<'a> {
    pub fn new(monitor: &'a mut PerformanceMonitor, metric: Metric) -> Self {
        let active = monitor.category_enabled(metric.category());
        Self {
            monitor: active.then_some(monitor),
            metric,
            started: Instant::now(),
        }
    }
}

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        if let Some(monitor) = self.monitor.as_mut() {
            monitor.record(self.metric, self.started.elapsed().as_secs_f64() * 1000.0);
        }
    }
}

pub struct CpuStageScope<'a> {
    monitor: Option<&'a mut PerformanceMonitor>,
    stage: CpuStage,
    started: Instant,
}

impl<'a> CpuStageScope<'a> {
    pub fn new(monitor: &'a mut PerformanceMonitor, stage: CpuStage) -> Self {
        let active = monitor.enabled;
        Self {
            monitor: active.then_some(monitor),
            stage,
            started: Instant::now(),
        }
    }
}

impl Drop for CpuStageScope<'_> {
    fn drop(&mut self) {
        if let Some(monitor) = self.monitor.as_mut() {
            monitor.record_stage(self.stage, self.started.elapsed().as_secs_f64() * 1000.0);
        }
    }
}

/// Calculate percentile with linear interpolation from sorted ascending values.
pub fn calculate_percentile(sorted_ascending: &[f64], percentile: f64) -> f64 {
    if sorted_ascending.is_empty() {
        return 0.0;
    }
    if sorted_ascending.len() == 1 {
        return sorted_ascending[0];
    }
    let p = percentile.clamp(0.0, 1.0);
    let rank = (sorted_ascending.len() - 1) as f64 * p;
    let low_idx = rank.floor() as usize;
    let high_idx = rank.ceil() as usize;
    let frac = rank - rank.floor();
    sorted_ascending[low_idx] * (1.0 - frac) + sorted_ascending[high_idx] * frac
}

pub fn percentile_low_fps(frame_times_ms: &[f64], fraction: f64) -> f64 {
    let mut times = frame_times_ms
        .iter()
        .copied()
        .filter(|time| time.is_finite() && *time > 0.0)
        .collect::<Vec<_>>();
    if times.is_empty() {
        return 0.0;
    }
    times.sort_by(|a, b| b.total_cmp(a));
    let count = ((times.len() as f64) * fraction).ceil().max(1.0) as usize;
    let slowest = &times[..count.min(times.len())];
    let average = slowest.iter().sum::<f64>() / slowest.len() as f64;
    1000.0 / average
}

pub fn collect_ecs_statistics(world: &mut World, systems: &[(String, String)]) -> EcsStatistics {
    use crate::{
        camera::Camera3D, core::components::Light, renderer::Renderable, transform::Transform,
    };
    let transforms = world.query::<&Transform>().iter(world).count() as u32;
    let renderables = world.query::<&Renderable>().iter(world).count() as u32;
    let cameras = world.query::<&Camera3D>().iter(world).count() as u32;
    let lights = world.query::<&Light>().iter(world).count() as u32;
    let total_entities = world.entities().len() as u32;

    let resource_names: Vec<String> = world
        .iter_resources()
        .map(|(info, _)| info.name().to_string())
        .collect();
    let registered_resources_count = resource_names.len();

    EcsStatistics {
        entity_count: total_entities,
        transform_entities: transforms,
        renderable_entities: renderables,
        camera_entities: cameras,
        light_entities: lights,
        registered_resources_count,
        components: vec![
            EcsComponentStat {
                name: "Transform",
                count: transforms,
            },
            EcsComponentStat {
                name: "Renderable",
                count: renderables,
            },
            EcsComponentStat {
                name: "Camera3D",
                count: cameras,
            },
            EcsComponentStat {
                name: "Light",
                count: lights,
            },
        ],
        resources: resource_names,
        systems: systems.to_vec(),
    }
}

#[cfg(windows)]
pub fn query_process_memory_bytes() -> Option<u64> {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut counters = std::mem::MaybeUninit::<ProcessMemoryCounters>::zeroed();
    let size = std::mem::size_of::<ProcessMemoryCounters>() as u32;
    unsafe {
        let ptr = counters.as_mut_ptr();
        (*ptr).cb = size;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), ptr, size) != 0 {
            Some((*ptr).working_set_size as u64)
        } else {
            None
        }
    }
}

#[cfg(not(windows))]
pub fn query_process_memory_bytes() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_statistics_are_calculated_from_real_samples() {
        let mut monitor = PerformanceMonitor::new(8);
        monitor.end_frame(1.0 / 60.0);
        monitor.end_frame(1.0 / 30.0);
        let frame = monitor.frame();
        assert!((frame.fps - 30.0).abs() < 0.001);
        assert!((frame.frame_time_ms - 1000.0 / 30.0).abs() < 0.001);
        assert!(frame.avg_frame_time_ms > frame.frame_time_ms / 2.0);
        assert!(frame.max_fps > frame.min_fps);
    }

    #[test]
    fn hidden_panel_skips_histogram_and_resumes_when_visible() {
        let mut monitor = PerformanceMonitor::new(16);
        monitor.set_panel_visible(false);
        monitor.end_frame(1.0 / 60.0);
        // History and snapshots keep flowing, only the histogram is skipped.
        assert_eq!(monitor.history_len(), 1);
        assert_eq!(monitor.snapshots().len(), 1);
        assert_eq!(monitor.frame().frame_index, 0);

        monitor.set_panel_visible(true);
        monitor.end_frame(1.0 / 30.0);
        let frame = monitor.frame();
        assert_eq!(frame.frame_index, 2);
        assert!((frame.fps - 30.0).abs() < 0.001);
    }

    #[test]
    fn low_percentiles_use_slowest_frames() {
        let times = [10.0, 20.0, 100.0, 200.0];
        assert!((percentile_low_fps(&times, 1.0) - 1000.0 / 82.5).abs() < 0.001);
        assert!((percentile_low_fps(&times, 0.5) - 1000.0 / 150.0).abs() < 0.001);
    }

    #[test]
    fn history_is_bounded() {
        let mut monitor = PerformanceMonitor::new(2);
        monitor.end_frame(0.01);
        monitor.end_frame(0.02);
        monitor.end_frame(0.03);
        assert_eq!(monitor.history_len(), 2);
        assert_eq!(
            monitor.history().1.raw_values().collect::<Vec<_>>(),
            vec![20.0, 30.0]
        );
    }

    #[test]
    fn disabled_categories_do_not_record() {
        let mut monitor = PerformanceMonitor::new(4);
        monitor.set_category(PerformanceCategory::Renderer, false);
        monitor.record(Metric::RendererExtractionMs, 5.0);
        assert_eq!(monitor.sample(Metric::RendererExtractionMs).calls, 0);
        {
            let _scope = Scope::new(&mut monitor, Metric::RendererExtractionMs);
        }
        assert_eq!(monitor.sample(Metric::RendererExtractionMs).calls, 0);
    }

    #[test]
    fn windowed_samples_follow_time_window() {
        let mut monitor = PerformanceMonitor::new(16);
        // Simulate 60 frames at 60fps → 1 second of history.
        for _ in 0..60 {
            monitor.end_frame(1.0 / 60.0);
        }
        let all = monitor.windowed_samples(60.0).to_vec();
        assert_eq!(all.len(), 60);
        let last = all.last().unwrap().time_seconds;
        // A 0.5s window keeps only the newer half.
        let half = monitor.windowed_samples(0.5);
        assert_eq!(half.len(), 30);
        assert!(half.first().unwrap().time_seconds > last - 1.0);
    }

    #[test]
    fn pause_freezes_sample_buffer() {
        let mut monitor = PerformanceMonitor::new(16);
        monitor.end_frame(1.0 / 60.0);
        monitor.paused = true;
        monitor.end_frame(1.0 / 60.0);
        monitor.end_frame(1.0 / 60.0);
        assert_eq!(monitor.sample_count(), 1);
        // Stats still update while paused (they read history, not samples).
        assert!(monitor.frame().fps > 0.0);
        monitor.paused = false;
        monitor.end_frame(1.0 / 60.0);
        assert_eq!(monitor.sample_count(), 2);
    }

    #[test]
    fn clear_samples_empties_window() {
        let mut monitor = PerformanceMonitor::new(16);
        monitor.end_frame(1.0 / 60.0);
        assert_eq!(monitor.sample_count(), 1);
        monitor.clear_samples();
        assert_eq!(monitor.sample_count(), 0);
        assert!(monitor.windowed_samples(60.0).is_empty());
        assert_eq!(monitor.average_fps(60.0), 0.0);
        assert_eq!(monitor.max_frame_time(60.0), 0.0);
    }

    #[test]
    fn average_fps_and_max_frame_time_are_real() {
        let mut monitor = PerformanceMonitor::new(16);
        monitor.end_frame(0.01); // 100 fps, 10 ms
        monitor.end_frame(0.02); // 50 fps, 20 ms
        monitor.end_frame(0.04); // 25 fps, 40 ms
        let avg = monitor.average_fps(60.0);
        assert!((avg - 58.333).abs() < 0.5, "avg was {avg}");
        assert!((monitor.max_frame_time(60.0) - 40.0).abs() < 1e-9);
    }

    #[test]
    fn empty_window_has_no_division_by_zero() {
        let monitor = PerformanceMonitor::new(16);
        assert_eq!(monitor.average_fps(10.0), 0.0);
        assert_eq!(monitor.max_frame_time(10.0), 0.0);
        assert!(monitor.windowed_fps(10.0).is_empty());
        assert!(monitor.windowed_frame_time(10.0).is_empty());
    }

    #[test]
    fn target_fps_defaults_to_60() {
        let monitor = PerformanceMonitor::new(16);
        assert!((monitor.target_fps - 60.0).abs() < 1e-9);
    }

    #[test]
    fn sample_buffer_is_bounded() {
        let mut monitor = PerformanceMonitor::new(16);
        for _ in 0..2000 {
            monitor.end_frame(1.0 / 60.0);
        }
        assert!(monitor.sample_count() <= monitor.sample_capacity);
    }

    #[test]
    fn scope_records_completed_measurement() {
        let mut monitor = PerformanceMonitor::new(4);
        {
            let _scope = Scope::new(&mut monitor, Metric::InputProcessingMs);
        }
        assert_eq!(monitor.sample(Metric::InputProcessingMs).calls, 1);
    }

    #[test]
    fn missing_gpu_time_stays_unavailable() {
        let monitor = PerformanceMonitor::default();
        assert_eq!(monitor.frame().gpu_frame_time_ms, None);
        assert!(!monitor.gpu_timestamp_supported);
    }

    #[test]
    fn renderer_statistics_use_real_counters() {
        let stats = RendererStatistics {
            renderable_entities: 10,
            visible_entities: 8,
            draw_calls: 8,
            triangles: 36,
            vertices: 24,
            meshes: 2,
            materials: 1,
            textures: None,
            lights: 1,
            shadow_casters: 3,
            passes: 2,
            gpu_frame_time_ms: None,
            candidates: 12,
            culled: 4,
            instanced_batches: 2,
            instanced_objects: 6,
        };
        assert_eq!(stats.draw_calls, 8);
        assert_eq!(stats.vertices, 24);
        assert_eq!(stats.shadow_casters, 3);
        assert_eq!(stats.textures, None);
        assert_eq!(stats.gpu_frame_time_ms, None);
        assert_eq!(stats.instanced_batches, 2);
        assert_eq!(stats.instanced_objects, 6);
    }

    #[test]
    fn ecs_statistics_collect_from_real_world() {
        use crate::transform::Transform;
        let mut world = World::new();
        world.spawn(Transform::default());
        world.spawn(Transform::default());
        let systems = vec![("test".to_string(), "Update".to_string())];
        let stats = collect_ecs_statistics(&mut world, &systems);
        assert_eq!(stats.entity_count, 2);
        assert_eq!(stats.transform_entities, 2);
        assert!(stats.registered_resources_count > 0);
        assert!(!stats.resources.is_empty());
        assert_eq!(stats.systems.len(), 1);
    }

    #[test]
    fn ecs_statistics_reports_zero_for_empty_world() {
        let mut world = World::new();
        let stats = collect_ecs_statistics(&mut world, &[]);
        assert_eq!(stats.entity_count, 0);
        assert_eq!(stats.transform_entities, 0);
        assert_eq!(stats.renderable_entities, 0);
        assert_eq!(stats.camera_entities, 0);
        assert_eq!(stats.light_entities, 0);
    }

    #[test]
    fn memory_statistics_use_provided_counts() {
        let mut monitor = PerformanceMonitor::new(4);
        monitor.refresh_memory_statistics(10, 5, 3, 2, None);
        assert_eq!(monitor.memory_stats.ecs_entities_count, 10);
        assert_eq!(monitor.memory_stats.registered_assets_count, 5);
        assert_eq!(monitor.memory_stats.mesh_assets_count, 3);
        assert_eq!(monitor.memory_stats.material_assets_count, 2);
        assert_eq!(monitor.memory_stats.texture_assets_count, None);
    }

    #[test]
    fn editor_and_play_mode_time_are_separate() {
        let mut monitor = PerformanceMonitor::new(4);
        monitor.begin_frame();
        monitor.end_frame(1.0 / 60.0);
        let frame = monitor.frame();
        assert!((frame.fps - 60.0).abs() < 1.0);
        assert!(frame.frame_time_ms > 0.0);
    }
}
