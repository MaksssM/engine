use std::{sync::Arc, time::Duration};

use glam::Vec3;
use tracing::{info, warn};
use winit::{
    application::ApplicationHandler,
    event::{ElementState, MouseButton, StartCause, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::PhysicalKey,
    window::{Window, WindowId},
};

use crate::{
    camera::{Camera3D, CameraController},
    core::{lifecycle::GameLoop, resources::init_core_resources, systems::SystemStage},
    ecs::Ecs,
    editor::Editor,
    events::{EventCursor, Events},
    input::{MouseButton as EngineMouseButton, UiInput},
    performance::{Metric, PerformanceMonitor},
    quality::QualityPreset,
    renderer::{
        GpuMemorySnapshot, RenderSnapshot, Renderable, Renderer, collect_renderable_gpu_keys_into,
    },
    time::{Clock, FixedTimestep, FpsMeter},
    transform::Transform,
};

pub fn run() -> Result<(), winit::error::EventLoopError> {
    init_logging();
    let project_paths = match crate::project_paths::discover_at_startup() {
        Ok(project_paths) => project_paths,
        Err(error) => {
            eprintln!("failed to resolve project root: {error}");
            std::process::exit(2);
        }
    };
    info!(
        project_root = %project_paths.project_root.display(),
        asset_database = %project_paths.asset_database_path.display(),
        imported = %project_paths.imported_root.display(),
        cache = %project_paths.cache_root.display(),
        "resolved project paths"
    );
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = EngineApp {
        project_paths: Some(project_paths),
        ..Default::default()
    };
    event_loop.run_app(&mut app)
}

/// P5.7.2 Stage 3 refresh decision: update the stored GPU memory snapshot
/// only while the Performance Monitor panel is visible. `build` runs at most
/// once and only when the panel is visible and a renderer exists. A missing
/// renderer stores `None`; a hidden panel leaves the previous value as-is.
fn refresh_gpu_memory_snapshot(
    monitor: &mut PerformanceMonitor,
    perf_panel_visible: bool,
    renderer_available: bool,
    build: impl FnOnce() -> GpuMemorySnapshot,
) {
    if !perf_panel_visible {
        return;
    }
    monitor.set_gpu_memory(renderer_available.then(build));
}

fn init_logging() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false)
        .init();
}

#[derive(Default)]
struct EngineApp {
    window: Option<Arc<Window>>,
    window_id: Option<WindowId>,
    renderer: Option<Renderer>,
    clock: Option<Clock>,
    timestep: Option<FixedTimestep>,
    fps: FpsMeter,
    ecs: Ecs,
    scene_manager: crate::scene::SceneManager,
    debug_overlay: bool,
    wireframe_mode: bool,
    mouse: UiInput,
    show_debug_panel: bool,
    show_quality_panel: bool,
    show_camera_panel: bool,
    // UI state - now handled by renderer's UI system
    quality_preset_index: usize,
    editor: Option<Editor>,
    /// Runtime system lifecycle shared by editor and future game mode.
    game_loop: GameLoop,
    window_event_cursor: EventCursor,
    performance: PerformanceMonitor,
    /// Project asset database, loaded once at startup (before the
    /// editor exists) and threaded into the editor each frame. The
    /// app is its single owner; the editor never loads its own copy.
    asset_context: crate::asset_database::AssetDatabase,
    /// True when the startup database load failed for an existing
    /// file: the in-memory database then stays read-only so a failed
    /// load can never clobber the on-disk file with an empty one.
    asset_context_load_failed: bool,
    /// Reused across frames so render extraction does not allocate a fresh
    /// renderable vector every frame.
    render_snapshot: RenderSnapshot,
    /// Reused by GPU cleanup for the same reason.
    gpu_keys: Vec<(u64, u64)>,
    /// Project paths resolved in `run()` before the event loop;
    /// `None` only for a default-constructed app that never runs.
    project_paths: Option<crate::project_paths::ProjectPaths>,
    /// VSync state last applied to the renderer surface; `None` until
    /// the first frame with both renderer and editor present.
    applied_vsync: Option<bool>,
}

impl ApplicationHandler for EngineApp {
    fn new_events(&mut self, _event_loop: &ActiveEventLoop, cause: StartCause) {
        if matches!(cause, StartCause::Init) {
            info!("starting engine");
        }
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attributes = Window::default_attributes().with_title("Rust Engine");
        match event_loop.create_window(attributes) {
            Ok(window) => {
                init_core_resources(&mut self.ecs.world);
                self.ecs
                    .world
                    .insert_resource(Events::<WindowEvent>::default());
                self.game_loop.scheduler.add_fn(
                    "Transform propagation",
                    SystemStage::PostUpdate,
                    |world| crate::transform::propagate_transforms(world),
                );
                self.window_id = Some(window.id());
                let window = Arc::new(window);
                let preset = QualityPreset::from_environment();
                let settings = preset.settings();
                info!(
                    ?preset,
                    render_scale = settings.render_scale_percent,
                    texture_lod_bias = settings.texture_lod_bias,
                    post_processing = settings.post_processing,
                    ?settings.shadow_quality,
                    shadow_map_resolution = settings.shadow_map_resolution,
                    msaa_samples = settings.msaa_samples,
                    "using render quality preset"
                );
                match pollster::block_on(Renderer::new(Arc::clone(&window), preset)) {
                    Ok(renderer) => {
                        let paths = self
                            .project_paths
                            .clone()
                            .expect("resolved in run() before event loop");
                        let (asset_context, asset_context_load_failed) =
                            load_asset_context_paths(&paths);
                        self.asset_context = asset_context;
                        self.asset_context_load_failed = asset_context_load_failed;
                        let editor =
                            Editor::new(&window, &renderer.device, renderer.config.format, &paths);
                        let cube_mesh = renderer.cube_mesh();
                        let cube_material = renderer.cube_material();
                        let red_material = renderer.red_material();
                        let green_material = renderer.green_material();
                        let blue_material = renderer.blue_material();
                        // Build the stored startup scene fully specified
                        // (components, scales, materials, light) so it
                        // matches the live ECS entities created by
                        // spawn_active below; the play-mode snapshot /
                        // restore cycle then round-trips the same scene.
                        // The ECS post-processing loop below only mirrors
                        // these values and attaches the immediate
                        // Renderable (and the light's GlobalTransform).
                        let mut startup_scene = crate::scene::Scene::new();
                        let startup_meshes: [([f32; 3], [f32; 3], &str); 5] = [
                            ([0.0, -1.0, 0.0], [4.0, 0.2, 4.0], "builtin/color"),
                            ([0.0, 0.5, 0.0], [1.0, 1.0, 1.0], "builtin/blue"),
                            ([-2.5, 0.5, -1.0], [0.6; 3], "builtin/red"),
                            ([2.5, 0.5, 1.0], [0.6; 3], "builtin/green"),
                            ([0.0, 0.5, -2.5], [0.6; 3], "builtin/color"),
                        ];
                        for (i, (pos, scale, material_path)) in
                            startup_meshes.into_iter().enumerate()
                        {
                            startup_scene.add_entity(
                                format!("scene-{i}"),
                                glam::Vec3::from_array(pos),
                                None,
                            );
                            let entity = &mut startup_scene.entities[i];
                            entity.scale = scale;
                            entity.components.mesh_filter =
                                Some(crate::core::components::MeshFilter {
                                    mesh_path: "builtin/cube".into(),
                                });
                            entity.components.mesh_renderer =
                                Some(crate::core::components::MeshRenderer {
                                    material_path: material_path.into(),
                                    ..Default::default()
                                });
                        }
                        // Directional key light so the startup scene actually
                        // casts shadows. Without a shadow-casting directional
                        // light the render snapshot has `directional_light =
                        // None`, `encode_shadow_pass` returns early, and the
                        // shaders keep `params.w == 0` (full visibility).
                        let light_index = startup_scene.entities.len();
                        startup_scene.add_entity(
                            format!("scene-{light_index}"),
                            glam::Vec3::new(0.0, 6.0, 4.0),
                            None,
                        );
                        startup_scene.entities[light_index].rotation =
                            glam::Quat::from_rotation_x(-std::f32::consts::FRAC_PI_4).to_array();
                        startup_scene.entities[light_index].scale = [0.6; 3];
                        startup_scene.entities[light_index].components.light =
                            Some(crate::core::components::Light::default());
                        self.scene_manager.insert("startup", startup_scene);
                        self.scene_manager.activate("startup");
                        self.renderer = Some(renderer);
                        let entities = self
                            .scene_manager
                            .spawn_active(&mut self.ecs.world)
                            .unwrap_or_default()
                            .to_vec();
                        for (index, entity) in entities.iter().enumerate() {
                            let mut transform =
                                self.ecs.world.get::<Transform>(*entity).copied().unwrap();
                            if index == 0 {
                                transform.scale = glam::Vec3::new(4.0, 0.2, 4.0);
                            } else if index == 1 {
                                transform.scale = glam::Vec3::ONE;
                            } else {
                                transform.scale = glam::Vec3::splat(0.6);
                            }
                            let material = match index {
                                0 => cube_material,
                                1 => blue_material,
                                2 => red_material,
                                3 => green_material,
                                _ => cube_material,
                            };
                            let mut components = (
                                crate::ecs::Name(format!("scene-{index}")),
                                transform,
                                Renderable {
                                    mesh: cube_mesh,
                                    material,
                                },
                            );
                            // The last startup entity is the directional light:
                            // point it down at the cubes so shadows are cast.
                            if index == entities.len() - 1 {
                                components.1.rotation =
                                    glam::Quat::from_rotation_x(-std::f32::consts::FRAC_PI_4);
                                self.ecs.world.entity_mut(*entity).insert((
                                    components.0,
                                    components.1,
                                    crate::core::components::Light::default(),
                                    crate::transform::GlobalTransform::default(),
                                ));
                            } else {
                                self.ecs.world.entity_mut(*entity).insert(components);
                            }
                        }
                        let camera_position = glam::Vec3::new(0.0, 3.0, 6.0);
                        let camera = self.ecs.spawn((
                            Camera3D::default(),
                            CameraController::default(),
                            Transform::from_translation(camera_position),
                        ));
                        info!(?camera, "ECS camera spawned");
                        self.editor = Some(editor);
                        self.window = Some(window.clone());
                        self.clock = Some(Clock::new());
                        self.timestep =
                            Some(FixedTimestep::new(Duration::from_secs_f64(1.0 / 60.0)));
                        info!("window and renderer created");
                    }
                    Err(error) => warn!(?error, "failed to create renderer"),
                }
            }
            Err(error) => warn!(?error, "failed to create window"),
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if self.window_id != Some(window_id) {
            return;
        }

        if let (Some(editor), Some(window)) = (self.editor.as_mut(), self.window.as_ref()) {
            if editor.on_window_event(window, &event) {
                return;
            }
        }

        match event {
            WindowEvent::CloseRequested => {
                info!("shutting down engine");
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.resize(size);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if let Some(mut input) = self
                    .ecs
                    .world
                    .get_resource_mut::<crate::core::resources::EngineInput>()
                {
                    let button = match button {
                        MouseButton::Left => EngineMouseButton::Left,
                        MouseButton::Right => EngineMouseButton::Right,
                        MouseButton::Middle => EngineMouseButton::Middle,
                        MouseButton::Back => EngineMouseButton::Other(3),
                        MouseButton::Forward => EngineMouseButton::Other(4),
                        MouseButton::Other(value) => EngineMouseButton::Other(value),
                    };
                    if matches!(state, ElementState::Pressed) {
                        input.state.press_mouse(button);
                    } else {
                        input.state.release_mouse(button);
                    }
                }
                self.sync_ui_input();
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(mut input) = self
                    .ecs
                    .world
                    .get_resource_mut::<crate::core::resources::EngineInput>()
                {
                    input
                        .state
                        .set_mouse_position(position.x as f32, position.y as f32);
                }
                self.sync_ui_input();
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (x, y) = match delta {
                    winit::event::MouseScrollDelta::LineDelta(x, y) => (x, y),
                    winit::event::MouseScrollDelta::PixelDelta(position) => {
                        (position.x as f32, position.y as f32)
                    }
                };
                if let Some(mut input) = self
                    .ecs
                    .world
                    .get_resource_mut::<crate::core::resources::EngineInput>()
                {
                    input.state.add_mouse_wheel(x, y);
                }
                self.sync_ui_input();
            }
            WindowEvent::RedrawRequested => self.update(),
            other => {
                if let Some(mut events) = self.ecs.world.get_resource_mut::<Events<WindowEvent>>() {
                    events.send(other);
                }
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

/// Load the project asset database once (payloads restored through
/// storage, so imported assets resolve after a restart). A missing
/// database file is a fresh project: empty and writable, first save
/// creates it. Any other failure (unreadable/corrupt existing file,
/// storage open failure) yields an empty database flagged
/// load-failed so gated saves refuse to overwrite the on-disk file.
fn load_asset_context_paths(
    paths: &crate::project_paths::ProjectPaths,
) -> (crate::asset_database::AssetDatabase, bool) {
    load_asset_context_at(&paths.asset_database_path, paths.storage_config())
}

/// Testable startup path: load the database from `db_path` and, when
/// it loaded successfully, reconcile the derived storage index
/// against it (the database is the source of truth; a missing,
/// corrupt, or stale index is rebuilt from it). Reconciliation
/// failures are diagnosed but do not fail the load — the in-memory
/// database and payloads are still valid, and the next startup retries.
fn load_asset_context_at(
    db_path: &std::path::Path,
    storage_config: crate::asset_storage::AssetStorageConfig,
) -> (crate::asset_database::AssetDatabase, bool) {
    if !db_path.exists() {
        warn!(
            path = %db_path.display(),
            "asset database not found; starting with an empty database (first save creates it)"
        );
        return (crate::asset_database::AssetDatabase::default(), false);
    }
    let mut storage = match crate::asset_storage::AssetStorage::new(storage_config) {
        Ok(storage) => storage,
        Err(error) => {
            warn!(
                ?error,
                "failed to open asset storage for database load; starting with an empty read-only database"
            );
            return (crate::asset_database::AssetDatabase::default(), true);
        }
    };
    match crate::asset_database::AssetDatabase::load_from_file_with_storage(db_path, &storage) {
        Ok(db) => {
            match db.reconcile_storage_index(&mut storage) {
                Ok(Some(report)) => info!(
                    indexed = report.indexed,
                    missing_payloads = report.missing_payloads,
                    dropped_entries = report.dropped_entries,
                    "asset storage index reconciled with the asset database"
                ),
                Ok(None) => {}
                Err(error) => warn!(
                    ?error,
                    "failed to reconcile asset storage index with the asset database; \
                     continuing with the in-memory index"
                ),
            }
            if !db.external_internal_path_assets.is_empty() {
                warn!(
                    count = db.external_internal_path_assets.len(),
                    "asset database contains assets with external legacy internal_path values; \
                     they are preserved verbatim, never used for managed storage I/O, \
                     and recover by reimport from their source_path"
                );
            }
            (db, false)
        }
        Err(error) => {
            warn!(?error, path = %db_path.display(), "failed to load asset database; starting with an empty read-only database");
            (crate::asset_database::AssetDatabase::default(), true)
        }
    }
}

/// Play-mode transition core over `(&mut SceneManager, &mut World)`:
/// enters play from `snapshot` (when supplied) or stops play,
/// matching `want_playing` against the manager state. Returns
/// whether play is active afterwards. (`SceneManager::enter_play` /
/// `stop_play` are already free-standing; this is the glue the app's
/// `EngineMode` resource sync delegates to.)
pub(crate) fn sync_play_mode_with(
    manager: &mut crate::scene::SceneManager,
    world: &mut bevy_ecs::world::World,
    want_playing: bool,
    snapshot: Option<crate::scene::Scene>,
) -> Result<bool, String> {
    if want_playing && !manager.is_playing() {
        match snapshot {
            Some(snapshot) => {
                if !manager.enter_play(world, snapshot) {
                    return Err(manager
                        .take_last_play_error()
                        .unwrap_or_else(|| "enter_play failed".into()));
                }
            }
            None => {
                return Err(
                    "play requested without a scene snapshot (serialization failed)".into(),
                );
            }
        }
    } else if !want_playing && manager.is_playing() {
        if !manager.stop_play(world) {
            return Err(manager
                .take_last_play_error()
                .unwrap_or_else(|| "stop_play failed".into()));
        }
    }
    Ok(manager.is_playing())
}

/// Reload core over `(&mut SceneManager, &mut World)`: pure unload +
/// respawn of the active scene (serialized refs flow back into the
/// world verbatim; the runtime resolver re-attaches `Renderable`s
/// the same frame). Returns the spawned entity count.
pub(crate) fn reload_active_scene_from(
    manager: &mut crate::scene::SceneManager,
    world: &mut bevy_ecs::world::World,
) -> usize {
    manager.unload_active(world);
    manager
        .spawn_active(world)
        .map(|entities| entities.len())
        .unwrap_or_default()
}

impl EngineApp {
    fn sync_play_mode(&mut self) {
        let requested = self
            .ecs
            .world
            .get_resource::<crate::core::resources::EngineMode>()
            .copied()
            .is_some_and(|mode| {
                matches!(
                    mode,
                    crate::core::resources::EngineMode::Playing
                        | crate::core::resources::EngineMode::Paused
                )
            });
        // Snapshot the live editor world (not the stored scene
        // description) so Play starts from the current edited state
        // and Stop restores exactly that state.
        let mut play_error: Option<String> = None;
        // Degraded fail-stop: Play is gated while the editor world may
        // be inconsistent. Stop is never gated (safe direction).
        let degraded_play = requested
            && !self.scene_manager.is_playing()
            && self
                .editor
                .as_ref()
                .is_some_and(|editor| editor.is_degraded());
        let snapshot = if degraded_play {
            play_error = Some(
                self.editor
                    .as_ref()
                    .and_then(|editor| editor.degraded_cause())
                    .map(|cause| format!("Play blocked: editor is degraded ({cause})"))
                    .unwrap_or_else(|| "Play blocked: editor is degraded".to_string()),
            );
            None
        } else if requested && !self.scene_manager.is_playing() {
            // A live hierarchy that cannot be serialized faithfully must
            // not enter Play from a silently demoted snapshot: `None`
            // leaves play inactive and the mode reset below runs — but
            // the refusal is now reported to the user, not just logged.
            match crate::editor::Editor::serialize_live_scene(&mut self.ecs.world) {
                Ok((scene, _)) => Some(scene),
                Err(e) => {
                    tracing::error!("play snapshot refused: {e}");
                    play_error = Some(format!("Play refused: {e}"));
                    None
                }
            }
        } else {
            None
        };
        // Degraded Play never reaches the transition core: sync as
        // "not requested" so no spurious snapshot error replaces the
        // degraded reason; the mode-reset below still runs.
        let effective_requested = if degraded_play { false } else { requested };
        let playing = match sync_play_mode_with(
            &mut self.scene_manager,
            &mut self.ecs.world,
            effective_requested,
            snapshot,
        ) {
            Ok(playing) => playing,
            Err(e) => {
                // Never a silent no-op: the click that asked for Play
                // (or Stop) gets an explicit, user-visible refusal.
                // A failed Stop keeps the play session alive, so the
                // next frame retries; identical toasts coalesce.
                tracing::error!("play mode transition refused: {e}");
                play_error = Some(e);
                self.scene_manager.is_playing()
            }
        };
        if let Some(message) = play_error {
            if let Some(editor) = self.editor.as_mut() {
                let title = if requested {
                    "Play Failed"
                } else {
                    "Stop Play Failed"
                };
                editor.notifications.error(title, message.clone());
                editor.status = "Play transition failed".into();
                editor.log.push(("ERROR".into(), message));
            }
        }
        if requested && !playing {
            if let Some(mut mode) = self
                .ecs
                .world
                .get_resource_mut::<crate::core::resources::EngineMode>()
            {
                *mode = crate::core::resources::EngineMode::Editor;
            }
        }
    }

    fn update(&mut self) {
        self.performance.begin_frame();
        // RE-003: announce this CPU frame to GPU timestamp profiling
        // before any measured pass is submitted. The id is the index
        // the snapshot created by `end_frame` below will carry.
        if self.performance.enabled
            && let Some(renderer) = self.renderer.as_mut()
        {
            self.performance
                .set_gpu_timestamp_supported(renderer.gpu_timing_supported);
            let frame_id = self.performance.current_frame_id();
            renderer.begin_gpu_frame(frame_id);
        }
        // The ECS statistics and the percentile histogram feed only the
        // Performance Monitor panels. The flag comes from the previous UI pass
        // (the panel is drawn after this point), so it is one frame behind.
        let perf_panel_visible = self
            .editor
            .as_ref()
            .is_some_and(|editor| editor.performance_panel_drawn());
        self.performance.set_panel_visible(perf_panel_visible);
        let frame_time = {
            let Some(clock) = self.clock.as_mut() else {
                return;
            };
            clock.tick()
        };
        if let Some(mut input) = self
            .ecs
            .world
            .get_resource_mut::<crate::core::resources::EngineInput>()
        {
            input.state.begin_frame();
        }
        let input_started = std::time::Instant::now();
        self.process_events();
        let input_ms = input_started.elapsed().as_secs_f64() * 1000.0;
        self.performance.record(Metric::InputProcessingMs, input_ms);
        self.performance
            .record_stage(crate::performance::CpuStage::Input, input_ms);
        self.sync_play_mode();

        let step_seconds = self.game_loop.fixed_step as f32;
        let loop_timings = self
            .game_loop
            .tick(&mut self.ecs.world, frame_time.as_secs_f64());
        self.performance
            .record(Metric::EditorUpdateMs, loop_timings.editor_ms);
        self.performance
            .record(Metric::FixedUpdateTimeMs, loop_timings.fixed_ms);
        self.performance
            .record(Metric::SimulationUpdateMs, loop_timings.update_ms);
        self.performance
            .record(Metric::PostUpdateMs, loop_timings.post_ms);
        self.performance.record_stage(
            crate::performance::CpuStage::EditorUpdate,
            loop_timings.editor_ms,
        );
        self.performance.record_stage(
            crate::performance::CpuStage::FixedUpdate,
            loop_timings.fixed_ms,
        );
        self.performance.record_stage(
            crate::performance::CpuStage::SimulationUpdate,
            loop_timings.update_ms,
        );
        self.performance.record_stage(
            crate::performance::CpuStage::PostUpdate,
            loop_timings.post_ms,
        );
        self.performance.add_fixed_updates(loop_timings.steps);

        // Rendering resource preparation is once per frame; simulation timing is
        // owned by GameLoop so FixedUpdate cannot be executed twice.
        self.update_camera_controller(step_seconds);
        // Apply view-mode camera changes before extracting the render snapshot
        // so the surface pass uses the same orientation as the editor viewport.
        if let Some(editor) = self.editor.as_mut() {
            editor.apply_view_camera(&mut self.ecs.world);
        }
        // P5.7.1: drain confirmed asset deletions queued by the editor
        // before renderer preparation and ECS resolution for this frame.
        if let (Some(editor), Some(renderer)) = (self.editor.as_mut(), self.renderer.as_mut()) {
            editor.drain_gpu_unloads_to(renderer);
        }
        // Resolve MeshFilter/MeshRenderer refs and upload on demand
        // BEFORE snapshot extraction, so entities spawned or edited
        // this frame (scene load, undo, gizmo/panel edits) render
        // with their real assets in the same frame. The project asset
        // context is app-owned and always present; the editor's
        // viewport pass syncs again later in the frame (idempotent).
        if let (Some(renderer), Some(project_paths)) =
            (self.renderer.as_mut(), self.project_paths.as_ref())
        {
            renderer.sync_world_renderables(
                &mut self.ecs.world,
                Some(&self.asset_context.registry),
                project_paths,
            );
        }
        // Apply the editor's VSync preference to the live surface
        // before any frame is acquired. Also runs on the first frame
        // (applied_vsync starts None), so a persisted OFF preference
        // takes effect without waiting for a UI change.
        if let Some(want_vsync) = self.editor.as_ref().map(|editor| editor.graphics_vsync)
            && self.applied_vsync != Some(want_vsync)
        {
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.set_vsync(want_vsync);
            }
            self.applied_vsync = Some(want_vsync);
        }
        let extraction_started = std::time::Instant::now();
        // Take the snapshot out of `self` so its renderable buffer can be
        // reused; put it back at the end of the frame.
        let mut render_snapshot = std::mem::take(&mut self.render_snapshot);
        render_snapshot.collect_from(&mut self.ecs.world);
        let extraction_ms = extraction_started.elapsed().as_secs_f64() * 1000.0;
        self.performance
            .record(Metric::RendererExtractionMs, extraction_ms);
        self.performance
            .record_stage(crate::performance::CpuStage::SceneExtraction, extraction_ms);
        // The swap chain must match the window before a frame is acquired: egui
        // lays its UI out from `window.inner_size()`, so a surface still holding
        // the previous size produces an egui scissor that exceeds the render
        // target. `WindowEvent::Resized` alone is not enough, because a redraw
        // can be dispatched before that queued event is handled.
        let window_size = self
            .window
            .as_ref()
            .map(|window| window.inner_size())
            .unwrap_or_default();
        let surface_ready = self
            .renderer
            .as_mut()
            .is_some_and(|renderer| renderer.sync_surface_size(window_size));
        let prep_started = std::time::Instant::now();
        if let Some(renderer) = self.renderer.as_mut() {
            // Apply the current camera before building this frame's uniforms,
            // otherwise the surface render lags the editor camera by a frame.
            if let Some((camera, transform)) = render_snapshot.camera {
                renderer.set_camera(&camera, &transform);
            }

            // Keep GPU resources for every living Renderable, including entities that are
            // hidden or later frustum-culled. Visibility only controls drawing.
            collect_renderable_gpu_keys_into(&mut self.ecs.world, &mut self.gpu_keys);
            renderer.process_gpu_cleanup(&self.gpu_keys);
            renderer.update(&render_snapshot, step_seconds);
        }
        if self.renderer.is_some() {
            self.performance.record_stage(
                crate::performance::CpuStage::RenderPreparation,
                prep_started.elapsed().as_secs_f64() * 1000.0,
            );
        }
        // These counts feed only the Performance panel and the once-per-second
        // log line; do not scan the world for them every frame.
        let counts_needed = perf_panel_visible || self.fps.will_log(frame_time);
        let (entity_count, renderable_count) = if counts_needed {
            let entity_count = self
                .ecs
                .world
                .query::<bevy_ecs::entity::Entity>()
                .iter(&self.ecs.world)
                .count();
            let renderable_count = self
                .ecs
                .world
                .query::<&Renderable>()
                .iter(&self.ecs.world)
                .count();
            (entity_count, renderable_count)
        } else {
            (0, 0)
        };
        let fps = self.fps.fps();
        let frame_time_ms = frame_time.as_secs_f64() * 1000.0;

        // Process UI widgets before rendering (writes to renderer state)
        self.process_ui();

        if surface_ready && let Some(renderer) = self.renderer.as_mut() {
            let encode_started = std::time::Instant::now();
            let result = renderer.render_scene(&render_snapshot);
            let encode_ms = encode_started.elapsed().as_secs_f64() * 1000.0;
            self.performance
                .record_stage(crate::performance::CpuStage::RenderEncoding, encode_ms);
            let renderer_stats = crate::performance::RendererStatistics {
                renderable_entities: render_snapshot.renderables.len() as u32,
                visible_entities: renderer.frame_visible,
                draw_calls: renderer.frame_draw_calls,
                triangles: renderer.frame_triangles,
                vertices: renderer.frame_vertices,
                meshes: renderer.mesh_assets.len() as u32,
                materials: renderer.material_assets.len() as u32,
                textures: None,
                lights: render_snapshot.directional_light.is_some() as u32,
                shadow_casters: renderer.frame_shadow_casters as u32,
                passes: renderer.frame_passes,
                candidates: renderer.frame_candidates,
                culled: renderer.frame_culled,
                instanced_batches: renderer.frame_instanced_batches,
                instanced_objects: renderer.frame_instanced_objects,
            };
            self.performance.set_renderer(renderer_stats);

            if perf_panel_visible {
                let systems_info = self
                    .game_loop
                    .scheduler
                    .timings()
                    .iter()
                    .map(|t| {
                        (
                            t.name.clone(),
                            format!("{:?} ({:.3} ms)", t.stage, t.last_ms),
                        )
                    })
                    .collect::<Vec<_>>();
                let ecs_stats =
                    crate::performance::collect_ecs_statistics(&mut self.ecs.world, &systems_info);
                self.performance.set_ecs(ecs_stats);
                let mesh_assets_count = renderer.mesh_assets.len() as u32;
                let material_assets_count = renderer.material_assets.len() as u32;
                let texture_assets_count = renderer.texture_assets.len() as u32;
                self.performance.refresh_memory_statistics(
                    entity_count as u32,
                    mesh_assets_count + material_assets_count + texture_assets_count,
                    mesh_assets_count,
                    material_assets_count,
                    Some(texture_assets_count),
                );
                // P5.7.2 Stage 3: one O(1) snapshot per visible frame.
                refresh_gpu_memory_snapshot(
                    &mut self.performance,
                    perf_panel_visible,
                    true,
                    || renderer.gpu_memory_snapshot(),
                );
            }

            // End frame BEFORE inserting into world and drawing editor,
            // so the PerformanceMonitor in the world has the current frame's stats.
            self.performance.end_frame(frame_time.as_secs_f64());

            match result {
                Ok((frame, view)) => {
                    if let (Some(window), Some(editor)) =
                        (self.window.as_ref(), self.editor.as_mut())
                    {
                        // Apply Graphics Settings BEFORE draw so they affect the current
                        // frame's render passes. The UI state is the runtime source; do
                        // not let startup presets or old values override it.
                        renderer.wireframe_mode = editor.wireframe;

                        // Apply the selected quality preset to the renderer. This is the
                        // single source of truth for render configuration and is applied
                        // to every render path (main surface, editor viewport, preview).
                        if let Some(preset) = editor.graphics_preset {
                            let effective = preset.settings().resolve(
                                editor.render_overrides(),
                                renderer.device_render_limits(),
                            );
                            renderer.apply_effective_settings(effective);
                        }

                        editor.shadow_pass_draw_calls = renderer.shadow_pass_draw_calls;
                        editor.shadow_caster_count = renderer.shadow_caster_count;
                        editor.shadow_sampling_enabled = renderer.shadow_sampling_enabled;
                        // Copy MSAA requested/effective for diagnostics.
                        editor.renderer_last_requested_msaa = renderer
                            .last_applied_settings
                            .as_ref()
                            .map(|s| s.requested_msaa_samples)
                            .unwrap_or(0);
                        editor.renderer_last_effective_msaa = renderer.msaa_samples;
                        editor.renderer_present_mode = format!("{:?}", renderer.present_mode());
                        editor.draw(
                            window,
                            frame,
                            &view,
                            renderer,
                            &mut self.ecs.world,
                            &mut self.performance,
                            (),
                            fps as f32,
                            &render_snapshot,
                            &mut self.asset_context,
                            self.asset_context_load_failed,
                        );
                        if let Some((name, scene, entities)) = editor.take_pending_scene_sync() {
                            self.scene_manager
                                .register_loaded_scene(name, scene, entities);
                        }
                    }
                }
                Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                    if let Some(window) = self.window.as_ref() {
                        renderer.resize(window.inner_size());
                    }
                }
                Err(wgpu::SurfaceError::OutOfMemory) => warn!("GPU is out of memory"),
                Err(wgpu::SurfaceError::Timeout) => warn!("GPU frame timed out"),
                Err(wgpu::SurfaceError::Other) => warn!("GPU surface error"),
            }
        }

        // P5.7.2 Stage 3: a missing renderer clears the stored GPU memory
        // snapshot (never a fabricated zero snapshot); a hidden panel leaves
        // it untouched.
        if self.renderer.is_none() {
            refresh_gpu_memory_snapshot(
                &mut self.performance,
                perf_panel_visible,
                false,
                GpuMemorySnapshot::default,
            );
        }

        // RE-003: all measured submissions of this CPU frame are done
        // (surface pass above, viewport pass inside `editor.draw`).
        // Finalize this frame's timestamps (resolve/copy/map) and
        // collect asynchronously completed results, attributing each
        // to its originating snapshot by frame_id.
        let completed_gpu_timings = match self.renderer.as_mut() {
            Some(renderer) => renderer.finish_gpu_frame(),
            None => Vec::new(),
        };
        for (frame_id, timings) in completed_gpu_timings {
            self.performance.apply_gpu_timings(frame_id, timings);
        }

        if self.fps.record_frame(frame_time).is_some() {
            let fixed_step_ms = self
                .timestep
                .as_ref()
                .expect("timestep initialized with clock")
                .step()
                .as_secs_f64()
                * 1000.0;
            info!(
                fps,
                entities = entity_count,
                renderables = renderable_count,
                frame_ms = frame_time_ms,
                fixed_step_ms,
                elapsed_seconds = self
                    .clock
                    .as_ref()
                    .expect("clock initialized")
                    .elapsed()
                    .as_secs_f64(),
                "performance"
            );
        }

        self.render_snapshot = render_snapshot;
    }

    /// WASDQE flight input drives the gameplay camera only while a play
    /// session is active (Playing/Paused, mirroring `sync_play_mode`).
    /// In Editor mode those keys belong to editor tools (Q/W/E/R) and
    /// must not move the camera entity.
    /// F5 may request a reload only when no text widget owns the
    /// keyboard and no modal dialog is open. The modal check matters
    /// beyond `wants_keyboard_input`: while a confirmation dialog is
    /// open it owns the frame, and a reload behind it would lose or
    /// duplicate its pending action. The editor-side reload workflow
    /// re-checks both conditions through the same decision helper.
    fn f5_reload_allowed(wants_keyboard_input: bool, dialog_open: bool) -> bool {
        !wants_keyboard_input && !dialog_open
    }

    fn flight_camera_active(mode: Option<crate::core::resources::EngineMode>) -> bool {
        matches!(
            mode,
            Some(
                crate::core::resources::EngineMode::Playing
                    | crate::core::resources::EngineMode::Paused
            )
        )
    }

    fn update_camera_controller(&mut self, delta_seconds: f32) {
        // Typing in a text field must not fly the camera around.
        if self
            .editor
            .as_ref()
            .is_some_and(|editor| editor.wants_keyboard_input())
        {
            return;
        }
        let mode = self
            .ecs
            .world
            .get_resource::<crate::core::resources::EngineMode>()
            .copied();
        if !Self::flight_camera_active(mode) {
            return;
        }
        let Some(input) = self
            .ecs
            .world
            .get_resource::<crate::core::resources::EngineInput>()
        else {
            return;
        };
        let keys = [
            input.state.pressed(winit::keyboard::KeyCode::KeyW),
            input.state.pressed(winit::keyboard::KeyCode::KeyS),
            input.state.pressed(winit::keyboard::KeyCode::KeyD),
            input.state.pressed(winit::keyboard::KeyCode::KeyA),
            input.state.pressed(winit::keyboard::KeyCode::KeyQ),
            input.state.pressed(winit::keyboard::KeyCode::KeyE),
            input.state.pressed(winit::keyboard::KeyCode::ArrowLeft),
            input.state.pressed(winit::keyboard::KeyCode::ArrowRight),
            input.state.pressed(winit::keyboard::KeyCode::ArrowUp),
            input.state.pressed(winit::keyboard::KeyCode::ArrowDown),
        ];
        let _ = input;
        let mut query = self
            .ecs
            .world
            .query::<(&mut Transform, &mut CameraController)>();
        let Ok((mut transform, mut controller)) = query.single_mut(&mut self.ecs.world) else {
            return;
        };
        let mut movement = Vec3::ZERO;
        if keys[0] {
            movement += controller.forward();
        }
        if keys[1] {
            movement -= controller.forward();
        }
        if keys[2] {
            movement += controller.right();
        }
        if keys[3] {
            movement -= controller.right();
        }
        if keys[4] {
            movement.y -= 1.0;
        }
        if keys[5] {
            movement.y += 1.0;
        }
        if movement.length_squared() > 0.0 {
            transform.translation +=
                movement.normalize() * controller.movement_speed * delta_seconds;
        }
        if keys[6] {
            controller.yaw -= 1.5 * delta_seconds;
        }
        if keys[7] {
            controller.yaw += 1.5 * delta_seconds;
        }
        if keys[8] {
            controller.pitch = (controller.pitch + delta_seconds).clamp(-1.4, 1.4);
        }
        if keys[9] {
            controller.pitch = (controller.pitch - delta_seconds).clamp(-1.4, 1.4);
        }
        let rotation = glam::Quat::from_rotation_y(controller.yaw)
            * glam::Quat::from_rotation_x(controller.pitch);
        transform.rotation = rotation;

        // Keep the editor's orbit pivot in front of the camera. Otherwise a
        // WASD fly or arrow-key turn followed by scroll/orbit would snap the
        // camera back to a stale pivot.
        if let Some(editor) = self.editor.as_mut() {
            editor.orbit_target =
                transform.translation + controller.forward() * editor.orbit_distance;
        }
    }

    fn process_events(&mut self) {
        let mut reload_requested = false;
        let pending_events = self
            .ecs
            .world
            .get_resource::<Events<WindowEvent>>()
            .map(|events| {
                events
                    .read(&mut self.window_event_cursor)
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        for event in pending_events {
            if let WindowEvent::KeyboardInput { event, .. } = event
                && let PhysicalKey::Code(key) = event.physical_key
            {
                match event.state {
                    ElementState::Pressed => {
                        let already_pressed = self
                            .ecs
                            .world
                            .get_resource::<crate::core::resources::EngineInput>()
                            .is_some_and(|input| input.state.pressed(key));
                        if already_pressed {
                            continue;
                        }
                        if let Some(mut input) = self
                            .ecs
                            .world
                            .get_resource_mut::<crate::core::resources::EngineInput>()
                        {
                            input.state.press(key);
                        }
                        match key {
                            winit::keyboard::KeyCode::F1 => {
                                self.debug_overlay = !self.debug_overlay;
                                info!(enabled = self.debug_overlay, "debug overlay toggled");
                            }
                            winit::keyboard::KeyCode::F2 => {
                                self.wireframe_mode = !self.wireframe_mode;
                                if let Some(renderer) = self.renderer.as_mut() {
                                    renderer.set_wireframe(self.wireframe_mode);
                                }
                                info!(enabled = self.wireframe_mode, "wireframe toggled");
                            }
                            winit::keyboard::KeyCode::F5 => reload_requested = true,
                            _ => {}
                        }
                    }
                    ElementState::Released => {
                        if let Some(mut input) = self
                            .ecs
                            .world
                            .get_resource_mut::<crate::core::resources::EngineInput>()
                        {
                            input.state.release(key);
                        }
                    }
                }
            }
        }
        if reload_requested
            && let Some(editor) = self.editor.as_mut()
            && Self::f5_reload_allowed(
                editor.wants_keyboard_input(),
                editor.confirm_dialog.is_some(),
            )
        {
            editor.reload_requested = true;
        }
    }

    fn process_ui(&mut self) {
        self.sync_ui_input();
    }

    fn sync_ui_input(&mut self) {
        let Some(input) = self
            .ecs
            .world
            .get_resource::<crate::core::resources::EngineInput>()
        else {
            return;
        };
        self.mouse = UiInput::from_input(&input.state);
        if let Some(renderer) = &mut self.renderer {
            if let Some(ui) = &mut renderer.ui {
                ui.mouse_x = self.mouse.position.0;
                ui.mouse_y = self.mouse.position.1;
                ui.mouse_down = self.mouse.left_down;
                ui.mouse_clicked = self.mouse.left_pressed;
                ui.mouse_released = self.mouse.left_released;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::resources::EngineMode;

    #[test]
    fn gpu_memory_refresh_hidden_panel_does_not_build_snapshot() {
        let mut monitor = PerformanceMonitor::new(4);
        let previous = GpuMemorySnapshot {
            cumulative_uploads_total: 77,
            ..Default::default()
        };
        monitor.set_gpu_memory(Some(previous));
        let mut built = 0u32;
        refresh_gpu_memory_snapshot(&mut monitor, false, true, || {
            built += 1;
            GpuMemorySnapshot::default()
        });
        assert_eq!(built, 0, "hidden panel must not build a snapshot");
        assert_eq!(monitor.gpu_memory(), Some(previous));
        // Renderer unavailable while hidden also must not touch the stored value.
        refresh_gpu_memory_snapshot(&mut monitor, false, false, GpuMemorySnapshot::default);
        assert_eq!(monitor.gpu_memory(), Some(previous));
    }

    #[test]
    fn gpu_memory_refresh_visible_with_renderer_stores_snapshot() {
        let mut monitor = PerformanceMonitor::new(4);
        let snapshot = GpuMemorySnapshot {
            cumulative_uploads_total: 12,
            uploaded_meshes: 1,
            ..Default::default()
        };
        let mut built = 0u32;
        refresh_gpu_memory_snapshot(&mut monitor, true, true, || {
            built += 1;
            snapshot
        });
        assert_eq!(built, 1, "snapshot built exactly once");
        assert_eq!(monitor.gpu_memory(), Some(snapshot));
    }

    #[test]
    fn gpu_memory_refresh_visible_without_renderer_clears_snapshot() {
        let mut monitor = PerformanceMonitor::new(4);
        monitor.set_gpu_memory(Some(GpuMemorySnapshot {
            cumulative_uploads_total: 5,
            ..Default::default()
        }));
        refresh_gpu_memory_snapshot(&mut monitor, true, false, || {
            panic!("snapshot must not be built without a renderer")
        });
        assert_eq!(monitor.gpu_memory(), None);
    }

    #[test]
    fn flight_camera_active_only_in_play_modes() {
        assert!(!EngineApp::flight_camera_active(Some(EngineMode::Editor)));
        assert!(EngineApp::flight_camera_active(Some(EngineMode::Playing)));
        assert!(EngineApp::flight_camera_active(Some(EngineMode::Paused)));
        assert!(!EngineApp::flight_camera_active(None));
    }

    #[test]
    fn set_playing_transitions_engine_mode_and_flight_gate() {
        use crate::core::lifecycle::GameLoop;

        let mut world = bevy_ecs::world::World::new();
        crate::core::resources::init_core_resources(&mut world);
        let mode = |world: &bevy_ecs::world::World| world.get_resource::<EngineMode>().copied();

        assert_eq!(mode(&world), Some(EngineMode::Editor));
        assert!(!EngineApp::flight_camera_active(mode(&world)));

        GameLoop::set_playing(&mut world, true);
        assert_eq!(mode(&world), Some(EngineMode::Playing));
        assert!(EngineApp::flight_camera_active(mode(&world)));

        // Repeated Play is a no-op, not a corrupt transition.
        GameLoop::set_playing(&mut world, true);
        assert_eq!(mode(&world), Some(EngineMode::Playing));

        GameLoop::set_playing(&mut world, false);
        assert_eq!(mode(&world), Some(EngineMode::Editor));
        assert!(!EngineApp::flight_camera_active(mode(&world)));

        // Repeated Stop likewise.
        GameLoop::set_playing(&mut world, false);
        assert_eq!(mode(&world), Some(EngineMode::Editor));
    }

    #[test]
    fn f5_reload_allowed_requires_no_text_focus_and_no_modal_dialog() {
        assert!(
            EngineApp::f5_reload_allowed(false, false),
            "F5 reloads when nothing captures the keyboard and no dialog is open"
        );
        assert!(
            !EngineApp::f5_reload_allowed(true, false),
            "F5 must not fire while a text widget owns the keyboard"
        );
        assert!(
            !EngineApp::f5_reload_allowed(false, true),
            "F5 must not fire behind an open modal dialog"
        );
        assert!(!EngineApp::f5_reload_allowed(true, true));
    }

    // --- RE-005 Phase 4: Play/F5 ref stability --------------------

    fn p4_play_scene() -> crate::scene::Scene {
        use crate::core::components::{MeshFilter, MeshRenderer};
        let entity = |name: &str, mesh: &str, mat: &str| crate::scene::SceneEntity {
            name: name.to_string(),
            uid: Some(crate::core::uid::Uid::new()),
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
            parent: None,
            visible: true,
            locked: false,
            folder: None,
            components: crate::scene::SerializedComponents {
                mesh_filter: Some(MeshFilter {
                    mesh_path: mesh.to_string(),
                }),
                mesh_renderer: Some(MeshRenderer {
                    material_path: mat.to_string(),
                    cast_shadows: true,
                    receive_shadows: true,
                }),
                ..Default::default()
            },
        };
        let mut scene = crate::scene::Scene::new();
        scene.entities = vec![
            entity(
                "car_mesh",
                "assets/models/car.glb#mesh/0/primitive/0",
                "assets/models/car.glb#material/0",
            ),
            entity(
                "car_mesh_2",
                "assets/models/car.glb#mesh/0/primitive/1",
                "builtin/pbr_alpha_mask",
            ),
        ];
        scene
    }

    fn p4_refs_by_uid(
        world: &mut bevy_ecs::world::World,
    ) -> std::collections::BTreeMap<String, (String, String)> {
        use crate::core::components::{MeshFilter, MeshRenderer};
        use crate::core::uid::Uid;
        let mut query = world.query::<(&Uid, &MeshFilter, &MeshRenderer)>();
        let mut out = std::collections::BTreeMap::new();
        for (uid, mf, mr) in query.iter(world) {
            out.insert(
                format!("{:?}", uid),
                (mf.mesh_path.clone(), mr.material_path.clone()),
            );
        }
        out
    }

    #[test]
    fn play_request_without_snapshot_or_active_scene_is_an_error_not_a_noop() {
        // No active scene: enter_play must surface WHY, previously
        // swallowed by `let _ =`.
        let mut manager = crate::scene::SceneManager::default();
        let mut world = bevy_ecs::world::World::new();
        world.insert_resource(crate::core::resources::PersistentIdRegistry::default());
        let err = sync_play_mode_with(&mut manager, &mut world, true, Some(p4_play_scene()))
            .expect_err("play without an active scene must fail loudly");
        assert!(err.contains("no active scene"), "unexpected error: {err}");
        assert!(!manager.is_playing());

        // Play requested with no snapshot at all is likewise an error.
        let err = sync_play_mode_with(&mut manager, &mut world, true, None)
            .expect_err("play without snapshot must fail loudly");
        assert!(
            err.contains("without a scene snapshot"),
            "unexpected: {err}"
        );
    }

    #[test]
    fn play_enter_stop_and_reload_preserve_canonical_refs() {
        let scene = p4_play_scene();
        let mut manager = crate::scene::SceneManager::default();
        manager.insert("main", scene.clone());
        assert!(manager.activate("main"));

        let mut world = bevy_ecs::world::World::new();
        world.insert_resource(crate::core::resources::PersistentIdRegistry::default());
        let spawned: Vec<bevy_ecs::entity::Entity> = manager
            .spawn_active(&mut world)
            .expect("scene must spawn")
            .to_vec();
        assert_eq!(spawned.len(), 2);
        let initial = p4_refs_by_uid(&mut world);
        assert_eq!(initial.len(), 2);

        // Enter Play from a snapshot of the same scene: respawned
        // entities (new Entity ids, same UIDs) carry identical refs.
        let playing =
            sync_play_mode_with(&mut manager, &mut world, true, Some(scene.clone())).unwrap();
        assert!(playing);
        assert_eq!(
            p4_refs_by_uid(&mut world),
            initial,
            "enter must not rewrite refs"
        );

        // Stop restores the editor scene with identical refs.
        let playing = sync_play_mode_with(&mut manager, &mut world, false, None).unwrap();
        assert!(!playing);
        assert_eq!(
            p4_refs_by_uid(&mut world),
            initial,
            "stop must not rewrite refs"
        );

        // F5 reload: pure unload+respawn, same count and refs.
        let count = reload_active_scene_from(&mut manager, &mut world);
        assert_eq!(count, 2);
        assert_eq!(
            p4_refs_by_uid(&mut world),
            initial,
            "reload must not rewrite refs"
        );
    }

    // --- RE-005 P5.2.4: startup persistence reconciliation ---------

    fn test_storage_config(root: &std::path::Path) -> crate::asset_storage::AssetStorageConfig {
        let mut config = crate::asset_storage::AssetStorageConfig::default();
        config.project_root = root.to_path_buf();
        config.imported_dir = root.join("Assets/Imported");
        config.cache_dir = root.join("Assets/Cache");
        config
    }

    fn register_payload_asset(
        db: &mut crate::asset_database::AssetDatabase,
        storage: &mut crate::asset_storage::AssetStorage,
        id: crate::asset_database::AssetId,
    ) {
        use crate::asset_database::{AssetMetadata, AssetType};
        storage
            .store_asset(id, AssetType::Mesh, b"payload")
            .unwrap();
        db.registry.register(
            AssetMetadata::new(
                id,
                "payload_mesh".to_string(),
                AssetType::Mesh,
                std::path::PathBuf::from("assets/models/payload.glb"),
                storage.get_asset_path(id, AssetType::Mesh),
            ),
            None,
        );
    }

    #[test]
    fn load_asset_context_missing_database_starts_fresh_writable() {
        let temp = tempfile::tempdir().unwrap();
        let db_path = temp.path().join("assets/asset_database.ron");

        let (db, load_failed) = load_asset_context_at(&db_path, test_storage_config(temp.path()));

        assert!(!load_failed, "a missing database is a fresh project");
        assert!(db.registry.is_empty());
        assert!(!db_path.exists(), "load must not create the database");
    }

    #[test]
    fn load_asset_context_corrupt_database_keeps_file_and_blocks_saves() {
        let temp = tempfile::tempdir().unwrap();
        let db_path = temp.path().join("assets/asset_database.ron");
        std::fs::create_dir_all(db_path.parent().unwrap()).unwrap();
        let corrupt = b"not a database {{{";
        std::fs::write(&db_path, corrupt).unwrap();

        let (db, load_failed) = load_asset_context_at(&db_path, test_storage_config(temp.path()));

        assert!(load_failed, "corrupt database must gate all saves");
        assert!(db.registry.is_empty());
        assert_eq!(
            std::fs::read(&db_path).unwrap(),
            corrupt,
            "startup must never overwrite the corrupt database"
        );
    }

    #[test]
    fn load_asset_context_rebuilds_missing_index_from_database() {
        use crate::asset_database::{AssetDatabase, AssetId};

        let temp = tempfile::tempdir().unwrap();
        let db_path = temp.path().join("assets/asset_database.ron");
        let config = test_storage_config(temp.path());
        let mut storage = crate::asset_storage::AssetStorage::new(config.clone()).unwrap();
        let mut db = AssetDatabase::new();
        let id = AssetId::new();
        register_payload_asset(&mut db, &mut storage, id);
        db.save_to_file(&db_path).unwrap();
        std::fs::remove_file(config.cache_dir.join("asset_index.ron")).unwrap();

        let (loaded, load_failed) = load_asset_context_at(&db_path, config.clone());

        assert!(!load_failed);
        assert!(loaded.registry.contains(id));
        let reopened = crate::asset_storage::AssetStorage::new(config).unwrap();
        assert_eq!(
            reopened.index_load_state(),
            &crate::asset_storage::IndexLoadState::Loaded
        );
        assert!(reopened.has_asset(id), "startup must rebuild the index");
    }

    #[test]
    fn load_asset_context_rebuilds_corrupt_index_and_preserves_quarantine() {
        use crate::asset_database::{AssetDatabase, AssetId};

        let temp = tempfile::tempdir().unwrap();
        let db_path = temp.path().join("assets/asset_database.ron");
        let config = test_storage_config(temp.path());
        let mut storage = crate::asset_storage::AssetStorage::new(config.clone()).unwrap();
        let mut db = AssetDatabase::new();
        let id = AssetId::new();
        register_payload_asset(&mut db, &mut storage, id);
        db.save_to_file(&db_path).unwrap();
        let corrupt = b"garbage index {{{";
        std::fs::write(config.cache_dir.join("asset_index.ron"), corrupt).unwrap();

        let (loaded, load_failed) = load_asset_context_at(&db_path, config.clone());

        assert!(
            !load_failed,
            "a corrupt index must not fail the database load"
        );
        assert!(loaded.registry.contains(id));
        let quarantine = std::fs::read_dir(&config.cache_dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("asset_index.ron.corrupt-"))
            })
            .expect("corrupt index must be preserved");
        assert_eq!(std::fs::read(&quarantine).unwrap(), corrupt);
        let reopened = crate::asset_storage::AssetStorage::new(config).unwrap();
        assert!(reopened.has_asset(id), "rebuilt index must be persisted");
    }

    #[test]
    fn load_asset_context_missing_database_does_not_touch_existing_index() {
        let temp = tempfile::tempdir().unwrap();
        let db_path = temp.path().join("assets/asset_database.ron");
        let config = test_storage_config(temp.path());
        std::fs::create_dir_all(&config.cache_dir).unwrap();
        let index_path = config.cache_dir.join("asset_index.ron");
        let original = b"index bytes that must survive a fresh-project load";
        std::fs::write(&index_path, original).unwrap();

        let (db, load_failed) = load_asset_context_at(&db_path, config);

        assert!(!load_failed);
        assert!(db.registry.is_empty());
        assert_eq!(
            std::fs::read(&index_path).unwrap(),
            original,
            "without a database the index is left untouched (no payload deletion)"
        );
    }

    #[test]
    fn load_asset_context_drops_stale_index_entries_without_deleting_payloads() {
        use crate::asset_database::{AssetDatabase, AssetId, AssetType};

        let temp = tempfile::tempdir().unwrap();
        let db_path = temp.path().join("assets/asset_database.ron");
        let config = test_storage_config(temp.path());
        let mut storage = crate::asset_storage::AssetStorage::new(config.clone()).unwrap();
        let mut db = AssetDatabase::new();
        let live = AssetId::new();
        register_payload_asset(&mut db, &mut storage, live);
        // Imported payload whose database save never happened.
        let crashed = AssetId::new();
        storage
            .store_asset(crashed, AssetType::Mesh, b"crashed")
            .unwrap();
        let crashed_path = storage.get_asset_path(crashed, AssetType::Mesh);
        db.save_to_file(&db_path).unwrap();

        let (loaded, load_failed) = load_asset_context_at(&db_path, config.clone());

        assert!(!load_failed);
        assert!(loaded.registry.contains(live));
        let reopened = crate::asset_storage::AssetStorage::new(config).unwrap();
        assert!(reopened.has_asset(live));
        assert!(!reopened.has_asset(crashed), "stale entry is dropped");
        assert!(
            crashed_path.exists(),
            "reconciliation must never delete payload files"
        );
    }
}
