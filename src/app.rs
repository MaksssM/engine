use std::{sync::Arc, time::Duration};

use glam::Vec3;
use tracing::{info, warn};
use winit::{
    application::ApplicationHandler,
    event::{ElementState, StartCause, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

use crate::{
    camera::{Camera3D, CameraController},
    core::{
        lifecycle::{GameLoop, LoopTimings},
        resources::init_core_resources,
    },
    ecs::Ecs,
    editor::Editor,
    events::{EventCursor, Events},
    input::UiInput,
    performance::{Metric, PerformanceMonitor},
    quality::QualityPreset,
    renderer::{
        GpuMemorySnapshot, RenderSnapshot, Renderable, Renderer, collect_renderable_gpu_keys_into,
    },
    runtime::{
        GameplayRuntime, GameplayRuntimeConfig, InputCollector, InputFrame, RuntimeControlError,
        RuntimeLifecycleState, RuntimePlayError, RuntimeStopOutcome, stop_runtime_session,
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
pub(crate) struct EngineApp {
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
    /// Editor World's own native transform schedule (P6.2 GameLoop).
    /// P6.3 never runs gameplay phases on the Editor World.
    game_loop: GameLoop,
    /// Active Play session. `None` is the explicit Stopped state; `Some` owns
    /// the separate Runtime World, its fresh schedules and lifecycle metadata.
    runtime: Option<GameplayRuntime>,
    /// Registration recipe reused to build fresh schedules for every Play.
    runtime_registration: Option<crate::runtime::RuntimeRegistration>,
    /// P6.4 runtime loop configuration (fixed step, frame clamp, catch-up cap).
    runtime_config: GameplayRuntimeConfig,
    /// P6.5 platform input collector: the only reader of OS device events.
    input_collector: InputCollector,
    /// Mouse buttons whose press was captured by the Editor UI and not yet
    /// released. Keeps pointer capture while the cursor leaves the UI control.
    ui_captured_buttons: Vec<winit::event::MouseButton>,
    /// Last physical cursor position observed from `CursorMoved`; used to
    /// classify mouse button/wheel events for the Editor UI capture policy.
    last_cursor_physical: Option<(f64, f64)>,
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

impl EngineApp {
    /// P5.7.4 validation seam: create the production EngineApp state from an
    /// existing hidden main-thread window. It runs the same init path as
    /// `resumed`; `update()` remains the only frame loop implementation.
    pub(crate) fn new_p574_validation(
        window: Window,
        project_paths: crate::project_paths::ProjectPaths,
    ) -> Self {
        let mut app = EngineApp {
            project_paths: Some(project_paths),
            ..Default::default()
        };
        app.initialize_with_window(window);
        app
    }

    /// Store the gameplay registration recipe and rebuild fresh native
    /// schedules. Call before the first frame so no initialized schedule
    /// state is discarded. P6.3 reuses this recipe for each Play session.
    pub(crate) fn set_runtime_registration(
        &mut self,
        registration: impl Fn(&mut crate::runtime::RuntimeSchedules) + Send + Sync + 'static,
    ) {
        let registration = crate::runtime::RuntimeRegistration::new(registration);
        self.set_runtime_registration_object(registration);
    }

    /// Store a prebuilt registration recipe, including P6.6 message types
    /// registered with `RuntimeRegistration::add_message::<T>()`. The recipe is
    /// kept for every Play session; message resources are created only in the
    /// fresh Runtime World, never in the Editor World.
    pub(crate) fn set_runtime_registration_object(
        &mut self,
        registration: crate::runtime::RuntimeRegistration,
    ) {
        self.game_loop.set_registration(Some(&registration));
        self.runtime_registration = Some(registration);
    }

    /// Set the P6.4 runtime loop configuration used by the next Play session.
    /// Invalid configuration is rejected atomically by `start_playback` with a
    /// typed `RuntimeInitError::Config` error.
    pub(crate) fn set_runtime_config(&mut self, config: GameplayRuntimeConfig) {
        self.runtime_config = config;
    }

    fn initialize_with_window(&mut self, window: Window) {
        {
            {
                init_core_resources(&mut self.ecs.world);
                self.ecs
                    .world
                    .insert_resource(Events::<WindowEvent>::default());
                // Built-in Transform propagation is registered once by
                // RuntimeSchedules::new() in PostUpdate/TransformPropagationSet.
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
        }
    }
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
            Ok(window) => self.initialize_with_window(window),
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

        let editor_consumed =
            if let (Some(editor), Some(window)) = (self.editor.as_mut(), self.window.as_ref()) {
                editor.on_window_event(window, &event)
            } else {
                false
            };
        // P6.5: the platform collector sees every device event. The Editor UI
        // capture decision suppresses gameplay presses/deltas/scroll without
        // stopping physical state tracking or Editor event handling.
        if let WindowEvent::CursorMoved { position, .. } = &event {
            self.last_cursor_physical = Some((position.x, position.y));
        }
        let captured_by_ui = self.ui_captures_input_event(&event, editor_consumed);
        self.input_collector
            .process_window_event(&event, captured_by_ui);
        if editor_consumed {
            return;
        }

        match event {
            WindowEvent::CloseRequested => {
                // P6.3: an active Play session gets Shutdown once before exit.
                if let Some(runtime) = self.runtime.take() {
                    runtime.shutdown();
                }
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
                    let button = crate::runtime::input::mouse_button_from_winit(button);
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

/// Start a fresh Play session: snapshot the live Editor World, build a fresh
/// Runtime World from it, and activate the session only after every mandatory
/// step succeeds. Any error leaves `runtime` empty (Stopped) and the Editor
/// World untouched.
pub(crate) fn start_runtime_session(
    runtime: &mut Option<GameplayRuntime>,
    editor_world: &mut bevy_ecs::world::World,
    registration: Option<&crate::runtime::RuntimeRegistration>,
    degraded_reason: Option<String>,
) -> Result<(), RuntimePlayError> {
    start_runtime_session_with_config(
        runtime,
        editor_world,
        registration,
        degraded_reason,
        GameplayRuntimeConfig::default(),
    )
}

/// Start a fresh Play session with an explicit P6.4 runtime loop config.
/// Invalid config fails before any snapshot/runtime is created and leaves both
/// the Editor World and the runtime slot untouched.
pub(crate) fn start_runtime_session_with_config(
    runtime: &mut Option<GameplayRuntime>,
    editor_world: &mut bevy_ecs::world::World,
    registration: Option<&crate::runtime::RuntimeRegistration>,
    degraded_reason: Option<String>,
    config: GameplayRuntimeConfig,
) -> Result<(), RuntimePlayError> {
    start_runtime_session_with_config_and_input(
        runtime,
        editor_world,
        registration,
        degraded_reason,
        config,
        InputFrame::default(),
    )
}

/// Start a fresh Play session with an explicit P6.4 runtime loop config
/// and an initial P6.5 input snapshot. The runtime keeps only the held
/// state of `input`; edges and deltas are discarded before Startup.
pub(crate) fn start_runtime_session_with_config_and_input(
    runtime: &mut Option<GameplayRuntime>,
    editor_world: &mut bevy_ecs::world::World,
    registration: Option<&crate::runtime::RuntimeRegistration>,
    degraded_reason: Option<String>,
    config: GameplayRuntimeConfig,
    input: InputFrame,
) -> Result<(), RuntimePlayError> {
    if runtime.is_some() {
        return Err(RuntimePlayError::AlreadyRunning);
    }
    if let Some(reason) = degraded_reason {
        return Err(RuntimePlayError::EditorDegraded(reason));
    }
    config
        .validate()
        .map_err(|error| RuntimePlayError::Init(crate::runtime::RuntimeInitError::Config(error)))?;
    let (scene, _) = crate::editor::Editor::serialize_live_scene(editor_world)
        .map_err(RuntimePlayError::Snapshot)?;
    let fresh = GameplayRuntime::with_config_and_input(&scene, registration, config, input)
        .map_err(RuntimePlayError::Init)?;
    *runtime = Some(fresh);
    Ok(())
}

/// Which World is the single active source for sync/extraction/rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RenderWorldSource {
    Editor,
    Runtime,
}

/// Single active-render-World selector: Edit uses the Editor World, Play uses
/// the Runtime World, Stop leaves `runtime == None` and selects Editor again.
pub(crate) fn active_render_world<'a>(
    runtime: &'a mut Option<GameplayRuntime>,
    editor_world: &'a mut bevy_ecs::world::World,
) -> (RenderWorldSource, &'a mut bevy_ecs::world::World) {
    match runtime.as_mut() {
        Some(runtime) => (RenderWorldSource::Runtime, runtime.world_mut()),
        None => (RenderWorldSource::Editor, editor_world),
    }
}

/// Read the editor camera pose as a view-only fallback for runtime extraction.
/// Reads the Editor World only; never inserts the camera into the Runtime World.
pub(crate) fn editor_camera_fallback(
    editor_world: &mut bevy_ecs::world::World,
) -> Option<(Camera3D, crate::transform::GlobalTransform)> {
    // The visible editor viewport derives its pose from Transform.translation +
    // CameraController.forward(); mirror that exact pose in a view-only
    // GlobalTransform so Play with no scene camera keeps the Edit framing.
    let rig = {
        let mut query = editor_world.query::<(&Camera3D, &Transform, &CameraController)>();
        query
            .iter(editor_world)
            .next()
            .map(|(camera, transform, controller)| {
                // GlobalTransform is a camera-to-World matrix (its local -Z is the
                // view direction), matching the editor camera entity's convention.
                let rotation = glam::Quat::from_rotation_y(controller.yaw)
                    * glam::Quat::from_rotation_x(controller.pitch);
                (
                    *camera,
                    crate::transform::GlobalTransform(glam::Mat4::from_rotation_translation(
                        rotation,
                        transform.translation,
                    )),
                )
            })
    };
    if rig.is_some() {
        return rig;
    }
    editor_world
        .query::<(&Camera3D, &crate::transform::GlobalTransform)>()
        .iter(editor_world)
        .next()
        .map(|(camera, transform)| (*camera, *transform))
}

/// Entity/renderable counts for the active render World (diagnostics only).
pub(crate) fn active_world_counts(world: &mut bevy_ecs::world::World) -> (usize, usize) {
    let entities = world
        .query::<bevy_ecs::entity::Entity>()
        .iter(world)
        .count();
    let renderables = world.query::<&Renderable>().iter(world).count();
    (entities, renderables)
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
    /// Explicit lifecycle state exposed for diagnostics/tests.
    pub(crate) fn runtime_state(&self) -> RuntimeLifecycleState {
        match self.runtime.as_ref() {
            Some(runtime) => runtime.state(),
            None => RuntimeLifecycleState::Stopped,
        }
    }

    /// Take a Play/Stop request from the Editor UI (or a programmatic caller)
    /// and execute it. Stop is never gated; Play is rejected while degraded.
    fn sync_playback(&mut self) {
        let request = self
            .editor
            .as_mut()
            .and_then(|editor| editor.take_playback_request());
        match request {
            Some(crate::editor::EditorPlaybackRequest::Play) => {
                let _ = self.start_playback();
            }
            Some(crate::editor::EditorPlaybackRequest::Stop) => {
                let _ = self.stop_playback();
            }
            Some(crate::editor::EditorPlaybackRequest::Pause) => {
                let _ = self.pause_playback();
            }
            Some(crate::editor::EditorPlaybackRequest::Resume) => {
                let _ = self.resume_playback();
            }
            Some(crate::editor::EditorPlaybackRequest::Step) => {
                let _ = self.step_playback();
            }
            None => {}
        }
    }

    /// Push the authoritative runtime state into the Editor UI mirror.
    fn sync_editor_runtime_state(&mut self) {
        let state = self.runtime_state();
        if let Some(editor) = self.editor.as_mut() {
            editor.set_runtime_state(state);
        }
    }

    /// Report the outcome of a runtime control command and sync the Editor
    /// state from the authoritative `GameplayRuntime` state.
    fn finish_runtime_control(
        &mut self,
        result: Result<(), RuntimeControlError>,
        success_status: &str,
        success_log: String,
    ) -> Result<(), RuntimeControlError> {
        match &result {
            Ok(()) => {
                tracing::info!(status = success_status, "{success_log}");
                if let Some(editor) = self.editor.as_mut() {
                    editor.log_info(&success_log);
                    editor.status = success_status.into();
                }
            }
            Err(error) => {
                tracing::warn!(%error, "runtime control refused");
                if let Some(editor) = self.editor.as_mut() {
                    editor
                        .notifications
                        .error("Runtime Control Failed", error.to_string());
                    editor.log.push(("WARN".into(), error.to_string()));
                }
            }
        }
        self.sync_editor_runtime_state();
        result
    }

    /// P6.5 Editor UI capture policy for one window event. Computed before the
    /// collector processes the event; also tracks captured mouse buttons so a
    /// drag that leaves a UI control stays captured until release.
    fn ui_captures_input_event(&mut self, event: &WindowEvent, editor_consumed: bool) -> bool {
        let pointer_over_viewport = |x: f64, y: f64| {
            self.editor
                .as_ref()
                .is_some_and(|editor| editor.pointer_over_viewport_physical(x, y))
        };
        match event {
            WindowEvent::KeyboardInput { event, .. } => {
                if editor_consumed {
                    return true;
                }
                match event.physical_key {
                    PhysicalKey::Code(key) => {
                        matches!(key, KeyCode::F1 | KeyCode::F2 | KeyCode::F5 | KeyCode::Tab)
                    }
                    _ => false,
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let over_viewport = self
                    .last_cursor_physical
                    .is_some_and(|(x, y)| pointer_over_viewport(x, y));
                if matches!(state, ElementState::Pressed) {
                    let captured =
                        editor_consumed || !self.ui_captured_buttons.is_empty() || !over_viewport;
                    if captured && !self.ui_captured_buttons.contains(button) {
                        self.ui_captured_buttons.push(*button);
                    }
                    captured
                } else {
                    let was_captured = self.ui_captured_buttons.contains(button);
                    self.ui_captured_buttons.retain(|held| held != button);
                    editor_consumed || was_captured || !over_viewport
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                !self.ui_captured_buttons.is_empty()
                    || !pointer_over_viewport(position.x, position.y)
            }
            WindowEvent::MouseWheel { .. } => {
                let over_viewport = self
                    .last_cursor_physical
                    .is_some_and(|(x, y)| pointer_over_viewport(x, y));
                !self.ui_captured_buttons.is_empty() || !over_viewport
            }
            _ => editor_consumed,
        }
    }

    /// Pause the active Runtime World. Valid only in Running; Paused keeps the
    /// same Runtime World, schedules and render source, and stops automatic
    /// FixedUpdate/Update execution without adding paused time.
    /// P6.5: held input is synchronized and pending edges/deltas are dropped.
    pub(crate) fn pause_playback(&mut self) -> Result<(), RuntimeControlError> {
        let result = match self.runtime.as_mut() {
            Some(runtime) => runtime.pause(),
            None => Err(RuntimeControlError::PauseWhileStopped),
        };
        if result.is_ok() {
            self.input_collector.sync_gameplay_held_only();
            let held_only = self.input_collector.held_only_frame();
            if let Some(runtime) = self.runtime.as_mut() {
                runtime.publish_input_frame(held_only);
            }
        }
        self.finish_runtime_control(
            result,
            "Paused (Runtime World)",
            "Play paused on the same Runtime World".into(),
        )
    }

    /// Resume the same Runtime World from Paused. Does not rerun Startup or
    /// rebuild schedules and does not add paused time to the accumulator.
    pub(crate) fn resume_playback(&mut self) -> Result<(), RuntimeControlError> {
        let result = match self.runtime.as_mut() {
            Some(runtime) => runtime.resume(),
            None => Err(RuntimeControlError::ResumeWhileStopped),
        };
        if result.is_ok() {
            // P6.5: paused edges/deltas never replay; held devices are synced.
            self.input_collector.sync_gameplay_held_only();
            let held_only = self.input_collector.held_only_frame();
            if let Some(runtime) = self.runtime.as_mut() {
                runtime.publish_input_frame(held_only);
            }
        }
        self.finish_runtime_control(
            result,
            "Playing (Runtime World)",
            "Play resumed on the same Runtime World".into(),
        )
    }

    /// Execute one fixed tick + PostUpdate while staying Paused.
    /// P6.5: the tick sees the current held device state with no edges from
    /// paused input or from the Editor UI Step click.
    pub(crate) fn step_playback(&mut self) -> Result<(), RuntimeControlError> {
        let result = match self.runtime.as_mut() {
            Some(runtime) => {
                if runtime.state() == RuntimeLifecycleState::Paused {
                    self.input_collector.sync_gameplay_held_only();
                    let held_only = self.input_collector.held_only_frame();
                    runtime.publish_input_frame(held_only);
                }
                runtime.step().map(|_| ())
            }
            None => Err(RuntimeControlError::StepWhileStopped),
        };
        let tick = self
            .runtime
            .as_ref()
            .map(|runtime| runtime.time().fixed_tick)
            .unwrap_or(0);
        self.finish_runtime_control(
            result,
            "Paused (Runtime World)",
            format!("Stepped one fixed tick ({tick})"),
        )
    }

    /// Play: snapshot live Editor World, build fresh Runtime World with fresh
    /// schedules, run Startup + initial PostUpdate, then switch the active
    /// render source. Failure is atomic: runtime stays None, Editor stays Edit.
    pub(crate) fn start_playback(&mut self) -> Result<(), RuntimePlayError> {
        let degraded_reason = self.editor.as_ref().and_then(|editor| {
            editor.is_degraded().then(|| {
                editor
                    .degraded_cause()
                    .unwrap_or("unknown cause")
                    .to_string()
            })
        });
        let config = self.runtime_config;
        // P6.5: Play starts from physically held devices only, with no old
        // edges or deltas.
        let initial_input = self.input_collector.held_only_frame();
        let result = start_runtime_session_with_config_and_input(
            &mut self.runtime,
            &mut self.ecs.world,
            self.runtime_registration.as_ref(),
            degraded_reason,
            config,
            initial_input,
        );
        match &result {
            Ok(()) => {
                self.input_collector.sync_gameplay_held_only();
                self.ui_captured_buttons.clear();
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.on_active_world_changed();
                }
                self.gpu_keys.clear();
                if let Some(editor) = self.editor.as_mut() {
                    editor.set_runtime_state(RuntimeLifecycleState::Running);
                    editor.log_info("Play started on a fresh Runtime World");
                    editor.status = "Playing (Runtime World)".into();
                }
            }
            Err(error) => {
                tracing::error!("play transition refused: {error}");
                if let Some(editor) = self.editor.as_mut() {
                    editor.notifications.error("Play Failed", error.to_string());
                    editor.status = "Play failed".into();
                    editor.log.push(("ERROR".into(), error.to_string()));
                    editor.set_runtime_state(RuntimeLifecycleState::Stopped);
                }
            }
        }
        result
    }

    /// Stop: destroy the Runtime World, run Shutdown once, clear entity-keyed
    /// renderer caches, and return to the untouched Editor World. Repeated Stop
    /// is safe and never runs Shutdown twice.
    pub(crate) fn stop_playback(&mut self) -> RuntimeStopOutcome {
        let outcome = stop_runtime_session(&mut self.runtime);
        if outcome == RuntimeStopOutcome::Stopped {
            // P6.5: drop gameplay edges/deltas and re-sync held state for the
            // next Play; Runtime input resources are gone with the World.
            self.input_collector.sync_gameplay_held_only();
            self.ui_captured_buttons.clear();
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.on_active_world_changed();
            }
            self.gpu_keys.clear();
            if let Some(editor) = self.editor.as_mut() {
                editor.set_runtime_state(RuntimeLifecycleState::Stopped);
                editor.log_info("Play stopped; Runtime World destroyed");
                editor.status = "Ready".into();
            }
        } else if let Some(editor) = self.editor.as_mut() {
            editor.set_runtime_state(RuntimeLifecycleState::Stopped);
        }
        outcome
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
        self.sync_playback();
        // P6.5: one gameplay input snapshot per application frame. Running
        // publishes it before FixedUpdate/Update/PostUpdate; non-Running drops
        // edges and deltas so paused/stopped input cannot replay.
        let frame_input = self.input_collector.take_frame();
        if let Some(runtime) = self.runtime.as_mut()
            && runtime.state() == RuntimeLifecycleState::Running
        {
            runtime.publish_input_frame(frame_input);
        }
        let playing = self.runtime.is_some();

        let step_seconds = self
            .runtime
            .as_ref()
            .map(|runtime| runtime.config().fixed_timestep as f32)
            .unwrap_or(self.game_loop.fixed_step as f32);
        // P6.3/P6.4: in Play mode (Running or Paused) the Editor World is
        // completely frozen. The Runtime World runs the P6.4 frame loop from
        // the same authoritative frame delta (`Clock::tick`); Paused is a
        // no-op and Editor World ticks only when Stopped.
        let loop_timings: LoopTimings = if let Some(runtime) = self.runtime.as_mut() {
            let stats = runtime.advance_frame(frame_time.as_secs_f64());
            LoopTimings {
                editor_ms: 0.0,
                fixed_ms: stats.fixed_ms,
                update_ms: stats.update_ms,
                post_ms: stats.post_ms,
                steps: stats.fixed_steps,
            }
        } else {
            self.game_loop
                .tick(&mut self.ecs.world, frame_time.as_secs_f64())
        };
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

        // Editor camera flight and view-camera writes target the Editor World;
        // during Play they are skipped so the Editor World stays untouched.
        if !playing {
            self.update_camera_controller(step_seconds);
            // Apply view-mode camera changes before extracting the render
            // snapshot so the surface pass matches the editor viewport.
            if let Some(editor) = self.editor.as_mut() {
                editor.apply_view_camera(&mut self.ecs.world);
            }
        }
        // P5.7.1: drain confirmed asset deletions queued by the editor
        // before renderer preparation and ECS resolution for this frame.
        if let (Some(editor), Some(renderer)) = (self.editor.as_mut(), self.renderer.as_mut()) {
            editor.drain_gpu_unloads_to(renderer);
        }
        // Resolve MeshFilter/MeshRenderer refs and upload on demand BEFORE
        // snapshot extraction. The active render World is the Runtime World in
        // Play and the Editor World in Edit; only that World is synced.
        let fallback_camera = if playing {
            // Use the same vertical FOV as the visible editor viewport so the
            // view-only fallback does not change framing on Play.
            let editor_fov = self
                .editor
                .as_ref()
                .map(|editor| editor.camera_fov.to_radians());
            editor_camera_fallback(&mut self.ecs.world).map(|(mut camera, transform)| {
                if let Some(fov) = editor_fov {
                    camera.fov = fov;
                }
                (camera, transform)
            })
        } else {
            None
        };
        {
            let (_, render_world) = active_render_world(&mut self.runtime, &mut self.ecs.world);
            if let (Some(renderer), Some(project_paths)) =
                (self.renderer.as_mut(), self.project_paths.as_ref())
            {
                renderer.sync_world_renderables(
                    render_world,
                    Some(&self.asset_context.registry),
                    project_paths,
                );
            }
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
        {
            let (render_source, render_world) =
                active_render_world(&mut self.runtime, &mut self.ecs.world);
            render_snapshot.collect_for_active_world(
                render_world,
                render_source == RenderWorldSource::Runtime,
                fallback_camera,
            );
        }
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
            // otherwise the surface render lags the active camera by a frame.
            if let Some((camera, transform)) = render_snapshot.camera {
                renderer.set_camera(&camera, &transform);
            }

            // Keep GPU resources for every living Renderable in the active
            // render World, including hidden or frustum-culled ones.
            let (_, render_world) = active_render_world(&mut self.runtime, &mut self.ecs.world);
            collect_renderable_gpu_keys_into(render_world, &mut self.gpu_keys);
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
            let (_, render_world) = active_render_world(&mut self.runtime, &mut self.ecs.world);
            active_world_counts(render_world)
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
                // P6.2 removes the old per-system timing shim; the panel now
                // lists native schedule systems by phase without fabricated
                // timings. P6.6 adds real scheduler diagnostics.
                let systems_info = match self.runtime.as_ref() {
                    Some(runtime) => runtime.schedules().system_infos(),
                    None => self.game_loop.schedules().system_infos(),
                };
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
                        // Panels stay bound to the Editor World; the viewport
                        // renders the active render World (Runtime during Play).
                        let runtime_world =
                            self.runtime.as_mut().map(|runtime| runtime.world_mut());
                        editor.draw(
                            window,
                            frame,
                            &view,
                            renderer,
                            &mut self.ecs.world,
                            runtime_world,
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

fn p574_spawn_mesh_entity(
    app: &mut EngineApp,
    name: &str,
    mesh_path: String,
    material_path: String,
) -> bevy_ecs::entity::Entity {
    use crate::core::components::{MeshFilter, MeshRenderer};
    app.ecs
        .world
        .spawn((
            crate::ecs::Name(name.to_string()),
            crate::transform::Transform::default(),
            crate::transform::GlobalTransform::default(),
            MeshFilter { mesh_path },
            MeshRenderer {
                material_path,
                ..Default::default()
            },
        ))
        .id()
}

/// P5.7.4 Stage B main-thread real-GPU validation. Uses the production
/// `Editor::delete_content` / `Editor::reimport_asset_path` paths, the
/// production pending unload queue, and the real `EngineApp::update()` frame
/// (which runs `Editor::drain_gpu_unloads_to` before sync/cleanup/render).
pub(crate) fn run_p574_delete_integration_checks(
    app: &mut EngineApp,
    reporter: &mut crate::p574_validation::ValidationReporter,
    project_root: &std::path::Path,
) {
    use crate::asset_database::{AssetId, AssetType, CanonicalAssetRef, derive_sub_asset_id};
    use crate::gltf_importer::{MaterialData, MeshData, TextureData};

    macro_rules! require {
        ($condition:expr, $($arg:tt)*) => {
            if !$condition {
                return Err(format!($($arg)*));
            }
        };
    }

    // Start one real production frame so startup-only state is settled.
    app.update();
    let (Some(renderer), Some(_editor)) = (app.renderer.as_ref(), app.editor.as_ref()) else {
        reporter.fail(
            "ENV-GPU",
            "renderer/editor unavailable: GPU adapter creation failed",
        );
        return;
    };
    if let Some(info) = &renderer.adapter_info {
        reporter.set_adapter(crate::p574_validation::AdapterRecord {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            vendor: info.vendor,
            device: info.device,
        });
    }

    // Dispose the startup scene renderables so only validation entities draw.
    {
        let world = &mut app.ecs.world;
        let startup: Vec<bevy_ecs::entity::Entity> = world
            .query::<(bevy_ecs::entity::Entity, &Renderable)>()
            .iter(world)
            .map(|(entity, _)| entity)
            .collect();
        for entity in startup {
            world.despawn(entity);
        }
    }
    app.update();

    let baseline_registry_ids: Vec<AssetId> = app
        .asset_context
        .registry
        .iter()
        .map(|(id, _)| *id)
        .collect();
    let baseline_queue_len = app
        .editor
        .as_ref()
        .map(|editor| editor.pending_gpu_unloads.len())
        .unwrap_or(usize::MAX);
    let baseline_gpu_live = app
        .renderer
        .as_ref()
        .map(|renderer| renderer.gpu_memory_snapshot().registry);
    let baseline_pending_model = app
        .renderer
        .as_ref()
        .map(|renderer| renderer.diagnostic_pending_model_uploads_len())
        .unwrap_or(usize::MAX);
    let baseline_pending_material = app
        .renderer
        .as_ref()
        .map(|renderer| renderer.diagnostic_pending_material_rebinds_len())
        .unwrap_or(usize::MAX);
    let baseline_model_transforms = app
        .renderer
        .as_ref()
        .map(|renderer| renderer.diagnostic_model_transforms_len())
        .unwrap_or(usize::MAX);
    let baseline_resolution_cache = app
        .renderer
        .as_ref()
        .map(|renderer| renderer.diagnostic_resolution_cache_len())
        .unwrap_or(usize::MAX);
    let baseline_tombstones = app
        .renderer
        .as_ref()
        .map(|renderer| renderer.diagnostic_unloaded_tombstone_count())
        .unwrap_or(usize::MAX);

    let canonical_root = match project_root.canonicalize() {
        Ok(root) => root,
        Err(error) => {
            reporter.fail(
                "ENV-SETUP",
                format!("cannot canonicalize fixture root: {error}"),
            );
            return;
        }
    };
    let model_dir = canonical_root.join("assets").join("models");
    let source = match crate::p574_validation::write_expanded_fixture(&model_dir) {
        Ok(path) => path,
        Err(error) => {
            reporter.fail("ENV-SETUP", error);
            return;
        }
    };
    let relative = app
        .project_paths
        .as_ref()
        .expect("validation project paths")
        .project_relative(&source);
    let relative_str = relative.to_string_lossy().replace('\\', "/");

    let initial = match app.editor.as_mut().expect("editor").reimport_asset_path(
        &source,
        app.renderer.as_mut().expect("renderer"),
        &mut app.asset_context,
        app.asset_context_load_failed,
    ) {
        Ok(result) => result,
        Err(error) => {
            reporter.fail(
                "ENV-SETUP",
                format!("initial production import failed: {error}"),
            );
            return;
        }
    };
    let old_root = initial.asset_id;
    let old_mesh_b = derive_sub_asset_id(old_root, "mesh", 1, Some(0));
    let old_mat_b = derive_sub_asset_id(old_root, "material", 1, None);
    let Some(old_tex) = initial.dependencies.iter().copied().find(|id| {
        app.asset_context
            .registry
            .get(*id)
            .is_some_and(|meta| meta.asset_type == AssetType::Texture)
    }) else {
        reporter.fail("ENV-SETUP", "imported fixture has no texture dependency");
        return;
    };
    let mut old_deleted_ids: Vec<AssetId> = std::iter::once(old_root)
        .chain(initial.dependencies.iter().copied())
        .collect();
    old_deleted_ids.sort_by_key(|id| id.0.as_u128());
    old_deleted_ids.dedup();

    let old_mesh_rev = app
        .asset_context
        .registry
        .get(old_mesh_b)
        .map(|m| m.revision);
    let old_mat_rev = app
        .asset_context
        .registry
        .get(old_mat_b)
        .map(|m| m.revision);
    let old_tex_rev = app.asset_context.registry.get(old_tex).map(|m| m.revision);
    let old_mesh_epoch = app.asset_context.registry.lifecycle_epoch(old_mesh_b);
    let old_mat_epoch = app.asset_context.registry.lifecycle_epoch(old_mat_b);
    let old_tex_epoch = app.asset_context.registry.lifecycle_epoch(old_tex);
    let old_mesh_data = app
        .asset_context
        .registry
        .get_data::<MeshData>(old_mesh_b)
        .cloned();
    let old_mat_data = app
        .asset_context
        .registry
        .get_data::<MaterialData>(old_mat_b)
        .cloned();
    let old_tex_data = app
        .asset_context
        .registry
        .get_data::<TextureData>(old_tex)
        .cloned();
    if old_mesh_rev.is_none()
        || old_mat_rev.is_none()
        || old_tex_rev.is_none()
        || old_mesh_epoch.is_none()
        || old_mat_epoch.is_none()
        || old_tex_epoch.is_none()
        || old_mesh_data.is_none()
        || old_mat_data.is_none()
        || old_tex_data.is_none()
    {
        reporter.fail(
            "ENV-SETUP",
            "expanded fixture did not produce complete sub-asset payloads",
        );
        return;
    }
    let old_mesh_rev = old_mesh_rev.unwrap();
    let old_mat_rev = old_mat_rev.unwrap();
    let old_tex_rev = old_tex_rev.unwrap();
    let old_mesh_epoch = old_mesh_epoch.unwrap();
    let old_mat_epoch = old_mat_epoch.unwrap();
    let old_tex_epoch = old_tex_epoch.unwrap();
    let old_mesh_data = old_mesh_data.unwrap();
    let old_mat_data = old_mat_data.unwrap();
    let old_tex_data = old_tex_data.unwrap();

    let old_mesh_a = derive_sub_asset_id(old_root, "mesh", 0, Some(0));
    let old_mat_a = derive_sub_asset_id(old_root, "material", 0, None);
    let direct_entity = p574_spawn_mesh_entity(
        app,
        "p574-direct-b",
        CanonicalAssetRef::mesh_ref(&relative_str, 1, 0),
        CanonicalAssetRef::material_ref(&relative_str, 1),
    );
    let textured_entity = p574_spawn_mesh_entity(
        app,
        "p574-direct-a",
        CanonicalAssetRef::mesh_ref(&relative_str, 0, 0),
        CanonicalAssetRef::material_ref(&relative_str, 0),
    );
    app.update();
    {
        let Some(renderer) = app.renderer.as_ref() else {
            reporter.fail("ENV-SETUP", "renderer disappeared before upload check");
            return;
        };
        if !renderer.diagnostic_mesh_live(old_mesh_b)
            || !renderer.diagnostic_material_live(old_mat_b)
            || !renderer.diagnostic_mesh_live(old_mesh_a)
            || !renderer.diagnostic_material_live(old_mat_a)
            || !renderer.diagnostic_texture_live(old_tex)
        {
            reporter.fail(
                "ENV-SETUP",
                format!(
                    "production sync did not upload all imported assets (mesh_b={} mat_b={} mesh_a={} mat_a={} tex={} relative={:?})",
                    renderer.diagnostic_mesh_live(old_mesh_b),
                    renderer.diagnostic_material_live(old_mat_b),
                    renderer.diagnostic_mesh_live(old_mesh_a),
                    renderer.diagnostic_material_live(old_mat_a),
                    renderer.diagnostic_texture_live(old_tex),
                    relative_str
                ),
            );
            return;
        }
    }
    // Convert both to isolated direct Renderables (no MeshFilter/MeshRenderer)
    // so post-unload draw calls prove the assets are gone, not fallback-rebound.
    {
        let world = &mut app.ecs.world;
        for entity_id in [direct_entity, textured_entity] {
            let mut entity = world.entity_mut(entity_id);
            entity.remove::<crate::core::components::MeshFilter>();
            entity.remove::<crate::core::components::MeshRenderer>();
        }
    }
    app.update();
    let pre_delete_draw_calls = app
        .renderer
        .as_ref()
        .map(|renderer| renderer.frame_draw_calls)
        .unwrap_or(0);
    let mut expected_tombstone_count: Option<usize> = None;

    reporter.run("D1_editor_delete_queue", || {
        require!(
            app.renderer
                .as_ref()
                .is_some_and(|renderer| renderer.diagnostic_mesh_live(old_mesh_b)),
            "mesh must be live before Editor delete"
        );
        let editor = app.editor.as_mut().ok_or("editor missing")?;
        editor.delete_content(
            &source,
            &mut app.asset_context,
            app.asset_context_load_failed,
        );
        require!(
            !source.exists(),
            "delete_content did not remove the source file"
        );
        require!(
            editor.pending_gpu_unloads.len() == old_deleted_ids.len(),
            "pending_gpu_unloads len {} != deleted ids {}",
            editor.pending_gpu_unloads.len(),
            old_deleted_ids.len()
        );
        for id in &old_deleted_ids {
            require!(
                editor.pending_gpu_unloads.contains(*id),
                "deleted id {id} was not queued by Editor::delete_content"
            );
            require!(
                !app.asset_context.registry.contains(*id),
                "deleted id {id} still present in AssetRegistry"
            );
        }
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        require!(
            renderer.diagnostic_mesh_live(old_mesh_b),
            "Renderer unloaded the mesh before the App drain ran"
        );
        require!(
            !renderer.diagnostic_asset_tombstoned(old_mesh_b),
            "mesh tombstoned before the App drain ran"
        );
        Ok(())
    });

    reporter.run("D2_app_drain_renderer_unload", || {
        app.update();
        require!(
            app.editor
                .as_ref()
                .is_some_and(|editor| editor.pending_gpu_unloads.len() == 0),
            "App drain did not empty pending_gpu_unloads"
        );
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        require!(
            !renderer.diagnostic_mesh_live(old_mesh_b),
            "mesh manager still owns the deleted mesh after App drain"
        );
        require!(
            !renderer.diagnostic_material_live(old_mat_b),
            "material manager still owns the deleted material after App drain"
        );
        require!(
            !renderer.diagnostic_texture_live(old_tex),
            "texture manager still owns the deleted texture after App drain"
        );
        for id in [old_mesh_b, old_mat_b, old_mesh_a, old_mat_a, old_tex] {
            require!(
                renderer.diagnostic_asset_tombstoned(id),
                "Renderer::unload_asset did not tombstone GPU-owned asset {id}"
            );
        }
        let tombstone_count = renderer.diagnostic_unloaded_tombstone_count();
        require!(
            tombstone_count >= baseline_tombstones + 5,
            "unexpected tombstone count {} after unloading 5 GPU-owned assets",
            tombstone_count
        );
        expected_tombstone_count = Some(tombstone_count);
        require!(
            renderer.frame_draw_calls == 0,
            "deleted direct Renderable still drew (frame_draw_calls={})",
            renderer.frame_draw_calls
        );
        require!(
            renderer.diagnostic_pending_model_uploads_len() == 0
                && renderer.diagnostic_pending_material_rebinds_len() == 0,
            "pending upload/rebind work left after drain"
        );
        Ok(())
    });

    reporter.run("D3_cleanup_next_frame", || {
        app.update();
        require!(
            app.editor
                .as_ref()
                .is_some_and(|editor| editor.pending_gpu_unloads.len() == 0),
            "pending queue not empty on next frame"
        );
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        require!(
            !renderer.diagnostic_mesh_live(old_mesh_b)
                && !renderer.diagnostic_material_live(old_mat_b)
                && !renderer.diagnostic_texture_live(old_tex),
            "deleted resources reappeared on the next frame"
        );
        require!(
            renderer.diagnostic_asset_tombstoned(old_mesh_b),
            "tombstone lost on the next frame"
        );
        require!(
            renderer.frame_draw_calls == 0,
            "next frame drew the deleted direct Renderable (frame_draw_calls={})",
            renderer.frame_draw_calls
        );
        require!(
            renderer.diagnostic_pending_model_uploads_len() == 0
                && renderer.diagnostic_pending_material_rebinds_len() == 0,
            "cleanup left pending work"
        );
        Ok(())
    });

    reporter.run("D4_late_upload_rejected", || {
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let mesh_handle = renderer.upload_mesh_for_lifecycle(
            old_mesh_b,
            old_mesh_rev,
            old_mesh_epoch,
            &old_mesh_data,
        );
        require!(
            mesh_handle == renderer.cube_mesh(),
            "late old-lifecycle mesh upload was not rejected with fallback"
        );
        let mat_handle = renderer.upload_material_for_lifecycle(
            old_mat_b,
            old_mat_rev,
            old_mat_epoch,
            &old_mat_data,
        );
        require!(
            mat_handle == renderer.cube_material(),
            "late old-lifecycle material upload was not rejected with fallback"
        );
        let texture_result = renderer.upload_texture_for_lifecycle(
            old_tex,
            old_tex_rev,
            old_tex_epoch,
            &old_tex_data,
        );
        require!(
            texture_result.is_err(),
            "late old-lifecycle texture upload was accepted"
        );
        require!(
            !renderer.diagnostic_mesh_live(old_mesh_b)
                && !renderer.diagnostic_material_live(old_mat_b)
                && !renderer.diagnostic_texture_live(old_tex),
            "late upload resurrected a deleted manager entry"
        );
        let snapshot = renderer.gpu_memory_snapshot();
        require!(
            snapshot.uploaded_meshes > 0,
            "expected prior mesh upload counter to exist"
        );
        Ok(())
    });

    reporter.run("D9_manager_registry_pending_baseline", || {
        let registry_ids: Vec<AssetId> = app
            .asset_context
            .registry
            .iter()
            .map(|(id, _)| *id)
            .collect();
        require!(
            registry_ids == baseline_registry_ids,
            "AssetRegistry ids {:?} != baseline {:?}",
            registry_ids,
            baseline_registry_ids
        );
        let editor = app.editor.as_ref().ok_or("editor missing")?;
        require!(
            editor.pending_gpu_unloads.len() == baseline_queue_len,
            "pending queue len {} != baseline {}",
            editor.pending_gpu_unloads.len(),
            baseline_queue_len
        );
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        let gpu_live = renderer.gpu_memory_snapshot().registry;
        require!(
            Some(gpu_live) == baseline_gpu_live,
            "GPU live totals {:?} != baseline {:?}",
            gpu_live,
            baseline_gpu_live
        );
        require!(
            renderer.diagnostic_pending_model_uploads_len() == baseline_pending_model
                && renderer.diagnostic_pending_material_rebinds_len() == baseline_pending_material
                && renderer.diagnostic_model_transforms_len() == baseline_model_transforms
                && renderer.diagnostic_resolution_cache_len() == baseline_resolution_cache,
            "pending/model/resolution baseline mismatch"
        );
        require!(
            expected_tombstone_count
                .is_some_and(|expected| renderer.diagnostic_unloaded_tombstone_count() == expected),
            "tombstone count {} != observed unload tombstone count {:?}",
            renderer.diagnostic_unloaded_tombstone_count(),
            expected_tombstone_count
        );
        Ok(())
    });

    reporter.run("D5_failed_delete_no_queue", || {
        let missing = model_dir.join("p574_missing_source.gltf");
        let queue_before = app
            .editor
            .as_ref()
            .map(|editor| editor.pending_gpu_unloads.len());
        let registry_before = app.asset_context.registry.len();
        let tombstones_before = app
            .renderer
            .as_ref()
            .map(|renderer| renderer.diagnostic_unloaded_tombstone_count());
        let editor = app.editor.as_mut().ok_or("editor missing")?;
        editor.delete_content(
            &missing,
            &mut app.asset_context,
            app.asset_context_load_failed,
        );
        require!(
            Some(editor.pending_gpu_unloads.len()) == queue_before,
            "failed delete changed the pending unload queue"
        );
        require!(
            app.asset_context.registry.len() == registry_before,
            "failed delete changed AssetRegistry length"
        );
        require!(
            app.renderer
                .as_ref()
                .map(|renderer| renderer.diagnostic_unloaded_tombstone_count())
                == tombstones_before,
            "failed delete changed tombstone count"
        );
        Ok(())
    });

    // --- Shrink -> unload -> expand lifecycle regression (D6/D7/D8/D10). ---
    let expanded2 = match crate::p574_validation::write_expanded_fixture(&model_dir) {
        Ok(path) => path,
        Err(error) => {
            reporter.fail("ENV-SETUP", error);
            return;
        }
    };
    let second = match app.editor.as_mut().expect("editor").reimport_asset_path(
        &expanded2,
        app.renderer.as_mut().expect("renderer"),
        &mut app.asset_context,
        app.asset_context_load_failed,
    ) {
        Ok(result) => result,
        Err(error) => {
            reporter.fail(
                "ENV-SETUP",
                format!("second production import failed: {error}"),
            );
            return;
        }
    };
    let root2 = second.asset_id;
    let mesh_a = derive_sub_asset_id(root2, "mesh", 0, Some(0));
    let mat_a = derive_sub_asset_id(root2, "material", 0, None);
    let mesh_b = derive_sub_asset_id(root2, "mesh", 1, Some(0));
    let mat_b = derive_sub_asset_id(root2, "material", 1, None);
    let Some(tex_id) = second.dependencies.iter().copied().find(|id| {
        app.asset_context
            .registry
            .get(*id)
            .is_some_and(|meta| meta.asset_type == AssetType::Texture)
    }) else {
        reporter.fail("ENV-SETUP", "second fixture has no texture dependency");
        return;
    };
    let old_mesh_epoch_b = app.asset_context.registry.lifecycle_epoch(mesh_b);
    let old_mat_epoch_b = app.asset_context.registry.lifecycle_epoch(mat_b);
    let old_tex_epoch_b = app.asset_context.registry.lifecycle_epoch(tex_id);
    let old_mesh_rev_b = app.asset_context.registry.get(mesh_b).map(|m| m.revision);
    let old_mat_rev_b = app.asset_context.registry.get(mat_b).map(|m| m.revision);
    let mesh_b_data = app
        .asset_context
        .registry
        .get_data::<MeshData>(mesh_b)
        .cloned();
    let mat_b_data = app
        .asset_context
        .registry
        .get_data::<MaterialData>(mat_b)
        .cloned();
    if old_mesh_epoch_b.is_none()
        || old_mat_epoch_b.is_none()
        || old_tex_epoch_b.is_none()
        || old_mesh_rev_b.is_none()
        || old_mat_rev_b.is_none()
        || mesh_b_data.is_none()
        || mat_b_data.is_none()
    {
        reporter.fail("ENV-SETUP", "second expanded fixture payloads incomplete");
        return;
    }
    let old_mesh_epoch_b = old_mesh_epoch_b.unwrap();
    let old_mat_epoch_b = old_mat_epoch_b.unwrap();
    let old_tex_epoch_b = old_tex_epoch_b.unwrap();
    let old_mesh_rev_b = old_mesh_rev_b.unwrap();
    let old_mat_rev_b = old_mat_rev_b.unwrap();
    let mesh_b_data = mesh_b_data.unwrap();
    let mat_b_data = mat_b_data.unwrap();

    let entity_a = p574_spawn_mesh_entity(
        app,
        "p574-a",
        CanonicalAssetRef::mesh_ref(&relative_str, 0, 0)
            .as_str()
            .to_string(),
        CanonicalAssetRef::material_ref(&relative_str, 0)
            .as_str()
            .to_string(),
    );
    let entity_b = p574_spawn_mesh_entity(
        app,
        "p574-b",
        CanonicalAssetRef::mesh_ref(&relative_str, 1, 0)
            .as_str()
            .to_string(),
        CanonicalAssetRef::material_ref(&relative_str, 1)
            .as_str()
            .to_string(),
    );
    app.update();
    {
        let Some(renderer) = app.renderer.as_ref() else {
            reporter.fail("ENV-SETUP", "renderer disappeared before shrink setup");
            return;
        };
        if !renderer.diagnostic_mesh_live(mesh_b)
            || !renderer.diagnostic_material_live(mat_b)
            || !renderer.diagnostic_texture_live(tex_id)
        {
            reporter.fail("ENV-SETUP", "shrink setup assets were not uploaded");
            return;
        }
    }

    reporter.run("D6_shrink_dropped_subassets", || {
        let _ = crate::p574_validation::write_shrunk_fixture(&model_dir)?;
        let result = app
            .editor
            .as_mut()
            .ok_or("editor missing")?
            .reimport_asset_path(
                &expanded2,
                app.renderer.as_mut().ok_or("renderer missing")?,
                &mut app.asset_context,
                app.asset_context_load_failed,
            )
            .map_err(|error| format!("shrink reimport failed: {error}"))?;
        require!(
            result.asset_id == root2,
            "shrink reimport changed the model root id"
        );
        let editor = app.editor.as_ref().ok_or("editor missing")?;
        require!(
            editor.pending_gpu_unloads.contains(mesh_b)
                && editor.pending_gpu_unloads.contains(mat_b),
            "shrink reimport did not queue dropped MeshB/MatB"
        );
        require!(
            !editor.pending_gpu_unloads.contains(root2)
                && !editor.pending_gpu_unloads.contains(mesh_a)
                && !editor.pending_gpu_unloads.contains(mat_a),
            "shrink reimport queued a surviving asset"
        );
        require!(
            !app.asset_context.registry.contains(mesh_b)
                && !app.asset_context.registry.contains(mat_b),
            "dropped assets still registered after shrink"
        );
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        require!(
            renderer.diagnostic_mesh_live(mesh_b),
            "dropped mesh was unloaded before the App drain"
        );
        app.update();
        require!(
            app.editor
                .as_ref()
                .is_some_and(|editor| editor.pending_gpu_unloads.len() == 0),
            "App drain did not empty shrink unload queue"
        );
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        require!(
            !renderer.diagnostic_mesh_live(mesh_b) && !renderer.diagnostic_material_live(mat_b),
            "dropped sub-assets still live in managers after App drain"
        );
        require!(
            renderer.diagnostic_asset_tombstoned(mesh_b)
                && renderer.diagnostic_asset_tombstoned(mat_b),
            "dropped sub-assets were not tombstoned"
        );
        require!(
            renderer.diagnostic_mesh_live(mesh_a)
                && renderer.diagnostic_material_live(mat_a)
                && renderer.diagnostic_texture_live(tex_id),
            "surviving MeshA/MatA/texture lost after shrink"
        );
        Ok(())
    });

    let new_mesh_epoch_b = app.asset_context.registry.lifecycle_epoch(mesh_b);
    let new_mat_epoch_b = app.asset_context.registry.lifecycle_epoch(mat_b);
    let new_mesh_rev_b = app.asset_context.registry.get(mesh_b).map(|m| m.revision);
    let new_mat_rev_b = app.asset_context.registry.get(mat_b).map(|m| m.revision);

    reporter.run("D7_expand_new_lifecycle_not_blocked", || {
        let _ = crate::p574_validation::write_expanded_fixture(&model_dir)?;
        let result = app
            .editor
            .as_mut()
            .ok_or("editor missing")?
            .reimport_asset_path(
                &expanded2,
                app.renderer.as_mut().ok_or("renderer missing")?,
                &mut app.asset_context,
                app.asset_context_load_failed,
            )
            .map_err(|error| format!("expand reimport failed: {error}"))?;
        require!(result.asset_id == root2, "expand changed the model root id");
        require!(
            app.asset_context.registry.contains(mesh_b)
                && app.asset_context.registry.contains(mat_b),
            "expand did not restore deterministic MeshB/MatB ids"
        );
        let new_mesh_epoch = app.asset_context.registry.lifecycle_epoch(mesh_b);
        let new_mat_epoch = app.asset_context.registry.lifecycle_epoch(mat_b);
        require!(
            new_mesh_epoch.is_some_and(|epoch| epoch > old_mesh_epoch_b)
                && new_mat_epoch.is_some_and(|epoch| epoch > old_mat_epoch_b),
            "expand did not mint a larger lifecycle epoch: {:?}/{:?}",
            new_mesh_epoch,
            new_mat_epoch
        );
        require!(
            app.asset_context.registry.get(mesh_b).map(|m| m.revision) == Some(old_mesh_rev_b)
                && app.asset_context.registry.get(mat_b).map(|m| m.revision) == Some(old_mat_rev_b),
            "expanded deterministic content revision changed unexpectedly"
        );
        let editor = app.editor.as_ref().ok_or("editor missing")?;
        require!(
            !editor.pending_gpu_unloads.contains(mesh_b)
                && !editor.pending_gpu_unloads.contains(mat_b),
            "expand queued recreated assets for unload"
        );
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        require!(
            renderer.diagnostic_asset_tombstoned(mesh_b),
            "expand unexpectedly erased the old tombstone"
        );
        app.update();
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        require!(
            renderer.diagnostic_mesh_live(mesh_b)
                && renderer.diagnostic_material_live(mat_b)
                && renderer.diagnostic_texture_live(tex_id),
            "production sync did not upload the new expand lifecycle"
        );
        let world = &app.ecs.world;
        let renderable = world
            .get::<Renderable>(entity_b)
            .ok_or("expand entity has no Renderable")?;
        require!(
            renderable.mesh.asset_id() == mesh_b,
            "Renderable mesh handle did not bind recreated MeshB"
        );
        // Old lifecycle upload after new lifecycle is live stays rejected.
        let new_epoch = new_mesh_epoch.unwrap();
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let rejected = renderer.upload_mesh_for_lifecycle(
            mesh_b,
            old_mesh_rev_b,
            old_mesh_epoch_b,
            &mesh_b_data,
        );
        require!(
            rejected == renderer.cube_mesh(),
            "old lifecycle late upload was accepted after expand"
        );
        require!(
            renderer.diagnostic_mesh_live(mesh_b),
            "old late upload removed the new live mesh"
        );
        let accepted =
            renderer.upload_mesh_for_lifecycle(mesh_b, old_mesh_rev_b, new_epoch, &mesh_b_data);
        require!(
            accepted != renderer.cube_mesh() && accepted.asset_id() == mesh_b,
            "new lifecycle upload was rejected by the old tombstone"
        );
        Ok(())
    });

    reporter.run("D8_failed_reimport_rollback", || {
        crate::p574_validation::write_corrupt_fixture(&expanded2)?;
        let mut registry_ids_before: Vec<AssetId> = app
            .asset_context
            .registry
            .iter()
            .map(|(id, _)| *id)
            .collect();
        registry_ids_before.sort_by_key(|id| id.0.as_u128());
        let mesh_rev_before = app.asset_context.registry.get(mesh_b).map(|m| m.revision);
        let mesh_epoch_before = app.asset_context.registry.lifecycle_epoch(mesh_b);
        let tomb_before = app
            .renderer
            .as_ref()
            .map(|renderer| renderer.diagnostic_unloaded_tombstone_count());
        let result = app
            .editor
            .as_mut()
            .ok_or("editor missing")?
            .reimport_asset_path(
                &expanded2,
                app.renderer.as_mut().ok_or("renderer missing")?,
                &mut app.asset_context,
                app.asset_context_load_failed,
            );
        require!(result.is_err(), "corrupt reimport unexpectedly succeeded");
        let mut registry_ids_after: Vec<AssetId> = app
            .asset_context
            .registry
            .iter()
            .map(|(id, _)| *id)
            .collect();
        registry_ids_after.sort_by_key(|id| id.0.as_u128());
        require!(
            registry_ids_after == registry_ids_before,
            "failed reimport changed AssetRegistry"
        );
        require!(
            app.asset_context.registry.get(mesh_b).map(|m| m.revision) == mesh_rev_before,
            "failed reimport changed the surviving content revision"
        );
        // Rollback re-registers the pre-import snapshot through the public
        // register path; the runtime-only lifecycle epoch may therefore mint a
        // newer value, but it must never move backwards for a live resource.
        require!(
            app.asset_context
                .registry
                .lifecycle_epoch(mesh_b)
                .is_some_and(|epoch| Some(epoch) >= mesh_epoch_before),
            "failed reimport lost or rewound the surviving lifecycle epoch"
        );
        require!(
            app.editor
                .as_ref()
                .is_some_and(|editor| editor.pending_gpu_unloads.len() == 0),
            "failed reimport queued unload ids"
        );
        require!(
            app.renderer
                .as_ref()
                .map(|renderer| renderer.diagnostic_unloaded_tombstone_count())
                == tomb_before,
            "failed reimport changed tombstones"
        );
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        require!(
            renderer.diagnostic_mesh_live(mesh_b)
                && renderer.diagnostic_material_live(mat_b)
                && renderer.diagnostic_texture_live(tex_id),
            "failed reimport removed live GPU resources"
        );
        app.update();
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        require!(
            renderer.diagnostic_mesh_live(mesh_b)
                && renderer.diagnostic_material_live(mat_b)
                && renderer.diagnostic_texture_live(tex_id),
            "live resources lost on the frame after failed reimport"
        );
        Ok(())
    });

    reporter.run("D10_dependent_material_fallback", || {
        // Detach the MeshA/MatA entity so App sync cannot legitimately re-upload
        // the still-registered texture payload on the next frame; the unload
        // itself must still rebind the surviving dependent material to fallback.
        {
            let world = &mut app.ecs.world;
            let mut entity = world.entity_mut(entity_a);
            entity.remove::<crate::core::components::MeshFilter>();
            entity.remove::<crate::core::components::MeshRenderer>();
        }
        let editor = app.editor.as_mut().ok_or("editor missing")?;
        editor.queue_gpu_unloads([tex_id]);
        app.update();
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        require!(
            !renderer.diagnostic_texture_live(tex_id),
            "dependent-material test texture stayed live after App drain"
        );
        require!(
            renderer.diagnostic_material_live(mat_a) && renderer.diagnostic_material_live(mat_b),
            "surviving materials were removed instead of rebound"
        );
        require!(
            renderer.diagnostic_pending_material_rebinds_len() == 0,
            "dependent material rebind stayed pending"
        );
        Ok(())
    });

    let _ = (
        pre_delete_draw_calls,
        old_tex_epoch_b,
        mat_b_data,
        new_mesh_epoch_b,
        new_mat_epoch_b,
        new_mesh_rev_b,
        new_mat_rev_b,
    );
}

fn p574_stage_c_mesh_data(name: &str) -> crate::gltf_importer::MeshData {
    use crate::gltf_importer::{MeshBounds, MeshData, MeshVertex, PrimitiveType};
    let corners = [
        ([-0.5, -0.5, 0.0], [0.0, 0.0]),
        ([0.5, -0.5, 0.0], [1.0, 0.0]),
        ([0.5, 0.5, 0.0], [1.0, 1.0]),
        ([-0.5, 0.5, 0.0], [0.0, 1.0]),
    ];
    MeshData {
        vertices: corners
            .into_iter()
            .map(|(position, [u, v])| MeshVertex {
                position,
                normal: [0.0, 0.0, 1.0],
                tex_coords: [u, v],
                tangent: [1.0, 0.0, 0.0, 1.0],
            })
            .collect(),
        indices: vec![0, 1, 2, 0, 2, 3],
        primitive_type: PrimitiveType::Triangles,
        bounds: MeshBounds {
            min: [-0.5, -0.5, 0.0],
            max: [0.5, 0.5, 0.0],
        },
        name: name.to_string(),
        material: None,
    }
}

fn p574_stage_c_texture_data(name: &str, rgba: [u8; 4]) -> crate::gltf_importer::TextureData {
    use crate::gltf_importer::{
        TextureData, TextureFormat, TextureSamplerSettings, TextureSemantic,
    };
    let mut data = Vec::with_capacity(16);
    for _ in 0..4 {
        data.extend_from_slice(&rgba);
    }
    TextureData {
        name: name.to_string(),
        width: 2,
        height: 2,
        format: TextureFormat::Rgba8,
        data,
        is_srgb: true,
        sampler: TextureSamplerSettings::default(),
        semantic: Some(TextureSemantic::Color),
    }
}

fn p574_stage_c_material_data(
    name: &str,
    texture: Option<crate::asset_database::AssetId>,
    base_color: [f32; 4],
) -> crate::gltf_importer::MaterialData {
    use crate::gltf_importer::{AlphaMode, MaterialData, TextureRef};
    MaterialData {
        name: name.to_string(),
        base_color_factor: base_color,
        metallic_factor: 0.0,
        roughness_factor: 1.0,
        base_color_texture: texture.map(|texture_id| TextureRef {
            texture_id,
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

fn p574_stage_c_spawn_entity(
    app: &mut EngineApp,
    name: &str,
    position: Vec3,
    mesh: crate::assets::Handle<crate::renderer::MeshAsset>,
    material: crate::assets::Handle<crate::renderer::MaterialAsset>,
) -> bevy_ecs::entity::Entity {
    let transform = Transform::from_translation(position);
    let global = crate::transform::GlobalTransform(transform.matrix());
    app.ecs
        .world
        .spawn((
            crate::ecs::Name(name.to_string()),
            transform,
            global,
            Renderable { mesh, material },
            crate::core::components::MeshRenderer::default(),
        ))
        .id()
}

fn p574_stage_c_apply_main_camera(renderer: &mut Renderer) {
    let camera = Camera3D::default();
    let transform = crate::transform::GlobalTransform(
        glam::Mat4::look_at_rh(Vec3::new(0.0, 1.5, 6.0), Vec3::ZERO, Vec3::Y).inverse(),
    );
    renderer.set_camera(&camera, &transform);
}

fn p574_stage_c_viewport_camera() -> crate::viewport::ViewportCamera {
    crate::viewport::ViewportCamera {
        position: Vec3::new(0.0, 1.5, 6.0),
        target: Vec3::ZERO,
        fov_y: 45.0_f32.to_radians(),
        near: 0.1,
        far: 100.0,
        orthographic: false,
        ortho_scale: 5.0,
    }
}

fn p574_stage_c_render_main(
    renderer: &mut Renderer,
    snapshot: &RenderSnapshot,
    targets: &[crate::asset_database::AssetId],
) -> Result<crate::renderer::DrawDiagnosticReport, String> {
    p574_stage_c_apply_main_camera(renderer);
    renderer.update(snapshot, 0.0);
    renderer.begin_draw_diagnostics(targets);
    match renderer.render_scene(snapshot) {
        Ok((frame, view)) => {
            drop(view);
            frame.present();
        }
        Err(error) => return Err(format!("render_scene failed: {error:?}")),
    }
    renderer
        .take_draw_diagnostics()
        .ok_or_else(|| "draw diagnostics were not captured after render_scene".to_string())
}

fn p574_stage_c_render_viewport(
    renderer: &mut Renderer,
    snapshot: &RenderSnapshot,
    targets: &[crate::asset_database::AssetId],
) -> Result<crate::renderer::DrawDiagnosticReport, String> {
    p574_stage_c_apply_main_camera(renderer);
    renderer.update(snapshot, 0.0);
    renderer.begin_draw_diagnostics(targets);
    let camera = p574_stage_c_viewport_camera();
    let _view = renderer
        .render_scene_to_viewport(snapshot, 320, 240, &camera, true)
        .ok_or_else(|| "render_scene_to_viewport returned None".to_string())?;
    renderer.take_draw_diagnostics().ok_or_else(|| {
        "draw diagnostics were not captured after render_scene_to_viewport".to_string()
    })
}

fn p574_stage_c_draws<'a>(
    report: &'a crate::renderer::DrawDiagnosticReport,
    path: crate::renderer::DrawDiagnosticPath,
    material: crate::asset_database::AssetId,
) -> impl Iterator<Item = &'a crate::renderer::DrawSubmissionDiagnostic> + 'a {
    report
        .submissions
        .iter()
        .filter(move |draw| draw.path == path && draw.material_id == material)
}

fn p574_stage_c_skips<'a>(
    report: &'a crate::renderer::DrawDiagnosticReport,
    path: crate::renderer::DrawDiagnosticPath,
    material: crate::asset_database::AssetId,
) -> impl Iterator<Item = &'a crate::renderer::DrawSkipDiagnostic> + 'a {
    report
        .skips
        .iter()
        .filter(move |skip| skip.path == path && skip.material_id == material)
}

struct P574StageCSetup {
    r1_tex: crate::asset_database::AssetId,
    r1_mat: crate::asset_database::AssetId,
    r1_mesh: crate::asset_database::AssetId,
    r1_mat_handle: crate::assets::Handle<crate::renderer::MaterialAsset>,
    r1_mesh_handle: crate::assets::Handle<crate::renderer::MeshAsset>,
    control_mat: crate::asset_database::AssetId,
    control_mesh: crate::asset_database::AssetId,
    control_mat_handle: crate::assets::Handle<crate::renderer::MaterialAsset>,
    control_mesh_handle: crate::assets::Handle<crate::renderer::MeshAsset>,
    r4_tex: crate::asset_database::AssetId,
    r4_mat_a: crate::asset_database::AssetId,
    r4_mat_b: crate::asset_database::AssetId,
    r4_mesh: crate::asset_database::AssetId,
    r4_mat_a_handle: crate::assets::Handle<crate::renderer::MaterialAsset>,
    r4_mat_b_handle: crate::assets::Handle<crate::renderer::MaterialAsset>,
    r4_mesh_handle: crate::assets::Handle<crate::renderer::MeshAsset>,
    r5_mat: crate::asset_database::AssetId,
    r5_mesh: crate::asset_database::AssetId,
    r5_mat_handle: crate::assets::Handle<crate::renderer::MaterialAsset>,
    r5_mesh_handle: crate::assets::Handle<crate::renderer::MeshAsset>,
    r5_entity: bevy_ecs::entity::Entity,
    r6_tex: crate::asset_database::AssetId,
    r6_mat: crate::asset_database::AssetId,
    r6_mesh: crate::asset_database::AssetId,
    r6_mat_handle: crate::assets::Handle<crate::renderer::MaterialAsset>,
    r6_mesh_handle: crate::assets::Handle<crate::renderer::MeshAsset>,
    r6_entity: bevy_ecs::entity::Entity,
}

/// P5.7.4 Stage C main-thread real-GPU validation: production Main Surface
/// and Viewport draw suppression, fallback recovery, shared-texture dependents,
/// stale prepared snapshots and invalidation/replacement/deletion semantics.
pub(crate) fn run_p574_draw_suppression_checks(
    app: &mut EngineApp,
    reporter: &mut crate::p574_validation::ValidationReporter,
) {
    use crate::asset_database::AssetId;
    use crate::gltf_importer::AlphaMode;
    use crate::renderer::{
        DrawDiagnosticKind as DrawKind, DrawDiagnosticPath, DrawSkipReason, MaterialAsset,
        material_drawable,
    };

    macro_rules! require {
        ($condition:expr, $($arg:tt)*) => {
            if !$condition {
                return Err(format!($($arg)*));
            }
        };
    }

    // Start one real production frame so startup-only state is settled.
    app.update();
    if app.renderer.is_none() || app.editor.is_none() {
        reporter.fail(
            "ENV-GPU",
            "renderer/editor unavailable: GPU adapter creation failed",
        );
        return;
    }
    if let Some(info) = app
        .renderer
        .as_ref()
        .and_then(|renderer| renderer.adapter_info.as_ref())
    {
        reporter.set_adapter(crate::p574_validation::AdapterRecord {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            vendor: info.vendor,
            device: info.device,
        });
    }

    // Dispose the startup scene renderables so only validation entities draw.
    {
        let world = &mut app.ecs.world;
        let startup: Vec<bevy_ecs::entity::Entity> = world
            .query::<(bevy_ecs::entity::Entity, &Renderable)>()
            .iter(world)
            .map(|(entity, _)| entity)
            .collect();
        for entity in startup {
            world.despawn(entity);
        }
    }
    app.update();

    reporter.run("C0_adapter_identity", || {
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        let info = renderer
            .adapter_info
            .as_ref()
            .ok_or("adapter_info missing")?;
        let backend = format!("{:?}", info.backend);
        let device_type = format!("{:?}", info.device_type);
        require!(
            info.name.contains("RTX 5060 Ti"),
            "unexpected adapter name {}",
            info.name
        );
        require!(backend == "Vulkan", "unexpected backend {backend}");
        require!(
            device_type == "DiscreteGpu",
            "unexpected device_type {device_type}"
        );
        require!(
            info.vendor == 0x10de,
            "unexpected vendor 0x{:04x}",
            info.vendor
        );
        require!(
            info.device == 0x2d04,
            "unexpected device 0x{:04x}",
            info.device
        );
        Ok(())
    });

    let r1_tex = AssetId::from_u64_pair(0xC574_0001, 0x1111);
    let r1_mat = AssetId::from_u64_pair(0xC574_0002, 0x2222);
    let r1_mesh = AssetId::from_u64_pair(0xC574_0005, 0x5555);
    let control_mat = AssetId::from_u64_pair(0xC574_0004, 0x4444);
    let control_mesh = AssetId::from_u64_pair(0xC574_0006, 0x6666);
    let r4_tex = AssetId::from_u64_pair(0xC574_0010, 0x1010);
    let r4_mat_a = AssetId::from_u64_pair(0xC574_0011, 0x1110);
    let r4_mat_b = AssetId::from_u64_pair(0xC574_0012, 0x1210);
    let r4_mesh = AssetId::from_u64_pair(0xC574_0013, 0x1310);
    let r5_mat = AssetId::from_u64_pair(0xC574_0020, 0x2020);
    let r5_mesh = AssetId::from_u64_pair(0xC574_0021, 0x2120);
    let r6_tex = AssetId::from_u64_pair(0xC574_0030, 0x3030);
    let r6_mat = AssetId::from_u64_pair(0xC574_0031, 0x3130);
    let r6_mesh = AssetId::from_u64_pair(0xC574_0032, 0x3230);

    let setup_result: Result<P574StageCSetup, String> = (|| {
        let (
            r1_mat_handle,
            r1_mesh_handle,
            control_mat_handle,
            control_mesh_handle,
            r4_mat_a_handle,
            r4_mat_b_handle,
            r4_mesh_handle,
            r5_mat_handle,
            r5_mesh_handle,
            r6_mat_handle,
            r6_mesh_handle,
        ) = {
            let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
            renderer
                .upload_texture_for_lifecycle(
                    r1_tex,
                    1,
                    1,
                    &p574_stage_c_texture_data("r1 base", [255, 32, 32, 255]),
                )
                .map_err(|error| format!("R1 texture upload failed: {error}"))?;
            let r1_mat_handle = renderer.upload_material_for_lifecycle(
                r1_mat,
                1,
                1,
                &p574_stage_c_material_data("r1 target", Some(r1_tex), [1.0, 1.0, 1.0, 1.0]),
            );
            let r1_mesh_handle =
                renderer.upload_mesh_for_lifecycle(r1_mesh, 1, 1, &p574_stage_c_mesh_data("r1"));

            let control_mat_handle = renderer.upload_material_for_lifecycle(
                control_mat,
                1,
                5,
                &p574_stage_c_material_data("control", None, [0.2, 0.9, 0.3, 1.0]),
            );
            let control_mesh_handle = renderer.upload_mesh_for_lifecycle(
                control_mesh,
                1,
                5,
                &p574_stage_c_mesh_data("control"),
            );

            renderer
                .upload_texture_for_lifecycle(
                    r4_tex,
                    1,
                    2,
                    &p574_stage_c_texture_data("r4 shared", [32, 32, 255, 255]),
                )
                .map_err(|error| format!("R4 texture upload failed: {error}"))?;
            let r4_mat_a_handle = renderer.upload_material_for_lifecycle(
                r4_mat_a,
                1,
                2,
                &p574_stage_c_material_data("r4 dependent A", Some(r4_tex), [0.8, 0.2, 0.2, 1.0]),
            );
            let r4_mat_b_handle = renderer.upload_material_for_lifecycle(
                r4_mat_b,
                1,
                2,
                &p574_stage_c_material_data("r4 dependent B", Some(r4_tex), [0.2, 0.2, 0.8, 1.0]),
            );
            let r4_mesh_handle =
                renderer.upload_mesh_for_lifecycle(r4_mesh, 1, 2, &p574_stage_c_mesh_data("r4"));

            let r5_mat_handle = renderer.upload_material_for_lifecycle(
                r5_mat,
                1,
                3,
                &p574_stage_c_material_data("r5 target", None, [0.8, 0.8, 0.2, 1.0]),
            );
            let r5_mesh_handle =
                renderer.upload_mesh_for_lifecycle(r5_mesh, 1, 3, &p574_stage_c_mesh_data("r5"));

            renderer
                .upload_texture_for_lifecycle(
                    r6_tex,
                    1,
                    4,
                    &p574_stage_c_texture_data("r6 base", [255, 64, 32, 255]),
                )
                .map_err(|error| format!("R6 texture upload failed: {error}"))?;
            let r6_mat_handle = renderer.upload_material_for_lifecycle(
                r6_mat,
                10,
                4,
                &p574_stage_c_material_data("r6 target", Some(r6_tex), [0.9, 0.1, 0.1, 1.0]),
            );
            let r6_mesh_handle =
                renderer.upload_mesh_for_lifecycle(r6_mesh, 1, 4, &p574_stage_c_mesh_data("r6"));
            (
                r1_mat_handle,
                r1_mesh_handle,
                control_mat_handle,
                control_mesh_handle,
                r4_mat_a_handle,
                r4_mat_b_handle,
                r4_mesh_handle,
                r5_mat_handle,
                r5_mesh_handle,
                r6_mat_handle,
                r6_mesh_handle,
            )
        };

        p574_stage_c_spawn_entity(
            app,
            "p574-c-r1-target",
            Vec3::new(-1.2, 0.4, 0.0),
            r1_mesh_handle,
            r1_mat_handle,
        );
        // Second target object shares mesh + material, so one instanced
        // draw_indexed must represent multiple objects in the batch.
        p574_stage_c_spawn_entity(
            app,
            "p574-c-r1-target-b",
            Vec3::new(-1.2, -0.05, 0.0),
            r1_mesh_handle,
            r1_mat_handle,
        );
        p574_stage_c_spawn_entity(
            app,
            "p574-c-control",
            Vec3::new(1.2, 0.4, 0.0),
            control_mesh_handle,
            control_mat_handle,
        );
        p574_stage_c_spawn_entity(
            app,
            "p574-c-r4-a",
            Vec3::new(-0.4, -0.4, 0.0),
            r4_mesh_handle,
            r4_mat_a_handle,
        );
        p574_stage_c_spawn_entity(
            app,
            "p574-c-r4-b",
            Vec3::new(0.4, -0.4, 0.0),
            r4_mesh_handle,
            r4_mat_b_handle,
        );
        let r5_entity = p574_stage_c_spawn_entity(
            app,
            "p574-c-r5-target",
            Vec3::new(-1.2, -0.5, 0.0),
            r5_mesh_handle,
            r5_mat_handle,
        );
        let r6_entity = p574_stage_c_spawn_entity(
            app,
            "p574-c-r6-target",
            Vec3::new(1.2, -0.5, 0.0),
            r6_mesh_handle,
            r6_mat_handle,
        );
        Ok(P574StageCSetup {
            r1_tex,
            r1_mat,
            r1_mesh,
            r1_mat_handle,
            r1_mesh_handle,
            control_mat,
            control_mesh,
            control_mat_handle,
            control_mesh_handle,
            r4_tex,
            r4_mat_a,
            r4_mat_b,
            r4_mesh,
            r4_mat_a_handle,
            r4_mat_b_handle,
            r4_mesh_handle,
            r5_mat,
            r5_mesh,
            r5_mat_handle,
            r5_mesh_handle,
            r5_entity,
            r6_tex,
            r6_mat,
            r6_mesh,
            r6_mat_handle,
            r6_mesh_handle,
            r6_entity,
        })
    })();
    let setup = match setup_result {
        Ok(setup) => setup,
        Err(error) => {
            reporter.fail("ENV-SETUP", error);
            return;
        }
    };
    let P574StageCSetup {
        r1_tex,
        r1_mat,
        r1_mesh,
        r1_mat_handle,
        r1_mesh_handle: _,
        control_mat,
        control_mesh,
        control_mat_handle: _,
        control_mesh_handle: _,
        r4_tex,
        r4_mat_a,
        r4_mat_b,
        r4_mesh,
        r4_mat_a_handle,
        r4_mat_b_handle,
        r4_mesh_handle: _,
        r5_mat,
        r5_mesh,
        r5_mat_handle,
        r5_mesh_handle,
        r5_entity,
        r6_tex,
        r6_mat,
        r6_mesh,
        r6_mat_handle,
        r6_mesh_handle,
        r6_entity,
    } = setup;
    let mut r1_held_arc: Option<Arc<MaterialAsset>> = None;
    let mut r4_held_arcs: Vec<Arc<MaterialAsset>> = Vec::new();
    let mut r5_prepared_snapshot: Option<RenderSnapshot> = None;
    let mut r6_prepared_snapshot: Option<RenderSnapshot> = None;

    reporter.run("R1_baseline_main_draws_target_and_control", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r1_mat, control_mat];
        let report = p574_stage_c_render_main(renderer, &snapshot, &targets)?;
        let target_draws: Vec<_> = p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, r1_mat).collect();
        let target_skips: Vec<_> = p574_stage_c_skips(&report, DrawDiagnosticPath::MainSurface, r1_mat).collect();
        let control_draws: Vec<_> = p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, control_mat).collect();
        let control_skips: Vec<_> = p574_stage_c_skips(&report, DrawDiagnosticPath::MainSurface, control_mat).collect();
        require!(
            !target_draws.is_empty(),
            "R1 baseline target did not reach Main draw_indexed; skips={target_skips:?}"
        );
        require!(
            target_draws.iter().all(|draw| draw.kind == DrawKind::Instanced
                && draw.material_id == r1_mat
                && draw.mesh_id == r1_mesh
                && draw.instances >= 1
                && draw.material_lifecycle == Some(1)
                && draw.mesh_lifecycle == Some(1)
                && draw.material_revision == Some(1)
                && draw.mesh_revision == Some(1)
                && draw.material_texture_revision_0 == 1),
            "R1 baseline target identity/lifecycle/revision mismatch: {target_draws:?}"
        );
        require!(
            target_draws.iter().any(|draw| draw.instances >= 2),
            "R1 baseline Main instanced batch did not carry multiple target objects: {target_draws:?}"
        );
        require!(target_skips.is_empty(), "R1 baseline target was skipped: {target_skips:?}");
        require!(
            control_draws.iter().any(|draw| draw.kind == DrawKind::Instanced
                && draw.material_id == control_mat
                && draw.mesh_id == control_mesh
                && draw.instances >= 1
                && draw.material_texture_revision_0 == 0),
            "R1 baseline control did not draw on Main: {control_draws:?}"
        );
        require!(control_skips.is_empty(), "R1 baseline control was skipped: {control_skips:?}");
        Ok(())
    });

    reporter.run("R2_baseline_viewport_draws_target_and_control", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r1_mat, control_mat];
        let report = p574_stage_c_render_viewport(renderer, &snapshot, &targets)?;
        let target_draws: Vec<_> = p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, r1_mat).collect();
        let target_skips: Vec<_> = p574_stage_c_skips(&report, DrawDiagnosticPath::Viewport, r1_mat).collect();
        let control_draws: Vec<_> = p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, control_mat).collect();
        require!(
            !target_draws.is_empty(),
            "R2 baseline target did not reach Viewport draw_indexed; skips={target_skips:?}"
        );
        require!(
            target_draws.iter().all(|draw| draw.kind == DrawKind::Instanced
                && draw.material_id == r1_mat
                && draw.mesh_id == r1_mesh
                && draw.instances >= 1
                && draw.material_lifecycle == Some(1)
                && draw.material_revision == Some(1)
                && draw.material_texture_revision_0 == 1),
            "R2 baseline target identity mismatch: {target_draws:?}"
        );
        require!(
            target_draws.iter().any(|draw| draw.instances >= 2),
            "R2 baseline Viewport instanced batch did not carry multiple target objects: {target_draws:?}"
        );
        require!(target_skips.is_empty(), "R2 baseline target was skipped: {target_skips:?}");
        require!(
            control_draws.iter().any(|draw| draw.kind == DrawKind::Instanced
                && draw.material_id == control_mat
                && draw.mesh_id == control_mesh
                && draw.instances >= 1),
            "R2 baseline control did not draw on Viewport: {control_draws:?}"
        );
        Ok(())
    });

    reporter.run("R1_held_arc_pending_rebind_state", || {
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let held = renderer
            .material_assets
            .get(r1_mat_handle)
            .ok_or("R1 target material missing before held Arc")?;
        r1_held_arc = Some(held);
        {
            let editor = app.editor.as_mut().ok_or("editor missing")?;
            let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
            editor.queue_gpu_unloads([r1_tex]);
            editor.drain_gpu_unloads_to(renderer);
        }
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        require!(
            !renderer.diagnostic_texture_live(r1_tex),
            "R1 texture stayed live after production unload drain"
        );
        require!(
            renderer.diagnostic_material_live(r1_mat),
            "R1 dependent material was removed instead of queued"
        );
        require!(
            renderer.pending_material_rebinds.contains(&r1_mat_handle),
            "R1 held Arc did not queue a pending material rebind"
        );
        require!(
            !material_drawable(
                &renderer.material_assets,
                &renderer.pending_material_rebinds,
                r1_mat_handle,
            ),
            "R1 production material_drawable is still true while pending"
        );
        require!(
            renderer.diagnostic_material_live(control_mat),
            "R1 independent control material disappeared"
        );
        Ok(())
    });

    reporter.run("R1_suppressed_main_draw", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r1_mat, control_mat];
        let report = p574_stage_c_render_main(renderer, &snapshot, &targets)?;
        let target_draws: Vec<_> = report
            .submissions
            .iter()
            .filter(|draw| draw.material_id == r1_mat)
            .collect();
        let main_skips: Vec<_> = p574_stage_c_skips(&report, DrawDiagnosticPath::MainSurface, r1_mat).collect();
        let control_draws: Vec<_> = p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, control_mat).collect();
        require!(
            target_draws.is_empty(),
            "R1 pending target still submitted a draw on Main: {target_draws:?}"
        );
        require!(
            main_skips
                .iter()
                .filter(|skip| skip.reason == DrawSkipReason::MaterialPendingRebind
                    && skip.mesh_id == r1_mesh)
                .count()
                >= 2,
            "R1 Main did not record pre-submission pending-rebind skips for both target objects: {main_skips:?}"
        );
        require!(
            control_draws.iter().any(|draw| draw.material_id == control_mat
                && draw.mesh_id == control_mesh
                && draw.instances >= 1),
            "R1 control did not draw on Main while target was suppressed"
        );
        Ok(())
    });

    reporter.run("R2_suppressed_viewport_draw", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r1_mat, control_mat];
        let report = p574_stage_c_render_viewport(renderer, &snapshot, &targets)?;
        let target_draws: Vec<_> = report
            .submissions
            .iter()
            .filter(|draw| draw.material_id == r1_mat)
            .collect();
        let viewport_skips: Vec<_> = p574_stage_c_skips(&report, DrawDiagnosticPath::Viewport, r1_mat).collect();
        let control_draws: Vec<_> = p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, control_mat).collect();
        require!(
            target_draws.is_empty(),
            "R2 pending target still submitted a draw on Viewport: {target_draws:?}"
        );
        require!(
            viewport_skips
                .iter()
                .filter(|skip| skip.reason == DrawSkipReason::MaterialPendingRebind
                    && skip.mesh_id == r1_mesh)
                .count()
                >= 2,
            "R2 Viewport did not record pre-submission pending-rebind skips for both target objects: {viewport_skips:?}"
        );
        require!(
            control_draws.iter().any(|draw| draw.material_id == control_mat
                && draw.mesh_id == control_mesh
                && draw.instances >= 1),
            "R2 control did not draw on Viewport while target was suppressed"
        );
        Ok(())
    });

    reporter.run("R3_rebind_completes_fallback", || {
        drop(r1_held_arc.take());
        let mut keys = Vec::new();
        collect_renderable_gpu_keys_into(&mut app.ecs.world, &mut keys);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        renderer.process_gpu_cleanup(&keys);
        require!(
            !renderer.pending_material_rebinds.contains(&r1_mat_handle)
                && renderer.diagnostic_pending_material_rebinds_len() == 0,
            "R3 production cleanup did not complete the pending fallback rebind"
        );
        require!(
            !renderer.diagnostic_texture_live(r1_tex),
            "R3 deleted texture is live again"
        );
        let material = renderer
            .material_assets
            .get_ref(r1_mat_handle)
            .ok_or("R3 target material missing after fallback rebind")?;
        require!(
            material.texture_asset_ids[0] == Some(r1_tex),
            "R3 target material lost its intended texture slot id"
        );
        require!(
            material.texture_revisions[0] == 0,
            "R3 fallback view was not installed (slot revision {})",
            material.texture_revisions[0]
        );
        require!(
            material.alpha_mode == AlphaMode::Opaque,
            "R3 fallback rebind changed material semantics"
        );
        Ok(())
    });

    reporter.run("R3_recovery_main_draw_fallback", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r1_mat, control_mat];
        let report = p574_stage_c_render_main(renderer, &snapshot, &targets)?;
        let target_draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, r1_mat).collect();
        let target_skips: Vec<_> =
            p574_stage_c_skips(&report, DrawDiagnosticPath::MainSurface, r1_mat).collect();
        require!(
            !target_draws.is_empty(),
            "R3 recovered target did not reach Main draw_indexed; skips={target_skips:?}"
        );
        require!(
            target_draws.iter().all(|draw| draw.material_id == r1_mat
                && draw.mesh_id == r1_mesh
                && draw.instances >= 1
                && draw.material_lifecycle == Some(1)
                && draw.material_revision == Some(1)
                && draw.material_texture_revision_0 == 0),
            "R3 Main recovery did not draw with the fallback bind group revision: {target_draws:?}"
        );
        require!(
            target_draws.iter().any(|draw| draw.instances >= 2),
            "R3 Main recovery instanced batch did not carry both target objects: {target_draws:?}"
        );
        require!(
            target_skips.is_empty(),
            "R3 Main recovery target was skipped: {target_skips:?}"
        );
        Ok(())
    });

    reporter.run("R3_recovery_viewport_draw_fallback", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r1_mat, control_mat];
        let report = p574_stage_c_render_viewport(renderer, &snapshot, &targets)?;
        let target_draws: Vec<_> = p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, r1_mat).collect();
        let target_skips: Vec<_> = p574_stage_c_skips(&report, DrawDiagnosticPath::Viewport, r1_mat).collect();
        require!(
            !target_draws.is_empty(),
            "R3 recovered target did not reach Viewport draw_indexed; skips={target_skips:?}"
        );
        require!(
            target_draws.iter().all(|draw| draw.material_id == r1_mat
                && draw.mesh_id == r1_mesh
                && draw.instances >= 1
                && draw.material_lifecycle == Some(1)
                && draw.material_revision == Some(1)
                && draw.material_texture_revision_0 == 0),
            "R3 Viewport recovery did not draw with the fallback bind group revision: {target_draws:?}"
        );
        require!(
            target_draws.iter().any(|draw| draw.instances >= 2),
            "R3 Viewport recovery instanced batch did not carry both target objects: {target_draws:?}"
        );
        require!(target_skips.is_empty(), "R3 Viewport recovery target was skipped: {target_skips:?}");
        Ok(())
    });

    reporter.run("R4_baseline_main_both_dependents", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r4_mat_a, r4_mat_b, control_mat];
        let report = p574_stage_c_render_main(renderer, &snapshot, &targets)?;
        for material in [r4_mat_a, r4_mat_b] {
            let draws: Vec<_> =
                p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, material).collect();
            let skips: Vec<_> =
                p574_stage_c_skips(&report, DrawDiagnosticPath::MainSurface, material).collect();
            require!(
                !draws.is_empty(),
                "R4 baseline Main dependent {material} did not draw; skips={skips:?}"
            );
            require!(
                draws.iter().all(|draw| draw.mesh_id == r4_mesh
                    && draw.instances >= 1
                    && draw.material_lifecycle == Some(2)
                    && draw.material_revision == Some(1)
                    && draw.material_texture_revision_0 == 1),
                "R4 baseline Main dependent {material} mismatch: {draws:?}"
            );
            require!(
                skips.is_empty(),
                "R4 baseline Main dependent {material} skipped: {skips:?}"
            );
        }
        let control_draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, control_mat).collect();
        require!(
            !control_draws.is_empty(),
            "R4 baseline Main control did not draw"
        );
        Ok(())
    });

    reporter.run("R4_baseline_viewport_both_dependents", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r4_mat_a, r4_mat_b, control_mat];
        let report = p574_stage_c_render_viewport(renderer, &snapshot, &targets)?;
        for material in [r4_mat_a, r4_mat_b] {
            let draws: Vec<_> =
                p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, material).collect();
            require!(
                !draws.is_empty()
                    && draws.iter().all(|draw| draw.mesh_id == r4_mesh
                        && draw.instances >= 1
                        && draw.material_lifecycle == Some(2)
                        && draw.material_revision == Some(1)
                        && draw.material_texture_revision_0 == 1),
                "R4 baseline Viewport dependent {material} mismatch: {draws:?}"
            );
        }
        let control_draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, control_mat).collect();
        require!(
            !control_draws.is_empty(),
            "R4 baseline Viewport control did not draw"
        );
        Ok(())
    });

    reporter.run("R4_shared_texture_pending_all_dependents", || {
        {
            let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
            let held_a = renderer
                .material_assets
                .get(r4_mat_a_handle)
                .ok_or("R4 dependent A missing before held Arc")?;
            let held_b = renderer
                .material_assets
                .get(r4_mat_b_handle)
                .ok_or("R4 dependent B missing before held Arc")?;
            r4_held_arcs.push(held_a);
            r4_held_arcs.push(held_b);
        }
        {
            let editor = app.editor.as_mut().ok_or("editor missing")?;
            let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
            editor.queue_gpu_unloads([r4_tex]);
            editor.drain_gpu_unloads_to(renderer);
        }
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        require!(
            !renderer.diagnostic_texture_live(r4_tex),
            "R4 shared texture stayed live after unload drain"
        );
        require!(
            renderer.diagnostic_material_live(r4_mat_a)
                && renderer.diagnostic_material_live(r4_mat_b),
            "R4 dependent materials were removed instead of queued"
        );
        require!(
            renderer.pending_material_rebinds.contains(&r4_mat_a_handle)
                && renderer.pending_material_rebinds.contains(&r4_mat_b_handle)
                && renderer.diagnostic_pending_material_rebinds_len() == 2,
            "R4 did not queue every held dependent material: pending={}",
            renderer.diagnostic_pending_material_rebinds_len()
        );
        require!(
            !material_drawable(
                &renderer.material_assets,
                &renderer.pending_material_rebinds,
                r4_mat_a_handle
            ) && !material_drawable(
                &renderer.material_assets,
                &renderer.pending_material_rebinds,
                r4_mat_b_handle
            ),
            "R4 pending dependent materials remain production-drawable"
        );
        require!(
            renderer.diagnostic_material_live(control_mat),
            "R4 independent control material disappeared"
        );
        Ok(())
    });

    reporter.run("R4_pending_suppression_main", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r4_mat_a, r4_mat_b, control_mat];
        let report = p574_stage_c_render_main(renderer, &snapshot, &targets)?;
        for material in [r4_mat_a, r4_mat_b] {
            let all_draws: Vec<_> = report
                .submissions
                .iter()
                .filter(|draw| draw.material_id == material)
                .collect();
            let skips: Vec<_> =
                p574_stage_c_skips(&report, DrawDiagnosticPath::MainSurface, material).collect();
            require!(
                all_draws.is_empty(),
                "R4 pending dependent {material} submitted a draw on Main: {all_draws:?}"
            );
            require!(
                skips
                    .iter()
                    .any(|skip| skip.reason == DrawSkipReason::MaterialPendingRebind
                        && skip.mesh_id == r4_mesh),
                "R4 Main did not record pending-rebind skip for {material}: {skips:?}"
            );
        }
        let control_draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, control_mat).collect();
        require!(
            !control_draws.is_empty(),
            "R4 Main control did not draw while dependents were pending"
        );
        Ok(())
    });

    reporter.run("R4_pending_suppression_viewport", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r4_mat_a, r4_mat_b, control_mat];
        let report = p574_stage_c_render_viewport(renderer, &snapshot, &targets)?;
        for material in [r4_mat_a, r4_mat_b] {
            let all_draws: Vec<_> = report
                .submissions
                .iter()
                .filter(|draw| draw.material_id == material)
                .collect();
            let skips: Vec<_> =
                p574_stage_c_skips(&report, DrawDiagnosticPath::Viewport, material).collect();
            require!(
                all_draws.is_empty(),
                "R4 pending dependent {material} submitted a draw on Viewport: {all_draws:?}"
            );
            require!(
                skips
                    .iter()
                    .any(|skip| skip.reason == DrawSkipReason::MaterialPendingRebind
                        && skip.mesh_id == r4_mesh),
                "R4 Viewport did not record pending-rebind skip for {material}: {skips:?}"
            );
        }
        let control_draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, control_mat).collect();
        require!(
            !control_draws.is_empty(),
            "R4 Viewport control did not draw while dependents were pending"
        );
        Ok(())
    });

    reporter.run("R4_recovery_all_fallbacks_installed", || {
        r4_held_arcs.clear();
        let mut keys = Vec::new();
        collect_renderable_gpu_keys_into(&mut app.ecs.world, &mut keys);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        renderer.process_gpu_cleanup(&keys);
        require!(
            renderer.diagnostic_pending_material_rebinds_len() == 0
                && !renderer.pending_material_rebinds.contains(&r4_mat_a_handle)
                && !renderer.pending_material_rebinds.contains(&r4_mat_b_handle),
            "R4 cleanup did not finish every dependent material rebind"
        );
        require!(
            !renderer.diagnostic_texture_live(r4_tex),
            "R4 deleted shared texture is live again"
        );
        for (material_id, handle) in [(r4_mat_a, r4_mat_a_handle), (r4_mat_b, r4_mat_b_handle)] {
            require!(
                renderer.diagnostic_material_live(material_id),
                "R4 dependent material {material_id} missing after recovery"
            );
            let material = renderer
                .material_assets
                .get_ref(handle)
                .ok_or_else(|| format!("R4 dependent material {material_id} handle missing"))?;
            require!(
                material.texture_asset_ids[0] == Some(r4_tex),
                "R4 dependent material {material_id} lost intended texture slot id"
            );
            require!(
                material.texture_revisions[0] == 0,
                "R4 dependent material {material_id} did not install fallback view (rev {})",
                material.texture_revisions[0]
            );
            require!(
                material.alpha_mode == AlphaMode::Opaque,
                "R4 fallback rebind changed material {material_id} semantics"
            );
        }
        renderer.process_gpu_cleanup(&keys);
        require!(
            renderer.diagnostic_pending_material_rebinds_len() == 0,
            "R4 repeated cleanup re-queued pending rebinds"
        );
        renderer.process_gpu_cleanup(&keys);
        require!(
            renderer.diagnostic_pending_material_rebinds_len() == 0,
            "R4 third cleanup re-queued pending rebinds"
        );
        Ok(())
    });

    reporter.run("R4_recovery_main_all_draw_fallback", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r4_mat_a, r4_mat_b, control_mat];
        let report = p574_stage_c_render_main(renderer, &snapshot, &targets)?;
        for material in [r4_mat_a, r4_mat_b] {
            let draws: Vec<_> =
                p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, material).collect();
            let skips: Vec<_> =
                p574_stage_c_skips(&report, DrawDiagnosticPath::MainSurface, material).collect();
            require!(
                !draws.is_empty(),
                "R4 recovered Main dependent {material} did not draw; skips={skips:?}"
            );
            require!(
                draws.iter().all(|draw| draw.mesh_id == r4_mesh
                    && draw.instances >= 1
                    && draw.material_lifecycle == Some(2)
                    && draw.material_revision == Some(1)
                    && draw.material_texture_revision_0 == 0),
                "R4 Main dependent {material} recovery did not use fallback bind group: {draws:?}"
            );
            require!(
                skips.is_empty(),
                "R4 recovered Main dependent {material} skipped: {skips:?}"
            );
        }
        let control_draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, control_mat).collect();
        require!(
            !control_draws.is_empty(),
            "R4 recovered Main control did not draw"
        );
        require!(
            renderer.diagnostic_pending_material_rebinds_len() == 0,
            "R4 Main recovery left pending rebinds"
        );
        Ok(())
    });

    reporter.run("R4_recovery_viewport_all_draw_fallback", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r4_mat_a, r4_mat_b, control_mat];
        let report = p574_stage_c_render_viewport(renderer, &snapshot, &targets)?;
        for material in [r4_mat_a, r4_mat_b] {
            let draws: Vec<_> = p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, material).collect();
            let skips: Vec<_> = p574_stage_c_skips(&report, DrawDiagnosticPath::Viewport, material).collect();
            require!(!draws.is_empty(), "R4 recovered Viewport dependent {material} did not draw; skips={skips:?}");
            require!(
                draws.iter().all(|draw| draw.mesh_id == r4_mesh
                    && draw.instances >= 1
                    && draw.material_lifecycle == Some(2)
                    && draw.material_revision == Some(1)
                    && draw.material_texture_revision_0 == 0),
                "R4 Viewport dependent {material} recovery did not use fallback bind group: {draws:?}"
            );
            require!(skips.is_empty(), "R4 recovered Viewport dependent {material} skipped: {skips:?}");
        }
        let control_draws: Vec<_> = p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, control_mat).collect();
        require!(!control_draws.is_empty(), "R4 recovered Viewport control did not draw");
        require!(
            renderer.diagnostic_pending_material_rebinds_len() == 0,
            "R4 Viewport recovery left pending rebinds"
        );
        Ok(())
    });

    reporter.run("R5_prepared_snapshot_captured_before_delete", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        require!(
            snapshot
                .renderables
                .iter()
                .any(|instance| instance.entity == r5_entity
                    && instance.renderable.mesh == r5_mesh_handle
                    && instance.renderable.material == r5_mat_handle),
            "R5 production snapshot does not contain the drawable target"
        );
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        require!(
            material_drawable(
                &renderer.material_assets,
                &renderer.pending_material_rebinds,
                r5_mat_handle,
            ),
            "R5 target material is not drawable before snapshot capture"
        );
        renderer.update(&snapshot, 0.0);
        let has_model_group = renderer
            .mesh_assets
            .get_ref(r5_mesh_handle)
            .is_some_and(|mesh| {
                mesh.model_bind_groups
                    .contains_key(&(r5_mesh_handle.id(), r5_entity.to_bits()))
            });
        require!(
            has_model_group,
            "R5 prepared model bind group is missing before delete"
        );
        r5_prepared_snapshot = Some(snapshot);
        Ok(())
    });

    reporter.run("R5_baseline_main_old_snapshot_draws", || {
        let snapshot = r5_prepared_snapshot
            .as_ref()
            .ok_or("R5 prepared snapshot missing")?;
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r5_mat, control_mat];
        let report = p574_stage_c_render_main(renderer, snapshot, &targets)?;
        let draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, r5_mat).collect();
        require!(
            draws.iter().any(|draw| draw.kind == DrawKind::Instanced
                && draw.mesh_id == r5_mesh
                && draw.instances >= 1
                && draw.material_lifecycle == Some(3)
                && draw.material_revision == Some(1)
                && draw.material_texture_revision_0 == 0),
            "R5 prepared snapshot target did not draw on Main before delete: {draws:?}"
        );
        let control_draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, control_mat).collect();
        require!(
            !control_draws.is_empty(),
            "R5 Main control did not draw before delete"
        );
        Ok(())
    });

    reporter.run("R5_baseline_viewport_old_snapshot_draws", || {
        let snapshot = r5_prepared_snapshot
            .as_ref()
            .ok_or("R5 prepared snapshot missing")?;
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r5_mat, control_mat];
        let report = p574_stage_c_render_viewport(renderer, snapshot, &targets)?;
        let draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, r5_mat).collect();
        require!(
            draws.iter().any(|draw| draw.kind == DrawKind::Instanced
                && draw.mesh_id == r5_mesh
                && draw.instances >= 1
                && draw.material_lifecycle == Some(3)
                && draw.material_revision == Some(1)
                && draw.material_texture_revision_0 == 0),
            "R5 prepared snapshot target did not draw on Viewport before delete: {draws:?}"
        );
        let control_draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, control_mat).collect();
        require!(
            !control_draws.is_empty(),
            "R5 Viewport control did not draw before delete"
        );
        Ok(())
    });

    reporter.run("R5_delete_after_snapshot_preserves_old_data", || {
        {
            let editor = app.editor.as_mut().ok_or("editor missing")?;
            let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
            editor.queue_gpu_unloads([r5_mat, r5_mesh]);
            editor.drain_gpu_unloads_to(renderer);
        }
        let renderer = app.renderer.as_ref().ok_or("renderer missing")?;
        require!(
            !renderer.diagnostic_material_live(r5_mat) && !renderer.diagnostic_mesh_live(r5_mesh),
            "R5 target resources stayed live after production unload drain"
        );
        require!(
            renderer.diagnostic_asset_tombstoned(r5_mat)
                && renderer.diagnostic_asset_tombstoned(r5_mesh),
            "R5 deleted target resources were not tombstoned"
        );
        let snapshot = r5_prepared_snapshot
            .as_ref()
            .ok_or("R5 prepared snapshot missing")?;
        require!(
            snapshot
                .renderables
                .iter()
                .any(|instance| instance.entity == r5_entity
                    && instance.renderable.mesh == r5_mesh_handle
                    && instance.renderable.material == r5_mat_handle),
            "R5 retained prepared snapshot lost the deleted target"
        );
        require!(
            !material_drawable(
                &renderer.material_assets,
                &renderer.pending_material_rebinds,
                r5_mat_handle,
            ),
            "R5 deleted target material is still production-drawable"
        );
        Ok(())
    });

    reporter.run("R5_stale_main_snapshot_suppressed", || {
        let snapshot = r5_prepared_snapshot
            .as_ref()
            .ok_or("R5 prepared snapshot missing")?;
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r5_mat, control_mat];
        let report = p574_stage_c_render_main(renderer, snapshot, &targets)?;
        let all_draws: Vec<_> = report
            .submissions
            .iter()
            .filter(|draw| draw.material_id == r5_mat)
            .collect();
        require!(
            all_draws.is_empty(),
            "R5 stale prepared snapshot target still reached Main draw_indexed: {all_draws:?}"
        );
        let skips: Vec<_> =
            p574_stage_c_skips(&report, DrawDiagnosticPath::MainSurface, r5_mat).collect();
        require!(
            skips
                .iter()
                .any(|skip| skip.reason == DrawSkipReason::MaterialMissing
                    && skip.mesh_id == r5_mesh),
            "R5 Main stale snapshot did not record pre-submission material-missing skip: {skips:?}"
        );
        let control_draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, control_mat).collect();
        require!(
            !control_draws.is_empty(),
            "R5 Main control stopped drawing after target delete"
        );
        Ok(())
    });

    reporter.run("R5_stale_viewport_snapshot_suppressed", || {
        let snapshot = r5_prepared_snapshot
            .as_ref()
            .ok_or("R5 prepared snapshot missing")?;
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r5_mat, control_mat];
        let report = p574_stage_c_render_viewport(renderer, snapshot, &targets)?;
        let all_draws: Vec<_> = report
            .submissions
            .iter()
            .filter(|draw| draw.material_id == r5_mat)
            .collect();
        require!(
            all_draws.is_empty(),
            "R5 stale prepared snapshot target still reached Viewport draw_indexed: {all_draws:?}"
        );
        let skips: Vec<_> = p574_stage_c_skips(&report, DrawDiagnosticPath::Viewport, r5_mat).collect();
        require!(
            skips.iter().any(|skip| skip.reason == DrawSkipReason::MaterialMissing
                && skip.mesh_id == r5_mesh),
            "R5 Viewport stale snapshot did not record pre-submission material-missing skip: {skips:?}"
        );
        let control_draws: Vec<_> = p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, control_mat).collect();
        require!(!control_draws.is_empty(), "R5 Viewport control stopped drawing after target delete");
        Ok(())
    });

    reporter.run("R6_invalidation_only_keeps_old_resident", || {
        let snapshot = crate::renderer::collect_render_snapshot(&mut app.ecs.world);
        require!(
            snapshot
                .renderables
                .iter()
                .any(|instance| instance.entity == r6_entity
                    && instance.renderable.mesh == r6_mesh_handle
                    && instance.renderable.material == r6_mat_handle),
            "R6 pre-invalidation production snapshot is missing the target"
        );
        r6_prepared_snapshot = Some(snapshot);
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        require!(
            renderer.diagnostic_texture_live(r6_tex)
                && renderer.diagnostic_material_live(r6_mat)
                && renderer.diagnostic_mesh_live(r6_mesh),
            "R6 target resources missing before invalidation"
        );
        renderer.invalidate_asset(r6_mat);
        renderer.invalidate_asset(r6_tex);
        require!(
            renderer.diagnostic_texture_live(r6_tex)
                && renderer.diagnostic_material_live(r6_mat)
                && renderer.diagnostic_mesh_live(r6_mesh),
            "R6 invalidation-only did not keep the old resident resources alive"
        );
        require!(
            renderer
                .material_assets
                .get_ref(r6_mat_handle)
                .is_some_and(|material| material.texture_revisions[0] == 1),
            "R6 invalidation-only changed the resident material bind group revision"
        );
        require!(
            renderer.diagnostic_pending_material_rebinds_len() == 0,
            "R6 invalidation-only queued pending rebinds"
        );
        let snapshot = r6_prepared_snapshot
            .as_ref()
            .ok_or("R6 prepared snapshot missing")?;
        let targets = [r6_mat, control_mat];
        let report_main = p574_stage_c_render_main(renderer, snapshot, &targets)?;
        let main_draws: Vec<_> =
            p574_stage_c_draws(&report_main, DrawDiagnosticPath::MainSurface, r6_mat).collect();
        require!(
            !main_draws.is_empty()
                && main_draws.iter().all(|draw| draw.material_id == r6_mat
                    && draw.mesh_id == r6_mesh
                    && draw.material_lifecycle == Some(4)
                    && draw.material_revision == Some(10)
                    && draw.material_texture_revision_0 == 1),
            "R6 invalidation-only Main semantics changed: {main_draws:?}"
        );
        let report_viewport = p574_stage_c_render_viewport(renderer, snapshot, &targets)?;
        let viewport_draws: Vec<_> =
            p574_stage_c_draws(&report_viewport, DrawDiagnosticPath::Viewport, r6_mat).collect();
        require!(
            !viewport_draws.is_empty()
                && viewport_draws.iter().all(|draw| draw.material_id == r6_mat
                    && draw.mesh_id == r6_mesh
                    && draw.material_lifecycle == Some(4)
                    && draw.material_revision == Some(10)
                    && draw.material_texture_revision_0 == 1),
            "R6 invalidation-only Viewport semantics changed: {viewport_draws:?}"
        );
        Ok(())
    });

    reporter.run("R6_replacement_completed_rebinds_new_revision", || {
        let mut updated_material =
            p574_stage_c_material_data("r6 replacement", Some(r6_tex), [0.25, 0.75, 0.5, 1.0]);
        updated_material.metallic_factor = 0.25;
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        renderer
            .upload_texture_for_lifecycle(
                r6_tex,
                2,
                4,
                &p574_stage_c_texture_data("r6 replacement", [32, 255, 64, 255]),
            )
            .map_err(|error| format!("R6 replacement texture upload failed: {error}"))?;
        let _ = renderer.upload_material_for_lifecycle(r6_mat, 11, 4, &updated_material);
        require!(
            renderer.diagnostic_texture_live(r6_tex) && renderer.diagnostic_material_live(r6_mat),
            "R6 replacement assets missing after upload"
        );
        require!(
            renderer
                .gpu_registry
                .get(r6_tex)
                .is_some_and(|entry| entry.revision == 2)
                && renderer
                    .gpu_registry
                    .get(r6_mat)
                    .is_some_and(|entry| entry.revision == 11),
            "R6 replacement registry revisions did not advance"
        );
        let material = renderer
            .material_assets
            .get_ref(r6_mat_handle)
            .ok_or("R6 replaced material missing")?;
        require!(
            material.base_color_factor == updated_material.base_color_factor,
            "R6 replacement resident material did not take the new content"
        );
        require!(
            material.texture_revisions[0] == 2,
            "R6 replacement material did not bind the new texture revision (rev {})",
            material.texture_revisions[0]
        );
        require!(
            renderer.diagnostic_pending_material_rebinds_len() == 0,
            "R6 replacement left pending rebinds"
        );
        let snapshot = r6_prepared_snapshot
            .as_ref()
            .ok_or("R6 prepared snapshot missing")?;
        require!(
            snapshot
                .renderables
                .iter()
                .any(|instance| instance.entity == r6_entity
                    && instance.renderable.material == r6_mat_handle),
            "R6 old prepared snapshot no longer references the replaced target handle"
        );
        Ok(())
    });

    reporter.run("R6_replacement_old_snapshot_draws_new_main", || {
        let snapshot = r6_prepared_snapshot
            .as_ref()
            .ok_or("R6 prepared snapshot missing")?;
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r6_mat, control_mat];
        let report = p574_stage_c_render_main(renderer, snapshot, &targets)?;
        let draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, r6_mat).collect();
        require!(
            !draws.is_empty()
                && draws.iter().all(|draw| draw.material_id == r6_mat
                    && draw.mesh_id == r6_mesh
                    && draw.instances >= 1
                    && draw.material_lifecycle == Some(4)
                    && draw.material_revision == Some(11)
                    && draw.material_texture_revision_0 == 2),
            "R6 old snapshot Main did not resolve the completed replacement revision: {draws:?}"
        );
        let control_draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, control_mat).collect();
        require!(
            !control_draws.is_empty(),
            "R6 Main control did not draw after replacement"
        );
        Ok(())
    });

    reporter.run("R6_replacement_old_snapshot_draws_new_viewport", || {
        let snapshot = r6_prepared_snapshot
            .as_ref()
            .ok_or("R6 prepared snapshot missing")?;
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r6_mat, control_mat];
        let report = p574_stage_c_render_viewport(renderer, snapshot, &targets)?;
        let draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, r6_mat).collect();
        require!(
            !draws.is_empty()
                && draws.iter().all(|draw| draw.material_id == r6_mat
                    && draw.mesh_id == r6_mesh
                    && draw.instances >= 1
                    && draw.material_lifecycle == Some(4)
                    && draw.material_revision == Some(11)
                    && draw.material_texture_revision_0 == 2),
            "R6 old snapshot Viewport did not resolve the completed replacement revision: {draws:?}"
        );
        let control_draws: Vec<_> =
            p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, control_mat).collect();
        require!(
            !control_draws.is_empty(),
            "R6 Viewport control did not draw after replacement"
        );
        Ok(())
    });

    reporter.run("R6_confirmed_delete_target_unloaded", || {
        {
            let editor = app.editor.as_mut().ok_or("editor missing")?;
            let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
            editor.queue_gpu_unloads([r6_mat, r6_mesh, r6_tex]);
            editor.drain_gpu_unloads_to(renderer);
        }
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        require!(
            !renderer.diagnostic_material_live(r6_mat)
                && !renderer.diagnostic_mesh_live(r6_mesh)
                && !renderer.diagnostic_texture_live(r6_tex),
            "R6 target resources stayed live after production unload drain"
        );
        require!(
            renderer.diagnostic_asset_tombstoned(r6_mat)
                && renderer.diagnostic_asset_tombstoned(r6_mesh)
                && renderer.diagnostic_asset_tombstoned(r6_tex),
            "R6 deleted target resources were not tombstoned"
        );
        let stale_data =
            p574_stage_c_material_data("r6 stale upload", Some(r6_tex), [0.9, 0.1, 0.1, 1.0]);
        let rejected = renderer.upload_material_for_lifecycle(r6_mat, 10, 4, &stale_data);
        require!(
            rejected == renderer.cube_material(),
            "R6 old lifecycle upload was not rejected after confirmed delete"
        );
        require!(
            !renderer.diagnostic_material_live(r6_mat),
            "R6 rejected stale upload recreated the deleted target material"
        );
        let snapshot = r6_prepared_snapshot
            .as_ref()
            .ok_or("R6 prepared snapshot missing")?;
        require!(
            snapshot
                .renderables
                .iter()
                .any(|instance| instance.entity == r6_entity
                    && instance.renderable.mesh == r6_mesh_handle
                    && instance.renderable.material == r6_mat_handle),
            "R6 old prepared snapshot lost the deleted target"
        );
        require!(
            !material_drawable(
                &renderer.material_assets,
                &renderer.pending_material_rebinds,
                r6_mat_handle,
            ),
            "R6 deleted target material is still production-drawable"
        );
        Ok(())
    });

    reporter.run("R6_deleted_old_snapshot_suppressed_main", || {
        let snapshot = r6_prepared_snapshot
            .as_ref()
            .ok_or("R6 prepared snapshot missing")?;
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r6_mat, control_mat];
        let report = p574_stage_c_render_main(renderer, snapshot, &targets)?;
        let all_draws: Vec<_> = report
            .submissions
            .iter()
            .filter(|draw| draw.material_id == r6_mat)
            .collect();
        require!(
            all_draws.is_empty(),
            "R6 deleted old snapshot target reached Main draw_indexed: {all_draws:?}"
        );
        let skips: Vec<_> = p574_stage_c_skips(&report, DrawDiagnosticPath::MainSurface, r6_mat).collect();
        require!(
            skips.iter().any(|skip| skip.reason == DrawSkipReason::MaterialMissing
                && skip.mesh_id == r6_mesh),
            "R6 Main deleted snapshot did not record pre-submission material-missing skip: {skips:?}"
        );
        let control_draws: Vec<_> = p574_stage_c_draws(&report, DrawDiagnosticPath::MainSurface, control_mat).collect();
        require!(!control_draws.is_empty(), "R6 Main control stopped drawing after target delete");
        Ok(())
    });

    reporter.run("R6_deleted_old_snapshot_suppressed_viewport", || {
        let snapshot = r6_prepared_snapshot
            .as_ref()
            .ok_or("R6 prepared snapshot missing")?;
        let renderer = app.renderer.as_mut().ok_or("renderer missing")?;
        let targets = [r6_mat, control_mat];
        let report = p574_stage_c_render_viewport(renderer, snapshot, &targets)?;
        let all_draws: Vec<_> = report
            .submissions
            .iter()
            .filter(|draw| draw.material_id == r6_mat)
            .collect();
        require!(
            all_draws.is_empty(),
            "R6 deleted old snapshot target reached Viewport draw_indexed: {all_draws:?}"
        );
        let skips: Vec<_> = p574_stage_c_skips(&report, DrawDiagnosticPath::Viewport, r6_mat).collect();
        require!(
            skips.iter().any(|skip| skip.reason == DrawSkipReason::MaterialMissing
                && skip.mesh_id == r6_mesh),
            "R6 Viewport deleted snapshot did not record pre-submission material-missing skip: {skips:?}"
        );
        let control_draws: Vec<_> = p574_stage_c_draws(&report, DrawDiagnosticPath::Viewport, control_mat).collect();
        require!(!control_draws.is_empty(), "R6 Viewport control stopped drawing after target delete");
        Ok(())
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::resources::EngineMode;

    #[test]
    fn set_runtime_registration_rebuilds_native_schedules_from_recipe() {
        use crate::runtime::RuntimePhase;
        use bevy_ecs::resource::Resource;
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        #[derive(Resource, Default)]
        struct Runs(usize);

        let mut app = EngineApp::default();
        let runs = Arc::new(AtomicUsize::new(0));
        let runs_for_recipe = runs.clone();
        app.set_runtime_registration(move |schedules| {
            let runs = runs_for_recipe.clone();
            schedules.add_systems(
                RuntimePhase::Update,
                move |mut state: bevy_ecs::system::ResMut<Runs>| {
                    state.0 += 1;
                    runs.fetch_add(1, Ordering::SeqCst);
                },
            );
        });

        let mut world = bevy_ecs::world::World::new();
        init_core_resources(&mut world);
        world.insert_resource(Runs::default());
        GameLoop::set_playing(&mut world, true);
        app.game_loop.tick(&mut world, 0.0);
        app.game_loop.tick(&mut world, 0.0);

        assert_eq!(world.resource::<Runs>().0, 2);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
        assert!(
            app.game_loop
                .schedules()
                .system_infos()
                .iter()
                .any(|(name, phase)| name.contains("propagate_transforms") && phase == "PostUpdate")
        );
    }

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
        let scene = p4_play_scene();
        let mut manager = crate::scene::SceneManager::default();
        manager.insert("main", scene.clone());
        assert!(manager.activate("main"));

        let mut world = bevy_ecs::world::World::new();
        world.insert_resource(crate::core::resources::PersistentIdRegistry::default());
        let spawned = manager.spawn_active(&mut world).expect("scene must spawn");
        let editor_entities: Vec<_> = spawned.to_vec();
        let initial_refs = p4_refs_by_uid(&mut world);
        let initial_count = world
            .query::<bevy_ecs::entity::Entity>()
            .iter(&world)
            .count();

        // Play builds a separate Runtime World from the in-memory snapshot.
        let mut runtime = None;
        start_runtime_session(&mut runtime, &mut world, None, None).expect("Play must start");
        {
            let runtime = runtime.as_mut().expect("running runtime");
            assert_eq!(runtime.state(), RuntimeLifecycleState::Running);
            assert_eq!(runtime.scene_entities().len(), 2);
            assert_eq!(p4_refs_by_uid(runtime.world_mut()), initial_refs);
        }
        // Editor World entities and refs are untouched by Play.
        assert_eq!(
            p4_refs_by_uid(&mut world),
            initial_refs,
            "enter must not rewrite editor refs"
        );
        assert_eq!(
            world
                .query::<bevy_ecs::entity::Entity>()
                .iter(&world)
                .count(),
            initial_count
        );
        for entity in &editor_entities {
            assert!(world.get::<crate::ecs::Name>(*entity).is_some());
        }

        // A second Play while running is refused with a typed error.
        let err = start_runtime_session(&mut runtime, &mut world, None, None)
            .expect_err("second Play must be refused");
        assert!(matches!(err, RuntimePlayError::AlreadyRunning));

        // Stop destroys the Runtime World; repeated Stop is safe.
        assert_eq!(
            stop_runtime_session(&mut runtime),
            RuntimeStopOutcome::Stopped
        );
        assert_eq!(
            stop_runtime_session(&mut runtime),
            RuntimeStopOutcome::AlreadyStopped
        );
        assert!(runtime.is_none());
        assert_eq!(
            p4_refs_by_uid(&mut world),
            initial_refs,
            "stop must not rewrite editor refs"
        );

        // Degraded editor refuses Play atomically.
        let err = start_runtime_session(&mut runtime, &mut world, None, Some("boom".into()))
            .expect_err("degraded editor must refuse Play");
        assert!(matches!(err, RuntimePlayError::EditorDegraded(_)));
        assert!(runtime.is_none());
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

        // Play snapshots the Editor World into a fresh Runtime World: the
        // runtime entities (new Entity ids, same UIDs) carry identical refs.
        let mut runtime = None;
        start_runtime_session(&mut runtime, &mut world, None, None).unwrap();
        {
            let runtime = runtime.as_mut().unwrap();
            assert_eq!(
                p4_refs_by_uid(runtime.world_mut()),
                initial,
                "runtime snapshot must preserve refs"
            );
        }
        assert_eq!(
            p4_refs_by_uid(&mut world),
            initial,
            "editor refs must survive Play"
        );

        // Stop destroys the runtime and leaves the editor scene intact.
        assert_eq!(
            stop_runtime_session(&mut runtime),
            RuntimeStopOutcome::Stopped
        );
        assert!(runtime.is_none());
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

    // --- P6.3 Runtime World ownership and Play/Stop lifecycle ------

    #[test]
    fn engine_app_play_stop_lifecycle_is_atomic_and_repeatable() {
        use crate::runtime::{RuntimePhase, RuntimeRegistration};
        use bevy_ecs::resource::Resource;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Resource, Default)]
        struct Marker(usize);

        let mut app = EngineApp::default();
        let startup_count = Arc::new(AtomicUsize::new(0));
        let shutdown_count = Arc::new(AtomicUsize::new(0));
        let startup_for_recipe = startup_count.clone();
        let shutdown_for_recipe = shutdown_count.clone();
        let registration = RuntimeRegistration::new(move |schedules| {
            let startup = startup_for_recipe.clone();
            schedules.add_systems(
                RuntimePhase::Startup,
                move |mut commands: bevy_ecs::system::Commands| {
                    startup.fetch_add(1, Ordering::SeqCst);
                    commands.insert_resource(Marker(1));
                },
            );
            let shutdown = shutdown_for_recipe.clone();
            schedules.add_systems(RuntimePhase::Shutdown, move || {
                shutdown.fetch_add(1, Ordering::SeqCst);
            });
        });
        app.set_runtime_registration(move |schedules| registration.register(schedules));

        assert_eq!(app.runtime_state(), RuntimeLifecycleState::Stopped);
        for cycle in 0..3 {
            app.start_playback().expect("Play must start");
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Running);
            assert_eq!(startup_count.load(Ordering::SeqCst), cycle + 1);
            assert_eq!(shutdown_count.load(Ordering::SeqCst), cycle);
            assert_eq!(
                app.runtime
                    .as_ref()
                    .unwrap()
                    .world()
                    .get_resource::<Marker>()
                    .map(|marker| marker.0),
                Some(1),
                "each Play owns a fresh Runtime World"
            );

            let error = app
                .start_playback()
                .expect_err("second Play while running must be refused");
            assert!(matches!(error, RuntimePlayError::AlreadyRunning));
            assert_eq!(startup_count.load(Ordering::SeqCst), cycle + 1);
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Running);

            assert_eq!(app.stop_playback(), RuntimeStopOutcome::Stopped);
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Stopped);
            assert!(app.runtime.is_none());
            assert_eq!(shutdown_count.load(Ordering::SeqCst), cycle + 1);

            assert_eq!(app.stop_playback(), RuntimeStopOutcome::AlreadyStopped);
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Stopped);
            assert_eq!(shutdown_count.load(Ordering::SeqCst), cycle + 1);
        }
    }

    #[test]
    fn active_render_world_selection_and_editor_fallback_camera() {
        use crate::camera::{Camera3D, CameraController};
        use crate::core::components::{MeshFilter, MeshRenderer};
        use crate::transform::GlobalTransform;
        use glam::Mat4;

        let mut editor_world = bevy_ecs::world::World::new();
        init_core_resources(&mut editor_world);
        let controller = CameraController::default();
        let expected_forward = controller.forward();
        editor_world.spawn((
            Camera3D {
                fov: 0.9,
                near: 0.1,
                far: 100.0,
            },
            controller,
            crate::transform::Transform::from_translation(Vec3::new(0.0, 3.0, 6.0)),
            GlobalTransform(Mat4::from_translation(Vec3::new(0.0, 3.0, 6.0))),
        ));

        let mut scene = crate::scene::Scene::new();
        let actor = scene.add_entity("actor", Vec3::new(1.0, 2.0, 3.0), None);
        scene.entities[actor].components.mesh_filter = Some(MeshFilter {
            mesh_path: "builtin/cube".into(),
        });
        scene.entities[actor].components.mesh_renderer = Some(MeshRenderer {
            material_path: "builtin/red".into(),
            ..Default::default()
        });
        let spawned = crate::scene::spawn_scene_into_world(&scene, &mut editor_world)
            .expect("editor actor spawns");
        assert_eq!(spawned.len(), 1);

        let fallback = editor_camera_fallback(&mut editor_world).expect("editor camera fallback");
        assert!((fallback.0.fov - 0.9).abs() < 1e-6);
        assert!((fallback.1.0.transform_point3(Vec3::ZERO).y - 3.0).abs() < 1e-5);
        assert!(
            (fallback.1.0.transform_vector3(Vec3::NEG_Z) - expected_forward).length() < 1e-5,
            "fallback must look along the editor viewport camera direction"
        );

        let mut runtime = None;
        start_runtime_session(&mut runtime, &mut editor_world, None, None)
            .expect("Play must start");
        {
            let (source, world) = active_render_world(&mut runtime, &mut editor_world);
            assert_eq!(source, RenderWorldSource::Runtime);
            assert_eq!(world.query::<&crate::ecs::Name>().iter(world).count(), 1);
            assert_eq!(
                world.query::<&Camera3D>().iter(world).count(),
                0,
                "Editor World camera is not copied into the Runtime World"
            );
            assert_eq!(world.query::<&CameraController>().iter(world).count(), 0);

            // Runtime extraction uses the editor camera pose as a view-only
            // fallback so Play stays visible without inventing a runtime camera.
            let mut snapshot = RenderSnapshot::default();
            snapshot.collect_for_active_world(world, true, Some(fallback));
            let (camera, transform) = snapshot
                .camera
                .expect("fallback camera keeps runtime extraction visible");
            assert!((camera.fov - 0.9).abs() < 1e-6);
            assert!((transform.0.transform_point3(Vec3::ZERO).z - 6.0).abs() < 1e-5);
            assert_eq!(
                world.query::<&Camera3D>().iter(world).count(),
                0,
                "fallback camera stays view-only"
            );
        }
        assert_eq!(
            stop_runtime_session(&mut runtime),
            RuntimeStopOutcome::Stopped
        );
        assert!(runtime.is_none());
        {
            let (source, world) = active_render_world(&mut runtime, &mut editor_world);
            assert_eq!(source, RenderWorldSource::Editor);
            assert_eq!(world.query::<&Camera3D>().iter(world).count(), 1);
            assert_eq!(world.query::<&CameraController>().iter(world).count(), 1);
            assert_eq!(world.query::<&crate::ecs::Name>().iter(world).count(), 1);
        }

        // Give the editor actor a scene camera: runtime extraction must prefer
        // the Runtime World scene camera over the editor camera fallback.
        editor_world.entity_mut(spawned[0]).insert(Camera3D {
            fov: 2.0,
            near: 0.1,
            far: 100.0,
        });
        let fallback = editor_camera_fallback(&mut editor_world).expect("editor camera fallback");
        assert!(
            (fallback.0.fov - 0.9).abs() < 1e-6,
            "fallback still comes from the editor camera rig"
        );
        start_runtime_session(&mut runtime, &mut editor_world, None, None)
            .expect("second Play must start");
        {
            let (source, world) = active_render_world(&mut runtime, &mut editor_world);
            assert_eq!(source, RenderWorldSource::Runtime);
            let mut snapshot = RenderSnapshot::default();
            snapshot.collect_for_active_world(world, true, Some(fallback));
            let (camera, transform) = snapshot.camera.expect("scene camera selected");
            assert!(
                (camera.fov - 2.0).abs() < 1e-6,
                "Runtime World scene camera must win over the fallback"
            );
            assert!((transform.0.w_axis.x - 1.0).abs() < 1e-5);
            assert_eq!(
                world.query::<&CameraController>().iter(world).count(),
                0,
                "scene camera has no editor controller"
            );
        }
        assert_eq!(
            stop_runtime_session(&mut runtime),
            RuntimeStopOutcome::Stopped
        );
    }

    #[test]
    fn start_runtime_session_init_error_leaves_editor_world_and_runtime_untouched() {
        use crate::runtime::{RuntimeInitError, RuntimePhase, RuntimeRegistration};
        use bevy_ecs::schedule::IntoScheduleConfigs;

        fn a() {}
        fn b() {}
        let registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Update, (a.before(b), b.before(a)));
        });

        let mut world = bevy_ecs::world::World::new();
        init_core_resources(&mut world);
        let scene = p4_play_scene();
        crate::scene::spawn_scene_into_world(&scene, &mut world).expect("scene spawns");
        let (before_scene, before_ids) =
            crate::editor::Editor::serialize_live_scene(&mut world).unwrap();

        let mut runtime = None;
        let error = start_runtime_session(&mut runtime, &mut world, Some(&registration), None)
            .expect_err("schedule build failure must refuse Play");
        assert!(
            matches!(error, RuntimePlayError::Init(RuntimeInitError::Schedule(_))),
            "unexpected error: {error}"
        );
        assert!(runtime.is_none(), "failed Play must not leave a runtime");
        let (after_scene, after_ids) =
            crate::editor::Editor::serialize_live_scene(&mut world).unwrap();
        assert_eq!(after_scene, before_scene);
        assert_eq!(after_ids, before_ids);
    }

    // --- P6.6 gameplay messaging ----------------------------------

    #[test]
    fn p66_play_creates_message_resources_only_in_runtime_world_and_restarts_clean() {
        use crate::runtime::{RuntimePhase, RuntimeRegistration};
        use bevy_ecs::event::{Event, EventReader, EventWriter, Events};
        use bevy_ecs::resource::Resource;

        #[derive(Event, Debug, PartialEq)]
        struct AppPing(u32);

        #[derive(Resource, Default)]
        struct AppLog(Vec<u32>);

        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Startup, |mut writer: EventWriter<AppPing>| {
                writer.write(AppPing(1));
            });
            schedules.add_systems(
                RuntimePhase::Update,
                |mut reader: EventReader<AppPing>, mut log: bevy_ecs::system::ResMut<AppLog>| {
                    for message in reader.read() {
                        log.0.push(message.0);
                    }
                },
            );
        });
        registration.add_message::<AppPing>();
        assert_eq!(registration.message_count(), 1);

        let mut app = EngineApp::default();
        app.set_runtime_registration_object(registration);
        let scene = p64_test_scene();
        p64_editor_world_with_scene(&mut app, &scene);
        assert!(
            !app.ecs.world.contains_resource::<Events<AppPing>>(),
            "Editor World never receives gameplay message resources"
        );

        for cycle in 0..3 {
            app.start_playback().expect("Play must start");
            assert!(!app.ecs.world.contains_resource::<Events<AppPing>>());
            let fixed = {
                let runtime = app.runtime.as_mut().unwrap();
                assert!(runtime.world().contains_resource::<Events<AppPing>>());
                runtime.world_mut().insert_resource(AppLog::default());
                runtime.config().fixed_timestep
            };
            app.runtime.as_mut().unwrap().advance_frame(fixed * 0.25);
            assert_eq!(
                app.runtime.as_ref().unwrap().world().resource::<AppLog>().0,
                vec![1],
                "cycle {cycle}: fresh Runtime World gets the Startup message once"
            );
            app.stop_playback();
            assert!(app.runtime.is_none());
            assert!(!app.ecs.world.contains_resource::<Events<AppPing>>());
        }
    }

    // --- P6.4 fixed-timestep runtime loop and Pause/Resume/Step ----

    fn p64_test_scene() -> crate::scene::Scene {
        let mut scene = crate::scene::Scene::new();
        let actor = scene.add_entity("actor", Vec3::new(1.0, 0.0, 0.0), None);
        scene.entities[actor].components.mesh_filter = Some(crate::core::components::MeshFilter {
            mesh_path: "builtin/cube".into(),
        });
        scene.entities[actor].components.mesh_renderer =
            Some(crate::core::components::MeshRenderer {
                material_path: "builtin/red".into(),
                ..Default::default()
            });
        scene
    }

    fn p64_editor_world_with_scene(app: &mut EngineApp, scene: &crate::scene::Scene) {
        app.ecs
            .world
            .insert_resource(crate::core::resources::PersistentIdRegistry::default());
        crate::scene::spawn_scene_into_world(scene, &mut app.ecs.world).expect("editor spawns");
    }

    #[test]
    fn engine_app_pause_resume_step_invalid_transitions_and_paused_render_source() {
        use crate::runtime::{
            RuntimeControlError, RuntimeLifecycleState, RuntimePhase, RuntimeRegistration,
            RuntimeTime,
        };
        use bevy_ecs::resource::Resource;
        use bevy_ecs::system::Res;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Resource, Default)]
        struct Counters {
            fixed: usize,
            update: usize,
            post: usize,
        }

        let startup_count = Arc::new(AtomicUsize::new(0));
        let shutdown_count = Arc::new(AtomicUsize::new(0));
        let startup_for_recipe = startup_count.clone();
        let shutdown_for_recipe = shutdown_count.clone();
        let registration = RuntimeRegistration::new(move |schedules| {
            let startup = startup_for_recipe.clone();
            schedules.add_systems(
                RuntimePhase::Startup,
                move |mut commands: bevy_ecs::system::Commands| {
                    startup.fetch_add(1, Ordering::SeqCst);
                    commands.insert_resource(Counters::default());
                },
            );
            schedules.add_systems(
                RuntimePhase::FixedUpdate,
                |mut counters: bevy_ecs::system::ResMut<Counters>| counters.fixed += 1,
            );
            schedules.add_systems(
                RuntimePhase::Update,
                |time: Res<RuntimeTime>, mut counters: bevy_ecs::system::ResMut<Counters>| {
                    let _ = time;
                    counters.update += 1;
                },
            );
            schedules.add_systems(
                RuntimePhase::PostUpdate,
                |mut counters: bevy_ecs::system::ResMut<Counters>| counters.post += 1,
            );
            let shutdown = shutdown_for_recipe.clone();
            schedules.add_systems(RuntimePhase::Shutdown, move || {
                shutdown.fetch_add(1, Ordering::SeqCst);
            });
        });

        let mut app = EngineApp::default();
        app.set_runtime_registration(move |schedules| registration.register(schedules));
        let scene = p64_test_scene();
        p64_editor_world_with_scene(&mut app, &scene);

        // Stopped-state invalid commands are typed and change nothing.
        assert_eq!(
            app.pause_playback().unwrap_err(),
            RuntimeControlError::PauseWhileStopped
        );
        assert_eq!(
            app.resume_playback().unwrap_err(),
            RuntimeControlError::ResumeWhileStopped
        );
        assert_eq!(
            app.step_playback().unwrap_err(),
            RuntimeControlError::StepWhileStopped
        );
        assert_eq!(app.runtime_state(), RuntimeLifecycleState::Stopped);
        assert!(app.runtime.is_none());
        assert_eq!(startup_count.load(Ordering::SeqCst), 0);

        app.start_playback().expect("Play must start");
        assert_eq!(app.runtime_state(), RuntimeLifecycleState::Running);
        assert_eq!(startup_count.load(Ordering::SeqCst), 1);
        assert_eq!(shutdown_count.load(Ordering::SeqCst), 0);
        {
            let runtime = app.runtime.as_ref().unwrap();
            let counters = runtime.world().resource::<Counters>();
            assert_eq!(counters.fixed, 0);
            assert_eq!(counters.update, 0);
            assert_eq!(counters.post, 1, "only initial P6.3 PostUpdate ran");
        }

        // Running-state invalid commands leave state/time/runtime untouched.
        let before = app.runtime.as_ref().unwrap().time().clone();
        assert_eq!(
            app.resume_playback().unwrap_err(),
            RuntimeControlError::ResumeWhileRunning
        );
        assert_eq!(
            app.step_playback().unwrap_err(),
            RuntimeControlError::StepWhileRunning
        );
        assert_eq!(app.runtime_state(), RuntimeLifecycleState::Running);
        assert_eq!(app.runtime.as_ref().unwrap().time(), &before);

        app.pause_playback().expect("Pause from Running");
        assert_eq!(app.runtime_state(), RuntimeLifecycleState::Paused);
        assert_eq!(
            app.pause_playback().unwrap_err(),
            RuntimeControlError::PauseWhilePaused
        );
        assert_eq!(app.runtime_state(), RuntimeLifecycleState::Paused);
        assert_eq!(app.runtime.as_ref().unwrap().time(), &before);

        // Paused keeps the Runtime World as the active render source and
        // automatic frame advances are complete no-ops.
        {
            let (source, world) = active_render_world(&mut app.runtime, &mut app.ecs.world);
            assert_eq!(source, RenderWorldSource::Runtime);
            assert_eq!(world.query::<&crate::ecs::Name>().iter(world).count(), 1);
        }
        {
            let runtime = app.runtime.as_mut().unwrap();
            let fixed = runtime.config().fixed_timestep;
            assert_eq!(
                runtime.advance_frame(fixed * 3.0),
                crate::runtime::RuntimeFrameStats::default()
            );
            assert_eq!(runtime.time(), &before);
            assert_eq!(runtime.world().resource::<Counters>().fixed, 0);
            assert_eq!(runtime.world().resource::<Counters>().update, 0);
        }

        let fixed = app.runtime.as_ref().unwrap().config().fixed_timestep;
        app.step_playback().expect("Step from Paused");
        assert_eq!(app.runtime_state(), RuntimeLifecycleState::Paused);
        {
            let runtime = app.runtime.as_ref().unwrap();
            let time = runtime.time();
            assert_eq!(time.fixed_tick, 1);
            assert_eq!(time.fixed_steps_this_frame, 1);
            assert_eq!(time.frame_number, 1);
            assert_eq!(time.elapsed, 0.0);
            assert!((time.fixed_elapsed - fixed).abs() < 1e-12);
            let counters = runtime.world().resource::<Counters>();
            assert_eq!(counters.fixed, 1);
            assert_eq!(counters.update, 0, "Step never runs variable Update");
            assert_eq!(counters.post, 2, "one initial + one step PostUpdate");
        }

        app.resume_playback().expect("Resume from Paused");
        assert_eq!(app.runtime_state(), RuntimeLifecycleState::Running);
        assert_eq!(startup_count.load(Ordering::SeqCst), 1);
        assert_eq!(shutdown_count.load(Ordering::SeqCst), 0);
        let stats = app.runtime.as_mut().unwrap().advance_frame(fixed);
        assert_eq!(stats.fixed_steps, 1);
        {
            let runtime = app.runtime.as_ref().unwrap();
            assert_eq!(runtime.time().fixed_tick, 2);
            assert_eq!(runtime.time().frame_number, 2);
            assert!((runtime.time().elapsed - fixed).abs() < 1e-12);
            let counters = runtime.world().resource::<Counters>();
            assert_eq!(counters.fixed, 2);
            assert_eq!(counters.update, 1);
            assert_eq!(counters.post, 3);
        }

        // Stop works from Paused and returns to the Editor World.
        app.pause_playback().unwrap();
        assert_eq!(app.runtime_state(), RuntimeLifecycleState::Paused);
        assert_eq!(app.stop_playback(), RuntimeStopOutcome::Stopped);
        assert_eq!(app.runtime_state(), RuntimeLifecycleState::Stopped);
        assert!(app.runtime.is_none());
        assert_eq!(shutdown_count.load(Ordering::SeqCst), 1);
        {
            let (source, _) = active_render_world(&mut app.runtime, &mut app.ecs.world);
            assert_eq!(source, RenderWorldSource::Editor);
        }
        assert!(matches!(
            app.pause_playback(),
            Err(RuntimeControlError::PauseWhileStopped)
        ));
        assert_eq!(app.stop_playback(), RuntimeStopOutcome::AlreadyStopped);
        assert_eq!(shutdown_count.load(Ordering::SeqCst), 1);

        // The Editor World still has its original one scene entity.
        assert_eq!(
            app.ecs
                .world
                .query::<&crate::ecs::Name>()
                .iter(&app.ecs.world)
                .count(),
            1
        );
    }

    #[test]
    fn engine_app_ten_play_pause_step_resume_stop_cycles_keep_editor_world_isolated() {
        use crate::runtime::{
            RuntimeLifecycleState, RuntimePhase, RuntimeRegistration, RuntimeTime,
        };
        use bevy_ecs::system::{Query, Res};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let startup_count = Arc::new(AtomicUsize::new(0));
        let shutdown_count = Arc::new(AtomicUsize::new(0));
        let startup_for_recipe = startup_count.clone();
        let shutdown_for_recipe = shutdown_count.clone();
        let registration = RuntimeRegistration::new(move |schedules| {
            let startup = startup_for_recipe.clone();
            schedules.add_systems(RuntimePhase::Startup, move || {
                startup.fetch_add(1, Ordering::SeqCst);
            });
            schedules.add_systems(
                RuntimePhase::FixedUpdate,
                |time: Res<RuntimeTime>, mut query: Query<&mut Transform>| {
                    let _ = time;
                    for mut transform in query.iter_mut() {
                        transform.translation.x += 1.0;
                    }
                },
            );
            let shutdown = shutdown_for_recipe.clone();
            schedules.add_systems(RuntimePhase::Shutdown, move || {
                shutdown.fetch_add(1, Ordering::SeqCst);
            });
        });

        let mut app = EngineApp::default();
        app.set_runtime_registration(move |schedules| registration.register(schedules));
        let scene = p64_test_scene();
        p64_editor_world_with_scene(&mut app, &scene);
        let (editor_scene_before, editor_ids_before) =
            crate::editor::Editor::serialize_live_scene(&mut app.ecs.world).unwrap();
        let editor_entity_count = app
            .ecs
            .world
            .query::<bevy_ecs::entity::Entity>()
            .iter(&app.ecs.world)
            .count();

        for cycle in 0..10 {
            app.start_playback().expect("Play must start");
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Running);
            assert_eq!(startup_count.load(Ordering::SeqCst), cycle + 1);
            assert_eq!(shutdown_count.load(Ordering::SeqCst), cycle);
            let fixed = app.runtime.as_ref().unwrap().config().fixed_timestep;
            {
                let runtime = app.runtime.as_ref().unwrap();
                let time = runtime.time();
                assert_eq!(time.elapsed, 0.0);
                assert_eq!(time.fixed_tick, 0);
                assert_eq!(time.frame_number, 0);
                assert_eq!(time.accumulator, 0.0);
                let actor = runtime.scene_entities()[0];
                assert_eq!(
                    runtime
                        .world()
                        .get::<Transform>(actor)
                        .unwrap()
                        .translation
                        .x,
                    1.0,
                    "each Play starts a fresh Runtime World"
                );
            }

            app.pause_playback().expect("Pause");
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Paused);
            app.step_playback().expect("Step");
            {
                let runtime = app.runtime.as_ref().unwrap();
                let actor = runtime.scene_entities()[0];
                assert_eq!(runtime.time().fixed_tick, 1);
                assert_eq!(
                    runtime
                        .world()
                        .get::<Transform>(actor)
                        .unwrap()
                        .translation
                        .x,
                    2.0
                );
            }
            app.resume_playback().expect("Resume");
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Running);
            let stats = app.runtime.as_mut().unwrap().advance_frame(fixed);
            assert_eq!(stats.fixed_steps, 1);
            {
                let runtime = app.runtime.as_ref().unwrap();
                let actor = runtime.scene_entities()[0];
                assert_eq!(runtime.time().fixed_tick, 2);
                assert_eq!(
                    runtime
                        .world()
                        .get::<Transform>(actor)
                        .unwrap()
                        .translation
                        .x,
                    3.0
                );
            }
            assert_eq!(app.stop_playback(), RuntimeStopOutcome::Stopped);
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Stopped);
            assert!(app.runtime.is_none());
            assert_eq!(shutdown_count.load(Ordering::SeqCst), cycle + 1);
            assert_eq!(startup_count.load(Ordering::SeqCst), cycle + 1);

            let (editor_scene_after, editor_ids_after) =
                crate::editor::Editor::serialize_live_scene(&mut app.ecs.world).unwrap();
            assert_eq!(editor_scene_after, editor_scene_before);
            assert_eq!(editor_ids_after, editor_ids_before);
            assert_eq!(
                app.ecs
                    .world
                    .query::<bevy_ecs::entity::Entity>()
                    .iter(&app.ecs.world)
                    .count(),
                editor_entity_count
            );
        }
        assert_eq!(startup_count.load(Ordering::SeqCst), 10);
        assert_eq!(shutdown_count.load(Ordering::SeqCst), 10);
    }

    #[test]
    fn engine_app_invalid_runtime_config_refuses_play_atomically() {
        use crate::runtime::{
            GameplayRuntimeConfig, RuntimeConfigError, RuntimeInitError, RuntimeLifecycleState,
            RuntimePhase, RuntimeRegistration,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        let startup_count = Arc::new(AtomicUsize::new(0));
        let startup_for_recipe = startup_count.clone();
        let registration = RuntimeRegistration::new(move |schedules| {
            let startup = startup_for_recipe.clone();
            schedules.add_systems(RuntimePhase::Startup, move || {
                startup.fetch_add(1, Ordering::SeqCst);
            });
        });
        let mut app = EngineApp::default();
        app.set_runtime_registration(move |schedules| registration.register(schedules));
        let scene = p64_test_scene();
        p64_editor_world_with_scene(&mut app, &scene);
        let (before_scene, before_ids) =
            crate::editor::Editor::serialize_live_scene(&mut app.ecs.world).unwrap();

        for (config, expected) in [
            (
                GameplayRuntimeConfig::new(0.0, 0.25, 8),
                RuntimeConfigError::FixedTimestepNotPositive,
            ),
            (
                GameplayRuntimeConfig::new(f64::NAN, 0.25, 8),
                RuntimeConfigError::FixedTimestepNotFinite,
            ),
            (
                GameplayRuntimeConfig::new(1.0 / 60.0, 0.0, 8),
                RuntimeConfigError::MaxFrameDeltaNotPositive,
            ),
            (
                GameplayRuntimeConfig::new(1.0 / 60.0, 0.25, 0),
                RuntimeConfigError::MaxFixedStepsZero,
            ),
        ] {
            app.set_runtime_config(config);
            let error = app
                .start_playback()
                .expect_err("invalid config must refuse Play");
            match error {
                RuntimePlayError::Init(RuntimeInitError::Config(actual)) => {
                    assert_eq!(actual, expected);
                }
                other => panic!("expected typed Config error, got {other:?}"),
            }
            assert!(app.runtime.is_none());
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Stopped);
            assert_eq!(startup_count.load(Ordering::SeqCst), 0);
            let (after_scene, after_ids) =
                crate::editor::Editor::serialize_live_scene(&mut app.ecs.world).unwrap();
            assert_eq!(after_scene, before_scene);
            assert_eq!(after_ids, before_ids);
        }

        app.set_runtime_config(GameplayRuntimeConfig::default());
        app.start_playback().expect("valid default config starts");
        assert_eq!(app.runtime_state(), RuntimeLifecycleState::Running);
        assert_eq!(startup_count.load(Ordering::SeqCst), 1);
        assert_eq!(app.stop_playback(), RuntimeStopOutcome::Stopped);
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

    // --- P6.9 gameplay runtime vertical slice ----------------------

    fn p69_editor_scene() -> crate::scene::Scene {
        let mut scene = crate::scene::Scene::new();
        let root = scene.add_entity("editor_root", Vec3::new(10.0, 0.0, 0.0), None);
        scene.add_entity("editor_child", Vec3::new(2.0, 0.0, 0.0), Some(root));
        scene.add_entity("editor_prop", Vec3::new(-3.0, 1.0, 0.0), None);
        scene.entities[root].components.mesh_filter = Some(crate::core::components::MeshFilter {
            mesh_path: "builtin/cube".into(),
        });
        scene.entities[root].components.mesh_renderer =
            Some(crate::core::components::MeshRenderer {
                material_path: "builtin/red".into(),
                ..Default::default()
            });
        scene
    }

    fn p69_entity_named(
        world: &mut bevy_ecs::world::World,
        name: &str,
    ) -> bevy_ecs::entity::Entity {
        let mut query = world.query::<(bevy_ecs::entity::Entity, &crate::ecs::Name)>();
        query
            .iter(world)
            .find(|(_, entity_name)| entity_name.0 == name)
            .map(|(entity, _)| entity)
            .unwrap_or_else(|| panic!("missing editor entity {name}"))
    }

    fn p69_sorted_ids(world: &mut bevy_ecs::world::World) -> Vec<bevy_ecs::entity::Entity> {
        let mut ids: Vec<bevy_ecs::entity::Entity> = world
            .query::<bevy_ecs::entity::Entity>()
            .iter(world)
            .collect();
        ids.sort_by_key(|entity| entity.to_bits());
        ids
    }

    #[test]
    fn p69_vertical_slice_editor_world_isolation_undo_redo_and_save_reload() {
        use crate::commands::{HistoryManager, SetTransformCommand};
        use crate::runtime::vertical_slice::{
            ActorMoved, ActorState, DynamicActor, PlayerActor, gameplay_registration,
        };
        use crate::runtime::{
            FixedInput, InputFrame, PlatformInputEvent, RuntimeLifecycleState, RuntimeStopOutcome,
        };
        use bevy_ecs::event::Events;
        use bevy_ecs::query::With;
        use winit::keyboard::KeyCode;

        let mut app = EngineApp::default();
        app.set_runtime_registration_object(gameplay_registration());
        let scene = p69_editor_scene();
        p64_editor_world_with_scene(&mut app, &scene);
        let editor_root = p69_entity_named(&mut app.ecs.world, "editor_root");
        let editor_child = p69_entity_named(&mut app.ecs.world, "editor_child");
        let _editor_prop = p69_entity_named(&mut app.ecs.world, "editor_prop");

        // Unsaved Editor World modifications and hierarchy before Play.
        app.ecs
            .world
            .get_mut::<Transform>(editor_root)
            .unwrap()
            .translation = Vec3::new(20.0, 1.0, 0.0);
        app.ecs
            .world
            .get_mut::<Transform>(editor_child)
            .unwrap()
            .translation = Vec3::new(3.0, 0.0, 0.0);
        assert_eq!(
            app.ecs
                .world
                .get::<crate::transform::Parent>(editor_child)
                .map(|p| p.0),
            Some(editor_root)
        );

        // Undo/Redo history entry on the Editor World before Play.
        let mut history = HistoryManager::default();
        let edited_root = Transform::from_translation(Vec3::new(25.0, 1.0, 0.0));
        let command = SetTransformCommand::new(&app.ecs.world, editor_root, edited_root)
            .expect("transform differs");
        history
            .push(Box::new(command), &mut app.ecs.world)
            .expect("history push must succeed");
        assert_eq!(history.undo_count(), 1);
        assert_eq!(
            app.ecs
                .world
                .get::<Transform>(editor_root)
                .unwrap()
                .translation
                .x,
            25.0
        );

        let editor_count = app
            .ecs
            .world
            .query::<bevy_ecs::entity::Entity>()
            .iter(&app.ecs.world)
            .count();
        let editor_ids_before = p69_sorted_ids(&mut app.ecs.world);
        let (scene_before, ids_before) = Editor::serialize_live_scene(&mut app.ecs.world).unwrap();
        let root_before = *app.ecs.world.get::<Transform>(editor_root).unwrap();
        let child_before = *app.ecs.world.get::<Transform>(editor_child).unwrap();

        app.start_playback().expect("Play must start");
        assert_eq!(app.runtime_state(), RuntimeLifecycleState::Running);
        assert!(
            !app.ecs.world.contains_resource::<Events<ActorMoved>>(),
            "Editor World never receives gameplay messages"
        );
        assert!(!app.ecs.world.contains_resource::<InputFrame>());
        assert!(!app.ecs.world.contains_resource::<FixedInput>());
        assert!(!app.ecs.world.contains_resource::<ActorState>());
        {
            let runtime = app.runtime.as_mut().unwrap();
            let world = runtime.world_mut();
            assert!(world.contains_resource::<Events<ActorMoved>>());
            assert!(world.contains_resource::<InputFrame>());
            assert!(world.contains_resource::<FixedInput>());
            assert!(world.contains_resource::<ActorState>());
            assert_eq!(
                world
                    .query_filtered::<bevy_ecs::entity::Entity, With<PlayerActor>>()
                    .iter(world)
                    .count(),
                1
            );
        }

        // Simulate real input in the Runtime World: D moves the player, E
        // spawns a dynamic entity through Commands.
        app.input_collector.process_event(
            PlatformInputEvent::KeyPressed {
                key: KeyCode::KeyD,
                repeat: false,
            },
            false,
        );
        let frame = app.input_collector.take_frame();
        app.runtime.as_mut().unwrap().publish_input_frame(frame);
        let fixed = app.runtime.as_ref().unwrap().config().fixed_timestep;
        app.runtime.as_mut().unwrap().advance_frame(fixed + 1e-12);
        app.input_collector.process_event(
            PlatformInputEvent::KeyPressed {
                key: KeyCode::KeyE,
                repeat: false,
            },
            false,
        );
        let frame = app.input_collector.take_frame();
        app.runtime.as_mut().unwrap().publish_input_frame(frame);
        app.runtime.as_mut().unwrap().advance_frame(fixed + 1e-12);
        {
            let runtime = app.runtime.as_mut().unwrap();
            let world = runtime.world_mut();
            let mut players = world.query_filtered::<&Transform, With<PlayerActor>>();
            let player = players.iter(world).next().copied().unwrap();
            assert!((player.translation.x - 1.2).abs() < 1e-4);
            drop(players);
            let mut dynamic =
                world.query_filtered::<bevy_ecs::entity::Entity, With<DynamicActor>>();
            assert_eq!(dynamic.iter(world).count(), 1);
            drop(dynamic);
            let state = world.resource::<ActorState>();
            assert_eq!(state.emitted.len(), 2);
            assert_eq!(state.observed_moves, state.emitted);
        }

        // While Play is active the Editor World stays byte-for-byte unchanged:
        // no runtime entities, components, messages or transform edits.
        assert_eq!(
            app.ecs
                .world
                .query::<bevy_ecs::entity::Entity>()
                .iter(&app.ecs.world)
                .count(),
            editor_count
        );
        assert_eq!(p69_sorted_ids(&mut app.ecs.world), editor_ids_before);
        let (scene_during, ids_during) = Editor::serialize_live_scene(&mut app.ecs.world).unwrap();
        assert_eq!(scene_during, scene_before);
        assert_eq!(ids_during, ids_before);
        assert_eq!(
            *app.ecs.world.get::<Transform>(editor_root).unwrap(),
            root_before
        );
        assert_eq!(
            *app.ecs.world.get::<Transform>(editor_child).unwrap(),
            child_before
        );
        assert_eq!(
            app.ecs
                .world
                .get::<crate::transform::Parent>(editor_child)
                .map(|p| p.0),
            Some(editor_root)
        );
        assert_eq!(
            app.ecs
                .world
                .query_filtered::<bevy_ecs::entity::Entity, With<PlayerActor>>()
                .iter(&app.ecs.world)
                .count(),
            0
        );
        assert_eq!(
            app.ecs
                .world
                .query_filtered::<bevy_ecs::entity::Entity, With<DynamicActor>>()
                .iter(&app.ecs.world)
                .count(),
            0
        );

        // Stop destroys the Runtime World (dynamic entity included), runs
        // Shutdown once, and returns the untouched Editor World.
        assert_eq!(app.stop_playback(), RuntimeStopOutcome::Stopped);
        assert!(app.runtime.is_none());
        assert_eq!(app.runtime_state(), RuntimeLifecycleState::Stopped);
        assert!(!app.ecs.world.contains_resource::<Events<ActorMoved>>());
        assert_eq!(
            app.ecs
                .world
                .query::<bevy_ecs::entity::Entity>()
                .iter(&app.ecs.world)
                .count(),
            editor_count
        );
        assert_eq!(p69_sorted_ids(&mut app.ecs.world), editor_ids_before);
        let (scene_after, ids_after) = Editor::serialize_live_scene(&mut app.ecs.world).unwrap();
        assert_eq!(scene_after, scene_before);
        assert_eq!(ids_after, ids_before);
        assert_eq!(
            *app.ecs.world.get::<Transform>(editor_root).unwrap(),
            root_before
        );
        assert_eq!(
            *app.ecs.world.get::<Transform>(editor_child).unwrap(),
            child_before
        );

        // Undo/Redo still operate on the Editor World after Stop.
        let undone = history.undo(&mut app.ecs.world).unwrap();
        assert_eq!(undone.as_deref(), Some("Set Transform"));
        assert_eq!(
            app.ecs
                .world
                .get::<Transform>(editor_root)
                .unwrap()
                .translation,
            Vec3::new(20.0, 1.0, 0.0)
        );
        assert_eq!(history.redo_count(), 1);
        let redone = history.redo(&mut app.ecs.world).unwrap();
        assert_eq!(redone.as_deref(), Some("Set Transform"));
        assert_eq!(
            app.ecs
                .world
                .get::<Transform>(editor_root)
                .unwrap()
                .translation,
            Vec3::new(25.0, 1.0, 0.0)
        );
        assert_eq!(history.undo_count(), 1);

        // Save/Reload after Stop serializes only the Editor World using the
        // real Scene RON format; runtime entities are absent.
        let (saved_scene, _) = Editor::serialize_live_scene(&mut app.ecs.world).unwrap();
        let ron = saved_scene.to_ron().expect("scene must serialize");
        let reloaded =
            crate::scene::Scene::from_ron_validated(&ron).expect("saved scene must validate");
        assert_eq!(reloaded, saved_scene);
        let mut loaded_names: Vec<String> = reloaded
            .entities
            .iter()
            .map(|entity| entity.name.clone())
            .collect();
        loaded_names.sort();
        assert_eq!(
            loaded_names,
            vec!["editor_child", "editor_prop", "editor_root"]
        );
        let root_index = reloaded
            .entities
            .iter()
            .position(|entity| entity.name == "editor_root")
            .unwrap();
        let child_index = reloaded
            .entities
            .iter()
            .position(|entity| entity.name == "editor_child")
            .unwrap();
        assert_eq!(reloaded.entities[child_index].parent, Some(root_index));
        let mut reload_world = bevy_ecs::world::World::new();
        reload_world.insert_resource(crate::core::resources::PersistentIdRegistry::default());
        crate::scene::spawn_scene_into_world(&reloaded, &mut reload_world)
            .expect("reloaded scene spawns");
        let (reloaded_live, _) = Editor::serialize_live_scene(&mut reload_world).unwrap();
        assert_eq!(reloaded_live, saved_scene);
    }

    #[test]
    fn p69_vertical_slice_app_ten_cycles_pause_step_resume_stop_keep_editor_world_isolated() {
        use crate::runtime::vertical_slice::{
            ActorMoved, ActorState, DynamicActor, PlayerActor, gameplay_registration_with_counters,
        };
        use crate::runtime::{
            PlatformInputEvent, RuntimeFrameStats, RuntimeLifecycleState, RuntimeStopOutcome,
        };
        use bevy_ecs::event::Events;
        use bevy_ecs::query::With;
        use std::sync::atomic::Ordering;
        use winit::keyboard::KeyCode;

        let (registration, counters) = gameplay_registration_with_counters();
        let mut app = EngineApp::default();
        app.set_runtime_registration_object(registration);
        let scene = p69_editor_scene();
        p64_editor_world_with_scene(&mut app, &scene);
        let editor_count = app
            .ecs
            .world
            .query::<bevy_ecs::entity::Entity>()
            .iter(&app.ecs.world)
            .count();
        let editor_ids_before = p69_sorted_ids(&mut app.ecs.world);
        let (scene_before, ids_before) = Editor::serialize_live_scene(&mut app.ecs.world).unwrap();

        for cycle in 0..10usize {
            // Press D before Play: Play synchronizes held state only (no edge).
            app.input_collector.process_event(
                PlatformInputEvent::KeyPressed {
                    key: KeyCode::KeyD,
                    repeat: false,
                },
                false,
            );
            app.start_playback().expect("Play must start");
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Running);
            assert_eq!(counters.startup.load(Ordering::SeqCst), cycle + 1);
            assert_eq!(counters.shutdown.load(Ordering::SeqCst), cycle);
            assert!(!app.ecs.world.contains_resource::<Events<ActorMoved>>());
            assert!(!app.ecs.world.contains_resource::<ActorState>());

            let frame = app.input_collector.take_frame();
            app.runtime.as_mut().unwrap().publish_input_frame(frame);
            let fixed = app.runtime.as_ref().unwrap().config().fixed_timestep;
            let stats = app.runtime.as_mut().unwrap().advance_frame(fixed + 1e-12);
            assert_eq!(stats.fixed_steps, 1);

            // Press E in Running: FixedUpdate Commands spawn a dynamic entity
            // that the same frame's PostUpdate propagation sees.
            app.input_collector.process_event(
                PlatformInputEvent::KeyPressed {
                    key: KeyCode::KeyE,
                    repeat: false,
                },
                false,
            );
            let frame = app.input_collector.take_frame();
            app.runtime.as_mut().unwrap().publish_input_frame(frame);
            let stats = app.runtime.as_mut().unwrap().advance_frame(fixed + 1e-12);
            assert_eq!(stats.fixed_steps, 1);
            {
                let runtime = app.runtime.as_mut().unwrap();
                let world = runtime.world_mut();
                let mut players = world.query_filtered::<&Transform, With<PlayerActor>>();
                let player = players.iter(world).next().copied().unwrap();
                assert!((player.translation.x - 1.2).abs() < 1e-4);
                drop(players);
                let mut dynamic =
                    world.query_filtered::<bevy_ecs::entity::Entity, With<DynamicActor>>();
                assert_eq!(dynamic.iter(world).count(), 1);
                drop(dynamic);
                let state = world.resource::<ActorState>();
                assert_eq!(state.observed_moves.len(), 2);
                assert_eq!(state.observed_moves, state.emitted);
            }
            app.input_collector.process_event(
                PlatformInputEvent::KeyReleased { key: KeyCode::KeyE },
                false,
            );
            let frame = app.input_collector.take_frame();
            app.runtime.as_mut().unwrap().publish_input_frame(frame);

            // Pause: same Runtime World, no automatic gameplay, no state change.
            app.pause_playback().expect("Pause");
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Paused);
            let frozen_time = app.runtime.as_ref().unwrap().time().clone();
            let frozen = app
                .runtime
                .as_mut()
                .unwrap()
                .advance_frame(fixed * 3.0 + 1e-9);
            assert_eq!(frozen, RuntimeFrameStats::default());
            assert_eq!(app.runtime.as_ref().unwrap().time(), &frozen_time);
            {
                let runtime = app.runtime.as_ref().unwrap();
                let state = runtime.world().resource::<ActorState>();
                assert_eq!(state.frame_updates, 2);
                assert_eq!(state.observed_moves.len(), 2);
            }

            // Paused Space press/release must not become a gameplay edge.
            app.input_collector.process_event(
                PlatformInputEvent::KeyPressed {
                    key: KeyCode::Space,
                    repeat: false,
                },
                false,
            );
            let frame = app.input_collector.take_frame();
            app.runtime.as_mut().unwrap().publish_input_frame(frame);
            app.input_collector.process_event(
                PlatformInputEvent::KeyReleased {
                    key: KeyCode::Space,
                },
                false,
            );
            let frame = app.input_collector.take_frame();
            app.runtime.as_mut().unwrap().publish_input_frame(frame);

            // Step: exactly one fixed tick + PostUpdate, no Update, stays Paused.
            app.step_playback().expect("Step");
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Paused);
            {
                let runtime = app.runtime.as_mut().unwrap();
                let world = runtime.world_mut();
                let mut players = world.query_filtered::<&Transform, With<PlayerActor>>();
                let player = players.iter(world).next().copied().unwrap();
                assert!((player.translation.x - 1.3).abs() < 1e-4);
                drop(players);
                let state = world.resource::<ActorState>();
                assert_eq!(state.frame_updates, 2, "Step never runs variable Update");
                assert_eq!(state.press_edges, 0);
                assert_eq!(state.release_edges, 0);
                assert_eq!(state.observed_moves.len(), 3);
                assert_eq!(runtime.time().fixed_tick, 3);
            }

            // Resume: same World and entity IDs, no Startup rerun, no paused burst.
            app.resume_playback().expect("Resume");
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Running);
            assert_eq!(counters.startup.load(Ordering::SeqCst), cycle + 1);
            let stats = app.runtime.as_mut().unwrap().advance_frame(fixed + 1e-12);
            assert_eq!(stats.fixed_steps, 1);
            {
                let runtime = app.runtime.as_mut().unwrap();
                let world = runtime.world_mut();
                let mut players = world.query_filtered::<&Transform, With<PlayerActor>>();
                let player = players.iter(world).next().copied().unwrap();
                assert!((player.translation.x - 1.4).abs() < 1e-4);
                drop(players);
                let state = world.resource::<ActorState>();
                assert_eq!(state.press_edges, 0);
                assert_eq!(state.release_edges, 0);
                assert_eq!(state.observed_moves.len(), 4);
            }

            // Spawn another dynamic entity before Stop so Stop destroys a
            // Runtime World that currently holds dynamic entities.
            app.input_collector.process_event(
                PlatformInputEvent::KeyPressed {
                    key: KeyCode::KeyE,
                    repeat: false,
                },
                false,
            );
            let frame = app.input_collector.take_frame();
            app.runtime.as_mut().unwrap().publish_input_frame(frame);
            app.runtime.as_mut().unwrap().advance_frame(fixed + 1e-12);
            {
                let runtime = app.runtime.as_mut().unwrap();
                let world = runtime.world_mut();
                let mut dynamic =
                    world.query_filtered::<bevy_ecs::entity::Entity, With<DynamicActor>>();
                assert_eq!(dynamic.iter(world).count(), 2);
                drop(dynamic);
                let state = world.resource::<ActorState>();
                assert_eq!(state.observed_moves.len(), 5);
            }

            assert_eq!(app.stop_playback(), RuntimeStopOutcome::Stopped);
            assert_eq!(app.runtime_state(), RuntimeLifecycleState::Stopped);
            assert!(app.runtime.is_none());
            assert_eq!(counters.shutdown.load(Ordering::SeqCst), cycle + 1);
            assert!(!app.ecs.world.contains_resource::<Events<ActorMoved>>());
            assert_eq!(
                app.ecs
                    .world
                    .query::<bevy_ecs::entity::Entity>()
                    .iter(&app.ecs.world)
                    .count(),
                editor_count
            );
            assert_eq!(p69_sorted_ids(&mut app.ecs.world), editor_ids_before);
            let (scene_after, ids_after) =
                Editor::serialize_live_scene(&mut app.ecs.world).unwrap();
            assert_eq!(scene_after, scene_before);
            assert_eq!(ids_after, ids_before);

            // Release physical keys and drop collector transients for a clean
            // next cycle.
            for key in [KeyCode::KeyD, KeyCode::KeyE, KeyCode::KeyQ] {
                app.input_collector
                    .process_event(PlatformInputEvent::KeyReleased { key }, false);
            }
            let _ = app.input_collector.take_frame();
            app.input_collector.sync_gameplay_held_only();
        }

        assert_eq!(counters.startup.load(Ordering::SeqCst), 10);
        assert_eq!(counters.shutdown.load(Ordering::SeqCst), 10);
        assert_eq!(
            app.ecs
                .world
                .query_filtered::<bevy_ecs::entity::Entity, With<PlayerActor>>()
                .iter(&app.ecs.world)
                .count(),
            0
        );
        assert_eq!(
            app.ecs
                .world
                .query_filtered::<bevy_ecs::entity::Entity, With<DynamicActor>>()
                .iter(&app.ecs.world)
                .count(),
            0
        );
    }
}
