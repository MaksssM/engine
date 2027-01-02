//! P6.3/P6.4 gameplay runtime lifecycle: owns a fresh Runtime World and its
//! per-frame execution loop.
//!
//! `GameplayRuntime` owns the Runtime World, fresh native schedules built from
//! the P6.2 registration recipe, runtime time, and lifecycle metadata. It never
//! owns or mutates the Editor World: Play builds it from an in-memory `Scene`
//! snapshot and Stop runs `Shutdown` once, then drops the whole runtime.
//! P6.4 adds the fixed-timestep frame loop and Pause/Resume/Step controls.

use crate::core::resources::PersistentIdRegistry;
use crate::runtime::input::PendingInputEdges;
use crate::runtime::{
    FixedInput, GameplayRuntimeConfig, InputFrame, RuntimeBuildError, RuntimeConfigError,
    RuntimeFrameStats, RuntimePhase, RuntimeRegistration, RuntimeSchedules, RuntimeTime,
};
use crate::scene::{Scene, spawn_scene_into_world};
use bevy_ecs::entity::Entity;
use bevy_ecs::event::EventRegistry;
use bevy_ecs::schedule::{ExecutorKind, ScheduleBuildError};
use bevy_ecs::world::World;
use std::fmt;
use std::time::Instant;

/// Explicit lifecycle state of the gameplay runtime.
///
/// `Stopped` is observable through `EngineApp` (no runtime object is kept);
/// `Starting` is the internal build phase inside [`GameplayRuntime::new`];
/// `Running` is returned only after every mandatory startup step succeeded;
/// `Paused` keeps the same Runtime World and schedules but stops automatic
/// frame execution until Resume or Step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RuntimeLifecycleState {
    #[default]
    Stopped,
    Starting,
    Running,
    Paused,
}

/// Why a fresh Runtime World could not be built from a Scene snapshot.
#[derive(Debug)]
pub enum RuntimeInitError {
    /// Invalid runtime loop configuration.
    Config(RuntimeConfigError),
    /// Snapshot validation or scene spawning into the fresh World failed.
    Scene(String),
    /// Native schedule build/initialization failed for the reported phase.
    Schedule(RuntimeBuildError),
    /// Native message maintenance schedule initialization failed (P6.6).
    MessageMaintenance(ScheduleBuildError),
    /// Required Runtime World resources were missing after Startup.
    NotReady(String),
}

impl fmt::Display for RuntimeInitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(error) => write!(f, "invalid runtime config: {error}"),
            Self::Scene(message) => write!(f, "scene snapshot spawn failed: {message}"),
            Self::Schedule(error) => write!(f, "{error}"),
            Self::MessageMaintenance(error) => {
                write!(
                    f,
                    "failed to initialize message maintenance schedule: {error}"
                )
            }
            Self::NotReady(message) => {
                write!(f, "runtime world not ready after Startup: {message}")
            }
        }
    }
}

impl std::error::Error for RuntimeInitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(error) => Some(error),
            Self::Schedule(error) => Some(error),
            Self::MessageMaintenance(error) => Some(error),
            _ => None,
        }
    }
}

/// Typed error for a Play request. Stop has no recoverable error path;
/// shutdown panics propagate according to native schedule semantics.
#[derive(Debug)]
pub enum RuntimePlayError {
    AlreadyRunning,
    EditorDegraded(String),
    Snapshot(String),
    Init(RuntimeInitError),
}

impl fmt::Display for RuntimePlayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyRunning => write!(f, "Play ignored: gameplay runtime is already running"),
            Self::EditorDegraded(reason) => {
                write!(f, "Play blocked: editor is degraded ({reason})")
            }
            Self::Snapshot(message) => write!(f, "Play snapshot failed: {message}"),
            Self::Init(error) => write!(f, "Play failed: {error}"),
        }
    }
}

impl std::error::Error for RuntimePlayError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Init(error) => Some(error),
            _ => None,
        }
    }
}

/// Result of a Stop request. Repeated Stop is safe and reports `AlreadyStopped`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeStopOutcome {
    Stopped,
    AlreadyStopped,
}

/// Typed error for Pause/Resume/Step commands that are invalid in the current
/// runtime lifecycle state. An invalid command never changes runtime state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeControlError {
    PauseWhileStopped,
    PauseWhilePaused,
    ResumeWhileStopped,
    ResumeWhileRunning,
    StepWhileStopped,
    StepWhileRunning,
}

impl fmt::Display for RuntimeControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PauseWhileStopped => write!(f, "Pause ignored: gameplay runtime is stopped"),
            Self::PauseWhilePaused => {
                write!(f, "Pause ignored: gameplay runtime is already paused")
            }
            Self::ResumeWhileStopped => write!(f, "Resume ignored: gameplay runtime is stopped"),
            Self::ResumeWhileRunning => {
                write!(f, "Resume ignored: gameplay runtime is already running")
            }
            Self::StepWhileStopped => write!(f, "Step ignored: gameplay runtime is stopped"),
            Self::StepWhileRunning => {
                write!(f, "Step ignored: gameplay runtime must be paused")
            }
        }
    }
}

impl std::error::Error for RuntimeControlError {}

/// Stop the active session: run Shutdown exactly once, then drop the Runtime
/// World, its schedules and its resources. Does nothing when already stopped.
pub fn stop_runtime_session(runtime: &mut Option<GameplayRuntime>) -> RuntimeStopOutcome {
    match runtime.take() {
        Some(runtime) => {
            runtime.shutdown();
            RuntimeStopOutcome::Stopped
        }
        None => RuntimeStopOutcome::AlreadyStopped,
    }
}

/// Owner of the separate Runtime World, its fresh native schedules and the
/// P6.4 fixed-timestep frame loop.
///
/// Play executes Startup once and one initial PostUpdate. Each Running frame
/// executes `FixedUpdate 0..N -> Update -> PostUpdate`; Paused stops automatic
/// frame execution without destroying the World; Step executes exactly one
/// FixedUpdate followed by PostUpdate while staying Paused. Stop runs Shutdown
/// once and drops the World, schedules and runtime time.
pub struct GameplayRuntime {
    world: World,
    schedules: RuntimeSchedules,
    config: GameplayRuntimeConfig,
    state: RuntimeLifecycleState,
    scene_entities: Vec<Entity>,
    shutdown_completed: bool,
    /// P6.5 edge latch for the next FixedUpdate batch. Owned by the runtime so
    /// it is dropped with the Runtime World at Stop.
    pending_input_edges: PendingInputEdges,
    /// P6.6: true when the shared registration recipe declares at least one
    /// native `Event` message type. The internal maintenance boundary runs
    /// exactly once per active Running frame only in that case.
    has_messages: bool,
}

impl GameplayRuntime {
    /// Build a fresh Runtime World with the default P6.4 loop configuration.
    pub fn new(
        scene: &Scene,
        registration: Option<&RuntimeRegistration>,
    ) -> Result<Self, RuntimeInitError> {
        Self::with_config(scene, registration, GameplayRuntimeConfig::default())
    }

    /// Build a fresh Runtime World from `scene`, `registration` and `config`.
    ///
    /// Sequence: validate `config`; validate/spawn the Scene into a new World
    /// with its own `PersistentIdRegistry` and clean `RuntimeTime` (inserted
    /// before Startup); build fresh schedules from the recipe; initialize all
    /// phases; run `Startup`; run one initial `PostUpdate` (built-in transform
    /// propagation); validate readiness. Any recoverable failure returns a
    /// typed error and drops the partial runtime; the Editor World is not
    /// touched by this type at all. Startup panics propagate according to
    /// native `bevy_ecs::Schedule` semantics.
    pub fn with_config(
        scene: &Scene,
        registration: Option<&RuntimeRegistration>,
        config: GameplayRuntimeConfig,
    ) -> Result<Self, RuntimeInitError> {
        Self::with_config_and_input(scene, registration, config, InputFrame::default())
    }

    /// Build a fresh Runtime World with an initial held-only input snapshot
    /// (P6.5 Play/Resume synchronization). Any edges or deltas in `input` are
    /// discarded; held state is copied into both `InputFrame` and `FixedInput`
    /// before Startup runs, so already-held devices produce no artificial
    /// just_pressed.
    pub fn with_config_and_input(
        scene: &Scene,
        registration: Option<&RuntimeRegistration>,
        config: GameplayRuntimeConfig,
        input: InputFrame,
    ) -> Result<Self, RuntimeInitError> {
        Self::with_config_and_input_executor(
            scene,
            registration,
            config,
            input,
            ExecutorKind::SingleThreaded,
        )
    }

    /// P6.7 audit-only entry: identical to [`Self::with_config_and_input`] but
    /// selects the executor kind of the fresh schedules. Production Play never
    /// calls this; it always uses `SingleThreaded` through the public
    /// constructors above.
    pub(crate) fn with_config_and_input_executor_for_audit(
        scene: &Scene,
        registration: Option<&RuntimeRegistration>,
        config: GameplayRuntimeConfig,
        input: InputFrame,
        executor: ExecutorKind,
    ) -> Result<Self, RuntimeInitError> {
        Self::with_config_and_input_executor(scene, registration, config, input, executor)
    }

    fn with_config_and_input_executor(
        scene: &Scene,
        registration: Option<&RuntimeRegistration>,
        config: GameplayRuntimeConfig,
        input: InputFrame,
        executor: ExecutorKind,
    ) -> Result<Self, RuntimeInitError> {
        config.validate().map_err(RuntimeInitError::Config)?;
        scene.validate().map_err(|error| {
            RuntimeInitError::Scene(format!("scene validation failed: {error}"))
        })?;

        let mut world = World::new();
        world.insert_resource(PersistentIdRegistry::default());
        // Clean runtime time exists before Startup so gameplay systems can
        // read it during Startup and every later phase.
        world.insert_resource(RuntimeTime::new(config.fixed_timestep));
        // P6.5: clean input resources exist before Startup. The initial frame
        // is held-only: no edges, no deltas, no inherited transitions.
        let mut input = input;
        input.clear_transients();
        world.insert_resource(FixedInput::from_held_and_edges(
            &input,
            &PendingInputEdges::default(),
        ));
        world.insert_resource(input);
        // P6.6: registered native message buffers (`Events<T>` + EventRegistry)
        // exist before Startup, so Startup systems can send messages. This is
        // the Runtime World only: the Editor World never receives them.
        if let Some(registration) = registration {
            registration.install_messages(&mut world);
        }
        let has_messages = registration.is_some_and(RuntimeRegistration::has_messages);
        let scene_entities =
            spawn_scene_into_world(scene, &mut world).map_err(RuntimeInitError::Scene)?;

        let mut schedules = RuntimeSchedules::from_registration(registration);
        schedules.set_executor_kind_for_audit(executor);
        schedules
            .initialize(&mut world)
            .map_err(RuntimeInitError::Schedule)?;
        schedules
            .initialize_message_maintenance(&mut world)
            .map_err(RuntimeInitError::MessageMaintenance)?;

        // Startup runs once at Play; native panics/kernel failures propagate.
        schedules.run_phase(RuntimePhase::Startup, &mut world);

        // Initial PostUpdate establishes GlobalTransform before first
        // extraction (P6.3 guarantee). Runtime time is not advanced by it.
        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);

        if let Err(error) = validate_runtime_ready(&world, has_messages) {
            // Startup already ran; give Shutdown one chance to release
            // startup-owned resources before the partial runtime is dropped.
            schedules.run_phase(RuntimePhase::Shutdown, &mut world);
            return Err(RuntimeInitError::NotReady(error));
        }

        Ok(Self {
            world,
            schedules,
            config,
            state: RuntimeLifecycleState::Running,
            scene_entities,
            shutdown_completed: false,
            pending_input_edges: PendingInputEdges::default(),
            has_messages,
        })
    }

    pub fn state(&self) -> RuntimeLifecycleState {
        self.state
    }

    pub fn config(&self) -> GameplayRuntimeConfig {
        self.config
    }

    /// Read-only access to the Runtime World's `RuntimeTime` resource.
    pub fn time(&self) -> &RuntimeTime {
        self.world
            .get_resource::<RuntimeTime>()
            .expect("RuntimeTime must exist in an active Runtime World")
    }

    pub fn world(&self) -> &World {
        &self.world
    }

    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    pub fn schedules(&self) -> &RuntimeSchedules {
        &self.schedules
    }

    /// Entities spawned from the Scene snapshot (before Startup ran).
    pub fn scene_entities(&self) -> &[Entity] {
        &self.scene_entities
    }

    /// Advance one automatic runtime frame in Running state.
    ///
    /// `raw_delta_seconds` is the single frame delta from the application
    /// clock. It is clamped to `max_frame_delta`; the clamped delta is added
    /// to the accumulator and elapsed time. FixedUpdate runs 0..N times up to
    /// `max_fixed_steps_per_frame`; excess whole fixed steps are discarded and
    /// accounted in `dropped_time`. Update runs once, then PostUpdate runs
    /// once (including built-in transform propagation). In Paused or Stopped
    /// state this is a no-op returning zero stats: no World state, time, frame
    /// number or schedules are touched.
    pub fn advance_frame(&mut self, raw_delta_seconds: f64) -> RuntimeFrameStats {
        if self.state != RuntimeLifecycleState::Running {
            return RuntimeFrameStats::default();
        }
        // P6.6 message update boundary: exactly once per active Running frame,
        // before any gameplay phase, including frames with zero fixed ticks.
        // It is never called inside the FixedUpdate catch-up loop.
        if self.has_messages {
            self.schedules.run_message_maintenance(&mut self.world);
        }
        let fixed = self.config.fixed_timestep;
        let raw = if raw_delta_seconds.is_finite() && raw_delta_seconds > 0.0 {
            raw_delta_seconds
        } else {
            0.0
        };
        let clamped = raw.min(self.config.max_frame_delta);
        let frame_clamped_time = raw - clamped;
        let mut steps = 0u32;

        {
            let mut time = self
                .world
                .get_resource_mut::<RuntimeTime>()
                .expect("RuntimeTime must exist in an active Runtime World");
            time.raw_frame_delta = raw;
            time.clamped_frame_delta = clamped;
            time.fixed_timestep = fixed;
            time.fixed_steps_this_frame = 0;
            time.clamped_time += frame_clamped_time;
            time.frame_number = time.frame_number.saturating_add(1);
            time.elapsed += clamped;
            time.accumulator += clamped;
        }

        let fixed_started = Instant::now();
        loop {
            let accumulator = self
                .world
                .get_resource::<RuntimeTime>()
                .expect("RuntimeTime must exist in an active Runtime World")
                .accumulator;
            if accumulator < fixed || steps >= self.config.max_fixed_steps_per_frame {
                break;
            }
            {
                let mut time = self
                    .world
                    .get_resource_mut::<RuntimeTime>()
                    .expect("RuntimeTime must exist in an active Runtime World");
                time.fixed_tick = time.fixed_tick.saturating_add(1);
                time.fixed_elapsed = time.fixed_tick as f64 * fixed;
                time.fixed_steps_this_frame = steps + 1;
            }
            // P6.5: every tick in the batch sees the same latched edges and
            // the current physically held state.
            self.update_fixed_input();
            self.schedules
                .run_phase(RuntimePhase::FixedUpdate, &mut self.world);
            {
                let mut time = self
                    .world
                    .get_resource_mut::<RuntimeTime>()
                    .expect("RuntimeTime must exist in an active Runtime World");
                time.accumulator -= fixed;
            }
            steps += 1;
        }
        if steps > 0 {
            // The complete batch finished: consume the pending edges and clear
            // the published FixedInput edges, keeping held state.
            self.pending_input_edges.clear();
            self.clear_fixed_input_edges();
        }
        let fixed_ms = fixed_started.elapsed().as_secs_f64() * 1000.0;

        // Catch-up limit reached: discard whole fixed steps still queued in the
        // accumulator, keep the fractional remainder (< fixed_timestep), and
        // account the discarded whole steps separately from clamped time.
        let frame_dropped_time = {
            let mut time = self
                .world
                .get_resource_mut::<RuntimeTime>()
                .expect("RuntimeTime must exist in an active Runtime World");
            let mut dropped = 0.0;
            if time.accumulator >= fixed {
                let mut excess_steps = (time.accumulator / fixed).floor();
                if excess_steps < 1.0 {
                    excess_steps = 1.0;
                }
                let mut excess = excess_steps * fixed;
                time.accumulator = (time.accumulator - excess).max(0.0);
                while time.accumulator >= fixed {
                    time.accumulator = (time.accumulator - fixed).max(0.0);
                    // Rounding kept an extra whole step: account it too.
                    excess += fixed;
                }
                time.dropped_time += excess;
                dropped = excess;
            }
            time.fixed_steps_this_frame = steps;
            dropped
        };

        let update_started = Instant::now();
        self.schedules
            .run_phase(RuntimePhase::Update, &mut self.world);
        let update_ms = update_started.elapsed().as_secs_f64() * 1000.0;
        let post_started = Instant::now();
        self.schedules
            .run_phase(RuntimePhase::PostUpdate, &mut self.world);
        let post_ms = post_started.elapsed().as_secs_f64() * 1000.0;

        {
            let mut time = self
                .world
                .get_resource_mut::<RuntimeTime>()
                .expect("RuntimeTime must exist in an active Runtime World");
            let remaining = time.accumulator.max(0.0);
            let mut alpha = remaining / fixed;
            if !alpha.is_finite() || alpha < 0.0 {
                alpha = 0.0;
            }
            if alpha >= 1.0 {
                // Defensive only: accumulator is kept strictly below fixed.
                alpha = 1.0 - f64::EPSILON;
            }
            time.interpolation_alpha = alpha;
            time.fixed_steps_this_frame = steps;
        }

        RuntimeFrameStats {
            fixed_steps: steps,
            clamped_time_this_frame: frame_clamped_time,
            dropped_time_this_frame: frame_dropped_time,
            fixed_ms,
            update_ms,
            post_ms,
        }
    }

    /// Pause automatic frame execution. Valid only from Running; invalid
    /// transitions return a typed error and change nothing.
    pub fn pause(&mut self) -> Result<(), RuntimeControlError> {
        match self.state {
            RuntimeLifecycleState::Running => {
                self.state = RuntimeLifecycleState::Paused;
                // P6.5: paused input must never replay on Resume/Step.
                self.discard_input_transients();
                Ok(())
            }
            RuntimeLifecycleState::Paused => Err(RuntimeControlError::PauseWhilePaused),
            RuntimeLifecycleState::Stopped | RuntimeLifecycleState::Starting => {
                Err(RuntimeControlError::PauseWhileStopped)
            }
        }
    }

    /// Resume the same Runtime World and schedules. Valid only from Paused;
    /// Startup is not rerun, state is not reset, and paused time is never
    /// added to elapsed/accumulator. The fractional accumulator remainder and
    /// interpolation alpha are preserved across Pause/Resume.
    pub fn resume(&mut self) -> Result<(), RuntimeControlError> {
        match self.state {
            RuntimeLifecycleState::Paused => {
                self.state = RuntimeLifecycleState::Running;
                // P6.5: drop paused edges; held state is synchronized by the
                // app from the platform collector before the next frame.
                self.discard_input_transients();
                Ok(())
            }
            RuntimeLifecycleState::Running => Err(RuntimeControlError::ResumeWhileRunning),
            RuntimeLifecycleState::Stopped | RuntimeLifecycleState::Starting => {
                Err(RuntimeControlError::ResumeWhileStopped)
            }
        }
    }

    /// Execute exactly one FixedUpdate tick followed by PostUpdate while
    /// staying Paused. Valid only from Paused. Adds no real frame delta, does
    /// not run variable Update, does not change accumulator/elapsed, does not
    /// duplicate deferred Step requests and does not clear Pause. Each call
    /// advances `fixed_tick`/`fixed_elapsed` by exactly one fixed step.
    pub fn step(&mut self) -> Result<RuntimeFrameStats, RuntimeControlError> {
        match self.state {
            RuntimeLifecycleState::Paused => {}
            RuntimeLifecycleState::Running => return Err(RuntimeControlError::StepWhileRunning),
            RuntimeLifecycleState::Stopped | RuntimeLifecycleState::Starting => {
                return Err(RuntimeControlError::StepWhileStopped);
            }
        }
        let fixed = self.config.fixed_timestep;
        {
            let mut time = self
                .world
                .get_resource_mut::<RuntimeTime>()
                .expect("RuntimeTime must exist in an active Runtime World");
            time.raw_frame_delta = 0.0;
            time.clamped_frame_delta = 0.0;
            time.fixed_timestep = fixed;
            time.frame_number = time.frame_number.saturating_add(1);
            time.fixed_tick = time.fixed_tick.saturating_add(1);
            time.fixed_elapsed = time.fixed_tick as f64 * fixed;
            time.fixed_steps_this_frame = 1;
        }
        // Step publishes the same held state and any still-pending edges to
        // its single FixedUpdate, then consumes them after the batch.
        self.update_fixed_input();
        let fixed_started = Instant::now();
        self.schedules
            .run_phase(RuntimePhase::FixedUpdate, &mut self.world);
        let fixed_ms = fixed_started.elapsed().as_secs_f64() * 1000.0;
        self.pending_input_edges.clear();
        self.clear_fixed_input_edges();
        let post_started = Instant::now();
        self.schedules
            .run_phase(RuntimePhase::PostUpdate, &mut self.world);
        let post_ms = post_started.elapsed().as_secs_f64() * 1000.0;
        Ok(RuntimeFrameStats {
            fixed_steps: 1,
            clamped_time_this_frame: 0.0,
            dropped_time_this_frame: 0.0,
            fixed_ms,
            update_ms: 0.0,
            post_ms,
        })
    }

    /// Run Shutdown once, release the World/schedules/resources, and finish
    /// in `Stopped`. Consumes `self` so a second shutdown cannot run. Stop is
    /// valid from Running and Paused alike.
    pub fn shutdown(mut self) {
        if self.shutdown_completed {
            return;
        }
        self.schedules
            .run_phase(RuntimePhase::Shutdown, &mut self.world);
        self.shutdown_completed = true;
        self.state = RuntimeLifecycleState::Stopped;
        // Dropping `self` destroys the Runtime World, schedules and resources.
    }

    /// Publish the current application-frame input snapshot (P6.5).
    ///
    /// In Running, the frame replaces `InputFrame` and its edges are OR-added
    /// to the pending latch for the next FixedUpdate batch. In Paused (and any
    /// non-Running state) edges/deltas are discarded, held state is synchronized
    /// and the pending latch stays empty, so paused input cannot replay.
    pub fn publish_input_frame(&mut self, mut frame: InputFrame) {
        if self.state == RuntimeLifecycleState::Running {
            self.pending_input_edges.or_frame(&frame);
            self.world.insert_resource(frame);
        } else {
            frame.clear_transients();
            self.pending_input_edges.clear();
            let fixed = FixedInput::from_held_and_edges(&frame, &PendingInputEdges::default());
            self.world.insert_resource(frame);
            self.world.insert_resource(fixed);
        }
    }

    /// Read-only access to the Runtime World's `InputFrame` resource.
    pub fn input_frame(&self) -> &InputFrame {
        self.world
            .get_resource::<InputFrame>()
            .expect("InputFrame must exist in an active Runtime World")
    }

    /// Read-only access to the Runtime World's `FixedInput` resource.
    pub fn fixed_input(&self) -> &FixedInput {
        self.world
            .get_resource::<FixedInput>()
            .expect("FixedInput must exist in an active Runtime World")
    }

    fn update_fixed_input(&mut self) {
        let fixed = {
            let frame = self
                .world
                .get_resource::<InputFrame>()
                .expect("InputFrame must exist in an active Runtime World");
            FixedInput::from_held_and_edges(frame, &self.pending_input_edges)
        };
        self.world.insert_resource(fixed);
    }

    fn clear_fixed_input_edges(&mut self) {
        if let Some(mut fixed) = self.world.get_resource_mut::<FixedInput>() {
            fixed.clear_edges();
        }
    }

    fn discard_input_transients(&mut self) {
        self.pending_input_edges.clear();
        let mut frame = self
            .world
            .get_resource::<InputFrame>()
            .cloned()
            .unwrap_or_default();
        frame.clear_transients();
        let fixed = FixedInput::from_held_and_edges(&frame, &PendingInputEdges::default());
        self.world.insert_resource(frame);
        self.world.insert_resource(fixed);
    }

    /// Minimal explicit test-only phase runner.
    #[cfg(test)]
    pub(crate) fn run_phase_for_test(&mut self, phase: RuntimePhase) {
        self.schedules.run_phase(phase, &mut self.world);
    }
}

fn validate_runtime_ready(world: &World, has_messages: bool) -> Result<(), String> {
    if !world.contains_resource::<PersistentIdRegistry>() {
        return Err("PersistentIdRegistry resource is missing".into());
    }
    if !world.contains_resource::<RuntimeTime>() {
        return Err("RuntimeTime resource is missing".into());
    }
    if !world.contains_resource::<InputFrame>() {
        return Err("InputFrame resource is missing".into());
    }
    if !world.contains_resource::<FixedInput>() {
        return Err("FixedInput resource is missing".into());
    }
    if has_messages && !world.contains_resource::<EventRegistry>() {
        return Err("EventRegistry resource is missing for registered messages".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera3D;
    use crate::camera::CameraController;
    use crate::core::components::{
        FolderGroup, Light, LightKind, Locked, MeshFilter, MeshRenderer, Visible,
    };
    use crate::core::resources::{EngineMode, PersistentIdRegistry};
    use crate::core::uid::Uid;
    use crate::ecs::Name;
    use crate::editor::Editor;
    use crate::runtime::TransformPhase;
    use crate::scene::{Scene, SceneEntity, SerializedComponents};
    use crate::transform::{GlobalTransform, Parent, Transform};
    use bevy_ecs::entity::Entity;
    use bevy_ecs::event::{EventReader, EventWriter, Events};
    use bevy_ecs::query::{With, Without};
    use bevy_ecs::resource::Resource;
    use bevy_ecs::schedule::{IntoScheduleConfigs, ScheduleBuildError, SystemSet};
    use bevy_ecs::system::{Commands, Query, Res, ResMut};
    use bevy_ecs::world::World;
    use glam::Vec3;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Resource)]
    struct StartupMarker(u32);

    fn scene_index(scene: &Scene, name: &str) -> usize {
        scene
            .entities
            .iter()
            .position(|entity| entity.name == name)
            .unwrap_or_else(|| panic!("scene has no entity named {name}"))
    }

    fn runtime_entity_by_name(world: &mut World, name: &str) -> Entity {
        let mut query = world.query::<(Entity, &Name)>();
        query
            .iter(world)
            .find(|(_, entity_name)| entity_name.0 == name)
            .map(|(entity, _)| entity)
            .unwrap_or_else(|| panic!("runtime world has no entity named {name}"))
    }

    fn p63_sample_scene() -> Scene {
        let mut scene = Scene::new();
        let root = scene.add_entity("root", Vec3::new(10.0, 0.0, 0.0), None);
        scene.entities[root].components = SerializedComponents {
            mesh_filter: Some(MeshFilter {
                mesh_path: "builtin/cube".into(),
            }),
            mesh_renderer: Some(MeshRenderer {
                material_path: "builtin/red".into(),
                cast_shadows: false,
                receive_shadows: true,
            }),
            camera: Some(Camera3D {
                fov: 1.25,
                near: 0.2,
                far: 50.0,
            }),
            ..Default::default()
        };
        let child = scene.add_entity("child", Vec3::new(2.0, 0.0, 0.0), Some(root));
        scene.entities[child].locked = true;
        scene.entities[child].folder = Some("Group".into());
        let sun = scene.add_entity("sun", Vec3::new(0.0, 5.0, 0.0), None);
        scene.entities[sun].components.light = Some(Light {
            kind: LightKind::Directional,
            color: [1.0, 0.9, 0.8],
            intensity: 2.0,
            range: 20.0,
            cast_shadows: true,
        });
        scene
    }

    #[test]
    fn startup_shutdown_run_once_per_session_with_fresh_world_and_no_gameplay_loop() {
        let startup_count = Arc::new(AtomicUsize::new(0));
        let shutdown_count = Arc::new(AtomicUsize::new(0));
        let fixed_count = Arc::new(AtomicUsize::new(0));
        let update_count = Arc::new(AtomicUsize::new(0));
        let post_count = Arc::new(AtomicUsize::new(0));

        let startup_for_recipe = startup_count.clone();
        let shutdown_for_recipe = shutdown_count.clone();
        let fixed_for_recipe = fixed_count.clone();
        let update_for_recipe = update_count.clone();
        let post_for_recipe = post_count.clone();
        let registration = RuntimeRegistration::new(move |schedules| {
            let startup = startup_for_recipe.clone();
            schedules.add_systems(RuntimePhase::Startup, move |mut commands: Commands| {
                startup.fetch_add(1, Ordering::SeqCst);
                commands.insert_resource(StartupMarker(1));
            });
            let shutdown = shutdown_for_recipe.clone();
            schedules.add_systems(RuntimePhase::Shutdown, move || {
                shutdown.fetch_add(1, Ordering::SeqCst);
            });
            let fixed = fixed_for_recipe.clone();
            schedules.add_systems(RuntimePhase::FixedUpdate, move || {
                fixed.fetch_add(1, Ordering::SeqCst);
            });
            let update = update_for_recipe.clone();
            schedules.add_systems(RuntimePhase::Update, move || {
                update.fetch_add(1, Ordering::SeqCst);
            });
            let post = post_for_recipe.clone();
            schedules.add_systems(RuntimePhase::PostUpdate, move || {
                post.fetch_add(1, Ordering::SeqCst);
            });
        });

        let scene = p63_sample_scene();
        for cycle in 0..10 {
            let mut runtime = match GameplayRuntime::new(&scene, Some(&registration)) {
                Ok(runtime) => runtime,
                Err(error) => panic!("cycle {cycle} failed to start: {error}"),
            };
            assert_eq!(runtime.state(), RuntimeLifecycleState::Running);
            assert_eq!(startup_count.load(Ordering::SeqCst), cycle + 1);
            assert_eq!(shutdown_count.load(Ordering::SeqCst), cycle);
            assert_eq!(fixed_count.load(Ordering::SeqCst), 0);
            assert_eq!(update_count.load(Ordering::SeqCst), 0);
            assert_eq!(post_count.load(Ordering::SeqCst), cycle + 1);
            assert_eq!(runtime.scene_entities().len(), 3);
            assert!(
                runtime
                    .schedules()
                    .system_infos()
                    .iter()
                    .any(|(name, phase)| name.contains("propagate_transforms")
                        && phase == "PostUpdate")
            );

            let root = runtime.scene_entities()[0];
            let child = runtime.scene_entities()[1];
            {
                let world = runtime.world_mut();
                assert_eq!(
                    world.get_resource::<StartupMarker>().map(|marker| marker.0),
                    Some(1),
                    "each Play must start with a fresh Runtime World resource state"
                );
                assert!(
                    !world.contains_resource::<EngineMode>(),
                    "Runtime World must not carry the Editor World EngineMode"
                );
                let child_global = world
                    .get::<GlobalTransform>(child)
                    .expect("initial PostUpdate must propagate GlobalTransform");
                assert!((child_global.0.w_axis.x - 12.0).abs() < 1e-5);

                // Mutate the runtime world heavily: none of it may survive
                // into the next Play session.
                world.resource_mut::<StartupMarker>().0 = 99;
                world.get_mut::<Transform>(root).unwrap().translation = Vec3::new(-50.0, 0.0, 0.0);
                world.spawn((Name("runtime_only".into()), Transform::default()));
                world.despawn(child);
            }

            let mut slot = Some(runtime);
            assert_eq!(stop_runtime_session(&mut slot), RuntimeStopOutcome::Stopped);
            assert_eq!(shutdown_count.load(Ordering::SeqCst), cycle + 1);
            assert!(slot.is_none(), "Stop must destroy the Runtime World");
            assert_eq!(
                stop_runtime_session(&mut slot),
                RuntimeStopOutcome::AlreadyStopped
            );
            assert_eq!(
                shutdown_count.load(Ordering::SeqCst),
                cycle + 1,
                "repeated Stop must not run Shutdown again"
            );
        }

        // The next session starts from a clean World: original scene entities
        // and Startup resource only, no runtime mutations from earlier Plays.
        let mut runtime = match GameplayRuntime::new(&scene, Some(&registration)) {
            Ok(runtime) => runtime,
            Err(error) => panic!("fresh session failed: {error}"),
        };
        let root = runtime.scene_entities()[0];
        {
            let world = runtime.world_mut();
            let mut names_query = world.query::<&Name>();
            let mut names: Vec<String> =
                names_query.iter(world).map(|name| name.0.clone()).collect();
            names.sort();
            assert_eq!(names, vec!["child", "root", "sun"]);
            assert_eq!(world.resource::<StartupMarker>().0, 1);
            assert!(
                (world.get::<Transform>(root).unwrap().translation - Vec3::new(10.0, 0.0, 0.0))
                    .length()
                    < 1e-6
            );
        }
        runtime.shutdown();
        assert_eq!(shutdown_count.load(Ordering::SeqCst), 11);
    }

    #[test]
    fn runtime_is_isolated_from_editor_world_and_snapshot_carries_unsaved_changes() {
        let scene = p63_sample_scene();
        let mut editor_world = World::new();
        editor_world.insert_resource(PersistentIdRegistry::default());
        editor_world.insert_resource(EngineMode::Editor);
        let editor_entities = spawn_scene_into_world(&scene, &mut editor_world)
            .expect("sample scene spawns in Editor World");
        assert_eq!(editor_entities.len(), 3);

        // Unsaved edits in memory: moved root/child transforms, no file I/O.
        editor_world
            .get_mut::<Transform>(editor_entities[0])
            .unwrap()
            .translation = Vec3::new(20.0, 1.0, 0.0);
        editor_world
            .get_mut::<Transform>(editor_entities[1])
            .unwrap()
            .translation = Vec3::new(3.0, 0.0, 0.0);
        // Editor-only camera: must stay in the Editor World and out of snapshots.
        let editor_camera = editor_world
            .spawn((
                Transform::from_translation(Vec3::new(0.0, 3.0, 6.0)),
                Camera3D::default(),
                CameraController::default(),
            ))
            .id();

        let (before_scene, before_ids) =
            Editor::serialize_live_scene(&mut editor_world).expect("snapshot must render");
        assert_eq!(before_scene.entities.len(), 3);
        let mut snapshot_names: Vec<&str> = before_scene
            .entities
            .iter()
            .map(|entity| entity.name.as_str())
            .collect();
        snapshot_names.sort();
        assert_eq!(
            snapshot_names,
            vec!["child", "root", "sun"],
            "editor camera must be excluded from the snapshot"
        );
        let root_idx = scene_index(&before_scene, "root");
        let child_idx = scene_index(&before_scene, "child");
        let sun_idx = scene_index(&before_scene, "sun");
        assert_eq!(
            before_scene.entities[root_idx].translation,
            [20.0, 1.0, 0.0]
        );
        assert_eq!(
            before_scene.entities[child_idx].translation,
            [3.0, 0.0, 0.0]
        );
        assert_eq!(before_scene.entities[child_idx].parent, Some(root_idx));
        assert_eq!(
            before_scene.entities[child_idx].folder.as_deref(),
            Some("Group")
        );
        assert!(before_scene.entities[child_idx].locked);
        assert_eq!(
            before_scene.entities[root_idx]
                .components
                .mesh_filter
                .as_ref()
                .unwrap()
                .mesh_path,
            "builtin/cube"
        );
        assert_eq!(
            before_scene.entities[root_idx]
                .components
                .mesh_renderer
                .as_ref()
                .unwrap()
                .material_path,
            "builtin/red"
        );
        assert_eq!(
            before_scene.entities[root_idx]
                .components
                .camera
                .unwrap()
                .fov,
            1.25
        );
        assert_eq!(
            before_scene.entities[sun_idx]
                .components
                .light
                .unwrap()
                .intensity,
            2.0
        );

        let editor_count_before = editor_world.query::<Entity>().iter(&editor_world).count();
        let mut runtime = None;
        crate::app::start_runtime_session(&mut runtime, &mut editor_world, None, None)
            .expect("Play must start from the Editor World snapshot");
        {
            let runtime = runtime.as_mut().unwrap();
            assert_eq!(runtime.scene_entities().len(), 3);
            let world = runtime.world_mut();
            assert!(!world.contains_resource::<EngineMode>());
            let root = runtime_entity_by_name(world, "root");
            let child = runtime_entity_by_name(world, "child");
            let sun = runtime_entity_by_name(world, "sun");
            assert_eq!(
                world.get::<Transform>(root).unwrap().translation,
                Vec3::new(20.0, 1.0, 0.0),
                "snapshot must carry unsaved Editor World changes"
            );
            assert_eq!(world.get::<Parent>(child).unwrap().0, root);
            assert_eq!(world.get::<Visible>(root).copied(), Some(Visible(true)));
            assert_eq!(world.get::<Locked>(child).copied(), Some(Locked(true)));
            assert_eq!(world.get::<FolderGroup>(child).unwrap().0, "Group");
            assert_eq!(
                world.get::<MeshFilter>(root).unwrap().mesh_path,
                "builtin/cube"
            );
            assert_eq!(
                world.get::<MeshRenderer>(root).unwrap().material_path,
                "builtin/red"
            );
            assert_eq!(world.get::<Camera3D>(root).unwrap().fov, 1.25);
            assert_eq!(world.get::<Light>(sun).unwrap().intensity, 2.0);
            assert_eq!(
                world.query::<&CameraController>().iter(world).count(),
                0,
                "editor camera must never be copied into the Runtime World"
            );
            let child_global = world
                .get::<GlobalTransform>(child)
                .expect("initial PostUpdate must propagate transforms before extraction")
                .0;
            assert!(
                (child_global.w_axis.x - 23.0).abs() < 1e-5,
                "child world transform must include the moved parent"
            );
            let root_uid = *world.get::<Uid>(root).unwrap();
            assert_eq!(
                world.resource::<PersistentIdRegistry>().resolve(root_uid),
                Some(root),
                "Runtime World uses its own PersistentIdRegistry"
            );
            let editor_uid = *editor_world.get::<Uid>(editor_entities[0]).unwrap();
            assert_eq!(editor_uid, root_uid);
            assert_eq!(
                editor_world
                    .resource::<PersistentIdRegistry>()
                    .resolve(editor_uid),
                Some(editor_entities[0])
            );
        }

        // Mutate the Runtime World: spawn, despawn, move, change resources.
        {
            let runtime = runtime.as_mut().unwrap();
            let world = runtime.world_mut();
            let root = runtime_entity_by_name(world, "root");
            let child = runtime_entity_by_name(world, "child");
            world.get_mut::<Transform>(root).unwrap().translation = Vec3::new(-5.0, 0.0, 0.0);
            world.spawn((Name("runtime_only".into()), Transform::default()));
            world.despawn(child);
        }

        // Editor World is byte-for-byte unchanged by Play and runtime edits.
        assert_eq!(
            editor_world.query::<Entity>().iter(&editor_world).count(),
            editor_count_before
        );
        assert_eq!(
            editor_world
                .get::<Transform>(editor_entities[0])
                .unwrap()
                .translation,
            Vec3::new(20.0, 1.0, 0.0)
        );
        assert!(editor_world.get::<Transform>(editor_entities[1]).is_some());
        assert!(editor_world.get::<Transform>(editor_entities[2]).is_some());
        assert!(
            editor_world
                .get::<CameraController>(editor_camera)
                .is_some()
        );
        assert_eq!(editor_world.resource::<EngineMode>(), &EngineMode::Editor);
        let (during_play_scene, during_play_ids) =
            Editor::serialize_live_scene(&mut editor_world).unwrap();
        assert_eq!(during_play_scene, before_scene);
        assert_eq!(during_play_ids, before_ids);

        assert_eq!(
            stop_runtime_session(&mut runtime),
            RuntimeStopOutcome::Stopped
        );
        assert!(runtime.is_none(), "Stop destroys the Runtime World");
        let (after_stop_scene, after_stop_ids) =
            Editor::serialize_live_scene(&mut editor_world).unwrap();
        assert_eq!(after_stop_scene, before_scene);
        assert_eq!(after_stop_ids, before_ids);
        assert!(
            editor_world
                .get::<CameraController>(editor_camera)
                .is_some()
        );
        assert_eq!(editor_world.resource::<EngineMode>(), &EngineMode::Editor);

        // A fresh Play session starts from the untouched Editor World, not
        // from the previous runtime mutations.
        crate::app::start_runtime_session(&mut runtime, &mut editor_world, None, None)
            .expect("second Play must start cleanly");
        {
            let runtime = runtime.as_mut().unwrap();
            let world = runtime.world_mut();
            let mut query = world.query::<&Name>();
            let mut names: Vec<String> = query.iter(world).map(|n| n.0.clone()).collect();
            names.sort();
            assert_eq!(names, vec!["child", "root", "sun"]);
            let root = runtime_entity_by_name(world, "root");
            let child = runtime_entity_by_name(world, "child");
            assert_eq!(
                world.get::<Transform>(root).unwrap().translation,
                Vec3::new(20.0, 1.0, 0.0)
            );
            assert!((world.get::<GlobalTransform>(child).unwrap().0.w_axis.x - 23.0).abs() < 1e-5);
        }
        assert_eq!(
            stop_runtime_session(&mut runtime),
            RuntimeStopOutcome::Stopped
        );
    }

    #[test]
    fn schedule_build_error_is_typed_and_startup_does_not_run() {
        fn a() {}
        fn b() {}
        let startup_count = Arc::new(AtomicUsize::new(0));
        let startup_for_recipe = startup_count.clone();
        let registration = RuntimeRegistration::new(move |schedules| {
            let startup = startup_for_recipe.clone();
            schedules.add_systems(RuntimePhase::Startup, move || {
                startup.fetch_add(1, Ordering::SeqCst);
            });
            schedules.add_systems(RuntimePhase::Update, (a.before(b), b.before(a)));
        });

        let error = match GameplayRuntime::new(&p63_sample_scene(), Some(&registration)) {
            Ok(_) => panic!("dependency cycle must fail Play"),
            Err(error) => error,
        };
        assert_eq!(
            startup_count.load(Ordering::SeqCst),
            0,
            "Startup must not run when schedule initialization fails"
        );
        match error {
            RuntimeInitError::Schedule(schedule_error) => {
                assert_eq!(schedule_error.phase(), RuntimePhase::Update);
                assert!(matches!(
                    schedule_error.error(),
                    ScheduleBuildError::DependencyCycle(_)
                ));
                assert!(schedule_error.to_string().contains("Update"));
                assert!(std::error::Error::source(&schedule_error).is_some());
            }
            other => panic!("expected typed Schedule error, got {other:?}"),
        }
    }

    #[test]
    fn startup_readiness_failure_returns_not_ready_and_runs_shutdown_once() {
        fn remove_registry(mut commands: Commands) {
            commands.remove_resource::<PersistentIdRegistry>();
        }
        let shutdown_count = Arc::new(AtomicUsize::new(0));
        let shutdown_for_recipe = shutdown_count.clone();
        let registration = RuntimeRegistration::new(move |schedules| {
            schedules.add_systems(RuntimePhase::Startup, remove_registry);
            let shutdown = shutdown_for_recipe.clone();
            schedules.add_systems(RuntimePhase::Shutdown, move || {
                shutdown.fetch_add(1, Ordering::SeqCst);
            });
        });

        let error = match GameplayRuntime::new(&p63_sample_scene(), Some(&registration)) {
            Ok(_) => panic!("missing readiness resource must fail Play"),
            Err(error) => error,
        };
        assert_eq!(
            shutdown_count.load(Ordering::SeqCst),
            1,
            "failed Startup must still run Shutdown once"
        );
        match error {
            RuntimeInitError::NotReady(message) => {
                assert!(message.contains("PersistentIdRegistry"), "{message}");
            }
            other => panic!("expected NotReady error, got {other:?}"),
        }
    }

    #[test]
    #[should_panic(expected = "p63 startup panic")]
    fn startup_panic_propagates_from_new() {
        let registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Startup, || panic!("p63 startup panic"));
        });
        let _ = GameplayRuntime::new(&p63_sample_scene(), Some(&registration));
    }

    #[test]
    #[should_panic(expected = "p63 shutdown panic")]
    fn shutdown_panic_propagates() {
        let registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Shutdown, || panic!("p63 shutdown panic"));
        });
        let runtime = match GameplayRuntime::new(&p63_sample_scene(), Some(&registration)) {
            Ok(runtime) => runtime,
            Err(error) => panic!("runtime failed to start: {error}"),
        };
        runtime.shutdown();
    }

    #[test]
    fn spawn_scene_into_world_rejects_invalid_scene_without_mutating_runtime_target() {
        let mut scene = p63_sample_scene();
        scene.entities[1].parent = Some(1);
        let error = match GameplayRuntime::new(&scene, None) {
            Ok(_) => panic!("self-parent scene must be rejected"),
            Err(error) => error,
        };
        assert!(
            matches!(error, RuntimeInitError::Scene(_)),
            "unexpected error: {error}"
        );
    }

    #[derive(Resource, Default)]
    struct FrameTrace {
        events: Vec<&'static str>,
        fixed_deltas: Vec<f64>,
        fixed_ticks: Vec<u64>,
        fixed_elapsed: Vec<f64>,
        update_raw: Vec<f64>,
        update_clamped: Vec<f64>,
        update_frames: Vec<u64>,
        update_steps: Vec<u32>,
    }

    fn clear_trace(runtime: &mut GameplayRuntime) {
        if let Some(mut trace) = runtime.world_mut().get_resource_mut::<FrameTrace>() {
            *trace = FrameTrace::default();
        }
    }

    fn trace_recipe(
        startup_count: Arc<AtomicUsize>,
        shutdown_count: Arc<AtomicUsize>,
        fixed_count: Arc<AtomicUsize>,
        update_count: Arc<AtomicUsize>,
        post_count: Arc<AtomicUsize>,
    ) -> RuntimeRegistration {
        RuntimeRegistration::new(move |schedules| {
            let startup = startup_count.clone();
            schedules.add_systems(RuntimePhase::Startup, move |mut commands: Commands| {
                startup.fetch_add(1, Ordering::SeqCst);
                commands.insert_resource(FrameTrace::default());
            });
            let shutdown = shutdown_count.clone();
            schedules.add_systems(RuntimePhase::Shutdown, move || {
                shutdown.fetch_add(1, Ordering::SeqCst);
            });
            let fixed = fixed_count.clone();
            schedules.add_systems(
                RuntimePhase::FixedUpdate,
                move |time: Res<RuntimeTime>, mut trace: ResMut<FrameTrace>| {
                    fixed.fetch_add(1, Ordering::SeqCst);
                    trace.events.push("fixed");
                    trace.fixed_deltas.push(time.fixed_timestep);
                    trace.fixed_ticks.push(time.fixed_tick);
                    trace.fixed_elapsed.push(time.fixed_elapsed);
                },
            );
            let update = update_count.clone();
            schedules.add_systems(
                RuntimePhase::Update,
                move |time: Res<RuntimeTime>, mut trace: ResMut<FrameTrace>| {
                    update.fetch_add(1, Ordering::SeqCst);
                    trace.events.push("update");
                    trace.update_raw.push(time.raw_frame_delta);
                    trace.update_clamped.push(time.clamped_frame_delta);
                    trace.update_frames.push(time.frame_number);
                    trace.update_steps.push(time.fixed_steps_this_frame);
                },
            );
            let post = post_count.clone();
            schedules.add_systems(
                RuntimePhase::PostUpdate,
                move |mut trace: ResMut<FrameTrace>| {
                    post.fetch_add(1, Ordering::SeqCst);
                    trace.events.push("post");
                },
            );
        })
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected:.15}, got {actual:.15} (diff {:.3e})",
            (actual - expected).abs()
        );
    }

    type TraceCounts = (
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
        RuntimeRegistration,
    );

    fn counted_trace_recipe() -> TraceCounts {
        let startup = Arc::new(AtomicUsize::new(0));
        let shutdown = Arc::new(AtomicUsize::new(0));
        let fixed = Arc::new(AtomicUsize::new(0));
        let update = Arc::new(AtomicUsize::new(0));
        let post = Arc::new(AtomicUsize::new(0));
        let registration = trace_recipe(
            startup.clone(),
            shutdown.clone(),
            fixed.clone(),
            update.clone(),
            post.clone(),
        );
        (startup, shutdown, fixed, update, post, registration)
    }

    #[test]
    fn frame_delta_below_fixed_runs_update_and_post_only() {
        let (_startup, _shutdown, fixed_count, update_count, post_count, registration) =
            counted_trace_recipe();
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        assert_eq!(post_count.load(Ordering::SeqCst), 1, "initial PostUpdate");
        post_count.store(0, Ordering::SeqCst);
        clear_trace(&mut runtime);

        let fixed = RuntimeTime::default().fixed_timestep;
        let half = fixed * 0.5;
        let stats = runtime.advance_frame(half);

        assert_eq!(stats.fixed_steps, 0);
        assert_eq!(fixed_count.load(Ordering::SeqCst), 0);
        assert_eq!(update_count.load(Ordering::SeqCst), 1);
        assert_eq!(post_count.load(Ordering::SeqCst), 1);
        {
            let trace = runtime.world().resource::<FrameTrace>();
            assert_eq!(trace.events, vec!["update", "post"]);
            assert_eq!(trace.update_raw, vec![half]);
            assert_eq!(trace.update_clamped, vec![half]);
            assert_eq!(trace.update_frames, vec![1]);
            assert_eq!(trace.update_steps, vec![0]);
        }
        let time = runtime.time();
        assert_close(time.raw_frame_delta, half, 1e-15);
        assert_close(time.clamped_frame_delta, half, 1e-15);
        assert_close(time.elapsed, half, 1e-15);
        assert_close(time.accumulator, half, 1e-15);
        assert_close(time.interpolation_alpha, 0.5, 1e-12);
        assert_close(time.fixed_elapsed, 0.0, 1e-15);
        assert_close(time.dropped_time, 0.0, 1e-15);
        assert_close(time.clamped_time, 0.0, 1e-15);
        assert_eq!(time.frame_number, 1);
        assert_eq!(time.fixed_tick, 0);
        assert_eq!(time.fixed_steps_this_frame, 0);
        assert!(time.accumulator < fixed);
        assert!((0.0..1.0).contains(&time.interpolation_alpha));
        runtime.shutdown();
    }

    #[test]
    fn frame_delta_exactly_one_fixed_runs_one_tick_then_update_then_post() {
        let (_startup, _shutdown, fixed_count, update_count, post_count, registration) =
            counted_trace_recipe();
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        post_count.store(0, Ordering::SeqCst);
        clear_trace(&mut runtime);

        let fixed = RuntimeTime::default().fixed_timestep;
        let stats = runtime.advance_frame(fixed);

        assert_eq!(stats.fixed_steps, 1);
        assert_eq!(fixed_count.load(Ordering::SeqCst), 1);
        assert_eq!(update_count.load(Ordering::SeqCst), 1);
        assert_eq!(post_count.load(Ordering::SeqCst), 1);
        {
            let trace = runtime.world().resource::<FrameTrace>();
            assert_eq!(trace.events, vec!["fixed", "update", "post"]);
            assert_eq!(trace.fixed_deltas, vec![fixed]);
            assert_eq!(trace.fixed_ticks, vec![1]);
            assert_eq!(trace.fixed_elapsed, vec![fixed]);
            assert_eq!(trace.update_raw, vec![fixed]);
            assert_eq!(trace.update_clamped, vec![fixed]);
            assert_eq!(trace.update_frames, vec![1]);
            assert_eq!(trace.update_steps, vec![1]);
        }
        let time = runtime.time();
        assert_close(time.raw_frame_delta, fixed, 1e-15);
        assert_close(time.clamped_frame_delta, fixed, 1e-15);
        assert_close(time.elapsed, fixed, 1e-15);
        assert_close(time.accumulator, 0.0, 1e-14);
        assert_close(time.interpolation_alpha, 0.0, 1e-12);
        assert_close(time.fixed_elapsed, fixed, 1e-15);
        assert_close(time.dropped_time, 0.0, 1e-15);
        assert_close(time.clamped_time, 0.0, 1e-15);
        assert_eq!(time.frame_number, 1);
        assert_eq!(time.fixed_tick, 1);
        assert_eq!(time.fixed_steps_this_frame, 1);
        assert!(time.accumulator < fixed);
        runtime.shutdown();
    }

    #[test]
    fn multiple_fixed_steps_run_before_single_update_and_post() {
        let (_startup, _shutdown, fixed_count, update_count, post_count, registration) =
            counted_trace_recipe();
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        post_count.store(0, Ordering::SeqCst);
        clear_trace(&mut runtime);

        let fixed = RuntimeTime::default().fixed_timestep;
        let delta = fixed * 3.0;
        let stats = runtime.advance_frame(delta);

        assert_eq!(stats.fixed_steps, 3);
        assert_eq!(fixed_count.load(Ordering::SeqCst), 3);
        assert_eq!(update_count.load(Ordering::SeqCst), 1);
        assert_eq!(post_count.load(Ordering::SeqCst), 1);
        {
            let trace = runtime.world().resource::<FrameTrace>();
            assert_eq!(
                trace.events,
                vec!["fixed", "fixed", "fixed", "update", "post"]
            );
            assert_eq!(trace.fixed_ticks, vec![1, 2, 3]);
            assert_eq!(trace.fixed_deltas, vec![fixed, fixed, fixed]);
            assert_eq!(trace.fixed_elapsed, vec![fixed, 2.0 * fixed, 3.0 * fixed]);
            assert_eq!(trace.update_frames, vec![1]);
            assert_eq!(trace.update_steps, vec![3]);
            assert_close(trace.update_clamped[0], delta, 1e-15);
        }
        let time = runtime.time();
        assert_close(time.elapsed, delta, 1e-15);
        assert_close(time.fixed_elapsed, 3.0 * fixed, 1e-15);
        assert_eq!(time.fixed_tick, 3);
        assert_eq!(time.fixed_steps_this_frame, 3);
        assert_eq!(time.frame_number, 1);
        assert!(time.accumulator < fixed);
        assert_eq!(time.interpolation_alpha, time.accumulator / fixed);
        runtime.shutdown();
    }

    #[test]
    fn fractional_accumulator_carries_across_frames_without_drift() {
        let (_startup, _shutdown, fixed_count, update_count, post_count, registration) =
            counted_trace_recipe();
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        post_count.store(0, Ordering::SeqCst);
        clear_trace(&mut runtime);

        let fixed = RuntimeTime::default().fixed_timestep;
        let delta = fixed / 3.0;
        let mut total_steps = 0u32;
        for frame in 1..=30u64 {
            let stats = runtime.advance_frame(delta);
            assert!(stats.fixed_steps <= 1);
            total_steps += stats.fixed_steps;
            let time = runtime.time();
            assert_eq!(time.frame_number, frame);
            assert!(time.accumulator < fixed);
            assert!((0.0..1.0).contains(&time.interpolation_alpha));
            assert_eq!(
                time.interpolation_alpha,
                time.accumulator / fixed,
                "alpha must match the retained fraction"
            );
        }
        assert_eq!(total_steps, 10);
        assert_eq!(fixed_count.load(Ordering::SeqCst), 10);
        assert_eq!(update_count.load(Ordering::SeqCst), 30);
        assert_eq!(post_count.load(Ordering::SeqCst), 30);
        let time = runtime.time();
        assert_eq!(time.fixed_tick, 10);
        assert_eq!(time.fixed_steps_this_frame, 1);
        assert_close(time.elapsed, 10.0 * fixed, 1e-12);
        assert_close(time.fixed_elapsed, 10.0 * fixed, 1e-12);
        assert_close(time.accumulator, 0.0, 1e-12);
        assert_close(time.interpolation_alpha, 0.0, 1e-12);
        assert_close(time.dropped_time, 0.0, 1e-15);
        assert_close(time.clamped_time, 0.0, 1e-15);
        {
            let trace = runtime.world().resource::<FrameTrace>();
            let ticks = trace.fixed_ticks.clone();
            assert_eq!(ticks, (1..=10).collect::<Vec<u64>>());
        }
        runtime.shutdown();
    }

    #[test]
    fn huge_frame_delta_is_clamped_and_catchup_is_bounded() {
        let (_startup, _shutdown, fixed_count, update_count, post_count, registration) =
            counted_trace_recipe();
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        post_count.store(0, Ordering::SeqCst);
        clear_trace(&mut runtime);

        let config = GameplayRuntimeConfig::default();
        let fixed = config.fixed_timestep;
        let stats = runtime.advance_frame(10.0);

        let dropped_expected = 7.0 * fixed;
        assert_eq!(stats.fixed_steps, config.max_fixed_steps_per_frame);
        assert_close(stats.clamped_time_this_frame, 10.0 - 0.25, 1e-12);
        assert_close(stats.dropped_time_this_frame, dropped_expected, 1e-12);
        assert_eq!(fixed_count.load(Ordering::SeqCst), 8);
        assert_eq!(update_count.load(Ordering::SeqCst), 1);
        assert_eq!(post_count.load(Ordering::SeqCst), 1);
        {
            let trace = runtime.world().resource::<FrameTrace>();
            assert_eq!(
                trace.events,
                vec![
                    "fixed", "fixed", "fixed", "fixed", "fixed", "fixed", "fixed", "fixed",
                    "update", "post"
                ]
            );
            assert_eq!(trace.fixed_ticks, (1..=8).collect::<Vec<u64>>());
        }
        let time = runtime.time();
        assert_close(time.raw_frame_delta, 10.0, 1e-12);
        assert_close(time.clamped_frame_delta, 0.25, 1e-12);
        assert_close(time.clamped_time, 9.75, 1e-12);
        assert_close(time.dropped_time, dropped_expected, 1e-12);
        assert_close(time.elapsed, 0.25, 1e-12);
        assert_close(time.fixed_elapsed, 8.0 * fixed, 1e-12);
        assert_eq!(time.fixed_tick, 8);
        assert_eq!(time.fixed_steps_this_frame, 8);
        assert_eq!(time.frame_number, 1);
        assert!(time.accumulator < fixed);
        assert_close(time.accumulator, 0.0, 1e-12);
        assert!((0.0..1.0).contains(&time.interpolation_alpha));
        // clamped_time and dropped_time stay separate diagnostic categories.
        assert!(time.clamped_time > time.dropped_time);
        runtime.shutdown();
    }

    #[test]
    fn invalid_runtime_config_returns_typed_error_and_creates_no_runtime() {
        let startup_count = Arc::new(AtomicUsize::new(0));
        let startup_for_recipe = startup_count.clone();
        let registration = RuntimeRegistration::new(move |schedules| {
            let startup = startup_for_recipe.clone();
            schedules.add_systems(RuntimePhase::Startup, move || {
                startup.fetch_add(1, Ordering::SeqCst);
            });
        });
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
            let error = match GameplayRuntime::with_config(
                &p63_sample_scene(),
                Some(&registration),
                config,
            ) {
                Ok(_) => panic!("invalid config {config:?} must be rejected"),
                Err(error) => error,
            };
            match error {
                RuntimeInitError::Config(actual) => assert_eq!(actual, expected),
                other => panic!("expected Config error, got {other:?}"),
            }
            assert_eq!(startup_count.load(Ordering::SeqCst), 0);
        }
    }

    #[test]
    fn schedule_order_is_fixed_then_update_then_post_with_transform_propagation() {
        let fixed_count = Arc::new(AtomicUsize::new(0));
        let update_count = Arc::new(AtomicUsize::new(0));
        let post_pre_count = Arc::new(AtomicUsize::new(0));
        let post_post_count = Arc::new(AtomicUsize::new(0));
        let registration = {
            let fixed_count = fixed_count.clone();
            let update_count = update_count.clone();
            let post_pre_count = post_pre_count.clone();
            let post_post_count = post_post_count.clone();
            RuntimeRegistration::new(move |schedules| {
                schedules.add_systems(RuntimePhase::Startup, |mut commands: Commands| {
                    commands.insert_resource(FrameTrace::default());
                });
                let fixed_count = fixed_count.clone();
                schedules.add_systems(
                    RuntimePhase::FixedUpdate,
                    move |time: Res<RuntimeTime>, mut trace: ResMut<FrameTrace>| {
                        fixed_count.fetch_add(1, Ordering::SeqCst);
                        trace.events.push("fixed");
                        trace.fixed_deltas.push(time.fixed_timestep);
                        trace.fixed_ticks.push(time.fixed_tick);
                        trace.fixed_elapsed.push(time.fixed_elapsed);
                    },
                );
                let update_count = update_count.clone();
                schedules.add_systems(
                    RuntimePhase::Update,
                    move |time: Res<RuntimeTime>,
                          mut trace: ResMut<FrameTrace>,
                          mut query: Query<(&Name, &mut Transform)>| {
                        update_count.fetch_add(1, Ordering::SeqCst);
                        trace.events.push("update");
                        trace.update_raw.push(time.raw_frame_delta);
                        trace.update_clamped.push(time.clamped_frame_delta);
                        trace.update_frames.push(time.frame_number);
                        trace.update_steps.push(time.fixed_steps_this_frame);
                        for (name, mut transform) in query.iter_mut() {
                            if name.0 == "root" {
                                transform.translation.x += 1.0;
                            }
                        }
                    },
                );
                let pre_count = post_pre_count.clone();
                schedules.add_systems(
                    RuntimePhase::PostUpdate,
                    (move |mut trace: ResMut<FrameTrace>| {
                        pre_count.fetch_add(1, Ordering::SeqCst);
                        trace.events.push("post_pre");
                    })
                    .in_set(crate::runtime::PreTransformSet),
                );
                let post_count = post_post_count.clone();
                schedules.add_systems(
                    RuntimePhase::PostUpdate,
                    (move |mut trace: ResMut<FrameTrace>| {
                        post_count.fetch_add(1, Ordering::SeqCst);
                        trace.events.push("post_post");
                    })
                    .in_set(crate::runtime::PostTransformSet),
                );
            })
        };

        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        post_pre_count.store(0, Ordering::SeqCst);
        post_post_count.store(0, Ordering::SeqCst);
        clear_trace(&mut runtime);
        let fixed = runtime.config().fixed_timestep;
        let delta = fixed * 2.0;
        let stats = runtime.advance_frame(delta);

        assert_eq!(stats.fixed_steps, 2);
        assert_eq!(fixed_count.load(Ordering::SeqCst), 2);
        assert_eq!(update_count.load(Ordering::SeqCst), 1);
        assert_eq!(post_pre_count.load(Ordering::SeqCst), 1);
        assert_eq!(post_post_count.load(Ordering::SeqCst), 1);
        {
            let trace = runtime.world().resource::<FrameTrace>();
            assert_eq!(
                trace.events,
                vec!["fixed", "fixed", "update", "post_pre", "post_post"]
            );
            assert_eq!(trace.fixed_deltas, vec![fixed, fixed]);
            assert_eq!(trace.fixed_ticks, vec![1, 2]);
            assert_eq!(trace.fixed_elapsed, vec![fixed, 2.0 * fixed]);
            assert_eq!(trace.update_raw, vec![delta]);
            assert_eq!(trace.update_clamped, vec![delta]);
            assert_eq!(trace.update_frames, vec![1]);
            assert_eq!(trace.update_steps, vec![2]);
        }
        // Update moved the parent by +1; PostUpdate propagation in the
        // existing TransformPropagationSet updated the child's GlobalTransform.
        let root = runtime.scene_entities()[0];
        let child = runtime.scene_entities()[1];
        let root_x = runtime
            .world()
            .get::<Transform>(root)
            .unwrap()
            .translation
            .x;
        assert_close(root_x as f64, 11.0, 1e-5);
        let child_global = runtime.world().get::<GlobalTransform>(child).unwrap().0;
        assert_close(child_global.w_axis.x as f64, 13.0, 1e-5);
        let propagation_count = runtime
            .schedules()
            .schedule(RuntimePhase::PostUpdate)
            .systems()
            .expect("schedule initialized")
            .filter(|(_, system)| system.name().contains("propagate_transforms"))
            .count();
        assert_eq!(propagation_count, 1);
        runtime.shutdown();
    }

    #[test]
    fn pause_preserves_world_and_accumulator_and_ignores_paused_frames() {
        let (startup_count, shutdown_count, fixed_count, update_count, post_count, registration) =
            counted_trace_recipe();
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        post_count.store(0, Ordering::SeqCst);
        clear_trace(&mut runtime);

        let fixed = RuntimeTime::default().fixed_timestep;
        let half = fixed * 0.5;
        let stats = runtime.advance_frame(half);
        assert_eq!(stats.fixed_steps, 0);
        let before_pause = runtime.time().clone();
        assert_close(before_pause.accumulator, half, 1e-15);
        assert_close(before_pause.interpolation_alpha, 0.5, 1e-12);
        let root = runtime.scene_entities()[0];
        runtime
            .world_mut()
            .get_mut::<Transform>(root)
            .unwrap()
            .translation = Vec3::new(42.0, 0.0, 0.0);

        runtime.pause().unwrap();
        assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
        assert_eq!(fixed_count.load(Ordering::SeqCst), 0);
        assert_eq!(update_count.load(Ordering::SeqCst), 1);
        assert_eq!(post_count.load(Ordering::SeqCst), 1);
        clear_trace(&mut runtime);

        for _ in 0..3 {
            let stats = runtime.advance_frame(5.0);
            assert_eq!(stats, RuntimeFrameStats::default());
        }
        assert_eq!(
            runtime.time(),
            &before_pause,
            "Paused must ignore frame deltas"
        );
        assert_eq!(fixed_count.load(Ordering::SeqCst), 0);
        assert_eq!(update_count.load(Ordering::SeqCst), 1);
        assert_eq!(post_count.load(Ordering::SeqCst), 1);
        assert_eq!(runtime.world().resource::<FrameTrace>().events.len(), 0);
        assert_eq!(
            runtime.world().get::<Transform>(root).unwrap().translation,
            Vec3::new(42.0, 0.0, 0.0)
        );

        // Invalid Pause while Paused does not change state or time.
        assert_eq!(runtime.pause(), Err(RuntimeControlError::PauseWhilePaused));
        assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
        assert_eq!(runtime.time(), &before_pause);

        runtime.resume().unwrap();
        assert_eq!(runtime.state(), RuntimeLifecycleState::Running);
        assert_eq!(startup_count.load(Ordering::SeqCst), 1);
        assert_eq!(shutdown_count.load(Ordering::SeqCst), 0);
        assert_eq!(
            runtime.time(),
            &before_pause,
            "Resume preserves accumulator"
        );

        // The retained half-step plus another half completes exactly one fixed
        // tick: paused time was not added and the fractional remainder survived.
        let stats = runtime.advance_frame(half);
        assert_eq!(stats.fixed_steps, 1);
        assert_eq!(fixed_count.load(Ordering::SeqCst), 1);
        assert_eq!(update_count.load(Ordering::SeqCst), 2);
        assert_eq!(post_count.load(Ordering::SeqCst), 2);
        let time = runtime.time();
        assert_eq!(time.fixed_tick, 1);
        assert_eq!(time.frame_number, 2);
        assert_close(time.elapsed, fixed, 1e-15);
        assert_close(time.fixed_elapsed, fixed, 1e-15);
        assert_close(time.accumulator, 0.0, 1e-14);
        assert_close(time.dropped_time, 0.0, 1e-15);
        assert_close(time.clamped_time, 0.0, 1e-15);
        assert_eq!(
            runtime.world().get::<Transform>(root).unwrap().translation,
            Vec3::new(42.0, 0.0, 0.0),
            "Resume keeps the same Runtime World"
        );

        assert_eq!(
            runtime.resume(),
            Err(RuntimeControlError::ResumeWhileRunning)
        );
        assert_eq!(runtime.state(), RuntimeLifecycleState::Running);
        runtime.shutdown();
        assert_eq!(shutdown_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn step_runs_one_fixed_and_post_without_update_or_resume() {
        let (startup_count, shutdown_count, fixed_count, update_count, post_count, registration) =
            counted_trace_recipe();
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        post_count.store(0, Ordering::SeqCst);
        clear_trace(&mut runtime);

        // Step while Running is invalid and changes nothing.
        assert_eq!(
            runtime.step().unwrap_err(),
            RuntimeControlError::StepWhileRunning
        );
        assert_eq!(runtime.state(), RuntimeLifecycleState::Running);
        assert_eq!(runtime.time().frame_number, 0);
        assert_eq!(runtime.time().fixed_tick, 0);
        assert_eq!(fixed_count.load(Ordering::SeqCst), 0);

        let fixed = RuntimeTime::default().fixed_timestep;
        let stats = runtime.advance_frame(fixed);
        assert_eq!(stats.fixed_steps, 1);
        assert_eq!(runtime.time().fixed_tick, 1);
        fixed_count.store(0, Ordering::SeqCst);
        update_count.store(0, Ordering::SeqCst);
        post_count.store(0, Ordering::SeqCst);
        clear_trace(&mut runtime);

        runtime.pause().unwrap();
        assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
        let paused_time = runtime.time().clone();
        assert_close(paused_time.accumulator, 0.0, 1e-14);
        assert_close(paused_time.interpolation_alpha, 0.0, 1e-12);

        // Move the parent after the last PostUpdate: the step's PostUpdate must
        // propagate the child even though Update does not run.
        let root = runtime.scene_entities()[0];
        let child = runtime.scene_entities()[1];
        runtime
            .world_mut()
            .get_mut::<Transform>(root)
            .unwrap()
            .translation = Vec3::new(20.0, 0.0, 0.0);
        let child_before = runtime.world().get::<GlobalTransform>(child).unwrap().0;
        assert_close(child_before.w_axis.x as f64, 12.0, 1e-5);

        let step_stats = runtime.step().unwrap();
        assert_eq!(step_stats.fixed_steps, 1);
        assert_eq!(step_stats.update_ms, 0.0);
        assert_eq!(step_stats.clamped_time_this_frame, 0.0);
        assert_eq!(step_stats.dropped_time_this_frame, 0.0);
        assert_eq!(fixed_count.load(Ordering::SeqCst), 1);
        assert_eq!(update_count.load(Ordering::SeqCst), 0, "Step skips Update");
        assert_eq!(post_count.load(Ordering::SeqCst), 1);
        {
            let trace = runtime.world().resource::<FrameTrace>();
            assert_eq!(trace.events, vec!["fixed", "post"]);
            assert_eq!(trace.fixed_deltas, vec![fixed]);
            assert_eq!(trace.fixed_ticks, vec![2]);
            assert_eq!(trace.fixed_elapsed, vec![2.0 * fixed]);
        }
        let time = runtime.time();
        assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
        assert_eq!(time.fixed_tick, 2);
        assert_close(time.fixed_elapsed, 2.0 * fixed, 1e-15);
        assert_eq!(time.fixed_steps_this_frame, 1);
        assert_eq!(time.frame_number, 2);
        assert_close(time.elapsed, paused_time.elapsed, 1e-15);
        assert_close(time.accumulator, paused_time.accumulator, 1e-15);
        assert_close(time.raw_frame_delta, 0.0, 1e-15);
        assert_close(time.clamped_frame_delta, 0.0, 1e-15);
        assert_eq!(time.interpolation_alpha, paused_time.interpolation_alpha);
        assert_eq!(startup_count.load(Ordering::SeqCst), 1);
        assert_eq!(shutdown_count.load(Ordering::SeqCst), 0);
        let child_after = runtime.world().get::<GlobalTransform>(child).unwrap().0;
        assert_close(child_after.w_axis.x as f64, 22.0, 1e-5);

        // A second Step is exactly one more fixed tick, stays Paused and does
        // not run Update.
        clear_trace(&mut runtime);
        let step_stats = runtime.step().unwrap();
        assert_eq!(step_stats.fixed_steps, 1);
        assert_eq!(fixed_count.load(Ordering::SeqCst), 2);
        assert_eq!(update_count.load(Ordering::SeqCst), 0);
        assert_eq!(post_count.load(Ordering::SeqCst), 2);
        assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
        assert_eq!(runtime.time().fixed_tick, 3);
        assert_close(runtime.time().fixed_elapsed, 3.0 * fixed, 1e-15);
        assert_eq!(runtime.time().frame_number, 3);
        assert_eq!(
            runtime.world().resource::<FrameTrace>().events,
            vec!["fixed", "post"]
        );
        runtime.shutdown();
        assert_eq!(shutdown_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn ten_pause_step_resume_stop_cycles_are_repeatable_and_reset_time() {
        let (startup_count, shutdown_count, fixed_count, update_count, post_count, registration) =
            counted_trace_recipe();
        let scene = p63_sample_scene();
        let fixed = RuntimeTime::default().fixed_timestep;
        for cycle in 0..10 {
            let mut runtime = GameplayRuntime::new(&scene, Some(&registration)).unwrap();
            assert_eq!(startup_count.load(Ordering::SeqCst), cycle + 1);
            assert_eq!(shutdown_count.load(Ordering::SeqCst), cycle);
            assert_eq!(runtime.state(), RuntimeLifecycleState::Running);
            {
                let time = runtime.time();
                assert_eq!(time.elapsed, 0.0);
                assert_eq!(time.fixed_elapsed, 0.0);
                assert_eq!(time.accumulator, 0.0);
                assert_eq!(time.dropped_time, 0.0);
                assert_eq!(time.clamped_time, 0.0);
                assert_eq!(time.interpolation_alpha, 0.0);
                assert_eq!(time.frame_number, 0);
                assert_eq!(time.fixed_tick, 0);
                assert_eq!(time.fixed_steps_this_frame, 0);
            }
            post_count.store(0, Ordering::SeqCst);
            fixed_count.store(0, Ordering::SeqCst);
            update_count.store(0, Ordering::SeqCst);

            let stats = runtime.advance_frame(fixed * 2.75);
            assert_eq!(stats.fixed_steps, 2);
            assert_eq!(runtime.time().fixed_tick, 2);
            runtime.pause().unwrap();
            assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
            let step_stats = runtime.step().unwrap();
            assert_eq!(step_stats.fixed_steps, 1);
            assert_eq!(runtime.time().fixed_tick, 3);
            assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
            runtime.resume().unwrap();
            assert_eq!(runtime.state(), RuntimeLifecycleState::Running);
            let stats = runtime.advance_frame(fixed * 0.5);
            assert_eq!(stats.fixed_steps, 1);
            assert_eq!(runtime.time().fixed_tick, 4);
            assert_eq!(runtime.time().frame_number, 3);
            assert_close(runtime.time().elapsed, 3.25 * fixed, 1e-12);
            assert_close(runtime.time().fixed_elapsed, 4.0 * fixed, 1e-12);
            assert_eq!(fixed_count.load(Ordering::SeqCst), 4);
            assert_eq!(update_count.load(Ordering::SeqCst), 2);
            assert_eq!(post_count.load(Ordering::SeqCst), 3);
            assert_eq!(startup_count.load(Ordering::SeqCst), cycle + 1);
            assert_eq!(shutdown_count.load(Ordering::SeqCst), cycle);

            // Stop from Paused runs Shutdown once and destroys the Runtime.
            runtime.pause().unwrap();
            assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
            let mut slot = Some(runtime);
            assert_eq!(stop_runtime_session(&mut slot), RuntimeStopOutcome::Stopped);
            assert!(slot.is_none());
            assert_eq!(shutdown_count.load(Ordering::SeqCst), cycle + 1);
            assert_eq!(
                stop_runtime_session(&mut slot),
                RuntimeStopOutcome::AlreadyStopped
            );
            assert_eq!(shutdown_count.load(Ordering::SeqCst), cycle + 1);
        }
        assert_eq!(startup_count.load(Ordering::SeqCst), 10);
        assert_eq!(shutdown_count.load(Ordering::SeqCst), 10);
    }

    // ---- P6.5 input latch and lifecycle tests ----

    use crate::input::MouseButton as EngineMouseButton;
    use crate::runtime::input::{InputCollector, PlatformInputEvent};
    use winit::keyboard::KeyCode;

    #[derive(Debug, Clone, PartialEq)]
    struct FixedTickInput {
        tick: u64,
        space_down: bool,
        space_pressed: bool,
        space_released: bool,
        d_down: bool,
        d_pressed: bool,
        d_released: bool,
        left_down: bool,
        left_pressed: bool,
        left_released: bool,
        right_down: bool,
        right_pressed: bool,
        right_released: bool,
    }

    #[derive(Resource, Default)]
    struct InputTrace {
        startup_frame: Option<InputFrame>,
        startup_fixed: Option<FixedInput>,
        fixed: Vec<FixedTickInput>,
        update_frames: Vec<InputFrame>,
    }

    fn input_trace_recipe() -> RuntimeRegistration {
        RuntimeRegistration::new(|schedules| {
            schedules.add_systems(
                RuntimePhase::Startup,
                |mut commands: Commands, frame: Res<InputFrame>, fixed: Res<FixedInput>| {
                    commands.insert_resource(InputTrace {
                        startup_frame: Some(frame.clone()),
                        startup_fixed: Some(fixed.clone()),
                        ..Default::default()
                    });
                },
            );
            schedules.add_systems(
                RuntimePhase::FixedUpdate,
                |time: Res<RuntimeTime>, fixed: Res<FixedInput>, mut trace: ResMut<InputTrace>| {
                    trace.fixed.push(FixedTickInput {
                        tick: time.fixed_tick,
                        space_down: fixed.is_key_down(KeyCode::Space),
                        space_pressed: fixed.is_key_just_pressed(KeyCode::Space),
                        space_released: fixed.is_key_just_released(KeyCode::Space),
                        d_down: fixed.is_key_down(KeyCode::KeyD),
                        d_pressed: fixed.is_key_just_pressed(KeyCode::KeyD),
                        d_released: fixed.is_key_just_released(KeyCode::KeyD),
                        left_down: fixed.is_mouse_button_down(EngineMouseButton::Left),
                        left_pressed: fixed.is_mouse_button_just_pressed(EngineMouseButton::Left),
                        left_released: fixed.is_mouse_button_just_released(EngineMouseButton::Left),
                        right_down: fixed.is_mouse_button_down(EngineMouseButton::Right),
                        right_pressed: fixed.is_mouse_button_just_pressed(EngineMouseButton::Right),
                        right_released: fixed
                            .is_mouse_button_just_released(EngineMouseButton::Right),
                    });
                },
            );
            schedules.add_systems(
                RuntimePhase::Update,
                |frame: Res<InputFrame>, mut trace: ResMut<InputTrace>| {
                    trace.update_frames.push(frame.clone());
                },
            );
        })
    }

    fn press_key(collector: &mut InputCollector, key: KeyCode) {
        collector.process_event(PlatformInputEvent::KeyPressed { key, repeat: false }, false);
    }

    fn release_key(collector: &mut InputCollector, key: KeyCode) {
        collector.process_event(PlatformInputEvent::KeyReleased { key }, false);
    }

    fn clear_input_trace(runtime: &mut GameplayRuntime) {
        if let Some(mut trace) = runtime.world_mut().get_resource_mut::<InputTrace>() {
            trace.fixed.clear();
            trace.update_frames.clear();
        }
    }

    #[test]
    fn latched_edges_survive_zero_fixed_frames_and_apply_to_every_tick_in_batch() {
        let registration = input_trace_recipe();
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        let fixed = runtime.config().fixed_timestep;
        let quarter = fixed * 0.25;
        let mut collector = InputCollector::default();

        // Frame A: press with zero fixed ticks. Edge lives in InputFrame and in
        // the pending latch, not yet in FixedInput.
        press_key(&mut collector, KeyCode::Space);
        runtime.publish_input_frame(collector.take_frame());
        let stats = runtime.advance_frame(quarter);
        assert_eq!(stats.fixed_steps, 0);
        assert!(runtime.input_frame().is_key_down(KeyCode::Space));
        assert!(runtime.input_frame().is_key_just_pressed(KeyCode::Space));
        assert!(!runtime.fixed_input().is_key_just_pressed(KeyCode::Space));

        // Frame B: release with zero fixed ticks. Both edges stay pending.
        release_key(&mut collector, KeyCode::Space);
        runtime.publish_input_frame(collector.take_frame());
        let stats = runtime.advance_frame(quarter);
        assert_eq!(stats.fixed_steps, 0);
        assert!(!runtime.input_frame().is_key_down(KeyCode::Space));
        assert!(runtime.input_frame().is_key_just_released(KeyCode::Space));
        assert_eq!(runtime.world().resource::<InputTrace>().fixed.len(), 0);

        // Frame C: 3 fixed ticks. The current frame has no edges, so every
        // tick can see the press+release only through the latch.
        runtime.publish_input_frame(collector.take_frame());
        let stats = runtime.advance_frame(fixed * 3.0);
        assert_eq!(stats.fixed_steps, 3);
        {
            let trace = runtime.world().resource::<InputTrace>();
            assert_eq!(trace.fixed.len(), 3);
            assert_eq!(
                trace.fixed.iter().map(|tick| tick.tick).collect::<Vec<_>>(),
                vec![1, 2, 3]
            );
            for tick in &trace.fixed {
                assert!(tick.space_pressed, "tick must see latched press: {tick:?}");
                assert!(
                    tick.space_released,
                    "tick must see latched release: {tick:?}"
                );
                assert!(!tick.space_down, "held state is current: {tick:?}");
            }
            // Update sees the current frame, not the old latched edges.
            assert_eq!(trace.update_frames.len(), 3);
            let last_update = &trace.update_frames[2];
            assert!(!last_update.is_key_just_pressed(KeyCode::Space));
            assert!(!last_update.is_key_just_released(KeyCode::Space));
        }

        // Complete batch consumed the latch: FixedInput edges are cleared and
        // a later batch does not replay them.
        assert!(!runtime.fixed_input().is_key_just_pressed(KeyCode::Space));
        assert!(!runtime.fixed_input().is_key_just_released(KeyCode::Space));
        assert!(!runtime.fixed_input().is_key_down(KeyCode::Space));
        clear_input_trace(&mut runtime);
        let stats = runtime.advance_frame(fixed * 1.0);
        assert_eq!(stats.fixed_steps, 1);
        {
            let trace = runtime.world().resource::<InputTrace>();
            assert_eq!(trace.fixed.len(), 1);
            let tick = &trace.fixed[0];
            assert!(!tick.space_pressed);
            assert!(!tick.space_released);
            assert!(!tick.space_down);
        }
        runtime.shutdown();
    }

    #[test]
    fn held_state_and_edges_are_consistent_across_fixed_ticks_and_frames() {
        let registration = input_trace_recipe();
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        let fixed = runtime.config().fixed_timestep;
        let mut collector = InputCollector::default();

        press_key(&mut collector, KeyCode::Space);
        runtime.publish_input_frame(collector.take_frame());
        // Two fixed ticks in one batch both see the same press and held state.
        let stats = runtime.advance_frame(fixed * 2.25);
        assert_eq!(stats.fixed_steps, 2);
        {
            let trace = runtime.world().resource::<InputTrace>();
            assert_eq!(trace.fixed.len(), 2);
            for tick in &trace.fixed {
                assert!(tick.space_down);
                assert!(tick.space_pressed);
                assert!(!tick.space_released);
            }
        }
        // After the batch: held stays, edge is cleared, no duplicate edge.
        assert!(runtime.fixed_input().is_key_down(KeyCode::Space));
        assert!(!runtime.fixed_input().is_key_just_pressed(KeyCode::Space));
        clear_input_trace(&mut runtime);
        runtime.publish_input_frame(collector.take_frame());
        let stats = runtime.advance_frame(fixed * 1.25);
        assert_eq!(stats.fixed_steps, 1);
        {
            let trace = runtime.world().resource::<InputTrace>();
            assert_eq!(trace.fixed.len(), 1);
            let tick = &trace.fixed[0];
            assert!(tick.space_down);
            assert!(!tick.space_pressed, "no duplicate edge on later batch");
            assert!(!tick.space_released);
        }
        // Release with one fixed tick: release edge once, held becomes false.
        release_key(&mut collector, KeyCode::Space);
        runtime.publish_input_frame(collector.take_frame());
        clear_input_trace(&mut runtime);
        let stats = runtime.advance_frame(fixed * 1.25);
        assert_eq!(stats.fixed_steps, 1);
        {
            let trace = runtime.world().resource::<InputTrace>();
            let tick = &trace.fixed[0];
            assert!(!tick.space_down);
            assert!(!tick.space_pressed);
            assert!(tick.space_released);
        }
        assert!(!runtime.fixed_input().is_key_down(KeyCode::Space));
        assert!(!runtime.fixed_input().is_key_just_released(KeyCode::Space));
        runtime.shutdown();
    }

    #[test]
    fn mouse_edges_latch_and_per_frame_deltas_are_not_multiplied_by_fixed_ticks() {
        let registration = input_trace_recipe();
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        let fixed = runtime.config().fixed_timestep;
        let mut collector = InputCollector::default();
        collector.process_event(PlatformInputEvent::CursorMoved { x: 100.0, y: 80.0 }, false);
        let _origin = collector.take_frame();
        collector.process_event(PlatformInputEvent::CursorMoved { x: 104.0, y: 82.0 }, false);
        collector.process_event(PlatformInputEvent::Scroll { x: 1.0, y: -2.0 }, false);
        collector.process_event(
            PlatformInputEvent::MouseButtonPressed(EngineMouseButton::Left),
            false,
        );
        runtime.publish_input_frame(collector.take_frame());
        let stats = runtime.advance_frame(fixed * 3.1);
        assert_eq!(stats.fixed_steps, 3);
        {
            let trace = runtime.world().resource::<InputTrace>();
            assert_eq!(trace.fixed.len(), 3);
            for tick in &trace.fixed {
                assert!(tick.left_down);
                assert!(tick.left_pressed);
                assert!(!tick.left_released);
                assert!(!tick.right_pressed);
            }
            // Update runs once: the movement delta and scroll are reported once.
            assert_eq!(trace.update_frames.len(), 1);
            let frame = &trace.update_frames[0];
            assert!(frame.is_mouse_button_down(EngineMouseButton::Left));
            assert!(frame.is_mouse_button_just_pressed(EngineMouseButton::Left));
            assert_eq!(frame.cursor_position(), (104.0, 82.0));
            assert_eq!(frame.cursor_delta(), (4.0, 2.0));
            assert_eq!(frame.scroll_delta(), (1.0, -2.0));
        }
        assert!(
            runtime
                .fixed_input()
                .is_mouse_button_down(EngineMouseButton::Left)
        );
        assert!(
            !runtime
                .fixed_input()
                .is_mouse_button_just_pressed(EngineMouseButton::Left)
        );

        // Next frame: same position, no movement, zero fixed ticks. Deltas are
        // reset and the still-held button produces no new press edge.
        runtime.publish_input_frame(collector.take_frame());
        clear_input_trace(&mut runtime);
        let stats = runtime.advance_frame(fixed * 0.5);
        assert_eq!(stats.fixed_steps, 0);
        {
            let trace = runtime.world().resource::<InputTrace>();
            let frame = &trace.update_frames[0];
            assert_eq!(frame.cursor_position(), (104.0, 82.0));
            assert_eq!(frame.cursor_delta(), (0.0, 0.0));
            assert_eq!(frame.scroll_delta(), (0.0, 0.0));
            assert!(frame.is_mouse_button_down(EngineMouseButton::Left));
            assert!(!frame.is_mouse_button_just_pressed(EngineMouseButton::Left));
        }

        // Release reaches the next fixed batch and clears after it.
        collector.process_event(
            PlatformInputEvent::MouseButtonReleased(EngineMouseButton::Left),
            false,
        );
        runtime.publish_input_frame(collector.take_frame());
        clear_input_trace(&mut runtime);
        let stats = runtime.advance_frame(fixed * 1.1);
        assert_eq!(stats.fixed_steps, 1);
        {
            let trace = runtime.world().resource::<InputTrace>();
            let tick = &trace.fixed[0];
            assert!(!tick.left_down);
            assert!(!tick.left_pressed);
            assert!(tick.left_released);
        }
        assert!(
            !runtime
                .fixed_input()
                .is_mouse_button_down(EngineMouseButton::Left)
        );
        assert!(
            !runtime
                .fixed_input()
                .is_mouse_button_just_released(EngineMouseButton::Left)
        );
        runtime.shutdown();
    }

    #[test]
    fn focus_loss_synthetic_releases_latch_into_next_fixed_batch() {
        let registration = input_trace_recipe();
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        let fixed = runtime.config().fixed_timestep;
        let mut collector = InputCollector::default();
        press_key(&mut collector, KeyCode::KeyD);
        collector.process_event(
            PlatformInputEvent::MouseButtonPressed(EngineMouseButton::Right),
            false,
        );
        let _ = collector.take_frame();
        collector.process_event(PlatformInputEvent::FocusLost, false);
        let frame = collector.take_frame();
        assert!(!frame.is_key_down(KeyCode::KeyD));
        assert!(frame.is_key_just_released(KeyCode::KeyD));
        assert!(!frame.is_mouse_button_down(EngineMouseButton::Right));
        assert!(frame.is_mouse_button_just_released(EngineMouseButton::Right));

        runtime.publish_input_frame(frame);
        let stats = runtime.advance_frame(fixed * 0.25);
        assert_eq!(stats.fixed_steps, 0);
        let stats = runtime.advance_frame(fixed * 1.0);
        assert_eq!(stats.fixed_steps, 1);
        {
            let trace = runtime.world().resource::<InputTrace>();
            let tick = &trace.fixed[0];
            assert!(!tick.d_down);
            assert!(tick.d_released);
            assert!(!tick.right_down);
            assert!(tick.right_released);
        }
        assert!(!runtime.fixed_input().is_key_just_released(KeyCode::KeyD));
        assert!(
            !runtime
                .fixed_input()
                .is_mouse_button_just_released(EngineMouseButton::Right)
        );
        runtime.shutdown();
    }

    #[test]
    fn play_start_discards_old_edges_and_deltas_and_stop_drops_input_resources() {
        let registration = input_trace_recipe();
        let scene = p63_sample_scene();
        let fixed = GameplayRuntimeConfig::default().fixed_timestep;
        for cycle in 0..10 {
            let mut collector = InputCollector::default();
            collector.process_event(PlatformInputEvent::CursorMoved { x: 10.0, y: 10.0 }, false);
            let _ = collector.take_frame();
            collector.process_event(PlatformInputEvent::CursorMoved { x: 15.0, y: 12.0 }, false);
            press_key(&mut collector, KeyCode::KeyD);
            release_key(&mut collector, KeyCode::KeyD);
            press_key(&mut collector, KeyCode::Space);
            let pre_play = collector.take_frame();
            assert!(pre_play.is_key_just_pressed(KeyCode::KeyD));
            assert!(pre_play.is_key_just_released(KeyCode::KeyD));
            assert!(pre_play.is_key_just_pressed(KeyCode::Space));
            assert_eq!(pre_play.cursor_delta(), (5.0, 2.0));

            // Play passes the snapshot in; the runtime must keep only held state.
            let initial = collector.held_only_frame();
            assert!(initial.is_key_down(KeyCode::Space));
            assert!(!initial.is_key_just_pressed(KeyCode::Space));
            assert_eq!(initial.cursor_delta(), (0.0, 0.0));
            let mut runtime = GameplayRuntime::with_config_and_input(
                &scene,
                Some(&registration),
                GameplayRuntimeConfig::default(),
                pre_play,
            )
            .unwrap_or_else(|error| panic!("cycle {cycle} failed to start: {error}"));
            collector.sync_gameplay_held_only();
            {
                let trace = runtime.world().resource::<InputTrace>();
                let startup = trace
                    .startup_frame
                    .as_ref()
                    .expect("Startup saw InputFrame");
                assert!(startup.is_key_down(KeyCode::Space));
                assert!(!startup.is_key_just_pressed(KeyCode::Space));
                assert!(!startup.is_key_just_pressed(KeyCode::KeyD));
                assert!(!startup.is_key_just_released(KeyCode::KeyD));
                assert_eq!(startup.cursor_delta(), (0.0, 0.0));
                assert_eq!(startup.scroll_delta(), (0.0, 0.0));
                let startup_fixed = trace.startup_fixed.as_ref().unwrap();
                assert!(startup_fixed.is_key_down(KeyCode::Space));
                assert!(!startup_fixed.is_key_just_pressed(KeyCode::Space));
                assert!(!startup_fixed.is_key_just_pressed(KeyCode::KeyD));
            }

            runtime.publish_input_frame(collector.take_frame());
            let stats = runtime.advance_frame(fixed);
            assert_eq!(stats.fixed_steps, 1);
            {
                let trace = runtime.world().resource::<InputTrace>();
                assert_eq!(trace.fixed.len(), 1);
                let tick = &trace.fixed[0];
                assert!(tick.space_down);
                assert!(!tick.space_pressed, "held at Play creates no press edge");
                assert!(!tick.d_down && !tick.d_pressed && !tick.d_released);
            }
            assert!(!runtime.input_frame().is_key_just_pressed(KeyCode::KeyD));
            assert!(!runtime.fixed_input().is_key_just_pressed(KeyCode::KeyD));

            let mut slot = Some(runtime);
            assert_eq!(stop_runtime_session(&mut slot), RuntimeStopOutcome::Stopped);
            assert!(
                slot.is_none(),
                "Stop drops Runtime World and input resources"
            );
        }
    }

    #[test]
    fn pause_resume_step_discard_paused_edges_and_use_current_held_state() {
        let registration = input_trace_recipe();
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        let fixed = runtime.config().fixed_timestep;
        let mut collector = InputCollector::default();

        press_key(&mut collector, KeyCode::Space);
        runtime.publish_input_frame(collector.take_frame());
        let stats = runtime.advance_frame(fixed * 1.1);
        assert_eq!(stats.fixed_steps, 1);
        {
            let trace = runtime.world().resource::<InputTrace>();
            assert!(trace.fixed[0].space_pressed);
            assert!(trace.fixed[0].space_down);
        }

        runtime.pause().unwrap();
        // Paused gameplay edges and transient deltas: publish must drop them.
        release_key(&mut collector, KeyCode::Space);
        press_key(&mut collector, KeyCode::KeyD);
        collector.process_event(PlatformInputEvent::CursorMoved { x: 1.0, y: 1.0 }, false);
        collector.process_event(PlatformInputEvent::CursorMoved { x: 9.0, y: 4.0 }, false);
        collector.process_event(PlatformInputEvent::Scroll { x: 2.0, y: 3.0 }, false);
        runtime.publish_input_frame(collector.take_frame());
        assert!(!runtime.input_frame().is_key_down(KeyCode::Space));
        assert!(runtime.input_frame().is_key_down(KeyCode::KeyD));
        assert!(!runtime.input_frame().is_key_just_pressed(KeyCode::KeyD));
        assert!(!runtime.input_frame().is_key_just_released(KeyCode::Space));
        assert_eq!(runtime.input_frame().cursor_delta(), (0.0, 0.0));
        assert_eq!(runtime.input_frame().scroll_delta(), (0.0, 0.0));
        assert!(!runtime.fixed_input().is_key_just_pressed(KeyCode::KeyD));
        assert!(!runtime.fixed_input().is_key_just_released(KeyCode::Space));

        let stats = runtime.advance_frame(fixed * 2.0);
        assert_eq!(stats.fixed_steps, 0, "Paused ignores frame deltas");

        // Step: one FixedUpdate with current held state and no paused edges.
        clear_input_trace(&mut runtime);
        let step = runtime.step().unwrap();
        assert_eq!(step.fixed_steps, 1);
        assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
        {
            let trace = runtime.world().resource::<InputTrace>();
            assert_eq!(trace.fixed.len(), 1);
            let tick = &trace.fixed[0];
            assert!(tick.d_down, "Step sees the currently held key");
            assert!(!tick.d_pressed, "paused press edge is discarded");
            assert!(!tick.d_released);
            assert!(!tick.space_down);
            assert!(!tick.space_released, "paused release edge is discarded");
            assert!(trace.update_frames.is_empty(), "Step skips Update");
        }
        assert!(!runtime.fixed_input().is_key_just_pressed(KeyCode::KeyD));

        // Resume: held state only, no old paused edges.
        runtime.resume().unwrap();
        collector.sync_gameplay_held_only();
        runtime.publish_input_frame(collector.held_only_frame());
        assert!(runtime.input_frame().is_key_down(KeyCode::KeyD));
        assert!(!runtime.input_frame().is_key_just_pressed(KeyCode::KeyD));
        clear_input_trace(&mut runtime);
        let stats = runtime.advance_frame(fixed * 1.0);
        assert_eq!(stats.fixed_steps, 1);
        {
            let trace = runtime.world().resource::<InputTrace>();
            assert_eq!(trace.fixed.len(), 1);
            let tick = &trace.fixed[0];
            assert!(tick.d_down);
            assert!(!tick.d_pressed);
            assert!(!tick.space_released);
        }

        // A fresh press after Resume produces one edge for every tick in a
        // 2-tick batch and is cleared after the batch.
        release_key(&mut collector, KeyCode::KeyD);
        press_key(&mut collector, KeyCode::Space);
        runtime.publish_input_frame(collector.take_frame());
        clear_input_trace(&mut runtime);
        let stats = runtime.advance_frame(fixed * 2.1);
        assert_eq!(stats.fixed_steps, 2);
        {
            let trace = runtime.world().resource::<InputTrace>();
            assert_eq!(trace.fixed.len(), 2);
            for tick in &trace.fixed {
                assert!(tick.space_pressed);
                assert!(tick.space_down);
                assert!(!tick.d_down);
                assert!(tick.d_released);
            }
        }
        assert!(!runtime.fixed_input().is_key_just_pressed(KeyCode::Space));
        assert!(!runtime.fixed_input().is_key_just_released(KeyCode::KeyD));
        runtime.shutdown();
    }

    // --- P6.6 Gameplay Messaging ------------------------------------------

    #[derive(bevy_ecs::event::Event, Debug, Clone, PartialEq)]
    struct PlayerDamaged {
        amount: f32,
    }

    #[derive(bevy_ecs::event::Event, Debug, Clone, PartialEq)]
    struct Pickup {
        id: u32,
    }

    #[derive(Resource, Default)]
    struct MessageLog {
        lines: Vec<String>,
    }

    fn record(log: &mut MessageLog, phase: &str, text: String) {
        log.lines.push(format!("{phase}:{text}"));
    }

    fn damaged_values(reader: &mut EventReader<PlayerDamaged>) -> String {
        reader
            .read()
            .map(|message| format!("{:.1}", message.amount))
            .collect::<Vec<_>>()
            .join(",")
    }

    fn pickup_values(reader: &mut EventReader<Pickup>) -> String {
        reader
            .read()
            .map(|message| message.id.to_string())
            .collect::<Vec<_>>()
            .join(",")
    }

    #[test]
    fn message_resources_exist_before_startup_and_startup_can_send() {
        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(
                RuntimePhase::Startup,
                (
                    |events: Res<Events<PlayerDamaged>>| {
                        assert!(events.is_empty(), "fresh Events<T> exists before Startup");
                    },
                    |mut writer: EventWriter<PlayerDamaged>| {
                        writer.write(PlayerDamaged { amount: 10.0 });
                    },
                )
                    .chain(),
            );
            schedules.add_systems(
                RuntimePhase::Update,
                |mut reader: EventReader<PlayerDamaged>, mut log: ResMut<MessageLog>| {
                    record(&mut log, "update", damaged_values(&mut reader));
                },
            );
        });
        registration.add_message::<PlayerDamaged>();
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        runtime.world_mut().insert_resource(MessageLog::default());
        let fixed = runtime.config().fixed_timestep;

        let stats = runtime.advance_frame(fixed * 0.25);
        assert_eq!(stats.fixed_steps, 0);
        assert_eq!(
            runtime.world().resource::<MessageLog>().lines,
            vec!["update:10.0"],
            "Startup message is readable in the first Running Update"
        );
        runtime.shutdown();
    }

    #[test]
    fn message_resources_are_runtime_only_and_persist_registration_across_rebuilds() {
        let mut registration = RuntimeRegistration::new(|_| {});
        registration.add_message::<PlayerDamaged>();

        // Schedules built from the same recipe for the Editor World (GameLoop)
        // never install gameplay message resources.
        let mut editor_like = World::new();
        let mut schedules = RuntimeSchedules::from_registration(Some(&registration));
        schedules.initialize(&mut editor_like).unwrap();
        assert_eq!(schedules.message_maintenance_system_count(), 1);
        assert!(!editor_like.contains_resource::<Events<PlayerDamaged>>());
        assert!(!editor_like.contains_resource::<EventRegistry>());

        // First Play: fresh resources from the shared recipe.
        let mut first = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        assert!(first.world().contains_resource::<Events<PlayerDamaged>>());
        assert!(first.world().contains_resource::<EventRegistry>());
        first
            .world_mut()
            .resource_mut::<Events<PlayerDamaged>>()
            .send(PlayerDamaged { amount: 99.0 });
        assert_eq!(first.world().resource::<Events<PlayerDamaged>>().len(), 1);
        first.shutdown();

        // Second Play from the same recipe: fresh empty buffer, no stale event.
        let second = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        assert!(second.world().contains_resource::<Events<PlayerDamaged>>());
        assert!(second.world().contains_resource::<EventRegistry>());
        assert_eq!(second.world().resource::<Events<PlayerDamaged>>().len(), 0);
    }

    #[test]
    fn duplicate_message_registration_is_idempotent_and_updates_once_per_frame() {
        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(
                RuntimePhase::Update,
                (
                    |mut reader: EventReader<PlayerDamaged>, mut log: ResMut<MessageLog>| {
                        record(&mut log, "read", damaged_values(&mut reader));
                    },
                    |time: Res<RuntimeTime>, mut writer: EventWriter<PlayerDamaged>| {
                        if time.frame_number == 1 {
                            writer.write(PlayerDamaged { amount: 1.0 });
                        }
                    },
                )
                    .chain(),
            );
        });
        registration.add_message::<PlayerDamaged>();
        registration.add_message::<PlayerDamaged>();
        assert_eq!(registration.message_count(), 1);
        assert!(registration.has_messages());
        assert!(registration.message_type_names()[0].ends_with("PlayerDamaged"));

        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        runtime.world_mut().insert_resource(MessageLog::default());
        let small = runtime.config().fixed_timestep * 0.25;
        runtime.advance_frame(small);
        runtime.advance_frame(small);
        runtime.advance_frame(small);
        assert_eq!(
            runtime.world().resource::<MessageLog>().lines,
            vec!["read:", "read:1.0", "read:"],
            "one native buffer update per Running frame; duplicate registration adds no second update"
        );
        runtime.shutdown();
    }

    #[test]
    fn example_sender_and_independent_readers_see_multiple_messages_once() {
        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(
                RuntimePhase::Update,
                (
                    |time: Res<RuntimeTime>, mut writer: EventWriter<PlayerDamaged>| {
                        if time.frame_number == 1 {
                            for amount in [1.0_f32, 2.0, 3.0] {
                                writer.write(PlayerDamaged { amount });
                            }
                        }
                    },
                    |mut reader: EventReader<PlayerDamaged>, mut log: ResMut<MessageLog>| {
                        record(&mut log, "reader_a", damaged_values(&mut reader));
                    },
                    |mut reader: EventReader<PlayerDamaged>, mut log: ResMut<MessageLog>| {
                        record(&mut log, "reader_b", damaged_values(&mut reader));
                    },
                )
                    .chain(),
            );
        });
        registration.add_message::<PlayerDamaged>();

        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        runtime.world_mut().insert_resource(MessageLog::default());
        let small = runtime.config().fixed_timestep * 0.25;
        runtime.advance_frame(small);
        runtime.advance_frame(small);
        assert_eq!(
            runtime.world().resource::<MessageLog>().lines,
            vec![
                "reader_a:1.0,2.0,3.0",
                "reader_b:1.0,2.0,3.0",
                "reader_a:",
                "reader_b:",
            ],
            "two independent readers each see all messages once and never re-read"
        );
        runtime.shutdown();
    }

    #[test]
    fn several_senders_same_type_and_isolated_message_types() {
        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(
                RuntimePhase::Update,
                (
                    |time: Res<RuntimeTime>, mut writer: EventWriter<PlayerDamaged>| {
                        if time.frame_number == 1 {
                            writer.write(PlayerDamaged { amount: 5.0 });
                        }
                    },
                    |time: Res<RuntimeTime>,
                     mut damaged: EventWriter<PlayerDamaged>,
                     mut pickup: EventWriter<Pickup>| {
                        if time.frame_number == 1 {
                            damaged.write(PlayerDamaged { amount: 7.0 });
                            pickup.write(Pickup { id: 9 });
                        }
                        if time.frame_number == 3 {
                            pickup.write(Pickup { id: 9 });
                        }
                    },
                    |mut reader: EventReader<PlayerDamaged>, mut log: ResMut<MessageLog>| {
                        record(&mut log, "damaged", damaged_values(&mut reader));
                    },
                    |mut reader: EventReader<Pickup>, mut log: ResMut<MessageLog>| {
                        record(&mut log, "pickup", pickup_values(&mut reader));
                    },
                )
                    .chain(),
            );
        });
        registration.add_message::<PlayerDamaged>();
        registration.add_message::<Pickup>();
        assert_eq!(registration.message_count(), 2);

        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        runtime.world_mut().insert_resource(MessageLog::default());
        let small = runtime.config().fixed_timestep * 0.25;
        runtime.advance_frame(small);
        runtime.advance_frame(small);
        runtime.advance_frame(small);
        assert_eq!(
            runtime.world().resource::<MessageLog>().lines,
            vec![
                "damaged:5.0,7.0",
                "pickup:9",
                "damaged:",
                "pickup:",
                "damaged:",
                "pickup:9",
            ],
            "two senders share one type; Pickup is isolated from PlayerDamaged"
        );
        runtime.shutdown();
    }

    #[test]
    fn startup_messages_reach_first_fixed_update_and_expire_after_first_running_frame() {
        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(
                RuntimePhase::Startup,
                (
                    |mut commands: Commands| {
                        commands.insert_resource(MessageLog::default());
                    },
                    |mut writer: EventWriter<PlayerDamaged>| {
                        writer.write(PlayerDamaged { amount: 1.0 });
                    },
                ),
            );
            schedules.add_systems(
                RuntimePhase::FixedUpdate,
                |mut reader: EventReader<PlayerDamaged>, mut log: ResMut<MessageLog>| {
                    record(&mut log, "fixed", damaged_values(&mut reader));
                },
            );
            schedules.add_systems(
                RuntimePhase::Update,
                |mut reader: EventReader<PlayerDamaged>, mut log: ResMut<MessageLog>| {
                    record(&mut log, "update", damaged_values(&mut reader));
                },
            );
            schedules.add_systems(
                RuntimePhase::PostUpdate,
                |time: Res<RuntimeTime>,
                 mut reader: EventReader<PlayerDamaged>,
                 mut log: ResMut<MessageLog>| {
                    if time.frame_number >= 1 {
                        record(&mut log, "post", damaged_values(&mut reader));
                    }
                },
            );
        });
        registration.add_message::<PlayerDamaged>();

        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        runtime.world_mut().insert_resource(MessageLog::default());
        let fixed = runtime.config().fixed_timestep;
        let stats = runtime.advance_frame(fixed);
        assert_eq!(stats.fixed_steps, 1);
        let stats = runtime.advance_frame(fixed);
        assert_eq!(stats.fixed_steps, 1);
        assert_eq!(
            runtime.world().resource::<MessageLog>().lines,
            vec![
                "fixed:1.0",
                "update:1.0",
                "post:1.0",
                "fixed:",
                "update:",
                "post:",
            ],
            "Startup message is readable in the first Running frame and dropped after it"
        );
        runtime.shutdown();
    }

    #[test]
    fn fixed_update_messages_reach_same_tick_update_and_post_update_readers() {
        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Startup, |mut commands: Commands| {
                commands.insert_resource(MessageLog::default());
            });
            schedules.add_systems(
                RuntimePhase::FixedUpdate,
                (
                    |time: Res<RuntimeTime>, mut writer: EventWriter<PlayerDamaged>| {
                        writer.write(PlayerDamaged {
                            amount: time.fixed_tick as f32,
                        });
                    },
                    |time: Res<RuntimeTime>,
                     mut reader: EventReader<PlayerDamaged>,
                     mut log: ResMut<MessageLog>| {
                        record(
                            &mut log,
                            &format!("fixed{}", time.fixed_tick),
                            damaged_values(&mut reader),
                        );
                    },
                )
                    .chain(),
            );
            schedules.add_systems(
                RuntimePhase::Update,
                |mut reader: EventReader<PlayerDamaged>, mut log: ResMut<MessageLog>| {
                    record(&mut log, "update", damaged_values(&mut reader));
                },
            );
            schedules.add_systems(
                RuntimePhase::PostUpdate,
                |mut reader: EventReader<PlayerDamaged>, mut log: ResMut<MessageLog>| {
                    record(&mut log, "post", damaged_values(&mut reader));
                },
            );
        });
        registration.add_message::<PlayerDamaged>();

        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        runtime.world_mut().insert_resource(MessageLog::default());
        let fixed = runtime.config().fixed_timestep;
        let stats = runtime.advance_frame(fixed * 3.0);
        assert_eq!(stats.fixed_steps, 3);
        assert_eq!(
            runtime.world().resource::<MessageLog>().lines,
            vec![
                "fixed1:1.0",
                "fixed2:2.0",
                "fixed3:3.0",
                "update:1.0,2.0,3.0",
                "post:1.0,2.0,3.0",
            ],
            "each fixed tick reader sees its own tick once; Update/Post see the whole batch"
        );
        runtime.shutdown();
    }

    #[test]
    fn update_and_post_update_messages_reach_next_frame_and_expire() {
        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Startup, |mut commands: Commands| {
                commands.insert_resource(MessageLog::default());
            });
            schedules.add_systems(
                RuntimePhase::Update,
                (
                    |time: Res<RuntimeTime>, mut writer: EventWriter<PlayerDamaged>| {
                        if time.frame_number == 1 {
                            writer.write(PlayerDamaged { amount: 4.0 });
                        }
                    },
                    |time: Res<RuntimeTime>,
                     mut damaged: EventReader<PlayerDamaged>,
                     mut log: ResMut<MessageLog>| {
                        if time.frame_number == 2 {
                            record(&mut log, "late_damaged", damaged_values(&mut damaged));
                        }
                    },
                    |time: Res<RuntimeTime>,
                     mut pickup: EventReader<Pickup>,
                     mut log: ResMut<MessageLog>| {
                        if time.frame_number >= 2 {
                            record(&mut log, "late_pickup", pickup_values(&mut pickup));
                        }
                    },
                )
                    .chain(),
            );
            schedules.add_systems(
                RuntimePhase::PostUpdate,
                (
                    |mut reader: EventReader<PlayerDamaged>, mut log: ResMut<MessageLog>| {
                        record(&mut log, "post_damaged", damaged_values(&mut reader));
                    },
                    |time: Res<RuntimeTime>, mut writer: EventWriter<Pickup>| {
                        if time.frame_number == 1 {
                            writer.write(Pickup { id: 8 });
                        }
                    },
                )
                    .chain(),
            );
        });
        registration.add_message::<PlayerDamaged>();
        registration.add_message::<Pickup>();

        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        runtime.world_mut().insert_resource(MessageLog::default());
        let small = runtime.config().fixed_timestep * 0.25;
        runtime.advance_frame(small);
        runtime.advance_frame(small);
        runtime.advance_frame(small);
        assert_eq!(
            runtime.world().resource::<MessageLog>().lines,
            vec![
                "post_damaged:4.0",
                "late_damaged:4.0",
                "late_pickup:8",
                "post_damaged:",
                "late_pickup:",
                "post_damaged:",
            ],
            "Update reaches PostUpdate and next frame; expired after one boundary"
        );
        runtime.shutdown();
    }

    #[test]
    fn zero_fixed_frame_preserves_fixed_message_native_lifecycle() {
        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Startup, |mut commands: Commands| {
                commands.insert_resource(MessageLog::default());
            });
            schedules.add_systems(
                RuntimePhase::FixedUpdate,
                |time: Res<RuntimeTime>, mut writer: EventWriter<PlayerDamaged>| {
                    writer.write(PlayerDamaged {
                        amount: time.fixed_tick as f32,
                    });
                },
            );
            schedules.add_systems(
                RuntimePhase::PostUpdate,
                |time: Res<RuntimeTime>,
                 mut reader: EventReader<PlayerDamaged>,
                 mut log: ResMut<MessageLog>| {
                    if time.frame_number >= 2 {
                        record(
                            &mut log,
                            &format!("post{}", time.frame_number),
                            damaged_values(&mut reader),
                        );
                    }
                },
            );
        });
        registration.add_message::<PlayerDamaged>();

        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        runtime.world_mut().insert_resource(MessageLog::default());
        let fixed = runtime.config().fixed_timestep;
        assert_eq!(runtime.advance_frame(fixed).fixed_steps, 1);
        assert_eq!(runtime.advance_frame(fixed * 0.1).fixed_steps, 0);
        assert_eq!(runtime.advance_frame(fixed * 0.1).fixed_steps, 0);
        assert_eq!(
            runtime.world().resource::<MessageLog>().lines,
            vec!["post2:1.0", "post3:"],
            "message sent in FixedUpdate survives a zero-fixed frame and expires after it"
        );
        runtime.shutdown();
    }

    #[test]
    fn one_maintenance_per_running_frame_regardless_of_fixed_tick_count() {
        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Startup, |mut commands: Commands| {
                commands.insert_resource(MessageLog::default());
            });
            schedules.add_systems(
                RuntimePhase::Update,
                |time: Res<RuntimeTime>, mut writer: EventWriter<PlayerDamaged>| {
                    if time.frame_number == 1 {
                        writer.write(PlayerDamaged { amount: 1.0 });
                    }
                },
            );
            schedules.add_systems(
                RuntimePhase::FixedUpdate,
                |time: Res<RuntimeTime>,
                 mut reader: EventReader<PlayerDamaged>,
                 mut log: ResMut<MessageLog>| {
                    record(
                        &mut log,
                        &format!("fixed{}", time.fixed_tick),
                        damaged_values(&mut reader),
                    );
                },
            );
            schedules.add_systems(
                RuntimePhase::Update,
                |time: Res<RuntimeTime>,
                 mut reader: EventReader<PlayerDamaged>,
                 mut log: ResMut<MessageLog>| {
                    if time.frame_number == 2 {
                        record(&mut log, "update2", damaged_values(&mut reader));
                    }
                },
            );
            schedules.add_systems(
                RuntimePhase::PostUpdate,
                |time: Res<RuntimeTime>,
                 mut reader: EventReader<PlayerDamaged>,
                 mut log: ResMut<MessageLog>| {
                    if time.frame_number == 2 {
                        record(&mut log, "post2", damaged_values(&mut reader));
                    }
                },
            );
        });
        registration.add_message::<PlayerDamaged>();

        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        runtime.world_mut().insert_resource(MessageLog::default());
        let fixed = runtime.config().fixed_timestep;
        assert_eq!(runtime.advance_frame(fixed * 0.25).fixed_steps, 0);
        assert_eq!(runtime.advance_frame(fixed * 3.0).fixed_steps, 3);
        assert_eq!(
            runtime.world().resource::<MessageLog>().lines,
            vec![
                "fixed1:1.0",
                "fixed2:",
                "fixed3:",
                "update2:1.0",
                "post2:1.0",
            ],
            "one update before a 3-tick batch: readable by all phases, not per tick"
        );
        runtime
            .world_mut()
            .resource_mut::<MessageLog>()
            .lines
            .clear();
        assert_eq!(runtime.advance_frame(fixed * 3.0).fixed_steps, 3);
        assert_eq!(
            runtime.world().resource::<MessageLog>().lines,
            vec!["fixed4:", "fixed5:", "fixed6:"],
            "expired after the next Running frame maintenance"
        );
        runtime.shutdown();
    }

    #[test]
    fn explicit_before_orders_sender_before_reader_regardless_of_registration_order() {
        fn sender(mut writer: EventWriter<PlayerDamaged>) {
            writer.write(PlayerDamaged { amount: 7.0 });
        }
        fn reader(mut reader: EventReader<PlayerDamaged>, mut log: ResMut<MessageLog>) {
            record(&mut log, "reader", damaged_values(&mut reader));
        }
        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Update, reader);
            schedules.add_systems(RuntimePhase::Update, sender.before(reader));
        });
        registration.add_message::<PlayerDamaged>();

        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        runtime.world_mut().insert_resource(MessageLog::default());
        let small = runtime.config().fixed_timestep * 0.25;
        runtime.advance_frame(small);
        assert_eq!(
            runtime.world().resource::<MessageLog>().lines,
            vec!["reader:7.0"],
            "explicit .before ordering delivers same-frame message"
        );
        runtime.shutdown();
    }

    #[test]
    fn pause_keeps_messages_step_uses_same_buffer_and_resume_has_no_stale_burst() {
        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(
                RuntimePhase::Update,
                |time: Res<RuntimeTime>, mut writer: EventWriter<PlayerDamaged>| {
                    if time.frame_number == 1 {
                        writer.write(PlayerDamaged { amount: 1.0 });
                    }
                },
            );
            schedules.add_systems(
                RuntimePhase::FixedUpdate,
                |mut reader: EventReader<PlayerDamaged>, mut log: ResMut<MessageLog>| {
                    record(&mut log, "fixed", damaged_values(&mut reader));
                },
            );
            schedules.add_systems(
                RuntimePhase::Update,
                |time: Res<RuntimeTime>,
                 mut reader: EventReader<PlayerDamaged>,
                 mut log: ResMut<MessageLog>| {
                    if time.frame_number >= 4 {
                        record(&mut log, "update", damaged_values(&mut reader));
                    }
                },
            );
        });
        registration.add_message::<PlayerDamaged>();

        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        runtime.world_mut().insert_resource(MessageLog::default());
        let fixed = runtime.config().fixed_timestep;
        let small = fixed * 0.25;
        assert_eq!(runtime.advance_frame(small).fixed_steps, 0);
        assert_eq!(runtime.world().resource::<Events<PlayerDamaged>>().len(), 1);

        runtime.pause().unwrap();
        let frame_before = runtime.time().frame_number;
        for _ in 0..3 {
            let stats = runtime.advance_frame(fixed * 5.0);
            assert_eq!(stats, RuntimeFrameStats::default());
        }
        assert_eq!(runtime.time().frame_number, frame_before);
        assert_eq!(
            runtime.world().resource::<Events<PlayerDamaged>>().len(),
            1,
            "Pause does not update or clear message buffers"
        );
        assert!(runtime.world().resource::<MessageLog>().lines.is_empty());

        // Two Steps: the first reads the pre-pause message, the second does not
        // re-read it (cursor advanced) and Step performs no buffer update.
        assert_eq!(runtime.step().unwrap().fixed_steps, 1);
        assert_eq!(runtime.step().unwrap().fixed_steps, 1);
        assert_eq!(
            runtime.world().resource::<Events<PlayerDamaged>>().len(),
            1,
            "Step does not update message buffers"
        );

        runtime.resume().unwrap();
        assert_eq!(runtime.advance_frame(small).fixed_steps, 0);
        assert_eq!(runtime.advance_frame(small).fixed_steps, 0);
        assert_eq!(
            runtime.world().resource::<MessageLog>().lines,
            vec!["fixed:1.0", "fixed:", "update:1.0", "update:"],
            "messages survive Pause, are readable once after Resume, no stale burst"
        );
        runtime.shutdown();
    }

    #[test]
    fn repeated_steps_accumulate_messages_without_maintenance() {
        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(
                RuntimePhase::FixedUpdate,
                (
                    |time: Res<RuntimeTime>, mut writer: EventWriter<PlayerDamaged>| {
                        writer.write(PlayerDamaged {
                            amount: time.fixed_tick as f32,
                        });
                    },
                    |time: Res<RuntimeTime>,
                     mut reader: EventReader<PlayerDamaged>,
                     mut log: ResMut<MessageLog>| {
                        if time.fixed_tick == 3 {
                            record(
                                &mut log,
                                &format!("fixed{}", time.fixed_tick),
                                damaged_values(&mut reader),
                            );
                        }
                    },
                )
                    .chain(),
            );
            schedules.add_systems(RuntimePhase::Update, |mut log: ResMut<MessageLog>| {
                record(&mut log, "update", "ran".into());
            });
        });
        registration.add_message::<PlayerDamaged>();

        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        runtime.world_mut().insert_resource(MessageLog::default());
        runtime.pause().unwrap();
        for _ in 0..3 {
            assert_eq!(runtime.step().unwrap().fixed_steps, 1);
        }
        assert_eq!(
            runtime.world().resource::<MessageLog>().lines,
            vec!["fixed3:1.0,2.0,3.0"],
            "no maintenance during Steps: all step-sent messages remain buffered"
        );
        assert_eq!(runtime.world().resource::<Events<PlayerDamaged>>().len(), 3);
        runtime.shutdown();
    }

    #[test]
    fn ten_play_pause_step_resume_stop_cycles_have_fresh_messages_and_no_stale_events() {
        let startups = Arc::new(AtomicUsize::new(0));
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let startup_for_recipe = startups.clone();
        let shutdown_for_recipe = shutdowns.clone();
        let mut registration = RuntimeRegistration::new(move |schedules| {
            let startup_count = startup_for_recipe.clone();
            schedules.add_systems(
                RuntimePhase::Startup,
                move |mut writer: EventWriter<PlayerDamaged>| {
                    let sequence = startup_count.fetch_add(1, Ordering::SeqCst) + 1;
                    writer.write(PlayerDamaged {
                        amount: sequence as f32,
                    });
                },
            );
            let shutdown_count = shutdown_for_recipe.clone();
            schedules.add_systems(RuntimePhase::Shutdown, move || {
                shutdown_count.fetch_add(1, Ordering::SeqCst);
            });
            schedules.add_systems(
                RuntimePhase::FixedUpdate,
                |time: Res<RuntimeTime>, mut log: ResMut<MessageLog>| {
                    record(&mut log, "fixed", time.fixed_tick.to_string());
                },
            );
            schedules.add_systems(
                RuntimePhase::Update,
                |time: Res<RuntimeTime>,
                 mut reader: EventReader<PlayerDamaged>,
                 mut log: ResMut<MessageLog>| {
                    record(
                        &mut log,
                        &format!("update{}", time.frame_number),
                        damaged_values(&mut reader),
                    );
                },
            );
        });
        registration.add_message::<PlayerDamaged>();

        let fixed = RuntimeTime::default().fixed_timestep;
        let small = fixed * 0.25;
        for cycle in 1..=10usize {
            let mut runtime =
                GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
            assert!(runtime.world().contains_resource::<Events<PlayerDamaged>>());
            runtime.world_mut().insert_resource(MessageLog::default());

            assert_eq!(runtime.advance_frame(small).fixed_steps, 0);
            runtime.pause().unwrap();
            assert_eq!(runtime.advance_frame(fixed * 2.0).fixed_steps, 0);
            assert_eq!(runtime.step().unwrap().fixed_steps, 1);
            runtime.resume().unwrap();
            assert_eq!(runtime.advance_frame(small).fixed_steps, 0);

            let lines = &runtime.world().resource::<MessageLog>().lines;
            assert_eq!(
                lines.first().cloned(),
                Some(format!("update1:{cycle}.0")),
                "cycle {cycle}: Startup message is fresh and readable in first Update"
            );
            assert!(lines.contains(&"fixed:1".to_string()));
            assert_eq!(
                lines.last().cloned(),
                Some("update3:".to_string()),
                "cycle {cycle}: old Startup message is not replayed after Step/Resume"
            );
            if cycle > 1 {
                assert!(
                    !lines
                        .iter()
                        .any(|line| line.contains(&format!("update1:{}.0", cycle - 1))),
                    "cycle {cycle}: previous Runtime message must not leak into fresh Play"
                );
            }
            runtime.shutdown();
            assert_eq!(startups.load(Ordering::SeqCst), cycle);
            assert_eq!(shutdowns.load(Ordering::SeqCst), cycle);
        }
    }

    #[test]
    #[should_panic(expected = "Event not initialized")]
    fn unregistered_message_type_panics_with_native_diagnostic() {
        let registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(
                RuntimePhase::Update,
                |mut reader: EventReader<PlayerDamaged>| {
                    let _ = reader.read().count();
                },
            );
        });
        let mut runtime = GameplayRuntime::new(&p63_sample_scene(), Some(&registration)).unwrap();
        let fixed = runtime.config().fixed_timestep;
        runtime.advance_frame(fixed);
    }

    #[derive(Resource, Default)]
    struct TransformPhaseLog(Vec<&'static str>);

    #[derive(Resource, Default)]
    struct TransformPhaseObserved(f32);

    #[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct PhasePrepareSet;

    #[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct PhaseResolveSet;

    fn phase_contract_scene() -> Scene {
        let mut scene = Scene::new();
        let root = scene.add_entity("root", Vec3::new(0.0, 0.0, 0.0), None);
        scene.add_entity("child", Vec3::new(2.0, 0.0, 0.0), Some(root));
        scene
    }

    fn prepare_transform_phase(
        mut roots: Query<&mut Transform, Without<Parent>>,
        mut log: ResMut<TransformPhaseLog>,
    ) {
        for mut transform in &mut roots {
            transform.translation.x += 1.0;
        }
        log.0.push("pre");
    }

    fn observe_transform_phase(
        children: Query<&GlobalTransform, With<Parent>>,
        mut observed: ResMut<TransformPhaseObserved>,
        mut log: ResMut<TransformPhaseLog>,
    ) {
        observed.0 = children.single().unwrap().0.w_axis.x;
        log.0.push("post");
    }

    fn phase_contract_registration(shutdowns: Arc<AtomicUsize>) -> RuntimeRegistration {
        RuntimeRegistration::new(move |schedules| {
            schedules.configure_sets(
                RuntimePhase::PostUpdate,
                (PhasePrepareSet, PhaseResolveSet).chain(),
            );
            schedules.add_systems(RuntimePhase::Startup, |mut commands: Commands| {
                commands.insert_resource(TransformPhaseLog::default());
                commands.insert_resource(TransformPhaseObserved::default());
            });
            let shutdowns = shutdowns.clone();
            schedules.add_systems(RuntimePhase::Shutdown, move || {
                shutdowns.fetch_add(1, Ordering::SeqCst);
            });
            schedules.add_post_update_systems(
                TransformPhase::PreTransform,
                prepare_transform_phase.in_set(PhasePrepareSet),
            );
            schedules.add_post_update_systems(
                TransformPhase::PostTransform,
                observe_transform_phase.in_set(PhaseResolveSet),
            );
        })
    }

    #[test]
    fn transform_phase_contract_orders_pre_propagation_post_across_runtime_frames() {
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let registration = phase_contract_registration(shutdowns.clone());
        let scene = phase_contract_scene();
        let mut runtime = GameplayRuntime::new(&scene, Some(&registration)).unwrap();
        let root = runtime_entity_by_name(runtime.world_mut(), "root");
        let child = runtime_entity_by_name(runtime.world_mut(), "child");

        // Initial PostUpdate at Play: PreTransform -> propagation -> PostTransform.
        assert_eq!(
            runtime.world().resource::<TransformPhaseLog>().0,
            vec!["pre", "post"]
        );
        assert!((runtime.world().resource::<TransformPhaseObserved>().0 - 3.0).abs() < 1e-5);
        assert!(
            (runtime
                .world()
                .get::<GlobalTransform>(child)
                .unwrap()
                .0
                .w_axis
                .x
                - 3.0)
                .abs()
                < 1e-5
        );
        assert!(
            (runtime
                .world()
                .get::<Transform>(root)
                .unwrap()
                .translation
                .x
                - 1.0)
                .abs()
                < 1e-5
        );

        runtime
            .world_mut()
            .resource_mut::<TransformPhaseLog>()
            .0
            .clear();
        let stats = runtime.advance_frame(0.0);
        assert_eq!(stats.fixed_steps, 0);
        assert_eq!(
            runtime.world().resource::<TransformPhaseLog>().0,
            vec!["pre", "post"]
        );
        assert!((runtime.world().resource::<TransformPhaseObserved>().0 - 4.0).abs() < 1e-5);
        assert!(
            (runtime
                .world()
                .get::<GlobalTransform>(child)
                .unwrap()
                .0
                .w_axis
                .x
                - 4.0)
                .abs()
                < 1e-5
        );

        runtime.pause().unwrap();
        runtime
            .world_mut()
            .resource_mut::<TransformPhaseLog>()
            .0
            .clear();
        assert_eq!(runtime.advance_frame(5.0), RuntimeFrameStats::default());
        assert!(runtime.world().resource::<TransformPhaseLog>().0.is_empty());
        assert!((runtime.world().resource::<TransformPhaseObserved>().0 - 4.0).abs() < 1e-5);
        assert!(
            (runtime
                .world()
                .get::<Transform>(root)
                .unwrap()
                .translation
                .x
                - 2.0)
                .abs()
                < 1e-5
        );

        runtime.step().unwrap();
        assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
        assert_eq!(
            runtime.world().resource::<TransformPhaseLog>().0,
            vec!["pre", "post"]
        );
        assert!((runtime.world().resource::<TransformPhaseObserved>().0 - 5.0).abs() < 1e-5);
        assert!(
            (runtime
                .world()
                .get::<GlobalTransform>(child)
                .unwrap()
                .0
                .w_axis
                .x
                - 5.0)
                .abs()
                < 1e-5
        );

        runtime.resume().unwrap();
        runtime
            .world_mut()
            .resource_mut::<TransformPhaseLog>()
            .0
            .clear();
        let fixed = runtime.config().fixed_timestep;
        let stats = runtime.advance_frame(fixed);
        assert_eq!(stats.fixed_steps, 1);
        assert_eq!(
            runtime.world().resource::<TransformPhaseLog>().0,
            vec!["pre", "post"]
        );
        assert!((runtime.world().resource::<TransformPhaseObserved>().0 - 6.0).abs() < 1e-5);
        assert!(
            (runtime
                .world()
                .get::<GlobalTransform>(child)
                .unwrap()
                .0
                .w_axis
                .x
                - 6.0)
                .abs()
                < 1e-5
        );
        let propagation_count = runtime
            .schedules()
            .schedule(RuntimePhase::PostUpdate)
            .systems()
            .expect("schedule initialized")
            .filter(|(_, system)| system.name().contains("propagate_transforms"))
            .count();
        assert_eq!(propagation_count, 1);

        runtime.shutdown();
        assert_eq!(shutdowns.load(Ordering::SeqCst), 1);

        // Stop/Play keeps the same recipe set configuration and builds fresh
        // schedules and a fresh Runtime World. The initial PostUpdate again
        // runs PreTransform -> propagation -> PostTransform.
        let mut fresh = GameplayRuntime::new(&scene, Some(&registration)).unwrap();
        assert_eq!(
            fresh.world().resource::<TransformPhaseLog>().0,
            vec!["pre", "post"]
        );
        assert!((fresh.world().resource::<TransformPhaseObserved>().0 - 3.0).abs() < 1e-5);
        let fresh_root = runtime_entity_by_name(fresh.world_mut(), "root");
        assert!(
            (fresh
                .world()
                .get::<Transform>(fresh_root)
                .unwrap()
                .translation
                .x
                - 1.0)
                .abs()
                < 1e-5
        );
        fresh.shutdown();
        assert_eq!(shutdowns.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn ten_play_cycles_preserve_transform_phase_order_and_fresh_worlds() {
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let registration = phase_contract_registration(shutdowns.clone());
        let scene = phase_contract_scene();

        for cycle in 1..=10usize {
            let mut runtime = GameplayRuntime::new(&scene, Some(&registration)).unwrap();
            assert_eq!(
                runtime.world().resource::<TransformPhaseLog>().0,
                vec!["pre", "post"],
                "cycle {cycle}: transform phase ordering must survive every Play"
            );
            assert!(
                (runtime.world().resource::<TransformPhaseObserved>().0 - 3.0).abs() < 1e-5,
                "cycle {cycle}: PostTransform must see propagated GlobalTransform"
            );
            let root = runtime_entity_by_name(runtime.world_mut(), "root");
            assert!(
                (runtime
                    .world()
                    .get::<Transform>(root)
                    .unwrap()
                    .translation
                    .x
                    - 1.0)
                    .abs()
                    < 1e-5
            );
            runtime
                .world_mut()
                .get_mut::<Transform>(root)
                .unwrap()
                .translation
                .x = 99.0;
            runtime.shutdown();
            assert_eq!(shutdowns.load(Ordering::SeqCst), cycle);
        }
    }

    #[allow(dead_code)]
    fn _scene_entity_type_check(_: SceneEntity) {}
}
