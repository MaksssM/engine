//! P6.9 Stage A: gameplay runtime vertical slice (test-only integration
//! example).
//!
//! This module is compiled only for tests. It is the compilable gameplay
//! example for the runtime API: it imports only public runtime re-exports
//! (`crate::runtime::*`) and public engine/ECS types, and it does not touch
//! private scheduler fields or the Editor World. The crate has no library
//! target, so this test-only module is the closest available "external
//! consumer" boundary; a `tests/` integration test cannot import a binary
//! crate without a library refactor.
//!
//! Scenario:
//! - `RuntimeStartup` spawns a `PlayerActor` and a parented `PlayerChild` via
//!   native `Commands`, and inserts `ActorState` via `Commands`.
//! - `FixedUpdate` reads `FixedInput`, moves the player with the fixed delta,
//!   emits the typed `ActorMoved` event, and spawns/despawns `DynamicActor`
//!   entities through `Commands` (keys E/Q).
//! - `Update` observes `InputFrame` (variable-frame input).
//! - `PostUpdate` uses the typed P6.8 API: `PreTransform` prepares the local
//!   transform, the built-in production `propagate_transforms` computes
//!   `GlobalTransform`, and `PostTransform` reads the propagated hierarchy and
//!   consumes `ActorMoved` with a native `EventReader` cursor.
//! - `Shutdown` runs once at Stop.
//!
//! No production gameplay feature is registered by the application.

use crate::core::resources::PersistentIdRegistry;
use crate::ecs::Name;
use crate::input::MouseButton;
use crate::runtime::{
    FixedInput, GameplayRuntime, InputCollector, InputFrame, PlatformInputEvent, RuntimePhase,
    RuntimeRegistration, RuntimeSchedules, RuntimeTime, TransformPhase,
};
use crate::transform::{GlobalTransform, Parent, Transform};
use bevy_ecs::component::Component;
use bevy_ecs::entity::Entity;
use bevy_ecs::event::{Event, EventReader, EventWriter};
use bevy_ecs::query::With;
use bevy_ecs::resource::Resource;
use bevy_ecs::schedule::{ExecutorKind, IntoScheduleConfigs, SystemSet};
use bevy_ecs::system::{Commands, Query, Res, ResMut};
use bevy_ecs::world::World;
use glam::Vec3;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use winit::keyboard::KeyCode;

pub(crate) const MOVE_SPEED: f32 = 6.0;
pub(crate) const LIFT_PER_TICK: f32 = 0.25;
pub(crate) const PLAYER_START_X: f32 = 1.0;
pub(crate) const CHILD_LOCAL_OFFSET: [f32; 3] = [0.0, 1.0, 0.0];

/// Gameplay component marker for the controlled player entity.
#[derive(Component, Debug)]
pub(crate) struct PlayerActor;

/// Gameplay component marker for the parented child entity.
#[derive(Component, Debug)]
pub(crate) struct PlayerChild;

/// Gameplay component marker for runtime-spawned dynamic entities.
#[derive(Component, Debug)]
pub(crate) struct DynamicActor {
    pub(crate) id: u32,
}

/// Typed gameplay event sent in FixedUpdate and read in PostTransform.
#[derive(Event, Debug, Clone, Copy, PartialEq)]
pub(crate) struct ActorMoved {
    pub(crate) fixed_tick: u64,
    pub(crate) x: f32,
    pub(crate) z: f32,
}

/// Gameplay state and test-observable counters in the Runtime World.
#[derive(Resource, Debug, Default)]
pub(crate) struct ActorState {
    pub(crate) fixed_ticks_observed: u32,
    pub(crate) frame_updates: u32,
    pub(crate) press_edges: u32,
    pub(crate) release_edges: u32,
    pub(crate) last_cursor_delta: (f32, f32),
    pub(crate) left_clicks: u32,
    pub(crate) emitted: Vec<ActorMoved>,
    pub(crate) observed_moves: Vec<ActorMoved>,
    pub(crate) observed_player_global: [f32; 3],
    pub(crate) observed_child_global: [f32; 3],
    pub(crate) dynamic_spawned: u32,
    pub(crate) next_dynamic_id: u32,
}

/// Explicit user-defined FixedUpdate system sets (P6.2/P6.8 native sets).
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MovementSet;

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MessageSet;

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DynamicSet;

pub(crate) struct GameplayCounters {
    pub(crate) startup: AtomicUsize,
    pub(crate) shutdown: AtomicUsize,
}

/// Startup: spawn player + parented child and insert gameplay state using only
/// native `Commands` (deferred, applied at the end of the Startup schedule
/// before the initial PostUpdate).
fn spawn_player_actor(mut commands: Commands) {
    commands.insert_resource(ActorState::default());
    let player = commands
        .spawn((
            Name("runtime_player".into()),
            PlayerActor,
            Transform::from_translation(Vec3::new(PLAYER_START_X, 0.0, 0.0)),
        ))
        .id();
    commands.spawn((
        Name("runtime_player_child".into()),
        PlayerChild,
        Parent(player),
        Transform::from_translation(Vec3::from_array(CHILD_LOCAL_OFFSET)),
    ));
}

/// FixedUpdate movement: uses only `FixedInput` held state and `RuntimeTime`
/// fixed delta (never real OS time). Also counts Space press/release edges to
/// observe the P6.5 edge-latch contract.
fn move_player_actor(
    fixed: Res<FixedInput>,
    time: Res<RuntimeTime>,
    mut state: ResMut<ActorState>,
    mut players: Query<&mut Transform, With<PlayerActor>>,
) {
    state.fixed_ticks_observed += 1;
    if fixed.is_key_just_pressed(KeyCode::Space) {
        state.press_edges += 1;
    }
    if fixed.is_key_just_released(KeyCode::Space) {
        state.release_edges += 1;
    }
    let mut direction = Vec3::ZERO;
    if fixed.is_key_down(KeyCode::KeyD) {
        direction.x += 1.0;
    }
    if fixed.is_key_down(KeyCode::KeyA) {
        direction.x -= 1.0;
    }
    if fixed.is_key_down(KeyCode::KeyW) {
        direction.z -= 1.0;
    }
    if fixed.is_key_down(KeyCode::KeyS) {
        direction.z += 1.0;
    }
    let delta = direction * MOVE_SPEED * time.fixed_delta() as f32;
    for mut transform in &mut players {
        transform.translation += delta;
    }
}

/// FixedUpdate messaging: sends one typed event per tick after movement.
fn emit_actor_moved(
    time: Res<RuntimeTime>,
    players: Query<&Transform, With<PlayerActor>>,
    mut writer: EventWriter<ActorMoved>,
    mut state: ResMut<ActorState>,
) {
    let Ok(transform) = players.single() else {
        return;
    };
    let event = ActorMoved {
        fixed_tick: time.fixed_tick,
        x: transform.translation.x,
        z: transform.translation.z,
    };
    writer.write(event);
    state.emitted.push(event);
}

/// FixedUpdate entity lifecycle: E spawns a child dynamic entity, Q despawns
/// all dynamic entities, both through native `Commands`.
fn manage_dynamic_actors(
    fixed: Res<FixedInput>,
    mut commands: Commands,
    players: Query<Entity, With<PlayerActor>>,
    existing: Query<Entity, With<DynamicActor>>,
    mut state: ResMut<ActorState>,
) {
    if fixed.is_key_just_pressed(KeyCode::KeyE)
        && let Ok(player) = players.single()
    {
        let id = state.next_dynamic_id;
        state.next_dynamic_id += 1;
        state.dynamic_spawned += 1;
        commands.spawn((
            Name(format!("runtime_dynamic_{id}")),
            DynamicActor { id },
            Parent(player),
            Transform::from_translation(Vec3::new(0.0, 0.0, 1.0)),
        ));
    }
    if fixed.is_key_just_pressed(KeyCode::KeyQ) {
        for entity in &existing {
            commands.entity(entity).despawn();
        }
    }
}

/// Update: variable-frame input reaction through `InputFrame` (edges/deltas
/// are not multiplied by the number of FixedUpdate ticks).
fn observe_variable_input(frame: Res<InputFrame>, mut state: ResMut<ActorState>) {
    state.frame_updates += 1;
    state.last_cursor_delta = frame.cursor_delta();
    if frame.is_mouse_button_just_pressed(MouseButton::Left) {
        state.left_clicks += 1;
    }
}

/// PreTransform: deterministic local-transform preparation before the built-in
/// production propagation pass.
fn prepare_actor_pose(
    time: Res<RuntimeTime>,
    mut players: Query<&mut Transform, With<PlayerActor>>,
) {
    let lift = time.fixed_tick as f32 * LIFT_PER_TICK;
    for mut transform in &mut players {
        transform.translation.y = lift;
    }
}

/// PostTransform: reads propagated `GlobalTransform` values and consumes the
/// typed `ActorMoved` events with the native per-system reader cursor.
fn observe_propagated_actor(
    mut reader: EventReader<ActorMoved>,
    players: Query<&GlobalTransform, With<PlayerActor>>,
    children: Query<&GlobalTransform, With<PlayerChild>>,
    mut state: ResMut<ActorState>,
) {
    if let (Ok(player), Ok(child)) = (players.single(), children.single()) {
        state.observed_player_global = [player.0.w_axis.x, player.0.w_axis.y, player.0.w_axis.z];
        state.observed_child_global = [child.0.w_axis.x, child.0.w_axis.y, child.0.w_axis.z];
    }
    for event in reader.read() {
        state.observed_moves.push(*event);
    }
}

/// Build the reusable gameplay registration recipe used by every Play session.
pub(crate) fn gameplay_registration_with_counters() -> (RuntimeRegistration, Arc<GameplayCounters>)
{
    let counters = Arc::new(GameplayCounters {
        startup: AtomicUsize::new(0),
        shutdown: AtomicUsize::new(0),
    });
    let startup_counter = counters.clone();
    let shutdown_counter = counters.clone();
    let mut registration = RuntimeRegistration::new(move |schedules: &mut RuntimeSchedules| {
        schedules.configure_sets(
            RuntimePhase::FixedUpdate,
            (MovementSet, MessageSet, DynamicSet).chain(),
        );
        let startup = startup_counter.clone();
        schedules.add_systems(
            RuntimePhase::Startup,
            (
                move || {
                    startup.startup.fetch_add(1, Ordering::SeqCst);
                },
                spawn_player_actor,
            )
                .chain(),
        );
        schedules.add_systems(
            RuntimePhase::FixedUpdate,
            (
                move_player_actor.in_set(MovementSet),
                emit_actor_moved.in_set(MessageSet),
                manage_dynamic_actors.in_set(DynamicSet),
            ),
        );
        schedules.add_systems(RuntimePhase::Update, observe_variable_input);
        schedules.add_post_update_systems(TransformPhase::PreTransform, prepare_actor_pose);
        schedules.add_post_update_systems(TransformPhase::PostTransform, observe_propagated_actor);
        let shutdown = shutdown_counter.clone();
        schedules.add_systems(RuntimePhase::Shutdown, move || {
            shutdown.shutdown.fetch_add(1, Ordering::SeqCst);
        });
    });
    registration.add_message::<ActorMoved>();
    (registration, counters)
}

/// Public recipe wrapper without external counters.
pub(crate) fn gameplay_registration() -> RuntimeRegistration {
    gameplay_registration_with_counters().0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::resources::EngineMode;
    use crate::runtime::{
        GameplayRuntimeConfig, RuntimeControlError, RuntimeFrameStats, RuntimeLifecycleState,
        RuntimeStopOutcome, stop_runtime_session,
    };
    use bevy_ecs::event::Events;
    use bevy_ecs::query::Without;
    use bevy_ecs::schedule::Schedule;
    use bevy_ecs::system::Local;

    const EPS: f32 = 1e-4;

    fn approx(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < EPS,
            "expected {expected}, got {actual}"
        );
    }

    fn approx3(actual: [f32; 3], expected: [f32; 3]) {
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < EPS,
                "component {index}: expected {expected}, got {actual}"
            );
        }
    }

    fn start(registration: &RuntimeRegistration) -> GameplayRuntime {
        GameplayRuntime::new(&crate::scene::Scene::new(), Some(registration))
            .expect("vertical slice runtime must start")
    }

    fn fixed(runtime: &GameplayRuntime) -> f64 {
        runtime.config().fixed_timestep
    }

    fn press(collector: &mut InputCollector, key: KeyCode) {
        collector.process_event(PlatformInputEvent::KeyPressed { key, repeat: false }, false);
    }

    fn release(collector: &mut InputCollector, key: KeyCode) {
        collector.process_event(PlatformInputEvent::KeyReleased { key }, false);
    }

    fn publish(runtime: &mut GameplayRuntime, collector: &mut InputCollector) {
        let frame = collector.take_frame();
        runtime.publish_input_frame(frame);
    }

    fn pause_sync(runtime: &mut GameplayRuntime, collector: &mut InputCollector) {
        runtime.pause().expect("Pause from Running");
        collector.sync_gameplay_held_only();
        let held = collector.held_only_frame();
        runtime.publish_input_frame(held);
    }

    fn step_sync(runtime: &mut GameplayRuntime, collector: &mut InputCollector) {
        collector.sync_gameplay_held_only();
        let held = collector.held_only_frame();
        runtime.publish_input_frame(held);
        runtime.step().expect("Step from Paused");
    }

    fn resume_sync(runtime: &mut GameplayRuntime, collector: &mut InputCollector) {
        runtime.resume().expect("Resume from Paused");
        collector.sync_gameplay_held_only();
        let held = collector.held_only_frame();
        runtime.publish_input_frame(held);
    }

    fn entity_by_name(world: &mut World, name: &str) -> Entity {
        let mut query = world.query::<(Entity, &Name)>();
        query
            .iter(world)
            .find(|(_, entity_name)| entity_name.0 == name)
            .map(|(entity, _)| entity)
            .unwrap_or_else(|| panic!("missing entity named {name}"))
    }

    fn sorted_names(world: &mut World) -> Vec<String> {
        let mut query = world.query::<&Name>();
        let mut names: Vec<String> = query.iter(world).map(|name| name.0.clone()).collect();
        names.sort();
        names
    }

    fn dynamic_names(world: &mut World) -> Vec<String> {
        let mut query = world.query_filtered::<(Entity, &Name), With<DynamicActor>>();
        let mut names: Vec<String> = query.iter(world).map(|(_, name)| name.0.clone()).collect();
        names.sort();
        names
    }

    fn player_entity(runtime: &mut GameplayRuntime) -> Entity {
        let world = runtime.world_mut();
        let mut query = world.query_filtered::<Entity, With<PlayerActor>>();
        query.iter(world).next().expect("player entity must exist")
    }

    fn player_transform(runtime: &mut GameplayRuntime) -> Transform {
        let world = runtime.world_mut();
        let mut query = world.query_filtered::<&Transform, With<PlayerActor>>();
        *query
            .iter(world)
            .next()
            .expect("player Transform must exist")
    }

    fn player_global(runtime: &mut GameplayRuntime) -> [f32; 3] {
        let world = runtime.world_mut();
        let mut query = world.query_filtered::<&GlobalTransform, With<PlayerActor>>();
        let global = query
            .iter(world)
            .next()
            .expect("player GlobalTransform must exist");
        [global.0.w_axis.x, global.0.w_axis.y, global.0.w_axis.z]
    }

    fn child_global(runtime: &mut GameplayRuntime) -> [f32; 3] {
        let world = runtime.world_mut();
        let mut query = world.query_filtered::<&GlobalTransform, With<PlayerChild>>();
        let global = query
            .iter(world)
            .next()
            .expect("child GlobalTransform must exist");
        [global.0.w_axis.x, global.0.w_axis.y, global.0.w_axis.z]
    }

    fn count_propagation_systems(schedule: &Schedule) -> usize {
        schedule
            .systems()
            .expect("schedule must be initialized")
            .filter(|(_, system)| system.name().contains("propagate_transforms"))
            .count()
    }

    #[test]
    fn public_api_vertical_slice_startup_and_initial_propagation() {
        let (registration, counters) = gameplay_registration_with_counters();
        let mut runtime = start(&registration);

        assert_eq!(runtime.state(), RuntimeLifecycleState::Running);
        assert_eq!(counters.startup.load(Ordering::SeqCst), 1);
        assert_eq!(counters.shutdown.load(Ordering::SeqCst), 0);
        assert_eq!(
            count_propagation_systems(runtime.schedules().schedule(RuntimePhase::PostUpdate)),
            1,
            "exactly one built-in production propagation system is registered"
        );
        assert_eq!(
            runtime
                .schedules()
                .schedule(RuntimePhase::PostUpdate)
                .get_executor_kind(),
            ExecutorKind::SingleThreaded
        );

        {
            let world = runtime.world_mut();
            assert_eq!(
                sorted_names(world),
                vec!["runtime_player", "runtime_player_child"]
            );
            let player = entity_by_name(world, "runtime_player");
            let child = entity_by_name(world, "runtime_player_child");
            assert!(world.get::<PlayerActor>(player).is_some());
            assert!(world.get::<PlayerChild>(child).is_some());
            assert_eq!(
                world.get::<Parent>(child).map(|parent| parent.0),
                Some(player)
            );
            assert!(world.get::<GlobalTransform>(player).is_some());
            assert!(world.get::<GlobalTransform>(child).is_some());
            assert!(world.contains_resource::<Events<ActorMoved>>());
            assert!(world.contains_resource::<InputFrame>());
            assert!(world.contains_resource::<FixedInput>());
            assert!(world.contains_resource::<RuntimeTime>());
            assert!(world.contains_resource::<ActorState>());
            assert!(world.contains_resource::<PersistentIdRegistry>());
            assert!(
                !world.contains_resource::<EngineMode>(),
                "Runtime World never carries the Editor EngineMode"
            );
            let state = world.resource::<ActorState>();
            assert_eq!(state.fixed_ticks_observed, 0);
            assert_eq!(state.frame_updates, 0);
            assert!(state.emitted.is_empty());
            assert!(state.observed_moves.is_empty());
            approx3(state.observed_player_global, [PLAYER_START_X, 0.0, 0.0]);
            approx3(state.observed_child_global, [1.0, 1.0, 0.0]);
        }

        // Startup Commands (spawns + inserted resource) are visible to the
        // initial production propagation and to typed PostTransform.
        approx3(player_global(&mut runtime), [PLAYER_START_X, 0.0, 0.0]);
        approx3(child_global(&mut runtime), [1.0, 1.0, 0.0]);

        runtime.shutdown();
        assert_eq!(counters.shutdown.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn public_api_runtime_registration_exposes_sets_before_after_events_and_input() {
        use crate::runtime::{PostTransformSet, PreTransformSet, TransformPhase};
        use bevy_ecs::resource::Resource;
        use bevy_ecs::schedule::SystemSet;

        #[derive(Resource, Default)]
        struct ApiLog(Vec<&'static str>);

        #[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
        struct FirstSet;
        #[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
        struct SecondSet;

        fn first(mut log: ResMut<ApiLog>) {
            log.0.push("first");
        }
        fn second(mut log: ResMut<ApiLog>) {
            log.0.push("second");
        }
        fn third(mut log: ResMut<ApiLog>) {
            log.0.push("third");
        }
        fn pre(mut log: ResMut<ApiLog>) {
            log.0.push("pre");
        }
        fn post(
            mut log: ResMut<ApiLog>,
            _input: Res<InputFrame>,
            mut writer: EventWriter<ActorMoved>,
        ) {
            log.0.push("post");
            writer.write(ActorMoved {
                fixed_tick: 0,
                x: 0.0,
                z: 0.0,
            });
        }

        let mut registration = RuntimeRegistration::new(|schedules| {
            schedules.configure_sets(RuntimePhase::Update, (FirstSet, SecondSet).chain());
            schedules.add_systems(
                RuntimePhase::Update,
                (
                    third.after(second),
                    second.in_set(SecondSet),
                    first.in_set(FirstSet),
                ),
            );
            schedules.add_systems(RuntimePhase::Startup, |mut commands: Commands| {
                commands.insert_resource(ApiLog::default());
            });
            schedules
                .add_post_update_systems(TransformPhase::PreTransform, pre.in_set(PreTransformSet));
            schedules.add_post_update_systems(
                TransformPhase::PostTransform,
                post.in_set(PostTransformSet),
            );
        });
        registration.add_message::<ActorMoved>();
        assert_eq!(registration.message_count(), 1);

        let mut runtime = start(&registration);
        let dt = fixed(&runtime);
        runtime.advance_frame(dt * 0.25);
        {
            let state = runtime.world().resource::<ApiLog>();
            assert_eq!(
                state.0,
                vec!["pre", "post", "first", "second", "third", "pre", "post"],
                "Play runs the initial PostUpdate before the first Running frame"
            );
        }
        runtime.shutdown();
    }

    #[test]
    fn vertical_slice_fixed_input_moves_player_through_pre_propagation_post() {
        let (registration, _) = gameplay_registration_with_counters();
        let mut runtime = start(&registration);
        let mut collector = InputCollector::default();
        let dt = fixed(&runtime);

        press(&mut collector, KeyCode::KeyD);
        publish(&mut runtime, &mut collector);
        let stats = runtime.advance_frame(dt + 1e-12);
        assert_eq!(stats.fixed_steps, 1);

        let local = player_transform(&mut runtime);
        approx(local.translation.x, 1.1);
        approx(local.translation.y, LIFT_PER_TICK);
        approx(local.translation.z, 0.0);
        approx3(player_global(&mut runtime), [1.1, 0.25, 0.0]);
        approx3(child_global(&mut runtime), [1.1, 1.25, 0.0]);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.fixed_ticks_observed, 1);
            assert_eq!(state.frame_updates, 1);
            assert_eq!(state.emitted.len(), 1);
            assert_eq!(state.observed_moves, state.emitted);
            assert_eq!(state.emitted[0].fixed_tick, 1);
            approx(state.emitted[0].x, 1.1);
            approx(state.emitted[0].z, 0.0);
            approx3(state.observed_player_global, [1.1, 0.25, 0.0]);
            approx3(state.observed_child_global, [1.1, 1.25, 0.0]);
        }

        // Three fixed ticks in one application frame, with one Update and one
        // PostUpdate at the end.
        let stats = runtime.advance_frame(dt * 3.0 + 1e-12);
        assert_eq!(stats.fixed_steps, 3);
        let local = player_transform(&mut runtime);
        approx(local.translation.x, 1.4);
        approx(local.translation.y, 4.0 * LIFT_PER_TICK);
        approx3(player_global(&mut runtime), [1.4, 1.0, 0.0]);
        approx3(child_global(&mut runtime), [1.4, 2.0, 0.0]);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.fixed_ticks_observed, 4);
            assert_eq!(state.frame_updates, 2);
            assert_eq!(state.emitted.len(), 4);
            assert_eq!(state.observed_moves, state.emitted);
            assert_eq!(state.emitted[3].fixed_tick, 4);
            approx(state.emitted[3].x, 1.4);
            approx3(state.observed_player_global, [1.4, 1.0, 0.0]);
            approx3(state.observed_child_global, [1.4, 2.0, 0.0]);
        }

        // Zero-fixed frame: Update and PostUpdate run, no FixedUpdate, no
        // movement, no new event.
        release(&mut collector, KeyCode::KeyD);
        publish(&mut runtime, &mut collector);
        let stats = runtime.advance_frame(dt * 0.25);
        assert_eq!(stats.fixed_steps, 0);
        approx(player_transform(&mut runtime).translation.x, 1.4);
        approx3(player_global(&mut runtime), [1.4, 1.0, 0.0]);
        approx3(child_global(&mut runtime), [1.4, 2.0, 0.0]);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.fixed_ticks_observed, 4);
            assert_eq!(state.frame_updates, 3);
            assert_eq!(state.emitted.len(), 4);
            assert_eq!(state.observed_moves.len(), 4);
        }

        // Next frame runs one tick with the key released; PreTransform still
        // lifts the current tick and PostTransform sees the new hierarchy.
        let stats = runtime.advance_frame(dt + 1e-12);
        assert_eq!(stats.fixed_steps, 1);
        approx(player_transform(&mut runtime).translation.x, 1.4);
        approx3(player_global(&mut runtime), [1.4, 1.25, 0.0]);
        approx3(child_global(&mut runtime), [1.4, 2.25, 0.0]);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.fixed_ticks_observed, 5);
            assert_eq!(state.emitted.len(), 5);
            assert_eq!(state.observed_moves, state.emitted);
            assert_eq!(state.emitted[4].fixed_tick, 5);
            approx3(state.observed_child_global, [1.4, 2.25, 0.0]);
        }

        runtime.shutdown();
    }

    #[test]
    fn vertical_slice_input_edges_and_held_state_semantics() {
        let (registration, _) = gameplay_registration_with_counters();
        let mut runtime = start(&registration);
        let mut collector = InputCollector::default();
        let dt = fixed(&runtime);

        // Short Space press and release with zero fixed ticks: both edges are
        // latched into the next 3-tick batch (P6.5 semantics).
        press(&mut collector, KeyCode::Space);
        publish(&mut runtime, &mut collector);
        let stats = runtime.advance_frame(dt * 0.25);
        assert_eq!(stats.fixed_steps, 0);
        assert_eq!(runtime.world().resource::<ActorState>().press_edges, 0);

        release(&mut collector, KeyCode::Space);
        publish(&mut runtime, &mut collector);
        let stats = runtime.advance_frame(dt * 0.25);
        assert_eq!(stats.fixed_steps, 0);

        let stats = runtime.advance_frame(dt * 3.0 + 1e-12);
        assert_eq!(stats.fixed_steps, 3);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.fixed_ticks_observed, 3);
            assert_eq!(state.press_edges, 3, "every tick sees the latched press");
            assert_eq!(
                state.release_edges, 3,
                "every tick sees the latched release"
            );
        }
        // Next tick has no repeated edges.
        runtime.advance_frame(dt + 1e-12);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.fixed_ticks_observed, 4);
            assert_eq!(state.press_edges, 3);
            assert_eq!(state.release_edges, 3);
        }

        // Held key affects every fixed tick while held.
        press(&mut collector, KeyCode::KeyA);
        publish(&mut runtime, &mut collector);
        let stats = runtime.advance_frame(dt * 2.0 + 1e-12);
        assert_eq!(stats.fixed_steps, 2);
        approx(player_transform(&mut runtime).translation.x, 1.0 - 0.2);
        runtime.advance_frame(dt + 1e-12);
        approx(player_transform(&mut runtime).translation.x, 1.0 - 0.3);
        release(&mut collector, KeyCode::KeyA);
        publish(&mut runtime, &mut collector);
        runtime.advance_frame(dt * 0.25);
        approx(player_transform(&mut runtime).translation.x, 0.7);
        runtime.advance_frame(dt + 1e-12);
        approx(player_transform(&mut runtime).translation.x, 0.7);

        // One press in one frame with 3 fixed ticks: each tick sees the same
        // just_pressed edge, and the next batch does not repeat it.
        press(&mut collector, KeyCode::Space);
        publish(&mut runtime, &mut collector);
        let stats = runtime.advance_frame(dt * 3.0 + 1e-12);
        assert_eq!(stats.fixed_steps, 3);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.press_edges, 6);
        }
        runtime.advance_frame(dt + 1e-12);
        assert_eq!(runtime.world().resource::<ActorState>().press_edges, 6);

        runtime.shutdown();
    }

    #[test]
    fn vertical_slice_input_frame_reaction_is_per_frame_not_per_fixed_tick() {
        let (registration, _) = gameplay_registration_with_counters();
        let mut runtime = start(&registration);
        let mut collector = InputCollector::default();
        let dt = fixed(&runtime);

        collector.process_event(PlatformInputEvent::CursorMoved { x: 10.0, y: 20.0 }, false);
        collector.process_event(PlatformInputEvent::CursorMoved { x: 14.0, y: 18.0 }, false);
        collector.process_event(PlatformInputEvent::CursorMoved { x: 16.0, y: 18.0 }, false);
        collector.process_event(
            PlatformInputEvent::MouseButtonPressed(MouseButton::Left),
            false,
        );
        publish(&mut runtime, &mut collector);
        let stats = runtime.advance_frame(dt * 3.0 + 1e-12);
        assert_eq!(stats.fixed_steps, 3);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.frame_updates, 1, "Update runs once per frame");
            assert_eq!(state.left_clicks, 1, "click is not multiplied by ticks");
            assert_eq!(state.last_cursor_delta, (6.0, -2.0));
        }

        publish(&mut runtime, &mut collector);
        runtime.advance_frame(dt * 0.25);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.frame_updates, 2);
            assert_eq!(state.left_clicks, 1);
            assert_eq!(state.last_cursor_delta, (0.0, 0.0));
        }

        publish(&mut runtime, &mut collector);
        runtime.advance_frame(dt * 3.0 + 1e-12);
        assert_eq!(runtime.world().resource::<ActorState>().left_clicks, 1);
        runtime.shutdown();
    }

    #[test]
    fn vertical_slice_messaging_cursor_no_loss_no_duplication_multiple_frames() {
        let (registration, _) = gameplay_registration_with_counters();
        let mut runtime = start(&registration);
        let mut collector = InputCollector::default();
        let dt = fixed(&runtime);

        press(&mut collector, KeyCode::KeyW);
        publish(&mut runtime, &mut collector);
        let stats = runtime.advance_frame(dt * 2.0 + 1e-12);
        assert_eq!(stats.fixed_steps, 2);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.emitted.len(), 2);
            assert_eq!(state.observed_moves, state.emitted);
            assert_eq!(state.emitted[0].fixed_tick, 1);
            assert_eq!(state.emitted[1].fixed_tick, 2);
            approx(state.emitted[0].z, -0.1);
            approx(state.emitted[1].z, -0.2);
        }

        // Zero-fixed frame does not duplicate or lose messages.
        release(&mut collector, KeyCode::KeyW);
        publish(&mut runtime, &mut collector);
        runtime.advance_frame(dt * 0.25);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.emitted.len(), 2);
            assert_eq!(state.observed_moves.len(), 2);
            assert_eq!(state.observed_moves, state.emitted);
        }

        // Several application frames: one new event per tick, each read once.
        publish(&mut runtime, &mut collector);
        runtime.advance_frame(dt + 1e-12);
        runtime.advance_frame(dt + 1e-12);
        runtime.advance_frame(dt + 1e-12);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.emitted.len(), 5);
            assert_eq!(state.observed_moves, state.emitted);
            for (index, event) in state.observed_moves.iter().enumerate() {
                assert_eq!(event.fixed_tick, index as u64 + 1);
            }
            approx(state.observed_moves[4].z, -0.2);
            approx3(state.observed_player_global, [1.0, 1.25, -0.2]);
            approx3(state.observed_child_global, [1.0, 2.25, -0.2]);
        }
        runtime.shutdown();
    }

    #[test]
    fn vertical_slice_dynamic_entities_spawn_despawn_and_stop_cleanup() {
        let (registration, counters) = gameplay_registration_with_counters();
        let mut runtime = start(&registration);
        let mut collector = InputCollector::default();
        let dt = fixed(&runtime);

        // Spawn via Commands in FixedUpdate: visible to the same frame's
        // PostUpdate propagation.
        press(&mut collector, KeyCode::KeyE);
        publish(&mut runtime, &mut collector);
        runtime.advance_frame(dt * 0.25);
        assert!(dynamic_names(runtime.world_mut()).is_empty());
        let stats = runtime.advance_frame(dt + 1e-12);
        assert_eq!(stats.fixed_steps, 1);
        {
            let world = runtime.world_mut();
            assert_eq!(dynamic_names(world), vec!["runtime_dynamic_0"]);
            let player = entity_by_name(world, "runtime_player");
            let dynamic = entity_by_name(world, "runtime_dynamic_0");
            assert_eq!(
                world.get::<Parent>(dynamic).map(|parent| parent.0),
                Some(player)
            );
            assert!(world.get::<DynamicActor>(dynamic).is_some());
            assert_eq!(
                world.get::<Transform>(dynamic).unwrap().translation,
                Vec3::new(0.0, 0.0, 1.0)
            );
            let global = world
                .get::<GlobalTransform>(dynamic)
                .expect("fixed-update spawn must be propagated in the same PostUpdate");
            approx(global.0.w_axis.x, 1.0);
            approx(global.0.w_axis.y, 0.25);
            approx(global.0.w_axis.z, 1.0);
        }
        assert_eq!(runtime.world().resource::<ActorState>().dynamic_spawned, 1);
        release(&mut collector, KeyCode::KeyE);
        publish(&mut runtime, &mut collector);
        runtime.advance_frame(dt + 1e-12);
        assert_eq!(dynamic_names(runtime.world_mut()).len(), 1);

        // Despawn via Commands: visible in the same frame's PostUpdate.
        press(&mut collector, KeyCode::KeyQ);
        publish(&mut runtime, &mut collector);
        runtime.advance_frame(dt + 1e-12);
        assert!(dynamic_names(runtime.world_mut()).is_empty());
        release(&mut collector, KeyCode::KeyQ);
        publish(&mut runtime, &mut collector);
        runtime.advance_frame(dt + 1e-12);
        assert!(dynamic_names(runtime.world_mut()).is_empty());

        // Repeated spawn/despawn cycles.
        for cycle in 0..3u32 {
            press(&mut collector, KeyCode::KeyE);
            publish(&mut runtime, &mut collector);
            runtime.advance_frame(dt + 1e-12);
            assert_eq!(dynamic_names(runtime.world_mut()).len(), 1);
            release(&mut collector, KeyCode::KeyE);
            publish(&mut runtime, &mut collector);
            runtime.advance_frame(dt + 1e-12);
            assert_eq!(dynamic_names(runtime.world_mut()).len(), 1);
            press(&mut collector, KeyCode::KeyQ);
            publish(&mut runtime, &mut collector);
            runtime.advance_frame(dt + 1e-12);
            assert!(
                dynamic_names(runtime.world_mut()).is_empty(),
                "cycle {cycle}: despawn must remove dynamic entities"
            );
            release(&mut collector, KeyCode::KeyQ);
            publish(&mut runtime, &mut collector);
            runtime.advance_frame(dt + 1e-12);
        }

        // Stop while dynamic entities exist; next Play must not inherit them.
        press(&mut collector, KeyCode::KeyE);
        publish(&mut runtime, &mut collector);
        runtime.advance_frame(dt + 1e-12);
        assert_eq!(dynamic_names(runtime.world_mut()).len(), 1);
        let mut slot = Some(runtime);
        assert_eq!(stop_runtime_session(&mut slot), RuntimeStopOutcome::Stopped);
        assert_eq!(counters.shutdown.load(Ordering::SeqCst), 1);
        assert!(slot.is_none());

        let mut fresh = start(&registration);
        assert_eq!(counters.startup.load(Ordering::SeqCst), 2);
        {
            let world = fresh.world_mut();
            assert!(dynamic_names(world).is_empty());
            assert_eq!(
                sorted_names(world),
                vec!["runtime_player", "runtime_player_child"]
            );
            let state = world.resource::<ActorState>();
            assert!(state.emitted.is_empty());
            assert!(state.observed_moves.is_empty());
            assert_eq!(state.dynamic_spawned, 0);
            assert_eq!(state.next_dynamic_id, 0);
        }
        approx(player_transform(&mut fresh).translation.x, PLAYER_START_X);
        assert_eq!(fresh.time().fixed_tick, 0);
        fresh.shutdown();
        assert_eq!(counters.shutdown.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn vertical_slice_pause_step_resume_stop_contract() {
        let (registration, counters) = gameplay_registration_with_counters();
        let mut runtime = start(&registration);
        let mut collector = InputCollector::default();
        let dt = fixed(&runtime);

        press(&mut collector, KeyCode::KeyD);
        publish(&mut runtime, &mut collector);
        runtime.advance_frame(dt + 1e-12);
        let player_before = player_entity(&mut runtime);
        approx(player_transform(&mut runtime).translation.x, 1.1);
        assert_eq!(
            runtime
                .world()
                .resource::<ActorState>()
                .observed_moves
                .len(),
            1
        );
        assert_eq!(runtime.world().resource::<ActorState>().frame_updates, 1);

        // Pause: same Runtime World, no automatic execution, no state change.
        pause_sync(&mut runtime, &mut collector);
        assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
        let frozen_time = runtime.time().clone();
        let frozen_stats = runtime.advance_frame(dt * 3.0 + 1e-9);
        assert_eq!(frozen_stats, RuntimeFrameStats::default());
        assert_eq!(runtime.time(), &frozen_time);
        approx(player_transform(&mut runtime).translation.x, 1.1);
        assert_eq!(
            runtime
                .world()
                .resource::<ActorState>()
                .fixed_ticks_observed,
            1
        );
        assert_eq!(
            runtime
                .world()
                .resource::<ActorState>()
                .observed_moves
                .len(),
            1
        );
        assert_eq!(runtime.world().resource::<ActorState>().frame_updates, 1);

        // Paused input edges (Space press/release) must not replay on Step or
        // Resume.
        press(&mut collector, KeyCode::Space);
        publish(&mut runtime, &mut collector);
        release(&mut collector, KeyCode::Space);
        publish(&mut runtime, &mut collector);

        // Step: exactly one fixed tick + PostUpdate, no Update, stays Paused.
        step_sync(&mut runtime, &mut collector);
        assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
        approx(player_transform(&mut runtime).translation.x, 1.2);
        approx(player_global(&mut runtime)[1], 2.0 * LIFT_PER_TICK);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.fixed_ticks_observed, 2);
            assert_eq!(state.frame_updates, 1, "Step never runs variable Update");
            assert_eq!(state.observed_moves.len(), 2);
            assert_eq!(state.press_edges, 0);
            assert_eq!(state.release_edges, 0);
        }
        assert_eq!(runtime.time().fixed_tick, 2);
        assert_eq!(
            runtime.time().frame_number,
            2,
            "Running frame + explicit Step"
        );
        assert!(
            (runtime.time().elapsed - dt).abs() < 1e-12,
            "Step adds no real frame delta to elapsed"
        );

        step_sync(&mut runtime, &mut collector);
        approx(player_transform(&mut runtime).translation.x, 1.3);
        assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
        assert_eq!(runtime.time().fixed_tick, 3);
        assert_eq!(runtime.world().resource::<ActorState>().frame_updates, 1);

        // Resume: same World and entities, no Startup rerun, no paused burst.
        release(&mut collector, KeyCode::KeyD);
        resume_sync(&mut runtime, &mut collector);
        assert_eq!(runtime.state(), RuntimeLifecycleState::Running);
        assert_eq!(counters.startup.load(Ordering::SeqCst), 1);
        assert_eq!(player_entity(&mut runtime), player_before);
        approx(player_transform(&mut runtime).translation.x, 1.3);
        let stats = runtime.advance_frame(dt + 1e-12);
        assert_eq!(stats.fixed_steps, 1);
        approx(player_transform(&mut runtime).translation.x, 1.3);
        {
            let state = runtime.world().resource::<ActorState>();
            assert_eq!(state.fixed_ticks_observed, 4);
            assert_eq!(state.frame_updates, 2);
            assert_eq!(state.observed_moves.len(), 4);
            assert_eq!(state.press_edges, 0);
            assert_eq!(state.release_edges, 0);
        }

        // Stop runs Shutdown once, destroys the World, repeated Stop is safe.
        let mut slot = Some(runtime);
        assert_eq!(stop_runtime_session(&mut slot), RuntimeStopOutcome::Stopped);
        assert!(slot.is_none());
        assert_eq!(counters.shutdown.load(Ordering::SeqCst), 1);
        assert_eq!(
            stop_runtime_session(&mut slot),
            RuntimeStopOutcome::AlreadyStopped
        );
        assert_eq!(counters.shutdown.load(Ordering::SeqCst), 1);

        // Fresh Play after Stop starts clean.
        let mut fresh = start(&registration);
        approx(player_transform(&mut fresh).translation.x, PLAYER_START_X);
        assert_eq!(fresh.time().fixed_tick, 0);
        assert_eq!(fresh.world().resource::<ActorState>().frame_updates, 0);
        assert!(
            fresh
                .world()
                .resource::<ActorState>()
                .observed_moves
                .is_empty()
        );
        assert_eq!(counters.startup.load(Ordering::SeqCst), 2);
        fresh.shutdown();
        assert_eq!(counters.shutdown.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn vertical_slice_ten_play_pause_step_resume_stop_cycles_fresh_state() {
        let (registration, counters) = gameplay_registration_with_counters();
        for cycle in 0..10usize {
            let mut runtime = start(&registration);
            assert_eq!(counters.startup.load(Ordering::SeqCst), cycle * 2 + 1);
            assert_eq!(counters.shutdown.load(Ordering::SeqCst), cycle * 2);

            let mut collector = InputCollector::default();
            let dt = fixed(&runtime);
            press(&mut collector, KeyCode::KeyD);
            publish(&mut runtime, &mut collector);
            let stats = runtime.advance_frame(dt * 2.0 + 1e-12);
            assert_eq!(stats.fixed_steps, 2);
            approx(player_transform(&mut runtime).translation.x, 1.2);
            assert_eq!(
                runtime
                    .world()
                    .resource::<ActorState>()
                    .observed_moves
                    .len(),
                2
            );

            pause_sync(&mut runtime, &mut collector);
            assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
            assert_eq!(
                runtime.advance_frame(dt * 3.0),
                RuntimeFrameStats::default()
            );
            step_sync(&mut runtime, &mut collector);
            assert_eq!(runtime.state(), RuntimeLifecycleState::Paused);
            approx(player_transform(&mut runtime).translation.x, 1.3);
            assert_eq!(runtime.time().fixed_tick, 3);

            resume_sync(&mut runtime, &mut collector);
            let stats = runtime.advance_frame(dt + 1e-12);
            assert_eq!(stats.fixed_steps, 1);
            approx(player_transform(&mut runtime).translation.x, 1.4);

            press(&mut collector, KeyCode::KeyE);
            publish(&mut runtime, &mut collector);
            runtime.advance_frame(dt + 1e-12);
            assert_eq!(dynamic_names(runtime.world_mut()).len(), 1);
            assert_eq!(runtime.world().resource::<ActorState>().dynamic_spawned, 1);

            let mut slot = Some(runtime);
            assert_eq!(stop_runtime_session(&mut slot), RuntimeStopOutcome::Stopped);
            assert_eq!(counters.shutdown.load(Ordering::SeqCst), cycle * 2 + 1);

            let mut fresh = start(&registration);
            assert_eq!(counters.startup.load(Ordering::SeqCst), cycle * 2 + 2);
            {
                let world = fresh.world_mut();
                assert!(dynamic_names(world).is_empty());
                assert_eq!(
                    sorted_names(world),
                    vec!["runtime_player", "runtime_player_child"]
                );
                let state = world.resource::<ActorState>();
                assert!(state.emitted.is_empty());
                assert!(state.observed_moves.is_empty());
                assert_eq!(state.fixed_ticks_observed, 0);
                assert_eq!(state.frame_updates, 0);
                assert_eq!(state.press_edges, 0);
                assert_eq!(state.dynamic_spawned, 0);
            }
            approx(player_transform(&mut fresh).translation.x, PLAYER_START_X);
            assert_eq!(fresh.time().fixed_tick, 0);
            assert_eq!(fresh.time().frame_number, 0);
            assert_eq!(fresh.time().elapsed, 0.0);
            fresh.shutdown();
            assert_eq!(counters.shutdown.load(Ordering::SeqCst), cycle * 2 + 2);
        }
        assert_eq!(counters.startup.load(Ordering::SeqCst), 20);
        assert_eq!(counters.shutdown.load(Ordering::SeqCst), 20);
    }

    // --- Native Commands / deferred boundary audit ----------------------------

    #[derive(Component, Debug)]
    struct FixedProbe;

    #[derive(Component, Debug)]
    struct UpdateProbe;

    #[derive(Resource, Default)]
    struct BoundaryState {
        fixed_ticks: u32,
        ordered_spawn_seen: bool,
        ordered_despawn_seen: bool,
        update_spawn_seen: bool,
        update_despawn_seen: bool,
        post_fixed_global_seen: bool,
        post_fixed_despawn_seen: bool,
        post_update_global_seen: bool,
    }

    fn boundary_fixed_system(
        time: Res<RuntimeTime>,
        mut commands: Commands,
        existing: Query<Entity, With<FixedProbe>>,
        mut state: ResMut<BoundaryState>,
    ) {
        state.fixed_ticks += 1;
        if time.fixed_tick == 1 {
            commands.spawn((
                Name("fixed_probe".into()),
                FixedProbe,
                Transform::from_translation(Vec3::new(4.0, 0.0, 0.0)),
            ));
        } else if time.fixed_tick == 2 {
            for entity in &existing {
                commands.entity(entity).despawn();
            }
        }
    }

    fn boundary_fixed_observer(
        time: Res<RuntimeTime>,
        probes: Query<&FixedProbe>,
        mut state: ResMut<BoundaryState>,
    ) {
        if time.fixed_tick == 1 {
            state.ordered_spawn_seen = !probes.iter().next().is_none();
        }
        if time.fixed_tick == 2 {
            state.ordered_despawn_seen = probes.iter().next().is_none();
        }
    }

    fn boundary_update_system(
        time: Res<RuntimeTime>,
        mut commands: Commands,
        fixed_probes: Query<&FixedProbe>,
        update_probes: Query<&UpdateProbe>,
        mut state: ResMut<BoundaryState>,
    ) {
        if time.fixed_tick == 1 {
            state.update_spawn_seen = !fixed_probes.is_empty();
            commands.spawn((
                Name("update_probe".into()),
                UpdateProbe,
                Transform::from_translation(Vec3::new(8.0, 0.0, 0.0)),
            ));
        } else if time.fixed_tick == 2 {
            state.update_despawn_seen = fixed_probes.is_empty();
        }
        let _ = update_probes;
    }

    fn boundary_post_transform(
        time: Res<RuntimeTime>,
        fixed_globals: Query<&GlobalTransform, With<FixedProbe>>,
        update_globals: Query<&GlobalTransform, With<UpdateProbe>>,
        mut state: ResMut<BoundaryState>,
    ) {
        if time.fixed_tick == 1 {
            state.post_fixed_global_seen = fixed_globals
                .iter()
                .next()
                .is_some_and(|global| (global.0.w_axis.x - 4.0).abs() < EPS);
            state.post_update_global_seen = update_globals
                .iter()
                .next()
                .is_some_and(|global| (global.0.w_axis.x - 8.0).abs() < EPS);
        }
        if time.fixed_tick == 2 {
            state.post_fixed_despawn_seen = fixed_globals.iter().next().is_none();
        }
    }

    #[test]
    fn deferred_boundaries_fixed_update_update_and_post_update_same_frame() {
        let registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Startup, |mut commands: Commands| {
                commands.insert_resource(BoundaryState::default());
            });
            schedules.add_systems(
                RuntimePhase::FixedUpdate,
                (
                    boundary_fixed_system,
                    boundary_fixed_observer.after(boundary_fixed_system),
                ),
            );
            schedules.add_systems(RuntimePhase::Update, boundary_update_system);
            schedules
                .add_post_update_systems(TransformPhase::PostTransform, boundary_post_transform);
        });
        let mut runtime = start(&registration);
        let dt = fixed(&runtime);

        // Tick 1: FixedUpdate spawns; ordered observer sees it; Update and
        // PostUpdate see it, and PostUpdate propagation computed its global.
        let stats = runtime.advance_frame(dt + 1e-12);
        assert_eq!(stats.fixed_steps, 1);
        {
            let state = runtime.world().resource::<BoundaryState>();
            assert_eq!(state.fixed_ticks, 1);
            assert!(
                state.ordered_spawn_seen,
                "ordered FixedUpdate consumer sees spawn"
            );
            assert!(state.update_spawn_seen, "Update sees FixedUpdate spawn");
            assert!(
                state.post_fixed_global_seen,
                "PostUpdate sees FixedUpdate spawn global"
            );
            assert!(
                state.post_update_global_seen,
                "PostUpdate sees Update spawn global"
            );
        }

        // Tick 2: FixedUpdate despawns; ordered observer sees removal; Update
        // and PostUpdate see the entity gone.
        let stats = runtime.advance_frame(dt + 1e-12);
        assert_eq!(stats.fixed_steps, 1);
        {
            let state = runtime.world().resource::<BoundaryState>();
            assert_eq!(state.fixed_ticks, 2);
            assert!(state.ordered_despawn_seen, "ordered consumer sees despawn");
            assert!(state.update_despawn_seen, "Update sees despawn");
            assert!(state.post_fixed_despawn_seen, "PostUpdate sees despawn");
        }
        runtime.shutdown();
    }

    #[derive(Component, Debug)]
    struct PreProbe;

    #[derive(Resource, Default)]
    struct PreSpawnState {
        spawned: bool,
        post_global_seen: bool,
    }

    fn pre_transform_spawner(mut commands: Commands, mut state: ResMut<PreSpawnState>) {
        if !state.spawned {
            commands.spawn((
                Name("pre_probe".into()),
                PreProbe,
                Transform::from_translation(Vec3::new(5.0, 0.0, 0.0)),
            ));
            state.spawned = true;
        }
    }

    fn pre_spawn_post_observer(
        globals: Query<&GlobalTransform, With<PreProbe>>,
        mut state: ResMut<PreSpawnState>,
    ) {
        state.post_global_seen = globals
            .iter()
            .next()
            .is_some_and(|global| (global.0.w_axis.x - 5.0).abs() < EPS);
    }

    #[test]
    fn deferred_boundary_pre_transform_commands_apply_before_same_frame_propagation() {
        let registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Startup, |mut commands: Commands| {
                commands.insert_resource(PreSpawnState::default());
            });
            schedules.add_post_update_systems(TransformPhase::PreTransform, pre_transform_spawner);
            schedules
                .add_post_update_systems(TransformPhase::PostTransform, pre_spawn_post_observer);
        });
        // The initial Play PostUpdate is a real PreTransform -> propagation ->
        // PostTransform pass; PreTransform Commands must be visible to the
        // exclusive production propagation in that same PostUpdate.
        let mut runtime = start(&registration);
        {
            let state = runtime.world().resource::<PreSpawnState>();
            assert!(state.spawned);
            assert!(
                state.post_global_seen,
                "PreTransform Commands must be applied before same-frame propagation"
            );
        }
        let world = runtime.world_mut();
        let mut query = world.query_filtered::<&GlobalTransform, With<PreProbe>>();
        let global = query.iter(world).next().expect("PreProbe propagated");
        approx(global.0.w_axis.x, 5.0);
        runtime.shutdown();
    }

    #[derive(Component, Debug)]
    struct PostProbe;

    #[derive(Resource, Default)]
    struct PostSpawnState {
        spawned: bool,
        observer_runs: u32,
        entity_seen: bool,
        global_seen: bool,
    }

    fn post_transform_spawner(mut commands: Commands, mut state: ResMut<PostSpawnState>) {
        if !state.spawned {
            commands.spawn((
                Name("post_probe".into()),
                PostProbe,
                Transform::from_translation(Vec3::new(7.0, 0.0, 0.0)),
            ));
            state.spawned = true;
        }
    }

    fn post_spawn_observer(
        entities: Query<Entity, With<PostProbe>>,
        globals: Query<&GlobalTransform, With<PostProbe>>,
        mut state: ResMut<PostSpawnState>,
    ) {
        state.observer_runs += 1;
        state.entity_seen = !entities.is_empty();
        state.global_seen = globals.iter().next().is_some();
    }

    #[test]
    fn deferred_boundary_post_transform_commands_flush_but_propagate_next_frame() {
        let registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Startup, |mut commands: Commands| {
                commands.insert_resource(PostSpawnState::default());
            });
            schedules.add_post_update_systems(
                TransformPhase::PostTransform,
                (
                    post_transform_spawner,
                    post_spawn_observer.after(post_transform_spawner),
                ),
            );
        });
        let mut runtime = start(&registration);
        // Initial Play PostUpdate: PostTransform spawn is applied before the
        // ordered PostTransform observer (native auto-apply-deferred edge), but
        // propagation already ran before PostTransformSet, so no GlobalTransform
        // exists yet in this frame.
        {
            let state = runtime.world().resource::<PostSpawnState>();
            assert_eq!(state.observer_runs, 1);
            assert!(
                state.entity_seen,
                "ordered PostTransform consumer sees spawn"
            );
            assert!(
                !state.global_seen,
                "PostTransform spawn is not propagated same frame"
            );
        }
        let dt = fixed(&runtime);
        runtime.advance_frame(dt * 0.25);
        // Next Running frame's PostUpdate propagation includes the entity.
        {
            let state = runtime.world().resource::<PostSpawnState>();
            assert_eq!(state.observer_runs, 2);
            assert!(state.entity_seen);
            assert!(
                state.global_seen,
                "next frame propagation includes PostTransform spawn"
            );
        }
        let world = runtime.world_mut();
        let mut query = world.query_filtered::<&GlobalTransform, With<PostProbe>>();
        let global = query
            .iter(world)
            .next()
            .expect("PostProbe propagated next frame");
        approx(global.0.w_axis.x, 7.0);
        runtime.shutdown();
    }

    #[derive(Resource, Default)]
    struct TickLog(Vec<u32>);

    #[test]
    fn deferred_boundary_unordered_system_has_no_sync_until_schedule_end() {
        fn spawner(mut commands: Commands, mut ticks: ResMut<TickLog>) {
            ticks.0.push(1);
            commands.spawn((Name("unordered_probe".into()), FixedProbe));
        }
        fn unordered_reader(query: Query<&FixedProbe>, mut sees: ResMut<TickLog>) {
            if !query.is_empty() {
                sees.0.push(99);
            }
        }
        let registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Startup, |mut commands: Commands| {
                commands.insert_resource(TickLog::default());
            });
            // No ordering edge: the first system is deferred; there is no
            // public guarantee that an unordered same-schedule system sees the
            // spawn. We only assert the schedule-end flush guarantee below.
            schedules.add_systems(RuntimePhase::FixedUpdate, spawner);
            schedules.add_systems(RuntimePhase::Update, unordered_reader);
        });
        let mut runtime = start(&registration);
        let dt = fixed(&runtime);
        runtime.advance_frame(dt + 1e-12);
        // FixedUpdate ends -> Commands flush -> Update runs afterwards and sees
        // the spawned entity regardless of same-schedule ordering.
        assert_eq!(runtime.world().resource::<TickLog>().0, vec![1, 99]);
        runtime.shutdown();
    }

    #[test]
    fn commands_are_runtime_world_only_and_player_components_absent_in_editor_world() {
        let (registration, _) = gameplay_registration_with_counters();
        let scene = crate::scene::Scene::new();
        let mut runtime = start(&registration);
        let mut collector = InputCollector::default();
        let dt = fixed(&runtime);
        press(&mut collector, KeyCode::KeyE);
        publish(&mut runtime, &mut collector);
        runtime.advance_frame(dt + 1e-12);
        assert_eq!(dynamic_names(runtime.world_mut()).len(), 1);

        let mut editor_world = World::new();
        editor_world.insert_resource(PersistentIdRegistry::default());
        editor_world.insert_resource(EngineMode::Editor);
        let editor_entities = crate::scene::spawn_scene_into_world(&scene, &mut editor_world)
            .expect("empty scene spawns");
        assert!(editor_entities.is_empty());
        assert!(!editor_world.contains_resource::<Events<ActorMoved>>());
        assert!(!editor_world.contains_resource::<InputFrame>());
        assert!(!editor_world.contains_resource::<FixedInput>());
        assert!(!editor_world.contains_resource::<ActorState>());
        let player_count = editor_world
            .query_filtered::<Entity, With<PlayerActor>>()
            .iter(&editor_world)
            .count();
        assert_eq!(player_count, 0);
        let dynamic_count = editor_world
            .query_filtered::<Entity, (With<DynamicActor>, Without<PlayerActor>)>()
            .iter(&editor_world)
            .count();
        assert_eq!(dynamic_count, 0);
        runtime.shutdown();
    }

    #[test]
    fn vertical_slice_custom_config_and_typed_phase_runtime_is_available_publicly() {
        let (registration, _) = gameplay_registration_with_counters();
        let config = GameplayRuntimeConfig::new(1.0 / 120.0, 0.25, 4);
        let mut runtime =
            GameplayRuntime::with_config(&crate::scene::Scene::new(), Some(&registration), config)
                .expect("custom config runtime");
        let dt = fixed(&runtime);
        assert_eq!(dt, 1.0 / 120.0);
        let mut collector = InputCollector::default();
        press(&mut collector, KeyCode::KeyD);
        publish(&mut runtime, &mut collector);
        runtime.advance_frame(dt + 1e-12);
        approx(player_transform(&mut runtime).translation.x, 1.05);
        assert!(matches!(runtime.pause(), Ok(())));
        assert_eq!(
            runtime.resume().and_then(|_| runtime.resume()),
            Err(RuntimeControlError::ResumeWhileRunning)
        );
        runtime.shutdown();
    }

    #[test]
    fn local_state_is_retained_across_frames_without_changing_public_contract() {
        fn count(mut local: Local<u64>, mut state: ResMut<TickLog>) {
            *local += 1;
            state.0.push(*local as u32);
        }
        let registration = RuntimeRegistration::new(|schedules| {
            schedules.add_systems(RuntimePhase::Startup, |mut commands: Commands| {
                commands.insert_resource(TickLog::default());
            });
            schedules.add_systems(RuntimePhase::Update, count);
        });
        let mut runtime = start(&registration);
        let dt = fixed(&runtime);
        runtime.advance_frame(dt * 0.25);
        runtime.advance_frame(dt * 0.25);
        assert_eq!(runtime.world().resource::<TickLog>().0, vec![1, 2]);
        runtime.shutdown();
    }
}
