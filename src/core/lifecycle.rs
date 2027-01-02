use super::resources::{EngineMode, EngineTime};
use crate::runtime::{RuntimeBuildError, RuntimePhase, RuntimeRegistration, RuntimeSchedules};
use bevy_ecs::world::World;

/// Coordinates the engine's frame lifecycle around the native runtime schedules.
/// The application remains responsible for window events and rendering; this
/// type owns the deterministic order of simulation phases, not the World.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoopTimings {
    pub editor_ms: f64,
    pub fixed_ms: f64,
    pub update_ms: f64,
    pub post_ms: f64,
    pub steps: u32,
}

pub struct GameLoop {
    schedules: RuntimeSchedules,
    pub fixed_accumulator: f64,
    pub fixed_step: f64,
    pub max_fixed_steps: u32,
}

impl Default for GameLoop {
    fn default() -> Self {
        Self::new(60.0)
    }
}

impl GameLoop {
    pub fn new(fixed_hz: f64) -> Self {
        Self::with_registration(fixed_hz, None)
    }

    /// Build a loop whose native schedules come from `registration`.
    pub fn with_registration(fixed_hz: f64, registration: Option<&RuntimeRegistration>) -> Self {
        Self {
            schedules: RuntimeSchedules::from_registration(registration),
            fixed_accumulator: 0.0,
            fixed_step: 1.0 / fixed_hz.max(1.0),
            max_fixed_steps: 8,
        }
    }

    /// Rebuild schedules from a recipe. Call before the first frame so no
    /// initialized schedule state is discarded.
    pub fn set_registration(&mut self, registration: Option<&RuntimeRegistration>) {
        self.schedules = RuntimeSchedules::from_registration(registration);
    }

    pub fn schedules(&self) -> &RuntimeSchedules {
        &self.schedules
    }

    pub fn schedules_mut(&mut self) -> &mut RuntimeSchedules {
        &mut self.schedules
    }

    pub fn initialize(&mut self, world: &mut World) -> Result<(), RuntimeBuildError> {
        self.schedules.initialize(world)
    }

    /// Run one frame with built-in editor work always active and simulation
    /// phases gated by mode.
    pub fn tick(&mut self, world: &mut World, delta_seconds: f64) -> LoopTimings {
        let frame_delta = delta_seconds.max(0.0);
        if let Some(mut time) = world.get_resource_mut::<EngineTime>() {
            time.delta_seconds = 0.0;
            time.fixed_delta_seconds = self.fixed_step as f32;
            time.frame_number = time.frame_number.saturating_add(1);
            time.clock
                .advance(std::time::Duration::from_secs_f64(frame_delta));
        }

        // P6.2 has no EditorUpdate phase: editor UI work lives in EngineApp,
        // and built-in PostUpdate propagation must still run in Edit mode.
        let editor_ms = 0.0;
        let mode = world
            .get_resource::<EngineMode>()
            .copied()
            .unwrap_or_default();
        let simulation_enabled = matches!(mode, EngineMode::Playing);
        let mut steps = 0;
        let mut simulation_fixed_ms = 0.0;
        let mut simulation_update_ms = 0.0;
        if simulation_enabled {
            if let Some(mut time) = world.get_resource_mut::<EngineTime>() {
                time.delta_seconds = frame_delta as f32;
            }
            self.fixed_accumulator += frame_delta;
            let fixed_started = std::time::Instant::now();
            while self.fixed_accumulator >= self.fixed_step && steps < self.max_fixed_steps {
                self.schedules.run_phase(RuntimePhase::FixedUpdate, world);
                self.fixed_accumulator -= self.fixed_step;
                steps += 1;
            }
            if steps == self.max_fixed_steps && self.fixed_accumulator >= self.fixed_step {
                self.fixed_accumulator = self.fixed_step * 0.999;
            }
            let fixed_ms = fixed_started.elapsed().as_secs_f64() * 1000.0;
            let update_started = std::time::Instant::now();
            self.schedules.run_phase(RuntimePhase::Update, world);
            let update_ms = update_started.elapsed().as_secs_f64() * 1000.0;
            simulation_fixed_ms = fixed_ms;
            simulation_update_ms = update_ms;
        }
        let post_started = std::time::Instant::now();
        self.schedules.run_phase(RuntimePhase::PostUpdate, world);
        let post_ms = post_started.elapsed().as_secs_f64() * 1000.0;
        LoopTimings {
            editor_ms,
            fixed_ms: simulation_fixed_ms,
            update_ms: simulation_update_ms,
            post_ms,
            steps,
        }
    }

    /// Execute exactly one fixed simulation tick while paused.
    pub fn step(&mut self, world: &mut World) {
        if world.get_resource::<EngineMode>().copied() == Some(EngineMode::Paused) {
            if let Some(mut time) = world.get_resource_mut::<EngineTime>() {
                time.delta_seconds = 0.0;
                time.fixed_delta_seconds = self.fixed_step as f32;
                time.frame_number = time.frame_number.saturating_add(1);
            }
            self.schedules.run_phase(RuntimePhase::FixedUpdate, world);
            self.schedules.run_phase(RuntimePhase::PostUpdate, world);
        }
    }

    pub fn is_playing(world: &World) -> bool {
        world
            .get_resource::<EngineMode>()
            .is_some_and(|mode| *mode == EngineMode::Playing)
    }

    pub fn set_playing(world: &mut World, playing: bool) {
        if let Some(mut mode) = world.get_resource_mut::<EngineMode>() {
            if playing {
                let _ = mode.enter_play();
            } else {
                let _ = mode.stop();
            }
        } else {
            world.insert_resource(if playing {
                EngineMode::Playing
            } else {
                EngineMode::Editor
            });
        }
    }

    pub fn enter_play(&mut self, world: &mut World) -> bool {
        self.fixed_accumulator = 0.0;
        world
            .get_resource_mut::<EngineMode>()
            .is_some_and(|mut mode| mode.enter_play())
    }

    pub fn pause(world: &mut World) -> bool {
        world
            .get_resource_mut::<EngineMode>()
            .is_some_and(|mut mode| mode.pause())
    }

    pub fn resume(world: &mut World) -> bool {
        world
            .get_resource_mut::<EngineMode>()
            .is_some_and(|mut mode| mode.resume())
    }

    pub fn stop(&mut self, world: &mut World) -> bool {
        self.fixed_accumulator = 0.0;
        world
            .get_resource_mut::<EngineMode>()
            .is_some_and(|mut mode| mode.stop())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::resources::init_core_resources;
    use crate::renderer::Renderable;
    use crate::runtime::{PostTransformSet, PreTransformSet};
    use crate::transform::{GlobalTransform, Parent, Transform};
    use bevy_ecs::{component::Component, schedule::IntoScheduleConfigs};
    use glam::Vec3;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Component)]
    struct ChildMarker;

    fn builtin_propagation_count(schedule: &bevy_ecs::schedule::Schedule) -> usize {
        schedule
            .systems()
            .expect("schedule must be initialized")
            .filter(|(_, system)| system.name().contains("propagate_transforms"))
            .count()
    }

    #[test]
    fn tick_runs_fixed_and_update() {
        let mut world = World::new();
        init_core_resources(&mut world);
        let fixed = Arc::new(AtomicUsize::new(0));
        let update = Arc::new(AtomicUsize::new(0));
        let recipe = {
            let fixed = fixed.clone();
            let update = update.clone();
            RuntimeRegistration::new(move |s| {
                let fixed = fixed.clone();
                s.add_systems(RuntimePhase::FixedUpdate, move || {
                    fixed.fetch_add(1, Ordering::SeqCst);
                });
                let update = update.clone();
                s.add_systems(RuntimePhase::Update, move || {
                    update.fetch_add(1, Ordering::SeqCst);
                });
            })
        };
        let mut loop_ = GameLoop::with_registration(60.0, Some(&recipe));
        GameLoop::set_playing(&mut world, true);
        loop_.tick(&mut world, 0.1);

        assert_eq!(update.load(Ordering::SeqCst), 1);
        assert_eq!(fixed.load(Ordering::SeqCst), 6);
    }

    #[test]
    fn editor_tick_skips_gameplay_systems_but_propagates_transforms() {
        let mut world = World::new();
        init_core_resources(&mut world);
        let root = world
            .spawn(Transform::from_translation(Vec3::new(1.0, 0.0, 0.0)))
            .id();
        let child = world
            .spawn((
                ChildMarker,
                Parent(root),
                Transform::from_translation(Vec3::new(2.0, 0.0, 0.0)),
            ))
            .id();

        let startup = Arc::new(AtomicUsize::new(0));
        let fixed = Arc::new(AtomicUsize::new(0));
        let update = Arc::new(AtomicUsize::new(0));
        let pre = Arc::new(AtomicUsize::new(0));
        let post = Arc::new(AtomicUsize::new(0));
        let shutdown = Arc::new(AtomicUsize::new(0));
        let recipe = {
            let startup = startup.clone();
            let fixed = fixed.clone();
            let update = update.clone();
            let pre = pre.clone();
            let post = post.clone();
            let shutdown = shutdown.clone();
            RuntimeRegistration::new(move |s| {
                let counter = startup.clone();
                s.add_systems(RuntimePhase::Startup, move || {
                    counter.fetch_add(1, Ordering::SeqCst);
                });
                let counter = fixed.clone();
                s.add_systems(RuntimePhase::FixedUpdate, move || {
                    counter.fetch_add(1, Ordering::SeqCst);
                });
                let counter = update.clone();
                s.add_systems(RuntimePhase::Update, move || {
                    counter.fetch_add(1, Ordering::SeqCst);
                });
                let counter = pre.clone();
                s.add_systems(
                    RuntimePhase::PostUpdate,
                    (move || {
                        counter.fetch_add(1, Ordering::SeqCst);
                    })
                    .in_set(PreTransformSet),
                );
                let counter = post.clone();
                s.add_systems(
                    RuntimePhase::PostUpdate,
                    (move || {
                        counter.fetch_add(1, Ordering::SeqCst);
                    })
                    .in_set(PostTransformSet),
                );
                let counter = shutdown.clone();
                s.add_systems(RuntimePhase::Shutdown, move || {
                    counter.fetch_add(1, Ordering::SeqCst);
                });
            })
        };
        let mut loop_ = GameLoop::with_registration(60.0, Some(&recipe));

        // Editor: gameplay phases/systems are skipped, built-in propagation runs.
        loop_.tick(&mut world, 1.0 / 60.0);
        assert_eq!(startup.load(Ordering::SeqCst), 0);
        assert_eq!(fixed.load(Ordering::SeqCst), 0);
        assert_eq!(update.load(Ordering::SeqCst), 0);
        assert_eq!(pre.load(Ordering::SeqCst), 0);
        assert_eq!(post.load(Ordering::SeqCst), 0);
        assert_eq!(shutdown.load(Ordering::SeqCst), 0);
        let global = world
            .get::<GlobalTransform>(child)
            .expect("editor tick must propagate child transform");
        assert!((global.0.w_axis.x - 3.0).abs() < 1e-6);
        assert_eq!(
            builtin_propagation_count(loop_.schedules().schedule(RuntimePhase::PostUpdate)),
            1
        );

        // Playing: FixedUpdate/Update/PostUpdate user systems run; Startup and
        // Shutdown stay explicit until P6.3 lifecycle integration.
        GameLoop::set_playing(&mut world, true);
        loop_.tick(&mut world, 0.02);
        assert_eq!(startup.load(Ordering::SeqCst), 0);
        assert_eq!(fixed.load(Ordering::SeqCst), 1);
        assert_eq!(update.load(Ordering::SeqCst), 1);
        assert_eq!(pre.load(Ordering::SeqCst), 1);
        assert_eq!(post.load(Ordering::SeqCst), 1);
        assert_eq!(shutdown.load(Ordering::SeqCst), 0);
        assert_eq!(
            builtin_propagation_count(loop_.schedules().schedule(RuntimePhase::PostUpdate)),
            1
        );

        // Stop: no gameplay systems run again, transforms still propagate.
        GameLoop::set_playing(&mut world, false);
        loop_.tick(&mut world, 0.02);
        assert_eq!(fixed.load(Ordering::SeqCst), 1);
        assert_eq!(update.load(Ordering::SeqCst), 1);
        assert_eq!(pre.load(Ordering::SeqCst), 1);
        assert_eq!(post.load(Ordering::SeqCst), 1);
        let global = world
            .get::<GlobalTransform>(child)
            .expect("stopped editor tick must still propagate child transform");
        assert!((global.0.w_axis.x - 3.0).abs() < 1e-6);
    }

    #[test]
    fn editor_frame_snapshot_receives_propagated_global_transform() {
        let mut world = World::new();
        init_core_resources(&mut world);
        let root = world
            .spawn(Transform::from_translation(Vec3::new(4.0, 0.0, 0.0)))
            .id();
        let child = world
            .spawn((
                Parent(root),
                Transform::from_translation(Vec3::new(0.0, 2.0, 0.0)),
                Renderable {
                    mesh: crate::assets::Handle::from_id(1),
                    material: crate::assets::Handle::from_id(2),
                },
            ))
            .id();
        let mut loop_ = GameLoop::default();
        loop_.tick(&mut world, 1.0 / 60.0);

        let snapshot = crate::renderer::collect_render_snapshot(&mut world);
        let instance = snapshot
            .renderables
            .iter()
            .find(|instance| instance.entity == child)
            .expect("renderable must appear in the snapshot");
        assert!((instance.global_transform.w_axis.x - 4.0).abs() < 1e-6);
        assert!((instance.global_transform.w_axis.y - 2.0).abs() < 1e-6);
    }

    #[test]
    fn mode_helpers() {
        let mut world = World::new();
        init_core_resources(&mut world);
        assert!(!GameLoop::is_playing(&world));
        GameLoop::set_playing(&mut world, true);
        assert!(GameLoop::is_playing(&world));
    }
}
