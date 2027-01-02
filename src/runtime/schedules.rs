use crate::core::resources::EngineMode;
use crate::runtime::messaging::{MessageMaintenance, MessageRegistration};
use bevy_ecs::{
    event::Event,
    schedule::{
        ExecutorKind, InternedSystemSet, IntoScheduleConfigs, LogLevel, Schedule,
        ScheduleBuildError, ScheduleBuildSettings, ScheduleLabel, SystemSet,
    },
    system::{Res, ScheduleSystem},
    world::World,
};
use std::{any::TypeId, fmt};

/// Native runtime execution phases.
///
/// The enum is the public registration selector. Each variant has a distinct
/// [`ScheduleLabel`] marker so schedules can also be identified by Bevy tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuntimePhase {
    Startup,
    FixedUpdate,
    Update,
    PostUpdate,
    Shutdown,
}

impl RuntimePhase {
    /// Canonical phase order for initialization and diagnostics.
    pub const ALL: [Self; 5] = [
        Self::Startup,
        Self::FixedUpdate,
        Self::Update,
        Self::PostUpdate,
        Self::Shutdown,
    ];
}

#[derive(ScheduleLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RuntimeStartup;

#[derive(ScheduleLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RuntimeFixedUpdate;

#[derive(ScheduleLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RuntimeUpdate;

#[derive(ScheduleLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RuntimePostUpdate;

#[derive(ScheduleLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RuntimeShutdown;

/// Systems that prepare data before transform propagation in `PostUpdate`.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PreTransformSet;

/// Built-in transform propagation slot. No user system should be added here.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TransformPropagationSet;

/// Systems that consume final `GlobalTransform` values after propagation.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PostTransformSet;

/// Explicit transform phase for user systems registered in `PostUpdate`.
///
/// `PostUpdate` is one public runtime phase with three ordered native stages:
/// `PreTransformSet -> TransformPropagationSet -> PostTransformSet`. Select a
/// stage with [`RuntimeSchedules::add_post_update_systems`]; the helper adds the
/// matching native `SystemSet` without chaining user systems inside it.
///
/// A system in [`TransformPhase::PreTransform`] can change local `Transform`
/// values and hierarchies and is guaranteed to run before the built-in
/// `propagate_transforms`. A system in [`TransformPhase::PostTransform`] is
/// guaranteed to run after propagation and sees current `GlobalTransform`
/// values in the same `PostUpdate` execution. Ordering inside a phase remains
/// the user's explicit responsibility through normal Bevy `.before`/`.after`/
/// `.chain`/`SystemSet` configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransformPhase {
    PreTransform,
    PostTransform,
}

/// Reusable registration recipe applied to every freshly built schedule set.
///
/// One recipe is kept per application and applied again for each Play session
/// so a new Runtime World gets fresh schedules from the same gameplay modules.
/// P6.6 extends the recipe with typed gameplay message registration
/// (`add_message::<T>()`). Message types are stored by `TypeId` and installed
/// as native `Events<T>` resources only into a fresh Runtime World before
/// `Startup`; the Editor World never receives them.
pub struct RuntimeRegistration {
    register: Box<dyn Fn(&mut RuntimeSchedules) + Send + Sync>,
    messages: Vec<MessageRegistration>,
}

impl RuntimeRegistration {
    pub fn new(register: impl Fn(&mut RuntimeSchedules) + Send + Sync + 'static) -> Self {
        Self {
            register: Box::new(register),
            messages: Vec::new(),
        }
    }

    pub fn register(&self, schedules: &mut RuntimeSchedules) {
        (self.register)(schedules);
    }

    /// Register a typed gameplay message before `Startup`.
    ///
    /// The type uses the native buffered API of the pinned `bevy_ecs 0.16.1`:
    /// derive `bevy_ecs::event::Event` and read/write it with native
    /// `EventReader<T>` / `EventWriter<T>` system params. Registration creates
    /// one `Events<T>` resource and one `EventRegistry` update callback in
    /// every fresh Runtime World. Re-registering the same type is idempotent:
    /// the duplicate is ignored and does not add a second buffer-update
    /// callback.
    ///
    /// ```ignore
    /// # use bevy_ecs::event::Event;
    /// # use crate::runtime::RuntimeRegistration;
    /// #[derive(Event)]
    /// struct PlayerDamaged {
    ///     amount: f32,
    /// }
    ///
    /// let mut registration = RuntimeRegistration::new(|_schedules| {});
    /// registration.add_message::<PlayerDamaged>();
    /// ```
    pub fn add_message<T: Event>(&mut self) -> &mut Self {
        let type_id = TypeId::of::<T>();
        if !self
            .messages
            .iter()
            .any(|message| message.type_id() == type_id)
        {
            self.messages.push(MessageRegistration::new::<T>());
        }
        self
    }

    /// Number of unique registered message types.
    pub fn message_count(&self) -> usize {
        self.messages.len()
    }

    /// True when at least one message type is registered.
    pub fn has_messages(&self) -> bool {
        !self.messages.is_empty()
    }

    /// Type names of the registered message types (diagnostics/tests).
    pub fn message_type_names(&self) -> Vec<&'static str> {
        self.messages
            .iter()
            .map(MessageRegistration::type_name)
            .collect()
    }

    /// Install the registered native message resources into a fresh Runtime
    /// World. Called by `GameplayRuntime` before `Startup`; never called for
    /// the Editor World.
    pub(crate) fn install_messages(&self, world: &mut World) {
        for message in &self.messages {
            message.install(world);
        }
    }
}

impl fmt::Debug for RuntimeRegistration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RuntimeRegistration")
            .field("message_count", &self.messages.len())
            .finish()
    }
}

/// Error returned when a native schedule cannot be built for a World.
#[derive(Debug)]
pub struct RuntimeBuildError {
    phase: RuntimePhase,
    error: ScheduleBuildError,
}

impl RuntimeBuildError {
    pub fn phase(&self) -> RuntimePhase {
        self.phase
    }

    pub fn error(&self) -> &ScheduleBuildError {
        &self.error
    }
}

impl fmt::Display for RuntimeBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "failed to initialize {:?} runtime schedule: {}",
            self.phase, self.error
        )
    }
}

impl std::error::Error for RuntimeBuildError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

/// Built native schedules for the runtime phases.
///
/// This object only owns the schedules. It never owns a World, never changes
/// application lifecycle state, and exposes registration through methods that
/// apply the fixed build settings and set configuration.
pub struct RuntimeSchedules {
    startup: Schedule,
    fixed_update: Schedule,
    update: Schedule,
    post_update: Schedule,
    shutdown: Schedule,
    /// Internal P6.6 boundary running native `event_update_system` once per
    /// active Running frame. Not a public gameplay phase and not part of
    /// `RuntimePhase::ALL`.
    message_maintenance: MessageMaintenance,
}

impl Default for RuntimeSchedules {
    fn default() -> Self {
        Self::new()
    }
}

impl RuntimeSchedules {
    /// Create schedules with built-in systems and canonical set ordering.
    ///
    /// Built-in transform propagation is registered exactly once in
    /// `PostUpdate` inside [`TransformPropagationSet`]. Registration recipes
    /// cannot remove it or add it a second time.
    pub fn new() -> Self {
        let mut schedules = Self {
            startup: new_schedule(RuntimeStartup),
            fixed_update: new_schedule(RuntimeFixedUpdate),
            update: new_schedule(RuntimeUpdate),
            post_update: new_schedule(RuntimePostUpdate),
            shutdown: new_schedule(RuntimeShutdown),
            message_maintenance: MessageMaintenance::new(),
        };
        schedules.configure_builtin_post_update();
        schedules
    }

    /// Build a fresh schedule set by applying a registration recipe.
    ///
    /// The recipe runs once per call. Calling this twice with the same recipe
    /// produces independent schedules, each with its own single built-in
    /// transform propagation system.
    pub fn from_registration(registration: Option<&RuntimeRegistration>) -> Self {
        let mut schedules = Self::new();
        if let Some(registration) = registration {
            registration.register(&mut schedules);
        }
        schedules
    }

    /// Register one system in `phase`.
    pub fn add_system<M, S>(&mut self, phase: RuntimePhase, system: S) -> &mut Self
    where
        S: IntoScheduleConfigs<ScheduleSystem, M>,
    {
        self.add_systems(phase, system)
    }

    /// Register a system or system group in `phase`.
    ///
    /// `add_system` and `add_systems` accept normal native Bevy system
    /// configuration (`.before`, `.after`, `.chain`, `.in_set`, `.run_if`,
    /// tuples). For `PostUpdate`, prefer [`Self::add_post_update_systems`] so
    /// the transform phase is explicit. A legacy untyped `PostUpdate`
    /// registration keeps its P6.2 behavior: it is not placed in any transform
    /// phase automatically, is wrapped in the transitional gameplay gate, and
    /// can remain ambiguous against the exclusive built-in propagation system.
    /// Such a registration emits a `tracing::warn!` diagnostic. Systems that
    /// use `PreTransformSet`/`PostTransformSet` explicitly remain ordered
    /// exactly as in P6.2.
    ///
    /// The gameplay gate lets `PostUpdate` user systems run only when the
    /// Editor World is not in `EngineMode::Editor` (or when no `EngineMode`
    /// resource exists, as in a standalone/runtime World). Built-in transform
    /// propagation is not gated.
    pub fn add_systems<M>(
        &mut self,
        phase: RuntimePhase,
        systems: impl IntoScheduleConfigs<ScheduleSystem, M>,
    ) -> &mut Self {
        match phase {
            RuntimePhase::Startup => {
                self.startup.add_systems(systems);
            }
            RuntimePhase::FixedUpdate => {
                self.fixed_update.add_systems(systems);
            }
            RuntimePhase::Update => {
                self.update.add_systems(systems);
            }
            RuntimePhase::PostUpdate => {
                tracing::warn!(
                    phase = "PostUpdate",
                    "legacy PostUpdate registration without an explicit transform phase; \
                     ordering relative to built-in transform propagation is only guaranteed \
                     when the system is explicitly placed in PreTransformSet or PostTransformSet; \
                     use RuntimeSchedules::add_post_update_systems(TransformPhase::..., ...)"
                );
                self.post_update
                    .add_systems(systems.run_if(gameplay_phase_enabled));
            }
            RuntimePhase::Shutdown => {
                self.shutdown.add_systems(systems);
            }
        }
        self
    }

    /// Register a system or system group in an explicit `PostUpdate` transform
    /// phase.
    ///
    /// This is the typed ordering contract for user systems in `PostUpdate`:
    ///
    /// - [`TransformPhase::PreTransform`] places the systems in
    ///   [`PreTransformSet`], before built-in `propagate_transforms`. Use it for
    ///   systems that modify local `Transform` values or hierarchies and must
    ///   affect the current propagation pass.
    /// - [`TransformPhase::PostTransform`] places the systems in
    ///   [`PostTransformSet`], after built-in `propagate_transforms`. Use it for
    ///   systems that read `GlobalTransform` or other propagated state in the
    ///   same `PostUpdate`.
    ///
    /// The native set chain
    /// `PreTransformSet -> TransformPropagationSet -> PostTransformSet` is
    /// configured once when the schedules are built. This method only adds the
    /// matching set membership, wraps the systems in the existing gameplay
    /// gate, and leaves all normal Bevy ordering primitives (`.before`,
    /// `.after`, `.chain`, `.in_set(UserSet)`, `configure_sets`, `.run_if`)
    /// intact. It never chains systems inside the phase or inside a user set;
    /// conflicting unordered user systems remain native ambiguities.
    ///
    /// ```ignore
    /// # use bevy_ecs::schedule::{IntoScheduleConfigs, SystemSet};
    /// # use crate::runtime::{
    /// #     RuntimePhase, RuntimeRegistration, RuntimeSchedules, TransformPhase,
    /// # };
    /// # #[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
    /// # struct GameplayPrepareSet;
    /// # #[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
    /// # struct GameplayResolveSet;
    /// # fn prepare() {}
    /// # fn resolve() {}
    /// # fn register(schedules: &mut RuntimeSchedules) {
    /// schedules.configure_sets(
    ///     RuntimePhase::PostUpdate,
    ///     (GameplayPrepareSet, GameplayResolveSet).chain(),
    /// );
    /// schedules.add_post_update_systems(
    ///     TransformPhase::PreTransform,
    ///     prepare.in_set(GameplayPrepareSet),
    /// );
    /// schedules.add_post_update_systems(
    ///     TransformPhase::PostTransform,
    ///     resolve.in_set(GameplayResolveSet),
    /// );
    /// # }
    /// # let recipe = RuntimeRegistration::new(register);
    /// ```
    pub fn add_post_update_systems<M>(
        &mut self,
        phase: TransformPhase,
        systems: impl IntoScheduleConfigs<ScheduleSystem, M>,
    ) -> &mut Self {
        match phase {
            TransformPhase::PreTransform => {
                self.post_update.add_systems(
                    systems
                        .in_set(PreTransformSet)
                        .run_if(gameplay_phase_enabled),
                );
            }
            TransformPhase::PostTransform => {
                self.post_update.add_systems(
                    systems
                        .in_set(PostTransformSet)
                        .run_if(gameplay_phase_enabled),
                );
            }
        }
        self
    }

    /// Configure system sets in `phase`.
    pub fn configure_sets<M>(
        &mut self,
        phase: RuntimePhase,
        sets: impl IntoScheduleConfigs<InternedSystemSet, M>,
    ) -> &mut Self {
        self.schedule_mut(phase).configure_sets(sets);
        self
    }

    /// Initialize all schedules for `world`.
    ///
    /// Build errors are returned with the phase that failed. A later
    /// `run_phase` uses Bevy's `Schedule::run`, which panics on the same build
    /// error instead of hiding it.
    pub fn initialize(&mut self, world: &mut World) -> Result<(), RuntimeBuildError> {
        for phase in RuntimePhase::ALL {
            if let Err(error) = self.schedule_mut(phase).initialize(world) {
                return Err(RuntimeBuildError { phase, error });
            }
        }
        Ok(())
    }

    /// Run one phase on the passed World.
    ///
    /// Panics from systems and build failures propagate according to native
    /// `bevy_ecs::Schedule::run` behavior.
    pub fn run_phase(&mut self, phase: RuntimePhase, world: &mut World) {
        self.schedule_mut(phase).run(world);
    }

    /// P6.7 audit-only: switch the executor kind of every built schedule,
    /// including the internal message maintenance boundary. Production
    /// construction always keeps `SingleThreaded`; this method exists only so
    /// the benchmark harness can compare executors without changing the
    /// production runtime contract.
    pub(crate) fn set_executor_kind_for_audit(&mut self, kind: ExecutorKind) {
        for phase in RuntimePhase::ALL {
            self.schedule_mut(phase).set_executor_kind(kind);
        }
        self.message_maintenance.set_executor_kind_for_audit(kind);
    }

    /// Initialize the P6.6 internal message maintenance boundary.
    pub(crate) fn initialize_message_maintenance(
        &mut self,
        world: &mut World,
    ) -> Result<(), ScheduleBuildError> {
        self.message_maintenance.initialize(world)
    }

    /// Run native `event_update_system` once for the current Running frame.
    /// Called by `GameplayRuntime` before the gameplay phases; never called for
    /// Pause, Resume or Step.
    pub(crate) fn run_message_maintenance(&mut self, world: &mut World) {
        self.message_maintenance.run(world);
    }

    #[cfg(test)]
    pub(crate) fn message_maintenance_system_count(&self) -> usize {
        self.message_maintenance.system_count()
    }

    /// Read-only access to the native schedule for diagnostics and tests.
    pub fn schedule(&self, phase: RuntimePhase) -> &Schedule {
        match phase {
            RuntimePhase::Startup => &self.startup,
            RuntimePhase::FixedUpdate => &self.fixed_update,
            RuntimePhase::Update => &self.update,
            RuntimePhase::PostUpdate => &self.post_update,
            RuntimePhase::Shutdown => &self.shutdown,
        }
    }

    /// System names grouped by phase for the Performance Monitor panel.
    ///
    /// P6.2 does not measure per-system timings; P6.6 will replace this
    /// name-only summary with real diagnostics.
    pub fn system_infos(&self) -> Vec<(String, String)> {
        let mut infos = Vec::new();
        for phase in RuntimePhase::ALL {
            let schedule = self.schedule(phase);
            match schedule.systems() {
                Ok(systems) => {
                    for (_, system) in systems {
                        infos.push((system.name().into_owned(), format!("{phase:?}")));
                    }
                }
                Err(_) => {
                    infos.push((
                        format!("{} system(s)", schedule.systems_len()),
                        format!("{phase:?} (uninitialized)"),
                    ));
                }
            }
        }
        infos
    }

    fn configure_builtin_post_update(&mut self) {
        self.post_update
            .configure_sets((PreTransformSet, TransformPropagationSet, PostTransformSet).chain());
        self.post_update
            .add_systems(crate::transform::propagate_transforms.in_set(TransformPropagationSet));
    }

    fn schedule_mut(&mut self, phase: RuntimePhase) -> &mut Schedule {
        match phase {
            RuntimePhase::Startup => &mut self.startup,
            RuntimePhase::FixedUpdate => &mut self.fixed_update,
            RuntimePhase::Update => &mut self.update,
            RuntimePhase::PostUpdate => &mut self.post_update,
            RuntimePhase::Shutdown => &mut self.shutdown,
        }
    }
}

fn new_schedule(label: impl ScheduleLabel) -> Schedule {
    let mut schedule = Schedule::new(label);
    schedule.set_executor_kind(ExecutorKind::SingleThreaded);
    schedule.set_build_settings(ScheduleBuildSettings {
        ambiguity_detection: LogLevel::Warn,
        ..Default::default()
    });
    schedule
}

/// Transitional P6.2 guard for the shared Editor World.
///
/// FixedUpdate/Update are already mode-gated by `GameLoop::tick`. PostUpdate
/// also runs built-in transform propagation in Edit mode, so user PostUpdate
/// systems need this separate gate. A future Runtime World has no `EngineMode`
/// resource and therefore runs its PostUpdate systems normally.
fn gameplay_phase_enabled(mode: Option<Res<EngineMode>>) -> bool {
    mode.is_none_or(|mode| !matches!(*mode, EngineMode::Editor))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::{GlobalTransform, Parent, Transform};
    use bevy_ecs::{
        component::Component,
        entity::Entity,
        query::{With, Without},
        resource::Resource,
        system::{Commands, Local, Query, ResMut},
    };
    use glam::Vec3;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Component, Debug, PartialEq)]
    struct Health(i32);

    #[derive(Component, Debug, PartialEq)]
    struct Spawned(i32);

    #[derive(Component)]
    struct Root;

    #[derive(Component)]
    struct Child;

    #[derive(Resource, Default)]
    struct Log(Vec<&'static str>);

    #[derive(Resource, Default)]
    struct Counter(i32);

    #[derive(Resource, Default)]
    struct Observed(f32);

    #[derive(Resource, Default)]
    struct Runs(usize);

    #[derive(Resource, Default)]
    struct TreeObserved([f32; 2]);

    #[derive(Component)]
    struct RootB;

    #[derive(Component)]
    struct TreeTag(u8);

    #[derive(Resource, Default)]
    struct Left(usize);

    #[derive(Resource, Default)]
    struct Right(usize);

    #[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct FirstSet;

    #[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct SecondSet;

    fn builtin_propagation_count(schedule: &Schedule) -> usize {
        schedule
            .systems()
            .expect("schedule must be initialized")
            .filter(|(_, system)| system.name().contains("propagate_transforms"))
            .count()
    }

    #[test]
    fn registers_and_runs_system_in_every_phase() {
        let recipe = RuntimeRegistration::new(|s| {
            s.add_system(RuntimePhase::Startup, |mut log: ResMut<Log>| {
                log.0.push("startup");
            });
            s.add_system(RuntimePhase::FixedUpdate, |mut log: ResMut<Log>| {
                log.0.push("fixed");
            });
            s.add_system(RuntimePhase::Update, |mut log: ResMut<Log>| {
                log.0.push("update");
            });
            s.add_system(RuntimePhase::PostUpdate, |mut log: ResMut<Log>| {
                log.0.push("post");
            });
            s.add_system(RuntimePhase::Shutdown, |mut log: ResMut<Log>| {
                log.0.push("shutdown");
            });
        });

        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        let mut world = World::new();
        world.insert_resource(Log::default());
        schedules.initialize(&mut world).unwrap();

        for phase in RuntimePhase::ALL {
            schedules.run_phase(phase, &mut world);
        }

        assert_eq!(
            world.resource::<Log>().0,
            vec!["startup", "fixed", "update", "post", "shutdown"]
        );
    }

    #[test]
    fn registers_system_group_in_registration_order() {
        let recipe = RuntimeRegistration::new(|s| {
            s.add_systems(
                RuntimePhase::Update,
                (
                    |mut log: ResMut<Log>| log.0.push("first"),
                    |mut log: ResMut<Log>| log.0.push("second"),
                )
                    .chain(),
            );
        });

        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        let mut world = World::new();
        world.insert_resource(Log::default());
        schedules.run_phase(RuntimePhase::Update, &mut world);

        assert_eq!(world.resource::<Log>().0, vec!["first", "second"]);
    }

    #[test]
    fn recipe_rebuilds_fresh_schedules_with_one_builtin_each() {
        let recipe_calls = Arc::new(AtomicUsize::new(0));
        let run_calls = Arc::new(AtomicUsize::new(0));
        let recipe = {
            let recipe_calls = recipe_calls.clone();
            let run_calls = run_calls.clone();
            RuntimeRegistration::new(move |s| {
                recipe_calls.fetch_add(1, Ordering::SeqCst);
                let run_calls = run_calls.clone();
                s.add_systems(RuntimePhase::Update, move |mut counter: ResMut<Counter>| {
                    counter.0 += 1;
                    run_calls.fetch_add(1, Ordering::SeqCst);
                });
            })
        };

        let mut first = RuntimeSchedules::from_registration(Some(&recipe));
        let mut second = RuntimeSchedules::from_registration(Some(&recipe));
        assert_eq!(recipe_calls.load(Ordering::SeqCst), 2);

        let mut first_world = World::new();
        first_world.insert_resource(Counter::default());
        let mut second_world = World::new();
        second_world.insert_resource(Counter::default());

        first.initialize(&mut first_world).unwrap();
        first.initialize(&mut first_world).unwrap();
        second.initialize(&mut second_world).unwrap();

        assert_eq!(
            builtin_propagation_count(first.schedule(RuntimePhase::PostUpdate)),
            1
        );
        assert_eq!(
            builtin_propagation_count(second.schedule(RuntimePhase::PostUpdate)),
            1
        );

        first.run_phase(RuntimePhase::Update, &mut first_world);
        first.run_phase(RuntimePhase::Update, &mut first_world);
        second.run_phase(RuntimePhase::Update, &mut second_world);

        assert_eq!(first_world.resource::<Counter>().0, 2);
        assert_eq!(second_world.resource::<Counter>().0, 1);
        assert_eq!(run_calls.load(Ordering::SeqCst), 3);
        assert_eq!(
            builtin_propagation_count(first.schedule(RuntimePhase::PostUpdate)),
            1
        );
        assert_eq!(
            builtin_propagation_count(second.schedule(RuntimePhase::PostUpdate)),
            1
        );
    }

    #[test]
    fn explicit_before_after_chain_orders_systems() {
        fn a(mut log: ResMut<Log>) {
            log.0.push("a");
        }
        fn b(mut log: ResMut<Log>) {
            log.0.push("b");
        }
        fn c(mut log: ResMut<Log>) {
            log.0.push("c");
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_systems(RuntimePhase::Update, (c.after(b), b.after(a), a));
        });

        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        let mut world = World::new();
        world.insert_resource(Log::default());
        schedules.run_phase(RuntimePhase::Update, &mut world);

        assert_eq!(world.resource::<Log>().0, vec!["a", "b", "c"]);
    }

    #[test]
    fn system_set_chain_orders_systems() {
        fn first(mut log: ResMut<Log>) {
            log.0.push("first");
        }
        fn second(mut log: ResMut<Log>) {
            log.0.push("second");
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.configure_sets(RuntimePhase::Update, (FirstSet, SecondSet).chain());
            s.add_systems(
                RuntimePhase::Update,
                (second.in_set(SecondSet), first.in_set(FirstSet)),
            );
        });

        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        let mut world = World::new();
        world.insert_resource(Log::default());
        schedules.run_phase(RuntimePhase::Update, &mut world);

        assert_eq!(world.resource::<Log>().0, vec!["first", "second"]);
    }

    #[test]
    fn system_b_reads_data_produced_by_system_a_independent_of_registration_order() {
        fn produce(mut counter: ResMut<Counter>) {
            counter.0 = 7;
        }
        fn consume(counter: Res<Counter>, mut runs: ResMut<Runs>) {
            if counter.0 == 7 {
                runs.0 += 1;
            }
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_systems(RuntimePhase::Update, (consume.after(produce), produce));
        });

        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        let mut world = World::new();
        world.insert_resource(Counter::default());
        world.insert_resource(Runs::default());
        schedules.run_phase(RuntimePhase::Update, &mut world);

        assert_eq!(world.resource::<Runs>().0, 1);
    }

    #[test]
    fn systems_read_and_modify_components_and_resources() {
        fn damage(mut health: Query<&mut Health>) {
            for mut health in &mut health {
                health.0 -= 10;
            }
        }
        fn summarize(health: Query<&Health>, mut counter: ResMut<Counter>) {
            counter.0 = health.iter().map(|health| health.0).sum();
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_systems(RuntimePhase::Update, (damage, summarize).chain());
        });

        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        let mut world = World::new();
        world.insert_resource(Counter::default());
        world.spawn(Health(30));
        world.spawn(Health(20));

        schedules.run_phase(RuntimePhase::Update, &mut world);
        assert_eq!(world.resource::<Counter>().0, 30);
        let health: Vec<i32> = world
            .query::<&Health>()
            .iter(&world)
            .map(|health| health.0)
            .collect();
        assert!(health.contains(&20));
        assert!(health.contains(&10));

        schedules.run_phase(RuntimePhase::Update, &mut world);
        assert_eq!(world.resource::<Counter>().0, 10);
    }

    #[test]
    fn deferred_commands_apply_before_dependent_system_and_at_schedule_end() {
        fn spawn_early(mut commands: Commands) {
            commands.spawn(Spawned(1));
        }
        fn observe(query: Query<&Spawned>, mut counter: ResMut<Counter>) {
            counter.0 = query.iter().map(|spawned| spawned.0).sum();
        }
        fn spawn_late(mut commands: Commands) {
            commands.spawn(Spawned(2));
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_systems(
                RuntimePhase::Update,
                (observe.after(spawn_early), spawn_early, spawn_late),
            );
        });

        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        let mut world = World::new();
        world.insert_resource(Counter::default());
        schedules.run_phase(RuntimePhase::Update, &mut world);

        assert_eq!(world.resource::<Counter>().0, 1);
        let mut query = world.query::<&Spawned>();
        let spawned: Vec<i32> = query.iter(&world).map(|spawned| spawned.0).collect();
        assert_eq!(spawned.len(), 2);
        assert!(spawned.contains(&1));
        assert!(spawned.contains(&2));
    }

    #[test]
    fn schedule_runs_repeatedly_and_system_local_state_persists() {
        fn count(mut local: Local<usize>, mut runs: ResMut<Runs>) {
            *local += 1;
            runs.0 += *local;
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_systems(RuntimePhase::Update, count);
        });

        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        let mut world = World::new();
        world.insert_resource(Runs::default());
        for _ in 0..3 {
            schedules.run_phase(RuntimePhase::Update, &mut world);
        }
        assert_eq!(world.resource::<Runs>().0, 6);
    }

    #[test]
    fn independent_systems_run_through_native_executor() {
        fn left(mut left: ResMut<Left>) {
            left.0 += 1;
        }
        fn right(mut right: ResMut<Right>) {
            right.0 += 1;
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_systems(RuntimePhase::Update, (right, left));
        });

        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        let mut world = World::new();
        world.insert_resource(Left::default());
        world.insert_resource(Right::default());
        for _ in 0..4 {
            schedules.run_phase(RuntimePhase::Update, &mut world);
        }
        assert_eq!(world.resource::<Left>().0, 4);
        assert_eq!(world.resource::<Right>().0, 4);
    }

    #[test]
    fn conflicting_systems_are_detected_when_ambiguity_is_escalated_to_error() {
        fn first(mut counter: ResMut<Counter>) {
            counter.0 += 1;
        }
        fn second(mut counter: ResMut<Counter>) {
            counter.0 += 1;
        }

        // RuntimeSchedules uses LogLevel::Warn, so the same conflict is logged
        // rather than rejected during normal builds. Escalating the native
        // setting proves the conflict is real and not hidden by insertion order.
        let mut schedule = Schedule::new(RuntimeUpdate);
        schedule.set_build_settings(ScheduleBuildSettings {
            ambiguity_detection: LogLevel::Error,
            ..Default::default()
        });
        schedule.add_systems((first, second));
        let error = schedule
            .initialize(&mut World::new())
            .expect_err("conflicting unordered systems must be detected");
        assert!(matches!(error, ScheduleBuildError::Ambiguity(_)));
    }

    #[test]
    #[should_panic(expected = "p62 system panic")]
    fn system_panic_propagates_out_of_run_phase() {
        let recipe = RuntimeRegistration::new(|s| {
            s.add_systems(RuntimePhase::Update, || panic!("p62 system panic"));
        });
        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        let mut world = World::new();
        schedules.run_phase(RuntimePhase::Update, &mut world);
    }

    #[test]
    fn initialize_reports_invalid_graph_with_phase_and_source_error() {
        fn a() {}
        fn b() {}

        let recipe = RuntimeRegistration::new(|s| {
            s.add_systems(RuntimePhase::Update, (a.before(b), b.before(a)));
        });
        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        let mut world = World::new();
        let error = schedules
            .initialize(&mut world)
            .expect_err("dependency cycle must fail initialization");

        assert_eq!(error.phase(), RuntimePhase::Update);
        assert!(matches!(
            error.error(),
            ScheduleBuildError::DependencyCycle(_)
        ));
        assert!(error.to_string().contains("Update"));
    }

    #[test]
    fn post_update_orders_pre_transform_propagation_post_transform() {
        fn pre_transform(mut root: Query<&mut Transform, With<Root>>, mut log: ResMut<Log>) {
            root.single_mut().unwrap().translation = Vec3::new(6.0, 0.0, 0.0);
            log.0.push("pre");
        }
        fn post_transform(
            child: Query<&GlobalTransform, With<Child>>,
            mut observed: ResMut<Observed>,
            mut log: ResMut<Log>,
        ) {
            observed.0 = child.single().unwrap().0.w_axis.x;
            log.0.push("post");
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_systems(
                RuntimePhase::PostUpdate,
                (
                    post_transform.in_set(PostTransformSet),
                    pre_transform.in_set(PreTransformSet),
                ),
            );
        });

        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        let mut world = World::new();
        world.insert_resource(Log::default());
        world.insert_resource(Observed::default());
        let root = world
            .spawn((Root, Transform::from_translation(Vec3::new(1.0, 0.0, 0.0))))
            .id();
        let child = world
            .spawn((
                Child,
                Parent(root),
                Transform::from_translation(Vec3::new(2.0, 0.0, 0.0)),
            ))
            .id();

        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);

        assert_eq!(world.resource::<Log>().0, vec!["pre", "post"]);
        assert!((world.resource::<Observed>().0 - 8.0).abs() < 1e-6);
        let global = world
            .get::<GlobalTransform>(child)
            .expect("child propagated");
        assert!((global.0.w_axis.x - 8.0).abs() < 1e-6);
        assert_eq!(
            builtin_propagation_count(schedules.schedule(RuntimePhase::PostUpdate)),
            1
        );
    }

    #[test]
    fn user_post_update_systems_are_skipped_in_editor_mode_only() {
        let recipe = RuntimeRegistration::new(|s| {
            s.add_systems(RuntimePhase::PostUpdate, |mut runs: ResMut<Runs>| {
                runs.0 += 1;
            });
        });

        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        let mut world = World::new();
        world.insert_resource(Runs::default());
        world.insert_resource(EngineMode::Editor);
        world.spawn(Transform::from_translation(Vec3::new(3.0, 0.0, 0.0)));

        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);
        assert_eq!(world.resource::<Runs>().0, 0);

        *world.resource_mut::<EngineMode>() = EngineMode::Playing;
        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);
        assert_eq!(world.resource::<Runs>().0, 1);
    }

    #[derive(Clone)]
    struct SharedBuffer(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for SharedBuffer {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for SharedBuffer {
        type Writer = SharedBuffer;

        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    fn capture_warnings(run: impl FnOnce()) -> String {
        let buffer = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::fmt()
            .with_writer(SharedBuffer(buffer.clone()))
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .finish();
        tracing::subscriber::with_default(subscriber, run);
        String::from_utf8(buffer.lock().unwrap().clone()).unwrap()
    }

    fn set_post_update_ambiguity_error(schedules: &mut RuntimeSchedules) {
        schedules
            .post_update
            .set_build_settings(ScheduleBuildSettings {
                ambiguity_detection: LogLevel::Error,
                ..Default::default()
            });
    }

    #[test]
    fn typed_transform_phases_order_pre_propagation_post_with_clean_diagnostics() {
        fn pre_transform(mut root: Query<&mut Transform, With<Root>>, mut log: ResMut<Log>) {
            root.single_mut().unwrap().translation = Vec3::new(6.0, 0.0, 0.0);
            log.0.push("pre");
        }
        fn post_transform(
            child: Query<&GlobalTransform, With<Child>>,
            mut observed: ResMut<Observed>,
            mut log: ResMut<Log>,
        ) {
            observed.0 = child.single().unwrap().0.w_axis.x;
            log.0.push("post");
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_post_update_systems(TransformPhase::PreTransform, pre_transform);
            s.add_post_update_systems(TransformPhase::PostTransform, post_transform);
        });
        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        set_post_update_ambiguity_error(&mut schedules);
        let mut world = World::new();
        world.insert_resource(Log::default());
        world.insert_resource(Observed::default());
        let root = world
            .spawn((Root, Transform::from_translation(Vec3::new(1.0, 0.0, 0.0))))
            .id();
        let child = world
            .spawn((
                Child,
                Parent(root),
                Transform::from_translation(Vec3::new(2.0, 0.0, 0.0)),
            ))
            .id();

        schedules
            .initialize(&mut world)
            .expect("typed transform phases must resolve propagation conflicts");
        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);

        assert_eq!(world.resource::<Log>().0, vec!["pre", "post"]);
        assert!((world.resource::<Observed>().0 - 8.0).abs() < 1e-6);
        let global = world.get::<GlobalTransform>(child).unwrap();
        assert!((global.0.w_axis.x - 8.0).abs() < 1e-6);
        assert_eq!(
            builtin_propagation_count(schedules.schedule(RuntimePhase::PostUpdate)),
            1
        );
    }

    #[test]
    fn legacy_unphased_post_update_keeps_native_ambiguity_detected() {
        fn legacy_post(mut log: ResMut<Log>) {
            log.0.push("legacy");
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_systems(RuntimePhase::PostUpdate, legacy_post);
        });
        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        set_post_update_ambiguity_error(&mut schedules);
        let mut world = World::new();
        world.insert_resource(Log::default());

        let error = schedules
            .initialize(&mut world)
            .expect_err("legacy unphased PostUpdate must keep its native ambiguity");
        assert_eq!(error.phase(), RuntimePhase::PostUpdate);
        assert!(matches!(error.error(), ScheduleBuildError::Ambiguity(_)));
    }

    #[test]
    fn legacy_post_update_registration_emits_diagnostic_warning() {
        let warning = capture_warnings(|| {
            let mut schedules = RuntimeSchedules::new();
            schedules.add_systems(RuntimePhase::PostUpdate, || {});
        });
        assert!(
            warning.contains("legacy PostUpdate registration"),
            "missing legacy diagnostic: {warning}"
        );
        assert!(warning.contains("add_post_update_systems"));

        let quiet = capture_warnings(|| {
            let mut schedules = RuntimeSchedules::new();
            schedules.add_systems(RuntimePhase::Update, || {});
            schedules.add_post_update_systems(TransformPhase::PreTransform, || {});
            schedules.add_post_update_systems(TransformPhase::PostTransform, || {});
        });
        assert!(
            quiet.trim().is_empty(),
            "typed phase registration must not warn: {quiet}"
        );
    }

    #[test]
    fn pre_transform_hierarchy_change_applies_in_same_post_update() {
        fn reparent(
            mut parent: Query<&mut Parent, With<Child>>,
            root_b: Query<Entity, With<RootB>>,
            mut log: ResMut<Log>,
        ) {
            parent.single_mut().unwrap().0 = root_b.single().unwrap();
            log.0.push("reparent");
        }
        fn observe(
            child: Query<&GlobalTransform, With<Child>>,
            mut observed: ResMut<Observed>,
            mut log: ResMut<Log>,
        ) {
            observed.0 = child.single().unwrap().0.w_axis.x;
            log.0.push("post");
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_post_update_systems(TransformPhase::PreTransform, reparent);
            s.add_post_update_systems(TransformPhase::PostTransform, observe);
        });
        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        set_post_update_ambiguity_error(&mut schedules);
        let mut world = World::new();
        world.insert_resource(Log::default());
        world.insert_resource(Observed::default());
        let root_a = world
            .spawn(Transform::from_translation(Vec3::new(10.0, 0.0, 0.0)))
            .id();
        let root_b = world
            .spawn((
                RootB,
                Transform::from_translation(Vec3::new(100.0, 0.0, 0.0)),
            ))
            .id();
        let child = world
            .spawn((
                Child,
                Parent(root_a),
                Transform::from_translation(Vec3::new(2.0, 0.0, 0.0)),
            ))
            .id();

        schedules.initialize(&mut world).unwrap();
        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);

        assert_eq!(world.resource::<Log>().0, vec!["reparent", "post"]);
        assert!((world.resource::<Observed>().0 - 102.0).abs() < 1e-5);
        let global = world.get::<GlobalTransform>(child).unwrap();
        assert!((global.0.w_axis.x - 102.0).abs() < 1e-5);
        assert_eq!(world.get::<Parent>(child).unwrap().0, root_b);
    }

    #[test]
    fn multiple_independent_transform_trees_do_not_affect_each_other() {
        fn move_first_tree(mut roots: Query<(&mut Transform, &TreeTag), Without<Parent>>) {
            for (mut transform, tag) in &mut roots {
                if tag.0 == 0 {
                    transform.translation.x += 5.0;
                }
            }
        }
        fn observe_trees(
            children: Query<(&GlobalTransform, &TreeTag), With<Child>>,
            mut observed: ResMut<TreeObserved>,
        ) {
            for (global, tag) in &children {
                observed.0[tag.0 as usize] = global.0.w_axis.x;
            }
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_post_update_systems(TransformPhase::PreTransform, move_first_tree);
            s.add_post_update_systems(TransformPhase::PostTransform, observe_trees);
        });
        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        set_post_update_ambiguity_error(&mut schedules);
        let mut world = World::new();
        world.insert_resource(TreeObserved::default());
        for (tag, root_x) in [(0u8, 10.0f32), (1u8, 20.0f32)] {
            let root = world
                .spawn((
                    TreeTag(tag),
                    Transform::from_translation(Vec3::new(root_x, 0.0, 0.0)),
                ))
                .id();
            world.spawn((
                TreeTag(tag),
                Child,
                Parent(root),
                Transform::from_translation(Vec3::new(2.0, 0.0, 0.0)),
            ));
        }

        schedules.initialize(&mut world).unwrap();
        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);

        assert!((world.resource::<TreeObserved>().0[0] - 17.0).abs() < 1e-5);
        assert!((world.resource::<TreeObserved>().0[1] - 22.0).abs() < 1e-5);
    }

    #[test]
    fn explicit_before_and_after_order_systems_inside_pre_transform() {
        fn a(mut log: ResMut<Log>) {
            log.0.push("a");
        }
        fn b(mut log: ResMut<Log>) {
            log.0.push("b");
        }
        fn c(mut log: ResMut<Log>) {
            log.0.push("c");
        }
        fn d(mut log: ResMut<Log>) {
            log.0.push("d");
        }
        fn post(mut log: ResMut<Log>) {
            log.0.push("post");
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_post_update_systems(
                TransformPhase::PreTransform,
                (d.after(c), c.after(b), a.before(b), b),
            );
            s.add_post_update_systems(TransformPhase::PostTransform, post);
        });
        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        set_post_update_ambiguity_error(&mut schedules);
        let mut world = World::new();
        world.insert_resource(Log::default());

        schedules.initialize(&mut world).unwrap();
        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);

        assert_eq!(world.resource::<Log>().0, vec!["a", "b", "c", "d", "post"]);
    }

    #[test]
    fn user_sets_and_internal_sets_coexist_in_post_update() {
        fn first(mut log: ResMut<Log>) {
            log.0.push("first");
        }
        fn second(mut log: ResMut<Log>) {
            log.0.push("second");
        }
        fn post(mut log: ResMut<Log>) {
            log.0.push("post");
        }

        // FirstSet/SecondSet are user set types distinct from the internal
        // PreTransformSet/TransformPropagationSet/PostTransformSet.
        let recipe = RuntimeRegistration::new(|s| {
            s.configure_sets(RuntimePhase::PostUpdate, (FirstSet, SecondSet).chain());
            s.add_post_update_systems(
                TransformPhase::PreTransform,
                (second.in_set(SecondSet), first.in_set(FirstSet)),
            );
            s.add_post_update_systems(TransformPhase::PostTransform, post);
        });
        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        set_post_update_ambiguity_error(&mut schedules);
        let mut world = World::new();
        world.insert_resource(Log::default());

        schedules.initialize(&mut world).unwrap();
        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);

        assert_eq!(world.resource::<Log>().0, vec!["first", "second", "post"]);
    }

    #[test]
    fn unordered_conflicting_systems_in_typed_phase_or_user_set_remain_ambiguous() {
        fn inc_a(mut counter: ResMut<Counter>) {
            counter.0 += 1;
        }
        fn inc_b(mut counter: ResMut<Counter>) {
            counter.0 += 1;
        }

        // Same phase, no shared user set, no ordering: still a real ambiguity.
        let recipe = RuntimeRegistration::new(|s| {
            s.add_post_update_systems(TransformPhase::PostTransform, (inc_a, inc_b));
        });
        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        set_post_update_ambiguity_error(&mut schedules);
        let error = schedules
            .initialize(&mut World::new())
            .expect_err("typed phase must not auto-chain conflicting systems");
        assert!(matches!(error.error(), ScheduleBuildError::Ambiguity(_)));

        // Same user set, no requested ordering: a set is not an implicit chain.
        let recipe = RuntimeRegistration::new(|s| {
            s.configure_sets(RuntimePhase::PostUpdate, FirstSet);
            s.add_post_update_systems(
                TransformPhase::PostTransform,
                (inc_a.in_set(FirstSet), inc_b.in_set(FirstSet)),
            );
        });
        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        set_post_update_ambiguity_error(&mut schedules);
        let error = schedules
            .initialize(&mut World::new())
            .expect_err("user system set must not become a sequential chain");
        assert!(matches!(error.error(), ScheduleBuildError::Ambiguity(_)));
    }

    #[test]
    fn independent_read_only_systems_in_typed_phase_have_no_ambiguity() {
        fn read_one(log: Res<Log>, mut left: ResMut<Left>) {
            left.0 = log.0.len();
        }
        fn read_two(log: Res<Log>, mut right: ResMut<Right>) {
            right.0 = log.0.len();
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_post_update_systems(TransformPhase::PostTransform, (read_one, read_two));
        });
        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        set_post_update_ambiguity_error(&mut schedules);
        let mut world = World::new();
        world.insert_resource(Log(vec!["x"]));
        world.insert_resource(Left::default());
        world.insert_resource(Right::default());

        schedules.initialize(&mut world).unwrap();
        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);

        assert_eq!(world.resource::<Left>().0, 1);
        assert_eq!(world.resource::<Right>().0, 1);
    }

    #[test]
    fn same_system_in_update_and_post_transform_runs_once_per_phase() {
        fn count(mut counter: ResMut<Counter>) {
            counter.0 += 1;
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_systems(RuntimePhase::Update, count);
            s.add_post_update_systems(TransformPhase::PostTransform, count);
        });
        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        set_post_update_ambiguity_error(&mut schedules);
        let mut world = World::new();
        world.insert_resource(Counter::default());

        schedules.initialize(&mut world).unwrap();
        schedules.run_phase(RuntimePhase::Update, &mut world);
        assert_eq!(world.resource::<Counter>().0, 1);
        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);
        assert_eq!(world.resource::<Counter>().0, 2);
        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);
        assert_eq!(world.resource::<Counter>().0, 3);
        assert_eq!(
            builtin_propagation_count(schedules.schedule(RuntimePhase::PostUpdate)),
            1
        );
    }

    #[test]
    fn registration_recipe_reapplies_user_set_configuration_on_every_build() {
        fn first(mut log: ResMut<Log>) {
            log.0.push("first");
        }
        fn second(mut log: ResMut<Log>) {
            log.0.push("second");
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.configure_sets(RuntimePhase::PostUpdate, (FirstSet, SecondSet).chain());
            s.add_post_update_systems(
                TransformPhase::PreTransform,
                (second.in_set(SecondSet), first.in_set(FirstSet)),
            );
        });

        for build in 0..2 {
            let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
            set_post_update_ambiguity_error(&mut schedules);
            let mut world = World::new();
            world.insert_resource(Log::default());
            schedules.initialize(&mut world).unwrap();
            schedules.run_phase(RuntimePhase::PostUpdate, &mut world);
            assert_eq!(
                world.resource::<Log>().0,
                vec!["first", "second"],
                "build {build}: recipe set configuration must be applied again"
            );
        }
    }

    #[test]
    fn typed_phase_post_update_systems_are_skipped_in_editor_mode_only() {
        fn pre(mut runs: ResMut<Runs>) {
            runs.0 += 1;
        }
        fn post(mut runs: ResMut<Runs>) {
            runs.0 += 10;
        }

        let recipe = RuntimeRegistration::new(|s| {
            s.add_post_update_systems(TransformPhase::PreTransform, pre);
            s.add_post_update_systems(TransformPhase::PostTransform, post);
        });
        let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
        set_post_update_ambiguity_error(&mut schedules);
        let mut world = World::new();
        world.insert_resource(Runs::default());
        world.insert_resource(EngineMode::Editor);

        schedules.initialize(&mut world).unwrap();
        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);
        assert_eq!(world.resource::<Runs>().0, 0);

        *world.resource_mut::<EngineMode>() = EngineMode::Playing;
        schedules.run_phase(RuntimePhase::PostUpdate, &mut world);
        assert_eq!(world.resource::<Runs>().0, 11);
    }
}
