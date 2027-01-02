# P6.2 — Native ECS Scheduler and Gameplay System Registration

Status: implemented in P6.2. This stage replaces the old custom
`SystemScheduler` with native `bevy_ecs::Schedule` phases and prepares the
registration API for the P6.3 Runtime World. Play/Stop lifecycle and a separate
Runtime World are not implemented here.

## Why native `bevy_ecs::Schedule`

- `bevy_ecs 0.16.1` is already the engine ECS. No `bevy_app` or new Bevy crate is
  added.
- Bevy supplies system access analysis, ordering, `SystemSet`, run conditions,
  `Commands`/deferred synchronization, and exclusive systems.
- Keeping the old `SystemScheduler` and a native scheduler in parallel would
  give two execution models. The old scheduler was removed from production
  together with its tests; `Ecs` no longer owns duplicate schedules.
- Gameplay lifecycle remains engine-owned: the scheduler owns only schedules,
  not the Editor World, the future Runtime World, or Play/Stop state.

## Module layout

- `src/runtime/mod.rs` — module boundary and re-exports.
- `src/runtime/schedules.rs` — `RuntimePhase`, schedule labels, sets,
  `RuntimeRegistration`, `RuntimeBuildError`, and `RuntimeSchedules`.
- `src/core/lifecycle.rs` — transitional `GameLoop` coordinator over
  `RuntimeSchedules` for the shared Editor World (P6.3 replaces its runtime
  role with `GameplayRuntime`).

## Phases

Each phase is a real native `Schedule` with its own `ScheduleLabel` marker and
`ExecutorKind::SingleThreaded` is set explicitly on all five:

| `RuntimePhase` | Schedule label | P6.2 execution |
|---|---|---|
| `Startup` | `RuntimeStartup` | Explicit schedule. Not run automatically until P6.3 Play lifecycle. |
| `FixedUpdate` | `RuntimeFixedUpdate` | `GameLoop::tick` runs it 0..N times only in `EngineMode::Playing`. |
| `Update` | `RuntimeUpdate` | `GameLoop::tick` runs it once only in `EngineMode::Playing`. |
| `PostUpdate` | `RuntimePostUpdate` | `GameLoop::tick` runs it every frame; built-in transform propagation always runs, user systems are gated off in `EngineMode::Editor`. |
| `Shutdown` | `RuntimeShutdown` | Explicit schedule. Not run automatically until P6.3 Play lifecycle. |

`RuntimeSchedules::ALL` is not a combined schedule; the caller chooses the
order of explicit calls. New phases (Physics, Animation, Audio, Scripting) can
be added later without changing the registration concepts.

## Registration API

```rust
use bevy_ecs::schedule::{IntoScheduleConfigs, SystemSet};
use crate::runtime::{
    RuntimePhase, RuntimeRegistration, RuntimeSchedules, TransformPhase,
};

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
struct GameplayPreparation;

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
struct GameplayResolution;

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
struct TransformPreparation;

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
struct AfterTransform;

let recipe = RuntimeRegistration::new(|schedules| {
    // One system in a phase.
    schedules.add_system(RuntimePhase::Startup, init_player);

    // Native Bevy system sets and ordering in FixedUpdate/Update.
    schedules.configure_sets(
        RuntimePhase::Update,
        (GameplayPreparation, GameplayResolution).chain(),
    );
    schedules.add_systems(
        RuntimePhase::FixedUpdate,
        (apply_input, integrate_velocity.after(apply_input)),
    );
    schedules.add_systems(
        RuntimePhase::Update,
        prepare_gameplay.in_set(GameplayPreparation),
    );
    schedules.add_systems(
        RuntimePhase::Update,
        resolve_gameplay.in_set(GameplayResolution),
    );

    // Typed PostUpdate transform phases (P6.8).
    schedules.configure_sets(
        RuntimePhase::PostUpdate,
        (TransformPreparation, AfterTransform).chain(),
    );
    schedules.add_post_update_systems(
        TransformPhase::PreTransform,
        update_camera.in_set(TransformPreparation),
    );
    schedules.add_post_update_systems(
        TransformPhase::PostTransform,
        spatialize_audio.in_set(AfterTransform),
    );
    schedules.add_system(RuntimePhase::Shutdown, cleanup_player);
});
```

`add_system` and `add_systems` accept normal Bevy system configurations
(`.before`, `.after`, `.chain`, `.in_set`, `.run_if`, tuples). `TransformPhase`
and `add_post_update_systems` are the typed P6.8 way to select the PostUpdate
transform stage. A user-defined set must be configured with
`RuntimeSchedules::configure_sets` in the target phase before systems are
ordered against it.

The registration closure is an `Fn`, not `FnOnce`, because it is applied again
to fresh schedules. A registration recipe must not assume a single build; every
`configure_sets` call and phase registration is applied again for each Play.

### Built-in systems

`RuntimeSchedules::new()` registers the built-in transform propagation system
once in `PostUpdate` inside `TransformPropagationSet`. Applying a registration
recipe never adds it again. User code cannot remove it and must not add systems
to `TransformPropagationSet`.

## Registration recipe and rebuilding

`RuntimeRegistration` is a reusable recipe. Apply it to a fresh set:

```rust
let recipe = RuntimeRegistration::new(register_gameplay);
let mut schedules = RuntimeSchedules::from_registration(Some(&recipe));
let mut world = World::new();

schedules.initialize(&mut world)?;
schedules.run_phase(RuntimePhase::Startup, &mut world);
// ... frame phases ...
schedules.run_phase(RuntimePhase::Shutdown, &mut world);
```

Each call to `RuntimeSchedules::from_registration(Some(&recipe))` creates five
new native schedules and calls the recipe once. Built-in systems are registered
in each fresh set, never duplicated within a set. The old built schedules are
not copied. `GameLoop::with_registration` and
`EngineApp::set_runtime_registration` use the same path; the app stores the
recipe for P6.3 per-Play builds.

## System sets and ordering (P6.2 + P6.8 contract)

`PostUpdate` has the canonical native chain:

```text
PreTransformSet -> TransformPropagationSet -> PostTransformSet
```

- `PreTransformSet`: systems that prepare transforms (animation sampling,
  camera follow, gameplay post-update). They run before built-in propagation,
  so local `Transform` or `Parent` changes affect the current propagation pass.
- `TransformPropagationSet`: built-in `propagate_transforms`, exactly one
  system, after all `PreTransformSet` systems. User systems must not be added to
  this set. No second propagation is registered in Update, FixedUpdate or any
  other phase.
- `PostTransformSet`: systems that read final `GlobalTransform` values after
  propagation in the same `PostUpdate` (audio spatialization, late gameplay,
  diagnostics).

### Public P6.8 API

- `TransformPhase::{PreTransform, PostTransform}` is the typed selector for the
  two user stages of `PostUpdate`.
- `RuntimeSchedules::add_post_update_systems(phase, systems)` registers systems
  or system groups in the selected phase. It applies the matching native set
  (`PreTransformSet` or `PostTransformSet`) plus the existing P6.2 gameplay
  gate, and preserves all native `.before`, `.after`, `.chain`, `.in_set`,
  `.run_if` and tuple configuration.
- `RuntimeSchedules::add_system` / `add_systems` remain the general native API
  for every phase, including user-defined `SystemSet`s and explicit
  `.in_set(PreTransformSet)` / `.in_set(PostTransformSet)`.
- `RuntimeSchedules::configure_sets` configures native set ordering in a phase.
  User set types are separate from the internal set types; the internal chain
  is configured once in `RuntimeSchedules::new()` and is never duplicated per
  registration.

The schedule graph is built once per fresh `RuntimeSchedules` (each Play gets
fresh schedules from the same `RuntimeRegistration` recipe). Adding systems to
a phase or calling the typed helper does not create extra schedules, extra
transform passes or additional propagation systems.

### Ordering rules

- Ordering comes only from native Bevy constraints: `.before(...)`,
  `.after(...)`, `.chain()`, `configure_sets` set chains/edges and the built-in
  transform phase chain. **Registration order alone is not a public ordering
  guarantee.** If two systems must run in a given order, express it explicitly
  (directly or through sets).
- A `SystemSet` groups systems; it is not an implicit `.chain()`. Systems in the
  same user set are unordered unless the user adds `.chain()` or explicit
  before/after constraints.
- `add_post_update_systems` never chains systems inside a phase or a user set.
  Independent systems stay eligible for parallel scheduling; conflicting
  mutable accesses without ordering stay native ambiguities.
- `PreTransformSet` is guaranteed before propagation and `PostTransformSet` is
  guaranteed after propagation. A `PreTransform` system and a `PostTransform`
  system have no ambiguity with `propagate_transforms` when they use the typed
  helper (or the explicit sets).
- A user system that modifies local transforms or hierarchies and must affect
  the current frame belongs in `TransformPhase::PreTransform`. A system that
  reads propagated `GlobalTransform` in the same `PostUpdate` belongs in
  `TransformPhase::PostTransform`. Systems that do not touch transforms can use
  either phase; choosing one does not create an ordering edge to other user
  systems beyond the phase boundary.
- A system in `PreTransformSet` that is also in a user set configured `.before`
  propagation, or a `PostTransformSet` system configured `.after` propagation,
  is handled by the same native set graph. Do not add systems to
  `TransformPropagationSet`.

### Default behavior for ordinary PostUpdate systems

Legacy registration via `RuntimeSchedules::add_system(RuntimePhase::PostUpdate,
...)` / `add_systems(RuntimePhase::PostUpdate, ...)` keeps the P6.2 behavior
unchanged: the systems receive the gameplay gate but are **not** placed in a
transform phase automatically. They have no ordering guarantee relative to
`propagate_transforms`, remain observable as native ambiguities when they
conflict with the exclusive propagation system, and emit a `tracing::warn!`
diagnostic at registration recommending `add_post_update_systems`. Legacy code
that explicitly used `.in_set(PreTransformSet)` or `.in_set(PostTransformSet)`
with the old method remains ordered as before. This preserves compatibility
without silently changing existing ordering.

### Ambiguity diagnostics

Production schedules keep native `ambiguity_detection: LogLevel::Warn` (not
disabled and not globally suppressed).

- Production `RuntimeSchedules::new()` has only built-in `propagate_transforms`
in `PostUpdate` and initializes without ambiguity warnings.
- Typed `PreTransform` / `PostTransform` user systems are ordered against
  propagation by the set chain and do not trigger propagation ambiguity
  warnings.
- Two user systems that write the same `ResMut` (or otherwise conflict)
  without ordering remain a real ambiguity and still produce the native
  diagnostic. The API does not hide this by chaining systems or by disabling
  detection.
- Read-only independent systems and disjoint resource/component accesses do not
  conflict and remain valid without ordering edges.
- Tests may mirror a production graph with `LogLevel::Error` to prove what is
  ordered; this is a test diagnostic, not a production setting change. Native
  Bevy ambiguity diagnostics are transitive only where the dependency graph
  actually connects systems: a constraint in the wrong direction leaves an
  indirect pair unordered and warnings stay visible.

### Future MultiThreaded execution requirements

P6.8 keeps `ExecutorKind::SingleThreaded` and does not enable the Cargo
`multi_threaded` feature. If a future approved stage enables a real parallel
executor:

- keep explicit `.before`/`.after`/set ordering for every producer/consumer or
  conflicting pair; do not rely on registration order;
- keep conflicting writes to shared `ResMut` resources explicitly ordered or
  redesign the data flow so they do not conflict;
- keep independent read-only/disjoint systems unconstrained so they can run in
  parallel;
- remember that exclusive systems (including built-in `propagate_transforms`)
  and `Commands` deferred boundaries serialize as native Bevy requires;
- preserve the `PreTransformSet -> TransformPropagationSet -> PostTransformSet`
  contract, so transform-producing and transform-consuming systems remain
  correctly ordered under either executor.

`propagate_transforms` is registered as an exclusive native system and is
unchanged algorithmically. Renderer snapshot extraction still happens after
`GameLoop::tick` returns, so it sees the propagated `GlobalTransform`.
The Editor viewport keeps its pre-existing idempotent direct refresh call when
UI edits happen after the frame snapshot; it is not a second scheduler
registration or a second propagation algorithm.

### Transitional Editor guard

In P6.2 the Editor and Play modes still share one World. `GameLoop::tick`
already skips `FixedUpdate`/`Update` outside `Playing`. Because `PostUpdate`
must run built-in transform propagation in Edit mode, user systems registered
through `RuntimeSchedules::add_systems(RuntimePhase::PostUpdate, ...)` are
wrapped in a native run condition:

```text
EngineMode is absent      -> run (standalone World / future Runtime World)
EngineMode::Editor        -> skip
EngineMode::Playing       -> run
EngineMode::Paused        -> run (matching the transitional PostUpdate phase)
```

The built-in propagation system is not gated. `Startup` and `Shutdown` are not
run by `GameLoop::tick`, so they cannot execute gameplay in Edit mode either.

## Execution semantics

- All five schedules use `ExecutorKind::SingleThreaded` explicitly. No custom
  thread pool and no multi-threaded executor are used in P6.2.
- Build settings use `ambiguity_detection: LogLevel::Warn`,
  `hierarchy_detection: LogLevel::Warn` (default), and
  `auto_insert_apply_deferred: true` (default).
- Explicit order comes from Bevy `.before`/`.after`/`.chain` and configured
  `SystemSet` chains. Unconstrained systems have no order guarantee; tests do
  not rely on registration order for them.
- `Commands` and other deferred buffers apply automatically at ordering edges
  and at schedule end through Bevy's native build pass.
- Scheduling and initialization happen outside the normal per-frame path.
  Repeated `run_phase` calls do not rebuild an initialized schedule.

## Error and panic semantics

- `RuntimeSchedules::initialize(&mut World)` returns
  `Result<(), RuntimeBuildError>`. The error carries the failing
  `RuntimePhase` and the native `ScheduleBuildError`.
- `RuntimeSchedules::run_phase` calls native `Schedule::run`. If a schedule was
  never initialized and its graph is invalid, `Schedule::run` panics. A panic
  inside a system propagates to the caller; P6.2 does not catch it and does not
  mark execution successful.
- In the release profile (`panic = "abort"` in `Cargo.toml`), a panic aborts the
  process instead of unwinding. This is a process-level limitation.
- Fallible systems returning `Result` are dispatched through Bevy's default
  error handler, which panics because `configurable_error_handler` is not
  enabled in P6.2. Non-fatal error latching, fail-stop, Startup/Shutdown error
  policy, and recovery belong to P6.3 `GameplayRuntime`.
- `GameLoop` timings (`fixed_ms`, `update_ms`, `post_ms`, `steps`) are phase
  wall-clock measurements, not per-system timings. The Performance Monitor
  system list is name/phase only; no fabricated timings are shown.

## Allocations and performance notes

- Registration allocates boxed systems and schedule graph nodes once per
  build; recipe application runs once per `from_registration` call.
- `Schedule::initialize` allocates the executable graph and executor state the
  first time a schedule is initialized (or after its graph changes).
- `run_phase` adds no allocation or rebuild in `RuntimeSchedules` itself; it
  forwards to native `Schedule::run`. Bevy may allocate internally (for
  example deferred buffers), which is not benchmarked in P6.2.
- `system_infos` allocates strings for the Performance Monitor panel only when
  the panel reads it; it is not called from the simulation path.
- No performance improvement is claimed without measurement.

## Not implemented in P6.2

- Separate Runtime World, Play/Stop lifecycle integration, and automatic
  Startup/Shutdown execution (P6.3).
- `RuntimeTime`, fixed accumulator redesign, Pause/Step Frame, time scale, and
  interpolation (P6.4).
- Input snapshots, FixedInput, gameplay events, and focus-loss semantics (P6.5).
- Per-system scheduler timings, diagnostics, and parallel execution
  measurements (P6.6).
- Physics, Animation, Audio, Scripting, Navigation, multi-threaded executor,
  dynamic dependency graphs, or a plugin framework.

## How P6.3/P6.4 use this infrastructure

`EngineApp` keeps the `RuntimeRegistration` recipe. On Play, P6.3 creates a new
Runtime World, builds fresh `RuntimeSchedules` from the same recipe with
`RuntimeSchedules::from_registration`, calls `initialize(&mut runtime_world)`
and rejects Play on `RuntimeBuildError`, runs `Startup` once and one initial
`PostUpdate`. P6.4 adds the fixed-timestep frame loop: each Running frame runs
`FixedUpdate` 0..N times (bounded by config), then `Update` once and
`PostUpdate` once; Paused stops automatic frames and Step runs one
`FixedUpdate` plus `PostUpdate`. On Stop it runs `Shutdown` best-effort and
drops the Runtime World and schedules. The Editor World no longer runs runtime
schedules, so the transitional `EngineMode` PostUpdate gate becomes unnecessary
once the World split lands.
