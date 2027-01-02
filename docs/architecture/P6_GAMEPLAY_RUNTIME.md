# P6.3/P6.4 Gameplay Runtime: Runtime World, Play/Stop and Fixed-Timestep Loop

This document describes the P6.3 Runtime World ownership/lifecycle and the P6.4
fixed-timestep frame loop on top of the P6.2 gameplay scheduler. It covers the
Runtime World, Play/Stop, runtime time, frame execution, Pause/Resume/Step,
render World selection, and the editor UI policy during Play/Paused.

## 1. Ownership model

- `EngineApp` owns `runtime: Option<GameplayRuntime>`. `None` is the explicit
  `Stopped` state. `Some(runtime)` is an active Play session in `Running` or
  `Paused` state.
- `GameplayRuntime` (in `src/runtime/lifecycle.rs`) owns:
  - a separate, fresh `bevy_ecs::World` (the Runtime World);
  - a fresh `RuntimeSchedules` built from the shared `RuntimeRegistration`
    recipe for every Play session;
  - the validated `GameplayRuntimeConfig` used by the frame loop;
  - lifecycle state (`RuntimeLifecycleState::{Stopped, Starting, Running,
    Paused}`), the spawned scene entity list, and Shutdown completion state.
- `Starting` is only the internal build phase inside `GameplayRuntime::new` and
  is never exposed as a steady state. `Stopped` is represented by the `None`
  slot in `EngineApp`.
- `GameplayRuntime` does not own the Editor World, the renderer, input state,
  or the editor UI. The Editor World is owned by `EngineApp::ecs.world` and is
  never passed to `GameplayRuntime`.
- `EngineMode` is not inserted into the Runtime World. The Editor World keeps
  its own `EngineMode::Editor` resource.
- The Runtime World inserts a clean `RuntimeTime` resource before `Startup`.
  The Editor World's legacy `EngineTime` is not used by runtime systems; there
  is one runtime time source per Runtime World.

## 2. Runtime configuration

`GameplayRuntimeConfig` (`src/runtime/time.rs`) is the single source of loop
parameters:

| Field | Default | Meaning |
|---|---:|---|
| `fixed_timestep` | `1.0 / 60.0` s | Fixed simulation step |
| `max_frame_delta` | `0.25` s | Maximum raw delta accepted per frame |
| `max_fixed_steps_per_frame` | `8` | Catch-up limit for FixedUpdate |

`GameplayRuntimeConfig::validate()` returns a typed `RuntimeConfigError`:

- `FixedTimestepNotFinite`, `FixedTimestepNotPositive`;
- `MaxFrameDeltaNotFinite`, `MaxFrameDeltaNotPositive`;
- `MaxFixedStepsZero`.

`GameplayRuntime::new` uses `GameplayRuntimeConfig::default()`;
`GameplayRuntime::with_config(scene, registration, config)` validates first and
returns `RuntimeInitError::Config` on failure without creating a runtime or
running Startup. `EngineApp` stores one config (`set_runtime_config`) and passes
it to the next Play; `start_runtime_session_with_config` validates before the
snapshot, so an invalid config leaves both the Editor World and the runtime slot
untouched. No time scaling is implemented.

## 3. RuntimeTime resource

`RuntimeTime` is an ECS `Resource` in the Runtime World with `f64` seconds for
all time values (no `f32`/`f64` mixing and no Bevy `Time` resource). It is
available to Startup, FixedUpdate, Update, PostUpdate and Shutdown systems.

Initial state at Play: `elapsed = 0`, `fixed_elapsed = 0`, `accumulator = 0`,
`dropped_time = 0`, `clamped_time = 0`, `frame_number = 0`, `fixed_tick = 0`,
`fixed_steps_this_frame = 0`, `interpolation_alpha = 0`, raw/clamped deltas `0`,
and `fixed_timestep` set from config. The resource is inserted before `Startup`.
Stop destroys it together with the Runtime World; the next Play starts clean.

| Field | Semantics |
|---|---|
| `raw_frame_delta` | Raw delta passed to the current Running frame before clamping. `0` for Step and while Paused. |
| `clamped_frame_delta` | Raw delta clamped to `max_frame_delta`; the delta seen by Update/PostUpdate and added to `elapsed`. `0` for Step/Paused. |
| `fixed_timestep` | Configured fixed delta (`fixed_delta()` returns the same value). |
| `elapsed` | Sum of clamped delta over active Running frames. Paused time and Step operations do not add to it. |
| `fixed_elapsed` | `fixed_tick * fixed_timestep`; advances only on executed FixedUpdate ticks. |
| `accumulator` | Fractional fixed time remaining; kept `< fixed_timestep` after every processed frame. Preserved across Pause/Resume/Step. |
| `clamped_time` | Total time removed by the `max_frame_delta` clamp. |
| `dropped_time` | Total whole fixed-step intervals discarded when the catch-up limit was reached. Separate from `clamped_time`. |
| `interpolation_alpha` | `accumulator / fixed_timestep` in `[0, 1)`, finalized after PostUpdate. Exposed for diagnostics/render consumers only; transform interpolation is not implemented. |
| `frame_number` | 1-based count of processed Running frames and explicit Step operations; does not increase while Paused. |
| `fixed_tick` | 1-based count of executed FixedUpdate ticks. |
| `fixed_steps_this_frame` | Number of FixedUpdate steps in the most recent Running frame or Step; `0` after an idle Paused frame. |

### Precision

All runtime time values use `f64` seconds. The fixed timestep is not converted
to an integer nanosecond step, so `1/60` keeps the same representation in
config, accumulator, and `fixed_elapsed`; fractional remainders are subtracted
in the same representation. Tests cover 30 consecutive fractional frames and
check there is no accumulated loss within `1e-12` s. The accumulator is kept
strictly below `fixed_timestep` after each active frame.

## 4. Frame loop (Running)

`GameplayRuntime::advance_frame(raw_delta_seconds: f64)` is the deterministic
entry point; tests pass deltas directly without sleep or wall-clock time. In
production `EngineApp::update` passes the single authoritative frame delta from
`Clock::tick()` (the same delta used by the Editor loop and FPS log). There are
no independent `Instant` frame-delta timers.

For a Running frame:

1. Read raw delta. Non-finite or negative values are treated as `0` (the app
   clock always supplies a non-negative `Duration`).
2. Clamp raw delta to `max_frame_delta`; `raw - clamped` is added to
   `clamped_time` and reported as `clamped_time_this_frame`.
3. Store raw/clamped delta, clear `fixed_steps_this_frame`, increment
   `frame_number`, add clamped delta to `elapsed` and `accumulator`.
4. While `accumulator >= fixed_timestep` and `steps < max_fixed_steps_per_frame`:
   - before running FixedUpdate, increment `fixed_tick`, set
     `fixed_elapsed = fixed_tick * fixed_timestep`, set
     `fixed_steps_this_frame = steps + 1`;
   - run native `FixedUpdate` schedule;
   - after it returns, subtract `fixed_timestep` from `accumulator`; increment
     `steps`.
5. If the catch-up limit was reached and `accumulator >= fixed_timestep`,
   discard all remaining whole fixed steps (`floor(accumulator / fixed)`), keep
   only the fractional remainder (`< fixed_timestep`), add the discarded whole
   steps to `dropped_time`, and report them as `dropped_time_this_frame`.
6. Run `Update` once (observes raw/clamped delta, updated `elapsed`, final
   `dropped_time`, and completed `fixed_steps_this_frame`).
7. Run `PostUpdate` once: user systems registered with
   `add_post_update_systems(TransformPhase::PreTransform, ...)`, then built-in
   transform propagation, then user systems registered with
   `add_post_update_systems(TransformPhase::PostTransform, ...)` (the native
   `PreTransformSet -> TransformPropagationSet -> PostTransformSet` chain).
8. Finalize `interpolation_alpha = accumulator / fixed_timestep` (guaranteed
   `[0, 1)`) and set `fixed_steps_this_frame = steps`.

Schedule order in Running is strictly:

```text
FixedUpdate (0..N, N <= max_fixed_steps_per_frame) -> Update (1) -> PostUpdate (1)
```

Startup runs only at Play; Shutdown runs only at Stop. P6.4 preserves the P6.3
guarantee that Play runs Startup once and one initial PostUpdate for transform
propagation before the first render extraction; that initial PostUpdate does
not advance runtime time or frame count. PostUpdate retains the
`PreTransformSet -> TransformPropagationSet -> PostTransformSet` chain from
P6.2; Transform Propagation is not moved to Update or FixedUpdate. See
section 13 for the P6.8 typed phase contract and ordering API.

`RuntimeFrameStats` returns `fixed_steps`, per-frame clamped/dropped time, and
wall-clock timing values used for the Performance Monitor. Wall-clock timing
never feeds `RuntimeTime`.

While Stopped or Paused, `advance_frame` is a complete no-op returning zero
stats: no World state, time, frame number or schedule runs. While Paused the
application still renders the Runtime World, but automatic gameplay execution
stops. The fractional accumulator and alpha are preserved across
Pause/Resume, so the next Running frame continues from the retained fraction;
paused time is never added and there is no catch-up burst after Resume.

## 5. Pause, Resume and Single Step

`GameplayRuntime` exposes:

- `pause() -> Result<(), RuntimeControlError>`: valid only in Running. Moves to
  Paused. The Runtime World, render source, ECS state and schedules are kept;
  automatic FixedUpdate/Update/PostUpdate stop; runtime elapsed does not grow.
- `resume() -> Result<(), RuntimeControlError>`: valid only in Paused. Moves to
  Running on the same World/schedules; no Startup, no schedule rebuild, no ECS
  reset, no accumulator reset, no paused-time catch-up.
- `step() -> Result<RuntimeFrameStats, RuntimeControlError>`: valid only in
  Paused. Executes exactly one FixedUpdate tick with the configured fixed
  timestep, then one PostUpdate (including transform propagation). It sets raw
  and clamped frame delta to `0`, increments `frame_number` and `fixed_tick` by
  one, updates `fixed_elapsed`, sets `fixed_steps_this_frame = 1`, does not run
  variable Update, does not add real delta to `elapsed`/accumulator, does not
  alter a deferred queue, does not recreate schedules, does not run
  Startup/Shutdown, and stays Paused. Repeated calls each execute one tick.
  Step runs immediately and deterministically at the call site; there is no
  Step command queue.

Typed invalid transitions (state is never partially changed):

| Command | State | Error |
|---|---|---|
| Pause | Stopped | `PauseWhileStopped` |
| Pause | Paused | `PauseWhilePaused` |
| Resume | Stopped | `ResumeWhileStopped` |
| Resume | Running | `ResumeWhileRunning` |
| Step | Stopped | `StepWhileStopped` |
| Step | Running | `StepWhileRunning` |

Stop is valid from Running and Paused: `stop_runtime_session` takes the runtime
out, runs Shutdown once, drops the Runtime World/schedules/time, and returns
`Stopped` (or `AlreadyStopped` for a repeated Stop). Shutdown panics propagate.

## 6. Render World selection

`EngineApp` selects exactly one active render World through
`active_render_world`:

- Edit/Stopped (`runtime == None`): Editor World.
- Running (`runtime == Some`, Running): Runtime World.
- Paused (`runtime == Some`, Paused): the same Runtime World.
- Stop: Runtime World is destroyed and the selector returns to the Editor
  World.

Pause/Resume/Step do not call `Renderer::on_active_world_changed`, so they do
not clear renderer caches or switch rendering back to Editor. Only Play and
Stop switch worlds. The single extraction path remains
`RenderSnapshot::collect_for_active_world`; `collect_from` and
`collect_from_runtime` delegate to the same internal implementation.

In Play/Paused runtime extraction:

- prefers a scene camera and never picks the editor rig;
- accepts an editor camera pose as a view-only fallback when the Runtime World
  has no camera. The fallback is passed to extraction only and is never
  inserted into the Runtime World. `EngineApp` copies the editor viewport FOV
  so framing matches Edit.

`Renderer::on_active_world_changed` (Play/Stop only):

- clears entity-keyed `RenderableResolutionCache` entries, negative entries and
  scratch;
- retains only preview sentinel keys (entity bits `0`) in
  `pending_model_uploads` and `model_transforms`;
- clears active GPU keys and invalidates the shadow map;
- keeps shared GPU assets and all render algorithms unchanged.

## 7. Editor UI policy and runtime controls

The Editor emits `EditorPlaybackRequest::{Play, Pause, Resume, Step, Stop}` and
the app consumes requests; the Editor never changes the Runtime World or
lifecycle directly. `EngineApp` pushes the authoritative runtime state into the
editor through `Editor::set_runtime_state`; the editor stores only this display
mirror. `Editor::mode_edit_allowed()` is true only in Stopped.

Toolbar controls:

- Play: enabled in Edit (Stopped);
- Pause: enabled in Running;
- Resume and Step: enabled in Paused;
- Stop: enabled in Running and Paused.

`EngineApp` exposes `pause_playback`, `resume_playback`, `step_playback`; each
returns the typed control error, reports a warning notification/log on refusal,
and resyncs the editor mirror from `GameplayRuntime` state. Status text is
`Playing (Runtime World)` in Running and `Paused (Runtime World)` in Paused;
the Performance Monitor mode badge derives from the same state mirror.

While the runtime is active (Running or Paused), the P6.3 UI gating stays in
force:

- Disabled: Save/Save As, Reload, Open scene, New scene; toolbar Add Actor,
  Save, Undo/Redo; Edit menu Undo/Redo and Focus Selected; Tools Reset Camera
  Orbit; viewport Reset Camera/Focus; keyboard mutations (Delete, Ctrl+S,
  Ctrl+A, Ctrl+D, Ctrl+Z/Ctrl+Y, F, Escape gizmo/deselect); viewport
  interactions, gizmo dragging, context menu, overlays, asset/model drag-drop;
  World Outliner, Details, Content Browser and History panels; pending
  asset/model-open, reimport, reload and asset lifecycle work; confirmation
  dialog answers.
- Allowed (read-only/view): viewport rotation/zoom/pan navigation, camera view
  modes, selection display, Output Log, Asset Preview/Details, Script Editor,
  Graphics Settings, Performance Monitor, workspace/layout controls.

Selection and undo/redo history stay intact across Play/Paused/Stop. Saving
the Runtime World into an editor scene file is impossible: Save targets only
the Editor World and is gated off while the runtime is active.

## 8. Play/Stop atomicity and error/panic semantics

Play (`EngineApp::start_playback` / `start_runtime_session_with_config`):

1. `AlreadyRunning` when a session is active (Running or Paused).
2. `EditorDegraded(reason)` when the editor is degraded.
3. Config validation; typed `RuntimeInitError::Config`.
4. Snapshot the live Editor World in memory with `Editor::serialize_live_scene`
   (Scene v2; no disk I/O and no RON/schema change).
5. `GameplayRuntime::with_config`:
   - validate config and Scene;
   - create a new World with fresh `PersistentIdRegistry` and clean
     `RuntimeTime`;
   - spawn via the single `scene::spawn_scene_into_world` path (validation
     before mutations; rollback on UID failure);
   - build and initialize fresh schedules from the recipe;
   - run `Startup` once;
   - run one initial `PostUpdate`;
   - readiness check requires `PersistentIdRegistry` and `RuntimeTime`; on
     failure run `Shutdown` once and return `RuntimeInitError::NotReady`.
6. Only after success store the runtime, call
   `Renderer::on_active_world_changed`, clear active GPU keys, and push
   Running state to the editor.

On any recoverable failure `runtime` remains `None`, the editor remains Edit,
and the Editor World is untouched. `RuntimePlayError::{AlreadyRunning,
EditorDegraded, Snapshot, Init}` and `RuntimeInitError::{Config, Scene,
Schedule, NotReady}` are typed. Startup/Shutdown panics propagate through
native `Schedule::run`; production has no `catch_unwind`; release uses
`panic = "abort"`.

## 9. Unsupported components and limitations

The in-memory snapshot uses the existing Scene v2 schema and serializer. No
RON format or scene schema change was made. Components not in Scene v2 are not
copied into the Runtime World: `AudioSource`, `StaticObject`, `DynamicObject`,
`Tag`, `Collider`, `RigidBody`, `CameraMarker`, and editor-only
`CameraController`. They remain untouched in the Editor World, so Stop never
loses them and no data is rewritten on disk.

Not implemented in P6.4:

- transform interpolation between fixed ticks (`interpolation_alpha` is only
  exposed data);
- time scaling, time dilation, or manual runtime clock control;
- deterministic lockstep or networking;
- input polling/`InputFrame`/`FixedInput`, events/messages, physics, animation,
  scripting, navigation;
- pause menu or any new UI system;
- multi-threaded schedule executor or per-system scheduler timing;
- P5 renderer/GPU architecture changes (none were needed);
- separate gameplay loop time source (Editor `EngineTime` remains separate and
  is not used by runtime systems).

The Runtime World still has no camera of its own when the scene has none; the
editor camera pose is a view-only fallback. When a scene camera exists it wins.

## 10. Tests

CPU deterministic tests (no sleep, no real-time dependency) cover:

- `src/runtime/time.rs`: default config contract, typed validation errors for
  every invalid parameter class, clean initial `RuntimeTime`.
- `src/runtime/lifecycle.rs`:
  - frame delta below one fixed step (0 fixed, 1 update, 1 post; accumulator
    and alpha);
  - exactly one fixed step;
  - multiple fixed steps with one update and one post;
  - fractional accumulator carry over 30 frames without drift;
  - huge delta clamp, bounded catch-up, dropped vs clamped time, bounded
    accumulator, no infinite loop;
  - invalid config typed error and no Startup;
  - exact schedule order `FixedUpdate x N -> Update -> PostUpdate`, fixed delta
    / frame delta / frame number / fixed tick, and transform propagation in the
    existing PostUpdate set chain;
  - Pause stops automatic execution and preserves World/accumulator; paused
    frame deltas are ignored; Resume continues the same World without paused
    time; invalid Pause/Resume errors;
  - Step runs one FixedUpdate + PostUpdate, no Update, no real delta, stays
    Paused, repeated Step advances one fixed tick each;
  - ten Play -> Pause -> Step -> Resume -> Stop cycles, Stop from Paused,
    Shutdown once, fresh zeroed time per Play.
- `src/app.rs`: typed Stopped/Running/Paused invalid transitions, Paused keeps
  Runtime World as active render source, ten app-level
  Play/Pause/Step/Resume/Stop cycles preserving the Editor World, invalid
  runtime config refusing Play atomically, P6.3 atomic/render-world tests.
- Existing P6.2 scheduler and P6.3 lifecycle/editor/renderer regression tests.

## 11. P6.5 Runtime Input System and fixed input latching

P6.5 adds a platform input collector and two Runtime World ECS resources.
It does not change the P6.2 schedules or the P6.4 loop/time contract.

### Architecture

- `InputCollector` is owned by `EngineApp` and persists across Play/Stop.
  It is the only code that converts OS/window events into gameplay input.
  It keeps physical device state (keys, mouse buttons, modifiers, cursor
  position) and gameplay state separately, plus per-frame edges and deltas.
  There is no parallel event loop, custom scheduler, or global singleton.
- `PlatformInputEvent::{KeyPressed{key,repeat}, KeyReleased{key},
  MouseButtonPressed, MouseButtonReleased, CursorMoved, Scroll,
  ModifiersChanged, FocusLost, FocusGained}` is the device-level event
  used by the collector. Deterministic tests inject these events directly.
- `InputFrame` (ECS `Resource` in the Runtime World) is the game-facing
  snapshot for one application frame. It exposes `is_key_down`,
  `is_key_just_pressed`, `is_key_just_released`, the same three mouse
  queries, `modifiers()`, `cursor_position()`, `cursor_delta()` and
  `scroll_delta()`. Gameplay systems read it with `Res<InputFrame>` in
  Update/PostUpdate. It is not inserted into the Editor World.
- `FixedInput` (ECS `Resource` in the Runtime World) is the FixedUpdate
  snapshot. It exposes the same keyboard/mouse/modifier queries but no
  mouse deltas. Gameplay systems read it with `Res<FixedInput>` in
  FixedUpdate.
- Both resources are inserted before `Startup` runs, so Startup systems can
  read them; readiness requires both. They live only in the Runtime World
  and are dropped at Stop together with the World. Each Play inserts fresh
  clean resources; the Editor World never contains gameplay input state.
- `PendingInputEdges` is owned by `GameplayRuntime` and dropped with it.

### Keyboard and mouse mapping

- Keyboard uses physical `winit::keyboard::KeyCode` (`PhysicalKey::Code`).
  Non-`Code` physical keys are ignored. `event.repeat` never creates an edge;
  a duplicate press while already physically held never creates an edge; a
  duplicate release is ignored. Press and release in the same application
  frame can both be reported while held is false.
- Modifier keys are tracked both as physical keys (`ShiftLeft`, ...) and as
  `InputModifiers { shift, ctrl, alt, super_key }` from
  `WindowEvent::ModifiersChanged`.
- Mouse buttons reuse the existing `crate::input::MouseButton` enum:
  Left/Right/Middle; Back maps to `Other(3)`, Forward maps to `Other(4)`,
  `Other(v)` to `Other(v)`.
- Mouse values use raw winit physical device pixels (origin top-left) with no
  conversion to egui points or viewport pixels. The first observed cursor
  position establishes the origin with zero delta. Multiple moves and scroll
  events in one application frame accumulate. `cursor_delta` and
  `scroll_delta` are reported once in the frame's `InputFrame` and reset for
  the next frame.
- `GamepadButton` in `crate::input` is unchanged. P6.5 does not poll gamepad
  hardware and adds no gamepad dependency; see the limitation below.

### Editor UI capture (no leak)

`EngineApp::window_event` calls the existing `Editor::on_window_event`
(egui-winit) once and then classifies the event for gameplay capture:

- keyboard: captured when egui consumed the event or when the physical key is
  F1, F2, F5, or Tab;
- mouse button / cursor motion / scroll: over the viewport only when the
  cursor is inside the last drawn viewport rect and no higher egui layer
  (menu, popup, dialog, tooltip) is over that point
  (`Editor::pointer_over_viewport_physical`). A press captured by the UI
  keeps pointer capture until that button is released, even if the cursor
  moves away. Side panels, toolbar, overlays, and floating windows are
  captured.
- Editor events are still delivered exactly as before: the collector runs
  before the existing early return for consumed events, and the existing
  `Events<WindowEvent>`/`EngineInput`/Editor handling is unchanged. Pause,
  Resume, Step, Stop, Undo/Redo, Save, viewport camera/gizmo and selection
  use the existing paths.

Collector capture semantics: physical state is always updated. A captured
press creates no gameplay held state or edge. A release always closes a
gameplay-held key/button even if the release event itself is captured, so a
gameplay hold cannot stick when the pointer ends over UI. Captured cursor
motion updates the position and skips the delta across the captured gap;
captured scroll is ignored.

### Frame order

One application frame runs in this order:

1. `window_event` converts and classifies device events; collector state is
   updated.
2. `update()` processes legacy editor events and `sync_playback()`.
3. `InputCollector::take_frame()` builds the frame's `InputFrame`.
4. In Running, `GameplayRuntime::publish_input_frame` replaces the World's
   `InputFrame` and ORs its edges into the pending latch for the next
   `FixedUpdate` batch.
5. `advance_frame`: before each FixedUpdate tick, `FixedInput` is built from
   the current `InputFrame` held state and the pending edges; the complete
   batch runs; then pending edges and `FixedInput` edges are cleared. Update
   runs once, then PostUpdate runs once.

P6.4 time, accumulator, clamping, dropped-time, and Step semantics are
unchanged.

### Fixed edge latch contract

Edges are OR-accumulated across application frames until a frame executes at
least one FixedUpdate. They are cleared only after the whole batch finishes.
Every tick in one batch sees identical just_pressed/just_released edges while
the `down` flags reflect the current physically held state.

Example: Frame A presses Space with 0 fixed ticks; Frame B releases Space
with 0 fixed ticks; Frame C runs 3 fixed ticks. All 3 ticks see
`is_key_just_pressed(Space) == true`, `is_key_just_released(Space) == true`,
`is_key_down(Space) == false`. After the batch both edges are false. If a
batch has 2 ticks and a press happened in that frame, both ticks see the
press; the next batch sees no duplicate edge unless a new physical press
occurred.

Mouse deltas are not part of `FixedInput` and are not multiplied by the number
of fixed ticks. Read `cursor_delta()`/`scroll_delta()` from `Res<InputFrame>`
in Update/PostUpdate.

### Focus, Play, Pause, Resume, Step, Stop

- Focus loss clears physical keyboard/mouse/modifier state, resets cursor
  delta and scroll to zero, and emits one synthetic release edge for every
  key/button gameplay had seen as held. Focus gain creates no press; winit
  synthetic key presses are ignored during conversion, and stale releases
  after focus loss do nothing.
- Play builds the Runtime World with `held_only_frame()`: already-held devices
  appear as down with no artificial just_pressed edge, and no old edges or
  deltas are inherited. The collector then synchronizes gameplay held state
  to the physical devices and clears its edges/deltas.
- Pause discards pending edges and transient deltas; while Paused, published
  frames are reduced to held state only (no edges/deltas) and no FixedUpdate
  runs. Paused gameplay presses create no edges for later.
- Resume keeps the same World, discards paused edges/deltas, syncs held state
  from physical devices, and continues with no old edges.
- Step is valid only while Paused. It syncs held state, publishes a held-only
  snapshot (so the Editor UI Step click is never a gameplay click and paused
  edges/deltas are discarded), then runs exactly one FixedUpdate and
  PostUpdate with unchanged time semantics.
- Stop destroys the Runtime World (including `InputFrame`/`FixedInput` and
  pending edges), runs Shutdown once, and re-syncs the persistent collector.
  The next Play starts clean.

### Gameplay usage example

```rust
use bevy_ecs::system::{Res, ResMut};
use winit::keyboard::KeyCode;
use crate::input::MouseButton;
use crate::runtime::{FixedInput, InputFrame};

fn apply_move(mut transform: ResMut<Transform>, fixed: Res<FixedInput>) {
    if fixed.is_key_down(KeyCode::KeyW) {
        // fixed-step movement
    }
    if fixed.is_key_just_pressed(KeyCode::Space) {
        // jump: true on every tick of the batch that consumed the press
    }
}

fn update_camera(frame: Res<InputFrame>) {
    let (dx, dy) = frame.cursor_delta();
    let (sx, sy) = frame.scroll_delta();
    if frame.is_mouse_button_just_pressed(MouseButton::Left) {
        // one-shot click, never multiplied by fixed ticks
    }
    let _ = (dx, dy, sx, sy);
}
```

### Limitations and non-goals

- No gamepad hardware polling or gamepad backend; `GamepadButton` stays as-is.
- No action mapping, input rebinding, input buffering beyond the fixed-edge
  latch, recording/replay, touch, or raw-motion/cursor-lock support.
- No mouse delta in `FixedInput`.
- Gameplay pointer input is limited to the viewport; pointer movement over
  Editor panels, toolbar, overlays, and higher egui layers is treated as UI
  input and produces no gameplay delta/scroll/click.
- Cursor position/delta/scroll units are raw winit physical pixels, not egui
  points or viewport pixels.
- No physics, collision, animation, scripting, networking, custom scheduler,
  multithreaded ECS, or P5 renderer/GPU changes.

### P6.5 tests

- `src/runtime/input.rs`: winit mouse mapping; keyboard edges/duplicates/
  repeat; press+release in one frame; multiple keys and modifiers; mouse
  transitions; cursor/scroll accumulation and per-frame reset; UI-captured
  click not visible; gameplay press + UI-captured release closes; captured
  keyboard/scroll/cursor gap; focus loss synthetic releases and no press on
  focus gain; held-only synchronization.
- `src/runtime/lifecycle.rs`: press/0 fixed + release/0 fixed + 3 fixed ticks
  batch example; identical edges and held state across ticks and frames; no
  duplicate edges; mouse edges and per-frame deltas not multiplied by fixed
  ticks; focus-loss releases latched into the next batch; ten Play/Stop cycles
  discarding old edges/deltas and dropping input resources; Pause/Resume/Step
  discarding paused edges/deltas and using current held state with no Update
  on Step.

## 12. P6.6 Gameplay Messaging

P6.6 lets gameplay ECS systems exchange typed messages through the native
buffered event API already present in the pinned `bevy_ecs 0.16.1`. No custom
`EventQueue`, second ECS World, separate event loop, global message singleton,
or editor UI coupling is added. Streaming forward is native buffered delivery
between ECS systems; the P6.2 schedule order and the P6.4 loop/time contract are
unchanged.

### Native API in bevy_ecs 0.16.1

`bevy_ecs 0.16.1` does **not** have `Message`, `Messages<T>`,
`MessageReader<T>`, or `MessageWriter<T>` (those names belong to later Bevy
versions). Its native buffered event API is:

- `#[derive(Event)]` (`bevy_ecs::event::Event` / `bevy_ecs::prelude::Event`);
- `Events<T>` resource (`Resource`; double buffer with `send`/`write`);
- `EventWriter<T>` system parameter with `write(event)` / `write_batch(...)` /
  `write_default()`;
- `EventReader<T>` system parameter with `read()` / `read_with_id()` / `len()`
  / `clear()`;
- `EventRegistry` resource and the native exclusive system
  `event_update_system`, which calls `Events::update()` for every registered
  type.

P6.6 therefore registers native `Event` types; the public registration method
is named `add_message::<T>()` to match the runtime vocabulary. The derive and
system-parameter syntax is the exact 0.16.1 syntax.

### Registration

`RuntimeRegistration` keeps the existing schedule recipe closure and adds a
small list of type-erased message registration callbacks (type id, type name,
and `fn(&mut World)` calling `EventRegistry::register_event::<T>`):

```rust
use bevy_ecs::event::Event;
use crate::runtime::{RuntimePhase, RuntimeRegistration};

#[derive(Event)]
struct PlayerDamaged {
    amount: f32,
}

let mut registration = RuntimeRegistration::new(|schedules| {
    schedules.add_systems(
        RuntimePhase::Update,
        (apply_damage, react_to_damage).chain(),
    );
});
registration.add_message::<PlayerDamaged>();
```

- `add_message::<T>()` is typed and uses the native `Event: Send + Sync +
  'static` bound. The same type registered twice is ignored idempotently
  (`message_count()` stays one, no second buffer-update callback is added).
- `RuntimeRegistration::message_count()`, `has_messages()` and
  `message_type_names()` are read-only diagnostics.
- The recipe is kept by `EngineApp` (`set_runtime_registration` for a closure,
  `set_runtime_registration_object` for a prebuilt registration with messages)
  and applied again for every Play, so schedule rebuilds never lose message
  registration.
- For each Play, before `Startup`, `GameplayRuntime` calls the crate-private
  `install_messages(&mut world)`: each unique type becomes one fresh
  `Events<T>` resource plus one `EventRegistry::register_event::<T>` callback
  in the new Runtime World. `Startup` systems can therefore send the first
  message immediately.
- Message resources are installed only into the Runtime World. Schedules built
  from the same recipe for the Editor World (`GameLoop`) never call
  `install_messages`, so the Editor World contains no gameplay `Events<T>` or
  `EventRegistry`. `EngineApp::ecs.world` is never mutated by Play for
  messaging.
- Readiness checks require `EventRegistry` after `Startup` when the recipe
  registers messages; a removed registry fails Play with
  `RuntimeInitError::NotReady`. Native maintenance schedule initialization
  failure is the typed `RuntimeInitError::MessageMaintenance`.

### Sending and receiving

Systems use the standard native parameters with no wrapper types:

```rust
fn apply_damage(mut writer: EventWriter<PlayerDamaged>) {
    writer.write(PlayerDamaged { amount: 10.0 });
}

fn react_to_damage(mut reader: EventReader<PlayerDamaged>) {
    for message in reader.read() {
        let _ = message.amount;
    }
}
```

`EventReader<T>` stores an `EventCursor<T>` in a `Local`. `read()` yields all
messages the cursor has not seen yet, oldest first, and advances the cursor
past them. The cursor belongs to that system instance only: two reader systems
are independent, a reader never sees the same message twice after reading it,
and a reader that has not read yet still sees messages still present in either
native buffer (including messages sent before its first read, subject to the
two-update lifetime below). Several writers may send the same type; different
types are separate resources and never mix.

Systems in the same phase need explicit ordering to guarantee same-phase
delivery. P6.6 adds no implicit ordering: use native `.before(...)`,
`.after(...)`, `.chain()`, or sets through `RuntimeSchedules::add_systems` /
`configure_sets`. If sender and reader conflict on `Events<T>`, native Bevy
scheduling handles the access conflict as before; ordering remains the user's
explicit responsibility. P6.6 does not switch the executor from
`SingleThreaded`.

### Native buffer lifecycle and runtime update boundary

Native `Events<T>` is a double buffer. `Events::update()` swaps the two
buffers and clears the oldest one. With one update per application frame:

- a message sent during frame F is readable by any reader that has not read it
  yet during the rest of frame F and during frame F+1 (all phases, any number
  of fixed ticks);
- the next update (start of frame F+2) clears it;
- if a reader never reads within that window, the message is dropped silently
  by native Bevy behavior.

The P6.6 maintenance boundary is an internal, private native `Schedule`
(`RuntimeMessageMaintenance`) holding the single native `event_update_system`
exclusive system. It is not a public `RuntimePhase`: `RuntimePhase::ALL`, the
five public schedules, and the P6.2 set order stay unchanged, and user systems
cannot register into it. `GameplayRuntime::advance_frame` runs it **exactly
once at the start of every active Running frame, before the accumulator and
before any gameplay phase**:

```text
event update (1, registered types only)
  -> FixedUpdate (0..N)
  -> Update (1)
  -> PostUpdate (1)
```

Consequences:

- it runs when FixedUpdate ticks = 0 and when there are 1..N ticks; it is never
  called inside the FixedUpdate catch-up loop;
- a message sent in an earlier FixedUpdate tick stays readable by later systems
  of the same batch, by later ticks (for readers that have not consumed it),
  and by Update/PostUpdate of the same frame;
- messages are not duplicated per fixed tick: the native cursor decides what
  each reader sees, and every tick observes the sequence of events emitted so
  far;
- an event sent in Update/PostUpdate is readable by later phases of the same
  frame (subject to ordering) and by the next Running frame;
- there is no unbounded accumulation in Running because the boundary always
  advances. Without any registered message type the boundary is not run and no
  `EventRegistry` exists.

The schedule keeps `event_update_system`'s `Local<Tick>` state across frames,
so change detection and buffer rotation are the unmodified native behavior.

This differs intentionally from P6.5 `FixedInput`: `FixedInput` is an
edge-latch snapshot deliberately repeated for every FixedUpdate tick in one
batch, while messages are a typed sequence where each reader owns a cursor.
Latch semantics are never applied to messages.

### Cross-schedule semantics

With at least one maintenance run before each Running frame:

| Producer | Consumer | Availability |
|---|---|---|
| `Startup` | first Running frame `FixedUpdate` / `Update` / `PostUpdate` | readable during that first Running frame, dropped at the next boundary; the P6.3 initial PostUpdate runs before the first bound, so a PostUpdate reader can consume it there |
| `FixedUpdate` tick k | later `FixedUpdate` systems/tick k, later ticks, `Update`, `PostUpdate` same frame | readable by cursors that have not consumed it; each cursor sees it once |
| `Update` | `PostUpdate` (ordered after) and next Running frame | readable in the next frame, dropped at the following boundary |
| `PostUpdate` | next Running frame phases | readable in the next frame, dropped at the following boundary |
| any phase | a reader in a frame with 0 or N fixed ticks | lifetime depends only on Running frames, never on fixed tick count |

### Pause, Resume, Step, Stop

- **Pause**: `advance_frame` is a no-op; `event_update_system` is not run. The
  Runtime World and its message buffers remain untouched; no automatic
  gameplay systems run, so no new messages are produced. Unread messages sent
  before Pause are not cleared by Pause; they keep their native buffer position.
- **Resume**: the same World and buffers continue, Startup is not rerun, no
  resources are recreated, and there is no catch-up burst from paused time.
  The first resumed Running frame runs exactly one maintenance update. A message
  sent just before Pause is still readable on that resumed frame (native
  two-buffer window), then dropped at the next boundary; it is not replayed
  for multiple frames.
- **Single Step**: runs one FixedUpdate + PostUpdate on the same World with no
  `event_update_system` call. Messages sent in a Step are readable by later
  systems/readers in the same Step according to their cursors and stay in the
  buffer across repeated Steps; they are aged by the next Running frame's
  maintenance updates, not by Step count. Repeated Steps never clear buffers
  unexpectedly. Step still never runs Update.
- **Stop**: runs Shutdown once while the World still exists (Shutdown systems
  can still read buffered messages), then drops the Runtime World, schedules,
  `Events<T>` resources and `EventRegistry`. The next Play builds a fresh World
  and fresh message buffers from the still-stored registration recipe; no stale
  messages can cross sessions.

### Unregistered message types

Using `EventReader<T>` or `EventWriter<T>` without
`registration.add_message::<T>()` leaves `Events<T>` missing. Native Bevy
system-parameter validation handles it with its standard diagnostic and panic:
`Parameter `EventReader<T>::events` failed validation: Event not initialized`
(or the matching `EventWriter`/`Res` error). Messages are never silently
dropped into a missing buffer.

### Limitations and non-goals

- P6.6 is buffered ECS messaging only. It does not add observers/triggers-based
  gameplay architecture, a global event bus, scripting-facing APIs, or a
  message debugger.
- No network replication, deterministic lockstep, event sourcing, recording or
  replay.
- No per-message type filters, priorities, or dynamic runtime registration:
  message types are declared at registration time before Play.
- Events not read within the native two-buffer window are dropped; long-lived
  state must use components/resources, not messages.
- P6.6 adds no public gameplay schedule phase; the maintenance boundary is an
  internal implementation detail.
- No multithreaded executor, no editor UI, no P5 renderer/GPU changes.

### P6.6 tests

- `src/runtime/messaging.rs`: type-erased unique registration identity;
  installing a message creates `Events<T>` + `EventRegistry` only for that
  type; maintenance schedule contains one native update system; native two-
  buffer lifetime advances once per maintenance run.
- `src/runtime/lifecycle.rs`: message resources before Startup and Startup
  send; Editor-style schedules receive no message resources; fresh resources
  across Play rebuilds; idempotent duplicate registration and single update per
  frame; example sender with multiple independent readers and multiple same-
  type messages; several senders and isolated message types; Startup → first
  FixedUpdate/Update/PostUpdate and expiry; FixedUpdate → same-tick/later-tick/
  Update/PostUpdate with a multi-tick batch; Update → PostUpdate and Update/
  PostUpdate → next frame then expiry; zero-fixed frame preserves native
  lifetime; exactly one maintenance with 0 and 3 fixed ticks; explicit
  `.before` sender/reader ordering; Pause keeps messages, Step uses the same
  buffer, Resume has no stale burst; repeated Steps accumulate without
  maintenance and no Update; ten Play/Pause/Step/Resume/Stop cycles with
  Startup/Shutdown once and no stale messages; unregistered type gives the
  native `Event not initialized` diagnostic.
- `src/app.rs`: Editor World never gets `Events<T>`; Play creates them only in
  the Runtime World; Stop drops them; repeated Play cycles get fresh buffers.

## 13. P6.8 Transform phase ordering contract

P6.8 closes the P6.7 PostUpdate ambiguity gap without changing P6.2–P6.7
semantics, the executor, schedules, or transform propagation.

### Public API and native sets

- `RuntimeSchedules::add_post_update_systems(TransformPhase::PreTransform,
  systems)` registers user systems in `PreTransformSet`.
- `RuntimeSchedules::add_post_update_systems(TransformPhase::PostTransform,
  systems)` registers user systems in `PostTransformSet`.
- `RuntimeSchedules::add_system` / `add_systems` / `configure_sets` remain
  available for all phases and accept native Bevy system configuration:
  `.before`, `.after`, `.chain`, `.in_set`, `.run_if`, tuples and user-defined
  `#[derive(SystemSet)]` types.
- Internal set types `PreTransformSet`, `TransformPropagationSet` and
  `PostTransformSet` are configured once as the chain
  `PreTransformSet -> TransformPropagationSet -> PostTransformSet` when
  `RuntimeSchedules::new()` builds schedules.
- `propagate_transforms` remains the single built-in exclusive system in
  `TransformPropagationSet` inside `PostUpdate`; users must not add systems to
  `TransformPropagationSet`, and no extra propagation runs in Update or
  FixedUpdate.

Example:

```rust
use bevy_ecs::schedule::{IntoScheduleConfigs, SystemSet};
use crate::runtime::{RuntimePhase, RuntimeRegistration, TransformPhase};

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
struct GameplayPrep;
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
struct GameplayResolve;
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
struct TransformPrep;
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
struct AfterTransform;

let registration = RuntimeRegistration::new(|schedules| {
    schedules.configure_sets(
        RuntimePhase::Update,
        (GameplayPrep, GameplayResolve).chain(),
    );
    schedules.add_systems(RuntimePhase::Update, prepare.in_set(GameplayPrep));
    schedules.add_systems(RuntimePhase::Update, resolve.in_set(GameplayResolve));

    schedules.configure_sets(
        RuntimePhase::PostUpdate,
        (TransformPrep, AfterTransform).chain(),
    );
    schedules.add_post_update_systems(
        TransformPhase::PreTransform,
        update_local_transform.in_set(TransformPrep),
    );
    schedules.add_post_update_systems(
        TransformPhase::PostTransform,
        read_global_transform.in_set(AfterTransform),
    );
});
```

### Semantics

- `PreTransform`: user systems run before propagation in the same PostUpdate.
  Local `Transform` changes and `Parent` hierarchy changes affect the current
  propagation pass.
- `TransformPropagation`: built-in `propagate_transforms` runs exactly once.
- `PostTransform`: user systems run after propagation and observe current
  `GlobalTransform` values in the same PostUpdate.
- Ordering inside a phase or user `SystemSet` is not implicit. Use `.before`,
  `.after`, `.chain` or set configuration when order matters. Registration
  order alone is not an ordering guarantee.
- `add_post_update_systems` does not chain systems inside a phase or set, so
  independent systems remain parallel-capable and unordered conflicting user
  systems remain native ambiguities.

### Default behavior for old PostUpdate registrations

Legacy `add_system` / `add_systems` calls for `RuntimePhase::PostUpdate` keep
the P6.2 behavior: the systems keep the gameplay gate, are not assigned to a
transform phase automatically, and have no ordering guarantee relative to
propagation. They emit a `tracing::warn!` diagnostic at registration and keep
native ambiguity warnings if they conflict with propagation. Existing systems
that already use `.in_set(PreTransformSet)` or `.in_set(PostTransformSet)` with
legacy registration still work as before. No mass breaking change was made.

### Diagnostics and future parallel execution

Production schedules keep native `ambiguity_detection: LogLevel::Warn` and
the P6.2 gameplay gate for user PostUpdate systems. Typed phase systems or
explicit sets remove propagation conflicts; unordered conflicting user
`ResMut` accesses remain real warnings. P6.8 tests mirror production graphs
with `LogLevel::Error` to prove what is ordered without changing production
settings.

Production stays on `ExecutorKind::SingleThreaded`; the Cargo `multi_threaded`
feature is not enabled. For any future parallel executor, users must express
conflicting/ordered dependencies explicitly, keep independent systems
unconstrained, and keep the transform phase chain intact. See
`P6_GAMEPLAY_SCHEDULER.md` for the full rules.

### P6.8 tests

- `src/runtime/schedules.rs`: typed PreTransform/PostTransform ordering with
  Error-level diagnostics; legacy unphased ambiguity preserved; legacy
  registration warning; PreTransform hierarchy reparenting; independent
  transform trees; explicit `.before`/`.after`; user sets with internal sets;
  recipe reapplication of set configuration; unordered conflicting systems in a
  typed phase and in a user set remain ambiguous; independent read-only
  systems have no ambiguity; same system in Update and PostTransform runs once
  per phase; Editor-mode gameplay gate for typed phases.
- `src/runtime/lifecycle.rs`: PreTransform -> propagation -> PostTransform
  across initial PostUpdate, Running frame, Pause, Step, Resume and fresh
  Play; ten Play cycles preserve phase ordering and fresh World state.


## 14. P6.9 Gameplay Runtime Vertical Slice

P6.9 validates P6.2–P6.8 together with a small, deterministic gameplay scenario.
No gameplay feature is added to the production application: the example lives
in the test-only module `src/runtime/vertical_slice.rs` and uses only public
runtime re-exports (`crate::runtime::*`) plus public engine/ECS types. The crate
has no library target, so this module is the compile-checked "external
consumer" boundary; see the limitations below.

The scenario is intentionally small: a player entity and a parented child
entity spawned at Runtime startup, fixed-step keyboard movement, a deterministic
PreTransform local-transform preparation, built-in transform propagation, a
PostTransform reader of `GlobalTransform`, typed `ActorMoved` events from
FixedUpdate, dynamic entity spawn/despawn through native `Commands`, and
Pause/Step/Resume/Stop over repeated cycles.

### Minimal public API set

| Need | Public API |
|---|---|
| Register systems | `RuntimeRegistration::new(\|schedules\| ...)`, `RuntimeSchedules::{add_system, add_systems, configure_sets}` |
| Typed PostUpdate | `TransformPhase::{PreTransform, PostTransform}`, `RuntimeSchedules::add_post_update_systems(phase, systems)` |
| Ordering | Native Bevy `.before`, `.after`, `.chain`, `.in_set`, `#[derive(SystemSet)]`, `configure_sets` |
| Typed events | `RuntimeRegistration::add_message::<T>()`, native `#[derive(Event)]`, `EventWriter<T>`, `EventReader<T>`, `Events<T>` |
| Input | `InputFrame` (Update/PostUpdate), `FixedInput` (FixedUpdate), `InputCollector` owned by `EngineApp` |
| Runtime World access | `GameplayRuntime::{world, world_mut, time, input_frame, fixed_input, schedules, scene_entities}` |
| Lifecycle | `GameplayRuntime::{new, with_config, with_config_and_input, advance_frame, pause, resume, step, shutdown}`, `stop_runtime_session`, typed errors |
| Config/messages | `GameplayRuntimeConfig`, `RuntimeTime`, `RuntimeFrameStats` |

`add_post_update_systems` is reachable by external gameplay code through the
`RuntimeRegistration` recipe closure: the recipe receives `&mut RuntimeSchedules`
and the method is public. No private scheduler field is needed and P6.8
backward compatibility is unchanged.

### Compilable example

The full compilable example is `src/runtime/vertical_slice.rs`. Its essential
shape:

```rust
use bevy_ecs::event::{Event, EventReader, EventWriter};
use bevy_ecs::resource::Resource;
use bevy_ecs::schedule::{IntoScheduleConfigs, SystemSet};
use bevy_ecs::system::{Commands, Query, Res, ResMut};
use glam::Vec3;
use winit::keyboard::KeyCode;
use crate::ecs::Name;
use crate::runtime::{
    FixedInput, InputFrame, RuntimePhase, RuntimeRegistration, RuntimeSchedules, RuntimeTime,
    TransformPhase,
};
use crate::transform::{GlobalTransform, Parent, Transform};

#[derive(bevy_ecs::component::Component)]
struct PlayerActor;

#[derive(Event)]
struct ActorMoved {
    fixed_tick: u64,
    x: f32,
}

#[derive(Resource, Default)]
struct ActorState {
    emitted: Vec<(u64, f32)>,
    observed: Vec<(u64, f32)>,
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MovementSet;
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MessageSet;

fn spawn_player(mut commands: Commands) {
    commands.insert_resource(ActorState::default());
    let player = commands
        .spawn((Name("runtime_player".into()), PlayerActor, Transform::default()))
        .id();
    commands.spawn((
        Name("runtime_player_child".into()),
        Parent(player),
        Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)),
    ));
}

fn move_player(
    fixed: Res<FixedInput>,
    time: Res<RuntimeTime>,
    mut players: Query<&mut Transform, bevy_ecs::query::With<PlayerActor>>,
) {
    let mut direction = 0.0;
    if fixed.is_key_down(KeyCode::KeyD) {
        direction += 1.0;
    }
    if fixed.is_key_down(KeyCode::KeyA) {
        direction -= 1.0;
    }
    let delta = direction * 6.0 * time.fixed_delta() as f32;
    for mut transform in &mut players {
        transform.translation.x += delta;
    }
}

fn emit_moved(
    time: Res<RuntimeTime>,
    players: Query<&Transform, bevy_ecs::query::With<PlayerActor>>,
    mut writer: EventWriter<ActorMoved>,
    mut state: ResMut<ActorState>,
) {
    let Ok(transform) = players.single() else { return };
    let event = ActorMoved {
        fixed_tick: time.fixed_tick,
        x: transform.translation.x,
    };
    writer.write(ActorMoved {
        fixed_tick: event.fixed_tick,
        x: event.x,
    });
    state.emitted.push((event.fixed_tick, event.x));
}

fn observe_frame_input(frame: Res<InputFrame>, mut state: ResMut<ActorState>) {
    let _ = (frame.cursor_delta(), state.observed.first());
}

fn prepare_pose(
    time: Res<RuntimeTime>,
    mut players: Query<&mut Transform, bevy_ecs::query::With<PlayerActor>>,
) {
    let lift = time.fixed_tick as f32 * 0.25;
    for mut transform in &mut players {
        transform.translation.y = lift;
    }
}

fn observe_propagated(
    mut reader: EventReader<ActorMoved>,
    players: Query<&GlobalTransform, bevy_ecs::query::With<PlayerActor>>,
    mut state: ResMut<ActorState>,
) {
    let _ = players;
    for event in reader.read() {
        state.observed.push((event.fixed_tick, event.x));
    }
}

let mut registration = RuntimeRegistration::new(|schedules: &mut RuntimeSchedules| {
    schedules.configure_sets(
        RuntimePhase::FixedUpdate,
        (MovementSet, MessageSet).chain(),
    );
    schedules.add_systems(RuntimePhase::Startup, spawn_player);
    schedules.add_systems(
        RuntimePhase::FixedUpdate,
        (
            move_player.in_set(MovementSet),
            emit_moved.in_set(MessageSet),
        ),
    );
    schedules.add_systems(RuntimePhase::Update, observe_frame_input);
    schedules.add_post_update_systems(TransformPhase::PreTransform, prepare_pose);
    schedules.add_post_update_systems(TransformPhase::PostTransform, observe_propagated);
});
registration.add_message::<ActorMoved>();
```

The actual module also spawns/despawns `DynamicActor` entities through
`Commands` (keys E/Q) in a third `FixedUpdate` set, and counts Space edges and
Update-frame input to verify the P6.5 latch contract.

### Full runtime execution flow

1. `EngineApp::start_playback` snapshots the Editor World in memory and calls
   `GameplayRuntime::with_config_and_input` with the stored registration recipe.
2. A fresh Runtime World is created with `PersistentIdRegistry`, clean
   `RuntimeTime`, held-only `InputFrame`/`FixedInput`, and registered
   `Events<T>`/`EventRegistry` before `Startup`.
3. Fresh schedules are built and initialized from the recipe; every Play gets
   one built-in `propagate_transforms` in PostUpdate.
4. `Startup` runs once (`spawn_player`: player + parented child via `Commands`;
   `ActorState` inserted via `Commands`).
5. One initial `PostUpdate` runs before the first Running frame:
   `PreTransform -> built-in Transform Propagation -> PostTransform`.
   Startup `Commands` are already applied, so the initial propagation computes
   `GlobalTransform` for the spawned hierarchy and PostTransform sees it.
6. Each active Running frame:
   - native message maintenance runs once before gameplay phases (only when at
     least one message type is registered);
   - the app publishes the frame's `InputFrame`;
   - `FixedUpdate` runs 0..N times: `FixedInput` is rebuilt for each tick from
     held state + pending edges, movement updates local `Transform`, typed
     events are written, dynamic entities spawn/despawn via `Commands`;
   - `Update` runs once (variable-frame `InputFrame` reaction);
   - `PostUpdate` runs once: typed `PreTransform` systems, built-in production
     `propagate_transforms`, typed `PostTransform` systems (reads final
     `GlobalTransform` and consumes events with the native reader cursor).
7. Pause keeps the same World/schedules; Step runs one FixedUpdate + PostUpdate;
   Resume continues the same World; Stop runs Shutdown once and drops the
   Runtime World, schedules, input and message resources.

### Native Commands and deferred boundaries

`bevy_ecs 0.16.1` schedules are built with `auto_insert_apply_deferred: true`
(project default) and the `SingleThreaded` executor keeps
`apply_final_deferred: true`. Each runtime phase is a separate native
`Schedule::run`. `Commands` are deferred: `commands.spawn()` / `despawn()` /
`insert_resource()` do not apply immediately at the call site.

Verified visibility contract (covered by deterministic tests):

| Boundary | Visibility |
|---|---|
| Startup -> initial PostUpdate | Commands are applied at the end of the Startup schedule run, before the initial PostUpdate and its propagation. |
| Ordered system inside one phase | Bevy auto-inserts an `ApplyDeferred` sync point on an explicit ordering edge from a deferred system to its dependent consumer, so that consumer sees the spawn/despawn in the same run. |
| FixedUpdate tick -> Update | Each FixedUpdate tick is a separate schedule run; its Commands flush at schedule end, before Update of the same frame. |
| FixedUpdate tick -> PostUpdate | Same frame flush: Update/PostUpdate and the frame's propagation see FixedUpdate spawns/despawns. |
| Update -> PostUpdate | Update's schedule-end flush makes its Commands visible to PostUpdate (including PreTransform/Propagation/PostTransform) of the same frame. |
| PreTransform -> Transform Propagation | `PreTransformSet` is ordered before the exclusive propagation system; the auto sync point applies PreTransform Commands before propagation, so a PreTransform spawn with `Transform` is propagated and seen by PostTransform in the same PostUpdate. |
| Transform Propagation -> PostTransform | Propagation is built-in and exclusive. A PostTransform spawn is applied before an explicitly ordered PostTransform consumer in the same run, but propagation already ran: the new entity gets `GlobalTransform` in the next Running frame's PostUpdate. |
| PostUpdate -> next Running frame | PostUpdate's schedule-end flush applies Commands before the next Running frame's phases. |
| Unordered systems in one schedule | No ordering guarantee and no guaranteed sync point. A dependent system must be ordered (`.before`/`.after`/set chain) or must run in a later schedule. Do not rely on registration order. |
| Shutdown | Shutdown systems may still use Commands; they flush at the end of the Shutdown schedule run before the Runtime World is dropped. |

The contract relies only on native Bevy mechanisms; no custom entity command
queue and no ad-hoc `apply_deferred` calls were added.

### Input -> FixedUpdate

- `InputFrame` is the per-application-frame snapshot; `FixedInput` is the
  FixedUpdate snapshot built from current held state plus the pending edge latch.
- Edges accumulate across application frames that execute zero FixedUpdate ticks
  and are cleared only after a whole FixedUpdate batch. Every tick in one batch
  sees the same `just_pressed`/`just_released` edges while `is_key_down`
  reflects current physical hold: a press and release with zero fixed ticks is
  not lost, and a 3-tick batch repeats the latched edge on all 3 ticks.
- Held movement keys affect every fixed tick while held; movement uses
  `RuntimeTime::fixed_delta()`, never wall-clock/OS time.
- `InputFrame` edges, cursor delta and scroll are not multiplied by the number
  of fixed ticks; they are read once per frame in Update/PostUpdate.
- Pause discards pending edges/transients; Resume and Step synchronize held
  state only, so paused input or the Editor Step click never replays as a
  gameplay edge. Stop destroys `InputFrame`, `FixedInput` and pending edges with
  the Runtime World.

### Typed event delivery

- `ActorMoved` is registered once through `RuntimeRegistration::add_message::<T>()`;
  `Events<ActorMoved>` and `EventRegistry` are created only in the fresh Runtime
  World before Startup.
- Sender systems run in FixedUpdate before PostTransform by phase order; the
  sender's read of `Transform` is ordered after movement through explicit
  `MovementSet -> MessageSet` configuration.
- The native `EventReader<ActorMoved>` cursor lives in the PostTransform system:
  each event is read once, never duplicated across ticks/frames, and several
  events in one batch stay ordered. Zero-fixed frames do not age or lose them
  beyond the native running-frame maintenance boundary. Step runs no maintenance
  and keeps the same buffers; Stop drops the buffers with the Runtime World.

### Transform propagation and PreTransform / PostTransform

- The scenario uses the single production `propagate_transforms` registered in
  `TransformPropagationSet`; no test-only copy, second pass, or algorithm change
  exists.
- Startup creates a root player and a parented child; initial propagation
  computes `child.global = player.local * child.local`.
- FixedUpdate changes the player's local X; PreTransform deterministically sets
  the player's local Y from `RuntimeTime::fixed_tick`; built-in propagation
  computes player and child `GlobalTransform`; PostTransform reads both and
  records them in the same PostUpdate.
- Covered cases: single entity, parent-child hierarchy, multiple fixed ticks per
  application frame, a frame with zero fixed ticks, repeated frames, Pause/Step/
  Resume, dynamic Commands spawn/despawn with parent, and repeated Play/Stop
  cycles.

### Pause / Step / Resume / Stop

- Running: input is published, FixedUpdate updates the player transform, typed
  events flow to PostTransform, and PostTransform sees fresh propagated values.
- Pause: same Runtime World and schedules stay alive; `advance_frame` is a
  no-op, Update/FixedUpdate do not run, gameplay state and runtime time do not
  change, Editor World stays isolated.
- Step: exactly one FixedUpdate + PostUpdate with held-only input, no Update, no
  added frame delta; the player moves exactly one fixed step; state remains
  Paused.
- Resume: same World, entity IDs, schedules and message/input resources; Startup
  is not rerun; no paused-time catch-up and no replayed pause/UI edges.
- Stop: Shutdown runs once, the Runtime World is dropped including runtime
  entities, input and message resources; repeated Stop is safe; the next Play
  starts from a clean World with no stale entities/resources.
- Ten consecutive cycles of Play -> Input -> FixedUpdate -> Pause -> Step ->
  Resume -> Stop are covered at runtime and EngineApp levels.

### Editor/Runtime isolation

- While runtime is active (Running or Paused), the Editor World is not ticked
  and gameplay systems never receive it. Runtime spawns, transform edits,
  hierarchy changes, despawns, messages and input resources exist only in the
  Runtime World.
- After Stop, Editor entity count, entity IDs, components, transforms and
  parent/child hierarchy are unchanged; Editor World contains no `Events<T>`,
  `InputFrame`, `FixedInput`, `ActorState` or gameplay components.
- Undo/Redo (`HistoryManager` / `SetTransformCommand`) still work on the Editor
  World after Stop; Save/Reload (Scene RON round-trip + respawn) serializes only
  Editor World entities, never Runtime entities, and no disk scene format or
  protected scene was changed.
- The headless CPU test uses `HistoryManager` directly because a full `Editor`
  instance needs a window/GPU; the GUI smoke checks the real editor UI state
  after Stop (see the P6.9 report).

### Known limitations

- The crate has only a binary target (`src/main.rs`, no `src/lib.rs`). A `tests/`
  integration test cannot import crate modules without a library refactor, which
  is outside P6.9 scope. The test-only `vertical_slice` module is compiled with
  the crate and imports only `crate::runtime` public re-exports; it validates
  API availability but is not a separate downstream crate.
- Gameplay example/registration is test-only and never registered by production
  `app::run()`. No game, meshes, materials or gameplay features were added.
- PostTransform entity spawns are not propagated in the same PostUpdate; use
  PreTransform when a spawn must affect the current frame.
- Unordered systems have no deferred synchronization guarantee; order them
  explicitly or use a later phase.
- Events follow native two-buffer lifetime and are dropped if unread; persistent
  state must live in components/resources.
- Not implemented and not claimed: physics, collision detection, gamepad
  polling, animation, audio, scripting, networking, pathfinding, action
  mapping, transform interpolation, multithreaded production executor, new task
  system, custom scheduler, custom event bus, or new ECS abstraction.
- Production executor remains `ExecutorKind::SingleThreaded`; `bevy_ecs`
  features/dependencies are unchanged.
