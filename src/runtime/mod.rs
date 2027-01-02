//! Native gameplay runtime scheduling, lifecycle, time, input and messaging
//! foundation (P6.2-P6.6).
//!
//! `RuntimeSchedules` owns the five native `bevy_ecs::Schedule` phases and
//! applies a reusable registration recipe. `GameplayRuntime` owns a separate
//! Runtime World, builds fresh schedules from the same recipe for each Play,
//! and destroys them at Stop. P6.4 adds runtime time and the fixed-timestep
//! loop; P6.5 adds `InputFrame`/`FixedInput` and fixed-tick edge latching;
//! P6.6 adds typed gameplay messaging through the native buffered event API of
//! `bevy_ecs 0.16.1` (`Event`/`Events<T>`/`EventReader`/`EventWriter`), with
//! registration through `RuntimeRegistration::add_message::<T>()`. P6.8 adds
//! the typed PostUpdate transform phase contract
//! (`TransformPhase`, `RuntimeSchedules::add_post_update_systems`) over the
//! native `PreTransformSet -> TransformPropagationSet -> PostTransformSet`
//! chain. P6.9 adds the test-only gameplay vertical slice
//! (`vertical_slice`) that exercises these public APIs end to end.

pub mod input;
pub mod lifecycle;
pub(crate) mod messaging;
pub mod schedules;
pub mod time;

#[cfg(test)]
pub(crate) mod vertical_slice;

#[allow(unused_imports)]
pub use input::{FixedInput, InputCollector, InputFrame, InputModifiers, PlatformInputEvent};
#[allow(unused_imports)]
pub use lifecycle::{
    GameplayRuntime, RuntimeControlError, RuntimeInitError, RuntimeLifecycleState,
    RuntimePlayError, RuntimeStopOutcome, stop_runtime_session,
};
#[allow(unused_imports)]
pub use schedules::{
    PostTransformSet, PreTransformSet, RuntimeBuildError, RuntimeFixedUpdate, RuntimePhase,
    RuntimePostUpdate, RuntimeRegistration, RuntimeSchedules, RuntimeShutdown, RuntimeStartup,
    RuntimeUpdate, TransformPhase, TransformPropagationSet,
};
#[allow(unused_imports)]
pub use time::{
    DEFAULT_FIXED_TIMESTEP_SECONDS, DEFAULT_MAX_FIXED_STEPS_PER_FRAME,
    DEFAULT_MAX_FRAME_DELTA_SECONDS, GameplayRuntimeConfig, RuntimeConfigError, RuntimeFrameStats,
    RuntimeTime,
};
