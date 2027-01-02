//! P6.4 runtime time and frame-loop configuration.
//!
//! All runtime time values use `f64` seconds so the fixed timestep, frame
//! delta, accumulator and interpolation alpha share one representation. The
//! Runtime World owns exactly one `RuntimeTime` resource; the Editor World's
//! legacy `EngineTime` is not used by runtime systems.

use bevy_ecs::resource::Resource;
use std::fmt;

/// Default fixed simulation timestep: 1/60 second.
pub const DEFAULT_FIXED_TIMESTEP_SECONDS: f64 = 1.0 / 60.0;
/// Default maximum accepted frame delta: 0.25 second.
pub const DEFAULT_MAX_FRAME_DELTA_SECONDS: f64 = 0.25;
/// Default catch-up cap: at most 8 FixedUpdate steps per runtime frame.
pub const DEFAULT_MAX_FIXED_STEPS_PER_FRAME: u32 = 8;

/// Configuration for one gameplay runtime frame loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GameplayRuntimeConfig {
    /// Fixed simulation step in seconds. Must be finite and > 0.
    pub fixed_timestep: f64,
    /// Maximum raw frame delta accepted per frame in seconds. Must be finite
    /// and > 0. Longer frame deltas are clamped and accounted as clamped time.
    pub max_frame_delta: f64,
    /// Upper bound of FixedUpdate steps per running frame. Must be > 0.
    pub max_fixed_steps_per_frame: u32,
}

impl Default for GameplayRuntimeConfig {
    fn default() -> Self {
        Self {
            fixed_timestep: DEFAULT_FIXED_TIMESTEP_SECONDS,
            max_frame_delta: DEFAULT_MAX_FRAME_DELTA_SECONDS,
            max_fixed_steps_per_frame: DEFAULT_MAX_FIXED_STEPS_PER_FRAME,
        }
    }
}

impl GameplayRuntimeConfig {
    pub fn new(fixed_timestep: f64, max_frame_delta: f64, max_fixed_steps_per_frame: u32) -> Self {
        Self {
            fixed_timestep,
            max_frame_delta,
            max_fixed_steps_per_frame,
        }
    }

    /// Validate all runtime loop parameters without panicking.
    pub fn validate(&self) -> Result<(), RuntimeConfigError> {
        if !self.fixed_timestep.is_finite() {
            return Err(RuntimeConfigError::FixedTimestepNotFinite);
        }
        if self.fixed_timestep <= 0.0 {
            return Err(RuntimeConfigError::FixedTimestepNotPositive);
        }
        if !self.max_frame_delta.is_finite() {
            return Err(RuntimeConfigError::MaxFrameDeltaNotFinite);
        }
        if self.max_frame_delta <= 0.0 {
            return Err(RuntimeConfigError::MaxFrameDeltaNotPositive);
        }
        if self.max_fixed_steps_per_frame == 0 {
            return Err(RuntimeConfigError::MaxFixedStepsZero);
        }
        Ok(())
    }
}

/// Typed error for an invalid [`GameplayRuntimeConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeConfigError {
    FixedTimestepNotFinite,
    FixedTimestepNotPositive,
    MaxFrameDeltaNotFinite,
    MaxFrameDeltaNotPositive,
    MaxFixedStepsZero,
}

impl fmt::Display for RuntimeConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FixedTimestepNotFinite => write!(f, "fixed timestep must be finite"),
            Self::FixedTimestepNotPositive => write!(f, "fixed timestep must be greater than zero"),
            Self::MaxFrameDeltaNotFinite => write!(f, "max frame delta must be finite"),
            Self::MaxFrameDeltaNotPositive => {
                write!(f, "max frame delta must be greater than zero")
            }
            Self::MaxFixedStepsZero => {
                write!(f, "max fixed steps per frame must be greater than zero")
            }
        }
    }
}

impl std::error::Error for RuntimeConfigError {}

/// Runtime World time resource available to gameplay systems.
///
/// Semantics:
/// - `raw_frame_delta`: unclamped delta received for the current Running frame
///   (0 for Step and while Paused).
/// - `clamped_frame_delta`: raw delta after the `max_frame_delta` clamp; this
///   is the delta seen by Update/PostUpdate and added to `elapsed`.
/// - `fixed_timestep`: configured fixed step (also visible as fixed delta).
/// - `elapsed`: sum of clamped delta over active Running frames. Paused time and
///   Step operations do not add to it.
/// - `fixed_elapsed`: `fixed_tick * fixed_timestep` (completed/current fixed
///   ticks; not incremented by variable Update).
/// - `accumulator`: remaining fractional fixed time; always `< fixed_timestep`
///   after a processed Running frame. Preserved across Pause/Resume and Step.
/// - `clamped_time`: total time removed by the `max_frame_delta` clamp.
/// - `dropped_time`: total whole fixed-step intervals discarded because the
///   catch-up step limit was reached. Kept separate from `clamped_time`.
/// - `interpolation_alpha`: `accumulator / fixed_timestep` in `[0, 1)`,
///   finalized after PostUpdate. It is an exposed value only: P6.4 does not
///   interpolate transforms.
/// - `frame_number`: 1-based count of processed Running frames and explicit
///   Step operations; does not increase while Paused.
/// - `fixed_tick`: 1-based count of successfully executed FixedUpdate ticks.
/// - `fixed_steps_this_frame`: number of FixedUpdate steps executed by the most
///   recent Running frame or Step (0 while Paused).
#[derive(Resource, Debug, Clone, PartialEq)]
pub struct RuntimeTime {
    pub raw_frame_delta: f64,
    pub clamped_frame_delta: f64,
    pub fixed_timestep: f64,
    pub elapsed: f64,
    pub fixed_elapsed: f64,
    pub accumulator: f64,
    pub dropped_time: f64,
    pub clamped_time: f64,
    pub interpolation_alpha: f64,
    pub frame_number: u64,
    pub fixed_tick: u64,
    pub fixed_steps_this_frame: u32,
}

impl RuntimeTime {
    /// Fixed delta seen by FixedUpdate systems (alias of `fixed_timestep`).
    pub fn fixed_delta(&self) -> f64 {
        self.fixed_timestep
    }

    /// Clean initial runtime time: every counter, accumulator and alpha is 0;
    /// only the configured fixed timestep is stored.
    pub fn new(fixed_timestep: f64) -> Self {
        Self {
            raw_frame_delta: 0.0,
            clamped_frame_delta: 0.0,
            fixed_timestep,
            elapsed: 0.0,
            fixed_elapsed: 0.0,
            accumulator: 0.0,
            dropped_time: 0.0,
            clamped_time: 0.0,
            interpolation_alpha: 0.0,
            frame_number: 0,
            fixed_tick: 0,
            fixed_steps_this_frame: 0,
        }
    }
}

impl Default for RuntimeTime {
    fn default() -> Self {
        Self::new(DEFAULT_FIXED_TIMESTEP_SECONDS)
    }
}

/// Per-frame result returned by [`crate::runtime::GameplayRuntime`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RuntimeFrameStats {
    pub fixed_steps: u32,
    pub clamped_time_this_frame: f64,
    pub dropped_time_this_frame: f64,
    pub fixed_ms: f64,
    pub update_ms: f64,
    pub post_ms: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_matches_p64_contract() {
        let config = GameplayRuntimeConfig::default();
        assert_eq!(config.fixed_timestep, 1.0 / 60.0);
        assert_eq!(config.max_frame_delta, 0.25);
        assert_eq!(config.max_fixed_steps_per_frame, 8);
        assert_eq!(config.validate(), Ok(()));
    }

    #[test]
    fn invalid_config_values_return_typed_errors() {
        let good = GameplayRuntimeConfig::default();
        assert_eq!(
            GameplayRuntimeConfig::new(f64::NAN, good.max_frame_delta, 8).validate(),
            Err(RuntimeConfigError::FixedTimestepNotFinite)
        );
        assert_eq!(
            GameplayRuntimeConfig::new(f64::INFINITY, good.max_frame_delta, 8).validate(),
            Err(RuntimeConfigError::FixedTimestepNotFinite)
        );
        assert_eq!(
            GameplayRuntimeConfig::new(0.0, good.max_frame_delta, 8).validate(),
            Err(RuntimeConfigError::FixedTimestepNotPositive)
        );
        assert_eq!(
            GameplayRuntimeConfig::new(-0.1, good.max_frame_delta, 8).validate(),
            Err(RuntimeConfigError::FixedTimestepNotPositive)
        );
        assert_eq!(
            GameplayRuntimeConfig::new(good.fixed_timestep, f64::NAN, 8).validate(),
            Err(RuntimeConfigError::MaxFrameDeltaNotFinite)
        );
        assert_eq!(
            GameplayRuntimeConfig::new(good.fixed_timestep, -1.0, 8).validate(),
            Err(RuntimeConfigError::MaxFrameDeltaNotPositive)
        );
        assert_eq!(
            GameplayRuntimeConfig::new(good.fixed_timestep, 0.0, 8).validate(),
            Err(RuntimeConfigError::MaxFrameDeltaNotPositive)
        );
        assert_eq!(
            GameplayRuntimeConfig::new(good.fixed_timestep, good.max_frame_delta, 0).validate(),
            Err(RuntimeConfigError::MaxFixedStepsZero)
        );
    }

    #[test]
    fn runtime_time_initial_state_is_clean() {
        let time = RuntimeTime::new(1.0 / 60.0);
        assert_eq!(time.raw_frame_delta, 0.0);
        assert_eq!(time.clamped_frame_delta, 0.0);
        assert_eq!(time.fixed_timestep, 1.0 / 60.0);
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
}
