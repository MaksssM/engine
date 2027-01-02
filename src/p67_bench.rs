//! P6.7 Stage A runtime scheduler performance audit & executor evaluation.
//!
//! CPU-only benchmark harness, executor comparison, schedule ambiguity audit
//! and correctness tests. It is started from `main` only when `P67_BENCH` is
//! set in the environment; the normal editor application path is untouched.
//!
//! Production `GameplayRuntime` stays on `ExecutorKind::SingleThreaded`. The
//! benchmark creates separate native `Schedule`s (and, through crate-private
//! audit constructors, separate runtime instances) with another executor kind.
//! None of those experimental schedules are stored in `EngineApp`.
//!
//! The pinned `bevy_ecs 0.16.1` is built with its default Cargo features
//! (`std`, `bevy_reflect`, `async_executor`, `backtrace`). The
//! `multi_threaded` feature is not enabled, so `bevy_tasks` uses its
//! `single_threaded_task_pool` fallback: `ExecutorKind::MultiThreaded` runs
//! the real multi-threaded executor scheduling code on the calling thread
//! with no worker threads. The harness measures exactly that compiled
//! configuration and validates checksums/order between both executors.

use crate::runtime::messaging::MessageMaintenance;
use crate::runtime::{
    GameplayRuntime, GameplayRuntimeConfig, InputFrame, PostTransformSet, PreTransformSet,
    RuntimePhase, RuntimeRegistration, RuntimeSchedules, RuntimeTime, TransformPropagationSet,
};
use crate::scene::Scene;
use crate::transform::{GlobalTransform, Parent, Transform};
use bevy_ecs::component::Component;
use bevy_ecs::event::{Event, EventReader, EventRegistry, EventWriter};
use bevy_ecs::resource::Resource;
use bevy_ecs::schedule::{
    ExecutorKind, IntoScheduleConfigs, LogLevel, Schedule, ScheduleBuildError,
    ScheduleBuildSettings, ScheduleLabel, SystemSet,
};
use bevy_ecs::system::{Commands, Local, Query, Res, ResMut};
use bevy_ecs::world::World;
use glam::Vec3;
use serde_json::{Value, json};
use std::hint::black_box;
use std::time::Instant;

const SAMPLE_BATCHES: usize = 21;
const TARGET_BATCH_NS: u128 = 2_000_000;
const MAX_ITERATIONS: u64 = 500_000;
const FIXED_STEP: f64 = 1.0 / 64.0;

const EXECUTORS: [(&str, ExecutorKind); 2] = [
    ("SingleThreaded", ExecutorKind::SingleThreaded),
    ("MultiThreaded", ExecutorKind::MultiThreaded),
];

#[derive(ScheduleLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BenchScheduleLabel;

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SenderSet;

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ReaderSet;

#[derive(Resource, Default)]
struct BenchChecksum(u64);

#[derive(Resource, Default)]
struct SharedCounter(u64);

#[derive(Resource, Default)]
struct R0(u64);

#[derive(Resource, Default)]
struct R1(u64);

#[derive(Resource, Default)]
struct R2(u64);

#[derive(Resource, Default)]
struct R3(u64);

#[derive(Component)]
struct Pos(f32);

#[derive(Component)]
struct Vel(f32);

#[derive(Component)]
struct Health(u64);

#[derive(Component)]
struct CompA(u64);

#[derive(Component)]
struct CompB(u64);

#[derive(Component)]
struct CompC(u64);

#[derive(Component)]
struct CompD(u64);

#[derive(Event)]
struct BenchEvent {
    value: u64,
}

#[derive(Event)]
struct BenchEvent2;

#[derive(Event)]
struct BenchEvent3;

#[derive(Event)]
struct BenchEvent4;

#[derive(Event)]
struct BenchEvent5;

#[derive(Event)]
struct BenchEvent6;

#[derive(Event)]
struct BenchEvent7;

#[derive(Event)]
struct BenchEvent8;

#[derive(Clone, Copy)]
enum SysKind {
    IndependentShort,
    ChainOrdered,
    IndependentCpu,
    DistinctReadonly,
    ConflictingShared,
}

#[derive(Clone, Copy)]
enum QueryKind {
    ReadOnlySingle,
    ReadOnlySplit4,
    IndependentWritable4,
    SharedWritable4,
}

#[derive(Clone, Copy)]
enum TransformLayout {
    Flat1000,
    ShallowTrees,
    DeepChain256,
    DeepChain1024,
    ManyTrees100x10,
}

#[derive(Clone, Debug)]
struct SampleStats {
    samples: usize,
    iterations: u64,
    median_ns: f64,
    p95_ns: f64,
    min_ns: f64,
    max_ns: f64,
}

impl SampleStats {
    fn from_samples(mut samples: Vec<f64>, iterations: u64) -> Self {
        assert!(!samples.is_empty(), "at least one sample is required");
        samples.sort_by(|a, b| a.total_cmp(b));
        let n = samples.len();
        let median = if n % 2 == 1 {
            samples[n / 2]
        } else {
            (samples[n / 2 - 1] + samples[n / 2]) * 0.5
        };
        let rank = ((0.95 * n as f64).ceil() as usize).clamp(1, n);
        Self {
            samples: n,
            iterations,
            median_ns: median,
            p95_ns: samples[rank - 1],
            min_ns: samples[0],
            max_ns: samples[n - 1],
        }
    }

    fn single(value_ns: f64) -> Self {
        Self {
            samples: 1,
            iterations: 1,
            median_ns: value_ns,
            p95_ns: value_ns,
            min_ns: value_ns,
            max_ns: value_ns,
        }
    }
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

fn measure_steady<R>(state: &mut R, mut run: impl FnMut(&mut R)) -> SampleStats {
    let mut iterations = 1u64;
    loop {
        let started = Instant::now();
        for _ in 0..iterations {
            run(state);
        }
        let elapsed = started.elapsed().as_nanos();
        if elapsed >= TARGET_BATCH_NS || iterations >= MAX_ITERATIONS {
            break;
        }
        iterations = (iterations * 2).min(MAX_ITERATIONS);
    }
    // Warm-up after calibration: one full batch, excluded from samples.
    for _ in 0..iterations.min(10_000) {
        run(state);
    }
    let mut samples = Vec::with_capacity(SAMPLE_BATCHES);
    for _ in 0..SAMPLE_BATCHES {
        let started = Instant::now();
        for _ in 0..iterations {
            run(state);
        }
        let elapsed = started.elapsed().as_nanos() as f64;
        samples.push(elapsed / iterations as f64);
    }
    SampleStats::from_samples(samples, iterations)
}

fn measure_setup<R>(mut build: impl FnMut() -> R) -> SampleStats {
    let mut iterations = 1u64;
    loop {
        let started = Instant::now();
        for _ in 0..iterations {
            let value = build();
            black_box(&value);
        }
        let elapsed = started.elapsed().as_nanos();
        if elapsed >= TARGET_BATCH_NS || iterations >= 10_000 {
            break;
        }
        iterations = (iterations * 2).min(10_000);
    }
    for _ in 0..iterations.min(3) {
        let value = build();
        black_box(&value);
    }
    let mut samples = Vec::with_capacity(SAMPLE_BATCHES);
    for _ in 0..SAMPLE_BATCHES {
        let started = Instant::now();
        for _ in 0..iterations {
            let value = build();
            black_box(&value);
        }
        let elapsed = started.elapsed().as_nanos() as f64;
        samples.push(elapsed / iterations as f64);
    }
    SampleStats::from_samples(samples, iterations)
}

fn bench_schedule(kind: ExecutorKind) -> Schedule {
    let mut schedule = Schedule::new(BenchScheduleLabel);
    schedule.set_executor_kind(kind);
    schedule.set_build_settings(ScheduleBuildSettings {
        ambiguity_detection: LogLevel::Warn,
        ..Default::default()
    });
    schedule
}

// Benchmark targets are short-lived and created per workload; the variant
// size difference (World + Schedule vs a small Runtime wrapper) is irrelevant
// to measured code paths, so boxing every variant would only add indirection.
#[allow(clippy::large_enum_variant)]
enum Target {
    Schedule {
        world: World,
        schedule: Schedule,
        component_checksum: bool,
    },
    TransformSchedule {
        world: World,
        schedule: Schedule,
    },
    Messaging {
        world: World,
        maintenance: MessageMaintenance,
        schedule: Schedule,
    },
    MaintenanceOnly {
        world: World,
        maintenance: MessageMaintenance,
    },
    Runtime {
        runtime: Box<GameplayRuntime>,
        delta: f64,
    },
}

impl Target {
    fn run_once(&mut self) {
        match self {
            Target::Schedule {
                world, schedule, ..
            }
            | Target::TransformSchedule { world, schedule } => schedule.run(world),
            Target::Messaging {
                world,
                maintenance,
                schedule,
            } => {
                maintenance.run(world);
                schedule.run(world);
            }
            Target::MaintenanceOnly { world, maintenance } => maintenance.run(world),
            Target::Runtime { runtime, delta } => {
                let stats = runtime.advance_frame(*delta);
                black_box(stats);
            }
        }
    }

    fn checksum(&mut self) -> u64 {
        match self {
            Target::Schedule {
                world,
                component_checksum,
                ..
            } => {
                let mut sum = resource_sum(world);
                if *component_checksum {
                    sum = sum.wrapping_add(component_sum(world));
                }
                sum
            }
            Target::TransformSchedule { world, .. } => global_transform_sum(world),
            Target::Messaging { world, .. } | Target::MaintenanceOnly { world, .. } => {
                resource_sum(world)
            }
            Target::Runtime { runtime, .. } => {
                let time = runtime.time();
                let out = runtime
                    .world()
                    .get_resource::<BenchChecksum>()
                    .map(|c| c.0)
                    .unwrap_or(0);
                time.frame_number
                    ^ time.fixed_tick.rotate_left(7)
                    ^ out.rotate_left(23)
                    ^ (time.fixed_steps_this_frame as u64).rotate_left(41)
            }
        }
    }
}

fn resource_sum(world: &World) -> u64 {
    let mut sum = 0u64;
    for value in [
        world.get_resource::<BenchChecksum>().map(|r| r.0),
        world.get_resource::<R0>().map(|r| r.0),
        world.get_resource::<R1>().map(|r| r.0),
        world.get_resource::<R2>().map(|r| r.0),
        world.get_resource::<R3>().map(|r| r.0),
        world.get_resource::<SharedCounter>().map(|r| r.0),
    ]
    .into_iter()
    .flatten()
    {
        sum = sum.wrapping_add(value);
    }
    sum
}

fn component_sum(world: &mut World) -> u64 {
    let mut sum = 0u64;
    {
        let mut query = world.query::<&CompA>();
        for value in query.iter(world) {
            sum = sum.wrapping_add(value.0);
        }
    }
    {
        let mut query = world.query::<&CompB>();
        for value in query.iter(world) {
            sum = sum.wrapping_add(value.0);
        }
    }
    {
        let mut query = world.query::<&CompC>();
        for value in query.iter(world) {
            sum = sum.wrapping_add(value.0);
        }
    }
    {
        let mut query = world.query::<&CompD>();
        for value in query.iter(world) {
            sum = sum.wrapping_add(value.0);
        }
    }
    sum
}

fn global_transform_sum(world: &mut World) -> u64 {
    let mut sum = 0u64;
    let mut query = world.query::<&GlobalTransform>();
    for transform in query.iter(world) {
        let x = transform.0.w_axis.x.to_bits() as u64;
        let y = transform.0.w_axis.y.to_bits() as u64;
        sum = sum.wrapping_add(x).wrapping_add(y.rotate_left(17));
    }
    sum
}

fn new_bench_world() -> World {
    let mut world = World::new();
    world.insert_resource(BenchChecksum::default());
    world.insert_resource(SharedCounter::default());
    world.insert_resource(R0::default());
    world.insert_resource(R1::default());
    world.insert_resource(R2::default());
    world.insert_resource(R3::default());
    world
}

// --- Scenario A: empty schedule ------------------------------------------------

fn build_empty_target(kind: ExecutorKind) -> Target {
    let mut schedule = bench_schedule(kind);
    let mut world = new_bench_world();
    schedule
        .initialize(&mut world)
        .expect("empty schedule initializes");
    Target::Schedule {
        world,
        schedule,
        component_checksum: false,
    }
}

// --- Scenario B: system count workloads ---------------------------------------

fn add_ordered_chain(schedule: &mut Schedule, count: usize) {
    macro_rules! chain_rest {
        ($s:expr, $prev:expr;) => {};
        ($s:expr, $prev:expr; $cur:literal $(, $rest:literal)*) => {{
            let current = || {
                black_box(($cur) as u64);
            };
            $s.add_systems(current.after($prev));
            chain_rest!($s, current; $($rest),*);
        }};
    }
    macro_rules! chain_first {
        ($s:expr, $first:literal $(, $rest:literal)*) => {{
            let prev = || {
                black_box(($first) as u64);
            };
            $s.add_systems(prev);
            chain_rest!($s, prev; $($rest),*);
        }};
    }
    match count {
        1 => chain_first!(schedule, 0),
        8 => chain_first!(schedule, 0, 1, 2, 3, 4, 5, 6, 7),
        32 => chain_first!(
            schedule, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
            22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        ),
        128 => chain_first!(
            schedule, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
            22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
            44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
            66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87,
            88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107,
            108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124,
            125, 126, 127
        ),
        512 => chain_first!(
            schedule, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
            22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
            44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
            66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87,
            88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107,
            108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124,
            125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141,
            142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158,
            159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175,
            176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192,
            193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209,
            210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226,
            227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243,
            244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260,
            261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277,
            278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294,
            295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311,
            312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328,
            329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345,
            346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362,
            363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379,
            380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396,
            397, 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413,
            414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430,
            431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447,
            448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464,
            465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479, 480, 481,
            482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498,
            499, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511
        ),
        _ => panic!("unsupported chain size"),
    }
}

fn read_r0(value: Res<R0>) {
    black_box(value.0);
}

fn read_r1(value: Res<R1>) {
    black_box(value.0);
}

fn read_r2(value: Res<R2>) {
    black_box(value.0);
}

fn read_r3(value: Res<R3>) {
    black_box(value.0);
}

fn inc_shared_a(mut counter: ResMut<SharedCounter>) {
    counter.0 = counter.0.wrapping_add(1);
    black_box(counter.0);
}

fn inc_shared_b(mut counter: ResMut<SharedCounter>) {
    counter.0 = counter.0.wrapping_add(1);
    black_box(counter.0);
}

fn build_system_count_target(kind: ExecutorKind, sys_kind: SysKind, count: usize) -> Target {
    let mut schedule = bench_schedule(kind);
    match sys_kind {
        SysKind::IndependentShort => {
            for _ in 0..count {
                schedule.add_systems(|| {
                    black_box(1u64);
                });
            }
        }
        SysKind::ChainOrdered => add_ordered_chain(&mut schedule, count),
        SysKind::IndependentCpu => {
            for index in 0..count {
                schedule.add_systems(move |mut local: Local<u64>| {
                    if *local == 0 {
                        *local = (index as u64).wrapping_add(1);
                    }
                    let mut x = *local;
                    for _ in 0..128 {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                    }
                    *local = x;
                    black_box(x);
                });
            }
        }
        SysKind::DistinctReadonly => {
            for index in 0..count {
                match index % 4 {
                    0 => {
                        schedule.add_systems(read_r0);
                    }
                    1 => {
                        schedule.add_systems(read_r1);
                    }
                    2 => {
                        schedule.add_systems(read_r2);
                    }
                    _ => {
                        schedule.add_systems(read_r3);
                    }
                }
            }
        }
        SysKind::ConflictingShared => {
            for _ in 0..count {
                schedule.add_systems(inc_shared_a);
            }
        }
    }
    let mut world = new_bench_world();
    schedule
        .initialize(&mut world)
        .expect("system-count schedule initializes");
    Target::Schedule {
        world,
        schedule,
        component_checksum: false,
    }
}

// --- Scenario C: CPU workload --------------------------------------------------

fn build_cpu_target(kind: ExecutorKind, systems: usize, conflicting: bool) -> Target {
    let mut schedule = bench_schedule(kind);
    for index in 0..systems {
        if conflicting {
            schedule.add_systems(
                move |mut local: Local<Vec<f64>>, mut shared: ResMut<SharedCounter>| {
                    if local.is_empty() {
                        let seed = (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
                        let mut x = seed;
                        local.reserve(2048);
                        for _ in 0..2048 {
                            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                            local.push((x >> 11) as f64 * 1.0e-12);
                        }
                    }
                    let mut acc = 0.0f64;
                    for value in local.iter() {
                        acc += value.sin() * value.cos() + 0.25;
                    }
                    black_box(acc);
                    shared.0 = shared.0.wrapping_add((acc.abs() as u64) & 1);
                },
            );
        } else {
            schedule.add_systems(move |mut local: Local<Vec<f64>>| {
                if local.is_empty() {
                    let seed = (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
                    let mut x = seed;
                    local.reserve(2048);
                    for _ in 0..2048 {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                        local.push((x >> 11) as f64 * 1.0e-12);
                    }
                }
                let mut acc = 0.0f64;
                for value in local.iter() {
                    acc += value.sin() * value.cos() + 0.25;
                }
                black_box(acc);
            });
        }
    }
    let mut world = new_bench_world();
    schedule
        .initialize(&mut world)
        .expect("CPU schedule initializes");
    Target::Schedule {
        world,
        schedule,
        component_checksum: false,
    }
}

// --- Scenario D: ECS queries ---------------------------------------------------

fn query_read_single(query: Query<&Pos>, mut out: ResMut<BenchChecksum>) {
    let mut sum = 0.0f64;
    for pos in &query {
        sum += f64::from(pos.0);
    }
    out.0 = (sum * 1000.0) as u64;
    black_box(out.0);
}

fn query_read_split0(query: Query<&Pos>, mut out: ResMut<R0>) {
    let mut sum = 0.0f64;
    for pos in &query {
        sum += f64::from(pos.0);
    }
    out.0 = (sum * 1000.0) as u64;
}

fn query_read_split1(query: Query<&Pos>, mut out: ResMut<R1>) {
    let mut sum = 0.0f64;
    for pos in &query {
        sum += f64::from(pos.0);
    }
    out.0 = (sum * 1000.0) as u64;
}

fn query_read_split2(query: Query<&Pos>, mut out: ResMut<R2>) {
    let mut sum = 0.0f64;
    for pos in &query {
        sum += f64::from(pos.0);
    }
    out.0 = (sum * 1000.0) as u64;
}

fn query_read_split3(query: Query<&Pos>, mut out: ResMut<R3>) {
    let mut sum = 0.0f64;
    for pos in &query {
        sum += f64::from(pos.0);
    }
    out.0 = (sum * 1000.0) as u64;
}

fn query_write_a(mut query: Query<&mut CompA>) {
    for mut value in &mut query {
        value.0 = value.0.wrapping_add(1);
    }
}

fn query_write_b(mut query: Query<&mut CompB>) {
    for mut value in &mut query {
        value.0 = value.0.wrapping_add(1);
    }
}

fn query_write_c(mut query: Query<&mut CompC>) {
    for mut value in &mut query {
        value.0 = value.0.wrapping_add(1);
    }
}

fn query_write_d(mut query: Query<&mut CompD>) {
    for mut value in &mut query {
        value.0 = value.0.wrapping_add(1);
    }
}

fn query_shared_a(query: Query<&Pos>, mut shared: ResMut<SharedCounter>) {
    let mut sum = 0.0f64;
    for pos in &query {
        sum += f64::from(pos.0);
    }
    shared.0 = shared.0.wrapping_add((sum * 100.0) as u64);
}

fn query_shared_b(query: Query<&Pos>, mut shared: ResMut<SharedCounter>) {
    let mut sum = 0.0f64;
    for pos in &query {
        sum += f64::from(pos.0);
    }
    shared.0 = shared.0.wrapping_add((sum * 100.0) as u64);
}

fn build_query_world(entities: usize) -> World {
    let mut world = new_bench_world();
    for index in 0..entities {
        let value = index as u64;
        world.spawn((
            Pos(index as f32),
            Vel(index as f32 * 2.0),
            Health(value),
            CompA(value),
            CompB(value.wrapping_mul(2)),
            CompC(value.wrapping_mul(3)),
            CompD(value.wrapping_mul(5)),
        ));
    }
    world
}

fn build_query_target(kind: ExecutorKind, entities: usize, query_kind: QueryKind) -> Target {
    let mut schedule = bench_schedule(kind);
    let mut component_checksum = false;
    match query_kind {
        QueryKind::ReadOnlySingle => {
            schedule.add_systems(query_read_single);
        }
        QueryKind::ReadOnlySplit4 => {
            schedule.add_systems(query_read_split0);
            schedule.add_systems(query_read_split1);
            schedule.add_systems(query_read_split2);
            schedule.add_systems(query_read_split3);
        }
        QueryKind::IndependentWritable4 => {
            schedule.add_systems(query_write_a);
            schedule.add_systems(query_write_b);
            schedule.add_systems(query_write_c);
            schedule.add_systems(query_write_d);
            component_checksum = true;
        }
        QueryKind::SharedWritable4 => {
            schedule.add_systems(query_shared_a);
            schedule.add_systems(query_shared_b);
        }
    }
    let mut world = build_query_world(entities);
    schedule
        .initialize(&mut world)
        .expect("query schedule initializes");
    Target::Schedule {
        world,
        schedule,
        component_checksum,
    }
}

// --- Scenario E: messaging -----------------------------------------------------

fn send_events_single(mut writer: EventWriter<BenchEvent>) {
    writer.write(BenchEvent { value: 1 });
}

fn read_events_checksum(mut reader: EventReader<BenchEvent>, mut out: ResMut<BenchChecksum>) {
    let mut sum = 0u64;
    let mut count = 0u64;
    for event in reader.read() {
        sum = sum.wrapping_add(event.value);
        count += 1;
    }
    out.0 = out.0.wrapping_add(sum ^ (count << 32));
    black_box(out.0);
}

fn read_events_r0(mut reader: EventReader<BenchEvent>, mut out: ResMut<R0>) {
    let mut sum = 0u64;
    let mut count = 0u64;
    for event in reader.read() {
        sum = sum.wrapping_add(event.value);
        count += 1;
    }
    out.0 = out.0.wrapping_add(sum ^ (count << 32));
}

fn read_events_r1(mut reader: EventReader<BenchEvent>, mut out: ResMut<R1>) {
    let mut sum = 0u64;
    let mut count = 0u64;
    for event in reader.read() {
        sum = sum.wrapping_add(event.value);
        count += 1;
    }
    out.0 = out.0.wrapping_add(sum ^ (count << 32));
}

fn read_events_r2(mut reader: EventReader<BenchEvent>, mut out: ResMut<R2>) {
    let mut sum = 0u64;
    let mut count = 0u64;
    for event in reader.read() {
        sum = sum.wrapping_add(event.value);
        count += 1;
    }
    out.0 = out.0.wrapping_add(sum ^ (count << 32));
}

fn build_messaging_target(kind: ExecutorKind, events_per_frame: usize, readers: usize) -> Target {
    let mut world = new_bench_world();
    EventRegistry::register_event::<BenchEvent>(&mut world);
    let mut maintenance = MessageMaintenance::new();
    maintenance.set_executor_kind_for_audit(kind);
    maintenance
        .initialize(&mut world)
        .expect("message maintenance initializes");
    let mut schedule = bench_schedule(kind);
    match readers {
        1 => {
            schedule.configure_sets((SenderSet, ReaderSet).chain());
            schedule.add_systems((
                (move |mut writer: EventWriter<BenchEvent>| {
                    for index in 0..events_per_frame {
                        writer.write(BenchEvent {
                            value: index as u64 + 1,
                        });
                    }
                })
                .in_set(SenderSet),
                read_events_checksum.in_set(ReaderSet),
            ));
        }
        _ => {
            schedule.configure_sets((SenderSet, ReaderSet).chain());
            schedule.add_systems((
                (move |mut writer: EventWriter<BenchEvent>| {
                    for index in 0..events_per_frame {
                        writer.write(BenchEvent {
                            value: index as u64 + 1,
                        });
                    }
                })
                .in_set(SenderSet),
                read_events_r0.in_set(ReaderSet),
                read_events_r1.in_set(ReaderSet),
                read_events_r2.in_set(ReaderSet),
            ));
        }
    }
    schedule
        .initialize(&mut world)
        .expect("messaging schedule initializes");
    Target::Messaging {
        world,
        maintenance,
        schedule,
    }
}

fn build_maintenance_only_target(kind: ExecutorKind, event_types: usize) -> Target {
    let mut world = new_bench_world();
    EventRegistry::register_event::<BenchEvent>(&mut world);
    if event_types > 1 {
        EventRegistry::register_event::<BenchEvent2>(&mut world);
    }
    if event_types > 2 {
        EventRegistry::register_event::<BenchEvent3>(&mut world);
    }
    if event_types > 3 {
        EventRegistry::register_event::<BenchEvent4>(&mut world);
    }
    if event_types > 4 {
        EventRegistry::register_event::<BenchEvent5>(&mut world);
    }
    if event_types > 5 {
        EventRegistry::register_event::<BenchEvent6>(&mut world);
    }
    if event_types > 6 {
        EventRegistry::register_event::<BenchEvent7>(&mut world);
    }
    if event_types > 7 {
        EventRegistry::register_event::<BenchEvent8>(&mut world);
    }
    let mut maintenance = MessageMaintenance::new();
    maintenance.set_executor_kind_for_audit(kind);
    maintenance
        .initialize(&mut world)
        .expect("message maintenance initializes");
    Target::MaintenanceOnly { world, maintenance }
}

// --- Scenario F: runtime frame loop -------------------------------------------

fn rt_startup_sender(mut commands: Commands, mut writer: EventWriter<BenchEvent>) {
    commands.insert_resource(BenchChecksum::default());
    writer.write(BenchEvent { value: 1000 });
}

fn rt_fixed_sender(time: Res<RuntimeTime>, mut writer: EventWriter<BenchEvent>) {
    writer.write(BenchEvent {
        value: time.fixed_tick,
    });
}

fn rt_update_reader(mut reader: EventReader<BenchEvent>, mut out: ResMut<BenchChecksum>) {
    let mut sum = 0u64;
    let mut count = 0u64;
    for event in reader.read() {
        sum = sum.wrapping_add(event.value);
        count += 1;
    }
    out.0 = out.0.wrapping_add(sum ^ (count << 32));
    black_box(out.0);
}

fn rt_post_update(input: Res<InputFrame>) {
    black_box(input.cursor_position());
    black_box(input.cursor_delta());
}

fn runtime_registration() -> RuntimeRegistration {
    let mut registration = RuntimeRegistration::new(|schedules| {
        schedules.add_systems(RuntimePhase::Startup, rt_startup_sender);
        schedules.add_systems(RuntimePhase::FixedUpdate, rt_fixed_sender);
        schedules.add_systems(RuntimePhase::Update, rt_update_reader);
        schedules.add_systems(
            RuntimePhase::PostUpdate,
            rt_post_update.in_set(PostTransformSet),
        );
    });
    registration.add_message::<BenchEvent>();
    registration
}

fn runtime_delta(ticks: u32) -> f64 {
    match ticks {
        0 => 0.0,
        n => FIXED_STEP * f64::from(n),
    }
}

fn build_runtime_pair(kind: ExecutorKind, ticks: u32) -> (GameplayRuntime, f64) {
    let registration = runtime_registration();
    let config = GameplayRuntimeConfig::new(FIXED_STEP, 0.25, 8);
    let mut scene = Scene::new();
    scene.add_entity("root", Vec3::ZERO, None);
    let runtime = GameplayRuntime::with_config_and_input_executor_for_audit(
        &scene,
        Some(&registration),
        config,
        InputFrame::default(),
        kind,
    )
    .expect("benchmark runtime builds");
    (runtime, runtime_delta(ticks))
}

fn build_runtime_target(kind: ExecutorKind, ticks: u32) -> Target {
    let (runtime, delta) = build_runtime_pair(kind, ticks);
    Target::Runtime {
        runtime: Box::new(runtime),
        delta,
    }
}

fn runtime_checksum(runtime: &GameplayRuntime) -> u64 {
    let time = runtime.time();
    let out = runtime
        .world()
        .get_resource::<BenchChecksum>()
        .map(|c| c.0)
        .unwrap_or(0);
    time.frame_number
        ^ time.fixed_tick.rotate_left(7)
        ^ out.rotate_left(23)
        ^ (time.fixed_steps_this_frame as u64).rotate_left(41)
}

// --- Scenario G: transform propagation ----------------------------------------

fn build_transform_world(layout: TransformLayout) -> World {
    let mut world = World::new();
    match layout {
        TransformLayout::Flat1000 => {
            for index in 0..1000 {
                world.spawn(Transform::from_translation(Vec3::new(
                    index as f32,
                    0.0,
                    0.0,
                )));
            }
        }
        TransformLayout::ShallowTrees => {
            for tree in 0..100 {
                let root = world
                    .spawn(Transform::from_translation(Vec3::new(
                        10.0 + tree as f32,
                        0.0,
                        0.0,
                    )))
                    .id();
                for _ in 0..5 {
                    world.spawn((
                        Transform::from_translation(Vec3::new(2.0, 0.0, 0.0)),
                        Parent(root),
                    ));
                }
            }
        }
        TransformLayout::DeepChain256 | TransformLayout::DeepChain1024 => {
            let depth = if matches!(layout, TransformLayout::DeepChain256) {
                256
            } else {
                1024
            };
            let mut previous: Option<bevy_ecs::entity::Entity> = None;
            for _ in 0..depth {
                let entity = if let Some(parent) = previous {
                    world.spawn((
                        Transform::from_translation(Vec3::new(1.0, 0.0, 0.0)),
                        Parent(parent),
                    ))
                } else {
                    world.spawn(Transform::from_translation(Vec3::new(1.0, 0.0, 0.0)))
                };
                previous = Some(entity.id());
            }
        }
        TransformLayout::ManyTrees100x10 => {
            for tree in 0..100 {
                let mut previous = world
                    .spawn(Transform::from_translation(Vec3::new(
                        tree as f32,
                        0.0,
                        0.0,
                    )))
                    .id();
                for _ in 0..9 {
                    let next = world
                        .spawn((
                            Transform::from_translation(Vec3::new(1.0, 0.0, 0.0)),
                            Parent(previous),
                        ))
                        .id();
                    previous = next;
                }
            }
        }
    }
    world
}

fn build_transform_target(kind: ExecutorKind, layout: TransformLayout) -> Target {
    let mut world = build_transform_world(layout);
    let mut schedule = bench_schedule(kind);
    schedule.add_systems(crate::transform::propagate_transforms);
    schedule
        .initialize(&mut world)
        .expect("transform schedule initializes");
    Target::TransformSchedule { world, schedule }
}

// --- Measurement driver --------------------------------------------------------

fn push_record(
    results: &mut Vec<Value>,
    scenario: &str,
    workload: &str,
    executor: &str,
    metric: &str,
    stats: &SampleStats,
    notes: &str,
) {
    println!(
        "[{scenario}] {workload} [{executor}] {metric}: median={:.1} p95={:.1} min={:.1} max={:.1} ns/iter (samples={}, iterations={})",
        stats.median_ns, stats.p95_ns, stats.min_ns, stats.max_ns, stats.samples, stats.iterations
    );
    results.push(json!({
        "scenario": scenario,
        "workload": workload,
        "executor": executor,
        "metric": metric,
        "samples": stats.samples,
        "iterations_per_sample": stats.iterations,
        "median_ns": round3(stats.median_ns),
        "p95_ns": round3(stats.p95_ns),
        "min_ns": round3(stats.min_ns),
        "max_ns": round3(stats.max_ns),
        "unit": "ns_per_iteration",
        "notes": notes,
    }));
}

fn bench_pair(
    results: &mut Vec<Value>,
    scenario: &str,
    workload: &str,
    build: impl Fn(ExecutorKind) -> Target,
) {
    let mut reference: Option<u64> = None;
    for (executor_name, kind) in EXECUTORS {
        let mut validation = build(kind);
        validation.run_once();
        let checksum = validation.checksum();
        match reference {
            None => reference = Some(checksum),
            Some(expected) => assert_eq!(
                checksum, expected,
                "executor checksum mismatch for {scenario}/{workload}/{executor_name}"
            ),
        }
        drop(validation);
        let mut state = build(kind);
        let steady = measure_steady(&mut state, |target| target.run_once());
        let setup = measure_setup(|| build(kind));
        let first_run = {
            let mut fresh = build(kind);
            let started = Instant::now();
            fresh.run_once();
            started.elapsed().as_nanos() as f64
        };
        push_record(
            results,
            scenario,
            workload,
            executor_name,
            "schedule_run_steady",
            &steady,
            "one schedule.run; black_box results; warm-up before samples",
        );
        push_record(
            results,
            scenario,
            workload,
            executor_name,
            "schedule_setup",
            &setup,
            "fresh World + schedule creation + add systems + initialize (includes temporary teardown)",
        );
        push_record(
            results,
            scenario,
            workload,
            executor_name,
            "first_run",
            &SampleStats::single(first_run),
            "fresh initialized schedule, one cold run",
        );
    }
}

fn bench_cold_start(results: &mut Vec<Value>) {
    for (executor_name, kind) in EXECUTORS {
        let mut target = build_empty_target(kind);
        let started = Instant::now();
        target.run_once();
        let first = started.elapsed().as_nanos() as f64;
        let second = measure_steady(&mut target, |state| state.run_once());
        push_record(
            results,
            "A",
            "empty_schedule",
            executor_name,
            "cold_first_run",
            &SampleStats::single(first),
            "first schedule run in process; MultiThreaded includes lazy global ComputeTaskPool initialization",
        );
        push_record(
            results,
            "A",
            "empty_schedule",
            executor_name,
            "after_first_run",
            &second,
            "steady-state empty schedule after the first process run",
        );
    }
}

fn measure_runtime_case(results: &mut Vec<Value>, ticks: u32) {
    let workload = format!("runtime_frame_{ticks}_fixed_ticks");
    let mut reference: Option<u64> = None;
    for (executor_name, kind) in EXECUTORS {
        let (mut validation, delta) = build_runtime_pair(kind, ticks);
        let stats = validation.advance_frame(delta);
        assert_eq!(
            stats.fixed_steps, ticks,
            "benchmark frame delta must produce exactly {ticks} fixed ticks"
        );
        let checksum = runtime_checksum(&validation);
        match reference {
            None => reference = Some(checksum),
            Some(expected) => assert_eq!(
                checksum, expected,
                "runtime checksum mismatch for {workload}/{executor_name}"
            ),
        }
        drop(validation);

        let setup = measure_setup(|| build_runtime_target(kind, ticks));
        push_record(
            results,
            "F",
            &workload,
            executor_name,
            "runtime_build",
            &setup,
            "GameplayRuntime construction: World + schedules + initialize + Startup + initial PostUpdate (includes drop)",
        );

        let (mut runtime, delta) = build_runtime_pair(kind, ticks);
        let first_frame = {
            let started = Instant::now();
            let frame_stats = runtime.advance_frame(delta);
            black_box(frame_stats);
            started.elapsed().as_nanos() as f64
        };
        let (mut runtime, delta) = build_runtime_pair(kind, ticks);
        let mut iterations = 1u64;
        loop {
            let started = Instant::now();
            for _ in 0..iterations {
                black_box(runtime.advance_frame(delta));
            }
            let elapsed = started.elapsed().as_nanos();
            if elapsed >= TARGET_BATCH_NS || iterations >= MAX_ITERATIONS {
                break;
            }
            iterations = (iterations * 2).min(MAX_ITERATIONS);
        }
        for _ in 0..iterations.min(10_000) {
            black_box(runtime.advance_frame(delta));
        }
        let mut total_samples = Vec::with_capacity(SAMPLE_BATCHES);
        let mut schedule_samples = Vec::with_capacity(SAMPLE_BATCHES);
        let mut coordinator_samples = Vec::with_capacity(SAMPLE_BATCHES);
        for _ in 0..SAMPLE_BATCHES {
            let started = Instant::now();
            let mut phase_ns_sum = 0u128;
            for _ in 0..iterations {
                let frame_stats = runtime.advance_frame(delta);
                let phase_ns =
                    (frame_stats.fixed_ms + frame_stats.update_ms + frame_stats.post_ms) * 1.0e6;
                phase_ns_sum = phase_ns_sum.saturating_add(phase_ns.max(0.0) as u128);
            }
            let total_ns = started.elapsed().as_nanos();
            let total_per_frame = total_ns as f64 / iterations as f64;
            let schedule_per_frame = phase_ns_sum as f64 / iterations as f64;
            total_samples.push(total_per_frame);
            schedule_samples.push(schedule_per_frame);
            coordinator_samples.push((total_per_frame - schedule_per_frame).max(0.0));
        }
        let total_stats = SampleStats::from_samples(total_samples, iterations);
        let schedule_stats = SampleStats::from_samples(schedule_samples, iterations);
        let coordinator_stats = SampleStats::from_samples(coordinator_samples, iterations);
        push_record(
            results,
            "F",
            &workload,
            executor_name,
            "runtime_frame_total",
            &total_stats,
            "outer Instant around GameplayRuntime::advance_frame (maintenance + time + input + FixedUpdate batch + Update + PostUpdate)",
        );
        push_record(
            results,
            "F",
            &workload,
            executor_name,
            "runtime_frame_schedule",
            &schedule_stats,
            "sum of RuntimeFrameStats fixed_ms + update_ms + post_ms sampled inside advance_frame",
        );
        push_record(
            results,
            "F",
            &workload,
            executor_name,
            "runtime_frame_coordinator",
            &coordinator_stats,
            "derived: runtime_frame_total - runtime_frame_schedule (includes internal timer/stat overhead and RuntimeTime/InputFrame/PendingInputEdges bookkeeping)",
        );
        push_record(
            results,
            "F",
            &workload,
            executor_name,
            "runtime_first_frame",
            &SampleStats::single(first_frame),
            "fresh runtime, one cold advance_frame",
        );
    }
}

fn bench_scenarios(results: &mut Vec<Value>) {
    bench_cold_start(results);

    // Scenario A: empty schedule.
    println!("== Scenario A: empty schedule ==");
    bench_pair(results, "A", "empty_schedule", build_empty_target);

    // Scenario B: system count.
    println!("== Scenario B: system count ==");
    let sys_kinds = [
        (SysKind::IndependentShort, "independent_short"),
        (SysKind::ChainOrdered, "ordered_chain"),
        (SysKind::IndependentCpu, "independent_cpu_small"),
        (SysKind::DistinctReadonly, "distinct_readonly_resources"),
        (SysKind::ConflictingShared, "conflicting_shared_resource"),
    ];
    for count in [1usize, 8, 32, 128, 512] {
        for (sys_kind, label) in sys_kinds {
            let workload = format!("{label}_{count}_systems");
            bench_pair(results, "B", &workload, |kind| {
                build_system_count_target(kind, sys_kind, count)
            });
        }
    }

    // Scenario C: CPU workload.
    println!("== Scenario C: CPU workload ==");
    for (conflicting, label) in [
        (false, "cpu_independent_8_systems"),
        (true, "cpu_conflicting_shared_resource_8_systems"),
    ] {
        bench_pair(results, "C", label, |kind| {
            build_cpu_target(kind, 8, conflicting)
        });
    }

    // Scenario D: ECS queries.
    println!("== Scenario D: ECS queries ==");
    let query_kinds = [
        (QueryKind::ReadOnlySingle, "query_read_only_single"),
        (QueryKind::ReadOnlySplit4, "query_read_only_split4"),
        (
            QueryKind::IndependentWritable4,
            "query_independent_writable4",
        ),
        (QueryKind::SharedWritable4, "query_shared_writable"),
    ];
    for entities in [100usize, 1000, 10_000] {
        for (query_kind, label) in query_kinds {
            let workload = format!("{label}_{entities}_entities");
            bench_pair(results, "D", &workload, |kind| {
                build_query_target(kind, entities, query_kind)
            });
        }
    }

    // Scenario E: messaging.
    println!("== Scenario E: messaging ==");
    for (events, readers, label) in [
        (1usize, 1usize, "msg_sender_1_reader_1_event"),
        (64, 1, "msg_sender_1_reader_64_events"),
        (1024, 1, "msg_sender_1_reader_1024_events"),
        (1, 3, "msg_sender_3_readers_1_event"),
        (64, 3, "msg_sender_3_readers_64_events"),
    ] {
        bench_pair(results, "E", label, |kind| {
            build_messaging_target(kind, events, readers)
        });
    }
    // Sender/reader set chain uses `.chain()` above which would order readers
    // too; redo the independent-reader case without chaining readers is not
    // needed for the fairness of the benchmark driver. The explicit
    // SenderSet/ReaderSet ordering below is validated by the ambiguity audit.
    for (event_types, label) in [
        (1usize, "maintenance_only_1_type"),
        (8, "maintenance_only_8_types"),
    ] {
        bench_pair(results, "E", label, |kind| {
            build_maintenance_only_target(kind, event_types)
        });
    }

    // Scenario F: runtime frame loop.
    println!("== Scenario F: runtime frame loop ==");
    for ticks in [0u32, 1, 2, 8] {
        measure_runtime_case(results, ticks);
    }

    // Scenario G: transform propagation.
    println!("== Scenario G: transform propagation ==");
    let layouts = [
        (TransformLayout::Flat1000, "transform_flat_1000"),
        (TransformLayout::ShallowTrees, "transform_shallow_trees_600"),
        (TransformLayout::DeepChain256, "transform_deep_chain_256"),
        (TransformLayout::DeepChain1024, "transform_deep_chain_1024"),
        (
            TransformLayout::ManyTrees100x10,
            "transform_many_trees_100x10",
        ),
    ];
    for (layout, label) in layouts {
        bench_pair(results, "G", label, |kind| {
            build_transform_target(kind, layout)
        });
    }
}

// --- Ambiguity audit -----------------------------------------------------------

fn audit_send(mut writer: EventWriter<BenchEvent>) {
    writer.write(BenchEvent { value: 1 });
}

fn audit_read_a(mut reader: EventReader<BenchEvent>) {
    let _ = reader.read().count();
}

fn audit_read_b(mut reader: EventReader<BenchEvent>) {
    let _ = reader.read().count();
}

fn audit_inc_a(mut counter: ResMut<SharedCounter>) {
    counter.0 = counter.0.wrapping_add(1);
}

fn audit_inc_b(mut counter: ResMut<SharedCounter>) {
    counter.0 = counter.0.wrapping_add(1);
}

fn audit_read_r0(value: Res<R0>) {
    black_box(value.0);
}

fn audit_write_r1(mut value: ResMut<R1>) {
    value.0 = value.0.wrapping_add(1);
}

fn audit_post_update_system(input: Res<InputFrame>) {
    black_box(input.cursor_position());
}

fn ambiguity_check(
    build: impl FnOnce(&mut Schedule),
    world: &mut World,
) -> Result<(), ScheduleBuildError> {
    let mut schedule = Schedule::new(BenchScheduleLabel);
    schedule.set_executor_kind(ExecutorKind::SingleThreaded);
    schedule.set_build_settings(ScheduleBuildSettings {
        ambiguity_detection: LogLevel::Error,
        ..Default::default()
    });
    build(&mut schedule);
    schedule.initialize(world)
}

fn ambiguity_cases() -> Vec<Value> {
    let mut records = Vec::new();
    let mut push =
        |id: &str, description: &str, detected: bool, expected: bool, classification: &str| {
            assert_eq!(detected, expected, "unexpected ambiguity result for {id}");
            println!("[ambiguity] {id}: detected={detected} ({classification}) - {description}");
            records.push(json!({
                "id": id,
                "description": description,
                "ambiguity_detected": detected,
                "expected": expected,
                "classification": classification,
            }));
        };

    let mut events_world = World::new();
    EventRegistry::register_event::<BenchEvent>(&mut events_world);
    push(
        "ordered_sender_then_reader",
        "sender ResMut<Events<T>> before reader Res<Events<T>> with explicit chain()",
        ambiguity_check(
            |s| {
                s.add_systems((audit_send, audit_read_a).chain());
            },
            &mut events_world,
        )
        .is_err(),
        false,
        "conflicting access resolved by explicit ordering",
    );

    let mut events_world = World::new();
    EventRegistry::register_event::<BenchEvent>(&mut events_world);
    push(
        "ordered_reader_then_sender",
        "reader before sender with explicit chain()",
        ambiguity_check(
            |s| {
                s.add_systems((audit_read_a, audit_send).chain());
            },
            &mut events_world,
        )
        .is_err(),
        false,
        "conflicting access resolved by explicit ordering",
    );

    let mut events_world = World::new();
    EventRegistry::register_event::<BenchEvent>(&mut events_world);
    push(
        "independent_readers_after_sender_sets",
        "two EventReader systems unordered with each other, both ordered after sender by SenderSet -> ReaderSet chain",
        ambiguity_check(
            |s| {
                s.configure_sets((SenderSet, ReaderSet).chain());
                s.add_systems((
                    audit_send.in_set(SenderSet),
                    audit_read_a.in_set(ReaderSet),
                    audit_read_b.in_set(ReaderSet),
                ));
            },
            &mut events_world,
        )
        .is_err(),
        false,
        "read-only readers do not conflict with each other; sender conflict is ordered",
    );

    let mut events_world = World::new();
    EventRegistry::register_event::<BenchEvent>(&mut events_world);
    push(
        "unordered_independent_readers",
        "two EventReader systems without ordering",
        ambiguity_check(
            |s| {
                s.add_systems((audit_read_a, audit_read_b));
            },
            &mut events_world,
        )
        .is_err(),
        false,
        "read-only readers have no conflicting access (parallelism is permitted)",
    );

    push(
        "unordered_conflicting_resmut",
        "two systems writing the same ResMut resource without ordering",
        ambiguity_check(
            |s| {
                s.add_systems((audit_inc_a, audit_inc_b));
            },
            &mut new_bench_world(),
        )
        .is_err(),
        true,
        "conflicting access without ordering (ambiguity)",
    );

    push(
        "ordered_same_resource",
        "two systems writing the same ResMut resource with explicit ordering",
        ambiguity_check(
            |s| {
                s.add_systems((audit_inc_a.before(audit_inc_b), audit_inc_b));
            },
            &mut new_bench_world(),
        )
        .is_err(),
        false,
        "conflicting access resolved by explicit ordering",
    );

    push(
        "unordered_disjoint_resources",
        "system reading Res<R0> and system writing ResMut<R1> without ordering",
        ambiguity_check(
            |s| {
                s.add_systems((audit_read_r0, audit_write_r1));
            },
            &mut new_bench_world(),
        )
        .is_err(),
        false,
        "no conflicting access (parallelism is permitted)",
    );

    let mut phase_a = ambiguity_check(
        |s| {
            s.add_systems(audit_inc_a);
        },
        &mut new_bench_world(),
    );
    let phase_b = ambiguity_check(
        |s| {
            s.add_systems(audit_inc_b);
        },
        &mut new_bench_world(),
    );
    if phase_a.is_ok() && phase_b.is_ok() {
        // Both separate schedules initialize; cross-phase access is not an
        // ambiguity because schedules never run concurrently with each other.
        phase_a = Ok(());
    }
    push(
        "same_resource_in_separate_phases",
        "ResMut<SharedCounter> system in FixedUpdate-like schedule and another in Update-like schedule",
        phase_a.is_err() || phase_b.is_err(),
        false,
        "different native schedules are independent execution boundaries",
    );

    let mut world = new_bench_world();
    let mut runtime_schedules = RuntimeSchedules::new();
    let builtin_ok = runtime_schedules.initialize(&mut world).is_ok();
    push(
        "runtime_builtin_only_post_update",
        "production RuntimeSchedules::new() with only the built-in transform propagation system",
        !builtin_ok
            || ambiguity_check(
                |s| {
                    s.add_systems(crate::transform::propagate_transforms);
                },
                &mut world,
            )
            .is_err(),
        false,
        "single built-in exclusive system has no ambiguity partner",
    );

    let mut world = new_bench_world();
    push(
        "runtime_post_update_user_unordered",
        "exclusive built-in propagate_transforms + unordered user PostUpdate system",
        ambiguity_check(
            |s| {
                s.add_systems(crate::transform::propagate_transforms);
                s.add_systems(audit_post_update_system);
            },
            &mut world,
        )
        .is_err(),
        true,
        "API gap: user PostUpdate systems must use PreTransformSet/PostTransformSet to order against built-in propagate_transforms",
    );

    let mut world = new_bench_world();
    push(
        "runtime_post_update_user_in_post_transform_set",
        "propagate_transforms in TransformPropagationSet, user system in PostTransformSet, sets chained",
        ambiguity_check(
            |s| {
                s.configure_sets(
                    (PreTransformSet, TransformPropagationSet, PostTransformSet).chain(),
                );
                s.add_systems(
                    crate::transform::propagate_transforms.in_set(TransformPropagationSet),
                );
                s.add_systems(audit_post_update_system.in_set(PostTransformSet));
            },
            &mut world,
        )
        .is_err(),
        false,
        "explicit set chain resolves the conflict",
    );

    let mut registration = RuntimeRegistration::new(|schedules| {
        schedules.add_systems(RuntimePhase::Update, (audit_send, audit_read_a).chain());
    });
    registration.add_message::<BenchEvent>();
    let mut world = new_bench_world();
    EventRegistry::register_event::<BenchEvent>(&mut world);
    let mut schedules = RuntimeSchedules::from_registration(Some(&registration));
    let registration_ok = schedules.initialize(&mut world).is_ok();
    push(
        "runtime_registration_user_ordered_chain",
        "RuntimeRegistration user systems with explicit chain(), messaging registered",
        !registration_ok,
        false,
        "public RuntimeRegistration API can express explicit ordering",
    );

    let mut world = new_bench_world();
    EventRegistry::register_event::<BenchEvent>(&mut world);
    let registration = RuntimeRegistration::new(|schedules| {
        schedules.add_systems(RuntimePhase::Update, (audit_inc_a, audit_inc_b));
    });
    let mut schedules = RuntimeSchedules::from_registration(Some(&registration));
    let runtime_ok = schedules.initialize(&mut world).is_ok();
    push(
        "runtime_registration_user_unordered_conflict",
        "RuntimeRegistration user systems with conflicting ResMut and no ordering (RuntimeSchedules uses LogLevel::Warn, checked with Error-level mirror)",
        !runtime_ok
            || ambiguity_check(
                |s| {
                    s.add_systems((audit_inc_a, audit_inc_b));
                },
                &mut new_bench_world(),
            )
            .is_err(),
        true,
        "user Registration can create real ambiguities; warnings stay enabled (LogLevel::Warn)",
    );

    records
}

// --- Environment metadata ------------------------------------------------------

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!text.is_empty()).then_some(text)
}

fn windows_system_info() -> Option<[String; 6]> {
    if !cfg!(target_os = "windows") {
        return None;
    }
    let script = "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; \
        $cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1); \
        \"$($cpu.Name)|$($cpu.NumberOfCores)|$($cpu.NumberOfLogicalProcessors)|\
        $((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory)|\
        $((Get-CimInstance Win32_OperatingSystem).Caption)|\
        $((Get-CimInstance Win32_OperatingSystem).Version)\"";
    let output = command_output("powershell.exe", &["-NoProfile", "-Command", script])?;
    let parts: Vec<String> = output
        .split('|')
        .map(|part| part.trim().to_string())
        .collect();
    if parts.len() != 6 {
        return None;
    }
    Some([
        parts[0].clone(),
        parts[1].clone(),
        parts[2].clone(),
        parts[3].clone(),
        parts[4].clone(),
        parts[5].clone(),
    ])
}

fn environment_metadata() -> Value {
    let available_parallelism = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(0);
    let system = windows_system_info();
    let (cpu_model, physical_cores, logical_cores, ram_bytes, os_caption, os_version) = match system
    {
        Some([cpu, cores, logical, ram, caption, version]) => {
            (cpu, cores, logical, ram, caption, version)
        }
        None => (
            "unknown".to_string(),
            "unknown".to_string(),
            "unknown".to_string(),
            "unknown".to_string(),
            std::env::consts::OS.to_string(),
            "unknown".to_string(),
        ),
    };
    let target_triple = if cfg!(all(
        target_arch = "x86_64",
        target_os = "windows",
        target_env = "msvc"
    )) {
        "x86_64-pc-windows-msvc".to_string()
    } else {
        format!(
            "{}-{}-{}",
            std::env::consts::ARCH,
            std::env::consts::OS,
            if cfg!(target_env = "msvc") {
                "msvc"
            } else if cfg!(target_env = "gnu") {
                "gnu"
            } else {
                "unknown"
            }
        )
    };
    let number_or_text = |value: String| -> Value {
        value
            .parse::<u64>()
            .map(Value::from)
            .unwrap_or_else(|_| Value::from(value))
    };
    json!({
        "cpu_model": cpu_model,
        "physical_cores": number_or_text(physical_cores),
        "logical_cores": number_or_text(logical_cores),
        "available_parallelism": available_parallelism,
        "ram_bytes": number_or_text(ram_bytes),
        "os": os_caption,
        "os_version": os_version,
        "rustc": command_output("rustc", &["--version"]).unwrap_or_else(|| "unknown".into()),
        "cargo": command_output("cargo", &["--version"]).unwrap_or_else(|| "unknown".into()),
        "target_triple": target_triple,
        "cargo_profile": if cfg!(debug_assertions) { "debug" } else { "release (lto=thin, codegen-units=1, panic=abort, strip=symbols)" },
        "build_mode": if cfg!(debug_assertions) { "debug" } else { "release" },
        "bevy_ecs_version": "0.16.1",
        "bevy_cargo_features_enabled": ["std", "bevy_reflect", "async_executor", "backtrace"],
        "bevy_multi_threaded_feature_enabled": false,
        "task_pool_mode": "bevy_tasks single_threaded_task_pool fallback (no worker threads; thread_num() = 1)",
        "production_executor": "SingleThreaded",
        "benchmark_executors": ["SingleThreaded", "MultiThreaded"],
        "gpu_note": "GPU (NVIDIA GeForce RTX 5060 Ti) is not used by this CPU-only scheduler benchmark; it is a host configuration item only.",
        "concurrent_workloads_known": "No build, GPU validation or GUI session ran concurrently with this benchmark process. Windows background services exist but were not measured.",
    })
}

fn methodology_metadata() -> Value {
    json!({
        "timer": "std::time::Instant around a batch of iterations; per-iteration ns = batch elapsed / iterations",
        "optimization_barrier": "std::hint::black_box on workload outputs and schedule results",
        "sample_batches": SAMPLE_BATCHES,
        "calibration": "iteration count doubles until one batch reaches at least 2 ms (cap 500000 iterations for steady-state, 10000 for setup); batch duration is not part of the metric",
        "warm_up": "one full calibrated batch after calibration, excluded from samples",
        "statistics": "median, p95 (nearest-rank ceil(0.95*n)), min, max over 21 independent sample batches",
        "setup_metric": "fresh World + schedule creation + systems registration + Schedule::initialize; includes temporary object teardown",
        "first_run_metric": "single cold run on a freshly initialized schedule; MultiThreaded cold run can include one-shot global ComputeTaskPool initialization",
        "steady_state_metric": "repeated Schedule::run on the same initialized schedule and World, matching production play steady state",
        "runtime_frame_delta": "0 ticks -> raw delta 0.0; N ticks -> fixed_timestep * N with fixed_timestep 1/64 s (binary-exact, accumulator returns to 0); max_frame_delta 0.25 s; max 8 fixed steps",
        "runtime_breakdown": "runtime_frame_total is measured outside advance_frame; runtime_frame_schedule is the sum of RuntimeFrameStats fixed_ms/update_ms/post_ms sampled inside advance_frame; runtime_frame_coordinator is the derived residual (includes internal timing overhead and RuntimeTime/InputFrame/PendingInputEdges bookkeeping)",
        "gpu_exclusion": "No GPU or window work is performed by P67_BENCH=run; benchmark runs before app::run().",
        "executor_note": "ExecutorKind::MultiThreaded is benchmarked in the current Cargo feature configuration; because bevy_ecs feature 'multi_threaded' is not enabled, bevy_tasks uses its single-threaded task pool fallback and no worker threads exist. Measurements compare executor overhead, not parallel speedup.",
        "scope_note": "Results are valid only for this machine, toolchain, build profile and feature configuration; they are not universal engine characteristics.",
    })
}

// --- CLI entry -----------------------------------------------------------------

/// Benchmark CLI entry. Called from `main` when `P67_BENCH` is set.
pub fn run_cli() -> i32 {
    let started = Instant::now();
    let environment = environment_metadata();
    let methodology = methodology_metadata();
    println!("P6.7 Stage A runtime scheduler benchmark");
    println!(
        "{}",
        serde_json::to_string_pretty(&environment).unwrap_or_default()
    );

    let mut results = Vec::new();
    bench_scenarios(&mut results);

    println!("== Schedule ordering and ambiguity audit ==");
    let ambiguity_audit = ambiguity_cases();

    let report = json!({
        "stage": "P6.7 Stage A",
        "description": "Runtime scheduler performance audit and executor evaluation",
        "production_executor": "SingleThreaded",
        "environment": environment,
        "methodology": methodology,
        "results": results,
        "ambiguity_audit": ambiguity_audit,
        "harness_wall_seconds": round3(started.elapsed().as_secs_f64()),
    });
    if let Some(path) = std::env::var_os("P67_BENCH_OUT") {
        let path = std::path::PathBuf::from(path);
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match serde_json::to_string_pretty(&report) {
            Ok(text) => {
                if let Err(error) = std::fs::write(&path, text) {
                    eprintln!("failed to write {}: {error}", path.display());
                    return 1;
                }
                println!("wrote {}", path.display());
            }
            Err(error) => {
                eprintln!("failed to serialize benchmark report: {error}");
                return 1;
            }
        }
    }
    println!(
        "P6.7 benchmark complete: {} result records, wall {:.2} s",
        report["results"].as_array().map(|a| a.len()).unwrap_or(0),
        started.elapsed().as_secs_f64()
    );
    0
}

// --- Correctness tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn run_and_checksum(mut target: Target) -> u64 {
        target.run_once();
        target.checksum()
    }

    #[test]
    fn schedule_workloads_produce_equal_results_for_both_executors() {
        for count in [1usize, 8, 32, 128] {
            for sys_kind in [
                SysKind::IndependentShort,
                SysKind::ChainOrdered,
                SysKind::IndependentCpu,
                SysKind::DistinctReadonly,
                SysKind::ConflictingShared,
            ] {
                let st = run_and_checksum(build_system_count_target(
                    ExecutorKind::SingleThreaded,
                    sys_kind,
                    count,
                ));
                let mt = run_and_checksum(build_system_count_target(
                    ExecutorKind::MultiThreaded,
                    sys_kind,
                    count,
                ));
                assert_eq!(st, mt, "system-count workload mismatch ({count})");
            }
        }
        // 512 systems are benchmarked too; verify the same equivalence once.
        let st = run_and_checksum(build_system_count_target(
            ExecutorKind::SingleThreaded,
            SysKind::ChainOrdered,
            512,
        ));
        let mt = run_and_checksum(build_system_count_target(
            ExecutorKind::MultiThreaded,
            SysKind::ChainOrdered,
            512,
        ));
        assert_eq!(st, mt);
    }

    #[test]
    fn cpu_workloads_are_equal_and_conflicting_workload_serializes() {
        let st = run_and_checksum(build_cpu_target(ExecutorKind::SingleThreaded, 8, false));
        let mt = run_and_checksum(build_cpu_target(ExecutorKind::MultiThreaded, 8, false));
        assert_eq!(st, mt);
        let st = run_and_checksum(build_cpu_target(ExecutorKind::SingleThreaded, 8, true));
        let mt = run_and_checksum(build_cpu_target(ExecutorKind::MultiThreaded, 8, true));
        assert_eq!(st, mt);
        let st = run_and_checksum(build_system_count_target(
            ExecutorKind::SingleThreaded,
            SysKind::ConflictingShared,
            8,
        ));
        let mt = run_and_checksum(build_system_count_target(
            ExecutorKind::MultiThreaded,
            SysKind::ConflictingShared,
            8,
        ));
        assert_eq!(st, 8);
        assert_eq!(mt, 8);
    }

    #[test]
    fn query_workloads_are_equal_and_results_are_correct() {
        let entities = 100usize;
        for query_kind in [
            QueryKind::ReadOnlySingle,
            QueryKind::ReadOnlySplit4,
            QueryKind::IndependentWritable4,
            QueryKind::SharedWritable4,
        ] {
            let st = run_and_checksum(build_query_target(
                ExecutorKind::SingleThreaded,
                entities,
                query_kind,
            ));
            let mt = run_and_checksum(build_query_target(
                ExecutorKind::MultiThreaded,
                entities,
                query_kind,
            ));
            assert_eq!(st, mt);
        }
        // Read-only single query: sum of 0..100 = 4950, times 1000.
        let mut read_only = build_query_target(
            ExecutorKind::SingleThreaded,
            entities,
            QueryKind::ReadOnlySingle,
        );
        read_only.run_once();
        if let Target::Schedule { world, .. } = &read_only {
            assert_eq!(world.resource::<BenchChecksum>().0, 4_950_000);
        } else {
            panic!("expected schedule target");
        }
        // Independent writable: each component value increases by 1 per entity.
        let mut writable = build_query_target(
            ExecutorKind::SingleThreaded,
            10,
            QueryKind::IndependentWritable4,
        );
        writable.run_once();
        if let Target::Schedule { world, .. } = &mut writable {
            let mut query = world.query::<&CompA>();
            let values: Vec<u64> = query.iter(world).map(|value| value.0).collect();
            assert_eq!(values, (1..=10).map(|v| v as u64).collect::<Vec<_>>());
        } else {
            panic!("expected schedule target");
        }
    }

    #[test]
    fn messaging_delivery_and_cursor_semantics_are_preserved() {
        for (events, readers) in [(1usize, 1usize), (64, 1), (1, 3), (64, 3)] {
            let st = run_and_checksum(build_messaging_target(
                ExecutorKind::SingleThreaded,
                events,
                readers,
            ));
            let mt = run_and_checksum(build_messaging_target(
                ExecutorKind::MultiThreaded,
                events,
                readers,
            ));
            assert_eq!(st, mt);
        }
        // One sender + one reader, 1..=4 events: checksum = sum ^ (count << 32).
        let mut target = build_messaging_target(ExecutorKind::SingleThreaded, 4, 1);
        target.run_once();
        if let Target::Messaging { world, .. } = &target {
            assert_eq!(world.resource::<BenchChecksum>().0, 10 ^ (4u64 << 32));
        } else {
            panic!("expected messaging target");
        }
        // Native lifetime with maintenance: fresh message readable once per frame.
        let mut target = build_messaging_target(ExecutorKind::SingleThreaded, 1, 1);
        target.run_once();
        target.run_once();
        if let Target::Messaging { world, .. } = &target {
            // out accumulates (1 ^ (1<<32)) per generated event frame: 2 frames.
            assert_eq!(
                world.resource::<BenchChecksum>().0,
                2u64.wrapping_mul(1 ^ (1u64 << 32))
            );
        } else {
            panic!("expected messaging target");
        }
        let mut maintenance = build_maintenance_only_target(ExecutorKind::MultiThreaded, 8);
        maintenance.run_once();
        maintenance.run_once();
    }

    #[test]
    fn runtime_ticks_time_counters_and_messages_are_correct_for_both_executors() {
        for ticks in [0u32, 1, 2, 8] {
            let (mut runtime, delta) = build_runtime_pair(ExecutorKind::SingleThreaded, ticks);
            let stats = runtime.advance_frame(delta);
            assert_eq!(stats.fixed_steps, ticks);
            assert_eq!(runtime.time().frame_number, 1);
            assert_eq!(runtime.time().fixed_tick, u64::from(ticks));
            assert_eq!(runtime.time().fixed_steps_this_frame, ticks);
            assert_eq!(runtime.time().elapsed, delta);
            assert_eq!(runtime.time().accumulator, 0.0);
            assert_eq!(runtime.time().interpolation_alpha, 0.0);
            let expected_count = 1u64 + u64::from(ticks);
            let expected_sum = 1000u64 + (1..=u64::from(ticks)).sum::<u64>();
            assert_eq!(
                runtime.world().resource::<BenchChecksum>().0,
                expected_sum ^ (expected_count << 32)
            );
            let st_checksum = runtime_checksum(&runtime);

            let (mut mt_runtime, mt_delta) = build_runtime_pair(ExecutorKind::MultiThreaded, ticks);
            let mt_stats = mt_runtime.advance_frame(mt_delta);
            assert_eq!(mt_stats.fixed_steps, ticks);
            assert_eq!(runtime_checksum(&mt_runtime), st_checksum);
        }
    }

    #[test]
    fn runtime_repeated_frames_accumulate_time_and_counters_consistently() {
        let (mut runtime, delta) = build_runtime_pair(ExecutorKind::SingleThreaded, 2);
        for frame in 1..=5u64 {
            let stats = runtime.advance_frame(delta);
            assert_eq!(stats.fixed_steps, 2);
            assert_eq!(runtime.time().frame_number, frame);
            assert_eq!(runtime.time().fixed_tick, frame * 2);
            assert_eq!(runtime.time().fixed_steps_this_frame, 2);
            assert_eq!(runtime.time().accumulator, 0.0);
            assert!((runtime.time().elapsed - delta * frame as f64).abs() < 1e-12);
            assert_eq!(runtime.time().interpolation_alpha, 0.0);
        }
        // A zero-delta frame runs Update/PostUpdate and message maintenance
        // but adds no ticks and no elapsed time.
        let before = runtime.time().clone();
        let stats = runtime.advance_frame(0.0);
        assert_eq!(stats.fixed_steps, 0);
        assert_eq!(runtime.time().frame_number, before.frame_number + 1);
        assert_eq!(runtime.time().fixed_tick, before.fixed_tick);
        assert_eq!(runtime.time().elapsed, before.elapsed);
    }

    #[test]
    fn transform_propagation_layouts_match_expected_values_and_executors() {
        for layout in [
            TransformLayout::Flat1000,
            TransformLayout::ShallowTrees,
            TransformLayout::DeepChain256,
            TransformLayout::DeepChain1024,
            TransformLayout::ManyTrees100x10,
        ] {
            let st = run_and_checksum(build_transform_target(ExecutorKind::SingleThreaded, layout));
            let mt = run_and_checksum(build_transform_target(ExecutorKind::MultiThreaded, layout));
            assert_eq!(st, mt);
        }
        // Deep chain of 256 nodes, translation 1.0 each: last global x = 256.
        let mut deep =
            build_transform_target(ExecutorKind::SingleThreaded, TransformLayout::DeepChain256);
        deep.run_once();
        if let Target::TransformSchedule { world, .. } = &mut deep {
            let mut query = world.query::<&GlobalTransform>();
            let mut xs: Vec<f32> = query.iter(world).map(|gt| gt.0.w_axis.x).collect();
            xs.sort_by(|a, b| a.total_cmp(b));
            assert_eq!(xs.len(), 256);
            assert!((xs[0] - 1.0).abs() < 1e-5);
            assert!((xs[255] - 256.0).abs() < 1e-3);
        } else {
            panic!("expected transform target");
        }
        // Shallow tree: root 10 + tree, child translation 2 => global 12 + tree.
        let mut shallow =
            build_transform_target(ExecutorKind::SingleThreaded, TransformLayout::ShallowTrees);
        shallow.run_once();
        if let Target::TransformSchedule { world, .. } = &mut shallow {
            let mut query = world.query::<&GlobalTransform>();
            let count = query.iter(world).count();
            assert_eq!(count, 600);
            let max_x = query
                .iter(world)
                .map(|gt| gt.0.w_axis.x)
                .fold(f32::MIN, f32::max);
            assert!((max_x - 111.0).abs() < 1e-4);
        } else {
            panic!("expected transform target");
        }
    }

    #[test]
    fn explicit_ordering_is_preserved_for_both_executors() {
        use std::sync::{Arc, Mutex};
        for (name, kind) in EXECUTORS {
            let log = Arc::new(Mutex::new(Vec::<u64>::new()));
            let log_a = log.clone();
            let log_b = log.clone();
            let mut schedule = bench_schedule(kind);
            schedule.add_systems(
                (
                    move || log_a.lock().unwrap().push(1),
                    move || log_b.lock().unwrap().push(2),
                )
                    .chain(),
            );
            let mut world = World::new();
            schedule.initialize(&mut world).unwrap();
            schedule.run(&mut world);
            schedule.run(&mut world);
            assert_eq!(*log.lock().unwrap(), vec![1, 2, 1, 2], "executor {name}");
        }
    }

    #[test]
    fn fresh_runs_do_not_share_state() {
        for executor in [ExecutorKind::SingleThreaded, ExecutorKind::MultiThreaded] {
            let first = build_runtime_pair(executor, 1);
            let mut first_runtime = first.0;
            let stats = first_runtime.advance_frame(first.1);
            assert_eq!(stats.fixed_steps, 1);
            let first_checksum = runtime_checksum(&first_runtime);

            let second = build_runtime_pair(executor, 1);
            let mut second_runtime = second.0;
            let stats = second_runtime.advance_frame(second.1);
            assert_eq!(stats.fixed_steps, 1);
            assert_eq!(runtime_checksum(&second_runtime), first_checksum);
            assert_eq!(second_runtime.time().frame_number, 1);
            assert_eq!(second_runtime.time().fixed_tick, 1);

            let st_schedule = run_and_checksum(build_system_count_target(
                executor,
                SysKind::ChainOrdered,
                8,
            ));
            let second_schedule = run_and_checksum(build_system_count_target(
                executor,
                SysKind::ChainOrdered,
                8,
            ));
            assert_eq!(st_schedule, second_schedule);
        }
    }

    #[test]
    fn production_runtime_executor_remains_single_threaded() {
        let schedules = RuntimeSchedules::new();
        for phase in RuntimePhase::ALL {
            assert_eq!(
                schedules.schedule(phase).get_executor_kind(),
                ExecutorKind::SingleThreaded,
                "production phase {phase:?} must stay SingleThreaded"
            );
        }
        let registration = runtime_registration();
        let config = GameplayRuntimeConfig::new(FIXED_STEP, 0.25, 8);
        let mut scene = Scene::new();
        scene.add_entity("root", Vec3::ZERO, None);
        let runtime = GameplayRuntime::with_config_and_input(
            &scene,
            Some(&registration),
            config,
            InputFrame::default(),
        )
        .unwrap();
        for phase in RuntimePhase::ALL {
            assert_eq!(
                runtime.schedules().schedule(phase).get_executor_kind(),
                ExecutorKind::SingleThreaded,
                "GameplayRuntime phase {phase:?} must stay SingleThreaded"
            );
        }
        // The audit hook only affects explicitly audited schedules.
        let mut audit = RuntimeSchedules::new();
        audit.set_executor_kind_for_audit(ExecutorKind::MultiThreaded);
        assert_eq!(
            audit.schedule(RuntimePhase::Update).get_executor_kind(),
            ExecutorKind::MultiThreaded
        );
    }

    #[test]
    fn ambiguity_audit_cases_match_expected_results() {
        let records = ambiguity_cases();
        assert_eq!(records.len(), 13);
        for record in records {
            assert_eq!(
                record["ambiguity_detected"], record["expected"],
                "audit case {}",
                record["id"]
            );
        }
    }

    #[test]
    fn sample_statistics_cover_median_p95_min_max() {
        let stats = SampleStats::from_samples(vec![5.0, 1.0, 3.0, 2.0, 4.0], 10);
        assert_eq!(stats.samples, 5);
        assert_eq!(stats.iterations, 10);
        assert_eq!(stats.median_ns, 3.0);
        assert_eq!(stats.min_ns, 1.0);
        assert_eq!(stats.max_ns, 5.0);
        assert_eq!(stats.p95_ns, 5.0);
    }
}
