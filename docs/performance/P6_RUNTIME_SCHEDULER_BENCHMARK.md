# P6.7 Runtime Scheduler Benchmark — P6.2–P6.6 Gameplay Runtime

Stage: **P6.7 Stage A** (performance audit and executor evaluation)
Date: 2026-01-02
Worktree: `C:\Users\maksa\Desktop\Projects\ENGINE\engine-p62-worktree`
Branch: `feature/p62-gameplay-scheduler`
HEAD: `4697bd9d806b3f49e9a3bd990ea7e1b961444251`

This document separates **measured facts** from **architectural conclusions**,
**assumptions** and **recommendations**. All numbers come from the
machine-readable baseline
`docs/performance/baselines/p6.7-runtime-scheduler.json` (356 result records,
56 workloads, 25.756 s harness wall time) produced by the release binary with
`P67_BENCH=run`. Results apply only to this machine, toolchain, build profile
and Cargo feature configuration.

## 1. Key finding: current executor configuration has no worker threads

The project depends on `bevy_ecs = "0.16"` with default Cargo features:
`std`, `bevy_reflect`, `async_executor`, `backtrace`. The `bevy_ecs`
`multi_threaded` feature is **not enabled**. In this configuration `bevy_tasks`
selects its `single_threaded_task_pool` module: `TaskPool` is an empty struct,
`thread_num()` is 1, and `scope_with_executor` drives all spawned futures on
the calling thread. `ExecutorKind::MultiThreaded` still exists (it is gated on
`feature = "std"`), so the real `MultiThreadedExecutor` code runs, but with no
worker threads. This was confirmed by reading the pinned `bevy_ecs 0.16.1` /
`bevy_tasks 0.16.1` sources and by the measured overhead below.

Minimal configuration required for real parallel MultiThreaded execution
(evaluated, **not added** in P6.7):
`bevy_ecs = { version = "0.16", features = ["multi_threaded"] }`. That enables
`bevy_tasks/multi_threaded` (adds `async-channel`, `concurrent-queue`; and
`bevy_ecs` adds `arrayvec`). `MultiThreadedExecutor::run` initializes the
global `ComputeTaskPool` lazily with `TaskPool::default()`, so no additional
project setup code is strictly required for a benchmark build, but the feature
change alters the dependency graph and every `Schedule` default executor, and
must be a separate approved step.

## 2. Methodology

- Harness: `src/p67_bench.rs`, started from `main` only when `P67_BENCH` is set.
  It runs before `app::run()`, performs no window/GPU work, and creates separate
  native `Schedule`s plus crate-private audit runtime instances with another
  executor kind. Production `GameplayRuntime` stays on `SingleThreaded`.
- Metric: `std::time::Instant` around a batch of iterations; per-iteration
  value = batch elapsed / iterations. `std::hint::black_box` on outputs.
- Warm-up: one calibrated batch excluded from samples.
- Samples: 21 independent sample batches per workload/metric/executor. Iteration
  count doubles during calibration until one batch takes at least 2 ms (cap:
  500,000 steady-state iterations, 10,000 setup iterations). Iteration counts
  are recorded per workload.
- Statistics: median, p95 (nearest-rank `ceil(0.95*n)`), min, max.
- Setup metric: fresh `World` + schedule creation + system registration +
  `Schedule::initialize`; includes temporary teardown. Steady-state metric:
  repeated `Schedule::run` on the same initialized schedule and World.
- First-run metric: one cold run on a freshly initialized schedule.
- Results were validated in-process: a fresh target per executor is run once
  and its checksum (resources, components, query results, message counts,
  runtime counters, global transforms) must match between executors before
  timing. The same checks exist as deterministic unit tests in
  `p67_bench::tests`.
- No `sleep`, random data, GPU work, or performance assertion in unit tests.
- Runtime frame loop uses `GameplayRuntimeConfig` with fixed step 1/64 s
  (binary-exact so the accumulator returns to 0 each frame), max frame delta
  0.25 s, max 8 fixed steps. 0 ticks = raw delta 0.0; N ticks = fixed step * N.
- Runtime breakdown: total is measured outside `advance_frame`; schedule time is
  the sum of `RuntimeFrameStats.fixed_ms + update_ms + post_ms` sampled inside
  `advance_frame`; coordinator is the derived residual (`total - schedule`),
  including internal timer overhead and `RuntimeTime` / `InputFrame` /
  `PendingInputEdges` bookkeeping.
- No build, GPU validation or GUI session ran concurrently with the benchmark
  run. Windows background services exist; their CPU load was not measured.

## 3. Environment

- available_parallelism: 12
- benchmark_executors: ['SingleThreaded', 'MultiThreaded']
- bevy_cargo_features_enabled: ['std', 'bevy_reflect', 'async_executor', 'backtrace']
- bevy_ecs_version: 0.16.1
- bevy_multi_threaded_feature_enabled: False
- build_mode: release
- cargo: cargo 1.97.1 (c980f4866 2026-06-30)
- cargo_profile: release (lto=thin, codegen-units=1, panic=abort, strip=symbols)
- concurrent_workloads_known: No build, GPU validation or GUI session ran concurrently with this benchmark process. Windows background services exist but were not measured.
- cpu_model: AMD Ryzen 5 5600X 6-Core Processor
- gpu_note: GPU (NVIDIA GeForce RTX 5060 Ti) is not used by this CPU-only scheduler benchmark; it is a host configuration item only.
- logical_cores: 12
- os: Майкрософт Windows 10 Pro
- os_version: 10.0.19045
- physical_cores: 6
- production_executor: SingleThreaded
- ram_bytes: 34269831168
- rustc: rustc 1.97.1 (8bab26f4f 2026-07-14)
- target_triple: x86_64-pc-windows-msvc
- task_pool_mode: bevy_tasks single_threaded_task_pool fallback (no worker threads; thread_num() = 1)
- records: 356, workloads: 56, wall_s: 25.756

## 4. Workloads

- **A — Empty schedule**: `Schedule::new` with no systems; construction, cold
  first run, steady-state run.
- **B — System count**: 1, 8, 32, 128, 512 systems in five kinds:
  independent short no-access, explicitly chained ordered (`chain()` /
  `after`), independent small CPU (Local LCG loop), distinct read-only
  resources (`Res<R0..R3>`), conflicting shared resource (`ResMut<SharedCounter>`).
- **C — CPU workload**: 8 systems, each with a Local 2048-element f64 array and
  deterministic `sin`/`cos` arithmetic; independent variant and conflicting
  variant (all systems also write one shared `ResMut<SharedCounter>` after the
  compute loop).
- **D — ECS queries**: 100 / 1,000 / 10,000 entities with
  `Pos, Vel, Health, CompA..D`; read-only single system, four read-only split
  systems with distinct result resources, four independent writable systems on
  disjoint components, two systems with read query plus shared writable
  resource.
- **E — Messaging**: native `Event`/`Events<T>` with `EventRegistry` and the
  production `MessageMaintenance` schedule; sender + 1 reader (1, 64, 1024
  events/frame), sender + 3 independent readers (1, 64 events/frame, readers
  share `ReaderSet`, sender in `SenderSet` ordered by set chain), and isolated
  maintenance schedule with 1 and 8 registered event types.
- **F — Runtime frame loop**: production `GameplayRuntime` path with Startup
  sender, FixedUpdate sender, Update reader, PostUpdate system explicitly in
  `PostTransformSet`, one registered message type, Input resources, built-in
  transform propagation; 0, 1, 2, 8 fixed ticks per frame; both executor kinds
  through the crate-private audit constructor.
- **G — Transform propagation**: the real `crate::transform::propagate_transforms`
  system in a native schedule: flat 1000 roots, 100 shallow trees (root + 5
  children = 600), deep chains 256 and 1024, 100 trees of depth 10 (1000).

## 5. Measured results — steady-state (SingleThreaded vs MultiThreaded)

Full records with all metrics are in the JSON baseline. Units are nanoseconds per
iteration (one schedule run; for messaging one maintenance run + one schedule
run; for maintenance-only one maintenance run; for transform one schedule run).

| Sc | Workload | ST median | ST p95 | ST min | ST max | MT median | MT p95 | MT min | MT max | MT vs ST | it ST/MT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | empty_schedule | 9.3 | 9.4 | 9.3 | 9.5 | 7.2 | 7.3 | 7.2 | 7.7 | -23.1% | 262144/500000 |
| B | independent_short_1_systems | 26.7 | 27.0 | 26.5 | 27.1 | 471.1 | 476.7 | 469.6 | 477.7 | +1663.2% | 131072/8192 |
| B | ordered_chain_1_systems | 27.2 | 28.4 | 26.6 | 28.5 | 475.2 | 479.3 | 473.9 | 479.9 | +1648.3% | 131072/8192 |
| B | independent_cpu_small_1_systems | 33.9 | 34.3 | 33.7 | 34.4 | 477.5 | 481.1 | 464.6 | 482.1 | +1306.8% | 65536/8192 |
| B | distinct_readonly_resources_1_systems | 28.2 | 28.3 | 27.8 | 28.3 | 464.1 | 466.2 | 462.5 | 467.1 | +1547.9% | 131072/8192 |
| B | conflicting_shared_resource_1_systems | 29.4 | 45.0 | 28.6 | 45.3 | 485.1 | 488.3 | 484.0 | 488.5 | +1548.2% | 131072/8192 |
| B | independent_short_8_systems | 115.4 | 116.5 | 115.3 | 117.0 | 2240.5 | 2344.9 | 2215.1 | 2362.5 | +1842.0% | 32768/1024 |
| B | ordered_chain_8_systems | 153.9 | 157.3 | 148.4 | 161.4 | 2071.2 | 2115.9 | 2061.3 | 2119.9 | +1246.1% | 16384/1024 |
| B | independent_cpu_small_8_systems | 170.9 | 173.4 | 160.8 | 174.1 | 2263.8 | 2328.7 | 2259.7 | 2350.3 | +1224.5% | 16384/1024 |
| B | distinct_readonly_resources_8_systems | 191.9 | 203.0 | 182.9 | 208.3 | 2389.3 | 2407.4 | 2380.7 | 2468.2 | +1145.2% | 16384/1024 |
| B | conflicting_shared_resource_8_systems | 127.6 | 128.7 | 127.4 | 128.9 | 2706.7 | 2728.2 | 2697.5 | 2738.1 | +2020.6% | 16384/1024 |
| B | independent_short_32_systems | 431.0 | 432.4 | 430.7 | 434.6 | 11594.9 | 11744.9 | 11577.3 | 11934.8 | +2590.4% | 8192/256 |
| B | ordered_chain_32_systems | 798.7 | 803.7 | 786.5 | 824.8 | 8102.0 | 8253.1 | 8029.3 | 8699.6 | +914.4% | 4096/256 |
| B | independent_cpu_small_32_systems | 625.4 | 632.5 | 620.3 | 633.1 | 12144.9 | 12535.5 | 12135.9 | 12607.0 | +1841.9% | 4096/256 |
| B | distinct_readonly_resources_32_systems | 1007.3 | 1032.8 | 978.6 | 1036.4 | 12359.8 | 22460.2 | 12289.1 | 22479.7 | +1127.0% | 2048/256 |
| B | conflicting_shared_resource_32_systems | 480.9 | 591.6 | 475.1 | 811.8 | 15167.6 | 15452.0 | 15132.8 | 16771.9 | +3053.9% | 8192/256 |
| B | independent_short_128_systems | 1719.5 | 1725.9 | 1674.1 | 1726.0 | 99100.0 | 101893.8 | 98762.5 | 105143.8 | +5663.2% | 2048/32 |
| B | ordered_chain_128_systems | 3709.9 | 3745.8 | 3622.9 | 3747.4 | 29816.4 | 30114.8 | 29750.0 | 30166.4 | +703.7% | 1024/128 |
| B | independent_cpu_small_128_systems | 2304.1 | 2315.9 | 2281.1 | 2318.5 | 101384.4 | 101831.2 | 101296.9 | 103684.4 | +4300.2% | 1024/32 |
| B | distinct_readonly_resources_128_systems | 4310.9 | 4363.5 | 4273.4 | 4364.1 | 105803.1 | 110175.0 | 105462.5 | 113840.6 | +2354.3% | 512/32 |
| B | conflicting_shared_resource_128_systems | 1844.8 | 1857.4 | 1837.8 | 1858.5 | 155756.2 | 157312.5 | 155375.0 | 157675.0 | +8343.1% | 2048/16 |
| B | independent_short_512_systems | 6833.0 | 7174.0 | 6801.0 | 7186.9 | 1227050.0 | 1243450.0 | 1224500.0 | 1251000.0 | +17857.7% | 512/2 |
| B | ordered_chain_512_systems | 15957.0 | 16098.4 | 15867.2 | 16109.4 | 121831.2 | 122375.0 | 120540.6 | 122590.6 | +663.5% | 128/32 |
| B | independent_cpu_small_512_systems | 9366.4 | 9438.3 | 9356.2 | 9466.8 | 1231800.0 | 1245050.0 | 1230350.0 | 1246400.0 | +13051.3% | 256/2 |
| B | distinct_readonly_resources_512_systems | 17596.9 | 17907.0 | 17546.1 | 17926.6 | 1280400.0 | 1588450.0 | 1268500.0 | 1949500.0 | +7176.3% | 128/2 |
| B | conflicting_shared_resource_512_systems | 8043.4 | 8135.2 | 7940.6 | 8182.0 | 2139200.0 | 2157700.0 | 2133700.0 | 2288300.0 | +26495.9% | 256/1 |
| C | cpu_independent_8_systems | 235756.2 | 274175.0 | 234012.5 | 315243.8 | 238531.2 | 245087.5 | 236962.5 | 245175.0 | +1.2% | 16/16 |
| C | cpu_conflicting_shared_resource_8_systems | 234306.2 | 239968.8 | 233231.2 | 242006.2 | 238781.2 | 248000.0 | 236681.2 | 271331.2 | +1.9% | 16/16 |
| D | query_read_only_single_100_entities | 105.0 | 106.1 | 104.3 | 106.2 | 576.4 | 606.9 | 572.1 | 668.8 | +448.7% | 32768/4096 |
| D | query_read_only_split4_100_entities | 411.1 | 413.8 | 400.5 | 415.2 | 1556.8 | 1574.3 | 1554.1 | 1575.4 | +278.7% | 8192/2048 |
| D | query_independent_writable4_100_entities | 305.4 | 308.7 | 302.1 | 311.8 | 1412.2 | 1419.3 | 1407.8 | 1447.0 | +362.3% | 8192/2048 |
| D | query_shared_writable_100_entities | 197.2 | 200.9 | 195.1 | 204.2 | 883.2 | 1742.4 | 868.7 | 1746.6 | +347.8% | 16384/4096 |
| D | query_read_only_single_1000_entities | 750.5 | 756.8 | 749.1 | 758.4 | 1225.8 | 1483.2 | 1212.6 | 1595.0 | +63.3% | 4096/2048 |
| D | query_read_only_split4_1000_entities | 2993.0 | 3053.2 | 2981.2 | 3127.4 | 4138.7 | 4171.5 | 4119.9 | 4318.4 | +38.3% | 1024/512 |
| D | query_independent_writable4_1000_entities | 2121.3 | 2138.2 | 2115.4 | 2250.9 | 3268.9 | 3299.7 | 3245.2 | 3303.6 | +54.1% | 1024/1024 |
| D | query_shared_writable_1000_entities | 1491.3 | 1537.1 | 1483.7 | 1611.2 | 2195.0 | 2398.9 | 2184.0 | 2436.3 | +47.2% | 2048/1024 |
| D | query_read_only_single_10000_entities | 7227.3 | 8993.0 | 7205.5 | 11392.4 | 7966.0 | 11668.4 | 7716.0 | 12718.0 | +10.2% | 512/256 |
| D | query_read_only_split4_10000_entities | 29117.2 | 30745.3 | 28854.7 | 34907.8 | 30586.7 | 32835.9 | 30073.4 | 32994.5 | +5.0% | 64/128 |
| D | query_independent_writable4_10000_entities | 21328.1 | 25482.0 | 20522.7 | 26646.9 | 22428.1 | 27503.9 | 21878.9 | 28334.4 | +5.2% | 128/128 |
| D | query_shared_writable_10000_entities | 14518.0 | 15377.7 | 14398.0 | 16036.3 | 15860.2 | 23982.0 | 15243.0 | 24737.5 | +9.2% | 256/128 |
| E | msg_sender_1_reader_1_event | 114.7 | 193.0 | 111.5 | 450.0 | 1273.5 | 1525.0 | 1261.9 | 1594.5 | +1010.1% | 16384/2048 |
| E | msg_sender_1_reader_64_events | 264.7 | 277.6 | 257.8 | 280.1 | 1422.5 | 1678.9 | 1385.3 | 1828.3 | +437.5% | 8192/2048 |
| E | msg_sender_1_reader_1024_events | 1940.7 | 2306.0 | 1858.9 | 2665.0 | 3196.8 | 3414.8 | 3075.4 | 3534.1 | +64.7% | 2048/1024 |
| E | msg_sender_3_readers_1_event | 160.5 | 165.7 | 154.1 | 174.7 | 1767.6 | 1795.7 | 1736.1 | 1817.6 | +1001.4% | 16384/2048 |
| E | msg_sender_3_readers_64_events | 472.0 | 507.6 | 458.1 | 534.7 | 2059.3 | 2072.2 | 2037.5 | 2173.0 | +336.3% | 8192/1024 |
| E | maintenance_only_1_type | 56.2 | 56.4 | 56.1 | 56.8 | 488.0 | 574.6 | 481.3 | 581.0 | +768.0% | 65536/8192 |
| E | maintenance_only_8_types | 71.9 | 83.7 | 71.4 | 84.2 | 500.7 | 502.6 | 497.9 | 504.3 | +595.9% | 32768/4096 |
| G | transform_flat_1000 | 457800.0 | 459875.0 | 440875.0 | 462425.0 | 441725.0 | 445200.0 | 440575.0 | 446025.0 | -3.5% | 8/8 |
| G | transform_shallow_trees_600 | 670425.0 | 672875.0 | 590950.0 | 678900.0 | 589625.0 | 598200.0 | 588050.0 | 598875.0 | -12.1% | 4/4 |
| G | transform_deep_chain_256 | 219793.8 | 225962.5 | 219250.0 | 237643.8 | 218012.5 | 223168.8 | 217075.0 | 241100.0 | -0.8% | 16/16 |
| G | transform_deep_chain_1024 | 1544700.0 | 1637650.0 | 1542000.0 | 1693200.0 | 1535350.0 | 1687900.0 | 1531300.0 | 1689800.0 | -0.6% | 2/2 |
| G | transform_many_trees_100x10 | 1531350.0 | 1542600.0 | 1387300.0 | 1586750.0 | 1523800.0 | 1538850.0 | 1511950.0 | 1548900.0 | -0.5% | 2/2 |

## 6. Measured results — Runtime frame loop (scenario F)

Nanoseconds per frame. `Schedule` is the in-frame sum of fixed/update/post
phase timings; `Coordinator` is the derived residual; `Build` is fresh
`GameplayRuntime` construction (World + schedules + initialize + Startup +
initial PostUpdate + drop).

| Workload | Executor | Total median | Total p95 | Total min | Total max | Schedule median | Schedule p95 | Coordinator median | Coordinator p95 | Build median | First frame | iters |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| runtime_frame_0_fixed_ticks | SingleThreaded | 2376.3 | 2409.7 | 2366.8 | 2435.4 | 2184.7 | 2219.3 | 190.7 | 197.3 | 55990.6 | 3900.0 | 1024 |
| runtime_frame_0_fixed_ticks | MultiThreaded | 4312.3 | 5110.2 | 4285.4 | 5204.1 | 3624.7 | 4330.8 | 693.6 | 786.6 | 63317.2 | 6300.0 | 512 |
| runtime_frame_1_fixed_ticks | SingleThreaded | 2564.7 | 2975.5 | 2553.8 | 3301.8 | 2359.9 | 2728.3 | 206.7 | 247.2 | 58428.1 | 4500.0 | 1024 |
| runtime_frame_1_fixed_ticks | MultiThreaded | 4916.4 | 5163.5 | 4892.8 | 5541.0 | 4217.7 | 4441.4 | 702.2 | 722.0 | 62254.7 | 7300.0 | 512 |
| runtime_frame_2_fixed_ticks | SingleThreaded | 2666.2 | 2706.8 | 2660.7 | 2734.1 | 2461.4 | 2498.9 | 206.0 | 208.6 | 55442.2 | 4400.0 | 1024 |
| runtime_frame_2_fixed_ticks | MultiThreaded | 5554.1 | 5624.2 | 5429.5 | 6497.3 | 4850.9 | 4920.1 | 702.1 | 715.7 | 61573.4 | 8400.0 | 512 |
| runtime_frame_8_fixed_ticks | SingleThreaded | 3170.9 | 3213.2 | 3075.8 | 3280.5 | 2961.1 | 3002.7 | 203.6 | 211.5 | 54465.6 | 5000.0 | 1024 |
| runtime_frame_8_fixed_ticks | MultiThreaded | 9042.6 | 9343.8 | 8835.2 | 9537.1 | 8345.0 | 8592.7 | 701.4 | 732.3 | 61689.1 | 12300.0 | 256 |

Runtime total median differences (MultiThreaded vs SingleThreaded):
- runtime_frame_0_fixed_ticks: total ST=2376.3 MT=4312.3 (+81.5%)
- runtime_frame_1_fixed_ticks: total ST=2564.7 MT=4916.4 (+91.7%)
- runtime_frame_2_fixed_ticks: total ST=2666.2 MT=5554.1 (+108.3%)
- runtime_frame_8_fixed_ticks: total ST=3170.9 MT=9042.6 (+185.2%)

## 7. Measured results — setup vs steady-state, first run, cold start

Setup includes fresh World + schedule creation + system registration +
`Schedule::initialize` (and temporary teardown). `First` is one cold run on a
freshly initialized schedule. For scenario F the columns are `runtime_build`
(setup) and `runtime_first_frame` (first frame).

| Sc | Workload | ST setup med | MT setup med | MT vs ST setup | ST first | MT first |
|---|---|---:|---:|---:|---:|---:|
| A | empty_schedule | 2744.0 | 2836.8 | +3.4% | 300.0 | 400.0 |
| B | independent_short_1_systems | 8639.5 | 9074.2 | +5.0% | 500.0 | 2500.0 |
| B | ordered_chain_1_systems | 8568.4 | 9296.5 | +8.5% | 400.0 | 2600.0 |
| B | independent_cpu_small_1_systems | 8159.4 | 8558.6 | +4.9% | 400.0 | 2400.0 |
| B | distinct_readonly_resources_1_systems | 8560.5 | 9555.1 | +11.6% | 400.0 | 2900.0 |
| B | conflicting_shared_resource_1_systems | 8574.2 | 9330.1 | +8.8% | 400.0 | 2800.0 |
| B | independent_short_8_systems | 20675.0 | 22181.2 | +7.3% | 600.0 | 4900.0 |
| B | ordered_chain_8_systems | 41468.8 | 42973.4 | +3.6% | 800.0 | 5700.0 |
| B | independent_cpu_small_8_systems | 20933.6 | 22510.2 | +7.5% | 600.0 | 4700.0 |
| B | distinct_readonly_resources_8_systems | 27795.3 | 29028.1 | +4.4% | 700.0 | 6500.0 |
| B | conflicting_shared_resource_8_systems | 49784.4 | 47206.2 | -5.2% | 800.0 | 5700.0 |
| B | independent_short_32_systems | 78906.2 | 69800.0 | -11.5% | 900.0 | 14900.0 |
| B | ordered_chain_32_systems | 273662.5 | 211200.0 | -22.8% | 2300.0 | 13400.0 |
| B | independent_cpu_small_32_systems | 69690.6 | 70200.0 | +0.7% | 1200.0 | 17700.0 |
| B | distinct_readonly_resources_32_systems | 88084.4 | 85421.9 | -3.0% | 1900.0 | 17600.0 |
| B | conflicting_shared_resource_32_systems | 532400.0 | 408837.5 | -23.2% | 1200.0 | 20900.0 |
| B | independent_short_128_systems | 495475.0 | 387587.5 | -21.8% | 2900.0 | 109700.0 |
| B | ordered_chain_128_systems | 2171500.0 | 1681200.0 | -22.6% | 12700.0 | 36300.0 |
| B | independent_cpu_small_128_systems | 371375.0 | 361375.0 | -2.7% | 3500.0 | 114500.0 |
| B | distinct_readonly_resources_128_systems | 438875.0 | 449175.0 | +2.3% | 5600.0 | 121700.0 |
| B | conflicting_shared_resource_128_systems | 5861400.0 | 6023500.0 | +2.8% | 3500.0 | 172700.0 |
| B | independent_short_512_systems | 6965600.0 | 6932700.0 | -0.5% | 22600.0 | 1338400.0 |
| B | ordered_chain_512_systems | 36052100.0 | 34599300.0 | -4.0% | 41100.0 | 170400.0 |
| B | independent_cpu_small_512_systems | 6944000.0 | 6988500.0 | +0.6% | 31500.0 | 1342900.0 |
| B | distinct_readonly_resources_512_systems | 8142000.0 | 8300600.0 | +1.9% | 40200.0 | 1498800.0 |
| B | conflicting_shared_resource_512_systems | 106703200.0 | 109727500.0 | +2.8% | 68700.0 | 4147900.0 |
| C | cpu_independent_8_systems | 20794.5 | 21569.5 | +3.7% | 266100.0 | 273100.0 |
| C | cpu_conflicting_shared_resource_8_systems | 46707.8 | 48701.6 | +4.3% | 263300.0 | 269500.0 |
| D | query_read_only_single_100_entities | 26728.1 | 26514.8 | -0.8% | 700.0 | 4300.0 |
| D | query_read_only_split4_100_entities | 40631.2 | 40846.9 | +0.5% | 1700.0 | 6100.0 |
| D | query_independent_writable4_100_entities | 38289.1 | 39860.9 | +4.1% | 900.0 | 5200.0 |
| D | query_shared_writable_100_entities | 32631.2 | 32796.9 | +0.5% | 1500.0 | 6500.0 |
| D | query_read_only_single_1000_entities | 86465.6 | 85650.0 | -0.9% | 1800.0 | 5800.0 |
| D | query_read_only_split4_1000_entities | 100025.0 | 99556.2 | -0.5% | 4500.0 | 9500.0 |
| D | query_independent_writable4_1000_entities | 99365.6 | 98712.5 | -0.7% | 2900.0 | 7600.0 |
| D | query_shared_writable_1000_entities | 91565.6 | 91346.9 | -0.2% | 2200.0 | 7600.0 |
| D | query_read_only_single_10000_entities | 703250.0 | 713700.0 | +1.5% | 8400.0 | 12800.0 |
| D | query_read_only_split4_10000_entities | 716725.0 | 753425.0 | +5.1% | 30600.0 | 36000.0 |
| D | query_independent_writable4_10000_entities | 704375.0 | 700600.0 | -0.5% | 21400.0 | 28000.0 |
| D | query_shared_writable_10000_entities | 702000.0 | 677250.0 | -3.5% | 15500.0 | 20800.0 |
| E | msg_sender_1_reader_1_event | 23089.8 | 24352.3 | +5.5% | 2500.0 | 13100.0 |
| E | msg_sender_1_reader_64_events | 23007.8 | 27597.7 | +19.9% | 3000.0 | 9800.0 |
| E | msg_sender_1_reader_1024_events | 23100.8 | 24048.4 | +4.1% | 8600.0 | 14800.0 |
| E | msg_sender_3_readers_1_event | 31551.6 | 32787.5 | +3.9% | 2400.0 | 8500.0 |
| E | msg_sender_3_readers_64_events | 31804.7 | 33103.1 | +4.1% | 3300.0 | 8500.0 |
| E | maintenance_only_1_type | 8442.6 | 9648.8 | +14.3% | 900.0 | 3500.0 |
| E | maintenance_only_8_types | 10346.5 | 10369.1 | +0.2% | 700.0 | 4900.0 |
| F | runtime_frame_0_fixed_ticks | 55990.6 | 63317.2 | +13.1% | 3900.0 | 6300.0 |
| F | runtime_frame_1_fixed_ticks | 58428.1 | 62254.7 | +6.5% | 4500.0 | 7300.0 |
| F | runtime_frame_2_fixed_ticks | 55442.2 | 61573.4 | +11.1% | 4400.0 | 8400.0 |
| F | runtime_frame_8_fixed_ticks | 54465.6 | 61689.1 | +13.3% | 5000.0 | 12300.0 |
| G | transform_flat_1000 | 49354.7 | 49257.8 | -0.2% | 595100.0 | 589900.0 |
| G | transform_shallow_trees_600 | 40139.1 | 40479.7 | +0.8% | 690200.0 | 715300.0 |
| G | transform_deep_chain_256 | 23607.0 | 24232.8 | +2.7% | 274300.0 | 274100.0 |
| G | transform_deep_chain_1024 | 57160.9 | 57829.7 | +1.2% | 1762800.0 | 1820800.0 |
| G | transform_many_trees_100x10 | 57648.4 | 57701.6 | +0.1% | 1675900.0 | 1575600.0 |

Cold process start for the empty schedule:

- SingleThreaded cold_first_run: median=14700.0 ns p95=14700.0 min=14700.0 max=14700.0 iters=1
- SingleThreaded after_first_run: median=9.552 ns p95=9.617 min=9.546 max=9.657 iters=262144
- MultiThreaded cold_first_run: median=500.0 ns p95=500.0 min=500.0 max=500.0 iters=1
- MultiThreaded after_first_run: median=7.16 ns p95=7.195 min=7.152 max=7.211 iters=500000

## 8. Crossover and scaling observations

- non-F steady workloads: 52; MT faster on 6; MT slower/equal on 46
- On 46 of 52 non-frame workloads the MultiThreaded executor median is slower
  in this configuration; on the remaining 6 the difference is the empty
  schedule (7.2 vs 9.3 ns, both negligible) and five large transform layouts
  whose medians differ by -12.1% to -0.5%. Those transform differences are
  within the run-to-run spread and reversed sign in an earlier run during this
  audit; they are **not** a reproducible speedup.
- The overhead of the MultiThreaded executor is mostly fixed per schedule and
  per system: about 450-500 ns fixed for a 1-system schedule, growing with
  system count and conflict/serialization (for example 512 short systems:
  6.8 us SingleThreaded vs 1.23 ms MultiThreaded). Small and medium workloads
  are dominated by this overhead.
- MultiThreaded overhead falls below 15% only for the largest CPU/transform/query
  workloads (roughly 0.2-30 ms per run in this harness). In the current feature
  configuration it still gives no parallel speedup. The measured crossover point
  where the executor's fixed overhead becomes small is around 0.2-0.5 ms of
  work per schedule run; that is an overhead observation, not evidence of a
  parallel benefit.
- Runtime frame loop: SingleThreaded total is 2.38 us (0 ticks), 2.56 us (1),
  2.67 us (2), 3.17 us (8); schedules dominate (92-94% of the frame) while the
  coordinator residual is about 0.19-0.21 us/frame. MultiThreaded raises the
  total by +81.5% / +91.7% / +108.3% / +185.2% and the coordinator residual to
  about 0.69-0.70 us/frame; each extra fixed tick costs another schedule run
  through the heavier executor.
- Messaging: with SingleThreaded, sender+1 reader costs 115 ns for 1 event/frame
  and 1.94 us for 1024 events/frame; maintenance alone costs 56 ns (1 type) /
  72 ns (8 types). MultiThreaded costs 1.27 us / 3.20 us and 488 ns / 501 ns
  respectively; the native message semantics are identical (validated).
- First cold run of a large MultiThreaded schedule is much more expensive
  (e.g. 512 short systems: 22.6 us SingleThreaded vs 1.34 ms MultiThreaded;
  512 conflicting systems: 68.7 us vs 4.15 ms); the one-shot cold run for an
  empty schedule is 0.3-0.5 us and does not expose a meaningful extra first-run
  cost in this configuration because the single-thread fallback task pool is
  empty and global pool initialization is cheap.
- Setup medians for both executors are close (mostly within +/-10%, with noisy
  exceptions: 512 systems 6.97 ms ST vs 6.93 ms MT for short systems, 36.1 ms vs
  34.6 ms for chain). Setup measurement includes allocator/teardown and shows
  higher variance; JSON keeps min/max/p95.

## 9. Schedule ordering and ambiguity audit

All 13 cases are deterministic; the ambiguity check uses
`ScheduleBuildSettings { ambiguity_detection: LogLevel::Error }` on a mirror
schedule (production `RuntimeSchedules` keeps `LogLevel::Warn`). Results:

- ordered_sender_then_reader: detected=False expected=False | conflicting access resolved by explicit ordering | sender ResMut<Events<T>> before reader Res<Events<T>> with explicit chain()
- ordered_reader_then_sender: detected=False expected=False | conflicting access resolved by explicit ordering | reader before sender with explicit chain()
- independent_readers_after_sender_sets: detected=False expected=False | read-only readers do not conflict with each other; sender conflict is ordered | two EventReader systems unordered with each other, both ordered after sender by SenderSet -> ReaderSet chain
- unordered_independent_readers: detected=False expected=False | read-only readers have no conflicting access (parallelism is permitted) | two EventReader systems without ordering
- unordered_conflicting_resmut: detected=True expected=True | conflicting access without ordering (ambiguity) | two systems writing the same ResMut resource without ordering
- ordered_same_resource: detected=False expected=False | conflicting access resolved by explicit ordering | two systems writing the same ResMut resource with explicit ordering
- unordered_disjoint_resources: detected=False expected=False | no conflicting access (parallelism is permitted) | system reading Res<R0> and system writing ResMut<R1> without ordering
- same_resource_in_separate_phases: detected=False expected=False | different native schedules are independent execution boundaries | ResMut<SharedCounter> system in FixedUpdate-like schedule and another in Update-like schedule
- runtime_builtin_only_post_update: detected=False expected=False | single built-in exclusive system has no ambiguity partner | production RuntimeSchedules::new() with only the built-in transform propagation system
- runtime_post_update_user_unordered: detected=True expected=True | API gap: user PostUpdate systems must use PreTransformSet/PostTransformSet to order against built-in propagate_transforms | exclusive built-in propagate_transforms + unordered user PostUpdate system
- runtime_post_update_user_in_post_transform_set: detected=False expected=False | explicit set chain resolves the conflict | propagate_transforms in TransformPropagationSet, user system in PostTransformSet, sets chained
- runtime_registration_user_ordered_chain: detected=False expected=False | public RuntimeRegistration API can express explicit ordering | RuntimeRegistration user systems with explicit chain(), messaging registered
- runtime_registration_user_unordered_conflict: detected=True expected=True | user Registration can create real ambiguities; warnings stay enabled (LogLevel::Warn) | RuntimeRegistration user systems with conflicting ResMut and no ordering (RuntimeSchedules uses LogLevel::Warn, checked with Error-level mirror)

Answers:

- **Production schedule ambiguities?** No for the built-in production schedules:
  `RuntimeSchedules::new()` initializes cleanly (only built-in
  `propagate_transforms` in PostUpdate, no ambiguity). Ambiguities appear only
  when user systems conflict without explicit ordering. In particular the P6.6
  GUI smoke warning was real: an unordered user PostUpdate system conflicts with
  the built-in exclusive `propagate_transforms` system. Ordering the user system
  in `PreTransformSet` or `PostTransformSet` resolves it; the registered recipe
  does not do this automatically.
- **Unjustified ordering assumptions?** None found in P6.2-P6.6 runtime code:
  all cross-system producer/consumer ordering is expressed with
  `before`/`after`/`chain`/set chains in tests and docs; unordered systems in
  tests either have no conflicting access or are intentionally conflicting
  (e.g. P6.2 ambiguity detection test). The one API gap is PostUpdate: user
  systems are wrapped with the gameplay gate but not auto-ordered against the
  exclusive transform propagation system.
- **Duplicate work between phases?** No duplicate systems found in runtime
  schedules: built-in transform propagation is added once in PostUpdate;
  message maintenance runs once before gameplay phases; FixedUpdate batch runs
  once per fixed tick; resource readiness and input updates are outside
  schedules. Transform propagation itself is an exclusive system and is not
  duplicated across phases.
- **Can MultiThreaded be used safely for user gameplay systems?** Semantically
  yes for correctness under the current configuration if explicit ordering is
  used (validated equivalents for schedule, query, messaging, runtime and
  transform workloads; ordering chain test passes under both executors). But in
  the current Cargo feature configuration it provides no parallelism and adds
  substantial overhead; with the `multi_threaded` feature enabled, user systems
  would need to respect conflicting access and explicit ordering as usual.
- **Which systems/access patterns cannot run in parallel effectively?**
  systems sharing a writable resource (`ResMut`/`ResMut`, `ResMut`/`Res`),
  systems writing the same component, exclusive systems (`&mut World`, e.g.
  built-in transform propagation), systems with explicit `chain()`/`before`/
  `after` dependencies, and `Commands`-heavy systems separated by
  auto-inserted `ApplyDeferred` edges. Independent read-only queries and
  disjoint component writes are the parallelizable patterns; measured
  `query_read_only_split4` and `query_independent_writable4` show the expected
  executor overhead without parallel speedup in this build.

## 10. Interpretation

- **Measured facts**: current Cargo configuration has `bevy_ecs 0.16.1` default
  features only; `multi_threaded` is disabled; `bevy_tasks` fallback has
  `thread_num() = 1`. MultiThreaded executor path is slower on almost all
  workloads, with fixed per-schedule/per-system overhead; Runtime frame loop is
  slower by 81-185%; SingleThreaded runtime frame cost is 2.4-3.2 us with
  ~0.2 us coordinator overhead; transform propagation is dominated by its own
  algorithm (0.22-1.55 ms); messaging and small ECS workloads are sub-microsecond
  to microsecond scale.
- **Architectural conclusions**: keeping `ExecutorKind::SingleThreaded` is the
  correct production choice for the measured P6.2-P6.6 runtime. The runtime works
  on small/medium schedules where executor overhead dominates. MultiThreaded
  cannot deliver any parallel benefit until the Cargo feature is enabled and a
  real task pool is created; then it still needs workloads with enough
  independent work to amortize executor overhead.
- **Assumptions**: the 2 ms calibration target and 21 batches give stable
  steady-state medians on this host; some transform differences (-12% to -0.5%)
  are noise; background Windows load was not measured; the harness's fixed
  1/64 s timestep is used only to make tick counts exact and does not change
  loop logic; benchmark schedule construction uses native Bevy APIs identical to
  production phase configuration apart from executor kind.
- **API gap**: PostUpdate user systems should explicitly use `PreTransformSet`
  or `PostTransformSet` (or order relative to `TransformPropagationSet`) to
  avoid native ambiguity warnings against the exclusive transform propagation
  system. No API redesign was made in this audit.

## 11. Limitations

- Parallel MultiThreaded execution could not be measured: `bevy_ecs`
  `multi_threaded` feature is disabled and P6.7 did not add Cargo features or
  dependencies. All MultiThreaded numbers measure the real executor code with
  the single-threaded task-pool fallback (no worker threads). No claim about
  parallel speedup or scaling across cores is made.
- Results are host-specific (AMD Ryzen 5 5600X, 6 cores / 12 logical, 32 GiB RAM,
  Windows 10 Pro 10.0.19045, Rust 1.97.1, x86_64-pc-windows-msvc, release LTO
  thin/codegen-units=1/panic=abort/strip=symbols). The RTX 5060 Ti is only a
  host configuration item and was not used.
- Single-run samples for first-run/cold-run metrics are one measurement each
  (not statistical); setup includes teardown and allocator effects; p95 with 21
  samples is a nearest-rank estimate; timer resolution and process scheduling
  add noise visible in min/max.
- Benchmark workloads are synthetic representations of ECS patterns, not a
  capture of a real game's frame; they do not include GPU, asset streaming,
  editor UI, or window input threads.
- `cargo clippy --all-targets -- -D warnings` still fails on pre-existing
  diagnostics outside P6.7 files; the project clippy command passes and no new
  diagnostic is in P6.7 code (verified separately in the stage report).

## 12. Recommendation

**Keep production `GameplayRuntime` on `ExecutorKind::SingleThreaded`.** No
measured workload shows a reproducible >= 15% median improvement; in current
configuration MultiThreaded only adds overhead (small schedules +279% to
+26,496%, runtime frames +81% to +185%, transform/query/CPU large workloads
roughly -12% to +10% noise/overhead). No reproducible >= 15% median improvement
on several representative CPU-heavy/ECS workloads was measured, so the decision
criteria for a future executor switch are not met.

For a future separate performance stage (if a real CPU-heavy parallel workload
appears):

1. Enable `bevy_ecs` feature `multi_threaded` in an approved benchmark build
   (it enables `bevy_tasks/multi_threaded`; `TaskPool::default()` creates worker
   threads; `MultiThreadedExecutor` calls `ComputeTaskPool::get_or_init`
   lazily). Do not enable it in production without measurements.
2. Re-run the same harness against the enabled configuration, record real
   parallel scaling and crossover by workload size and worker count, and check
   small/medium workloads for regressions.
3. Keep explicit ordering; document/offer `PreTransformSet`/`PostTransformSet`
   usage for PostUpdate user systems (or provide a small helper) to avoid the
   exclusive-system ambiguity warning.
4. Until such measurements exist, do not switch the production executor.
