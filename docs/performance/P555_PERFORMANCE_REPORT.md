# P5.5.5 — GPU Instancing Performance and Validation Report

Date: 2026-12-24. Branch: `feature/p55-gpu-instancing`. Base HEAD:
`f8493856cb11aacfb14313b64f33027e14a53837` (no commit/push).

## 1. Hardware and benchmark configuration

- GPU: NVIDIA GeForce RTX 5060 Ti 8 GB, Vulkan backend, NVIDIA driver.
- CPU: AMD64 Family 25 Model 33 Stepping 0 (host-reported).
- Release build (`cargo build --release`); `timestamp_queries_supported = true`.
- Viewport path: offscreen `render_scene_to_viewport`, 640x480, quality preset
  High (renderer created with `QualityPreset::High`), MSAA 1, no surface
  present, no vsync.
- Surface path: production `render_scene` swapchain surface, 640x480, High,
  MSAA 1. CPU time includes acquire/present backpressure and is mostly
  vsync-bound for small scenarios; compare surface CPU only at 10000 objects.
- Default methodology: 60 warm-up frames, 300 measured frames per repetition,
  3 repetitions pooled (900 measured frames per scenario), except the
  `chunk_boundary` scenario in the individual reference run (65537 draw calls
  per pass per frame): 5 warm-up, 30 measured, 1 repetition, recorded in that
  file's `methodology.chunk_boundary_override`. That deviation is explicit and
  the production chunk-boundary run uses the full 60/300/3 methodology.
- New baseline files (historical files are unchanged):
  - `baselines/p5.5.5-viewport-production-forced-shadow.json`
  - `baselines/p5.5.5-viewport-reference-individual-forced-shadow.json`
  - `baselines/p5.5.5-viewport-production-steady.json`
  - `baselines/p5.5.5-surface-production-forced-shadow.json`
  - `baselines/p5.5.5-surface-reference-individual-forced-shadow.json`
- Reference mode: `P55_REFERENCE=individual` sets the benchmark-only
  `Renderer.reference_individual` flag. Same binary, renderer, scene worlds,
  camera, materials, shadow policy and configuration; color and shadow use the
  existing individual draw helpers. The flag is false in production.

## 2. Viewport: production vs individual reference (forced shadow)

900 samples per scenario (reference chunk_boundary 30 samples). Forced shadow
refresh invalidates the production shadow cache every frame; both paths
execute the full shadow pass.

| Scenario | Prod CPU p50/p95 ms | Ref CPU p50/p95 ms | Prod viewport/shadow draws | Prod batches (color/shadow) | Prod fallbacks | Prod GPU color p50/p95 ms | Ref GPU color p50/p95 ms | Prod GPU shadow p50/p95 ms | Ref GPU shadow p50/p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100.shared | 0.092 / 0.113 | 0.160 / 0.170 | 1 / 1 | 1 / 1 | 0 / 0 | 0.016 / 0.016 | 0.015 / 0.015 | 0.022 / 0.022 | 0.022 / 0.022 |
| 1000.shared | 0.276 / 0.430 | 1.330 / 1.565 | 1 / 1 | 1 / 1 | 0 / 0 | 0.032 / 0.032 | 0.029 / 0.030 | 0.043 / 0.043 | 0.042 / 0.043 |
| 10000.shared | 5.529 / 6.806 | 60.205 / 68.456 | 1 / 1 | 1 / 1 | 0 / 0 | 0.113 / 0.279 | 0.156 / 0.156 | 0.115 / 0.116 | 0.149 / 0.149 |
| diversity1000 | 0.351 / 0.521 | 1.854 / 1.926 | 4 / 4 | 4 / 4 | 0 / 0 | 0.032 / 0.033 | 0.027 / 0.028 | 0.040 / 0.040 | 0.042 / 0.043 |
| culled1000 | 0.266 / 0.369 | 1.024 / 1.053 | 0 / 1 | 0 / 1 | 0 / 0 | 0.001 / 0.001 | 0.001 / 0.001 | 0.043 / 0.043 | 0.040 / 0.040 |
| multimesh1000 | 0.314 / 0.402 | 1.526 / 1.565 | 2 / 2 | 2 / 2 | 0 / 0 | 0.088 / 0.093 | 0.066 / 0.066 | 0.065 / 0.065 | 0.070 / 0.071 |
| many_materials1000 | 0.594 / 0.813 | 1.922 / 1.955 | 32 / 32 | 32 / 32 | 0 / 0 | 0.032 / 0.033 | 0.027 / 0.028 | 0.049 / 0.050 | 0.042 / 0.043 |
| mixed_cast1000 | 0.279 / 0.380 | 1.008 / 1.069 | 1 / 1 | 1 / 1 | 0 / 0 | 0.032 / 0.032 | 0.029 / 0.030 | 0.025 / 0.025 | 0.025 / 0.025 |
| mixed_receive1000 | 0.341 / 0.446 | 1.524 / 1.575 | 1 / 1 | 1 / 1 | 0 / 0 | 0.025 / 0.025 | 0.022 / 0.023 | 0.043 / 0.043 | 0.042 / 0.043 |
| chunk_boundary (65537) | 46.782 / 59.766 | 2287.342 / 2331.514 | 2 / 2 | 1 / 1 | 0 / 0 | 0.591 / 0.882 | 1.019 / 1.020 | 0.368 / 0.541 | 0.980 / 1.215 |
| culled10000 | 3.797 / 4.693 | 54.305 / 59.553 | 0 / 1 | 0 / 1 | 0 / 0 | 0.001 / 0.002 | 0.001 / 0.001 | 0.116 / 0.116 | 0.149 / 0.149 |

Prod/ref GPU values are medians/p95 of real per-pass GPU timestamps
(`gpu_viewport_main_*`, `gpu_shadow_*`). All scenarios have 900 measured
frames; reference chunk_boundary has 30 measured frames (bounded override).
Missing GPU timestamp samples are counted, not filled: production forced
100.shared has 890/900 viewport and shadow samples (10 missing), production
steady culled1000 has 899/900 viewport samples (1 missing); steady shadow
samples are 0 by design; all other P5.5.5 viewport runs have 900 samples per
recorded pass. Surface runs have 900 surface and 900 shadow samples. Explicit
per-instance counts:
10000.shared = 10000 color / 10000 shadow instances, 1 batch each;
diversity1000 = 4 batches, 1000 instances; multimesh1000 = 2 batches
(cube 500 + builtin sphere 500); many_materials1000 = 32 batches (32 distinct
materials, no fallback); mixed_cast1000 = 1000 color instances, 500 shadow
instances; mixed_receive1000 = 1000/1000; chunk_boundary = 65537 instances in
one batch with 2 chunk draws per pass; culled1000/culled10000 = 0 color draws
and 1000/10000 shadow instances. Viewport draw calls are
`median_viewport_draw_calls` (equal to `median_draw_calls`);
`median_main_draw_calls` is null on the offscreen viewport path and is
reported on the surface path.

## 3. Viewport: production forced refresh vs steady cached frames

Steady run: `shadow_cache_hit_frames = 900` and
`shadow_executed_frames = 0` for every scenario; `gpu_shadow_samples = 0`
(no shadow timestamps fabricated). Shadow counters keep their last-encode
values, as documented in the contract. CPU p50/p95:

| Scenario | Forced CPU p50/p95 ms | Steady CPU p50/p95 ms | Shadow encode p50 forced ms | Upload bytes forced / steady |
|---|---:|---:|---:|---:|
| 100.shared | 0.092 / 0.113 | 0.065 / 0.072 | 0.012 | 28800 / 14400 |
| 1000.shared | 0.276 / 0.430 | 0.140 / 0.178 | 0.071 | 288000 / 144000 |
| 10000.shared | 5.529 / 6.806 | 2.061 / 2.214 | 2.493 | 2880000 / 1440000 |
| diversity1000 | 0.351 / 0.521 | 0.176 / 0.184 | 0.086 | 288000 / 144000 |
| culled1000 | 0.266 / 0.369 | 0.120 / 0.128 | 0.076 | 144000 / 0 |
| multimesh1000 | 0.314 / 0.402 | 0.169 / 0.176 | 0.076 | 288000 / 144000 |
| many_materials1000 | 0.594 / 0.813 | 0.296 / 0.306 | 0.209 | 288000 / 144000 |
| mixed_cast1000 | 0.279 / 0.380 | 0.165 / 0.171 | 0.070 | 216000 / 144000 |
| mixed_receive1000 | 0.341 / 0.446 | 0.170 / 0.178 | 0.103 | 144000 |
| chunk_boundary | 46.782 / 59.766 | 20.615 / 24.300 | 21.574 | 18874656 / 9437328 |
| culled10000 | 3.797 / 4.693 | 0.704 / 1.011 | 2.289 | 1440000 / 0 |

Steady state removes the shadow collection/encode and the shadow instance
upload: 10000.shared CPU falls from 5.529 to 2.061 ms (-63%), chunk_boundary
from 46.782 to 20.615 ms (-56%). `frame_total_p50_ms` equals CPU submission
on this offscreen no-present path; no separate total frame timestamp is
measured on surface.

## 4. Main surface validation (core 5 scenarios, forced shadow)

| Scenario | Prod CPU p50/p95 ms | Ref CPU p50/p95 ms | Prod GPU surface p50/p95 ms | Ref GPU surface p50/p95 ms | Prod shadow GPU p50/p95 ms | Ref shadow GPU p50/p95 ms | Prod main/shadow draws |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100.shared | 6.826 / 6.867 | 6.825 / 6.873 | 0.015 / 0.017 | 0.015 / 0.016 | 0.021 / 0.022 | 0.021 / 0.022 | 1 / 1 |
| 1000.shared | 6.690 / 6.734 | 6.680 / 6.768 | 0.031 / 0.032 | 0.029 / 0.030 | 0.043 / 0.044 | 0.040 / 0.040 | 1 / 1 |
| 10000.shared | 4.542 / 5.402 | 61.296 / 68.229 | 0.112 / 0.266 | 0.156 / 0.156 | 0.114 / 0.114 | 0.149 / 0.149 | 1 / 1 |
| diversity1000 | 6.679 / 6.720 | 6.676 / 6.753 | 0.032 / 0.032 | 0.027 / 0.028 | 0.040 / 0.040 | 0.040 / 0.040 | 4 / 4 |
| culled1000 | 6.679 / 6.714 | 6.675 / 6.737 | 0.001 / 0.001 | 0.001 / 0.001 | 0.043 / 0.043 | 0.040 / 0.040 | 0 / 1 |

Surface reference draw calls equal entity counts (100/1000/10000/1000/1000
shadow casters); production uses 1/1/1/4/0 color and 1/1/1/4/1 shadow draws.
All runs have 900 GPU samples. Small-scenario CPU is ~6.7 ms due to vsync /
surface acquire backpressure; at 10000 objects production CPU is 4.542 ms
versus 61.296 ms reference.

## 5. Profiling hotspots and CPU batch preparation

Final production forced-shadow p50 breakdown (ms, 900 samples):

| Scenario | visible collect | shadow state compare | fingerprint | color batch prep | buffer prep | shadow collect | shadow encode | draw encode | total CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100.shared | 0.005 | 0.000 | 0.002 | 0.004 | 0.004 | 0.005 | 0.012 | 0.001 | 0.092 |
| 1000.shared | 0.043 | 0.000 | 0.014 | 0.027 | 0.021 | 0.043 | 0.071 | 0.001 | 0.276 |
| 10000.shared | 0.934 | 0.000 | 0.138 | 1.300 | 0.222 | 1.545 | 2.493 | 0.002 | 5.529 |
| diversity1000 | 0.051 | 0.000 | 0.014 | 0.031 | 0.031 | 0.051 | 0.086 | 0.002 | 0.351 |
| many_materials1000 | 0.065 | 0.000 | 0.016 | 0.132 | 0.087 | 0.066 | 0.209 | 0.009 | 0.594 |
| chunk_boundary | 11.261 | 0.000 | 0.926 | 9.412 | 1.489 | 16.051 | 21.574 | 0.007 | 46.782 |
| culled10000 | 0.560 | 0.000 | 0.138 | 0.359 | 0.110 | 1.336 | 2.289 | 0.000 | 3.797 |

The largest costs for large caster sets are shadow caster collection and
shadow submission encoding (per-instance `world_space_sphere`, matrix/normal
conversion, material/mesh resolution and per-caster state checks). For 10000
shared objects, shadow collection + shadow encode + color batch prep dominate;
GPU work is under 0.12 ms per pass. Draw encoding itself is negligible
(≤0.009 ms). Steady frames remove shadow collection/encode completely.

### Optimizations and measured impact

Intermediate profiling runs `p555_before_forced.json` and
`p555_after_forced.json` were taken on the same GPU with the same release
harness during the optimization loop (after instrumentation, before the final
unique-material-ID fix; both use 900 samples). Measured changes:

| Scenario / metric | Before ms | After ms | Change |
|---|---:|---:|---:|
| 10000.shared CPU p50 | 6.591 | 4.775 | -27.6% |
| 10000.shared shadow collect | 1.725 | 1.059 | -38.6% |
| 10000.shared shadow encode | 3.085 | 2.080 | -32.6% |
| 10000.shared color batch prep | 2.093 | 1.159 | -44.6% |
| 10000.shared fingerprint | 0.275 | 0.142 | -48.4% |
| chunk_boundary CPU p50 | 59.38 | 42.40 | -28.6% |
| chunk_boundary shadow encode | 27.706 | 19.519 | -29.5% |
| chunk_boundary color batch prep | 19.413 | 8.591 | -55.7% |
| chunk_boundary shadow collect | 16.769 | 13.686 | -18.4% |
| chunk_boundary visible collect | 11.073 | 9.268 | -16.3% |
| multimesh1000 CPU p50 | 1.214 | 0.312 | -74.3% |
| many_materials1000 CPU p50 (before fallback fix) | 2.369 | 0.381 | -83.9% |

Implemented changes retained only with measured improvement and unchanged
output correctness:

1. **Asset resolution fix (correctness + performance)**: `Handle::id()` stores
   only the high 64 bits of the asset UUID. Batches for assets with non-zero
   low UUID bits failed `Handle::from_id` resolution and fell back every frame.
   `resolve_batch_assets` now falls back to the original handles of the first
   batch entity, with handle identity checks. This eliminated the fallback in
   multimesh (500 sphere instances) and enables proper instancing for
   non-builtin assets.
2. **Unique benchmark material handles**: `benchmark_many_materials` gives
   each of the 32 materials a distinct high-64-bit key plus non-zero low bits,
   so the stress scenario produces 32 real batches (no accidental key
   collision or silent single-material rendering).
3. **Direct per-batch `write_buffer`**: removed the per-frame concatenation
   copy and reusable staging buffer; each batch uploads its own `InstanceRaw`
   slice at its batch byte offset. Upload bytes are unchanged; CPU buffer prep
   at 10000 is 0.222 ms and GPU buffer upload is accounted per batch.
4. **Two-pass batch builders**: exact `reserve_exact` per batch and linear key
   lookup for ≤8 distinct keys (HashMap above). Deterministic first-appearance
   ordering preserved; equality and ordering tests pass. Color batch prep at
   10000 fell 2.093→1.159 ms; chunk 19.413→8.591 ms.
5. **Per-call small asset/material caches** in visible collection, shadow
   caster collection and alpha-mode partitioning; avoids repeated manager
   lookups for shared handles (allocation-free after warm-up).
6. **Shadow material fingerprint cached per material handle per call**;
   entity/material sequence and invalidation semantics unchanged. Fingerprint
   at 10000 fell 0.275→0.142 ms; chunk 1.808→0.931 ms.
7. **Single square root in `world_space_sphere`** (max squared corner distance,
   then one sqrt) — exact same sphere; reduces per-caster bounds cost.
8. **Mat3 normal matrix** (`Mat3::inverse().transpose()` of upper-left 3x3) —
   mathematically identical for the affine renderable transforms.
9. **Fingerprint computed once per render call and passed to
   `encode_shadow_pass`**; removed duplicate work.
10. **Empty-buffer guard**: `upload_ok && total_instances > 0` prevents a
    panic when an empty batch set has no GPU buffer (exposed by reference
    culled runs).

Not changed: capacity growth policy (geometric x2 from 1024, cap
`max_buffer_size / 144`), queue ordering, shaders, shadow filter/bias,
shadow-map fitting, Blend behavior, deterministic ordering. No shrink/GPU GC
was added because measured peak memory is bounded by geometric capacity.

## 6. Instance buffer memory and upload analysis

Reported from `instance_buffer_report()`; viewport and shadow capacities are
equal in these runs (`median_main_instance_capacity_bytes` matches viewport):

| Scenario | Instances | Active bytes (color / shadow) | Capacity bytes | Peak bytes | Reallocations | Upload bytes/frame forced (steady) |
|---|---:|---:|---:|---:|---:|---:|
| 100.shared | 100 | 14400 / 14400 | 147456 | 147456 | 1 | 28800 (14400) |
| 1000.shared | 1000 | 144000 / 144000 | 147456 | 147456 | 1 | 288000 (144000) |
| 10000.shared | 10000 | 1440000 / 1440000 | 2359296 | 2359296 | 2 | 2880000 (1440000) |
| diversity1000 | 1000 | 144000 / 144000 | 2359296 | 2359296 | 2 | 288000 (144000) |
| culled1000 | 0 / 1000 | 0 / 144000 | 2359296 | 2359296 | 2 | 144000 (0) |
| multimesh1000 | 1000 | 144000 / 144000 | 2359296 | 2359296 | 2 | 288000 (144000) |
| many_materials1000 | 1000 | 144000 / 144000 | 2359296 | 2359296 | 2 | 288000 (144000) |
| mixed_cast1000 | 1000 / 500 | 144000 / 72000 | 2359296 | 2359296 | 2 | 216000 (144000) |
| chunk_boundary | 65537 | 9437328 / 9437328 | 18874368 | 18874368 | 3 | 18874656 (9437328) |
| culled10000 | 0 / 10000 | 0 / 1440000 | 18874368 | 18874368 | 3 | 1440000 (0) |

Instance stride is 144 bytes (`InstanceRaw`). Capacity grows 1024→2048→...
(147456 bytes at 1024 instances, 2359296 at 16384, 18874368 at 131072) — the
capacity is shared per buffer and persists across scenarios in a single CLI
process, hence later scenarios show 2.36 MB / 18.87 MB capacity and peak.
Active bytes reflect only the scenario's instances; for 4096-object batches
the capacity overhead is bounded by <2x active (plus the process-wide earlier
capacity). No per-entity GPU allocation exists. Uploads are one
`write_buffer` per batch; chunk_boundary uploads 9.44 MB per pass (18.87 MB
with both passes), which is the expected 65537×144 bytes. No buffer overwrite
before pending work completes: P5.5.3 queue-ordering test
(`gpu_queue_write_buffer_ordering_and_dropped_buffer_lifetime`) remains
passing; the direct-write path uses the same queue submission order. Shrinking
might reduce persistent memory after a huge scenario, but measured peaks are
≤18.87 MB per buffer (device max buffer size 256 MB), so no reclaim policy was
introduced.

## 7. Shadow cache analysis

- Forced shadow run: `shadow_executed_frames = 900`, `shadow_cache_hit_frames
  = 0` for every scenario; shadow GPU samples 890–900 (production 100.shared:
  890/900, 10 missing; reference: 900/900 for all scenarios).
- Steady run: `shadow_executed_frames = 0`, `shadow_cache_hit_frames = 900`
  for every scenario; `shadow_encode_serial` does not advance; shadow GPU
  samples 0 (missing samples counted, not fabricated). Existing
  `shadow_instanced_*` / `shadow_fallback_*` / `shadow_individual_draws`
  retain last-encode values; the new explicit flags remove misinterpretation.
- Cache invalidation semantics are unchanged from P5.5.4: state includes
  directional light, quality settings, each caster's entity id, presence,
  `cast_shadows`, transform (movement), material handle and material semantic
  fingerprint (material data/texture revision). CPU tests
  `shadow_state_tracks_renderables_light_and_quality` and
  `shadow_state_matches_tracks_cast_receive_and_fingerprint` cover movement,
  material changes and `cast_shadows` changes; no full-renderer GPU readback
  for cache invalidation exists because unit tests cannot create a winit
  surface. This is reported as a validation limitation.
- Steady-state benefits: 10000.shared shadow work removed 2.493 ms and 1.44 MB
  shadow upload; total CPU 5.529→2.061 ms. chunk_boundary 46.782→20.615 ms.

## 8. Light-space caster culling decision

Not implemented (decision and proof in the P5.5.5 section of
`P55_INSTANCING_CONTRACT.md`). `build_light_uniform` fits the orthographic
light projection to the bounding sphere of the union AABB of all resolved
casters: radius `r`, light distance `r + 10`, ortho XY half-extent `r + 1`,
depth `[0.1, (r + 10) + r + 1]`. Every caster AABB lies inside that sphere,
hence every caster lies inside the XY extent and depth range with margin. A
conservative "entire caster bounds outside the light volume" rejection would
therefore never reject a valid caster; any rejecting rule would be a no-op or
would remove valid shadows under the current fit. Per-caster bounds validity
checking is kept. Revisit only if a fixed light volume or cascades are
introduced, with dedicated edge-case tests.

## 9. GPU correctness-gap results (RTX 5060 Ti, Vulkan)

Focused GPU tests run with real readback on the RTX 5060 Ti:

- `shadow_instanced_double_sided_nocull_matches_individual` — PASS. Double-
  sided/NoCull shadow output matches individual draws.
- `shadow_instanced_plain_matches_individual_multiple_transforms` — PASS.
- `shadow_instanced_multiple_batches_match_individual` — PASS. Multiple
  shadow batches with byte-offset slices and slice-relative instance ranges.
- `shadow_instanced_alpha_mask_matches_individual` — PASS. Alpha Mask shadow
  equivalence.
- `shadow_instanced_back_cull_and_outside_light_volume_match_individual` —
  PASS.
- `shadow_instanced_chunk_boundary_second_chunk_draws` — PASS. GPU chunk
  boundary test: 65537 instances in one batch (65536 off-screen + last on-
  screen) draws via the second chunk on real GPU.
- `gpu_queue_write_buffer_ordering_and_dropped_buffer_lifetime` — PASS
  (existing): instance buffer growth with pending GPU submissions / queue
  ordering.
- Mixed `receive_shadows` / `cast_shadows` per-instance encoding and shadow
  filtering: CPU builder tests and 72-combination production pipeline matrix
  PASS; mixed_cast1000/mixed_receive1000 production counters show 1000 color
  instances and 500/1000 shadow instances.
- Shadow cache invalidation after caster movement / material changes /
  `cast_shadows` changes: verified by `ShadowFrameState::matches` CPU tests
  only (no renderer-level GPU readback possible in unit-test environment).
  Reported as a remaining validation gap, not claimed as GPU-verified.

## 10. GUI validation (isolated temporary project)

The release editor was launched with `--project <temp>` against a temporary
copy of `assets/` and `editor-layout.ron` (the repository files were not
modified; SHA-256 checked before and after). The temporary project was deleted
after the run.

Verified manually through the real editor window:
- Main editor startup, scene load (6 actors from `editor.ron`), viewport
  rendering and shadows; status bar shows 144 FPS (except where noted).
- Play button started simulation mode (Play disabled/Stop active) and Stop
  returned to editing mode.
- Selected `scene-0` in World Outliner, expanded Mesh & Material, assigned
  `builtin/green` through the material combo. The floor changed from builtin
  color to green immediately; shadows remained visible and updated in the
  viewport. Unsaved Changes indicator appeared.
- Save button wrote the temporary `assets/scenes/editor.ron`
  (`builtin/green` count 2) and status showed Saved 6 actor(s); repository
  `assets/scenes/editor.ron` SHA-256 unchanged.
- File → Reload Scene showed "Scene Reloaded — Restored 6 actor(s) from
  editor.ron" and restored the saved scene.
- Selected `scene-1` (blue cube, cast shadows yes, receive shadows yes),
  dragged the Move gizmo red X arrow; the cube moved right and its cast shadow
  moved with it (Unsaved scene state). This verifies shadow update after a
  caster transform change.
- File → Load PBR Validation Scene loaded 11 actors from the bundled
  `pbr_validation.ron` (temporary copy). Selected PBR Alpha Mask: inspector
  showed `builtin/pbr_alpha_mask`, Alpha mode Mask, Alpha cutoff 0.5,
  base color texture; viewport rendered it. No direct UI toggle exists to
  enable/disable `cast_shadows`; the inspector shows
  "Cast shadows: yes · Receive shadows: yes" as read-only text. That operation
  was therefore not performed in GUI and is covered by CPU state/fingerprint
  tests and benchmark scenarios with mixed flags.
- Closed the window through the title bar close button; process exited
  cleanly (no remaining engine.exe); temp-only layout file was updated, the
  repository `editor-layout.ron` SHA-256 unchanged.

P5.5.6 final smoke (fresh temporary copy, deleted after the run): selected
`scene-1` (blue cube), dragged the Move gizmo X arrow to the right — cube and
its cast shadow moved together. Edit → Undo returned the cube and shadow to
the original position; toolbar Redo re-applied the transform. History panel
showed `1. Set Transform` moving between Undo Stack and Redo Stack. Window
close exited the process cleanly. Synthetic Ctrl+Z/Ctrl+Y key events from the
automation tool did not trigger the shortcut in this run; menu/toolbar Undo
and Redo were used and verified. Main Surface was not isolated visually in
the GUI because the editor panels cover the surface; Main Surface rendering
is covered by the P5.5.3/P5.5.5 surface benchmarks and pipeline tests.

Limitations: no editor control exists for toggling `cast_shadows` /
`receive_shadows` or for editing material alpha-cutoff/Blend mode in the
inspector; alpha-masked casting was inspected through the bundled
`pbr_validation` scene rather than created from scratch. The main surface is
covered by the editor UI window, so manual main/viewport visual parity was
limited to the viewport; surface parity is covered by the P5.5.3/P5.5.5
surface-vs-viewport benchmarks and shader-contract tests.

## 11. Blend and transparency (unchanged)

Blend materials still map to the Plain shadow caster pipeline (solid caster),
stay on the individual color path, use `depth_write_enabled = true` with
alpha blending, and have no back-to-front sort. P5.5.5 makes no claim of
correct transparent sorting and does not redesign Blend. The inspector shows
the existing warning "Blend: no transparent sorting; casts solid shadow".
A future transparency redesign is out of scope.

## 12. Verification

See final report / `docs/VERIFICATION.md`; commands run for this phase:
`cargo fmt --all -- --check`, `cargo test --all-targets`, `scripts/verify.ps1`,
`cargo build --release`, plus focused GPU tests and the five benchmark runs
above. Protected-file SHA-256 values are unchanged:
`assets/scenes/editor.ron`
`e57e6c3766c9a51c8100522c09891b6ed2b599251de05998e1045a183b9acf61`,
`assets/scenes/pbr_validation.ron`
`39b75f2a97f6381f99d98b0284e99af4c6f8ff79be279422c4a18e21cb149344`,
`editor-layout.ron`
`0e11a53f35ac771340ea969449014f9e155ced47d14734340cb245eed33d6f84`,
`src/shadow.wgsl`
`a0ba6e8b35687c33e0c00c0338210a1f89f66cf4df16bbe273774134afb9e3e6`,
`src/shadow_debug.wgsl`
`20b56930193424babd337d001bd50c0ff7bcf3f6daf7dd0d77e47f3b23c61110`.
