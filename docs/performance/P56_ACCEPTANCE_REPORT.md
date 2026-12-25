# P5.6 — Transparency Correctness Acceptance Report (P5.6.4)

Date: 2026-12-25. Branch: `feature/p56-transparency`.
Base HEAD: `c232de219b80aa600ad92d996b52c6998644c992` (P5.5 merged).
Working tree: P5.6.0–P5.6.4 changes uncommitted on the feature branch.
Source of requirements: `docs/performance/P56_TRANSPARENCY_CONTRACT.md`
(unchanged, SHA-256 `6d6d70f5dcf9009b83f6aed6eb578b8798d610b880be8aadf44badde433be1ec`).

## 8.1 Scope

P5.6 delivers deterministic transparency correctness and exposes the existing
per-entity shadow flags:

- **P5.6.1 — Transparent Pipeline.** Four Blend individual pipelines
  (1x/4x × Back/NoCull) with alpha blending, depth test on, depth write off.
  Opaque/Mask and wireframe pipelines unchanged.
- **P5.6.2 — Deterministic Back-to-front Sorting.** One pure CPU sort keyed
  by transformed bounds-center depth, full mesh/material AssetId and entity
  bits; shared draw-list preparation for Main and Viewport; reference
  individual path sorts Blend identically; transparent counters and gated
  sort timer; Blend benchmark scenarios.
- **P5.6.3 — Editor Controls.** Editable `Cast shadows` / `Receive shadows`
  checkboxes in the existing Mesh & Material inspector block, undoable via a
  new command in the shared history; cast controls shadow-pass membership,
  receive changes object flags without invalidating the shadow map; Blend
  warning text updated.
- **P5.6.4 — Final Validation & Acceptance.** Source audit, full test run,
  repeat benchmark measurements to new files, GUI smoke test on a temporary
  project copy, this report. No new engine features.

Out of scope and not implemented: alpha-tested shadows for Blend, OIT,
transparent instancing, mipmaps, full AssetId batch keys, device-loss handling,
P5.6.4 code changes outside validation.

## 8.2 Architecture

### Pipelines (P5.6.1)

`MaterialPipelines` holds 14 pipelines per shader variant: 6 individual
(1x/4x, cull/no-cull, wireframe 1x/4x), 4 instanced (1x/4x × cull/no-cull),
and 4 transparent (1x/4x × cull/no-cull). Transparent pipelines use
`Depth32Float`, `depth_write_enabled = false`, `depth_compare = LessEqual`,
`BlendState::ALPHA_BLENDING`, `ColorWrites::ALL`, the same vertex layout, bind
groups and layout as the individual pipelines. `create_material_pipelines`
builds all of them in one place. `select_main_pipe(pipes, msaa4, wireframe,
double_sided, alpha_mode)` picks:

- wireframe → wireframe pipeline first (diagnostic mode wins);
- otherwise `AlphaMode::Blend` → transparent pipeline;
- Opaque/Mask → existing depth-writing pipelines.

The same function is used by `draw_one_individual` (Main and Viewport) and by
the material preview pass (`render_target` preview uses `msaa4 = false`).
`msaa4 = samples != 1` (MSAA 2x uses the 4x pipelines).

### Sorting and draw order (P5.6.2)

`TransparentDrawItem` precomputes `depth: f32`, full 128-bit `mesh_id`,
full 128-bit `material_id` and `entity_bits`; the comparator reads only these
fields. Depth is `dot(world_center - camera_pos, normalized_forward)` with
`world_center = transform.transform_point3(local_bounds_center)`. Missing or
non-finite bounds/center/depth fall back to the finite translation, else
`+inf`; NaN never enters a key and `total_cmp` cannot panic. Sort is
far-to-near (descending depth), tie-break ascending mesh AssetId → material
AssetId → entity bits. Input index is never a key.

`Renderer::prepare_path_draw_lists` is the single preparation path for
`render_scene` (Main) and `render_scene_to_viewport` (Viewport):

- normal production: Opaque/Mask → batch candidates; Blended → sorted queue;
- `reference_individual` (benchmark only): Opaque/Mask individuals in
  snapshot order, Blend sorted by the same function;
- wireframe: all visible instances individual in snapshot order, no sort,
  transparent counters zero.

Draw order in both paths: instanced batches → fallback Opaque/Mask
individuals → remaining Opaque/Mask individuals (`individuals`, reference or
wireframe) → sorted Blend items via `draw_one_individual`. Blend never enters
the instance batch builder; each visible item is drawn exactly once.
Transparent counters record the sorted Blend queue (`visible_items`,
`sort_items`, `draw_calls`); `perf_transparent_sort_ns` covers key preparation
plus sort and exists only under `perf_instrumentation`.

Main sort basis is `(camera_position, normalize(camera_target -
camera_position))`; Viewport uses `(camera.position, camera.forward())`.

### Editor controls (P5.6.3)

Inside the existing `Mesh & Material` collapsing block, when the selected
entity has `MeshRenderer`, `shadow_flag_controls_ui` renders two checkboxes
from the current component values. No UI-side copy of the state exists;
selection changes read the new entity's component on the next frame. Without
`MeshRenderer`/`Renderable` the controls are not drawn (no panic).

A click produces `SetMeshRendererShadowFlagCommand` (`entity`, flag enum,
`old`/`new` entire `MeshRenderer`) through `Editor::push_command` and the
shared `HistoryManager`; no direct ECS write from UI and no separate history.
Execute/undo/redo write `new`/`old`; validation fails cleanly for a missing
entity/component. Only the selected flag changes; material path and the other
flag are preserved.

### Shadow policy (P5.6.3)

Blend stays a solid caster (`select_shadow_pipe` → PlainBack/PlainNoCull).
`shadow_casters` and `build_shadow_batches` exclude `cast_shadows = false`;
toggling cast invalidates the cached shadow map. `ShadowFrameState::matches`
compares renderables ignoring `receive_shadows` (the shadow map contents do
not depend on it), so a receive-only edit keeps `shadow_pass_encoded` and
`last_light_uniform`. Main `update()` tracks full renderable equality
separately to sync color model buffers for receive changes without re-encoding
the shadow map. Receive flag travels in `InstanceRaw.object_flags[0]` /
`ModelUniform.object_flags`.

## 8.3 Correctness

### Automated checks (P5.6.4 run)

Environment: Windows, NVIDIA GeForce RTX 5060 Ti, Vulkan backend, release and
debug builds available.

| Check | Result |
|---|---|
| `cargo fmt --check` | PASS |
| `cargo test --all-targets` | PASS: 711 unit + 3 startup = 714 tests, 0 failed, 0 ignored, 0 skipped |
| GPU adapter availability | Present; full test run with `--nocapture` produced 0 `Skipping` / `no adapter` lines — all GPU readback tests executed |
| `.\scripts\verify.ps1` | PASS: fmt, check, test (714), clippy |
| `cargo build --release` | PASS (existing 2 warnings: deprecated winit `create_window`, unused `Result` in old tests) |
| `git diff --check` | PASS |

### Transparent pipeline coverage

- `transparent_pipeline_variants_render_without_validation_errors`: all four
  production transparent pipelines render at their matching sample count
  (1x/4x, Back/NoCull) with no validation errors; 1x and 4x agree within 2/255.
- `transparent_pipeline_does_not_write_depth`: near Blend followed by far
  Blend composites both layers.
- `transparent_pipeline_keeps_depth_testing`: Blend behind Opaque is rejected
  by depth test; Opaque after near Blend passes LessEqual.
- `transparent_pipeline_alpha_compositing`: composite matches the alpha-over
  equation on the readback target.
- `blend_ordering_transparent_depth_and_multiple_transparent_behavior`:
  characterization through production materials and pipelines; explicit draw
  order still changes alpha-over result.
- Pipeline selection matrix (`select_main_pipe`: msaa×wireframe×alpha×sidedness)
  includes transparent 1x/4x/Back/NoCull and MSAA 2x → 4x rule; Opaque/Mask
  selection and pipeline descriptors unchanged.

### Blend sorting coverage

- 12 CPU tests: three depths far-to-near; reversed/shuffled input and repeated
  sort; equal-depth tie-break by full 128-bit mesh AssetId, full material
  AssetId (same high 64 bits, different low 64 bits), and entity bits;
  negative scale; rotation; missing bounds fallback; non-finite bounds-center
  fallback; non-finite translation → `+inf`; NaN no panic and deterministic;
  Main/Viewport parity on the same renderables and equivalent cameras.
- 4 GPU readback tests, all with real sorting and real transparent pipelines:
  two-object composite/order independence; three-object strict far-to-near
  composite; interaction with Opaque depth; equal-depth deterministic
  tie-break using full AssetId low halves. All passed with the adapter present
  and no validation errors.
- Wireframe: covered by existing partition/builder/selection tests
  (`partition_keeps_opaque_mask_batches_before_blend_and_wireframe_individuals`,
  `batch_builder_blend_excluded_and_wireframe_excluded`, pipeline matrix
  `wireframe` branch for Blend). No new GPU wireframe readback test.

### Editor and shadow coverage

- Commands: 2 tests cover cast/receive toggles, independence, undo/redo via
  `HistoryManager`, material path preservation, other entity untouched,
  missing renderer, despawn before execute/undo/redo, refused history push.
- Editor UI (headless egui frames of the production helper): 3 tests cover
  checkbox reflecting ECS value, click → change, click → undoable command on
  selected entity only, selection switch between entities with different
  values, missing `Renderable`/`MeshRenderer` no panic. Verified in GUI smoke
  as well (section 8.3 GUI).
- Shadows: `cast_shadows_flag_toggles_shadow_pass_membership_and_cache` (false
  removes from casters/bounds/shadow batches and invalidates cache; true
  restores); `receive_shadows_flag_reaches_color_flags_without_shadow_cache_invalidation`
  (`object_flags[0]` 1→0→1, cache remains valid, model-buffer sync still sees
  the change); updated `shadow_state_matches_tracks_cast_and_fingerprint_but_not_receive_only`;
  existing GPU `shadow_blend_caster_casts_solid` confirms solid Blend shadow.

### Test-matrix gaps recorded honestly

- No swapchain surface readback exists in unit tests; `render_scene` is
  covered by offscreen-equivalent sequences, shared code paths and surface
  benchmarks, not by direct Main surface pixel readback. `render_scene_to_viewport`
  is the actual production path used by the editor GUI and is exercised there.
- Sorted Blend GPU readback runs on the single-sample offscreen target;
  MSAA 4x is validated for all transparent variants and alpha compositing, but
  the sorted two/three/equal-depth composites were not re-run at MSAA 4x.
- Multi-primitive glTF case is covered by importer hierarchy tests and the
  equal-depth tie-break CPU/GPU tests; no dedicated glTF multi-primitive GPU
  readback test was added in P5.6.
- Main/Viewport actual pixel parity is covered by shared sort/draw-list code
  and CPU parity test; GPU readback uses production-equivalent sequence, not
  both live paths side by side.

### GUI smoke test (P5.6.4)

Run on the release binary with a temporary project copy
(`%TEMP%\p56_gui_smoke`, assets copied; protected project files untouched,
temporary directory removed after the test).

1. Editor launched, default scene (5 actors) loaded, no GPU validation errors.
2. Selected `scene-0` (MeshRenderer, builtin/color): Details shows
   Mesh & Material with `Cast shadows` and `Receive shadows` checkboxes, both
   checked.
3. Unchecked `Cast shadows`: checkbox cleared, Undo enabled, status "Unsaved
   Changes", blue cube's cast shadow removed in viewport.
4. Undo: checkbox checked again, Redo enabled, shadow restored.
5. Redo: checkbox unchecked; then unchecked `Receive shadows` too (both
   unchecked in viewport).
6. Undo/Redo for `Receive shadows`: Undo restored only Receive (Cast stayed
   unchecked); Redo cleared it. Output Log listed `Undo: Set Cast Shadows`,
   `Redo: Set Cast Shadows`, `Undo: Set Receive Shadows`,
   `Redo: Set Receive Shadows` with 0 errors/warnings.
7. Selected `scene-1` with values true/true while `scene-0` stayed false/false;
   switching back to `scene-0` showed false/false persisted.
8. Selected `scene-5` (no MeshRenderer): no Mesh & Material block, no panic,
   Details shows only Transform/Components.
9. Wireframe toggled on and off: all objects drawn in wireframe, no panic.
10. Assigned `builtin/pbr_alpha_blend` to `scene-1`: material info showed
    alpha mode Blend, base color alpha 0.5, updated warning "Blend: sorted
    back-to-front by bounds center; casts solid shadow"; object rendered
    translucent, no panic or GPU errors.
11. No separate Main/Viewport switch control was found in the editor UI;
    the live GUI exercised the Viewport path. Main path was verified by
    automation and surface benchmarks.

## 8.4 Performance

### Methodology

- Hardware: NVIDIA GeForce RTX 5060 Ti, Vulkan, 8 GB host-reported; CPU
  AMD64 Family 25 Model 33 (AMD).
- Build: release. Resolution 640×480. Quality preset High. MSAA 1.
- Paths: Viewport = offscreen `render_scene_to_viewport`; Surface = production
  main surface path (`P55_BASELINE=surface`).
- P5.6.4 verification run parameters (same as P5.6.2 files): warm-up 15,
  measured 60, repetitions 1; `chunk_boundary` 5/15/1; `blend10000` bounded
  20/100/1. Reference individual run: 5/15/1, chunk 1/3/1, blend10000 5/15/1.
- `cpu_transparent_sort`: key preparation + sort CPU only, under
  `perf_instrumentation`, separate from batch prep, buffer prep, submission
  and GPU timestamps.
- `cpu_submit`: CPU time around the render path submission call. Surface
  submit includes frame acquire/present wait and is not pure sort cost.
- `gpu_*`: real per-pass GPU timestamps; missing samples counted, not made up.
- Repetitions = 1 in the P5.6.4 verification runs; results are p50 over
  measured frames pooled per scenario.

### Viewport production — P5.6.4 verification

| Scenario | Objects | Frames | Draw calls | Inst. batches / objects / draws | Transp. visible/sort/draw | CPU sort p50 | CPU batch prep | CPU buffer | CPU submit p50 / p95 | GPU viewport p50 |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| blend100 | 100 | 60 | 100 | 0 / 0 / 0 | 100 / 100 / 100 | 0.004 ms | 0.004 | 0.000 | 0.349 / 0.460 ms | 0.015 ms |
| blend1000 | 1000 | 60 | 1000 | 0 / 0 / 0 | 1000 / 1000 / 1000 | 0.061 ms | 0.037 | 0.000 | 3.211 / 5.715 ms | 0.030 ms |
| blend10000 | 10000 | 100 | 10000 | 0 / 0 / 0 | 10000 / 10000 / 10000 | 1.631 ms | 0.809 | 0.000 | 35.820 / 39.718 ms | 0.155 ms |
| opaque_blend1000 | 1000 | 60 | 501 | 1 / 500 / 1 | 500 / 500 / 500 | 0.025 ms | 0.046 | 0.009 | 1.560 / 2.374 ms | 0.032 ms |
| 10000.shared (opaque guard) | 10000 | 60 | 1 | 1 / 10000 / 1 | 0 / 0 / 0 | 0.000 ms | 2.252 | 0.181 | 7.332 / 20.114 ms | 0.113 ms |
| chunk_boundary (opaque guard) | 65537 | 15 | 2 | 1 / 65537 / 2 | 0 / 0 / 0 | 0.000 ms | 22.450 | 1.407 | 69.425 / 196.520 ms | 0.593 ms |

### Surface production — P5.6.4 verification

| Scenario | Objects | Frames | Draw calls | Inst. batches / objects / draws | Transp. visible/sort/draw | CPU sort p50 | CPU submit p50 / p95 | GPU surface p50 |
|---|---:|---:|---:|---|---|---:|---:|---:|
| blend100 | 100 | 60 | 100 | 0 / 0 / 0 | 100 / 100 / 100 | 0.011 ms | 6.569 / 8.612 ms* | 0.015 ms |
| blend1000 | 1000 | 60 | 1000 | 0 / 0 / 0 | 1000 / 1000 / 1000 | 0.058 ms | 6.536 / 8.257 ms* | 0.028 ms |
| blend10000 | 10000 | 100 | 10000 | 0 / 0 / 0 | 10000 / 10000 / 10000 | 1.564 ms | 31.114 / 44.488 ms | 0.155 ms |
| opaque_blend1000 | 1000 | 60 | 501 | 1 / 500 / 1 | 500 / 500 / 500 | 0.029 ms | 6.590 / 7.509 ms* | 0.031 ms |
| 10000.shared (opaque guard) | 10000 | 60 | 1 | 1 / 10000 / 1 | 0 / 0 / 0 | 0.000 ms | 5.714 / 7.245 ms | 0.113 ms |

\* Surface submit for small scenes is dominated by surface frame acquire/wait
(~6.5 ms), not by sort or draw encoding. GPU surface time is reported
separately.

### Viewport reference individual — P5.6.4 verification (5/15/1)

| Scenario | Draw calls | Transp. visible/sort/draw | CPU sort p50 | CPU submit p50 | GPU viewport p50 |
|---|---:|---|---:|---:|---:|
| blend100 | 100 | 100 / 100 / 100 | 0.004 ms | 0.408 ms | 0.015 ms |
| blend1000 | 1000 | 1000 / 1000 / 1000 | 0.052 ms | 2.776 ms | 0.033 ms |
| blend10000 | 10000 | 10000 / 10000 / 10000 | 1.580 ms | 33.965 ms | 0.155 ms |
| opaque_blend1000 | 1000 | 500 / 500 / 500 | 0.017 ms | 2.316 ms | 0.033 ms |

Reference mode draws every item individually (for example 1000 draws in
`opaque_blend1000`, no instanced batch) but uses the same sorted Blend queue
and transparent pipelines: transparent counters match production.

### P5.6.2 vs P5.6.4 (same methodology)

All new files are in `docs/performance/baselines/`:
`p5.6.4-viewport-production-validation.json`,
`p5.6.4-surface-production-validation.json`,
`p5.6.4-viewport-reference-validation.json`,
`p5.6.4-viewport-production-p555-methodology-validation.json`.

- Viewport blend1000 sort/submit: P5.6.2 0.051/2.390 ms → P5.6.4 0.061/3.211 ms
  (single-run variance; GPU 0.030 ms unchanged).
- Viewport blend10000 sort/submit: P5.6.2 1.591/33.907 ms → P5.6.4
  1.631/35.820 ms (GPU 0.155 ms unchanged; bounded 20/100/1 methodology).
- Viewport opaque_blend1000: P5.6.2 0.021/1.368 ms → P5.6.4 0.025/1.560 ms.
- Surface blend10000 sort/submit: P5.6.2 1.701/31.334 ms → P5.6.4
  1.564/31.114 ms (GPU 0.155 ms).
- Classification: single-repetition noise plus host CPU variation; GPU times
  and counters are identical. No regression evidenced.

### Performance acceptance assessment

- Sort cost: 100 items ≈ 0.004 ms; 1,000 ≈ 0.05–0.06 ms; 10,000 ≈ 1.6 ms
  (about 4% of CPU submit for blend10000; ~5% on Surface 31 ms).
- Blend individual draws: 1000 items add roughly 3.2 ms CPU submit in
  Viewport (blend1000; without instancing), 10,000 items ~35.8 ms; GPU main
  pass remains 0.03–0.155 ms because the 640×480 Blend workload is light.
- Mixed Opaque + Blend (`opaque_blend1000`): 500 Opaque objects stay in one
  instanced batch (1 instanced draw), 500 Blend objects take 500 individual
  sorted draws → 501 total draws; CPU submit 1.56 ms Viewport, sort 0.025 ms.
- CPU sort vs CPU submission vs GPU time: sort is only key-prep + comparator;
  submission includes visible collection, batch preparation, instance-buffer
  uploads, pipeline/bind-group changes and draw encoding; GPU time is measured
  asynchronously by timestamp queries. Surface CPU submit also includes
  acquire/present wait (~6.5 ms floor here) and must not be read as sort cost.
- Opaque guard vs P5.5.5: same-methodology rerun (60/300/3) gives
  `10000.shared` Viewport CPU submit p50 7.102 ms vs historical P5.5.5
  2.061 ms; `chunk_boundary` 61.195 ms vs 20.615 ms. GPU main time is identical
  (0.113 ms / 0.592 ms), instancing counters are identical (1 draw, 10000
  objects), and Blend sorting does zero work in these scenes. All CPU-side
  stages scaled together in the current host session (including unchanged
  visible collection), so the deviation is classified as host/environment
  CPU performance drift plus P5.6 moving partition timing under
  `cpu_batch_prep_ns`; it is not evidence of an instancing or GPU regression.
  The P5.5.5 "within run-to-run noise" criterion could not be confirmed in
  the current environment and remains an open verification caveat.

## 8.5 Limitations

- Center-point sort cannot order intersecting, concave or self-overlapping
  transparent geometry per pixel; equal-center surfaces with different
  visible depths can still composite incorrectly.
- No OIT and no per-triangle/per-pixel sorting.
- Blend color draws remain individual draw calls; transparent instancing is
  not implemented.
- Wireframe is a diagnostic view: Blend is not separately sorted or routed,
  all visible instances draw in snapshot order, transparent counters are zero.
- Blend shadow policy remains solid caster; alpha-tested shadows for Blend
  are not implemented.
- No swapchain surface pixel readback in tests; Main surface path is verified
  through production-equivalent offscreen sequences, shared code and
  benchmarks, not direct swapchain readback.
- Sorted Blend GPU composites were not re-run at MSAA 4x (variants and alpha
  compositing are validated at 4x); no dedicated multi-primitive glTF GPU
  readback test; no GPU Main-vs-Viewport side-by-side readback.
- Wireframe Blend behavior has CPU/pipeline-selection tests but no dedicated
  P5.6 GPU readback test.
- Current editor UI has no explicit Main/Viewport switch; GUI smoke exercised
  the Viewport path only.
- Opaque CPU p50 parity against the P5.5.5 reference could not be confirmed
  within noise in this host session (see 8.4); GPU time and counters match.
- Benchmark verification results use 1 repetition; p95 on the validation run
  shows occasional host scheduling spikes (for example 10000.shared p95
  20.1 ms vs p50 7.3 ms).

## 8.6 Technical debt (non-blocking)

- Existing compiler warnings remain: deprecated winit
  `EventLoop::create_window` and unused `Result` in old tests; not touched.
- Stale comment inside `blend_ordering_transparent_depth_and_multiple_transparent_behavior`
  still says "no back-to-front sort is implemented in P5.6.1" for the
  multi-layer branch; test behavior is correct and other comments were
  updated in P5.6.2/P5.6.3.
- Transparent counters `visible_items` and `sort_items` are both derived from
  the sorted queue length (equal by construction); they document the queue
  size rather than distinct dropped counts.
- `perf_batch_prep_ns` now includes partition timing (P5.6.2), so it is not
  numerically identical to P5.5.5's batch-prep metric.
- Small-scene Surface CPU submit is dominated by frame acquire/wait; benchmark
  reporting could add a separate acquire timer later.
- Preview and transparent pipelines share individual path overhead; material
  preview has no P5.6-specific readback test.
- No dedicated regression tests for multi-primitive glTF Blend ordering or
  GPU MSAA4 sorted composites; listed in 8.5.
- Existing host-session CPU drift makes cross-session CPU p50 comparisons
  unreliable unless measured back-to-back on the same run.

## 8.7 Acceptance decision

**ACCEPTED WITH LIMITATIONS.**

Justification:

- All mandatory functional P5.6 requirements are implemented and verified:
  four transparent pipeline variants with depth write off, depth test on and
  alpha blending; deterministic shared far-to-near sorting with full AssetId /
  entity tie-break and input-order independence; Main/Viewport shared
  preparation and reference-path parity; editor cast/receive controls with
  shared undo/redo; cast excludes/includes shadow pass; receive updates object
  flags without shadow-map invalidation; wireframe and Blend solid-shadow
  policy unchanged.
- All required checks pass: fmt, 714 tests (711 unit + 3 startup, 0 skipped,
  GPU adapter present and 0 GPU test skips), verify.ps1/clippy, release build,
  `git diff --check`. GUI smoke test on a temporary project copy verified both
  checkboxes, undo/redo, selection switching, missing MeshRenderer, wireframe
  and a Blend material object without panic or GPU validation errors.
- Limitations are explicitly documented: center-point sorting, no OIT, Blend
  individual path, wireframe diagnostic order, solid Blend shadow, no
  swapchain readback, the GPU matrix gaps listed in 8.3/8.5, and the
  inconclusive host-session comparison against the historical P5.5.5 opaque
  CPU baseline (GPU time and instancing counters unchanged).
- No blocking defect was found. No source code was changed in P5.6.4; the
  historical P5.5/P5.6.0–P5.6.2 documents, baseline JSONs and protected user
  files are unchanged.
