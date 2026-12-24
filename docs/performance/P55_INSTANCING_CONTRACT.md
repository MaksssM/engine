# P5.5 GPU Instancing — Frozen Contract (P5.5.0, amended P5.5.1, P5.5.2–P5.5.4)

Status: frozen ABI/builder contract; production color instancing landed in
P5.5.2, production shadow instancing in P5.5.4. Baseline measurements:
`docs/performance/baselines/p5.5.0-pre-instancing.json` (non-instanced path;
see Correction provenance below). P5.5.1 added the canonical production ABI,
CPU batch builder and compatibility/culling rules; no production draw call
uses them yet.

## BatchKey

```rust
pub struct BatchKey { pub mesh_id: u64, pub material_id: u64 }
impl BatchKey { pub fn new(mesh: Handle<MeshAsset>, material: Handle<MaterialAsset>) -> Self }
```

- Identity is **handle identity** (`Handle::id()`), not asset revision.
- Pipeline selection is derived from the material plus global renderer state
  (wireframe mode, MSAA sample count, sidedness via `select_main_pipe`), so
  no pipeline field belongs in the key.
- No persistent cross-frame batch caching in Phase 1. Revisions become
  necessary only if such a cache is introduced later.
- Grouping happens per frame in renderer preparation, before submission,
  shared by the main pass and the viewport pass.

## InstanceRaw ABI (frozen, 144 bytes)

`#[repr(C)] pub struct InstanceRaw` in `src/renderer.rs` (canonical since
P5.5.1; `benchmark::P55InstanceRaw` is a compatibility alias re-exporting it,
not a duplicate):

| Offset | Field | Vertex format | Shader location |
|---|---|---|---|
| 0 | `model: [[f32;4];4]` | Float32x4 ×4 | 5, 6, 7, 8 |
| 64 | `normal_matrix: [[f32;4];4]` | Float32x4 ×4 | 9, 10, 11, 12 |
| 128 | `object_flags: [u32;4]` | Uint32x4 | 13 |

- Size 144, alignment 4 (asserted in tests). Stride 144 is far below the
  default device limit `max_vertex_buffer_array_stride = 2048`.
- `object_flags` mirrors `ModelUniform.object_flags: [u32; 4]`
  (`x` = receive_shadows). All three shaders
  (`shader_standard.wgsl`, `shader_fast.wgsl`, `shader_quality.wgsl`) already
  declare `object_flags: vec4<u32>` in the uniform `model_data` block and
  read `receive_shadows` from it in the fragment stage.
- **Shader delta required in P5.5.2 (not done in P5.5.1):** add
  `@location(13) object_flags: vec4<u32>` to `InstanceInput` in all three
  shaders, forward it through a varying, and read `receive_shadows` from the
  varying on the instanced path instead of `model_data.object_flags.x`.
  Vertex stage `vs_instanced` already exists in all three shaders
  (locations 5–12) and does not read `model_data`. No shader declares
  location 13 yet (verified by grep in P5.5.1); no shader was modified in
  P5.5.0 or P5.5.1.
- **Interpolation:** integer varyings (`vec4<u32>`) must use flat
  interpolation in WGSL (`@interpolate(flat)` on the varying). The P5.5.2
  shader edit must declare the flag varying flat in all three variants
  (`shader_standard.wgsl`, `shader_fast.wgsl`, `shader_quality.wgsl`) and
  keep the three `InstanceInput` declarations in sync.

## CPU batch builder (P5.5.1)

`renderer::build_instance_batches(candidates, wireframe_mode)` is a pure CPU
transform over already-cull-filtered candidates
(`renderer::BatchCandidate { instance, alpha_mode }`):

- Opaque and Mask candidates are grouped by `BatchKey`; batch order is
  first-appearance order of the key (a `HashMap` is used only as a key→index
  lookup, never iterated for output), instances keep input order.
- Blend candidates go to `BatchBuildOutput.excluded_blend`; in wireframe
  mode every candidate goes to `excluded_wireframe`. Exclusions are returned
  explicitly, never dropped, so the caller keeps the individual draw path.
- Culling contract: the builder accepts instances the caller already kept;
  it never re-culls and cannot merge an instance the caller excluded.
  Removing one (culled) candidate never affects visible same-key instances.
- Per-instance data: `InstanceRaw` is filled from `global_transform` with the
  same normal-matrix convention as the `ModelUniform` path (shared helper
  `renderer::instance_normal_matrix`); `object_flags[0]` =
  `receive_shadows`, flags[1..] stay 0. Mixed `receive_shadows` inside one
  batch are represented correctly per instance. `cast_shadows` is not
  encoded into instance flags — it stays on `RenderableInstance` for the
  shadow-caster path.
- Chunk metadata (no GPU allocation in P5.5.1): `renderer::chunk_plan(total)`
  splits a count into `(offset, count)` ranges of at most
  `INSTANCE_BATCH_CHUNK` (2^16) and errs (`ChunkOverflowError`) before
  allocating when the total exceeds `u32::MAX`.

## Benchmark correction provenance (P5.5.1)

`docs/performance/baselines/p5.5.0-pre-instancing.json` is the preserved
P5.5.0 artifact and is never rewritten. Two P5.5.0 limitations were fixed
for measurement only: (1) the GPU timestamp drain now polls until every
frame id of a repetition is collected or a 5 s deadline passes (P5.5.0 lost
late samples, e.g. 100.shared viewport 875/900); (2) adapter identity is
recorded from `Renderer.adapter_info` (`adapter.get_info()` captured at
renderer creation in P5.5.1), replacing the P5.5.0 "unavailable via Renderer
API" markers with the actual adapter name/backend/driver when present.
The corrected run is written to a separate file via the `P55_BASELINE_OUT`
environment override:
`docs/performance/baselines/p5.5.0-pre-instancing-correction.json`.
Main-surface-path capture remains unsupported by the offscreen harness
(`render_scene_to_viewport` presents nothing; the hidden window has no
meaningful surface frame), so no main-path numbers are fabricated.

## Buffer and device-limit policy

- Device limits in use: `wgpu::Limits::default()`
  (`max_vertex_buffer_array_stride` 2048, `max_buffer_size` 268435456,
  `max_storage_buffer_binding_size` 134217728 on the baseline host).
- Vertex-buffer (not storage-buffer) instance stream, `VertexStepMode::Instance`.
- No hardcoded 65 535 GPU instance limit is assumed. Buffers are allocated
  in chunks of 2^16 instances to bound reallocation copies; each chunk grows
  geometrically (×2) and is reused across frames. A single draw never exceeds
  its chunk's live instance count; larger batches span multiple draws over
  multiple chunk buffers.
- Instance counts are `u32` end to end; accumulation saturates and any
  overflow/capacity failure must be logged (`tracing::error`), counted in a
  visible renderer counter, and fall back to individual draws — never
  silently truncate instances.
- No per-entity GPU allocations: one stream buffer per chunk, not per entity.

## Phase 1 compatibility contract

| Path | Phase 1 behavior |
|---|---|
| Opaque | Instanced |
| Alpha Mask | Instanced |
| Blend (transparent) | Existing individual draw path |
| Wireframe | Existing individual draw path |
| Shadow pass | Existing per-caster path (Phase 1); instanced in P5.5.4 |
| Main pass + viewport pass | Shared batch builder |

Rationale for staging:

- **Blend** needs its own sorting and depth-write semantics; batching it with
  opaque/mask would change ordering. It is staged separately.
- **Shadow** needs a new instanced vertex entry point (`vs_shadow_instanced`
  does not exist) plus Plain/Alpha-caster variants; staged after the color
  pass proves the batch builder.
- **Wireframe** is a global mode toggle on the same pipelines; instancing it
  changes nothing semantic but adds no value in Phase 1.

## Instrumentation added in P5.5.0

`Renderer` gained five public counters for the last
`render_scene_to_viewport` call (`viewport_draw_calls`,
`viewport_triangles`, `viewport_candidates`, `viewport_culled`,
`viewport_visible`). Definitions: candidates = snapshot renderables;
culled = frustum rejections only; visible = submitted draws (one per visible
instance on the non-instanced path). Shadow note: the viewport path may reuse
the persistent shadow map on steady frames, so shadow counters/GPU samples
reflect the last actual encode; in the baseline run shadow GPU samples were
0/900 per scenario while shadow draw calls matched caster counts.

Baseline highlights (640×480, offscreen viewport path, recorded preset
`Medium`): CPU submit p50 0.088 ms (100) → 0.477 ms (1000) → 10.628 ms
(10000); GPU viewport-main p50 0.016 / 0.029 / 0.157 ms; 10000 entities
submitted 10000 draw calls pre-instancing. Reproduce with
`P55_BASELINE=1 target/release/engine.exe`.

## Production instancing (P5.5.2)

Both production paths now submit Opaque/Mask instances through the frozen
builder with the same semantics as the P5.5.1 CPU builder:

- **Pipelines**: four instanced variants in `MaterialPipelines`
  (`pipeline_instanced_1x`, `pipeline_instanced_no_cull_1x`,
  `pipeline_instanced_4x`, `pipeline_instanced_no_cull_4x`), created in
  `Renderer::new` with the shared explicit pipeline layout, entry point
  `vs_instanced`, and vertex buffers
  `[Vertex::layout(), InstanceRaw layout]` (stride 144, step `Instance`,
  attributes from `instance_vertex_attributes()`). No wireframe instanced
  variants exist: wireframe keeps the individual path.
  `select_instanced_pipe(pipes, msaa4, double_sided)` picks the variant.
- **Shaders**: all three scene variants declare `@location(13)`
  `object_flags: vec4<u32>` in `InstanceInput` and a flat
  `@location(6) @interpolate(flat) object_flags: vec4<u32>` varying in
  `VertexOutput`. `vs_main` forwards `model_data.object_flags`;
  `vs_instanced` forwards the instance attribute; `fs_main` reads
  `input.object_flags.x` for `receive_shadows` on both paths. ADAPTER note:
  wgpu validates pipeline bind groups against the explicit shared layout,
  so instanced draws bind the renderer's zeroed dummy ModelUniform bind
  group (`dummy_model_bind_group`) as group 1; `vs_instanced` never reads
  it. Guarded by `scene_shaders_declare_frozen_instancing_interface`.
- **Buffers**: two separate reusable instance buffers (main, viewport;
  `VERTEX | COPY_DST`), grown geometrically x2 from 1024 instances and
  capped by `device.limits().max_buffer_size / 144`. Separate buffers
  avoid cross-path overwrite hazards (main and viewport submit different
  command buffers). Batches upload as one concatenated `write_buffer`
  per pathcall; each chunk draws with the buffer sliced at the batch byte
  offset and `draw_indexed(.., bot..bot+count)` on the instance range.
- **Partitioning**: per path, visible instances are collected with the
  exact pre-existing skip/cull semantics first; wireframe mode routes
  everything to individuals; otherwise `Blend` stays individual and
  Opaque/Mask go through `build_instance_batches`. Order: instanced
  Opaque/Mask draws first, then individual (Blend/wireframe/fallback)
  draws — no per-frame allocation beyond the collection vectors.
- **Counters**: main pass gains `frame_instanced_batches`,
  `frame_instanced_objects`, `frame_instanced_draw_calls`,
  `frame_instanced_chunks`, `frame_instanced_fallback_batches`,
  `frame_instanced_fallback_objects` (reset in `Renderer::update`);
  viewport gains the matching `viewport_instanced_*` set (assigned per
  call). `viewport_visible` now counts visible instances;
  `viewport_draw_calls` counts actual submission calls (chunk draws +
  individual draws). Benchmark samples/results/JSON gained additive
  `median_instanced_*` fields.
- **Fallback**: capacity overflow, chunk-plan errors, or unresolvable
  batch keys log `tracing::error!`, increment fallback counters, and
  redraw the affected instances through the individual path exactly
  once — never silently truncated. wgpu pipeline creation errors are
  asynchronous and are not claimed to be caught; shader validity is
  covered by the visual/equivalence tests and the baseline CLI run.
- **Shadow**: unchanged per-caster path in P5.5.2 (needs a future
  `vs_shadow_instanced` entry point).

Post-instancing comparison: `docs/performance/baselines/p5.5.2-post-instancing.json`
(same harness/methodology, `instancing_active: true`). Reproduce with
`P55_BASELINE=1 P55_BASELINE_OUT=<path> target/release/engine.exe`.

## P5.5.3 validation (main surface, lifetimes, compatibility, fallback)

- **Main surface validation**: `P55_BASELINE=surface target/release/engine.exe`
  uses the existing `Renderer::new` + `render_scene` + `frame.present()` path on a
  hidden 640x480 winit window (no UI, no second renderer). It runs the five
  benchmark scenarios, records real adapter GPU timestamps for the main pass
  and writes `docs/performance/baselines/p5.5.3-main-surface-validation.json`
  (override with `P55_BASELINE_OUT`). Quick runs: `P55_BENCH_WARMUP`,
  `P55_BENCH_FRAMES`, `P55_BENCH_REPS`. The surface CPU timer wraps the whole
  `render_scene` call, including swapchain acquire/backpressure under Fifo vsync,
  so it is not directly comparable to offscreen viewport CPU-submit times.
  Shadow GPU timestamps show 0 steady-state samples because the shadow pass is
  cached/reused after the first frame.
- **Slice-relative fix**: `draw_indexed_base_instance` now receives base
  instance `0` and slices/binds the instance buffer at the batch offset, so
  instance indices in multi-batch draws are slice-relative. The previous
  global `base_instance` re-added over the already-offset slice; batches after
  the first could read wrong data or trigger validation. Covered by
  `multi_batch_draw_ranges_are_slice_relative_not_double_offset` and the
  viewport run's four-batch `diversity1000` scenario.
- **Buffer lifetime**: main and viewport own separate instance buffers. A GPU
  test (`gpu_queue_write_buffer_ordering_and_dropped_buffer_lifetime`) proves
  wgpu transfers a `write_buffer` at the next `submit` and that a dropped
  buffer survives until submitted work finishes; `ensure_instance_buffer` grows
  geometrically before upload, so pending submissions keep their own buffers.
  Alternating cameras/visibility and resize/ensure paths are covered by the
  existing culling/stream tests and the surface/fallback runs.
- **Pipeline matrix**: `production_instanced_matrix_matches_individual_paths`
  creates real production pipelines (`create_material_pipelines`) for
  standard/fast/quality x MSAA 1/4 x single/double-sided x Opaque/Mask
  visible/Mask discarded x `receive_shadows` false/true (72 combinations) and
  compares instanced vs individual output within visual tolerance.
- **Blend semantics**: ordering is intentional P5.5.2 behavior (instanced
  Opaque/Mask first, then individual Blend/wireframe/fallback in snapshot
  order). There is no back-to-front sort and the production target keeps
  `depth_write_enabled = true` with `ALPHA_BLENDING`. A GPU characterization test
  verifies transparent-in-front-of-opaque and opaque-occludes-transparent
  results, and documents that overlapping transparents depend on draw order
  (back-to-front shows both layers; front-to-back hides the back layer). This
  is a known limitation, not a claim of correct transparency sorting.
- **Fallback fault injection**: test-only `InstanceFaultInjection`
  (`Capacity`, `ChunkPlan`, `BatchKeyFirst`) is checked in `Renderer` through
  `P55_BASELINE=fallback target/release/engine.exe`. All three recoverable
  CPU-side failures report diagnostics on stderr, fall back exactly once, keep
  successful batches intact, and match fallback counters. Pipeline/device-loss
  failures are not simulated.

P5.5.3 baselines: `docs/performance/baselines/p5.5.3-main-surface-validation.json`
and `docs/performance/baselines/p5.5.3-viewport-validation.json` (historical
`p5.5.0-pre-instancing-correction.json` and `p5.5.2-post-instancing.json` are
unchanged).

## Production shadow instancing (P5.5.4)

The shadow pass now submits compatible casters through the same frozen
`InstanceRaw` ABI and chunk policy as the color pass. No shadow filtering,
bias, map format/resolution, or cache/fingerprint redesign was performed.

- **Batching**: `build_shadow_batches` groups casters by the new
  `ShadowBatchKey { mesh_id, material_id, kind }`, where `kind` is the existing
  `ShadowPipeKind` (`PlainBack`, `PlainNoCull`, `AlphaBack`,
  `AlphaNoCull`) previously derived by `select_shadow_pipe`. Mesh and material
  identity are required because vertex/index buffers and the per-material
  alpha-test bind group differ per batch; index format is intrinsic to the
  mesh. Batch order is first-appearance order and instances keep input order.
  Only `cast_shadows` instances batch — non-casters are returned explicitly in
  `excluded_non_casters`. `cast_shadows` is membership, never encoded in
  `InstanceRaw` flags; `object_flags[0]` remains `receive_shadows` allocated by
  the shared `instance_raw_from` helper.
- **Collection parity**: `encode_shadow_pass` still collects casters with the
  exact pre-existing skips (mesh/material resolution, `bounds_allow_draw`,
  model-group presence) before batching. There is no new light-frustum/volume
  cull and no aggregate caster bound. A caster missing its model group goes to
  the individual fallback list, whose helper re-checks the same condition and
  declines, preserving the old not-drawn/not-counted behavior. The material
  fingerprint and `ShadowFrameState` cache keys are unchanged, so invalidation
  semantics are unchanged.
- **Shaders/pipelines**: all three tracked scene shaders
  (`shader_standard.wgsl`, `shader_fast.wgsl`, `shader_quality.wgsl`) gained
  `vs_shadow_instanced` (Plain) and `vs_shadow_uv_instanced` (Alpha, UV
  passthrough for the unchanged `fs_shadow` discard). The individual
  `vs_shadow`/`vs_shadow_uv` entries are preserved for fallback. Four renderer
  pipelines (`shadow_pipeline_instanced`, `shadow_pipeline_instanced_no_cull`,
  `shadow_pipeline_instanced_alpha`,
  `shadow_pipeline_instanced_alpha_no_cull`) reuse the explicit shadow pipeline
  layout and depth/bias state, with buffers
  `[Vertex::layout(), InstanceRaw layout]`. Instanced draws bind the existing
  zeroed dummy model bind group as group 1, then camera/light-uniform/material.
- **Buffer/order safety**: shadow instance data lives in a dedicated reusable
  `shadow_instance_buffer` (`VERTEX | COPY_DST`, geometric x2 growth from 1024
  instances, capped by `max_buffer_size / 144`). A separate slot is required
  rather than reusing the main/viewport color buffers: both production paths
  encode the shadow pass into the same command encoder before the color pass,
  so a later color `write_buffer` before submit could overwrite instance bytes
  still referenced by pending shadow draws. Shadow batches upload once per
  actual encode as one concatenated `write_buffer`; chunk draws bind the buffer
  sliced at the batch byte offset and use slice-relative ranges via
  `slice_relative_draw_range` (the P5.5.3 rule: never re-add the base).
- **Counters**: each actual encode assigns `shadow_instanced_batches`,
  `shadow_instanced_draw_calls`, `shadow_instanced_instances`,
  `shadow_fallback_batches`, `shadow_fallback_casters`, and
  `shadow_individual_draws`; `shadow_pass_draw_calls` remains total actual
  shadow submission calls and `shadow_caster_count` total submitted casters.
  The disabled-pass early return zeroes all of them. On shadow-cache-reuse
  frames `encode_shadow_pass` is not called, so the counters retain the last
  actual encode's values (same caveat as the pre-existing shadow counters).
- **Fallback**: capacity failure, chunk-plan failure, or an unresolvable batch
  key (including the existing test-only `InstanceFaultInjection::{Capacity,
  ChunkPlan,BatchKeyFirst}` gates) logs `tracing::error!`, increments fallback
  counters, and redraws affected casters through the individual shadow path
  exactly once. Asynchronous wgpu pipeline/device errors are not claimed to be
  recoverable. `P55_BASELINE=fallback` now also asserts exact shadow fallback
  counters for all three injected faults.
- **Benchmark forced refresh**: production cache behavior is unchanged.
  `Renderer::invalidate_shadow_for_benchmark` is a benchmark-only pub method
  (production never calls it); the harness honors `P55_FORCE_SHADOW=1` by
  invalidating before every frame so the shadow pass executes and GPU shadow
  timestamps exist. Forced and steady/cached runs are separate JSON files and
  must not be compared as cold-vs-cached equivalents. Historical baseline
  JSONs are never rewritten; use `P55_BASELINE_OUT` for every new run.
  Reproduce the forced P5.5.4 measurement with:
  `P55_BASELINE=1 P55_FORCE_SHADOW=1 P55_BASELINE_OUT=docs/performance/baselines/p5.5.4-shadow-post-instancing.json target/release/engine.exe`.
- **Tests**: CPU builder tests cover key identity/hash, deterministic
  grouping, all four pipe kinds, multi-mesh/multi-material batches, caster
  filtering, mixed cast/receive flag independence, and chunk boundaries.
  Device-level visual tests compare individual vs instanced shadow depth for
  multiple transforms, alpha-mask discard, back-face culling, and a caster
  outside the light volume; they skip with an explicit message when no adapter
  exists and are never reported as passed in that case.

## P5.5.5 performance optimization and validation gap closure

No shader, shadow-filter, bias, blend or renderer-architecture change was made
in this phase. All P5.5.0-P5.5.4 baseline files are preserved unchanged.

### Benchmark-only individual reference mode

`P55_REFERENCE=individual` (with `P55_BASELINE=1` or `P55_BASELINE=surface`)
sets the benchmark-only `Renderer.reference_individual` flag. In that mode the
same release binary, renderer instance, GPU, scenario worlds, camera,
materials, shadow refresh policy (`P55_FORCE_SHADOW`) and quality/preset use
the existing individual draw helpers (`draw_one_individual`,
`draw_one_shadow_caster`) instead of instanced batches for color and shadow.
The flag is false in production; no separate renderer exists. The JSON records
`reference_mode: "individual" | "instanced"` and `instancing_active`.

### P5.5.5 scenarios and metrics

Viewport runs all eleven scenarios; surface runs the five historical core
scenarios. Added stress scenarios: `multimesh1000` (cube + builtin sphere,
500/500), `many_materials1000` (32 distinct materials, 1000 objects),
`mixed_cast1000` (alternating `cast_shadows`), `mixed_receive1000`
(alternating `receive_shadows`), `chunk_boundary` (`INSTANCE_BATCH_CHUNK + 1`
= 65537 objects in one batch, two chunk draws), `culled10000` (10000 objects
behind the camera). The P5.5.5 JSON adds CPU batch/buffer preparation p50/p95,
upload bytes, visible-collect / shadow-fingerprint / shadow-state-compare /
shadow-collect / shadow-encode / draw-encode timers, frame total p50/p95 where
measurable, explicit main/viewport draw calls, `shadow_executed_frames`,
`shadow_cache_hit_frames`, and instance buffer capacity/active/peak bytes and
reallocation counts. Timers are gated by `perf_instrumentation` (benchmark
CLI only) so production frames pay no `Instant` cost.

### Metrics semantics (explicit)

The `shadow_instanced_*`, `shadow_fallback_*`, `shadow_individual_draws`,
`shadow_pass_draw_calls` and `shadow_caster_count` counters still describe
the **last actual shadow encode**. They are not reset on cached frames. New
explicit fields remove the ambiguity:

- `shadow_pass_executed_this_frame`: this render call actually encoded the
  shadow pass (including the disabled-pass early return). This is the only
  condition under which the shadow counters were freshly assigned.
- `shadow_cache_hit_this_frame`: this render call reused the persistent
  shadow map because quality/light/caster/material state matched and the map
  was already encoded.
- `shadow_encode_serial`: increments on each actual encode; compare it
  between frames to detect fresh shadow work.

If the shadow pass is disabled or the directional light does not cast, both
flags are false. `instance_buffer_report()` exposes capacity, active bytes,
peak bytes and reallocations for the main, viewport and shadow buffers.

### Instance buffers and uploads

Capacity policy is unchanged (geometric x2 from 1024, capped by device
`max_buffer_size / 144`, fail-closed fallback). No per-entity GPU allocation,
no buffer overwrite before pending work completes (the P5.5.3 queue-ordering
test remains). P5.5.5 writes each batch directly with one `write_buffer` at
its batch byte offset from the batch's `InstanceRaw` slice, removing the
per-frame concatenation copy and reusable staging buffer. Upload accounting
records active/capacity/peak bytes and reallocation counts. No shrink/GC was
added: measured peak is bounded by the geometric capacity (for example
2.36 MB for 10k instances, 18.87 MB for 65537) and is not excessive.

### CPU batch preparation and correctness fix

Profiling showed batch resolution, per-instance asset lookups, shadow caster
collection and temporary allocations as hotspots after P5.5.4. Changes:

- **UUID low-bit fallback**: `Handle::id()` exposes only the high 64 bits of
  the asset UUID, so `Handle::from_id` cannot reconstruct assets whose UUID
  low half is non-zero (for example random-v4 imported meshes/materials).
  Previously such batches failed resolution and fell back to individual draws
  every frame. `resolve_batch_assets` first tries `Handle::from_id`, then
  resolves the original handles from the batch's first entity candidate with
  identity checks. Builtin handles keep the fast path.
- `build_instance_batches` / `build_shadow_batches`: two-pass construction
  with exact per-batch capacity reservation and a linear key scan for up to
  8 distinct keys (HashMap beyond that). Deterministic first-appearance order
  and per-batch input order are unchanged; output equality tests pass.
- Per-call small asset caches in color visible collection, shadow caster
  collection and material-mode partitioning avoid repeated material/mesh
  manager lookups for shared handles.
- `shadow_material_fingerprint` hashes each distinct material's semantics
  once per call (reusing `fingerprint_material_cache`); entity handle and
  material handle still enter the per-caster sequence. Invalidation
  semantics (`cast_shadows`, movement, material data/texture revision) are
  unchanged.
- `instance_normal_matrix` computes the normal matrix from the upper-left
  3x3 (`Mat3::inverse().transpose()`); mathematically identical for the affine
  renderable transforms and shared by both submission paths.
- `world_space_sphere` takes one square root after selecting the maximum
  squared corner distance.
- Shadow fingerprint computed once per render call and passed into
  `encode_shadow_pass` (no duplicate computation).

Known limitation: `BatchKey`/`ShadowBatchKey` identity remains the frozen
`Handle::id()` high 64 bits. Two distinct assets whose UUIDs share the same
high 64 bits could still collide in one batch (extremely unlikely with random
v4 UUIDs). Fixing that requires a contract/ABI revision (full asset id in the
batch key) and is recorded as technical debt; the resolution fallback cannot
detect a collision because both handles map to the same key.

### Light-space caster culling decision

Not implemented. `build_light_uniform` fits the orthographic light projection
to the sphere enclosing the world-space AABB of all resolved casters:
`light_distance = radius + 10`, ortho XY extent `radius + 1`, depth range
`[0.1, light_distance + radius + 1]`. Every caster AABB is inside that
bounding sphere (the sphere is derived from the union AABB of the same
caster bounds), hence inside the XY extent and depth range with margin. A
conservative rejection test for "entire caster bounds outside the light
volume" therefore never rejects any valid caster; any rejecting rule would
either be a no-op or would remove valid shadows under the current
caster-derived fit. The per-caster bounds validity check is preserved. If
future work switches to a fixed light volume or cascades, conservative
frustum rejection can be revisited with dedicated edge-case tests.

### Blend / transparency (unchanged)

Blend materials still map to the Plain shadow caster pipeline (solid caster),
stay on the individual color path, keep `depth_write_enabled = true` with
alpha blending, and have no back-to-front sort. P5.5.5 does not claim correct
transparent sorting and does not redesign Blend.

### Correctness-gap GPU tests added/verified (RTX 5060 Ti, Vulkan)

- Double-sided / NoCull shadow equivalence (`shadow_instanced_double_sided_nocull_matches_individual`).
- Multiple shadow batches with byte-offset slices and slice-relative ranges
  (`shadow_instanced_multiple_batches_match_individual`).
- Chunk boundary GPU rendering: 65537 instances in one batch (65536 off-screen
  + last instance at center) via `chunk_plan` second chunk (`shadow_instanced_chunk_boundary_second_chunk_draws`).
- Alpha Mask shadow equivalence and back-cull/outside-volume parity remain
  covered by `shadow_instanced_alpha_mask_matches_individual` and
  `shadow_instanced_back_cull_and_outside_light_volume_match_individual`.
- Shadow cache invalidation after caster movement / cast_shadows / material
  fingerprint changes is verified by `ShadowFrameState::matches` CPU tests;
  these are state-machine checks, not GPU readback of a full `Renderer`
  (unit tests cannot create the winit surface).
- Mixed `receive_shadows`/`cast_shadows` per-instance encoding and shadow
  filtering are verified by CPU builder tests and the 72-combination
  production pipeline matrix; mixed casters were also validated through the
  `mixed_cast1000` / `mixed_receive1000` benchmark counters.

### P5.5.5 baselines (new files; historical files untouched)

- `p5.5.5-viewport-production-forced-shadow.json`
- `p5.5.5-viewport-reference-individual-forced-shadow.json`
- `p5.5.5-viewport-production-steady.json`
- `p5.5.5-surface-production-forced-shadow.json`
- `p5.5.5-surface-reference-individual-forced-shadow.json`

Reproduce:

```
P55_BASELINE=1 P55_FORCE_SHADOW=1 P55_BASELINE_OUT=<path> target/release/engine.exe
P55_REFERENCE=individual P55_BASELINE=1 P55_FORCE_SHADOW=1 P55_BASELINE_OUT=<path> target/release/engine.exe
P55_BASELINE=surface P55_FORCE_SHADOW=1 P55_BASELINE_OUT=<path> target/release/engine.exe
P55_REFERENCE=individual P55_BASELINE=surface P55_FORCE_SHADOW=1 P55_BASELINE_OUT=<path> target/release/engine.exe
```

Methodology: 640x480, quality preset High, MSAA 1, 60 warm-up frames, 300
measured frames, 3 repetitions pooled, NVIDIA GeForce RTX 5060 Ti / Vulkan /
release build. Forced shadow refresh executes the shadow pass every frame;
steady runs show cache hits and retained last-encode counters. Surface CPU
timing includes swapchain acquire/Fifo vsync backpressure and is not directly
comparable to offscreen viewport CPU submission.
