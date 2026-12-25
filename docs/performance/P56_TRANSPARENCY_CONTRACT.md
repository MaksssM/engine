# P5.6 — Transparency Correctness Contract (P5.6.0)

Date: 2026-12-24. Base: `master` at
`c232de219b80aa600ad92d996b52c6998644c992` (P5.5 merged, PR #10).
Status: design contract for P5.6.0. No renderer, shader, UI or benchmark code
was changed for this document. P5.6.1–P5.6.4 implement it.

Line references in this document refer to the tree at `c232de2`.

## 1. Scope

P5.6 makes Blend materials render in a deterministic, back-to-front order
without writing depth, on both the Main Surface and the Viewport path, and
exposes the existing per-entity shadow flags in the editor inspector.

Out of scope for P5.6: alpha-tested shadows for Blend materials, OIT,
transparent instancing, mipmaps, GPU cleanup of deleted assets, full AssetId
batch keys, device-loss handling.

## 2. Current state (verified at `c232de2`)

### 2.1 Draw unit and imported multi-primitive models

- The draw unit is the ECS entity with a `Renderable` component
  (`renderer.rs:1446-1450`): one mesh handle and one material handle.
  A single entity produces exactly one draw item (one indexed draw over one
  mesh with one pipeline, `draw_one_individual`, `renderer.rs:17610-17645`).
- glTF meshes with several primitives become one mesh sub-asset per primitive,
  each with its own material (`gltf_importer.rs:1388-1431`,
  `sub_asset_id(root_id, "mesh", mesh_index, Some(primitive_index))`).
  A node with such a mesh receives all primitive sub-assets
  (`gltf_importer.rs:1455-1460`), and hierarchy building emits one child
  entity per primitive sub-asset, each with its own `MeshFilter` and
  `MeshRenderer` (`commands.rs:1051-1078`). They share the parent node
  transform, so their world transforms and depth are identical.
- Consequence: "several draw items of one entity" does not exist at `c232de2`.
  The multi-item case is "several sibling entities of one model with equal
  depth", and the tie-break must handle it.

### 2.2 Blend selection, pipelines, depth convention

- `partition_visible_instances` (`renderer.rs:145-183`) sends Blend and
  wireframe to the individual list; Opaque/Mask become batch candidates.
  The builder never receives Blend (`build_instance_batches`,
  `renderer.rs:1797-1855`).
- `select_main_pipe` (`renderer.rs:13272-13298`) ignores `alpha_mode`.
  Every individual draw (Opaque, Mask, Blend, wireframe) uses a pipeline from
  `create_material_pipelines` (`renderer.rs:13305-13410`):
  `depth_write_enabled: true`, `depth_compare: LessEqual` (`13324-13325`),
  `BlendState::ALPHA_BLENDING` (`13331`), cull Back or None
  (`double_sided`/wireframe variants).
- Depth convention is **not** reverse-Z: scene depth is cleared to `1.0`
  (`renderer.rs:17888` viewport, `18578` main), projection is
  `Mat4::perspective_rh` (`camera.rs:27-29`, `viewport.rs:76-83`,
  `renderer.rs:16659`) or `Mat4::orthographic_rh` (`viewport.rs:70-75`),
  which map near to 0 and far to 1 in wgpu's [0, 1] depth range, and every
  depth state compares `LessEqual`. Smaller depth is closer; `1.0` is empty.
- MSAA: one renderer-wide sample count (`msaa_samples`, clamped to 1/2/4 by
  `set_msaa_samples`, `renderer.rs:16164-16174`); viewport copies it
  (`renderer.rs:17716`, `17784`). Both paths reduce it to a boolean
  `msaa4 = samples != 1` (`renderer.rs:17902`, `18823`), so "2x" uses the 4x
  pipelines. Any new transparent pipeline must follow the same 1x/4x rule.
- Shadow path: `select_shadow_pipe` maps Blend to PlainBack/PlainNoCull
  (solid caster) and Mask to Alpha* (`renderer.rs:13257-13269`).
  `cast_shadows` membership is `shadow_casters` (`renderer.rs:1893-1895`);
  `receive_shadows` travels in `InstanceRaw.object_flags[0]`
  (`renderer.rs:1525-1530`) and `ModelUniform.object_flags`.

### 2.3 Current draw order (non-wireframe)

1. Instanced Opaque/Mask batches (`renderer.rs:18895+` main, `17981+`
   viewport), with per-batch fallback to individual draws on the same frame.
2. Fallback individual Opaque/Mask (`for entity in fallback_instances`,
   `renderer.rs:19065` main, `18156` viewport).
3. `individuals` in snapshot order (`for instance in &individuals`,
   `renderer.rs:19087` main, `18179` viewport). In non-wireframe mode this
   list contains exactly the visible Blend instances.

In wireframe mode (`wireframe_mode == true`) `partition_visible_instances`
puts every visible instance into `individuals` and draws all of them in
snapshot order with wireframe pipelines; no instancing and no batching occur.
`build_instance_batches` also returns `excluded_wireframe` when called with
wireframe mode (`renderer.rs:1797-1801`).

### 2.4 Visibility, culling, fallback, counters

- Visible collection rejects missing material, missing mesh, missing
  model bind group, and invalid bounds (`bounds_allow_draw`, `is_valid`)
  before the visible list; then frustum-culls by `world_space_sphere`
  (`renderer.rs:18828` main loop, `17913` viewport loop).
  Blend instances in `visible` already passed those checks.
- `reference_individual` (benchmark only) forces all visible instances into
  `individuals`; production is false. P5.6 sorting must be applied in both
  modes (the reference mode still draws the same set, in the same sorted
  order) or explicitly documented as a benchmark-only deviation.
- Counters today: `frame_visible`, `frame_draw_calls`, `frame_triangles`,
  `frame_vertices`, `frame_instanced_*`, `viewport_*`. There is no
  transparency-specific counter and no sort timer. Timers are gated by
  `perf_instrumentation` (`reset_perf_frame`, `renderer.rs:17598-17618`) so
  production pays no `Instant` cost.
- Existing GPU validation infrastructure: uploaded offscreen test harness
  (`uploaded_render_ctx`, `renderer.rs:10729`; `render_uploaded_draw_sequence`,
  `renderer.rs:11215`) renders 64x64 offscreen with `COPY_SRC` textures and
  reads pixels back; `blend_ordering_transparent_depth_and_multiple_transparent_behavior`
  (`renderer.rs:12465`) already characterizes the current behavior. A
  production-pipeline matrix test exists (`renderer.rs:10478`). Unit tests
  cannot create the winit surface, so production `render_scene` is covered by
  the offscreen harness and surface benchmarks, not by direct readback of the
  swapchain.

## 3. Pipeline contract

For materials with `AlphaMode::Blend`, outside wireframe mode:

- `depth_write_enabled = false`.
- Depth testing stays enabled: `depth_compare = LessEqual`, format
  `Depth32Float` (matches the normal [0, 1] depth convention).
- `blend = Some(BlendState::ALPHA_BLENDING)`, `write_mask = ALL`.
- The existing opaque and alpha-mask pipelines must not change state.
- New transparent pipeline set: 1x and 4x, single-sided (Back cull) and
  double-sided (no cull). Entry points, vertex layout, bind groups and
  pipeline layout are identical to the individual pipelines.
- Wireframe pipelines keep their current state and scope: wireframe mode is a
  diagnostic view, all visible instances are drawn in snapshot order as
  today; Blend is not separately sorted or routed in wireframe mode.
- MSAA selection follows the existing boolean `msaa4 = samples != 1`.
- Total new pipelines created per shader variant: 4 (1x/4x × Back/NoCull);
  the existing 6 individual + 4 instanced + 4 wireframe variants are
  unchanged.

## 4. Sorting contract

### 4.1 Common function

One pure CPU function, shared by `render_scene` and
`render_scene_to_viewport`, produces the ordered Blend draw list from the
visible Blend instances. It must not allocate per-instance GPU data and must
not depend on snapshot ordering for tie resolution.

Inputs: Blend instances (already visible, already validated), camera position,
camera forward vector (normalized), mesh asset lookup for local bounds.

Camera inputs per path:

- Viewport: `ViewportCamera::position` and `ViewportCamera::forward()`
  (`viewport.rs:36-56`).
- Main: `Renderer.camera_position` and normalized
  `(camera_target - camera_position)`; `set_camera` sets the target to the
  transform's -Z point (`renderer.rs:16540-16544`), matching the view matrix
  `look_at_rh(position, target, Y)`.

### 4.2 Depth key

`depth = dot(world_center - camera_position, camera_forward)`.

`world_center = transform.transform_point3(local_bounds_center)`, where
`local_bounds_center = 0.5 * (bounds.min + bounds.max)` from the mesh's
runtime bounds (`MeshBounds`, `gltf_importer.rs:49-87`). This is the same
scheme as `world_space_sphere` (`renderer.rs:16577-16602`) minus the radius.
The world-space AABB center is not used: rotation can shift it away from the
transformed local center.

Fallback when the mesh has no usable bounds: visible collection already
rejects invalid bounds, so the fallback is only defensive. If bounds are
invalid or the computed `world_center`/`depth` is non-finite, the item is
treated as farthest: `depth = +infinity` (drawn first among transparents).
The fallback uses the transform translation (`transform.w_axis.truncate()`)
only if that translation is finite; otherwise `+infinity`. This rule is
deterministic and never panics.

### 4.3 Order and tie-break

- Sort far-to-near: larger `depth` first (descending).
- Stable tie-break for equal depth (exact f32 equality after the key is
  computed) in this order:
  1. mesh AssetId, full 128-bit value (`Handle::asset_id().0.as_u128()`,
     ascending);
  2. material AssetId, full 128-bit value (ascending);
  3. `entity.to_bits()` (ascending).
- Input index is never a tie-break. Reordering the ECS snapshot of the same
  set of objects must produce the same draw order.
- Rationale for the tie-break: multi-primitive models have sibling entities
  with equal depth; mesh sub-asset ids differ per primitive and are stable
  across reloads, while `entity.to_bits()` is the final fallback for repeated
  primitives that share mesh and material.
- Negative scale: the center of a transformed box is the transform of the box
  center for any affine matrix, including negative scale; the key remains
  valid. Mirroring/winding is already handled by the shaders and culling
  selection and does not change sorting.
- NaN/Infinity transforms: covered by the +infinity fallback above. No
  non-finite value enters the comparator as an ordering key.
- Sorting cost: O(n log n) time, O(n) auxiliary memory, where n is the number
  of visible Blend instances. No GPU work and no per-frame heap caching are
  required beyond the temporary index/entry vector.

### 4.4 Documented limitations

- Center-point sorting is not a correct per-pixel depth order for arbitrary
  geometry. Intersecting transparent surfaces, concave or self-overlapping
  transparent meshes, and two transparent surfaces whose centers have the
  same depth but different visible depths can still render incorrectly.
- There is no per-triangle sort and no order-independent transparency (OIT).
- Blend with `depth_write_enabled = false` means self-overlap inside one
  transparent mesh blends in triangle order; the object no longer occludes
  farther transparent objects by depth.
- Performance is O(n log n) per path per frame for transparent instances.
- The contract does not promise physically correct transparency for arbitrary
  geometry; it promises deterministic far-to-near ordering by transformed
  bounds center.

## 5. Draw order

Non-wireframe mode, both Main and Viewport:

1. Instanced Opaque/Alpha Mask batches (unchanged). Camera/wireframe/light/
   dummy-model bind groups and instance buffer slices unchanged.
2. Individual Opaque/Alpha Mask fallback (batch resolution failure, buffer
   capacity failure, chunk-plan failure) in the existing fallback order.
3. Sorted Blend instances (far-to-near, tie-break per section 4.3), drawn via
   the new transparent pipelines.

Each visible instance is drawn exactly once:

- Blend is never a batch candidate, so it appears only in step 3.
- Opaque/Mask candidates appear either in an instanced batch or in
  `fallback_instances` for that failed batch, never in both; `individuals`
  holds only Blend in non-wireframe mode (`partition_visible_instances`).

Wireframe mode keeps today's order: every visible instance is drawn
individually in snapshot order with wireframe pipelines. No Blend sort is
applied; this is a documented exception of the diagnostic view.

`reference_individual` (benchmark only) keeps the same partition and sort
steps; only instanced batches are replaced by individuals. P5.6.2 must
preserve that the set of drawn instances and the Blend order match the
production path.

## 6. Shadow policy

- Blend keeps the solid caster behavior: `select_shadow_pipe` maps Blend to
  PlainBack/PlainNoCull (`renderer.rs:13257-13269`). No alpha-tested shadow
  pipeline is added for Blend in P5.6.
- `cast_shadows` controls participation in the shadow pass. Non-casters are
  excluded from bounds collection, shadow batches and individual shadow draws
  (`shadow_casters`, `renderer.rs:1893-1895`; `build_shadow_batches`,
  `renderer.rs:1644-1690`). Changing it invalidates the shadow cache through
  the renderable equality in `ShadowFrameState`.
- `receive_shadows` controls shadow sampling per instance/entity
  (`object_flags[0]`, shaders `input.object_flags.x`). It does not change the
  shadow map.
- Alpha-tested shadows for Blend materials are explicitly out of P5.6.
- Editor controls: the renderer already honours both flags, and the snapshot
  reads them from `Option<&MeshRenderer>` (absent means true/true;
  `renderer.rs:2210-2211`). The inspector currently shows them as read-only
  text (`editor.rs:8576-8592`). `MeshRenderer` fields are public
  (`core/components.rs:63-75`). A small undoable command modelled on
  `SetMeshRendererMaterialCommand` (`commands.rs:1332-1398`) can set both
  flags without a large refactor; a checkbox pair in the same inspector block
  (`editor.rs:8576+`) is enough. No new command type beyond that is required.
  The existing Blend warning text (`editor.rs:8567-8572`) must be updated when
  the transparent pipeline lands.

## 7. Test matrix

All GPU tests use the existing offscreen readback pattern (64x64 RGBA8
texture with `COPY_SRC`, readback buffer with `MAP_READ`); CPU sorting tests
are pure unit tests. `O` = opaque material, `B`/`G` = Blend materials with
alpha 0.5, `E` = entity/primitive.

| # | Case | Setup | Expected result |
|---|---|---|---|
| 1 | One transparent over opaque | O at z=0, B in front at larger camera-space z | Center pixel is blended B over O; depth test passes; exactly 2 draws |
| 2 | Two overlapping Blend objects | G behind at z=0, B in front at z=+0.5, both in visible list | Both layers composite; center pixel matches back-to-front blend result |
| 3 | Same two, reversed input order | Same world, snapshot lists B then G | Identical pixel and identical draw order as #2 (order independent of input) |
| 4 | Blend in front of opaque | B nearer than O | B blends over O |
| 5 | Blend behind opaque | O nearer than B | O occludes B; B does not tint the opaque pixel; B is still drawn (or rejected by depth test) |
| 6 | Two Blend objects with equal depth | Two Blend entities same depth (e.g. sibling primitives or explicit tie); run both input orders | Deterministic order by tie-break (mesh id, material id, entity bits); pixel and order identical across input orders |
| 7 | Several Blend objects at different distances | 3+ Blend objects at increasing depth, shuffled input order | Draw order strictly far-to-near; pixel equals back-to-front sequence; O(n log n) ordering verified |
| 8 | Multi-primitive model | glTF model with ≥2 primitives, one Opaque and one Blend (or two Blend) | Each primitive is a separate entity/draw item; primitives with equal depth are ordered by the tie-break; opaque path unchanged |
| 9 | Blend with double-sided material | Blend material `double_sided = true`, quad viewed from back side | Transparent no-cull pipeline renders the face; sort key unchanged; matrix of transparent variants (1x/4x × cull/no-cull) has no validation errors |
| 10 | Blend in wireframe mode | `wireframe_mode = true` with Blend + Opaque | Existing behavior: all visible instances drawn individually with wireframe pipelines in snapshot order; no sort, no instancing |
| 11 | Blend with `cast_shadows = false` | Blend entity with `cast_shadows` off, directional light casts | Entity absent from shadow pass (counters and shadow draw calls); still drawn in color pass |
| 12 | Main and Viewport parity | Same `RenderSnapshot` and equivalent camera on Main and Viewport | Identical Blend draw order and composited result within tolerance; `render_scene` and `render_scene_to_viewport` counters agree on Blend draws |
| 13 | MSAA variants | Cases 1, 2, 6 with MSAA 1 and MSAA 4 | Both composite; no validation errors; transparent pipeline selected by `msaa4` rule |
| 14 | Invalid/non-finite bounds or transform | Defensive CPU test with NaN/Inf transform or invalid bounds | Non-finite depth mapped to +infinity; no panic; deterministic tie-break |

CPU-only sort tests (P5.6.2): deterministic output, reversed input, equal
depth, negative scale, NaN/Inf, 0/1/n instances, tie-break stability.

Existing tests that must keep passing: `blend_ordering_transparent_depth_and_multiple_transparent_behavior`
(must be updated in P5.6.2 to the new expected back-to-front behavior),
`production_instanced_matrix_matches_individual_paths`,
`shadow_state_*`, P5.5 fallback/gpu-queue tests, and the pipeline matrix tests.

## 8. Benchmark methodology and baseline

### 8.1 What exists at `c232de2`

- GPU benchmark CLI: `P55_BASELINE=1` (viewport), `P55_BASELINE=surface`
  (main surface), `P55_BASELINE=fallback`; optional `P55_FORCE_SHADOW=1`,
  `P55_REFERENCE=individual`, `P55_BASELINE_OUT=<path>`,
  `P55_BENCH_WARMUP/FRAMES/REPS` (`main.rs:43-52`,
  `docs/performance/P55_INSTANCING_CONTRACT.md`).
- Scenarios (`GpuBenchScenario`, `benchmark.rs:227-305`): `100.shared`,
  `1000.shared`, `10000.shared`, `diversity1000`, `culled1000`,
  `multimesh1000`, `many_materials1000`, `mixed_cast1000`,
  `mixed_receive1000`, `chunk_boundary`, `culled10000`. All use
  `AlphaMode::Opaque` benchmark materials (`benchmark.rs:915-930`); there is
  no Blend scenario.
- Existing counters include draw calls, triangles, candidates, culled,
  visible, instanced/fallback batches, per-stage CPU timers, GPU pass
  timestamps, instance buffer stats and shadow cache flags.

### 8.2 Baseline gap

A Blend CPU/draw-order baseline **cannot be measured without source changes**
at `c232de2`:

- No benchmark scenario creates Blend materials.
- There is no transparent counter and no sort timer.
- `perf_batch_prep_ns` measures only batch construction; a Blend-only scene
  has no batch candidates and therefore no measured preparation work.
- The sort itself does not exist yet, so its cost cannot be timed.

`target/release/engine.exe` from the P5.5.5 run exists in the workspace, but
running it would only reproduce opaque scenarios and is not a Blend baseline.
No new baseline JSON is created in P5.6.0.

### 8.3 Regression guards from existing P5.5.5 baselines

These opaque numbers (RTX 5060 Ti, Vulkan, release, 640x480, High, MSAA 1,
60 warm-up / 300 measured / 3 repetitions pooled) are the reference that
P5.6 must not regress:

| Path / scenario | P5.5.5 production CPU p50 | Source |
|---|---:|---|
| Viewport 10000.shared forced shadow | 5.529 ms | `p5.5.5-viewport-production-forced-shadow.json` |
| Viewport 10000.shared steady | 2.061 ms | `p5.5.5-viewport-production-steady.json` |
| Viewport chunk_boundary forced | 46.782 ms | `p5.5.5-viewport-production-forced-shadow.json` |
| Surface 10000.shared forced shadow | 4.542 ms | `p5.5.5-surface-production-forced-shadow.json` |
| Viewport 10000.shared individual reference | 60.205 ms | `p5.5.5-viewport-reference-individual-forced-shadow.json` |

CPU submission time is not frame time or FPS. Historical baseline files are
never modified or overwritten.

### 8.4 Minimal extension proposed for P5.6.1/P5.6.2

- Add Blend scenarios to `GpuBenchScenario`: `blend100`, `blend1000`,
  `blend10000` (grid with one Blend material, alpha 0.5), plus a mixed
  `opaque_blend1000` (opaque and Blend interleaved) to prove the opaque path
  is unchanged.
- Add counters: `frame_transparent_draws`, `viewport_transparent_draws`,
  `frame_transparent_instances`, `viewport_transparent_instances`.
- Add a gated timer `perf_transparent_sort_ns` (only under
  `perf_instrumentation`) and record it as `median_transparent_sort_ms` in
  benchmark JSON; add `median_transparent_draw_calls`.
- Record a new baseline file per run with `P55_BASELINE_OUT`
  (for example `p5.6.x-viewport-transparent-production.json`) and never
  rewrite P5.5 files.
- Main and Viewport are both measured; `P55_REFERENCE=individual` must draw
  the same sorted Blend set so the reference comparison stays meaningful.

## 9. Acceptance criteria for P5.6

- Transparent pipeline exists for 1x/4x × Back/NoCull; Blend uses it in Main
  and Viewport; opaque/mask pipeline state and instancing path unchanged
  (pipeline matrix tests and P5.5 tests pass).
- Blend draw order is deterministic far-to-near by bounds-center depth with
  the documented tie-break, independent of snapshot input order; the same
  function is used by both paths.
- GPU readback tests in the matrix pass for both Main-equivalent and
  Viewport-equivalent sequences, including reversed input and equal depth.
- `cast_shadows` / `receive_shadows` are editable in the inspector with
  undo/redo; Blend shadow policy remains solid and is documented.
- Wireframe behavior is unchanged and covered by a test.
- No regression of P5.5 instancing: existing tests pass, opaque benchmark
  CPU p50 stays within run-to-run noise of the P5.5.5 reference.
- Documentation updated; historical P5.5 documents and baseline JSON files
  unchanged; `cargo fmt --check`, `cargo test --all-targets`,
  `scripts/verify.ps1`, `cargo build --release`, `git diff --check` pass.

## 10. Phased plan

### P5.6.1 — Transparent Pipeline

- Scope: create transparent individual pipelines (1x/4x × Back/NoCull) with
  `depth_write_enabled = false`, `LessEqual`, `ALPHA_BLENDING`; route Blend
  individual draws to them; keep wireframe and opaque/mask untouched.
- Modules: `src/renderer.rs` (pipeline structs, `create_material_pipelines`,
  `select_main_pipe` or a new `select_transparent_pipe`,
  `draw_one_individual`, tests).
- Dependencies: P5.6.0.
- Tests: transparent variant matrix (MSAA 1/4 × cull/no-cull), updated
  `draw_one_individual` tests, existing opacity/mask matrix.
- Acceptance: Blend renders without writing depth; opaque/mask pipelines and
  shaders unchanged; no validation errors.
- Regression risk: medium (shared pipeline struct); mitigated by keeping new
  fields additive and selecting transparent only for `AlphaMode::Blend` in
  non-wireframe mode.

### P5.6.2 — Deterministic Back-to-front Sorting and Draw Order

- Scope: implement the shared pure sort function (section 4), split
  non-wireframe individuals into sorted Blend; order instanced → fallback →
  sorted Blend in both paths; add transparent counters and gated sort timer;
  update the characterization test.
- Modules: `src/renderer.rs` (sort function, visible collection -> draw lists,
  counters, tests), `src/benchmark.rs` (scenarios + JSON fields).
- Dependencies: P5.6.1.
- Tests: section 7 cases 1–9, 12–14; CPU sort unit tests; updated
  `blend_ordering_transparent_depth_and_multiple_transparent_behavior`.
- Acceptance: order independent of input order; back-to-front composition
  verified by GPU readback; Main/Viewport parity; no double draws; opaque
  counters unchanged.
- Regression risk: medium (draw order in both paths, benchmark JSON schema);
  mitigated by shared sort function, new counters being additive, and P5.5
  reference scenarios unchanged.

### P5.6.3 — Shadow Policy and Editor Controls

- Scope: keep Blend solid caster; add editable `cast_shadows` and
  `receive_shadows` in the inspector with an undoable command; update Blend
  warning text; add tests for flag toggling and shadow participation.
- Modules: `src/commands.rs` (new command), `src/editor.rs` (inspector),
  `src/renderer.rs` (tests only for flag semantics), `src/core/components.rs`
  (no change expected).
- Dependencies: P5.6.1 (warning text), independent of P5.6.2.
- Tests: command execute/undo/redo; inspector state tests; renderer snapshot
  flag propagation; Blend caster GPU test with `cast_shadows` off.
- Acceptance: both flags change from the editor and persist across undo/redo;
  shadow map excludes non-casting entities; solid Blend shadow policy
  documented.
- Regression risk: low (UI/command additive).

### P5.6.4 — GPU Validation and Acceptance

- Scope: full matrix GPU tests, Blend benchmark scenarios in Viewport and
  Surface, forced/steady and reference runs, regression check against P5.5.5
  opaque baselines, new baseline JSON files, acceptance record and contract
  amendments.
- Modules: `src/renderer.rs` (tests), `src/benchmark.rs`,
  `docs/performance/` (new files only).
- Dependencies: P5.6.1–P5.6.3.
- Tests: all section 7 cases; `cargo fmt --all -- --check`,
  `cargo test --all-targets`, `scripts/verify.ps1`, `cargo build --release`,
  `git diff --check`.
- Acceptance: section 9 criteria; new baselines recorded; P5.5 files
  unchanged; protected user files unchanged.
- Regression risk: low (validation and docs), provided historical files are
  never rewritten.

## 11. Open decisions before P5.6.1

1. Tie-break ordering: proposed mesh id → material id → entity bits. Confirm
   whether material before mesh is preferred; either is deterministic.
2. Whether `reference_individual` benchmark mode sorts Blend by the same
   function (proposed: yes) or keeps snapshot order.
3. Whether the Blend warning text becomes "Blend: sorted back-to-front by
   object; overlapping surfaces may be approximate" or similar in P5.6.1 or
   P5.6.3.
4. Whether `blend10000` is included in the first benchmark extension or only
   100/1000, depending on harness runtime cost.
5. Whether a future P5.7 should add alpha-tested shadows for Blend; not part
   of P5.6.
