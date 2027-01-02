# Rust Engine — Architecture

## Overview

Rust Engine is a native 3D engine and editor written in Rust. Stack: `winit` (window), `wgpu` 27 (rendering), `egui` 0.33 (UI, embedded in the winit/wgpu loop), `bevy_ecs` 0.16 (ECS), `glam` (math), `ron`+`serde` (scenes), `gltf` (import), `image` (textures).

Architecture: ECS (bevy_ecs) -> RenderSnapshot -> Renderer (wgpu). The renderer owns all GPU resources. ECS does not store low-level GPU objects, only `Handle<T>`.

## Project path contract (RE-005 P5.2.7)

The application resolves one immutable `ProjectPaths` context before creating the
window. Discovery precedence is `--project`, `ENGINE_PROJECT_DIR`, then the
nearest ancestor containing `assets/`; unresolved roots fail fast rather than
silently using the process CWD. The context owns absolute paths for the project
root, lowercase `assets/` database/scenes, capitalized `Assets/Imported` and
`Assets/Cache` storage, and `editor-layout.ron`. Production database/storage
operations receive this context; persisted internal paths are relativized to the
project root on database save and legacy relative paths are rebased on load.
External glTF resources remain relative to their source package and are not
re-anchored to the project root.

Persisted `internal_path` policy (P5.2.7.2): the computed managed location
derived from `(AssetId, AssetType)` is authoritative for all payload I/O.
Contained absolute paths are rebased to the current root in memory and
relativized on save; contained relative paths are rebased on load. External
or escaping persisted paths (absolute outside the root, `..` relatives,
sibling-prefix tricks, symlink escapes) are preserved verbatim in metadata,
recorded in `AssetDatabase::external_internal_path_assets` with a warning,
and never read, written, deleted, or auto-migrated — payload restore still
runs only from the computed managed location, and recovery is reimport from
the (possibly external) `source_path`. Managed storage operations resolve
every path component through one containment gate
(`AssetStorage::resolve_managed_path`) that rejects symlinks and Windows
reparse points (junctions included) before any I/O, and atomic writes use a
checked-parent variant that never creates directories along unchecked paths.
This defends completely against pre-existing reparse points but is not
TOCTOU-race-free against a concurrent local writer. Index `file_path`s are
relativized on save and rebased on load like database paths. The renderer
sync hot path receives `&ProjectPaths` explicitly; context-free legacy
matchers/resolvers are `#[cfg(test)]`-only.

## Data flow

```
ECS World
  └─ Renderable + GlobalTransform + Visible
        │
        ▼
collect_render_snapshot / collect_visible_renderables
        │
        ▼
RenderSnapshot (renderables, camera, directional_light)
        │
        ▼
Renderer::update (upload meshes/materials/textures on demand)
        │
        ▼
Frustum culling (render_scene / render_scene_to_viewport)
        │
        ▼
Main pass + UI pass
```

## Subsystems

### ECS / Components

- `Renderable { mesh: Handle<MeshAsset>, material: Handle<MaterialAsset> }` — component.
- `GlobalTransform`, `Transform`, `Visible`, `CameraMarker`, `Light`.
- `collect_render_snapshot` and `collect_visible_renderables` — gather renderable entities.

### Runtime Scheduler (P6.2)

- `src/runtime/schedules.rs` owns five native `bevy_ecs::Schedule` phases (`Startup`, `FixedUpdate`, `Update`, `PostUpdate`, `Shutdown`) with explicit labels, `ExecutorKind::SingleThreaded`, and a reusable `RuntimeRegistration` recipe. It owns no World and no Play/Stop lifecycle.
- `GameLoop` runs `FixedUpdate`/`Update` only in `Playing`, runs native `PostUpdate` every frame, and delegates transform propagation to the single built-in system in `PostUpdate/TransformPropagationSet`. User PostUpdate systems are skipped in `Editor`; `Startup`/`Shutdown` remain explicit until P6.3.
- `PostUpdate` order is `PreTransformSet -> TransformPropagationSet -> PostTransformSet`. The old `SystemScheduler`, `SystemStage`, `FnSystem`, `SystemTiming`, and duplicate schedules in `Ecs` were removed. See `docs/architecture/P6_GAMEPLAY_SCHEDULER.md`.

### Renderer (`src/renderer.rs`)

- `Renderer` owns: device, queue, surface, pipelines, asset managers, textures.
- `CameraUniform { view_proj, camera_pos }` — PBR-aligned (Phase 6.3).
- `ModelUniform { model, normal_matrix, object_flags }` — object_flags.x = receive_shadows.
- `PbrMaterialUniform { base_color_factor, emissive_and_cutoff, pbr_factors, flags }` — flags.x = texture mask, flags.y = alpha mode (0 opaque/1 mask/2 blend), flags.z = double-sided.
- `Vertex { position, color, normal, uv, tangent }` — full PBR layout (Phase 6.3).
- `MeshAsset { vertex_buffer, index_buffer, index_count, vertex_count, index_format, bounds, model_layout, model_buffers, model_bind_groups }`.
- `MaterialAsset { pipeline variants, material uniform buffer, 11-binding bind group + layout, alpha_mode, double_sided, alpha_cutoff, base_color_factor, texture_asset_ids[5], texture_revisions[5], texture_views[5], material_sampler }` (CPU material semantics and the exact active texture revision per slot are retained for shadow pipeline selection/rebuilds and diagnostics).
- `TextureAsset { texture, view, sampler, bind_group, width, height, mip_levels, is_srgb, is_normal_map, revision }`.
- `RenderableInstance { entity, renderable, global_transform, cast_shadows, receive_shadows }`.
- `RenderSnapshot { renderables, camera, directional_light, directional_light_casts }`.

### Directional Shadow Mapping (RE-002, hardened in RE-004)

- Single physical `Depth32Float` shadow texture with usage `RENDER_ATTACHMENT | TEXTURE_BINDING` (wgpu 27 allows combined usage; the constraint is no simultaneous attachment + sample in the same pass), `mip_level_count: 1`, created once and recreated only on resolution change via `set_shadow_map_resolution` (guarded by `shadow_texture_needs_recreation`; quality-only changes go through `set_shadow_quality` and do not recreate). Two views of the same texture are kept: attachment (`shadow_depth_view`) and sampling (`shadow_sample_view`, bound in the main light group). Final resolution is clamped to `[256, max_texture_dimension_2d]`.
- Resolutions are two independent axes. `ShadowQuality` override → resolution: Disabled → retains preset resolution (no zero-sized texture; pass skipped), Low 1024, Medium 2048, High 3072, Ultra 4096. `QualityPreset` pairs them: Low→Low/1024, Medium→Medium/2048, High→High/3072, Ultra→Ultra/4096 (`quality.rs`).
- Light matrix (`build_light_uniform`): the world AABB union of drawable casters (snapshot renderables with `cast_shadows`, valid finite mesh bounds, and a present material — `compute_shadow_caster_bounds`) is sphere-fitted: center = AABB center, radius = half-diagonal, eye at `center − dir·(radius+10)`, square ortho `±(radius+1.0)`, near 0.1. No casters or non-finite center/radius → fixed ±8 fallback and shadow-valid = 0. There is **no** camera-frustum/receiver fitting and **no texel snapping**: receivers outside the caster sphere fall outside the light frustum and are treated as lit (known limitation; texel swimming is possible when casters move).
- `encode_shadow_pass` runs before the main pass in both `render_scene` and `render_scene_to_viewport`, but only when the persistent map is stale (see below); the asset-preview path never encodes shadows (shadow-disabled light). Caster membership is exactly `cast_shadows` plus drawable resources (mesh + material + model bind group present, usable bounds); no frustum culling applies to casters. `frame_shadow_casters` is set from the recorded caster count in `render_scene`.
- Pipelines: four depth-only shadow pipelines share one module (the active variant shader selected at construction) and one 4-group layout — camera(0), model(1), light-uniform-only(2, VERTEX), material(3): plain Back-cull (`vs_shadow`, no fragment), plain NoCull, alpha-tested Back-cull (`vs_shadow_uv` + `fs_shadow`), alpha-tested NoCull. Selection is per caster from CPU material metadata: Mask → alpha pipelines, everything else → plain; double-sided → NoCull variants. Depth bias constant 2 / slope 2.0 on all.
- Alpha semantics (RE-004): material flags are packed by the pure `pack_material_flags` helper into the layout the shaders read — `flags[0]` texture-presence bits, `flags[1]` alpha mode (0 opaque / 1 mask / 2 blend), `flags[2]` double-sided. `fs_shadow` mirrors the main pass exactly: alpha = base-color factor alpha × base-color texture alpha when the texture flag is set (explicit level 0), discard iff mode is Mask and alpha < cutoff (`emissive_and_cutoff.w`). **Blend keeps the pre-existing solid-caster semantics in the shadow pass** (plain pipeline, no discard) — transparent shadows are a documented non-goal. Note the packing fix also makes Blend materials render with alpha < 1 in the main pass (previously forced opaque); the main pipelines always blend with depth-write on and no transparency sorting, so overlapping Blend surfaces can self-occlude — pre-existing pipeline design, unchanged by RE-004. Double-sided materials select NoCull variants in both the shadow pass and (since RE-005) the main pass via `select_main_pipe`, so back faces reach the shader's normal flip in both. Material CPU metadata (`alpha_mode`, `double_sided`, cutoff, factor, base-color texture handle + views/sampler) is retained on `MaterialAsset` at upload.
- Main-pass sampling bindings live in the light group: binding 0 = light uniform (VERTEX|FRAGMENT), binding 1 = `texture_depth_2d` (FRAGMENT), binding 2 = `sampler_comparison` (FRAGMENT, Linear, `LessEqual`, ClampToEdge). The shadow pass instead binds a uniform-only group 2 (VERTEX) sharing the same light buffer, avoiding attachment+sample in one pass.
- PCF: gated on shadow-valid (`light.params.w > 0.5`, set only when quality enabled ∧ light casts ∧ usable caster bounds exist), per-object receive flag, UV ∈ [0,1] and projected z ∈ [0,1]. Sample counts come from `ShadowQuality::filter_settings()` via the light uniform (Disabled 0, Low 4, Medium 9, High 16, Ultra 25; radius 1.0 texel for every enabled tier); shaders use fixed-trip 5×5 loops with `textureSampleCompareLevel` (FXC-safe) and a fixed −0.002 depth offset. Texel size is dynamic via `textureDimensions`.
- ECS integration: `MeshRenderer.cast_shadows` flows through `RenderableInstance.cast_shadows` (default true when no `MeshRenderer`). `MeshRenderer.receive_shadows` is wired the same way into `ModelUniform.object_flags.x` (cache key includes the flag). `Light.cast_shadows` is honored via `RenderSnapshot::directional_light_casts` (no directional light → fallback light casts): when false, no shadow pass is encoded and sampling is invalid, while direct lighting from that light remains.
- The shadow map is persistent across frames. `Renderer::update` stores `ShadowFrameState` (visible renderables incl. cast/receive flags + directional light + its cast flag + shadow quality + a material fingerprint) and `render_scene`/`render_scene_to_viewport` re-encode only when that state changes. The fingerprint hashes caster material semantics behind their handles (alpha mode, double-sided, cutoff, base-color factor alpha, base-color texture handle + revision), so in-place material/texture edits invalidate even when handles are unchanged. Camera movement, window resizing and post-processing do not re-rasterize static casters. Explicit invalidations additionally fire on mesh/material/texture uploads, pending model-upload application, newly created model bind groups, shadow quality/resolution changes, and asset lifecycle paths (`invalidate_asset`, `unload_asset`, `forget_mesh_path(s)`). Texture re-upload rebuilds dependent material bind groups against the new view. Known limitation: texture/material *file* changes that never trigger a re-upload through `upload_material`/`upload_texture` (e.g. the current `sync_world_renderables` path, which does not upload materials/textures at all) cannot be detected — runtime glTF materials currently resolve to builtins/fallbacks unless uploaded via `upload_material`.
- `ShadowFrameState::refresh_from_snapshot` reuses the recorded renderable `Vec` when the state changes, so animated scenes do not allocate a new state buffer every frame. Applying a deferred model upload also invalidates the map, because a caster that was skipped for a missing model buffer becomes drawable.
- `sync_mesh_transform` caches the last uploaded transform per `(mesh, key)` in `model_transforms`; static entities skip the normal-matrix inverse and uniform write. `process_gpu_cleanup` drops cache entries together with their buffers.
- The per-frame model-buffer sync in `update` runs only when the shadow state changed (which covers renderables, transforms and the light). Pending uploads still invalidate that state when they complete, so a newly drawable caster is handled on the next frame. GPU cleanup keeps the last living key list and skips its full resource scan while the list is unchanged; pending uploads are retried every frame regardless.
- `RenderSnapshot::collect_from` reuses the renderable `Vec`'s capacity, and the app keeps a persistent snapshot plus GPU-key buffer across frames. The editor viewport skips model/light re-upload when it reuses the frame-start snapshot (`snapshot_changed == false`). `sync_world_renderables` reuses a scratch entity list, so the per-frame viewport scan does not allocate.

### GPU Profiler (RE-003)

- Lives inside `Renderer` (GPU resources stay renderer-owned; ECS stores no GPU objects). At device creation `TIMESTAMP_QUERY` is added to the existing `required_features` only when `adapter.features()` exposes it (`renderer.rs`); `TIMESTAMP_QUERY_INSIDE_ENCODERS`/`_INSIDE_PASSES` are deliberately not requested. The timestamp period (`Queue::get_timestamp_period`, ns/tick) is cached once. Unsupported adapter ⇒ no query/readback resources, no timestamp writes, no `device.poll` for profiling, and all GPU timings stay `None`.
- Three pre-created ring slots, each with its own `QuerySet` (`QueryType::Timestamp`, count 8), a Resolve buffer (`QUERY_RESOLVE | COPY_SRC`, 1024 B = 4 pairs × 256 B `QUERY_RESOLVE_BUFFER_ALIGNMENT` regions) and a separate Readback buffer (`MAP_READ | COPY_DST`). Fixed query pairs: Shadow 0/1, Viewport Main 2/3, Surface Main 4/5, Post 6/7. A pair is written at most once per frame; unwritten pairs are never resolved.
- Timestamp writes are attached to the Shadow, Viewport Main, Surface Main and Post passes only when profiling is active and a slot is free (busy ring ⇒ that frame is skipped; never overwrites a recorded pair). Shadow claim happens only when the shadow pass actually encodes, so a reused persistent shadow map leaves `shadow_ms = None`, not zero.
- `Renderer::finish_gpu_frame` is called by the app once per CPU frame after the last measured submission (surface pass and editor viewport pass are both submitted by then; queue order guarantees the writes execute before resolve/copy). It resolves only recorded pairs into the slot, copies resolve→readback, submits, then starts `map_async` (callback only stores the result). Collection is non-blocking: one `device.poll(PollType::Poll)` per frame when results are pending, then read + `unmap` + slot release. Mapping errors free the slot without publishing. No `PollType::Wait` in production.
- Frame attribution: `PerformanceMonitor::begin_frame` allocates a monotonic frame id for every begun frame (never reused for the monitor's life — not after disable, missing snapshot, eviction, `Clear History`, or `reset()`). The snapshot created by `end_frame` carries that id; the renderer returns completed `(frame_id, GpuPassTimings)` pairs and the app applies them via `PerformanceMonitor::apply_gpu_timings`, which touches only the snapshot with that exact id (unknown/evicted ids are ignored). Late results therefore never land on a newer frame.
- `GpuPassTimings` fields: `shadow_ms`, `viewport_main_ms`, `surface_main_ms`, `post_ms` (measured), `opaque_ms`/`transparent_ms`/`preview_ms`/`total_ms` always `None` (opaque/transparent share one main pass; no GPU total semantics). Conversion is pure math in `performance.rs` (`timestamp_pair_duration_ms`): `(end-start) * period / 1e6`, `None` for missing/invalid/non-finite inputs, never a fabricated zero.
- Missing Shadow timing carries a frame-aligned reason captured with the result: `ShadowNotMeasuredReason::PersistentMap` (this frame reused the persistent shadow map — recorded by the renderer at the encode-skip decision and frozen into the slot) vs `NotMeasured` (neutral; disabled shadows, no casters, no slot, invalid conversion). The panel explains a snapshot from this metadata, never from the renderer's current state.
- UI: Performance Panel reads the newest completed snapshot (`latest_completed_gpu_snapshot`) and a `GpuTimingStatus` (Unsupported / AwaitingMeasurement / Available). The GPU graph is multi-series (`GpuSeries` in `performance_graph.rs`) built from snapshots in frame order with `None` gaps preserved; CPU graphs are independent. Both Clear History buttons call `clear_graph_samples()` (samples, histories, snapshots, selection), after which new frames repopulate everything.
- Present mode / VSync: the surface presents with `Fifo` when VSync is on and prefers `Immediate` when off (then `Mailbox`, `FifoRelaxed`, `Fifo`), chosen by the pure `select_present_mode` from the modes the surface actually advertises. `Renderer::set_vsync` reconfigures the live surface in place (mode persists across resize and Lost/Outdated recovery because both reuse `self.config`); the app polls the editor's persisted `graphics_vsync` preference each frame and applies changes before acquiring a frame, logging the requested state, chosen mode, advertised modes, and any fallback. Mailbox is not treated as uncapped display: it is only queued-latest at refresh pace.

### Material/Textures GPU Conversion + Runtime Resolution (RE-005 P1–P4)

- CPU `MaterialData`/`TextureData` (importer, stable deterministic ids + content-hash revisions since P1) convert to GPU assets only inside `Renderer`: pure `build_pbr_uniform` (sanitizes non-finite/out-of-range factors per-field, packs `normal_scale → pbr_factors.z`, `occlusion_strength → pbr_factors.w`; shaders apply xy-only normal scale and `mix(1.0, occlusion, strength)` inside the existing texture-flag gates in all three variants), `normalize_texture_to_rgba8` (validates dimensions/length before allocating; 8-bit channel-preserving expansion, 16-bit down-converted, float formats rejected), and `sampler_descriptor_for` (glTF wrap/mag/min/mip via the importer's resolved-filter helpers, LOD clamped to the single mip level).
- One physical RGBA8 texture per `TextureAsset` with dual views (`view_srgb` / `view_linear` via `view_formats`); slot interpretation is derived from the material slot (base/emissive sRGB, metallic-roughness/normal/occlusion linear), never from per-texture hints — the same texture used in both classes gets both views. Per-slot samplers come from the uploaded texture's own sampler (fallback slots use `scene_sampler`); builtins keep their own Repeat sampler and byte-identical uniforms.
- Dependency lifecycle: materials record intended texture AssetIds per slot (effective refs only, `tex_coord == 0`); `upload_texture` rebuilds dependent bind groups atomically (views+samplers+group assigned together), shared-`Arc` failures queue in `pending_material_rebinds` and are retried from `process_gpu_cleanup` with shadow invalidation on apply; texture unload detaches dependents to fallbacks through the same resolve-at-apply path.
- Runtime resolution (P3/P5.3): `Renderer::sync_world_renderables(world, Option<&AssetRegistry>, &ProjectPaths)` delegates to the pure `resolve_ref_at(..., project_root)` + `sync_renderables_with_at(world, registry, Some(root), cache, uploader)` path — the only production sync path (no filesystem parsing in sync; tier-3 canonicalization anchors at the explicit project root, never process CWD). Safe negative outcomes are memoized in a bounded cache keyed by project root, raw normalized reference, slot kind, and `AssetRegistry::resolution_epoch`; registration/reimport or explicit invalidation is required when filesystem content appears without a registry mutation. Resolution is scan-based (Model-verified root scan by normalized source: exact → `/`-boundary suffix → canonicalize; never the multi-owner `find_by_name`/`find_by_source_path` single-result finders - since P5.2.5 they return `None` when ambiguous instead of an arbitrary winner, and root reuse uses the scan/`match_model_roots` tiered policy). Canonical refs derive deterministic sub-asset ids; legacy `<path>:mesh_<n>` probes primitives `0..64` (first registered wins), bare names resolve only when unique by name+type (else `Ambiguous`, never first-match), `:mat_default` resolves the same-source synthesized `default_material`, and `.obj` paths are `Unsupported` (cube fallback, retryable). An empty material ref falls through to the resolved mesh payload's `MeshData.material`; an explicit ref always wins.
- Upload order per entity is textures (effective refs, deduped within the frame) → material → mesh (deferred), all through production `upload_texture/upload_material/upload_mesh` with the revision read exactly once from registry metadata per asset per pass. Material bind groups retain `texture_revisions[5]` atomically with their views/samplers; fallback slots are revision `0`, successful replacement updates the bound revision, and failed replacement removes the old manager entry before fallback rebinding. Texture failure diagnostics are deduplicated by asset/revision/error and bounded to 1024 entries with FIFO eviction of only the oldest key; duplicate keys do not change ordering or size. A per-entity `RenderableResolutionCache` (raw ref strings, ids/revisions/handles, per-slot resolved flags, last diagnostic) drives a zero-upload stable fast path (refs unchanged ∧ both slots resolved ∧ GPU `is_up_to_date` ∧ registry revisions unchanged ∧ live `Renderable` matches); fallback writes are never marked resolved, so late registry arrival, ref edits, revision bumps, unload and re-arrival all re-resolve without the old sticky-cube skip. Diagnostics log once per state change per entity. Resources switched away from are retained in their managers (v1 policy; no GC sweep, never `unload_asset` on ref switch).
- Frame order: the app syncs once per frame immediately before `collect_from` (after camera apply, before cleanup/`update`/surface render), independent of viewport visibility; the editor viewport's second sync call is kept and is an idempotent no-op in steady state (change-only counting preserves `should_reuse_frame_snapshot`). F5 `reload_active_scene` is a pure unload+spawn (the former name/scale/cube-`Renderable` clobber loop was removed).
- Builtins: `register_builtins` in `Renderer::new` registers `builtin/sphere` (generated UV sphere) plus nine `builtin/pbr_*` materials (red plastic, polished/rough metal, matte dielectric, normal-mapped, emissive, alpha-mask with a checker-alpha texture, alpha-blend, double-sided) through the same `upload_*` path, under deterministic reserved ids (`from_u64_pair(0x5253_3005_0000_0001, slot)`, revision 1) with `insert_key` path aliases. Double-sided materials select the no-cull main pipelines via `select_main_pipe` (wireframe still wins), so back faces reach the shader's normal flip — pinned by `double_sided_selects_no_cull_main_pipe` and the Phase 4 reversed-winding visual test `double_sided_material_renders_reversed_winding_backface`.
- Producer: `build_hierarchy_from_registry` builds the hierarchy purely from registry payloads (scene probe → `NodeData` DFS → per-primitive leaves; canonical indices recovered by exact-match inverse probing of `derive_sub_asset_id`, `Err` on mesh-probe miss — never a guessed ref) and emits per-primitive leaf entities (identity local transform under the mesh node, which carries no mesh components) with canonical `mesh_ref`/`material_ref` strings (material-less primitives use the synthesized-default index = authored material count); the source is relativized against the explicit project root (`build_hierarchy_from_registry_in_project`); sources outside the root stay absolute verbatim. The former direct-parse `build_model_hierarchy` compat shim was deleted in Phase 4 after its last caller migrated; Add to Scene auto-imports an unimported `.gltf`/`.glb` through the same `import_model_file` seam before building.
- Editor/scene persistence (P4): the `AssetRegistry` is owned by `EngineApp` (`asset_context`, loaded once at startup before the `Editor` exists; load failures log and gate all DB saves) — imported-asset availability never depends on panel visibility. The Import button copies the picked file plus its `.gltf` external closure (buffers/images) into the project and runs the real `ImportPipeline` (`reimport_file`); `ImportPipeline` root resolution is Model-verified (never the ambiguous `find_by_source_path` result - since P5.2.5 that finder returns `None` when several non-Model owners or several Model roots share a source, and the unique Model root wins only when exactly one exists) and a failed reimport restores the pre-import registrations. Scene saves canonicalize only refs that resolve and inverse-probe to the same asset (schema v2 unchanged); the Inspector shows per-slot resolution status and assigns materials through an undoable `SetMeshRendererMaterialCommand`.

### Frustum (`src/frustum.rs`)

- `Frustum::from_view_proj(&Mat4)`.
- `Frustum::intersects_sphere(center, radius)`.
- Integrated into `render_scene` and `render_scene_to_viewport`.
- Tests: inside/outside/intersecting/behind camera.

### Assets (`src/assets.rs`, `src/asset_storage.rs`, `src/asset_database.rs`, `src/asset_importer.rs`, `src/atomic_file.rs`)

- `AssetManager<T, K>` — generic handle-based storage.
- `Handle<T>: Copy, Clone`.
- `GpuResourceRegistry` — tracks upload/cache/staleness.
- `sync_world_renderables` — on-demand mesh/material loading.
- Persistence: `asset_database.ron` (metadata, source of truth) and `asset_index.ron` (derived catalog of payload files: path/hash/size/type, best-effort timestamps) are written through `atomic_file::atomic_write` — full payload prepared in memory, unique temp sibling, flush + `sync_all`, atomic replace (Windows `MoveFileExW(REPLACE_EXISTING|WRITE_THROUGH)`; rename + directory sync elsewhere). The previous file survives any serialization/write/replace failure.
- Startup (`app::load_asset_context`) loads the database with payload restore, then `AssetDatabase::reconcile_storage_index` rebuilds the index from the database when it is missing, corrupt (original quarantined as `asset_index.ron.corrupt-*`), or structurally stale (missing/mismatched entries, or entries for ids no longer registered). Rebuild only rewrites the index; payload files are never deleted there — file deletion remains the orphan sweep's responsibility (P5.2.3).
- Index ownership (P5.2.5): `AssetRegistry.by_name`/`by_source_path`/`by_type` and `AssetIndex.by_type`/`by_hash` are multi-owner; removal/reindex detaches only the affected id and drops a key at its last owner, so shared names, shared glTF source paths and identical-content hashes never lose a foreign owner. `AssetRegistry.by_internal_path` is unique (paths embed the asset UUID; empty legacy paths are unindexed): since P5.2.5.1 every production mutation path registers through `try_register`, which rejects a foreign-owned key with `RegistryConflict` before mutating anything (no partially registered record is published; importers/import-pipeline/editor-rename roll back or restore on `Err` instead of continuing as success), and `replace_metadata` likewise rejects a replacement that would claim a foreign-owned path (existing record and indexes untouched). The infallible `register` remains only as a documented compatibility path — tests, DB-load-internal use by `try_register`, and the reimport snapshot-restore, where entries removed moments earlier by the same operation are restored verbatim: the mapping owner is still never stolen, and any residual conflict is recorded in `conflicts()` and logged, never silent. Single-result finders (`find_by_name`, `find_by_source_path`, `find_by_hash`) return `Some` only for a unique owner (for source paths, a unique Model root among many); `find_all_*` variants list every owner sorted by id. `AssetManager::insert_key` likewise refuses to steal a key owned by a different handle. Storage mutations are transactional w.r.t. the index: `store_asset` restores the previous payload and full index on index-save failure, `remove_asset` saves the index before deleting the payload (failure restores the index, payload untouched), and `rebuild_index`/`cleanup_orphans` restore the previous index when their save fails. Legacy `asset_index.ron` files with single-owner `by_hash` values still load (custom deserializer) and upgrade to the multi-owner list on next save. `get_mut` on registry metadata was removed; updates go through `register`/`replace_metadata`, which re-derive indexes ownership-safely. Production database saves all pass the `load_failed` gate in `editor::save_asset_database`; the only production `save_to_file` call is inside that wrapper (all other callers are tests).
- Dependency graph (P5.2.6): each record's `dependencies` mirrors its real references to other registered assets, with `dependents` as the exact inverse — ownership (Model root → every sub-asset), use (Material → Texture per slot, Mesh primitive → Material incl. the synthesized default, Node → primitive meshes/child nodes), and glTF-scene composition (glTF `SceneData` → root nodes) share one edge set because all are traversed identically by the closure walk and protected identically by the shared-dependency guards. `add_dependency` is idempotent and records declared edges on whichever registered end exists (edges with no registered end are dropped; phantom records are never minted); `remove_dependency`/`set_dependencies` replace an edge set wholesale (stale edges removed, unknown ids skipped, no mass deletion); `register` symmetrizes back-edges from declared `dependencies`, which also repairs legacy DBs whose root records were serialized before graph symmetrization. The editor `scene.ron` is **not** a registry record (it is serialized outside managed storage), so it intentionally has no graph node; its mesh/material refs resolve at load time through the P3 tiers, with ambiguous refs failing safe instead of creating edges. Graph state is serialized inside `asset_database.ron` (atomic save, P5.2.4) and survives restarts verbatim; damaged/dangling ids in a loaded DB stay inert data and never cascade-delete records.

### glTF Import (`src/gltf_importer.rs`, ~995 lines)

- `MeshData`, `MeshBounds`, `MaterialData`, `TextureData`, `TextureSamplerSettings`, `TextureSemantic`, `AlphaMode`.

### Transforms (`src/transform.rs`)

- `Transform`, `GlobalTransform`, hierarchy.

### Camera (`src/camera.rs`)

- `Camera3D`.

### Scene (`src/scene.rs`)

- RON serialization/deserialization, UID.

### Editor (`src/editor.rs`, ~5883 lines)

- UI panels, workspaces, gizmos, selection, undo/redo.

### Viewport (`src/viewport.rs`)

- Offscreen texture, camera controls, render_scene_to_viewport.

### Performance (`src/performance.rs`, `src/performance_graph.rs`, `src/benchmark.rs`)

- Profiler, metrics, benchmark scenes.

## CPU vs GPU data

CPU: ECS components, MeshData/MeshBounds, MaterialData, TextureData, Transform, Scene.
GPU: Buffer, Texture, TextureView, Sampler, BindGroup, RenderPipeline, VertexBuffer/IndexBuffer.

## Current implementation limitations

- Directional shadow mapping (RE-002, hardened in RE-004) complete: single Depth32Float texture, shadow pass in both render paths (not preview), quality-driven resolution (1024/2048/3072/4096), caster-AABB sphere light fit (no receiver frustum fit, no texel snapping), Mask alpha-tested shadows with Blend limited to solid casting, double-sided shadow culling variants, per-frame light cast/receive wiring, PCF sampling gated on shadow-valid flag and projected-Z range.
- Frustum culling integrated (Phase 8.1): `render_scene` and `render_scene_to_viewport` skip objects outside frustum. Shadow casters preserved (not culled).
- PBR production integration (Phase 6.3) complete: UV/tangent Vertex, camera_pos, PbrMaterialUniform, 11-binding material bind group, sampler settings, fallback textures, alpha mask/blend shading (main pass Back-culls single-sided materials; double-sided materials select the no-cull main pipelines and the normal flip), transparency sorting. Uploaded textures are single-mip today, so shadow alpha sampling at level 0 matches the main pass; mipmapped alpha would need cutoff-aware handling.

## Key files

- `src/renderer.rs` — renderer.
- `src/quality.rs` — quality presets, shadow resolutions and PCF filter settings.
- `src/shader_fast.wgsl`, `src/shader_standard.wgsl`, `src/shader_quality.wgsl` — active PBR/shadow shader variants (identical material/shadow logic).
- `src/core/components.rs` — ECS components (`MeshRenderer`, `Light`).
- `src/frustum.rs` — frustum.
- `src/assets.rs`, `src/asset_storage.rs`, `src/asset_database.rs`, `src/asset_importer.rs` — assets.
- `src/gltf_importer.rs` — import.
- `src/viewport.rs` — viewport.
- `src/app.rs` — application loop.
- `src/scene.rs` — scene.
- `src/editor.rs` — editor.
- `src/transform.rs` — transforms.
- `src/camera.rs` — camera.
- `src/performance.rs`, `src/performance_graph.rs`, `src/benchmark.rs` — profiling (incl. RE-003 GPU profiler data types and graphs).
