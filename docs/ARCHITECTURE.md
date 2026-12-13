# Rust Engine — Architecture

## Overview

Rust Engine is a native 3D engine and editor written in Rust. Stack: `winit` (window), `wgpu` 27 (rendering), `egui` 0.33 (UI, embedded in the winit/wgpu loop), `bevy_ecs` 0.16 (ECS), `glam` (math), `ron`+`serde` (scenes), `gltf` (import), `image` (textures).

Architecture: ECS (bevy_ecs) -> RenderSnapshot -> Renderer (wgpu). The renderer owns all GPU resources. ECS does not store low-level GPU objects, only `Handle<T>`.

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

### Renderer (`src/renderer.rs`)

- `Renderer` owns: device, queue, surface, pipelines, asset managers, textures.
- `CameraUniform { view_proj, camera_pos }` — PBR-aligned (Phase 6.3).
- `ModelUniform { model, normal_matrix, object_flags }` — object_flags.x = receive_shadows.
- `PbrMaterialUniform { base_color_factor, emissive_and_cutoff, pbr_factors, flags }` — flags.x = texture mask, flags.y = alpha mode (0 opaque/1 mask/2 blend), flags.z = double-sided.
- `Vertex { position, color, normal, uv, tangent }` — full PBR layout (Phase 6.3).
- `MeshAsset { vertex_buffer, index_buffer, index_count, vertex_count, index_format, bounds, model_layout, model_buffers, model_bind_groups }`.
- `MaterialAsset { pipeline variants, material uniform buffer, 11-binding bind group + layout, alpha_mode, double_sided, alpha_cutoff, base_color_factor, texture_asset_ids[5], texture_views[5], material_sampler }` (CPU material semantics retained for shadow pipeline selection/rebuilds).
- `TextureAsset { texture, view, sampler, bind_group, width, height, mip_levels, is_srgb, is_normal_map, revision }`.
- `RenderableInstance { entity, renderable, global_transform, cast_shadows, receive_shadows }`.
- `RenderSnapshot { renderables, camera, directional_light, directional_light_casts }`.

### Directional Shadow Mapping (RE-002, hardened in RE-004)

- Single physical `Depth32Float` shadow texture with usage `RENDER_ATTACHMENT | TEXTURE_BINDING` (wgpu 27 allows combined usage; the constraint is no simultaneous attachment + sample in the same pass), `mip_level_count: 1`, created once and recreated only on resolution change via `set_shadow_map_resolution` (guarded by `shadow_texture_needs_recreation`; quality-only changes go through `set_shadow_quality` and do not recreate). Two views of the same texture are kept: attachment (`shadow_depth_view`) and sampling (`shadow_sample_view`, bound in the main light group). Final resolution is clamped to `[256, max_texture_dimension_2d]`.
- Resolutions are two independent axes. `ShadowQuality` override → resolution: Disabled → retains preset resolution (no zero-sized texture; pass skipped), Low 1024, Medium 2048, High 3072, Ultra 4096. `QualityPreset` pairs them: Low→Low/1024, Medium→Medium/2048, High→High/3072, Ultra→Ultra/4096 (`quality.rs`).
- Light matrix (`build_light_uniform`): the world AABB union of drawable casters (snapshot renderables with `cast_shadows`, valid finite mesh bounds, and a present material — `compute_shadow_caster_bounds`) is sphere-fitted: center = AABB center, radius = half-diagonal, eye at `center − dir·(radius+10)`, square ortho `±(radius+1.0)`, near 0.1. No casters or non-finite center/radius → fixed ±8 fallback and shadow-valid = 0. There is **no** camera-frustum/receiver fitting and **no texel snapping**: receivers outside the caster sphere fall outside the light frustum and are treated as lit (known limitation; texel swimming is possible when casters move).
- `encode_shadow_pass` runs before the main pass in both `render_scene` and `render_scene_to_viewport`, but only when the persistent map is stale (see below); the asset-preview path never encodes shadows (shadow-disabled light). Caster membership is exactly `cast_shadows` plus drawable resources (mesh + material + model bind group present, usable bounds); no frustum culling applies to casters. `frame_shadow_casters` is set from the recorded caster count in `render_scene`.
- Pipelines: four depth-only shadow pipelines share one module (the active variant shader selected at construction) and one 4-group layout — camera(0), model(1), light-uniform-only(2, VERTEX), material(3): plain Back-cull (`vs_shadow`, no fragment), plain NoCull, alpha-tested Back-cull (`vs_shadow_uv` + `fs_shadow`), alpha-tested NoCull. Selection is per caster from CPU material metadata: Mask → alpha pipelines, everything else → plain; double-sided → NoCull variants. Depth bias constant 2 / slope 2.0 on all.
- Alpha semantics (RE-004): material flags are packed by the pure `pack_material_flags` helper into the layout the shaders read — `flags[0]` texture-presence bits, `flags[1]` alpha mode (0 opaque / 1 mask / 2 blend), `flags[2]` double-sided. `fs_shadow` mirrors the main pass exactly: alpha = base-color factor alpha × base-color texture alpha when the texture flag is set (explicit level 0), discard iff mode is Mask and alpha < cutoff (`emissive_and_cutoff.w`). **Blend keeps the pre-existing solid-caster semantics in the shadow pass** (plain pipeline, no discard) — transparent shadows are a documented non-goal. Note the packing fix also makes Blend materials render with alpha < 1 in the main pass (previously forced opaque); the main pipelines always blend with depth-write on and no transparency sorting, so overlapping Blend surfaces can self-occlude — pre-existing pipeline design, unchanged by RE-004. Double-sided shadow culling is fixed for the shadow pass only; the main pass remains Back-culled for all materials (known limitation). Material CPU metadata (`alpha_mode`, `double_sided`, cutoff, factor, base-color texture handle + views/sampler) is retained on `MaterialAsset` at upload.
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

### Frustum (`src/frustum.rs`)

- `Frustum::from_view_proj(&Mat4)`.
- `Frustum::intersects_sphere(center, radius)`.
- Integrated into `render_scene` and `render_scene_to_viewport`.
- Tests: inside/outside/intersecting/behind camera.

### Assets (`src/assets.rs`, `src/asset_storage.rs`, `src/asset_database.rs`, `src/asset_importer.rs`)

- `AssetManager<T, K>` — generic handle-based storage.
- `Handle<T>: Copy, Clone`.
- `GpuResourceRegistry` — tracks upload/cache/staleness.
- `sync_world_renderables` — on-demand mesh/material loading.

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
- PBR production integration (Phase 6.3) complete: UV/tangent Vertex, camera_pos, PbrMaterialUniform, 11-binding material bind group, sampler settings, fallback textures, alpha mask/blend shading (main pass is Back-culled for every material; double-sided affects shadow culling and normal flip only), transparency sorting. Uploaded textures are single-mip today, so shadow alpha sampling at level 0 matches the main pass; mipmapped alpha would need cutoff-aware handling.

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
