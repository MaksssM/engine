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
- `MaterialAsset { pipeline variants, material uniform buffer, 11-binding bind group, double_sided }`.
- `TextureAsset { texture, view, sampler, bind_group, width, height, mip_levels, is_srgb, is_normal_map }`.
- `RenderableInstance { entity, renderable, global_transform }`.
- `RenderSnapshot { renderables, camera, directional_light }`.

### Directional Shadow Mapping (RE-002)

- Single physical `Depth32Float` shadow texture with usage `RENDER_ATTACHMENT | TEXTURE_BINDING` (wgpu 27 allows combined usage; the constraint is no simultaneous attachment + sample in the same pass).
- Resolution from `ShadowQuality`: Low = 1024, High = 2048, Disabled = no shadow pass. Quality change recreates the texture (`recreate_shadow_texture`) without per-frame allocation.
- `encode_shadow_pass` runs before the main pass in both `render_scene` and `render_scene_to_viewport`: collects caster bounds from snapshot renderables (casts_shadows && alpha_mode != Blend && mesh loaded), computes receiver bounds from the camera frustum (`compute_directional_light_bounds`) with caster-aware XY expansion and texel snapping, writes `shadow_viewproj_buffer`, renders depth-only via dedicated `shadow_pipeline` / `shadow_pipeline_double_sided` (from `src/shadow.wgsl`). Writes `shadow_viewproj_buffer` and returns the actual caster count.
- Main scene pipeline layout has 4 bind groups: camera(0), model(1), light(2), material(3). Shadow sampling bindings live in the light group: group 2 binding 0 = light uniform (VERTEX|FRAGMENT), binding 1 = `texture_depth_2d` (FRAGMENT), binding 2 = `sampler_comparison` (FRAGMENT). Requires `max_bind_groups >= 4`.
- `compute_directional_light_bounds(camera_view_proj, light_direction, shadow_size, caster_bounds)`: (1) unproject 8 frustum corners via inverse view-proj; (2) build light view matrix (look_at_rh along -light_direction); (3) compute XY bounds from light-space corners; (4) 50% margin + expand XY for casters whose light-space XY overlaps receiver area; (5) texel snapping (snap center to texel grid); (6) depth range from receiver corner Z + overlapping casters' Z; near = (-depth_max).max(SHADOW_NEAR), far = (-depth_min).max(near + 1.0); returns `orthographic_rh(lmin.x, lmax.x, lmin.y, lmax.y, near, far)`.
- ECS integration: `MeshRenderer { casts_shadows, receives_shadows }` and `Light { cast_shadows }` (all default true). Per-object `receive_shadows` flows into `ModelUniform.object_flags.x`.
- `frame_shadow_casters` metric set from the actual shadow pass caster count (not a fake per-visible-object counter).
- Shadow shader (`src/shadow.wgsl`): depth-only, `ShadowUniform{view_proj}` group0, `Model{model,normal_matrix,object_flags}` group1, `PbrMaterial`+base_color_tex+sampler group2; alpha-mask discard when `flags.y==1 && alpha<cutoff`.
- The shadow map is persistent across frames. `Renderer::update` stores `ShadowFrameState` (visible renderables + directional light + shadow quality) and invalidates `shadow_pass_encoded` only when that state changes; `render_scene` re-encodes the pass only when the map is stale. Camera movement, window resize and post-processing do not re-rasterize static casters. Mesh/material/texture re-uploads invalidate the map explicitly.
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

- Directional shadow mapping (RE-002) complete: single Depth32Float texture, dedicated shadow pass in both render paths + preview, quality-driven resolution, texel-snapped receiver bounds, PCF sampling gated on shadow-valid flag.
- Frustum culling integrated (Phase 8.1): `render_scene` and `render_scene_to_viewport` skip objects outside frustum. Shadow casters preserved (not culled).
- PBR production integration (Phase 6.3) complete: UV/tangent Vertex, camera_pos, PbrMaterialUniform, 11-binding material bind group, mip textures, sampler settings, fallback textures, alpha mask/blend, double sided, transparency sorting.

## Key files

- `src/renderer.rs` — renderer.
- `src/frustum.rs` — frustum.
- `src/assets.rs`, `src/asset_storage.rs`, `src/asset_database.rs`, `src/asset_importer.rs` — assets.
- `src/gltf_importer.rs` — import.
- `src/viewport.rs` — viewport.
- `src/app.rs` — application loop.
- `src/scene.rs` — scene.
- `src/editor.rs` — editor.
- `src/transform.rs` — transforms.
- `src/camera.rs` — camera.
- `src/performance.rs`, `src/benchmark.rs` — profiling.
