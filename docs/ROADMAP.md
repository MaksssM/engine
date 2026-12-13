# Rust Engine — Roadmap

Statuses: COMPLETED / PARTIAL / SCAFFOLDING / PLANNED / NEEDS MANUAL VERIFICATION / BLOCKED.

## Phases

### Phase 0 — Foundation: COMPLETED

Base renderer, window, egui, ECS, transforms, scene, RON serialization.

### Phase 1 — Editor UI: COMPLETED

Docking, panels, workspaces, content browser, viewport, gizmos, selection.

### Phase 2 — Performance Monitor: COMPLETED (NEEDS MANUAL VERIFICATION)

CPU/GPU metrics, graphs. Audit defects fixed (8cd048b).

### Phase 3 — Undo/Redo: COMPLETED

Command system with history, History panel.

### Phase 4 — Asset Pipeline: COMPLETED (PARTIAL)

AssetManager, Handle, GpuResourceRegistry, glTF importer, texture upload (single mip, hardcoded sRGB).

### Phase 5 — Lighting/Shadows: COMPLETED (RE-002)

Directional shadow mapping fully implemented (RE-002): single Depth32Float shadow texture (RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_SRC), dedicated shadow pass in render_scene + render_scene_to_viewport + preview, ShadowQuality-driven resolution (Low 1024 / High 2048), caster-aware receiver bounds with frustum corner unprojection, XY expansion for overlapping casters, texel snapping, depth range from receiver + caster Z, PCF sampling gated on shadow-valid flag. Shadow pass uses separate `light_uniform_bind_group` (VERTEX-only uniform) and `shadow_pipeline_layout` to avoid RESOURCE vs DEPTH_STENCIL_WRITE conflict. ECS casts_shadows/receives_shadows integration, alpha-blend caster exclusion, double-sided pipeline variants. Milestones M1–M5 done. GPU render-then-sample (textureLoad depth verification) + pipeline-layout + shadow-bounds (A/B/C/D) + shadow-write-then-read smoke tests added.

### RE-003 — GPU Profiler: COMPLETED

GPU timestamp profiling inside Renderer: capability-gated `TIMESTAMP_QUERY`, three ring slots (QuerySet/resolve/readback), capture for Shadow/Viewport Main/Surface Main/Post passes, asynchronous `map_async` + non-blocking `device.poll(Poll)` readback, monotonic frame-id attribution into `FrameSnapshot`s, and Performance Panel GPU passes grid + multi-series GPU graph with gap-preserving `None`s. No GPU total, no opaque/transparent split, no preview profiling. See ARCHITECTURE.md (GPU Profiler) and VERIFICATION.md (RE-003 checks).

### Phase 6 — PBR: COMPLETED (Phase 6.3)

PBR integrated into production renderer: UV/tangent Vertex, camera_pos, PbrMaterialUniform, 11-binding material bind group, mip textures, sampler settings, fallback textures, alpha mask/blend, double sided, transparency sorting. Shaders and tests aligned.

### Phase 6.1–6.2 — Texture Support: COMPLETED (Phase 6.3)

Mip chain, sRGB/linear views, sampler settings, material bind group 11 entries, texture dependency invalidation.

### Phase 6.3 — Production Renderer Reconciliation: COMPLETED

PBR integrated into production renderer. See Phase 6.3 spec for details.

### Phase 7 — Rendering Optimization: PARTIAL

Frustum culling integrated (Phase 8.1). Instancing — PLANNED (Phase 8.2).

### Phase 8.1 — Frustum Culling: COMPLETED

Frustum::from_view_proj, intersects_sphere. Integrated into render_scene and render_scene_to_viewport. Tests pass. Commit f97b5ae.

### Phase 8.2 — GPU Instancing: PLANNED

### Phase 9+ — Future

- Transparency sorting improvements.
- Post-processing pipeline.
- Scripting runtime.
- Physics.
- Audio.

## Current status (RE-002 directional shadows + RE-003 GPU Profiler complete)

- cargo test: 290 passed.
- cargo build --release: OK.
- cargo fmt --check: OK.
- git diff --check: OK.

## Blockers

1. Instancing not implemented.

## Recommended next phase

Phase 8.2 — GPU instancing.
