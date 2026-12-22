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

Directional shadow mapping fully implemented (RE-002, hardened in RE-004): single Depth32Float shadow texture (RENDER_ATTACHMENT | TEXTURE_BINDING), dedicated shadow pass in render_scene + render_scene_to_viewport (preview is shadow-disabled), ShadowQuality-driven resolution (Disabled retains preset; Low 1024 / Medium 2048 / High 3072 / Ultra 4096), caster-AABB sphere light fit (no receiver-frustum fit, no texel snapping), PCF sampling gated on shadow-valid flag, receive flag and projected-Z range. Shadow pass uses separate light_uniform_bind_group (VERTEX-only uniform) and shadow_pipeline_layout to avoid RESOURCE vs DEPTH_STENCIL_WRITE conflict. ECS cast_shadows/receive_shadows and Light.cast_shadows are wired into snapshot/model uniforms. Alpha-tested (Mask) shadow pipelines with double-sided variants added in RE-004; Blend materials keep solid-caster semantics (documented limitation, no transparent shadows). Tests: caster bounds/state CPU tests, PCF uniform/layout tests, GPU shadow write-readback smoke plus RE-004 alpha-mask GPU scenarios.

### RE-003 — GPU Profiler: COMPLETED

GPU timestamp profiling inside Renderer: capability-gated `TIMESTAMP_QUERY`, three ring slots (QuerySet/resolve/readback), capture for Shadow/Viewport Main/Surface Main/Post passes, asynchronous `map_async` + non-blocking `device.poll(Poll)` readback, monotonic frame-id attribution into `FrameSnapshot`s, and Performance Panel GPU passes grid + multi-series GPU graph with gap-preserving `None`s. No GPU total, no opaque/transparent split, no preview profiling. See ARCHITECTURE.md (GPU Profiler) and VERIFICATION.md (RE-003 checks).

### RE-005 P5.2.7 — Project-root path anchoring: COMPLETED (incl. P5.2.7.2 storage containment + legacy path policy)

`ProjectPaths` is resolved once at startup (`--project` > `ENGINE_PROJECT_DIR` >
nearest ancestor marker) and threaded through bootstrap, editor, database,
storage, importer, and the renderer sync hot path. Database/index persistence
remains atomic, legacy relative paths are rebased, external/escaping persisted
`internal_path`s are preserved verbatim but never used for managed I/O (the
computed `(AssetId, AssetType)` location is authoritative; recovery is
reimport, no auto-migration), and managed operations reject
symlink/junction/reparse components through one containment gate with
checked-parent atomic writes. External glTF package-relative URI semantics
are preserved. Known limits: path-based containment is not TOCTOU-race-free
against a concurrent local writer; context-free legacy helpers remain
`#[cfg(test)]`-only; dead `ImportPipeline::import_file_multi`/`reimport` were
deleted (zero callers).

### RE-004 — Shadow Pipeline Correctness & Hardening: COMPLETED

Alpha Mask shadow support for uploaded materials: material flags packing fixed to the shader contract (`pack_material_flags`), CPU material metadata retained on `MaterialAsset`, alpha-tested + double-sided shadow pipeline variants selected per caster, Blend documented as solid-casting limitation, persistent-map invalidation hardened (material fingerprint in `ShadowFrameState`, lifecycle invalidations, texture re-upload bind-group rebuilds), `Light.cast_shadows` and `receive_shadows` wired, projected-Z sampling gate, temporary `[shadow-diag]` diagnostics removed, dead `src/shader.wgsl` deleted, and shadow documentation/tests rewritten to match the code. Known limits: no transparent shadows, no texel snapping/receiver fit, runtime glTF material/texture upload is not yet driven by `sync_world_renderables` (alpha materials uploaded via `upload_material` are correct; scene-file materials currently fall back).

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

## Current status (RE-002 directional shadows + RE-003 GPU Profiler + RE-004 shadow hardening + RE-005 P1-11/P5.3 acceptance hardening complete in worktree, uncommitted; P5.4/P5.5 not started)

- cargo test --all-targets: 532 unit + 3 startup tests passed.
- cargo build --release: OK.
- P1-11 rename now compensates filesystem, registry, live-world, and persistence failures where rollback operations are available.
- P5.3 records active texture revisions per material slot, uses fallback revision `0`, and deduplicates bounded texture-failure diagnostics.
- cargo fmt --check: OK.
- git diff --check: OK.

## Blockers

1. Instancing not implemented.

## Recommended next phase

Phase 8.2 — GPU instancing.
