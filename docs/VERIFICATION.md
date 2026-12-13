# Rust Engine — Verification

## Automated checks

Run before finishing a task (when applicable):

```powershell
cargo fmt --all -- --check
cargo check
cargo test
cargo build --release
git diff --check
```

Do not claim tests passed if not run. Do not claim the app ran if not run.

## Manual editor checklist

1. Launch: `cargo run` — window opens without wgpu validation errors.
2. Open PBR Validation Scene (`assets/scenes/pbr_validation.ron`).
3. Confirm sphere geometry renders (not default cube).
4. Verify all nine materials (red plastic, polished metal, rough metal, matte dielectric, normal mapped, emissive, alpha mask, alpha blend, double sided).
5. Verify metallic/roughness differences.
6. Verify normal mapping.
7. Verify emissive material.
8. Verify Alpha Mask and Alpha Blend.
9. Verify Double-Sided.
10. Verify Viewport and Asset Preview.
11. Reimport a model and its texture.
12. Save and reload the scene.

## PBR verification (Phase 6.3)

- CameraUniform layout matches WGSL (view_proj + camera_pos).
- Vertex layout: position, color, normal, uv, tangent.
- PbrMaterialUniform: base color, emissive, alpha cutoff, metallic, roughness, texture flags, alpha mode, double-sided.
- 11-binding material bind group layout.
- upload_mesh preserves uv/tangent.
- upload_texture: mip chain, sRGB/linear views, sampler settings.
- Material bind group caching + invalidation on texture reimport.
- Pipeline variants: double-sided, alpha mask, alpha blend, MSAA, wireframe.
- Offscreen PBR rendering with pixel output check.
- Shadow pipeline layout: 4 groups (camera, model, light uniform, material); shadow depth texture + comparison sampler NOT bound during shadow pass to avoid RESOURCE vs DEPTH_STENCIL_WRITE conflict.
- Separate `light_uniform_bind_group` (uniform buffer only, VERTEX visibility) used by shadow pass instead of full `light_bind_group`.
- GPU smoke test `shadow_write_then_read_no_usage_conflict`: single-triangle depth write through `vs_shadow`, then the same texture bound as `TEXTURE_BINDING` and read back with `textureLoad` (usage-conflict check; the readback byte is not value-asserted).
- Shadow bounds/state CPU tests: caster AABB accumulation (valid/invalid/overflow/rotated bounds), `ShadowFrameState` matching (transforms, light, quality, cast/receive flags, material fingerprint), `build_light_uniform` validity flag, resolution recreation predicate. There are no receiver-frustum/texel-snapping tests because that algorithm does not exist (actual fit is a caster-AABB sphere).

## Shadow hardening checks (RE-004)

Automated:

- Material flags packing contract (`pack_material_flags`): texture bits, alpha mode and double-sided land in the exact `flags[0..3]` words the shaders read.
- Shadow-state invalidation: fingerprint changes (alpha mode/cutoff/factor/texture revision behind the same handles), `cast_shadows`/`receive_shadows` flips and light cast-flag changes all break `ShadowFrameState::matches`; identical state still matches.
- Shader source contracts (all three active variants): `vs_shadow_uv`/`fs_shadow` present, explicit-level base-color sampling, discard below `emissive_and_cutoff.w`, projected-Z gate, `textureSampleCompareLevel` (FXC-safe) present.
- GPU alpha scenarios (skip-safe without adapter): opaque caster writes depth; Mask with opaque texture casts; Mask with transparent texture discards; Mask checkerboard casts partially (quadrant centers); cutoff 0.25 vs 0.5 flips a 0.4-alpha texel; base-color factor alpha participates; missing-texture fallback uses factor only; Blend casts solid (documented semantics); alpha pipeline builds/discards in all three shader variants.
- RE-003 shadow pair roundtrip on Vulkan and DX12 (slot-level): executed shadow pass timestamps resolve and convert; persistent reuse still yields `shadow_ms = None` with reason `PersistentMap` (unit-tested attribution paths).

Manual (performed locally on Vulkan and DX12):

- App launches error-free on both backends after the pipeline/packing changes; Performance Panel GPU values remain live (RE-003 unchanged: Shadow sparse under persistent map, Viewport/Surface/Post measured).
- Note: scene-file alpha materials are not yet driven through `upload_material` by `sync_world_renderables` (pre-existing gap), so alpha-shadow visuals were validated by the GPU tests above with uploaded materials rather than by a scene asset; CI/WARP timestamp capability remains unconfirmed.

## GPU Profiler checks (RE-003)

Automated:

- Capability probe `gpu_timestamp_capability_probe` (per-backend adapter features + timestamp period; skip-safe when no adapter/feature).
- GPU roundtrip `gpu_timestamp_roundtrip_via_slot`: real QuerySet → resolve → copy → `map_async` → ticks → ms on Vulkan and DX12 separately (skip-safe).
- Ticks-to-ms conversion: valid pair, zero interval, missing ticks, negative difference, zero/negative/NaN/infinite period, huge values, per-pass independence.
- Ring-slot claim policy (`first_free_gpu_slot`) and frame-id invariants: unique ids across normal snapshots, begun-without-snapshot, disable/enable cycles, late callbacks after disabled frames, Clear History continuation, snapshot eviction without id reuse.
- Attribution: `apply_gpu_timings` updates only the originating snapshot; evicted/cleared ids are ignored.
- Shadow metadata: snapshot preserves its originating frame's shadow reason across later state changes and late callbacks; measured shadow carries no reason.
- Clear History (`clear_graph_samples`): CPU samples/histories and snapshots/GPU series cleared together; new frames build fresh history.
- GPU graph data: series preserve `None` gaps and late-result positions; no zero substitution; CPU history independent.

Manual (performed locally on Vulkan and DX12, GTX 1060):

- Performance Panel GPU Passes grid shows the latest completed frame (frame id + age) with real Shadow/Viewport Main/Surface Main/Post values; Shadow shows `—` plus the persistent-map note in frames reusing the persistent shadow map.
- Post Processing disabled via Graphics Settings → Low preset: Post row shows `—` while main passes keep measuring (DIAG log confirms `quality=Low`).
- GPU graph renders Viewport Main / Surface Main / Post / Shadow series with gaps (shadow sparse under a persistent map); no GPU Total series.
- Both Clear History buttons (panel header and controls row) empty CPU graphs, GPU graph and snapshots (Inspector Buffered drops from saturated 300), then new measurements repopulate after subsequent frames; Play mode keeps updating the panel.
- No wgpu validation errors and no blocking waits observed during these runs.

Not verified: timestamp-query capability on CI (windows-latest/WARP) — the probe has not been run there, and CI must not be claimed to check GPU timestamps. GPU tests skip explicitly when no adapter/feature is available.

## Performance benchmark (Phase 7/8)

Scenarios: 100 / 1000 / 10000 objects. Distribution: all visible, mostly outside frustum, around camera. Metrics: candidate renderables, visible, culled, culling time, render prep time, CPU/GPU frame time, draw calls. Measure before and after.

## Limitations

- GPU tests, manual editor checks, and visual checks are not considered done until actually performed.
- If impossible, state the reason.
- Current HEAD: RE-002 directional shadows + RE-003 GPU Profiler + RE-004 shadow hardening complete. PBR integrated into production. 305 tests pass. CI/WARP GPU timestamp capability is NOT verified (see RE-003 checks above).

## Automated verification

Primary way to run checks:

```powershell
.\scripts\verify.ps1
```

Full check with release build:

```powershell
.\scripts\verify.ps1 -Release
```

Commands executed:

- `cargo fmt --all -- --check`
- `cargo check --all-targets`
- `cargo test --all-targets`
- `cargo clippy --all-targets`
- (with -Release) `cargo build --release`

The script stops at the first failure and returns a non-zero exit code.

## GitHub Actions

CI runs on `windows-latest` for:

- push to any branch
- pull request to `master`
- manual `workflow_dispatch`

CI uses the same script: `.\scripts\verify.ps1 -Release`. Cargo registry and target are cached. Permissions limited to `contents: read`. Timeout: 60 minutes.

## Automated vs manual

CI validates compilation, formatting, tests, and clippy. It does NOT replace:

- Visual inspection of the Editor.
- Real GPU rendering verification.
- Manual PBR scene inspection.
- Benchmark measurement.

GPU-dependent tests requiring a physical adapter may skip explicitly with a clear message; CPU/logic/structure tests must still run.
