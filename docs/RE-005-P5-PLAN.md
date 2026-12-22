# RE-005 Phase 5 — Final Integration & Hardening: Plan (Scope Discovery output)

Status: implementation completed for P5.2.7; remaining P5 items are tracked below.
No code changes were made during discovery. Base: `b8dd417` + uncommitted
P1–P4.1 and VSync Control work in `engine-re005-worktree`.

Progress (uncommitted worktree): P5.1, P5.2.1, P5.2.2, P5.2.3, P5.2.4, and
P5.2.5, P5.2.5.1 and P5.2.6 are implemented and verified; the suite is now 537 tests (parallel).
Remaining: P5.2 remainder (missing graph edges, CWD anchoring, rename
scene-ref rewrite), P5.3–P5.6.

## 1. Actual state of RE-005

- P1 Canonical import & persistent storage: done. Deterministic sub-asset ids
  (dual FNV-1a `derive_sub_asset_id`), content-hash revisions (0 clamped to 1),
  per-primitive `MeshData` with material links, atomic payload publish,
  storage-backed restart restore, canonical asset refs + legacy forms.
- P2 Material/texture GPU conversion: done. Pure `build_pbr_uniform` /
  `normalize_texture_to_rgba8` / `sampler_descriptor_for`, dual-format views,
  per-slot samplers, pending-rebind lifecycle, shader normal/occlusion factors.
- P3 Runtime resolver & ECS integration: done. Scan-based `resolve_ref`,
  `sync_renderables_with` (textures→material→mesh, dedup by id+revision),
  per-entity resolution cache with fallback-retry, sync once per app frame
  before collect, builtin sphere + 9 `pbr_*` materials.
- P4 Editor & scene persistence: done. App-owned `AssetContext`, real import
  (copy-then-import with containment), registry-based hierarchy (inverse
  probing, no glTF re-parse), Inspector status + assignment via undoable
  command, scene canonicalization on save, CB root flagging, rename/delete
  registry sync.
- P4.1 GUI acceptance hardening: done. Default-scene persistence
  (`SceneData.is_default`) and external-URI containment policy; real-mouse GUI
  verification of the main workflow.
- VSync Control (parallel task): done. Functional `Fifo`/`Immediate` selection
  via pure `select_present_mode`, live `set_vsync` reconfigure, persistence in
  editor layout, measured ON 143.99 FPS / OFF ~594 FPS (Immediate) on RTX 5060 Ti.

Test count: 449 (sequential). Known environment issue: default-parallel
`cargo test --all-targets` stalls on GPU device creation (~50 sites creating
their own wgpu devices) — tracked as P5.1 below. No numeric GTX 1060 FPS
baseline exists in the repo (docs are qualitative only).

## 2. Confirmed original P5 scope

No RE-005 "Phase 5" section exists in repository documents (the ROADMAP
"Phase 5" heading refers to the older RE-002 lighting numbering). P1–P4.1
scopes were defined by their task briefs and are recorded in phase reports and
`docs/ARCHITECTURE.md` (RE-005 P1–P4 subsection). Phase 0 decisions that must
be preserved: deterministic sub-asset ids, content-hash revisions, canonical
refs `<rel>#mesh/<m>/primitive/<p>` / `#material/<i>` / `builtin/<name>`,
atomic storage publish, sync-before-collect once per app frame, upload order
textures→material→mesh, fallback-never-sticky, no GPU objects in ECS, no
second registry/pipeline.

Everything deferred from P1–P4.1 was recorded explicitly in phase reports
(OBJ importer, mipmaps, Blend semantics, Asset GC, CB subasset tree,
recursive undoable duplicate, preview on registry, remaining GUI gestures).

## 3. Audit results (summary)

- **Asset pipeline:** core sound (B1 root reuse, B4 transactional restore
  verified by tests). Defects: reimport snapshot matching is exact/normalized
  only while root discovery is tiered (data-loss risk for legacy/moved DBs);
  shrinking reimport leaves orphan payloads; DB/index saves non-atomic;
  single-slot registry indexes evict unconditionally; two root-finder
  implementations with different tie-breaks; missing graph edges
  (mesh→material, scene→roots); CWD-relative paths; several dead APIs.
- **Runtime/renderer:** no P0. Broken-texture upload retries forever with
  ungated logging (no terminal Failed state; `mark_failed` unused); float
  textures rejected forever and stale content bound by presence after failed
  replacement; unresolved refs re-scan + canonicalize syscalls every sync
  (×2/frame); GPU retention grows unboundedly (`unload_asset` has no callers);
  `forget_meshes_for_source` prefix matching is brittle; fast path ignores
  `pending_material_rebinds`; single-mip textures; `tex_coord != 0` silently
  dropped; Blend solid-caster/no-sorting documented limitation.
- **Editor/scene:** no P0. Hierarchy-build diagnostics never reach UI (success
  toast despite empty material refs); scene load skips `validate()` and
  silently swallows INVALID/duplicate UID registration failures (Play then
  silently no-ops); F5 discards unsaved work without confirmation;
  `duplicate_selected` not undoable/recursive and invents `FolderGroup`;
  preview/details parse files directly (glTF details show wrong error);
  Inspector pair-state contradictions; CB per-frame filesystem scans.
- **QA/code review:** parallel test stall (P0 for verification); dead
  accessors `resolution_entry`/`material_summary` (0 callers); `save_scene`
  integration and Play/F5 GUI paths untested at seam level; duplicated
  root-finding; per-frame waste (string clones, retain HashSet, fingerprint
  3–4×/frame, CB scans, inspector re-resolve); docs drift (three stale
  "sync does not upload" sentences).

## 4. Prioritized problem list

### P0 — blocks completion/verification
1. Parallel `cargo test --all-targets` stalls (~367/449) on concurrent GPU
   device creation; `verify.ps1` cannot complete by the default path. (done P5.1)
2. Reimport snapshot tier mismatch: failed reimport on a legacy-absolute or
   moved registration can lose the previous version (snapshot empty while
   root is found and reused). (done P5.2.1)

### P1 — fix before RE-005 completion
3. Terminal texture-failure state: wire `mark_failed`, gate logs, make
   failed-at-revision settle into the fast path with visible fallback;
   decide float-texture handling (clamped conversion at upload recommended).
4. Revision-aware texture binding (verify `TextureAsset.revision` on resolve;
   no silent stale binding after failed replacement).
5. Unresolved-ref cost bound: negative-result memoization keyed by registry
   epoch; canonicalize tier only on registry change; dedupe mesh/material
   root scans per sync.
6. Unify root finding into one shared helper (delete the duplicate scan with
   divergent tie-breaks). (done P5.2.2)
7. Shrink-reimport payload purge + real orphan sweep (`cleanup_orphans`
   currently only prunes index entries with missing files). (done P5.2.3)
8. Atomic saves for `asset_database.ron` and `asset_index.ron`
   (temp+rename, as payloads already do); corrupt index must not silently
   reset to empty. (done P5.2.4)
9. Registry index ownership guard (evict name/source slots only when the
   slot still points at the affected id). (done P5.2.5: `by_name`/
   `by_source_path`/`by_hash`/`by_type` are multi-owner and detach only the
   affected id; `by_internal_path` stays unique - `try_register` errors
   before mutation, `register` keeps the first owner and records the
   conflict in `registry.conflicts()`; ambiguous single-result lookups
   return `None` instead of an arbitrary winner; storage index save
   failures restore the previous in-memory index and payload.
   P5.2.5.1: all production registration paths now use `try_register`
   with `RegistryConflict` propagated and rollback on error;
   `replace_metadata` rejects foreign-owned unique paths wholesale;
   infallible `register` survives only for tests, `try_register`'s
   internal use, and verbatim snapshot-restore in reimport rollback,
   where the owner is still never stolen and any residual conflict
   is recorded in `conflicts()`.)
10. Missing dependency edges: primitive mesh → material, scene → root nodes.
   (done P5.2.6: Mesh(primitive) → Material edges mirror
   `MeshData.material` incl. the synthesized default; glTF
   `SceneData` → root-node edges added — the editor `scene.ron`
   stays outside managed storage and intentionally is not a
   registry record; `add_dependency` idempotent + registered-end
   only, new `remove_dependency`/`set_dependencies`, `register`
   symmetrizes `dependents` from declared `dependencies` so
   legacy DBs self-repair on load; ownership/use/composition
   share one edge set with documented semantics.)
11. Rename/move: rewrite live scene canonical refs (or explicitly accept +
    document + test the breakage).
12. CWD anchoring for DB/storage paths (resolve once at startup or fail fast;
    fix `Assets/` vs `assets/` case split).
13. Hierarchy-build diagnostics surfaced in UI (log + toast counts).
14. Scene-load validation: `validate()` before despawn; INVALID/duplicate UID
    remint-or-reject with diagnostics; preserve IO/parse error text.
15. F5 dirty guard (same confirm as File→Load) + ERROR log on failed respawn.
16. `duplicate_selected`: undoable (spawn command), recursive, parent-remapped,
    no invented components.
17. Broken `ImportPipeline::reimport()` delegation (delegate to
    `reimport_file` or delete with `import_file_multi`).
18. Docs: correct the three stale "sync does not upload" sentences; annotate
    sequential-test requirement until P0-1 lands.

### P2 — separate tasks, do not block RE-005
19. Mipmap generation at texture upload (+ live min-filter/LOD clamp) and
    runtime diagnostic for dropped `tex_coord != 0` slots.
20. OBJ/MTL import as its own importer feature (root/registry design).
21. Skins, animations, cameras, vertex colors, morph targets, multi-UV,
    texture transforms, material extensions (feature work; keep diagnostics).
22. GPU retention GC design (reachability sweep from live Renderables) —
    distinct from storage orphan purge (P1-5).
23. Transparent rendering: Blend depth-write-off variant + sorting, or keep
    documented limitation (fix ROADMAP wording either way).
24. Content Browser subasset tree expansion (feature) and listing cache.
25. Preview/details on registry `MeshData` instead of direct file parse.
26. Inspector pair-state polish (Absent vs Invalid, clear-to-empty entry,
    current-selection highlight, symmetric Add MeshFilter).
27. Sync hygiene: reuse scratch HashSet, fingerprint once per frame,
    per-material memoization of texture currency checks.
28. Dead-code batch: `render_preview_mesh`, `AssetManager::load_cached`,
    `AssetPipeline`, `validate_source_files`, `import_model_document`,
    `load_gltf_document`, unused registry remove/find helpers; wire-or-delete
    `resolution_entry`/`material_summary`; then relax crate-level
    `allow(dead_code)` incrementally.
29. `source_hash`/`importer_version` staleness checks (or remove the claim);
    deterministic DB save order; `DefaultHasher` replacement if ever compared.

## 5. Must-fix before RE-005 completion

P0-1, P0-2, and P1 items 3–18. Completion is defined by the acceptance
checklist in §8, not by closing P2 items.

## 6. Sub-stage sequence

### P5.1 — GPU test infrastructure stabilization
Goal: default-parallel `cargo test --all-targets` passes reliably.
Files: `src/renderer.rs` test helpers (`try_gpu_test_device`,
`lifecycle_manager`, cleanup/visual helpers, timestamp probe/roundtrip).
Constraints: shared `OnceLock` device; creation serialized; skip-safe
everywhere; probe/roundtrip keep per-backend semantics under a creation lock;
no global test lock for execution. Tests: two consecutive full parallel runs +
`verify.ps1`. Done when: parallel suite green twice, assertions unchanged.

### P5.2 — Import integrity
Goal: no data loss or orphan accumulation in import/reimport/storage.
Files: `asset_importer.rs`, `asset_database.rs`, `asset_storage.rs`,
`editor.rs` (rename/delete cores). Constraints: reuse tiered matcher for
snapshot/rename/delete; atomic saves mirror payload publishing; single root
finder. Tests: legacy-absolute failed-reimport restore, shrink-reimport
purge, corrupt-index handling, moved-project resolution. Done when: no
scenario loses registrations or leaves payload orphans.

### P5.3 — Runtime retry bounds
Goal: broken/unresolved assets degrade to a stable, quiet fallback.
Files: `renderer.rs` (`upload_texture`, `material_textures_up_to_date`,
`resolve_ref` memoization, `resolve_material_textures_from_ids`).
Constraints: Failed-at-revision is terminal until revision changes;
canonicalize runs at most once per registry epoch per source; float textures
either clamped-convert or terminal-fail with one diagnostic. Tests:
FakeUploader loops absent, fast-path stability with broken texture, stale
binding impossible. Done when: stderr quiet and fast path taken for broken
content.

### P5.4 — Editor correctness
Goal: no silent degradation in editor workflows.
Files: `editor.rs`, `commands.rs`, `scene.rs`, `app.rs`. Constraints: reuse
existing commands (`SpawnModelHierarchyCommand` for duplicate); validation
never blocks spawn of legacy refs (diagnostics, not rejection, except UID
integrity). Tests: hierarchy diagnostics reach drain results; duplicate
UDID/parent remap; F5 confirm seam; load validation cases. Done when:
invisible failure paths from the audit are gone.

### P5.5 — Hardening & cleanup
Goal: remove dead surface, fix VSync label accuracy, sync hygiene, docs.
Files: `renderer.rs`, `editor.rs`, `app.rs`, docs. Constraints: wire-or-delete
decisions recorded; no behavior changes beyond label correctness. Tests:
VSync poll seam + label decisions, `save_scene` integration, dead-API removal
compiles warning-free(er). Done when: docs match code; no broken delegations.

### P5.6 — Final acceptance
Goal: prove RE-005 end-to-end. Files: none expected (fixes only from findings).
Run full `verify.ps1 -Release`, manual GUI checklist (§8 items not covered by
automation: material assignment click, drag&drop gesture, live VSync toggle,
GLB spawn click, F5 confirm), performance smoke ON/OFF. Done when: checklist
signed off in final report.

Out of P5 scope (separate tasks): OBJ/MTL importer, skins/animations/cameras,
vertex colors/multi-UV/morphs/texture-transforms/material extensions,
transparent sorting/Blend depth variant, full GPU GC design, CB subasset
tree, preview migration (unless P5.4's cheap details fix is taken).

## 7. Known limitations carried forward (accepted, documented)

- `.obj` runtime refs are `Unsupported` (cube fallback + retry); no OBJ/MTL
  import. Preview OBJ parsing is a separate, import-independent path with a
  known glTF-details mislabel (P5.4 cheap fix).
- Imported textures are single-mip; minification aliases until P2-19.
- Blend: solid-caster shadows, no transparent sorting, depth-write on.
- GPU assets are retained for the session (no eviction); storage orphans are
  purged by P5.2, GPU GC remains a design task.
- Content Browser shows subasset counts only (no tree).
- `duplicate_selected` limitations until P5.4.
- Synthetic GUI input cannot reach some egui widgets in this environment
  (ComboBox popups, file-dialog typing, drag gestures); those gestures remain
  manual acceptance items.

## 8. RE-005 final acceptance checklist

1. Import glTF (external + embedded + data-URI) and GLB via UI; no duplicates
   on re-import; diagnostics visible; unsupported formats rejected cleanly.
2. Restart restores registry + payloads; canonical refs survive project move
   for in-project sources.
3. Add to Scene: correct hierarchy, transforms, per-primitive materials,
   default material for material-less primitives; shared primitives share GPU
   assets.
4. Inspector: refs + resolution status correct; assignment change swaps GPU
   material next frame; reset to imported works; Blend warning shown.
5. Save → reopen → restart: mesh/material/texture assignments identical;
   saved refs are project-relative canonical only.
6. Undo/redo: model spawn, material assignment, duplicate.
7. Drag model Content Browser → Viewport spawns via the same path; CB
   internal move still works.
8. PBR validation scene: 9 distinct `builtin/pbr_*` materials on spheres;
   alpha-mask shadow discards; double-sided renders back faces in main pass.
9. Play/Stop/F5 preserve assignments; F5 does not silently discard work.
10. GPU Profiler: Shadow/Viewport/Surface/Post timings live; Clear History
    consistent.
11. VSync ON ≈ refresh cap; OFF uncapped (Immediate) with tearing note;
    setting persists across restart, resize, and surface recovery.
12. Rename/delete of imported sources: registry stays consistent, scene
    diagnostics explain unresolved refs.
13. Parallel `cargo test --all-targets` green twice; `verify.ps1` green;
    docs match code (test counts, limitations, present-mode behavior).
