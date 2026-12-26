# P5.7 — GPU Resource Lifecycle & Logical Memory Accounting Contract (P5.7.0)

Date: 2026-12-26. Base: `master` at
`f61c3f869df16a86a42eada77fa60b5f72f1a392` (PR #11 merged; P5.6 accepted with
limitations).
Status: design contract for P5.7.0. No renderer, shader, UI, test or benchmark
code is changed by this document. P5.7.1–P5.7.3 implement it.

Line references in this document refer to the tree at `f61c3f8`.

## 1. Goal and Scope

P5.7 is **GPU Resource Lifecycle & Logical Memory Accounting**. It closes the
confirmed gap between asset deletion/reimport and GPU resource ownership, makes
the `GpuResourceRegistry` accurate and bounded, and exposes honest logical
resource metrics in the editor.

P5.7 must deliver these five outcomes:

1. GPU assets are really released when an asset is deleted or unloaded.
2. Deleted entries do not accumulate in `GpuResourceRegistry`; stale resident
   resources are tracked separately until replaced or unloaded.
3. GPU resource usage is accounted logically, by resource category.
4. The Performance UI shows the logical resource report.
5. Lifecycle and churn behavior is covered by stress tests and benchmarks.

P5.7 does **not** measure physical VRAM. "Logical bytes" means the sizes of
the buffers and base-level textures the renderer requests and records. It is
not a hardware, driver, allocator or operating-system memory measurement.

Out of scope for P5.7: mipmap generation, device loss recovery, instance buffer
shrink/hysteresis, 64-bit key unification, physical VRAM measurement, disk
asset cache changes, rendering algorithm changes, OIT and other new rendering
features. Section 11 records the reasons.

## 2. Current Architecture

The following systems already exist and must be extended, not rewritten.

### 2.1 Asset managers and ownership

- `Renderer` owns `mesh_assets: AssetManager<MeshAsset>`,
  `material_assets: AssetManager<MaterialAsset>` and
  `texture_assets: AssetManager<TextureAsset>`.
- `AssetManager<T>` (`assets.rs:115`) maps `Handle<T>` to `Arc<T>` and keeps
  path-keyed aliases. `insert_with_id` uploads/replaces a resource under an
  existing `AssetId`; `remove` and `remove_by_asset_id` drop the asset entry
  and detach aliases that point to that handle.
- `MeshAsset` owns vertex/index buffers and per-entity model buffers and model
  bind groups keyed by `(mesh.id(), entity_bits)`.
- `MaterialAsset` owns its uniform buffer, material bind group, cloned pipeline
  handles, retained texture views/samplers and the texture asset ids/revisions
  it resolved.
- `TextureAsset` owns the wgpu texture, sRGB/linear views, sampler, width,
  height, revision and `mip_levels` (currently always 1).
- Editor-owned `AssetDatabase::AssetRegistry` stores asset metadata, revisions
  and payload references. It is an asset database structure, not the GPU
  resource cache.
- ECS `Renderable` components hold mesh/material handles only. ECS never owns
  GPU objects. `sync_world_renderables` (`renderer.rs:18985`) resolves handles
  and owns the resolution cache (`resolution_cache`).
- `Renderer` also owns `resolution_cache`, `pending_model_uploads` and
  `pending_material_rebinds`. These can hold handles or GPU objects and are part
  of the lifetime contract.

### 2.2 GpuResourceRegistry, AssetId and revision

- `AssetId` is a 128-bit UUID (`asset_database.rs:17`).
  `GpuResourceRegistry` and the GPU asset managers key by the full `AssetId`.
- `GpuResourceRegistry` (`assets.rs:297`) stores per-`AssetId` metadata:
  `GpuResourceKind`, `revision`, `handle_id`, `status` (`PendingUpload`,
  `Ready`, `Stale`, `Failed`, `Unloaded`) and `size_bytes`.
- `is_up_to_date(asset_id, revision)` is the upload cache check. A resource is
  reusable only when the entry is `Ready` and its revision equals the requested
  revision.
- `upload_mesh` (`renderer.rs:18539`), `upload_material` (`:18578`) and
  `upload_texture` (`:18638`) create a new resource on a cache miss, replace
  the manager entry under the same `AssetId`, and call `register_upload`.
  Failed texture creation happens before insertion, so the previous resource is
  preserved.
- `invalidate_asset` (`renderer.rs:18725`) marks the `GpuResourceRegistry` entry
  `Stale`, records a reimport and invalidates the shadow map. The old GPU object
  stays drawable until the next upload replaces it.
- **Confirmed gap:** `Renderer::unload_asset` exists (`renderer.rs:18736`) but
  has no production callers. `ConfirmDialog::DeleteContent` (`editor.rs:4719+`)
  deletes the file and removes `AssetDatabase::AssetRegistry` entries and storage
  payloads via
  `delete_imported_source` (`editor.rs:1348`), without notifying `Renderer`.
  `Editor::delete_content` (`editor.rs:7600`) also has no production call found.
  `mark_stale` (`assets.rs:380`) and `mark_unloaded` (`:425`) keep
  `GpuResourceRegistry` entries; `remove()` (`:433`) is not called in
  production.

### 2.3 Unload, cleanup and pending lists

- `Renderer::unload_asset` removes the `AssetId` from all three managers, drops
  any pending rebind for that material, queues dependent materials whose
  `texture_asset_ids` contain the id, and marks the `GpuResourceRegistry` entry
  `Unloaded`. It does not remove the `GpuResourceRegistry` entry, clear
  `resolution_cache` or prune prepared draw data today.
- `process_gpu_cleanup` (`renderer.rs:18471`) runs each frame from `app.rs:735`.
  It removes per-entity model resources that are no longer owned by a living
  `Renderable` (key set from `collect_renderable_gpu_keys_into`,
  `renderer.rs:2506`) and reconciles pending model uploads.
  `collect_renderable_gpu_keys_into` includes hidden entities, so visibility
  and culling do not release resources.
- `pending_material_rebinds` queues materials whose bind group could not be
  rebuilt immediately because `AssetManager::get_mut` could not obtain a unique
  `Arc` reference. `try_rebind_material` resolves missing texture slots to
  fallback views and the scene sampler; `retry_pending_material_rebinds` runs in
  cleanup. Replacing a texture also queues or applies dependent rebinds.
- `resolution_cache` (`RenderableResolutionCache`) remembers each entity's
  resolved mesh/material handles, ids and revisions; the stable fast path checks
  that both slots are resolved and current so sync can skip lookups and uploads.
  `unload_asset` does not invalidate it today.
- `pending_model_uploads` holds model buffers and bind groups created while an
  `Arc<MeshAsset>` was shared. `reconcile_pending_model_uploads` drops entries
  for missing meshes or despawned keys and retries when the asset is uniquely
  mutable. An upload result that arrives after an unload must also pass the
  lifecycle and revision checks in section 3.8.
- `forget_mesh_path` / `forget_meshes_for_source` (`renderer.rs:18697+`) detach
  path-keyed meshes on reimport and mark them stale.

### 2.4 Destruction safety and instance buffers

- wgpu owns the actual GPU resource lifetime after a Rust handle is dropped.
  wgpu keeps resources alive until previously submitted commands finish, so the
  engine must not add a second reference-counting or deferred-destruction
  system. The existing test
  `gpu_queue_write_buffer_ordering_and_dropped_buffer_lifetime`
  (`renderer.rs:3420`) covers this behavior.
- Instance buffers grow geometrically from capacity 1024 by doubling, up to
  `max_buffer_size / 144`, and never shrink (`instance_buffer_capacity`,
  `renderer.rs:94`; `ensure_instance_buffer`, `:19113`;
  `ensure_shadow_instance_buffer`, `:19166`). `InstanceRaw` is 144 bytes.
  Separate main/viewport/shadow buffers exist. `instance_buffer_report`
  (`:19197`) reports capacity/active/peak/reallocation data and is currently
  used only by the benchmark (`benchmark.rs:540`).

## 3. Resource Lifetime Contract

### 3.1 Ownership

`Renderer` is the primary owning component of GPU asset objects and GPU-side
metadata. `AssetManager` owns the main long-lived strong references through
`Arc<MeshAsset>`, `Arc<MaterialAsset>` and `Arc<TextureAsset>`, including
path-keyed aliases. Assets also keep long-lived references needed for drawing
(for example, `MaterialAsset` retains `TextureView` and sampler objects).
`Renderer` also owns caches and pending maps (`resolution_cache`,
`pending_model_uploads`, `pending_material_rebinds`) that can hold handles or
GPU objects.

`GpuResourceRegistry` is a metadata index and validity cache, not an owner.
ECS owns only non-owning handles and never holds raw GPU objects. Unload must
clear every engine long-lived strong reference: manager entries, path aliases,
pending upload/map entries, per-entity model resources, matching
`resolution_cache` entries and dependent material bindings. If a shared
`Arc<MaterialAsset>` temporarily retains an old binding, section 3.9 requires
draw suppression and releases it on fallback rebind.

wgpu is responsible for in-flight GPU commands after engine strong references
are dropped: a resource submitted to a command stays valid until wgpu releases
it. Do not add a custom deferred-destruction or reference-counting system.
Transient `Arc` clones held by a draw call are released before the frame ends.

### 3.2 Resident state

**Resident** and **Ready** are separate concepts:

- **Resident** means the GPU resource is still held by engine-owned long-lived
  strong references (for example, an `AssetManager` entry, a material's
  retained texture view, a per-entity model buffer, or a pending upload entry).
  wgpu's internal hold for an in-flight command is not an engine strong
  reference and does not keep the resource Resident by itself.
- **Ready** means the `GpuResourceRegistry` entry has status `Ready` and its
  revision matches the current asset revision. Ready describes revision
  validity, not ownership.

An asset is **live Ready** when it is resident and its `GpuResourceRegistry`
entry is `Ready` with the matching current revision. A **stale resident**
resource is still held by engine strong references while its
`GpuResourceRegistry` entry is `Stale` after `invalidate_asset`/reimport; the
old GPU object may still be drawable until replacement or unload. Stale
resident resources are accounted separately from Ready resources (sections 5
and 6). `Failed` and `Unloaded` entries are diagnostic states; they must not be
used as the final state for an asset removed from the project.

### 3.3 Revision replacement

On a cache miss for an existing live asset id:

1. Validate/create the new GPU asset before changing any manager entry. An
   error leaves the old asset intact and does not call `unload_asset`.
2. Insert the replacement under the same `AssetId` and register the new
   revision as `Ready`. The old `Arc`/wgpu objects are dropped when their last
   owner releases them; wgpu keeps them alive for any already submitted
   commands.
3. Rebuild or queue dependent material bind groups and invalidate the shadow
   map where required.
4. Keep existing handle identity stable for revisions of the same `AssetId`.
   Do not create a new handle for a replacement upload.

On a cache hit, return the existing handle without creating GPU objects and
count a cache hit. On a failed revision, return the existing error behavior and
do not overwrite the last valid upload.

### 3.4 Asset deletion and unload

When an asset is deleted from the project and the deletion has succeeded in the
asset database/storage:

- Remove its entry from `mesh_assets`, `material_assets` and `texture_assets`
  by full `AssetId`. Path aliases must be detached by the existing manager
  removal logic.
- Remove the `GpuResourceRegistry` entry with `remove()`, not leave it as a
  permanent `Unloaded`/deleted record.
- Drop pending uploads, pending model work, `pending_model_uploads` and pending
  material rebinds that refer to the removed asset or its handles. A pending
  upload or late upload result must not recreate the deleted asset later
  (section 3.8).
- Explicitly invalidate or remove `resolution_cache` entries that refer to the
  removed `AssetId` or handle (mesh and material slots, plus negative entries
  associated with the removed asset or source ref). Already prepared draw data
  that refers to the removed handle must be discarded or skipped before Main
  Surface and Viewport rendering.
- If the removed asset is a texture, queue dependent materials for a rebind.
  Their bind groups must resolve the missing slot to fallback views and the
  scene sampler.
- Invalidate the shadow map so a stale silhouette or alpha mask is not reused.
- The old GPU objects are released through normal `Drop`/`Arc` release. Do not
  add custom deferred destruction.

### 3.5 Sub-assets and shrink-reimport

A shrink-reimport can remove sub-assets while the source file remains. After
the reimport succeeds, every `AssetId` that existed before the operation and is
absent from the asset database afterwards is treated as deleted. These ids
follow the same queue/unload flow as direct asset deletion. Surviving ids with
a bumped revision follow normal revision replacement and handle stability
rules.

If the reimport fails or rolls back, the previous
`AssetDatabase::AssetRegistry` state and GPU assets remain untouched. No unload
entry is queued for a rolled-back removal.

### 3.6 Unload semantics for each kind

- **Mesh:** remove the mesh entry, its model buffers/bind groups and any
  pending model upload/transform work. `process_gpu_cleanup` must not be the
  only mechanism that frees these buffers, because an ECS `Renderable` can
  still hold the old handle after deletion.
- **Material:** remove the material entry and any pending rebind for it.
  Entities referencing it become unresolved and are skipped by the next draw
  until resolved again.
- **Texture:** remove the texture entry, then rebind every material whose
  `texture_asset_ids` contains the id; missing slots use fallback views. If a
  dependent material cannot be rebound immediately because its `Arc` is shared,
  it must not be drawn with its old bind group until the fallback rebind
  completes (section 3.9).
- **Combined:** an `AssetId` is normally one kind, but unload checks all three
  managers and `GpuResourceRegistry` ids so duplicate/ambiguous ids cannot
  leave a handle behind.

### 3.7 Stale references and errors

- Stale GPU references are prevented by removing handles/pending work in
  `unload_asset`, invalidating matching `resolution_cache` entries and prepared
  draw data, and resolving every material bind group against the current
  texture state. ECS references are intentionally left unresolved; they are
  not rewritten and must not draw deleted resources in Main Surface or
  Viewport.
- A failed file deletion, failed asset-database cleanup, or failed reimport
  must not trigger a GPU unload for ids whose removal was not confirmed.
  Cleanup errors are reported to the user as today. Only ids that the
  successful delete/reimport operation actually removed may enter the unload
  queue.
- If deletion is partially successful (for example, file removed but payload
  cleanup failed), only ids already confirmed removed from
  `AssetDatabase::AssetRegistry` and its storage payloads may be unloaded; all
  other ids stay intact and the error is logged. There must be no speculative
  or best-effort GPU unload.
- Do not change existing rollback guarantees or original asset serialization.

### 3.8 Late upload completion and pending uploads

Uploads are mostly synchronous today; this contract does not require a new
asynchronous loader. This rule applies to every pending, retried, deferred or
late-completing upload path, including model-pending entries and any upload
result accepted after an unload:

- `unload_asset` clears pending upload entries that belong to the removed
  `AssetId`/handles. A late result must not insert into any `AssetManager`,
  `GpuResourceRegistry`, per-entity model map, pending map or `resolution_cache`.
- Before accepting an upload result, `Renderer` checks that the `AssetId` is
  still valid (not deleted or unloaded) and that the revision matches the
  current expected revision. If either check fails, the result is rejected and
  its GPU objects are released through normal `Drop`.
- The acceptance check must cover a late result for an earlier lifecycle of an
  id, not only the numeric revision. The implementation mechanism (for example
  a lifecycle token/epoch, removal set, or equivalent check) is not prescribed.
- A late result for a deleted asset must never recreate a manager handle,
  `GpuResourceRegistry` entry, pending upload, model buffer or draw data.
- Tests must include a race/lifecycle case where an upload starts or is queued,
  the asset is unloaded/deleted, and the upload completes afterwards; also test
  a result with a stale revision. Both must be rejected without resource
  recreation or count growth.

### 3.9 Shared Arc fallback and draw suppression

A dependent material may need a fallback rebind after its texture is unloaded,
but `AssetManager::get_mut` can fail while another `Arc<MaterialAsset>` is held.
While the material is in `pending_material_rebinds` and its fallback bind group
has not been rebuilt:

- `Renderer` must not draw that material with the old bind group that still
  references the removed texture. Temporarily skipping the dependent material
  draw is allowed and is required over sampling stale data.
- Draw suppression applies to both Main Surface and Viewport paths. Cached or
  prepared draw data must check the current pending rebind state before
  encoding draws.
- After the shared `Arc` is released, `retry_pending_material_rebinds` /
  `try_rebind_material` rebuilds the bind group against fallback views and the
  scene sampler, then the material draw resumes.
- While the shared `Arc` keeps the old material bind group alive, the removed
  texture may still be referenced by that old view. The material is not
  drawable in this state; wgpu releases the old binding through normal `Drop`
  when fallback rebind replaces it. This transient suppressed reference is not
  Ready content and must not be presented as freed physical VRAM.
- Tests must deliberately hold an extra `Arc<MaterialAsset>`, unload its
  texture, and verify the material is skipped in Main Surface and Viewport
  instead of using the stale bind group. After dropping the extra `Arc`, the
  retry must complete the fallback rebind and the material must draw again.

## 4. Delete and Unload Flow

The agreed per-frame flow is:

1. The user initiates deletion in the content browser / confirm dialog.
2. The file operation and asset database/storage cleanup run first. The
   operation returns the ids that it actually removed, or an error/partial
   result.
3. Only confirmed removed `AssetId`s are collected.
4. Those ids are appended to a queued GPU unload list owned by the editor
   (`pending_gpu_unloads` or equivalent). Duplicate ids are harmless.
5. `App` drains the queue at a safe point before the frame's renderer work and
   passes the ids to `Renderer::unload_asset`. UI code does not hold a borrow of
   the renderer while deleting files.
6. `Renderer` removes the corresponding handles, clears all engine long-lived
   references and pending upload entries, removes the `GpuResourceRegistry`
   entries, invalidates matching `resolution_cache` entries and prepared draw
   data, and invalidates the shadow map. Late upload results are rejected by
   the acceptance check (section 3.8).
7. Dependent materials are rebound (or queued for rebind) and resolve removed
   textures to fallback views. While a shared `Arc` delays a rebind, the
   dependent material is skipped in Main Surface and Viewport rather than drawn
   with its old bind group; the existing `pending_material_rebinds` retry
   completes the transition once the `Arc` is released.
8. The next render frame in Main Surface and Viewport does not draw the deleted
   GPU resource or already prepared stale draw data; any unresolved ECS
   `Renderable` is skipped until its handle resolves again.

### 4.1 Imported source deletion

`delete_imported_source` removes `AssetDatabase::AssetRegistry` entries and
imported storage payloads for the deleted source. The editor collects the
removed ids from this operation. If opening storage or cleanup fails before an
`AssetDatabase::AssetRegistry` removal is confirmed, the affected ids are not
queued.

### 4.2 Shrink-reimport

The reimport result (or a before/after `AssetDatabase::AssetRegistry` id set)
identifies dropped sub-assets. After a successful reimport, dropped ids are
queued for unload; surviving ids with changed revisions go through normal
upload replacement. Failed/rolled-back reimports queue nothing.

### 4.3 Mesh, material and texture deletion

All three kinds use the same queue and the same `AssetId` lookup. Mesh unload
also drops pending model uploads and model buffers owned by the asset; texture
unload also queues dependent material rebinds; material unload drops its
pending rebind. Every successful unload clears related `resolution_cache`
entries, prepared draw data and pending upload entries, invalidates the shadow
map, and rejects any later upload result for that lifecycle. If a dependent
material is pending because of a shared `Arc`, it is skipped in both render
paths until the fallback rebind completes.

### 4.4 Deleted asset still referenced by ECS

ECS keeps its handles unchanged. On the next sync the deleted asset cannot be
resolved, so the renderable is skipped (and dependent material texture slots
fall back to placeholder views). Matching `resolution_cache` entries and
already prepared draw data are invalidated, so neither Main Surface nor
Viewport can draw the old handle. No GPU upload or recreation may be triggered
by an old ECS handle or a late upload result for a deleted asset. Scene
serialization and handle stability rules stay unchanged.

### 4.5 Rollback and failure

Rollback restores prior `AssetDatabase::AssetRegistry` entries, payloads and
handles. GPU unload is queued only after the removal is committed. Failed
deletion/reimport must not make live GPU resources disappear prematurely, and a
failed upload must leave the previous resource intact.

## 5. Registry Contract

`GpuResourceRegistry` is split conceptually into three views. Residency and
revision validity are separate: Ready bytes and stale resident bytes must never
be merged into one unnamed total.

### 5.1 Live state

- live Ready entries: resident resources whose `GpuResourceRegistry` entry has
  status `Ready` and the current revision;
- Ready logical bytes by kind and category (section 6);
- stale resident entries and stale resident logical bytes: resources still held
  by engine strong references while their `GpuResourceRegistry` entry is
  `Stale`; reported separately from Ready entries and bytes;
- resident counts by kind, with Ready and stale resident counts distinguishable.

Live state is updated on register/replace/unload/remove. UI snapshots must not
require a full entry scan on every frame; maintain cached totals or a throttled
snapshot.

### 5.2 Cumulative statistics

These are monotonic counters and must be labeled as cumulative, never as live
counts:

- upload count (per kind and total);
- reimport count;
- cache hit/miss counts;
- failure count.

Existing fields `uploaded_meshes`, `uploaded_textures`, `uploaded_materials`
retain cumulative meaning. New live and stale resident fields must be separate.

### 5.3 Diagnostics

- `stale` entries remain while an asset is waiting for a new revision; the old
  engine-owned GPU object is still resident and contributes stale resident
  bytes. Reimport/replacement clears the entry to `Ready` and drops the old
  object when its last strong reference is released; unload removes the entry
  and must not leave stale resident bytes.
- `failed` entries may remain only for a known asset/revision and must be
  bounded by the existing failure handling; deletion removes the corresponding
  entry.
- `unloaded` diagnostic entries may remain only when explicitly kept for
  diagnostics/tests. Production `unload_asset` uses `remove()`, so deleted
  assets do not accumulate as `Unloaded` entries.

### 5.4 mark_stale() versus remove()

- Use `mark_stale()` when the asset still exists and is expected to be
  re-uploaded after a revision/content change; the old GPU object stays
  resident and is tracked as stale resident bytes until replacement or unload
  actually releases it.
- Use `remove()` when the asset is deleted or unloaded from GPU ownership.
  `mark_unloaded()` remains available for explicit diagnostic/test semantics but
  is not the final production state for an asset removed from the project.
- No unbounded accumulation of `GpuResourceRegistry` entries for deleted assets
  is allowed. A churn test must show that Ready entries, stale resident entries
  and total entries return to their baseline after delete/unload cycles.

## 6. Logical GPU Memory Accounting

All values below are **logical tracked sizes**. They are not physical GPU
memory. The UI must show this exact caption:

`Logical tracked sizes; not physical GPU allocation.`

| Category | Source | Units | Formula | Precision | Not included |
|---|---|---|---|---|---|
| Mesh vertex bytes | Created vertex buffer / upload record for `MeshAsset` | bytes | Actual requested vertex buffer size (or sum of all vertex streams: vertex count x stride) | Exact logical requested bytes | Driver alignment, padding, staging, allocator overhead |
| Mesh index bytes | Created index buffer / upload record | bytes | Requested index buffer size (index count x index size, u16/u32) | Exact logical requested bytes | Same as above |
| Material uniform bytes | Material uniform buffer at creation | bytes | Actual uniform buffer size (sizeof/layout size used to create the buffer) | Exact logical requested bytes | Bind groups, layouts, pipeline objects, samplers, shader modules |
| Texture base-level bytes | Normalized texture asset (`width`, `height`, RGBA8) | bytes | `width x height x 4` | Exact logical base-level bytes | Row padding/alignment, tiling/swizzle, mips (currently none), views, samplers, driver allocation |
| Per-entity model buffer bytes | Live per-entity model buffers owned by mesh assets | bytes | Sum of actual created model buffer sizes (or model uniform size x live model buffer count) | Exact logical requested bytes when read from buffer sizes; otherwise marked approximate | Model bind groups, alignment/padding, driver allocation |
| Instance buffer active bytes | `InstanceBufferReport`, per main/viewport/shadow path | bytes | Sum of active instance count x `InstanceRaw` size (144 bytes) per path/frame | Exact logical active bytes | Unused capacity, alignment, driver allocation |
| Instance buffer capacity bytes | Instance buffers, per path | bytes | Allocated capacity x 144 bytes (or actual buffer size) | Exact logical requested capacity bytes | Driver allocation and padding |
| Instance buffer peak bytes | `InstanceBufferReport` | bytes | Maximum active bytes observed by the report since start | Exact as recorded; historical only | Current allocation beyond active count |
| Instance reallocation counts | `InstanceBufferReport` | count, per path | Cumulative number of buffer reallocations | Exact counter | - |
| Stale resident logical bytes | `GpuResourceRegistry` entries with status `Stale` whose old GPU object is still held by engine strong references | bytes | Sum of recorded last-known logical `size_bytes` of stale resident entries | Last-known logical size of the old resource; may be outdated until replacement/unload | Driver allocation, alignment, tiling, views, samplers, bind groups, pipelines, staging, render targets, egui and other uncounted resources |

Categories that are **not** included in logical totals unless a later phase
explicitly adds them: bind groups, pipelines, shader modules, layouts, samplers,
render targets, shadow map, MSAA/depth targets, egui textures/renderer,
staging/upload buffers, swapchain images, alignment/padding, driver/allocator
overhead, and physical GPU usage reported by the operating system or driver.

Reporting rules:

- Report Ready logical bytes and stale resident logical bytes separately for
  every included category; the UI must show both with distinct labels. Do not
  merge stale resident bytes into Ready bytes.
- A logical total must sum only the categories listed above and must state
  which categories are included. If a combined total is shown, label it as
  `Ready + Stale resident logical bytes`, show both components separately, and
  still apply the physical-memory disclaimer.
- Do not claim that bind groups, pipelines, render targets, egui, staging
  buffers, driver allocations or alignment are counted.
- `Stale` entries are resident diagnostic state while their old GPU object is
  still engine-owned; report their bytes separately. Do not present Ready
  bytes, stale resident bytes or any sum as every allocated GPU byte or as
  physical VRAM.
- Do not use logical sizes to claim physical VRAM usage, hardware limits, or
  universal FPS gains.

## 7. Performance UI

Add the block:

`Performance -> Memory -> GPU Resources (logical)`

It must show:

- live Ready counts of meshes, materials and textures, plus stale resident
  counts shown separately;
- Ready logical bytes by category (mesh vertex/index, material uniform, texture
  base-level, per-entity model buffers, and totals with included categories
  stated);
- stale resident logical bytes shown separately from Ready bytes (by category
  or as a clearly labeled separate total);
- cumulative uploads and reimports (per kind/total), cache hits and misses, and
  failure count;
- stale, unloaded and failed diagnostic counts (and whether any are retained);
- main/viewport/shadow instance buffer active/capacity/peak bytes;
- reallocation counts per instance buffer path;
- the exact caption: `Logical tracked sizes; not physical GPU allocation.`

Update rules:

- Build a snapshot once per frame in `App` or at a clearly stated throttle
  (for example, a low-frequency refresh), then pass it to the UI. The snapshot
  must include Ready bytes and stale resident bytes separately. Do not scan all
  assets, `GpuResourceRegistry` entries, model buffers or instance buffers from
  inside `egui` drawing code on every UI paint.
- `GpuResourceRegistry` live/resident state must expose copied/cached totals;
  instance data comes from the existing report or a cached snapshot. Snapshot
  collection must not add O(N) work to the render hot path.
- Handle `Renderer == None` and empty caches without panicking; show `n/a` or
  zeros with clear labels.
- Performance UI must remain non-mutating: reading the report must not change
  counters, entries or resource state.

## 8. Implementation Phases

P5.7.1, P5.7.2 and P5.7.3 are separate implementable stages. Do not combine
their code changes.

### P5.7.0 — Contract

- **Goal:** freeze this contract and review the lifecycle,
  `GpuResourceRegistry`, accounting and UI invariants against the audit.
- **Files:** this document only (`docs/performance/P57_GPU_LIFECYCLE_CONTRACT.md`).
- **Dependencies:** P5.6 accepted; actual `origin/master` baseline.
- **Tests:** document review; no runtime tests.
- **Acceptance:** all sections 1-13 are present; scope/non-goals are explicit;
  line references match the base commit; no code is changed.
- **Risks:** scope drift or treating logical bytes as physical memory; prevent
  with the explicit non-goals and caption.

### P5.7.1 — Asset Unload Integration

- **Goal:** connect production deletion and reimport flows to `Renderer`, so
  confirmed removed ids are unloaded and dependent materials fall back.
- **Files/subsystems:** `src/editor.rs` (delete confirm, `delete_content`,
  import/reimport result handling, pending unload queue),
  `src/app.rs` (drain queue before renderer work), `src/renderer.rs`
  (`unload_asset`, pending model/rebind and upload cleanup, `resolution_cache`
  invalidation, draw suppression), `src/assets.rs` (behavior used by managers).
- **Dependencies:** P5.7.0.
- **Implementation outline:** return collected removed ids from deletion and
  successful shrink-reimport; queue them in the editor; drain in `App` before
  renderer update; extend `unload_asset` to clear managers, all engine
  long-lived references, pending uploads, `GpuResourceRegistry` entries,
  dependent bindings and matching `resolution_cache`/prepared draw data; enforce
  late-upload acceptance checks (section 3.8); suppress dependent material draws
  while a shared `Arc` delays fallback rebind (section 3.9); keep normal wgpu
  drop semantics.
- **Tests:** unit tests for id collection, manager removal, pending queue
  cleanup, `resolution_cache` invalidation and `GpuResourceRegistry` removal;
  GPU/integration tests for mesh/material/texture unload and fallback; Main
  Surface and Viewport tests that removed or already prepared draw data is not
  used; a race/lifecycle test where an upload completes after unload and is
  rejected; a held shared `Arc<MaterialAsset>` test verifying the dependent
  material is skipped until fallback rebind; delete -> queue -> drain -> next
  frame; repeated load/unload and reimport-after-delete tests.
- **Acceptance:** no manager handle, `resolution_cache` entry, pending upload
  entry or live `GpuResourceRegistry` entry remains after unload; material using
  a removed texture resolves fallback; while a shared `Arc` delays fallback
  rebind, the material is skipped in Main Surface and Viewport (old texture not
  sampled) and draws after retry; a late upload completion after unload creates
  no handle, entry or resource; failed delete/reimport does not unload; repeated
  cycles do not grow handles/entries; no render frame in Main Surface or
  Viewport draws removed resources or prepared stale draw data.
- **Risks:** editor/renderer borrow conflicts; frame ordering; ECS handles still
  referencing removed assets; partial delete failure; path-keyed mesh aliases;
  pending uploads or late results recreating a removed asset; stale prepared
  draw data still reachable from Main Surface or Viewport; shared Arc delaying
  fallback draw suppression.

### P5.7.2 — Registry Cleanup & Logical Memory UI

- **Goal:** make `GpuResourceRegistry` Ready, stale resident and diagnostic
  state accurate and expose logical memory accounting in Performance UI.
- **Files/subsystems:** `src/assets.rs` (`GpuResourceRegistry` live/cumulative
  separation, Ready vs stale resident accounting and remove/prune behavior),
  `src/renderer.rs` (logical sizes, cached reports, model/instance categories),
  `src/editor.rs` (`draw_perf_memory` / new section), `src/performance.rs` or
  `src/app.rs` for snapshot plumbing.
- **Dependencies:** P5.7.1.
- **Implementation outline:** remove deleted entries; keep cumulative counters
  distinct; add live Ready counts/bytes and separate stale resident counts/bytes
  by kind and logical category; add UI block with the required caption; snapshot
  once per frame or with throttling; state explicitly which categories are
  excluded.
- **Tests:** `GpuResourceRegistry` unit tests for
  register/replace/stale/remove/counters and Ready vs stale resident accounting;
  deterministic logical byte tests for known mesh/material/texture/model/instance
  sizes; churn entry stability test covering Ready, stale resident and total
  entries; UI formatting/snapshot test verifying separate Ready and stale
  resident values; adapter-backed GPU size check where practical.
- **Acceptance:** unload decreases Ready counts/bytes and clears stale resident
  bytes when the entry is removed; deleted entries are gone; churn keeps
  `GpuResourceRegistry` Ready, stale resident and total entries stable; UI
  matches `GpuResourceRegistry`/instance reports, shows Ready bytes and stale
  resident bytes separately with the exact caption; no O(N) scan in the render
  loop or per UI paint.
- **Risks:** mixing Ready, stale resident, cumulative and live counters;
  claiming physical memory; borrow conflicts for renderer data; snapshot cost
  for many model buffers.

### P5.7.3 — Stress Tests & Benchmarking

- **Goal:** validate lifecycle/churn over time and add a new benchmark scenario
  without changing existing baselines.
- **Files/subsystems:** `src/benchmark.rs` (new additive scenarios),
  lifecycle/stress tests in renderer/asset/editor modules or a dedicated test
  module.
- **Dependencies:** P5.7.1, P5.7.2, existing P5.6 benchmark harness.
- **Implementation outline:** add repeated load/unload/reimport stress on a real
  adapter; add `gpu_asset_churn`; add observational `instance_ramp_down`;
  record adapter and skip counts; keep all existing benchmark scenarios,
  methodology and baseline JSON unchanged.
- **Tests:** long-running stress, repeated load/unload, replacement/reimport,
  dependency fallback, churn benchmark, ramp-down observation and benchmark
  comparison with repeated runs to account for variability.
- **Acceptance:** stress and churn complete without monotonic growth of
  entries/handles/pending maps/`resolution_cache`; Ready and stale resident
  logical bytes return to baseline after churn; adapter is reported; GPU checks
  are executed with zero skips in the target acceptance run; existing P5.6
  rendering benchmarks do not regress when compared on identical scenarios and
  methodology, with variability accounted for by repeated runs.
- **Risks:** runtime cost of stress tests; driver caching hiding leaks (verify
  by handles/`GpuResourceRegistry`/logical bytes, not only Process Memory);
  single CPU measurement, changed scenario or changed methodology cannot
  establish a regression; CPU benchmark results must not be presented as FPS
  gains.

## 9. Validation Contract

P5.7 requires:

- **Unit tests:** id collection, manager and `GpuResourceRegistry` removal,
  pending queue cleanup, `resolution_cache` invalidation, Ready vs stale
  resident counters, logical byte formulas, UI report formatting (including
  separate Ready and stale resident values) and absent-renderer behavior.
- **GPU tests:** real-adapter upload/unload/fallback for meshes, materials and
  textures; texture replacement/reimport; material-before-texture and
  shared-texture fallback; Main Surface and Viewport tests proving removed or
  prepared stale draw data is not drawn; held shared `Arc<MaterialAsset>` test
  proving draw suppression until fallback rebind; GPU resource lifetime with
  already submitted commands (existing wgpu drop test remains valid).
- **Integration tests:** delete from content flow -> queue -> App drain ->
  renderer unload -> next frame in Main Surface and Viewport; shrink-reimport
  dropped ids; deleted asset still referenced by ECS; failed deletion/rollback
  leaves GPU state intact; race/lifecycle test where an upload completes after
  unload and is rejected, plus stale-revision rejection, with no resource or
  entry recreation.
- **Repeated load/unload tests:** at least 1000 create/upload/unload cycles
  without growing manager handles, `GpuResourceRegistry` entries, pending
  upload entries or `resolution_cache` entries; attempts to complete late
  uploads after unload must not grow counts.
- **Replacement/reimport tests:** same `AssetId` keeps handle stability; old
  resource drops; stale resident bytes return to Ready or are cleared on
  replacement; failed replacement preserves the old resource.
- **Dependency fallback tests:** material referencing a deleted texture uses
  fallback views; shared texture deletion rebinds all dependents; while a
  shared `Arc<MaterialAsset>` is intentionally held, that material is skipped
  in Main Surface and Viewport until retry rebuilds the fallback bind group.
- **Long-running stress:** many churn cycles on the real adapter with stable
  counts and Ready/stale resident logical bytes; pending maps and
  `resolution_cache` stay bounded; test duration and memory snapshots recorded.
- **Benchmark churn:** `gpu_asset_churn` from section 10.

GPU test reporting rules:

- Every GPU run must print/report the adapter actually used (name, backend,
  device/vendor identifiers where available) and the number of GPU checks run,
  passed, failed and skipped.
- Silent automatic skipping of GPU checks is forbidden. If no adapter is
  available outside the target environment, the run must explicitly log the
  reason and skip count; it must not look like a pass.
- In the target acceptance run on the project GPU (NVIDIA RTX 5060 Ti 8 GB,
  Vulkan/current test environment), GPU checks must really execute and the
  skipped count must be zero.
- The exact baseline test count must be established from the clean checkout at
  the start of P5.7.1 implementation. Do not carry forward the ambiguous
  `716/714` value from earlier reports.

## 10. Benchmarks

### 10.1 gpu_asset_churn

Add a new additive benchmark scenario named `gpu_asset_churn`:

- repeatedly upload, replace, reimport, delete and unload meshes, materials and
  textures (including multi-asset cycles);
- report `GpuResourceRegistry` Ready and stale resident counts and logical
  bytes separately by category, manager counts, per-entity model counts,
  instance buffer report, cache hit/miss counts, cumulative upload/reimport
  counts, CPU time per cycle and adapter info;
- restore the same live-asset baseline at the end of the scenario and show that
  Ready and stale resident entries/logical bytes return to baseline;
- deterministic fixtures/seed and stable scenario naming;
- do not modify existing P5.6 scenarios, their baseline JSON files or the
  benchmark methodology.

CPU timings from this scenario are lifecycle-overhead measurements. They must
not be reported as general FPS gains.

### 10.2 instance_ramp_down

Add an observational scenario named `instance_ramp_down`:

- ramp instance counts up, then down, and record active bytes, capacity bytes,
  peak bytes and reallocation counts for main/viewport/shadow paths over the
  sequence;
- only measure existing behavior. Do not add shrink policy, hysteresis or
  buffer reallocation changes in P5.7.

Benchmark comparison rules:

- Compare only identical scenarios, settings, adapter, build profile and
  methodology. Do not compare a changed scenario or a changed methodology as a
  regression baseline.
- Account for run-to-run variability: use repeated runs and the existing
  benchmark harness aggregation; do not claim a regression from a single CPU
  measurement.
- CPU timings from lifecycle scenarios are lifecycle-overhead measurements;
  they are not general FPS or GPU frame-time gains.
- Existing P5.6 baseline JSON files remain unchanged.

## 11. Non-Goals

| Excluded item | Reason |
|---|---|
| Mipmap generation | Separate texture feature requiring a GPU downsample/blit pass, semantic-aware sRGB filtering and mip memory accounting; deferred to P5.8 Texture Pipeline & Mipmaps. |
| Device loss recovery | Requires recreating device/queue/surface, all GPU resources, pipelines, render targets, egui registrations, viewport and scene upload; high risk, separate robustness stage after P5.7. |
| Instance buffer shrink/hysteresis | No confirmed memory problem at current peaks; needs ramp-down data first and risks reallocation oscillation; `instance_ramp_down` only observes. |
| 64-bit AssetId key unification | Latent type-level issue in batch/model keys; touches hot render paths and is not required to fix lifecycle leaks; separate small refactor. |
| Physical VRAM measurement | Not portable or reliable through wgpu; P5.7 reports logical tracked sizes with the required caption only. |
| Disk AssetCache/LRU changes | `AssetCache` is already a bounded CPU/disk LRU and is not the GPU resource cache; no change needed. |
| Rendering algorithm changes | Preserve P5.6 transparency and P5.5 instancing behavior; P5.7 is lifecycle/accounting only. |
| OIT and other new rendering features | New feature scope; out of scope for P5.7. |
| Full asset serialization/scene format changes | Backward compatibility with existing scenes, asset serialization and handle stability must be kept. |

## 12. Acceptance Criteria

The following results must be demonstrated with tests and the target GPU run:

- Deleting an asset releases the corresponding handles in all GPU asset
  managers, clears all engine long-lived strong references and pending upload
  entries, and invalidates matching `resolution_cache` entries and prepared draw
  data.
- The `GpuResourceRegistry` does not retain deleted live entries and does not
  accumulate deleted records without bound. Ready bytes and stale resident bytes
  are tracked and shown separately.
- Materials that used a deleted texture use fallback views and draw correctly.
  While a shared `Arc<MaterialAsset>` delays the fallback rebind, the dependent
  material is not drawn with its old bind group in Main Surface or Viewport;
  the draw resumes after fallback rebind completes. A test with an intentionally
  held shared `Arc` covers this case.
- Main Surface and Viewport do not draw removed resources or prepared stale draw
  data in the next frame; both paths are covered by tests.
- A late or late-completing upload result after unload is rejected by the
  `AssetId`/revision lifecycle check and cannot create a resource, handle,
  `GpuResourceRegistry` entry or pending upload. A race/lifecycle test covers
  this case.
- Repeated load/unload/reimport cycles do not monotonically grow
  `GpuResourceRegistry` entries, handles, model buffers, pending uploads or
  `resolution_cache` entries.
- Logical sizes decrease after unload and return to baseline after churn; stale
  resident resources remain accounted separately while still resident.
- Performance UI shows the required logical metrics, including separate Ready
  counts/bytes and stale resident counts/bytes, cumulative counters,
  diagnostics, and main/viewport/shadow instance active/capacity/peak and
  reallocations, with the exact caption
  `Logical tracked sizes; not physical GPU allocation.`
- The hot render path and UI paint path do not gain O(N)
  `GpuResourceRegistry`/resource scans; snapshots are cached or throttled.
- Existing P5.6 rendering benchmarks do not regress when compared on identical
  scenarios and methodology with variability accounted for by repeated runs; no
  regression conclusion is made from a single CPU measurement. P5.6 baseline
  JSON files remain unchanged.
- Failed deletion/reimport does not unload live GPU resources; rollback keeps
  the previous GPU state.
- GPU validation runs on the real adapter and reports it, with zero skipped GPU
  checks in the target acceptance run.
- Existing P5.6 transparency behavior, P5.5 GPU instancing behavior, scene
  format, asset serialization and handle stability for surviving assets remain
  unchanged.

## 13. Project Invariants

- P5.6 transparency behavior and P5.5 GPU instancing behavior are frozen.
- Existing scene format and asset serialization remain compatible.
- Existing handle stability must be preserved unless a later contract
  explicitly justifies a change.
- P5.6 acceptance report and baselines are immutable history; do not edit them.
- Keep wgpu resource Drop semantics for in-flight commands; do not add custom
  reference counting or deferred destruction without proven need.
- Any future task outside the scope of this contract requires its own design
  and acceptance criteria.
