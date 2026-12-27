use crate::asset_database::{AssetDatabase, AssetId, AssetLoadState, AssetType};
use crate::asset_storage::{AssetCache, AssetStorage};
use bevy_ecs::resource::Resource;
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, marker::PhantomData, path::PathBuf, sync::Arc};

#[derive(Debug, Serialize, Deserialize)]
pub struct Handle<T> {
    id: AssetId,
    #[serde(skip)]
    _marker: PhantomData<fn() -> T>,
}

impl<T> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<T> Eq for Handle<T> {}

impl<T> std::hash::Hash for Handle<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl<T> Copy for Handle<T> {}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Handle<T> {
    pub fn new(id: AssetId) -> Self {
        Self {
            id,
            _marker: PhantomData,
        }
    }

    pub fn from_id(id: u64) -> Self {
        Self {
            id: AssetId::from_u64(id),
            _marker: PhantomData,
        }
    }

    pub fn id(self) -> u64 {
        self.id.as_u64()
    }

    pub fn asset_id(self) -> AssetId {
        self.id
    }
}

impl<T> Default for Handle<T> {
    fn default() -> Self {
        Self {
            id: AssetId::nil(),
            _marker: PhantomData,
        }
    }
}

/// Events for asset operations
#[derive(Debug, Clone)]
pub enum AssetEvent {
    Loaded(AssetId),
    Failed(AssetId),
    Unloaded(AssetId),
    Reloaded(AssetId),
}

/// Trait for assets that can be loaded from storage
pub trait Asset: Send + Sync + 'static {
    fn asset_type() -> AssetType;
}

/// Asset data that can be serialized/deserialized
pub trait AssetData: Send + Sync + 'static + std::fmt::Debug {
    fn from_bytes(bytes: &[u8]) -> Result<Self, String>
    where
        Self: Sized;
    fn to_bytes(&self) -> Vec<u8>;
    fn as_any(&self) -> &dyn std::any::Any;
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

impl<T: Serialize + for<'de> Deserialize<'de> + Send + Sync + 'static + std::fmt::Debug> AssetData
    for T
{
    fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        ron::de::from_bytes(bytes).map_err(|e| e.to_string())
    }

    fn to_bytes(&self) -> Vec<u8> {
        ron::ser::to_string(self).unwrap().into_bytes()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// In-memory asset manager for loaded resources (GPU meshes, materials, textures, etc.)
#[derive(Debug, Resource)]
pub struct AssetManager<T, K = String> {
    assets: HashMap<Handle<T>, Arc<T>>,
    paths: HashMap<K, Handle<T>>,
    by_asset_id: HashMap<AssetId, Handle<T>>,
    next_id: u64,
}

impl<T, K: Eq + std::hash::Hash> Default for AssetManager<T, K> {
    fn default() -> Self {
        Self {
            assets: HashMap::new(),
            paths: HashMap::new(),
            by_asset_id: HashMap::new(),
            next_id: 1,
        }
    }
}

impl<T, K: Eq + std::hash::Hash> AssetManager<T, K> {
    pub fn insert(&mut self, key: K, asset: T) -> Handle<T> {
        let handle = Handle::from_id(self.next_id);
        self.next_id += 1;
        self.by_asset_id.insert(handle.asset_id(), handle);
        self.assets.insert(handle, Arc::new(asset));
        self.insert_key(key, handle);
        handle
    }

    pub fn insert_with_id(&mut self, key: K, asset_id: AssetId, asset: T) -> Handle<T> {
        let handle = Handle::new(asset_id);
        self.by_asset_id.insert(asset_id, handle);
        self.assets.insert(handle, Arc::new(asset));
        self.insert_key(key, handle);
        handle
    }

    pub fn replace(&mut self, key: &K, asset: T) -> Option<Handle<T>> {
        let handle = self.paths.get(key).copied()?;
        self.assets.insert(handle, Arc::new(asset));
        Some(handle)
    }

    pub fn get(&self, handle: Handle<T>) -> Option<Arc<T>> {
        self.assets.get(&handle).cloned()
    }

    pub fn get_ref(&self, handle: Handle<T>) -> Option<&T> {
        self.assets.get(&handle).map(Arc::as_ref)
    }

    pub fn get_mut(&mut self, handle: Handle<T>) -> Option<&mut T> {
        self.assets.get_mut(&handle).and_then(Arc::get_mut)
    }

    pub fn get_by_asset_id(&self, asset_id: AssetId) -> Option<Handle<T>> {
        self.by_asset_id.get(&asset_id).copied()
    }

    pub fn get_by_key(&self, key: &K) -> Option<Handle<T>> {
        self.paths.get(key).copied()
    }

    /// Register a key alias for `handle`.
    ///
    /// Key ownership is guarded: if `key` already maps to a different
    /// handle, the existing mapping is kept (and the conflict is
    /// logged) instead of being stolen. Re-registering the same handle
    /// is a no-op. Removal (`remove`/`remove_by_asset_id`) detaches
    /// only keys that actually point at that handle.
    pub fn insert_key(&mut self, key: K, handle: Handle<T>) {
        if let Some(existing) = self.paths.get(&key)
            && *existing != handle
        {
            tracing::warn!(
                existing_asset = %existing.asset_id(),
                requested_asset = %handle.asset_id(),
                "asset manager key is already owned by a different handle; keeping the existing mapping"
            );
            return;
        }
        self.paths.insert(key, handle);
    }

    pub fn remove_key(&mut self, key: &K) -> Option<Handle<T>> {
        self.paths.remove(key)
    }

    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.paths.keys()
    }

    /// Iterate over all asset handles and values (used by GPU resource cleanup).
    pub fn iter(&self) -> impl Iterator<Item = (&Handle<T>, &T)> {
        self.assets
            .iter()
            .map(|(handle, arc)| (handle, Arc::as_ref(arc)))
    }

    pub fn load_cached<F>(&mut self, key: K, loader: F) -> Handle<T>
    where
        F: FnOnce() -> T,
    {
        if let Some(handle) = self.paths.get(&key).copied() {
            return handle;
        }
        self.insert(key, loader())
    }

    pub fn len(&self) -> usize {
        self.assets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.assets.is_empty()
    }

    pub fn remove(&mut self, handle: Handle<T>) -> Option<Arc<T>> {
        self.by_asset_id.remove(&handle.asset_id());
        self.paths.retain(|_, v| *v != handle);
        self.assets.remove(&handle)
    }

    pub fn remove_by_asset_id(&mut self, asset_id: AssetId) -> Option<Arc<T>> {
        if let Some(handle) = self.by_asset_id.remove(&asset_id) {
            self.paths.retain(|_, v| *v != handle);
            self.assets.remove(&handle)
        } else {
            None
        }
    }
}

/// Kind of GPU resource uploaded to the graphics device
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuResourceKind {
    Mesh,
    Material,
    Texture,
}

/// Lifecycle status of a GPU-side resource
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuResourceStatus {
    /// Queued or requested, not yet uploaded
    PendingUpload,
    /// Successfully uploaded and valid on the GPU
    Ready,
    /// Asset revision has changed; GPU copy is outdated
    Stale,
    /// Failed to upload or invalid data
    Failed,
    /// Explicitly freed or unloaded from the GPU
    Unloaded,
}

/// Metadata entry for a single GPU-resident resource
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuResourceEntry {
    pub asset_id: AssetId,
    pub revision: u64,
    pub kind: GpuResourceKind,
    pub handle_id: u64,
    pub status: GpuResourceStatus,
    /// Total logical requested bytes for this resource (for meshes:
    /// vertex + index bytes once Stage 2 supplies the split).
    pub size_bytes: usize,
    /// Mesh-only split of `size_bytes` into vertex-buffer bytes.
    /// `None` means "not yet supplied by production upload" (Stage 2
    /// integrates real split plumbing) — it must never be read as a
    /// reliable zero. Always `None` for non-mesh kinds.
    #[serde(default)]
    pub vertex_bytes: Option<usize>,
    /// Mesh-only split of `size_bytes` into index-buffer bytes; same
    /// `None` semantics as `vertex_bytes`.
    #[serde(default)]
    pub index_bytes: Option<usize>,
    pub last_used: std::time::SystemTime,
}

/// Detailed instrumentation statistics for GPU resources
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuResourceStats {
    /// Cumulative uploads (never decreased by stale/remove).
    pub uploaded_meshes: usize,
    pub uploaded_textures: usize,
    pub uploaded_materials: usize,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub reimport_count: usize,
    /// Cumulative transitions into `Failed` (see `mark_failed`).
    #[serde(default)]
    pub failure_count: usize,
    /// Live count of entries currently `Stale`.
    pub stale_count: usize,
    /// Legacy name kept for compatibility. Despite the name this is
    /// EXACT logical requested bytes of currently-`Ready` entries
    /// (not physical VRAM, excludes stale residents). See
    /// `ready_memory_bytes`, the unambiguous alias filled with the
    /// same value.
    pub approximate_memory_bytes: usize,
    /// Exact logical requested bytes of currently-`Ready` entries.
    #[serde(default)]
    pub ready_memory_bytes: usize,
    /// Exact logical requested bytes of currently-`Stale` resident
    /// entries (last-known sizes; old GPU object still engine-held).
    #[serde(default)]
    pub stale_resident_memory_bytes: usize,
}

/// Compact live snapshot of registry totals (P5.7.2 Stage 1), copied
/// from incremental caches in O(1). Ready and stale-resident values
/// are always reported separately. Mesh vertex/index split sums are
/// `Some` only when every contributing mesh entry of that status has
/// a supplied split; otherwise `None` (awaiting Stage 2 plumbing) —
/// never a fabricated zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpuResourceLiveTotals {
    pub ready_mesh_count: usize,
    pub ready_material_count: usize,
    pub ready_texture_count: usize,
    pub ready_mesh_bytes: usize,
    pub ready_material_bytes: usize,
    pub ready_texture_bytes: usize,
    pub stale_mesh_count: usize,
    pub stale_material_count: usize,
    pub stale_texture_count: usize,
    pub stale_mesh_bytes: usize,
    pub stale_material_bytes: usize,
    pub stale_texture_bytes: usize,
    /// Sum of vertex-buffer bytes over Ready meshes, if fully known.
    pub ready_mesh_vertex_bytes: Option<usize>,
    /// Sum of index-buffer bytes over Ready meshes, if fully known.
    pub ready_mesh_index_bytes: Option<usize>,
    /// Sum of vertex-buffer bytes over Stale meshes, if fully known.
    pub stale_mesh_vertex_bytes: Option<usize>,
    /// Sum of index-buffer bytes over Stale meshes, if fully known.
    pub stale_mesh_index_bytes: Option<usize>,
    /// Diagnostic live counts (entries currently in each status).
    pub pending_count: usize,
    pub failed_count: usize,
    pub unloaded_count: usize,
    /// Cumulative transitions into `Failed` (monotonic).
    pub failure_count: usize,
}

impl GpuResourceLiveTotals {
    pub fn ready_total_count(&self) -> usize {
        self.ready_mesh_count + self.ready_material_count + self.ready_texture_count
    }

    pub fn ready_total_bytes(&self) -> usize {
        self.ready_mesh_bytes + self.ready_material_bytes + self.ready_texture_bytes
    }

    pub fn stale_total_count(&self) -> usize {
        self.stale_mesh_count + self.stale_material_count + self.stale_texture_count
    }

    pub fn stale_total_bytes(&self) -> usize {
        self.stale_mesh_bytes + self.stale_material_bytes + self.stale_texture_bytes
    }
}

fn kind_index(kind: GpuResourceKind) -> usize {
    match kind {
        GpuResourceKind::Mesh => 0,
        GpuResourceKind::Material => 1,
        GpuResourceKind::Texture => 2,
    }
}

/// Whether an entry contribution is being added to or removed from
/// the incremental caches.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ContributionSign {
    Add,
    Subtract,
}

/// Registry tracking all GPU resource allocations, revisions, and lifecycle states.
///
/// Live Ready/stale-resident totals are maintained incrementally in
/// cached per-kind arrays (P5.7.2 Stage 1) so `stats()`,
/// `total_gpu_memory()` and `count_by_status()` are O(1) and never
/// scan `entries`. Every mutation goes through the single
/// subtract-old / mutate / add-new contribution helper.
#[derive(Debug, Default, Resource, Clone)]
pub struct GpuResourceRegistry {
    entries: HashMap<AssetId, GpuResourceEntry>,
    cache_hits: usize,
    cache_misses: usize,
    reimport_count: usize,
    uploaded_meshes: usize,
    uploaded_textures: usize,
    uploaded_materials: usize,
    /// Cumulative transitions into `Failed` (monotonic).
    failure_count: usize,
    // Incremental live caches, indexed by `kind_index`.
    ready_count: [usize; 3],
    ready_bytes: [usize; 3],
    stale_count: [usize; 3],
    stale_bytes: [usize; 3],
    pending_count: usize,
    failed_live_count: usize,
    unloaded_count: usize,
    /// Mesh vertex/index split sums per status (Ready, Stale), plus
    /// counts of entries missing split data. A sum is reported only
    /// when the missing count is zero.
    ready_mesh_vertex_bytes: usize,
    ready_mesh_index_bytes: usize,
    ready_mesh_split_missing: usize,
    stale_mesh_vertex_bytes: usize,
    stale_mesh_index_bytes: usize,
    stale_mesh_split_missing: usize,
}

impl GpuResourceRegistry {
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            cache_hits: 0,
            cache_misses: 0,
            reimport_count: 0,
            uploaded_meshes: 0,
            uploaded_textures: 0,
            uploaded_materials: 0,
            failure_count: 0,
            ready_count: [0; 3],
            ready_bytes: [0; 3],
            stale_count: [0; 3],
            stale_bytes: [0; 3],
            pending_count: 0,
            failed_live_count: 0,
            unloaded_count: 0,
            ready_mesh_vertex_bytes: 0,
            ready_mesh_index_bytes: 0,
            ready_mesh_split_missing: 0,
            stale_mesh_vertex_bytes: 0,
            stale_mesh_index_bytes: 0,
            stale_mesh_split_missing: 0,
        }
    }

    /// Checked cache subtraction. Underflow here means the
    /// incremental bookkeeping has drifted from `entries` — an
    /// invariant bug that must be loud in debug/test builds instead
    /// of being masked by saturating arithmetic in production.
    fn cache_sub(current: usize, delta: usize, what: &str) -> usize {
        debug_assert!(
            delta <= current,
            "gpu registry cache underflow for {what}: current={current} delta={delta}"
        );
        current
            .checked_sub(delta)
            .expect("gpu registry cache invariant violated: subtraction underflow")
    }

    fn cache_add(current: usize, delta: usize, what: &str) -> usize {
        current
            .checked_add(delta)
            .expect("gpu registry cache invariant violated: addition overflow")
    }

    /// The single place where an entry contributes to (or is removed
    /// from) the incremental live caches. All mutators subtract the
    /// old entry's contribution before mutating it and add the new
    /// contribution afterwards.
    fn apply_contribution(&mut self, entry: &GpuResourceEntry, sign: ContributionSign) {
        let k = kind_index(entry.kind);
        let add = sign == ContributionSign::Add;
        let adjust_count = |c: &mut usize| {
            *c = if add {
                Self::cache_add(*c, 1, "entry count")
            } else {
                Self::cache_sub(*c, 1, "entry count")
            }
        };
        let adjust_bytes = |c: &mut usize| {
            *c = if add {
                Self::cache_add(*c, entry.size_bytes, "entry bytes")
            } else {
                Self::cache_sub(*c, entry.size_bytes, "entry bytes")
            }
        };
        match entry.status {
            GpuResourceStatus::Ready => {
                adjust_count(&mut self.ready_count[k]);
                adjust_bytes(&mut self.ready_bytes[k]);
                if entry.kind == GpuResourceKind::Mesh {
                    Self::apply_mesh_split(
                        entry,
                        sign,
                        &mut self.ready_mesh_vertex_bytes,
                        &mut self.ready_mesh_index_bytes,
                        &mut self.ready_mesh_split_missing,
                    );
                }
            }
            GpuResourceStatus::Stale => {
                adjust_count(&mut self.stale_count[k]);
                adjust_bytes(&mut self.stale_bytes[k]);
                if entry.kind == GpuResourceKind::Mesh {
                    Self::apply_mesh_split(
                        entry,
                        sign,
                        &mut self.stale_mesh_vertex_bytes,
                        &mut self.stale_mesh_index_bytes,
                        &mut self.stale_mesh_split_missing,
                    );
                }
            }
            GpuResourceStatus::PendingUpload => adjust_count(&mut self.pending_count),
            GpuResourceStatus::Failed => adjust_count(&mut self.failed_live_count),
            GpuResourceStatus::Unloaded => adjust_count(&mut self.unloaded_count),
        }
    }

    fn apply_mesh_split(
        entry: &GpuResourceEntry,
        sign: ContributionSign,
        vertex_total: &mut usize,
        index_total: &mut usize,
        missing: &mut usize,
    ) {
        match (entry.vertex_bytes, entry.index_bytes) {
            (Some(vertex), Some(index)) => {
                if sign == ContributionSign::Add {
                    *vertex_total = Self::cache_add(*vertex_total, vertex, "mesh vertex bytes");
                    *index_total = Self::cache_add(*index_total, index, "mesh index bytes");
                } else {
                    *vertex_total = Self::cache_sub(*vertex_total, vertex, "mesh vertex bytes");
                    *index_total = Self::cache_sub(*index_total, index, "mesh index bytes");
                }
            }
            _ => {
                *missing = if sign == ContributionSign::Add {
                    Self::cache_add(*missing, 1, "mesh split missing count")
                } else {
                    Self::cache_sub(*missing, 1, "mesh split missing count")
                };
            }
        }
    }

    /// Subtract the contribution of the entry currently stored for
    /// `asset_id`, if any. Returns nothing; callers re-read/mutate
    /// the entry afterwards and add its new contribution.
    fn subtract_existing(&mut self, asset_id: AssetId) {
        if let Some(entry) = self.entries.get(&asset_id).cloned() {
            self.apply_contribution(&entry, ContributionSign::Subtract);
        }
    }

    /// Live totals copied from the incremental caches in O(1). Never
    /// mutates the registry and never allocates.
    pub fn live_totals(&self) -> GpuResourceLiveTotals {
        let split = |missing: usize, vertex: usize, index: usize| {
            if missing == 0 { Some(vertex) } else { None }.map(|v| (v, index))
        };
        let (ready_vertex, ready_index) = match split(
            self.ready_mesh_split_missing,
            self.ready_mesh_vertex_bytes,
            self.ready_mesh_index_bytes,
        ) {
            Some((v, i)) => (Some(v), Some(i)),
            None => (None, None),
        };
        let (stale_vertex, stale_index) = match split(
            self.stale_mesh_split_missing,
            self.stale_mesh_vertex_bytes,
            self.stale_mesh_index_bytes,
        ) {
            Some((v, i)) => (Some(v), Some(i)),
            None => (None, None),
        };
        GpuResourceLiveTotals {
            ready_mesh_count: self.ready_count[kind_index(GpuResourceKind::Mesh)],
            ready_material_count: self.ready_count[kind_index(GpuResourceKind::Material)],
            ready_texture_count: self.ready_count[kind_index(GpuResourceKind::Texture)],
            ready_mesh_bytes: self.ready_bytes[kind_index(GpuResourceKind::Mesh)],
            ready_material_bytes: self.ready_bytes[kind_index(GpuResourceKind::Material)],
            ready_texture_bytes: self.ready_bytes[kind_index(GpuResourceKind::Texture)],
            stale_mesh_count: self.stale_count[kind_index(GpuResourceKind::Mesh)],
            stale_material_count: self.stale_count[kind_index(GpuResourceKind::Material)],
            stale_texture_count: self.stale_count[kind_index(GpuResourceKind::Texture)],
            stale_mesh_bytes: self.stale_bytes[kind_index(GpuResourceKind::Mesh)],
            stale_material_bytes: self.stale_bytes[kind_index(GpuResourceKind::Material)],
            stale_texture_bytes: self.stale_bytes[kind_index(GpuResourceKind::Texture)],
            ready_mesh_vertex_bytes: ready_vertex,
            ready_mesh_index_bytes: ready_index,
            stale_mesh_vertex_bytes: stale_vertex,
            stale_mesh_index_bytes: stale_index,
            pending_count: self.pending_count,
            failed_count: self.failed_live_count,
            unloaded_count: self.unloaded_count,
            failure_count: self.failure_count,
        }
    }

    /// Cumulative number of transitions into `Failed`.
    pub fn failure_count(&self) -> usize {
        self.failure_count
    }

    /// Check if the GPU resource for `asset_id` exists, is in `Ready` status, and matches `revision`.
    pub fn is_up_to_date(&self, asset_id: AssetId, revision: u64) -> bool {
        if let Some(entry) = self.entries.get(&asset_id) {
            entry.status == GpuResourceStatus::Ready && entry.revision == revision
        } else {
            false
        }
    }

    /// Get the resource entry for an asset
    pub fn get(&self, asset_id: AssetId) -> Option<&GpuResourceEntry> {
        self.entries.get(&asset_id)
    }

    /// Whether an upload result at `revision` may replace the current GPU
    /// state for `asset_id`. A late result for an older revision must never
    /// overwrite a newer registered revision; equal or newer revisions stay
    /// valid replacement uploads (P5.7.1, late upload protection).
    pub fn accepts_upload_revision(&self, asset_id: AssetId, revision: u64) -> bool {
        self.entries
            .get(&asset_id)
            .is_none_or(|entry| revision >= entry.revision)
    }

    /// Register or update an uploaded GPU resource
    pub fn register_upload(
        &mut self,
        asset_id: AssetId,
        revision: u64,
        kind: GpuResourceKind,
        handle_id: u64,
        size_bytes: usize,
    ) {
        self.register_upload_detailed(asset_id, revision, kind, handle_id, size_bytes, None, None);
    }

    /// Register or update an uploaded GPU resource with an optional
    /// mesh vertex/index split (Stage 2 supplies real values from
    /// production mesh upload; `None` = not yet known, never a
    /// reliable zero). Non-mesh kinds ignore the split.
    #[allow(clippy::too_many_arguments)]
    pub fn register_upload_detailed(
        &mut self,
        asset_id: AssetId,
        revision: u64,
        kind: GpuResourceKind,
        handle_id: u64,
        size_bytes: usize,
        vertex_bytes: Option<usize>,
        index_bytes: Option<usize>,
    ) {
        self.subtract_existing(asset_id);
        let is_mesh = kind == GpuResourceKind::Mesh;
        let entry = GpuResourceEntry {
            asset_id,
            revision,
            kind,
            handle_id,
            status: GpuResourceStatus::Ready,
            size_bytes,
            vertex_bytes: if is_mesh { vertex_bytes } else { None },
            index_bytes: if is_mesh { index_bytes } else { None },
            last_used: std::time::SystemTime::now(),
        };
        self.apply_contribution(&entry, ContributionSign::Add);
        self.entries.insert(asset_id, entry);
    }

    /// Mark a resource as pending upload
    pub fn mark_pending(&mut self, asset_id: AssetId, revision: u64, kind: GpuResourceKind) {
        self.subtract_existing(asset_id);
        let entry = GpuResourceEntry {
            asset_id,
            revision,
            kind,
            handle_id: self
                .entries
                .get(&asset_id)
                .map_or(0, |existing| existing.handle_id),
            status: GpuResourceStatus::PendingUpload,
            // Preserved prior semantics: an existing entry keeps its
            // size_bytes value while pending; it simply stops
            // contributing to Ready/stale byte totals.
            size_bytes: self
                .entries
                .get(&asset_id)
                .map_or(0, |existing| existing.size_bytes),
            vertex_bytes: self
                .entries
                .get(&asset_id)
                .and_then(|existing| existing.vertex_bytes),
            index_bytes: self
                .entries
                .get(&asset_id)
                .and_then(|existing| existing.index_bytes),
            last_used: std::time::SystemTime::now(),
        };
        self.apply_contribution(&entry, ContributionSign::Add);
        self.entries.insert(asset_id, entry);
    }

    /// Mark a resource as stale (needs re-upload due to reimport)
    pub fn mark_stale(&mut self, asset_id: AssetId) {
        self.subtract_existing(asset_id);
        if let Some(entry) = self.entries.get_mut(&asset_id) {
            entry.status = GpuResourceStatus::Stale;
            let snapshot = entry.clone();
            self.apply_contribution(&snapshot, ContributionSign::Add);
        }
    }

    /// Mark an upload as terminally failed for this exact revision.
    ///
    /// The cumulative `failure_count` increments only on a genuine
    /// transition into `Failed` (absent entry created as Failed, or
    /// an existing non-Failed entry becomes Failed). Repeated calls
    /// against an already-Failed entry keep the count stable.
    pub fn mark_failed(&mut self, asset_id: AssetId, revision: u64, kind: GpuResourceKind) {
        let previous_status = self.entries.get(&asset_id).map(|e| e.status);
        let is_new_failure = previous_status != Some(GpuResourceStatus::Failed);
        self.subtract_existing(asset_id);
        let entry = GpuResourceEntry {
            asset_id,
            revision,
            kind,
            handle_id: 0,
            status: GpuResourceStatus::Failed,
            size_bytes: 0,
            vertex_bytes: None,
            index_bytes: None,
            last_used: std::time::SystemTime::now(),
        };
        self.apply_contribution(&entry, ContributionSign::Add);
        self.entries.insert(asset_id, entry);
        if is_new_failure {
            self.failure_count = Self::cache_add(self.failure_count, 1, "failure count");
        }
    }

    /// Whether the requested revision has reached a terminal GPU state.
    pub fn is_settled(&self, asset_id: AssetId, revision: u64) -> bool {
        self.entries.get(&asset_id).is_some_and(|entry| {
            entry.revision == revision
                && matches!(
                    entry.status,
                    GpuResourceStatus::Ready | GpuResourceStatus::Failed
                )
        })
    }

    pub fn is_failed_at_revision(&self, asset_id: AssetId, revision: u64) -> bool {
        self.entries.get(&asset_id).is_some_and(|entry| {
            entry.revision == revision && entry.status == GpuResourceStatus::Failed
        })
    }

    /// Mark a resource as unloaded (diagnostic/test semantics only;
    /// production unload uses `remove`).
    pub fn mark_unloaded(&mut self, asset_id: AssetId) {
        self.subtract_existing(asset_id);
        if let Some(entry) = self.entries.get_mut(&asset_id) {
            entry.status = GpuResourceStatus::Unloaded;
            entry.size_bytes = 0;
            entry.vertex_bytes = None;
            entry.index_bytes = None;
            let snapshot = entry.clone();
            self.apply_contribution(&snapshot, ContributionSign::Add);
        }
    }

    /// Remove a resource entry completely
    pub fn remove(&mut self, asset_id: AssetId) -> Option<GpuResourceEntry> {
        let removed = self.entries.remove(&asset_id)?;
        self.apply_contribution(&removed, ContributionSign::Subtract);
        Some(removed)
    }

    /// Total exact logical requested bytes across all `Ready`
    /// resources. O(1) from incremental caches; excludes stale
    /// residents and is not physical VRAM.
    pub fn total_gpu_memory(&self) -> usize {
        self.ready_bytes[0] + self.ready_bytes[1] + self.ready_bytes[2]
    }

    /// Number of entries currently in `status`. O(1) from caches.
    pub fn count_by_status(&self, status: GpuResourceStatus) -> usize {
        match status {
            GpuResourceStatus::PendingUpload => self.pending_count,
            GpuResourceStatus::Ready => {
                self.ready_count[0] + self.ready_count[1] + self.ready_count[2]
            }
            GpuResourceStatus::Stale => {
                self.stale_count[0] + self.stale_count[1] + self.stale_count[2]
            }
            GpuResourceStatus::Failed => self.failed_live_count,
            GpuResourceStatus::Unloaded => self.unloaded_count,
        }
    }

    /// Get all entries
    pub fn entries(&self) -> impl Iterator<Item = &GpuResourceEntry> {
        self.entries.values()
    }

    pub fn record_cache_hit(&mut self) {
        self.cache_hits += 1;
    }

    pub fn record_cache_miss(&mut self) {
        self.cache_misses += 1;
    }

    pub fn record_reimport(&mut self) {
        self.reimport_count += 1;
    }

    pub fn record_uploaded_mesh(&mut self) {
        self.uploaded_meshes += 1;
    }

    pub fn record_uploaded_texture(&mut self) {
        self.uploaded_textures += 1;
    }

    pub fn record_uploaded_material(&mut self) {
        self.uploaded_materials += 1;
    }

    /// Retrieve snapshot of GPU resource statistics. O(1): every
    /// field is copied from cumulative counters or incremental live
    /// caches; no entry scan, allocation or formatting.
    pub fn stats(&self) -> GpuResourceStats {
        let ready_bytes = self.total_gpu_memory();
        GpuResourceStats {
            uploaded_meshes: self.uploaded_meshes,
            uploaded_textures: self.uploaded_textures,
            uploaded_materials: self.uploaded_materials,
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            reimport_count: self.reimport_count,
            failure_count: self.failure_count,
            stale_count: self.count_by_status(GpuResourceStatus::Stale),
            approximate_memory_bytes: ready_bytes,
            ready_memory_bytes: ready_bytes,
            stale_resident_memory_bytes: self.stale_bytes[0]
                + self.stale_bytes[1]
                + self.stale_bytes[2],
        }
    }

    /// Test-only oracle: recomputes live totals by scanning entries.
    /// Production code must never call this; it exists so tests can
    /// prove the incremental caches agree with the entry map after
    /// every operation.
    #[cfg(test)]
    fn oracle_live_totals(&self) -> GpuResourceLiveTotals {
        let mut totals = GpuResourceLiveTotals {
            failure_count: self.failure_count,
            ..Default::default()
        };
        let mut ready_missing = 0usize;
        let mut stale_missing = 0usize;
        for entry in self.entries.values() {
            let k = kind_index(entry.kind);
            match entry.status {
                GpuResourceStatus::Ready => {
                    match k {
                        0 => totals.ready_mesh_count += 1,
                        1 => totals.ready_material_count += 1,
                        _ => totals.ready_texture_count += 1,
                    }
                    match k {
                        0 => totals.ready_mesh_bytes += entry.size_bytes,
                        1 => totals.ready_material_bytes += entry.size_bytes,
                        _ => totals.ready_texture_bytes += entry.size_bytes,
                    }
                    if entry.kind == GpuResourceKind::Mesh {
                        match (entry.vertex_bytes, entry.index_bytes) {
                            (Some(v), Some(i)) => {
                                totals.ready_mesh_vertex_bytes =
                                    Some(totals.ready_mesh_vertex_bytes.unwrap_or(0) + v);
                                totals.ready_mesh_index_bytes =
                                    Some(totals.ready_mesh_index_bytes.unwrap_or(0) + i);
                            }
                            _ => ready_missing += 1,
                        }
                    }
                }
                GpuResourceStatus::Stale => {
                    match k {
                        0 => totals.stale_mesh_count += 1,
                        1 => totals.stale_material_count += 1,
                        _ => totals.stale_texture_count += 1,
                    }
                    match k {
                        0 => totals.stale_mesh_bytes += entry.size_bytes,
                        1 => totals.stale_material_bytes += entry.size_bytes,
                        _ => totals.stale_texture_bytes += entry.size_bytes,
                    }
                    if entry.kind == GpuResourceKind::Mesh {
                        match (entry.vertex_bytes, entry.index_bytes) {
                            (Some(v), Some(i)) => {
                                totals.stale_mesh_vertex_bytes =
                                    Some(totals.stale_mesh_vertex_bytes.unwrap_or(0) + v);
                                totals.stale_mesh_index_bytes =
                                    Some(totals.stale_mesh_index_bytes.unwrap_or(0) + i);
                            }
                            _ => stale_missing += 1,
                        }
                    }
                }
                GpuResourceStatus::PendingUpload => totals.pending_count += 1,
                GpuResourceStatus::Failed => totals.failed_count += 1,
                GpuResourceStatus::Unloaded => totals.unloaded_count += 1,
            }
        }
        if totals.ready_mesh_count == 0 {
            // `live_totals` reports Some(0) when no mesh entry can be
            // missing a split; mirror that so the oracle agrees.
            totals.ready_mesh_vertex_bytes = Some(0);
            totals.ready_mesh_index_bytes = Some(0);
        } else if ready_missing > 0 {
            totals.ready_mesh_vertex_bytes = None;
            totals.ready_mesh_index_bytes = None;
        }
        if totals.stale_mesh_count == 0 {
            totals.stale_mesh_vertex_bytes = Some(0);
            totals.stale_mesh_index_bytes = Some(0);
        } else if stale_missing > 0 {
            totals.stale_mesh_vertex_bytes = None;
            totals.stale_mesh_index_bytes = None;
        }
        totals
    }
}

/// Asset pipeline that integrates AssetDatabase, AssetStorage, and AssetCache for disk asset lifecycle
#[derive(Resource)]
pub struct AssetPipeline {
    pub database: AssetDatabase,
    pub storage: AssetStorage,
    pub cache: AssetCache,
}

impl AssetPipeline {
    pub fn new(database: AssetDatabase, storage: AssetStorage, cache: AssetCache) -> Self {
        Self {
            database,
            storage,
            cache,
        }
    }

    /// Get the asset database
    pub fn database(&self) -> &AssetDatabase {
        &self.database
    }

    /// Get mutable reference to the asset database
    pub fn database_mut(&mut self) -> &mut AssetDatabase {
        &mut self.database
    }

    /// Get the asset storage
    pub fn storage(&self) -> &AssetStorage {
        &self.storage
    }

    /// Get mutable reference to the asset storage
    pub fn storage_mut(&mut self) -> &mut AssetStorage {
        &mut self.storage
    }

    /// Get the asset cache
    pub fn cache(&self) -> &AssetCache {
        &self.cache
    }

    /// Get mutable reference to the asset cache
    pub fn cache_mut(&mut self) -> &mut AssetCache {
        &mut self.cache
    }

    /// Load an asset by ID
    pub fn load<T: Asset + AssetData>(&mut self, id: AssetId) -> Result<Handle<T>, String> {
        // Check if already in database
        if let Some(metadata) = self.database.registry.get(id) {
            if metadata.load_state == AssetLoadState::Loaded {
                return Ok(Handle::new(id));
            }
        }

        // Check cache first
        if let Some(data) = self.cache.get(id) {
            let _ = T::from_bytes(data)?;
            self.database
                .registry
                .set_load_state(id, AssetLoadState::Loaded);
            return Ok(Handle::new(id));
        }

        // Load from storage
        if self.storage.has_asset(id) {
            let data = self
                .storage
                .load_asset(id, T::asset_type())
                .map_err(|e| format!("Failed to load asset: {}", e))?;

            let _ = T::from_bytes(&data)?;

            // Cache the data
            self.cache.insert(id, data);
            self.database
                .registry
                .set_load_state(id, AssetLoadState::Loaded);

            return Ok(Handle::new(id));
        }

        Err(format!("Asset not found: {}", id))
    }

    /// Load an asset from source path
    pub fn load_from_path<T: Asset + AssetData>(
        &mut self,
        path: &PathBuf,
    ) -> Result<Handle<T>, String> {
        if let Some(id) = self.database.registry.find_by_source_path(path) {
            self.load(id)
        } else {
            Err(format!("Asset not registered at path: {}", path.display()))
        }
    }

    /// Get an asset by handle
    pub fn get<T: Asset + AssetData>(&self, handle: Handle<T>) -> Option<Arc<T>> {
        let id = handle.asset_id();
        if let Some(data) = self.cache.peek(id) {
            let asset_data = T::from_bytes(data).ok()?;
            Some(Arc::new(asset_data))
        } else if let Some(metadata) = self.database.registry.get(id) {
            if metadata.load_state == AssetLoadState::Loaded {
                let data = self.storage.load_asset(id, T::asset_type()).ok()?;
                let asset_data = T::from_bytes(&data).ok()?;
                Some(Arc::new(asset_data))
            } else {
                None
            }
        } else {
            None
        }
    }

    /// Register a new asset
    pub fn register<T: Asset + AssetData>(
        &mut self,
        name: String,
        asset: T,
        source_path: PathBuf,
    ) -> Handle<T> {
        let id = AssetId::new();
        let internal_path = self.storage.get_asset_path(id, T::asset_type());

        let metadata = crate::asset_database::AssetMetadata::new(
            id,
            name,
            T::asset_type(),
            source_path,
            internal_path,
        );

        let bytes = asset.to_bytes();

        // Store to disk
        self.storage
            .store_asset(id, T::asset_type(), &bytes)
            .expect("Failed to store asset");

        // Cache the data
        self.cache.insert(id, bytes);

        // Register in database. The id is freshly minted and the
        // internal path embeds it, so a unique-key conflict is
        // impossible in practice; `try_register` is used anyway so a
        // future change can never silently publish a half-mapped
        // record (P5.2.5.1). The signature stays infallible for API
        // compatibility: on the unreachable conflict the payload and
        // cache entries are dropped again and the registry error is
        // logged loudly instead of being treated as success.
        if let Err(conflict) = self.database.registry.try_register(metadata, None) {
            tracing::error!(
                asset_id = %id,
                error = %conflict,
                "asset registration conflicted; rolling back stored payload and cache entry"
            );
            let _ = self.storage.remove_asset(id);
            self.cache.remove(id);
            return Handle::default();
        }

        Handle::new(id)
    }

    /// Reload an asset
    pub fn reload<T: Asset + AssetData>(&mut self, handle: Handle<T>) -> Result<(), String> {
        let id = handle.asset_id();
        self.cache.remove(id);
        self.database
            .registry
            .set_load_state(id, AssetLoadState::NotLoaded);
        self.load::<T>(id)?;
        Ok(())
    }

    /// Unload an asset from memory (keeps it on disk)
    pub fn unload<T: Asset + AssetData>(&mut self, handle: Handle<T>) -> Result<(), String> {
        let id = handle.asset_id();
        self.cache.remove(id);
        self.database
            .registry
            .set_load_state(id, AssetLoadState::NotLoaded);
        Ok(())
    }

    /// Get all assets of a type
    pub fn get_all<T: Asset>(&self) -> Vec<Handle<T>> {
        let ids = self.database.registry.get_by_type(T::asset_type());
        ids.into_iter().map(Handle::new).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset_database::{AssetDatabase, AssetId, AssetMetadata, AssetType};
    use crate::asset_storage::{AssetCache, AssetStorage, AssetStorageConfig};
    use tempfile::TempDir;

    #[test]
    fn asset_manager_basic() {
        let temp = TempDir::new().unwrap();
        let config = AssetStorageConfig {
            project_root: temp.path().to_path_buf(),
            imported_dir: temp.path().join("Assets/Imported"),
            cache_dir: temp.path().join("Assets/Cache"),
            max_cache_size: 0,
            importer_version: 1,
        };

        let database = AssetDatabase::new();
        let storage = AssetStorage::new(config).unwrap();
        let cache = AssetCache::new(1024 * 1024); // 1MB

        let mut manager = AssetPipeline::new(database, storage, cache);

        // Test registering an asset
        #[derive(Serialize, Deserialize, Debug, PartialEq)]
        struct TestAsset {
            value: u32,
        }

        impl Asset for TestAsset {
            fn asset_type() -> AssetType {
                AssetType::Other
            }
        }

        let asset = TestAsset { value: 42 };
        let handle = manager.register("test_asset".to_string(), asset, PathBuf::from("test.asset"));

        // Test loading the asset
        let loaded = manager.get::<TestAsset>(handle).unwrap();
        assert_eq!(loaded.value, 42);
    }

    #[test]
    fn gpu_resource_registry_remove_drops_entry_and_keeps_cumulative_counters() {
        let mut registry = GpuResourceRegistry::new();
        let asset_id = AssetId::new();
        registry.register_upload(asset_id, 1, GpuResourceKind::Mesh, 1001, 4096);
        registry.record_uploaded_mesh();
        registry.record_cache_miss();
        registry.mark_stale(asset_id);

        let removed = registry.remove(asset_id).expect("entry must be removed");
        assert_eq!(removed.asset_id, asset_id);
        assert!(registry.get(asset_id).is_none());
        assert!(!registry.is_up_to_date(asset_id, 1));
        assert_eq!(registry.total_gpu_memory(), 0);
        assert_eq!(registry.count_by_status(GpuResourceStatus::Stale), 0);
        // Cumulative statistics keep their meaning after removal.
        let stats = registry.stats();
        assert_eq!(stats.uploaded_meshes, 1);
        assert_eq!(stats.cache_misses, 1);
        assert_eq!(stats.stale_count, 0);
        assert!(registry.remove(asset_id).is_none());
    }

    #[test]
    fn gpu_resource_registry_rejects_stale_upload_revision_only() {
        let mut registry = GpuResourceRegistry::new();
        let asset_id = AssetId::new();
        assert!(registry.accepts_upload_revision(asset_id, 1));

        registry.register_upload(asset_id, 2, GpuResourceKind::Texture, 7, 16);
        assert!(!registry.accepts_upload_revision(asset_id, 1));
        assert!(registry.accepts_upload_revision(asset_id, 2));
        assert!(registry.accepts_upload_revision(asset_id, 3));
    }

    #[test]
    fn gpu_resource_registry_lifecycle() {
        let mut registry = GpuResourceRegistry::new();
        let asset_id = AssetId::new();

        assert!(!registry.is_up_to_date(asset_id, 1));
        assert_eq!(registry.total_gpu_memory(), 0);

        // Upload revision 1
        registry.register_upload(asset_id, 1, GpuResourceKind::Mesh, 1001, 4096);
        assert!(registry.is_up_to_date(asset_id, 1));
        assert!(!registry.is_up_to_date(asset_id, 2));
        assert_eq!(registry.total_gpu_memory(), 4096);
        assert_eq!(
            registry.get(asset_id).unwrap().status,
            GpuResourceStatus::Ready
        );

        // Mark stale upon reimport
        registry.mark_stale(asset_id);
        assert!(!registry.is_up_to_date(asset_id, 1));
        assert_eq!(
            registry.get(asset_id).unwrap().status,
            GpuResourceStatus::Stale
        );

        // Re-upload with revision 2
        registry.register_upload(asset_id, 2, GpuResourceKind::Mesh, 1002, 8192);
        assert!(registry.is_up_to_date(asset_id, 2));
        assert_eq!(registry.total_gpu_memory(), 8192);

        // Unload
        registry.mark_unloaded(asset_id);
        assert!(!registry.is_up_to_date(asset_id, 2));
        assert_eq!(registry.total_gpu_memory(), 0);
        assert_eq!(
            registry.get(asset_id).unwrap().status,
            GpuResourceStatus::Unloaded
        );
    }

    #[test]
    fn asset_id_parse_and_metadata_revision() {
        let asset_id = AssetId::new();
        let mut meta = AssetMetadata::new(
            asset_id,
            "test_mesh".to_string(),
            AssetType::Mesh,
            PathBuf::from("models/test.glb"),
            PathBuf::from("cache/test.bin"),
        );

        assert_eq!(meta.revision, 0);
        let rev1 = meta.bump_revision();
        assert_eq!(rev1, 1);
        assert_eq!(meta.revision, 1);

        let id_str = meta.id.to_string();
        let parsed_id = AssetId::parse(&id_str);
        assert_eq!(parsed_id, Ok(meta.id));
        assert!(AssetId::parse("invalid-hex").is_err());
    }

    #[test]
    fn p525_asset_manager_key_insert_preserves_existing_owner() {
        let mut manager: AssetManager<u32, String> = AssetManager::default();
        let first = manager.insert("shared".to_string(), 1);
        let second = manager.insert("other".to_string(), 2);
        assert_eq!(manager.get_by_key(&"shared".to_string()), Some(first));

        // Alias registration cannot steal a key from its current owner.
        manager.insert_key("shared".to_string(), second);
        assert_eq!(manager.get_by_key(&"shared".to_string()), Some(first));
        assert_eq!(manager.get_by_key(&"other".to_string()), Some(second));

        // A duplicate-key insert keeps the original key mapping (the new
        // handle is still retrievable by handle, never by stolen key).
        let third = manager.insert("shared".to_string(), 3);
        assert_eq!(manager.get_by_key(&"shared".to_string()), Some(first));
        assert_eq!(manager.get_ref(third), Some(&3));
        assert_eq!(manager.get_by_key(&"other".to_string()), Some(second));

        // Removing an owner detaches only keys that point at that handle.
        manager.remove(first);
        assert_eq!(manager.get_by_key(&"shared".to_string()), None);
        assert_eq!(manager.get_by_key(&"other".to_string()), Some(second));
        manager.remove_by_asset_id(second.asset_id());
        assert_eq!(manager.get_by_key(&"other".to_string()), None);
        assert!(manager.get(second).is_none());
        assert_eq!(manager.get_ref(third), Some(&3));
    }

    /// Cross-check the incremental caches against a full scan oracle
    /// and against every O(1) getter. Called after every operation in
    /// the transition-sequence and churn tests (test H/I).
    fn assert_registry_consistent(registry: &GpuResourceRegistry) {
        let live = registry.live_totals();
        assert_eq!(live, registry.oracle_live_totals());
        assert_eq!(registry.total_gpu_memory(), live.ready_total_bytes());
        assert_eq!(
            registry.count_by_status(GpuResourceStatus::Ready),
            live.ready_total_count()
        );
        assert_eq!(
            registry.count_by_status(GpuResourceStatus::Stale),
            live.stale_total_count()
        );
        assert_eq!(
            registry.count_by_status(GpuResourceStatus::PendingUpload),
            live.pending_count
        );
        assert_eq!(
            registry.count_by_status(GpuResourceStatus::Failed),
            live.failed_count
        );
        assert_eq!(
            registry.count_by_status(GpuResourceStatus::Unloaded),
            live.unloaded_count
        );
        let stats = registry.stats();
        assert_eq!(stats.stale_count, live.stale_total_count());
        assert_eq!(stats.ready_memory_bytes, live.ready_total_bytes());
        assert_eq!(stats.stale_resident_memory_bytes, live.stale_total_bytes());
        assert_eq!(stats.approximate_memory_bytes, live.ready_total_bytes());
        assert_eq!(stats.failure_count, live.failure_count);
        assert_eq!(registry.failure_count(), live.failure_count);
    }

    #[test]
    fn gpu_registry_a_registration_counts_ready_per_kind() {
        let mut registry = GpuResourceRegistry::new();
        let mesh = AssetId::new();
        let material = AssetId::new();
        let texture = AssetId::new();
        registry.register_upload(mesh, 1, GpuResourceKind::Mesh, 11, 100);
        registry.record_uploaded_mesh();
        registry.register_upload(material, 1, GpuResourceKind::Material, 12, 200);
        registry.record_uploaded_material();
        registry.register_upload(texture, 1, GpuResourceKind::Texture, 13, 300);
        registry.record_uploaded_texture();
        assert_registry_consistent(&registry);

        let live = registry.live_totals();
        assert_eq!(live.ready_mesh_count, 1);
        assert_eq!(live.ready_mesh_bytes, 100);
        assert_eq!(live.ready_material_count, 1);
        assert_eq!(live.ready_material_bytes, 200);
        assert_eq!(live.ready_texture_count, 1);
        assert_eq!(live.ready_texture_bytes, 300);
        assert_eq!(live.ready_total_count(), 3);
        assert_eq!(live.ready_total_bytes(), 600);
        assert_eq!(live.stale_total_count(), 0);
        assert_eq!(live.stale_total_bytes(), 0);
        // No mesh has a supplied vertex/index split yet (Stage 2 feeds
        // it); the total must be unknown, never a fabricated zero.
        assert_eq!(live.ready_mesh_vertex_bytes, None);
    }

    #[test]
    fn gpu_registry_b_replacement_never_double_counts() {
        let mut registry = GpuResourceRegistry::new();
        let id = AssetId::new();
        registry.register_upload(id, 1, GpuResourceKind::Mesh, 21, 100);
        // Same AssetId, newer revision and size: old contribution is
        // subtracted before the new one is added.
        registry.register_upload(id, 2, GpuResourceKind::Mesh, 21, 250);
        assert_registry_consistent(&registry);
        let live = registry.live_totals();
        assert_eq!(live.ready_mesh_count, 1);
        assert_eq!(live.ready_mesh_bytes, 250);

        // Re-registering the same revision is still a single entry.
        registry.register_upload(id, 2, GpuResourceKind::Mesh, 21, 250);
        assert_registry_consistent(&registry);
        assert_eq!(registry.live_totals().ready_mesh_bytes, 250);

        // A kind change on the same id moves the contribution buckets.
        registry.register_upload(id, 3, GpuResourceKind::Texture, 22, 50);
        assert_registry_consistent(&registry);
        let live = registry.live_totals();
        assert_eq!(live.ready_mesh_count, 0);
        assert_eq!(live.ready_mesh_bytes, 0);
        assert_eq!(live.ready_texture_count, 1);
        assert_eq!(live.ready_texture_bytes, 50);
    }

    #[test]
    fn gpu_registry_c_stale_moves_bytes_out_of_ready() {
        let mut registry = GpuResourceRegistry::new();
        let mesh = AssetId::new();
        let material = AssetId::new();
        registry.register_upload(mesh, 1, GpuResourceKind::Mesh, 31, 400);
        registry.register_upload(material, 1, GpuResourceKind::Material, 32, 100);
        registry.mark_stale(mesh);
        assert_registry_consistent(&registry);

        let live = registry.live_totals();
        assert_eq!(live.ready_mesh_count, 0);
        assert_eq!(live.ready_mesh_bytes, 0);
        assert_eq!(live.stale_mesh_count, 1);
        assert_eq!(live.stale_mesh_bytes, 400);
        // Resident logical bytes are conserved across Ready + Stale.
        assert_eq!(live.ready_total_bytes() + live.stale_total_bytes(), 500);

        // Stale on an already-stale entry and on an absent id is a no-op
        // for the totals.
        registry.mark_stale(mesh);
        registry.mark_stale(AssetId::new());
        assert_registry_consistent(&registry);
        assert_eq!(registry.live_totals().stale_mesh_bytes, 400);
    }

    #[test]
    fn gpu_registry_d_stale_recovers_via_replacement() {
        let mut registry = GpuResourceRegistry::new();
        let id = AssetId::new();
        registry.register_upload(id, 1, GpuResourceKind::Mesh, 41, 400);
        registry.mark_stale(id);
        assert_eq!(registry.live_totals().stale_mesh_bytes, 400);

        registry.register_upload(id, 2, GpuResourceKind::Mesh, 41, 640);
        assert_registry_consistent(&registry);
        let live = registry.live_totals();
        assert_eq!(live.stale_mesh_count, 0);
        assert_eq!(live.stale_mesh_bytes, 0);
        assert_eq!(live.ready_mesh_count, 1);
        assert_eq!(live.ready_mesh_bytes, 640);
        assert!(registry.is_up_to_date(id, 2));
        assert!(!registry.is_up_to_date(id, 1));
    }

    #[test]
    fn gpu_registry_e_failure_transitions_and_cumulative_count() {
        let mut registry = GpuResourceRegistry::new();
        let mesh = AssetId::new();
        let texture = AssetId::new();
        registry.register_upload(mesh, 1, GpuResourceKind::Mesh, 51, 100);
        registry.register_upload(texture, 1, GpuResourceKind::Texture, 52, 200);
        registry.mark_stale(texture);

        // Ready -> Failed.
        registry.mark_failed(mesh, 1, GpuResourceKind::Mesh);
        assert_registry_consistent(&registry);
        let live = registry.live_totals();
        assert_eq!(live.failure_count, 1);
        assert_eq!(live.failed_count, 1);
        assert_eq!(live.ready_mesh_count, 0);
        assert_eq!(live.ready_mesh_bytes, 0);

        // Stale -> Failed.
        registry.mark_failed(texture, 1, GpuResourceKind::Texture);
        assert_registry_consistent(&registry);
        let live = registry.live_totals();
        assert_eq!(live.failure_count, 2);
        assert_eq!(live.failed_count, 2);
        assert_eq!(live.stale_texture_count, 0);
        assert_eq!(live.stale_texture_bytes, 0);

        // Repeating the failure for the same entry is not a new
        // transition: cumulative count and live count stay put.
        registry.mark_failed(mesh, 1, GpuResourceKind::Mesh);
        registry.mark_failed(texture, 2, GpuResourceKind::Texture);
        assert_registry_consistent(&registry);
        assert_eq!(registry.live_totals().failure_count, 2);
        assert_eq!(registry.live_totals().failed_count, 2);

        // A first failure for an absent id creates the entry and counts.
        let absent = AssetId::new();
        registry.mark_failed(absent, 1, GpuResourceKind::Material);
        assert_registry_consistent(&registry);
        assert_eq!(registry.live_totals().failure_count, 3);
        registry.mark_failed(absent, 1, GpuResourceKind::Material);
        assert_eq!(registry.live_totals().failure_count, 3);
        assert_eq!(registry.live_totals().failed_count, 3);

        // Recovery to Ready lowers the live Failed count but never the
        // cumulative failure count.
        registry.register_upload(mesh, 2, GpuResourceKind::Mesh, 51, 111);
        assert_registry_consistent(&registry);
        let live = registry.live_totals();
        assert_eq!(live.failed_count, 2);
        assert_eq!(live.failure_count, 3);
        assert_eq!(live.ready_mesh_bytes, 111);
    }

    #[test]
    fn gpu_registry_f_unloaded_is_diagnostic_not_resident() {
        let mut registry = GpuResourceRegistry::new();
        let diagnostic = AssetId::new();
        let removed = AssetId::new();
        registry.register_upload(diagnostic, 1, GpuResourceKind::Material, 61, 500);
        registry.register_upload(removed, 1, GpuResourceKind::Material, 62, 500);

        // Explicit diagnostic path keeps a tombstone entry that counts
        // as neither Ready nor stale resident.
        registry.mark_unloaded(diagnostic);
        assert_registry_consistent(&registry);
        let live = registry.live_totals();
        assert_eq!(live.unloaded_count, 1);
        assert_eq!(live.ready_material_count, 1);
        assert_eq!(live.stale_material_count, 0);
        assert!(registry.get(diagnostic).is_some());

        // Production unload path (P5.7.1) removes the entry outright;
        // both routes must reach the same zero contribution.
        registry.remove(diagnostic);
        registry.remove(removed);
        assert_registry_consistent(&registry);
        let live = registry.live_totals();
        assert_eq!(live.unloaded_count, 0);
        assert_eq!(live.ready_total_count(), 0);
        assert!(registry.get(diagnostic).is_none());
        assert!(registry.get(removed).is_none());
    }

    #[test]
    fn gpu_registry_g_remove_clears_every_status() {
        let mut registry = GpuResourceRegistry::new();
        let ready = AssetId::new();
        let stale = AssetId::new();
        let pending = AssetId::new();
        let failed = AssetId::new();
        registry.register_upload(ready, 1, GpuResourceKind::Mesh, 71, 10);
        registry.record_uploaded_mesh();
        registry.register_upload(stale, 1, GpuResourceKind::Material, 72, 20);
        registry.record_uploaded_material();
        registry.mark_stale(stale);
        registry.mark_pending(pending, 1, GpuResourceKind::Texture);
        registry.mark_failed(failed, 1, GpuResourceKind::Texture);
        registry.record_cache_hit();
        registry.record_reimport();
        assert_registry_consistent(&registry);
        let before = registry.stats();

        for id in [ready, stale, pending, failed] {
            assert!(registry.remove(id).is_some());
            assert_registry_consistent(&registry);
        }
        // Repeat removal of an absent id is a harmless no-op.
        assert!(registry.remove(ready).is_none());
        assert_registry_consistent(&registry);

        let live = registry.live_totals();
        assert_eq!(live.ready_total_count(), 0);
        assert_eq!(live.stale_total_count(), 0);
        assert_eq!(live.pending_count, 0);
        assert_eq!(live.failed_count, 0);
        assert_eq!(live.unloaded_count, 0);
        // Cumulative counters never decrease on remove, including the
        // failure that was attached to the removed Failed entry.
        let after = registry.stats();
        assert_eq!(after.uploaded_meshes, before.uploaded_meshes);
        assert_eq!(after.uploaded_materials, before.uploaded_materials);
        assert_eq!(after.cache_hits, before.cache_hits);
        assert_eq!(after.reimport_count, before.reimport_count);
        assert_eq!(after.failure_count, before.failure_count);
        assert_eq!(after.failure_count, 1);
    }

    #[test]
    fn gpu_registry_h_oracle_agrees_after_every_transition() {
        let mut registry = GpuResourceRegistry::new();
        let mesh = AssetId::new();
        let material = AssetId::new();
        let texture = AssetId::new();

        registry.register_upload(mesh, 1, GpuResourceKind::Mesh, 81, 100);
        assert_registry_consistent(&registry);
        registry.register_upload(material, 1, GpuResourceKind::Material, 82, 200);
        assert_registry_consistent(&registry);
        registry.register_upload(texture, 1, GpuResourceKind::Texture, 83, 300);
        assert_registry_consistent(&registry);
        registry.record_uploaded_mesh();
        registry.record_uploaded_material();
        registry.record_uploaded_texture();
        registry.record_cache_miss();
        assert_registry_consistent(&registry);

        registry.mark_stale(mesh);
        assert_registry_consistent(&registry);
        // Existing entry -> PendingUpload: bytes leave Ready totals,
        // the entry keeps its recorded size for the pending state.
        registry.mark_pending(material, 2, GpuResourceKind::Material);
        assert_registry_consistent(&registry);
        assert_eq!(registry.live_totals().pending_count, 1);
        assert_eq!(registry.live_totals().ready_material_bytes, 0);

        registry.mark_failed(texture, 1, GpuResourceKind::Texture);
        assert_registry_consistent(&registry);
        registry.register_upload(mesh, 2, GpuResourceKind::Mesh, 81, 120);
        assert_registry_consistent(&registry);
        registry.mark_failed(mesh, 2, GpuResourceKind::Mesh);
        assert_registry_consistent(&registry);
        registry.mark_failed(mesh, 2, GpuResourceKind::Mesh);
        assert_registry_consistent(&registry);

        // Detailed registration supplies the vertex/index split.
        registry.register_upload_detailed(
            mesh,
            3,
            GpuResourceKind::Mesh,
            81,
            200,
            Some(120),
            Some(80),
        );
        assert_registry_consistent(&registry);
        let live = registry.live_totals();
        assert_eq!(live.ready_mesh_vertex_bytes, Some(120));
        assert_eq!(live.ready_mesh_index_bytes, Some(80));

        registry.mark_stale(mesh);
        assert_registry_consistent(&registry);
        let live = registry.live_totals();
        assert_eq!(live.ready_mesh_vertex_bytes, Some(0));
        assert_eq!(live.stale_mesh_vertex_bytes, Some(120));
        assert_eq!(live.stale_mesh_index_bytes, Some(80));

        // A replacement without a supplied split makes the split total
        // unknown again (None), never a fabricated number.
        registry.register_upload_detailed(mesh, 4, GpuResourceKind::Mesh, 81, 200, None, None);
        assert_registry_consistent(&registry);
        let live = registry.live_totals();
        assert_eq!(live.ready_mesh_vertex_bytes, None);
        assert_eq!(live.ready_mesh_index_bytes, None);

        registry.mark_unloaded(material);
        assert_registry_consistent(&registry);
        assert!(registry.remove(texture).is_some());
        assert_registry_consistent(&registry);
        assert!(registry.remove(mesh).is_some());
        assert_registry_consistent(&registry);
        assert!(registry.remove(material).is_some());
        assert_registry_consistent(&registry);

        let live = registry.live_totals();
        assert_eq!(live.ready_total_count(), 0);
        assert_eq!(live.stale_total_count(), 0);
        assert_eq!(live.pending_count, 0);
        assert_eq!(live.failed_count, 0);
        assert_eq!(live.unloaded_count, 0);
        // Texture failed once, mesh failed once (repeat did not count).
        assert_eq!(live.failure_count, 2);
    }

    #[test]
    fn gpu_registry_i_churn_returns_to_baseline() {
        let mut registry = GpuResourceRegistry::new();
        let keeper = AssetId::new();
        registry.register_upload(keeper, 1, GpuResourceKind::Mesh, 91, 777);
        registry.record_uploaded_mesh();
        let baseline_live = registry.live_totals();
        let baseline_stats = registry.stats();

        let mesh = AssetId::new();
        let texture = AssetId::new();
        let mut previous_uploads = baseline_stats.uploaded_meshes;
        for iteration in 0..100u64 {
            let rev = iteration + 2;
            registry.register_upload(mesh, rev, GpuResourceKind::Mesh, 92, 100);
            registry.record_uploaded_mesh();
            registry.register_upload(texture, rev, GpuResourceKind::Texture, 93, 200);
            registry.record_uploaded_texture();
            registry.mark_stale(mesh);
            registry.register_upload(mesh, rev + 1000, GpuResourceKind::Mesh, 92, 300);
            registry.mark_failed(texture, rev, GpuResourceKind::Texture);
            registry.mark_failed(texture, rev, GpuResourceKind::Texture);
            assert!(registry.remove(texture).is_some());
            assert!(registry.remove(mesh).is_some());
            assert_registry_consistent(&registry);

            // Live state returns to baseline after every cycle; only
            // cumulative counters advance (uploads +1 mesh/texture,
            // failure +1 per cycle, repeats never counted).
            let live = registry.live_totals();
            assert_eq!(live.ready_total_count(), baseline_live.ready_total_count());
            assert_eq!(live.ready_total_bytes(), baseline_live.ready_total_bytes());
            assert_eq!(live.stale_total_count(), 0);
            assert_eq!(live.failed_count, baseline_live.failed_count);
            assert_eq!(
                live.failure_count,
                baseline_live.failure_count + (iteration as usize + 1)
            );
            let stats = registry.stats();
            assert!(stats.uploaded_meshes >= previous_uploads);
            previous_uploads = stats.uploaded_meshes;
        }

        let stats = registry.stats();
        assert_eq!(stats.uploaded_meshes, baseline_stats.uploaded_meshes + 100);
        assert_eq!(
            stats.uploaded_textures,
            baseline_stats.uploaded_textures + 100
        );
        assert_eq!(stats.failure_count, baseline_stats.failure_count + 100);
        assert_eq!(
            registry.live_totals(),
            GpuResourceLiveTotals {
                failure_count: baseline_live.failure_count + 100,
                ..baseline_live
            }
        );
    }
}
