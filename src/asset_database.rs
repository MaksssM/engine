use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet, hash_map::Entry},
    fmt,
    hash::Hash,
    path::{Path, PathBuf},
    time::SystemTime,
};
use uuid::Uuid;

use crate::asset_storage::{AssetStorage, IndexLoadState, IndexRebuildReport};
use crate::assets::AssetData;
use crate::gltf_importer::{MaterialData, MeshData, SceneData, TextureData};

/// Unique, stable identifier for an asset. Does not depend on memory location or entity IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AssetId(pub Uuid);

impl AssetId {
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }

    pub fn nil() -> Self {
        Self(Uuid::nil())
    }

    pub fn from_u64_pair(high: u64, low: u64) -> Self {
        Self(Uuid::from_u64_pair(high, low))
    }

    pub fn from_u64(id: u64) -> Self {
        Self(Uuid::from_u64_pair(id, 0))
    }

    pub fn as_u64_pair(&self) -> (u64, u64) {
        self.0.as_u64_pair()
    }

    pub fn as_u64(&self) -> u64 {
        let (high, _) = self.0.as_u64_pair();
        high
    }

    pub fn parse(s: &str) -> Result<Self, uuid::Error> {
        Uuid::parse_str(s).map(Self)
    }
}

impl Default for AssetId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for AssetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Derives a deterministic sub-asset id from a root asset id.
///
/// Two independent 64-bit FNV-1a streams (different offset bases, same prime)
/// are mixed over, in order: the root UUID bytes (`as_u128`, big-endian), the
/// kind bytes, the kind length as `u64` little-endian, `index` little-endian,
/// and the primitive tag byte (0 = `None`, 1 = `Some`) followed by the
/// primitive value little-endian (0 when `None`). The low stream forms the
/// low half and the high stream the high half of the resulting UUID.
/// Deterministic across runs and platforms: no `DefaultHasher`, no randomness.
pub fn derive_sub_asset_id(
    root: AssetId,
    kind: &str,
    index: u32,
    primitive_index: Option<u32>,
) -> AssetId {
    const FNV_PRIME: u64 = 0x1000_0000_01b3;

    fn mix(mut hash: u64, bytes: &[u8]) -> u64 {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash
    }

    // Distinct offset bases keep the two streams independent.
    let mut lo: u64 = 0xcbf2_9ce4_8422_2325;
    let mut hi: u64 = 0x9e37_79b9_7f4a_7c15;

    let root_bytes = root.0.as_u128().to_be_bytes();
    let kind_len_bytes = (kind.len() as u64).to_le_bytes();
    let index_bytes = index.to_le_bytes();
    let mut primitive_bytes = [0u8; 5];
    primitive_bytes[0] = u8::from(primitive_index.is_some());
    primitive_bytes[1..].copy_from_slice(&primitive_index.unwrap_or(0).to_le_bytes());

    let slices: [&[u8]; 5] = [
        &root_bytes,
        kind.as_bytes(),
        &kind_len_bytes,
        &index_bytes,
        &primitive_bytes,
    ];
    for slice in slices {
        lo = mix(lo, slice);
        hi = mix(hi, slice);
    }

    AssetId(Uuid::from_u128(u128::from(lo) | (u128::from(hi) << 64)))
}

/// Kind of a canonical (sub-)asset reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AssetRefKind {
    Mesh { mesh: u32, primitive: u32 },
    Material { material: u32 },
}

/// Canonical asset reference stored in scenes, e.g.
/// `assets/models/car.glb#mesh/0/primitive/1` or `assets/models/car.glb#material/2`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CanonicalAssetRef {
    pub source: String,
    pub kind: AssetRefKind,
}

impl CanonicalAssetRef {
    pub fn format(&self) -> String {
        match self.kind {
            AssetRefKind::Mesh { mesh, primitive } => {
                format!("{}#mesh/{}/primitive/{}", self.source, mesh, primitive)
            }
            AssetRefKind::Material { material } => {
                format!("{}#material/{}", self.source, material)
            }
        }
    }

    pub fn mesh_ref(source: &str, mesh: u32, primitive: u32) -> String {
        Self {
            source: normalize_source_path(source),
            kind: AssetRefKind::Mesh { mesh, primitive },
        }
        .format()
    }

    pub fn material_ref(source: &str, material: u32) -> String {
        Self {
            source: normalize_source_path(source),
            kind: AssetRefKind::Material { material },
        }
        .format()
    }
}

/// Free helper equivalent to [`CanonicalAssetRef::mesh_ref`].
pub fn mesh_ref(source: &str, mesh: u32, primitive: u32) -> String {
    CanonicalAssetRef::mesh_ref(source, mesh, primitive)
}

/// Free helper equivalent to [`CanonicalAssetRef::material_ref`].
pub fn material_ref(source: &str, material: u32) -> String {
    CanonicalAssetRef::material_ref(source, material)
}

/// Result of parsing a scene asset-reference string.
///
/// `LegacyMeshPath.source` and canonical sources are normalized via
/// [`normalize_source_path`]; parsing never panics on malformed input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedAssetRef {
    Canonical(CanonicalAssetRef),
    Builtin(String),
    LegacyMeshPath {
        source: String,
        mesh_index: Option<u32>,
    },
    LegacyBareName(String),
    Empty,
}

/// Parses a scene asset-reference string. Never panics.
///
/// Order: empty, `builtin/` prefix, canonical `#fragment` (split at the last
/// `#`; a malformed fragment yields `LegacyBareName` of the whole input),
/// legacy `<path>:mesh_<n>`, any other `:`, path-like strings
/// (contain `/` or `\`, or end in `.gltf`/`.glb`/`.obj`), else a bare name.
pub fn parse_asset_ref(raw: &str) -> ParsedAssetRef {
    let raw = raw.trim();
    if raw.is_empty() {
        return ParsedAssetRef::Empty;
    }

    // Builtin names are single-segment: reject empty or separator-
    // containing remainders so `builtin/` and hypothetical
    // `builtin/<path>#...` forms fall through to the checks below
    // instead of being misclassified as builtin references.
    if let Some(rest) = raw.strip_prefix("builtin/")
        && !rest.is_empty()
        && !rest.contains(['/', '\\', '#', ':'])
    {
        return ParsedAssetRef::Builtin(rest.to_string());
    }

    if let Some(hash_idx) = raw.rfind('#') {
        let source = &raw[..hash_idx];
        let fragment = &raw[hash_idx + 1..];
        let normalized_source = normalize_source_path(source);

        if !normalized_source.is_empty() {
            if let Some(rest) = fragment.strip_prefix("material/") {
                if let Ok(material) = rest.parse::<u32>() {
                    return ParsedAssetRef::Canonical(CanonicalAssetRef {
                        source: normalized_source,
                        kind: AssetRefKind::Material { material },
                    });
                }
            } else if let Some(rest) = fragment.strip_prefix("mesh/") {
                let mut parts = rest.split('/');
                let mesh = parts.next();
                let label = parts.next();
                let primitive = parts.next();
                if parts.next().is_none() && label == Some("primitive") {
                    if let (Some(mesh_s), Some(primitive_s)) = (mesh, primitive) {
                        if let (Ok(mesh), Ok(primitive)) =
                            (mesh_s.parse::<u32>(), primitive_s.parse::<u32>())
                        {
                            return ParsedAssetRef::Canonical(CanonicalAssetRef {
                                source: normalized_source,
                                kind: AssetRefKind::Mesh { mesh, primitive },
                            });
                        }
                    }
                }
            }
        }

        // Malformed or source-less canonical fragment: path-like
        // inputs classify as legacy paths (never name-resolved);
        // anything else stays a bare name.
        let lower = source.to_ascii_lowercase();
        if source.contains('/')
            || source.contains('\\')
            || source.contains(':')
            || lower.ends_with(".gltf")
            || lower.ends_with(".glb")
            || lower.ends_with(".obj")
        {
            return ParsedAssetRef::LegacyMeshPath {
                source: normalize_source_path(source),
                mesh_index: None,
            };
        }
        return ParsedAssetRef::LegacyBareName(raw.to_string());
    }

    if let Some(stripped) = raw.strip_suffix(":mat_default") {
        return ParsedAssetRef::LegacyMeshPath {
            source: normalize_source_path(stripped),
            mesh_index: None,
        };
    }

    if let Some(pos) = raw.rfind(":mesh_") {
        let suffix = &raw[pos + ":mesh_".len()..];
        if let Ok(mesh_index) = suffix.parse::<u32>() {
            return ParsedAssetRef::LegacyMeshPath {
                source: normalize_source_path(&raw[..pos]),
                mesh_index: Some(mesh_index),
            };
        }
    }

    if raw.contains(':') {
        return ParsedAssetRef::LegacyMeshPath {
            source: normalize_source_path(raw),
            mesh_index: None,
        };
    }

    let lower = raw.to_ascii_lowercase();
    if raw.contains('/')
        || raw.contains('\\')
        || lower.ends_with(".gltf")
        || lower.ends_with(".glb")
        || lower.ends_with(".obj")
    {
        return ParsedAssetRef::LegacyMeshPath {
            source: normalize_source_path(raw),
            mesh_index: None,
        };
    }

    ParsedAssetRef::LegacyBareName(raw.to_string())
}

/// Normalizes a source path for comparison/storage: backslashes become
/// forward slashes and leading `./` segments are stripped repeatedly.
/// No case folding.
pub fn normalize_source_path(raw: &str) -> String {
    let mut normalized = raw.replace('\\', "/");
    while let Some(rest) = normalized.strip_prefix("./") {
        normalized = rest.to_string();
    }
    normalized
}

/// Outcome of resolving a source path to Model import roots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RootMatch {
    Unique(AssetId),
    Ambiguous(Vec<AssetId>),
    None,
}

fn source_matches_at_tier(
    tier: u8,
    registered_source: &Path,
    query: &Path,
    query_norm: &str,
    query_canon: Option<&PathBuf>,
) -> bool {
    match tier {
        0 => registered_source == query,
        1 => normalize_source_path(&registered_source.to_string_lossy()) == query_norm,
        2 => {
            let registered = normalize_source_path(&registered_source.to_string_lossy());
            !registered.is_empty()
                && !query_norm.is_empty()
                && (registered.ends_with(&format!("/{query_norm}"))
                    || query_norm.ends_with(&format!("/{registered}")))
        }
        3 => query_canon.is_some_and(|want| {
            std::fs::canonicalize(registered_source).ok().as_ref() == Some(want)
        }),
        _ => false,
    }
}

pub(crate) fn source_matches_tiered(registered_source: &Path, query: &Path) -> bool {
    source_matches_tiered_at(None, registered_source, query)
}

/// Match source paths using the explicit project root for canonicalization.
/// Lexical tiers intentionally retain the historical relative-path policy.
pub(crate) fn source_matches_tiered_at(
    root: Option<&Path>,
    registered_source: &Path,
    query: &Path,
) -> bool {
    let query_norm = normalize_source_path(&query.to_string_lossy());
    if query_norm.is_empty() {
        return false;
    }
    let absolutize = |path: &Path| {
        if path.is_absolute() {
            path.to_path_buf()
        } else if let Some(root) = root {
            root.join(path)
        } else {
            path.to_path_buf()
        }
    };
    let query_abs = absolutize(query);
    let registered_abs = absolutize(registered_source);
    let query_canon = std::fs::canonicalize(&query_abs).ok();
    (0..4).any(|tier| {
        if tier == 3 {
            return query_canon.as_ref().is_some_and(|want| {
                std::fs::canonicalize(&registered_abs).ok().as_ref() == Some(want)
            });
        }
        source_matches_at_tier(
            tier,
            registered_source,
            query,
            &query_norm,
            query_canon.as_ref(),
        )
    })
}

pub(crate) fn match_model_roots(registry: &AssetRegistry, source: &Path) -> RootMatch {
    match_model_roots_at(None, registry, source)
}

pub(crate) fn match_model_roots_at(
    root: Option<&Path>,
    registry: &AssetRegistry,
    source: &Path,
) -> RootMatch {
    let query_norm = normalize_source_path(&source.to_string_lossy());
    if query_norm.is_empty() {
        return RootMatch::None;
    }
    let query_abs = if source.is_absolute() {
        source.to_path_buf()
    } else if let Some(root) = root {
        root.join(source)
    } else {
        source.to_path_buf()
    };
    let query_canon = std::fs::canonicalize(query_abs).ok();
    let models = registry.get_by_type(AssetType::Model);
    for tier in 0..4 {
        let mut candidates: Vec<_> = models
            .iter()
            .copied()
            .filter(|id| {
                registry.get(*id).is_some_and(|meta| {
                    let registered = if tier == 3 {
                        if meta.source_path.is_absolute() {
                            meta.source_path.clone()
                        } else if let Some(root) = root {
                            root.join(&meta.source_path)
                        } else {
                            meta.source_path.clone()
                        }
                    } else {
                        meta.source_path.clone()
                    };
                    source_matches_at_tier(
                        tier,
                        &registered,
                        source,
                        &query_norm,
                        query_canon.as_ref(),
                    )
                })
            })
            .collect();
        if candidates.is_empty() {
            continue;
        }
        candidates.sort_by_key(|id| id.0.as_u128());
        return if candidates.len() == 1 {
            RootMatch::Unique(candidates[0])
        } else {
            RootMatch::Ambiguous(candidates)
        };
    }
    RootMatch::None
}

pub(crate) fn find_model_root_for_source(
    registry: &AssetRegistry,
    source: &Path,
) -> Option<AssetId> {
    match match_model_roots(registry, source) {
        RootMatch::Unique(id) => Some(id),
        RootMatch::Ambiguous(mut ids) => ids.drain(..).next(),
        RootMatch::None => None,
    }
}

/// Type of an asset
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AssetType {
    Mesh,
    Material,
    Texture,
    Model,
    Node,
    Shader,
    Scene,
    Audio,
    Script,
    Other,
}

impl AssetType {
    pub fn label(&self) -> &'static str {
        match self {
            AssetType::Mesh => "Mesh",
            AssetType::Material => "Material",
            AssetType::Texture => "Texture",
            AssetType::Model => "Model",
            AssetType::Node => "Node",
            AssetType::Shader => "Shader",
            AssetType::Scene => "Scene",
            AssetType::Audio => "Audio",
            AssetType::Script => "Script",
            AssetType::Other => "Other",
        }
    }
}

/// Current loading state of an asset
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AssetLoadState {
    NotLoaded,
    Loading,
    Loaded,
    Failed,
    NeedsReimport,
}

/// Information about the import process for an asset
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImportInfo {
    pub importer_version: u32,
    pub source_hash: String,
    pub import_time: SystemTime,
    pub source_path: PathBuf,
    pub dependencies: Vec<AssetId>,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
}

/// Metadata for an asset in the registry
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AssetMetadata {
    pub id: AssetId,
    pub name: String,
    pub asset_type: AssetType,
    pub source_path: PathBuf,
    pub internal_path: PathBuf,
    pub load_state: AssetLoadState,
    pub import_info: Option<ImportInfo>,
    pub dependencies: Vec<AssetId>,
    pub dependents: Vec<AssetId>,
    pub tags: HashSet<String>,
    #[serde(default)]
    pub revision: u64,
    pub created_at: SystemTime,
    pub updated_at: SystemTime,
}

impl AssetMetadata {
    pub fn new(
        id: AssetId,
        name: String,
        asset_type: AssetType,
        source_path: PathBuf,
        internal_path: PathBuf,
    ) -> Self {
        let now = SystemTime::now();
        Self {
            id,
            name,
            asset_type,
            source_path,
            internal_path,
            load_state: AssetLoadState::NotLoaded,
            import_info: None,
            dependencies: Vec::new(),
            dependents: Vec::new(),
            tags: HashSet::new(),
            revision: 0,
            created_at: now,
            updated_at: now,
        }
    }

    /// Increment the asset revision and update timestamp.
    pub fn bump_revision(&mut self) -> u64 {
        self.revision += 1;
        self.updated_at = SystemTime::now();
        self.revision
    }
}

/// A stored asset with its metadata and CPU-side data
#[derive(Debug)]
pub struct StoredAsset {
    pub metadata: AssetMetadata,
    pub data: Option<Box<dyn AssetData>>,
}

/// A unique index key was already owned by another asset.
///
/// Multi-owner indexes (name, source path, type, content hash) never
/// produce this: they hold every owner. Only genuinely unique keys
/// (the internal payload path) reject or report a conflict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistryIndex {
    InternalPath,
}

/// Registration attempted to claim a unique index key that another
/// asset already owns. The existing mapping is preserved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegistryConflict {
    pub index: RegistryIndex,
    pub key: PathBuf,
    pub requested_owner: AssetId,
    pub existing_owner: AssetId,
}

impl fmt::Display for RegistryConflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let index = match self.index {
            RegistryIndex::InternalPath => "internal path",
        };
        write!(
            f,
            "unique {} index key {} is owned by {} but {} also claims it",
            index,
            self.key.display(),
            self.existing_owner,
            self.requested_owner
        )
    }
}

impl std::error::Error for RegistryConflict {}

/// Central registry for all assets in the project.
///
/// Index ownership rules:
/// - `by_name` and `by_source_path` are multi-owner: glTF sub-assets
///   legitimately share a source path, and display names are not
///   unique. Removal only detaches the removed id; every other owner
///   keeps its mapping.
/// - `by_internal_path` is unique by construction (the path contains
///   the asset UUID). A conflicting registration never steals the
///   existing mapping; [`AssetRegistry::try_register`] rejects it
///   before mutating, and [`AssetRegistry::register`] records it in
///   [`AssetRegistry::conflicts`] and keeps the first owner.
/// - `by_type` is multi-owner; removal detaches the id from its type
///   set only.
#[derive(Default)]
pub struct AssetRegistry {
    assets: HashMap<AssetId, StoredAsset>,
    by_name: HashMap<String, HashSet<AssetId>>,
    by_source_path: HashMap<PathBuf, HashSet<AssetId>>,
    by_internal_path: HashMap<PathBuf, AssetId>,
    by_type: HashMap<AssetType, HashSet<AssetId>>,
    conflicts: Vec<RegistryConflict>,
    /// Monotonic generation for resolution-relevant registry changes.
    resolution_epoch: u64,
    /// P5.7.4: runtime-only lifecycle epoch per currently registered id.
    /// A re-created id (for example a deterministic sub-asset after
    /// shrink -> expand) receives a new, strictly larger epoch. This is
    /// deliberately not serialized: asset identity and the on-disk format
    /// stay unchanged, while the renderer can reject late uploads from an
    /// earlier lifecycle even when the content revision is identical.
    lifecycle_epochs: HashMap<AssetId, u64>,
    next_lifecycle_epoch: u64,
}

impl AssetRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn clone_for_resolution(&self) -> Self {
        let mut cloned = Self::new();
        let mut records: Vec<AssetMetadata> = self
            .assets
            .values()
            .map(|stored| stored.metadata.clone())
            .collect();
        records.sort_by_key(|metadata| metadata.id.0.as_u128());
        for metadata in records {
            cloned.register(metadata, None);
        }
        cloned.resolution_epoch = self.resolution_epoch;
        cloned.lifecycle_epochs = self.lifecycle_epochs.clone();
        cloned.next_lifecycle_epoch = self.next_lifecycle_epoch;
        cloned
    }

    pub fn resolution_epoch(&self) -> u64 {
        self.resolution_epoch
    }

    /// Runtime lifecycle epoch of a currently registered asset id.
    pub(crate) fn lifecycle_epoch(&self, id: AssetId) -> Option<u64> {
        self.lifecycle_epochs.get(&id).copied()
    }

    fn mint_lifecycle_epoch(&mut self, id: AssetId) -> u64 {
        self.next_lifecycle_epoch = self.next_lifecycle_epoch.saturating_add(1).max(1);
        let epoch = self.next_lifecycle_epoch;
        self.lifecycle_epochs.insert(id, epoch);
        epoch
    }

    fn ensure_lifecycle_epoch(&mut self, id: AssetId) -> u64 {
        if let Some(epoch) = self.lifecycle_epochs.get(&id) {
            return *epoch;
        }
        self.mint_lifecycle_epoch(id)
    }

    fn bump_resolution_epoch(&mut self) {
        self.resolution_epoch = self.resolution_epoch.wrapping_add(1);
    }

    /// Detach `id` from a multi-owner index key without touching any
    /// other owner. The key itself is dropped only when no owner
    /// remains.
    fn remove_owner<K>(index: &mut HashMap<K, HashSet<AssetId>>, key: &K, id: AssetId)
    where
        K: Eq + Hash,
    {
        let empty = match index.get_mut(key) {
            Some(owners) => {
                owners.remove(&id);
                owners.is_empty()
            }
            None => false,
        };
        if empty {
            index.remove(key);
        }
    }

    fn sorted_owners(owners: Option<&HashSet<AssetId>>) -> Vec<AssetId> {
        let mut ids: Vec<AssetId> = owners
            .map(|owners| owners.iter().copied().collect())
            .unwrap_or_default();
        ids.sort_by_key(|id| id.0.as_u128());
        ids
    }

    /// Attach `id` to every index this metadata participates in.
    /// Multi-owner indexes always gain the id; the unique internal
    /// path keeps its existing owner and records a conflict instead
    /// of stealing. An empty internal path is a legacy metadata-only
    /// record and is not indexed (there is no unique key to own).
    fn attach_metadata_index(&mut self, metadata: &AssetMetadata) {
        let id = metadata.id;
        self.by_name
            .entry(metadata.name.clone())
            .or_default()
            .insert(id);
        self.by_source_path
            .entry(metadata.source_path.clone())
            .or_default()
            .insert(id);
        if !metadata.internal_path.as_os_str().is_empty() {
            match self.by_internal_path.entry(metadata.internal_path.clone()) {
                Entry::Vacant(slot) => {
                    slot.insert(id);
                }
                Entry::Occupied(slot) if *slot.get() == id => {}
                Entry::Occupied(slot) => {
                    let existing_owner = *slot.get();
                    let conflict = RegistryConflict {
                        index: RegistryIndex::InternalPath,
                        key: metadata.internal_path.clone(),
                        requested_owner: id,
                        existing_owner,
                    };
                    tracing::warn!(
                        index = ?conflict.index,
                        key = %conflict.key.display(),
                        requested_owner = %id,
                        existing_owner = %existing_owner,
                        "asset registry unique index conflict; keeping the existing owner"
                    );
                    self.conflicts.push(conflict);
                }
            }
        }
        self.by_type
            .entry(metadata.asset_type)
            .or_default()
            .insert(id);
    }

    /// Detach `id` from every index entry its previous metadata owns.
    /// Shared keys keep their other owners; the unique internal path
    /// is removed only when `id` is still its recorded owner.
    fn detach_metadata_index(&mut self, metadata: &AssetMetadata) {
        let id = metadata.id;
        Self::remove_owner(&mut self.by_name, &metadata.name, id);
        Self::remove_owner(&mut self.by_source_path, &metadata.source_path, id);
        if !metadata.internal_path.as_os_str().is_empty()
            && self.by_internal_path.get(&metadata.internal_path) == Some(&id)
        {
            self.by_internal_path.remove(&metadata.internal_path);
        }
        let mut type_empty = false;
        if let Some(ids) = self.by_type.get_mut(&metadata.asset_type) {
            ids.remove(&id);
            type_empty = ids.is_empty();
        }
        if type_empty {
            self.by_type.remove(&metadata.asset_type);
        }
    }

    /// Register a new asset or update an existing one.
    ///
    /// Infallible compatibility path: the asset record is always
    /// stored. Unique-key conflicts are never resolved by stealing
    /// the existing mapping — the first owner keeps it and the
    /// conflict is recorded in [`Self::conflicts`] (and logged).
    ///
    /// Production code must use [`Self::try_register`] instead
    /// (P5.2.5.1): an infallible registration can publish a record
    /// whose internal-path mapping is owned by another asset, which
    /// downstream lookups would silently resolve to the wrong owner.
    /// Plain `register` remains for tests and for callers that
    /// provably cannot conflict (e.g. self-updates of an existing id,
    /// or freshly minted UUIDs whose internal path embeds the id).
    pub fn register(
        &mut self,
        metadata: AssetMetadata,
        data: Option<Box<dyn AssetData>>,
    ) -> AssetId {
        let id = metadata.id;

        // Existing ids keep their lifecycle epoch; an id re-registered after
        // removal opens a new lifecycle with a strictly larger epoch.
        if self.assets.contains_key(&id) {
            self.ensure_lifecycle_epoch(id);
        } else {
            self.mint_lifecycle_epoch(id);
        }

        // Remove only this id's old index entries. A key that was
        // taken over by another asset (or that this id never owned)
        // must stay untouched.
        let old_dependencies = self
            .assets
            .get(&id)
            .map(|asset| asset.metadata.dependencies.clone());
        if let Some(old) = self.assets.get(&id).map(|asset| asset.metadata.clone()) {
            self.detach_metadata_index(&old);
        }
        self.attach_metadata_index(&metadata);

        let stored = StoredAsset { metadata, data };
        self.assets.insert(id, stored);
        self.bump_resolution_epoch();

        // Graph symmetrization (P5.2.6): the record's declared
        // `dependencies` are authoritative. Back-edges
        // (`dependents`) on registered targets are (re)asserted here
        // — this is what lets a root registered with a pre-built
        // dependency list (import pipeline) end up symmetric even
        // though `add_dependency` cannot wire edges to records that
        // do not exist yet. Edges dropped by a replacement are
        // detached from their targets; unregistered targets are
        // skipped (dangling ids in a corrupt DB stay inert data,
        // never phantom records).
        if let Some(old_deps) = old_dependencies {
            for dep in &old_deps {
                let kept = self
                    .assets
                    .get(&id)
                    .is_some_and(|a| a.metadata.dependencies.contains(dep));
                if !kept && let Some(target) = self.assets.get_mut(dep) {
                    target.metadata.dependents.retain(|d| *d != id);
                }
            }
        }
        let declared: Vec<AssetId> = self
            .assets
            .get(&id)
            .map(|a| a.metadata.dependencies.clone())
            .unwrap_or_default();
        for dep in declared {
            if let Some(target) = self.assets.get_mut(&dep)
                && !target.metadata.dependents.contains(&id)
            {
                target.metadata.dependents.push(id);
            }
        }
        id
    }

    /// The unique-index conflict `metadata` would claim, if any.
    /// Empty internal paths are unindexed legacy records. A mapping
    /// already owned by `metadata.id` itself is not a conflict.
    fn internal_path_conflict(&self, metadata: &AssetMetadata) -> Option<RegistryConflict> {
        if metadata.internal_path.as_os_str().is_empty() {
            return None;
        }
        let existing_owner = self.by_internal_path.get(&metadata.internal_path)?;
        if *existing_owner == metadata.id {
            return None;
        }
        Some(RegistryConflict {
            index: RegistryIndex::InternalPath,
            key: metadata.internal_path.clone(),
            requested_owner: metadata.id,
            existing_owner: *existing_owner,
        })
    }

    /// Ownership-safe registration that rejects a unique-index
    /// conflict before mutating anything. No `AssetRecord` is
    /// published and no index entry changes on conflict, so callers
    /// can treat `Err` as "nothing happened" (any payload they
    /// stored beforehand is their own rollback responsibility).
    pub fn try_register(
        &mut self,
        metadata: AssetMetadata,
        data: Option<Box<dyn AssetData>>,
    ) -> Result<AssetId, RegistryConflict> {
        if let Some(conflict) = self.internal_path_conflict(&metadata) {
            return Err(conflict);
        }
        Ok(self.register(metadata, data))
    }

    /// Replace an existing asset's metadata while keeping its payload
    /// data. Index entries are re-derived ownership-safely, exactly as
    /// [`Self::register`] would do. Returns `false` when `id` is not
    /// registered (nothing is inserted), or when the replacement
    /// would claim a unique internal path owned by another asset
    /// (P5.2.5.1 — the existing metadata and indexes stay untouched,
    /// so a failed restore can never leave a half-moved record).
    pub fn replace_metadata(&mut self, metadata: AssetMetadata) -> bool {
        let id = metadata.id;
        let Some(old) = self.assets.get(&id).map(|asset| asset.metadata.clone()) else {
            return false;
        };
        if let Some(conflict) = self.internal_path_conflict(&metadata) {
            tracing::warn!(
                index = ?conflict.index,
                key = %conflict.key.display(),
                requested_owner = %conflict.requested_owner,
                existing_owner = %conflict.existing_owner,
                "replace_metadata rejected: unique internal path is owned by another asset"
            );
            return false;
        }
        self.detach_metadata_index(&old);
        self.attach_metadata_index(&metadata);
        if let Some(asset) = self.assets.get_mut(&id) {
            asset.metadata = metadata;
        }
        self.bump_resolution_epoch();

        // Keep the inverse graph synchronized when a reimport replaces
        // serialized dependency metadata. Edges removed by the replacement
        // are detached from their registered targets; newly declared edges
        // are asserted on registered targets, just like `register`.
        for dep in &old.dependencies {
            let kept = self
                .assets
                .get(&id)
                .is_some_and(|asset| asset.metadata.dependencies.contains(dep));
            if !kept && let Some(target) = self.assets.get_mut(dep) {
                target
                    .metadata
                    .dependents
                    .retain(|dependent| *dependent != id);
            }
        }
        let declared = self
            .assets
            .get(&id)
            .map(|asset| asset.metadata.dependencies.clone())
            .unwrap_or_default();
        for dep in declared {
            if let Some(target) = self.assets.get_mut(&dep)
                && !target.metadata.dependents.contains(&id)
            {
                target.metadata.dependents.push(id);
            }
        }
        true
    }

    /// Conflicts recorded by the infallible [`Self::register`] path.
    /// The registry remains usable; conflicting unique keys keep
    /// their first owner.
    pub fn conflicts(&self) -> &[RegistryConflict] {
        &self.conflicts
    }

    pub fn clear_conflicts(&mut self) {
        self.conflicts.clear();
    }

    /// Check if registry contains asset by ID
    pub fn contains(&self, id: AssetId) -> bool {
        self.assets.contains_key(&id)
    }

    /// Get asset metadata by ID
    pub fn get(&self, id: AssetId) -> Option<&AssetMetadata> {
        self.assets.get(&id).map(|a| &a.metadata)
    }

    // NOTE: metadata is intentionally not exposed as `&mut` — name,
    // source path, asset type and internal path are indexed, so an
    // unchecked mutation would leave the indexes stale. Use
    // `register`/`replace_metadata` for full updates, or the focused
    // setters below for non-indexed fields.

    /// Get asset data by ID
    pub fn get_data<T: AssetData>(&self, id: AssetId) -> Option<&T> {
        self.assets
            .get(&id)
            .and_then(|a| a.data.as_ref())
            .and_then(|d| d.as_any().downcast_ref::<T>())
    }

    /// Get mutable asset data by ID
    pub fn get_data_mut<T: AssetData>(&mut self, id: AssetId) -> Option<&mut T> {
        self.assets
            .get_mut(&id)
            .and_then(|a| a.data.as_mut())
            .and_then(|d| d.as_any_mut().downcast_mut::<T>())
    }

    /// Find the single owner of a name. Returns `None` when the name
    /// is ambiguous (several assets share it) — callers must use
    /// [`Self::find_all_by_name`] to see every owner.
    pub fn find_by_name(&self, name: &str) -> Option<AssetId> {
        let owners = self.by_name.get(name)?;
        if owners.len() == 1 {
            owners.iter().next().copied()
        } else {
            None
        }
    }

    /// Every asset registered under `name`, sorted by id.
    pub fn find_all_by_name(&self, name: &str) -> Vec<AssetId> {
        Self::sorted_owners(self.by_name.get(name))
    }

    /// Find an asset by source path.
    ///
    /// Source paths are multi-owner (a glTF root and all its sub-assets
    /// share one). The unique Model root is preferred when it exists;
    /// otherwise a single owner is returned. Several non-Model owners
    /// are ambiguous and yield `None`; use
    /// [`Self::find_all_by_source_path`] to see all of them. This is an
    /// exact-key lookup — tiered matching lives in [`match_model_roots`].
    pub fn find_by_source_path(&self, path: &Path) -> Option<AssetId> {
        let owners = self.by_source_path.get(path)?;
        if owners.len() == 1 {
            return owners.iter().next().copied();
        }
        let mut models = owners.iter().copied().filter(|id| {
            self.assets
                .get(id)
                .is_some_and(|asset| asset.metadata.asset_type == AssetType::Model)
        });
        let root = models.next()?;
        if models.next().is_some() {
            None
        } else {
            Some(root)
        }
    }

    /// Every asset registered under the exact `path`, sorted by id.
    pub fn find_all_by_source_path(&self, path: &Path) -> Vec<AssetId> {
        Self::sorted_owners(self.by_source_path.get(path))
    }

    /// Find asset by internal path
    pub fn find_by_internal_path(&self, path: &Path) -> Option<AssetId> {
        if path.as_os_str().is_empty() {
            return None;
        }
        self.by_internal_path.get(path).copied()
    }

    /// Get all assets of a specific type
    pub fn get_by_type(&self, asset_type: AssetType) -> Vec<AssetId> {
        self.by_type
            .get(&asset_type)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default()
    }

    /// Get all asset IDs
    pub fn all_ids(&self) -> Vec<AssetId> {
        self.assets.keys().copied().collect()
    }

    /// Check if asset exists
    pub fn exists(&self, id: AssetId) -> bool {
        self.assets.contains_key(&id)
    }

    /// Update asset load state
    pub fn set_load_state(&mut self, id: AssetId, state: AssetLoadState) {
        if let Some(asset) = self.assets.get_mut(&id) {
            if asset.metadata.load_state != state {
                asset.metadata.load_state = state;
                asset.metadata.updated_at = SystemTime::now();
            }
        }
    }

    /// Add dependency
    ///
    /// Semantics (P5.2.6): `dependencies` holds real references of a
    /// record to other registered `AssetId`s — ownership (root →
    /// sub-asset), use (material → texture, mesh → material,
    /// node → primitive/child) and scene composition (scene →
    /// root node) share this edge set because they are all "the
    /// asset cannot be fully understood/used without the target"
    /// links, traversed identically by the closure walk and
    /// protected identically by the shared-dependency guards.
    /// `dependents` is the exact inverse set, kept in sync here.
    ///
    /// Idempotent: adding an existing edge is a no-op. The edge is
    /// recorded on the registered end(s): a fully registered edge
    /// gets both half-edges; when only one end exists (e.g. a legacy
    /// DB record whose target was never imported, or a caller wiring
    /// edges before registering the target), the declared side is
    /// still recorded verbatim — database load preserves serialized
    /// metadata exactly and never invents records. A `dependents`
    /// back-edge is asserted when the target registers later (see
    /// `register` symmetrization). Callers that know both records
    /// should register targets first (import does).
    pub fn add_dependency(&mut self, asset: AssetId, dependency: AssetId) {
        if !self.assets.contains_key(&asset) && !self.assets.contains_key(&dependency) {
            return;
        }
        let mut changed = false;
        if let Some(a) = self.assets.get_mut(&asset) {
            if !a.metadata.dependencies.contains(&dependency) {
                a.metadata.dependencies.push(dependency);
                changed = true;
            }
        }
        if let Some(d) = self.assets.get_mut(&dependency) {
            if !d.metadata.dependents.contains(&asset) {
                d.metadata.dependents.push(asset);
                changed = true;
            }
        }
        if changed {
            self.bump_resolution_epoch();
        }
    }

    /// Remove a single dependency edge, if present (P5.2.6). Only
    /// this edge's two half-edges are touched; every other
    /// dependency/dependent of both records is preserved. Returns
    /// whether an edge was removed. Idempotent.
    pub fn remove_dependency(&mut self, asset: AssetId, dependency: AssetId) -> bool {
        let mut removed = false;
        if let Some(a) = self.assets.get_mut(&asset) {
            let before = a.metadata.dependencies.len();
            a.metadata.dependencies.retain(|d| *d != dependency);
            removed = a.metadata.dependencies.len() != before;
        }
        if let Some(d) = self.assets.get_mut(&dependency) {
            d.metadata.dependents.retain(|x| *x != asset);
        }
        if removed {
            self.bump_resolution_epoch();
        }
        removed
    }

    /// Replace an asset's dependency set with `new_dependencies`
    /// (P5.2.6): edges absent from the new set are removed,
    /// missing edges are added, unchanged edges are kept — the
    /// graph reflects the record's *current* real references, not
    /// an accumulation of historical ones. Only ids that are
    /// registered (and not the asset itself) become edges, so an
    /// unresolved reference never mints a phantom target, and a
    /// corrupt new set cannot mass-delete: unknown ids are simply
    /// skipped. Returns `false` when `asset` is not registered.
    pub fn set_dependencies(&mut self, asset: AssetId, new_dependencies: &[AssetId]) -> bool {
        if !self.assets.contains_key(&asset) {
            return false;
        }
        let wanted: std::collections::HashSet<AssetId> = new_dependencies
            .iter()
            .copied()
            .filter(|id| *id != asset && self.assets.contains_key(id))
            .collect();
        let current: Vec<AssetId> = self
            .assets
            .get(&asset)
            .map(|a| a.metadata.dependencies.clone())
            .unwrap_or_default();
        for dep in &current {
            if !wanted.contains(dep) {
                self.remove_dependency(asset, *dep);
            }
        }
        for dep in &wanted {
            self.add_dependency(asset, *dep);
        }
        true
    }

    /// Remove asset from registry.
    ///
    /// Only mappings currently owned by `id` are detached. A shared
    /// name or source path owned by other assets stays mapped to them;
    /// a unique internal-path mapping owned by another asset is kept.
    pub fn remove(&mut self, id: AssetId) -> Option<StoredAsset> {
        if let Some(asset) = self.assets.remove(&id) {
            self.lifecycle_epochs.remove(&id);
            self.detach_metadata_index(&asset.metadata);
            self.bump_resolution_epoch();
            // Remove from dependents' dependency lists
            for dep_id in &asset.metadata.dependencies {
                if let Some(dep) = self.assets.get_mut(dep_id) {
                    dep.metadata.dependents.retain(|d| *d != id);
                }
            }
            // Remove from dependencies' dependent lists
            for dep_id in &asset.metadata.dependents {
                if let Some(dep) = self.assets.get_mut(dep_id) {
                    dep.metadata.dependencies.retain(|d| *d != id);
                }
            }
            Some(asset)
        } else {
            None
        }
    }

    /// Remove the resolved owner of `source_path`.
    ///
    /// Uses [`Self::find_by_source_path`]'s policy: the unique Model
    /// root wins; an ambiguous source removes nothing and returns
    /// `None`. For bulk removal use [`Self::remove_all_by_source_path`].
    pub fn remove_by_source_path(&mut self, source_path: &Path) -> Option<StoredAsset> {
        let id = self.find_by_source_path(source_path)?;
        self.remove(id)
    }

    /// Remove every asset whose source path matches, returning the removed assets.
    /// Used during reimport to clear stale sub-assets (meshes, materials, etc.)
    /// before regenerating them, preventing duplicate records.
    pub fn remove_all_by_source_path(&mut self, source_path: &Path) -> Vec<StoredAsset> {
        let ids: Vec<AssetId> = self
            .assets
            .iter()
            .filter(|(_, a)| a.metadata.source_path == source_path)
            .map(|(id, _)| *id)
            .collect();
        let mut removed = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(asset) = self.remove(id) {
                removed.push(asset);
            }
        }
        removed
    }

    /// Validate that all source files exist; marks missing ones as failed
    pub fn validate_source_files(&mut self) -> Vec<(AssetId, PathBuf)> {
        let mut missing = Vec::new();
        for (id, asset) in &mut self.assets {
            if !asset.metadata.source_path.exists() {
                asset.metadata.load_state = AssetLoadState::Failed;
                missing.push((*id, asset.metadata.source_path.clone()));
            }
        }
        missing
    }

    /// Get all assets that depend on this asset
    pub fn get_dependents(&self, id: AssetId) -> Vec<AssetId> {
        self.assets
            .get(&id)
            .map(|a| a.metadata.dependents.clone())
            .unwrap_or_default()
    }

    /// Get all dependencies of this asset
    pub fn get_dependencies(&self, id: AssetId) -> Vec<AssetId> {
        self.assets
            .get(&id)
            .map(|a| a.metadata.dependencies.clone())
            .unwrap_or_default()
    }

    /// Get count of assets
    pub fn len(&self) -> usize {
        self.assets.len()
    }

    /// Check if registry is empty
    pub fn is_empty(&self) -> bool {
        self.assets.is_empty()
    }

    /// Iterate over all assets
    pub fn iter(&self) -> impl Iterator<Item = (&AssetId, &AssetMetadata)> {
        self.assets.iter().map(|(id, a)| (id, &a.metadata))
    }

    /// Iterate over all assets with data
    pub fn iter_with_data(
        &self,
    ) -> impl Iterator<Item = (&AssetId, &AssetMetadata, &dyn AssetData)> {
        self.assets
            .iter()
            .filter_map(|(id, a)| a.data.as_ref().map(|d| (id, &a.metadata, d.as_ref())))
    }
}

/// Resource to hold the asset registry in the ECS
use bevy_ecs::resource::Resource;

#[derive(Resource, Default)]
pub struct AssetDatabase {
    pub registry: AssetRegistry,
    /// Assets whose persisted `internal_path` was external/escaping
    /// at load time: metadata preserved verbatim, persisted path
    /// never used for I/O. Populated only by load; not serialized.
    pub external_internal_path_assets: Vec<(AssetId, std::path::PathBuf)>,
}

/// Events for asset changes
#[derive(Debug, Clone)]
pub enum AssetEvent {
    Added(AssetId),
    Updated(AssetId),
    Removed(AssetId),
    LoadStateChanged(AssetId, AssetLoadState),
    ReimportRequested(AssetId),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SerializedAssetDatabase {
    pub assets: Vec<AssetMetadata>,
}

/// Validate (and create component-wise) the parent chain of `path`
/// when it lives under `project_root`, rejecting symlink/reparse
/// components so the atomic database save cannot be redirected
/// outside the project through a planted junction at e.g.
/// `<root>/assets`. Returns `Ok(false)` when no root is given or the
/// target is not lexically under the root (legacy caller-owned
/// path); `Err` only for unsafe components under the root.
fn ensure_contained_parent(path: &Path, project_root: &Path) -> std::io::Result<bool> {
    use std::path::Component;

    if project_root.as_os_str().is_empty() {
        return Ok(false);
    }
    let Some(parent) = path.parent() else {
        return Ok(false);
    };
    let Ok(relative) = parent.strip_prefix(project_root) else {
        return Ok(false);
    };
    let mut current = project_root.to_path_buf();
    for component in relative.components() {
        let Component::Normal(name) = component else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "database parent component in '{}' is not a plain directory name",
                    parent.display()
                ),
            ));
        };
        current.push(name);
        match std::fs::symlink_metadata(&current) {
            Ok(meta) => {
                if crate::asset_storage::is_reparse_or_symlink(&meta) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        format!(
                            "database parent '{}' is a symlink or reparse point; refusing to save outside the project root",
                            current.display()
                        ),
                    ));
                }
                if !meta.is_dir() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "database parent component '{}' is not a directory",
                            current.display()
                        ),
                    ));
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match std::fs::create_dir(&current) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(e) => return Err(e),
                }
            }
            Err(error) => return Err(error),
        }
    }
    Ok(true)
}

impl AssetDatabase {
    pub fn new() -> Self {
        Self::default()
    }

    /// Serialize the database and atomically replace `path`.
    ///
    /// The full RON payload is prepared in memory first; the previous
    /// file stays untouched unless the new version was completely
    /// written and synced to a temporary sibling and the atomic
    /// replace succeeded. A serialization/write/replace failure
    /// returns the error and preserves the previous file.
    ///
    /// Production callers must go through
    /// [`crate::editor::save_asset_database`], which refuses to write
    /// when the initial load failed (a corrupt on-disk database must
    /// never be overwritten by the empty replacement). Direct calls
    /// are limited to tests and utilities that own the target path.
    pub fn save_to_file(&self, path: &Path) -> std::io::Result<()> {
        self.save_to_file_at(path, Path::new(""))
    }

    pub fn save_to_file_at(&self, path: &Path, project_root: &Path) -> std::io::Result<()> {
        let mut assets: Vec<AssetMetadata> = self.registry.iter().map(|(_, m)| m.clone()).collect();
        if !project_root.as_os_str().is_empty() {
            for meta in &mut assets {
                if meta.internal_path.is_absolute() {
                    if let Ok(relative) = meta.internal_path.strip_prefix(project_root) {
                        meta.internal_path = relative.to_path_buf();
                    }
                }
            }
        }
        let serialized = SerializedAssetDatabase { assets };
        let ron_str = ron::ser::to_string_pretty(&serialized, ron::ser::PrettyConfig::default())
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        crate::atomic_file::atomic_write(path, ron_str.as_bytes())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        Self::load_from_file_impl(path, None, None)
    }

    /// Loads the database and, for each asset with a non-empty
    /// `internal_path`, attempts to restore its payload from `storage`
    /// (falling back to reading `internal_path` directly) and deserializes
    /// it into the concrete type for its [`AssetType`]
    /// (Mesh/Material/Texture/Scene/Node). Types without a payload
    /// representation (Model and the remaining variants) restore as
    /// `None`. Missing or corrupt payloads keep their metadata with
    /// `data: None` instead of failing the load.
    /// Accepts any path argument (`&str`, `&Path`, `&PathBuf`, ...).
    pub fn load_from_file_with_storage<P: AsRef<Path>>(
        path: P,
        storage: &AssetStorage,
    ) -> Result<Self, String> {
        Self::load_from_file_impl(
            path.as_ref(),
            Some(storage),
            Some(storage.config().project_root.as_path()),
        )
    }

    fn load_from_file_impl(
        path: &Path,
        storage: Option<&AssetStorage>,
        project_root: Option<&Path>,
    ) -> Result<Self, String> {
        let content = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let serialized: SerializedAssetDatabase =
            ron::from_str(&content).map_err(|e| e.to_string())?;
        let mut db = Self::new();
        for mut meta in serialized.assets {
            if let Some(root) = project_root {
                if !meta.internal_path.as_os_str().is_empty() && !meta.internal_path.is_absolute() {
                    meta.internal_path = root.join(&meta.internal_path);
                }
            }
            // Dependencies/dependents are part of the serialized metadata
            // and are preserved exactly by `register`. Unique internal
            // path collisions are a database integrity error (explicit
            // load failure), not something to resolve by eviction.
            let data = storage.and_then(|s| Self::restore_payload(&meta, s));
            db.registry.try_register(meta, data).map_err(|conflict| {
                format!(
                    "failed to load asset database {}: unique {} index key {} is owned by {} but {} also claims it",
                    path.display(),
                    match conflict.index {
                        RegistryIndex::InternalPath => "internal path",
                    },
                    conflict.key.display(),
                    conflict.existing_owner,
                    conflict.requested_owner,
                )
            })?;
        }
        Ok(db)
    }

    fn restore_payload(
        metadata: &AssetMetadata,
        storage: &AssetStorage,
    ) -> Option<Box<dyn AssetData>> {
        if metadata.internal_path.as_os_str().is_empty() {
            return None;
        }
        let bytes = storage
            .load_asset(metadata.id, metadata.asset_type)
            .or_else(|_| std::fs::read(&metadata.internal_path))
            .ok()?;
        match metadata.asset_type {
            AssetType::Mesh => ron::de::from_bytes::<MeshData>(&bytes)
                .ok()
                .map(|d| Box::new(d) as Box<dyn AssetData>),
            AssetType::Material => ron::de::from_bytes::<MaterialData>(&bytes)
                .ok()
                .map(|d| Box::new(d) as Box<dyn AssetData>),
            AssetType::Texture => ron::de::from_bytes::<TextureData>(&bytes)
                .ok()
                .map(|d| Box::new(d) as Box<dyn AssetData>),
            AssetType::Scene => ron::de::from_bytes::<SceneData>(&bytes)
                .ok()
                .map(|d| Box::new(d) as Box<dyn AssetData>),
            AssetType::Node => ron::de::from_bytes::<crate::gltf_importer::NodeData>(&bytes)
                .ok()
                .map(|d| Box::new(d) as Box<dyn AssetData>),
            _ => None,
        }
    }

    /// Load an existing database, or return an empty one only when the
    /// file genuinely does not exist. A corrupt/unreadable existing
    /// file is reported as an error — it must never be silently
    /// treated as a fresh project.
    pub fn load_or_create(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self::new());
        }
        Self::load_from_file(path)
    }

    /// Ensure `storage`'s derived index matches this database, the
    /// source of truth. Rebuilds when the index was missing or
    /// corrupt, when a database asset with an existing payload has no
    /// (or a mismatched) index entry, or when the index still carries
    /// ids that are not registered in the database (e.g. a crash
    /// between an import's index save and the database save). Rebuild
    /// only rewrites the index: payload files are never deleted here.
    ///
    /// Returns `Ok(None)` when the index is already consistent.
    pub fn reconcile_storage_index(
        &self,
        storage: &mut AssetStorage,
    ) -> std::io::Result<Option<IndexRebuildReport>> {
        let expected: Vec<(AssetId, AssetType)> = self
            .registry
            .iter()
            .map(|(id, metadata)| (*id, metadata.asset_type))
            .collect();
        let expected_ids: HashSet<AssetId> = expected.iter().map(|(id, _)| *id).collect();

        let state = storage.index_load_state();
        let mut needs_rebuild = matches!(state, IndexLoadState::RecoveredCorrupt { .. });
        if matches!(state, IndexLoadState::Missing) {
            // A fresh project has nothing to rebuild; do not create an
            // empty index file just because the cache was never written.
            needs_rebuild = !expected.is_empty();
        }

        if !needs_rebuild {
            for (id, asset_type) in &expected {
                let expected_path = storage.get_asset_path(*id, *asset_type);
                match storage.get_file_info(*id) {
                    Some(info) => {
                        if info.asset_type != *asset_type || info.file_path != expected_path {
                            needs_rebuild = true;
                            break;
                        }
                    }
                    None if expected_path.exists() => {
                        needs_rebuild = true;
                        break;
                    }
                    None => {}
                }
            }
        }

        if !needs_rebuild {
            needs_rebuild = storage
                .indexed_assets()
                .any(|(id, _)| !expected_ids.contains(&id));
        }

        if !needs_rebuild {
            // Derived sub-indexes (`by_type`, `by_hash`) must exactly
            // describe `files`: duplicate or stale mappings trigger a
            // rebuild even when the primary map looks right.
            needs_rebuild = !storage.index_is_consistent();
        }

        if !needs_rebuild {
            return Ok(None);
        }
        storage.rebuild_index(expected).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn match_model_roots_ignores_non_model_assets() {
        let mut registry = AssetRegistry::new();
        let source = PathBuf::from("assets/models/car.glb");
        let low = AssetId::from_u64_pair(1, 1);
        let high = AssetId::from_u64_pair(2, 2);
        let sub = AssetId::from_u64_pair(0, 7);
        for (id, ty) in [
            (high, AssetType::Model),
            (sub, AssetType::Mesh),
            (low, AssetType::Model),
        ] {
            registry.register(
                AssetMetadata::new(
                    id,
                    format!("asset_{id}"),
                    ty,
                    source.clone(),
                    PathBuf::from(format!("Imported/{id}.asset")),
                ),
                None,
            );
        }
        // Only Model assets count as roots; two roots sharing one
        // source are Ambiguous (sorted by id, registration order
        // reversed above), and a backslash-spelled query normalizes
        // to the same normalized tier.
        assert_eq!(
            match_model_roots(&registry, Path::new(r"assets\models\car.glb")),
            RootMatch::Ambiguous(vec![low, high])
        );
        assert_eq!(
            match_model_roots(&registry, Path::new("assets/models/other.glb")),
            RootMatch::None
        );
    }

    #[test]
    fn match_model_roots_tiers_unique_ambiguous_none() {
        let mut registry = AssetRegistry::new();
        let low = AssetId::from_u64_pair(1, 1);
        let high = AssetId::from_u64_pair(2, 2);
        // Two absolute registrations sharing the `assets/car.glb` suffix.
        for (id, source) in [
            (high, PathBuf::from("C:/proj2/assets/car.glb")),
            (low, PathBuf::from("C:/proj1/assets/car.glb")),
        ] {
            registry.register(
                AssetMetadata::new(
                    id,
                    format!("car_{id}"),
                    AssetType::Model,
                    source,
                    PathBuf::from(format!("Imported/{id}.asset")),
                ),
                None,
            );
        }
        // Suffix tier with two candidates, sorted by id.
        assert_eq!(
            match_model_roots(&registry, Path::new("assets/car.glb")),
            RootMatch::Ambiguous(vec![low, high])
        );
        // Exact tier narrows to a single root.
        assert_eq!(
            match_model_roots(&registry, Path::new("C:/proj2/assets/car.glb")),
            RootMatch::Unique(high)
        );
        // Normalized tier (backslash spelling) narrows likewise.
        assert_eq!(
            match_model_roots(&registry, Path::new(r"C:\proj1\assets\car.glb")),
            RootMatch::Unique(low)
        );
        assert_eq!(
            match_model_roots(&registry, Path::new("assets/models/other.glb")),
            RootMatch::None
        );
        assert_eq!(match_model_roots(&registry, Path::new("")), RootMatch::None);
    }

    #[test]
    fn match_model_roots_exact_tier_beats_suffix_candidates() {
        let mut registry = AssetRegistry::new();
        let exact = AssetId::from_u64_pair(1, 1);
        let suffix_only = AssetId::from_u64_pair(2, 2);
        registry.register(
            AssetMetadata::new(
                suffix_only,
                "car_abs".to_string(),
                AssetType::Model,
                PathBuf::from("C:/proj/assets/car.glb"),
                PathBuf::from("Imported/a.asset"),
            ),
            None,
        );
        registry.register(
            AssetMetadata::new(
                exact,
                "car_rel".to_string(),
                AssetType::Model,
                PathBuf::from("assets/car.glb"),
                PathBuf::from("Imported/b.asset"),
            ),
            None,
        );
        // The exact tier decides before the suffix tier is consulted,
        // so the absolute registration does not create ambiguity.
        assert_eq!(
            match_model_roots(&registry, Path::new("assets/car.glb")),
            RootMatch::Unique(exact)
        );
    }

    #[test]
    fn source_matches_tiered_pairs() {
        let abs = Path::new("C:/proj/assets/car.glb");
        assert!(source_matches_tiered(
            abs,
            Path::new("C:/proj/assets/car.glb")
        ));
        assert!(source_matches_tiered(
            abs,
            Path::new(r"C:\proj\assets\car.glb")
        ));
        assert!(source_matches_tiered(
            abs,
            Path::new("./C:/proj/assets/car.glb")
        ));
        assert!(source_matches_tiered(abs, Path::new("assets/car.glb")));
        assert!(source_matches_tiered(
            Path::new("assets/car.glb"),
            Path::new("C:/proj/assets/car.glb")
        ));
        assert!(!source_matches_tiered(
            abs,
            Path::new("assets/models/bus.glb")
        ));
        assert!(!source_matches_tiered(abs, Path::new("")));
        // Case-sensitive at the normalized tier; on-disk canonicalize
        // is the tier that may still equate differently-cased paths.
        assert!(!source_matches_tiered(
            Path::new("Assets/Car.glb"),
            Path::new("assets/car.glb")
        ));
    }

    #[test]
    fn asset_id_uniqueness() {
        let id1 = AssetId::new();
        let id2 = AssetId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn asset_registry_register_and_find() {
        let mut registry = AssetRegistry::new();
        let id = AssetId::new();
        let metadata = AssetMetadata::new(
            id,
            "test_mesh".to_string(),
            AssetType::Mesh,
            PathBuf::from("assets/models/test.gltf"),
            PathBuf::from("imported/meshes/test.mesh"),
        );
        registry.register(metadata, None);

        assert_eq!(registry.find_by_name("test_mesh"), Some(id));
        assert_eq!(
            registry.find_by_source_path(Path::new("assets/models/test.gltf")),
            Some(id)
        );
        assert_eq!(
            registry.find_by_internal_path(Path::new("imported/meshes/test.mesh")),
            Some(id)
        );
        assert_eq!(registry.get_by_type(AssetType::Mesh), vec![id]);
    }

    #[test]
    fn asset_registry_dependencies() {
        let mut registry = AssetRegistry::new();
        let mesh_id = AssetId::new();
        let material_id = AssetId::new();

        let mesh_meta = AssetMetadata::new(
            mesh_id,
            "mesh".to_string(),
            AssetType::Mesh,
            PathBuf::from("a.gltf"),
            PathBuf::from("mesh.mesh"),
        );
        let material_meta = AssetMetadata::new(
            material_id,
            "material".to_string(),
            AssetType::Material,
            PathBuf::from("a.gltf"),
            PathBuf::from("material.mat"),
        );

        registry.register(mesh_meta, None);
        registry.register(material_meta, None);
        registry.add_dependency(mesh_id, material_id);

        assert_eq!(registry.get_dependencies(mesh_id), vec![material_id]);
        assert_eq!(registry.get_dependents(material_id), vec![mesh_id]);
    }

    #[test]
    fn replace_metadata_bumps_epoch_and_reconciles_dependency_edges() {
        let mut registry = AssetRegistry::new();
        let mesh_id = AssetId::from_u64(1);
        let old_material_id = AssetId::from_u64(2);
        let new_material_id = AssetId::from_u64(3);

        fn meta(id: AssetId, name: &str, ty: AssetType, internal: &str) -> AssetMetadata {
            AssetMetadata::new(
                id,
                name.to_string(),
                ty,
                PathBuf::from("assets/model.glb"),
                PathBuf::from(internal),
            )
        }
        registry.register(
            meta(mesh_id, "mesh", AssetType::Mesh, "Imported/mesh.asset"),
            None,
        );
        registry.register(
            meta(
                old_material_id,
                "old_material",
                AssetType::Material,
                "Imported/old_material.asset",
            ),
            None,
        );
        registry.register(
            meta(
                new_material_id,
                "new_material",
                AssetType::Material,
                "Imported/new_material.asset",
            ),
            None,
        );
        registry.add_dependency(mesh_id, old_material_id);
        let epoch_before = registry.resolution_epoch();

        let mut replacement = meta(
            mesh_id,
            "mesh_reimported",
            AssetType::Mesh,
            "Imported/mesh.asset",
        );
        replacement.dependencies.push(new_material_id);
        assert!(registry.replace_metadata(replacement));

        assert!(registry.resolution_epoch() > epoch_before);
        assert_eq!(registry.get_dependencies(mesh_id), vec![new_material_id]);
        assert_eq!(
            registry.get_dependents(old_material_id),
            Vec::<AssetId>::new()
        );
        assert_eq!(registry.get_dependents(new_material_id), vec![mesh_id]);
    }

    #[test]
    fn replace_metadata_conflict_preserves_record_indexes_and_epoch() {
        let mut registry = AssetRegistry::new();
        let owner = AssetId::from_u64(10);
        let challenger = AssetId::from_u64(11);
        let shared_internal = PathBuf::from("Imported/shared.asset");
        fn meta(id: AssetId, name: &str, internal: &Path) -> AssetMetadata {
            AssetMetadata::new(
                id,
                name.to_string(),
                AssetType::Mesh,
                PathBuf::from(format!("assets/{name}.glb")),
                internal.to_path_buf(),
            )
        }
        registry.register(meta(owner, "owner", &shared_internal), None);
        let own_internal = PathBuf::from("Imported/challenger.asset");
        registry.register(meta(challenger, "challenger", &own_internal), None);
        let before = registry.resolution_epoch();

        assert!(!registry.replace_metadata(meta(
            challenger,
            "challenger_changed",
            &shared_internal
        )));
        assert_eq!(registry.resolution_epoch(), before);
        assert_eq!(registry.get(challenger).unwrap().name, "challenger");
        assert_eq!(
            registry.find_by_internal_path(&shared_internal),
            Some(owner)
        );
        assert_eq!(registry.find_by_name("challenger_changed"), None);
    }

    #[test]
    fn asset_id_persistence_file_round_trip() {
        let temp_dir = tempfile::tempdir().unwrap();
        let db_path = temp_dir.path().join("asset_database.ron");

        let mut db = AssetDatabase::new();
        let id1 = AssetId::new();
        let id2 = AssetId::new();

        let meta1 = AssetMetadata::new(
            id1,
            "mesh_helmet".to_string(),
            AssetType::Mesh,
            PathBuf::from("assets/models/helmet.glb"),
            PathBuf::from("imported/meshes/helmet.mesh"),
        );
        let meta2 = AssetMetadata::new(
            id2,
            "mat_helmet".to_string(),
            AssetType::Material,
            PathBuf::from("assets/materials/helmet.mat"),
            PathBuf::from("imported/materials/helmet.mat"),
        );

        db.registry.register(meta1, None);
        db.registry.register(meta2, None);

        // Save
        db.save_to_file(&db_path)
            .expect("Failed to save asset database");
        assert!(db_path.exists());

        // Load
        let loaded_db =
            AssetDatabase::load_from_file(&db_path).expect("Failed to load asset database");
        assert_eq!(loaded_db.registry.len(), 2);
        assert_eq!(loaded_db.registry.find_by_name("mesh_helmet"), Some(id1));
        assert_eq!(loaded_db.registry.find_by_name("mat_helmet"), Some(id2));
        assert_eq!(
            loaded_db
                .registry
                .find_by_source_path(Path::new("assets/models/helmet.glb")),
            Some(id1)
        );
        assert_eq!(
            loaded_db
                .registry
                .find_by_source_path(Path::new("assets/materials/helmet.mat")),
            Some(id2)
        );

        let retrieved1 = loaded_db.registry.get(id1).expect("id1 should exist");
        assert_eq!(retrieved1.name, "mesh_helmet");
        assert_eq!(retrieved1.asset_type, AssetType::Mesh);
        assert_eq!(
            retrieved1.internal_path,
            PathBuf::from("imported/meshes/helmet.mesh")
        );
    }

    #[test]
    fn duplicate_import_prevention_and_reimport() {
        let mut registry = AssetRegistry::new();
        let source_path = PathBuf::from("assets/models/car.glb");

        // First import
        let original_id = AssetId::new();
        let meta = AssetMetadata::new(
            original_id,
            "car".to_string(),
            AssetType::Model,
            source_path.clone(),
            PathBuf::from("imported/models/car.asset"),
        );
        registry.register(meta, None);

        // Simulated reimport: lookup by source path to reuse existing ID
        let found_id = registry.find_by_source_path(&source_path);
        assert_eq!(
            found_id,
            Some(original_id),
            "Must find existing AssetId for duplicate source file"
        );

        // Update metadata using existing ID
        let mut updated_meta = AssetMetadata::new(
            found_id.unwrap(),
            "car_updated".to_string(),
            AssetType::Model,
            source_path.clone(),
            PathBuf::from("imported/models/car.asset"),
        );
        updated_meta.load_state = AssetLoadState::Loaded;
        registry.register(updated_meta, None);

        assert_eq!(
            registry.len(),
            1,
            "Should not create duplicate records for same source file"
        );
        let current = registry.get(original_id).unwrap();
        assert_eq!(current.name, "car_updated");
        assert_eq!(current.load_state, AssetLoadState::Loaded);
    }

    #[test]
    fn missing_source_files_detection() {
        let temp_dir = tempfile::tempdir().unwrap();
        let existing_path = temp_dir.path().join("exists.png");
        std::fs::write(&existing_path, b"dummy").unwrap();

        let missing_path = temp_dir.path().join("deleted.png");

        let mut registry = AssetRegistry::new();
        let id_ok = AssetId::new();
        let id_missing = AssetId::new();

        registry.register(
            AssetMetadata::new(
                id_ok,
                "exists".to_string(),
                AssetType::Texture,
                existing_path,
                PathBuf::from("imported/textures/exists.tex"),
            ),
            None,
        );
        registry.register(
            AssetMetadata::new(
                id_missing,
                "missing".to_string(),
                AssetType::Texture,
                missing_path,
                PathBuf::from("imported/textures/missing.tex"),
            ),
            None,
        );

        let missing_report = registry.validate_source_files();
        assert_eq!(missing_report.len(), 1);
        assert_eq!(missing_report[0].0, id_missing);

        let missing_asset = registry.get(id_missing).unwrap();
        assert_eq!(missing_asset.load_state, AssetLoadState::Failed);
    }

    #[test]
    fn remove_by_source_path() {
        let mut registry = AssetRegistry::new();
        let source_path = PathBuf::from("assets/textures/grass.png");
        let id = AssetId::new();

        registry.register(
            AssetMetadata::new(
                id,
                "grass".to_string(),
                AssetType::Texture,
                source_path.clone(),
                PathBuf::from("imported/textures/grass.tex"),
            ),
            None,
        );

        assert!(registry.contains(id));
        let removed = registry.remove_by_source_path(&source_path);
        assert!(removed.is_some());
        assert!(!registry.contains(id));
        assert_eq!(registry.find_by_source_path(&source_path), None);
    }

    #[test]
    fn derive_sub_asset_id_deterministic_and_distinct() {
        let root = AssetId::new();
        let other_root = AssetId::new();

        let base = derive_sub_asset_id(root, "mesh", 0, Some(0));
        assert_eq!(base, derive_sub_asset_id(root, "mesh", 0, Some(0)));
        assert_ne!(base, derive_sub_asset_id(root, "material", 0, Some(0)));
        assert_ne!(base, derive_sub_asset_id(root, "mesh", 1, Some(0)));
        assert_ne!(base, derive_sub_asset_id(root, "mesh", 0, Some(1)));
        assert_ne!(base, derive_sub_asset_id(other_root, "mesh", 0, Some(0)));
        // None differs from Some(0): the primitive tag byte distinguishes them.
        assert_ne!(
            derive_sub_asset_id(root, "mesh", 0, None),
            derive_sub_asset_id(root, "mesh", 0, Some(0))
        );
        assert_ne!(
            derive_sub_asset_id(root, "mesh", 0, None),
            derive_sub_asset_id(root, "mesh", 0, Some(1))
        );
    }

    #[test]
    fn canonical_asset_ref_format_round_trip() {
        // Nested directories.
        let source = "assets/models/vehicles/car.glb";
        let mesh = CanonicalAssetRef::mesh_ref(source, 2, 1);
        assert_eq!(mesh, "assets/models/vehicles/car.glb#mesh/2/primitive/1");
        assert_eq!(
            parse_asset_ref(&mesh),
            ParsedAssetRef::Canonical(CanonicalAssetRef {
                source: source.to_string(),
                kind: AssetRefKind::Mesh {
                    mesh: 2,
                    primitive: 1
                },
            })
        );

        let material = material_ref(source, 3);
        assert_eq!(material, "assets/models/vehicles/car.glb#material/3");
        assert_eq!(mesh_ref(source, 2, 1), mesh);
        assert_eq!(CanonicalAssetRef::material_ref(source, 3), material);
        assert_eq!(
            parse_asset_ref(&material),
            ParsedAssetRef::Canonical(CanonicalAssetRef {
                source: source.to_string(),
                kind: AssetRefKind::Material { material: 3 },
            })
        );

        // format() on a manually built ref round-trips through parse.
        let manual = CanonicalAssetRef {
            source: source.to_string(),
            kind: AssetRefKind::Mesh {
                mesh: 0,
                primitive: 0,
            },
        };
        assert_eq!(
            parse_asset_ref(&manual.format()),
            ParsedAssetRef::Canonical(manual)
        );
    }

    #[test]
    fn parse_asset_ref_table() {
        // Choice documented: parse keeps the legacy source verbatim,
        // Sources are normalized at parse time (backslashes -> '/').
        assert_eq!(
            parse_asset_ref(r"C:\proj\a.gltf:mesh_2"),
            ParsedAssetRef::LegacyMeshPath {
                source: "C:/proj/a.gltf".to_string(),
                mesh_index: Some(2),
            }
        );
        assert_eq!(
            parse_asset_ref(r"C:\proj\a.gltf"),
            ParsedAssetRef::LegacyMeshPath {
                source: "C:/proj/a.gltf".to_string(),
                mesh_index: None,
            }
        );
        assert_eq!(
            parse_asset_ref("models/car.glb:mesh_0"),
            ParsedAssetRef::LegacyMeshPath {
                source: "models/car.glb".to_string(),
                mesh_index: Some(0),
            }
        );
        assert_eq!(
            parse_asset_ref("wood_mat"),
            ParsedAssetRef::LegacyBareName("wood_mat".to_string())
        );
        assert_eq!(parse_asset_ref(""), ParsedAssetRef::Empty);
        // Malformed canonical fragment on a path-like source stays
        // a legacy path (never bare-name resolution).
        assert_eq!(
            parse_asset_ref("a.gltf#mesh/x"),
            ParsedAssetRef::LegacyMeshPath {
                source: "a.gltf".to_string(),
                mesh_index: None,
            }
        );
        assert_eq!(
            parse_asset_ref("builtin/pbr_alpha_mask"),
            ParsedAssetRef::Builtin("pbr_alpha_mask".to_string())
        );
        assert_eq!(
            parse_asset_ref("assets/models/car.glb"),
            ParsedAssetRef::LegacyMeshPath {
                source: "assets/models/car.glb".to_string(),
                mesh_index: None,
            }
        );
        assert_eq!(
            parse_asset_ref("car.obj"),
            ParsedAssetRef::LegacyMeshPath {
                source: "car.obj".to_string(),
                mesh_index: None,
            }
        );
    }

    #[test]
    fn normalize_source_path_cases() {
        assert_eq!(normalize_source_path(r"C:\proj\a.gltf"), "C:/proj/a.gltf");
        assert_eq!(normalize_source_path("./assets/a.gltf"), "assets/a.gltf");
        assert_eq!(normalize_source_path("././assets/a.gltf"), "assets/a.gltf");
        assert_eq!(
            normalize_source_path(r"./assets\models\a.gltf"),
            "assets/models/a.gltf"
        );
        // No case folding.
        assert_eq!(
            normalize_source_path("Assets/Models/A.GLTF"),
            "Assets/Models/A.GLTF"
        );
        assert_eq!(normalize_source_path("assets/a.gltf"), "assets/a.gltf");
    }

    #[test]
    fn parse_asset_ref_edge_cases() {
        // :mat_default legacy suffix is stripped from the source.
        assert_eq!(
            parse_asset_ref("assets/car.glb:mat_default"),
            ParsedAssetRef::LegacyMeshPath {
                source: "assets/car.glb".to_string(),
                mesh_index: None,
            }
        );
        // Malformed canonical fragments on path-like sources stay
        // legacy paths (never bare-name resolution).
        assert_eq!(
            parse_asset_ref("assets/car.glb#mesh/x"),
            ParsedAssetRef::LegacyMeshPath {
                source: "assets/car.glb".to_string(),
                mesh_index: None,
            }
        );
        // Source-less canonical fragment is not Canonical.
        assert_eq!(
            parse_asset_ref("#mesh/0/primitive/0"),
            ParsedAssetRef::LegacyBareName("#mesh/0/primitive/0".to_string())
        );
        // Builtin requires a non-empty single-segment name.
        assert_eq!(
            parse_asset_ref("builtin/"),
            ParsedAssetRef::LegacyMeshPath {
                source: "builtin/".to_string(),
                mesh_index: None,
            }
        );
        assert_eq!(
            parse_asset_ref("builtin/a/b"),
            ParsedAssetRef::LegacyMeshPath {
                source: "builtin/a/b".to_string(),
                mesh_index: None,
            }
        );
        // Whitespace-only and padded inputs.
        assert_eq!(parse_asset_ref("  "), ParsedAssetRef::Empty);
        assert_eq!(
            parse_asset_ref("  builtin/cube "),
            ParsedAssetRef::Builtin("cube".to_string())
        );
        // Canonical sources are normalized at parse time.
        assert_eq!(
            parse_asset_ref(r"assets\models\car.glb#material/2"),
            ParsedAssetRef::Canonical(CanonicalAssetRef {
                source: "assets/models/car.glb".to_string(),
                kind: AssetRefKind::Material { material: 2 },
            })
        );
        // Formatters normalize their source argument too.
        assert_eq!(
            CanonicalAssetRef::mesh_ref(r"assets\models\car.glb", 1, 2),
            "assets/models/car.glb#mesh/1/primitive/2"
        );
    }

    fn sample_mesh_data() -> crate::gltf_importer::MeshData {
        use crate::gltf_importer::{MeshBounds, MeshData, MeshVertex, PrimitiveType};
        MeshData {
            vertices: vec![MeshVertex {
                position: [1.0, 2.0, 3.0],
                normal: [0.0, 1.0, 0.0],
                tex_coords: [0.25, 0.75],
                tangent: [1.0, 0.0, 0.0, 1.0],
            }],
            indices: vec![0, 0, 0],
            primitive_type: PrimitiveType::Triangles,
            bounds: MeshBounds {
                min: [-1.0, -1.0, -1.0],
                max: [1.0, 1.0, 1.0],
            },
            name: "mesh_payload".to_string(),
            material: None,
        }
    }

    fn sample_material_data() -> crate::gltf_importer::MaterialData {
        use crate::gltf_importer::{AlphaMode, MaterialData};
        MaterialData {
            name: "mat_payload".to_string(),
            base_color_factor: [1.0, 0.5, 0.25, 1.0],
            metallic_factor: 0.1,
            roughness_factor: 0.9,
            base_color_texture: None,
            metallic_roughness_texture: None,
            normal_texture: None,
            occlusion_texture: None,
            emissive_texture: None,
            emissive_factor: [0.0, 0.0, 0.0],
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
        }
    }

    fn sample_texture_data() -> crate::gltf_importer::TextureData {
        use crate::gltf_importer::{TextureData, TextureFormat, TextureSamplerSettings};
        TextureData {
            name: "tex_payload".to_string(),
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8,
            data: vec![255, 0, 0, 255],
            is_srgb: true,
            sampler: TextureSamplerSettings::default(),
            semantic: None,
        }
    }

    fn storage_for(temp: &tempfile::TempDir) -> crate::asset_storage::AssetStorage {
        let config = crate::asset_storage::AssetStorageConfig {
            project_root: temp.path().to_path_buf(),
            imported_dir: temp.path().join("Imported"),
            cache_dir: temp.path().join("Cache"),
            max_cache_size: 0,
            importer_version: 1,
        };
        crate::asset_storage::AssetStorage::new(config).unwrap()
    }

    #[test]
    fn load_from_file_with_storage_round_trip_restores_payloads() {
        use crate::gltf_importer::{MaterialData, MeshData, TextureData};

        let temp = tempfile::tempdir().unwrap();
        let mut storage = storage_for(&temp);

        let mesh_id = derive_sub_asset_id(AssetId::new(), "mesh", 0, Some(0));
        let material_id = derive_sub_asset_id(AssetId::new(), "material", 0, None);
        let texture_id = derive_sub_asset_id(AssetId::new(), "texture", 0, None);

        let mesh = sample_mesh_data();
        let material = sample_material_data();
        let texture = sample_texture_data();

        storage
            .store_asset(
                mesh_id,
                AssetType::Mesh,
                ron::ser::to_string(&mesh).unwrap().as_bytes(),
            )
            .unwrap();
        storage
            .store_asset(
                material_id,
                AssetType::Material,
                ron::ser::to_string(&material).unwrap().as_bytes(),
            )
            .unwrap();
        storage
            .store_asset(
                texture_id,
                AssetType::Texture,
                ron::ser::to_string(&texture).unwrap().as_bytes(),
            )
            .unwrap();

        let source = PathBuf::from("assets/models/car.glb");
        let mut db = AssetDatabase::new();
        db.registry.register(
            AssetMetadata::new(
                mesh_id,
                "mesh_payload".to_string(),
                AssetType::Mesh,
                source.clone(),
                storage.get_asset_path(mesh_id, AssetType::Mesh),
            ),
            Some(Box::new(mesh.clone())),
        );
        db.registry.register(
            AssetMetadata::new(
                material_id,
                "mat_payload".to_string(),
                AssetType::Material,
                source.clone(),
                storage.get_asset_path(material_id, AssetType::Material),
            ),
            Some(Box::new(material.clone())),
        );
        db.registry.register(
            AssetMetadata::new(
                texture_id,
                "tex_payload".to_string(),
                AssetType::Texture,
                source,
                storage.get_asset_path(texture_id, AssetType::Texture),
            ),
            Some(Box::new(texture.clone())),
        );
        db.registry.add_dependency(mesh_id, material_id);
        db.registry.add_dependency(mesh_id, texture_id);

        let db_path = temp.path().join("asset_database.ron");
        db.save_to_file(&db_path).unwrap();

        // Fresh storage + database simulate a restart.
        let fresh_storage = storage_for(&temp);
        let loaded = AssetDatabase::load_from_file_with_storage(&db_path, &fresh_storage).unwrap();
        assert_eq!(loaded.registry.len(), 3);

        let loaded_mesh: &MeshData = loaded
            .registry
            .get_data(mesh_id)
            .expect("mesh payload must be restored");
        assert_eq!(loaded_mesh.name, mesh.name);
        assert_eq!(loaded_mesh.indices, mesh.indices);
        assert_eq!(loaded_mesh.vertices.len(), 1);
        assert_eq!(loaded_mesh.vertices[0].position, mesh.vertices[0].position);
        assert_eq!(
            loaded_mesh.vertices[0].tex_coords,
            mesh.vertices[0].tex_coords
        );
        assert_eq!(loaded_mesh.bounds.min, mesh.bounds.min);
        assert_eq!(loaded_mesh.bounds.max, mesh.bounds.max);
        assert_eq!(
            ron::ser::to_string(loaded_mesh).unwrap(),
            ron::ser::to_string(&mesh).unwrap()
        );

        let loaded_material: &MaterialData = loaded
            .registry
            .get_data(material_id)
            .expect("material payload must be restored");
        assert_eq!(loaded_material.name, material.name);
        assert_eq!(
            loaded_material.base_color_factor,
            material.base_color_factor
        );
        assert_eq!(loaded_material.roughness_factor, material.roughness_factor);
        assert_eq!(
            ron::ser::to_string(loaded_material).unwrap(),
            ron::ser::to_string(&material).unwrap()
        );

        let loaded_texture: &TextureData = loaded
            .registry
            .get_data(texture_id)
            .expect("texture payload must be restored");
        assert_eq!(loaded_texture.name, texture.name);
        assert_eq!(loaded_texture.width, texture.width);
        assert_eq!(loaded_texture.data, texture.data);
        assert_eq!(
            ron::ser::to_string(loaded_texture).unwrap(),
            ron::ser::to_string(&texture).unwrap()
        );

        // Dependencies/dependents preserved exactly as serialized.
        assert_eq!(
            loaded.registry.get_dependencies(mesh_id),
            vec![material_id, texture_id]
        );
        assert_eq!(loaded.registry.get_dependents(material_id), vec![mesh_id]);
        assert_eq!(loaded.registry.get_dependents(texture_id), vec![mesh_id]);
    }

    #[test]
    fn load_from_file_with_storage_missing_and_corrupt_payloads() {
        use crate::gltf_importer::MeshData;

        let temp = tempfile::tempdir().unwrap();
        let mut storage = storage_for(&temp);

        let missing_id = AssetId::new();
        let corrupt_id = AssetId::new();
        // Corrupt payload bytes on disk; the missing asset has no file at all.
        storage
            .store_asset(corrupt_id, AssetType::Mesh, b"this is not ron")
            .unwrap();

        let mut db = AssetDatabase::new();
        db.registry.register(
            AssetMetadata::new(
                missing_id,
                "missing_mesh".to_string(),
                AssetType::Mesh,
                PathBuf::from("assets/models/missing.glb"),
                storage.get_asset_path(missing_id, AssetType::Mesh),
            ),
            None,
        );
        db.registry.register(
            AssetMetadata::new(
                corrupt_id,
                "corrupt_mesh".to_string(),
                AssetType::Mesh,
                PathBuf::from("assets/models/corrupt.glb"),
                storage.get_asset_path(corrupt_id, AssetType::Mesh),
            ),
            None,
        );

        let db_path = temp.path().join("asset_database.ron");
        db.save_to_file(&db_path).unwrap();

        let fresh_storage = storage_for(&temp);
        let loaded = AssetDatabase::load_from_file_with_storage(&db_path, &fresh_storage).unwrap();

        // Metadata survives; data is None; no panic.
        assert!(loaded.registry.contains(missing_id));
        assert!(loaded.registry.contains(corrupt_id));
        assert!(loaded.registry.get_data::<MeshData>(missing_id).is_none());
        assert!(loaded.registry.get_data::<MeshData>(corrupt_id).is_none());
        assert_eq!(
            loaded.registry.get(missing_id).unwrap().name,
            "missing_mesh"
        );
    }

    #[test]
    fn old_format_database_ron_loads_with_defaults() {
        // Old-format fixture: the mesh entry predates the `revision` field
        // (absent -> serde default 0); the material entry carries
        // `revision: 3`, which must be preserved. Ids and
        // dependencies/dependents must survive exactly.
        const OLD_FORMAT_RON: &str = r#"(
    assets: [
        (
            id: ("11111111-1111-4111-8111-111111111111"),
            name: "old_mesh",
            asset_type: Mesh,
            source_path: "assets/models/old.glb",
            internal_path: "Imported/Meshes/old.mesh",
            load_state: Loaded,
            import_info: None,
            dependencies: [
                ("22222222-2222-4222-8222-222222222222"),
            ],
            dependents: [],
            tags: [],
            created_at: (
                secs_since_epoch: 1700000000,
                nanos_since_epoch: 0,
            ),
            updated_at: (
                secs_since_epoch: 1700000000,
                nanos_since_epoch: 0,
            ),
        ),
        (
            id: ("22222222-2222-4222-8222-222222222222"),
            name: "old_mat",
            asset_type: Material,
            source_path: "assets/models/old.glb",
            internal_path: "Imported/Materials/old.mat",
            load_state: Loaded,
            import_info: None,
            dependencies: [],
            dependents: [
                ("11111111-1111-4111-8111-111111111111"),
            ],
            tags: [],
            revision: 3,
            created_at: (
                secs_since_epoch: 1700000000,
                nanos_since_epoch: 0,
            ),
            updated_at: (
                secs_since_epoch: 1700000000,
                nanos_since_epoch: 0,
            ),
        ),
    ],
)"#;

        let mesh_id = AssetId::parse("11111111-1111-4111-8111-111111111111").unwrap();
        let mat_id = AssetId::parse("22222222-2222-4222-8222-222222222222").unwrap();

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("asset_database.ron");
        std::fs::write(&path, OLD_FORMAT_RON).unwrap();

        let loaded = AssetDatabase::load_from_file(&path).unwrap();
        assert_eq!(loaded.registry.len(), 2);
        assert_eq!(loaded.registry.find_by_name("old_mesh"), Some(mesh_id));
        assert_eq!(loaded.registry.find_by_name("old_mat"), Some(mat_id));

        // Absent revision defaults to 0; present revision is preserved.
        assert_eq!(loaded.registry.get(mesh_id).unwrap().revision, 0);
        assert_eq!(loaded.registry.get(mat_id).unwrap().revision, 3);

        // Dependencies/dependents preserved exactly as serialized.
        assert_eq!(loaded.registry.get_dependencies(mesh_id), vec![mat_id]);
        assert_eq!(loaded.registry.get_dependents(mat_id), vec![mesh_id]);
        assert_eq!(
            loaded.registry.get_dependencies(mat_id),
            Vec::<AssetId>::new()
        );
        assert_eq!(
            loaded.registry.get_dependents(mesh_id),
            Vec::<AssetId>::new()
        );
    }
}
