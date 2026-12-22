use crate::asset_database::{AssetId, AssetType};
use crate::atomic_file;
use crate::project_paths::ProjectPaths;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fmt, fs,
    hash::Hash,
    io,
    path::{Path, PathBuf},
    time::SystemTime,
};

/// Configuration for asset storage
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AssetStorageConfig {
    /// Root directory for the project
    pub project_root: PathBuf,
    /// Directory for imported asset data
    pub imported_dir: PathBuf,
    /// Directory for cache
    pub cache_dir: PathBuf,
    /// Maximum cache size in bytes (0 = unlimited)
    pub max_cache_size: u64,
    /// Asset importer version
    pub importer_version: u32,
}

impl AssetStorageConfig {
    /// Build a storage config anchored to a discovered project root.
    /// This is the production entry point: every directory derives
    /// from the project's absolute root, never from the process CWD.
    pub fn for_project_paths(paths: &ProjectPaths) -> Self {
        paths.storage_config()
    }
}

/// Legacy CWD-relative defaults (`"."`, `"Assets/Imported"`, ...).
/// Tests only — production code must use
/// [`AssetStorageConfig::for_project_paths`] so storage paths are
/// anchored to the project root instead of wherever the process
/// happens to be launched from.
impl Default for AssetStorageConfig {
    fn default() -> Self {
        Self {
            project_root: PathBuf::from("."),
            imported_dir: PathBuf::from("Assets/Imported"),
            cache_dir: PathBuf::from("Assets/Cache"),
            max_cache_size: 0,
            importer_version: 1,
        }
    }
}

/// Asset file info for storage
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AssetFileInfo {
    pub asset_id: AssetId,
    pub asset_type: AssetType,
    pub file_path: PathBuf,
    pub hash: String,
    pub size: u64,
    pub created_at: SystemTime,
    pub modified_at: SystemTime,
}

/// Index of all stored assets.
///
/// `files` is the primary map (unique by asset id). The two derived
/// sub-indexes are multi-owner by nature:
/// - `by_type` lists every asset of a type (an asset belongs to
///   exactly one type, but a type has many assets);
/// - `by_hash` lists every asset with identical payload bytes
///   (content hashes are not unique).
///
/// Removal detaches only the removed id and drops a key when its last
/// owner leaves. `by_hash` accepts the legacy single-owner RON shape
/// (`"hash": "<id>"`) as well as the current multi-owner shape
/// (`"hash": ["<id>", ...]`).
#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct AssetIndex {
    pub files: HashMap<AssetId, AssetFileInfo>,
    pub by_type: HashMap<AssetType, Vec<AssetId>>,
    #[serde(default, deserialize_with = "deserialize_by_hash")]
    pub by_hash: HashMap<String, Vec<AssetId>>,
}

/// Deserialize `by_hash` from either the legacy single-owner mapping
/// (`hash -> AssetId`) or the current multi-owner mapping
/// (`hash -> [AssetId, ...]`). Existing index files stay readable.
fn deserialize_by_hash<'de, D>(deserializer: D) -> Result<HashMap<String, Vec<AssetId>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    /// One owner in either RON spelling: a serialized `AssetId`
    /// newtype (`("uuid")`) or the bare UUID string inside the legacy
    /// single-owner tuple. Accepting all three shapes (bare string /
    /// newtype / one-element sequence) keeps old and new index files
    /// readable across RON's generic-value deserialization.
    struct OwnerId(AssetId);

    impl<'de> Deserialize<'de> for OwnerId {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            struct OwnerIdVisitor;

            impl<'de> serde::de::Visitor<'de> for OwnerIdVisitor {
                type Value = OwnerId;

                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("an asset id")
                }

                fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
                where
                    E: serde::de::Error,
                {
                    AssetId::parse(value).map(OwnerId).map_err(E::custom)
                }

                fn visit_newtype_struct<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
                where
                    D: serde::Deserializer<'de>,
                {
                    uuid::Uuid::deserialize(deserializer).map(|uuid| OwnerId(AssetId(uuid)))
                }

                fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
                where
                    A: serde::de::SeqAccess<'de>,
                {
                    let value: String = seq
                        .next_element()?
                        .ok_or_else(|| <A::Error as serde::de::Error>::invalid_length(0, &self))?;
                    if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                        return Err(<A::Error as serde::de::Error>::invalid_length(2, &self));
                    }
                    AssetId::parse(&value)
                        .map(OwnerId)
                        .map_err(serde::de::Error::custom)
                }
            }

            deserializer.deserialize_any(OwnerIdVisitor)
        }
    }

    struct OwnerList(Vec<AssetId>);

    impl<'de> Deserialize<'de> for OwnerList {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            struct Visitor;

            impl<'de> serde::de::Visitor<'de> for Visitor {
                type Value = OwnerList;

                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("an asset id or a list of asset ids")
                }

                fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
                where
                    A: serde::de::SeqAccess<'de>,
                {
                    let mut ids = Vec::new();
                    while let Some(OwnerId(id)) = seq.next_element::<OwnerId>()? {
                        ids.push(id);
                    }
                    Ok(OwnerList(ids))
                }

                fn visit_newtype_struct<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
                where
                    D: serde::Deserializer<'de>,
                {
                    OwnerId::deserialize(deserializer).map(|OwnerId(id)| OwnerList(vec![id]))
                }

                fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
                where
                    E: serde::de::Error,
                {
                    AssetId::parse(value)
                        .map(|id| OwnerList(vec![id]))
                        .map_err(E::custom)
                }
            }

            deserializer.deserialize_any(Visitor)
        }
    }

    let raw = HashMap::<String, OwnerList>::deserialize(deserializer)?;
    Ok(raw
        .into_iter()
        .map(|(hash, owners)| {
            let mut ids = owners.0;
            ids.sort_by_key(|id| id.0.as_u128());
            ids.dedup();
            (hash, ids)
        })
        .collect())
}

impl AssetIndex {
    /// Whether the derived sub-indexes exactly describe `files`.
    ///
    /// Checks both directions, so duplicate entries, stale ids and
    /// wrong-type/wrong-hash mappings are all detected. Empty owner
    /// lists are also rejected: a key with no owners must not exist.
    /// Startup reconciliation rebuilds the index when this returns
    /// `false`.
    pub fn is_consistent(&self) -> bool {
        let mut type_owners: HashMap<AssetType, HashSet<AssetId>> = HashMap::new();
        for (asset_type, ids) in &self.by_type {
            if ids.is_empty() {
                return false;
            }
            let mut seen = HashSet::new();
            for id in ids {
                if !seen.insert(*id) {
                    return false;
                }
                let Some(info) = self.files.get(id) else {
                    return false;
                };
                if info.asset_type != *asset_type {
                    return false;
                }
            }
            type_owners.insert(*asset_type, seen);
        }
        for (id, info) in &self.files {
            if !type_owners
                .get(&info.asset_type)
                .is_some_and(|owners| owners.contains(id))
            {
                return false;
            }
        }

        let mut hash_owners: HashMap<&str, HashSet<AssetId>> = HashMap::new();
        for (hash, ids) in &self.by_hash {
            if ids.is_empty() {
                return false;
            }
            let mut seen = HashSet::new();
            for id in ids {
                if !seen.insert(*id) {
                    return false;
                }
                let Some(info) = self.files.get(id) else {
                    return false;
                };
                if info.hash != *hash {
                    return false;
                }
            }
            hash_owners.insert(hash.as_str(), seen);
        }
        for (id, info) in &self.files {
            if !hash_owners
                .get(info.hash.as_str())
                .is_some_and(|owners| owners.contains(id))
            {
                return false;
            }
        }
        true
    }

    /// Detach only `id` from every type list; drop type keys whose
    /// last owner left. Other owners are untouched.
    fn detach_type_owner(&mut self, id: AssetId) {
        self.by_type.retain(|_, ids| {
            ids.retain(|other| *other != id);
            !ids.is_empty()
        });
    }

    /// Detach only `id` from `hash`'s owner list; drop the hash key
    /// only when its last owner left.
    fn detach_hash_owner(&mut self, id: AssetId, hash: &str) {
        let mut empty = false;
        if let Some(owners) = self.by_hash.get_mut(hash) {
            owners.retain(|owner| *owner != id);
            empty = owners.is_empty();
        }
        if empty {
            self.by_hash.remove(hash);
        }
    }

    /// Add `id` to its type and hash owner lists. Callers must have
    /// detached any previous entries for `id` first so no duplicates
    /// can be introduced.
    fn attach_owner(&mut self, id: AssetId, asset_type: AssetType, hash: &str) {
        self.by_type.entry(asset_type).or_default().push(id);
        self.by_hash.entry(hash.to_string()).or_default().push(id);
    }
}

/// Name of the derived index file inside the storage cache directory.
const INDEX_FILE_NAME: &str = "asset_index.ron";

/// How the on-disk index was obtained when the storage was opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IndexLoadState {
    /// A valid `asset_index.ron` was read.
    Loaded,
    /// No index file existed (fresh project or deleted cache).
    Missing,
    /// The index file existed but could not be parsed. The original
    /// file was quarantined beside itself (when possible) and the
    /// in-memory index starts empty; the asset database is the source
    /// of truth and can rebuild it.
    RecoveredCorrupt { quarantine: Option<PathBuf> },
}

/// Result of rebuilding the derived index from the authoritative
/// asset list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexRebuildReport {
    /// Assets whose payload file existed and now have an index entry.
    pub indexed: usize,
    /// Assets whose payload file was absent (metadata-only records).
    pub missing_payloads: usize,
    /// Previous index entries dropped because their id is no longer
    /// part of the authoritative asset list.
    pub dropped_entries: usize,
}

/// Outcome of one orphan sweep (`AssetStorage::cleanup_orphans`).
#[derive(Clone, Debug, Default)]
pub struct CleanupReport {
    pub examined: usize,
    pub orphaned: usize,
    pub removed: usize,
    pub failed: usize,
    pub skipped: usize,
}

/// Compute hash of a file
pub fn compute_file_hash(path: &Path) -> io::Result<String> {
    use std::hash::{DefaultHasher, Hasher};
    let mut hasher = DefaultHasher::new();
    let content = fs::read(path)?;
    content.hash(&mut hasher);
    Ok(format!("{:x}", hasher.finish()))
}

/// Compute hash of bytes
pub fn compute_bytes_hash(bytes: &[u8]) -> String {
    use std::hash::{DefaultHasher, Hasher};
    let mut hasher = DefaultHasher::new();
    bytes.hash(&mut hasher);
    format!("{:x}", hasher.finish())
}

/// Checks whether `meta` represents a symbolic link or (on Windows) any
/// NTFS reparse point (`FILE_ATTRIBUTE_REPARSE_POINT`, including directory
/// junctions and mount points).
///
/// NOTE: `FileType::is_symlink()` alone returns `false` for Windows NTFS
/// directory junctions (`IO_REPARSE_TAG_MOUNT_POINT`). Checking
/// `FILE_ATTRIBUTE_REPARSE_POINT` (0x0400) closes that gap with zero
/// external dependencies.
pub(crate) fn is_reparse_or_symlink(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    false
}

/// Whether a regular file has more than one hard link. The engine
/// never creates hardlinks, so a multi-link managed leaf is treated
/// as foreign content that must not be trusted as a managed payload.
fn has_multiple_links(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        // `MetadataExt::number_of_links` is unstable
        // (`windows_by_handle`) on the pinned toolchain, and no
        // direct windows-sys dependency exists; hardlink-leaf
        // rejection is Unix-only for now (documented limitation).
        let _ = meta;
        false
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.nlink() > 1
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = meta;
        false
    }
}

/// Read a file opened without following a final-component symlink
/// or reparse point. On Windows the handle is opened with
/// `FILE_FLAG_OPEN_REPARSE_POINT` and re-classified from handle
/// metadata; the caller must still have run containment resolution
/// on the parent chain immediately beforehand (path-based APIs
/// cannot eliminate the residual TOCTOU window for directories).
fn read_file_no_follow(path: &Path) -> io::Result<Vec<u8>> {
    use std::io::Read;

    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        let mut file = fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)?;
        let meta = file.metadata()?;
        if is_reparse_or_symlink(&meta) || !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "managed storage file rejected: '{}' is a symlink or reparse point",
                    path.display()
                ),
            ));
        }
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Ok(bytes)
    }
    #[cfg(not(windows))]
    {
        fs::read(path)
    }
}

/// Returns `true` when `path` is purely relative (only `Normal` and
/// `CurDir` components — no `..`, no root dir, no Windows drive prefix).
fn is_safe_relative_path(path: &Path) -> bool {
    use std::path::Component;
    path.is_relative()
        && path
            .components()
            .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
}

/// Strip a Windows extended-length disk prefix (`\\?\C:\...` -> `C:\...`)
/// purely for containment comparisons between canonical and non-canonical
/// paths. On non-Windows platforms this returns `path` unchanged.
#[cfg(windows)]
pub(crate) fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    let raw = path.as_os_str().to_string_lossy();
    if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        path.to_path_buf()
    }
}

#[cfg(not(windows))]
pub(crate) fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    path.to_path_buf()
}

fn asset_type_dir_name(asset_type: AssetType) -> &'static str {
    match asset_type {
        AssetType::Mesh => "Meshes",
        AssetType::Material => "Materials",
        AssetType::Texture => "Textures",
        AssetType::Model => "Models",
        AssetType::Node => "Nodes",
        AssetType::Shader => "Shaders",
        AssetType::Scene => "Scenes",
        AssetType::Audio => "Audio",
        AssetType::Script => "Scripts",
        AssetType::Other => "Other",
    }
}

#[derive(Clone, Copy, Debug)]
enum ManagedRoot {
    Imported,
    Cache,
}

#[derive(Clone, Copy, Debug)]
enum ParentPolicy {
    RequireExisting,
    CreateMissing,
}

/// Extract relative `Component::Normal` segments of `dir` anchored under
/// `project_root` / `canonical_project_root`. Rejects absolute paths that
/// escape the project root as well as `..` or root/prefix components in
/// relative paths.
fn extract_managed_root_segments(
    dir: &Path,
    project_root: &Path,
    canonical_project_root: &Path,
    label: &str,
) -> io::Result<Vec<std::ffi::OsString>> {
    use std::path::Component;
    let rel: PathBuf = if dir.is_absolute() {
        dir.strip_prefix(canonical_project_root)
            .or_else(|_| dir.strip_prefix(project_root))
            .map(Path::to_path_buf)
            .or_else(|_| {
                let d = strip_windows_verbatim_prefix(dir);
                let c = strip_windows_verbatim_prefix(canonical_project_root);
                let r = strip_windows_verbatim_prefix(project_root);
                d.strip_prefix(&c)
                    .or_else(|_| d.strip_prefix(&r))
                    .map(Path::to_path_buf)
            })
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "managed {label} directory '{}' is outside project root '{}'",
                        dir.display(),
                        canonical_project_root.display()
                    ),
                )
            })?
    } else {
        dir.to_path_buf()
    };

    let mut segments = Vec::new();
    for component in rel.components() {
        match component {
            Component::Normal(name) => segments.push(name.to_os_string()),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "managed {label} directory '{}' contains disallowed path component",
                        dir.display()
                    ),
                ));
            }
        }
    }
    Ok(segments)
}

/// Load the derived index, distinguishing "missing" (normal fresh
/// state) from "corrupt" (explicit recovery: the file is preserved
/// and the caller can rebuild the index from the database). An
/// unreadable file that exists is propagated as an error — a
/// permission problem is not a corrupt index.
///
/// Legacy indexes may store relative `file_path` entries (written
/// when storage was CWD-relative). Safe relative entries (no `..` or
/// root/prefix components) are rebased against `config.project_root`
/// with a lexical join so they resolve inside the anchored project;
/// escaping relative entries are left unjoined and logged so startup
/// reconciliation rebuilds them from the database.
fn load_index(
    index_path: &Path,
    config: &AssetStorageConfig,
) -> io::Result<(AssetIndex, IndexLoadState)> {
    match fs::read_to_string(index_path) {
        Ok(content) => match ron::from_str::<AssetIndex>(&content) {
            Ok(mut index) => {
                for info in index.files.values_mut() {
                    if !info.file_path.as_os_str().is_empty() && info.file_path.is_relative() {
                        if is_safe_relative_path(&info.file_path) {
                            info.file_path = config.project_root.join(&info.file_path);
                        } else {
                            tracing::warn!(
                                asset_id = %info.asset_id,
                                path = %info.file_path.display(),
                                "ignoring unsafe relative file_path in asset index"
                            );
                        }
                    }
                }
                Ok((index, IndexLoadState::Loaded))
            }
            Err(error) => {
                let quarantine = quarantine_corrupt_file(index_path);
                tracing::warn!(
                    path = %index_path.display(),
                    error = %error,
                    quarantine = ?quarantine.as_ref().map(|path| path.display().to_string()),
                    "asset index is corrupt; preserving it and starting from an empty derived index (rebuilt from the asset database at startup)"
                );
                Ok((
                    AssetIndex::default(),
                    IndexLoadState::RecoveredCorrupt { quarantine },
                ))
            }
        },
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            Ok((AssetIndex::default(), IndexLoadState::Missing))
        }
        Err(error) => Err(error),
    }
}

/// Copy `src` to `dst` refusing to follow/truncate an existing
/// destination (exclusive creation) and re-checking that the source
/// is still a regular non-reparse file.
fn copy_to_new_file(src: &Path, dst: &Path) -> io::Result<u64> {
    use std::io::Read as _;
    let meta = fs::symlink_metadata(src)?;
    if is_reparse_or_symlink(&meta) || !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "refusing to copy non-regular or reparse-point source '{}'",
                src.display()
            ),
        ));
    }
    let mut reader = fs::File::open(src)?;
    let mut writer = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dst)?;
    let mut buf = [0u8; 8192];
    let mut total = 0u64;
    loop {
        let read = reader.read(&mut buf)?;
        if read == 0 {
            break;
        }
        use std::io::Write as _;
        writer.write_all(&buf[..read])?;
        total += read as u64;
    }
    Ok(total)
}

/// Preserve a corrupt index for diagnostics before it can be
/// overwritten by a rebuilt version. Rename is preferred; if the file
/// is locked, a copy keeps the evidence while the atomic replace later
/// overwrites the original path. Refuses to operate on symlinks or
/// reparse points.
fn quarantine_corrupt_file(path: &Path) -> Option<PathBuf> {
    let source_meta = fs::symlink_metadata(path).ok()?;
    if is_reparse_or_symlink(&source_meta) || !source_meta.is_file() {
        tracing::warn!(
            path = %path.display(),
            "refusing to quarantine asset index that is not a regular file"
        );
        return None;
    }
    let file_name = path.file_name()?.to_string_lossy().into_owned();
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let stamp = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let mut candidate = parent.join(format!("{file_name}.corrupt-{stamp}"));
    let mut suffix = 0u32;
    while fs::symlink_metadata(&candidate).is_ok() {
        suffix += 1;
        candidate = parent.join(format!("{file_name}.corrupt-{stamp}-{suffix}"));
    }

    match fs::rename(path, &candidate) {
        Ok(()) => Some(candidate),
        Err(rename_error) => match copy_to_new_file(path, &candidate) {
            Ok(_) => Some(candidate),
            Err(copy_error) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %rename_error,
                    copy_error = %copy_error,
                    "failed to preserve corrupt asset index before recovery"
                );
                None
            }
        },
    }
}

/// Asset storage manager
pub struct AssetStorage {
    config: AssetStorageConfig,
    canonical_project_root: PathBuf,
    imported_segments: Vec<std::ffi::OsString>,
    cache_segments: Vec<std::ffi::OsString>,
    index: AssetIndex,
    index_load_state: IndexLoadState,
    #[cfg(test)]
    fail_store_targets: HashSet<PathBuf>,
    #[cfg(test)]
    fail_index_save: std::sync::atomic::AtomicBool,
}

impl AssetStorage {
    /// Root used for resolving project-relative persisted paths.
    pub fn project_root(&self) -> &Path {
        &self.config.project_root
    }

    /// Unified managed-path resolution and containment gate.
    ///
    /// Walks every component strictly below `canonical_project_root`
    /// using `fs::symlink_metadata`, rejecting symbolic links and
    /// Windows NTFS reparse points (`FILE_ATTRIBUTE_REPARSE_POINT`,
    /// including directory junctions and mount points) with
    /// `PermissionDenied`. Missing parent directories are created one
    /// level at a time via `fs::create_dir` (never `create_dir_all`)
    /// only when `parent_policy` is `ParentPolicy::CreateMissing`.
    /// Never deletes suspicious junctions or symlinks.
    ///
    /// Residual limitation: because `std::fs` operations are
    /// path-based rather than handle-relative Win32 opens
    /// (`CreateFileW` + `FILE_FLAG_OPEN_REPARSE_POINT` /
    /// `NtCreateFile`), this defends completely against pre-existing
    /// reparse points and junctions, but does not eliminate TOCTOU
    /// races against a concurrent local writer swapping directories
    /// between validation and I/O.
    fn resolve_managed_path(
        &self,
        root: ManagedRoot,
        subpath: &[&str],
        leaf_is_dir: bool,
        parent_policy: ParentPolicy,
    ) -> io::Result<PathBuf> {
        let current_canonical_root = fs::canonicalize(&self.config.project_root).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "failed to re-canonicalize project root '{}': {e}",
                    self.config.project_root.display()
                ),
            )
        })?;
        if current_canonical_root != self.canonical_project_root {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "project root changed or redirected since AssetStorage was opened: '{}' != '{}'",
                    current_canonical_root.display(),
                    self.canonical_project_root.display()
                ),
            ));
        }

        let base_segments = match root {
            ManagedRoot::Imported => &self.imported_segments,
            ManagedRoot::Cache => &self.cache_segments,
        };
        let mut all_segments: Vec<std::ffi::OsString> =
            Vec::with_capacity(base_segments.len() + subpath.len());
        all_segments.extend(base_segments.iter().cloned());
        for raw in subpath {
            let p = Path::new(raw);
            let mut comps = p.components();
            match (comps.next(), comps.next()) {
                (Some(std::path::Component::Normal(name)), None) => {
                    all_segments.push(name.to_os_string());
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!("invalid managed storage path segment: '{raw}'"),
                    ));
                }
            }
        }

        let dir_count = if leaf_is_dir {
            all_segments.len()
        } else {
            all_segments.len().saturating_sub(1)
        };

        let mut current = self.canonical_project_root.clone();
        for seg in &all_segments[..dir_count] {
            current.push(seg);
            match fs::symlink_metadata(&current) {
                Ok(meta) => {
                    if is_reparse_or_symlink(&meta) {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            format!(
                                "managed storage path rejected: '{}' is a symlink or reparse point (project root '{}')",
                                current.display(),
                                self.canonical_project_root.display()
                            ),
                        ));
                    }
                    if !meta.is_dir() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "managed storage directory component '{}' is not a directory",
                                current.display()
                            ),
                        ));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => match parent_policy {
                    ParentPolicy::CreateMissing => {
                        match fs::create_dir(&current) {
                            Ok(()) => {}
                            // A competing creator won the race; fall
                            // through to the shared re-stat/classify
                            // below instead of leaking AlreadyExists.
                            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                            Err(e) => return Err(e),
                        }
                        let created_meta = fs::symlink_metadata(&current)?;
                        if is_reparse_or_symlink(&created_meta) || !created_meta.is_dir() {
                            return Err(io::Error::new(
                                io::ErrorKind::PermissionDenied,
                                format!(
                                    "created managed storage directory '{}' failed reparse/type check",
                                    current.display()
                                ),
                            ));
                        }
                    }
                    ParentPolicy::RequireExisting => return Err(e),
                },
                Err(e) => return Err(e),
            }
        }

        let canonical_dir = fs::canonicalize(&current)?;
        if canonical_dir
            .strip_prefix(&self.canonical_project_root)
            .is_err()
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "managed storage directory '{}' escapes project root '{}'",
                    current.display(),
                    self.canonical_project_root.display()
                ),
            ));
        }

        if !leaf_is_dir && let Some(leaf) = all_segments.last() {
            current.push(leaf);
            match fs::symlink_metadata(&current) {
                Ok(meta) => {
                    if is_reparse_or_symlink(&meta) {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            format!(
                                "managed storage file rejected: '{}' is a symlink or reparse point (project root '{}')",
                                current.display(),
                                self.canonical_project_root.display()
                            ),
                        ));
                    }
                    if !meta.is_file() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "managed storage target '{}' is not a regular file",
                                current.display()
                            ),
                        ));
                    }
                    if has_multiple_links(&meta) {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            format!(
                                "managed storage file rejected: '{}' is hard-linked from outside managed storage",
                                current.display()
                            ),
                        ));
                    }
                    let canonical_leaf = fs::canonicalize(&current)?;
                    if canonical_leaf
                        .strip_prefix(&self.canonical_project_root)
                        .is_err()
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            format!(
                                "managed storage file '{}' escapes project root '{}'",
                                current.display(),
                                self.canonical_project_root.display()
                            ),
                        ));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }

        Ok(current)
    }

    pub fn new(config: AssetStorageConfig) -> io::Result<Self> {
        let canonical_project_root = fs::canonicalize(&config.project_root)?;
        if !canonical_project_root.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "project root '{}' is not a directory",
                    config.project_root.display()
                ),
            ));
        }
        let imported_segments = extract_managed_root_segments(
            &config.imported_dir,
            &config.project_root,
            &canonical_project_root,
            "imported",
        )?;
        let cache_segments = extract_managed_root_segments(
            &config.cache_dir,
            &config.project_root,
            &canonical_project_root,
            "cache",
        )?;

        let mut storage = Self {
            config,
            canonical_project_root,
            imported_segments,
            cache_segments,
            index: AssetIndex::default(),
            index_load_state: IndexLoadState::Missing,
            #[cfg(test)]
            fail_store_targets: HashSet::new(),
            #[cfg(test)]
            fail_index_save: std::sync::atomic::AtomicBool::new(false),
        };

        // Validate and create managed root directories one component at a time.
        storage.resolve_managed_path(
            ManagedRoot::Imported,
            &[],
            true,
            ParentPolicy::CreateMissing,
        )?;
        storage.resolve_managed_path(ManagedRoot::Cache, &[], true, ParentPolicy::CreateMissing)?;

        let index_path = storage.resolve_managed_path(
            ManagedRoot::Cache,
            &[INDEX_FILE_NAME],
            false,
            ParentPolicy::RequireExisting,
        )?;
        let (index, index_load_state) = load_index(&index_path, &storage.config)?;
        storage.index = index;
        storage.index_load_state = index_load_state;

        Ok(storage)
    }

    /// Deterministic test-only failure injection: the next (and any
    /// subsequent) `store_asset` call for this target fails before
    /// touching the payload or the index. Used to exercise importer
    /// rollback at a specific sub-asset without relying on races or
    /// platform-specific permission failures.
    #[cfg(test)]
    pub(crate) fn fail_store_at(&mut self, asset_id: AssetId, asset_type: AssetType) {
        let path = self.get_asset_path(asset_id, asset_type);
        self.fail_store_targets.insert(path);
    }

    #[cfg(test)]
    pub(crate) fn clear_fail_store(&mut self) {
        self.fail_store_targets.clear();
    }

    /// Deterministic test-only failure injection: the next `save_index`
    /// call fails without touching the on-disk index, so rollback paths
    /// can be verified without deleting/corrupting a real index file.
    #[cfg(test)]
    pub(crate) fn fail_next_index_save(&self) {
        self.fail_index_save
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// Clone of the in-memory index for persistence with contained
    /// `file_path`s relativized against the project root (mirroring
    /// database saves). External absolute paths are preserved
    /// verbatim with a warning; they are never used for managed I/O
    /// (all operations derive paths from `(AssetId, AssetType)`),
    /// and startup reconciliation rebuilds mismatched entries.
    fn index_for_persistence(&self) -> AssetIndex {
        let mut index = self.index.clone();
        let canonical_stripped = strip_windows_verbatim_prefix(&self.canonical_project_root);
        let config_stripped = strip_windows_verbatim_prefix(&self.config.project_root);
        for info in index.files.values_mut() {
            if info.file_path.as_os_str().is_empty() || info.file_path.is_relative() {
                continue;
            }
            let stripped = strip_windows_verbatim_prefix(&info.file_path);
            let relative = [&canonical_stripped, &config_stripped]
                .iter()
                .find_map(|root| stripped.strip_prefix(root).ok())
                .or_else(|| {
                    info.file_path
                        .strip_prefix(&self.canonical_project_root)
                        .ok()
                        .or_else(|| info.file_path.strip_prefix(&self.config.project_root).ok())
                })
                .filter(|rel| is_safe_relative_path(rel));
            match relative {
                Some(rel) => info.file_path = rel.to_path_buf(),
                None => {
                    tracing::warn!(
                        asset_id = %info.asset_id,
                        file_path = %info.file_path.display(),
                        "preserving external asset index file_path verbatim on save; it is not used for managed storage I/O"
                    );
                }
            }
        }
        index
    }

    /// Save the index to disk. The write is atomic: a fully
    /// serialized payload is published beside the target and swapped
    /// in, so a failure or crash can never leave a partially written
    /// index and never destroys the previous valid file.
    pub fn save_index(&self) -> io::Result<()> {
        #[cfg(test)]
        if self
            .fail_index_save
            .swap(false, std::sync::atomic::Ordering::SeqCst)
        {
            return Err(io::Error::other("injected asset index save failure"));
        }
        // Serialize before resolving so the validated-parent ->
        // write window stays as small as this path-based API allows.
        let content = ron::to_string(&self.index_for_persistence())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let index_path = self.resolve_managed_path(
            ManagedRoot::Cache,
            &[INDEX_FILE_NAME],
            false,
            ParentPolicy::CreateMissing,
        )?;
        atomic_file::atomic_write_checked_parent(&index_path, content.as_bytes())
    }

    /// How the index was obtained when this storage was opened.
    pub fn index_load_state(&self) -> &IndexLoadState {
        &self.index_load_state
    }

    /// Iterate over the index entries currently known in memory.
    pub fn indexed_assets(&self) -> impl Iterator<Item = (AssetId, &AssetFileInfo)> {
        self.index.files.iter().map(|(id, info)| (*id, info))
    }

    /// Rebuild the derived index from the authoritative asset list
    /// (`(id, type)` pairs, normally the asset database registry).
    ///
    /// Entries are created only for assets whose payload file exists
    /// at the managed storage path; missing payloads are reported and
    /// do not fail the rebuild. Previous index entries for ids outside
    /// `assets` are dropped from the index but their payload files are
    /// never touched (file deletion is the orphan sweep's job).
    /// The rebuilt index is saved atomically before returning success.
    pub fn rebuild_index<I>(&mut self, assets: I) -> io::Result<IndexRebuildReport>
    where
        I: IntoIterator<Item = (AssetId, AssetType)>,
    {
        let previous = std::mem::take(&mut self.index);
        let mut report = IndexRebuildReport::default();
        let mut indexed_ids: std::collections::HashSet<AssetId> = std::collections::HashSet::new();

        for (asset_id, asset_type) in assets {
            if indexed_ids.contains(&asset_id) {
                continue;
            }
            let type_name = asset_type_dir_name(asset_type);
            let file_name = format!("{asset_id}.asset");
            let path = match self.resolve_managed_path(
                ManagedRoot::Imported,
                &[type_name, &file_name],
                false,
                ParentPolicy::RequireExisting,
            ) {
                Ok(path) => path,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    report.missing_payloads += 1;
                    continue;
                }
                Err(error) => {
                    report.missing_payloads += 1;
                    tracing::warn!(
                        asset_id = %asset_id,
                        asset_type = ?asset_type,
                        error = %error,
                        "refusing unsafe managed path while rebuilding asset index"
                    );
                    continue;
                }
            };
            let bytes = match read_file_no_follow(&path) {
                Ok(bytes) => bytes,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    report.missing_payloads += 1;
                    continue;
                }
                Err(error) => {
                    report.missing_payloads += 1;
                    tracing::warn!(
                        path = %path.display(),
                        error = %error,
                        "failed to read payload while rebuilding asset index"
                    );
                    continue;
                }
            };
            let now = SystemTime::now();
            let created_at = previous
                .files
                .get(&asset_id)
                .map(|info| info.created_at)
                .unwrap_or(now);
            let modified_at = fs::metadata(&path)
                .and_then(|metadata| metadata.modified())
                .unwrap_or(now);
            let hash = compute_bytes_hash(&bytes);
            let size = bytes.len() as u64;

            // Persist the same logical representation `store_asset`
            // writes so reconcile comparisons stay stable across
            // store/rebuild/load cycles (the resolved path above is
            // still what was actually read and hashed).
            let logical_path = self.get_asset_path(asset_id, asset_type);
            self.index.files.insert(
                asset_id,
                AssetFileInfo {
                    asset_id,
                    asset_type,
                    file_path: logical_path,
                    hash: hash.clone(),
                    size,
                    created_at,
                    modified_at,
                },
            );
            self.index.attach_owner(asset_id, asset_type, hash.as_str());
            indexed_ids.insert(asset_id);
        }

        report.indexed = indexed_ids.len();
        report.dropped_entries = previous
            .files
            .keys()
            .filter(|id| !indexed_ids.contains(id))
            .count();

        if let Err(error) = self.save_index() {
            // The atomic write left the previous on-disk index intact;
            // restore the complete previous in-memory index instead of
            // exposing a partially updated rebuild.
            self.index = previous;
            return Err(error);
        }
        self.index_load_state = IndexLoadState::Loaded;
        Ok(report)
    }

    /// Get the storage path for an asset type.
    ///
    /// Logical/metadata path only: this getter performs no
    /// containment validation. Never use it for filesystem I/O —
    /// go through `store_asset`/`load_asset`/`remove_asset`/
    /// `verify_asset`, which resolve and validate the managed path.
    pub fn get_type_dir(&self, asset_type: AssetType) -> PathBuf {
        self.config
            .imported_dir
            .join(asset_type_dir_name(asset_type))
    }

    /// Get the full path for an asset file.
    ///
    /// Logical/metadata path only: this getter performs no
    /// containment validation. Never use it for filesystem I/O —
    /// go through `store_asset`/`load_asset`/`remove_asset`/
    /// `verify_asset`, which resolve and validate the managed path.
    pub fn get_asset_path(&self, asset_id: AssetId, asset_type: AssetType) -> PathBuf {
        let type_dir = self.get_type_dir(asset_type);
        type_dir.join(format!("{}.asset", asset_id))
    }

    /// Store asset data to disk.
    ///
    /// Ordering and rollback:
    /// 1. the previous payload (if any) is kept in memory;
    /// 2. the new payload is published atomically via
    ///    [`atomic_file::atomic_write`];
    /// 3. the index is updated and saved atomically.
    ///
    /// If the index save fails, both the in-memory index and the
    /// on-disk payload are restored to their previous state, so a
    /// failed registration cannot leave a new payload referenced by
    /// an old index (or vice versa). A payload-restore failure is
    /// reported together with the original error.
    pub fn store_asset(
        &mut self,
        asset_id: AssetId,
        asset_type: AssetType,
        data: &[u8],
    ) -> io::Result<()> {
        let type_name = asset_type_dir_name(asset_type);
        let file_name = format!("{asset_id}.asset");
        let logical_asset_path = self.get_asset_path(asset_id, asset_type);
        #[cfg(test)]
        if self.fail_store_targets.contains(&logical_asset_path) {
            return Err(io::Error::other("injected asset storage failure"));
        }
        let asset_path = self.resolve_managed_path(
            ManagedRoot::Imported,
            &[type_name, &file_name],
            false,
            ParentPolicy::CreateMissing,
        )?;
        let hash = compute_bytes_hash(data);
        let size = data.len() as u64;
        let now = SystemTime::now();
        let created_at = self
            .index
            .files
            .get(&asset_id)
            .map(|f| f.created_at)
            .unwrap_or(now);

        let previous_payload = match read_file_no_follow(&asset_path) {
            Ok(bytes) => Some(bytes),
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };

        // Atomic publish: write beside the final path, then replace it.
        // On any failure the temp file is removed and the index is untouched.
        atomic_file::atomic_write_checked_parent(&asset_path, data)?;

        let previous_index = self.index.clone();

        // Replace (never duplicate) this id's index entries. Only this
        // id is detached from the hash and type owner lists; other
        // assets with identical content or the same type keep their
        // mappings.
        if let Some(old) = self.index.files.get(&asset_id) {
            let old_hash = old.hash.clone();
            self.index.detach_hash_owner(asset_id, &old_hash);
        }
        self.index.detach_type_owner(asset_id);

        // Update index
        let file_info = AssetFileInfo {
            asset_id,
            asset_type,
            file_path: logical_asset_path,
            hash: hash.clone(),
            size,
            created_at,
            modified_at: now,
        };

        self.index.files.insert(asset_id, file_info.clone());
        self.index.attach_owner(asset_id, asset_type, hash.as_str());

        // Save index
        if let Err(error) = self.save_index() {
            self.index = previous_index;
            // Re-resolve at point of use: the path validated before
            // the index save must not be trusted across the save.
            let restore = match previous_payload {
                Some(bytes) => self
                    .resolve_managed_path(
                        ManagedRoot::Imported,
                        &[type_name, &file_name],
                        false,
                        ParentPolicy::CreateMissing,
                    )
                    .and_then(|fresh| atomic_file::atomic_write_checked_parent(&fresh, &bytes)),
                None => match self.resolve_managed_path(
                    ManagedRoot::Imported,
                    &[type_name, &file_name],
                    false,
                    ParentPolicy::RequireExisting,
                ) {
                    Ok(fresh) => match fs::remove_file(&fresh) {
                        Ok(()) => Ok(()),
                        Err(remove_error) if remove_error.kind() == io::ErrorKind::NotFound => {
                            Ok(())
                        }
                        Err(remove_error) => Err(remove_error),
                    },
                    Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
                    Err(e) => Err(e),
                },
            };
            if let Err(restore_error) = restore {
                tracing::error!(
                    asset_id = %asset_id,
                    path = %asset_path.display(),
                    error = %error,
                    restore_error = %restore_error,
                    "asset index save failed and the previous payload could not be restored"
                );
                return Err(io::Error::new(
                    error.kind(),
                    format!(
                        "failed to save asset index ({error}); previous payload restore also failed ({restore_error})"
                    ),
                ));
            }
            return Err(error);
        }

        Ok(())
    }

    /// Load asset data from disk
    pub fn load_asset(&self, asset_id: AssetId, asset_type: AssetType) -> io::Result<Vec<u8>> {
        let type_name = asset_type_dir_name(asset_type);
        let file_name = format!("{asset_id}.asset");
        let asset_path = self.resolve_managed_path(
            ManagedRoot::Imported,
            &[type_name, &file_name],
            false,
            ParentPolicy::RequireExisting,
        )?;
        read_file_no_follow(&asset_path)
    }

    /// Check if asset exists in storage
    pub fn has_asset(&self, asset_id: AssetId) -> bool {
        self.index.files.contains_key(&asset_id)
    }

    /// Get asset file info
    pub fn get_file_info(&self, asset_id: AssetId) -> Option<&AssetFileInfo> {
        self.index.files.get(&asset_id)
    }

    /// Remove asset from storage.
    ///
    /// Ownership-safe and transactional with respect to the index:
    /// - only this id is detached from `files`, `by_type` and
    ///   `by_hash`; hash owners with identical content and other type
    ///   entries are preserved;
    /// - the index is saved atomically before the payload file is
    ///   deleted; a save failure restores the in-memory index and
    ///   leaves the payload untouched;
    /// - if the payload deletion itself fails after the index commit,
    ///   the error is reported and the now-orphaned file is left for
    ///   the orphan sweep (`cleanup_orphans`).
    ///
    /// Removing an unknown id returns `Ok(false)` and mutates nothing.
    pub fn remove_asset(&mut self, asset_id: AssetId) -> io::Result<bool> {
        let Some(file_info) = self.index.files.get(&asset_id).cloned() else {
            return Ok(false);
        };
        // Validate containment and reparse-point safety BEFORE mutating
        // or committing the index. A missing file/dir is fine (already
        // absent), whereas PermissionDenied / InvalidData aborts cleanly
        // with both the index and the filesystem untouched.
        let type_name = asset_type_dir_name(file_info.asset_type);
        let file_name = format!("{asset_id}.asset");
        let managed_path = match self.resolve_managed_path(
            ManagedRoot::Imported,
            &[type_name, &file_name],
            false,
            ParentPolicy::RequireExisting,
        ) {
            Ok(path) => Some(path),
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };

        let previous_index = self.index.clone();

        self.index.files.remove(&asset_id);
        // Purge only this id from the derived owner lists (the helpers
        // clean up keys that lose their last owner).
        self.index.detach_type_owner(asset_id);
        self.index.detach_hash_owner(asset_id, &file_info.hash);

        // Save index first: on failure nothing on disk or in memory
        // has changed and the payload is still present.
        if let Err(error) = self.save_index() {
            self.index = previous_index;
            return Err(error);
        }

        // Delete only the managed path derived from id/type, and
        // re-resolve it immediately before deletion: the path
        // validated before the index save is not trusted across the
        // save. Never trust a persisted index path for a destructive
        // operation. A reparse point swapped in during the save
        // aborts the deletion (fail-closed); the payload is then
        // left for the orphan sweep to classify again.
        if managed_path.is_some() {
            match self.resolve_managed_path(
                ManagedRoot::Imported,
                &[type_name, &file_name],
                false,
                ParentPolicy::RequireExisting,
            ) {
                Ok(fresh_path) => match fs::remove_file(&fresh_path) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error),
                },
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }

        Ok(true)
    }

    /// Get all assets of a type
    pub fn get_assets_by_type(&self, asset_type: AssetType) -> Vec<AssetId> {
        self.index
            .by_type
            .get(&asset_type)
            .cloned()
            .unwrap_or_default()
    }

    /// Find the single asset with `hash`.
    ///
    /// Content hashes are not unique: multiple assets may hold
    /// identical payload bytes. Returns `Some` only when exactly one
    /// owner exists; ambiguity yields `None` (use
    /// [`Self::find_all_by_hash`] to list every owner).
    pub fn find_by_hash(&self, hash: &str) -> Option<AssetId> {
        match self.index.by_hash.get(hash).map(Vec::as_slice) {
            Some([id]) => Some(*id),
            _ => None,
        }
    }

    /// Every asset whose payload has `hash`, sorted by id.
    pub fn find_all_by_hash(&self, hash: &str) -> Vec<AssetId> {
        let mut ids = self.index.by_hash.get(hash).cloned().unwrap_or_default();
        ids.sort_by_key(|id| id.0.as_u128());
        ids
    }

    /// Whether the derived index is structurally consistent with the
    /// authoritative `files` map (see [`AssetIndex::is_consistent`]).
    pub(crate) fn index_is_consistent(&self) -> bool {
        self.index.is_consistent()
    }

    /// Get total storage size
    pub fn total_size(&self) -> u64 {
        self.index.files.values().map(|f| f.size).sum()
    }

    /// Get storage config
    pub fn config(&self) -> &AssetStorageConfig {
        &self.config
    }

    /// Verify asset integrity by checking hash
    pub fn verify_asset(&self, asset_id: AssetId) -> io::Result<bool> {
        if let Some(file_info) = self.index.files.get(&asset_id) {
            let type_name = asset_type_dir_name(file_info.asset_type);
            let file_name = format!("{asset_id}.asset");
            let asset_path = self.resolve_managed_path(
                ManagedRoot::Imported,
                &[type_name, &file_name],
                false,
                ParentPolicy::RequireExisting,
            )?;
            let data = read_file_no_follow(&asset_path)?;
            let hash = compute_bytes_hash(&data);
            Ok(hash == file_info.hash)
        } else {
            Ok(false)
        }
    }

    /// Sweep the managed storage directories for orphaned payload
    /// files and prune index entries for non-live ids.
    ///
    /// A file is an orphan candidate only when its name is exactly
    /// `<uuid>.asset`, its id is not in `live_ids`, and its canonical
    /// path stays inside the canonical imported root (symlink escapes
    /// are skipped, never followed/deleted). Unknown names (including
    /// `.tmp` publish temporaries) and directory entries are skipped
    /// and left intact. Index entries for live ids are always kept,
    /// even when their payload file is missing — a missing payload is
    /// not an orphan. The index is saved once at the end if it changed.
    /// Idempotent: a second run with the same live set removes nothing.
    /// If the imported root cannot be canonicalized there is nothing
    /// managed to scan and a default (all-zero) report is returned.
    pub fn cleanup_orphans(
        &mut self,
        live_ids: &std::collections::HashSet<AssetId>,
    ) -> CleanupReport {
        let mut report = CleanupReport::default();
        let canonical_root = match self.resolve_managed_path(
            ManagedRoot::Imported,
            &[],
            true,
            ParentPolicy::RequireExisting,
        ) {
            Ok(path) => path,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return report,
            Err(e) => {
                report.failed += 1;
                tracing::warn!(
                    error = %e,
                    "refusing to run orphan sweep: imported root failed containment check"
                );
                return report;
            }
        };
        let mut deleted_ids: std::collections::HashSet<AssetId> = std::collections::HashSet::new();

        const TYPE_DIRS: [AssetType; 10] = [
            AssetType::Mesh,
            AssetType::Material,
            AssetType::Texture,
            AssetType::Model,
            AssetType::Node,
            AssetType::Shader,
            AssetType::Scene,
            AssetType::Audio,
            AssetType::Script,
            AssetType::Other,
        ];
        for asset_type in TYPE_DIRS {
            let type_name = asset_type_dir_name(asset_type);
            let dir = match self.resolve_managed_path(
                ManagedRoot::Imported,
                &[type_name],
                true,
                ParentPolicy::RequireExisting,
            ) {
                Ok(dir) => dir,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => {
                    report.failed += 1;
                    tracing::warn!(
                        asset_type = ?asset_type,
                        error = %e,
                        "skipping asset type directory that failed containment check during orphan sweep"
                    );
                    continue;
                }
            };
            let read_dir = match fs::read_dir(&dir) {
                Ok(read_dir) => read_dir,
                Err(e) => {
                    report.failed += 1;
                    tracing::warn!(
                        path = %dir.display(),
                        error = %e,
                        "failed to read asset type directory during orphan sweep"
                    );
                    continue;
                }
            };
            for entry in read_dir {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(e) => {
                        report.failed += 1;
                        tracing::warn!(
                            path = %dir.display(),
                            error = %e,
                            "failed to read entry during orphan sweep"
                        );
                        continue;
                    }
                };
                let path = entry.path();
                let meta = match fs::symlink_metadata(&path) {
                    Ok(meta) => meta,
                    Err(e) => {
                        report.failed += 1;
                        tracing::warn!(
                            path = %path.display(),
                            error = %e,
                            "failed to stat entry during orphan sweep"
                        );
                        continue;
                    }
                };
                if is_reparse_or_symlink(&meta) {
                    report.skipped += 1;
                    tracing::warn!(
                        path = %path.display(),
                        "skipping symlink or reparse point during orphan sweep"
                    );
                    continue;
                }
                if meta.is_dir() || !meta.is_file() {
                    report.skipped += 1;
                    continue;
                }
                report.examined += 1;
                let parsed: Option<AssetId> = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .and_then(|name| name.strip_suffix(".asset"))
                    .and_then(|stem| AssetId::parse(stem).ok());
                let Some(id) = parsed else {
                    report.skipped += 1;
                    continue;
                };
                if live_ids.contains(&id) {
                    continue;
                }
                let canonical = match fs::canonicalize(&path) {
                    Ok(path) => path,
                    Err(e) => {
                        // Cannot prove containment (e.g. broken
                        // symlink): never delete what cannot be proven.
                        report.skipped += 1;
                        tracing::warn!(
                            path = %path.display(),
                            error = %e,
                            "skipping orphan candidate whose canonical path could not be resolved"
                        );
                        continue;
                    }
                };
                if canonical.strip_prefix(&canonical_root).is_err() {
                    report.skipped += 1;
                    continue;
                }
                // Re-resolve through the containment gate at point
                // of use instead of deleting the scanned entry path.
                let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                    report.skipped += 1;
                    continue;
                };
                let fresh_path = match self.resolve_managed_path(
                    ManagedRoot::Imported,
                    &[type_name, file_name],
                    false,
                    ParentPolicy::RequireExisting,
                ) {
                    Ok(fresh) => fresh,
                    Err(e) => {
                        report.skipped += 1;
                        tracing::warn!(
                            path = %path.display(),
                            error = %e,
                            "skipping orphan deletion that failed containment re-check during orphan sweep"
                        );
                        continue;
                    }
                };
                match fs::remove_file(&fresh_path) {
                    Ok(()) => {
                        report.removed += 1;
                        report.orphaned += 1;
                        deleted_ids.insert(id);
                    }
                    Err(e) => {
                        report.failed += 1;
                        tracing::warn!(
                            path = %path.display(),
                            error = %e,
                            "failed to remove orphaned asset file"
                        );
                    }
                }
            }
        }

        // Index hygiene in the same pass: prune entries for non-live
        // ids only. An entry whose file was just deleted above was
        // already counted; an entry whose file is already missing
        // counts as one removed orphan here (previous missing-file
        // prune behaviour). Entries for live ids with missing files
        // are kept untouched.
        let non_live: Vec<AssetId> = self
            .index
            .files
            .keys()
            .filter(|id| !live_ids.contains(id))
            .copied()
            .collect();
        let mut index_mutated = false;
        let previous_index = self.index.clone();
        for id in non_live {
            let Some(file_info) = self.index.files.remove(&id) else {
                continue;
            };
            index_mutated = true;
            self.index.detach_type_owner(id);
            self.index.detach_hash_owner(id, &file_info.hash);
            if deleted_ids.contains(&id) {
                // Already counted with the file deletion above.
            } else {
                let type_name = asset_type_dir_name(file_info.asset_type);
                let file_name = format!("{id}.asset");
                let managed_missing = match self.resolve_managed_path(
                    ManagedRoot::Imported,
                    &[type_name, &file_name],
                    false,
                    ParentPolicy::RequireExisting,
                ) {
                    Ok(path) => !path.exists(),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => true,
                    Err(_) => false,
                };
                if managed_missing {
                    report.orphaned += 1;
                    report.removed += 1;
                }
            }
            // Otherwise the file is present but was not deleted
            // (removal failed, escape skipped, or outside the scanned
            // type dirs): prune the index entry without counting it
            // as removed.
        }
        if index_mutated && let Err(e) = self.save_index() {
            // Never leave memory diverged from the atomically
            // preserved on-disk index on a failed sweep save.
            self.index = previous_index;
            report.failed += 1;
            tracing::warn!(
                error = %e,
                "failed to save asset index after orphan sweep"
            );
        }
        report
    }
}

/// Cache entry for loaded asset data
#[derive(Clone, Debug)]
pub struct CacheEntry {
    pub asset_id: AssetId,
    pub data: Vec<u8>,
    pub last_accessed: SystemTime,
    pub access_count: u64,
}

/// In-memory cache for frequently accessed assets
pub struct AssetCache {
    entries: HashMap<AssetId, CacheEntry>,
    max_size: u64,
    current_size: u64,
}

impl AssetCache {
    pub fn new(max_size: u64) -> Self {
        Self {
            entries: HashMap::new(),
            max_size,
            current_size: 0,
        }
    }

    pub fn get(&mut self, asset_id: AssetId) -> Option<&[u8]> {
        if let Some(entry) = self.entries.get_mut(&asset_id) {
            entry.last_accessed = SystemTime::now();
            entry.access_count += 1;
            Some(&entry.data)
        } else {
            None
        }
    }

    pub fn peek(&self, asset_id: AssetId) -> Option<&[u8]> {
        self.entries.get(&asset_id).map(|e| e.data.as_slice())
    }

    pub fn insert(&mut self, asset_id: AssetId, data: Vec<u8>) {
        let size = data.len() as u64;

        if self.max_size > 0 && size > self.max_size {
            // Single entry larger than max cache size, don't cache
            return;
        }

        // Overwrite accounting: subtract the replaced entry's size first so
        // `current_size` stays the sum of the stored entries.
        if let Some(old) = self.entries.remove(&asset_id) {
            self.current_size = self.current_size.saturating_sub(old.data.len() as u64);
        }

        // Evict if needed
        while self.current_size + size > self.max_size
            && self.max_size > 0
            && !self.entries.is_empty()
        {
            self.evict_lru();
        }

        let entry = CacheEntry {
            asset_id,
            data,
            last_accessed: SystemTime::now(),
            access_count: 1,
        };
        self.current_size += size;
        self.entries.insert(asset_id, entry);
    }

    pub fn remove(&mut self, asset_id: AssetId) -> Option<Vec<u8>> {
        if let Some(entry) = self.entries.remove(&asset_id) {
            self.current_size -= entry.data.len() as u64;
            Some(entry.data)
        } else {
            None
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.current_size = 0;
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn current_size(&self) -> u64 {
        self.current_size
    }

    fn evict_lru(&mut self) {
        if let Some((lru_id, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_accessed) {
            let lru_id = *lru_id;
            self.remove(lru_id);
        }
    }

    pub fn contains(&self, asset_id: AssetId) -> bool {
        self.entries.contains_key(&asset_id)
    }
}

impl fmt::Debug for AssetCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AssetCache")
            .field("entries", &self.entries.len())
            .field("current_size", &self.current_size)
            .field("max_size", &self.max_size)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn asset_storage_basic() {
        let temp = TempDir::new().unwrap();
        let config = AssetStorageConfig {
            project_root: temp.path().to_path_buf(),
            imported_dir: temp.path().join("Assets/Imported"),
            cache_dir: temp.path().join("Assets/Cache"),
            max_cache_size: 0,
            importer_version: 1,
        };

        let mut storage = AssetStorage::new(config).unwrap();
        let id = AssetId::new();
        let data = b"test asset data";

        storage.store_asset(id, AssetType::Mesh, data).unwrap();
        assert!(storage.has_asset(id));

        let loaded = storage.load_asset(id, AssetType::Mesh).unwrap();
        assert_eq!(loaded, data);

        storage.remove_asset(id).unwrap();
        assert!(!storage.has_asset(id));
    }

    #[test]
    fn asset_storage_deduplication() {
        let temp = TempDir::new().unwrap();
        let config = AssetStorageConfig {
            project_root: temp.path().to_path_buf(),
            imported_dir: temp.path().join("Assets/Imported"),
            cache_dir: temp.path().join("Assets/Cache"),
            max_cache_size: 0,
            importer_version: 1,
        };

        let mut storage = AssetStorage::new(config).unwrap();
        let id1 = AssetId::new();
        let data = b"same data";

        storage.store_asset(id1, AssetType::Mesh, data).unwrap();
        let hash = compute_bytes_hash(data);
        assert_eq!(storage.find_by_hash(&hash), Some(id1));

        // Store same data with different ID - should find existing
        let existing = storage.find_by_hash(&hash);
        assert_eq!(existing, Some(id1));
    }

    #[test]
    fn asset_cache_lru() {
        let mut cache = AssetCache::new(100); // 100 bytes max
        let id1 = AssetId::new();
        let id2 = AssetId::new();
        let id3 = AssetId::new();

        cache.insert(id1, vec![1u8; 40]);
        cache.insert(id2, vec![2u8; 40]);
        cache.insert(id3, vec![3u8; 40]); // Should evict id1

        assert!(!cache.contains(id1)); // Evicted
        assert!(cache.contains(id2));
        assert!(cache.contains(id3));
    }

    fn test_storage(temp: &TempDir) -> AssetStorage {
        let config = AssetStorageConfig {
            project_root: temp.path().to_path_buf(),
            imported_dir: temp.path().join("Assets/Imported"),
            cache_dir: temp.path().join("Assets/Cache"),
            max_cache_size: 0,
            importer_version: 1,
        };
        AssetStorage::new(config).unwrap()
    }

    #[test]
    fn store_asset_overwrite_dedups_by_type_and_hash() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let id = AssetId::new();

        storage.store_asset(id, AssetType::Mesh, b"first").unwrap();
        let first_hash = compute_bytes_hash(b"first");
        storage
            .store_asset(id, AssetType::Mesh, b"second-longer")
            .unwrap();
        let second_hash = compute_bytes_hash(b"second-longer");

        // by_type holds the id exactly once; files map has one entry.
        assert_eq!(storage.get_assets_by_type(AssetType::Mesh), vec![id]);
        assert_eq!(storage.total_size(), b"second-longer".len() as u64);

        // Latest bytes win; stale hash no longer resolves to this id.
        assert_eq!(
            storage.load_asset(id, AssetType::Mesh).unwrap(),
            b"second-longer"
        );
        assert_eq!(storage.find_by_hash(&second_hash), Some(id));
        assert_ne!(storage.find_by_hash(&first_hash), Some(id));
    }

    #[test]
    fn store_asset_atomic_publish_leaves_no_tmp() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let id = AssetId::new();

        storage.store_asset(id, AssetType::Mesh, b"v1").unwrap();
        storage.store_asset(id, AssetType::Mesh, b"v2").unwrap();

        let final_path = storage.get_asset_path(id, AssetType::Mesh);
        let mut tmp_os = final_path.clone().into_os_string();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);
        assert!(!tmp_path.exists(), "no .tmp file may remain after publish");
        assert_eq!(fs::read(&final_path).unwrap(), b"v2");

        // No .tmp entries anywhere under the type directory.
        let type_dir = storage.get_type_dir(AssetType::Mesh);
        for entry in fs::read_dir(&type_dir).unwrap() {
            let path = entry.unwrap().path();
            assert!(
                !path.to_string_lossy().to_string().ends_with(".tmp"),
                "leftover temp file: {}",
                path.display()
            );
        }
    }

    #[test]
    fn store_asset_failure_leaves_no_final_file_or_index_entry() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let id = AssetId::new();

        // Deterministic failure at the atomic-publish step: the store
        // fails before any payload or index entry is published.
        storage.fail_store_at(id, AssetType::Mesh);

        assert!(storage.store_asset(id, AssetType::Mesh, b"data").is_err());
        assert!(!storage.has_asset(id));
        assert!(storage.get_assets_by_type(AssetType::Mesh).is_empty());
        assert!(!storage.get_asset_path(id, AssetType::Mesh).exists());
        assert_eq!(storage.total_size(), 0);
        assert_eq!(storage.find_by_hash(&compute_bytes_hash(b"data")), None);
    }

    #[test]
    fn asset_cache_overwrite_accounting() {
        let mut cache = AssetCache::new(100);
        let id = AssetId::new();

        cache.insert(id, vec![1u8; 40]);
        assert_eq!(cache.current_size(), 40);

        cache.insert(id, vec![2u8; 30]);
        assert_eq!(cache.current_size(), 30);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.peek(id).unwrap().len(), 30);
    }

    // --- RE-005 P5.2.3: orphan sweep --------------------------------

    fn live_set(ids: &[AssetId]) -> std::collections::HashSet<AssetId> {
        ids.iter().copied().collect()
    }

    #[test]
    fn cleanup_orphans_sweep_is_idempotent() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let live = AssetId::new();
        let orphan = AssetId::new();
        storage.store_asset(live, AssetType::Mesh, b"live").unwrap();
        storage
            .store_asset(orphan, AssetType::Mesh, b"orphan")
            .unwrap();
        // An unindexed orphan file with no index entry at all.
        let type_dir = storage.get_type_dir(AssetType::Mesh);
        let unindexed_id = AssetId::new();
        let unindexed_path = type_dir.join(format!("{unindexed_id}.asset"));
        fs::write(&unindexed_path, b"unindexed").unwrap();

        let first = storage.cleanup_orphans(&live_set(&[live]));
        assert_eq!(first.removed, 2, "indexed + unindexed orphans: {first:?}");
        assert_eq!(first.orphaned, 2, "{first:?}");
        assert_eq!(first.examined, 3, "{first:?}");
        assert_eq!(first.failed, 0, "{first:?}");
        assert!(!storage.get_asset_path(orphan, AssetType::Mesh).exists());
        assert!(!unindexed_path.exists());
        assert!(storage.load_asset(live, AssetType::Mesh).is_ok());

        let second = storage.cleanup_orphans(&live_set(&[live]));
        assert_eq!(
            second.removed, 0,
            "second sweep must find nothing: {second:?}"
        );
        assert_eq!(second.orphaned, 0, "{second:?}");
        assert_eq!(second.failed, 0, "{second:?}");
        assert!(storage.load_asset(live, AssetType::Mesh).is_ok());
    }

    #[test]
    fn cleanup_orphans_removes_file_without_index_entry() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let live = AssetId::new();
        storage.store_asset(live, AssetType::Mesh, b"live").unwrap();

        let type_dir = storage.get_type_dir(AssetType::Mesh);
        let orphan_id = AssetId::new();
        let orphan_path = type_dir.join(format!("{orphan_id}.asset"));
        fs::write(&orphan_path, b"orphan without db record").unwrap();
        assert!(
            !storage.has_asset(orphan_id),
            "no index entry by construction"
        );

        let report = storage.cleanup_orphans(&live_set(&[live]));
        assert_eq!(report.removed, 1, "{report:?}");
        assert_eq!(report.orphaned, 1, "{report:?}");
        assert!(!orphan_path.exists(), "orphan file must be gone");
        assert!(storage.load_asset(live, AssetType::Mesh).is_ok());
    }

    #[test]
    fn cleanup_orphans_keeps_live_payload_without_any_reference() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        // Nothing references this id; being in the live set is enough.
        let live = AssetId::new();
        storage.store_asset(live, AssetType::Mesh, b"kept").unwrap();

        let report = storage.cleanup_orphans(&live_set(&[live]));
        assert_eq!(report.removed, 0, "{report:?}");
        assert_eq!(report.orphaned, 0, "{report:?}");
        assert!(storage.has_asset(live));
        assert_eq!(storage.load_asset(live, AssetType::Mesh).unwrap(), b"kept");
    }

    #[test]
    fn cleanup_orphans_skips_unknown_files_and_directories() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let live = AssetId::new();
        storage.store_asset(live, AssetType::Mesh, b"live").unwrap();

        let type_dir = storage.get_type_dir(AssetType::Mesh);
        let notes = type_dir.join("notes.txt");
        fs::write(&notes, b"not an asset").unwrap();
        let tmp = type_dir.join(format!("{}.asset.tmp", AssetId::new()));
        fs::write(&tmp, b"publish temp leftover").unwrap();
        let subdir = type_dir.join("nested");
        fs::create_dir(&subdir).unwrap();

        let report = storage.cleanup_orphans(&live_set(&[live]));
        assert_eq!(report.removed, 0, "{report:?}");
        assert_eq!(
            report.skipped, 3,
            "notes.txt + .tmp + directory: {report:?}"
        );
        assert_eq!(report.examined, 3, "live + notes.txt + .tmp: {report:?}");
        assert!(notes.exists(), "unknown files must be left intact");
        assert!(tmp.exists(), ".tmp files must be left intact");
        assert!(subdir.exists());
        assert!(storage.load_asset(live, AssetType::Mesh).is_ok());
    }

    #[test]
    fn cleanup_orphans_never_touches_files_outside_managed_storage() {
        let temp = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let live = AssetId::new();
        storage.store_asset(live, AssetType::Mesh, b"live").unwrap();

        // A `<uuid>.asset` file in a sibling directory outside the
        // managed imported root must be untouched by the sweep.
        let orphan_id = AssetId::new();
        let outside_path = outside.path().join(format!("{orphan_id}.asset"));
        fs::write(&outside_path, b"outside").unwrap();

        let report = storage.cleanup_orphans(&live_set(&[live]));
        assert_eq!(report.removed, 0, "{report:?}");
        assert!(outside_path.exists());
        assert_eq!(fs::read(&outside_path).unwrap(), b"outside");

        // Symlink inside a type dir pointing outside: containment
        // must refuse it and the target must stay intact. Where the
        // OS denies symlink creation (privilege), this sub-assertion
        // is skipped by design.
        let target = outside.path().join("escape-target.asset");
        fs::write(&target, b"escape target").unwrap();
        let type_dir = storage.get_type_dir(AssetType::Mesh);
        fs::create_dir_all(&type_dir).unwrap();
        let link = type_dir.join(format!("{orphan_id}.asset"));
        #[cfg(windows)]
        let link_result = std::os::windows::fs::symlink_file(&target, &link);
        #[cfg(unix)]
        let link_result = std::os::unix::fs::symlink(&target, &link);
        #[cfg(not(any(windows, unix)))]
        let link_result: io::Result<()> = Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "symlinks unsupported",
        ));
        if link_result.is_ok() {
            let report = storage.cleanup_orphans(&live_set(&[live]));
            assert_eq!(report.removed, 0, "escape must not be removed: {report:?}");
            assert!(report.skipped >= 1, "{report:?}");
            assert_eq!(fs::read(&target).unwrap(), b"escape target");
            assert!(
                fs::symlink_metadata(&link).is_ok(),
                "escaping symlink must be left in place"
            );
        }
        assert_eq!(fs::read(&target).unwrap(), b"escape target");
    }

    #[test]
    fn cleanup_orphans_prunes_missing_entries_keeps_live_missing() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let live_present = AssetId::new();
        let live_missing = AssetId::new();
        let dead = AssetId::new();
        storage
            .store_asset(live_present, AssetType::Mesh, b"present")
            .unwrap();
        storage
            .store_asset(live_missing, AssetType::Mesh, b"live-missing")
            .unwrap();
        storage.store_asset(dead, AssetType::Mesh, b"dead").unwrap();
        let dead_hash = compute_bytes_hash(b"dead");

        // Index entries now exist for all three ids; remove the two
        // payload files directly (missing-file state, no index edit).
        fs::remove_file(storage.get_asset_path(live_missing, AssetType::Mesh)).unwrap();
        fs::remove_file(storage.get_asset_path(dead, AssetType::Mesh)).unwrap();
        assert!(storage.has_asset(dead) && storage.has_asset(live_missing));

        let report = storage.cleanup_orphans(&live_set(&[live_present, live_missing]));
        assert_eq!(
            report.orphaned, 1,
            "only the dead missing entry: {report:?}"
        );
        assert_eq!(report.removed, 1, "{report:?}");

        // Dead entry pruned from every index view; live entries kept,
        // including the live id whose payload file is missing.
        assert!(!storage.has_asset(dead));
        assert!(!storage.get_assets_by_type(AssetType::Mesh).contains(&dead));
        assert_eq!(storage.find_by_hash(&dead_hash), None);
        assert!(storage.has_asset(live_present));
        assert!(
            storage.has_asset(live_missing),
            "live id with missing file must keep its index entry"
        );
        assert!(storage.load_asset(live_present, AssetType::Mesh).is_ok());

        // And the sweep stays idempotent afterwards.
        let second = storage.cleanup_orphans(&live_set(&[live_present, live_missing]));
        assert_eq!(second.removed, 0, "{second:?}");
        assert_eq!(second.orphaned, 0, "{second:?}");
    }

    #[test]
    fn cleanup_orphans_with_garbage_index_keeps_live_files() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let live = AssetId::new();
        storage
            .store_asset(live, AssetType::Mesh, b"payload")
            .unwrap();
        let config = storage.config().clone();
        let payload_path = storage.get_asset_path(live, AssetType::Mesh);
        assert!(payload_path.exists());

        // Corrupt the index file on disk; loading preserves it as a
        // quarantine copy and starts from an empty derived index
        // without touching payloads.
        fs::write(
            config.cache_dir.join("asset_index.ron"),
            "this is {{{ not valid ron",
        )
        .unwrap();
        let mut fresh = AssetStorage::new(config).unwrap();
        assert!(matches!(
            fresh.index_load_state(),
            IndexLoadState::RecoveredCorrupt { .. }
        ));
        assert!(!fresh.has_asset(live), "corrupt index starts empty");

        let report = fresh.cleanup_orphans(&live_set(&[live]));
        assert_eq!(report.removed, 0, "{report:?}");
        assert_eq!(report.orphaned, 0, "{report:?}");
        assert!(
            payload_path.exists(),
            "live payload must survive a sweep after garbage-index fallback"
        );
        assert_eq!(fresh.load_asset(live, AssetType::Mesh).unwrap(), b"payload");
    }

    #[test]
    fn cleanup_orphans_without_imported_root_returns_default_report() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let root = storage.config().imported_dir.clone();
        fs::remove_dir_all(&root).unwrap();

        let report = storage.cleanup_orphans(&live_set(&[]));
        assert_eq!(report.examined, 0, "{report:?}");
        assert_eq!(report.orphaned, 0, "{report:?}");
        assert_eq!(report.removed, 0, "{report:?}");
        assert_eq!(report.failed, 0, "{report:?}");
        assert_eq!(report.skipped, 0, "{report:?}");
    }

    // --- RE-005 P5.2.4: atomic persistence / index recovery ---------

    #[test]
    fn index_load_state_distinguishes_missing_and_loaded() {
        let temp = TempDir::new().unwrap();
        let storage = test_storage(&temp);
        assert_eq!(storage.index_load_state(), &IndexLoadState::Missing);
        assert!(
            !storage.config().cache_dir.join("asset_index.ron").exists(),
            "opening storage must not create an index file"
        );

        let mut storage = storage;
        let id = AssetId::new();
        storage
            .store_asset(id, AssetType::Mesh, b"payload")
            .unwrap();
        let reopened = AssetStorage::new(storage.config().clone()).unwrap();
        assert_eq!(reopened.index_load_state(), &IndexLoadState::Loaded);
        assert!(reopened.has_asset(id));
    }

    #[test]
    fn corrupt_index_is_quarantined_with_original_bytes() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let live = AssetId::new();
        storage
            .store_asset(live, AssetType::Mesh, b"payload")
            .unwrap();
        let config = storage.config().clone();
        let index_path = config.cache_dir.join("asset_index.ron");
        let corrupt = b"this is {{{ not valid ron";
        fs::write(&index_path, corrupt).unwrap();

        let mut fresh = AssetStorage::new(config.clone()).unwrap();

        let IndexLoadState::RecoveredCorrupt { quarantine } = fresh.index_load_state() else {
            panic!(
                "corrupt index must be reported, got {:?}",
                fresh.index_load_state()
            );
        };
        let quarantine = quarantine.clone().expect("quarantine path");
        assert_eq!(fs::read(&quarantine).unwrap(), corrupt);
        assert!(!index_path.exists(), "corrupt file was moved aside");
        assert!(
            storage.load_asset(live, AssetType::Mesh).is_ok(),
            "payload files are never touched by index recovery"
        );

        // A later save writes a fresh valid index; the quarantine
        // evidence stays in place.
        fresh
            .store_asset(live, AssetType::Mesh, b"payload")
            .unwrap();
        assert!(quarantine.exists());
        let reopened = AssetStorage::new(config).unwrap();
        assert_eq!(reopened.index_load_state(), &IndexLoadState::Loaded);
        assert!(reopened.has_asset(live));
    }

    #[test]
    fn save_index_is_atomic_and_leaves_no_temp() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let id = AssetId::new();
        storage
            .store_asset(id, AssetType::Mesh, b"payload")
            .unwrap();

        let cache_dir = storage.config().cache_dir.clone();
        let mut names: Vec<String> = fs::read_dir(&cache_dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, vec!["asset_index.ron".to_string()]);
    }

    #[test]
    fn stale_publish_temp_files_are_ignored() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let id = AssetId::new();
        storage
            .store_asset(id, AssetType::Mesh, b"payload")
            .unwrap();
        let config = storage.config().clone();
        let stale = config
            .cache_dir
            .join(format!(".asset_index.ron.{}.0.tmp", std::process::id()));
        fs::write(&stale, b"unfinished atomic write").unwrap();

        let reopened = AssetStorage::new(config.clone()).unwrap();
        assert_eq!(reopened.index_load_state(), &IndexLoadState::Loaded);
        assert!(reopened.has_asset(id));
        assert!(stale.exists(), "stale temp files are inert, not deleted");
    }

    #[test]
    fn rebuild_index_indexes_payloads_and_drops_stale_entries() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let keep = AssetId::new();
        let dropped = AssetId::new();
        let unindexed = AssetId::new();
        storage.store_asset(keep, AssetType::Mesh, b"keep").unwrap();
        storage
            .store_asset(dropped, AssetType::Mesh, b"dropped")
            .unwrap();
        // A payload that exists on disk but has no index entry.
        let type_dir = storage.get_type_dir(AssetType::Mesh);
        let unindexed_path = type_dir.join(format!("{unindexed}.asset"));
        fs::write(&unindexed_path, b"unindexed").unwrap();
        let dropped_path = storage.get_asset_path(dropped, AssetType::Mesh);
        let missing = AssetId::new();

        let report = storage
            .rebuild_index(vec![
                (keep, AssetType::Mesh),
                (unindexed, AssetType::Mesh),
                (missing, AssetType::Mesh),
            ])
            .unwrap();

        assert_eq!(report.indexed, 2, "{report:?}");
        assert_eq!(report.missing_payloads, 1, "{report:?}");
        assert_eq!(report.dropped_entries, 1, "{report:?}");
        assert!(storage.has_asset(keep));
        assert!(storage.has_asset(unindexed));
        assert!(
            !storage.has_asset(dropped),
            "non-authoritative entry dropped"
        );
        assert!(dropped_path.exists(), "rebuild never deletes payload files");
        assert_eq!(
            storage.load_asset(unindexed, AssetType::Mesh).unwrap(),
            b"unindexed"
        );

        // Reopening reads the rebuilt, atomically saved index.
        let reopened = AssetStorage::new(storage.config().clone()).unwrap();
        assert_eq!(reopened.index_load_state(), &IndexLoadState::Loaded);
        assert!(reopened.has_asset(keep));
        assert!(reopened.has_asset(unindexed));
        assert!(!reopened.has_asset(dropped));
    }

    #[test]
    fn rebuild_index_save_failure_reports_error_and_keeps_payloads() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let id = AssetId::new();
        storage
            .store_asset(id, AssetType::Mesh, b"payload")
            .unwrap();
        let config = storage.config().clone();
        let index_path = config.cache_dir.join("asset_index.ron");
        let payload_path = storage.get_asset_path(id, AssetType::Mesh);

        // Block the atomic replace with a directory at the target
        // path: deterministic replace failure on Windows and Unix.
        fs::remove_file(&index_path).unwrap();
        fs::create_dir(&index_path).unwrap();

        let error = storage
            .rebuild_index(vec![(id, AssetType::Mesh)])
            .expect_err("replace over a directory must fail");
        assert!(!error.to_string().is_empty());
        assert!(payload_path.exists());
        // The in-memory rebuild still succeeded; only persistence failed.
        assert!(storage.has_asset(id));

        fs::remove_dir(&index_path).unwrap();
        storage.save_index().unwrap();
        let reopened = AssetStorage::new(config).unwrap();
        assert_eq!(reopened.index_load_state(), &IndexLoadState::Loaded);
        assert!(reopened.has_asset(id));
    }

    // --- RE-005 P5.2.5: ownership-safe derived indexes ---------------

    fn p525_sorted_ids(mut ids: Vec<AssetId>) -> Vec<AssetId> {
        ids.sort_by_key(|id| id.0.as_u128());
        ids
    }

    /// Complete snapshot of `files`, `by_type` and `by_hash` (sorted
    /// owner lists) so tests can assert exact full index state.
    fn p525_index_snapshot(storage: &AssetStorage) -> String {
        let mut files: Vec<(AssetId, AssetType, String, u64, PathBuf)> = storage
            .index
            .files
            .iter()
            .map(|(id, info)| {
                (
                    *id,
                    info.asset_type,
                    info.hash.clone(),
                    info.size,
                    info.file_path.clone(),
                )
            })
            .collect();
        files.sort_by_key(|entry| entry.0.0.as_u128());
        let mut types: Vec<(String, Vec<AssetId>)> = storage
            .index
            .by_type
            .iter()
            .map(|(ty, ids)| (format!("{ty:?}"), p525_sorted_ids(ids.clone())))
            .collect();
        types.sort_by(|a, b| a.0.cmp(&b.0));
        let mut hashes: Vec<(String, Vec<AssetId>)> = storage
            .index
            .by_hash
            .iter()
            .map(|(hash, ids)| (hash.clone(), p525_sorted_ids(ids.clone())))
            .collect();
        hashes.sort_by(|a, b| a.0.cmp(&b.0));
        format!("files={files:?}\ntypes={types:?}\nhashes={hashes:?}")
    }

    #[test]
    fn p525_hash_and_type_indexes_are_multi_owner_and_ownership_safe() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let a = AssetId::from_u64(101);
        let b = AssetId::from_u64(102);
        let c = AssetId::from_u64(103);

        storage.store_asset(a, AssetType::Mesh, b"same").unwrap();
        storage
            .store_asset(b, AssetType::Material, b"same")
            .unwrap();
        let same = compute_bytes_hash(b"same");
        assert_eq!(storage.find_all_by_hash(&same), vec![a, b]);
        assert_eq!(
            storage.find_by_hash(&same),
            None,
            "ambiguous content hash must not pick an arbitrary owner"
        );
        assert!(storage.index.is_consistent());

        // Updating A to different bytes/type leaves B owning the old hash.
        storage
            .store_asset(a, AssetType::Texture, b"changed")
            .unwrap();
        let changed = compute_bytes_hash(b"changed");
        assert_eq!(storage.find_all_by_hash(&same), vec![b]);
        assert_eq!(storage.find_by_hash(&same), Some(b));
        assert_eq!(storage.find_all_by_hash(&changed), vec![a]);
        assert!(storage.get_assets_by_type(AssetType::Mesh).is_empty());
        assert_eq!(storage.get_assets_by_type(AssetType::Texture), vec![a]);
        assert_eq!(storage.get_assets_by_type(AssetType::Material), vec![b]);
        assert!(storage.index.is_consistent());

        // Unknown removal mutates nothing.
        let before_unknown = p525_index_snapshot(&storage);
        assert!(!storage.remove_asset(c).unwrap());
        assert_eq!(p525_index_snapshot(&storage), before_unknown);

        // Give A the same bytes again (two owners on one hash), then
        // remove B: only B is detached; A keeps the hash mapping.
        storage.store_asset(a, AssetType::Texture, b"same").unwrap();
        assert_eq!(storage.find_all_by_hash(&same), vec![a, b]);
        assert!(storage.remove_asset(b).unwrap());
        assert_eq!(storage.find_all_by_hash(&same), vec![a]);
        assert_eq!(storage.find_by_hash(&same), Some(a));
        assert!(!storage.has_asset(b));
        assert!(storage.get_assets_by_type(AssetType::Material).is_empty());
        assert!(storage.index.is_consistent());

        // Removing the last owner drops the hash and type keys.
        assert!(storage.remove_asset(a).unwrap());
        assert!(storage.index.files.is_empty());
        assert!(storage.index.by_type.is_empty());
        assert!(storage.index.by_hash.is_empty());
        assert!(storage.index.is_consistent());
    }

    #[test]
    fn p525_store_asset_index_save_failure_restores_index_and_payload() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let a = AssetId::from_u64(201);
        let b = AssetId::from_u64(202);
        storage.store_asset(a, AssetType::Mesh, b"a-old").unwrap();
        let path_a = storage.get_asset_path(a, AssetType::Mesh);
        let index_path = storage.config().cache_dir.join("asset_index.ron");
        let before = p525_index_snapshot(&storage);
        let disk_before = fs::read(&index_path).unwrap();

        // Overwriting an existing asset fails at index save: the full
        // in-memory index, payload and on-disk index all stay unchanged.
        storage.fail_next_index_save();
        assert!(
            storage
                .store_asset(a, AssetType::Material, b"a-new")
                .is_err()
        );
        assert_eq!(
            p525_index_snapshot(&storage),
            before,
            "full in-memory index must be restored"
        );
        assert_eq!(fs::read(&path_a).unwrap(), b"a-old");
        assert!(
            !storage.get_asset_path(a, AssetType::Material).exists(),
            "new payload published before the failed index save must be rolled back"
        );
        assert_eq!(fs::read(&index_path).unwrap(), disk_before);
        assert!(storage.index.is_consistent());

        // Storing a brand-new asset fails at index save: no payload and
        // no index entry remain.
        let before_new = p525_index_snapshot(&storage);
        storage.fail_next_index_save();
        assert!(storage.store_asset(b, AssetType::Mesh, b"b-new").is_err());
        assert_eq!(p525_index_snapshot(&storage), before_new);
        assert!(!storage.has_asset(b));
        assert!(!storage.get_asset_path(b, AssetType::Mesh).exists());
        assert_eq!(fs::read(&index_path).unwrap(), disk_before);

        // The on-disk index is still the previous valid version.
        let reopened = AssetStorage::new(storage.config().clone()).unwrap();
        assert_eq!(reopened.index_load_state(), &IndexLoadState::Loaded);
        assert!(reopened.has_asset(a));
        assert!(!reopened.has_asset(b));
    }

    #[test]
    fn p525_remove_asset_index_save_failure_restores_shared_index_and_payload() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let a = AssetId::from_u64(301);
        let b = AssetId::from_u64(302);
        storage.store_asset(a, AssetType::Mesh, b"same").unwrap();
        storage
            .store_asset(b, AssetType::Material, b"same")
            .unwrap();
        let path_a = storage.get_asset_path(a, AssetType::Mesh);
        let index_path = storage.config().cache_dir.join("asset_index.ron");
        let hash = compute_bytes_hash(b"same");
        let before = p525_index_snapshot(&storage);
        let disk_before = fs::read(&index_path).unwrap();
        assert_eq!(storage.find_all_by_hash(&hash), vec![a, b]);

        storage.fail_next_index_save();
        let error = storage
            .remove_asset(a)
            .expect_err("index save failure must abort removal");
        assert!(!error.to_string().is_empty());
        assert_eq!(
            p525_index_snapshot(&storage),
            before,
            "foreign hash/type owners and all files must be restored"
        );
        assert_eq!(storage.find_all_by_hash(&hash), vec![a, b]);
        assert_eq!(fs::read(&path_a).unwrap(), b"same");
        assert_eq!(fs::read(&index_path).unwrap(), disk_before);
        assert!(storage.index.is_consistent());

        // Successful removal detaches only A and keeps B's hash mapping.
        assert!(storage.remove_asset(a).unwrap());
        assert!(!path_a.exists());
        assert_eq!(storage.find_all_by_hash(&hash), vec![b]);
        assert!(storage.has_asset(b));
        assert!(!storage.has_asset(a));
        assert!(storage.index.is_consistent());
        let reopened = AssetStorage::new(storage.config().clone()).unwrap();
        assert!(reopened.has_asset(b));
        assert!(!reopened.has_asset(a));
    }

    #[test]
    fn p525_rebuild_and_cleanup_save_failure_restore_previous_index() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let live = AssetId::from_u64(401);
        let dead = AssetId::from_u64(402);
        storage.store_asset(live, AssetType::Mesh, b"live").unwrap();
        storage.store_asset(dead, AssetType::Mesh, b"dead").unwrap();
        let index_path = storage.config().cache_dir.join("asset_index.ron");
        let before = p525_index_snapshot(&storage);
        let disk_before = fs::read(&index_path).unwrap();

        // Rebuild save failure restores the complete previous index,
        // including the stale id the rebuild would have dropped.
        storage.fail_next_index_save();
        assert!(storage.rebuild_index([(live, AssetType::Mesh)]).is_err());
        assert_eq!(
            p525_index_snapshot(&storage),
            before,
            "failed rebuild must restore the previous index exactly"
        );
        assert_eq!(fs::read(&index_path).unwrap(), disk_before);
        assert!(storage.index.is_consistent());
        assert!(storage.has_asset(dead));

        // Orphan sweep save failure: the dead file was swept, but the
        // in-memory index is restored to the previous full state and the
        // failure is reported.
        storage.fail_next_index_save();
        let report = storage.cleanup_orphans(&live_set(&[live]));
        assert_eq!(report.failed, 1, "{report:?}");
        assert_eq!(p525_index_snapshot(&storage), before);
        assert_eq!(fs::read(&index_path).unwrap(), disk_before);
        assert!(!storage.get_asset_path(dead, AssetType::Mesh).exists());

        // A later successful sweep prunes the dead entry in memory and
        // on disk; the live asset is never lost.
        let report = storage.cleanup_orphans(&live_set(&[live]));
        assert_eq!(report.failed, 0, "{report:?}");
        assert!(storage.has_asset(live));
        assert!(!storage.has_asset(dead));
        assert!(storage.index.is_consistent());
        let reopened = AssetStorage::new(storage.config().clone()).unwrap();
        assert!(reopened.has_asset(live));
        assert!(!reopened.has_asset(dead));
    }

    #[derive(Serialize)]
    struct P525LegacyIndex {
        files: HashMap<AssetId, AssetFileInfo>,
        by_type: HashMap<AssetType, Vec<AssetId>>,
        by_hash: HashMap<String, AssetId>,
    }

    #[test]
    fn p525_legacy_single_owner_hash_index_loads_and_upgrades_to_multi_owner() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let a = AssetId::from_u64(501);
        let b = AssetId::from_u64(502);
        storage.store_asset(a, AssetType::Mesh, b"same").unwrap();
        let hash = compute_bytes_hash(b"same");
        let info = storage.get_file_info(a).unwrap().clone();
        let legacy = P525LegacyIndex {
            files: HashMap::from([(a, info)]),
            by_type: HashMap::from([(AssetType::Mesh, vec![a])]),
            by_hash: HashMap::from([(hash.clone(), a)]),
        };
        let index_path = storage.config().cache_dir.join("asset_index.ron");
        fs::write(&index_path, ron::to_string(&legacy).unwrap()).unwrap();

        let mut reopened = AssetStorage::new(storage.config().clone()).unwrap();
        assert_eq!(
            reopened.index_load_state(),
            &IndexLoadState::Loaded,
            "legacy single-owner by_hash shape must stay readable"
        );
        assert_eq!(reopened.find_by_hash(&hash), Some(a));
        assert_eq!(reopened.find_all_by_hash(&hash), vec![a]);
        assert!(reopened.index.is_consistent());

        // Adding a second identical-content asset upgrades the mapping to
        // a persisted multi-owner list.
        reopened
            .store_asset(b, AssetType::Material, b"same")
            .unwrap();
        assert_eq!(reopened.find_all_by_hash(&hash), vec![a, b]);
        assert_eq!(reopened.find_by_hash(&hash), None);
        assert!(reopened.index.is_consistent());
        let reloaded = AssetStorage::new(storage.config().clone()).unwrap();
        assert_eq!(reloaded.index_load_state(), &IndexLoadState::Loaded);
        assert_eq!(reloaded.find_all_by_hash(&hash), vec![a, b]);
        assert!(reloaded.index.is_consistent());
    }

    #[test]
    fn p5272_escaping_imported_dir_config_rejected_without_writes() {
        let temp = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let config = AssetStorageConfig {
            project_root: temp.path().to_path_buf(),
            imported_dir: outside.path().join("Imported"),
            cache_dir: temp.path().join("Assets/Cache"),
            max_cache_size: 0,
            importer_version: 1,
        };
        let error = match AssetStorage::new(config) {
            Ok(_) => panic!("escaping imported_dir must be rejected"),
            Err(error) => error,
        };
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert!(
            !outside.path().join("Imported").exists(),
            "no directory may be created outside the project root"
        );
    }

    #[test]
    fn p5272_index_file_paths_are_relative_on_disk_and_stable_across_rebuild() {
        let temp = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let id = AssetId::new();
        storage
            .store_asset(id, AssetType::Mesh, b"payload")
            .unwrap();

        let index_path = storage.config().cache_dir.join("asset_index.ron");
        let on_disk = fs::read_to_string(&index_path).unwrap();
        assert!(
            on_disk.contains(&format!("{id}.asset")),
            "index must reference the managed payload: {on_disk}"
        );
        assert!(
            !on_disk.contains(&temp.path().to_string_lossy().replace('\\', "/"))
                && !on_disk.contains(&temp.path().to_string_lossy().into_owned()),
            "contained index file_paths must persist relative, got: {on_disk}"
        );

        let reopened = AssetStorage::new(storage.config().clone()).unwrap();
        assert_eq!(
            reopened.get_file_info(id).expect("entry").file_path,
            reopened.get_asset_path(id, AssetType::Mesh),
            "rebased relative index path must equal the logical managed path"
        );

        let mut reopened = reopened;
        let report = reopened
            .rebuild_index([(id, AssetType::Mesh)])
            .expect("rebuild must succeed");
        assert_eq!(report.indexed, 1);
        assert_eq!(
            reopened.get_file_info(id).expect("entry").file_path,
            reopened.get_asset_path(id, AssetType::Mesh),
            "rebuild must persist the same representation as store"
        );
        let reopened2 = AssetStorage::new(storage.config().clone()).unwrap();
        assert_eq!(reopened2.index_load_state(), &IndexLoadState::Loaded);
        assert!(reopened2.has_asset(id));
    }

    #[cfg(windows)]
    #[test]
    fn p5272_junction_type_dir_blocks_store_load_verify_remove_rebuild() {
        let temp = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let live_id = AssetId::new();
        let store_id = AssetId::new();
        storage
            .store_asset(live_id, AssetType::Mesh, b"live-bytes")
            .unwrap();

        let meshes_dir = temp.path().join("Assets/Imported/Meshes");
        fs::remove_dir_all(&meshes_dir).unwrap();
        let outside_live = outside.path().join(format!("{live_id}.asset"));
        let outside_store = outside.path().join(format!("{store_id}.asset"));
        fs::write(&outside_live, b"OUTSIDE-LIVE-SENTINEL").unwrap();
        fs::write(&outside_store, b"OUTSIDE-STORE-SENTINEL").unwrap();
        if !crate::test_support::make_junction(&meshes_dir, outside.path()) {
            // Environment cannot create junctions: do not claim coverage.
            fs::create_dir_all(&meshes_dir).unwrap();
            eprintln!("SKIP: mklink /J unavailable in this environment");
            return;
        }

        let store_error = storage
            .store_asset(store_id, AssetType::Mesh, b"evil")
            .expect_err("store through junction must be refused");
        assert_eq!(store_error.kind(), io::ErrorKind::PermissionDenied);
        assert!(!storage.has_asset(store_id));
        assert_eq!(fs::read(&outside_store).unwrap(), b"OUTSIDE-STORE-SENTINEL");

        let load_error = storage
            .load_asset(live_id, AssetType::Mesh)
            .expect_err("load through junction must be refused");
        assert_eq!(load_error.kind(), io::ErrorKind::PermissionDenied);

        let verify_error = storage
            .verify_asset(live_id)
            .expect_err("verify through junction must be refused");
        assert_eq!(verify_error.kind(), io::ErrorKind::PermissionDenied);

        let remove_error = storage
            .remove_asset(live_id)
            .expect_err("remove through junction must be refused");
        assert_eq!(remove_error.kind(), io::ErrorKind::PermissionDenied);
        assert!(
            storage.has_asset(live_id),
            "index entry must survive a refused removal"
        );
        assert_eq!(fs::read(&outside_live).unwrap(), b"OUTSIDE-LIVE-SENTINEL");

        let report = storage
            .rebuild_index([(live_id, AssetType::Mesh), (store_id, AssetType::Mesh)])
            .expect("rebuild must complete with missing payloads");
        assert_eq!(report.indexed, 0);
        assert_eq!(report.missing_payloads, 2);

        crate::test_support::remove_reparse_link(&meshes_dir);
        assert_eq!(fs::read(&outside_live).unwrap(), b"OUTSIDE-LIVE-SENTINEL");
        assert_eq!(fs::read(&outside_store).unwrap(), b"OUTSIDE-STORE-SENTINEL");
    }

    #[cfg(windows)]
    #[test]
    fn p5272_junction_cache_root_rejected_at_open_without_writes() {
        let temp = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let corrupt = outside.path().join("asset_index.ron");
        fs::write(&corrupt, b"CORRUPT-SENTINEL").unwrap();
        let root = temp.path().to_path_buf();
        fs::create_dir_all(root.join("Assets")).unwrap();
        let cache_link = root.join("Assets/Cache");
        if !crate::test_support::make_junction(&cache_link, outside.path()) {
            eprintln!("SKIP: mklink /J unavailable in this environment");
            return;
        }
        let config = AssetStorageConfig {
            project_root: root.clone(),
            imported_dir: root.join("Assets/Imported"),
            cache_dir: root.join("Assets/Cache"),
            max_cache_size: 0,
            importer_version: 1,
        };
        let error = match AssetStorage::new(config) {
            Ok(_) => panic!("junctioned cache root must be rejected"),
            Err(error) => error,
        };
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        crate::test_support::remove_reparse_link(&cache_link);
        assert_eq!(fs::read(&corrupt).unwrap(), b"CORRUPT-SENTINEL");
        let names: Vec<String> = fs::read_dir(outside.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["asset_index.ron".to_string()]);
    }

    #[cfg(windows)]
    #[test]
    fn p5272_root_redirect_after_open_rejected_on_next_operations() {
        let temp_a = TempDir::new().unwrap();
        let temp_b = TempDir::new().unwrap();
        let mut storage = test_storage(&temp_a);
        let id = AssetId::new();
        storage
            .store_asset(id, AssetType::Mesh, b"payload-a")
            .unwrap();

        let orig = temp_a.path().to_path_buf();
        let moved = orig
            .parent()
            .expect("temp parent")
            .join(format!("re005-moved-{id}"));
        fs::rename(&orig, &moved).unwrap();
        if !crate::test_support::make_junction(&orig, temp_b.path()) {
            fs::rename(&moved, &orig).unwrap();
            eprintln!("SKIP: mklink /J unavailable in this environment");
            return;
        }

        let other_id = AssetId::new();
        let store_error = storage
            .store_asset(other_id, AssetType::Mesh, b"evil")
            .expect_err("store after root redirect must be refused");
        assert_eq!(store_error.kind(), io::ErrorKind::PermissionDenied);
        assert!(
            !temp_b.path().join("Assets").exists(),
            "nothing may be created behind the redirected root"
        );
        let load_error = storage
            .load_asset(id, AssetType::Mesh)
            .expect_err("load after root redirect must be refused");
        assert_eq!(load_error.kind(), io::ErrorKind::PermissionDenied);

        crate::test_support::remove_reparse_link(&orig);
        fs::rename(&moved, &orig).unwrap();
        assert_eq!(
            storage.load_asset(id, AssetType::Mesh).unwrap(),
            b"payload-a",
            "original payload must survive the redirect attempt"
        );
    }

    #[cfg(windows)]
    #[test]
    fn p5272_final_file_junction_blocks_load_store_remove() {
        let temp = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let id = AssetId::new();
        storage
            .store_asset(id, AssetType::Mesh, b"real-bytes")
            .unwrap();
        let payload = storage.get_asset_path(id, AssetType::Mesh);
        fs::remove_file(&payload).unwrap();
        let sentinel = outside.path().join("keep.txt");
        fs::write(&sentinel, b"OUTSIDE-LEAF-SENTINEL").unwrap();
        if !crate::test_support::make_junction(&payload, outside.path()) {
            eprintln!("SKIP: mklink /J unavailable in this environment");
            return;
        }

        let load_error = storage
            .load_asset(id, AssetType::Mesh)
            .expect_err("load of junctioned leaf must be refused");
        assert_eq!(load_error.kind(), io::ErrorKind::PermissionDenied);
        let store_error = storage
            .store_asset(id, AssetType::Mesh, b"overwrite")
            .expect_err("store over junctioned leaf must be refused");
        assert_eq!(store_error.kind(), io::ErrorKind::PermissionDenied);
        let remove_error = storage
            .remove_asset(id)
            .expect_err("remove of junctioned leaf must be refused");
        assert_eq!(remove_error.kind(), io::ErrorKind::PermissionDenied);
        assert!(storage.has_asset(id), "index entry must be retained");

        crate::test_support::remove_reparse_link(&payload);
        assert_eq!(fs::read(&sentinel).unwrap(), b"OUTSIDE-LEAF-SENTINEL");
    }

    #[cfg(windows)]
    #[test]
    fn p5272_final_file_symlink_blocks_load_store_remove() {
        let temp = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let mut storage = test_storage(&temp);
        let id = AssetId::new();
        storage
            .store_asset(id, AssetType::Mesh, b"real-bytes")
            .unwrap();
        let payload = storage.get_asset_path(id, AssetType::Mesh);
        fs::remove_file(&payload).unwrap();
        let sentinel = outside.path().join("sentinel.asset");
        fs::write(&sentinel, b"OUTSIDE-FINAL-SENTINEL").unwrap();
        if std::os::windows::fs::symlink_file(&sentinel, &payload).is_err() {
            // No symlink privilege in this environment: skip like
            // the existing symlink coverage does.
            eprintln!("SKIP: symlink creation unavailable in this environment");
            return;
        }

        let load_error = storage
            .load_asset(id, AssetType::Mesh)
            .expect_err("load of symlinked leaf must be refused");
        assert_eq!(load_error.kind(), io::ErrorKind::PermissionDenied);

        let store_error = storage
            .store_asset(id, AssetType::Mesh, b"overwrite")
            .expect_err("store over symlinked leaf must be refused");
        assert_eq!(store_error.kind(), io::ErrorKind::PermissionDenied);

        let remove_error = storage
            .remove_asset(id)
            .expect_err("remove of symlinked leaf must be refused");
        assert_eq!(remove_error.kind(), io::ErrorKind::PermissionDenied);
        assert!(storage.has_asset(id), "index entry must be retained");
        assert_eq!(
            fs::read(&sentinel).unwrap(),
            b"OUTSIDE-FINAL-SENTINEL",
            "outside target must never be read through, written, or deleted"
        );
    }
}
