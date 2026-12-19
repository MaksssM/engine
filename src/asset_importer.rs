use crate::asset_database::{
    AssetId, AssetLoadState, AssetMetadata, AssetType, ImportInfo, RootMatch, match_model_roots_at,
    source_matches_tiered_at,
};
use crate::asset_storage::AssetStorage;
use serde::{Deserialize, Serialize};
use std::{
    fmt,
    path::{Path, PathBuf},
};

/// Result of an import operation
#[derive(Debug, Clone)]
pub struct ImportResult {
    pub asset_id: AssetId,
    pub asset_type: AssetType,
    pub dependencies: Vec<AssetId>,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
    pub diagnostics: Vec<crate::gltf_importer::ImportDiagnostic>,
}

/// Context passed to importers during import
pub struct ImportContext<'a> {
    pub asset_registry: &'a mut crate::asset_database::AssetRegistry,
    pub asset_storage: &'a mut AssetStorage,
    pub source_path: &'a Path,
    pub asset_id: AssetId,
    pub metadata: &'a mut AssetMetadata,
}

impl<'a> ImportContext<'a> {
    pub fn new(
        asset_registry: &'a mut crate::asset_database::AssetRegistry,
        asset_storage: &'a mut AssetStorage,
        source_path: &'a Path,
        asset_id: AssetId,
        metadata: &'a mut AssetMetadata,
    ) -> Self {
        Self {
            asset_registry,
            asset_storage,
            source_path,
            asset_id,
            metadata,
        }
    }

    /// Register a dependency asset (no duplicate edges).
    pub fn register_dependency(&mut self, dependency_id: AssetId) {
        self.asset_registry
            .add_dependency(self.asset_id, dependency_id);
        if !self.metadata.dependencies.contains(&dependency_id) {
            self.metadata.dependencies.push(dependency_id);
        }
    }

    /// Store imported asset data under the given (sub-)asset id.
    pub fn store_asset_data(
        &mut self,
        asset_id: AssetId,
        asset_type: AssetType,
        data: &[u8],
    ) -> Result<(), ImportError> {
        self.asset_storage
            .store_asset(asset_id, asset_type, data)
            .map_err(|e| ImportError::new(e.to_string(), self.source_path, "store_asset_data"))
    }

    /// Add a warning
    pub fn warning(&mut self, msg: String) {
        self.metadata
            .import_info
            .as_mut()
            .map(|i| i.warnings.push(msg));
    }

    /// Add an error
    pub fn error(&mut self, msg: String) {
        self.metadata
            .import_info
            .as_mut()
            .map(|i| i.errors.push(msg));
    }
}

/// Base trait for all asset importers
pub trait AssetImporter: Send + Sync + 'static {
    /// Unique name of this importer
    fn name(&self) -> &'static str;

    /// Version of this importer
    fn version(&self) -> u32;

    /// File extensions this importer supports (without dot)
    fn extensions(&self) -> &'static [&'static str];

    /// Asset type this importer produces
    fn asset_type(&self) -> AssetType;

    /// Check if this importer can handle the given file
    fn can_import(&self, path: &Path) -> bool {
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| {
                self.extensions()
                    .contains(&ext.to_ascii_lowercase().as_str())
            })
            .unwrap_or(false)
    }

    /// Import the asset from the source file
    fn import(&self, context: &mut ImportContext) -> Result<ImportResult, ImportError>;

    /// Get supported asset types (for importers that produce multiple types)
    fn supported_types(&self) -> Vec<AssetType> {
        vec![self.asset_type()]
    }

    /// Called after all assets from a file are imported
    fn post_import(&self, _context: &mut ImportContext, _results: &[ImportResult]) {}
}

/// Error type for import operations
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportError {
    pub message: String,
    pub source_path: PathBuf,
    pub importer_name: String,
    pub recoverable: bool,
}

impl ImportError {
    pub fn new(message: impl Into<String>, source_path: &Path, importer_name: &str) -> Self {
        Self {
            message: message.into(),
            source_path: source_path.to_path_buf(),
            importer_name: importer_name.to_string(),
            recoverable: false,
        }
    }

    pub fn recoverable(
        message: impl Into<String>,
        source_path: &Path,
        importer_name: &str,
    ) -> Self {
        Self {
            message: message.into(),
            source_path: source_path.to_path_buf(),
            importer_name: importer_name.to_string(),
            recoverable: true,
        }
    }
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Import error in '{}' ({:?}): {}",
            self.importer_name, self.source_path, self.message
        )
    }
}

impl std::error::Error for ImportError {}

impl From<std::io::Error> for ImportError {
    fn from(err: std::io::Error) -> Self {
        ImportError::new(err.to_string(), Path::new(""), "io")
    }
}

/// Registry of all importers
pub struct ImporterRegistry {
    importers: Vec<Box<dyn AssetImporter>>,
    by_extension: std::collections::HashMap<String, usize>,
    by_type: std::collections::HashMap<AssetType, Vec<usize>>,
}

impl Default for ImporterRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ImporterRegistry {
    pub fn new() -> Self {
        Self {
            importers: Vec::new(),
            by_extension: std::collections::HashMap::new(),
            by_type: std::collections::HashMap::new(),
        }
    }

    /// Register an importer
    pub fn register(&mut self, importer: Box<dyn AssetImporter>) {
        let index = self.importers.len();

        for ext in importer.extensions() {
            self.by_extension.insert(ext.to_lowercase(), index);
        }

        self.by_type
            .entry(importer.asset_type())
            .or_default()
            .push(index);

        self.importers.push(importer);
    }

    /// Find importer by file extension
    pub fn find_by_extension(&self, extension: &str) -> Option<&dyn AssetImporter> {
        self.by_extension
            .get(&extension.to_lowercase())
            .map(|&i| self.importers[i].as_ref())
    }

    /// Find importers by asset type
    pub fn find_by_type(&self, asset_type: AssetType) -> Vec<&dyn AssetImporter> {
        self.by_type
            .get(&asset_type)
            .map(|indices| {
                indices
                    .iter()
                    .map(|&i| self.importers[i].as_ref())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Get all importers
    pub fn all(&self) -> Vec<&dyn AssetImporter> {
        self.importers.iter().map(|i| i.as_ref()).collect()
    }

    /// Import a file using the appropriate importer
    pub fn import_file(&self, context: &mut ImportContext) -> Result<ImportResult, ImportError> {
        let extension = context
            .source_path
            .extension()
            .and_then(|e| e.to_str())
            .ok_or_else(|| {
                ImportError::new("File has no extension", context.source_path, "unknown")
            })?;

        let importer = self.find_by_extension(extension).ok_or_else(|| {
            ImportError::new(
                format!("No importer for extension '.{}'", extension),
                context.source_path,
                "unknown",
            )
        })?;

        importer.import(context)
    }

    /// Get all supported extensions
    pub fn supported_extensions(&self) -> Vec<String> {
        self.by_extension.keys().cloned().collect()
    }
}

/// Recoverable error for a source path resolving to several Model
/// roots: reimporting/importing it would be guesswork, so callers
/// fail before mutating anything. Lists the candidate ids.
fn ambiguous_source_error(source_path: &Path, candidates: &[AssetId]) -> ImportError {
    ImportError::recoverable(
        format!(
            "ambiguous source match for '{}': {} Model root candidate(s): {}",
            source_path.display(),
            candidates.len(),
            candidates
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
        source_path,
        "import_pipeline",
    )
}

/// `{root}` plus the transitive closure of its `dependencies`
/// (cycle-guarded), restricted to registered assets and sorted by id.
/// The importer registers every sub-asset as a direct root dependency,
/// but the walk is transitive to be safe against deeper graphs.
fn dependency_closure_ids(
    registry: &crate::asset_database::AssetRegistry,
    root: AssetId,
) -> Vec<AssetId> {
    let mut visited: std::collections::HashSet<AssetId> = std::collections::HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        if let Some(meta) = registry.get(id) {
            stack.extend(meta.dependencies.iter().copied());
        }
    }
    let mut ids: Vec<AssetId> = visited
        .into_iter()
        .filter(|id| registry.contains(*id))
        .collect();
    ids.sort_by_key(|id| id.0.as_u128());
    ids
}

/// Import pipeline that manages the import process
pub struct ImportPipeline {
    pub registry: ImporterRegistry,
    pub asset_registry: crate::asset_database::AssetRegistry,
    pub asset_storage: AssetStorage,
    /// Project root used to resolve relative persisted source paths without
    /// falling back to the process working directory.
    project_root: Option<PathBuf>,
}

impl ImportPipeline {
    pub fn new(
        asset_registry: crate::asset_database::AssetRegistry,
        asset_storage: AssetStorage,
    ) -> Self {
        Self {
            registry: ImporterRegistry::new(),
            asset_registry,
            asset_storage,
            project_root: None,
        }
    }

    /// Anchor relative source matching to the selected project root.
    pub fn with_project_root(mut self, project_root: impl Into<PathBuf>) -> Self {
        self.project_root = Some(project_root.into());
        self
    }

    /// Register an importer
    pub fn register_importer(&mut self, importer: Box<dyn AssetImporter>) {
        self.registry.register(importer);
    }

    /// Import a single file
    pub fn import_file(&mut self, source_path: &Path) -> Result<ImportResult, ImportError> {
        // B1: the already-imported check consults only the Model
        // root found by the shared scan helper — `find_by_source_path`
        // returns whichever sub-asset last won that single slot, so
        // it could reuse a mesh/material id as the root or miss the
        // root entirely after a restart. P5.2.1: an ambiguous tiered
        // resolution fails (recoverably, before registering anything)
        // instead of silently picking a winner.
        let existing_root = match match_model_roots_at(
            self.project_root.as_deref(),
            &self.asset_registry,
            source_path,
        ) {
            RootMatch::Ambiguous(candidates) => {
                return Err(ambiguous_source_error(source_path, &candidates));
            }
            RootMatch::Unique(root_id) => Some(root_id),
            RootMatch::None => None,
        };
        if let Some(root_id) = existing_root {
            let metadata = self.asset_registry.get(root_id).ok_or_else(|| {
                ImportError::new(
                    "Asset exists in registry but metadata missing",
                    source_path,
                    "import_pipeline",
                )
            })?;

            // Check if reimport needed
            if metadata.load_state == AssetLoadState::Loaded {
                return Err(ImportError::recoverable(
                    "Asset already imported",
                    source_path,
                    "import_pipeline",
                ));
            }
        }

        // Reuse the existing root id when present (never mint a
        // second root for the same source), else mint a fresh one.
        let asset_id = existing_root.unwrap_or_else(AssetId::new);
        let asset_type = self.determine_asset_type(source_path);

        let mut metadata = AssetMetadata::new(
            asset_id,
            source_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string(),
            asset_type,
            source_path.to_path_buf(),
            Self::generate_internal_path(asset_id, asset_type),
        );

        metadata.load_state = AssetLoadState::Loading;

        // Create import context
        let mut context = ImportContext::new(
            &mut self.asset_registry,
            &mut self.asset_storage,
            source_path,
            asset_id,
            &mut metadata,
        );

        // Perform import
        let result = self.registry.import_file(&mut context)?;

        // Update metadata with result
        metadata.load_state = if result.errors.is_empty() {
            AssetLoadState::Loaded
        } else {
            AssetLoadState::Failed
        };
        metadata.import_info = Some(ImportInfo {
            importer_version: self.get_importer_version(source_path),
            source_hash: crate::asset_storage::compute_file_hash(source_path).unwrap_or_default(),
            import_time: std::time::SystemTime::now(),
            source_path: source_path.to_path_buf(),
            dependencies: result.dependencies.clone(),
            warnings: result.warnings.clone(),
            errors: result.errors.clone(),
        });
        metadata.dependencies = result.dependencies.clone();

        // Register in registry (P5.2.5.1): a unique internal-path
        // conflict fails the import instead of publishing a root
        // whose payload path is owned by another asset. The
        // sub-assets registered by the importer are removed again so
        // a failed import leaves no partial registrations behind.
        if let Err(conflict) = self.asset_registry.try_register(metadata, None) {
            for dep in &result.dependencies {
                self.asset_registry.remove(*dep);
            }
            return Err(ImportError::new(
                conflict.to_string(),
                source_path,
                "import_pipeline",
            ));
        }

        Ok(result)
    }

    /// Reimport an existing file, preserving its AssetId and updating its metadata and dependencies.
    ///
    /// Guarantee boundary: on failure the in-memory registry and
    /// payload files are restored best-effort from the pre-import
    /// snapshot. A process crash mid-import can still leave payload
    /// files overwritten/deleted while the on-disk DB (saved only
    /// after success by the editor) remains intact — recovery is
    /// reimport. This does not claim full atomicity.
    ///
    /// P5.2.3 extends the window on the success path: after the new
    /// root is registered, stale-payload purge and the orphan sweep
    /// delete files. A crash there can leave some stale payloads
    /// behind (the next successful reimport's sweep removes them) or,
    /// if the editor has not yet saved the DB, leave the on-disk DB
    /// referencing already-purged payloads — recovery is likewise
    /// reimport. Purge and sweep are idempotent, so re-running them
    /// is safe.
    pub fn reimport_file(&mut self, source_path: &Path) -> Result<ImportResult, ImportError> {
        // B4 (root reuse) + P5.2.1 (transactional identity matching):
        // resolve the existing Model root via the unified tiered
        // matcher BEFORE removing anything, and derive the snapshot
        // from that resolution. Only a Model winner preserves its
        // id/metadata/revision+1; the previous
        // `find_by_source_path` lookup could return an arbitrary
        // sub-asset and bless its id/type as the new root. The
        // snapshot must not re-derive membership with narrower
        // (exact/normalized-only) matching than the root finder:
        // for a legacy-absolute registration queried by a relative
        // path (or vice versa) that left the snapshot empty, and a
        // failed import then destroyed the previous version's
        // payloads while its metadata remained.
        let (asset_id, asset_type, asset_name, internal_path, new_revision, snapshot_ids) =
            match match_model_roots_at(
                self.project_root.as_deref(),
                &self.asset_registry,
                source_path,
            ) {
                RootMatch::Ambiguous(candidates) => {
                    return Err(ambiguous_source_error(source_path, &candidates));
                }
                RootMatch::Unique(root_id) => {
                    let (asset_type, asset_name, internal_path, new_revision) = {
                        let meta = self.asset_registry.get(root_id).ok_or_else(|| {
                            ImportError::new(
                                "Asset exists in registry but metadata missing",
                                source_path,
                                "import_pipeline",
                            )
                        })?;
                        (
                            meta.asset_type,
                            meta.name.clone(),
                            meta.internal_path.clone(),
                            meta.revision + 1,
                        )
                    };
                    // Snapshot = {root} ∪ closure(root.dependencies),
                    // regardless of the stored source_path forms.
                    let snapshot_ids = dependency_closure_ids(&self.asset_registry, root_id);
                    (
                        root_id,
                        asset_type,
                        asset_name,
                        internal_path,
                        new_revision,
                        snapshot_ids,
                    )
                }
                RootMatch::None => {
                    // No Model root tier-matches: fall back to every
                    // asset whose stored source tier-matches the query
                    // (non-Model registrations / orphan sub-assets).
                    let mut snapshot_ids: Vec<AssetId> = self
                        .asset_registry
                        .iter()
                        .filter(|(_, meta)| {
                            source_matches_tiered_at(
                                self.project_root.as_deref(),
                                &meta.source_path,
                                source_path,
                            )
                        })
                        .map(|(id, _)| *id)
                        .collect();
                    // Refuse (before any mutation) when that set spans
                    // assets belonging to more than one Model root.
                    let model_closures: Vec<(AssetId, std::collections::HashSet<AssetId>)> = self
                        .asset_registry
                        .get_by_type(AssetType::Model)
                        .into_iter()
                        .map(|root| {
                            (
                                root,
                                dependency_closure_ids(&self.asset_registry, root)
                                    .into_iter()
                                    .collect(),
                            )
                        })
                        .collect();
                    let mut roots: Vec<AssetId> = Vec::new();
                    for id in &snapshot_ids {
                        let Some(meta) = self.asset_registry.get(*id) else {
                            continue;
                        };
                        if meta.asset_type == AssetType::Model {
                            if !roots.contains(id) {
                                roots.push(*id);
                            }
                        } else {
                            for (root, closure) in &model_closures {
                                if closure.contains(id) && !roots.contains(root) {
                                    roots.push(*root);
                                }
                            }
                        }
                    }
                    if roots.len() > 1 {
                        roots.sort_by_key(|id| id.0.as_u128());
                        return Err(ambiguous_source_error(source_path, &roots));
                    }
                    snapshot_ids.sort_by_key(|id| id.0.as_u128());
                    let id = AssetId::new();
                    let t = self.determine_asset_type(source_path);
                    let name = source_path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("unknown")
                        .to_string();
                    let int_p = Self::generate_internal_path(id, t);
                    (id, t, name, int_p, 0, snapshot_ids)
                }
            };
        // F1/F2: capture pre-removal metadata for the snapshot set
        // plus every registered neighbour referenced by a snapshot
        // asset's dependencies/dependents. `AssetRegistry::remove`
        // mutates those neighbours' edge lists (and later removals
        // mutate earlier snapshot entries), so the `StoredAsset`
        // metadata collected below is not a faithful snapshot —
        // these clones are. `AssetMetadata` is `Clone`.
        let snapshot_id_set: std::collections::HashSet<AssetId> =
            snapshot_ids.iter().copied().collect();
        let mut affected_ids: std::collections::HashSet<AssetId> = snapshot_id_set.clone();
        for id in &snapshot_ids {
            if let Some(meta) = self.asset_registry.get(*id) {
                for neighbour in meta.dependencies.iter().chain(meta.dependents.iter()) {
                    if self.asset_registry.contains(*neighbour) {
                        affected_ids.insert(*neighbour);
                    }
                }
            }
        }
        let mut pre_remove_meta: std::collections::HashMap<AssetId, AssetMetadata> =
            std::collections::HashMap::new();
        for id in &affected_ids {
            if let Some(meta) = self.asset_registry.get(*id) {
                pre_remove_meta.insert(*id, meta.clone());
            }
        }

        let mut snapshot: Vec<crate::asset_database::StoredAsset> = Vec::new();
        for id in &snapshot_ids {
            if let Some(asset) = self.asset_registry.remove(*id) {
                snapshot.push(asset);
            }
        }

        let mut metadata = AssetMetadata::new(
            asset_id,
            asset_name,
            asset_type,
            source_path.to_path_buf(),
            internal_path,
        );
        metadata.revision = new_revision;
        metadata.load_state = AssetLoadState::Loading;

        let import_outcome = {
            let mut context = ImportContext::new(
                &mut self.asset_registry,
                &mut self.asset_storage,
                source_path,
                asset_id,
                &mut metadata,
            );
            self.registry.import_file(&mut context)
        };

        // F10: an `Ok` result carrying errors is a failed import —
        // treat it exactly like an `Err` (restore + surface the
        // first error) instead of registering a `Failed` root over
        // the restored snapshot.
        let import_outcome: Result<ImportResult, ImportError> = match import_outcome {
            Ok(result) if result.errors.is_empty() => Ok(result),
            Ok(mut result) => Err(ImportError::new(
                result
                    .errors
                    .drain(..)
                    .next()
                    .unwrap_or_else(|| "import failed".to_string()),
                source_path,
                "import_pipeline",
            )),
            Err(error) => Err(error),
        };

        let mut result = match import_outcome {
            Ok(result) => result,
            Err(error) => {
                // Transactional restore: drop anything the failed
                // import registered for this source that was not in
                // the snapshot (including its payload files), then
                // re-register every snapshot entry with its
                // pre-removal metadata, restore neighbours' edge
                // lists exactly, and re-store snapshot payload
                // files (the importer's rollback may have deleted
                // payloads stored under the same derived ids).
                let partial_ids: Vec<AssetId> = self
                    .asset_registry
                    .iter()
                    .filter(|(id, meta)| {
                        !snapshot_id_set.contains(id)
                            && source_matches_tiered_at(
                                self.project_root.as_deref(),
                                &meta.source_path,
                                source_path,
                            )
                    })
                    .map(|(id, _)| *id)
                    .collect();
                for id in partial_ids {
                    self.asset_registry.remove(id);
                    if let Err(e) = self.asset_storage.remove_asset(id) {
                        tracing::warn!(
                            asset_id = %id,
                            error = %e,
                            "failed to remove orphaned payload from failed import"
                        );
                    }
                }
                let snapshot_payloads: Vec<(AssetId, AssetType)> = snapshot
                    .iter()
                    .filter(|asset| asset.data.is_some())
                    .map(|asset| {
                        let asset_type = pre_remove_meta
                            .get(&asset.metadata.id)
                            .map(|meta| meta.asset_type)
                            .unwrap_or(asset.metadata.asset_type);
                        (asset.metadata.id, asset_type)
                    })
                    .collect();
                for asset in snapshot {
                    let id = asset.metadata.id;
                    let restored_metadata = match pre_remove_meta.get(&id) {
                        Some(meta) => meta.clone(),
                        None => asset.metadata,
                    };
                    // P5.2.5.1: snapshot restore is intentionally NOT
                    // `try_register`. The entries were removed moments
                    // ago by this very reimport, so their unique
                    // internal paths are normally free; if a foreign
                    // owner claimed one in the meantime (corrupt DB),
                    // the record is still restored (identity + payload
                    // fidelity beats losing the asset) and `register`
                    // keeps the foreign mapping while recording the
                    // conflict — the owner is never stolen from, and
                    // the conflict stays diagnosable, never silent.
                    self.asset_registry.register(restored_metadata, asset.data);
                }
                for meta in pre_remove_meta.values() {
                    if snapshot_id_set.contains(&meta.id) {
                        continue;
                    }
                    self.asset_registry.replace_metadata(meta.clone());
                }
                for (id, asset_type) in &snapshot_payloads {
                    let serialized: Option<Result<String, ron::Error>> = match asset_type {
                        AssetType::Mesh => self
                            .asset_registry
                            .get_data::<crate::gltf_importer::MeshData>(*id)
                            .map(|data| ron::to_string(data)),
                        AssetType::Material => self
                            .asset_registry
                            .get_data::<crate::gltf_importer::MaterialData>(*id)
                            .map(|data| ron::to_string(data)),
                        AssetType::Texture => self
                            .asset_registry
                            .get_data::<crate::gltf_importer::TextureData>(*id)
                            .map(|data| ron::to_string(data)),
                        AssetType::Node => self
                            .asset_registry
                            .get_data::<crate::gltf_importer::NodeData>(*id)
                            .map(|data| ron::to_string(data)),
                        AssetType::Scene => self
                            .asset_registry
                            .get_data::<crate::gltf_importer::SceneData>(*id)
                            .map(|data| ron::to_string(data)),
                        _ => None,
                    };
                    match serialized {
                        Some(Ok(bytes)) => {
                            if let Err(e) =
                                self.asset_storage
                                    .store_asset(*id, *asset_type, bytes.as_bytes())
                            {
                                tracing::warn!(
                                    asset_id = %id,
                                    asset_type = ?asset_type,
                                    error = %e,
                                    "failed to restore payload file after failed reimport"
                                );
                            }
                        }
                        Some(Err(e)) => {
                            tracing::warn!(
                                asset_id = %id,
                                asset_type = ?asset_type,
                                error = %e,
                                "failed to serialize snapshot payload for restore after failed reimport"
                            );
                        }
                        None => {
                            tracing::warn!(
                                asset_id = %id,
                                asset_type = ?asset_type,
                                "snapshot payload has no restorable concrete data after re-register; payload file not restored"
                            );
                        }
                    }
                }
                return Err(error);
            }
        };

        metadata.load_state = if result.errors.is_empty() {
            AssetLoadState::Loaded
        } else {
            AssetLoadState::Failed
        };
        metadata.import_info = Some(ImportInfo {
            importer_version: self.get_importer_version(source_path),
            source_hash: crate::asset_storage::compute_file_hash(source_path).unwrap_or_default(),
            import_time: std::time::SystemTime::now(),
            source_path: source_path.to_path_buf(),
            dependencies: result.dependencies.clone(),
            warnings: result.warnings.clone(),
            errors: result.errors.clone(),
        });
        metadata.dependencies = result.dependencies.clone();

        // P5.2.5.1: the new root must never publish as a half-mapped
        // record. On a unique internal-path conflict the old root
        // was already removed pre-import, so restore the snapshot
        // exactly like the failure path above instead of leaving a
        // partial registration behind. (Restore uses infallible
        // `register` for the same reason as the failure path.)
        if let Err(conflict) = self.asset_registry.try_register(metadata, None) {
            let partial_ids: Vec<AssetId> = self
                .asset_registry
                .iter()
                .filter(|(id, meta)| {
                    !snapshot_id_set.contains(id)
                        && source_matches_tiered_at(
                            self.project_root.as_deref(),
                            &meta.source_path,
                            source_path,
                        )
                })
                .map(|(id, _)| *id)
                .collect();
            for id in partial_ids {
                self.asset_registry.remove(id);
            }
            for asset in snapshot {
                let restored_metadata = match pre_remove_meta.get(&asset.metadata.id) {
                    Some(meta) => meta.clone(),
                    None => asset.metadata,
                };
                self.asset_registry.register(restored_metadata, asset.data);
            }
            for meta in pre_remove_meta.values() {
                if snapshot_id_set.contains(&meta.id) {
                    continue;
                }
                self.asset_registry.replace_metadata(meta.clone());
            }
            return Err(ImportError::new(
                conflict.to_string(),
                source_path,
                "import_pipeline",
            ));
        }

        // P5.2.3 shrink purge (success commit only): payload files of
        // snapshot sub-assets the new import no longer produces must
        // be deleted, or they leak in storage forever (their registry
        // records already vanished pre-import). This runs strictly
        // after the new root is registered; the failure/restore path
        // above never reaches here. A cleanup failure must not fail
        // the import, but is surfaced via `result.warnings`.
        let result_dependencies: std::collections::HashSet<AssetId> =
            result.dependencies.iter().copied().collect();
        let mut stale_ids: Vec<AssetId> = snapshot_id_set
            .difference(&result_dependencies)
            .copied()
            .filter(|id| *id != asset_id)
            .collect();
        stale_ids.sort_by_key(|id| id.0.as_u128());

        let mut kept_shared_ids: std::collections::HashSet<AssetId> =
            std::collections::HashSet::new();
        if !stale_ids.is_empty() {
            let stale_set: std::collections::HashSet<AssetId> = stale_ids.iter().copied().collect();
            let mut deleted = 0usize;
            let mut kept_shared = 0usize;
            let mut failed = 0usize;
            for stale_id in &stale_ids {
                // Shared-dependency guard: never delete a payload that
                // a still-registered asset outside the stale set
                // depends on. Post-commit edges are consulted first.
                // External (non-snapshot) neighbours additionally keep
                // their pre-removal edges: the snapshot removal above
                // strips those edges mechanically even though the
                // neighbour itself was never reimported, so its
                // post-commit edge list no longer shows the reference.
                // Snapshot survivors are excluded from the pre-removal
                // check — their new edges were chosen by this import.
                let shared = self.asset_registry.iter().any(|(other_id, meta)| {
                    !stale_set.contains(other_id) && meta.dependencies.contains(stale_id)
                }) || pre_remove_meta.iter().any(|(other_id, meta)| {
                    !snapshot_id_set.contains(other_id)
                        && !stale_set.contains(other_id)
                        && self.asset_registry.contains(*other_id)
                        && meta.dependencies.contains(stale_id)
                });
                if shared {
                    kept_shared += 1;
                    kept_shared_ids.insert(*stale_id);
                    continue;
                }
                match self.asset_storage.remove_asset(*stale_id) {
                    Ok(_) => deleted += 1,
                    Err(e) => {
                        failed += 1;
                        tracing::warn!(
                            asset_id = %stale_id,
                            error = %e,
                            "failed to remove stale payload after shrink reimport"
                        );
                        result.warnings.push(format!(
                            "failed to remove stale payload for {stale_id}: {e}"
                        ));
                    }
                }
            }
            tracing::info!(
                stale = stale_ids.len(),
                deleted,
                kept_shared,
                failed,
                "reimport shrink purge complete"
            );
        }

        // P5.2.3 orphan sweep (import-time only, success commit): catch
        // payload files the purge could not remove by id (unindexed
        // files, earlier crashes). Kept-shared payloads stay live for
        // this sweep so it cannot undo the guard above.
        let mut live_ids: std::collections::HashSet<AssetId> =
            self.asset_registry.all_ids().into_iter().collect();
        live_ids.extend(kept_shared_ids.iter().copied());
        let report = self.asset_storage.cleanup_orphans(&live_ids);
        if report.removed > 0 || report.failed > 0 {
            tracing::info!(
                examined = report.examined,
                orphaned = report.orphaned,
                removed = report.removed,
                failed = report.failed,
                skipped = report.skipped,
                "orphan sweep after reimport complete"
            );
        }
        if report.failed > 0 {
            result.warnings.push(format!(
                "orphan sweep after reimport reported {} failure(s); see logs",
                report.failed
            ));
        }

        Ok(result)
    }

    /// Determine asset type from file extension
    fn determine_asset_type(&self, path: &Path) -> AssetType {
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            if let Some(importer) = self.registry.find_by_extension(ext) {
                return importer.asset_type();
            }
        }
        AssetType::Other
    }

    /// Get importer version for a file
    fn get_importer_version(&self, path: &Path) -> u32 {
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            if let Some(importer) = self.registry.find_by_extension(ext) {
                return importer.version();
            }
        }
        0
    }

    /// Generate project-relative managed internal path for asset,
    /// matching `ProjectPaths::imported_root` (`Assets/Imported/<Type>/<id>.asset`).
    pub fn generate_internal_path(asset_id: AssetId, asset_type: AssetType) -> PathBuf {
        let type_dir = match asset_type {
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
        };
        PathBuf::from(format!("Assets/Imported/{}/{}.asset", type_dir, asset_id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn importer_registry_basic() {
        let registry = ImporterRegistry::new();

        // We can't easily test with a real importer without implementing one
        // This just tests the registry structure
        assert!(registry.all().is_empty());
        assert!(registry.find_by_extension("gltf").is_none());
    }

    #[test]
    fn import_error_display() {
        let err = ImportError::new("Test error", Path::new("test.gltf"), "TestImporter");
        let display = format!("{}", err);
        assert!(display.contains("TestImporter"));
        assert!(display.contains("test.gltf"));
        assert!(display.contains("Test error"));
    }

    #[test]
    fn reimport_preserves_asset_id_and_prevents_duplicates() {
        use crate::asset_database::AssetRegistry;

        let temp = TempDir::new().unwrap();
        let source = temp.path().join("model.gltf");
        // Write a minimal valid glTF document (non-indexed triangle).
        fs::write(
            &source,
            r#"{
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0, "name": "Triangle"}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
                "buffers": [{"uri": "data:application/octet-stream;base64,AAAAAAAAgD8AAAAAAAAAQAAAQEAAAIA/AAAAQAAAAAAAAAAA", "byteLength": 36}],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962}],
                "accessors": [{"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,1]}]
            }"#,
        )
        .unwrap();

        let mut config = crate::asset_storage::AssetStorageConfig::default();
        config.project_root = temp.path().to_path_buf();
        config.imported_dir = temp.path().join("Imported");
        config.cache_dir = temp.path().join("Cache");
        let storage = AssetStorage::new(config).unwrap();
        let mut pipeline =
            crate::asset_importer::ImportPipeline::new(AssetRegistry::new(), storage);
        pipeline.register_importer(Box::new(crate::gltf_importer::GltfImporter));

        // First import
        let first = pipeline.import_file(&source).unwrap();
        let first_id = first.asset_id;

        // Asset registered (model plus its sub-assets: meshes, nodes, scenes)
        let count_after_first = pipeline.asset_registry.len();
        assert!(count_after_first >= 1);
        assert!(pipeline.asset_registry.contains(first_id));
        assert_eq!(
            pipeline.asset_registry.find_by_source_path(&source),
            Some(first_id)
        );

        // Second import should be rejected (already imported)
        let second = pipeline.import_file(&source);
        assert!(second.is_err());

        // Reimport preserves the asset ID and does not create a duplicate
        let reimported = pipeline.reimport_file(&source).unwrap();
        assert_eq!(reimported.asset_id, first_id);
        assert_eq!(
            pipeline.asset_registry.len(),
            count_after_first,
            "reimport must not create duplicate asset records"
        );
    }

    #[test]
    fn import_failure_registers_no_root_or_subassets() {
        use crate::asset_database::AssetRegistry;

        let temp = TempDir::new().unwrap();
        let source = temp.path().join("corrupt.gltf");
        fs::write(&source, b"this is not a valid gltf document").unwrap();

        let mut config = crate::asset_storage::AssetStorageConfig::default();
        config.project_root = temp.path().to_path_buf();
        config.imported_dir = temp.path().join("Imported");
        config.cache_dir = temp.path().join("Cache");
        let storage = AssetStorage::new(config).unwrap();
        let mut pipeline =
            crate::asset_importer::ImportPipeline::new(AssetRegistry::new(), storage);
        pipeline.register_importer(Box::new(crate::gltf_importer::GltfImporter));

        let result = pipeline.import_file(&source);
        assert!(
            result.is_err(),
            "corrupt gltf must fail the pipeline import"
        );
        assert!(
            pipeline.asset_registry.is_empty(),
            "a failed import must leave no root or sub-asset registrations"
        );
        assert_eq!(pipeline.asset_registry.find_by_source_path(&source), None);
    }

    // --- RE-005 Phase 4: restart stability (B1) + failed reimport
    // restore (B4) -------------------------------------------------

    fn sorted_ids(registry: &crate::asset_database::AssetRegistry) -> Vec<AssetId> {
        let mut ids: Vec<AssetId> = registry.all_ids();
        ids.sort_by_key(|id| id.0.as_u128());
        ids
    }

    fn import_save_load_fixture(
        temp: &TempDir,
    ) -> (
        std::path::PathBuf,
        AssetId,
        Vec<AssetId>,
        crate::asset_database::AssetRegistry,
    ) {
        let source = crate::test_support::write_two_mesh_gltf(temp.path());
        let mut pipeline = crate::asset_importer::ImportPipeline::new(
            crate::asset_database::AssetRegistry::new(),
            crate::test_support::temp_storage(temp.path()),
        );
        pipeline.register_importer(Box::new(crate::gltf_importer::GltfImporter));
        let first = pipeline.import_file(&source).expect("fixture must import");
        let root = first.asset_id;
        let ids_before = sorted_ids(&pipeline.asset_registry);

        let db_path = temp.path().join("asset_database.ron");
        crate::asset_database::AssetDatabase {
            registry: std::mem::take(&mut pipeline.asset_registry),
            ..Default::default()
        }
        .save_to_file(&db_path)
        .expect("database must save");

        let fresh_storage = crate::test_support::temp_storage(temp.path());
        let loaded = crate::asset_database::AssetDatabase::load_from_file_with_storage(
            &db_path,
            &fresh_storage,
        )
        .expect("database must reload after restart");
        (source, root, ids_before, loaded.registry)
    }

    #[test]
    fn reimport_after_restart_preserves_root_and_subasset_ids() {
        let temp = TempDir::new().unwrap();
        let (source, root, ids_before, fresh_registry) = import_save_load_fixture(&temp);
        assert!(fresh_registry.contains(root));

        let mut pipeline = crate::asset_importer::ImportPipeline::new(
            fresh_registry,
            crate::test_support::temp_storage(temp.path()),
        );
        pipeline.register_importer(Box::new(crate::gltf_importer::GltfImporter));
        let reimported = pipeline
            .reimport_file(&source)
            .expect("reimport after restart must succeed");
        assert_eq!(reimported.asset_id, root, "B1: same Model root id");
        assert_eq!(
            sorted_ids(&pipeline.asset_registry),
            ids_before,
            "B1: same sub-asset ids after restart reimport"
        );
    }

    #[test]
    fn failed_reimport_after_restart_restores_previous_assets() {
        use crate::asset_database::derive_sub_asset_id;
        use crate::gltf_importer::MeshData;

        let temp = TempDir::new().unwrap();
        let (source, root, ids_before, fresh_registry) = import_save_load_fixture(&temp);

        fs::write(&source, b"garbage, definitely not glTF").unwrap();

        let mut pipeline = crate::asset_importer::ImportPipeline::new(
            fresh_registry,
            crate::test_support::temp_storage(temp.path()),
        );
        pipeline.register_importer(Box::new(crate::gltf_importer::GltfImporter));
        let failed = pipeline.reimport_file(&source);
        assert!(failed.is_err(), "corrupt source must fail reimport");

        // B4: the pre-import registry (root + sub-assets, payloads
        // included) is restored instead of being left empty.
        assert_eq!(sorted_ids(&pipeline.asset_registry), ids_before);
        assert!(pipeline.asset_registry.contains(root));
        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        assert!(
            pipeline
                .asset_registry
                .get_data::<MeshData>(mesh_id)
                .is_some(),
            "restored mesh payload must survive the failed reimport"
        );
    }

    // --- Independent-review fixes F1/F2: B4 restore fidelity -----

    fn sorted_edge_list(ids: &[AssetId]) -> Vec<AssetId> {
        let mut ids: Vec<AssetId> = ids.to_vec();
        ids.sort_by_key(|id| id.0.as_u128());
        ids.dedup();
        ids
    }

    fn all_edges(
        registry: &crate::asset_database::AssetRegistry,
    ) -> std::collections::HashMap<AssetId, (Vec<AssetId>, Vec<AssetId>)> {
        registry
            .all_ids()
            .into_iter()
            .map(|id| {
                (
                    id,
                    (
                        sorted_edge_list(&registry.get_dependencies(id)),
                        sorted_edge_list(&registry.get_dependents(id)),
                    ),
                )
            })
            .collect()
    }

    #[test]
    fn failed_reimport_restores_all_dependency_edges() {
        use crate::asset_database::{AssetMetadata, AssetType};

        let temp = TempDir::new().unwrap();
        let source = crate::test_support::write_two_mesh_gltf(temp.path());
        let mut pipeline = crate::asset_importer::ImportPipeline::new(
            crate::asset_database::AssetRegistry::new(),
            crate::test_support::temp_storage(temp.path()),
        );
        pipeline.register_importer(Box::new(crate::gltf_importer::GltfImporter));
        let root = pipeline
            .import_file(&source)
            .expect("fixture must import")
            .asset_id;

        // Neighbour outside the snapshot set (different source)
        // depending on the root: `registry.remove(root)` during the
        // failed reimport strips this edge, so faithful restore must
        // bring it back with pre-removal metadata (F1/F2).
        let neighbour = AssetId::new();
        pipeline.asset_registry.register(
            AssetMetadata::new(
                neighbour,
                "level".to_string(),
                AssetType::Scene,
                Path::new("assets/scenes/level.ron").to_path_buf(),
                Path::new("Scenes/level.asset").to_path_buf(),
            ),
            None,
        );
        pipeline.asset_registry.add_dependency(neighbour, root);

        let ids_before = sorted_ids(&pipeline.asset_registry);
        let edges_before = all_edges(&pipeline.asset_registry);
        let root_deps_before = sorted_edge_list(&pipeline.asset_registry.get_dependencies(root));
        assert!(
            edges_before[&neighbour].0.contains(&root),
            "neighbour edge must exist before corruption"
        );

        fs::write(&source, b"garbage, definitely not glTF").unwrap();
        let failed = pipeline.reimport_file(&source);
        assert!(failed.is_err(), "corrupt source must fail reimport");

        assert_eq!(sorted_ids(&pipeline.asset_registry), ids_before);
        assert_eq!(
            sorted_edge_list(&pipeline.asset_registry.get_dependencies(root)),
            root_deps_before,
            "root dependencies must be restored exactly"
        );
        assert_eq!(
            all_edges(&pipeline.asset_registry),
            edges_before,
            "every asset's dependencies/dependents must match pre-import"
        );
    }

    #[test]
    fn p5251_failed_reimport_rollback_is_safe_with_foreign_internal_path_owner() {
        use crate::asset_database::{AssetMetadata, AssetType};
        use std::path::{Path, PathBuf};

        let temp = TempDir::new().unwrap();
        let source = crate::test_support::write_two_mesh_gltf(temp.path());
        let mut pipeline = crate::asset_importer::ImportPipeline::new(
            crate::asset_database::AssetRegistry::new(),
            crate::test_support::temp_storage(temp.path()),
        );
        pipeline.register_importer(Box::new(crate::gltf_importer::GltfImporter));
        let root = pipeline
            .import_file(&source)
            .expect("fixture must import")
            .asset_id;

        // Corrupt-DB stand-in: a foreign record already claims the
        // root's unique internal path. Infallible `register` keeps
        // the root as owner and records the conflict; the foreign
        // record records it for the assertions below.
        let root_meta = pipeline
            .asset_registry
            .get(root)
            .cloned()
            .expect("root registered");
        let foreign = AssetId::new();
        pipeline.asset_registry.register(
            AssetMetadata::new(
                foreign,
                "foreign".to_string(),
                AssetType::Scene,
                Path::new("assets/scenes/foreign.ron").to_path_buf(),
                root_meta.internal_path.clone(),
            ),
            None,
        );
        assert_eq!(
            pipeline
                .asset_registry
                .find_by_internal_path(&root_meta.internal_path),
            Some(root),
            "pre-condition: root is still the mapping owner, foreign is the challenger"
        );
        assert_eq!(pipeline.asset_registry.conflicts().len(), 1);

        // Neighbour outside the snapshot (different source) with an
        // edge onto the root: `remove(root)` strips that edge, so the
        // rollback must bring it back via pre-removal metadata.
        let neighbour = AssetId::new();
        pipeline.asset_registry.register(
            AssetMetadata::new(
                neighbour,
                "neighbour".to_string(),
                AssetType::Mesh,
                Path::new("assets/models/other.gltf").to_path_buf(),
                PathBuf::from("Imported/Meshes/neighbour.asset"),
            ),
            None,
        );
        pipeline.asset_registry.add_dependency(neighbour, root);

        let ids_before = sorted_ids(&pipeline.asset_registry);
        let edges_before = all_edges(&pipeline.asset_registry);

        // (A) FAILED reimport (corrupt source): the pre-import
        // snapshot must be restored exactly, the foreign record and
        // the neighbour must survive untouched, and the root must
        // keep owning its unique mapping (P5.2.5.1 rollback safety).
        fs::write(&source, b"garbage, definitely not glTF").unwrap();
        let failed = pipeline.reimport_file(&source);
        assert!(failed.is_err(), "corrupt source must fail reimport");
        assert_eq!(
            sorted_ids(&pipeline.asset_registry),
            ids_before,
            "snapshot + foreign + neighbour must all survive the rollback"
        );
        assert_eq!(
            all_edges(&pipeline.asset_registry),
            edges_before,
            "dependency edges must match pre-import exactly"
        );
        assert_eq!(
            pipeline
                .asset_registry
                .find_by_internal_path(&root_meta.internal_path),
            Some(root),
            "root keeps its unique mapping through the restore"
        );
        assert!(
            pipeline.asset_registry.contains(foreign),
            "foreign record untouched by the rollback"
        );

        // (B) VALID reimport with the foreign challenger still
        // present: `reimport_file` resolves the existing root by
        // tiered source matching, so the preserved root id keeps
        // owning its internal path; the registration succeeds and
        // never steals or silently overwrites the foreign record.
        // No new conflict is introduced by the reimport itself.
        let _ = crate::test_support::write_two_mesh_gltf(temp.path());
        let result = pipeline
            .reimport_file(&source)
            .expect("valid fixture must reimport");
        assert_eq!(result.asset_id, root, "root identity preserved");
        assert!(pipeline.asset_registry.contains(root));
        assert!(pipeline.asset_registry.contains(foreign));
        assert_eq!(
            pipeline
                .asset_registry
                .find_by_internal_path(&root_meta.internal_path),
            Some(root)
        );
        assert_eq!(
            pipeline.asset_registry.conflicts().len(),
            1,
            "only the pre-existing corrupt-DB conflict remains"
        );
    }

    #[test]
    fn failed_reimport_with_storage_failure_restores_payload_files() {
        use crate::asset_database::{AssetType, derive_sub_asset_id};
        use crate::gltf_importer::{MaterialData, MeshData, TextureData};

        let temp = TempDir::new().unwrap();
        let source = crate::test_support::write_two_mesh_gltf(temp.path());
        let mut pipeline = crate::asset_importer::ImportPipeline::new(
            crate::asset_database::AssetRegistry::new(),
            crate::test_support::temp_storage(temp.path()),
        );
        pipeline.register_importer(Box::new(crate::gltf_importer::GltfImporter));
        let root = pipeline
            .import_file(&source)
            .expect("fixture must import")
            .asset_id;

        let mesh_a0 = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mesh_b = derive_sub_asset_id(root, "mesh", 1, Some(0));
        let mat0 = derive_sub_asset_id(root, "material", 0, None);
        let tex0 = derive_sub_asset_id(root, "texture", 0, None);

        // Fail MeshB's store deterministically: textures,
        // materials and MeshA store + register first, MeshB fails,
        // and the importer rollback deletes the already-stored
        // payload files. The B4 restore must re-store them.
        pipeline
            .asset_storage
            .fail_store_at(mesh_b, AssetType::Mesh);

        let failed = pipeline.reimport_file(&source);
        assert!(failed.is_err(), "blocked storage must fail the reimport");

        // (a) In-memory snapshot payloads are restored.
        assert!(
            pipeline
                .asset_registry
                .get_data::<MeshData>(mesh_a0)
                .is_some(),
            "MeshA payload must be restored in memory"
        );
        // Files rolled back mid-import were re-stored by the restore.
        assert!(
            pipeline
                .asset_storage
                .load_asset(mesh_a0, AssetType::Mesh)
                .is_ok(),
            "MeshA payload file must be re-stored after rollback deleted it"
        );
        assert!(
            pipeline
                .asset_storage
                .load_asset(tex0, AssetType::Texture)
                .is_ok(),
            "texture payload file must be re-stored after rollback deleted it"
        );

        // (b) A fresh registry loaded from the saved DB + same
        // storage (restart) sees the restored payloads.
        let db_path = temp.path().join("asset_database.ron");
        crate::asset_database::AssetDatabase {
            registry: std::mem::take(&mut pipeline.asset_registry),
            ..Default::default()
        }
        .save_to_file(&db_path)
        .expect("database must save");
        let fresh_storage = crate::test_support::temp_storage(temp.path());
        let loaded = crate::asset_database::AssetDatabase::load_from_file_with_storage(
            &db_path,
            &fresh_storage,
        )
        .expect("database must reload");
        assert!(loaded.registry.contains(root));
        assert!(
            loaded.registry.get_data::<MeshData>(mesh_a0).is_some(),
            "MeshA payload must survive save/load after storage-failure restore"
        );
        assert!(
            loaded.registry.get_data::<MeshData>(mesh_b).is_some(),
            "MeshB payload (pre-existing file) must survive save/load"
        );
        assert!(loaded.registry.get_data::<MaterialData>(mat0).is_some());
        assert!(loaded.registry.get_data::<TextureData>(tex0).is_some());
    }

    // --- RE-005 P5.2.1: transactional reimport & identity matching --

    /// Import the two-mesh fixture through an ABSOLUTE source path,
    /// save the DB and reload it with storage (simulated restart), so
    /// every registration keeps its absolute `source_path`. Returns
    /// (abs source, CWD-relative source, root, sorted ids, edges,
    /// loaded registry). The temp dir lives under the CWD
    /// (`temp_dir_in_project`) so the relative query resolves on disk
    /// the way a project-relative editor path would.
    fn legacy_absolute_restart_fixture(
        temp: &TempDir,
    ) -> (
        PathBuf,
        PathBuf,
        AssetId,
        Vec<AssetId>,
        std::collections::HashMap<AssetId, (Vec<AssetId>, Vec<AssetId>)>,
        crate::asset_database::AssetRegistry,
    ) {
        let assets_dir = temp.path().join("assets");
        fs::create_dir_all(&assets_dir).unwrap();
        let source_abs = crate::test_support::write_two_mesh_gltf(&assets_dir);
        let mut pipeline = ImportPipeline::new(
            crate::asset_database::AssetRegistry::new(),
            crate::test_support::temp_storage(temp.path()),
        );
        pipeline.register_importer(Box::new(crate::gltf_importer::GltfImporter));
        let root = pipeline
            .import_file(&source_abs)
            .expect("legacy fixture must import")
            .asset_id;
        let ids_before = sorted_ids(&pipeline.asset_registry);
        let edges_before = all_edges(&pipeline.asset_registry);

        let db_path = temp.path().join("asset_database.ron");
        crate::asset_database::AssetDatabase {
            registry: std::mem::take(&mut pipeline.asset_registry),
            ..Default::default()
        }
        .save_to_file(&db_path)
        .expect("database must save");
        let loaded = crate::asset_database::AssetDatabase::load_from_file_with_storage(
            &db_path,
            &crate::test_support::temp_storage(temp.path()),
        )
        .expect("database must reload after restart");
        let rel = source_abs
            .strip_prefix(std::env::current_dir().unwrap())
            .expect("fixture source must live under the CWD")
            .to_path_buf();
        (
            source_abs,
            rel,
            root,
            ids_before,
            edges_before,
            loaded.registry,
        )
    }

    fn legacy_pipeline(
        registry: crate::asset_database::AssetRegistry,
        temp: &TempDir,
    ) -> ImportPipeline {
        let mut pipeline =
            ImportPipeline::new(registry, crate::test_support::temp_storage(temp.path()));
        pipeline.register_importer(Box::new(crate::gltf_importer::GltfImporter));
        pipeline
    }

    #[test]
    fn failed_reimport_normalized_spelling_restores() {
        use crate::asset_database::derive_sub_asset_id;
        use crate::gltf_importer::MeshData;

        let temp = crate::test_support::temp_dir_in_project();
        let assets_dir = temp.path().join("assets");
        fs::create_dir_all(&assets_dir).unwrap();
        let source_abs = crate::test_support::write_two_mesh_gltf(&assets_dir);
        let rel = source_abs
            .strip_prefix(std::env::current_dir().unwrap())
            .expect("fixture source must live under the CWD")
            .to_path_buf();

        let mut pipeline = legacy_pipeline(crate::asset_database::AssetRegistry::new(), &temp);
        // Registered through the relative spelling.
        let root = pipeline
            .import_file(&rel)
            .expect("relative fixture must import")
            .asset_id;
        let ids_before = sorted_ids(&pipeline.asset_registry);
        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));

        fs::write(&source_abs, b"garbage, definitely not glTF").unwrap();

        // `./`-prefixed + backslash query: normalized tier, not exact.
        let dot_query = format!("./{}", rel.display());
        let failed = pipeline.reimport_file(Path::new(&dot_query));
        assert!(failed.is_err(), "corrupt source must fail reimport");
        assert_eq!(sorted_ids(&pipeline.asset_registry), ids_before);
        assert!(
            pipeline
                .asset_registry
                .get_data::<MeshData>(mesh_id)
                .is_some(),
            "normalized-spelling failure must restore the mesh payload"
        );

        // Backslash-spelled query resolves the same registration.
        let backslash_query = rel.to_string_lossy().replace('/', "\\");
        let failed = pipeline.reimport_file(Path::new(&backslash_query));
        assert!(failed.is_err(), "corrupt source must fail reimport");
        assert_eq!(sorted_ids(&pipeline.asset_registry), ids_before);
        assert!(
            pipeline
                .asset_registry
                .get_data::<MeshData>(mesh_id)
                .is_some(),
            "backslash-spelling failure must restore the mesh payload"
        );
    }

    #[test]
    fn failed_reimport_legacy_absolute_restores_all() {
        use crate::asset_database::{AssetType, derive_sub_asset_id};
        use crate::gltf_importer::MeshData;

        let temp = crate::test_support::temp_dir_in_project();
        let (source_abs, rel, root, ids_before, edges_before, loaded_registry) =
            legacy_absolute_restart_fixture(&temp);
        // The simulated-restart registry keeps absolute source paths.
        assert_eq!(
            loaded_registry.get(root).map(|m| m.source_path.clone()),
            Some(source_abs.clone())
        );

        fs::write(&source_abs, b"garbage, definitely not glTF").unwrap();

        let mut pipeline = legacy_pipeline(loaded_registry, &temp);
        let failed = pipeline.reimport_file(&rel);
        assert!(failed.is_err(), "corrupt source must fail reimport");

        // Root + sub metadata, edges and payload files all intact —
        // the legacy-absolute snapshot must not come up empty.
        assert_eq!(sorted_ids(&pipeline.asset_registry), ids_before);
        assert_eq!(all_edges(&pipeline.asset_registry), edges_before);
        assert_eq!(
            pipeline
                .asset_registry
                .get(root)
                .map(|m| m.source_path.clone()),
            Some(source_abs),
            "root metadata must keep its pre-import source path"
        );
        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        assert!(
            pipeline
                .asset_storage
                .load_asset(mesh_id, AssetType::Mesh)
                .is_ok(),
            "mesh payload file must survive the failed legacy reimport"
        );
        assert!(
            pipeline
                .asset_registry
                .get_data::<MeshData>(mesh_id)
                .is_some(),
            "mesh payload must survive the failed legacy reimport"
        );
    }

    #[test]
    fn failed_legacy_reimport_payload_bytes_unchanged() {
        use crate::asset_database::{AssetType, derive_sub_asset_id};

        let temp = crate::test_support::temp_dir_in_project();
        let (source_abs, rel, root, ids_before, _edges, loaded_registry) =
            legacy_absolute_restart_fixture(&temp);

        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mat_id = derive_sub_asset_id(root, "material", 0, None);
        let tex_id = derive_sub_asset_id(root, "texture", 0, None);
        let probe = crate::test_support::temp_storage(temp.path());
        let bytes_before: Vec<(AssetId, AssetType, Vec<u8>)> = vec![
            (
                mesh_id,
                AssetType::Mesh,
                probe.load_asset(mesh_id, AssetType::Mesh).unwrap(),
            ),
            (
                mat_id,
                AssetType::Material,
                probe.load_asset(mat_id, AssetType::Material).unwrap(),
            ),
            (
                tex_id,
                AssetType::Texture,
                probe.load_asset(tex_id, AssetType::Texture).unwrap(),
            ),
        ];

        // Prepare failure: the corrupted glTF is rejected before the
        // importer stores anything.
        fs::write(&source_abs, b"garbage, definitely not glTF").unwrap();
        let mut pipeline = legacy_pipeline(loaded_registry, &temp);
        let failed = pipeline.reimport_file(&rel);
        assert!(failed.is_err(), "corrupt source must fail reimport");
        assert_eq!(sorted_ids(&pipeline.asset_registry), ids_before);

        for (id, asset_type, before) in &bytes_before {
            let after = pipeline
                .asset_storage
                .load_asset(*id, *asset_type)
                .expect("payload file must still load after failed reimport");
            assert_eq!(
                &after, before,
                "payload bytes for {id} must be identical after prepare failure"
            );
        }
    }

    #[test]
    fn failed_reimport_storage_failure_with_legacy_registration_restores_payloads() {
        use crate::asset_database::{AssetType, derive_sub_asset_id};
        use crate::gltf_importer::MeshData;

        let temp = crate::test_support::temp_dir_in_project();
        let (_source_abs, rel, root, ids_before, edges_before, loaded_registry) =
            legacy_absolute_restart_fixture(&temp);

        let mesh_a0 = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mesh_b = derive_sub_asset_id(root, "mesh", 1, Some(0));
        let tex0 = derive_sub_asset_id(root, "texture", 0, None);

        // Fail MeshB's store deterministically (same pattern as the
        // exact-match storage-failure test): earlier sub-assets store
        // and register, MeshB fails, importer rollback deletes the
        // stored payload files under the derived ids.
        let mut pipeline = legacy_pipeline(loaded_registry, &temp);
        pipeline
            .asset_storage
            .fail_store_at(mesh_b, AssetType::Mesh);
        let failed = pipeline.reimport_file(&rel);
        assert!(failed.is_err(), "blocked storage must fail the reimport");

        assert_eq!(sorted_ids(&pipeline.asset_registry), ids_before);
        assert_eq!(all_edges(&pipeline.asset_registry), edges_before);
        assert!(
            pipeline
                .asset_registry
                .get_data::<MeshData>(mesh_a0)
                .is_some(),
            "MeshA payload must be restored in memory"
        );
        assert!(
            pipeline
                .asset_storage
                .load_asset(mesh_a0, AssetType::Mesh)
                .is_ok(),
            "MeshA payload file must be restored after rollback deleted it"
        );
        assert!(
            pipeline
                .asset_storage
                .load_asset(tex0, AssetType::Texture)
                .is_ok(),
            "texture payload file must be restored after rollback deleted it"
        );
    }

    #[test]
    fn successful_reimport_legacy_absolute_after_restart_preserves_root() {
        let temp = crate::test_support::temp_dir_in_project();
        let (_source_abs, rel, root, ids_before, _edges, loaded_registry) =
            legacy_absolute_restart_fixture(&temp);

        let mut pipeline = legacy_pipeline(loaded_registry, &temp);
        let reimported = pipeline
            .reimport_file(&rel)
            .expect("legacy relative reimport must succeed");
        assert_eq!(reimported.asset_id, root, "root id must be preserved");
        assert_eq!(sorted_ids(&pipeline.asset_registry), ids_before);
    }

    #[test]
    fn legacy_suffix_unique_reimport_preserves_root() {
        let temp = crate::test_support::temp_dir_in_project();
        let assets_dir = temp.path().join("assets");
        fs::create_dir_all(&assets_dir).unwrap();
        let source_abs = crate::test_support::write_two_mesh_gltf(&assets_dir);
        let rel = source_abs
            .strip_prefix(std::env::current_dir().unwrap())
            .expect("fixture source must live under the CWD")
            .to_path_buf();

        let mut pipeline = legacy_pipeline(crate::asset_database::AssetRegistry::new(), &temp);
        // Registered with the absolute spelling, in memory (no restart).
        let root = pipeline
            .import_file(&source_abs)
            .expect("absolute fixture must import")
            .asset_id;
        let ids_before = sorted_ids(&pipeline.asset_registry);

        // The relative query suffix-resolves the unique absolute root.
        let reimported = pipeline
            .reimport_file(&rel)
            .expect("suffix-resolved legacy reimport must succeed");
        assert_eq!(reimported.asset_id, root, "root id must be preserved");
        assert_eq!(sorted_ids(&pipeline.asset_registry), ids_before);
    }

    #[test]
    fn successful_legacy_reimport_new_payloads_loadable() {
        use crate::asset_database::{AssetType, derive_sub_asset_id};
        use crate::gltf_importer::MeshData;

        let temp = crate::test_support::temp_dir_in_project();
        let (_source_abs, rel, root, ids_before, _edges, loaded_registry) =
            legacy_absolute_restart_fixture(&temp);

        let mut pipeline = legacy_pipeline(loaded_registry, &temp);
        let reimported = pipeline
            .reimport_file(&rel)
            .expect("legacy reimport must succeed");
        assert_eq!(reimported.asset_id, root);
        assert_eq!(sorted_ids(&pipeline.asset_registry), ids_before);

        // Sub ids are exactly the ids derived from the preserved root,
        // and the new payloads load through registry + storage.
        for (kind, index, primitive, asset_type) in [
            ("mesh", 0u32, Some(0u32), AssetType::Mesh),
            ("mesh", 1u32, Some(0u32), AssetType::Mesh),
            ("material", 0u32, None, AssetType::Material),
            ("texture", 0u32, None, AssetType::Texture),
        ] {
            let sub_id = derive_sub_asset_id(root, kind, index, primitive);
            assert!(
                pipeline.asset_registry.contains(sub_id),
                "sub-asset {sub_id} ({kind}) must register under preserved root"
            );
            assert!(
                pipeline
                    .asset_storage
                    .load_asset(sub_id, asset_type)
                    .is_ok(),
                "new {kind} payload must load from storage"
            );
        }
        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        assert!(
            pipeline
                .asset_registry
                .get_data::<MeshData>(mesh_id)
                .is_some(),
            "new mesh payload must be in the registry"
        );
    }

    #[test]
    fn ambiguous_suffix_reimport_and_import_fail_without_mutation() {
        use crate::asset_database::{AssetType, derive_sub_asset_id};

        let temp = TempDir::new().unwrap();
        let mut pipeline = legacy_pipeline(crate::asset_database::AssetRegistry::new(), &temp);
        let mut roots = Vec::new();
        for proj in ["proj1", "proj2"] {
            let assets_dir = temp.path().join(proj).join("assets");
            fs::create_dir_all(&assets_dir).unwrap();
            let source_abs = crate::test_support::write_two_mesh_gltf(&assets_dir);
            let root = pipeline
                .import_file(&source_abs)
                .expect("both absolute fixtures must import")
                .asset_id;
            roots.push(root);
        }
        let ids_before = sorted_ids(&pipeline.asset_registry);
        let mesh_a = derive_sub_asset_id(roots[0], "mesh", 0, Some(0));
        assert!(
            pipeline
                .asset_storage
                .load_asset(mesh_a, AssetType::Mesh)
                .is_ok()
        );

        // `assets/hierarchy.gltf` suffix-matches both absolute roots.
        let query = Path::new("assets/hierarchy.gltf");

        let err = pipeline
            .reimport_file(query)
            .expect_err("ambiguous reimport must fail");
        assert!(err.recoverable, "ambiguity must be recoverable: {err}");
        assert!(
            err.message.contains("ambiguous"),
            "message must say ambiguous: {}",
            err.message
        );
        for root in &roots {
            assert!(
                err.message.contains(&root.to_string()),
                "message must list candidate {root}: {}",
                err.message
            );
        }
        assert_eq!(
            sorted_ids(&pipeline.asset_registry),
            ids_before,
            "ambiguous reimport must not mutate the registry"
        );
        assert!(
            pipeline
                .asset_storage
                .load_asset(mesh_a, AssetType::Mesh)
                .is_ok()
        );

        let err = pipeline
            .import_file(query)
            .expect_err("ambiguous import must fail");
        assert!(err.message.contains("ambiguous"), "{}", err.message);
        assert_eq!(
            sorted_ids(&pipeline.asset_registry),
            ids_before,
            "ambiguous import must not mint a new root"
        );
    }

    // --- RE-005 P5.2.3: shrink purge & orphan sweep -----------------

    /// Write the reduced one-mesh document (MeshA/MatA/texture only)
    /// over `path`, reusing the `data.bin`/`tex.png` siblings the
    /// two-mesh fixture already wrote into the same directory.
    fn write_reduced_one_mesh_gltf(path: &Path) {
        let bin_len = crate::test_support::two_mesh_bin().len();
        let document = serde_json::json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "NodeA", "mesh": 0}],
            "meshes": [{
                "name": "MeshA",
                "primitives": [{"attributes": {"POSITION": 0}, "material": 0}],
            }],
            "materials": [{
                "name": "MatA",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1, 1, 1, 1],
                    "baseColorTexture": {"index": 0},
                },
            }],
            "textures": [{"source": 0}],
            "images": [{"uri": "tex.png"}],
            "buffers": [{"uri": "data.bin", "byteLength": bin_len}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962}],
            "accessors": [{
                "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3,
                "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0],
            }],
        });
        fs::write(path, document.to_string()).unwrap();
    }

    fn two_mesh_pipeline(temp: &TempDir) -> (PathBuf, ImportPipeline, AssetId) {
        let source = crate::test_support::write_two_mesh_gltf(temp.path());
        let mut pipeline = ImportPipeline::new(
            crate::asset_database::AssetRegistry::new(),
            crate::test_support::temp_storage(temp.path()),
        );
        pipeline.register_importer(Box::new(crate::gltf_importer::GltfImporter));
        let root = pipeline
            .import_file(&source)
            .expect("two-mesh fixture must import")
            .asset_id;
        (source, pipeline, root)
    }

    /// Derived ids of the two-mesh fixture that exist only in the
    /// two-mesh composition (dropped by the reduced document):
    /// MeshB, MeshA's material-less second primitive, MatB, the
    /// synthesized default material, NodeB and NodeC.
    fn dropped_sub_assets(root: AssetId) -> Vec<(AssetId, AssetType)> {
        use crate::asset_database::derive_sub_asset_id;
        vec![
            (
                derive_sub_asset_id(root, "mesh", 0, Some(1)),
                AssetType::Mesh,
            ),
            (
                derive_sub_asset_id(root, "mesh", 1, Some(0)),
                AssetType::Mesh,
            ),
            (
                derive_sub_asset_id(root, "material", 1, None),
                AssetType::Material,
            ),
            (
                derive_sub_asset_id(root, "material", 2, None),
                AssetType::Material,
            ),
            (derive_sub_asset_id(root, "node", 1, None), AssetType::Node),
            (derive_sub_asset_id(root, "node", 2, None), AssetType::Node),
        ]
    }

    fn surviving_sub_assets(root: AssetId) -> Vec<(AssetId, AssetType)> {
        use crate::asset_database::derive_sub_asset_id;
        vec![
            (
                derive_sub_asset_id(root, "mesh", 0, Some(0)),
                AssetType::Mesh,
            ),
            (
                derive_sub_asset_id(root, "material", 0, None),
                AssetType::Material,
            ),
            (
                derive_sub_asset_id(root, "texture", 0, None),
                AssetType::Texture,
            ),
            (derive_sub_asset_id(root, "node", 0, None), AssetType::Node),
            (
                derive_sub_asset_id(root, "scene", 0, None),
                AssetType::Scene,
            ),
        ]
    }

    /// Every file under `dir` as (path, bytes), sorted — for
    /// byte-identical before/after payload comparisons.
    fn payload_file_set(dir: &Path) -> Vec<(String, Vec<u8>)> {
        fn walk(dir: &Path, out: &mut Vec<(String, Vec<u8>)>) {
            for entry in fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path, out);
                } else {
                    out.push((
                        path.to_string_lossy().into_owned(),
                        fs::read(&path).unwrap(),
                    ));
                }
            }
        }
        let mut out = Vec::new();
        if dir.exists() {
            walk(dir, &mut out);
        }
        out.sort();
        out
    }

    // --- RE-005 P5.2.6: dependency graph completeness --------------

    /// Symmetric, duplicate-free graph assertion over the whole
    /// registry (mirrors the asset_database test helper).
    fn assert_graph_symmetric_local(registry: &crate::asset_database::AssetRegistry) {
        for id in registry.all_ids() {
            let deps = registry.get_dependencies(id);
            let mut seen = std::collections::HashSet::new();
            for dep in &deps {
                assert!(seen.insert(*dep), "duplicate edge {id} -> {dep}");
                assert!(registry.contains(*dep), "dangling edge {id} -> {dep}");
                assert!(
                    registry.get_dependents(*dep).contains(&id),
                    "asymmetric edge {id} -> {dep}"
                );
            }
        }
    }

    #[test]
    fn p526_initial_import_builds_complete_dependency_graph() {
        use crate::asset_database::derive_sub_asset_id;

        let temp = TempDir::new().unwrap();
        let (_source, pipeline, root) = two_mesh_pipeline(&temp);
        let registry = &pipeline.asset_registry;

        let mat_a = derive_sub_asset_id(root, "material", 0, None);
        let mat_b = derive_sub_asset_id(root, "material", 1, None);
        let mat_default = derive_sub_asset_id(root, "material", 2, None);
        let tex0 = derive_sub_asset_id(root, "texture", 0, None);
        let mesh_a0 = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mesh_a1 = derive_sub_asset_id(root, "mesh", 0, Some(1));
        let mesh_b0 = derive_sub_asset_id(root, "mesh", 1, Some(0));
        let node_a = derive_sub_asset_id(root, "node", 0, None);
        let node_b = derive_sub_asset_id(root, "node", 1, None);
        let node_c = derive_sub_asset_id(root, "node", 2, None);
        let scene0 = derive_sub_asset_id(root, "scene", 0, None);

        // (1) Mesh -> Material: authored, authored, synthesized.
        assert_eq!(registry.get_dependencies(mesh_a0), vec![mat_a]);
        assert_eq!(registry.get_dependencies(mesh_a1), vec![mat_default]);
        assert_eq!(registry.get_dependencies(mesh_b0), vec![mat_b]);

        // Material -> Texture (MatA only in this fixture).
        assert_eq!(registry.get_dependencies(mat_a), vec![tex0]);
        assert_eq!(registry.get_dependencies(mat_b), Vec::<AssetId>::new());

        // Node -> primitive meshes + children.
        assert_eq!(
            registry.get_dependencies(node_a),
            vec![mesh_a0, mesh_a1, node_b]
        );
        assert_eq!(registry.get_dependencies(node_b), vec![mesh_b0]);
        assert_eq!(registry.get_dependencies(node_c), vec![mesh_b0]);

        // Scene(glTF) -> root nodes [0, 2].
        assert_eq!(registry.get_dependencies(scene0), vec![node_a, node_c]);

        // Root owns every sub-asset.
        let root_deps = sorted_edge_list(&registry.get_dependencies(root));
        for id in [
            mat_a,
            mat_b,
            mat_default,
            tex0,
            mesh_a0,
            mesh_a1,
            mesh_b0,
            node_a,
            node_b,
            node_c,
            scene0,
        ] {
            assert!(root_deps.contains(&id), "root must own {id}");
        }
        assert_graph_symmetric_local(registry);
    }

    #[test]
    fn p526_shrink_reimport_removes_stale_edges_and_keeps_survivors() {
        use crate::asset_database::derive_sub_asset_id;

        let temp = TempDir::new().unwrap();
        let (source, mut pipeline, root) = two_mesh_pipeline(&temp);

        let mat_a = derive_sub_asset_id(root, "material", 0, None);
        let tex0 = derive_sub_asset_id(root, "texture", 0, None);
        let mesh_a0 = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let dropped = dropped_sub_assets(root);

        // (4) Shrink to the one-mesh document.
        write_reduced_one_mesh_gltf(&source);
        pipeline
            .reimport_file(&source)
            .expect("shrink reimport must succeed");

        let registry = &pipeline.asset_registry;
        // Survivors keep their full edges.
        assert_eq!(registry.get_dependencies(mesh_a0), vec![mat_a]);
        assert_eq!(registry.get_dependencies(mat_a), vec![tex0]);
        // Dropped sub-assets are gone entirely — records, payloads
        // and every edge touching them.
        for (id, _) in &dropped {
            assert!(!registry.contains(*id), "dropped {id} must be unregistered");
        }
        let node_a = derive_sub_asset_id(root, "node", 0, None);
        let scene0 = derive_sub_asset_id(root, "scene", 0, None);
        assert_eq!(registry.get_dependencies(node_a), vec![mesh_a0]);
        assert_eq!(registry.get_dependencies(scene0), vec![node_a]);
        assert_graph_symmetric_local(registry);
    }

    #[test]
    fn p526_failed_reimport_restores_previous_graph_exactly() {
        let temp = TempDir::new().unwrap();
        let (source, mut pipeline, root) = two_mesh_pipeline(&temp);
        let _ = root;
        let edges_before = all_edges(&pipeline.asset_registry);

        // (5) Corrupt source mid-reimport: snapshot restore must
        // reproduce the exact pre-import graph.
        fs::write(&source, b"garbage, definitely not glTF").unwrap();
        let failed = pipeline.reimport_file(&source);
        assert!(failed.is_err(), "corrupt source must fail reimport");
        assert_eq!(all_edges(&pipeline.asset_registry), edges_before);
        assert_graph_symmetric_local(&pipeline.asset_registry);
    }

    #[test]
    fn p526_database_round_trip_preserves_complete_graph() {
        // (9)+(12): the graph is part of the serialized records, so
        // a save/load cycle (restart) restores it exactly.
        let temp = TempDir::new().unwrap();
        let (_source, mut pipeline, _root) = two_mesh_pipeline(&temp);
        let edges_before = all_edges(&pipeline.asset_registry);

        let db_path = temp.path().join("asset_database.ron");
        crate::asset_database::AssetDatabase {
            registry: std::mem::take(&mut pipeline.asset_registry),
            ..Default::default()
        }
        .save_to_file(&db_path)
        .expect("database must save");
        let loaded = crate::asset_database::AssetDatabase::load_from_file_with_storage(
            &db_path,
            &crate::test_support::temp_storage(temp.path()),
        )
        .expect("database must reload after restart");
        assert_eq!(all_edges(&loaded.registry), edges_before);
        assert_graph_symmetric_local(&loaded.registry);
    }

    #[test]
    fn shrink_reimport_purges_dropped_payloads() {
        let temp = TempDir::new().unwrap();
        let (source, mut pipeline, root) = two_mesh_pipeline(&temp);
        let dropped = dropped_sub_assets(root);
        let surviving = surviving_sub_assets(root);

        // Precondition: every dropped/surviving sub-asset is
        // registered with a loadable payload file.
        for (id, asset_type) in dropped.iter().chain(surviving.iter()) {
            assert!(
                pipeline.asset_registry.contains(*id),
                "fixture sub-asset {id} must be registered before shrink"
            );
            assert!(
                pipeline.asset_storage.load_asset(*id, *asset_type).is_ok(),
                "fixture payload for {id} must load before shrink"
            );
        }

        write_reduced_one_mesh_gltf(&source);
        let result = pipeline
            .reimport_file(&source)
            .expect("shrink reimport must succeed");
        assert_eq!(result.asset_id, root, "root id must be preserved");

        // Dropped derived ids vanished from the registry AND their
        // payload files are gone from storage.
        for (id, asset_type) in &dropped {
            assert!(
                !pipeline.asset_registry.contains(*id),
                "dropped sub-asset {id} must leave the registry"
            );
            assert!(
                pipeline.asset_storage.load_asset(*id, *asset_type).is_err(),
                "dropped payload for {id} must not load after purge"
            );
            assert!(
                !pipeline
                    .asset_storage
                    .get_asset_path(*id, *asset_type)
                    .exists(),
                "dropped payload file for {id} must be deleted"
            );
        }
        // Survivors stay registered, loadable, and exactly cover the
        // new root's dependencies.
        for (id, asset_type) in &surviving {
            assert!(
                pipeline.asset_registry.contains(*id),
                "surviving sub-asset {id} must stay registered"
            );
            assert!(
                pipeline.asset_storage.load_asset(*id, *asset_type).is_ok(),
                "surviving payload for {id} must still load"
            );
        }
        let mut root_deps = pipeline.asset_registry.get_dependencies(root);
        root_deps.sort_by_key(|id| id.0.as_u128());
        let mut survivor_ids: Vec<AssetId> = surviving.iter().map(|(id, _)| *id).collect();
        survivor_ids.sort_by_key(|id| id.0.as_u128());
        assert_eq!(root_deps, survivor_ids);
    }

    #[test]
    fn failed_shrink_reimport_preserves_all_payload_bytes() {
        let temp = TempDir::new().unwrap();
        let (source, mut pipeline, root) = two_mesh_pipeline(&temp);
        let ids_before = sorted_ids(&pipeline.asset_registry);
        let imported_dir = pipeline.asset_storage.config().imported_dir.clone();
        let files_before = payload_file_set(&imported_dir);
        assert!(!files_before.is_empty(), "fixture must store payloads");

        fs::write(&source, b"garbage, definitely not glTF").unwrap();
        let failed = pipeline.reimport_file(&source);
        assert!(failed.is_err(), "corrupt source must fail reimport");

        assert_eq!(sorted_ids(&pipeline.asset_registry), ids_before);
        assert!(pipeline.asset_registry.contains(root));
        assert_eq!(
            payload_file_set(&imported_dir),
            files_before,
            "every old payload file must be byte-identical after failed shrink"
        );
        for (id, asset_type) in dropped_sub_assets(root) {
            assert!(
                pipeline.asset_storage.load_asset(id, asset_type).is_ok(),
                "payload that shrink would have dropped ({id}) must survive failure"
            );
        }
    }

    #[test]
    fn failed_shrink_reimport_storage_failure_restores_dropped_payloads() {
        use crate::asset_database::derive_sub_asset_id;

        let temp = TempDir::new().unwrap();
        let (source, mut pipeline, root) = two_mesh_pipeline(&temp);
        let ids_before = sorted_ids(&pipeline.asset_registry);
        let mesh_a0 = derive_sub_asset_id(root, "mesh", 0, Some(0));

        write_reduced_one_mesh_gltf(&source);

        // Fail the surviving MeshA store so the shrink reimport fails
        // mid-import after the dropped sub-assets were purged.
        pipeline
            .asset_storage
            .fail_store_at(mesh_a0, AssetType::Mesh);

        let failed = pipeline.reimport_file(&source);
        assert!(
            failed.is_err(),
            "injected storage failure must fail the shrink reimport"
        );

        // Previous version fully restored — including payloads the
        // shrink would have dropped. Nothing was purged on failure.
        assert_eq!(sorted_ids(&pipeline.asset_registry), ids_before);
        for (id, asset_type) in dropped_sub_assets(root) {
            assert!(
                pipeline.asset_registry.contains(id),
                "dropped-by-shrink sub-asset {id} must be restored in registry"
            );
            assert!(
                pipeline.asset_storage.load_asset(id, asset_type).is_ok(),
                "dropped-by-shrink payload file for {id} must be restored"
            );
        }
        assert!(
            pipeline
                .asset_storage
                .load_asset(mesh_a0, AssetType::Mesh)
                .is_ok()
        );
    }

    #[test]
    fn shrink_reimport_stale_deletion_failure_warns_but_succeeds() {
        use crate::asset_database::derive_sub_asset_id;

        let temp = TempDir::new().unwrap();
        let (source, mut pipeline, root) = two_mesh_pipeline(&temp);
        let mesh_b = derive_sub_asset_id(root, "mesh", 1, Some(0));
        let mat_b = derive_sub_asset_id(root, "material", 1, None);
        let mesh_a_prim1 = derive_sub_asset_id(root, "mesh", 0, Some(1));

        // Make MeshB's stale payload undeletable by removal: replace
        // the file with a directory of the same name so
        // `fs::remove_file` fails in the purge.
        let mesh_b_path = pipeline
            .asset_storage
            .get_asset_path(mesh_b, AssetType::Mesh);
        fs::remove_file(&mesh_b_path).unwrap();
        fs::create_dir(&mesh_b_path).unwrap();

        write_reduced_one_mesh_gltf(&source);
        let result = pipeline
            .reimport_file(&source)
            .expect("stale-removal failure must not fail the import");
        assert_eq!(result.asset_id, root);

        let expected_warning = format!("failed to remove stale payload for {mesh_b}");
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains(&expected_warning)),
            "warnings must surface the stale-removal failure: {:?}",
            result.warnings
        );

        // The blocked payload remains (as a directory); every other
        // stale payload is gone.
        assert!(mesh_b_path.exists(), "blocked stale entry must remain");
        assert!(mesh_b_path.is_dir());
        assert!(
            !pipeline
                .asset_storage
                .get_asset_path(mat_b, AssetType::Material)
                .exists(),
            "other stale payloads must still be purged"
        );
        assert!(
            !pipeline
                .asset_storage
                .get_asset_path(mesh_a_prim1, AssetType::Mesh)
                .exists(),
            "other stale payloads must still be purged"
        );
        for (id, asset_type) in surviving_sub_assets(root) {
            assert!(
                pipeline.asset_storage.load_asset(id, asset_type).is_ok(),
                "surviving payload {id} must load"
            );
        }
    }

    #[test]
    fn shrink_reimport_keeps_shared_dependency_payload() {
        use crate::asset_database::{AssetMetadata, derive_sub_asset_id};

        let temp = TempDir::new().unwrap();
        let (source, mut pipeline, root) = two_mesh_pipeline(&temp);
        let mesh_b = derive_sub_asset_id(root, "mesh", 1, Some(0));
        let mat_b = derive_sub_asset_id(root, "material", 1, None);

        // A second Model root outside the snapshot depends on MeshB,
        // which the shrink of the first model would drop.
        let other_root = AssetId::new();
        pipeline.asset_registry.register(
            AssetMetadata::new(
                other_root,
                "other".to_string(),
                AssetType::Model,
                temp.path().join("other.gltf"),
                Path::new("Models/other.asset").to_path_buf(),
            ),
            None,
        );
        pipeline.asset_registry.add_dependency(other_root, mesh_b);
        assert!(
            pipeline
                .asset_registry
                .get_dependencies(other_root)
                .contains(&mesh_b)
        );

        write_reduced_one_mesh_gltf(&source);
        let result = pipeline
            .reimport_file(&source)
            .expect("shrink reimport must succeed");
        assert_eq!(result.asset_id, root);

        // MeshB's registry record is gone by design (it left this
        // model's snapshot), but its payload file must be KEPT
        // because the other root still references it.
        assert!(!pipeline.asset_registry.contains(mesh_b));
        assert!(
            pipeline
                .asset_storage
                .load_asset(mesh_b, AssetType::Mesh)
                .is_ok(),
            "shared-dependency payload must be kept"
        );
        // Unshared stale payloads are still purged.
        assert!(
            !pipeline
                .asset_storage
                .get_asset_path(mat_b, AssetType::Material)
                .exists(),
            "unshared stale payload must be purged"
        );
        assert!(pipeline.asset_registry.contains(other_root));
    }

    #[test]
    fn reimport_unchanged_composition_keeps_payload_files_identical() {
        let temp = TempDir::new().unwrap();
        let (source, mut pipeline, root) = two_mesh_pipeline(&temp);
        let ids_before = sorted_ids(&pipeline.asset_registry);
        let imported_dir = pipeline.asset_storage.config().imported_dir.clone();
        let files_before = payload_file_set(&imported_dir);

        let loadable_before: Vec<(AssetId, AssetType, Vec<u8>)> = pipeline
            .asset_registry
            .iter()
            .filter_map(|(id, meta)| {
                pipeline
                    .asset_storage
                    .load_asset(*id, meta.asset_type)
                    .ok()
                    .map(|bytes| (*id, meta.asset_type, bytes))
            })
            .collect();
        assert!(!loadable_before.is_empty());

        let result = pipeline
            .reimport_file(&source)
            .expect("unchanged reimport must succeed");
        assert_eq!(result.asset_id, root);
        assert_eq!(sorted_ids(&pipeline.asset_registry), ids_before);
        assert_eq!(
            payload_file_set(&imported_dir),
            files_before,
            "unchanged reimport must not add/remove/alter payload files"
        );
        for (id, asset_type, before) in &loadable_before {
            let after = pipeline
                .asset_storage
                .load_asset(*id, *asset_type)
                .expect("payload must still load after unchanged reimport");
            assert_eq!(&after, before, "payload {id} bytes must be unchanged");
        }
    }
}
