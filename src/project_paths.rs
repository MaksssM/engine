use std::{
    fmt,
    path::{Component, Path, PathBuf},
};

/// Errors resolving the project root.
#[derive(Debug)]
pub enum ProjectRootError {
    /// No marker directory was found walking up from the start directory.
    NoRootFound { searched: Vec<PathBuf> },
    /// An explicitly given project root does not exist.
    ExplicitRootMissing(PathBuf),
    /// An explicitly given project root exists but is not a directory.
    ExplicitRootNotDir(PathBuf),
    /// The project root exists and is a directory, but canonicalizing it failed.
    CanonicalizeFailed {
        root: PathBuf,
        source: std::io::Error,
    },
}

impl fmt::Display for ProjectRootError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoRootFound { searched } => {
                if searched.is_empty() {
                    write!(f, "no project root found")
                } else {
                    let searched = searched
                        .iter()
                        .map(|path| path.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ");
                    write!(f, "no project root found (searched: {searched})")
                }
            }
            Self::ExplicitRootMissing(path) => {
                write!(
                    f,
                    "explicit project root does not exist: {}",
                    path.display()
                )
            }
            Self::ExplicitRootNotDir(path) => {
                write!(
                    f,
                    "explicit project root is not a directory: {}",
                    path.display()
                )
            }
            Self::CanonicalizeFailed { root, source } => write!(
                f,
                "failed to canonicalize project root {}: {source}",
                root.display()
            ),
        }
    }
}

impl std::error::Error for ProjectRootError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CanonicalizeFailed { source, .. } => Some(source),
            Self::NoRootFound { .. }
            | Self::ExplicitRootMissing(_)
            | Self::ExplicitRootNotDir(_) => None,
        }
    }
}

/// All paths anchored at the resolved project root.
///
/// [`ProjectPaths::from_root`] canonicalizes the root and derives every
/// other path by pure joins; constructing it creates nothing on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectPaths {
    pub project_root: PathBuf,
    pub assets_root: PathBuf,
    pub asset_database_path: PathBuf,
    pub scenes_root: PathBuf,
    pub default_scene_path: PathBuf,
    pub pbr_validation_scene_path: PathBuf,
    pub imported_root: PathBuf,
    pub cache_root: PathBuf,
    pub asset_index_path: PathBuf,
    pub editor_layout_path: PathBuf,
}

impl ProjectPaths {
    /// Build the path set for an existing directory `root`.
    pub fn from_root(root: &Path) -> Result<Self, ProjectRootError> {
        if !root.exists() {
            return Err(ProjectRootError::ExplicitRootMissing(root.to_path_buf()));
        }
        if !root.is_dir() {
            return Err(ProjectRootError::ExplicitRootNotDir(root.to_path_buf()));
        }
        let project_root =
            root.canonicalize()
                .map_err(|source| ProjectRootError::CanonicalizeFailed {
                    root: root.to_path_buf(),
                    source,
                })?;
        if !project_root.is_dir() {
            return Err(ProjectRootError::ExplicitRootNotDir(root.to_path_buf()));
        }
        Ok(Self::from_canonical_root(project_root))
    }

    fn from_canonical_root(project_root: PathBuf) -> Self {
        let assets_root = project_root.join("assets");
        let scenes_root = assets_root.join("scenes");
        let imported_root = project_root.join("Assets").join("Imported");
        let cache_root = project_root.join("Assets").join("Cache");
        Self {
            asset_database_path: assets_root.join("asset_database.ron"),
            scenes_root: scenes_root.clone(),
            default_scene_path: scenes_root.join("editor.ron"),
            pbr_validation_scene_path: scenes_root.join("pbr_validation.ron"),
            asset_index_path: cache_root.join("asset_index.ron"),
            editor_layout_path: project_root.join("editor-layout.ron"),
            cache_root,
            imported_root,
            assets_root,
            project_root,
        }
    }

    /// Resolve the project root by precedence: CLI, then environment,
    /// then walking up from `start_dir` to the nearest ancestor
    /// containing an `assets/` directory. Explicit roots must exist
    /// and be directories (no marker required, never falls back);
    /// with no explicit root and no marker up to the filesystem root
    /// this returns [`ProjectRootError::NoRootFound`].
    pub fn discover(
        cli_project: Option<&Path>,
        env_project: Option<&Path>,
        start_dir: &Path,
    ) -> Result<Self, ProjectRootError> {
        if let Some(cli_project) = cli_project {
            return Self::from_root(cli_project);
        }
        if let Some(env_project) = env_project {
            return Self::from_root(env_project);
        }
        let mut searched = Vec::new();
        for ancestor in start_dir.ancestors() {
            searched.push(ancestor.to_path_buf());
            if ancestor.join("assets").is_dir() {
                return Self::from_root(ancestor);
            }
        }
        Err(ProjectRootError::NoRootFound { searched })
    }

    /// Storage configuration anchored at this project. The cache is
    /// unlimited (`max_cache_size` 0) and the importer version is 1.
    pub fn storage_config(&self) -> crate::asset_storage::AssetStorageConfig {
        crate::asset_storage::AssetStorageConfig {
            project_root: self.project_root.clone(),
            imported_dir: self.imported_root.clone(),
            cache_dir: self.cache_root.clone(),
            max_cache_size: 0,
            importer_version: 1,
        }
    }

    /// Express `path` relative to the project root when possible.
    ///
    /// Absolute paths under the root are stripped component-wise;
    /// absolute paths outside it are returned verbatim. Relative
    /// paths have leading `./` segments removed lexically (repeatedly).
    /// Forward-slash normalization is the caller's job.
    pub fn project_relative(&self, path: &Path) -> PathBuf {
        if path.is_absolute() {
            return match path.strip_prefix(&self.project_root) {
                Ok(relative) => relative.to_path_buf(),
                Err(_) => path.to_path_buf(),
            };
        }
        let mut relative = PathBuf::new();
        for component in path.components() {
            if component == Component::CurDir {
                continue;
            }
            relative.push(component.as_os_str());
        }
        relative
    }

    /// Resolve `path` against the project root when it is relative;
    /// absolute paths are returned verbatim.
    pub fn absolutize(&self, path: &Path) -> PathBuf {
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.project_root.join(path)
        }
    }

    /// The content root: the project's `assets/` directory.
    pub fn content_root(&self) -> &Path {
        &self.assets_root
    }
}

/// Resolve project paths from process arguments and environment:
/// `--project <path>` / `--project=<path>` (unknown arguments are
/// ignored) win over `ENGINE_PROJECT_DIR`, which wins over walking
/// up from the current directory.
pub fn discover_at_startup() -> Result<ProjectPaths, ProjectRootError> {
    let mut cli_project: Option<PathBuf> = None;
    let mut args = std::env::args_os();
    let _ = args.next();
    while let Some(arg) = args.next() {
        if arg == "--project" {
            if let Some(value) = args.next() {
                cli_project = Some(PathBuf::from(value));
            }
        } else if let Some(value) = arg.to_str().and_then(|arg| arg.strip_prefix("--project="))
            && !value.is_empty()
        {
            cli_project = Some(PathBuf::from(value));
        }
    }

    let env_project = std::env::var_os("ENGINE_PROJECT_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);

    let start_dir = std::env::current_dir().map_err(|_| ProjectRootError::NoRootFound {
        searched: Vec::new(),
    })?;

    ProjectPaths::discover(cli_project.as_deref(), env_project.as_deref(), &start_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn canonical(path: &Path) -> PathBuf {
        path.canonicalize().unwrap()
    }

    fn make_dir(path: &Path) -> PathBuf {
        fs::create_dir_all(path).unwrap();
        path.to_path_buf()
    }

    #[test]
    fn from_root_derives_all_fields_and_creates_nothing() {
        let temp = tempfile::tempdir().unwrap();
        let root = make_dir(&temp.path().join("proj"));

        let paths = ProjectPaths::from_root(&root).unwrap();
        let root = canonical(&root);

        assert_eq!(paths.project_root, root);
        assert_eq!(paths.assets_root, root.join("assets"));
        assert_eq!(
            paths.asset_database_path,
            root.join("assets").join("asset_database.ron")
        );
        assert_eq!(paths.scenes_root, root.join("assets").join("scenes"));
        assert_eq!(
            paths.default_scene_path,
            root.join("assets").join("scenes").join("editor.ron")
        );
        assert_eq!(
            paths.pbr_validation_scene_path,
            root.join("assets")
                .join("scenes")
                .join("pbr_validation.ron")
        );
        assert_eq!(paths.imported_root, root.join("Assets").join("Imported"));
        assert_eq!(paths.cache_root, root.join("Assets").join("Cache"));
        assert_eq!(
            paths.asset_index_path,
            root.join("Assets").join("Cache").join("asset_index.ron")
        );
        assert_eq!(paths.editor_layout_path, root.join("editor-layout.ron"));
        assert_eq!(paths.content_root(), paths.assets_root.as_path());

        assert!(
            fs::read_dir(&root).unwrap().next().is_none(),
            "from_root must create nothing"
        );
    }

    #[test]
    fn from_root_rejects_missing_and_file_roots() {
        let temp = tempfile::tempdir().unwrap();

        let missing = temp.path().join("does-not-exist");
        match ProjectPaths::from_root(&missing) {
            Err(ProjectRootError::ExplicitRootMissing(path)) => assert_eq!(path, missing),
            other => panic!("expected ExplicitRootMissing, got {other:?}"),
        }

        let file = temp.path().join("a-file");
        fs::write(&file, b"not a directory").unwrap();
        match ProjectPaths::from_root(&file) {
            Err(ProjectRootError::ExplicitRootNotDir(path)) => assert_eq!(path, file),
            other => panic!("expected ExplicitRootNotDir, got {other:?}"),
        }
    }

    #[test]
    fn discover_cli_wins_over_env_and_marker() {
        let temp = tempfile::tempdir().unwrap();
        let cli = make_dir(&temp.path().join("cli-proj"));
        let env = make_dir(&temp.path().join("env-proj"));
        let marker = make_dir(&temp.path().join("marker-proj"));
        make_dir(&marker.join("assets"));
        let start = make_dir(&marker.join("deep").join("nested"));

        let paths = ProjectPaths::discover(Some(&cli), Some(&env), &start).unwrap();

        assert_eq!(paths.project_root, canonical(&cli));
    }

    #[test]
    fn discover_env_wins_over_marker_walk() {
        let temp = tempfile::tempdir().unwrap();
        let env = make_dir(&temp.path().join("env-proj"));
        let marker = make_dir(&temp.path().join("marker-proj"));
        make_dir(&marker.join("assets"));
        let start = make_dir(&marker.join("deep"));

        let paths = ProjectPaths::discover(None, Some(&env), &start).unwrap();

        assert_eq!(paths.project_root, canonical(&env));
    }

    #[test]
    fn discover_marker_walk_finds_nearest_ancestor() {
        let temp = tempfile::tempdir().unwrap();
        let outer = make_dir(&temp.path().join("outer"));
        make_dir(&outer.join("assets"));
        let inner = make_dir(&outer.join("inner"));
        make_dir(&inner.join("assets"));
        let start = make_dir(&inner.join("deep").join("deeper"));

        let paths = ProjectPaths::discover(None, None, &start).unwrap();

        assert_eq!(paths.project_root, canonical(&inner));
    }

    #[test]
    fn discover_without_marker_fails_and_creates_nothing() {
        let temp = tempfile::tempdir().unwrap();
        let start = make_dir(&temp.path().join("plain").join("nested"));

        match ProjectPaths::discover(None, None, &start) {
            Err(ProjectRootError::NoRootFound { searched }) => {
                assert_eq!(
                    searched.first().map(PathBuf::as_path),
                    Some(start.as_path())
                );
                assert!(searched.contains(&temp.path().to_path_buf()));
            }
            other => panic!("expected NoRootFound, got {other:?}"),
        }

        assert!(!temp.path().join("assets").exists());
        assert!(!start.join("assets").exists());
        assert!(!start.parent().unwrap().join("assets").exists());
    }

    #[test]
    fn discover_explicit_missing_root_fails_without_fallback() {
        let temp = tempfile::tempdir().unwrap();
        let env = make_dir(&temp.path().join("env-proj"));
        let missing = temp.path().join("does-not-exist");

        match ProjectPaths::discover(Some(&missing), Some(&env), temp.path()) {
            Err(ProjectRootError::ExplicitRootMissing(path)) => assert_eq!(path, missing),
            other => panic!("expected ExplicitRootMissing, got {other:?}"),
        }

        match ProjectPaths::discover(None, Some(&missing), temp.path()) {
            Err(ProjectRootError::ExplicitRootMissing(path)) => assert_eq!(path, missing),
            other => panic!("expected ExplicitRootMissing, got {other:?}"),
        }
    }

    #[test]
    fn discover_explicit_file_root_fails_as_not_dir() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("a-file");
        fs::write(&file, b"not a directory").unwrap();

        match ProjectPaths::discover(Some(&file), None, temp.path()) {
            Err(ProjectRootError::ExplicitRootNotDir(path)) => assert_eq!(path, file),
            other => panic!("expected ExplicitRootNotDir, got {other:?}"),
        }
    }

    #[test]
    fn project_relative_handles_absolute_relative_and_outside_paths() {
        let temp = tempfile::tempdir().unwrap();
        let root = make_dir(&temp.path().join("proj"));
        let paths = ProjectPaths::from_root(&root).unwrap();

        let under_root = paths.project_root.join("assets/models/car.glb");
        assert_eq!(
            paths.project_relative(&under_root),
            PathBuf::from("assets/models/car.glb")
        );
        assert_eq!(paths.project_relative(&paths.project_root), PathBuf::new());

        assert_eq!(
            paths.project_relative(Path::new("assets/models/car.glb")),
            PathBuf::from("assets/models/car.glb")
        );
        assert_eq!(
            paths.project_relative(Path::new("./assets/models/car.glb")),
            PathBuf::from("assets/models/car.glb")
        );
        assert_eq!(
            paths.project_relative(Path::new("././assets/models/car.glb")),
            PathBuf::from("assets/models/car.glb")
        );
        assert_eq!(
            paths.project_relative(Path::new("../outside.txt")),
            PathBuf::from("../outside.txt")
        );

        let outside = temp.path().join("other/file.txt");
        assert_eq!(paths.project_relative(&outside), outside);
    }

    #[test]
    fn absolutize_joins_relative_and_keeps_absolute_verbatim() {
        let temp = tempfile::tempdir().unwrap();
        let root = make_dir(&temp.path().join("proj"));
        let paths = ProjectPaths::from_root(&root).unwrap();

        assert_eq!(
            paths.absolutize(Path::new("assets/models/car.glb")),
            paths.project_root.join("assets/models/car.glb")
        );
        assert_eq!(
            paths.absolutize(Path::new("./assets/models/car.glb")),
            paths.project_root.join("assets/models/car.glb")
        );

        let outside = temp.path().join("other/file.txt");
        assert_eq!(paths.absolutize(&outside), outside);
        let under_root = paths.project_root.join("assets");
        assert_eq!(paths.absolutize(&under_root), under_root);
    }

    #[test]
    fn storage_config_is_absolute_and_anchored_at_project_root() {
        let temp = tempfile::tempdir().unwrap();
        let root = make_dir(&temp.path().join("proj"));
        let paths = ProjectPaths::from_root(&root).unwrap();

        let config = paths.storage_config();

        assert_eq!(config.project_root, paths.project_root);
        assert_eq!(config.imported_dir, paths.imported_root);
        assert_eq!(config.cache_dir, paths.cache_root);
        assert_eq!(config.max_cache_size, 0);
        assert_eq!(config.importer_version, 1);
        assert!(config.project_root.is_absolute());
        assert!(config.imported_dir.is_absolute());
        assert!(config.cache_dir.is_absolute());
    }
}
