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
            return project_relative_path_with_root(path, &self.project_root);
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

/// Canonicalize the deepest existing ancestor of `path` and re-append
/// the not-yet-existing tail unchanged. Resolves symlinks, junctions/
/// reparse points, Windows 8.3 short names, verbatim prefixes and
/// letter case consistently for both sides of a containment check.
///
/// Returns `None` (fail-closed: containment cannot be confirmed) when
/// the entry at the failing component is not genuinely absent:
///
/// * only `NotFound` from `canonicalize` allows the search to rise to
///   the parent directory, and only after `symlink_metadata` also
///   reports `NotFound` for that component; an existing object that
///   `canonicalize` rejects (dangling symlink/junction, inaccessible
///   component, permission failure) is never skipped as missing;
/// * every other filesystem error (`PermissionDenied`, ...) returns
///   `None`;
/// * a successful ancestor canonicalization that is not a directory
///   while a tail remains (a regular file used as a directory) also
///   returns `None`.
///
/// Non-absolute paths return `None`; callers keep the original path.
fn canonicalize_existing_ancestor(path: &Path) -> Option<PathBuf> {
    use std::io::ErrorKind;
    if !path.is_absolute() {
        return None;
    }
    let mut current = path.to_path_buf();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        match current.canonicalize() {
            Ok(canonical) => {
                if !tail.is_empty() && !canonical.is_dir() {
                    return None;
                }
                let mut out = canonical;
                for part in tail.iter().rev() {
                    out.push(part);
                }
                return Some(out);
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {
                // Confirm the component is genuinely absent before
                // rising to the parent: an existing but unresolvable
                // entry (dangling reparse point, denied metadata) must
                // not be treated as a plain missing directory.
                match std::fs::symlink_metadata(&current) {
                    Err(meta_error) if meta_error.kind() == ErrorKind::NotFound => {}
                    _ => return None,
                }
            }
            Err(_) => return None,
        }
        let name = current.file_name()?;
        let parent = current.parent()?;
        tail.push(name.to_os_string());
        current = parent.to_path_buf();
    }
}

/// Express `path` relative to the explicit `root` when `path` lives
/// under it; otherwise return `path` verbatim (external policy).
///
/// For absolute paths both sides are normalized through
/// [`canonicalize_existing_ancestor`] first: the same directory spelled
/// in two forms (canonical long path vs Windows 8.3 short path,
/// junction/symlink alias, case differences) strips to the same
/// project-relative path. Containment is decided on the canonical
/// forms, so a symlink/junction that leaves `root`, `..` traversal
/// that escapes it, or any external path stays absolute. When
/// canonicalization of either side cannot confirm containment
/// (dangling reparse point, denied permission, other filesystem
/// error), the fail-closed result is the original `path` verbatim.
/// When the canonical check accepts, the original tail spelling is preserved
/// (without `..` segments) or else the canonical relative path is
/// returned. Relative paths keep their lexical handling (no CWD is
/// consulted: `root` is always the explicit root).
pub(crate) fn project_relative_path_with_root(path: &Path, root: &Path) -> PathBuf {
    if !path.is_absolute() || !root.is_absolute() {
        if let Ok(rel) = path.strip_prefix(root) {
            return rel.to_path_buf();
        }
        let p_stripped = crate::asset_storage::strip_windows_verbatim_prefix(path);
        let r_stripped = crate::asset_storage::strip_windows_verbatim_prefix(root);
        return p_stripped
            .strip_prefix(&r_stripped)
            .map(Path::to_path_buf)
            .unwrap_or_else(|_| path.to_path_buf());
    }
    // Conservative policy: a `..` segment can be collapsed by
    // `canonicalize` across a missing component (for example
    // `root/missing/../assets`), so never normalize it into a
    // project-relative reference. Keep any path with `..` absolute.
    if path
        .components()
        .any(|component| component == Component::ParentDir)
    {
        return path.to_path_buf();
    }
    let Some(p_canon) = canonicalize_existing_ancestor(path) else {
        return path.to_path_buf();
    };
    let Some(r_canon) = canonicalize_existing_ancestor(root) else {
        return path.to_path_buf();
    };
    let Ok(canon_rel) = p_canon.strip_prefix(&r_canon) else {
        return path.to_path_buf();
    };
    // Fail closed when the restored canonical tail carries traversal
    // components: never return a project-relative reference for a
    // canonical form that still contains `..`.
    if canon_rel
        .components()
        .any(|component| component == Component::ParentDir)
    {
        return path.to_path_buf();
    }
    // Prefer the caller's own tail spelling when it matches lexically
    // and contains no `..` segments; otherwise use the normalized tail.
    let p_stripped = crate::asset_storage::strip_windows_verbatim_prefix(path);
    let r_stripped = crate::asset_storage::strip_windows_verbatim_prefix(root);
    let lexical = path
        .strip_prefix(root)
        .or_else(|_| p_stripped.strip_prefix(&r_stripped));
    if let Ok(rel) = lexical
        && !rel
            .components()
            .any(|component| component == Component::ParentDir)
    {
        return rel.to_path_buf();
    }
    canon_rel.to_path_buf()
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
    fn project_relative_normalizes_aliases_and_keeps_escapes_verbatim() {
        let temp = tempfile::tempdir().unwrap();
        let root = make_dir(&temp.path().join("long_project_directory_name"));
        let paths = ProjectPaths::from_root(&root).unwrap();
        let link = temp.path().join("proj_alias");
        if !crate::test_support::make_dir_alias(&link, &paths.project_root) {
            eprintln!("SKIP: cannot create junction/symlink in this environment");
            return;
        }

        // The same file reached through the alias spelling strips to
        // the same project-relative path (existing and missing leaf).
        assert_eq!(
            paths.project_relative(&link.join("assets/models/tri.glb")),
            PathBuf::from("assets/models/tri.glb")
        );
        assert_eq!(
            paths.project_relative(&link.join("assets/models/new.glb")),
            PathBuf::from("assets/models/new.glb")
        );

        // Escapes (sibling directory, `..` traversal, external reparse
        // target) stay verbatim.
        let traversal = link.join("..").join("other/file.txt");
        assert_eq!(paths.project_relative(&traversal), traversal);
        let outside_dir = make_dir(&temp.path().join("other"));
        fs::write(outside_dir.join("file.txt"), b"x").unwrap();
        let escape_link = paths.project_root.join("assets/escape");
        if crate::test_support::make_dir_alias(&escape_link, &outside_dir) {
            let escaped = escape_link.join("file.txt");
            assert_eq!(
                paths.project_relative(&escaped),
                escaped,
                "reparse alias leaving the root must stay external"
            );
            crate::test_support::remove_reparse_link(&escape_link);
        }
        crate::test_support::remove_reparse_link(&link);
    }

    #[test]
    fn canonicalize_existing_ancestor_keeps_missing_leaf_and_rejects_unresolved_entries() {
        let temp = tempfile::tempdir().unwrap();
        let root = make_dir(&temp.path().join("proj"));
        let models = make_dir(&root.join("assets/models"));
        let source = models.join("tri.glb");
        fs::write(&source, b"glb").unwrap();

        // Missing leaf under a real directory: canonical ancestor plus tail.
        assert_eq!(
            canonicalize_existing_ancestor(&models.join("new.glb")),
            Some(canonical(&models).join("new.glb"))
        );
        // Existing file: canonicalizes directly.
        assert_eq!(
            canonicalize_existing_ancestor(&source),
            Some(canonical(&source))
        );
        // A regular file used as a directory is not a resolvable ancestor.
        assert_eq!(
            canonicalize_existing_ancestor(&source.join("child.glb")),
            None,
            "existing non-directory ancestor must fail closed"
        );
        // Non-absolute paths have no canonical form.
        assert_eq!(
            canonicalize_existing_ancestor(Path::new("assets/x.glb")),
            None
        );
    }

    #[test]
    fn project_relative_missing_leaf_under_real_directory_stays_relative() {
        let temp = tempfile::tempdir().unwrap();
        let root = make_dir(&temp.path().join("proj"));
        make_dir(&root.join("assets/models"));
        let paths = ProjectPaths::from_root(&root).unwrap();

        let missing = paths
            .project_root
            .join("assets/models/not_yet_exported.glb");
        assert!(!missing.exists());
        let relative = paths.project_relative(&missing);
        assert_eq!(
            relative,
            PathBuf::from("assets/models/not_yet_exported.glb")
        );
        assert!(
            !relative
                .components()
                .any(|component| component == Component::ParentDir),
            "returned relative reference must not contain ParentDir"
        );
    }

    #[test]
    fn project_relative_missing_component_parent_dir_tail_fails_closed() {
        let temp = tempfile::tempdir().unwrap();
        let root = make_dir(&temp.path().join("proj"));
        make_dir(&root.join("assets/models"));
        let outside_dir = make_dir(&temp.path().join("outside"));
        fs::write(outside_dir.join("file.glb"), b"glb").unwrap();
        let paths = ProjectPaths::from_root(&root).unwrap();

        // Build from a string: `join`/`push` on a verbatim root
        // collapses `..` lexically, and the guard must see real
        // `ParentDir` components.
        let root_str = paths.project_root.to_string_lossy().replace('\\', "/");
        let escape = PathBuf::from(format!(
            "{root_str}/assets/missing/../../../outside/missing.glb"
        ));
        assert!(
            escape
                .components()
                .any(|component| component == Component::ParentDir),
            "test path must contain ParentDir"
        );
        assert_eq!(
            project_relative_path_with_root(&escape, &paths.project_root),
            escape,
            "a missing component followed by `..` that leaves the root must stay absolute"
        );
        assert_eq!(paths.project_relative(&escape), escape);

        // Missing component + `..` that returns inside the project root.
        // The conservative policy keeps it absolute; no automatic
        // normalization of `..` in the tail.
        let inside = PathBuf::from(format!(
            "{root_str}/assets/models/missing/../not_yet_exported.glb"
        ));
        assert!(
            inside
                .components()
                .any(|component| component == Component::ParentDir),
            "test path must contain ParentDir"
        );
        assert_eq!(
            project_relative_path_with_root(&inside, &paths.project_root),
            inside,
            "`..` after a missing component must not be normalized into a relative ref"
        );
        assert_eq!(paths.project_relative(&inside), inside);
        assert!(
            !project_relative_path_with_root(&inside, &paths.project_root).starts_with("assets")
        );
    }

    #[test]
    fn project_relative_through_regular_file_fails_closed() {
        let temp = tempfile::tempdir().unwrap();
        let root = make_dir(&temp.path().join("proj"));
        let models = make_dir(&root.join("assets/models"));
        let file = models.join("not_a_dir.glb");
        fs::write(&file, b"glb").unwrap();
        let paths = ProjectPaths::from_root(&root).unwrap();

        let blocked = file.join("child.glb");
        assert_eq!(
            canonicalize_existing_ancestor(&blocked),
            None,
            "path through a regular file must fail closed"
        );
        assert_eq!(
            paths.project_relative(&blocked),
            blocked,
            "unconfirmable containment must stay absolute"
        );
    }

    #[test]
    fn project_relative_dangling_reparse_inside_root_stays_external() {
        let temp = tempfile::tempdir().unwrap();
        let root = make_dir(&temp.path().join("proj"));
        make_dir(&root.join("assets"));
        let paths = ProjectPaths::from_root(&root).unwrap();
        let link = paths.project_root.join("assets/dangling");
        let target = temp.path().join("missing_target");
        if !crate::test_support::make_dangling_alias(&link, &target) {
            eprintln!("SKIP: cannot create dangling junction/symlink in this environment");
            return;
        }

        let child = link.join("child.glb");
        assert_eq!(
            canonicalize_existing_ancestor(&child),
            None,
            "a dangling reparse point must not be skipped as a missing component"
        );
        assert_eq!(
            project_relative_path_with_root(&child, &paths.project_root),
            child,
            "a dangling reparse point inside the root must not become project-relative"
        );
        assert_eq!(paths.project_relative(&child), child);
        assert_eq!(paths.project_relative(&link), link);
        assert!(
            !project_relative_path_with_root(&child, &paths.project_root).starts_with("assets")
        );

        crate::test_support::remove_reparse_link(&link);
    }

    #[cfg(unix)]
    #[test]
    fn project_relative_permission_denied_ancestor_fails_closed() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let root = make_dir(&temp.path().join("proj"));
        let locked = make_dir(&root.join("assets/locked"));
        fs::write(locked.join("file.glb"), b"glb").unwrap();
        let paths = ProjectPaths::from_root(&root).unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        // A privileged user ignores the mode bits; skip instead of a fake PASS.
        if fs::read_dir(&locked).is_ok() {
            fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
            eprintln!("SKIP: permission lock ineffective (privileged user)");
            return;
        }

        let path = paths.project_root.join("assets/locked/file.glb");
        let canonical = canonicalize_existing_ancestor(&path);
        let relative = paths.project_relative(&path);
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();

        assert_eq!(canonical, None, "PermissionDenied must fail closed");
        assert_eq!(relative, path, "denied ancestor must stay absolute");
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
