//! Crash-safe persistence primitives for the small RON state files
//! (`asset_database.ron`, `asset_index.ron`).
//!
//! The contract: serialized bytes are fully prepared in memory,
//! written to a unique temporary file beside the target, flushed and
//! synced, and only then swapped in with an atomic replace. A failure
//! at any step leaves the previous target file untouched and removes
//! the temporary file when possible. The target is never deleted
//! before the replacement exists (no delete-then-rename window).
//!
//! On Windows `std::fs::rename` cannot replace an existing
//! destination, so the platform helper uses
//! `MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)`.
//! On other platforms it uses `rename(2)` plus a best-effort parent
//! directory sync.

use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Atomically replace `path` with `bytes`.
pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let temp_path = unique_temp_path(path)?;
    atomic_write_core(path, bytes, &temp_path, true, &mut platform_replace)
}

/// Atomically replace `path` with `bytes` without creating missing
/// parent directories. The caller must have validated the parent
/// chain immediately beforehand (e.g. via storage containment
/// resolution); a missing parent fails closed with `NotFound` and
/// nothing is created along unchecked paths.
pub(crate) fn atomic_write_checked_parent(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let temp_path = unique_temp_path(path)?;
    atomic_write_core(path, bytes, &temp_path, false, &mut platform_replace)
}

/// Temporary sibling naming scheme used by [`atomic_write`]:
/// `.<target-file-name>.<pid>.<counter>.tmp` in the target directory.
fn unique_temp_path(path: &Path) -> io::Result<PathBuf> {
    let file_name = path.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("atomic write target has no file name: {}", path.display()),
        )
    })?;
    let sequence = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    Ok(parent_dir(path).join(format!(
        ".{}.{}.{}.tmp",
        file_name.to_string_lossy(),
        std::process::id(),
        sequence
    )))
}

fn parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

/// Testable core: the caller supplies the temporary path and the
/// replace operation so write/replace failures can be injected
/// deterministically.
fn atomic_write_with(
    path: &Path,
    bytes: &[u8],
    temp_path: &Path,
    replace: &mut dyn FnMut(&Path, &Path) -> io::Result<()>,
) -> io::Result<()> {
    atomic_write_core(path, bytes, temp_path, true, replace)
}

fn atomic_write_core(
    path: &Path,
    bytes: &[u8],
    temp_path: &Path,
    create_parent: bool,
    replace: &mut dyn FnMut(&Path, &Path) -> io::Result<()>,
) -> io::Result<()> {
    if create_parent {
        fs::create_dir_all(parent_dir(path))?;
    }
    let mut created_temp = false;
    let result = (|| {
        // Use create_new so a pre-existing file or symlink at the temp
        // path is never followed, truncated, or deleted on error.
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(temp_path)?;
        created_temp = true;
        file.write_all(bytes)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        replace(temp_path, path)
    })();
    if result.is_err() && created_temp {
        let _ = fs::remove_file(temp_path);
    }
    result
}

#[cfg(windows)]
fn platform_replace(temp: &Path, target: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;

    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }

    fn wide(path: &Path) -> Vec<u16> {
        path.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    let from = wide(temp);
    let to = wide(target);
    // Same-directory move: replacing the destination is a single
    // directory-entry swap. WRITE_THROUGH makes the call return only
    // after the move metadata has been flushed.
    let replaced = unsafe {
        MoveFileExW(
            from.as_ptr(),
            to.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if replaced == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(not(windows))]
fn platform_replace(temp: &Path, target: &Path) -> io::Result<()> {
    fs::rename(temp, target)?;
    // Best-effort durability for the directory entry. Not every
    // platform/filesystem allows opening a directory as a file.
    if let Ok(dir) = File::open(parent_dir(target)) {
        let _ = dir.sync_all();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn entry_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn atomic_write_replaces_existing_file_and_leaves_no_temp() {
        let temp = TempDir::new().unwrap();
        let target = temp.path().join("state.ron");
        fs::write(&target, b"old").unwrap();

        atomic_write(&target, b"new").unwrap();

        assert_eq!(fs::read(&target).unwrap(), b"new");
        assert_eq!(entry_names(temp.path()), vec!["state.ron".to_string()]);
    }

    #[test]
    fn atomic_write_creates_missing_parent_directories() {
        let temp = TempDir::new().unwrap();
        let target = temp.path().join("nested").join("dir").join("state.ron");

        atomic_write(&target, b"payload").unwrap();

        assert_eq!(fs::read(&target).unwrap(), b"payload");
        assert_eq!(
            entry_names(target.parent().unwrap()),
            vec!["state.ron".to_string()]
        );
    }

    #[test]
    fn atomic_write_creates_target_when_absent() {
        let temp = TempDir::new().unwrap();
        let target = temp.path().join("state.ron");

        atomic_write(&target, b"fresh").unwrap();

        assert_eq!(fs::read(&target).unwrap(), b"fresh");
        assert_eq!(entry_names(temp.path()), vec!["state.ron".to_string()]);
    }

    #[test]
    fn atomic_write_write_failure_preserves_previous_target() {
        let temp = TempDir::new().unwrap();
        let target = temp.path().join("state.ron");
        fs::write(&target, b"old").unwrap();
        // The temp path's parent does not exist, so File::create fails
        // before the target is touched.
        let temp_path = temp.path().join("missing").join("staged.tmp");

        let mut replace = platform_replace;
        let error = atomic_write_with(&target, b"new", &temp_path, &mut replace).unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        assert_eq!(fs::read(&target).unwrap(), b"old");
        assert!(!temp_path.exists());
        assert_eq!(entry_names(temp.path()), vec!["state.ron".to_string()]);
    }

    #[test]
    fn atomic_write_replace_failure_preserves_previous_target_and_removes_temp() {
        let temp = TempDir::new().unwrap();
        let target = temp.path().join("state.ron");
        fs::write(&target, b"old").unwrap();
        let temp_path = temp.path().join(".state.ron.injected.tmp");

        let mut replace =
            |_from: &Path, _to: &Path| Err(io::Error::other("injected replace failure"));
        let error = atomic_write_with(&target, b"new", &temp_path, &mut replace).unwrap_err();

        assert!(error.to_string().contains("injected replace failure"));
        assert_eq!(fs::read(&target).unwrap(), b"old");
        assert!(
            !temp_path.exists(),
            "temp file must be cleaned after replace failure"
        );
        assert_eq!(entry_names(temp.path()), vec!["state.ron".to_string()]);
    }

    #[test]
    fn atomic_write_rejects_target_without_file_name() {
        let error = atomic_write(Path::new(""), b"x").unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn unique_temp_paths_do_not_collide() {
        let target = Path::new("Assets/Cache/asset_index.ron");
        let first = unique_temp_path(target).unwrap();
        let second = unique_temp_path(target).unwrap();
        assert_ne!(first, second);
        assert_eq!(first.parent(), target.parent());
        assert!(
            first
                .file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with(".tmp")
        );
    }

    #[test]
    fn platform_replace_swaps_existing_destination() {
        let temp = TempDir::new().unwrap();
        let target = temp.path().join("replace.ron");
        let staged = temp.path().join("staged.tmp");
        fs::write(&target, b"old").unwrap();
        fs::write(&staged, b"new").unwrap();

        platform_replace(&staged, &target).unwrap();

        assert_eq!(fs::read(&target).unwrap(), b"new");
        assert!(!staged.exists());
    }
}
