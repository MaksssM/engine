//! Process-level Project Root acceptance tests (RE-005 P5.2.7.2).
//!
//! These spawn the real engine binary in a child process whose
//! working directory is an unrelated foreign temp directory. Only
//! deterministic fail-fast cases are asserted here: a valid project
//! launch opens a window and enters the event loop, so successful
//! startup from a foreign CWD remains a manual/bounded check.

use std::path::Path;
use std::process::Command;

fn dir_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("foreign cwd must be readable")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

fn run_engine(foreign: &Path, args: &[&str], env_project: Option<&str>) -> std::process::Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_engine"));
    command
        .args(args)
        .current_dir(foreign)
        .env_remove("ENGINE_PROJECT_DIR");
    if let Some(value) = env_project {
        command.env("ENGINE_PROJECT_DIR", value);
    }
    command.output().expect("engine child process must run")
}

#[test]
fn startup_missing_cli_project_from_foreign_cwd_fails_fast_without_writes() {
    let foreign = tempfile::tempdir().unwrap();
    let missing = foreign.path().join("does-not-exist-project");
    let before = dir_names(foreign.path());

    let output = run_engine(
        foreign.path(),
        &["--project", missing.to_str().unwrap()],
        None,
    );

    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("failed to resolve project root") && stderr.contains("does not exist"),
        "stderr must name the resolution failure: {stderr}"
    );
    assert_eq!(
        dir_names(foreign.path()),
        before,
        "foreign CWD must gain no project files"
    );
}

#[test]
fn startup_missing_env_project_from_foreign_cwd_fails_fast_without_writes() {
    let foreign = tempfile::tempdir().unwrap();
    let missing = foreign.path().join("missing-env-project");
    let before = dir_names(foreign.path());

    let output = run_engine(foreign.path(), &[], Some(missing.to_str().unwrap()));

    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("failed to resolve project root") && stderr.contains("does not exist"),
        "stderr must name the resolution failure: {stderr}"
    );
    assert_eq!(dir_names(foreign.path()), before);
}

#[test]
fn startup_no_project_anywhere_from_foreign_cwd_fails_fast() {
    let foreign = tempfile::tempdir().unwrap();
    let nested = foreign.path().join("nested/deeper");
    std::fs::create_dir_all(&nested).unwrap();
    let before = dir_names(foreign.path());

    let output = run_engine(&nested, &[], None);

    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("failed to resolve project root"),
        "stderr must report the unresolved root: {stderr}"
    );
    assert_eq!(dir_names(foreign.path()), before);
}
