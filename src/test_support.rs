//! Shared `#[cfg(test)]` fixture helpers for RE-005 Phase 4 tests.
//!
//! The two-mesh document mirrors `commands::write_hierarchy_gltf`:
//! MeshA has two primitives (MatA textured/green, then material-less
//! so the synthesized default at the authored count applies), MeshB
//! has one primitive using MatB, and NodeB/NodeC share MeshB.

use std::path::{Path, PathBuf};
use tempfile::TempDir;

/// Storage rooted under `dir` (Imported/Cache subdirectories).
pub(crate) fn temp_storage(dir: &Path) -> crate::asset_storage::AssetStorage {
    let mut config = crate::asset_storage::AssetStorageConfig::default();
    config.project_root = dir.to_path_buf();
    config.imported_dir = dir.join("Imported");
    config.cache_dir = dir.join("Cache");
    crate::asset_storage::AssetStorage::new(config).expect("temp asset storage must open")
}

/// Storage anchored through production `ProjectPaths` config for a
/// project rooted at `root` (must already exist).
pub(crate) fn project_storage(root: &Path) -> crate::asset_storage::AssetStorage {
    let paths = crate::project_paths::ProjectPaths::from_root(root)
        .expect("temp project root must resolve");
    crate::asset_storage::AssetStorage::new(paths.storage_config())
        .expect("project asset storage must open")
}

/// Create a Windows directory junction `link -> target` via
/// `mklink /J` (no administrator privileges required). Returns
/// `false` when the environment cannot create junctions; callers
/// must early-return rather than claim junction coverage.
#[cfg(windows)]
pub(crate) fn make_junction(link: &Path, target: &Path) -> bool {
    let status = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(link)
        .arg(target)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    match status {
        Ok(s) if s.success() => std::fs::symlink_metadata(link).is_ok(),
        _ => false,
    }
}

/// Remove a junction/symlink itself (never its target). Must run
/// before the owning tempdirs drop.
#[cfg(any(windows, unix))]
pub(crate) fn remove_reparse_link(link: &Path) {
    if std::fs::remove_dir(link).is_err() {
        let _ = std::fs::remove_file(link);
    }
}

/// Create a directory alias `link -> target` (Windows junction or
/// Unix symlink). Returns `false` when the environment cannot create
/// one; callers must early-return rather than claim alias coverage.
pub(crate) fn make_dir_alias(link: &Path, target: &Path) -> bool {
    #[cfg(windows)]
    {
        make_junction(link, target)
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link).is_ok()
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = (link, target);
        false
    }
}

/// Create a dangling directory alias `link -> target` where `target`
/// does not exist (Windows junction or Unix symlink). Returns `false`
/// when the environment cannot create one; callers must early-return
/// rather than claim coverage.
pub(crate) fn make_dangling_alias(link: &Path, target: &Path) -> bool {
    if target.exists() {
        return false;
    }
    #[cfg(windows)]
    {
        make_junction(link, target)
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link).is_ok()
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = (link, target);
        false
    }
}

/// Windows 8.3 short spelling of `path` (e.g. `C:\Users\RUNNER~1\...`),
/// or `None` when the API fails or the short form equals the long one.
#[cfg(windows)]
pub(crate) fn windows_short_path(path: &Path) -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    unsafe extern "system" {
        fn GetShortPathNameW(
            lpsz_long_path: *const u16,
            lpsz_short_path: *mut u16,
            cch_buffer: u32,
        ) -> u32;
    }

    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut buf = vec![0u16; 1024];
    let len = unsafe { GetShortPathNameW(wide.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) };
    if len == 0 || (len as usize) >= buf.len() {
        return None;
    }
    buf.truncate(len as usize);
    let short = PathBuf::from(OsString::from_wide(&buf));
    (short != path).then_some(short)
}

/// A temp dir under the current (project) directory, so
/// `project_relative_path` relativizes fixture sources the way it
/// does for real project assets.
pub(crate) fn temp_dir_in_project() -> TempDir {
    let cwd = std::env::current_dir().expect("current dir must be readable");
    TempDir::new_in(&cwd).expect("project temp dir must be creatable")
}

/// Write a small solid RGBA PNG via the `image` crate (same pattern
/// as `gltf_importer`'s test `write_png` helpers).
pub(crate) fn write_png(path: &Path) -> PathBuf {
    write_png_rgba(path, [0, 255, 0, 255])
}

pub(crate) fn write_png_rgba(path: &Path, pixel: [u8; 4]) -> PathBuf {
    let image: image::ImageBuffer<image::Rgba<u8>, Vec<u8>> =
        image::ImageBuffer::from_pixel(2, 2, image::Rgba(pixel));
    image.save(path).expect("fixture png must save");
    path.to_path_buf()
}

/// One triangle's positions (3 x VEC3 f32 LE), shared by every
/// primitive in the two-mesh document.
pub(crate) fn two_mesh_bin() -> Vec<u8> {
    let mut bin = Vec::new();
    for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    bin
}

pub(crate) fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b = [
            u32::from(chunk[0]),
            u32::from(*chunk.get(1).unwrap_or(&0)),
            u32::from(*chunk.get(2).unwrap_or(&0)),
        ];
        let n = (b[0] << 16) | (b[1] << 8) | b[2];
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn two_mesh_document(buffer: serde_json::Value, external_texture: bool) -> serde_json::Value {
    let mut materials = vec![
        serde_json::json!({
            "name": "MatA",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1, 1, 1, 1],
                "baseColorTexture": {"index": 0},
            },
        }),
        serde_json::json!({
            "name": "MatB",
            "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 1, 1]},
        }),
    ];
    if !external_texture {
        materials[0]["pbrMetallicRoughness"]
            .as_object_mut()
            .expect("mat object")
            .remove("baseColorTexture");
    }
    let mut document = serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 2]}],
        "nodes": [
            {"name": "NodeA", "mesh": 0, "children": [1]},
            {"name": "NodeB", "mesh": 1},
            {"name": "NodeC", "mesh": 1},
        ],
        "meshes": [
            {"name": "MeshA", "primitives": [
                {"attributes": {"POSITION": 0}, "material": 0},
                {"attributes": {"POSITION": 0}},
            ]},
            {"name": "MeshB", "primitives": [
                {"attributes": {"POSITION": 0}, "material": 1},
            ]},
        ],
        "materials": materials,
        "buffers": [buffer],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962}],
        "accessors": [{
            "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3,
            "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0],
        }],
    });
    if external_texture {
        document["textures"] = serde_json::json!([{"source": 0}]);
        document["images"] = serde_json::json!([{"uri": "tex.png"}]);
    }
    document
}

/// The two-mesh glTF JSON. `external_bin` selects a `data.bin`
/// buffer uri; otherwise the buffer carries no uri (GLB layout).
pub(crate) fn two_mesh_json(bin_len: usize, external_bin: bool) -> String {
    let buffer = if external_bin {
        serde_json::json!({"uri": "data.bin", "byteLength": bin_len})
    } else {
        serde_json::json!({"byteLength": bin_len})
    };
    two_mesh_document(buffer, true).to_string()
}

/// Write the external-buffer two-mesh fixture (`hierarchy.gltf` +
/// `data.bin` + `tex.png`) into `dir` and return the glTF path.
pub(crate) fn write_two_mesh_gltf(dir: &Path) -> PathBuf {
    let bin = two_mesh_bin();
    std::fs::write(dir.join("data.bin"), &bin).expect("fixture bin must write");
    write_png(&dir.join("tex.png"));
    let path = dir.join("hierarchy.gltf");
    std::fs::write(&path, two_mesh_json(bin.len(), true)).expect("fixture gltf must write");
    path
}

/// Write the two-mesh fixture as a GLB (buffer embedded, external
/// texture file alongside) and return the `.glb` path.
pub(crate) fn write_two_mesh_glb(dir: &Path) -> PathBuf {
    let bin = two_mesh_bin();
    write_png(&dir.join("tex.png"));
    write_glb(
        &dir.join("hierarchy.glb"),
        &two_mesh_json(bin.len(), false),
        &bin,
    )
}

/// Write the two-mesh fixture with a data-URI buffer (no external
/// bin/texture files) and return the glTF path.
pub(crate) fn write_two_mesh_data_uri_gltf(dir: &Path) -> PathBuf {
    let bin = two_mesh_bin();
    let uri = format!(
        "data:application/octet-stream;base64,{}",
        base64_encode(&bin)
    );
    let buffer = serde_json::json!({"uri": uri, "byteLength": bin.len()});
    let path = dir.join("datauri.gltf");
    std::fs::write(&path, two_mesh_document(buffer, false).to_string())
        .expect("data-uri fixture must write");
    path
}

/// Wrap `json` + `bin` as a GLB file: `glTF` magic, version 2,
/// total length, JSON chunk (0x4E4F534A, space-padded) and BIN
/// chunk (0x004E4942, zero-padded), each padded to a 4-byte boundary.
pub(crate) fn write_glb(path: &Path, json: &str, bin: &[u8]) -> PathBuf {
    fn pad4(len: usize) -> usize {
        (4 - len % 4) % 4
    }
    let json_bytes = json.as_bytes();
    let json_pad = pad4(json_bytes.len());
    let bin_pad = pad4(bin.len());
    let total = 12 + 8 + json_bytes.len() + json_pad + 8 + bin.len() + bin_pad;
    let mut bytes = Vec::with_capacity(total);
    bytes.extend_from_slice(b"glTF");
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&(total as u32).to_le_bytes());
    bytes.extend_from_slice(&((json_bytes.len() + json_pad) as u32).to_le_bytes());
    bytes.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    bytes.extend_from_slice(json_bytes);
    bytes.extend(std::iter::repeat_n(b' ', json_pad));
    bytes.extend_from_slice(&((bin.len() + bin_pad) as u32).to_le_bytes());
    bytes.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    bytes.extend_from_slice(bin);
    bytes.extend(std::iter::repeat_n(0u8, bin_pad));
    std::fs::write(path, &bytes).expect("fixture glb must write");
    path.to_path_buf()
}

/// Import `path` through the production editor seam
/// (`editor::import_model_file`) with storage rooted at `root`.
pub(crate) fn import_via_editor(
    root: &Path,
    path: &Path,
) -> (
    crate::asset_database::AssetRegistry,
    crate::asset_importer::ImportResult,
) {
    let mut registry = crate::asset_database::AssetRegistry::new();
    let result = crate::editor::import_model_file(&mut registry, temp_storage(root), path)
        .expect("fixture must import via editor seam");
    (registry, result)
}
