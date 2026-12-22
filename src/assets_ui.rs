//! Asset Editing workspace: data model and asset registry.
//!
//! The registry scans the project's `assets` folder and classifies every entry
//! into an [`AssetKind`]. The browser, preview and details panels are driven by
//! this data, so adding support for a new asset type only requires extending
//! [`AssetKind`] (plus the matching renderer in the preview/details panels).

use std::{
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

/// High-level classification of a content entry. Drives which preview and
/// details UI are used, and which file extensions map to which kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetKind {
    Folder,
    Scene,
    Texture,
    Model,
    Material,
    Script,
    Shader,
    Audio,
    Unsupported,
}

impl AssetKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Folder => "Folder",
            Self::Scene => "Scene",
            Self::Texture => "Texture",
            Self::Model => "Model",
            Self::Material => "Material",
            Self::Script => "Script",
            Self::Shader => "Shader",
            Self::Audio => "Audio",
            Self::Unsupported => "Unsupported",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            Self::Folder => crate::icons::Icons::FOLDER,
            Self::Scene => crate::icons::Icons::SCENE,
            Self::Texture => crate::icons::Icons::TEXTURE,
            Self::Model => crate::icons::Icons::MODEL,
            Self::Material => crate::icons::Icons::MATERIAL,
            Self::Script => crate::icons::Icons::SCRIPT,
            Self::Shader => crate::icons::Icons::SHADER,
            Self::Audio => crate::icons::Icons::AUDIO,
            Self::Unsupported => crate::icons::Icons::FILE,
        }
    }
}

/// Rendering mode of the central asset preview viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewMode {
    Mesh,
    Texture,
    Material,
    Scene,
}

impl PreviewMode {
    pub const ALL: [PreviewMode; 4] = [
        PreviewMode::Mesh,
        PreviewMode::Texture,
        PreviewMode::Material,
        PreviewMode::Scene,
    ];

    pub fn label(self) -> &'static str {
        match self {
            PreviewMode::Mesh => "3D Model",
            PreviewMode::Texture => "Texture",
            PreviewMode::Material => "Material",
            PreviewMode::Scene => "Scene",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            PreviewMode::Mesh => "Model Preview",
            PreviewMode::Texture => "Texture Preview",
            PreviewMode::Material => "Material Preview",
            PreviewMode::Scene => "Scene Preview",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            PreviewMode::Mesh => "Orbit, zoom, and inspect 3D geometry",
            PreviewMode::Texture => "Zoom, pan, and inspect pixel values",
            PreviewMode::Material => "Preview material on a sphere with parameters",
            PreviewMode::Scene => "Open scene in the main Scene Editor",
        }
    }
}

/// Classify a path by its extension. Directories are folders.
pub fn classify(path: &Path) -> AssetKind {
    if path.is_dir() {
        return AssetKind::Folder;
    }
    match path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "ron" | "scene" | "lvl" | "umap" => AssetKind::Scene,
        "png" | "jpg" | "jpeg" | "bmp" | "tga" | "dds" | "hdr" | "exr" | "ktx" => {
            AssetKind::Texture
        }
        "obj" | "fbx" | "gltf" | "glb" | "dae" | "blend" | "3ds" | "msh" => AssetKind::Model,
        "mat" | "material" | "matx" => AssetKind::Material,
        "rs" | "lua" | "py" | "js" | "ts" => AssetKind::Script,
        "wgsl" | "hlsl" | "glsl" | "shader" | "spv" => AssetKind::Shader,
        "wav" | "mp3" | "ogg" | "flac" => AssetKind::Audio,
        _ => AssetKind::Unsupported,
    }
}

/// A single discovered entry in the content tree.
#[derive(Clone, Debug)]
pub struct AssetEntry {
    pub path: PathBuf,
    pub name: String,
    pub kind: AssetKind,
    pub is_dir: bool,
    pub size_bytes: u64,
    pub modified: Option<SystemTime>,
}

impl AssetEntry {
    pub fn from_path(path: &Path) -> Option<Self> {
        let meta = fs::metadata(path).ok()?;
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let kind = classify(path);
        let size_bytes = meta.len();
        let modified = meta.modified().ok();
        Some(Self {
            path: path.to_path_buf(),
            name,
            kind,
            is_dir: meta.is_dir(),
            size_bytes,
            modified,
        })
    }

    /// Display extension without the leading dot, e.g. "obj", "png".
    pub fn extension(&self) -> String {
        self.path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
    }

    /// Human-readable size, e.g. "4.2 KB".
    pub fn size_display(&self) -> String {
        format_bytes(self.size_bytes)
    }
}

/// Format a byte count with SI-ish units.
pub fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut size = bytes as f64;
    let mut unit = UNITS[0];
    for &next in &UNITS[1..] {
        if size < 1024.0 {
            break;
        }
        size /= 1024.0;
        unit = next;
    }
    if unit == "B" {
        format!("{bytes} B")
    } else {
        format!("{size:.1} {unit}")
    }
}

/// Format a system time as "YYYY-MM-DD HH:MM".
pub fn format_modified(time: SystemTime) -> String {
    let Ok(duration) = time.duration_since(SystemTime::UNIX_EPOCH) else {
        return "unknown".into();
    };
    let secs = duration.as_secs();
    let days = secs / 86400;
    let rem = secs % 86400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;

    // Civil date from days since epoch (Howard Hinnant's algorithm).
    let z = days as i64 + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02} {hour:02}:{minute:02}")
}

/// One entry of the folder tree, with enough info to render expand/collapse.
#[derive(Clone, Debug)]
pub struct FolderNode {
    pub path: PathBuf,
    pub name: String,
    pub children: Vec<FolderNode>,
}

/// Recursively collect folders under `dir` (depth-limited), preserving sort order.
pub fn build_folder_tree(root: &Path, max_depth: usize) -> FolderNode {
    let name = root
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| root.to_string_lossy().to_string());
    let mut node = FolderNode {
        path: root.to_path_buf(),
        name,
        children: Vec::new(),
    };
    if max_depth == 0 {
        return node;
    }
    let mut children: Vec<FolderNode> = fs::read_dir(root)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .filter(|p| {
            // Skip hidden / editor temp folders.
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| !n.starts_with('.') && !n.starts_with('@'))
        })
        .map(|p| build_folder_tree(&p, max_depth - 1))
        .collect();
    children.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    node.children = children;
    node
}

/// Count asset files (not folders) recursively under `dir`.
pub fn count_assets(dir: &Path) -> usize {
    let mut count = 0;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        if let Ok(entries) = fs::read_dir(&current) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    count += 1;
                }
            }
        }
    }
    count
}

/// Minimal Wavefront OBJ parser: positions, face indices, and (when
/// present) per-vertex normals (`vn`) and UVs (`vt`) captured from
/// `v/vt/vn` face tokens. Good enough for a preview mesh: a vertex
/// referenced with several different vt/vn pairs keeps the last one.
pub struct ObjMesh {
    pub vertices: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    /// Per-vertex normals parallel to `vertices`; empty when the OBJ
    /// has no `vn` data.
    pub normals: Vec<[f32; 3]>,
    /// Per-vertex UVs parallel to `vertices`; empty when the OBJ has
    /// no `vt` data.
    pub uvs: Vec<[f32; 2]>,
}

impl ObjMesh {
    /// Parse OBJ text. `Err` when no vertices/faces were found or when
    /// any vertex position is non-finite (NaN or ±infinity): such a
    /// position must never reach a GPU vertex buffer, and the caller
    /// gets an explicit diagnostic instead of a silent fallback.
    pub fn parse(text: &str) -> Result<Self, String> {
        /// Resolve a 1-based (or negative relative) OBJ index against a
        /// list length. `None` for unparseable or out-of-range tokens.
        fn resolve_index(token: &str, len: usize) -> Option<usize> {
            let i: i64 = token.parse().ok()?;
            let len = len as i64;
            let resolved = if i < 0 { len + i } else { i - 1 };
            (resolved >= 0 && (resolved as usize) < len as usize).then_some(resolved as usize)
        }

        let mut vertices = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        // Per-vertex captures, grown on demand alongside `vertices`:
        // slot i holds the last vt/vn referenced by vertex i.
        let mut vertex_normals: Vec<[f32; 3]> = Vec::new();
        let mut vertex_uvs: Vec<[f32; 2]> = Vec::new();
        let mut has_normals = false;
        let mut has_uvs = false;
        for line in text.lines() {
            let line = line.trim();
            if let Some(rest) = line.strip_prefix("vn ") {
                let mut nums = rest.split_ascii_whitespace();
                if let (Some(x), Some(y), Some(z)) = (
                    nums.next().and_then(|s| s.parse::<f32>().ok()),
                    nums.next().and_then(|s| s.parse::<f32>().ok()),
                    nums.next().and_then(|s| s.parse::<f32>().ok()),
                ) {
                    normals.push([x, y, z]);
                }
            } else if let Some(rest) = line.strip_prefix("vt ") {
                let mut nums = rest.split_ascii_whitespace();
                if let (Some(u), Some(v)) = (
                    nums.next().and_then(|s| s.parse::<f32>().ok()),
                    nums.next().and_then(|s| s.parse::<f32>().ok()),
                ) {
                    uvs.push([u, v]);
                }
            } else if let Some(rest) = line.strip_prefix('v') {
                if rest.starts_with(' ') {
                    let mut nums = rest.split_ascii_whitespace();
                    if let (Some(x), Some(y), Some(z)) = (
                        nums.next().and_then(|s| s.parse::<f32>().ok()),
                        nums.next().and_then(|s| s.parse::<f32>().ok()),
                        nums.next().and_then(|s| s.parse::<f32>().ok()),
                    ) {
                        vertices.push([x, y, z]);
                        vertex_normals.push([0.0, 1.0, 0.0]);
                        vertex_uvs.push([0.0, 0.0]);
                    }
                }
            } else if let Some(rest) = line.strip_prefix('f') {
                if rest.starts_with(' ') {
                    // Resolve every `v/vt/vn` corner first (out-of-range
                    // corners are skipped, as before), then triangulate
                    // the polygon as a fan (0, i, i+1).
                    let mut corners: Vec<(usize, Option<usize>, Option<usize>)> = Vec::new();
                    for token in rest.split_ascii_whitespace() {
                        let mut parts = token.split('/');
                        let v_token = parts.next().unwrap_or("");
                        let Some(v_index) = resolve_index(v_token, vertices.len()) else {
                            continue;
                        };
                        let vt_index = parts
                            .next()
                            .filter(|t| !t.is_empty())
                            .and_then(|t| resolve_index(t, uvs.len()));
                        let vn_index = parts
                            .next()
                            .filter(|t| !t.is_empty())
                            .and_then(|t| resolve_index(t, normals.len()));
                        corners.push((v_index, vt_index, vn_index));
                    }
                    for i in 1..corners.len().saturating_sub(1) {
                        for corner in [corners[0], corners[i], corners[i + 1]] {
                            let (v_index, vt_index, vn_index) = corner;
                            if let Some(vt) = vt_index {
                                vertex_uvs[v_index] = uvs[vt];
                                has_uvs = true;
                            }
                            if let Some(vn) = vn_index {
                                vertex_normals[v_index] = normals[vn];
                                has_normals = true;
                            }
                            indices.push(v_index as u32);
                        }
                    }
                }
            }
        }
        if let Some((index, _)) = vertices
            .iter()
            .enumerate()
            .find(|(_, v)| !v.iter().all(|c| c.is_finite()))
        {
            return Err(format!(
                "OBJ contains a non-finite vertex position at vertex {index}"
            ));
        }
        if vertices.is_empty() || indices.is_empty() {
            return Err("OBJ contains no vertices/faces".to_string());
        }
        Ok(Self {
            vertices,
            indices,
            normals: if has_normals {
                vertex_normals
            } else {
                Vec::new()
            },
            uvs: if has_uvs { vertex_uvs } else { Vec::new() },
        })
    }

    /// Parse all meshes from a glTF (.gltf or .glb) file into an `ObjMesh` for 3D preview.
    /// `Err` when the file cannot be loaded, contains no geometry, or any
    /// vertex position is non-finite.
    pub fn parse_gltf(path: &std::path::Path) -> Result<Self, String> {
        let (document, buffers, _) = gltf::import(path)
            .map_err(|e| format!("failed to load glTF {}: {e}", path.display()))?;
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        for mesh in document.meshes() {
            for primitive in mesh.primitives() {
                let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
                let base_vertex = vertices.len() as u32;

                if let Some(pos_iter) = reader.read_positions() {
                    for pos in pos_iter {
                        vertices.push(pos);
                    }
                }

                if let Some(indices_iter) = reader.read_indices() {
                    for idx in indices_iter.into_u32() {
                        indices.push(base_vertex + idx);
                    }
                } else {
                    // Non-indexed geometry: sequential indices
                    let vert_count = vertices.len() as u32 - base_vertex;
                    for i in 0..vert_count {
                        indices.push(base_vertex + i);
                    }
                }
            }
        }

        if let Some((index, _)) = vertices
            .iter()
            .enumerate()
            .find(|(_, v)| !v.iter().all(|c| c.is_finite()))
        {
            return Err(format!(
                "glTF contains a non-finite vertex position at vertex {index}"
            ));
        }
        if vertices.is_empty() || indices.is_empty() {
            Err("glTF contains no vertices/faces".to_string())
        } else {
            Ok(Self {
                vertices,
                indices,
                normals: Vec::new(),
                uvs: Vec::new(),
            })
        }
    }

    /// Number of triangles (assumes triangulated faces; larger polygons are
    /// fanned).
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Bounds of all vertices: (min, max).
    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for v in &self.vertices {
            for axis in 0..3 {
                min[axis] = min[axis].min(v[axis]);
                max[axis] = max[axis].max(v[axis]);
            }
        }
        if !min[0].is_finite() {
            min = [0.0; 3];
            max = [0.0; 3];
        }
        (min, max)
    }

    /// Convert into `MeshData` ready for GPU upload.
    pub fn to_mesh_data(&self, name: String) -> crate::gltf_importer::MeshData {
        // Bounds follow the shared MeshBounds contract: finite points
        // only, and the recognizably-empty sentinel when there are none
        // (never a fake zero box at the origin).
        let points: Vec<glam::Vec3> = self.vertices.iter().map(|p| glam::Vec3::from(*p)).collect();
        let bounds = crate::gltf_importer::MeshBounds::from_finite_points(&points)
            .unwrap_or(crate::gltf_importer::MeshBounds::EMPTY);
        let vertices = self
            .vertices
            .iter()
            .enumerate()
            .map(|(i, &pos)| crate::gltf_importer::MeshVertex {
                position: pos,
                normal: self.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                tex_coords: self.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                tangent: [1.0, 0.0, 0.0, 1.0],
            })
            .collect();
        crate::gltf_importer::MeshData {
            vertices,
            indices: self.indices.clone(),
            primitive_type: crate::gltf_importer::PrimitiveType::Triangles,
            bounds,
            name,
            material: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_extensions() {
        assert_eq!(classify(Path::new("a.png")), AssetKind::Texture);
        assert_eq!(classify(Path::new("a.OBJ")), AssetKind::Model);
        assert_eq!(classify(Path::new("a.mat")), AssetKind::Material);
        assert_eq!(classify(Path::new("a.ron")), AssetKind::Scene);
        assert_eq!(classify(Path::new("a.rs")), AssetKind::Script);
        assert_eq!(classify(Path::new("a.wgsl")), AssetKind::Shader);
        assert_eq!(classify(Path::new("a.unknown")), AssetKind::Unsupported);
        // Non-existent paths are never Folder (is_dir() returns false)
        assert_ne!(classify(Path::new("dir")), AssetKind::Folder);
        // Real directory is classified as Folder
        let temp = std::env::temp_dir().join("assets_ui_classify_test_dir");
        std::fs::create_dir_all(&temp).ok();
        assert_eq!(classify(&temp), AssetKind::Folder);
        let _ = std::fs::remove_dir(&temp);
    }

    #[test]
    fn parse_obj_mesh() {
        let text = "# cube\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
        let mesh = ObjMesh::parse(text).expect("mesh");
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.triangle_count(), 1);
        let (min, max) = mesh.bounds();
        assert_eq!(min, [0.0, 0.0, 0.0]);
        assert_eq!(max, [1.0, 1.0, 0.0]);
    }

    #[test]
    fn obj_parse_rejects_non_finite_positions() {
        assert!(
            ObjMesh::parse("v 0 0 0\nv nan 0 0\nv 0 1 0\nf 1 2 3\n").is_err(),
            "NaN vertex must be an explicit parse error, not a silent fallback"
        );
        assert!(ObjMesh::parse("v 0 0 0\nv inf 0 0\nv 0 1 0\nf 1 2 3\n").is_err());
        assert!(ObjMesh::parse("v 0 0 0\nv 1e999 0 0\nv 0 1 0\nf 1 2 3\n").is_err());
    }

    #[test]
    fn obj_parse_valid_triangle_still_works() {
        let mesh = ObjMesh::parse("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").expect("valid OBJ");
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices.len(), 3);
        let data = mesh.to_mesh_data("tri".to_string());
        assert!(data.bounds.is_valid());
    }

    #[test]
    fn obj_parse_captures_normals_and_uvs_and_fans_quads() {
        // Quad with per-corner vt/vn: fan triangulation (0,1,2)+(0,2,3),
        // normals/uvs captured per vertex.
        let text = "\
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
vn 0 1 0
vn 1 0 0
vn 0 0 -1
f 1/1/1 2/2/2 3/3/3 4/4/4
";
        let mesh = ObjMesh::parse(text).expect("valid OBJ");
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(mesh.triangle_count(), 2);
        assert_eq!(mesh.uvs.len(), 4);
        assert_eq!(mesh.uvs[2], [1.0, 1.0]);
        assert_eq!(mesh.normals.len(), 4);
        assert_eq!(mesh.normals[1], [0.0, 1.0, 0.0]);
        let data = mesh.to_mesh_data("quad".to_string());
        assert_eq!(data.vertices[2].tex_coords, [1.0, 1.0]);
        assert_eq!(data.vertices[3].normal, [0.0, 0.0, -1.0]);
        assert_eq!(data.vertices[0].tex_coords, [0.0, 0.0]);
    }

    #[test]
    fn obj_parse_without_vt_vn_keeps_empty_attributes() {
        let mesh = ObjMesh::parse("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1//1 2//1 3//1\nvn 0 0 1\n")
            .expect("valid OBJ");
        // vn line after the face is not referenced by any corner yet at
        // face time, so no normals are captured.
        assert!(mesh.normals.is_empty());
        assert!(mesh.uvs.is_empty());

        let mesh = ObjMesh::parse("vn 0 0 1\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1//1 2//1 3//1\n")
            .expect("valid OBJ");
        assert_eq!(mesh.normals, vec![[0.0, 0.0, 1.0]; 3]);
        let data = mesh.to_mesh_data("tri".to_string());
        assert_eq!(data.vertices[0].normal, [0.0, 0.0, 1.0]);
        assert_eq!(data.vertices[0].tex_coords, [0.0, 0.0]);
    }

    #[test]
    fn format_bytes_units() {
        assert_eq!(format_bytes(500), "500 B");
        assert_eq!(format_bytes(2048), "2.0 KB");
        assert_eq!(format_bytes(5 * 1024 * 1024), "5.0 MB");
    }

    #[test]
    fn folder_tree_counts_assets() {
        let root = std::env::temp_dir().join(format!("engine_asset_tree_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("models")).unwrap();
        fs::write(root.join("models").join("cube.obj"), "v 0 0 0\n").unwrap();
        fs::write(root.join("readme.txt"), "hi").unwrap();
        let tree = build_folder_tree(&root, 4);
        assert_eq!(tree.children.len(), 1);
        assert_eq!(count_assets(&root), 2);
        let _ = fs::remove_dir_all(&root);
    }
}
