//! glTF 2.0 Importer for Rust Engine
//!
//! Supports .gltf and .glb files with:
//! - Meshes (positions, normals, UVs, tangents, indices)
//! - Scene hierarchy (nodes, transforms)
//! - Materials (PBR metallic-roughness)
//! - Textures (embedded in GLB or external)

use crate::{
    asset_database::{AssetId, AssetLoadState, AssetMetadata, AssetType, derive_sub_asset_id},
    asset_importer::{AssetImporter, ImportContext, ImportError, ImportResult},
    assets::AssetData,
};
use glam::{Mat4, Quat, Vec3};
use gltf::{Document, Gltf, mesh::Mode};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, path::Path};

/// CPU-side mesh data
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshData {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub primitive_type: PrimitiveType,
    pub bounds: MeshBounds,
    pub name: String,
    /// Material this primitive renders with. `None` only in assets
    /// serialized before per-primitive materials existed.
    #[serde(default)]
    pub material: Option<AssetId>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tex_coords: [f32; 2],
    pub tangent: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrimitiveType {
    Triangles,
    Lines,
    Points,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct MeshBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl MeshBounds {
    /// Canonical empty-geometry bounds. Recognizably invalid (`is_valid`
    /// is false), so consumers must skip it rather than treating it as a
    /// real, e.g. zero-size, box.
    pub const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    /// A bounds box is usable only when every coordinate is finite and
    /// min does not exceed max on any axis.
    pub fn is_valid(&self) -> bool {
        self.min
            .iter()
            .chain(self.max.iter())
            .all(|v| v.is_finite())
            && (0..3).all(|i| self.min[i] <= self.max[i])
    }

    /// Bounds over the finite points only; a point with any non-finite
    /// component (NaN or ±infinity) is ignored entirely. Returns `None`
    /// when no finite point exists (empty or all-invalid geometry).
    pub fn from_finite_points(points: &[Vec3]) -> Option<Self> {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        let mut any = false;
        for p in points {
            if !p.is_finite() {
                continue;
            }
            min = min.min(*p);
            max = max.max(*p);
            any = true;
        }
        any.then(|| Self {
            min: min.into(),
            max: max.into(),
        })
    }
}

/// CPU-side material data (PBR metallic-roughness)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MaterialData {
    pub name: String,
    pub base_color_factor: [f32; 4],
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub base_color_texture: Option<TextureRef>,
    pub metallic_roughness_texture: Option<TextureRef>,
    pub normal_texture: Option<TextureRef>,
    pub occlusion_texture: Option<TextureRef>,
    pub emissive_texture: Option<TextureRef>,
    pub emissive_factor: [f32; 3],
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    /// Multiplier from `normalTexture.scale` (glTF default 1.0).
    #[serde(default = "default_material_factor")]
    pub normal_scale: f32,
    /// Strength from `occlusionTexture.strength` (glTF default 1.0).
    #[serde(default = "default_material_factor")]
    pub occlusion_strength: f32,
}

fn default_material_factor() -> f32 {
    1.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlphaMode {
    Opaque,
    Mask,
    Blend,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextureRef {
    pub texture_id: AssetId,
    pub tex_coord: u32,
}

/// glTF wrapping mode (maps 1:1 onto wgpu address modes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum TextureWrapMode {
    ClampToEdge,
    #[default]
    Repeat,
    MirroredRepeat,
}

/// glTF filter mode. `Nearest` covers the NEAREST family, `Linear` the LINEAR family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum TextureFilterMode {
    Nearest,
    #[default]
    Linear,
}

/// glTF minification filter modes (glTF 2.0 constants 9728, 9729, 9984, 9985, 9986, 9987)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum TextureMinFilter {
    Nearest,
    Linear,
    NearestMipmapNearest,
    LinearMipmapNearest,
    NearestMipmapLinear,
    #[default]
    LinearMipmapLinear,
}

impl TextureMinFilter {
    /// Returns (min_filter, mipmap_filter, lod_max_clamp) for wgpu sampler creation.
    pub fn to_wgpu(&self) -> (wgpu::FilterMode, wgpu::FilterMode, f32) {
        match self {
            TextureMinFilter::Nearest => {
                (wgpu::FilterMode::Nearest, wgpu::FilterMode::Nearest, 0.0)
            }
            TextureMinFilter::Linear => (wgpu::FilterMode::Linear, wgpu::FilterMode::Nearest, 0.0),
            TextureMinFilter::NearestMipmapNearest => {
                (wgpu::FilterMode::Nearest, wgpu::FilterMode::Nearest, 32.0)
            }
            TextureMinFilter::LinearMipmapNearest => {
                (wgpu::FilterMode::Linear, wgpu::FilterMode::Nearest, 32.0)
            }
            TextureMinFilter::NearestMipmapLinear => {
                (wgpu::FilterMode::Nearest, wgpu::FilterMode::Linear, 32.0)
            }
            TextureMinFilter::LinearMipmapLinear => {
                (wgpu::FilterMode::Linear, wgpu::FilterMode::Linear, 32.0)
            }
        }
    }

    /// Whether this filter samples mip levels > 0.
    pub fn is_mipmapped(&self) -> bool {
        !matches!(self, TextureMinFilter::Nearest | TextureMinFilter::Linear)
    }
}

/// Semantic role of a texture, used to guide mipmap filtering downsampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum TextureSemantic {
    #[default]
    Color,
    Emissive,
    LinearData,
    NormalMap,
}

/// Sampler settings taken from the glTF texture. Defaults match the glTF spec
/// (repeat + linear) so assets serialized before sampler support still load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TextureSamplerSettings {
    pub wrap_s: TextureWrapMode,
    pub wrap_t: TextureWrapMode,
    pub mag_filter: TextureFilterMode,
    pub min_filter: TextureFilterMode,
    pub mipmap_filter: TextureFilterMode,
    #[serde(default)]
    pub min_filter_complete: Option<TextureMinFilter>,
}

impl Default for TextureSamplerSettings {
    fn default() -> Self {
        Self {
            wrap_s: TextureWrapMode::Repeat,
            wrap_t: TextureWrapMode::Repeat,
            mag_filter: TextureFilterMode::Linear,
            min_filter: TextureFilterMode::Linear,
            mipmap_filter: TextureFilterMode::Linear,
            min_filter_complete: Some(TextureMinFilter::LinearMipmapLinear),
        }
    }
}

impl TextureSamplerSettings {
    pub fn resolved_min_filter(&self) -> TextureMinFilter {
        if let Some(complete) = self.min_filter_complete {
            complete
        } else {
            match (self.min_filter, self.mipmap_filter) {
                (TextureFilterMode::Nearest, TextureFilterMode::Nearest) => {
                    TextureMinFilter::NearestMipmapNearest
                }
                (TextureFilterMode::Nearest, TextureFilterMode::Linear) => {
                    TextureMinFilter::NearestMipmapLinear
                }
                (TextureFilterMode::Linear, TextureFilterMode::Nearest) => {
                    TextureMinFilter::LinearMipmapNearest
                }
                (TextureFilterMode::Linear, TextureFilterMode::Linear) => {
                    TextureMinFilter::LinearMipmapLinear
                }
            }
        }
    }

    pub fn lod_max_clamp(&self) -> f32 {
        self.resolved_min_filter().to_wgpu().2
    }
}

/// CPU-side texture data
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextureData {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub data: Vec<u8>,
    pub is_srgb: bool,
    /// glTF sampler. Absent in assets written before sampler support.
    #[serde(default)]
    pub sampler: TextureSamplerSettings,
    /// Texture semantic role hint for mipmap downsampling
    #[serde(default)]
    pub semantic: Option<TextureSemantic>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextureFormat {
    R8,
    Rg8,
    Rgb8,
    Rgba8,
    R16,
    Rg16,
    Rgb16,
    Rgba16,
    R32Float,
    Rg32Float,
    Rgb32Float,
    Rgba32Float,
}

/// CPU-side node data for scene hierarchy
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeData {
    pub name: String,
    pub transform: NodeTransform,
    /// First primitive mesh of the node's glTF mesh, kept for
    /// back-compat; use `meshes` for every primitive sub-asset.
    pub mesh: Option<AssetId>,
    /// Every primitive mesh sub-asset of the node's glTF mesh, in
    /// primitive order. Empty in assets serialized before
    /// per-primitive segmentation.
    #[serde(default)]
    pub meshes: Vec<AssetId>,
    pub skin: Option<AssetId>,
    pub children: Vec<AssetId>,
    pub camera: Option<AssetId>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct NodeTransform {
    pub translation: [f32; 3],
    pub rotation: [f32; 4], // quaternion x,y,z,w
    pub scale: [f32; 3],
    pub matrix: Option<[f32; 16]>,
}

impl NodeTransform {
    pub fn to_matrix(&self) -> Mat4 {
        if let Some(m) = self.matrix {
            Mat4::from_cols_array_2d(&[
                [m[0], m[1], m[2], m[3]],
                [m[4], m[5], m[6], m[7]],
                [m[8], m[9], m[10], m[11]],
                [m[12], m[13], m[14], m[15]],
            ])
        } else {
            let translation = Mat4::from_translation(Vec3::from(self.translation));
            let rotation = Mat4::from_quat(Quat::from_xyzw(
                self.rotation[0],
                self.rotation[1],
                self.rotation[2],
                self.rotation[3],
            ));
            let scale = Mat4::from_scale(Vec3::from(self.scale));
            translation * rotation * scale
        }
    }
}

/// glTF Importer
pub struct GltfImporter;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImportDiagnosticKind {
    UnsupportedPrimitiveMode,
    UnsupportedMaterialExtension,
    UnsupportedTextureCoordinateSet,
    MissingReference,
    InvalidImageData,
    InvalidVertexData,
    InvalidDependency,
    FallbackMaterial,
    UnsupportedFeature,
}

/// A non-fatal problem found while parsing a glTF document. Diagnostics
/// never abort the import; the affected feature is skipped or replaced
/// with a fallback and parsing continues.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImportDiagnostic {
    pub kind: ImportDiagnosticKind,
    pub message: String,
    pub node: Option<usize>,
    pub mesh: Option<usize>,
    pub primitive: Option<usize>,
    pub material: Option<usize>,
    pub texture: Option<usize>,
}

impl ImportDiagnostic {
    fn new(kind: ImportDiagnosticKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            node: None,
            mesh: None,
            primitive: None,
            material: None,
            texture: None,
        }
    }
}

pub struct ImportedTexture {
    pub gltf_index: usize,
    pub asset_id: AssetId,
    pub data: TextureData,
}

pub struct ImportedMaterial {
    pub gltf_index: usize,
    pub asset_id: AssetId,
    pub is_default: bool,
    pub data: MaterialData,
}

pub struct ImportedPrimitive {
    pub mesh_index: usize,
    pub primitive_index: usize,
    pub asset_id: AssetId,
    /// Always resolved: the primitive's own material, or the
    /// synthesized default material when the primitive has none.
    pub material: AssetId,
    pub data: MeshData,
}

pub struct ImportedNode {
    pub gltf_index: usize,
    pub asset_id: AssetId,
    pub data: NodeData,
}

pub struct ImportedScene {
    pub gltf_index: usize,
    pub asset_id: AssetId,
    pub data: SceneData,
}

/// The result of purely parsing a glTF document: every sub-asset with a
/// deterministic id and its payload, plus all diagnostics. Parsing has
/// no registry or storage side effects; `GltfImporter::import` registers
/// and stores these payloads afterwards.
pub struct ImportedModel {
    pub root_id: AssetId,
    pub source_path: String,
    pub textures: Vec<ImportedTexture>,
    pub materials: Vec<ImportedMaterial>,
    pub primitives: Vec<ImportedPrimitive>,
    pub nodes: Vec<ImportedNode>,
    pub scenes: Vec<ImportedScene>,
    pub default_scene: Option<usize>,
    pub diagnostics: Vec<ImportDiagnostic>,
}

fn sub_asset_id(
    root_id: AssetId,
    kind: &str,
    index: usize,
    primitive_index: Option<usize>,
) -> AssetId {
    derive_sub_asset_id(
        root_id,
        kind,
        u32::try_from(index).unwrap_or(u32::MAX),
        primitive_index.map(|i| u32::try_from(i).unwrap_or(u32::MAX)),
    )
}

/// FNV-1a 64 content hasher over canonical field encodings
/// (length-prefixed strings/byte strings, integers little-endian,
/// floats via `to_bits`). Never hashes raw struct memory, so identical
/// payloads always produce identical revisions.
struct ContentHasher(u64);

impl ContentHasher {
    fn new(tag: &str) -> Self {
        let mut hasher = Self(0xcbf2_9ce4_8422_2325);
        hasher.write_bytes(tag.as_bytes());
        hasher
    }

    fn write_byte(&mut self, byte: u8) {
        self.0 ^= u64::from(byte);
        self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        for &byte in bytes {
            self.write_byte(byte);
        }
    }

    fn write_str(&mut self, value: &str) {
        self.write_bytes(value.as_bytes());
    }

    fn write_u8(&mut self, value: u8) {
        self.write_byte(value);
    }

    fn write_bool(&mut self, value: bool) {
        self.write_byte(u8::from(value));
    }

    fn write_u32(&mut self, value: u32) {
        for byte in value.to_le_bytes() {
            self.write_byte(byte);
        }
    }

    fn write_u64(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.write_byte(byte);
        }
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn write_f32(&mut self, value: f32) {
        self.write_u32(value.to_bits());
    }

    fn write_uuid(&mut self, id: &AssetId) {
        for &byte in id.0.as_bytes() {
            self.write_byte(byte);
        }
    }

    fn write_opt_uuid(&mut self, value: Option<AssetId>) {
        match value {
            None => self.write_byte(0),
            Some(id) => {
                self.write_byte(1);
                self.write_uuid(&id);
            }
        }
    }

    fn write_opt_texture_ref(&mut self, value: Option<&TextureRef>) {
        match value {
            None => self.write_byte(0),
            Some(tex_ref) => {
                self.write_byte(1);
                self.write_uuid(&tex_ref.texture_id);
                self.write_u32(tex_ref.tex_coord);
            }
        }
    }

    fn finish(self) -> u64 {
        self.0
    }
}

fn texture_format_code(format: TextureFormat) -> u8 {
    match format {
        TextureFormat::R8 => 0,
        TextureFormat::Rg8 => 1,
        TextureFormat::Rgb8 => 2,
        TextureFormat::Rgba8 => 3,
        TextureFormat::R16 => 4,
        TextureFormat::Rg16 => 5,
        TextureFormat::Rgb16 => 6,
        TextureFormat::Rgba16 => 7,
        TextureFormat::R32Float => 8,
        TextureFormat::Rg32Float => 9,
        TextureFormat::Rgb32Float => 10,
        TextureFormat::Rgba32Float => 11,
    }
}

fn wrap_mode_code(mode: TextureWrapMode) -> u8 {
    match mode {
        TextureWrapMode::ClampToEdge => 0,
        TextureWrapMode::Repeat => 1,
        TextureWrapMode::MirroredRepeat => 2,
    }
}

fn filter_mode_code(mode: TextureFilterMode) -> u8 {
    match mode {
        TextureFilterMode::Nearest => 0,
        TextureFilterMode::Linear => 1,
    }
}

fn min_filter_code(filter: TextureMinFilter) -> u8 {
    match filter {
        TextureMinFilter::Nearest => 0,
        TextureMinFilter::Linear => 1,
        TextureMinFilter::NearestMipmapNearest => 2,
        TextureMinFilter::LinearMipmapNearest => 3,
        TextureMinFilter::NearestMipmapLinear => 4,
        TextureMinFilter::LinearMipmapLinear => 5,
    }
}

fn texture_revision(data: &TextureData) -> u64 {
    let mut hasher = ContentHasher::new("texture");
    hasher.write_str(&data.name);
    hasher.write_u32(data.width);
    hasher.write_u32(data.height);
    hasher.write_u8(texture_format_code(data.format));
    hasher.write_bytes(&data.data);
    hasher.write_bool(data.is_srgb);
    let sampler = &data.sampler;
    hasher.write_u8(wrap_mode_code(sampler.wrap_s));
    hasher.write_u8(wrap_mode_code(sampler.wrap_t));
    hasher.write_u8(filter_mode_code(sampler.mag_filter));
    hasher.write_u8(filter_mode_code(sampler.min_filter));
    hasher.write_u8(filter_mode_code(sampler.mipmap_filter));
    match sampler.min_filter_complete {
        None => hasher.write_byte(0),
        Some(filter) => {
            hasher.write_byte(1);
            hasher.write_u8(min_filter_code(filter));
        }
    }
    match data.semantic {
        None => hasher.write_byte(0),
        Some(TextureSemantic::Color) => {
            hasher.write_byte(1);
            hasher.write_u8(0);
        }
        Some(TextureSemantic::Emissive) => {
            hasher.write_byte(1);
            hasher.write_u8(1);
        }
        Some(TextureSemantic::LinearData) => {
            hasher.write_byte(1);
            hasher.write_u8(2);
        }
        Some(TextureSemantic::NormalMap) => {
            hasher.write_byte(1);
            hasher.write_u8(3);
        }
    }
    hasher.finish()
}

fn material_revision(data: &MaterialData) -> u64 {
    let mut hasher = ContentHasher::new("material");
    hasher.write_str(&data.name);
    for component in data.base_color_factor {
        hasher.write_f32(component);
    }
    hasher.write_f32(data.metallic_factor);
    hasher.write_f32(data.roughness_factor);
    hasher.write_opt_texture_ref(data.base_color_texture.as_ref());
    hasher.write_opt_texture_ref(data.metallic_roughness_texture.as_ref());
    hasher.write_opt_texture_ref(data.normal_texture.as_ref());
    hasher.write_opt_texture_ref(data.occlusion_texture.as_ref());
    hasher.write_opt_texture_ref(data.emissive_texture.as_ref());
    for component in data.emissive_factor {
        hasher.write_f32(component);
    }
    hasher.write_u8(match data.alpha_mode {
        AlphaMode::Opaque => 0,
        AlphaMode::Mask => 1,
        AlphaMode::Blend => 2,
    });
    hasher.write_f32(data.alpha_cutoff);
    hasher.write_bool(data.double_sided);
    hasher.write_f32(data.normal_scale);
    hasher.write_f32(data.occlusion_strength);
    hasher.finish()
}

fn mesh_revision(data: &MeshData) -> u64 {
    let mut hasher = ContentHasher::new("mesh");
    hasher.write_str(&data.name);
    hasher.write_u8(match data.primitive_type {
        PrimitiveType::Triangles => 0,
        PrimitiveType::Lines => 1,
        PrimitiveType::Points => 2,
    });
    hasher.write_opt_uuid(data.material);
    for component in data.bounds.min {
        hasher.write_f32(component);
    }
    for component in data.bounds.max {
        hasher.write_f32(component);
    }
    hasher.write_usize(data.vertices.len());
    for vertex in &data.vertices {
        for component in vertex.position {
            hasher.write_f32(component);
        }
        for component in vertex.normal {
            hasher.write_f32(component);
        }
        for component in vertex.tex_coords {
            hasher.write_f32(component);
        }
        for component in vertex.tangent {
            hasher.write_f32(component);
        }
    }
    hasher.write_usize(data.indices.len());
    for index in &data.indices {
        hasher.write_u32(*index);
    }
    hasher.finish()
}

fn node_revision(data: &NodeData) -> u64 {
    let mut hasher = ContentHasher::new("node");
    hasher.write_str(&data.name);
    for component in data.transform.translation {
        hasher.write_f32(component);
    }
    for component in data.transform.rotation {
        hasher.write_f32(component);
    }
    for component in data.transform.scale {
        hasher.write_f32(component);
    }
    match &data.transform.matrix {
        None => hasher.write_byte(0),
        Some(matrix) => {
            hasher.write_byte(1);
            for component in matrix {
                hasher.write_f32(*component);
            }
        }
    }
    hasher.write_opt_uuid(data.mesh);
    hasher.write_usize(data.meshes.len());
    for mesh_id in &data.meshes {
        hasher.write_uuid(mesh_id);
    }
    hasher.write_opt_uuid(data.skin);
    hasher.write_opt_uuid(data.camera);
    hasher.write_usize(data.children.len());
    for child_id in &data.children {
        hasher.write_uuid(child_id);
    }
    hasher.finish()
}

fn scene_revision(data: &SceneData) -> u64 {
    let mut hasher = ContentHasher::new("scene");
    hasher.write_str(&data.name);
    hasher.write_bool(data.is_default);
    hasher.write_usize(data.root_nodes.len());
    for node_id in &data.root_nodes {
        hasher.write_uuid(node_id);
    }
    hasher.finish()
}

/// The synthesized material used for primitives without one: white,
/// opaque, default PBR factors, alpha cutoff 0.5.
fn default_material_data() -> MaterialData {
    MaterialData {
        name: "default_material".to_string(),
        base_color_factor: [1.0, 1.0, 1.0, 1.0],
        metallic_factor: 0.0,
        roughness_factor: 1.0,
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

fn load_image_data(image: &gltf::image::Data) -> (u32, u32, TextureFormat, Vec<u8>, bool) {
    let format = match image.format {
        gltf::image::Format::R8 => TextureFormat::R8,
        gltf::image::Format::R8G8 => TextureFormat::Rg8,
        gltf::image::Format::R8G8B8 => TextureFormat::Rgb8,
        gltf::image::Format::R8G8B8A8 => TextureFormat::Rgba8,
        gltf::image::Format::R16 => TextureFormat::R16,
        gltf::image::Format::R16G16 => TextureFormat::Rg16,
        gltf::image::Format::R16G16B16 => TextureFormat::Rgb16,
        gltf::image::Format::R16G16B16A16 => TextureFormat::Rgba16,
        gltf::image::Format::R32G32B32FLOAT => TextureFormat::Rgb32Float,
        gltf::image::Format::R32G32B32A32FLOAT => TextureFormat::Rgba32Float,
    };

    let is_srgb = matches!(
        image.format,
        gltf::image::Format::R8G8B8 | gltf::image::Format::R8G8B8A8
    );

    (
        image.width,
        image.height,
        format,
        image.pixels.clone(),
        is_srgb,
    )
}

fn parse_sampler_settings(sampler: gltf::texture::Sampler) -> TextureSamplerSettings {
    let wrap = |mode: gltf::texture::WrappingMode| match mode {
        gltf::texture::WrappingMode::ClampToEdge => TextureWrapMode::ClampToEdge,
        gltf::texture::WrappingMode::MirroredRepeat => TextureWrapMode::MirroredRepeat,
        gltf::texture::WrappingMode::Repeat => TextureWrapMode::Repeat,
    };
    let min_filter_complete = match sampler.min_filter() {
        Some(gltf::texture::MinFilter::Nearest) => TextureMinFilter::Nearest,
        Some(gltf::texture::MinFilter::Linear) => TextureMinFilter::Linear,
        Some(gltf::texture::MinFilter::NearestMipmapNearest) => {
            TextureMinFilter::NearestMipmapNearest
        }
        Some(gltf::texture::MinFilter::LinearMipmapNearest) => {
            TextureMinFilter::LinearMipmapNearest
        }
        Some(gltf::texture::MinFilter::NearestMipmapLinear) => {
            TextureMinFilter::NearestMipmapLinear
        }
        Some(gltf::texture::MinFilter::LinearMipmapLinear) | None => {
            TextureMinFilter::LinearMipmapLinear
        }
    };
    let min_filter = match sampler.min_filter() {
        Some(gltf::texture::MinFilter::Nearest)
        | Some(gltf::texture::MinFilter::NearestMipmapNearest)
        | Some(gltf::texture::MinFilter::NearestMipmapLinear) => TextureFilterMode::Nearest,
        _ => TextureFilterMode::Linear,
    };
    let mipmap_filter = match sampler.min_filter() {
        Some(gltf::texture::MinFilter::NearestMipmapNearest)
        | Some(gltf::texture::MinFilter::LinearMipmapNearest) => TextureFilterMode::Nearest,
        _ => TextureFilterMode::Linear,
    };
    let mag_filter = match sampler.mag_filter() {
        Some(gltf::texture::MagFilter::Nearest) => TextureFilterMode::Nearest,
        _ => TextureFilterMode::Linear,
    };

    TextureSamplerSettings {
        wrap_s: wrap(sampler.wrap_s()),
        wrap_t: wrap(sampler.wrap_t()),
        mag_filter,
        min_filter,
        mipmap_filter,
        min_filter_complete: Some(min_filter_complete),
    }
}

/// Read the document JSON without glTF validation of extension keys.
/// The `gltf` crate is built without the `extensions` /
/// `KHR_texture_transform` features, so `Material::extensions()` and
/// `Info::texture_transform()` are unavailable; material extension keys
/// and texture transforms are therefore detected from the raw JSON
/// (the `.gltf` text, or the JSON chunk of a `.glb`). Best-effort: any
/// read/parse failure yields `None` and only those two diagnostics are
/// skipped.
fn raw_document_json(path: &Path) -> Option<gltf::json::Value> {
    let bytes = std::fs::read(path).ok()?;
    let json_bytes: &[u8] = if bytes.starts_with(b"glTF") {
        if bytes.len() < 20 {
            return None;
        }
        let chunk_len = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
        if bytes[16..20] != *b"JSON" {
            return None;
        }
        let end = 20usize.checked_add(chunk_len)?;
        bytes.get(20..end)?
    } else {
        &bytes
    };
    gltf::json::deserialize::from_slice(json_bytes).ok()
}

fn raw_value_at<'a>(root: &'a gltf::json::Value, path: &[&str]) -> Option<&'a gltf::json::Value> {
    let mut current = root;
    for key in path {
        current = current.get(*key)?;
    }
    Some(current)
}

fn raw_material_extension_keys(root: &gltf::json::Value, material_index: usize) -> Vec<String> {
    let Some(materials) = root.get("materials").and_then(|m| m.as_array()) else {
        return Vec::new();
    };
    let Some(material) = materials.get(material_index) else {
        return Vec::new();
    };
    material
        .get("extensions")
        .and_then(|e| e.as_object())
        .map(|object| object.keys().cloned().collect())
        .unwrap_or_default()
}

/// For one material, the glTF texture index of every texture slot that
/// carries a `KHR_texture_transform` extension.
fn raw_texture_transform_refs(
    root: &gltf::json::Value,
    material_index: usize,
) -> Vec<Option<usize>> {
    let Some(materials) = root.get("materials").and_then(|m| m.as_array()) else {
        return Vec::new();
    };
    let Some(material) = materials.get(material_index) else {
        return Vec::new();
    };
    let slot_paths: [&[&str]; 5] = [
        &["pbrMetallicRoughness", "baseColorTexture"],
        &["pbrMetallicRoughness", "metallicRoughnessTexture"],
        &["normalTexture"],
        &["occlusionTexture"],
        &["emissiveTexture"],
    ];
    let mut refs = Vec::new();
    for slot_path in slot_paths {
        let Some(slot) = raw_value_at(material, slot_path) else {
            continue;
        };
        let has_transform = slot
            .get("extensions")
            .and_then(|e| e.get("KHR_texture_transform"))
            .is_some();
        if has_transform {
            refs.push(
                slot.get("index")
                    .and_then(|i| i.as_u64())
                    .map(|i| i as usize),
            );
        }
    }
    refs
}

fn parse_material_data(
    material: &gltf::Material,
    index: usize,
    texture_ids: &HashMap<usize, AssetId>,
    diagnostics: &mut Vec<ImportDiagnostic>,
) -> MaterialData {
    let name = material
        .name()
        .map(|n| n.to_string())
        .unwrap_or_else(|| format!("material_{index}"));

    let pbr = material.pbr_metallic_roughness();

    let mut resolve_slot = |texture_index: usize, tex_coord: u32, slot_name: &str| match texture_ids
        .get(&texture_index)
    {
        Some(texture_id) => Some(TextureRef {
            texture_id: *texture_id,
            tex_coord,
        }),
        None => {
            let mut diagnostic = ImportDiagnostic::new(
                ImportDiagnosticKind::MissingReference,
                format!(
                    "material {index} {slot_name} references missing texture {texture_index}; slot ignored"
                ),
            );
            diagnostic.material = Some(index);
            diagnostic.texture = Some(texture_index);
            diagnostics.push(diagnostic);
            None
        }
    };

    let base_color_texture = pbr
        .base_color_texture()
        .and_then(|tex| resolve_slot(tex.texture().index(), tex.tex_coord(), "baseColorTexture"));
    let metallic_roughness_texture = pbr.metallic_roughness_texture().and_then(|tex| {
        resolve_slot(
            tex.texture().index(),
            tex.tex_coord(),
            "metallicRoughnessTexture",
        )
    });
    let normal_texture = material
        .normal_texture()
        .and_then(|tex| resolve_slot(tex.texture().index(), tex.tex_coord(), "normalTexture"));
    let occlusion_texture = material
        .occlusion_texture()
        .and_then(|tex| resolve_slot(tex.texture().index(), tex.tex_coord(), "occlusionTexture"));
    let emissive_texture = material
        .emissive_texture()
        .and_then(|tex| resolve_slot(tex.texture().index(), tex.tex_coord(), "emissiveTexture"));

    let normal_scale = material
        .normal_texture()
        .map(|tex| tex.scale())
        .unwrap_or(1.0);
    let occlusion_strength = material
        .occlusion_texture()
        .map(|tex| tex.strength())
        .unwrap_or(1.0);

    let alpha_mode = match material.alpha_mode() {
        gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
        gltf::material::AlphaMode::Mask => AlphaMode::Mask,
        gltf::material::AlphaMode::Blend => AlphaMode::Blend,
    };

    MaterialData {
        name,
        base_color_factor: pbr.base_color_factor(),
        metallic_factor: pbr.metallic_factor(),
        roughness_factor: pbr.roughness_factor(),
        base_color_texture,
        metallic_roughness_texture,
        normal_texture,
        occlusion_texture,
        emissive_texture,
        emissive_factor: material.emissive_factor(),
        alpha_mode,
        alpha_cutoff: material.alpha_cutoff().unwrap_or(0.5),
        double_sided: material.double_sided(),
        normal_scale,
        occlusion_strength,
    }
}

/// Expand a TriangleStrip/TriangleFan index stream to triangles,
/// preserving winding (strip triangles alternate orientation).
fn expand_primitive_indices(raw_indices: &[u32], mode: Mode) -> Vec<u32> {
    match mode {
        Mode::Triangles => raw_indices.to_vec(),
        Mode::TriangleStrip => {
            let mut indices = Vec::with_capacity(raw_indices.len().saturating_sub(2) * 3);
            for i in 0..raw_indices.len().saturating_sub(2) {
                if i % 2 == 0 {
                    indices.extend([raw_indices[i], raw_indices[i + 1], raw_indices[i + 2]]);
                } else {
                    indices.extend([raw_indices[i + 1], raw_indices[i], raw_indices[i + 2]]);
                }
            }
            indices
        }
        Mode::TriangleFan => {
            let mut indices = Vec::with_capacity(raw_indices.len().saturating_sub(2) * 3);
            for i in 1..raw_indices.len().saturating_sub(1) {
                indices.extend([raw_indices[0], raw_indices[i], raw_indices[i + 1]]);
            }
            indices
        }
        Mode::Lines | Mode::LineStrip | Mode::LineLoop | Mode::Points => Vec::new(),
    }
}

/// Purely parse a glTF document into sub-asset payloads with
/// deterministic ids and diagnostics. No registry or storage side
/// effects: errors (unreadable/corrupt document, non-finite vertex
/// positions) abort before anything is registered.
pub fn parse_imported_model(path: &Path, root_id: AssetId) -> Result<ImportedModel, ImportError> {
    let (document, buffers, images) =
        gltf::import(path).map_err(|e| ImportError::new(e.to_string(), path, "gltf"))?;

    let mut diagnostics: Vec<ImportDiagnostic> = Vec::new();

    let skin_count = document.skins().count();
    if skin_count > 0 {
        diagnostics.push(ImportDiagnostic::new(
            ImportDiagnosticKind::UnsupportedFeature,
            format!("glTF document contains {skin_count} skin(s); skinning is not supported"),
        ));
    }
    let animation_count = document.animations().count();
    if animation_count > 0 {
        diagnostics.push(ImportDiagnostic::new(
            ImportDiagnosticKind::UnsupportedFeature,
            format!(
                "glTF document contains {animation_count} animation(s); animations are not supported"
            ),
        ));
    }
    let camera_count = document.cameras().count();
    if camera_count > 0 {
        diagnostics.push(ImportDiagnostic::new(
            ImportDiagnosticKind::UnsupportedFeature,
            format!("glTF document contains {camera_count} camera(s); cameras are not imported"),
        ));
    }

    let raw_json = raw_document_json(path);

    // Scan materials to determine texture semantic roles.
    let mut normal_texture_indices = std::collections::HashSet::new();
    let mut data_texture_indices = std::collections::HashSet::new();
    for material in document.materials() {
        if let Some(tex) = material.normal_texture() {
            normal_texture_indices.insert(tex.texture().index());
        }
        let pbr = material.pbr_metallic_roughness();
        if let Some(tex) = pbr.metallic_roughness_texture() {
            data_texture_indices.insert(tex.texture().index());
        }
        if let Some(tex) = material.occlusion_texture() {
            data_texture_indices.insert(tex.texture().index());
        }
    }

    // Textures.
    let mut texture_ids: HashMap<usize, AssetId> = HashMap::new();
    let mut textures: Vec<ImportedTexture> = Vec::new();
    for (index, texture) in document.textures().enumerate() {
        let asset_id = sub_asset_id(root_id, "texture", index, None);
        let image_index = texture.source().index();
        let Some(image) = images.get(image_index) else {
            let mut diagnostic = ImportDiagnostic::new(
                ImportDiagnosticKind::MissingReference,
                format!("texture {index} references missing image {image_index}; texture skipped"),
            );
            diagnostic.texture = Some(index);
            diagnostics.push(diagnostic);
            continue;
        };
        if image.width == 0 || image.height == 0 || image.pixels.is_empty() {
            let mut diagnostic = ImportDiagnostic::new(
                ImportDiagnosticKind::InvalidImageData,
                format!("texture {index} has invalid image data; texture skipped"),
            );
            diagnostic.texture = Some(index);
            diagnostics.push(diagnostic);
            continue;
        }

        let semantic = if normal_texture_indices.contains(&index) {
            Some(TextureSemantic::NormalMap)
        } else if data_texture_indices.contains(&index) {
            Some(TextureSemantic::LinearData)
        } else {
            Some(TextureSemantic::Color)
        };
        let (width, height, format, data, mut is_srgb) = load_image_data(image);
        if matches!(
            semantic,
            Some(TextureSemantic::NormalMap) | Some(TextureSemantic::LinearData)
        ) {
            is_srgb = false;
        }
        let name = texture
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|| format!("texture_{index}"));
        texture_ids.insert(index, asset_id);
        textures.push(ImportedTexture {
            gltf_index: index,
            asset_id,
            data: TextureData {
                name,
                width,
                height,
                format,
                data,
                is_srgb,
                sampler: parse_sampler_settings(texture.sampler()),
                semantic,
            },
        });
    }

    // Materials.
    let material_count = document.materials().count();
    let mut material_ids: HashMap<usize, AssetId> = HashMap::new();
    let mut materials: Vec<ImportedMaterial> = Vec::new();
    for (index, material) in document.materials().enumerate() {
        let asset_id = sub_asset_id(root_id, "material", index, None);
        if let Some(raw) = &raw_json {
            let extension_keys = raw_material_extension_keys(raw, index);
            if !extension_keys.is_empty() {
                let mut diagnostic = ImportDiagnostic::new(
                    ImportDiagnosticKind::UnsupportedMaterialExtension,
                    format!(
                        "material {index} uses unsupported extension(s): {}",
                        extension_keys.join(", ")
                    ),
                );
                diagnostic.material = Some(index);
                diagnostics.push(diagnostic);
            }
            for texture_index in raw_texture_transform_refs(raw, index) {
                let mut diagnostic = ImportDiagnostic::new(
                    ImportDiagnosticKind::UnsupportedFeature,
                    format!(
                        "material {index} uses a texture transform (KHR_texture_transform); transform is ignored"
                    ),
                );
                diagnostic.material = Some(index);
                diagnostic.texture = texture_index;
                diagnostics.push(diagnostic);
            }
        }
        let data = parse_material_data(&material, index, &texture_ids, &mut diagnostics);
        material_ids.insert(index, asset_id);
        materials.push(ImportedMaterial {
            gltf_index: index,
            asset_id,
            is_default: false,
            data,
        });
    }

    // Primitives: one payload per glTF primitive. Material resolution
    // is deferred until all primitives are collected so the default
    // material is synthesized exactly when a surviving primitive (or a
    // dangling material reference) needs it.
    struct ParsedPrimitive {
        mesh_index: usize,
        primitive_index: usize,
        material_index: Option<usize>,
        data: MeshData,
    }
    let mut parsed_primitives: Vec<ParsedPrimitive> = Vec::new();
    for (mesh_index, mesh) in document.meshes().enumerate() {
        let mesh_name = mesh
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|| format!("mesh_{mesh_index}"));
        let primitive_count = mesh.primitives().count();
        let mut reported_texcoord_1 = false;
        let mut reported_vertex_colors = false;
        let mut reported_morph_targets = false;
        for (primitive_index, primitive) in mesh.primitives().enumerate() {
            let reader = primitive
                .reader(|buffer| buffers.get(buffer.index()).map(|data| data.0.as_slice()));

            if !reported_texcoord_1 && reader.read_tex_coords(1).is_some() {
                let mut diagnostic = ImportDiagnostic::new(
                    ImportDiagnosticKind::UnsupportedTextureCoordinateSet,
                    format!("mesh '{mesh_name}' uses TEXCOORD_1+; only TEXCOORD_0 is imported"),
                );
                diagnostic.mesh = Some(mesh_index);
                diagnostic.primitive = Some(primitive_index);
                diagnostics.push(diagnostic);
                reported_texcoord_1 = true;
            }
            if !reported_vertex_colors && reader.read_colors(0).is_some() {
                let mut diagnostic = ImportDiagnostic::new(
                    ImportDiagnosticKind::UnsupportedFeature,
                    format!("mesh '{mesh_name}' uses vertex colors (COLOR_0); not imported"),
                );
                diagnostic.mesh = Some(mesh_index);
                diagnostic.primitive = Some(primitive_index);
                diagnostics.push(diagnostic);
                reported_vertex_colors = true;
            }
            if !reported_morph_targets && primitive.morph_targets().count() > 0 {
                let mut diagnostic = ImportDiagnostic::new(
                    ImportDiagnosticKind::UnsupportedFeature,
                    format!("mesh '{mesh_name}' has morph targets; not imported"),
                );
                diagnostic.mesh = Some(mesh_index);
                diagnostic.primitive = Some(primitive_index);
                diagnostics.push(diagnostic);
                reported_morph_targets = true;
            }

            let mode = primitive.mode();
            match mode {
                Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan => {}
                Mode::Lines | Mode::LineStrip | Mode::LineLoop | Mode::Points => {
                    let mut diagnostic = ImportDiagnostic::new(
                        ImportDiagnosticKind::UnsupportedPrimitiveMode,
                        format!(
                            "mesh '{mesh_name}' primitive {primitive_index} uses unsupported mode {mode:?}; primitive skipped"
                        ),
                    );
                    diagnostic.mesh = Some(mesh_index);
                    diagnostic.primitive = Some(primitive_index);
                    diagnostics.push(diagnostic);
                    continue;
                }
            }

            let positions: Vec<[f32; 3]> = reader
                .read_positions()
                .map(|iter| iter.collect())
                .unwrap_or_default();
            if positions.is_empty() {
                let mut diagnostic = ImportDiagnostic::new(
                    ImportDiagnosticKind::InvalidVertexData,
                    format!(
                        "mesh '{mesh_name}' primitive {primitive_index} has no POSITION data; primitive skipped"
                    ),
                );
                diagnostic.mesh = Some(mesh_index);
                diagnostic.primitive = Some(primitive_index);
                diagnostics.push(diagnostic);
                continue;
            }
            // A mesh containing a NaN/infinite position is rejected
            // wholesale instead of uploading corrupt geometry; this
            // also keeps non-finite values out of content revisions.
            if positions.iter().any(|p| !Vec3::from(*p).is_finite()) {
                return Err(ImportError::new(
                    format!(
                        "mesh '{mesh_name}' primitive {primitive_index} contains non-finite vertex positions"
                    ),
                    path,
                    "gltf",
                ));
            }

            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|iter| iter.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
            let tex_coords: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|iter| iter.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
            let tangents: Vec<[f32; 4]> = reader
                .read_tangents()
                .map(|iter| iter.collect())
                .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 1.0]; positions.len()]);

            let vertices: Vec<MeshVertex> = (0..positions.len())
                .map(|i| MeshVertex {
                    position: positions[i],
                    normal: normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                    tex_coords: tex_coords.get(i).copied().unwrap_or([0.0, 0.0]),
                    tangent: tangents.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 1.0]),
                })
                .collect();

            let points: Vec<Vec3> = positions.iter().map(|p| Vec3::from(*p)).collect();
            let bounds = MeshBounds::from_finite_points(&points).unwrap_or(MeshBounds::EMPTY);

            let raw_indices: Vec<u32> = match reader.read_indices() {
                Some(indices) => indices.into_u32().collect(),
                None => (0..positions.len() as u32).collect(),
            };
            if raw_indices.iter().any(|&i| i as usize >= positions.len()) {
                let mut diagnostic = ImportDiagnostic::new(
                    ImportDiagnosticKind::InvalidVertexData,
                    format!(
                        "mesh '{mesh_name}' primitive {primitive_index} has an out-of-range index; primitive skipped"
                    ),
                );
                diagnostic.mesh = Some(mesh_index);
                diagnostic.primitive = Some(primitive_index);
                diagnostics.push(diagnostic);
                continue;
            }
            let indices = expand_primitive_indices(&raw_indices, mode);
            if indices.is_empty() {
                let mut diagnostic = ImportDiagnostic::new(
                    ImportDiagnosticKind::InvalidVertexData,
                    format!(
                        "mesh '{mesh_name}' primitive {primitive_index} produces no triangles; primitive skipped"
                    ),
                );
                diagnostic.mesh = Some(mesh_index);
                diagnostic.primitive = Some(primitive_index);
                diagnostics.push(diagnostic);
                continue;
            }

            let primitive_name = if primitive_count > 1 {
                format!("{mesh_name}_primitive_{primitive_index}")
            } else {
                mesh_name.clone()
            };
            parsed_primitives.push(ParsedPrimitive {
                mesh_index,
                primitive_index,
                // `material()` yields the default material (index
                // `None`) when the primitive has no material.
                material_index: primitive.material().index(),
                data: MeshData {
                    vertices,
                    indices,
                    primitive_type: PrimitiveType::Triangles,
                    bounds,
                    name: primitive_name,
                    material: None,
                },
            });
        }
    }

    let needs_default_material = parsed_primitives.iter().any(|prim| {
        prim.material_index
            .map(|material_index| !material_ids.contains_key(&material_index))
            .unwrap_or(true)
    });
    let default_material_id = if needs_default_material {
        diagnostics.push(ImportDiagnostic::new(
            ImportDiagnosticKind::FallbackMaterial,
            "one or more primitives have no material; a synthesized default material is used",
        ));
        let asset_id = sub_asset_id(root_id, "material", material_count, None);
        materials.push(ImportedMaterial {
            gltf_index: material_count,
            asset_id,
            is_default: true,
            data: default_material_data(),
        });
        asset_id
    } else {
        sub_asset_id(root_id, "material", material_count, None)
    };

    let mut primitives: Vec<ImportedPrimitive> = Vec::new();
    let mut primitive_ids_by_mesh: HashMap<usize, Vec<AssetId>> = HashMap::new();
    for mut parsed in parsed_primitives {
        let material_id = match parsed.material_index {
            Some(material_index) => match material_ids.get(&material_index) {
                Some(material_id) => *material_id,
                None => {
                    let mut diagnostic = ImportDiagnostic::new(
                        ImportDiagnosticKind::InvalidDependency,
                        format!(
                            "mesh {} primitive {} references missing material {material_index}; default material used",
                            parsed.mesh_index, parsed.primitive_index
                        ),
                    );
                    diagnostic.mesh = Some(parsed.mesh_index);
                    diagnostic.primitive = Some(parsed.primitive_index);
                    diagnostic.material = Some(material_index);
                    diagnostics.push(diagnostic);
                    default_material_id
                }
            },
            None => default_material_id,
        };
        parsed.data.material = Some(material_id);
        let asset_id = sub_asset_id(
            root_id,
            "mesh",
            parsed.mesh_index,
            Some(parsed.primitive_index),
        );
        primitive_ids_by_mesh
            .entry(parsed.mesh_index)
            .or_default()
            .push(asset_id);
        primitives.push(ImportedPrimitive {
            mesh_index: parsed.mesh_index,
            primitive_index: parsed.primitive_index,
            asset_id,
            material: material_id,
            data: parsed.data,
        });
    }

    // Nodes (ids precomputed so children resolve regardless of order).
    let mut node_ids: HashMap<usize, AssetId> = HashMap::new();
    for index in 0..document.nodes().count() {
        node_ids.insert(index, sub_asset_id(root_id, "node", index, None));
    }
    let mut nodes: Vec<ImportedNode> = Vec::new();
    for (index, node) in document.nodes().enumerate() {
        let name = node
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|| format!("node_{index}"));
        let transform = match node.transform() {
            gltf::scene::Transform::Matrix { matrix } => NodeTransform {
                translation: [0.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                matrix: Some(glam::Mat4::from_cols_array_2d(&matrix).to_cols_array()),
            },
            gltf::scene::Transform::Decomposed {
                translation,
                rotation,
                scale,
            } => NodeTransform {
                translation,
                rotation: [rotation[0], rotation[1], rotation[2], rotation[3]],
                scale,
                matrix: None,
            },
        };
        let meshes: Vec<AssetId> = node
            .mesh()
            .and_then(|mesh| primitive_ids_by_mesh.get(&mesh.index()).cloned())
            .unwrap_or_default();
        let mesh = meshes.first().copied();
        let children: Vec<AssetId> = node
            .children()
            .filter_map(|child| node_ids.get(&child.index()).copied())
            .collect();
        nodes.push(ImportedNode {
            gltf_index: index,
            asset_id: node_ids[&index],
            data: NodeData {
                name,
                transform,
                mesh,
                meshes,
                skin: None,
                children,
                camera: None,
            },
        });
    }

    // Scenes.
    let default_scene = document.default_scene().map(|scene| scene.index());
    let mut scenes: Vec<ImportedScene> = Vec::new();
    for (index, scene) in document.scenes().enumerate() {
        let name = scene
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|| format!("scene_{index}"));
        let root_nodes: Vec<AssetId> = scene
            .nodes()
            .filter_map(|node| node_ids.get(&node.index()).copied())
            .collect();
        scenes.push(ImportedScene {
            gltf_index: index,
            asset_id: sub_asset_id(root_id, "scene", index, None),
            data: SceneData {
                name,
                root_nodes,
                is_default: Some(index) == default_scene,
            },
        });
    }

    Ok(ImportedModel {
        root_id,
        source_path: path.to_string_lossy().into_owned(),
        textures,
        materials,
        primitives,
        nodes,
        scenes,
        default_scene,
        diagnostics,
    })
}

/// Alias for `parse_imported_model`.
pub fn import_model_document(path: &Path, root_id: AssetId) -> Result<ImportedModel, ImportError> {
    parse_imported_model(path, root_id)
}

fn register_sub_asset(
    context: &mut ImportContext,
    asset_id: AssetId,
    name: String,
    asset_type: AssetType,
    revision: u64,
    serialized: &[u8],
    data: Box<dyn AssetData>,
) -> Result<(), ImportError> {
    context.store_asset_data(asset_id, asset_type, serialized)?;
    let mut metadata = AssetMetadata::new(
        asset_id,
        name,
        asset_type,
        context.source_path.to_path_buf(),
        context.asset_storage.get_asset_path(asset_id, asset_type),
    );
    metadata.load_state = AssetLoadState::Loaded;
    // Revision 0 is the "not uploaded" sentinel (shadow fingerprint
    // and registry treat it as absent); never register it.
    metadata.revision = if revision == 0 { 1 } else { revision };
    // P5.2.5.1: a unique internal-path conflict must fail the import
    // (and roll back via `register_model`'s caller) instead of
    // publishing a sub-asset record whose payload path is owned by
    // another asset. The payload stored above is removed again so a
    // failed import leaves no orphan file behind.
    if let Err(conflict) = context.asset_registry.try_register(metadata, Some(data)) {
        let _ = context.asset_storage.remove_asset(asset_id);
        return Err(ImportError::new(
            conflict.to_string(),
            context.source_path,
            "gltf",
        ));
    }
    Ok(())
}

impl AssetImporter for GltfImporter {
    fn name(&self) -> &'static str {
        "gltf"
    }

    fn version(&self) -> u32 {
        2
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["gltf", "glb"]
    }

    fn asset_type(&self) -> AssetType {
        AssetType::Model
    }

    fn supported_types(&self) -> Vec<AssetType> {
        vec![
            AssetType::Model,
            AssetType::Mesh,
            AssetType::Material,
            AssetType::Texture,
        ]
    }

    fn import(&self, context: &mut ImportContext) -> Result<ImportResult, ImportError> {
        // Pure parse first: a parse error must leave no registrations.
        let model = parse_imported_model(context.source_path, context.asset_id)?;

        // Deterministic sub-asset ids must never collide with a
        // different source's assets: fail before registering
        // anything rather than silently overwriting in the registry.
        let sub_asset_ids = model
            .textures
            .iter()
            .map(|t| t.asset_id)
            .chain(model.materials.iter().map(|m| m.asset_id))
            .chain(model.primitives.iter().map(|p| p.asset_id))
            .chain(model.nodes.iter().map(|n| n.asset_id))
            .chain(model.scenes.iter().map(|s| s.asset_id));
        for sub_id in sub_asset_ids {
            if let Some(existing) = context.asset_registry.get(sub_id)
                && existing.source_path != context.source_path
            {
                return Err(ImportError::new(
                    format!(
                        "derived sub-asset id {sub_id} collides with an asset from {:?}",
                        existing.source_path
                    ),
                    context.source_path,
                    "gltf",
                ));
            }
        }

        let mut registered: Vec<AssetId> = Vec::new();
        if let Err(error) = self.register_model(context, &model, &mut registered) {
            // Roll back this import's registrations and stored
            // payloads (best-effort), leaving no orphaned files.
            for asset_id in &registered {
                context.asset_registry.remove(*asset_id);
                let _ = context.asset_storage.remove_asset(*asset_id);
            }
            context
                .metadata
                .dependencies
                .retain(|id| !registered.contains(id));
            return Err(error);
        }

        let mut dependencies: Vec<AssetId> = Vec::new();
        for asset_id in model
            .textures
            .iter()
            .map(|t| t.asset_id)
            .chain(model.materials.iter().map(|m| m.asset_id))
            .chain(model.primitives.iter().map(|p| p.asset_id))
            .chain(model.nodes.iter().map(|n| n.asset_id))
            .chain(model.scenes.iter().map(|s| s.asset_id))
        {
            if !dependencies.contains(&asset_id) {
                dependencies.push(asset_id);
            }
        }

        let warnings = model
            .diagnostics
            .iter()
            .map(|d| format!("{:?}: {}", d.kind, d.message))
            .collect();

        Ok(ImportResult {
            asset_id: context.asset_id,
            asset_type: AssetType::Model,
            dependencies,
            warnings,
            errors: vec![],
            diagnostics: model.diagnostics.clone(),
        })
    }
}

impl GltfImporter {
    /// Load glTF document from file (handles both .gltf and .glb)
    fn load_gltf_document(path: &Path) -> Result<Document, Box<dyn std::error::Error>> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        match ext.to_ascii_lowercase().as_str() {
            "glb" => {
                let data = std::fs::read(path)?;
                let gltf = Gltf::from_slice(&data)?;
                Ok(gltf.document)
            }
            "gltf" => {
                let gltf = Gltf::open(path)?;
                Ok(gltf.document)
            }
            _ => Err("Unsupported file extension".into()),
        }
    }

    fn serialize<T: Serialize>(
        &self,
        context: &ImportContext,
        data: &T,
    ) -> Result<Vec<u8>, ImportError> {
        ron::to_string(data)
            .map(|s| s.into_bytes())
            .map_err(|e| ImportError::new(e.to_string(), context.source_path, self.name()))
    }

    fn register_model(
        &self,
        context: &mut ImportContext,
        model: &ImportedModel,
        registered: &mut Vec<AssetId>,
    ) -> Result<(), ImportError> {
        for texture in &model.textures {
            let serialized = self.serialize(context, &texture.data)?;
            register_sub_asset(
                context,
                texture.asset_id,
                texture.data.name.clone(),
                AssetType::Texture,
                texture_revision(&texture.data),
                &serialized,
                Box::new(texture.data.clone()),
            )?;
            registered.push(texture.asset_id);
        }

        for material in &model.materials {
            let serialized = self.serialize(context, &material.data)?;
            register_sub_asset(
                context,
                material.asset_id,
                material.data.name.clone(),
                AssetType::Material,
                material_revision(&material.data),
                &serialized,
                Box::new(material.data.clone()),
            )?;
            registered.push(material.asset_id);
        }

        for primitive in &model.primitives {
            let serialized = self.serialize(context, &primitive.data)?;
            register_sub_asset(
                context,
                primitive.asset_id,
                primitive.data.name.clone(),
                AssetType::Mesh,
                mesh_revision(&primitive.data),
                &serialized,
                Box::new(primitive.data.clone()),
            )?;
            registered.push(primitive.asset_id);
        }

        for node in &model.nodes {
            let serialized = self.serialize(context, &node.data)?;
            register_sub_asset(
                context,
                node.asset_id,
                node.data.name.clone(),
                AssetType::Node,
                node_revision(&node.data),
                &serialized,
                Box::new(node.data.clone()),
            )?;
            registered.push(node.asset_id);
        }

        for scene in &model.scenes {
            let serialized = self.serialize(context, &scene.data)?;
            register_sub_asset(
                context,
                scene.asset_id,
                scene.data.name.clone(),
                AssetType::Scene,
                scene_revision(&scene.data),
                &serialized,
                Box::new(scene.data.clone()),
            )?;
            registered.push(scene.asset_id);
        }

        // Internal dependency edges (deduplicated by the registry).
        // Mesh -> Material (P5.2.6): the edge mirrors
        // `MeshData.material` exactly — every primitive references
        // its resolved material (real or the synthesized default),
        // which is a registered sub-asset, so the edge always has
        // two registered ends. Several primitives/nodes sharing one
        // material keep independent edges; removing one mesh never
        // touches the others' edges.
        for primitive in &model.primitives {
            context
                .asset_registry
                .add_dependency(primitive.asset_id, primitive.material);
        }
        // Material -> Texture.
        for material in &model.materials {
            let slots = [
                material.data.base_color_texture.as_ref(),
                material.data.metallic_roughness_texture.as_ref(),
                material.data.normal_texture.as_ref(),
                material.data.occlusion_texture.as_ref(),
                material.data.emissive_texture.as_ref(),
            ];
            for slot in slots.into_iter().flatten() {
                context
                    .asset_registry
                    .add_dependency(material.asset_id, slot.texture_id);
            }
        }
        for node in &model.nodes {
            for mesh_id in &node.data.meshes {
                context
                    .asset_registry
                    .add_dependency(node.asset_id, *mesh_id);
            }
            for child_id in &node.data.children {
                context
                    .asset_registry
                    .add_dependency(node.asset_id, *child_id);
            }
        }
        // Scene -> root nodes (P5.2.6, glTF `SceneData` only; the
        // editor's `scene.ron` is serialized outside managed storage
        // and is intentionally not a registry record — see the
        // dependency-graph audit): the edge mirrors
        // `SceneData.root_nodes` exactly, which the parser derived
        // from the document's scene node list. Unresolvable node
        // ids are dropped by the parser before registration, and
        // `add_dependency` itself refuses unregistered ends, so no
        // ambiguous reference can create a phantom edge.
        for scene in &model.scenes {
            for root_node_id in &scene.data.root_nodes {
                context
                    .asset_registry
                    .add_dependency(scene.asset_id, *root_node_id);
            }
        }

        // Root -> every sub-asset, scenes and the default material
        // included.
        for asset_id in registered.iter() {
            context.register_dependency(*asset_id);
        }

        Ok(())
    }
}

/// CPU-side scene data
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneData {
    pub name: String,
    pub root_nodes: Vec<AssetId>,
    #[serde(default)]
    pub is_default: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset_database::AssetRegistry;
    use crate::asset_storage::AssetStorage;
    use std::fs;
    use std::path::PathBuf;
    use tempfile::TempDir;

    #[test]
    fn gltf_importer_extensions() {
        let importer = GltfImporter;
        assert!(importer.can_import(Path::new("test.gltf")));
        assert!(importer.can_import(Path::new("test.glb")));
        assert!(!importer.can_import(Path::new("test.obj")));
    }

    fn test_pipeline(root: &Path) -> crate::asset_importer::ImportPipeline {
        let mut config = crate::asset_storage::AssetStorageConfig::default();
        config.project_root = root.to_path_buf();
        config.imported_dir = root.join("Imported");
        config.cache_dir = root.join("Cache");
        let storage = AssetStorage::new(config).unwrap();
        let mut pipeline =
            crate::asset_importer::ImportPipeline::new(AssetRegistry::new(), storage);
        pipeline.register_importer(Box::new(GltfImporter));
        pipeline
    }

    #[test]
    fn gltf_importer_missing_file_returns_error() {
        let importer = GltfImporter;
        let temp = TempDir::new().unwrap();
        let missing = temp.path().join("does_not_exist.gltf");
        let mut pipeline = test_pipeline(temp.path());
        let mut metadata = AssetMetadata::new(
            AssetId::new(),
            "missing".to_string(),
            AssetType::Model,
            missing.clone(),
            PathBuf::from("imported/model"),
        );
        metadata.load_state = AssetLoadState::Loading;
        let mut context = ImportContext::new(
            &mut pipeline.asset_registry,
            &mut pipeline.asset_storage,
            &missing,
            metadata.id,
            &mut metadata,
        );
        let result = importer.import(&mut context);
        assert!(result.is_err(), "missing file must produce an import error");
    }

    #[test]
    fn gltf_importer_corrupted_file_returns_error() {
        let importer = GltfImporter;
        let temp = TempDir::new().unwrap();
        let corrupted = temp.path().join("corrupt.gltf");
        fs::write(&corrupted, b"this is not a valid gltf document").unwrap();
        let mut pipeline = test_pipeline(temp.path());
        let mut metadata = AssetMetadata::new(
            AssetId::new(),
            "corrupt".to_string(),
            AssetType::Model,
            corrupted.clone(),
            PathBuf::from("imported/model"),
        );
        metadata.load_state = AssetLoadState::Loading;
        let mut context = ImportContext::new(
            &mut pipeline.asset_registry,
            &mut pipeline.asset_storage,
            &corrupted,
            metadata.id,
            &mut metadata,
        );
        let result = importer.import(&mut context);
        assert!(
            result.is_err(),
            "corrupted gltf must produce an import error"
        );
    }

    #[test]
    fn gltf_importer_imports_minimal_gltf() {
        let temp = TempDir::new().unwrap();
        let gltf_path = temp.path().join("triangle.gltf");

        // Minimal valid glTF 2.0: one non-indexed triangle with POSITION accessor.
        // Buffer holds 3 vec3 positions (36 bytes).
        let gltf_json = r#"{
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "name": "Triangle"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"uri": "data:application/octet-stream;base64,AAAAAAAAgD8AAAAAAAAAQAAAQEAAAIA/AAAAQAAAAAAAAAAA", "byteLength": 36}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962}
            ],
            "accessors": [
                {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,1]}
            ]
        }"#;
        fs::write(&gltf_path, gltf_json).unwrap();

        let mut pipeline = test_pipeline(temp.path());
        let import = pipeline.import_file(&gltf_path).unwrap();
        assert_eq!(import.asset_type, AssetType::Model);
        assert!(
            import.errors.is_empty(),
            "minimal gltf should import without errors: {:?}",
            import.errors
        );
        assert!(
            import.dependencies.iter().any(|d| d != &import.asset_id),
            "imported model should register dependencies for meshes"
        );
    }

    #[test]
    fn texture_sampler_filter_modes_map_correctly() {
        let filters = [
            (
                TextureMinFilter::Nearest,
                wgpu::FilterMode::Nearest,
                wgpu::FilterMode::Nearest,
                false,
            ),
            (
                TextureMinFilter::Linear,
                wgpu::FilterMode::Linear,
                wgpu::FilterMode::Nearest,
                false,
            ),
            (
                TextureMinFilter::NearestMipmapNearest,
                wgpu::FilterMode::Nearest,
                wgpu::FilterMode::Nearest,
                true,
            ),
            (
                TextureMinFilter::LinearMipmapNearest,
                wgpu::FilterMode::Linear,
                wgpu::FilterMode::Nearest,
                true,
            ),
            (
                TextureMinFilter::NearestMipmapLinear,
                wgpu::FilterMode::Nearest,
                wgpu::FilterMode::Linear,
                true,
            ),
            (
                TextureMinFilter::LinearMipmapLinear,
                wgpu::FilterMode::Linear,
                wgpu::FilterMode::Linear,
                true,
            ),
        ];

        for (filter, expected_min, expected_mip, expected_is_mipmapped) in filters {
            let (min_f, mip_f, _) = filter.to_wgpu();
            assert_eq!(min_f, expected_min);
            assert_eq!(mip_f, expected_mip);
            assert_eq!(filter.is_mipmapped(), expected_is_mipmapped);
        }
    }

    #[test]
    fn texture_sampler_settings_resolves_min_filter_and_lod() {
        let sampler_no_mips = TextureSamplerSettings {
            wrap_s: TextureWrapMode::Repeat,
            wrap_t: TextureWrapMode::Repeat,
            mag_filter: TextureFilterMode::Linear,
            min_filter: TextureFilterMode::Linear,
            mipmap_filter: TextureFilterMode::Nearest,
            min_filter_complete: Some(TextureMinFilter::Linear),
        };
        assert_eq!(
            sampler_no_mips.resolved_min_filter(),
            TextureMinFilter::Linear
        );
        assert_eq!(sampler_no_mips.lod_max_clamp(), 0.0);

        let sampler_with_mips = TextureSamplerSettings {
            wrap_s: TextureWrapMode::ClampToEdge,
            wrap_t: TextureWrapMode::ClampToEdge,
            mag_filter: TextureFilterMode::Linear,
            min_filter: TextureFilterMode::Linear,
            mipmap_filter: TextureFilterMode::Linear,
            min_filter_complete: Some(TextureMinFilter::LinearMipmapLinear),
        };
        assert_eq!(
            sampler_with_mips.resolved_min_filter(),
            TextureMinFilter::LinearMipmapLinear
        );
        assert_eq!(sampler_with_mips.lod_max_clamp(), 32.0);
    }

    #[test]
    fn mesh_bounds_from_finite_points_empty_is_none() {
        assert!(MeshBounds::from_finite_points(&[]).is_none());
        let all_invalid = [
            Vec3::new(f32::NAN, 0.0, 0.0),
            Vec3::new(f32::INFINITY, 0.0, 0.0),
            Vec3::new(0.0, f32::NEG_INFINITY, 0.0),
        ];
        assert!(
            MeshBounds::from_finite_points(&all_invalid).is_none(),
            "geometry without any finite position must stay empty"
        );
    }

    #[test]
    fn mesh_bounds_from_finite_points_skips_non_finite() {
        let points = [
            Vec3::new(-1.0, 0.0, 2.0),
            Vec3::new(f32::NAN, 100.0, 100.0),
            Vec3::new(f32::INFINITY, 0.0, 0.0),
            Vec3::new(3.0, -4.0, f32::NEG_INFINITY),
            Vec3::new(0.5, 5.0, -2.0),
        ];
        let bounds = MeshBounds::from_finite_points(&points).expect("finite points exist");
        // Points with any non-finite component are ignored entirely, so
        // only (-1, 0, 2) and (0.5, 5, -2) contribute.
        assert_eq!(bounds.min, [-1.0, 0.0, -2.0]);
        assert_eq!(bounds.max, [0.5, 5.0, 2.0]);
        assert!(bounds.is_valid());
    }

    #[test]
    fn mesh_bounds_from_finite_points_unions_primitives() {
        // Points from two primitives union into one covering box.
        let prim_a = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 2.0, 3.0)];
        let prim_b = [Vec3::new(-5.0, 1.0, 0.0), Vec3::new(2.0, -1.0, 4.0)];
        let all: Vec<Vec3> = prim_a.into_iter().chain(prim_b).collect();
        let bounds = MeshBounds::from_finite_points(&all).expect("finite points exist");
        assert_eq!(bounds.min, [-5.0, -1.0, 0.0]);
        assert_eq!(bounds.max, [2.0, 2.0, 4.0]);
    }

    #[test]
    fn mesh_bounds_is_valid_rejects_empty_inverted_and_infinite() {
        assert!(!MeshBounds::EMPTY.is_valid());
        assert!(
            !MeshBounds {
                min: [1.0, 0.0, 0.0],
                max: [0.0, 1.0, 1.0],
            }
            .is_valid()
        );
        assert!(
            !MeshBounds {
                min: [0.0; 3],
                max: [f32::INFINITY, 1.0, 1.0],
            }
            .is_valid()
        );
        assert!(
            !MeshBounds {
                min: [f32::NAN, 0.0, 0.0],
                max: [1.0; 3],
            }
            .is_valid()
        );
        assert!(
            MeshBounds {
                min: [-1.0; 3],
                max: [1.0; 3],
            }
            .is_valid()
        );
    }

    fn write_gltf_with_primitives(temp: &TempDir, primitives: &[&[[f32; 3]]]) -> PathBuf {
        let mut bin: Vec<u8> = Vec::new();
        let mut buffer_views = Vec::new();
        let mut accessors = Vec::new();
        let mut prim_json = Vec::new();
        for (i, prim) in primitives.iter().enumerate() {
            let offset = bin.len();
            for p in prim.iter() {
                for c in p {
                    bin.extend_from_slice(&c.to_le_bytes());
                }
            }
            buffer_views.push(format!(
                "{{\"buffer\":0,\"byteOffset\":{offset},\"byteLength\":{},\"target\":34962}}",
                prim.len() * 12
            ));
            accessors.push(format!(
                "{{\"bufferView\":{i},\"byteOffset\":0,\"componentType\":5126,\"count\":{},\"type\":\"VEC3\",\"min\":[0,0,0],\"max\":[1,1,1]}}",
                prim.len()
            ));
            prim_json.push(format!("{{\"attributes\":{{\"POSITION\":{i}}}}}"));
        }
        fs::write(temp.path().join("meshdata.bin"), &bin).unwrap();
        let json = format!(
            "{{\"asset\":{{\"version\":\"2.0\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"mesh\":0,\"name\":\"Test\"}}],\"meshes\":[{{\"primitives\":[{}]}}],\"buffers\":[{{\"uri\":\"meshdata.bin\",\"byteLength\":{}}}],\"bufferViews\":[{}],\"accessors\":[{}]}}",
            prim_json.join(","),
            bin.len(),
            buffer_views.join(","),
            accessors.join(","),
        );
        let path = temp.path().join("test.gltf");
        fs::write(&path, json).unwrap();
        path
    }

    fn import_via_context(
        pipeline: &mut crate::asset_importer::ImportPipeline,
        path: &Path,
    ) -> Result<crate::asset_importer::ImportResult, crate::asset_importer::ImportError> {
        let importer = GltfImporter;
        let mut metadata = AssetMetadata::new(
            AssetId::new(),
            "test".to_string(),
            AssetType::Model,
            path.to_path_buf(),
            PathBuf::from("imported/model"),
        );
        metadata.load_state = AssetLoadState::Loading;
        let mut context = ImportContext::new(
            &mut pipeline.asset_registry,
            &mut pipeline.asset_storage,
            path,
            metadata.id,
            &mut metadata,
        );
        importer.import(&mut context)
    }

    #[test]
    fn gltf_importer_rejects_nan_position() {
        let temp = TempDir::new().unwrap();
        let path = write_gltf_with_primitives(
            &temp,
            &[&[[0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        );
        let mut pipeline = test_pipeline(temp.path());
        let result = import_via_context(&mut pipeline, &path);
        assert!(
            result.is_err(),
            "mesh with a NaN position among valid ones must be rejected wholesale"
        );
    }

    #[test]
    fn gltf_importer_rejects_infinite_position() {
        let temp = TempDir::new().unwrap();
        let path = write_gltf_with_primitives(
            &temp,
            &[&[[0.0, 0.0, 0.0], [f32::INFINITY, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        );
        let mut pipeline = test_pipeline(temp.path());
        let result = import_via_context(&mut pipeline, &path);
        assert!(
            result.is_err(),
            "mesh with an infinite position must be rejected wholesale"
        );
    }

    #[test]
    fn gltf_importer_imports_valid_multi_primitive_mesh() {
        let temp = TempDir::new().unwrap();
        let path = write_gltf_with_primitives(
            &temp,
            &[
                &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                &[[-5.0, 1.0, 0.0], [2.0, -1.0, 4.0], [0.0, 0.5, 0.0]],
            ],
        );
        let mut pipeline = test_pipeline(temp.path());
        let import = import_via_context(&mut pipeline, &path).expect("valid mesh must import");
        assert!(
            import.dependencies.iter().any(|d| d != &import.asset_id),
            "imported multi-primitive mesh should register mesh dependencies"
        );
        // Per-primitive segmentation: two mesh sub-assets, one node,
        // one scene, and one synthesized default material (the fixture
        // has no materials) = 5 registered sub-assets, all root deps.
        assert_eq!(import.dependencies.len(), 5);
        assert_eq!(pipeline.asset_registry.len(), 5);
        let model = parse_imported_model(&path, import.asset_id).expect("pure parse");
        assert_eq!(model.primitives.len(), 2);
        assert_eq!(model.primitives[0].primitive_index, 0);
        assert_eq!(model.primitives[1].primitive_index, 1);
        assert_ne!(model.primitives[0].asset_id, model.primitives[1].asset_id);
        assert_eq!(model.primitives[0].data.vertices.len(), 3);
        assert_eq!(model.primitives[1].data.bounds.min, [-5.0, -1.0, 0.0]);
        assert_eq!(model.primitives[1].data.bounds.max, [2.0, 1.0, 4.0]);
    }

    /// Minimal builder for glTF fixtures with several accessors,
    /// materials, textures and top-level extras.
    struct GltfFixture {
        bin: Vec<u8>,
        buffer_views: Vec<String>,
        accessors: Vec<String>,
    }

    impl GltfFixture {
        fn new() -> Self {
            Self {
                bin: Vec::new(),
                buffer_views: Vec::new(),
                accessors: Vec::new(),
            }
        }

        fn add_accessor(
            &mut self,
            bytes: &[u8],
            component_type: u32,
            count: usize,
            ty: &str,
            min_max: (&str, &str),
        ) -> usize {
            let offset = self.bin.len();
            self.bin.extend_from_slice(bytes);
            let buffer_view = self.buffer_views.len();
            self.buffer_views.push(format!(
                "{{\"buffer\":0,\"byteOffset\":{offset},\"byteLength\":{}}}",
                bytes.len()
            ));
            self.accessors.push(format!(
                "{{\"bufferView\":{buffer_view},\"byteOffset\":0,\"componentType\":{component_type},\"count\":{count},\"type\":\"{ty}\",\"min\":{},\"max\":{}}}",
                min_max.0, min_max.1
            ));
            self.accessors.len() - 1
        }

        fn add_positions(&mut self, positions: &[[f32; 3]]) -> usize {
            let mut bytes = Vec::new();
            for p in positions {
                for c in p {
                    bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for p in positions {
                for i in 0..3 {
                    min[i] = min[i].min(p[i]);
                    max[i] = max[i].max(p[i]);
                }
            }
            if positions.is_empty() {
                min = [0.0; 3];
                max = [0.0; 3];
            }
            let fmt = |v: [f32; 3]| format!("[{},{},{}]", v[0], v[1], v[2]);
            let (min_s, max_s) = (fmt(min), fmt(max));
            self.add_accessor(&bytes, 5126, positions.len(), "VEC3", (&min_s, &max_s))
        }

        fn add_tex_coords(&mut self, uvs: &[[f32; 2]]) -> usize {
            let mut bytes = Vec::new();
            for uv in uvs {
                for c in uv {
                    bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            self.add_accessor(&bytes, 5126, uvs.len(), "VEC2", ("[0,0]", "[1,1]"))
        }

        fn add_indices(&mut self, indices: &[u32]) -> usize {
            let mut bytes = Vec::new();
            for i in indices {
                bytes.extend_from_slice(&i.to_le_bytes());
            }
            let max = indices.iter().max().copied().unwrap_or(0);
            self.add_accessor(
                &bytes,
                5125,
                indices.len(),
                "SCALAR",
                ("[0]", &max.to_string()),
            )
        }

        fn write(&self, temp: &TempDir, meshes_json: &str, extra: &str) -> PathBuf {
            fs::write(temp.path().join("data.bin"), &self.bin).unwrap();
            let json = format!(
                "{{\"asset\":{{\"version\":\"2.0\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"mesh\":0,\"name\":\"Test\"}}],\"meshes\":[{meshes_json}],\"buffers\":[{{\"uri\":\"data.bin\",\"byteLength\":{}}}],\"bufferViews\":[{}],\"accessors\":[{}]{extra}}}",
                self.bin.len(),
                self.buffer_views.join(","),
                self.accessors.join(","),
            );
            let path = temp.path().join("test.gltf");
            fs::write(&path, json).unwrap();
            path
        }
    }

    fn write_png(temp: &TempDir) -> PathBuf {
        let path = temp.path().join("tex.png");
        let image: image::ImageBuffer<image::Rgba<u8>, Vec<u8>> =
            image::ImageBuffer::from_pixel(2, 2, image::Rgba([255, 0, 0, 255]));
        image.save(&path).unwrap();
        path
    }

    #[test]
    fn parse_segments_primitives_with_distinct_materials() {
        let temp = TempDir::new().unwrap();
        let mut fixture = GltfFixture::new();
        let pos_a = fixture.add_positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let pos_b = fixture.add_positions(&[[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]]);
        let meshes = format!(
            "{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{pos_a}}},\"material\":0}},{{\"attributes\":{{\"POSITION\":{pos_b}}},\"material\":1}}]}}"
        );
        let extra = ",\"materials\":[\
            {\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,0,0,1]}},\
            {\"pbrMetallicRoughness\":{\"baseColorFactor\":[0,1,0,1],\"metallicFactor\":0.25}}]";
        let path = fixture.write(&temp, &meshes, extra);

        let model = parse_imported_model(&path, AssetId::from_u64(7)).expect("parse");
        assert_eq!(model.primitives.len(), 2);
        assert_eq!(model.materials.len(), 2);
        assert!(model.materials.iter().all(|m| !m.is_default));
        let [p0, p1] = [&model.primitives[0], &model.primitives[1]];
        assert_eq!((p0.mesh_index, p0.primitive_index), (0, 0));
        assert_eq!((p1.mesh_index, p1.primitive_index), (0, 1));
        assert_eq!(p0.material, model.materials[0].asset_id);
        assert_eq!(p1.material, model.materials[1].asset_id);
        assert_eq!(p0.data.material, Some(model.materials[0].asset_id));
        assert_eq!(p1.data.material, Some(model.materials[1].asset_id));
        assert_eq!(p0.data.vertices[0].position, [0.0, 0.0, 0.0]);
        assert_eq!(p1.data.vertices[0].position, [2.0, 0.0, 0.0]);
        assert_eq!(p0.data.indices, vec![0, 1, 2]);
        assert_eq!(
            model.materials[0].data.base_color_factor,
            [1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(model.materials[0].data.normal_scale, 1.0);
        assert_eq!(model.materials[1].data.occlusion_strength, 1.0);
        // Node references both primitive meshes in primitive order.
        assert_eq!(model.nodes[0].data.meshes.len(), 2);
        assert_eq!(model.nodes[0].data.mesh, Some(p0.asset_id));
    }

    #[test]
    fn parse_expands_strip_and_fan_preserving_winding() {
        let temp = TempDir::new().unwrap();
        let mut fixture = GltfFixture::new();
        let strip_pos = fixture.add_positions(&[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ]);
        let fan_pos = fixture.add_positions(&[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]);
        // mode 5 = TRIANGLE_STRIP, mode 6 = TRIANGLE_FAN
        let meshes = format!(
            "{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{strip_pos}}},\"mode\":5}},{{\"attributes\":{{\"POSITION\":{fan_pos}}},\"mode\":6}}]}}"
        );
        let path = fixture.write(&temp, &meshes, "");
        let model = parse_imported_model(&path, AssetId::from_u64(8)).expect("parse");
        assert_eq!(model.primitives.len(), 2);
        // Strip: (0,1,2) then flipped (2,1,3) to preserve winding.
        assert_eq!(model.primitives[0].data.indices, vec![0, 1, 2, 2, 1, 3]);
        // Fan: (0,1,2), (0,2,3).
        assert_eq!(model.primitives[1].data.indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(
            model.primitives[0].data.primitive_type,
            PrimitiveType::Triangles
        );
    }

    #[test]
    fn parse_reports_unsupported_primitive_mode_and_skips_it() {
        let temp = TempDir::new().unwrap();
        let mut fixture = GltfFixture::new();
        let tri = fixture.add_positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let lines = fixture.add_positions(&[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ]);
        // mode 1 = LINES
        let meshes = format!(
            "{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{tri}}}}},{{\"attributes\":{{\"POSITION\":{lines}}},\"mode\":1}}]}}"
        );
        let path = fixture.write(&temp, &meshes, "");

        let model = parse_imported_model(&path, AssetId::from_u64(9)).expect("parse");
        assert_eq!(model.primitives.len(), 1);
        assert_eq!(model.primitives[0].primitive_index, 0);
        let diagnostic = model
            .diagnostics
            .iter()
            .find(|d| d.kind == ImportDiagnosticKind::UnsupportedPrimitiveMode)
            .expect("unsupported mode diagnostic");
        assert_eq!(diagnostic.mesh, Some(0));
        assert_eq!(diagnostic.primitive, Some(1));

        // And the diagnostic reaches the ImportResult through import().
        let mut pipeline = test_pipeline(temp.path());
        let result = import_via_context(&mut pipeline, &path).expect("import");
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.kind == ImportDiagnosticKind::UnsupportedPrimitiveMode)
        );
        // Only the triangle primitive was registered (plus node, scene,
        // default material): no mesh sub-asset for the LINES primitive.
        assert_eq!(pipeline.asset_registry.len(), 4);
    }

    #[test]
    fn parse_assigns_synthesized_default_material() {
        // Zero materials in the document: a default is still created
        // because a primitive exists without one.
        let temp = TempDir::new().unwrap();
        let mut fixture = GltfFixture::new();
        let pos = fixture.add_positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let pos2 = fixture.add_positions(&[[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]]);
        let meshes = format!(
            "{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{pos}}}}},{{\"attributes\":{{\"POSITION\":{pos2}}},\"material\":0}}]}}"
        );
        let extra = ",\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorFactor\":[0,0,1,1]}}]";
        let path = fixture.write(&temp, &meshes, extra);

        let model = parse_imported_model(&path, AssetId::from_u64(10)).expect("parse");
        assert_eq!(model.materials.len(), 2);
        let default = &model.materials[1];
        assert!(default.is_default);
        assert_eq!(default.gltf_index, 1);
        assert_eq!(default.data.base_color_factor, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(default.data.alpha_mode, AlphaMode::Opaque);
        assert_eq!(default.data.alpha_cutoff, 0.5);
        // Primitive 0 (no material) uses the default; primitive 1 keeps its own.
        assert_eq!(model.primitives[0].material, default.asset_id);
        assert_eq!(model.primitives[0].data.material, Some(default.asset_id));
        assert_eq!(model.primitives[1].material, model.materials[0].asset_id);
        assert!(
            model
                .diagnostics
                .iter()
                .any(|d| d.kind == ImportDiagnosticKind::FallbackMaterial)
        );
    }

    #[test]
    fn parse_extracts_normal_scale_and_occlusion_strength() {
        let temp = TempDir::new().unwrap();
        write_png(&temp);
        let mut fixture = GltfFixture::new();
        let pos = fixture.add_positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let meshes = format!(
            "{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{pos}}},\"material\":0}}]}}"
        );
        let extra = ",\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0}},\"normalTexture\":{\"index\":1,\"scale\":2.5},\"occlusionTexture\":{\"index\":2,\"strength\":0.25}}],\
            \"textures\":[{\"source\":0},{\"source\":0},{\"source\":0}],\
            \"images\":[{\"uri\":\"tex.png\"}]";
        let path = fixture.write(&temp, &meshes, extra);

        let model = parse_imported_model(&path, AssetId::from_u64(11)).expect("parse");
        assert_eq!(model.textures.len(), 3);
        let material = &model.materials[0].data;
        assert_eq!(material.normal_scale, 2.5);
        assert_eq!(material.occlusion_strength, 0.25);
        let normal_ref = material.normal_texture.as_ref().expect("normal slot");
        assert_eq!(normal_ref.texture_id, model.textures[1].asset_id);
        // Normal/occlusion textures are linear data, never sRGB.
        assert_eq!(
            model.textures[1].data.semantic,
            Some(TextureSemantic::NormalMap)
        );
        assert!(!model.textures[1].data.is_srgb);
        assert_eq!(
            model.textures[2].data.semantic,
            Some(TextureSemantic::LinearData)
        );
        assert!(!model.textures[2].data.is_srgb);
    }

    #[test]
    fn parse_reports_texcoord1_morph_color_and_skin_diagnostics() {
        let temp = TempDir::new().unwrap();
        let mut fixture = GltfFixture::new();
        let pos = fixture.add_positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let tc0 = fixture.add_tex_coords(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
        let tc1 = fixture.add_tex_coords(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
        let colors = fixture.add_positions(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let morph_pos = fixture.add_positions(&[[0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [0.0, 1.0, 0.5]]);
        let meshes = format!(
            "{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{pos},\"TEXCOORD_0\":{tc0},\"TEXCOORD_1\":{tc1},\"COLOR_0\":{colors}}},\"targets\":[{{\"POSITION\":{morph_pos}}}]}}]}}"
        );
        let extra = ",\"skins\":[{\"joints\":[0]}]";
        let path = fixture.write(&temp, &meshes, extra);

        let model = parse_imported_model(&path, AssetId::from_u64(12)).expect("parse");
        let texcoord_diags: Vec<_> = model
            .diagnostics
            .iter()
            .filter(|d| d.kind == ImportDiagnosticKind::UnsupportedTextureCoordinateSet)
            .collect();
        assert_eq!(texcoord_diags.len(), 1, "TEXCOORD_1 reported once per mesh");
        assert_eq!(texcoord_diags[0].mesh, Some(0));
        assert!(
            model
                .diagnostics
                .iter()
                .any(|d| d.kind == ImportDiagnosticKind::UnsupportedFeature
                    && d.message.contains("morph"))
        );
        assert!(
            model
                .diagnostics
                .iter()
                .any(|d| d.kind == ImportDiagnosticKind::UnsupportedFeature
                    && d.message.contains("vertex colors"))
        );
        assert!(
            model
                .diagnostics
                .iter()
                .any(|d| d.kind == ImportDiagnosticKind::UnsupportedFeature
                    && d.message.contains("skin"))
        );
        // The primitive itself still imports.
        assert_eq!(model.primitives.len(), 1);
    }

    #[test]
    fn import_revisions_are_stable_for_same_content_and_change_with_factor() {
        let build = |temp: &TempDir, factor: &str| {
            let mut fixture = GltfFixture::new();
            let pos = fixture.add_positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
            let meshes = format!(
                "{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{pos}}},\"material\":0}}]}}"
            );
            let extra = format!(
                ",\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":{factor}}}}}]"
            );
            fixture.write(temp, &meshes, &extra)
        };
        let import_with_root = |temp: &TempDir,
                                path: &Path,
                                root: AssetId|
         -> std::collections::HashMap<AssetId, u64> {
            let mut pipeline = test_pipeline(temp.path());
            let importer = GltfImporter;
            let mut metadata = AssetMetadata::new(
                root,
                "test".to_string(),
                AssetType::Model,
                path.to_path_buf(),
                PathBuf::from("imported/model"),
            );
            metadata.load_state = AssetLoadState::Loading;
            let mut context = ImportContext::new(
                &mut pipeline.asset_registry,
                &mut pipeline.asset_storage,
                path,
                root,
                &mut metadata,
            );
            importer.import(&mut context).expect("import");
            pipeline
                .asset_registry
                .all_ids()
                .into_iter()
                .map(|id| (id, pipeline.asset_registry.get(id).unwrap().revision))
                .collect()
        };

        let temp = TempDir::new().unwrap();
        let root = AssetId::from_u64(42);
        let path = build(&temp, "[1,0,0,1]");
        let first = import_with_root(&temp, &path, root);
        let second = import_with_root(&temp, &path, root);
        assert_eq!(first, second, "same content must yield same revisions");

        let material_id = derive_sub_asset_id(root, "material", 0, None);
        let path_changed = build(&temp, "[0,1,0,1]");
        let changed = import_with_root(&temp, &path_changed, root);
        assert_eq!(changed.len(), first.len());
        assert_ne!(
            changed[&material_id], first[&material_id],
            "changed material factor must change the material revision"
        );
        // Sub-asset ids are deterministic: same ids, only revisions move.
        let mut first_ids: Vec<_> = first.keys().copied().collect();
        let mut changed_ids: Vec<_> = changed.keys().copied().collect();
        first_ids.sort_by_key(|id| id.0.as_u128());
        changed_ids.sort_by_key(|id| id.0.as_u128());
        assert_eq!(first_ids, changed_ids);
    }

    fn write_png_rgba(temp: &TempDir, file_name: &str, pixel: [u8; 4]) -> PathBuf {
        let path = temp.path().join(file_name);
        let image: image::ImageBuffer<image::Rgba<u8>, Vec<u8>> =
            image::ImageBuffer::from_pixel(2, 2, image::Rgba(pixel));
        image.save(&path).unwrap();
        path
    }

    /// Rich fixture: 2 textures (distinct PNGs/samplers), 2 materials
    /// (each referencing both textures across slots), 2 glTF meshes,
    /// a parent node with a child node, and one scene. Always writes
    /// to the same paths so a variant can overwrite the same source.
    fn write_rich_gltf(temp: &TempDir, material0_factor: &str) -> PathBuf {
        write_png_rgba(temp, "tex_red.png", [255, 0, 0, 255]);
        write_png_rgba(temp, "tex_blue.png", [0, 0, 255, 255]);
        let mut fixture = GltfFixture::new();
        let pos_a = fixture.add_positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let pos_b = fixture.add_positions(&[[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]]);
        fs::write(temp.path().join("data.bin"), &fixture.bin).unwrap();
        let mut json = String::from(
            "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\
             \"scenes\":[{\"name\":\"RichScene\",\"nodes\":[0]}],\
             \"nodes\":[{\"name\":\"RootNode\",\"mesh\":0,\"children\":[1]},{\"name\":\"ChildNode\",\"mesh\":1}],\
             \"meshes\":[{\"name\":\"MeshA\",\"primitives\":[{\"attributes\":{\"POSITION\":",
        );
        json.push_str(&pos_a.to_string());
        json.push_str("},\"material\":0}]},{\"name\":\"MeshB\",\"primitives\":[{\"attributes\":{\"POSITION\":");
        json.push_str(&pos_b.to_string());
        json.push_str(
            "},\"material\":1}]}],\
             \"materials\":[\
             {\"name\":\"RedMat\",\"pbrMetallicRoughness\":{\"baseColorFactor\":",
        );
        json.push_str(material0_factor);
        json.push_str(
            ",\"baseColorTexture\":{\"index\":0}},\"emissiveFactor\":[0.1,0,0],\"emissiveTexture\":{\"index\":1}},\
             {\"name\":\"BlueMat\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0,0,1,1],\"baseColorTexture\":{\"index\":1},\"metallicRoughnessTexture\":{\"index\":0}}}],\
             \"textures\":[{\"name\":\"tex0\",\"source\":0,\"sampler\":0},{\"name\":\"tex1\",\"source\":1,\"sampler\":1}],\
             \"images\":[{\"name\":\"red\",\"uri\":\"tex_red.png\"},{\"name\":\"blue\",\"uri\":\"tex_blue.png\"}],\
             \"samplers\":[{\"wrapS\":33071,\"wrapT\":33071,\"magFilter\":9729,\"minFilter\":9987},{\"wrapS\":10497,\"wrapT\":10497,\"magFilter\":9728,\"minFilter\":9728}],\
             \"buffers\":[{\"uri\":\"data.bin\",\"byteLength\":",
        );
        json.push_str(&fixture.bin.len().to_string());
        json.push_str("}],\"bufferViews\":[");
        json.push_str(&fixture.buffer_views.join(","));
        json.push_str("],\"accessors\":[");
        json.push_str(&fixture.accessors.join(","));
        json.push_str("]}");
        let path = temp.path().join("test.gltf");
        fs::write(&path, json).unwrap();
        path
    }

    fn import_with_root(
        pipeline: &mut crate::asset_importer::ImportPipeline,
        path: &Path,
        root: AssetId,
    ) -> Result<crate::asset_importer::ImportResult, crate::asset_importer::ImportError> {
        let importer = GltfImporter;
        let mut metadata = AssetMetadata::new(
            root,
            "test".to_string(),
            AssetType::Model,
            path.to_path_buf(),
            PathBuf::from("imported/model"),
        );
        metadata.load_state = AssetLoadState::Loading;
        let mut context = ImportContext::new(
            &mut pipeline.asset_registry,
            &mut pipeline.asset_storage,
            path,
            root,
            &mut metadata,
        );
        importer.import(&mut context)
    }

    fn count_stored_asset_files(dir: &Path) -> usize {
        let mut count = 0;
        let Ok(entries) = fs::read_dir(dir) else {
            return 0;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                count += count_stored_asset_files(&path);
            } else if path.extension().map(|ext| ext == "asset").unwrap_or(false) {
                count += 1;
            }
        }
        count
    }

    fn sorted_asset_ids(mut ids: Vec<AssetId>) -> Vec<AssetId> {
        ids.sort_by_key(|id| id.0.as_u128());
        ids
    }

    fn ron_of<T: Serialize>(value: &T) -> String {
        ron::ser::to_string(value).unwrap()
    }

    fn payload_ron(registry: &AssetRegistry, id: AssetId) -> String {
        let meta = registry.get(id).expect("asset must be registered");
        match meta.asset_type {
            AssetType::Mesh => ron_of(registry.get_data::<MeshData>(id).expect("mesh payload")),
            AssetType::Material => ron_of(
                registry
                    .get_data::<MaterialData>(id)
                    .expect("material payload"),
            ),
            AssetType::Texture => ron_of(
                registry
                    .get_data::<TextureData>(id)
                    .expect("texture payload"),
            ),
            AssetType::Node => ron_of(registry.get_data::<NodeData>(id).expect("node payload")),
            AssetType::Scene => ron_of(registry.get_data::<SceneData>(id).expect("scene payload")),
            other => panic!("no payload expected for {other:?}"),
        }
    }

    fn assert_no_duplicate_edges(registry: &AssetRegistry) {
        for id in registry.all_ids() {
            for edges in [registry.get_dependencies(id), registry.get_dependents(id)] {
                let unique: std::collections::HashSet<_> = edges.iter().collect();
                assert_eq!(unique.len(), edges.len(), "duplicate edge on {id}");
            }
        }
    }

    #[test]
    fn storage_round_trip_rich_fixture_files_match_registered_payloads_and_reload() {
        let temp = TempDir::new().unwrap();
        let path = write_rich_gltf(&temp, "[1,0,0,1]");
        let mut pipeline = test_pipeline(temp.path());
        let result = pipeline.import_file(&path).expect("rich import");
        let root = result.asset_id;
        let registry = &pipeline.asset_registry;

        assert_eq!(registry.get_by_type(AssetType::Texture).len(), 2);
        assert_eq!(registry.get_by_type(AssetType::Material).len(), 2);
        assert_eq!(registry.get_by_type(AssetType::Mesh).len(), 2);
        assert_eq!(registry.get_by_type(AssetType::Node).len(), 2);
        assert_eq!(registry.get_by_type(AssetType::Scene).len(), 1);

        // Every sub-asset's internal_path file exists and deserializes
        // to the registered payload (catches storing under the root id).
        let mut expected: std::collections::HashMap<AssetId, String> =
            std::collections::HashMap::new();
        for id in registry.all_ids() {
            if id == root {
                continue;
            }
            let meta = registry.get(id).unwrap();
            assert!(
                meta.internal_path.exists(),
                "stored file for {id} ({:?}) must exist at {}",
                meta.asset_type,
                meta.internal_path.display()
            );
            let bytes = fs::read(&meta.internal_path).unwrap();
            let on_disk = match meta.asset_type {
                AssetType::Mesh => ron_of(&ron::de::from_bytes::<MeshData>(&bytes).unwrap()),
                AssetType::Material => {
                    ron_of(&ron::de::from_bytes::<MaterialData>(&bytes).unwrap())
                }
                AssetType::Texture => ron_of(&ron::de::from_bytes::<TextureData>(&bytes).unwrap()),
                AssetType::Node => ron_of(&ron::de::from_bytes::<NodeData>(&bytes).unwrap()),
                AssetType::Scene => ron_of(&ron::de::from_bytes::<SceneData>(&bytes).unwrap()),
                other => panic!("unexpected sub-asset type {other:?}"),
            };
            let registered = payload_ron(registry, id);
            assert_eq!(on_disk, registered, "stored payload mismatch for {id}");
            expected.insert(id, registered);
        }
        assert_eq!(expected.len(), 9);

        // Fresh database+storage from the same files returns equal payloads.
        let mut db = crate::asset_database::AssetDatabase::new();
        db.registry = std::mem::take(&mut pipeline.asset_registry);
        let db_path = temp.path().join("asset_database.ron");
        db.save_to_file(&db_path).unwrap();
        let fresh_storage = AssetStorage::new(pipeline.asset_storage.config().clone()).unwrap();
        let loaded = crate::asset_database::AssetDatabase::load_from_file_with_storage(
            &db_path,
            &fresh_storage,
        )
        .unwrap();
        for (id, ron) in &expected {
            assert_eq!(
                &payload_ron(&loaded.registry, *id),
                ron,
                "reloaded mismatch {id}"
            );
        }
    }

    #[test]
    fn stable_subasset_ids_across_fresh_pipelines_with_same_root() {
        let temp = TempDir::new().unwrap();
        let path = write_rich_gltf(&temp, "[1,0,0,1]");
        let root = AssetId::from_u64(5005);

        let mut first_pipeline = test_pipeline(temp.path());
        let first = import_with_root(&mut first_pipeline, &path, root).expect("first import");
        assert_eq!(first.asset_id, root);
        let first_ids = sorted_asset_ids(first_pipeline.asset_registry.all_ids());
        let first_revisions: std::collections::HashMap<AssetId, u64> = first_ids
            .iter()
            .map(|id| {
                (
                    *id,
                    first_pipeline.asset_registry.get(*id).unwrap().revision,
                )
            })
            .collect();
        let first_len = first_pipeline.asset_registry.len();
        let first_files = count_stored_asset_files(&temp.path().join("Imported"));
        assert_eq!(first_len, 9);
        assert_eq!(first_files, 9);

        let mut second_pipeline = test_pipeline(temp.path());
        let second = import_with_root(&mut second_pipeline, &path, root).expect("second import");
        assert_eq!(second.asset_id, root);
        let second_ids = sorted_asset_ids(second_pipeline.asset_registry.all_ids());
        assert_eq!(first_ids, second_ids, "sub-asset ids must be deterministic");
        assert_eq!(second_pipeline.asset_registry.len(), first_len);
        assert_eq!(
            count_stored_asset_files(&temp.path().join("Imported")),
            first_files,
            "second import must not create duplicate stored files"
        );
        for (id, revision) in &first_revisions {
            assert_eq!(
                second_pipeline.asset_registry.get(*id).unwrap().revision,
                *revision,
                "same content must yield same revision for {id}"
            );
        }
    }

    #[test]
    fn reimport_preserves_root_and_subasset_ids_and_material_revision_changes_with_factor() {
        let temp = TempDir::new().unwrap();
        let path = write_rich_gltf(&temp, "[1,0,0,1]");
        let mut pipeline = test_pipeline(temp.path());
        let first = pipeline.import_file(&path).expect("first import");
        let root = first.asset_id;
        let material_id = derive_sub_asset_id(root, "material", 0, None);
        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let revision_before = pipeline.asset_registry.get(material_id).unwrap().revision;
        let mesh_revision_before = pipeline.asset_registry.get(mesh_id).unwrap().revision;
        let ids_before = sorted_asset_ids(pipeline.asset_registry.all_ids());
        let len_before = pipeline.asset_registry.len();
        let files_before = count_stored_asset_files(&temp.path().join("Imported"));

        // Same source path, changed material factor.
        let path2 = write_rich_gltf(&temp, "[0,1,0,1]");
        assert_eq!(path, path2);
        let reimported = pipeline.reimport_file(&path).expect("reimport");
        assert_eq!(reimported.asset_id, root, "root id must be preserved");
        assert!(pipeline.asset_registry.contains(root));
        assert!(pipeline.asset_registry.contains(material_id));
        assert_ne!(
            pipeline.asset_registry.get(material_id).unwrap().revision,
            revision_before,
            "changed material factor must change its revision"
        );
        assert_eq!(
            pipeline.asset_registry.get(mesh_id).unwrap().revision,
            mesh_revision_before,
            "unchanged mesh content keeps its revision"
        );
        assert_eq!(
            sorted_asset_ids(pipeline.asset_registry.all_ids()),
            ids_before
        );
        assert_eq!(pipeline.asset_registry.len(), len_before);
        assert_eq!(
            count_stored_asset_files(&temp.path().join("Imported")),
            files_before
        );
    }

    #[test]
    fn content_revisions_stable_and_sensitive_to_vertex_material_texture_and_sampler() {
        let mesh = MeshData {
            vertices: vec![MeshVertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                tex_coords: [0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            }],
            indices: vec![0, 1, 2],
            primitive_type: PrimitiveType::Triangles,
            bounds: MeshBounds {
                min: [0.0, 0.0, 0.0],
                max: [1.0, 1.0, 0.0],
            },
            name: "m".to_string(),
            material: None,
        };
        let mesh_rev = mesh_revision(&mesh);
        assert_eq!(mesh_rev, mesh_revision(&mesh.clone()));
        let mut moved = mesh.clone();
        moved.vertices[0].position[0] = 1.0;
        assert_ne!(mesh_rev, mesh_revision(&moved));

        let material = default_material_data();
        let mat_rev = material_revision(&material);
        assert_eq!(mat_rev, material_revision(&material.clone()));
        let mut recolored = material.clone();
        recolored.base_color_factor[0] = 0.0;
        assert_ne!(mat_rev, material_revision(&recolored));

        let texture = TextureData {
            name: "t".to_string(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8,
            data: vec![1, 2, 3, 4],
            is_srgb: true,
            sampler: TextureSamplerSettings::default(),
            semantic: Some(TextureSemantic::Color),
        };
        let tex_rev = texture_revision(&texture);
        assert_eq!(tex_rev, texture_revision(&texture.clone()));
        let mut repainted = texture.clone();
        repainted.data[0] = 9;
        assert_ne!(tex_rev, texture_revision(&repainted));
        let mut resampled = texture.clone();
        resampled.sampler.wrap_s = TextureWrapMode::ClampToEdge;
        assert_ne!(tex_rev, texture_revision(&resampled));
        let mut resampled_t = texture.clone();
        resampled_t.sampler.wrap_t = TextureWrapMode::MirroredRepeat;
        assert_ne!(tex_rev, texture_revision(&resampled_t));
    }

    #[test]
    fn dependency_graph_material_texture_node_mesh_no_duplicates() {
        let temp = TempDir::new().unwrap();
        let path = write_rich_gltf(&temp, "[1,0,0,1]");
        let mut pipeline = test_pipeline(temp.path());
        let result = pipeline.import_file(&path).expect("rich import");
        let root = result.asset_id;
        let registry = &pipeline.asset_registry;

        let tex0 = derive_sub_asset_id(root, "texture", 0, None);
        let tex1 = derive_sub_asset_id(root, "texture", 1, None);
        let mat0 = derive_sub_asset_id(root, "material", 0, None);
        let mat1 = derive_sub_asset_id(root, "material", 1, None);
        let node0 = derive_sub_asset_id(root, "node", 0, None);
        let node1 = derive_sub_asset_id(root, "node", 1, None);
        let prim_mesh_a = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let prim_mesh_b = derive_sub_asset_id(root, "mesh", 1, Some(0));

        assert_eq!(
            sorted_asset_ids(registry.get_dependencies(mat0)),
            sorted_asset_ids(vec![tex0, tex1])
        );
        assert_eq!(
            sorted_asset_ids(registry.get_dependencies(mat1)),
            sorted_asset_ids(vec![tex0, tex1])
        );
        for tex in [tex0, tex1] {
            let dependents = registry.get_dependents(tex);
            assert!(
                dependents.contains(&mat0),
                "tex dependent must include mat0"
            );
            assert!(
                dependents.contains(&mat1),
                "tex dependent must include mat1"
            );
        }

        let node0_deps = registry.get_dependencies(node0);
        assert!(node0_deps.contains(&prim_mesh_a));
        assert!(
            node0_deps.contains(&node1),
            "parent node depends on child node"
        );
        assert!(registry.get_dependencies(node1).contains(&prim_mesh_b));

        // Root depends on every sub-asset.
        let root_deps = registry.get_dependencies(root);
        assert_eq!(root_deps.len(), 9);
        for id in registry.all_ids() {
            if id != root {
                assert!(root_deps.contains(&id));
            }
        }
        assert_no_duplicate_edges(registry);
    }

    #[test]
    fn primitive_material_associations_three_primitives_with_default() {
        let temp = TempDir::new().unwrap();
        let mut fixture = GltfFixture::new();
        let pos_a = fixture.add_positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let pos_b = fixture.add_positions(&[[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]]);
        let pos_c = fixture.add_positions(&[[4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [4.0, 1.0, 0.0]]);
        let meshes = format!(
            "{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{pos_a}}},\"material\":0}},{{\"attributes\":{{\"POSITION\":{pos_b}}},\"material\":1}},{{\"attributes\":{{\"POSITION\":{pos_c}}}}}]}}"
        );
        let extra = ",\"materials\":[\
            {\"name\":\"MatA\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,0,0,1]}},\
            {\"name\":\"MatB\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0,1,0,1]}}]";
        let path = fixture.write(&temp, &meshes, extra);
        let root = AssetId::from_u64(505);

        let model = parse_imported_model(&path, root).expect("parse");
        assert_eq!(model.primitives.len(), 3);
        assert_eq!(model.materials.len(), 3, "2 authored + synthesized default");
        let default = model
            .materials
            .iter()
            .find(|m| m.is_default)
            .expect("default material");
        assert_ne!(model.materials[0].asset_id, model.materials[1].asset_id);
        assert_eq!(model.primitives[0].material, model.materials[0].asset_id);
        assert_eq!(model.primitives[1].material, model.materials[1].asset_id);
        assert_eq!(model.primitives[2].material, default.asset_id);
        assert_eq!(
            model.primitives[0].data.material,
            Some(model.materials[0].asset_id)
        );
        assert_eq!(
            model.primitives[1].data.material,
            Some(model.materials[1].asset_id)
        );
        assert_eq!(model.primitives[2].data.material, Some(default.asset_id));
        assert_eq!(
            model.nodes[0].data.meshes,
            vec![
                model.primitives[0].asset_id,
                model.primitives[1].asset_id,
                model.primitives[2].asset_id
            ]
        );

        let mut pipeline = test_pipeline(temp.path());
        import_with_root(&mut pipeline, &path, root).expect("import");
        for prim in &model.primitives {
            let data: &MeshData = pipeline
                .asset_registry
                .get_data(prim.asset_id)
                .expect("primitive mesh registered");
            assert_eq!(data.material, Some(prim.material));
        }
        let default_data: &MaterialData = pipeline
            .asset_registry
            .get_data(default.asset_id)
            .expect("default material registered");
        assert_eq!(default_data.name, "default_material");
        assert_eq!(default_data.base_color_factor, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(default_data.alpha_mode, AlphaMode::Opaque);
        assert_eq!(
            pipeline
                .asset_registry
                .get(default.asset_id)
                .unwrap()
                .asset_type,
            AssetType::Material
        );
    }

    #[test]
    fn material_less_document_yields_default_material_in_registry() {
        let temp = TempDir::new().unwrap();
        let mut fixture = GltfFixture::new();
        let pos = fixture.add_positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let meshes = format!("{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{pos}}}}}]}}");
        let path = fixture.write(&temp, &meshes, "");
        let root = AssetId::from_u64(506);

        let model = parse_imported_model(&path, root).expect("parse");
        assert_eq!(model.materials.len(), 1);
        assert!(model.materials[0].is_default);
        assert_eq!(model.primitives[0].material, model.materials[0].asset_id);

        let mut pipeline = test_pipeline(temp.path());
        import_with_root(&mut pipeline, &path, root).expect("import");
        let default_data: &MaterialData = pipeline
            .asset_registry
            .get_data(model.materials[0].asset_id)
            .expect("default material registered");
        assert_eq!(default_data.base_color_factor, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(default_data.alpha_mode, AlphaMode::Opaque);
        assert_eq!(default_data.alpha_cutoff, 0.5);
    }

    #[test]
    fn restart_simulation_restores_all_payloads_and_dependencies() {
        let temp = TempDir::new().unwrap();
        let path = write_rich_gltf(&temp, "[1,0,0,1]");
        let mut pipeline = test_pipeline(temp.path());
        let result = pipeline.import_file(&path).expect("rich import");
        let root = result.asset_id;
        let config = pipeline.asset_storage.config().clone();

        let mut expected: std::collections::HashMap<AssetId, String> =
            std::collections::HashMap::new();
        let mut expected_deps: std::collections::HashMap<AssetId, Vec<AssetId>> =
            std::collections::HashMap::new();
        for id in pipeline.asset_registry.all_ids() {
            expected_deps.insert(
                id,
                sorted_asset_ids(pipeline.asset_registry.get_dependencies(id)),
            );
            if id != root {
                expected.insert(id, payload_ron(&pipeline.asset_registry, id));
            }
        }
        let expected_len = pipeline.asset_registry.len();
        let node_id = derive_sub_asset_id(root, "node", 0, None);
        let tex0 = derive_sub_asset_id(root, "texture", 0, None);
        let mat0 = derive_sub_asset_id(root, "material", 0, None);

        let mut db = crate::asset_database::AssetDatabase::new();
        db.registry = std::mem::take(&mut pipeline.asset_registry);
        let db_path = temp.path().join("asset_database.ron");
        db.save_to_file(&db_path).unwrap();
        drop(db);
        drop(pipeline);

        let fresh_storage = AssetStorage::new(config).unwrap();
        let loaded = crate::asset_database::AssetDatabase::load_from_file_with_storage(
            &db_path,
            &fresh_storage,
        )
        .unwrap();
        assert_eq!(loaded.registry.len(), expected_len);
        assert!(loaded.registry.contains(root));
        for (id, ron) in &expected {
            assert_eq!(
                &payload_ron(&loaded.registry, *id),
                ron,
                "restart mismatch {id}"
            );
        }
        // Nodes restore as typed NodeData under AssetType::Node entries.
        assert_eq!(
            loaded.registry.get(node_id).unwrap().asset_type,
            AssetType::Node
        );
        assert!(loaded.registry.get_data::<NodeData>(node_id).is_some());
        assert!(loaded.registry.get_data::<MaterialData>(mat0).is_some());
        assert!(loaded.registry.get_data::<TextureData>(tex0).is_some());
        for (id, deps) in &expected_deps {
            assert_eq!(
                &sorted_asset_ids(loaded.registry.get_dependencies(*id)),
                deps
            );
        }
        assert!(loaded.registry.get_dependents(tex0).contains(&mat0));
        assert_no_duplicate_edges(&loaded.registry);
    }

    #[test]
    fn store_failure_rolls_back_registered_subassets() {
        let temp = TempDir::new().unwrap();
        let path = write_rich_gltf(&temp, "[1,0,0,1]");
        let root = AssetId::from_u64(8008);
        let mut pipeline = test_pipeline(temp.path());

        // Fail storage deterministically at the first material.
        // Textures register first, so this exercises rollback of
        // already-registered sub-assets.
        let material_id = derive_sub_asset_id(root, "material", 0, None);
        let texture_id = derive_sub_asset_id(root, "texture", 0, None);
        pipeline
            .asset_storage
            .fail_store_at(material_id, AssetType::Material);

        let result = import_with_root(&mut pipeline, &path, root);
        assert!(result.is_err(), "blocked storage must fail the import");
        assert_eq!(
            pipeline.asset_registry.len(),
            0,
            "rollback must remove partially registered sub-assets"
        );
        assert!(!pipeline.asset_registry.contains(texture_id));
        assert!(!pipeline.asset_registry.contains(material_id));
        assert!(
            pipeline
                .asset_registry
                .iter()
                .all(|(_, meta)| meta.source_path != path)
        );
    }

    #[test]
    fn parse_failure_rolls_back_no_registry_entries() {
        let temp = TempDir::new().unwrap();
        let path = write_gltf_with_primitives(
            &temp,
            &[&[[0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        );
        let mut pipeline = test_pipeline(temp.path());
        let result = pipeline.import_file(&path);
        assert!(result.is_err(), "NaN positions must fail the import");
        assert_eq!(pipeline.asset_registry.len(), 0);
        assert!(
            pipeline
                .asset_registry
                .iter()
                .all(|(_, meta)| meta.source_path != path)
        );
        assert_eq!(
            count_stored_asset_files(&temp.path().join("Imported")),
            0,
            "parse failure must not store any sub-assets"
        );
    }

    #[test]
    fn scene_data_without_is_default_deserializes_as_false() {
        // Phase 4.1 serde compat: payloads written before the
        // `is_default` field existed must still load, defaulting to
        // false (the field is `#[serde(default)]`).
        let legacy_ron = r#"(name: "legacy_scene", root_nodes: [])"#;
        let data: SceneData = ron::from_str(legacy_ron).expect("legacy SceneData must load");
        assert_eq!(data.name, "legacy_scene");
        assert!(data.root_nodes.is_empty());
        assert!(!data.is_default);
    }
}
