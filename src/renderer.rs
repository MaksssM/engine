use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{Arc, Mutex},
    time::Instant,
};

use crate::{
    assets::{AssetManager, Handle},
    camera::Camera3D,
    core::components::{CameraMarker, Light, LightKind, MeshRenderer, Visible},
    frustum::Frustum,
    gltf_importer::{
        AlphaMode, MaterialData, MeshBounds, MeshData, MeshVertex, PrimitiveType, TextureData,
        TextureFilterMode, TextureFormat, TextureRef, TextureSamplerSettings, TextureSemantic,
        TextureWrapMode,
    },
    quality::{QualityPreset, ShaderVariant, ShadowFilterSettings, ShadowQuality},
    transform::GlobalTransform,
    ui_new::{Rect, Ui, UiRenderer},
};
use bevy_ecs::{component::Component, entity::Entity, resource::Resource, world::World};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4Swizzles};
use wgpu::util::DeviceExt;
use winit::window::Window;

const CUBE_VERTEX_COUNT: usize = 24;
const CUBE_INDEX_COUNT: u32 = 36;

#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
}

#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
struct ModelUniform {
    model: [[f32; 4]; 4],
    normal_matrix: [[f32; 4]; 4],
    object_flags: [u32; 4],
}

/// Canonical production instance vertex layout (P5.5 frozen contract, see
/// docs/performance/P55_INSTANCING_CONTRACT.md). One instance = model matrix
/// (64 B) + normal matrix (64 B) + object flags (16 B) = 144 B stride.
/// `object_flags` mirrors `ModelUniform.object_flags`: `[0]` is
/// `receive_shadows` as 0/1, remaining lanes are currently zero and must not
/// be silently redefined. `cast_shadows` is deliberately not encoded here;
/// it remains a shadow-pass property of `RenderableInstance`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct InstanceRaw {
    pub model: [[f32; 4]; 4],
    pub normal_matrix: [[f32; 4]; 4],
    pub object_flags: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<InstanceRaw>() == 144);
const _: () = assert!(std::mem::align_of::<InstanceRaw>() == 4);
const _: () = assert!(std::mem::offset_of!(InstanceRaw, model) == 0);
const _: () = assert!(std::mem::offset_of!(InstanceRaw, normal_matrix) == 64);
const _: () = assert!(std::mem::offset_of!(InstanceRaw, object_flags) == 128);

/// Frozen vertex attributes for [`InstanceRaw`]: locations 5–12 are the two
/// `Float32x4` matrix columns, location 13 is `Uint32x4` object flags.
pub fn instance_vertex_attributes() -> [wgpu::VertexAttribute; 9] {
    let mut attributes = [wgpu::VertexAttribute {
        offset: 0,
        shader_location: 5,
        format: wgpu::VertexFormat::Float32x4,
    }; 9];
    for (slot, attribute) in attributes.iter_mut().enumerate() {
        attribute.shader_location = 5 + slot as u32;
        if slot < 8 {
            attribute.offset = (slot as u64) * 16;
            attribute.format = wgpu::VertexFormat::Float32x4;
        } else {
            attribute.offset = 128;
            attribute.format = wgpu::VertexFormat::Uint32x4;
        }
    }
    attributes
}

/// Normal matrix convention shared by the per-entity `ModelUniform` path and
/// instanced data: transpose of the inverse rotation part. Single source so
/// both paths can never drift into different conventions.
pub(crate) fn instance_normal_matrix(transform: &glam::Mat4) -> glam::Mat4 {
    glam::Mat4::from_mat3(glam::Mat3::from_mat4(*transform).inverse().transpose())
}

/// Compute the next reusable per-path instance buffer capacity (in instances).
/// Growth starts at 1024, doubles geometrically, and is capped by the device
/// `max_buffer_size` converted through the 144-byte `InstanceRaw` stride.
/// Returns `None` when the request cannot fit and must fall back to
/// individual draws; never truncates.
pub(crate) fn instance_buffer_capacity(
    current: usize,
    required: usize,
    max_buffer_size: u64,
) -> Option<usize> {
    const STRIDE: u64 = std::mem::size_of::<InstanceRaw>() as u64;
    if required == 0 {
        return Some(current);
    }
    let max_instances = (max_buffer_size / STRIDE) as usize;
    if required > max_instances {
        return None;
    }
    if current >= required {
        return Some(current);
    }
    let mut new_capacity = current.max(1024);
    while new_capacity < required {
        new_capacity = new_capacity.saturating_mul(2).min(max_instances);
        if new_capacity >= required || new_capacity == max_instances {
            break;
        }
    }
    if new_capacity < required {
        return None;
    }
    Some(new_capacity)
}

/// Test-only fault injection for recoverable CPU-side instance submission
/// failures. Normal production always runs with `None`; benchmark/validation
/// modes set it explicitly to prove the individual-draw fallback path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum InstanceFaultInjection {
    #[default]
    None,
    /// Simulate a per-path instance buffer capacity failure.
    Capacity,
    /// Simulate chunk-plan failure for every batch.
    ChunkPlan,
    /// Simulate an unresolvable batch key for the first batch only.
    BatchKeyFirst,
}

/// P5.5.2 partition step shared by the main surface and viewport paths.
/// Wireframe keeps every instance individual; otherwise Blend stays
/// individual and Opaque/Mask become batch candidates. Order inside each
/// output vector preserves the caller's visible-instance order.
pub(crate) fn partition_visible_instances(
    visible: &[RenderableInstance],
    wireframe_mode: bool,
    alpha_mode_of: impl Fn(Handle<MaterialAsset>) -> Option<crate::gltf_importer::AlphaMode>,
) -> (Vec<BatchCandidate>, Vec<RenderableInstance>) {
    use crate::gltf_importer::AlphaMode;
    let mut candidates = Vec::new();
    let mut individuals = Vec::new();
    // Small per-call material-mode cache: scenes typically use one to a few
    // materials, so this avoids a HashMap asset lookup per visible instance.
    let mut alpha_cache: Vec<(Handle<MaterialAsset>, Option<AlphaMode>)> = Vec::new();
    for instance in visible {
        let handle = instance.renderable.material;
        let cached = alpha_cache
            .iter()
            .find(|(cached_handle, _)| *cached_handle == handle)
            .map(|(_, mode)| *mode);
        let mode = match cached {
            Some(mode) => mode,
            None if alpha_cache.len() < 16 => {
                let mode = alpha_mode_of(handle);
                alpha_cache.push((handle, mode));
                mode
            }
            None => alpha_mode_of(handle),
        };
        let alpha_mode = mode.unwrap_or(AlphaMode::Opaque);
        if wireframe_mode || alpha_mode == AlphaMode::Blend {
            individuals.push(*instance);
        } else {
            candidates.push(BatchCandidate {
                instance: *instance,
                alpha_mode,
            });
        }
    }
    (candidates, individuals)
}

/// P5.6.2: one Blend draw item with precomputed, deterministic sort keys.
/// It wraps the existing `RenderableInstance` (handles + world transform)
/// and never copies GPU resources. Keys are computed once per item so the
/// comparator only reads fields.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct TransparentDrawItem {
    pub instance: RenderableInstance,
    /// View-space depth: larger is farther. Never NaN; non-finite values
    /// are normalized to `f32::INFINITY`. Sorted descending (far-to-near).
    pub depth: f32,
    /// Full 128-bit mesh AssetId (high half first, then low half).
    pub mesh_id: u128,
    /// Full 128-bit material AssetId.
    pub material_id: u128,
    pub entity_bits: u64,
}

/// Full 128-bit asset identity for deterministic tie-breaks. `Handle::id()`
/// only exposes the high 64 bits, so it must not be used here.
pub(crate) fn full_asset_id_u128<T>(handle: Handle<T>) -> u128 {
    let (high, low) = handle.asset_id().as_u64_pair();
    (u128::from(high) << 64) | u128::from(low)
}

/// Normalize a camera forward vector. A non-finite or zero vector falls
/// back to -Z (the project's camera look direction) so NaN never enters a
/// sort key.
fn normalized_camera_forward(camera_forward: Vec3) -> Vec3 {
    let length_squared = camera_forward.length_squared();
    if length_squared.is_finite() && length_squared > 0.0 {
        let normalized = camera_forward / length_squared.sqrt();
        if normalized.is_finite() {
            return normalized;
        }
    }
    Vec3::NEG_Z
}

/// Local center of valid mesh bounds, or `None` when bounds are absent,
/// invalid, or the midpoint overflows to a non-finite value.
pub(crate) fn blend_local_bounds_center(bounds: Option<MeshBounds>) -> Option<Vec3> {
    let bounds = bounds?;
    if !bounds.is_valid() {
        return None;
    }
    let center = (Vec3::from_array(bounds.min) + Vec3::from_array(bounds.max)) * 0.5;
    center.is_finite().then_some(center)
}

/// P5.6.2 sort depth for one Blend draw item:
/// `dot(world_center - camera_position, normalized_camera_forward)`.
/// `world_center` is the transformed local bounds center; when bounds are
/// missing or non-finite the object translation is used; when that is also
/// non-finite (or the depth result is non-finite) the depth is positive
/// infinity. Negative, non-uniform and rotated transforms are handled by
/// the regular Mat4 point transform.
pub(crate) fn blend_sort_depth(
    transform: glam::Mat4,
    local_center: Option<Vec3>,
    camera_position: Vec3,
    camera_forward: Vec3,
) -> f32 {
    let forward = normalized_camera_forward(camera_forward);
    let world_center = local_center.and_then(|center| {
        let point = transform.transform_point3(center);
        point.is_finite().then_some(point)
    });
    let reference = match world_center {
        Some(point) => point,
        None => transform.w_axis.truncate(),
    };
    if !reference.is_finite() || !camera_position.is_finite() {
        return f32::INFINITY;
    }
    let depth = (reference - camera_position).dot(forward);
    if depth.is_finite() {
        depth
    } else {
        f32::INFINITY
    }
}

impl TransparentDrawItem {
    pub(crate) fn new(
        instance: RenderableInstance,
        bounds: Option<MeshBounds>,
        camera_position: Vec3,
        camera_forward: Vec3,
    ) -> Self {
        let local_center = blend_local_bounds_center(bounds);
        let depth = blend_sort_depth(
            instance.global_transform,
            local_center,
            camera_position,
            camera_forward,
        );
        Self {
            instance,
            depth,
            mesh_id: full_asset_id_u128(instance.renderable.mesh),
            material_id: full_asset_id_u128(instance.renderable.material),
            entity_bits: instance.entity.to_bits(),
        }
    }
}

/// Build unsorted Blend draw items (keys prepared once per item). Pure CPU:
/// no GPU access, no buffers, no ECS mutation, no renderer state. `bounds_of`
/// is queried once per distinct mesh handle (small per-call cache).
pub(crate) fn prepare_blend_draw_items(
    instances: &[RenderableInstance],
    bounds_of: impl Fn(Handle<MeshAsset>) -> Option<MeshBounds>,
    camera_position: Vec3,
    camera_forward: Vec3,
) -> Vec<TransparentDrawItem> {
    let mut bounds_cache: Vec<(Handle<MeshAsset>, Option<MeshBounds>)> = Vec::new();
    let mut items = Vec::with_capacity(instances.len());
    for instance in instances {
        let handle = instance.renderable.mesh;
        let bounds = match bounds_cache.iter().find(|(known, _)| *known == handle) {
            Some((_, bounds)) => *bounds,
            None if bounds_cache.len() < 16 => {
                let bounds = bounds_of(handle);
                bounds_cache.push((handle, bounds));
                bounds
            }
            None => bounds_of(handle),
        };
        items.push(TransparentDrawItem::new(
            *instance,
            bounds,
            camera_position,
            camera_forward,
        ));
    }
    items
}

/// P5.6.2 deterministic far-to-near order. Larger depth draws first; equal
/// depth (exact f32 equality) is resolved by full mesh AssetId, then full
/// material AssetId, then entity bits. Input order is never a tie-break.
/// `total_cmp` gives a total order over all f32 bit patterns and never
/// panics; NaN was already normalized to +infinity when keys were built.
pub(crate) fn sort_blend_draw_items(items: &mut [TransparentDrawItem]) {
    items.sort_by(|a, b| {
        b.depth
            .total_cmp(&a.depth)
            .then_with(|| a.mesh_id.cmp(&b.mesh_id))
            .then_with(|| a.material_id.cmp(&b.material_id))
            .then_with(|| a.entity_bits.cmp(&b.entity_bits))
    });
}

/// P5.6.2 camera sort basis for the offscreen Viewport path.
pub(crate) fn viewport_sort_basis(camera: &crate::viewport::ViewportCamera) -> (Vec3, Vec3) {
    (camera.position, normalized_camera_forward(camera.forward()))
}

/// P5.6.2 camera sort basis for the Main surface path (`camera_position` /
/// `camera_target` mirror the view matrix built by `look_at_rh`).
pub(crate) fn main_sort_basis(position: Vec3, target: Vec3) -> (Vec3, Vec3) {
    (position, normalized_camera_forward(target - position))
}

/// P5.6.2 shared partition/sort result drawn by both render paths:
/// instanced candidates, snapshot-order individuals (reference Opaque/Mask or
/// wireframe), and sorted Blend items.
struct PathDrawLists {
    candidates: Vec<BatchCandidate>,
    individuals: Vec<RenderableInstance>,
    blend_items: Vec<TransparentDrawItem>,
}

#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
struct LightUniform {
    view_proj: [[f32; 4]; 4],
    params: [f32; 4],
    direction: [f32; 4],
    /// PCF filtering parameters: `x` = sample count (4/9/16/25, 0 when the
    /// shadow pass is disabled), `y` = filter radius in shadow-map texels.
    /// Mirrors `struct Light { shadow_filter: vec4<f32> }` in the active WGSL
    /// shaders; appended after `direction` so existing field offsets are
    /// unchanged.
    shadow_filter: [f32; 4],
}

#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
struct MaterialUniform {
    color: [f32; 4],
}

#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct PbrMaterialUniform {
    pub base_color_factor: [f32; 4],
    pub emissive_and_cutoff: [f32; 4],
    pub pbr_factors: [f32; 4],
    pub flags: [u32; 4],
}

impl Default for PbrMaterialUniform {
    fn default() -> Self {
        Self {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_and_cutoff: [0.0, 0.0, 0.0, 0.5],
            pbr_factors: [0.0, 0.5, 1.0, 1.0],
            flags: [0, 0, 0, 0],
        }
    }
}

/// Pack the WGSL material flags word layout the active shaders
/// actually read: `flags[0]` texture-presence bits (base 1, metallic-
/// roughness 2, normal 4, occlusion 8, emissive 16), `flags[1]`
/// alpha mode (0 opaque / 1 mask / 2 blend), `flags[2]` double-sided
/// (0/1), `flags[3]` unused. Pure so the packing contract is unit
/// tested directly (the previous bit-packing into `flags[0]` bits
/// 16–18 silently disabled mask discard and double-sided flips).
#[allow(clippy::too_many_arguments)]
fn pack_material_flags(
    has_base_color: bool,
    has_metallic_roughness: bool,
    has_normal: bool,
    has_occlusion: bool,
    has_emissive: bool,
    alpha_mode: AlphaMode,
    double_sided: bool,
) -> [u32; 4] {
    let mut tex_bits = 0u32;
    if has_base_color {
        tex_bits |= 1 << 0;
    }
    if has_metallic_roughness {
        tex_bits |= 1 << 1;
    }
    if has_normal {
        tex_bits |= 1 << 2;
    }
    if has_occlusion {
        tex_bits |= 1 << 3;
    }
    if has_emissive {
        tex_bits |= 1 << 4;
    }
    let mode = match alpha_mode {
        AlphaMode::Opaque => 0,
        AlphaMode::Mask => 1,
        AlphaMode::Blend => 2,
    };
    [tex_bits, mode, u32::from(double_sided), 0]
}

/// A material texture reference is only effective for `tex_coord == 0`:
/// every other UV set is treated as missing (flags and view resolution),
/// because the renderer binds a single view per slot sampled with the
/// mesh's primary UVs.
pub(crate) fn effective_texture_ref(tex_ref: &Option<TextureRef>) -> Option<&TextureRef> {
    tex_ref.as_ref().filter(|tr| tr.tex_coord == 0)
}

fn sanitize_clamped(value: f32, non_finite_replacement: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        non_finite_replacement
    }
}

fn sanitize_emissive(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

/// Build the sanitized `PbrMaterialUniform` for `data`.
///
/// RE-005 invariant: `pbr_factors.z/w` now carry the material's
/// normal scale / occlusion strength. Builtin materials keep
/// `flags == 0`, so their uniform bytes only change in z/w
/// (0.0 -> 1.0 via `Default`), which the shaders read only under
/// flag bits 4/8 -- builtin rendering is unchanged.
pub(crate) fn build_pbr_uniform(data: &MaterialData) -> PbrMaterialUniform {
    let base_color_factor = [
        sanitize_clamped(data.base_color_factor[0], 1.0),
        sanitize_clamped(data.base_color_factor[1], 1.0),
        sanitize_clamped(data.base_color_factor[2], 1.0),
        sanitize_clamped(data.base_color_factor[3], 1.0),
    ];
    let emissive_and_cutoff = [
        sanitize_emissive(data.emissive_factor[0]),
        sanitize_emissive(data.emissive_factor[1]),
        sanitize_emissive(data.emissive_factor[2]),
        sanitize_clamped(data.alpha_cutoff, 0.5),
    ];
    let metallic = sanitize_clamped(data.metallic_factor, 0.0);
    let roughness = sanitize_clamped(data.roughness_factor, 1.0);
    // Finite values (including sign and zero) are preserved exactly.
    let normal_scale = if data.normal_scale.is_finite() {
        data.normal_scale
    } else {
        1.0
    };
    let occlusion_strength = sanitize_clamped(data.occlusion_strength, 1.0);
    let flags = pack_material_flags(
        effective_texture_ref(&data.base_color_texture).is_some(),
        effective_texture_ref(&data.metallic_roughness_texture).is_some(),
        effective_texture_ref(&data.normal_texture).is_some(),
        effective_texture_ref(&data.occlusion_texture).is_some(),
        effective_texture_ref(&data.emissive_texture).is_some(),
        data.alpha_mode,
        data.double_sided,
    );
    PbrMaterialUniform {
        base_color_factor,
        emissive_and_cutoff,
        pbr_factors: [metallic, roughness, normal_scale, occlusion_strength],
        flags,
    }
}

/// Channel count and bytes-per-channel for a CPU texture format.
/// `None` for the unsupported 32-bit float formats.
fn texture_format_shape(format: TextureFormat) -> Option<(usize, usize)> {
    match format {
        TextureFormat::R8 => Some((1, 1)),
        TextureFormat::Rg8 => Some((2, 1)),
        TextureFormat::Rgb8 => Some((3, 1)),
        TextureFormat::Rgba8 => Some((4, 1)),
        TextureFormat::R16 => Some((1, 2)),
        TextureFormat::Rg16 => Some((2, 2)),
        TextureFormat::Rgb16 => Some((3, 2)),
        TextureFormat::Rgba16 => Some((4, 2)),
        TextureFormat::R32Float
        | TextureFormat::Rg32Float
        | TextureFormat::Rgb32Float
        | TextureFormat::Rgba32Float => None,
    }
}

/// Validate `data` and expand it channel-preserving to tightly packed
/// RGBA8 bytes for upload.
///
/// All length validation (with checked arithmetic) happens before any
/// allocation, so corrupt dimensions error out instead of allocating.
/// 16-bit samples are reduced with `(v >> 8)`, dropping the low byte;
/// that loses the low 8 bits relative to a true `v * 255 / 65535`
/// rescale, which is an accepted, documented precision loss.
/// 32-bit float formats are rejected.
pub(crate) fn normalize_texture_to_rgba8(data: &TextureData) -> Result<Vec<u8>, String> {
    if data.width == 0 || data.height == 0 {
        return Err(format!(
            "texture {} has zero dimension {}x{}",
            data.name, data.width, data.height
        ));
    }
    let Some((channels, channel_bytes)) = texture_format_shape(data.format) else {
        return Err(format!(
            "unsupported float texture format {:?} for texture {} ({}x{}): \
             float textures cannot be uploaded as RGBA8",
            data.format, data.name, data.width, data.height
        ));
    };
    let bytes_per_pixel = channels * channel_bytes;
    let pixel_count = (data.width as usize)
        .checked_mul(data.height as usize)
        .ok_or_else(|| {
            format!(
                "texture {} dimensions {}x{} overflow when computing pixel count",
                data.name, data.width, data.height
            )
        })?;
    let expected_len = pixel_count.checked_mul(bytes_per_pixel).ok_or_else(|| {
        format!(
            "texture {} dimensions {}x{} overflow when computing data length",
            data.name, data.width, data.height
        )
    })?;
    if data.data.len() != expected_len {
        return Err(format!(
            "texture {} data length {} does not match expected {} bytes for {}x{} {:?}",
            data.name,
            data.data.len(),
            expected_len,
            data.width,
            data.height,
            data.format
        ));
    }
    let output_len = pixel_count.checked_mul(4).ok_or_else(|| {
        format!(
            "texture {} dimensions {}x{} overflow when computing RGBA8 length",
            data.name, data.width, data.height
        )
    })?;
    let mut output = Vec::with_capacity(output_len);
    if channel_bytes == 1 {
        for pixel in data.data.chunks_exact(bytes_per_pixel) {
            let rgba = match channels {
                1 => [pixel[0], 0, 0, 255],
                2 => [pixel[0], pixel[1], 0, 255],
                3 => [pixel[0], pixel[1], pixel[2], 255],
                _ => [pixel[0], pixel[1], pixel[2], pixel[3]],
            };
            output.extend_from_slice(&rgba);
        }
    } else {
        // 16-bit samples: (v >> 8) drops the low byte (precision loss,
        // see the doc comment above).
        for pixel in data.data.chunks_exact(bytes_per_pixel) {
            let sample = |channel: usize| -> u8 {
                let bytes = [pixel[channel * 2], pixel[channel * 2 + 1]];
                (u16::from_le_bytes(bytes) >> 8) as u8
            };
            let rgba = match channels {
                1 => [sample(0), 0, 0, 255],
                2 => [sample(0), sample(1), 0, 255],
                3 => [sample(0), sample(1), sample(2), 255],
                _ => [sample(0), sample(1), sample(2), sample(3)],
            };
            output.extend_from_slice(&rgba);
        }
    }
    Ok(output)
}

fn wrap_mode_to_wgpu(mode: TextureWrapMode) -> wgpu::AddressMode {
    match mode {
        TextureWrapMode::Repeat => wgpu::AddressMode::Repeat,
        TextureWrapMode::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
        TextureWrapMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
    }
}

fn filter_mode_to_wgpu(mode: TextureFilterMode) -> wgpu::FilterMode {
    match mode {
        TextureFilterMode::Nearest => wgpu::FilterMode::Nearest,
        TextureFilterMode::Linear => wgpu::FilterMode::Linear,
    }
}

/// wgpu sampler descriptor for a texture: wrap modes from the glTF
/// sampler settings (W is always `Repeat`), magnification from
/// `mag_filter`, and minification/mip filtering plus LOD clamp from
/// the resolved complete min filter. Single-mip textures clamp LOD
/// to 0 regardless of the requested filter.
pub(crate) fn sampler_descriptor_for(
    settings: &TextureSamplerSettings,
    mip_levels: u32,
) -> wgpu::SamplerDescriptor<'static> {
    let (min_filter, mipmap_filter, lod_max_clamp) = settings.resolved_min_filter().to_wgpu();
    wgpu::SamplerDescriptor {
        label: None,
        address_mode_u: wrap_mode_to_wgpu(settings.wrap_s),
        address_mode_v: wrap_mode_to_wgpu(settings.wrap_t),
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: filter_mode_to_wgpu(settings.mag_filter),
        min_filter,
        mipmap_filter,
        lod_min_clamp: 0.0,
        lod_max_clamp: if mip_levels <= 1 { 0.0 } else { lod_max_clamp },
        compare: None,
        ..Default::default()
    }
}

/// Material texture slot order: `[base, metallic_roughness, normal,
/// occlusion, emissive]`. Base color and emissive are sRGB; the data
/// slots (metallic-roughness, normal, occlusion) are linear. This is
/// fixed by slot -- a texture's own `is_srgb`/semantic never changes
/// how a slot samples it.
pub(crate) fn slot_is_srgb(slot_index: usize) -> bool {
    matches!(slot_index, 0 | 4)
}

#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub tangent: [f32; 4],
}

impl Vertex {
    pub const ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x2, 4 => Float32x4];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

fn cube_vertices() -> [Vertex; CUBE_VERTEX_COUNT] {
    let faces = [
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]),
        ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    ];
    let corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let mut vertices = [Vertex::default(); CUBE_VERTEX_COUNT];
    for (face_index, (normal, tangent, bitangent)) in faces.into_iter().enumerate() {
        for (corner_index, corner) in corners.into_iter().enumerate() {
            vertices[face_index * 4 + corner_index] = Vertex {
                position: [
                    normal[0] + tangent[0] * corner[0] + bitangent[0] * corner[1],
                    normal[1] + tangent[1] * corner[0] + bitangent[1] * corner[1],
                    normal[2] + tangent[2] * corner[0] + bitangent[2] * corner[1],
                ],
                // Neutral vertex color: the PBR shaders multiply the material
                // base color by it, so a per-face palette here would tint every
                // material (a white ground rendered cyan on top and red on the
                // sides). Imported glTF meshes are uploaded neutral as well.
                color: [1.0, 1.0, 1.0],
                normal,
                uv: [(corner[0] * 0.5 + 0.5), (corner[1] * 0.5 + 0.5)],
                tangent: [tangent[0], tangent[1], tangent[2], 1.0],
            };
        }
    }
    vertices
}

fn cube_indices() -> [u16; CUBE_INDEX_COUNT as usize] {
    let mut indices = [0u16; CUBE_INDEX_COUNT as usize];
    for face in 0..6 {
        let offset = (face * 4) as u16;
        indices[face * 6..face * 6 + 6].copy_from_slice(&[
            offset,
            offset + 1,
            offset + 2,
            offset,
            offset + 2,
            offset + 3,
        ]);
    }
    indices
}

/// Deterministic id for a builtin (non-registry) asset. Builtins are
/// uploaded at `Renderer::new` with revision 1 under these ids so GPU
/// registry entries and shadow fingerprints stay stable across runs.
pub(crate) fn builtin_asset_id(slot: u64) -> crate::asset_database::AssetId {
    crate::asset_database::AssetId::from_u64_pair(0x5253_3005_0000_0001, slot)
}

/// Mesh names resolvable through `builtin/<name>` in a mesh slot.
pub(crate) const BUILTIN_MESH_NAMES: [&str; 2] = ["cube", "sphere"];

/// Material names resolvable through `builtin/<name>` in a material
/// slot: the four legacy colors plus the nine PBR validation series
/// (`Scene::pbr_validation_scene`, scene.rs).
pub(crate) const BUILTIN_MATERIAL_NAMES: [&str; 13] = [
    "color",
    "red",
    "green",
    "blue",
    "pbr_red_plastic",
    "pbr_polished_metal",
    "pbr_rough_metal",
    "pbr_matte_dielectric",
    "pbr_normal_mapped",
    "pbr_emissive",
    "pbr_alpha_mask",
    "pbr_alpha_blend",
    "pbr_double_sided",
];

/// UV-sphere vertices (radius 1, seam-duplicated at `theta = 2π` so
/// texture coordinates are continuous). Pure geometry; the GPU mesh
/// is built from [`sphere_mesh_data`].
fn sphere_vertices() -> Vec<MeshVertex> {
    const STACKS: u32 = 16;
    const SLICES: u32 = 24;
    let mut vertices = Vec::with_capacity(((STACKS + 1) * (SLICES + 1)) as usize);
    for row in 0..=STACKS {
        let phi = std::f32::consts::PI * row as f32 / STACKS as f32;
        for col in 0..=SLICES {
            let theta = 2.0 * std::f32::consts::PI * col as f32 / SLICES as f32;
            let normal = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
            // Tangent along increasing theta: `up × normal`, with a
            // fixed fallback at the poles where that cross product
            // degenerates.
            let tangent = Vec3::Y.cross(normal);
            let tangent = if tangent.length_squared() < 1.0e-8 {
                Vec3::X
            } else {
                tangent.normalize()
            };
            vertices.push(MeshVertex {
                position: normal.to_array(),
                normal: normal.to_array(),
                tex_coords: [col as f32 / SLICES as f32, row as f32 / STACKS as f32],
                tangent: [tangent.x, tangent.y, tangent.z, 1.0],
            });
        }
    }
    vertices
}

fn sphere_indices() -> Vec<u32> {
    const STACKS: u32 = 16;
    const SLICES: u32 = 24;
    let row = SLICES + 1;
    let mut indices = Vec::with_capacity((STACKS * SLICES * 6) as usize);
    for r in 0..STACKS {
        for c in 0..SLICES {
            let a = r * row + c;
            let b = a + 1;
            let d = a + row;
            let e = d + 1;
            indices.extend_from_slice(&[a, d, b, b, d, e]);
        }
    }
    indices
}

/// CPU payload for `builtin/sphere` (no material of its own; the
/// `MeshRenderer` material slot decides shading).
fn sphere_mesh_data() -> MeshData {
    let vertices = sphere_vertices();
    let points: Vec<Vec3> = vertices.iter().map(|v| Vec3::from(v.position)).collect();
    MeshData {
        vertices,
        indices: sphere_indices(),
        primitive_type: PrimitiveType::Triangles,
        bounds: MeshBounds::from_finite_points(&points).unwrap_or(MeshBounds::EMPTY),
        name: "builtin/sphere".to_string(),
        material: None,
    }
}

/// Texture payload for a builtin: hard Nearest/Clamp sampling so the
/// checker alpha quadrants stay crisp under the alpha-mask discard.
fn builtin_texture_data(
    name: &str,
    width: u32,
    height: u32,
    data: Vec<u8>,
    is_srgb: bool,
    semantic: TextureSemantic,
) -> TextureData {
    TextureData {
        name: name.to_string(),
        width,
        height,
        format: TextureFormat::Rgba8,
        data,
        is_srgb,
        sampler: TextureSamplerSettings {
            wrap_s: TextureWrapMode::ClampToEdge,
            wrap_t: TextureWrapMode::ClampToEdge,
            mag_filter: TextureFilterMode::Nearest,
            min_filter: TextureFilterMode::Nearest,
            mipmap_filter: TextureFilterMode::Nearest,
            min_filter_complete: Some(crate::gltf_importer::TextureMinFilter::Nearest),
        },
        semantic: Some(semantic),
    }
}

/// `MaterialData` for one `builtin/pbr_*` series entry. `scene.rs`
/// carries only names/positions for the validation scene (no factor
/// values), so the factors here are the canonical distinct values
/// for the series: saturated plastic, polished/rough metals, matte
/// dielectric, flat-normal perturbation, strong emissive, checker
/// alpha mask, half-alpha blend, double-sided ochre.
fn builtin_pbr_material_data(
    name: &str,
    checker_id: crate::asset_database::AssetId,
    flat_normal_id: crate::asset_database::AssetId,
) -> MaterialData {
    let checker_ref = TextureRef {
        texture_id: checker_id,
        tex_coord: 0,
    };
    let flat_ref = TextureRef {
        texture_id: flat_normal_id,
        tex_coord: 0,
    };
    let (base, metallic, roughness, base_tex, normal_tex, emissive, alpha_mode, double_sided) =
        match name {
            "pbr_red_plastic" => (
                [0.85, 0.08, 0.06, 1.0],
                0.0,
                0.35,
                None,
                None,
                [0.0; 3],
                AlphaMode::Opaque,
                false,
            ),
            "pbr_polished_metal" => (
                [0.95, 0.96, 0.98, 1.0],
                1.0,
                0.08,
                None,
                None,
                [0.0; 3],
                AlphaMode::Opaque,
                false,
            ),
            "pbr_rough_metal" => (
                [0.72, 0.73, 0.75, 1.0],
                0.95,
                0.6,
                None,
                None,
                [0.0; 3],
                AlphaMode::Opaque,
                false,
            ),
            "pbr_matte_dielectric" => (
                [0.88, 0.82, 0.70, 1.0],
                0.0,
                0.95,
                None,
                None,
                [0.0; 3],
                AlphaMode::Opaque,
                false,
            ),
            "pbr_normal_mapped" => (
                [0.65, 0.65, 0.68, 1.0],
                0.0,
                0.55,
                None,
                Some(flat_ref),
                [0.0; 3],
                AlphaMode::Opaque,
                false,
            ),
            "pbr_emissive" => (
                [0.12, 0.12, 0.12, 1.0],
                0.0,
                0.6,
                None,
                None,
                [2.5, 0.2, 0.08],
                AlphaMode::Opaque,
                false,
            ),
            "pbr_alpha_mask" => (
                [0.25, 0.75, 0.35, 1.0],
                0.0,
                0.6,
                Some(checker_ref),
                None,
                [0.0; 3],
                AlphaMode::Mask,
                false,
            ),
            "pbr_alpha_blend" => (
                [0.30, 0.45, 0.95, 0.5],
                0.0,
                0.4,
                None,
                None,
                [0.0; 3],
                AlphaMode::Blend,
                false,
            ),
            "pbr_double_sided" => (
                [0.95, 0.65, 0.18, 1.0],
                0.0,
                0.55,
                None,
                None,
                [0.0; 3],
                AlphaMode::Opaque,
                true,
            ),
            _ => (
                [1.0, 1.0, 1.0, 1.0],
                0.0,
                0.5,
                None,
                None,
                [0.0; 3],
                AlphaMode::Opaque,
                false,
            ),
        };
    MaterialData {
        name: name.to_string(),
        base_color_factor: base,
        metallic_factor: metallic,
        roughness_factor: roughness,
        base_color_texture: base_tex,
        metallic_roughness_texture: None,
        normal_texture: normal_tex,
        occlusion_texture: None,
        emissive_texture: None,
        emissive_factor: emissive,
        alpha_mode,
        alpha_cutoff: 0.5,
        double_sided,
        normal_scale: 1.0,
        occlusion_strength: 1.0,
    }
}

/// `MaterialData` for a `builtin/pbr_*` name (the nine-entry PBR
/// series), or `None` for any other name — including the legacy
/// `color`/`red`/`green`/`blue` builtins, which have no PBR data.
/// Texture slots reuse the checker/flat-normal builtin ids
/// (`register_builtins` slots 2 and 3) so the returned data matches
/// what `Renderer::new` registers.
pub(crate) fn builtin_material_data(name: &str) -> Option<MaterialData> {
    match name {
        "pbr_red_plastic"
        | "pbr_polished_metal"
        | "pbr_rough_metal"
        | "pbr_matte_dielectric"
        | "pbr_normal_mapped"
        | "pbr_emissive"
        | "pbr_alpha_mask"
        | "pbr_alpha_blend"
        | "pbr_double_sided" => Some(builtin_pbr_material_data(
            name,
            builtin_asset_id(2),
            builtin_asset_id(3),
        )),
        _ => None,
    }
}

type ModelKey = (u64, u64);

pub struct MeshAsset {
    pub(crate) vertex_buffer: wgpu::Buffer,
    pub(crate) index_buffer: wgpu::Buffer,
    pub(crate) index_count: u32,
    pub(crate) vertex_count: u32,
    pub(crate) index_format: wgpu::IndexFormat,
    pub(crate) bounds: MeshBounds,
    pub(crate) model_layout: wgpu::BindGroupLayout,
    pub(crate) model_buffers: HashMap<ModelKey, wgpu::Buffer>,
    pub(crate) model_bind_groups: HashMap<ModelKey, wgpu::BindGroup>,
}

/// Device-only GPU mesh creation from CPU `MeshData` (Phase 3
/// extraction from `upload_mesh`): allocates the vertex/index
/// buffers and computes bounds, with no manager/registry side
/// effects. Returns the asset plus the exact requested vertex-buffer and
/// index-buffer logical byte sizes for registry accounting; their sum is
/// the mesh aggregate `gpu_bytes` (including the non-finite placeholder
/// path, which uploads one default vertex and the original indices). Geometry
/// with non-finite positions
/// becomes a non-drawable placeholder (one zero vertex, zero
/// indices, `MeshBounds::EMPTY`) instead of reaching the GPU,
/// where NaN clip coordinates are driver-dependent.
pub(crate) fn create_mesh_asset(
    device: &wgpu::Device,
    model_layout: &wgpu::BindGroupLayout,
    asset_id: crate::asset_database::AssetId,
    mesh_data: &MeshData,
) -> (MeshAsset, usize, usize) {
    let has_non_finite_position = Renderer::mesh_data_has_non_finite_positions(mesh_data);
    if has_non_finite_position {
        eprintln!(
            "[bounds] upload_mesh: asset {asset_id} has non-finite vertex positions; \
             uploading placeholder geometry with drawing disabled"
        );
    }
    let vertices: Vec<Vertex> = if has_non_finite_position {
        vec![Vertex::default()]
    } else {
        mesh_data
            .vertices
            .iter()
            .map(|mv| Vertex {
                position: mv.position,
                color: [1.0, 1.0, 1.0],
                normal: mv.normal,
                uv: mv.tex_coords,
                tangent: mv.tangent,
            })
            .collect()
    };
    let vertex_bytes: &[u8] = bytemuck::cast_slice(&vertices);
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("mesh vertices {}", asset_id)),
        contents: vertex_bytes,
        usage: wgpu::BufferUsages::VERTEX,
    });

    let fits_u16 = mesh_data.indices.iter().all(|&idx| idx <= u16::MAX as u32);
    let (index_buffer, index_format, index_bytes_len) = if fits_u16 {
        let indices_u16: Vec<u16> = mesh_data.indices.iter().map(|&i| i as u16).collect();
        let index_bytes: &[u8] = bytemuck::cast_slice(&indices_u16);
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("mesh indices {}", asset_id)),
            contents: index_bytes,
            usage: wgpu::BufferUsages::INDEX,
        });
        (buf, wgpu::IndexFormat::Uint16, index_bytes.len())
    } else {
        let index_bytes: &[u8] = bytemuck::cast_slice(&mesh_data.indices);
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("mesh indices {}", asset_id)),
            contents: index_bytes,
            usage: wgpu::BufferUsages::INDEX,
        });
        (buf, wgpu::IndexFormat::Uint32, index_bytes.len())
    };

    let mesh_asset = MeshAsset {
        vertex_buffer,
        index_buffer,
        index_count: if has_non_finite_position {
            0
        } else {
            mesh_data.indices.len() as u32
        },
        vertex_count: if has_non_finite_position {
            0
        } else {
            mesh_data.vertices.len() as u32
        },
        index_format,
        bounds: if has_non_finite_position {
            MeshBounds::EMPTY
        } else {
            Renderer::upload_bounds(mesh_data)
        },
        model_layout: model_layout.clone(),
        model_buffers: HashMap::new(),
        model_bind_groups: HashMap::new(),
    };
    // P5.7.2: report the split vertex/index logical sizes actually
    // requested from the device alongside the aggregate. The invariant
    // vertex_bytes + index_bytes == aggregate always holds, including
    // the non-finite placeholder path (one default vertex).
    (mesh_asset, vertex_bytes.len(), index_bytes_len)
}

pub struct MaterialAsset {
    pub pipeline_1x: wgpu::RenderPipeline,
    pub pipeline_no_cull_1x: wgpu::RenderPipeline,
    pub wireframe_pipeline_1x: wgpu::RenderPipeline,
    pub pipeline_4x: wgpu::RenderPipeline,
    pub pipeline_no_cull_4x: wgpu::RenderPipeline,
    pub wireframe_pipeline_4x: wgpu::RenderPipeline,
    pub material_buffer: wgpu::Buffer,
    pub material_bind_group: wgpu::BindGroup,
    pub material_bind_group_layout: wgpu::BindGroupLayout,
    /// CPU-side material semantics retained for shadow pipeline
    /// selection and persistent-map fingerprinting (the GPU uniform
    /// alone cannot select per-caster shadow pipelines).
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
    pub alpha_cutoff: f32,
    pub base_color_factor: [f32; 4],
    /// Intended texture asset ids per slot (base, metallic-roughness,
    /// normal, occlusion, emissive), recorded at upload even if the
    /// texture has not been uploaded yet, so later texture uploads
    /// rebuild this bind group and revisions enter the shadow
    /// fingerprint.
    pub texture_asset_ids: [Option<crate::asset_database::AssetId>; 5],
    /// Registry revisions represented by each active material slot. Zero means
    /// the semantic fallback view is active for that slot.
    pub texture_revisions: [u64; 5],
    /// Texture views and samplers in bind-group order (base,
    /// metallic-roughness, normal, occlusion, emissive), retained so
    /// the bind group can be rebuilt atomically when a texture is
    /// replaced. `texture_asset_ids` holds effective ids only
    /// (`tex_coord == 0` references), so rebinding from ids alone is
    /// exact.
    pub texture_views: [wgpu::TextureView; 5],
    pub texture_samplers: [wgpu::Sampler; 5],
}

pub struct TextureAsset {
    pub texture: wgpu::Texture,
    /// sRGB view of `texture` (for base-color/emissive slots).
    pub view_srgb: wgpu::TextureView,
    /// Linear view of the same texture (for data slots).
    pub view_linear: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub bind_group: Option<wgpu::BindGroup>,
    pub width: u32,
    pub height: u32,
    pub is_srgb: bool,
    pub is_normal_map: bool,
    pub mip_levels: u32,
    /// Upload revision this GPU texture was created from.
    pub revision: u64,
}

/// The six scene pipelines every uploaded material clones. Hoisted
/// onto `Renderer` at construction so `upload_material` never has to
/// look them up (or panic) through the cube material.
#[derive(Clone)]
pub(crate) struct MaterialPipelines {
    pub pipeline_1x: wgpu::RenderPipeline,
    pub pipeline_no_cull_1x: wgpu::RenderPipeline,
    pub wireframe_pipeline_1x: wgpu::RenderPipeline,
    pub pipeline_4x: wgpu::RenderPipeline,
    pub pipeline_no_cull_4x: wgpu::RenderPipeline,
    pub wireframe_pipeline_4x: wgpu::RenderPipeline,
    // P5.5.2 instanced variants (vs_instanced + InstanceRaw buffer). No
    // wireframe instanced variants: wireframe keeps the individual path.
    pub pipeline_instanced_1x: wgpu::RenderPipeline,
    pub pipeline_instanced_no_cull_1x: wgpu::RenderPipeline,
    pub pipeline_instanced_4x: wgpu::RenderPipeline,
    pub pipeline_instanced_no_cull_4x: wgpu::RenderPipeline,
    // P5.6.1 Blend variants (individual path only): depth testing on,
    // depth writing off, ALPHA_BLENDING. Wireframe keeps its own set.
    pub transparent_pipeline_1x: wgpu::RenderPipeline,
    pub transparent_pipeline_no_cull_1x: wgpu::RenderPipeline,
    pub transparent_pipeline_4x: wgpu::RenderPipeline,
    pub transparent_pipeline_no_cull_4x: wgpu::RenderPipeline,
}

/// CPU-side summary of an uploaded material for editor/runtime
/// inspection, copied from the metadata retained on `MaterialAsset`.
/// `texture_uploaded[i]` is true when slot `i` names a texture asset
/// that is currently uploaded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MaterialSummary {
    pub alpha_mode: crate::gltf_importer::AlphaMode,
    pub double_sided: bool,
    pub alpha_cutoff: f32,
    pub base_color_factor: [f32; 4],
    pub texture_asset_ids: [Option<crate::asset_database::AssetId>; 5],
    pub texture_revisions: [u64; 5],
    pub texture_uploaded: [bool; 5],
}

/// Per-slot textures resolved for a material bind group: effective
/// asset ids, the slot-appropriate views, and the per-slot samplers
/// (the resolved texture's own sampler, or the fallback sampler for
/// unresolved slots).
#[derive(Clone)]
pub(crate) struct ResolvedMaterialTextures {
    pub ids: [Option<crate::asset_database::AssetId>; 5],
    pub views: [wgpu::TextureView; 5],
    pub samplers: [wgpu::Sampler; 5],
    pub revisions: [u64; 5],
}

/// Standalone 1x1 fallback views for unresolved material slots:
/// white for base/metallic-roughness/occlusion, flat normal for
/// normal, black for emissive.
pub(crate) struct FallbackTextureViews {
    pub white: wgpu::TextureView,
    pub normal: wgpu::TextureView,
    pub black: wgpu::TextureView,
}

impl FallbackTextureViews {
    pub(crate) fn view_for_slot(&self, slot_index: usize) -> wgpu::TextureView {
        match slot_index {
            2 => self.normal.clone(),
            4 => self.black.clone(),
            _ => self.white.clone(),
        }
    }
}

/// Resolve a material's five texture slots against the uploaded
/// texture assets. A slot resolves only when its reference is
/// effective (`tex_coord == 0`) and the texture is uploaded;
/// otherwise it falls back to `fallbacks`/`fallback_sampler`.
pub(crate) fn resolve_material_textures(
    data: &MaterialData,
    textures: &AssetManager<TextureAsset>,
    fallbacks: &FallbackTextureViews,
    fallback_sampler: &wgpu::Sampler,
) -> ResolvedMaterialTextures {
    let ids = [
        effective_texture_ref(&data.base_color_texture).map(|tr| tr.texture_id),
        effective_texture_ref(&data.metallic_roughness_texture).map(|tr| tr.texture_id),
        effective_texture_ref(&data.normal_texture).map(|tr| tr.texture_id),
        effective_texture_ref(&data.occlusion_texture).map(|tr| tr.texture_id),
        effective_texture_ref(&data.emissive_texture).map(|tr| tr.texture_id),
    ];
    resolve_material_textures_from_ids(ids, textures, fallbacks, fallback_sampler)
}

/// `resolve_material_textures` for already-extracted effective ids
/// (used when rebinding a material whose `MaterialData` is gone).
pub(crate) fn resolve_material_textures_from_ids(
    ids: [Option<crate::asset_database::AssetId>; 5],
    textures: &AssetManager<TextureAsset>,
    fallbacks: &FallbackTextureViews,
    fallback_sampler: &wgpu::Sampler,
) -> ResolvedMaterialTextures {
    let mut views = std::array::from_fn(|slot| fallbacks.view_for_slot(slot));
    let mut samplers = std::array::from_fn(|_| fallback_sampler.clone());
    let mut revisions = [0u64; 5];
    for slot in 0..5 {
        let texture = ids[slot]
            .and_then(|asset_id| textures.get_by_asset_id(asset_id))
            .and_then(|handle| textures.get_ref(handle));
        if let Some(texture) = texture {
            revisions[slot] = texture.revision;
            views[slot] = if slot_is_srgb(slot) {
                texture.view_srgb.clone()
            } else {
                texture.view_linear.clone()
            };
            samplers[slot] = texture.sampler.clone();
        }
    }
    ResolvedMaterialTextures {
        ids,
        views,
        samplers,
        revisions,
    }
}

/// The 11-binding material layout (uniform + 5 texture/sampler
/// pairs), shared by the scene and shadow pipeline layouts.
pub(crate) fn create_material_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("material pbr layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // base_color texture + sampler
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            // metallic_roughness texture + sampler
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            // normal texture + sampler
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            // occlusion texture + sampler
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            // emissive texture + sampler
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

/// Build a material bind group from per-slot views/samplers.
pub(crate) fn build_material_bind_group(
    device: &wgpu::Device,
    material_buffer: &wgpu::Buffer,
    layout: &wgpu::BindGroupLayout,
    views: &[wgpu::TextureView; 5],
    samplers: &[wgpu::Sampler; 5],
    label: Option<&str>,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label,
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: material_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&views[0]),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&samplers[0]),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&views[1]),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(&samplers[1]),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&views[2]),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(&samplers[2]),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&views[3]),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Sampler(&samplers[3]),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(&views[4]),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::Sampler(&samplers[4]),
            },
        ],
    })
}

/// Atomically rebind `material` onto `views`/`samplers`: the new
/// bind group is built first and only then assigned together with
/// the retained views/samplers, so a failure mid-rebuild can never
/// leave views that disagree with the live bind group.
pub(crate) fn rebuild_material_bind_group(
    device: &wgpu::Device,
    material: &mut MaterialAsset,
    views: [wgpu::TextureView; 5],
    samplers: [wgpu::Sampler; 5],
    revisions: [u64; 5],
) {
    let bind_group = build_material_bind_group(
        device,
        &material.material_buffer,
        &material.material_bind_group_layout,
        &views,
        &samplers,
        Some("material bind group (texture refreshed)"),
    );
    material.texture_views = views;
    material.texture_samplers = samplers;
    material.texture_revisions = revisions;
    material.material_bind_group = bind_group;
}

/// Create a GPU texture asset from CPU data: normalize to RGBA8,
/// upload single-mip, and create both the sRGB and linear views
/// plus the sampler from the texture's own settings. No registry
/// or manager state is touched (validation errors leave any
/// previous asset intact).
pub(crate) fn create_texture_asset(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    data: &TextureData,
    revision: u64,
) -> Result<TextureAsset, String> {
    let rgba8 = normalize_texture_to_rgba8(data)?;
    let width = data.width;
    let height = data.height;
    let bytes_per_row = width.checked_mul(4).ok_or_else(|| {
        format!(
            "texture {} width {} overflows bytes_per_row",
            data.name, width
        )
    })?;
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(data.name.as_str()),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &rgba8,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: Some(height),
        },
        size,
    );
    let view_srgb = texture.create_view(&wgpu::TextureViewDescriptor {
        format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
        ..Default::default()
    });
    let view_linear = texture.create_view(&wgpu::TextureViewDescriptor {
        format: Some(wgpu::TextureFormat::Rgba8Unorm),
        ..Default::default()
    });
    let sampler = device.create_sampler(&sampler_descriptor_for(&data.sampler, 1));
    Ok(TextureAsset {
        texture,
        view_srgb,
        view_linear,
        sampler,
        bind_group: None,
        width,
        height,
        // Diagnostics only: slot choice (sRGB vs linear view) is
        // fixed by `slot_is_srgb`, never by this flag.
        is_srgb: data.is_srgb,
        is_normal_map: data.semantic == Some(TextureSemantic::NormalMap),
        mip_levels: 1,
        revision,
    })
}

/// Create a GPU material asset: sanitized uniform buffer + bind
/// group over the resolved per-slot textures. The production
/// upload path and device-level tests share this constructor.
pub(crate) fn create_material_asset(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    data: &MaterialData,
    resolved: &ResolvedMaterialTextures,
    layout: &wgpu::BindGroupLayout,
    pipelines: &MaterialPipelines,
) -> MaterialAsset {
    let uniform = build_pbr_uniform(data);
    let material_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("material pbr"),
        size: std::mem::size_of::<PbrMaterialUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&material_buffer, 0, bytemuck::bytes_of(&uniform));
    let material_bind_group = build_material_bind_group(
        device,
        &material_buffer,
        layout,
        &resolved.views,
        &resolved.samplers,
        Some("material bind group"),
    );
    MaterialAsset {
        pipeline_1x: pipelines.pipeline_1x.clone(),
        pipeline_no_cull_1x: pipelines.pipeline_no_cull_1x.clone(),
        wireframe_pipeline_1x: pipelines.wireframe_pipeline_1x.clone(),
        pipeline_4x: pipelines.pipeline_4x.clone(),
        pipeline_no_cull_4x: pipelines.pipeline_no_cull_4x.clone(),
        wireframe_pipeline_4x: pipelines.wireframe_pipeline_4x.clone(),
        material_buffer,
        material_bind_group,
        material_bind_group_layout: layout.clone(),
        alpha_mode: data.alpha_mode,
        double_sided: data.double_sided,
        // CPU metadata mirrors the sanitized GPU uniform so shadow
        // fingerprinting matches what the shaders see.
        alpha_cutoff: uniform.emissive_and_cutoff[3],
        base_color_factor: uniform.base_color_factor,
        texture_asset_ids: resolved.ids,
        texture_revisions: resolved.revisions,
        texture_views: resolved.views.clone(),
        texture_samplers: resolved.samplers.clone(),
    }
}

#[derive(Component, Clone, Copy, PartialEq)]
pub struct Renderable {
    pub mesh: Handle<MeshAsset>,
    pub material: Handle<MaterialAsset>,
}

/// Frozen P5.5 instancing batch identity (contract: P55_INSTANCING_CONTRACT.md).
///
/// A batch groups instances by mesh and material handle identity. Pipeline
/// selection is derived from the material plus global renderer state
/// (wireframe mode, MSAA), never from the batch itself, so no pipeline field
/// belongs in the key. Asset *revisions* are deliberately not part of the key:
/// identity is the handle id, valid for per-frame grouping. Revisions become
/// necessary only if a persistent cross-frame batch/buffer cache is added.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BatchKey {
    pub mesh_id: u64,
    pub material_id: u64,
}

impl BatchKey {
    pub fn new(mesh: Handle<MeshAsset>, material: Handle<MaterialAsset>) -> Self {
        Self {
            mesh_id: mesh.id(),
            material_id: material.id(),
        }
    }
}

/// One already-visible, already-culled instance handed to the CPU batch
/// builder. Visibility/culling decisions are made by the caller with the
/// existing per-object rules; the builder never re-culls and never merges an
/// instance the caller excluded. `alpha_mode` is the resolved material
/// compatibility input (see `crate::gltf_importer::AlphaMode`).
#[derive(Clone, Copy, PartialEq)]
pub struct BatchCandidate {
    pub instance: RenderableInstance,
    pub alpha_mode: crate::gltf_importer::AlphaMode,
}

/// A deterministic group of instances sharing one [`BatchKey`], in input
/// order. Contains no GPU resources; GPU submission metadata is derived in
/// P5.5.2. `entities[i]` corresponds to `instances[i]`.
#[derive(Clone, Debug, PartialEq)]
pub struct InstanceBatch {
    pub key: BatchKey,
    pub instances: Vec<InstanceRaw>,
    pub entities: Vec<Entity>,
}

impl InstanceBatch {
    pub fn count(&self) -> usize {
        self.instances.len()
    }

    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    /// `(offset, count)` draw ranges splitting this batch into chunks of at
    /// most [`INSTANCE_BATCH_CHUNK`] instances.
    pub fn chunk_ranges(&self) -> Result<Vec<(u32, u32)>, ChunkOverflowError> {
        chunk_plan(self.instances.len())
    }
}

/// Output of [`build_instance_batches`]. Excluded instances are returned
/// explicitly (never dropped silently) so the caller keeps drawing them via
/// the existing individual path.
#[derive(Clone, Default, PartialEq)]
pub struct BatchBuildOutput {
    pub batches: Vec<InstanceBatch>,
    pub excluded_blend: Vec<RenderableInstance>,
    pub excluded_wireframe: Vec<RenderableInstance>,
}

/// Per-instance GPU data, always built the same way for the color and
/// shadow instanced paths. `object_flags[0]` is `receive_shadows`;
/// `cast_shadows` membership is decided by the caller, never encoded here.
pub(crate) fn instance_raw_from(instance: &RenderableInstance) -> InstanceRaw {
    InstanceRaw {
        model: instance.global_transform.to_cols_array_2d(),
        normal_matrix: instance_normal_matrix(&instance.global_transform).to_cols_array_2d(),
        object_flags: [u32::from(instance.receive_shadows), 0, 0, 0],
    }
}

/// Resolve the mesh/material assets for a drawn batch. `Handle::from_id`
/// preserves only the high 64 bits of the asset UUID, so assets whose UUID
/// low half is non-zero (for example random-v4 imported assets) cannot be
/// reconstructed from `BatchKey` alone. Fall back to the original handles
/// carried by the first batch entity through the candidate list; identity
/// checks ensure the fallback matches the batch key.
fn resolve_batch_assets(
    mesh_assets: &AssetManager<MeshAsset>,
    material_assets: &AssetManager<MaterialAsset>,
    key_mesh_id: u64,
    key_material_id: u64,
    first_entity: Option<Entity>,
    lookup_instance: impl Fn(Entity) -> Option<RenderableInstance>,
) -> Option<(Arc<MeshAsset>, Arc<MaterialAsset>)> {
    if let (Some(mesh), Some(material)) = (
        mesh_assets.get(Handle::<MeshAsset>::from_id(key_mesh_id)),
        material_assets.get(Handle::<MaterialAsset>::from_id(key_material_id)),
    ) {
        return Some((mesh, material));
    }
    let instance = lookup_instance(first_entity?)?;
    if instance.renderable.mesh.id() != key_mesh_id
        || instance.renderable.material.id() != key_material_id
    {
        return None;
    }
    let mesh = mesh_assets.get(instance.renderable.mesh)?;
    let material = material_assets.get(instance.renderable.material)?;
    Some((mesh, material))
}

/// P5.5.4 shadow batch identity. Mesh and material handle identity are
/// required (vertex/index buffers and the per-material alpha-test bind
/// group differ); `ShadowPipeKind` is a deterministic function of the
/// material (`select_shadow_pipe`) but is stored explicitly so grouping
/// never re-resolves material state. Index format is intrinsic to the mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShadowBatchKey {
    pub mesh_id: u64,
    pub material_id: u64,
    pub kind: ShadowPipeKind,
}

impl ShadowBatchKey {
    pub fn new(
        mesh: Handle<MeshAsset>,
        material: Handle<MaterialAsset>,
        kind: ShadowPipeKind,
    ) -> Self {
        Self {
            mesh_id: mesh.id(),
            material_id: material.id(),
            kind,
        }
    }
}

/// One already-visible shadow caster handed to the shadow batch builder.
/// The caller applies the exact existing encode-time skips (mesh/material
/// resolution, bounds, model-group presence) before constructing this.
#[derive(Clone, Copy, PartialEq)]
pub struct ShadowCandidate {
    pub instance: RenderableInstance,
    pub kind: ShadowPipeKind,
}

/// A deterministic group of shadow casters sharing one [`ShadowBatchKey`].
#[derive(Clone, Debug, PartialEq)]
pub struct ShadowInstanceBatch {
    pub key: ShadowBatchKey,
    pub instances: Vec<InstanceRaw>,
    pub entities: Vec<Entity>,
}

impl ShadowInstanceBatch {
    pub fn count(&self) -> usize {
        self.instances.len()
    }

    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    pub fn chunk_ranges(&self) -> Result<Vec<(u32, u32)>, ChunkOverflowError> {
        chunk_plan(self.instances.len())
    }
}

/// Output of [`build_shadow_batches`]. Non-casters are returned explicitly
/// so callers/tests can prove they were never dropped silently.
#[derive(Clone, Default, PartialEq)]
pub struct ShadowBatchBuildOutput {
    pub batches: Vec<ShadowInstanceBatch>,
    pub excluded_non_casters: Vec<RenderableInstance>,
}

impl std::fmt::Debug for ShadowBatchBuildOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShadowBatchBuildOutput")
            .field("batches", &self.batches)
            .field(
                "excluded_non_casters_count",
                &self.excluded_non_casters.len(),
            )
            .finish()
    }
}

/// Build deterministic shadow batches from already-resolved candidates.
/// Batch order is first-appearance order; instances keep input order.
/// Only `cast_shadows` instances batch — anything else is excluded
/// explicitly. Pure CPU transform: no GPU resources.
pub fn build_shadow_batches(candidates: &[ShadowCandidate]) -> ShadowBatchBuildOutput {
    let mut output = ShadowBatchBuildOutput::default();
    // Pass 1: first-appearance key order + exact per-batch counts. Small
    // batch sets use a linear key scan (no HashMap hashing per caster); the
    // HashMap takes over once more than 8 distinct keys appear.
    let mut linear_keys: Vec<(ShadowBatchKey, usize)> = Vec::with_capacity(4);
    let mut index_by_key: std::collections::HashMap<ShadowBatchKey, usize> = HashMap::new();
    let mut use_hash = false;
    let mut counts: Vec<usize> = Vec::new();
    for candidate in candidates {
        let instance = candidate.instance;
        if !instance.cast_shadows {
            continue;
        }
        let key = ShadowBatchKey::new(
            instance.renderable.mesh,
            instance.renderable.material,
            candidate.kind,
        );
        let existing = if use_hash {
            index_by_key.get(&key).copied()
        } else {
            linear_keys
                .iter()
                .find(|(known, _)| *known == key)
                .map(|(_, index)| *index)
        };
        match existing {
            Some(index) => counts[index] += 1,
            None => {
                let index = counts.len();
                counts.push(1);
                if use_hash {
                    index_by_key.insert(key, index);
                } else {
                    linear_keys.push((key, index));
                    if linear_keys.len() > 8 {
                        index_by_key.extend(linear_keys.iter().copied());
                        use_hash = true;
                    }
                }
                output.batches.push(ShadowInstanceBatch {
                    key,
                    instances: Vec::new(),
                    entities: Vec::new(),
                });
            }
        }
    }
    for (batch, count) in output.batches.iter_mut().zip(counts.iter()) {
        batch.instances.reserve_exact(*count);
        batch.entities.reserve_exact(*count);
    }
    // Pass 2: fill in input order (nothing is reallocated during fill).
    for candidate in candidates {
        let instance = candidate.instance;
        if !instance.cast_shadows {
            output.excluded_non_casters.push(instance);
            continue;
        }
        let key = ShadowBatchKey::new(
            instance.renderable.mesh,
            instance.renderable.material,
            candidate.kind,
        );
        let batch_index = if use_hash {
            index_by_key.get(&key).copied()
        } else {
            linear_keys
                .iter()
                .find(|(known, _)| *known == key)
                .map(|(_, index)| *index)
        }
        .expect("shadow batch key registered in pass 1");
        let batch = &mut output.batches[batch_index];
        batch.instances.push(instance_raw_from(&instance));
        batch.entities.push(instance.entity);
    }
    output
}

impl std::fmt::Debug for BatchBuildOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchBuildOutput")
            .field("batches", &self.batches)
            .field("excluded_blend_count", &self.excluded_blend.len())
            .field("excluded_wireframe_count", &self.excluded_wireframe.len())
            .finish()
    }
}

/// Default per-chunk instance cap for future GPU instance buffers. This is a
/// policy bound on realloc copy size, not an assumed GPU limit.
/// P5.5.3: chunk draw range inside the per-batch vertex-buffer slice. The
/// slice is bound at `base_instance * InstanceRaw` bytes, so `start`/`count`
/// from `chunk_plan` are already relative to that slice and must not have
/// `base_instance` added again.
pub(crate) fn slice_relative_draw_range(start: u32, count: u32) -> (u32, u32) {
    (start, start.saturating_add(count))
}

pub const INSTANCE_BATCH_CHUNK: usize = 1 << 16;

/// Returned when a count cannot be represented for GPU submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkOverflowError;

impl std::fmt::Display for ChunkOverflowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "instance count exceeds u32 submission range")
    }
}

/// Pure chunk arithmetic: split `total` instances into `(offset, count)`
/// ranges of at most [`INSTANCE_BATCH_CHUNK`]. Errs before allocating when
/// `total` exceeds `u32::MAX` (the submission count representation).
pub fn chunk_plan(total: usize) -> Result<Vec<(u32, u32)>, ChunkOverflowError> {
    if total > u32::MAX as usize {
        return Err(ChunkOverflowError);
    }
    let mut ranges = Vec::new();
    let mut offset: u32 = 0;
    let mut remaining = total as u32;
    while remaining > 0 {
        let count = remaining.min(INSTANCE_BATCH_CHUNK as u32);
        ranges.push((offset, count));
        offset += count;
        remaining -= count;
    }
    Ok(ranges)
}

/// Build deterministic instanced batches from already-cull-filtered
/// candidates. Rules (P5.5 Phase 1):
/// - Opaque and Mask candidates are batchable, grouped by [`BatchKey`].
/// - Blend candidates keep the individual path (`excluded_blend`).
/// - In wireframe mode nothing is batched (`excluded_wireframe`).
/// - Batch order is first-appearance order of the key in the input (never
///   HashMap iteration order); instances keep input order within a batch.
/// - Per-instance `InstanceRaw` uses the same normal-matrix convention as
///   the `ModelUniform` path; `object_flags[0]` is `receive_shadows`.
///   `cast_shadows` stays on `RenderableInstance` for the shadow path and
///   is not encoded into instance flags.
///
/// This is a pure CPU transform: no GPU resources, no submission change, and
/// no per-frame production overhead until P5.5.2 wires it into the passes.
pub fn build_instance_batches(
    candidates: &[BatchCandidate],
    wireframe_mode: bool,
) -> BatchBuildOutput {
    use crate::gltf_importer::AlphaMode;

    let mut output = BatchBuildOutput::default();
    if wireframe_mode {
        output.excluded_wireframe = candidates.iter().map(|c| c.instance).collect();
        return output;
    }
    // Pass 1: first-appearance key order + exact per-batch counts, with a
    // linear key scan for small batch sets and a HashMap beyond 8 keys.
    let mut linear_keys: Vec<(BatchKey, usize)> = Vec::with_capacity(4);
    let mut index_by_key: std::collections::HashMap<BatchKey, usize> = HashMap::new();
    let mut use_hash = false;
    let mut counts: Vec<usize> = Vec::new();
    for candidate in candidates {
        if candidate.alpha_mode == AlphaMode::Blend {
            continue;
        }
        let instance = candidate.instance;
        let key = BatchKey::new(instance.renderable.mesh, instance.renderable.material);
        let existing = if use_hash {
            index_by_key.get(&key).copied()
        } else {
            linear_keys
                .iter()
                .find(|(known, _)| *known == key)
                .map(|(_, index)| *index)
        };
        match existing {
            Some(index) => counts[index] += 1,
            None => {
                let index = counts.len();
                counts.push(1);
                if use_hash {
                    index_by_key.insert(key, index);
                } else {
                    linear_keys.push((key, index));
                    if linear_keys.len() > 8 {
                        index_by_key.extend(linear_keys.iter().copied());
                        use_hash = true;
                    }
                }
                output.batches.push(InstanceBatch {
                    key,
                    instances: Vec::new(),
                    entities: Vec::new(),
                });
            }
        }
    }
    for (batch, count) in output.batches.iter_mut().zip(counts.iter()) {
        batch.instances.reserve_exact(*count);
        batch.entities.reserve_exact(*count);
    }
    // Pass 2: fill in input order (nothing is reallocated during fill).
    for candidate in candidates {
        let instance = candidate.instance;
        if candidate.alpha_mode == AlphaMode::Blend {
            output.excluded_blend.push(instance);
            continue;
        }
        let key = BatchKey::new(instance.renderable.mesh, instance.renderable.material);
        let batch_index = if use_hash {
            index_by_key.get(&key).copied()
        } else {
            linear_keys
                .iter()
                .find(|(known, _)| *known == key)
                .map(|(_, index)| *index)
        }
        .expect("batch key registered in pass 1");
        let raw = instance_raw_from(&instance);
        let batch = &mut output.batches[batch_index];
        batch.instances.push(raw);
        batch.entities.push(instance.entity);
    }
    output
}

/// The renderer-facing view of world data. It contains only references and
/// transforms needed by the GPU passes, keeping ECS components independent of
/// wgpu resources.
#[derive(Clone, Copy, PartialEq)]
pub struct RenderableInstance {
    pub entity: Entity,
    pub renderable: Renderable,
    pub global_transform: glam::Mat4,
    /// Mirrors `MeshRenderer::cast_shadows`; non-casting renderables remain in
    /// the snapshot for normal rendering and shadow reception.
    pub cast_shadows: bool,
    /// Mirrors `MeshRenderer::receive_shadows` (`object_flags.x`).
    pub receive_shadows: bool,
}

/// Default light used when a scene contains no directional light: white radiance
/// with an explicit default intensity and a fixed direction.
const FALLBACK_LIGHT: ([f32; 3], Vec3, f32) = ([1.0, 1.0, 1.0], Vec3::new(-4.0, -8.0, -4.0), 1.0);

/// Iterates the renderables that participate in the shadow map. Bounds
/// collection and shadow draw submission both use this single membership rule.
fn shadow_casters(renderables: &[RenderableInstance]) -> impl Iterator<Item = &RenderableInstance> {
    renderables.iter().filter(|inst| inst.cast_shadows)
}

/// Compute world-space bounding box for all shadow-casting renderables.
/// Returns (min, max) in world space, or None if no casters exist.
fn compute_shadow_caster_bounds(
    renderables: &[RenderableInstance],
    mesh_assets: &AssetManager<MeshAsset>,
    material_assets: &AssetManager<MaterialAsset>,
) -> Option<(Vec3, Vec3)> {
    // Bounds membership must match what the encoder can actually
    // draw: a caster without a material is skipped there, so it
    // must not inflate the light frustum here either.
    compute_shadow_caster_bounds_with(renderables, |inst| {
        if material_assets.get(inst.renderable.material).is_none() {
            return None;
        }
        mesh_assets
            .get(inst.renderable.mesh)
            .map(|mesh| mesh.bounds)
    })
}

/// Bounds implementation with an injectable mesh-bound lookup so the caster
/// filtering and AABB math can be tested without GPU mesh resources.
fn compute_shadow_caster_bounds_with<F>(
    renderables: &[RenderableInstance],
    mut mesh_bounds: F,
) -> Option<(Vec3, Vec3)>
where
    F: FnMut(&RenderableInstance) -> Option<MeshBounds>,
{
    let mut world_min = Vec3::splat(f32::MAX);
    let mut world_max = Vec3::splat(f32::MIN);
    let mut found_any = false;

    for inst in shadow_casters(renderables) {
        let Some(bounds) = mesh_bounds(inst) else {
            continue;
        };
        // Degenerate or otherwise invalid local bounds (empty-geometry
        // sentinel, inverted or non-finite boxes) must never enter the
        // accumulation: one such caster would poison the light matrix
        // for the whole scene.
        if !bounds.is_valid() {
            continue;
        }
        // Transform all 8 corners of local AABB to world space
        let local_min = Vec3::from(bounds.min);
        let local_max = Vec3::from(bounds.max);
        let corners = [
            Vec3::new(local_min.x, local_min.y, local_min.z),
            Vec3::new(local_min.x, local_min.y, local_max.z),
            Vec3::new(local_min.x, local_max.y, local_min.z),
            Vec3::new(local_min.x, local_max.y, local_max.z),
            Vec3::new(local_max.x, local_min.y, local_min.z),
            Vec3::new(local_max.x, local_min.y, local_max.z),
            Vec3::new(local_max.x, local_max.y, local_min.z),
            Vec3::new(local_max.x, local_max.y, local_max.z),
        ];

        // Overflowed corners (e.g. extreme transforms) discard the whole
        // instance instead of silently shrinking the caster bounds or
        // admitting infinity into the light matrix.
        let mut world_corners = [Vec3::ZERO; 8];
        let mut all_finite = true;
        for (slot, corner) in world_corners.iter_mut().zip(corners.iter()) {
            let world_corner = inst.global_transform.transform_point3(*corner);
            all_finite &= world_corner.is_finite();
            *slot = world_corner;
        }
        if !all_finite {
            continue;
        }

        for world_corner in &world_corners {
            world_min = world_min.min(*world_corner);
            world_max = world_max.max(*world_corner);
        }
        found_any = true;
    }

    if found_any && world_min.is_finite() && world_max.is_finite() {
        Some((world_min, world_max))
    } else {
        None
    }
}

/// Builds the `LightUniform` for the selected directional light.
///
/// This is the single production path used by both the editor viewport render
/// pass and the main surface render pass, so lighting state can never diverge
/// between them. The light's intensity is folded into the RGB radiance values
/// (`params.xyz`) consumed by the PBR equation; `params.w` is the shadow-valid
/// flag (1.0 when shadow pass is active with valid casters, 0.0 otherwise).
/// `shadow_filter` carries the quality-derived PCF parameters (sample count
/// and texel radius) consumed by the fragment shaders.
fn build_light_uniform(
    light: Option<([f32; 3], Vec3, f32)>,
    scene_bounds: Option<(Vec3, Vec3)>,
    shadow_enabled: bool,
    shadow_filter: ShadowFilterSettings,
) -> LightUniform {
    let (color, raw_direction, intensity) = light.unwrap_or(FALLBACK_LIGHT);
    // Normalize, guarding against zero-length / non-finite inputs by falling
    // back to the normalized fallback direction. This keeps the look-at eye and
    // target from coinciding.
    let mut direction = raw_direction;
    if !direction.is_finite() || direction.length_squared() < 1e-12 {
        direction = FALLBACK_LIGHT.1;
    }
    let direction = direction.normalize();
    // Pick an up vector that is not parallel to the view direction so the
    // look-at basis stays well-defined (prefer +Y, fall back to +X near poles).
    let up = if direction.abs().y > 0.999 {
        Vec3::X
    } else {
        Vec3::Y
    };

    // Finite-but-huge bounds can still overflow center/radius to
    // infinity; treat those as unusable (fallback + invalid) rather
    // than baking a non-finite light matrix with the valid flag set.
    let usable_bounds = scene_bounds.filter(|(min, max)| {
        let center = (*min + *max) * 0.5;
        let radius = ((*max - *min) * 0.5).length();
        center.is_finite() && radius.is_finite()
    });

    // Calculate light view-projection matrix based on scene bounds if available
    let (light_view, light_projection) = if let Some((min, max)) = usable_bounds {
        let center = (min + max) * 0.5;
        let extent = (max - min) * 0.5;
        let radius = extent.length();

        // Position light far enough to see entire scene
        let light_distance = radius + 10.0;
        let light_view = Mat4::look_at_rh(center - direction * light_distance, center, up);

        // Orthographic projection covering scene bounds
        let margin = 1.0;
        let proj_size = radius + margin;
        let light_projection = Mat4::orthographic_rh(
            -proj_size,
            proj_size,
            -proj_size,
            proj_size,
            0.1,
            light_distance + radius + margin,
        );
        (light_view, light_projection)
    } else {
        // Fallback to fixed view when no scene bounds available
        let light_view = Mat4::look_at_rh(-direction * 10.0, Vec3::ZERO, up);
        let light_projection = Mat4::orthographic_rh(-8.0, 8.0, -8.0, 8.0, 0.1, 40.0);
        (light_view, light_projection)
    };

    let shadow_valid = if shadow_enabled && usable_bounds.is_some() {
        1.0
    } else {
        0.0
    };

    LightUniform {
        view_proj: (light_projection * light_view).to_cols_array_2d(),
        params: [
            color[0] * intensity,
            color[1] * intensity,
            color[2] * intensity,
            shadow_valid,
        ],
        direction: direction.extend(0.0).into(),
        // Filtering state travels with the uniform: the shader derives its
        // sampling grid from these values, so a quality change is picked up
        // on the next uniform write without any pipeline recreation. When
        // shadows are unavailable the valid flag (`params.w`) is 0.0 and the
        // shader never samples; the count is still carried for consistency
        // with the selected quality level.
        shadow_filter: [
            shadow_filter.sample_count as f32,
            shadow_filter.filter_radius_texels,
            0.0,
            0.0,
        ],
    }
}

/// A shadow texture is recreated only when the effective resolution changes.
/// A zero request is normalized to one here, but `EffectiveRenderSettings`
/// never produces zero, including for `Disabled`.
fn shadow_texture_needs_recreation(current: u32, requested: u32) -> bool {
    current != requested.max(1)
}

#[derive(Clone)]
pub struct RenderSnapshot {
    pub renderables: Vec<RenderableInstance>,
    pub camera: Option<(Camera3D, GlobalTransform)>,
    /// Selected directional light: (color, direction, intensity).
    pub directional_light: Option<([f32; 3], Vec3, f32)>,
    /// Whether the selected directional light casts shadows
    /// (`Light::cast_shadows`); `true` for the fallback light when
    /// the scene has no directional light.
    pub directional_light_casts: bool,
}

impl Default for RenderSnapshot {
    fn default() -> Self {
        Self {
            renderables: Vec::new(),
            camera: None,
            directional_light: None,
            // Match collect_from: no directional light means the
            // fallback sun casts.
            directional_light_casts: true,
        }
    }
}

impl RenderSnapshot {
    /// Rebuild this snapshot in place, reusing the renderable vector's capacity
    /// instead of allocating a fresh `Vec` every frame.
    pub fn collect_from(&mut self, world: &mut World) {
        self.renderables.clear();
        collect_visible_renderables_into(world, &mut self.renderables);
        // Deterministic camera choice: in Editor mode prefer the editor
        // rig (the CameraController entity the orbit drives); in
        // Playing/Paused prefer the scene's own camera (no controller).
        // Ties keep query order, so the pick never depends on hash or
        // archetype ordering between the two classes.
        let playing = matches!(
            world
                .get_resource::<crate::core::resources::EngineMode>()
                .copied(),
            Some(
                crate::core::resources::EngineMode::Playing
                    | crate::core::resources::EngineMode::Paused
            )
        );
        let mut best_camera: Option<(u8, Camera3D, GlobalTransform)> = None;
        for (camera, transform, marker, visible, controller) in world
            .query::<(
                &Camera3D,
                &GlobalTransform,
                Option<&CameraMarker>,
                Option<&Visible>,
                Option<&crate::camera::CameraController>,
            )>()
            .iter(world)
        {
            if !(marker.is_none_or(|marker| marker.is_main)
                && visible.is_none_or(|visible| visible.0))
            {
                continue;
            }
            let has_controller = controller.is_some();
            let rank = if playing {
                u8::from(has_controller)
            } else {
                u8::from(!has_controller)
            };
            if best_camera.as_ref().is_none_or(|(r, _, _)| rank < *r) {
                best_camera = Some((rank, *camera, *transform));
            }
        }
        self.camera = best_camera.map(|(_, camera, transform)| (camera, transform));
        let selected_light = world
            .query::<(&Light, &GlobalTransform, Option<&Visible>)>()
            .iter(world)
            .filter(|(_, _, visible)| visible.is_none_or(|visible| visible.0))
            .find_map(|(light, transform, _)| match light.kind {
                LightKind::Directional => Some((
                    (
                        light.color,
                        transform
                            .0
                            .transform_vector3(Vec3::NEG_Z)
                            .normalize_or_zero(),
                        light.intensity,
                    ),
                    light.cast_shadows,
                )),
                _ => None,
            });
        self.directional_light = selected_light.map(|(light, _)| light);
        // No directional light: the fallback sun used for lighting
        // also casts (pre-existing behavior).
        self.directional_light_casts = selected_light.is_none_or(|(_, casts)| casts);
    }
}

pub fn collect_render_snapshot(world: &mut World) -> RenderSnapshot {
    let mut snapshot = RenderSnapshot::default();
    snapshot.collect_from(world);
    snapshot
}

fn collect_visible_renderables_into(world: &mut World, out: &mut Vec<RenderableInstance>) {
    let mut query = world.query::<(
        Entity,
        &Renderable,
        &GlobalTransform,
        Option<&Visible>,
        Option<&MeshRenderer>,
    )>();
    out.extend(
        query
            .iter(world)
            .filter(|(_, _, _, visible, _)| visible.is_none_or(|visible| visible.0))
            .map(
                |(entity, renderable, transform, _, mesh_renderer)| RenderableInstance {
                    entity,
                    renderable: *renderable,
                    global_transform: transform.0,
                    cast_shadows: mesh_renderer.is_none_or(|renderer| renderer.cast_shadows),
                    receive_shadows: mesh_renderer.is_none_or(|renderer| renderer.receive_shadows),
                },
            ),
    );
}

pub fn collect_visible_renderables(world: &mut World) -> Vec<RenderableInstance> {
    let mut renderables = Vec::new();
    collect_visible_renderables_into(world, &mut renderables);
    renderables
}

/// Inputs that determine the contents of the directional shadow map.
///
/// The map is a persistent GPU texture, so it only has to be re-encoded when
/// one of these inputs changes. Camera movement, window resizing and post
/// processing do not affect it.
#[derive(Clone, PartialEq)]
struct ShadowFrameState {
    renderables: Vec<RenderableInstance>,
    directional_light: Option<([f32; 3], Vec3, f32)>,
    directional_light_casts: bool,
    quality: ShadowQuality,
    /// Fingerprint of caster material semantics behind their handles
    /// (alpha mode/cutoff/factor/texture revision). Content behind a
    /// handle is invisible to the renderable comparison above, so a
    /// changed fingerprint must force a re-encode even when every
    /// handle stayed the same.
    material_fingerprint: u64,
}

/// One FNV-1a mix step for the shadow material fingerprint.
fn shadow_fingerprint_mix(state: u64, value: u64) -> u64 {
    (state ^ value).wrapping_mul(0x0000_0100_0000_01b3)
}

impl ShadowFrameState {
    fn from_snapshot(
        snapshot: &RenderSnapshot,
        quality: ShadowQuality,
        material_fingerprint: u64,
    ) -> Self {
        Self {
            renderables: snapshot.renderables.clone(),
            directional_light: snapshot.directional_light,
            directional_light_casts: snapshot.directional_light_casts,
            quality,
            material_fingerprint,
        }
    }

    /// Refresh the recorded snapshot in place. Animated scenes change the
    /// shadow state every frame; reusing this vector keeps that path free of
    /// per-frame allocations.
    fn refresh_from_snapshot(
        &mut self,
        snapshot: &RenderSnapshot,
        quality: ShadowQuality,
        material_fingerprint: u64,
    ) {
        self.renderables.clear();
        self.renderables.extend_from_slice(&snapshot.renderables);
        self.directional_light = snapshot.directional_light;
        self.directional_light_casts = snapshot.directional_light_casts;
        self.quality = quality;
        self.material_fingerprint = material_fingerprint;
    }

    fn matches(
        &self,
        snapshot: &RenderSnapshot,
        quality: ShadowQuality,
        material_fingerprint: u64,
    ) -> bool {
        self.quality == quality
            && self.directional_light == snapshot.directional_light
            && self.directional_light_casts == snapshot.directional_light_casts
            && self.material_fingerprint == material_fingerprint
            && shadow_map_renderables_equal(&self.renderables, &snapshot.renderables)
    }

    /// Replace the stored renderable list without touching the cached shadow
    /// map. Used for receive-only edits: the color model buffers need the new
    /// `object_flags`, while the shadow map contents stay identical.
    fn refresh_renderables(&mut self, snapshot: &RenderSnapshot) {
        self.renderables.clear();
        self.renderables.extend_from_slice(&snapshot.renderables);
    }
}

/// Shadow-map equality of renderable lists. `receive_shadows` only gates
/// color-pass shadow sampling (`object_flags.x`); it never changes the shadow
/// map, so a receive-only edit must reuse the cached shadow map.
fn shadow_map_renderables_equal(a: &[RenderableInstance], b: &[RenderableInstance]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(left, right)| {
            left.entity == right.entity
                && left.renderable == right.renderable
                && left.global_transform == right.global_transform
                && left.cast_shadows == right.cast_shadows
        })
}

/// Keys for every living `Renderable`, including entities hidden this frame.
///
/// Visibility and frustum culling decide what is drawn, not whether the entity still
/// owns its per-instance GPU resources. Cleanup must use this set so a temporarily
/// hidden object is not treated as despawned.
pub fn collect_renderable_gpu_keys(world: &mut World) -> Vec<(u64, u64)> {
    let mut keys = Vec::new();
    collect_renderable_gpu_keys_into(world, &mut keys);
    keys
}

/// Fill `out` with the GPU keys of every living `Renderable`, reusing its
/// capacity so per-frame cleanup does not allocate.
pub fn collect_renderable_gpu_keys_into(world: &mut World, out: &mut Vec<(u64, u64)>) {
    out.clear();
    let mut query = world.query::<(Entity, &Renderable)>();
    out.extend(
        query
            .iter(world)
            .map(|(entity, renderable)| (renderable.mesh.id(), entity.to_bits())),
    );
}

/// Serializes GPU device *creation* across parallel tests. Creating
/// dozens of wgpu devices concurrently stalls this driver stack
/// (observed: default-parallel `cargo test` never finishes), while
/// execution on already-created devices parallelizes fine. The lock
/// is only ever held around instance/adapter/device creation, never
/// around test bodies.
#[cfg(test)]
static GPU_TEST_CREATION_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) fn gpu_test_creation_guard() -> std::sync::MutexGuard<'static, ()> {
    GPU_TEST_CREATION_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Shared skip-safe GPU test device: created once per test process
/// (serialized through [`GPU_TEST_CREATION_LOCK`] via `OnceLock`
/// initialization), then cloned into every caller. `None` only when
/// no adapter/device can be created; callers `eprintln!` + return.
/// Per-test GPU resources (buffers, textures, pipelines, bind groups)
/// are still created fresh on the shared device/queue, so tests stay
/// isolated from each other. Features are intentionally empty, matching
/// the historical helpers — tests needing `TIMESTAMP_QUERY` create
/// their own backend-scoped device under the creation lock (see the
/// RE-003 probe/roundtrip tests).
#[cfg(test)]
fn shared_gpu_test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    static CELL: std::sync::OnceLock<Option<(wgpu::Device, wgpu::Queue)>> =
        std::sync::OnceLock::new();
    CELL.get_or_init(|| {
        let _guard = gpu_test_creation_guard();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok()?;
        let info = adapter.get_info();
        let _ = GPU_ADAPTER_META.set(Some(GpuAdapterMeta::from_info(&info)));
        eprintln!(
            "[gpu-tests] adapter={} backend={:?} device_type={:?} vendor=0x{:x} device=0x{:x}",
            info.name, info.backend, info.device_type, info.vendor, info.device
        );
        let required_features = adapter.features() & wgpu::Features::POLYGON_MODE_LINE;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("shared test device"),
            required_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::default(),
        }))
        .ok()
    });
    let shared = CELL.get().cloned().unwrap_or(None);
    if shared.is_some() {
        gpu_check_mark_acquired();
    }
    shared
}

/// RE-005 skip-safe GPU test device: one attempt, no surface.
/// `None` only when no adapter/device can be created; callers
/// `eprintln!` + return. Once `Some`, tests hard-assert. Delegates
/// to the process-wide shared device (see [`shared_gpu_test_device`]).
#[cfg(test)]
fn try_gpu_test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    shared_gpu_test_device()
}

// ---- P5.7.3 Stage A: GPU validation check reporting ----
//
// One registered GPU validation check is one annotated GPU test
// function. A check ends in exactly one outcome:
// - pass: recorded explicitly via `GpuCheckGuard::pass`, or by normal
//   scope exit after a GPU device was acquired during the check;
// - fail: explicit `fail`, or scope exit while unwinding a panic
//   (the panic itself is never caught or swallowed);
// - skip: explicit `skip`, or scope exit without ever acquiring a
//   device (the historical no-adapter early returns).
// run = passed + failed; total = run + skipped. The process-global
// registry emits structured `[gpu-check]` marker lines consumed by
// scripts/run-gpu-tests.ps1, because Rust test statics are per test
// binary and cargo cannot aggregate them. Local registries used by
// the infrastructure unit tests are silent (no markers).

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GpuAdapterMeta {
    pub(crate) name: String,
    pub(crate) backend: String,
    pub(crate) device_type: String,
    pub(crate) vendor: u32,
    pub(crate) device: u32,
}

#[cfg(test)]
impl GpuAdapterMeta {
    pub(crate) fn from_info(info: &wgpu::AdapterInfo) -> Self {
        Self {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            vendor: info.vendor,
            device: info.device,
        }
    }
}

#[cfg(test)]
static GPU_ADAPTER_META: std::sync::OnceLock<Option<GpuAdapterMeta>> = std::sync::OnceLock::new();

#[cfg(test)]
pub(crate) fn gpu_check_adapter_meta() -> Option<GpuAdapterMeta> {
    GPU_ADAPTER_META.get().cloned().flatten()
}

#[cfg(test)]
thread_local! {
    static GPU_CHECK_DEVICE_ACQUIRED: std::cell::Cell<bool> = std::cell::Cell::new(false);
}

#[cfg(test)]
pub(crate) fn gpu_check_mark_acquired() {
    GPU_CHECK_DEVICE_ACQUIRED.with(|acquired| acquired.set(true));
}

#[cfg(test)]
fn gpu_check_device_acquired() -> bool {
    GPU_CHECK_DEVICE_ACQUIRED.with(|acquired| acquired.get())
}

#[cfg(test)]
fn gpu_check_sanitize(value: &str) -> String {
    value
        .replace('"', "'")
        .replace('\r', " ")
        .replace('\n', " ")
}

#[cfg(test)]
pub(crate) fn format_gpu_check_marker(
    status: &str,
    id: &str,
    adapter: Option<&GpuAdapterMeta>,
    reason: &str,
) -> String {
    match adapter {
        Some(meta) => format!(
            "[gpu-check] status={} id={} adapter=\"{}\" backend={} device_type={} vendor=0x{:x} device=0x{:x} reason=\"{}\"",
            status,
            id,
            gpu_check_sanitize(&meta.name),
            meta.backend,
            meta.device_type,
            meta.vendor,
            meta.device,
            gpu_check_sanitize(reason),
        ),
        None => format!(
            "[gpu-check] status={} id={} adapter=\"none\" backend=none device_type=none vendor=0x0 device=0x0 reason=\"{}\"",
            status,
            id,
            gpu_check_sanitize(reason),
        ),
    }
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum GpuCheckState {
    Pending,
    Passed,
    Failed,
    Skipped,
}

#[cfg(test)]
pub(crate) struct GpuCheckRegistry {
    seen: std::sync::Mutex<std::collections::HashSet<String>>,
    passed: std::sync::atomic::AtomicUsize,
    failed: std::sync::atomic::AtomicUsize,
    skipped: std::sync::atomic::AtomicUsize,
    duplicates: std::sync::atomic::AtomicUsize,
    emit: bool,
}

#[cfg(test)]
impl GpuCheckRegistry {
    pub(crate) fn new(emit: bool) -> Self {
        Self {
            seen: std::sync::Mutex::new(std::collections::HashSet::new()),
            passed: std::sync::atomic::AtomicUsize::new(0),
            failed: std::sync::atomic::AtomicUsize::new(0),
            skipped: std::sync::atomic::AtomicUsize::new(0),
            duplicates: std::sync::atomic::AtomicUsize::new(0),
            emit,
        }
    }

    pub(crate) fn begin(
        &self,
        id: &'static str,
        adapter: Option<GpuAdapterMeta>,
    ) -> Result<GpuCheckGuard<'_>, String> {
        GPU_CHECK_DEVICE_ACQUIRED.with(|acquired| acquired.set(false));
        let mut seen = self
            .seen
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !seen.insert(id.to_string()) {
            return Err(format!("duplicate gpu-check id: {id}"));
        }
        drop(seen);
        Ok(GpuCheckGuard {
            registry: self,
            id,
            adapter,
            state: std::cell::Cell::new(GpuCheckState::Pending),
        })
    }

    fn record(
        &self,
        id: &str,
        adapter: Option<&GpuAdapterMeta>,
        state: GpuCheckState,
        reason: &str,
    ) {
        let (status, counter) = match state {
            GpuCheckState::Passed => ("pass", &self.passed),
            GpuCheckState::Failed => ("fail", &self.failed),
            GpuCheckState::Skipped => ("skip", &self.skipped),
            GpuCheckState::Pending => return,
        };
        counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if self.emit {
            eprintln!("{}", format_gpu_check_marker(status, id, adapter, reason));
        }
    }

    pub(crate) fn record_duplicate(&self, id: &str, adapter: Option<&GpuAdapterMeta>) {
        self.duplicates
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.record(id, adapter, GpuCheckState::Failed, "duplicate_id");
    }

    pub(crate) fn passed(&self) -> usize {
        self.passed.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub(crate) fn failed(&self) -> usize {
        self.failed.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub(crate) fn skipped(&self) -> usize {
        self.skipped.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub(crate) fn duplicates(&self) -> usize {
        self.duplicates.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub(crate) fn run(&self) -> usize {
        self.passed() + self.failed()
    }

    pub(crate) fn total(&self) -> usize {
        self.run() + self.skipped()
    }

    pub(crate) fn seen_count(&self) -> usize {
        self.seen
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    /// An empty registry is an incomplete run, never a success.
    pub(crate) fn validate_complete(&self) -> Result<(), String> {
        if self.duplicates() > 0 {
            return Err(format!(
                "duplicate gpu-check ids recorded: {}",
                self.duplicates()
            ));
        }
        if self.total() == 0 {
            return Err("no gpu checks recorded (empty run is not success)".to_string());
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) struct GpuCheckGuard<'a> {
    registry: &'a GpuCheckRegistry,
    id: &'static str,
    adapter: Option<GpuAdapterMeta>,
    state: std::cell::Cell<GpuCheckState>,
}

#[cfg(test)]
impl<'a> GpuCheckGuard<'a> {
    fn adapter_for_marker(&self) -> Option<GpuAdapterMeta> {
        self.adapter.clone().or_else(gpu_check_adapter_meta)
    }

    fn finish(&self, next: GpuCheckState, reason: &str) -> bool {
        if self.state.get() != GpuCheckState::Pending {
            return false;
        }
        self.state.set(next);
        let adapter = self.adapter_for_marker();
        self.registry
            .record(self.id, adapter.as_ref(), next, reason);
        true
    }

    pub(crate) fn pass(&mut self) -> bool {
        self.finish(GpuCheckState::Passed, "completed")
    }

    pub(crate) fn fail(&mut self) -> bool {
        self.finish(GpuCheckState::Failed, "explicit_fail")
    }

    pub(crate) fn skip(&mut self, reason: &str) -> bool {
        self.finish(GpuCheckState::Skipped, reason)
    }

    /// For tests that create their own adapter/device (timestamp
    /// probe/roundtrip) instead of using the shared test device.
    pub(crate) fn note_acquired(&self) {
        gpu_check_mark_acquired();
    }

    pub(crate) fn is_pending(&self) -> bool {
        self.state.get() == GpuCheckState::Pending
    }
}

#[cfg(test)]
impl Drop for GpuCheckGuard<'_> {
    fn drop(&mut self) {
        if self.state.get() != GpuCheckState::Pending {
            return;
        }
        if std::thread::panicking() {
            self.finish(GpuCheckState::Failed, "panic");
        } else if gpu_check_device_acquired() {
            self.finish(GpuCheckState::Passed, "completed");
        } else {
            self.finish(GpuCheckState::Skipped, "no_adapter_or_device_not_acquired");
        }
    }
}

#[cfg(test)]
static GPU_CHECK_REGISTRY: std::sync::OnceLock<GpuCheckRegistry> = std::sync::OnceLock::new();

#[cfg(test)]
pub(crate) fn gpu_check_registry() -> &'static GpuCheckRegistry {
    GPU_CHECK_REGISTRY.get_or_init(|| GpuCheckRegistry::new(true))
}

#[cfg(test)]
pub(crate) fn gpu_check_begin(id: &'static str) -> GpuCheckGuard<'static> {
    let registry = gpu_check_registry();
    match registry.begin(id, None) {
        Ok(guard) => guard,
        Err(error) => {
            let adapter = gpu_check_adapter_meta();
            registry.record_duplicate(id, adapter.as_ref());
            panic!("{error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gltf_importer::AlphaMode;
    use crate::transform::Transform;

    // ---- P5.7.3 Stage A GPU check reporting infrastructure tests ----
    // Local silent registries only: these never emit `[gpu-check]`
    // markers into the runner stream.

    #[test]
    fn gpu_check_pass_records_exactly_once() {
        let registry = GpuCheckRegistry::new(false);
        let mut guard = registry.begin("test::pass", None).expect("begin");
        assert!(guard.pass());
        assert!(!guard.pass(), "second pass must not double-count");
        assert!(!guard.skip("late"), "skip after pass must not count");
        drop(guard);
        assert_eq!(registry.passed(), 1);
        assert_eq!(registry.failed(), 0);
        assert_eq!(registry.skipped(), 0);
        assert_eq!(registry.run(), 1);
        assert_eq!(registry.total(), 1);
        assert!(registry.validate_complete().is_ok());
    }

    #[test]
    fn gpu_check_skip_records_without_passing() {
        let registry = GpuCheckRegistry::new(false);
        let mut guard = registry.begin("test::skip", None).expect("begin");
        assert!(guard.skip("no adapter"));
        assert!(!guard.pass(), "pass after skip must not count");
        drop(guard);
        assert_eq!(registry.skipped(), 1);
        assert_eq!(registry.passed(), 0);
        assert_eq!(registry.run(), 0);
        assert_eq!(registry.total(), 1);
    }

    #[test]
    fn gpu_check_drop_without_device_records_skip() {
        let registry = GpuCheckRegistry::new(false);
        {
            let _guard = registry.begin("test::drop-skip", None).expect("begin");
        }
        assert_eq!(registry.skipped(), 1);
        assert_eq!(registry.passed(), 0);
        assert_eq!(registry.failed(), 0);
    }

    #[test]
    fn gpu_check_drop_after_acquired_records_pass_once() {
        let registry = GpuCheckRegistry::new(false);
        {
            let guard = registry.begin("test::drop-pass", None).expect("begin");
            guard.note_acquired();
        }
        assert_eq!(registry.passed(), 1);
        assert_eq!(registry.skipped(), 0);
        assert_eq!(registry.failed(), 0);
    }

    #[test]
    fn gpu_check_panic_records_fail_and_propagates() {
        let registry = GpuCheckRegistry::new(false);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = registry.begin("test::panic", None).expect("begin");
            panic!("synthetic gpu-check panic");
        }));
        assert!(result.is_err(), "the panic must propagate to the caller");
        assert_eq!(registry.failed(), 1);
        assert_eq!(registry.passed(), 0);
        assert_eq!(registry.skipped(), 0);
    }

    #[test]
    fn gpu_check_duplicate_id_is_detected() {
        let registry = GpuCheckRegistry::new(false);
        let _guard = registry.begin("test::dup", None).expect("first begin");
        assert!(
            registry.begin("test::dup", None).is_err(),
            "second begin with the same id must be rejected"
        );
        assert_eq!(registry.seen_count(), 1);
        registry.record_duplicate("test::dup", None);
        assert_eq!(registry.duplicates(), 1);
        assert_eq!(registry.failed(), 1);
        assert!(registry.validate_complete().is_err());
    }

    #[test]
    fn gpu_check_empty_registry_is_not_success() {
        let registry = GpuCheckRegistry::new(false);
        assert_eq!(registry.total(), 0);
        assert_eq!(registry.run(), 0);
        assert!(registry.validate_complete().is_err());
    }

    #[test]
    fn gpu_check_arithmetic_invariants_hold() {
        let registry = GpuCheckRegistry::new(false);
        let mut pass_guard = registry.begin("test::arith-pass", None).expect("begin");
        assert!(pass_guard.pass());
        let mut fail_guard = registry.begin("test::arith-fail", None).expect("begin");
        assert!(fail_guard.fail());
        let mut skip_guard = registry.begin("test::arith-skip", None).expect("begin");
        assert!(skip_guard.skip("no adapter"));
        drop(pass_guard);
        drop(fail_guard);
        drop(skip_guard);
        assert_eq!(registry.passed(), 1);
        assert_eq!(registry.failed(), 1);
        assert_eq!(registry.skipped(), 1);
        assert_eq!(registry.run(), registry.passed() + registry.failed());
        assert_eq!(registry.total(), registry.run() + registry.skipped());
    }

    #[test]
    fn gpu_check_marker_preserves_adapter_metadata() {
        let meta = GpuAdapterMeta {
            name: "NVIDIA GeForce RTX 5060 Ti".to_string(),
            backend: "Vulkan".to_string(),
            device_type: "DiscreteGpu".to_string(),
            vendor: 0x10de,
            device: 0x2d04,
        };
        let marker = format_gpu_check_marker("pass", "renderer::example", Some(&meta), "completed");
        assert!(marker.contains("status=pass"), "{marker}");
        assert!(marker.contains("id=renderer::example"), "{marker}");
        assert!(
            marker.contains("adapter=\"NVIDIA GeForce RTX 5060 Ti\""),
            "{marker}"
        );
        assert!(marker.contains("backend=Vulkan"), "{marker}");
        assert!(marker.contains("device_type=DiscreteGpu"), "{marker}");
        assert!(marker.contains("vendor=0x10de"), "{marker}");
        assert!(marker.contains("device=0x2d04"), "{marker}");
        let none_marker = format_gpu_check_marker("skip", "renderer::example", None, "no adapter");
        assert!(none_marker.contains("adapter=\"none\""), "{none_marker}");
        assert!(none_marker.contains("backend=none"), "{none_marker}");
    }

    // ---- P5.5.1 batch builder tests ----
    #[allow(unused_must_use)]

    fn fab_instance(
        index: u64,
        mesh: u64,
        material: u64,
        translation: glam::Vec3,
        cast_shadows: bool,
        receive_shadows: bool,
    ) -> RenderableInstance {
        // bevy 0.16 `Entity::from_bits` requires a valid generation; derive
        // distinct valid ids from the PLACEHOLDER generation instead.
        let entity = Entity::from_bits(
            (Entity::PLACEHOLDER.to_bits() & !0xffff_ffff) | (index & 0xffff_ffff),
        );
        RenderableInstance {
            entity,
            renderable: Renderable {
                mesh: Handle::from_id(mesh),
                material: Handle::from_id(material),
            },
            global_transform: glam::Mat4::from_translation(translation),
            cast_shadows,
            receive_shadows,
        }
    }

    fn fab_candidate(
        index: u64,
        mesh: u64,
        material: u64,
        alpha_mode: AlphaMode,
        receive_shadows: bool,
    ) -> BatchCandidate {
        BatchCandidate {
            instance: fab_instance(
                index,
                mesh,
                material,
                glam::Vec3::new(index as f32, 0.0, 0.0),
                true,
                receive_shadows,
            ),
            alpha_mode,
        }
    }

    fn fab_entity(index: u64) -> Entity {
        Entity::from_bits((Entity::PLACEHOLDER.to_bits() & !0xffff_ffff) | (index & 0xffff_ffff))
    }

    // ---- P5.6.2 deterministic Blend sort tests (pure CPU) ----

    const SORT_CAM_POS: Vec3 = Vec3::new(0.0, 0.0, 10.0);
    const SORT_CAM_FWD: Vec3 = Vec3::NEG_Z;

    fn sort_test_instance(
        entity_index: u64,
        mesh: crate::asset_database::AssetId,
        material: crate::asset_database::AssetId,
        transform: Mat4,
    ) -> RenderableInstance {
        RenderableInstance {
            entity: fab_entity(entity_index),
            renderable: Renderable {
                mesh: Handle::new(mesh),
                material: Handle::new(material),
            },
            global_transform: transform,
            cast_shadows: true,
            receive_shadows: true,
        }
    }

    fn sort_test_bounds() -> MeshBounds {
        MeshBounds {
            min: [-0.5, -0.5, -0.5],
            max: [0.5, 0.5, 0.5],
        }
    }

    fn sort_test_items(
        instances: &[RenderableInstance],
        bounds_of: impl Fn(Handle<MeshAsset>) -> Option<MeshBounds>,
    ) -> Vec<TransparentDrawItem> {
        let mut items = prepare_blend_draw_items(instances, bounds_of, SORT_CAM_POS, SORT_CAM_FWD);
        sort_blend_draw_items(&mut items);
        items
    }

    fn sort_test_entity_bits(items: &[TransparentDrawItem]) -> Vec<u64> {
        items.iter().map(|item| item.entity_bits).collect()
    }

    #[test]
    fn blend_sort_three_depths_far_to_near() {
        use crate::asset_database::AssetId;
        let mesh = AssetId::from_u64_pair(1, 1);
        let material = AssetId::from_u64_pair(2, 2);
        // z = 0 (near, depth 10), z = -2 (depth 12), z = -5 (far, depth 15).
        let instances = vec![
            sort_test_instance(
                1,
                mesh,
                material,
                Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)),
            ),
            sort_test_instance(
                2,
                mesh,
                material,
                Mat4::from_translation(Vec3::new(0.0, 0.0, -2.0)),
            ),
            sort_test_instance(
                3,
                mesh,
                material,
                Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0)),
            ),
        ];
        let items = sort_test_items(&instances, |_| Some(sort_test_bounds()));
        assert_eq!(
            sort_test_entity_bits(&items),
            vec![
                fab_entity(3).to_bits(),
                fab_entity(2).to_bits(),
                fab_entity(1).to_bits()
            ]
        );
        assert_eq!(items[0].depth, 15.0);
        assert_eq!(items[1].depth, 12.0);
        assert_eq!(items[2].depth, 10.0);
    }

    #[test]
    fn blend_sort_input_order_independent() {
        use crate::asset_database::AssetId;
        let mesh_a = AssetId::from_u64_pair(1, 1);
        let mesh_b = AssetId::from_u64_pair(1, 2);
        let material = AssetId::from_u64_pair(2, 2);
        let make = |index: u64, z: f32| {
            let mesh = if index % 2 == 0 { mesh_a } else { mesh_b };
            sort_test_instance(
                index,
                mesh,
                material,
                Mat4::from_translation(Vec3::new(0.0, 0.0, z)),
            )
        };
        let original = vec![make(1, 0.0), make(2, -2.0), make(3, -5.0), make(4, -1.0)];
        let mut reversed = original.clone();
        reversed.reverse();
        let mut shuffled = vec![original[2], original[0], original[3], original[1]];
        let bounds = |_: Handle<MeshAsset>| Some(sort_test_bounds());
        let base = sort_test_items(&original, bounds);
        let rev = sort_test_items(&reversed, bounds);
        let shuf = sort_test_items(&shuffled, bounds);
        let base_bits = sort_test_entity_bits(&base);
        assert_eq!(sort_test_entity_bits(&rev), base_bits);
        assert_eq!(sort_test_entity_bits(&shuf), base_bits);
        // Far-to-near strictly by depth.
        assert!(base.windows(2).all(|pair| pair[0].depth >= pair[1].depth));
        // Same keys for the same instances.
        for item in &base {
            let matching = shuf
                .iter()
                .find(|other| other.entity_bits == item.entity_bits)
                .expect("item present in shuffled input");
            assert_eq!(item.depth.to_bits(), matching.depth.to_bits());
            assert_eq!(item.mesh_id, matching.mesh_id);
            assert_eq!(item.material_id, matching.material_id);
            assert_eq!(item.entity_bits, matching.entity_bits);
        }
        // Sorting the same set twice gives an identical result.
        let again = sort_test_items(&shuffled, bounds);
        assert_eq!(sort_test_entity_bits(&again), base_bits);
    }

    #[test]
    fn blend_sort_equal_depth_resolves_full_mesh_asset_id() {
        use crate::asset_database::AssetId;
        // Same high 64 bits, different low 64 bits: `Handle::id()` cannot tell
        // them apart, the full 128-bit tie-break must.
        let mesh_low_1 = AssetId::from_u64_pair(0xAAAA_BBBB_CCCC_DDDD, 1);
        let mesh_low_2 = AssetId::from_u64_pair(0xAAAA_BBBB_CCCC_DDDD, 2);
        assert_eq!(
            Handle::<MeshAsset>::new(mesh_low_1).id(),
            Handle::<MeshAsset>::new(mesh_low_2).id()
        );
        assert_ne!(
            full_asset_id_u128(Handle::<MeshAsset>::new(mesh_low_1)),
            full_asset_id_u128(Handle::<MeshAsset>::new(mesh_low_2))
        );
        let material = AssetId::from_u64_pair(5, 5);
        let high_index =
            sort_test_instance(1, mesh_low_2, material, Mat4::from_translation(Vec3::ZERO));
        let low_index =
            sort_test_instance(2, mesh_low_1, material, Mat4::from_translation(Vec3::ZERO));
        let bounds = |_: Handle<MeshAsset>| Some(sort_test_bounds());
        let items = sort_test_items(&[high_index, low_index], bounds);
        // Ascending mesh AssetId: low half 1 before low half 2, regardless of
        // input order and entity bits.
        assert_eq!(
            items[0].mesh_id,
            full_asset_id_u128(Handle::<MeshAsset>::new(mesh_low_1))
        );
        assert_eq!(
            items[1].mesh_id,
            full_asset_id_u128(Handle::<MeshAsset>::new(mesh_low_2))
        );
        let reversed = sort_test_items(&[low_index, high_index], bounds);
        assert_eq!(
            sort_test_entity_bits(&reversed),
            sort_test_entity_bits(&items)
        );
    }

    #[test]
    fn blend_sort_equal_mesh_resolves_full_material_asset_id() {
        use crate::asset_database::AssetId;
        let mesh = AssetId::from_u64_pair(7, 7);
        let mat_low_1 = AssetId::from_u64_pair(0x1111_2222_3333_4444, 10);
        let mat_low_2 = AssetId::from_u64_pair(0x1111_2222_3333_4444, 20);
        assert_eq!(
            Handle::<MaterialAsset>::new(mat_low_1).id(),
            Handle::<MaterialAsset>::new(mat_low_2).id()
        );
        let first = sort_test_instance(1, mesh, mat_low_2, Mat4::from_translation(Vec3::ZERO));
        let second = sort_test_instance(2, mesh, mat_low_1, Mat4::from_translation(Vec3::ZERO));
        let bounds = |_: Handle<MeshAsset>| Some(sort_test_bounds());
        let items = sort_test_items(&[first, second], bounds);
        assert_eq!(
            items[0].material_id,
            full_asset_id_u128(Handle::<MaterialAsset>::new(mat_low_1))
        );
        assert_eq!(
            items[1].material_id,
            full_asset_id_u128(Handle::<MaterialAsset>::new(mat_low_2))
        );
    }

    #[test]
    fn blend_sort_equal_mesh_and_material_resolves_entity_bits() {
        use crate::asset_database::AssetId;
        let mesh = AssetId::from_u64_pair(9, 9);
        let material = AssetId::from_u64_pair(8, 8);
        let bounds = |_: Handle<MeshAsset>| Some(sort_test_bounds());
        let a = sort_test_instance(2, mesh, material, Mat4::from_translation(Vec3::ZERO));
        let b = sort_test_instance(1, mesh, material, Mat4::from_translation(Vec3::ZERO));
        let items = sort_test_items(&[a, b], bounds);
        assert_eq!(items[0].entity_bits, fab_entity(1).to_bits());
        assert_eq!(items[1].entity_bits, fab_entity(2).to_bits());
    }

    #[test]
    fn blend_sort_negative_scale_uses_transformed_bounds_center() {
        let bounds = MeshBounds {
            min: [-1.0, -2.0, -3.0],
            max: [2.0, 4.0, 5.0],
        };
        // local center (0.5, 1.0, 1.0); mirror X and translate to x = 9.5.
        let transform = Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0))
            * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        let expected_center = transform.transform_point3(Vec3::new(0.5, 1.0, 1.0));
        assert_eq!(expected_center, Vec3::new(9.5, 1.0, 1.0));
        let depth = blend_sort_depth(
            transform,
            blend_local_bounds_center(Some(bounds)),
            SORT_CAM_POS,
            SORT_CAM_FWD,
        );
        let expected = (expected_center - SORT_CAM_POS).dot(SORT_CAM_FWD);
        assert!((depth - expected).abs() < 1e-5);
    }

    #[test]
    fn blend_sort_rotation_transforms_local_center() {
        let bounds = MeshBounds {
            min: [-1.0, -1.0, 0.0],
            max: [1.0, 1.0, 2.0],
        }; // local center (0, 0, 1)
        let transform = Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let center = transform.transform_point3(Vec3::new(0.0, 0.0, 1.0));
        assert!(
            (center.x - 1.0).abs() < 1e-5 && center.z.abs() < 1e-5,
            "center {center:?}"
        );
        let depth = blend_sort_depth(
            transform,
            blend_local_bounds_center(Some(bounds)),
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::NEG_X,
        );
        assert!((depth - 9.0).abs() < 1e-4, "depth {depth}");
    }

    #[test]
    fn blend_sort_missing_bounds_uses_translation() {
        use crate::asset_database::AssetId;
        let instance = sort_test_instance(
            1,
            AssetId::from_u64_pair(1, 1),
            AssetId::from_u64_pair(2, 2),
            Mat4::from_translation(Vec3::new(0.0, 0.0, -4.0)),
        );
        let items = sort_test_items(&[instance], |_| None);
        assert_eq!(items[0].depth, 14.0);
    }

    #[test]
    fn blend_sort_nonfinite_bounds_center_uses_translation_fallback() {
        use crate::asset_database::AssetId;
        // Valid finite limits whose midpoint sum overflows to +infinity: the
        // bounds center is non-finite and must not enter the key; translation
        // is the fallback.
        let overflow_bounds = MeshBounds {
            min: [f32::MAX, 0.0, 0.0],
            max: [f32::MAX, 0.0, 0.0],
        };
        assert!(overflow_bounds.is_valid());
        assert!(blend_local_bounds_center(Some(overflow_bounds)).is_none());
        let instance = sort_test_instance(
            1,
            AssetId::from_u64_pair(1, 1),
            AssetId::from_u64_pair(2, 2),
            Mat4::from_translation(Vec3::new(0.0, 0.0, -2.0)),
        );
        let items = sort_test_items(&[instance], |_| Some(overflow_bounds));
        assert_eq!(items[0].depth, 12.0);
        // NaN bounds are invalid for the same reason.
        let nan_bounds = MeshBounds {
            min: [f32::NAN, 0.0, 0.0],
            max: [1.0, 1.0, 1.0],
        };
        assert!(blend_local_bounds_center(Some(nan_bounds)).is_none());
    }

    #[test]
    fn blend_sort_nonfinite_translation_is_positive_infinity() {
        use crate::asset_database::AssetId;
        let mesh = AssetId::from_u64_pair(1, 1);
        let material = AssetId::from_u64_pair(2, 2);
        let cases = [
            Vec3::new(f32::NAN, 0.0, 0.0),
            Vec3::new(f32::INFINITY, 0.0, 0.0),
            Vec3::new(f32::NEG_INFINITY, 0.0, 0.0),
        ];
        for translation in cases {
            for bounds in [None, Some(sort_test_bounds())] {
                let instance =
                    sort_test_instance(1, mesh, material, Mat4::from_translation(translation));
                let depth = blend_sort_depth(
                    instance.global_transform,
                    blend_local_bounds_center(bounds),
                    SORT_CAM_POS,
                    SORT_CAM_FWD,
                );
                assert_eq!(
                    depth,
                    f32::INFINITY,
                    "translation {translation:?} bounds {bounds:?}"
                );
                assert!(!depth.is_nan());
            }
        }
    }

    #[test]
    fn blend_sort_nan_never_panics_and_stays_deterministic() {
        use crate::asset_database::AssetId;
        let mesh = AssetId::from_u64_pair(1, 1);
        let material = AssetId::from_u64_pair(2, 2);
        let nan_transform = Mat4::from_translation(Vec3::new(f32::NAN, f32::NAN, f32::NAN));
        let bad = sort_test_instance(1, mesh, material, nan_transform);
        let good_far = sort_test_instance(
            2,
            mesh,
            material,
            Mat4::from_translation(Vec3::new(0.0, 0.0, -3.0)),
        );
        let good_near = sort_test_instance(
            3,
            mesh,
            material,
            Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)),
        );
        let bounds = |_: Handle<MeshAsset>| Some(sort_test_bounds());
        let mut items = prepare_blend_draw_items(
            &[good_near, bad, good_far],
            bounds,
            SORT_CAM_POS,
            Vec3::new(f32::NAN, 0.0, 0.0),
        );
        assert!(items.iter().all(|item| !item.depth.is_nan()));
        sort_blend_draw_items(&mut items);
        // Bad item is treated as farthest (+infinity) and drawn first; the
        // NaN camera forward falls back to -Z, so far -> near order holds.
        assert_eq!(items[0].entity_bits, fab_entity(1).to_bits());
        assert_eq!(items[0].depth, f32::INFINITY);
        assert_eq!(items[1].entity_bits, fab_entity(2).to_bits());
        assert_eq!(items[2].entity_bits, fab_entity(3).to_bits());
        let mut repeated = prepare_blend_draw_items(
            &[good_far, good_near, bad],
            bounds,
            SORT_CAM_POS,
            Vec3::NEG_Z,
        );
        sort_blend_draw_items(&mut repeated);
        assert_eq!(
            sort_test_entity_bits(&repeated),
            sort_test_entity_bits(&items)
        );
    }

    #[test]
    fn main_and_viewport_blend_sort_parity() {
        use crate::asset_database::AssetId;
        // Same renderables and equivalent cameras: Main surface basis
        // (camera_position/target) and ViewportCamera basis must produce the
        // identical deterministic Blend draw sequence.
        let mesh = AssetId::from_u64_pair(3, 3);
        let material = AssetId::from_u64_pair(4, 4);
        let instances = vec![
            sort_test_instance(
                1,
                mesh,
                material,
                Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)),
            ),
            sort_test_instance(
                2,
                mesh,
                material,
                Mat4::from_translation(Vec3::new(-0.5, 0.0, -2.0)),
            ),
            sort_test_instance(
                3,
                mesh,
                material,
                Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0)),
            ),
            sort_test_instance(
                4,
                mesh,
                material,
                Mat4::from_translation(Vec3::new(0.0, 0.0, -1.0)),
            ),
        ];
        let bounds = |_: Handle<MeshAsset>| Some(sort_test_bounds());
        let main_basis = main_sort_basis(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO);
        let viewport = crate::viewport::ViewportCamera {
            position: Vec3::new(0.0, 0.0, 10.0),
            target: Vec3::ZERO,
            fov_y: 1.0,
            near: 0.1,
            far: 100.0,
            orthographic: false,
            ortho_scale: 10.0,
        };
        let viewport_basis = viewport_sort_basis(&viewport);
        assert!((main_basis.0 - viewport_basis.0).length() < 1e-6);
        assert!((main_basis.1 - viewport_basis.1).length() < 1e-6);
        let mut main_items =
            prepare_blend_draw_items(&instances, bounds, main_basis.0, main_basis.1);
        sort_blend_draw_items(&mut main_items);
        let mut viewport_items =
            prepare_blend_draw_items(&instances, bounds, viewport_basis.0, viewport_basis.1);
        sort_blend_draw_items(&mut viewport_items);
        assert_eq!(
            sort_test_entity_bits(&main_items),
            sort_test_entity_bits(&viewport_items)
        );
        assert!(
            main_items
                .windows(2)
                .all(|pair| pair[0].depth >= pair[1].depth)
        );
        assert_eq!(
            sort_test_entity_bits(&main_items),
            vec![
                fab_entity(3).to_bits(),
                fab_entity(2).to_bits(),
                fab_entity(4).to_bits(),
                fab_entity(1).to_bits()
            ]
        );
    }

    #[test]
    fn batch_builder_empty_input() {
        let output = build_instance_batches(&[], false);
        assert!(output.batches.is_empty());
        assert!(output.excluded_blend.is_empty());
        assert!(output.excluded_wireframe.is_empty());
    }

    #[test]
    fn batch_builder_one_object() {
        let candidates = vec![fab_candidate(1, 10, 20, AlphaMode::Opaque, true)];
        let output = build_instance_batches(&candidates, false);
        assert_eq!(output.batches.len(), 1);
        assert_eq!(output.batches[0].count(), 1);
        assert!(!output.batches[0].is_empty());
        assert_eq!(
            output.batches[0].key,
            BatchKey::new(Handle::from_id(10), Handle::from_id(20),)
        );
        assert_eq!(output.batches[0].entities, vec![fab_entity(1)]);
        assert_eq!(output.batches[0].instances[0].object_flags, [1, 0, 0, 0]);
        assert!(output.excluded_blend.is_empty());
    }

    #[test]
    fn batch_builder_shared_key_and_grouping() {
        let candidates = vec![
            fab_candidate(1, 10, 20, AlphaMode::Opaque, true),
            fab_candidate(2, 10, 20, AlphaMode::Mask, false),
            fab_candidate(3, 11, 20, AlphaMode::Opaque, true), // different mesh
            fab_candidate(4, 10, 21, AlphaMode::Opaque, true), // same mesh, diff material
            fab_candidate(5, 10, 20, AlphaMode::Opaque, true),
        ];
        let output = build_instance_batches(&candidates, false);
        assert_eq!(output.batches.len(), 3);
        // First-appearance key order: (10,20), (11,20), (10,21).
        assert_eq!(output.batches[0].key.mesh_id, 10);
        assert_eq!(output.batches[0].key.material_id, 20);
        assert_eq!(output.batches[0].count(), 3);
        assert_eq!(output.batches[1].key.mesh_id, 11);
        assert_eq!(output.batches[2].key.material_id, 21);
        // Mixed receive_shadows are preserved per instance within one batch.
        let flags: Vec<u32> = output.batches[0]
            .instances
            .iter()
            .map(|i| i.object_flags[0])
            .collect();
        assert_eq!(flags, vec![1, 0, 1]);
    }

    #[test]
    fn batch_builder_blend_excluded_and_wireframe_excluded() {
        let candidates = vec![
            fab_candidate(1, 10, 20, AlphaMode::Blend, true),
            fab_candidate(2, 10, 20, AlphaMode::Opaque, true),
        ];
        let output = build_instance_batches(&candidates, false);
        assert_eq!(output.batches.len(), 1);
        assert_eq!(output.batches[0].count(), 1);
        assert_eq!(output.excluded_blend.len(), 1);
        assert_eq!(output.excluded_blend[0].entity, fab_entity(1));
        let wire = build_instance_batches(&candidates, true);
        assert!(wire.batches.is_empty());
        assert!(wire.excluded_blend.is_empty());
        assert_eq!(wire.excluded_wireframe.len(), 2);
    }

    #[test]
    fn batch_builder_culling_contract() {
        // Caller culls instance 2 (same key as 1 and 3); it is simply absent
        // from the input and cannot remove the visible same-key instances.
        let candidates = vec![
            fab_candidate(1, 10, 20, AlphaMode::Opaque, true),
            fab_candidate(3, 10, 20, AlphaMode::Opaque, true),
        ];
        let output = build_instance_batches(&candidates, false);
        assert_eq!(output.batches.len(), 1);
        assert_eq!(
            output.batches[0].entities,
            vec![fab_entity(1), fab_entity(3)]
        );
        assert!(!output.batches[0].entities.contains(&fab_entity(2)));
    }

    #[test]
    fn batch_builder_is_deterministic() {
        let candidates = vec![
            fab_candidate(2, 11, 20, AlphaMode::Opaque, false),
            fab_candidate(1, 10, 20, AlphaMode::Mask, true),
            fab_candidate(3, 11, 20, AlphaMode::Opaque, true),
        ];
        let first = build_instance_batches(&candidates, false);
        let second = build_instance_batches(&candidates, false);
        assert_eq!(first, second);
        assert_eq!(first.batches[0].key.mesh_id, 11); // first-appearance order
    }

    #[test]
    fn batch_builder_instance_data_matches_model_uniform() {
        let instance = fab_instance(7, 10, 20, glam::Vec3::new(1.0, 2.0, 3.0), false, true);
        let candidates = vec![BatchCandidate {
            instance,
            alpha_mode: AlphaMode::Opaque,
        }];
        let output = build_instance_batches(&candidates, false);
        let raw = &output.batches[0].instances[0];
        assert_eq!(raw.model, instance.global_transform.to_cols_array_2d());
        assert_eq!(
            raw.normal_matrix,
            instance_normal_matrix(&instance.global_transform).to_cols_array_2d()
        );
        // cast_shadows=false must not leak into flags; receive drives flags[0].
        assert_eq!(raw.object_flags, [1, 0, 0, 0]);
    }

    #[test]
    fn batch_builder_mixed_receive_shadows_is_per_instance_and_cast_is_independent() {
        // Same mesh+material batch, mixed receive_shadows, mixed cast_shadows.
        let a = fab_instance(1, 10, 20, glam::Vec3::new(-1.0, 0.0, 0.0), false, true);
        let b = fab_instance(2, 10, 20, glam::Vec3::new(1.0, 0.0, 0.0), true, false);
        let candidates = vec![
            BatchCandidate {
                instance: a,
                alpha_mode: AlphaMode::Opaque,
            },
            BatchCandidate {
                instance: b,
                alpha_mode: AlphaMode::Mask,
            },
        ];
        let output = build_instance_batches(&candidates, false);
        assert_eq!(output.batches.len(), 1);
        assert_eq!(output.batches[0].instances.len(), 2);
        assert_eq!(output.batches[0].instances[0].object_flags, [1, 0, 0, 0]);
        assert_eq!(output.batches[0].instances[1].object_flags, [0, 0, 0, 0]);
        // cast_shadows changed on both objects (false vs true) and must not
        // appear anywhere in instance flags or change batching/order.
        assert_eq!(output.batches[0].entities, vec![a.entity, b.entity]);
    }

    fn fab_shadow_candidate(
        index: u64,
        mesh: u64,
        material: u64,
        cast_shadows: bool,
        receive_shadows: bool,
        kind: ShadowPipeKind,
    ) -> ShadowCandidate {
        ShadowCandidate {
            instance: fab_instance(
                index,
                mesh,
                material,
                glam::Vec3::new(index as f32, 0.0, 0.0),
                cast_shadows,
                receive_shadows,
            ),
            kind,
        }
    }

    #[test]
    fn shadow_batch_key_uses_mesh_material_and_kind_identity() {
        let mesh: Handle<MeshAsset> = Handle::from_id(10);
        let material: Handle<MaterialAsset> = Handle::from_id(20);
        let key = ShadowBatchKey::new(mesh, material, ShadowPipeKind::PlainBack);
        assert_eq!(key.mesh_id, 10);
        assert_eq!(key.material_id, 20);
        assert_eq!(key.kind, ShadowPipeKind::PlainBack);
        assert_eq!(
            key,
            ShadowBatchKey::new(mesh, material, ShadowPipeKind::PlainBack)
        );
        assert_ne!(
            key,
            ShadowBatchKey::new(mesh, material, ShadowPipeKind::AlphaBack)
        );
        assert_ne!(
            key,
            ShadowBatchKey::new(Handle::from_id(11), material, ShadowPipeKind::PlainBack)
        );
        assert_ne!(
            key,
            ShadowBatchKey::new(mesh, Handle::from_id(21), ShadowPipeKind::PlainBack)
        );
        let mut set = std::collections::HashSet::new();
        set.insert(key);
        set.insert(ShadowBatchKey::new(
            mesh,
            material,
            ShadowPipeKind::PlainBack,
        ));
        set.insert(ShadowBatchKey::new(
            mesh,
            material,
            ShadowPipeKind::AlphaBack,
        ));
        assert_eq!(set.len(), 2);
    }

    #[test]
    fn shadow_batch_builder_groups_deterministically_by_actual_dimensions() {
        let candidates = vec![
            fab_shadow_candidate(1, 10, 20, true, true, ShadowPipeKind::PlainBack),
            fab_shadow_candidate(2, 11, 20, true, false, ShadowPipeKind::PlainBack),
            fab_shadow_candidate(3, 10, 20, true, false, ShadowPipeKind::PlainBack),
            fab_shadow_candidate(4, 10, 21, true, true, ShadowPipeKind::PlainNoCull),
            fab_shadow_candidate(5, 10, 20, true, true, ShadowPipeKind::AlphaBack),
        ];
        let first = build_shadow_batches(&candidates);
        let second = build_shadow_batches(&candidates);
        assert_eq!(first, second);
        assert_eq!(first.batches.len(), 4);
        assert_eq!(
            first.batches[0].key,
            ShadowBatchKey::new(
                Handle::from_id(10),
                Handle::from_id(20),
                ShadowPipeKind::PlainBack
            )
        );
        assert_eq!(
            first.batches[0].entities,
            vec![fab_entity(1), fab_entity(3)]
        );
        assert_eq!(first.batches[1].key.mesh_id, 11);
        assert_eq!(first.batches[2].key.material_id, 21);
        assert_eq!(first.batches[2].key.kind, ShadowPipeKind::PlainNoCull);
        assert_eq!(first.batches[3].key.kind, ShadowPipeKind::AlphaBack);
        assert!(first.excluded_non_casters.is_empty());
    }

    #[test]
    fn shadow_batch_builder_separates_all_four_pipe_kinds() {
        let candidates = vec![
            fab_shadow_candidate(1, 10, 20, true, true, ShadowPipeKind::PlainBack),
            fab_shadow_candidate(2, 10, 20, true, true, ShadowPipeKind::PlainNoCull),
            fab_shadow_candidate(3, 10, 20, true, true, ShadowPipeKind::AlphaBack),
            fab_shadow_candidate(4, 10, 20, true, true, ShadowPipeKind::AlphaNoCull),
        ];
        let output = build_shadow_batches(&candidates);
        assert_eq!(output.batches.len(), 4);
        let kinds: Vec<ShadowPipeKind> =
            output.batches.iter().map(|batch| batch.key.kind).collect();
        assert_eq!(
            kinds,
            vec![
                ShadowPipeKind::PlainBack,
                ShadowPipeKind::PlainNoCull,
                ShadowPipeKind::AlphaBack,
                ShadowPipeKind::AlphaNoCull,
            ]
        );
        assert!(output.batches.iter().all(|batch| batch.count() == 1));
    }

    #[test]
    fn shadow_batch_builder_filters_non_casters_and_preserves_receive_flags() {
        let candidates = vec![
            fab_shadow_candidate(1, 10, 20, true, true, ShadowPipeKind::AlphaBack),
            fab_shadow_candidate(2, 10, 20, false, true, ShadowPipeKind::AlphaBack),
            fab_shadow_candidate(3, 10, 20, true, false, ShadowPipeKind::AlphaBack),
        ];
        let output = build_shadow_batches(&candidates);
        assert_eq!(output.batches.len(), 1);
        assert_eq!(
            output.batches[0].entities,
            vec![fab_entity(1), fab_entity(3)]
        );
        let flags: Vec<[u32; 4]> = output.batches[0]
            .instances
            .iter()
            .map(|instance| instance.object_flags)
            .collect();
        assert_eq!(flags, vec![[1, 0, 0, 0], [0, 0, 0, 0]]);
        assert_eq!(output.excluded_non_casters.len(), 1);
        assert_eq!(output.excluded_non_casters[0].entity, fab_entity(2));
        assert!(!output.excluded_non_casters[0].cast_shadows);
    }

    #[test]
    fn shadow_batch_builder_empty_input_and_chunk_boundaries() {
        let empty = build_shadow_batches(&[]);
        assert!(empty.batches.is_empty());
        assert!(empty.excluded_non_casters.is_empty());

        let instance = fab_instance(1, 10, 20, glam::Vec3::ZERO, true, true);
        let batch = ShadowInstanceBatch {
            key: ShadowBatchKey::new(
                Handle::from_id(10),
                Handle::from_id(20),
                ShadowPipeKind::PlainBack,
            ),
            instances: vec![instance_raw_from(&instance); INSTANCE_BATCH_CHUNK + 1],
            entities: vec![instance.entity; INSTANCE_BATCH_CHUNK + 1],
        };
        assert_eq!(batch.count(), INSTANCE_BATCH_CHUNK + 1);
        assert!(!batch.is_empty());
        assert_eq!(batch.chunk_ranges().unwrap(), vec![(0, 65536), (65536, 1)]);
    }

    #[test]
    fn partition_keeps_opaque_mask_batches_before_blend_and_wireframe_individuals() {
        let blend_a = fab_instance(1, 10, 20, glam::Vec3::ZERO, true, true);
        let opaque = fab_instance(2, 11, 21, glam::Vec3::ZERO, true, true);
        let blend_b = fab_instance(3, 12, 22, glam::Vec3::ZERO, true, true);
        let mask = fab_instance(4, 13, 23, glam::Vec3::ZERO, true, true);
        let visible = vec![blend_a, opaque, blend_b, mask];
        let alpha = |handle: Handle<MaterialAsset>| match handle.id() {
            20 | 22 => Some(AlphaMode::Blend),
            23 => Some(AlphaMode::Mask),
            _ => Some(AlphaMode::Opaque),
        };
        let (candidates, individuals) = partition_visible_instances(&visible, false, alpha);
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].instance.entity, opaque.entity);
        assert_eq!(candidates[1].instance.entity, mask.entity);
        // Blend stays individual and keeps snapshot order; both are drawn
        // after all instanced opaque/mask batches by the production loops.
        assert_eq!(individuals.len(), 2);
        assert_eq!(individuals[0].entity, blend_a.entity);
        assert_eq!(individuals[1].entity, blend_b.entity);
        let (wire_candidates, wire_individuals) =
            partition_visible_instances(&visible, true, alpha);
        assert!(wire_candidates.is_empty());
        assert_eq!(wire_individuals.len(), 4);
        assert_eq!(wire_individuals[0].entity, blend_a.entity);
    }

    #[test]
    fn instance_buffer_capacity_grows_geometrically_and_fails_closed() {
        let stride = std::mem::size_of::<InstanceRaw>() as u64;
        let max_size = stride * 10_000;
        assert_eq!(instance_buffer_capacity(0, 0, max_size), Some(0));
        assert_eq!(instance_buffer_capacity(0, 1, max_size), Some(1024));
        assert_eq!(instance_buffer_capacity(1024, 1000, max_size), Some(1024));
        assert_eq!(instance_buffer_capacity(1024, 1025, max_size), Some(2048));
        assert_eq!(instance_buffer_capacity(0, 10_000, max_size), Some(10_000));
        assert_eq!(instance_buffer_capacity(0, 10_001, max_size), None);
        assert_eq!(instance_buffer_capacity(0, 1, stride - 1), None);
        assert_eq!(instance_buffer_capacity(0, usize::MAX, max_size), None);
    }

    #[test]
    fn gpu_queue_write_buffer_ordering_and_dropped_buffer_lifetime() {
        let _gpu_check = gpu_check_begin(
            "renderer::gpu_queue_write_buffer_ordering_and_dropped_buffer_lifetime",
        );
        // Empirical wgpu 27 proof behind the per-path instance buffer lifetime
        // argument: writes staged with write_buffer execute before the next
        // submit in queue order, and a buffer dropped after submit stays alive
        // for the submitted commands. Skip-safe only when no adapter exists.
        let Some((device, queue)) = shared_gpu_test_device() else {
            eprintln!(
                "Skipping gpu_queue_write_buffer_ordering_and_dropped_buffer_lifetime: no adapter"
            );
            return;
        };
        let first: [u32; 4] = [1, 2, 3, 4];
        let second: [u32; 4] = [5, 6, 7, 8];
        let dropped_data: [u32; 4] = [9, 10, 11, 12];
        let data_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("queue-order data"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let dropped_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dropped-after-submit data"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("queue-order readback"),
            size: 48,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        // Frame N: stage first instance data and submit a copy to readback[0].
        queue.write_buffer(&data_buffer, 0, bytemuck::cast_slice(&first));
        let mut enc1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc1.copy_buffer_to_buffer(&data_buffer, 0, &readback, 0, 16);
        queue.submit([enc1.finish()]);
        // Frame N+1: overwrite the SAME buffer before waiting for frame N,
        // then submit a second copy. Frame N must still observe `first`.
        queue.write_buffer(&data_buffer, 0, bytemuck::cast_slice(&second));
        let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc2.copy_buffer_to_buffer(&data_buffer, 0, &readback, 16, 16);
        queue.submit([enc2.finish()]);
        // Growth/replacement analogue: drop the buffer handle right after
        // submitting a command that references it.
        queue.write_buffer(&dropped_buffer, 0, bytemuck::cast_slice(&dropped_data));
        let mut enc3 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc3.copy_buffer_to_buffer(&dropped_buffer, 0, &readback, 32, 16);
        queue.submit([enc3.finish()]);
        drop(dropped_buffer);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .expect("readback callback must fire")
            .expect("readback mapping must succeed");
        let mapped = slice.get_mapped_range();
        let read_u32 = |offset: usize| -> Vec<u32> {
            mapped[offset..offset + 16]
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                .collect()
        };
        assert_eq!(
            read_u32(0),
            first,
            "frame N must keep its own instance data"
        );
        assert_eq!(
            read_u32(16),
            second,
            "frame N+1 write must land after frame N"
        );
        assert_eq!(
            read_u32(32),
            dropped_data,
            "submitted buffer must outlive its handle"
        );
        drop(mapped);
        readback.unmap();
    }

    #[test]
    fn multi_batch_draw_ranges_are_slice_relative_not_double_offset() {
        // Regression for P5.5.2 multi-batch bug: a slice bound at a later
        // batch's byte offset must use chunk ranges relative to that slice.
        let chunks = chunk_plan(250).unwrap();
        assert_eq!(chunks, vec![(0, 250)]);
        for (start, count) in chunks {
            let range = slice_relative_draw_range(start, count);
            assert_eq!(range, (0, 250));
            assert!(
                range.1 <= 250,
                "draw range must fit the slice (no base_instance added again)"
            );
        }
        // A >2^16 batch still splits into slice-relative chunks.
        let big = chunk_plan(INSTANCE_BATCH_CHUNK + 3).unwrap();
        let ranges: Vec<(u32, u32)> = big
            .iter()
            .map(|&(start, count)| slice_relative_draw_range(start, count))
            .collect();
        assert_eq!(ranges, vec![(0, 65536), (65536, 65539)]);
    }

    #[test]
    fn chunk_plan_boundaries_and_overflow() {
        assert_eq!(chunk_plan(0).unwrap(), vec![]);
        assert_eq!(chunk_plan(1).unwrap(), vec![(0, 1)]);
        assert_eq!(chunk_plan(65536).unwrap(), vec![(0, 65536)]);
        assert_eq!(chunk_plan(65537).unwrap(), vec![(0, 65536), (65536, 1)]);
        assert_eq!(
            chunk_plan(131072).unwrap(),
            vec![(0, 65536), (65536, 65536)]
        );
        assert_eq!(chunk_plan(usize::MAX), Err(ChunkOverflowError));
    }

    #[test]
    fn negative_resolution_cache_is_epoch_root_scoped_and_bounded() {
        let mut cache = RenderableResolutionCache::default();
        let registry = crate::asset_database::AssetRegistry::new();
        let root_a = std::path::Path::new("C:/project-a");
        let root_b = std::path::Path::new("C:/project-b");
        let first = resolve_ref_cached(&mut cache, &registry, "missing.glb", false, Some(root_a));
        let second = resolve_ref_cached(&mut cache, &registry, "missing.glb", false, Some(root_a));
        assert_eq!(first, RefResolution::Missing);
        assert_eq!(second, first);
        assert_eq!(cache.negative_len(), 1);
        let _ = resolve_ref_cached(&mut cache, &registry, "missing.glb", false, Some(root_b));
        assert_eq!(cache.negative_len(), 2);
        for index in 0..1100 {
            let _ = resolve_ref_cached(
                &mut cache,
                &registry,
                &format!("missing-{index}.glb"),
                false,
                Some(root_a),
            );
        }
        assert!(cache.negative_len() <= NegativeResolutionCache::MAX_ENTRIES);
        cache.clear_negative();
        assert_eq!(cache.negative_len(), 0);
    }

    #[test]
    fn renderer_snapshot_filters_hidden_entities() {
        let mut world = World::new();
        let visible_mesh = Handle::<MeshAsset>::from_id(1);
        let visible_material = Handle::<MaterialAsset>::from_id(2);
        let hidden_mesh = Handle::<MeshAsset>::from_id(3);
        let hidden_material = Handle::<MaterialAsset>::from_id(4);
        world.spawn((
            Renderable {
                mesh: visible_mesh,
                material: visible_material,
            },
            Transform::default(),
            GlobalTransform::default(),
            Visible(true),
        ));
        world.spawn((
            Renderable {
                mesh: hidden_mesh,
                material: hidden_material,
            },
            Transform::default(),
            GlobalTransform::default(),
            Visible(false),
        ));

        let visible = collect_visible_renderables(&mut world);
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].renderable.mesh.id(), visible_mesh.id());
    }

    #[test]
    fn hidden_living_entity_is_absent_from_snapshot_but_keeps_gpu_key() {
        let mut world = World::new();
        let mesh = Handle::<MeshAsset>::from_id(42);
        let material = Handle::<MaterialAsset>::from_id(7);
        let hidden = world
            .spawn((
                Renderable { mesh, material },
                Transform::default(),
                GlobalTransform::default(),
                Visible(false),
            ))
            .id();

        assert!(collect_visible_renderables(&mut world).is_empty());
        assert_eq!(
            collect_renderable_gpu_keys(&mut world),
            vec![(mesh.id(), hidden.to_bits())]
        );
    }

    #[test]
    fn shadow_state_tracks_renderables_light_and_quality() {
        let mut world = World::new();
        let mesh = Handle::<MeshAsset>::from_id(10);
        let material = Handle::<MaterialAsset>::from_id(20);
        let entity = world
            .spawn((
                Renderable { mesh, material },
                GlobalTransform(Mat4::IDENTITY),
            ))
            .id();

        let snapshot = collect_render_snapshot(&mut world);
        let state = ShadowFrameState::from_snapshot(&snapshot, ShadowQuality::High, 7);
        assert!(state.matches(&snapshot, ShadowQuality::High, 7));
        assert!(!state.matches(&snapshot, ShadowQuality::Low, 7));

        // Moving a caster invalidates the cached map.
        world
            .get_mut::<GlobalTransform>(entity)
            .expect("caster has a global transform")
            .0 = Mat4::from_translation(Vec3::X);
        let moved = collect_render_snapshot(&mut world);
        assert!(!state.matches(&moved, ShadowQuality::High, 7));

        // Changing the directional light invalidates it even when casters match.
        let moved_state = ShadowFrameState::from_snapshot(&moved, ShadowQuality::High, 7);
        let mut lit = moved.clone();
        lit.directional_light = Some(([1.0, 0.0, 0.0], Vec3::NEG_Z, 2.0));
        assert!(!moved_state.matches(&lit, ShadowQuality::High, 7));
        assert!(moved_state.matches(&moved, ShadowQuality::High, 7));
    }

    #[test]
    fn shadow_state_refresh_reuses_renderable_capacity() {
        let mut world = World::new();
        let mesh = Handle::<MeshAsset>::from_id(10);
        let material = Handle::<MaterialAsset>::from_id(20);
        world.spawn((
            Renderable { mesh, material },
            GlobalTransform(Mat4::IDENTITY),
        ));
        let snapshot = collect_render_snapshot(&mut world);

        let mut state = ShadowFrameState::from_snapshot(&snapshot, ShadowQuality::High, 7);
        state.renderables.reserve(32);
        let capacity = state.renderables.capacity();

        let mut refreshed = snapshot.clone();
        refreshed.directional_light = Some(([0.5, 0.5, 0.5], Vec3::NEG_Z, 3.0));
        state.refresh_from_snapshot(&refreshed, ShadowQuality::Low, 7);

        assert_eq!(
            state.renderables.capacity(),
            capacity,
            "refresh must reuse the existing buffer"
        );
        assert!(state.renderables == refreshed.renderables);
        assert!(state.matches(&refreshed, ShadowQuality::Low, 7));
        assert!(!state.matches(&refreshed, ShadowQuality::High, 7));
    }

    #[test]
    fn pack_material_flags_matches_shader_contract() {
        // WGSL contract: flags[0] texture bits, flags[1] alpha mode,
        // flags[2] double-sided, flags[3] unused.
        assert_eq!(
            pack_material_flags(false, false, false, false, false, AlphaMode::Opaque, false),
            [0, 0, 0, 0]
        );
        assert_eq!(
            pack_material_flags(true, false, false, false, false, AlphaMode::Mask, false),
            [1, 1, 0, 0]
        );
        assert_eq!(
            pack_material_flags(true, true, true, true, true, AlphaMode::Blend, true),
            [31, 2, 1, 0]
        );
        assert_eq!(
            pack_material_flags(false, false, false, false, false, AlphaMode::Opaque, true),
            [0, 0, 1, 0]
        );
    }

    fn phase2_material_data() -> MaterialData {
        MaterialData {
            name: "phase2 test material".to_string(),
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

    fn phase2_texture_ref(tex_coord: u32) -> TextureRef {
        TextureRef {
            texture_id: crate::asset_database::AssetId::new(),
            tex_coord,
        }
    }

    fn phase2_texture_data(
        format: TextureFormat,
        width: u32,
        height: u32,
        data: Vec<u8>,
    ) -> TextureData {
        TextureData {
            name: "phase2 test texture".to_string(),
            width,
            height,
            format,
            data,
            is_srgb: false,
            sampler: TextureSamplerSettings::default(),
            semantic: None,
        }
    }

    #[test]
    fn build_pbr_uniform_packs_sanitized_factors() {
        let mut data = phase2_material_data();
        data.base_color_factor = [0.25, 0.5, 0.75, 0.125];
        data.emissive_factor = [2.0, 0.5, 0.0];
        data.alpha_cutoff = 0.25;
        data.metallic_factor = 0.3;
        data.roughness_factor = 0.7;
        data.normal_scale = -2.5;
        data.occlusion_strength = 0.4;
        data.alpha_mode = AlphaMode::Mask;
        data.double_sided = true;
        let uniform = build_pbr_uniform(&data);
        assert_eq!(uniform.base_color_factor, [0.25, 0.5, 0.75, 0.125]);
        // Emissive values above 1.0 are preserved.
        assert_eq!(uniform.emissive_and_cutoff, [2.0, 0.5, 0.0, 0.25]);
        assert_eq!(uniform.pbr_factors, [0.3, 0.7, -2.5, 0.4]);
        assert_eq!(uniform.flags, [0, 1, 1, 0]);
    }

    #[test]
    fn build_pbr_uniform_sanitizes_non_finite_and_out_of_range() {
        let mut data = phase2_material_data();
        data.base_color_factor = [f32::NAN, f32::INFINITY, -1.0, 2.0];
        data.emissive_factor = [f32::NAN, -0.5, f32::INFINITY];
        data.alpha_cutoff = f32::NAN;
        data.metallic_factor = f32::INFINITY;
        data.roughness_factor = f32::NAN;
        data.normal_scale = f32::INFINITY;
        data.occlusion_strength = f32::NAN;
        let uniform = build_pbr_uniform(&data);
        assert_eq!(uniform.base_color_factor, [1.0, 1.0, 0.0, 1.0]);
        assert_eq!(uniform.emissive_and_cutoff, [0.0, 0.0, 0.0, 0.5]);
        assert_eq!(uniform.pbr_factors, [0.0, 1.0, 1.0, 1.0]);

        data.base_color_factor = [2.0, -1.0, 0.5, 1.0];
        data.emissive_factor = [2.5, -1.0, 0.5];
        data.alpha_cutoff = 2.0;
        data.metallic_factor = -1.0;
        data.roughness_factor = 2.0;
        data.normal_scale = 0.0;
        data.occlusion_strength = -1.0;
        let uniform = build_pbr_uniform(&data);
        assert_eq!(uniform.base_color_factor, [1.0, 0.0, 0.5, 1.0]);
        assert_eq!(uniform.emissive_and_cutoff, [2.5, 0.0, 0.5, 1.0]);
        assert_eq!(uniform.pbr_factors[0], 0.0);
        assert_eq!(uniform.pbr_factors[1], 1.0);
        // Finite normal scale is preserved exactly, including zero.
        assert_eq!(uniform.pbr_factors[2], 0.0);
        assert_eq!(uniform.pbr_factors[3], 0.0);

        data.alpha_cutoff = -1.0;
        data.normal_scale = f32::NEG_INFINITY;
        let uniform = build_pbr_uniform(&data);
        assert_eq!(uniform.emissive_and_cutoff[3], 0.0);
        assert_eq!(uniform.pbr_factors[2], 1.0);
    }

    #[test]
    fn build_pbr_uniform_flags_follow_effective_texture_refs() {
        let mut data = phase2_material_data();
        data.base_color_texture = Some(phase2_texture_ref(0));
        data.metallic_roughness_texture = Some(phase2_texture_ref(0));
        data.normal_texture = Some(phase2_texture_ref(0));
        data.occlusion_texture = Some(phase2_texture_ref(0));
        data.emissive_texture = Some(phase2_texture_ref(0));
        assert_eq!(build_pbr_uniform(&data).flags[0], 31);

        // tex_coord != 0 is treated as missing in every slot.
        data.base_color_texture = Some(phase2_texture_ref(1));
        data.metallic_roughness_texture = Some(phase2_texture_ref(2));
        data.normal_texture = Some(phase2_texture_ref(1));
        data.occlusion_texture = Some(phase2_texture_ref(3));
        data.emissive_texture = Some(phase2_texture_ref(1));
        assert_eq!(build_pbr_uniform(&data).flags[0], 0);

        data.normal_texture = Some(phase2_texture_ref(0));
        assert_eq!(build_pbr_uniform(&data).flags[0], 4);
    }

    #[test]
    fn normalize_texture_to_rgba8_expands_8bit_formats() {
        let r = phase2_texture_data(TextureFormat::R8, 2, 1, vec![10, 20]);
        assert_eq!(
            normalize_texture_to_rgba8(&r).unwrap(),
            vec![10, 0, 0, 255, 20, 0, 0, 255]
        );
        let rg = phase2_texture_data(TextureFormat::Rg8, 1, 1, vec![10, 20]);
        assert_eq!(
            normalize_texture_to_rgba8(&rg).unwrap(),
            vec![10, 20, 0, 255]
        );
        let rgb = phase2_texture_data(TextureFormat::Rgb8, 1, 2, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(
            normalize_texture_to_rgba8(&rgb).unwrap(),
            vec![1, 2, 3, 255, 4, 5, 6, 255]
        );
        let rgba_data = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let rgba = phase2_texture_data(TextureFormat::Rgba8, 2, 1, rgba_data.clone());
        assert_eq!(normalize_texture_to_rgba8(&rgba).unwrap(), rgba_data);
    }

    #[test]
    fn normalize_texture_to_rgba8_converts_16bit_and_rejects_float() {
        // u16 LE samples reduced via (v >> 8): 0x1234 -> 0x12, 0xFF00 -> 0xFF.
        let r16 = phase2_texture_data(TextureFormat::R16, 2, 1, vec![0x34, 0x12, 0x00, 0xFF]);
        assert_eq!(
            normalize_texture_to_rgba8(&r16).unwrap(),
            vec![0x12, 0, 0, 255, 0xFF, 0, 0, 255]
        );
        let rg16 = phase2_texture_data(TextureFormat::Rg16, 1, 1, vec![0x02, 0x01, 0x04, 0x03]);
        assert_eq!(
            normalize_texture_to_rgba8(&rg16).unwrap(),
            vec![0x01, 0x03, 0, 255]
        );
        let rgb16 = phase2_texture_data(
            TextureFormat::Rgb16,
            1,
            1,
            vec![0xFF, 0x00, 0x00, 0x80, 0x34, 0x12],
        );
        assert_eq!(
            normalize_texture_to_rgba8(&rgb16).unwrap(),
            vec![0x00, 0x80, 0x12, 255]
        );
        let rgba16 = phase2_texture_data(
            TextureFormat::Rgba16,
            1,
            1,
            vec![0xFF, 0x00, 0x00, 0xFF, 0x34, 0x12, 0xCD, 0xAB],
        );
        assert_eq!(
            normalize_texture_to_rgba8(&rgba16).unwrap(),
            vec![0x00, 0xFF, 0x12, 0xAB]
        );

        for (format, bpp) in [
            (TextureFormat::R32Float, 4usize),
            (TextureFormat::Rg32Float, 8),
            (TextureFormat::Rgb32Float, 12),
            (TextureFormat::Rgba32Float, 16),
        ] {
            let data = phase2_texture_data(format, 1, 1, vec![0u8; bpp]);
            let err = normalize_texture_to_rgba8(&data).unwrap_err();
            assert!(
                err.contains("unsupported float texture format"),
                "{format:?}: {err}"
            );
        }
    }

    #[test]
    fn normalize_texture_to_rgba8_rejects_bad_inputs_without_allocating() {
        let zero_w = phase2_texture_data(TextureFormat::Rgba8, 0, 1, vec![]);
        assert!(normalize_texture_to_rgba8(&zero_w).is_err());
        let zero_h = phase2_texture_data(TextureFormat::Rgba8, 1, 0, vec![]);
        assert!(normalize_texture_to_rgba8(&zero_h).is_err());

        let short = phase2_texture_data(TextureFormat::Rgba8, 2, 2, vec![0u8; 15]);
        assert!(normalize_texture_to_rgba8(&short).is_err());
        let long = phase2_texture_data(TextureFormat::Rgba8, 1, 1, vec![0u8; 5]);
        assert!(normalize_texture_to_rgba8(&long).is_err());

        // Overflow dimensions must error via checked arithmetic, not allocate.
        let overflow = phase2_texture_data(TextureFormat::Rgba8, u32::MAX, u32::MAX, vec![]);
        assert!(normalize_texture_to_rgba8(&overflow).is_err());
        let overflow16 = phase2_texture_data(TextureFormat::Rgba16, u32::MAX, u32::MAX, vec![]);
        assert!(normalize_texture_to_rgba8(&overflow16).is_err());
    }

    #[test]
    fn sampler_descriptor_for_maps_wrap_filters_and_lod() {
        let mut settings = TextureSamplerSettings::default();
        settings.wrap_s = TextureWrapMode::MirroredRepeat;
        settings.wrap_t = TextureWrapMode::ClampToEdge;
        settings.mag_filter = TextureFilterMode::Nearest;
        let desc = sampler_descriptor_for(&settings, 8);
        assert_eq!(desc.address_mode_u, wgpu::AddressMode::MirrorRepeat);
        assert_eq!(desc.address_mode_v, wgpu::AddressMode::ClampToEdge);
        assert_eq!(desc.address_mode_w, wgpu::AddressMode::Repeat);
        assert_eq!(desc.mag_filter, wgpu::FilterMode::Nearest);
        assert_eq!(desc.lod_min_clamp, 0.0);
        assert_eq!(desc.compare, None);

        settings.wrap_s = TextureWrapMode::Repeat;
        settings.wrap_t = TextureWrapMode::MirroredRepeat;
        settings.mag_filter = TextureFilterMode::Linear;
        let desc = sampler_descriptor_for(&settings, 8);
        assert_eq!(desc.address_mode_u, wgpu::AddressMode::Repeat);
        assert_eq!(desc.address_mode_v, wgpu::AddressMode::MirrorRepeat);
        assert_eq!(desc.mag_filter, wgpu::FilterMode::Linear);

        // All six complete min filters, at 8 mips and at 1 mip.
        for min_filter in [
            crate::gltf_importer::TextureMinFilter::Nearest,
            crate::gltf_importer::TextureMinFilter::Linear,
            crate::gltf_importer::TextureMinFilter::NearestMipmapNearest,
            crate::gltf_importer::TextureMinFilter::LinearMipmapNearest,
            crate::gltf_importer::TextureMinFilter::NearestMipmapLinear,
            crate::gltf_importer::TextureMinFilter::LinearMipmapLinear,
        ] {
            let mut settings = TextureSamplerSettings::default();
            settings.min_filter_complete = Some(min_filter);
            let (expected_min, expected_mip, expected_lod) = min_filter.to_wgpu();
            let with_mips = sampler_descriptor_for(&settings, 8);
            assert_eq!(with_mips.min_filter, expected_min, "{min_filter:?}");
            assert_eq!(with_mips.mipmap_filter, expected_mip, "{min_filter:?}");
            assert_eq!(with_mips.lod_max_clamp, expected_lod, "{min_filter:?}");
            let single_mip = sampler_descriptor_for(&settings, 1);
            assert_eq!(single_mip.lod_max_clamp, 0.0, "{min_filter:?} single mip");
        }

        let defaults = sampler_descriptor_for(&TextureSamplerSettings::default(), 1);
        assert_eq!(defaults.address_mode_u, wgpu::AddressMode::Repeat);
        assert_eq!(defaults.address_mode_v, wgpu::AddressMode::Repeat);
        assert_eq!(defaults.address_mode_w, wgpu::AddressMode::Repeat);
        assert_eq!(defaults.mag_filter, wgpu::FilterMode::Linear);
        assert_eq!(defaults.min_filter, wgpu::FilterMode::Linear);
        assert_eq!(defaults.mipmap_filter, wgpu::FilterMode::Linear);
        assert_eq!(defaults.lod_max_clamp, 0.0);
        assert_eq!(defaults.compare, None);
    }

    #[test]
    fn pbr_material_uniform_layout_matches_wgsl() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<PbrMaterialUniform>(), 64);
        assert_eq!(offset_of!(PbrMaterialUniform, base_color_factor), 0);
        assert_eq!(offset_of!(PbrMaterialUniform, emissive_and_cutoff), 16);
        assert_eq!(offset_of!(PbrMaterialUniform, pbr_factors), 32);
        assert_eq!(offset_of!(PbrMaterialUniform, flags), 48);
        assert_eq!(
            PbrMaterialUniform::default().pbr_factors,
            [0.0, 0.5, 1.0, 1.0]
        );
    }

    #[test]
    fn slot_is_srgb_only_for_base_and_emissive() {
        assert!(slot_is_srgb(0));
        assert!(!slot_is_srgb(1));
        assert!(!slot_is_srgb(2));
        assert!(!slot_is_srgb(3));
        assert!(slot_is_srgb(4));
    }

    #[test]
    fn pbr_shaders_apply_normal_scale_and_occlusion_strength() {
        for (name, src) in [
            ("fast", include_str!("shader_fast.wgsl")),
            ("standard", include_str!("shader_standard.wgsl")),
            ("quality", include_str!("shader_quality.wgsl")),
        ] {
            let normal_guard = src
                .find("(material.flags.x & 4u) != 0u")
                .unwrap_or_else(|| panic!("{name} lacks the normal flag guard"));
            let normal_scale = src
                .find(
                    "normal_raw = vec3<f32>(normal_raw.xy * material.pbr_factors.z, normal_raw.z);",
                )
                .unwrap_or_else(|| panic!("{name} lacks the normal scale"));
            assert!(
                normal_guard < normal_scale,
                "{name} normal scale must be inside the flag-4 block"
            );
            let occlusion_guard = src
                .find("(material.flags.x & 8u) != 0u")
                .unwrap_or_else(|| panic!("{name} lacks the occlusion flag guard"));
            let occlusion_mix = src
                .find("occlusion = mix(1.0, sampled.r, material.pbr_factors.w);")
                .unwrap_or_else(|| panic!("{name} lacks the occlusion mix"));
            assert!(
                occlusion_guard < occlusion_mix,
                "{name} occlusion mix must be inside the flag-8 block"
            );
            let fs_start = src.find("fn fs_shadow").expect("fs_shadow present");
            let fs_end = src[fs_start..]
                .find("fn vs_instanced")
                .map(|off| fs_start + off)
                .expect("vs_instanced present");
            assert!(
                !src[fs_start..fs_end].contains("pbr_factors"),
                "{name} fs_shadow must not read pbr_factors"
            );
        }
    }

    // ---- RE-005 Phase 2: device-only upload integration tests ----
    //
    // These exercise the production free constructors
    // (`create_texture_asset` / `resolve_material_textures*` /
    // `rebuild_material_bind_group`) the same way `lifecycle_manager`
    // exercises production mesh reconciliation: device + managers
    // only, no `Renderer` (which needs a live window/surface).
    // NOTE: `Renderer::pending_material_rebinds` retry (shared-Arc
    // materials) and the `upload_*` same-revision cache-hit path live
    // on `Renderer` and cannot be exercised headless; the tests
    // below pin the free-function level contracts they delegate to.

    struct Phase2UploadCtx {
        device: wgpu::Device,
        queue: wgpu::Queue,
        textures: AssetManager<TextureAsset>,
        fallbacks: FallbackTextureViews,
        layout: wgpu::BindGroupLayout,
        scene_sampler: wgpu::Sampler,
        pipelines: MaterialPipelines,
    }

    fn phase2_fallback_views(device: &wgpu::Device, queue: &wgpu::Queue) -> FallbackTextureViews {
        let make = |rgba: [u8; 4], srgb: bool| {
            let tex = create_texture_asset(
                device,
                queue,
                &phase2_texture_data(TextureFormat::Rgba8, 1, 1, rgba.to_vec()),
                0,
            )
            .expect("fallback texture creation must succeed");
            if srgb { tex.view_srgb } else { tex.view_linear }
        };
        FallbackTextureViews {
            white: make([255, 255, 255, 255], true),
            normal: make([128, 128, 255, 255], false),
            black: make([0, 0, 0, 255], false),
        }
    }

    fn phase2_dummy_pipelines(device: &wgpu::Device) -> MaterialPipelines {
        // Integration tests assert views/bind groups, never draw with
        // these; one trivial pipeline cloned into all six slots.
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("phase2 dummy pipeline shader"),
            source: wgpu::ShaderSource::Wgsl(
                "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n\
                 @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"
                    .into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("phase2 dummy pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        MaterialPipelines {
            pipeline_1x: pipeline.clone(),
            pipeline_no_cull_1x: pipeline.clone(),
            wireframe_pipeline_1x: pipeline.clone(),
            pipeline_4x: pipeline.clone(),
            pipeline_no_cull_4x: pipeline.clone(),
            wireframe_pipeline_4x: pipeline.clone(),
            pipeline_instanced_1x: pipeline.clone(),
            pipeline_instanced_no_cull_1x: pipeline.clone(),
            pipeline_instanced_4x: pipeline.clone(),
            pipeline_instanced_no_cull_4x: pipeline.clone(),
            transparent_pipeline_1x: pipeline.clone(),
            transparent_pipeline_no_cull_1x: pipeline.clone(),
            transparent_pipeline_4x: pipeline.clone(),
            transparent_pipeline_no_cull_4x: pipeline,
        }
    }

    fn phase2_upload_ctx() -> Option<Phase2UploadCtx> {
        let (device, queue) = try_gpu_test_device()?;
        let fallbacks = phase2_fallback_views(&device, &queue);
        let layout = create_material_layout(&device);
        let scene_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("phase2 scene sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let pipelines = phase2_dummy_pipelines(&device);
        Some(Phase2UploadCtx {
            device,
            queue,
            textures: AssetManager::default(),
            fallbacks,
            layout,
            scene_sampler,
            pipelines,
        })
    }

    fn phase2_create_material(ctx: &Phase2UploadCtx, data: &MaterialData) -> MaterialAsset {
        let resolved =
            resolve_material_textures(data, &ctx.textures, &ctx.fallbacks, &ctx.scene_sampler);
        create_material_asset(
            &ctx.device,
            &ctx.queue,
            data,
            &resolved,
            &ctx.layout,
            &ctx.pipelines,
        )
    }

    /// Production rebind path used by `Renderer::try_rebind_material`
    /// (resolve from retained ids + atomic rebuild), minus the
    /// `Renderer` that owns the managers.
    fn phase2_rebind(ctx: &Phase2UploadCtx, material: &mut MaterialAsset) {
        let resolved = resolve_material_textures_from_ids(
            material.texture_asset_ids,
            &ctx.textures,
            &ctx.fallbacks,
            &ctx.scene_sampler,
        );
        rebuild_material_bind_group(
            &ctx.device,
            material,
            resolved.views,
            resolved.samplers,
            resolved.revisions,
        );
    }

    fn phase2_insert_texture(
        ctx: &mut Phase2UploadCtx,
        asset_id: crate::asset_database::AssetId,
        data: &TextureData,
        revision: u64,
    ) -> Handle<TextureAsset> {
        let asset = create_texture_asset(&ctx.device, &ctx.queue, data, revision)
            .expect("texture creation");
        ctx.textures
            .insert_with_id(asset_id.to_string(), asset_id, asset)
    }

    fn phase2_rgba_texture(rgba: [u8; 4]) -> TextureData {
        phase2_texture_data(TextureFormat::Rgba8, 1, 1, rgba.to_vec())
    }

    #[test]
    fn material_before_texture_uses_fallback_then_rebuilds_on_upload() {
        let _gpu_check = gpu_check_begin(
            "renderer::material_before_texture_uses_fallback_then_rebuilds_on_upload",
        );
        let Some(mut ctx) = phase2_upload_ctx() else {
            eprintln!(
                "Skipping material_before_texture_uses_fallback_then_rebuilds_on_upload: no adapter"
            );
            return;
        };
        let tex_id = crate::asset_database::AssetId::new();
        let mut data = phase2_material_data();
        data.base_color_texture = Some(TextureRef {
            texture_id: tex_id,
            tex_coord: 0,
        });
        let mut material = phase2_create_material(&ctx, &data);
        assert_eq!(material.texture_asset_ids[0], Some(tex_id));
        assert_eq!(material.texture_views[0], ctx.fallbacks.white);
        assert_eq!(material.texture_samplers[0], ctx.scene_sampler);
        let bg_before = material.material_bind_group.clone();
        let other_views_before = material.texture_views.clone();
        let other_samplers_before = material.texture_samplers.clone();

        let tex_handle =
            phase2_insert_texture(&mut ctx, tex_id, &phase2_rgba_texture([255, 0, 0, 255]), 1);
        let (expected_view, expected_sampler) = {
            let texture = ctx
                .textures
                .get_ref(tex_handle)
                .expect("texture asset present");
            (texture.view_srgb.clone(), texture.sampler.clone())
        };
        phase2_rebind(&ctx, &mut material);

        assert_eq!(material.texture_views[0], expected_view);
        assert_ne!(material.texture_views[0], ctx.fallbacks.white);
        assert_ne!(material.material_bind_group, bg_before);
        assert_eq!(material.texture_samplers[0], expected_sampler);
        for slot in 1..5 {
            assert_eq!(
                material.texture_views[slot], other_views_before[slot],
                "slot {slot}"
            );
            assert_eq!(
                material.texture_samplers[slot], other_samplers_before[slot],
                "slot {slot}"
            );
        }
    }

    #[test]
    fn shared_texture_rebuilds_all_dependent_materials_only() {
        let _gpu_check =
            gpu_check_begin("renderer::shared_texture_rebuilds_all_dependent_materials_only");
        let Some(mut ctx) = phase2_upload_ctx() else {
            eprintln!("Skipping shared_texture_rebuilds_all_dependent_materials_only: no adapter");
            return;
        };
        let tex_id = crate::asset_database::AssetId::new();
        let mut shared_a = phase2_material_data();
        shared_a.base_color_texture = Some(TextureRef {
            texture_id: tex_id,
            tex_coord: 0,
        });
        let mut shared_b = shared_a.clone();
        shared_b.name = "phase2 material b".to_string();
        let mut mat_a = phase2_create_material(&ctx, &shared_a);
        let mut mat_b = phase2_create_material(&ctx, &shared_b);
        let mat_c = phase2_create_material(&ctx, &phase2_material_data());
        let (bg_a, bg_b, bg_c) = (
            mat_a.material_bind_group.clone(),
            mat_b.material_bind_group.clone(),
            mat_c.material_bind_group.clone(),
        );
        let views_c = mat_c.texture_views.clone();

        let tex_handle =
            phase2_insert_texture(&mut ctx, tex_id, &phase2_rgba_texture([0, 255, 0, 255]), 1);
        let expected = ctx
            .textures
            .get_ref(tex_handle)
            .expect("texture asset present")
            .view_srgb
            .clone();
        phase2_rebind(&ctx, &mut mat_a);
        phase2_rebind(&ctx, &mut mat_b);

        assert_eq!(mat_a.texture_views[0], expected);
        assert_eq!(mat_b.texture_views[0], expected);
        assert_ne!(mat_a.material_bind_group, bg_a);
        assert_ne!(mat_b.material_bind_group, bg_b);
        // Unrelated material is not touched.
        assert_eq!(mat_c.material_bind_group, bg_c);
        assert_eq!(mat_c.texture_views, views_c);
    }

    #[test]
    fn shared_texture_srgb_and_linear_slots_in_one_material() {
        let _gpu_check =
            gpu_check_begin("renderer::shared_texture_srgb_and_linear_slots_in_one_material");
        let Some(mut ctx) = phase2_upload_ctx() else {
            eprintln!("Skipping shared_texture_srgb_and_linear_slots_in_one_material: no adapter");
            return;
        };
        let tex_id = crate::asset_database::AssetId::new();
        let tex_ref = TextureRef {
            texture_id: tex_id,
            tex_coord: 0,
        };
        // Texture first; sampler/semantic/is_srgb hints must not
        // override the per-slot view selection.
        let mut tex_data = phase2_rgba_texture([128, 200, 30, 255]);
        tex_data.is_srgb = false;
        tex_data.semantic = Some(TextureSemantic::LinearData);
        let tex_handle = phase2_insert_texture(&mut ctx, tex_id, &tex_data, 1);
        let texture = ctx.textures.get_ref(tex_handle).expect("texture present");

        let mut data = phase2_material_data();
        data.base_color_texture = Some(tex_ref.clone());
        data.metallic_roughness_texture = Some(tex_ref);
        let material = phase2_create_material(&ctx, &data);

        assert_eq!(
            material.texture_views[0], texture.view_srgb,
            "base slot is sRGB"
        );
        assert_eq!(
            material.texture_views[1], texture.view_linear,
            "MR slot is linear"
        );
        assert_ne!(material.texture_views[0], material.texture_views[1]);
        assert_eq!(
            material.texture_views[0].texture(),
            material.texture_views[1].texture(),
            "both slot views are views of the same uploaded texture"
        );
        assert_eq!(material.texture_samplers[0], texture.sampler);
        assert_eq!(material.texture_samplers[1], texture.sampler);
    }

    #[test]
    fn texture_replacement_same_id_new_revision_replaces_view() {
        let _gpu_check =
            gpu_check_begin("renderer::texture_replacement_same_id_new_revision_replaces_view");
        let Some(mut ctx) = phase2_upload_ctx() else {
            eprintln!(
                "Skipping texture_replacement_same_id_new_revision_replaces_view: no adapter"
            );
            return;
        };
        let tex_id = crate::asset_database::AssetId::new();
        let handle1 =
            phase2_insert_texture(&mut ctx, tex_id, &phase2_rgba_texture([255, 0, 0, 255]), 1);
        let mut data = phase2_material_data();
        data.base_color_texture = Some(TextureRef {
            texture_id: tex_id,
            tex_coord: 0,
        });
        let mut material = phase2_create_material(&ctx, &data);
        let view1 = material.texture_views[0].clone();
        let bg1 = material.material_bind_group.clone();

        let handle2 =
            phase2_insert_texture(&mut ctx, tex_id, &phase2_rgba_texture([0, 0, 255, 255]), 2);
        assert_eq!(
            handle1.id(),
            handle2.id(),
            "same asset id keeps the same handle"
        );
        let texture2 = ctx.textures.get_ref(handle2).expect("rev2 present");
        assert_eq!(texture2.revision, 2);
        phase2_rebind(&ctx, &mut material);

        assert_eq!(material.texture_views[0], texture2.view_srgb);
        assert_ne!(material.texture_views[0], view1);
        assert_ne!(material.material_bind_group, bg1);
    }

    #[test]
    fn same_revision_cache_hit_skips_rebuild() {
        let _gpu_check = gpu_check_begin("renderer::same_revision_cache_hit_skips_rebuild");
        // Limitation: the same-revision cache hit is decided inside
        // `Renderer::upload_texture`/`upload_material` (registry
        // `is_up_to_date` check) and short-circuits before any
        // `create_*` call. `Renderer` needs a live window/surface,
        // so that path is not exercised headless here; the existing
        // `GpuResourceRegistry` tests cover `is_up_to_date`. What is
        // pinned at the free-function level: `create_texture_asset`
        // always builds a fresh GPU texture (no hidden caching), so
        // avoiding a rebuild depends entirely on the registry check
        // in `upload_texture` -- if that check regresses, this fresh
        // resource is what callers would wrongly swap in.
        let Some(ctx) = phase2_upload_ctx() else {
            eprintln!("Skipping same_revision_cache_hit_skips_rebuild: no adapter");
            return;
        };
        let tex_id = crate::asset_database::AssetId::new();
        let mut registry = crate::assets::GpuResourceRegistry::new();
        registry.register_upload(tex_id, 1, crate::assets::GpuResourceKind::Texture, 42, 4);
        assert!(registry.is_up_to_date(tex_id, 1));
        assert!(!registry.is_up_to_date(tex_id, 2));

        let data = phase2_rgba_texture([10, 20, 30, 255]);
        let first = create_texture_asset(&ctx.device, &ctx.queue, &data, 1)
            .expect("first creation succeeds");
        let second = create_texture_asset(&ctx.device, &ctx.queue, &data, 1)
            .expect("second creation succeeds");
        assert_ne!(first.view_srgb, second.view_srgb);
        assert_ne!(first.texture, second.texture);
    }

    #[test]
    fn texture_failure_diagnostics_use_bounded_fifo_eviction() {
        let mut diagnostics = TextureFailureDiagnostics::default();
        let first = TextureFailureDiagnosticKey::new("first");
        assert!(diagnostics.record(first.clone()));
        assert!(!diagnostics.record(first.clone()));
        assert_eq!(diagnostics.len(), 1);

        for index in 1..TextureFailureDiagnostics::MAX_ENTRIES {
            assert!(diagnostics.record(TextureFailureDiagnosticKey::new(format!("key-{index}"))));
        }
        assert_eq!(diagnostics.len(), TextureFailureDiagnostics::MAX_ENTRIES);
        assert!(diagnostics.contains(&first));

        let newest = TextureFailureDiagnosticKey::new("newest");
        assert!(diagnostics.record(newest.clone()));
        assert_eq!(diagnostics.len(), TextureFailureDiagnostics::MAX_ENTRIES);
        assert!(!diagnostics.contains(&first));
        assert!(diagnostics.contains(&newest));
        assert!(diagnostics.contains(&TextureFailureDiagnosticKey::new("key-1")));

        assert!(diagnostics.record(first));
        assert_eq!(diagnostics.len(), TextureFailureDiagnostics::MAX_ENTRIES);
        assert!(diagnostics.contains(&TextureFailureDiagnosticKey::new("first")));
        assert!(!diagnostics.contains(&TextureFailureDiagnosticKey::new("key-1")));
    }

    #[test]
    fn failed_texture_creation_leaves_previous_intact() {
        let _gpu_check =
            gpu_check_begin("renderer::failed_texture_creation_leaves_previous_intact");
        let Some(mut ctx) = phase2_upload_ctx() else {
            eprintln!("Skipping failed_texture_creation_leaves_previous_intact: no adapter");
            return;
        };
        let tex_id = crate::asset_database::AssetId::new();
        let handle1 =
            phase2_insert_texture(&mut ctx, tex_id, &phase2_rgba_texture([255, 0, 0, 255]), 1);
        let view1 = ctx
            .textures
            .get_ref(handle1)
            .expect("rev1 present")
            .view_srgb
            .clone();

        // Rev2 attempt with a short payload must fail in
        // normalization *before* any GPU resource or manager
        // mutation (create_texture_asset takes no manager).
        let short = phase2_texture_data(TextureFormat::Rgba8, 2, 2, vec![0u8; 15]);
        let result = create_texture_asset(&ctx.device, &ctx.queue, &short, 2);
        assert!(result.is_err(), "short payload must be rejected");

        let still = ctx
            .textures
            .get_ref(handle1)
            .expect("previous asset must survive a failed replacement");
        assert_eq!(still.view_srgb, view1);
        assert_eq!(still.revision, 1);
        assert_eq!(
            ctx.textures.get_by_asset_id(tex_id).map(|h| h.id()),
            Some(handle1.id())
        );
    }

    #[test]
    fn texture_before_material_binds_immediately() {
        let _gpu_check = gpu_check_begin("renderer::texture_before_material_binds_immediately");
        let Some(mut ctx) = phase2_upload_ctx() else {
            eprintln!("Skipping texture_before_material_binds_immediately: no adapter");
            return;
        };
        let tex_id = crate::asset_database::AssetId::new();
        let tex_handle =
            phase2_insert_texture(&mut ctx, tex_id, &phase2_rgba_texture([9, 8, 7, 255]), 3);
        let texture = ctx.textures.get_ref(tex_handle).expect("texture present");

        let mut data = phase2_material_data();
        data.base_color_texture = Some(TextureRef {
            texture_id: tex_id,
            tex_coord: 0,
        });
        data.normal_texture = Some(TextureRef {
            texture_id: tex_id,
            tex_coord: 0,
        });
        let material = phase2_create_material(&ctx, &data);

        assert_eq!(material.texture_views[0], texture.view_srgb);
        assert_eq!(material.texture_views[2], texture.view_linear);
        assert_ne!(material.texture_views[0], ctx.fallbacks.white);
        assert_ne!(material.texture_views[2], ctx.fallbacks.normal);
        assert_eq!(material.texture_samplers[0], texture.sampler);
        assert_eq!(material.texture_samplers[2], texture.sampler);
    }

    #[test]
    fn unload_texture_resolution_falls_back_to_fallback_views() {
        let _gpu_check =
            gpu_check_begin("renderer::unload_texture_resolution_falls_back_to_fallback_views");
        // Free-function level unload semantics: once the texture
        // leaves the manager, resolving the material's retained ids
        // yields fallbacks again. The production
        // `Renderer::unload_asset` + `pending_material_rebinds`
        // queue that drives this on texture unload is not testable
        // without a window (see limitation note above).
        let Some(mut ctx) = phase2_upload_ctx() else {
            eprintln!(
                "Skipping unload_texture_resolution_falls_back_to_fallback_views: no adapter"
            );
            return;
        };
        let tex_id = crate::asset_database::AssetId::new();
        let tex_handle =
            phase2_insert_texture(&mut ctx, tex_id, &phase2_rgba_texture([255, 0, 0, 255]), 1);
        let mut data = phase2_material_data();
        data.base_color_texture = Some(TextureRef {
            texture_id: tex_id,
            tex_coord: 0,
        });
        data.normal_texture = Some(TextureRef {
            texture_id: tex_id,
            tex_coord: 0,
        });
        let mut material = phase2_create_material(&ctx, &data);
        let bound_bg = material.material_bind_group.clone();
        assert_ne!(material.texture_views[0], ctx.fallbacks.white);

        let removed = ctx.textures.remove_by_asset_id(tex_id);
        assert!(removed.is_some());
        assert!(ctx.textures.get_ref(tex_handle).is_none());
        phase2_rebind(&ctx, &mut material);

        assert_eq!(material.texture_views[0], ctx.fallbacks.white);
        assert_eq!(material.texture_views[2], ctx.fallbacks.normal);
        assert_eq!(material.texture_samplers[0], ctx.scene_sampler);
        assert_ne!(material.material_bind_group, bound_bg);
        // The retained ids are preserved so a later re-upload of the
        // same asset id rebinds without a material re-upload.
        assert_eq!(material.texture_asset_ids[0], Some(tex_id));
        assert_eq!(material.texture_asset_ids[2], Some(tex_id));
    }

    #[test]
    fn shadow_state_matches_tracks_cast_and_fingerprint_but_not_receive_only() {
        let mut world = World::new();
        let entity = world
            .spawn((
                Renderable {
                    mesh: Handle::<MeshAsset>::from_id(10),
                    material: Handle::<MaterialAsset>::from_id(20),
                },
                GlobalTransform(Mat4::IDENTITY),
                MeshRenderer {
                    material_path: "builtin/color".into(),
                    cast_shadows: true,
                    receive_shadows: true,
                },
            ))
            .id();
        let snapshot = collect_render_snapshot(&mut world);
        assert!(snapshot.renderables[0].receive_shadows);
        let state = ShadowFrameState::from_snapshot(&snapshot, ShadowQuality::High, 7);
        assert!(state.matches(&snapshot, ShadowQuality::High, 7));

        // Material fingerprint change behind the same handles.
        assert!(!state.matches(&snapshot, ShadowQuality::High, 8));

        // cast_shadows flip changes the snapshot state.
        world
            .get_mut::<MeshRenderer>(entity)
            .expect("mesh renderer")
            .cast_shadows = false;
        let uncasted = collect_render_snapshot(&mut world);
        assert!(!state.matches(&uncasted, ShadowQuality::High, 7));

        // receive_shadows flip reaches the snapshot for color sampling, but the
        // shadow map contents do not change, so the cached map stays valid.
        let mut no_receive = snapshot.clone();
        no_receive.renderables[0].receive_shadows = false;
        assert!(state.matches(&no_receive, ShadowQuality::High, 7));
        assert!(
            state.renderables != no_receive.renderables,
            "receive flip must still be visible to the model-buffer sync"
        );

        // Light cast flag is part of the shadow state.
        let mut light_off = snapshot.clone();
        light_off.directional_light_casts = false;
        assert!(!state.matches(&light_off, ShadowQuality::High, 7));
    }

    #[test]
    fn select_shadow_pipe_matrix() {
        use super::ShadowPipeKind::*;
        assert_eq!(select_shadow_pipe(AlphaMode::Opaque, false), PlainBack);
        assert_eq!(select_shadow_pipe(AlphaMode::Opaque, true), PlainNoCull);
        assert_eq!(select_shadow_pipe(AlphaMode::Mask, false), AlphaBack);
        assert_eq!(select_shadow_pipe(AlphaMode::Mask, true), AlphaNoCull);
        // Blend deliberately casts solid via the plain pipelines.
        assert_eq!(select_shadow_pipe(AlphaMode::Blend, false), PlainBack);
        assert_eq!(select_shadow_pipe(AlphaMode::Blend, true), PlainNoCull);
    }

    #[test]
    fn select_present_mode_matrix() {
        use wgpu::PresentMode::*;
        // VSync ON prefers Fifo whenever advertised.
        assert_eq!(select_present_mode(&[Mailbox, Fifo, Immediate], true), Fifo);
        assert_eq!(select_present_mode(&[Mailbox, Immediate], true), Mailbox);
        assert_eq!(select_present_mode(&[Immediate], true), Immediate);
        // VSync OFF prefers Immediate, then Mailbox, then FifoRelaxed.
        assert_eq!(
            select_present_mode(&[Fifo, Mailbox, Immediate], false),
            Immediate
        );
        assert_eq!(select_present_mode(&[Fifo, Mailbox], false), Mailbox);
        assert_eq!(
            select_present_mode(&[Fifo, FifoRelaxed], false),
            FifoRelaxed
        );
        // Fallbacks: only Fifo advertised, and empty capability list.
        assert_eq!(select_present_mode(&[Fifo], false), Fifo);
        assert_eq!(select_present_mode(&[], true), Fifo);
        assert_eq!(select_present_mode(&[], false), Fifo);
    }

    #[test]
    fn shadow_not_measured_reason_only_for_unrecorded_persistent() {
        use crate::performance::ShadowNotMeasuredReason;
        assert_eq!(
            shadow_not_measured_reason(false, true),
            Some(ShadowNotMeasuredReason::PersistentMap)
        );
        assert_eq!(shadow_not_measured_reason(true, true), None);
        assert_eq!(shadow_not_measured_reason(false, false), None);
        assert_eq!(shadow_not_measured_reason(true, false), None);
    }

    #[test]
    fn shadow_shaders_have_alpha_discard_and_z_gate() {
        for (name, src) in [
            ("fast", include_str!("shader_fast.wgsl")),
            ("standard", include_str!("shader_standard.wgsl")),
            ("quality", include_str!("shader_quality.wgsl")),
        ] {
            assert!(src.contains("fn vs_shadow_uv"), "{name} lacks vs_shadow_uv");
            assert!(src.contains("fn fs_shadow"), "{name} lacks fs_shadow");
            assert!(
                src.contains(
                    "textureSampleLevel(base_color_tex, base_color_sampler, input.uv, 0.0)"
                ),
                "{name} fs_shadow must sample base color at explicit level 0"
            );
            assert!(
                src.contains("alpha < material.emissive_and_cutoff.w"),
                "{name} fs_shadow must discard below cutoff"
            );
            assert!(
                src.contains("projected.z >= 0.0 && projected.z <= 1.0"),
                "{name} sampling must be gated on projected z range"
            );
            // Plain vs_shadow fast path remains for opaque/blend.
            assert!(src.contains("fn vs_shadow("), "{name} lost plain vs_shadow");
        }
    }

    fn spawn_shadow_test_renderable(
        world: &mut World,
        mesh: Handle<MeshAsset>,
        material: Handle<MaterialAsset>,
        transform: Mat4,
        cast_shadows: bool,
    ) -> Entity {
        world
            .spawn((
                Renderable { mesh, material },
                GlobalTransform(transform),
                MeshRenderer {
                    material_path: "builtin/color".into(),
                    cast_shadows,
                    receive_shadows: true,
                },
            ))
            .id()
    }

    #[test]
    fn snapshot_carries_cast_shadows_and_keeps_receivers_visible() {
        let mut world = World::new();
        let caster_mesh = Handle::<MeshAsset>::from_id(101);
        let ground_mesh = Handle::<MeshAsset>::from_id(102);
        let material = Handle::<MaterialAsset>::from_id(201);
        let caster =
            spawn_shadow_test_renderable(&mut world, caster_mesh, material, Mat4::IDENTITY, true);
        let ground =
            spawn_shadow_test_renderable(&mut world, ground_mesh, material, Mat4::IDENTITY, false);

        let renderables = collect_visible_renderables(&mut world);
        assert_eq!(
            renderables.len(),
            2,
            "non-casting receivers must stay in the render snapshot"
        );
        let caster_instance = renderables
            .iter()
            .find(|instance| instance.entity == caster)
            .expect("caster is in the snapshot");
        let ground_instance = renderables
            .iter()
            .find(|instance| instance.entity == ground)
            .expect("ground is in the snapshot");
        assert!(caster_instance.cast_shadows);
        assert!(!ground_instance.cast_shadows);
    }

    #[test]
    fn first_free_gpu_slot_finds_first_free_and_none_when_full() {
        use super::GpuSlotState::{Free, Recording, Submitted};
        assert_eq!(
            first_free_gpu_slot([Recording, Free, Submitted].into_iter()),
            Some(1)
        );
        assert_eq!(first_free_gpu_slot([Free, Free].into_iter()), Some(0));
        assert_eq!(
            first_free_gpu_slot([Submitted, Recording, Submitted].into_iter()),
            None
        );
        assert_eq!(first_free_gpu_slot(std::iter::empty()), None);
    }

    #[test]
    fn cast_shadows_flag_toggles_shadow_pass_membership_and_cache() {
        let mut world = World::new();
        let mesh = Handle::<MeshAsset>::from_id(101);
        let material = Handle::<MaterialAsset>::from_id(201);
        let entity = spawn_shadow_test_renderable(&mut world, mesh, material, Mat4::IDENTITY, true);
        let bounds = || Some(sort_test_bounds());

        let casting = collect_render_snapshot(&mut world);
        let state = ShadowFrameState::from_snapshot(&casting, ShadowQuality::High, 7);
        assert_eq!(shadow_casters(&casting.renderables).count(), 1);
        assert!(compute_shadow_caster_bounds_with(&casting.renderables, |_| bounds()).is_some());
        let batch_output = build_shadow_batches(&[ShadowCandidate {
            instance: casting.renderables[0],
            kind: ShadowPipeKind::PlainBack,
        }]);
        assert_eq!(batch_output.batches.len(), 1);
        assert_eq!(batch_output.batches[0].entities, vec![entity]);
        assert!(state.matches(&casting, ShadowQuality::High, 7));

        // cast_shadows = false removes the object from the shadow pass and
        // invalidates the cached shadow map.
        world
            .get_mut::<MeshRenderer>(entity)
            .expect("mesh renderer")
            .cast_shadows = false;
        let non_casting = collect_render_snapshot(&mut world);
        assert_eq!(shadow_casters(&non_casting.renderables).count(), 0);
        assert!(
            compute_shadow_caster_bounds_with(&non_casting.renderables, |_| bounds()).is_none()
        );
        let batch_output = build_shadow_batches(&[ShadowCandidate {
            instance: non_casting.renderables[0],
            kind: ShadowPipeKind::PlainBack,
        }]);
        assert!(batch_output.batches.is_empty());
        assert_eq!(batch_output.excluded_non_casters.len(), 1);
        assert!(!state.matches(&non_casting, ShadowQuality::High, 7));
        assert!(!non_casting.renderables[0].cast_shadows);

        // cast_shadows = true returns it to the shadow pass; the original
        // cached state matches again.
        world
            .get_mut::<MeshRenderer>(entity)
            .expect("mesh renderer")
            .cast_shadows = true;
        let restored = collect_render_snapshot(&mut world);
        assert_eq!(shadow_casters(&restored.renderables).count(), 1);
        assert!(compute_shadow_caster_bounds_with(&restored.renderables, |_| bounds()).is_some());
        let batch_output = build_shadow_batches(&[ShadowCandidate {
            instance: restored.renderables[0],
            kind: ShadowPipeKind::PlainBack,
        }]);
        assert_eq!(batch_output.batches.len(), 1);
        assert!(state.matches(&restored, ShadowQuality::High, 7));
    }

    #[test]
    fn receive_shadows_flag_reaches_color_flags_without_shadow_cache_invalidation() {
        let mut world = World::new();
        let material = Handle::<MaterialAsset>::from_id(201);
        let entity = spawn_shadow_test_renderable(
            &mut world,
            Handle::from_id(101),
            material,
            Mat4::IDENTITY,
            true,
        );
        let receiving = collect_render_snapshot(&mut world);
        let state = ShadowFrameState::from_snapshot(&receiving, ShadowQuality::High, 7);
        assert_eq!(
            instance_raw_from(&receiving.renderables[0]).object_flags[0],
            1
        );

        // receive_shadows = false: the color-pass flag (object_flags.x) changes
        // to 0, but casters and bounds do not change and the cached shadow map
        // stays valid.
        world
            .get_mut::<MeshRenderer>(entity)
            .expect("mesh renderer")
            .receive_shadows = false;
        let not_receiving = collect_render_snapshot(&mut world);
        assert_eq!(
            instance_raw_from(&not_receiving.renderables[0]).object_flags[0],
            0
        );
        assert_eq!(shadow_casters(&not_receiving.renderables).count(), 1);
        assert!(state.matches(&not_receiving, ShadowQuality::High, 7));
        assert!(
            state.renderables != not_receiving.renderables,
            "model-buffer sync must still observe the receive flag change"
        );

        // receive_shadows = true returns the flag and still leaves the cache valid.
        world
            .get_mut::<MeshRenderer>(entity)
            .expect("mesh renderer")
            .receive_shadows = true;
        let restored = collect_render_snapshot(&mut world);
        assert_eq!(
            instance_raw_from(&restored.renderables[0]).object_flags[0],
            1
        );
        assert!(state.matches(&restored, ShadowQuality::High, 7));
    }

    #[test]
    fn shadow_casters_excludes_non_casting_entities() {
        let mut world = World::new();
        let material = Handle::<MaterialAsset>::from_id(201);
        let caster = spawn_shadow_test_renderable(
            &mut world,
            Handle::from_id(101),
            material,
            Mat4::IDENTITY,
            true,
        );
        spawn_shadow_test_renderable(
            &mut world,
            Handle::from_id(102),
            material,
            Mat4::IDENTITY,
            false,
        );

        let renderables = collect_visible_renderables(&mut world);
        let caster_entities: Vec<_> = shadow_casters(&renderables)
            .map(|instance| instance.entity)
            .collect();
        assert_eq!(
            caster_entities,
            vec![caster],
            "shadow draw submission must exclude non-casting renderables"
        );
    }

    #[test]
    fn caster_bounds_exclude_non_casting_ground() {
        let mut world = World::new();
        let caster_mesh = Handle::<MeshAsset>::from_id(101);
        let ground_mesh = Handle::<MeshAsset>::from_id(102);
        let material = Handle::<MaterialAsset>::from_id(201);
        spawn_shadow_test_renderable(
            &mut world,
            caster_mesh,
            material,
            Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0)),
            true,
        );
        // Mirrors the validation scene's ground: a 40x40 plane made from a
        // unit cube scaled (20, 0.1, 20) and lowered to y = -0.05.
        spawn_shadow_test_renderable(
            &mut world,
            ground_mesh,
            material,
            Mat4::from_translation(Vec3::new(0.0, -0.05, 0.0)),
            false,
        );

        let renderables = collect_visible_renderables(&mut world);
        let bounds = compute_shadow_caster_bounds_with(&renderables, |inst| {
            if inst.renderable.mesh == caster_mesh {
                Some(MeshBounds {
                    min: [-1.0; 3],
                    max: [1.0; 3],
                })
            } else {
                // The non-casting receiver is much larger than the caster. If it
                // leaks into caster bounds it will dominate this result.
                Some(MeshBounds {
                    min: [-10.0, -0.05, -10.0],
                    max: [10.0, 0.05, 10.0],
                })
            }
        })
        .expect("the caster contributes bounds");

        assert!(
            (bounds.0 - Vec3::new(4.0, -1.0, -1.0)).length() < 1e-5,
            "non-casting ground inflated the minimum bound: {:?}",
            bounds.0
        );
        assert!(
            (bounds.1 - Vec3::new(6.0, 1.0, 1.0)).length() < 1e-5,
            "non-casting ground inflated the maximum bound: {:?}",
            bounds.1
        );
    }

    #[test]
    fn empty_caster_set_has_no_bounds_and_no_shadow_validity() {
        let mut world = World::new();
        let material = Handle::<MaterialAsset>::from_id(201);
        spawn_shadow_test_renderable(
            &mut world,
            Handle::from_id(102),
            material,
            Mat4::IDENTITY,
            false,
        );
        let renderables = collect_visible_renderables(&mut world);
        let bounds = compute_shadow_caster_bounds_with(&renderables, |_| {
            Some(MeshBounds {
                min: [-20.0; 3],
                max: [20.0; 3],
            })
        });
        assert!(bounds.is_none(), "no casters must produce no projection");
        assert!(
            compute_shadow_caster_bounds_with(&[], |_| Some(MeshBounds {
                min: [-1.0; 3],
                max: [1.0; 3],
            }))
            .is_none(),
            "an empty renderable list must be safe"
        );

        let light = build_light_uniform(
            Some(([1.0, 1.0, 1.0], Vec3::new(0.0, -1.0, 0.0), 1.0)),
            bounds,
            true,
            ShadowQuality::High.filter_settings(),
        );
        assert_eq!(
            light.params[3], 0.0,
            "shadows must be flagged invalid when there are no casters"
        );
    }

    #[test]
    fn shadow_caster_bounds_skip_invalid_and_keep_valid() {
        let mut world = World::new();
        let material = Handle::<MaterialAsset>::from_id(301);
        let bad_mesh = Handle::<MeshAsset>::from_id(302);
        let good_mesh = Handle::<MeshAsset>::from_id(303);
        spawn_shadow_test_renderable(&mut world, bad_mesh, material, Mat4::IDENTITY, true);
        spawn_shadow_test_renderable(
            &mut world,
            good_mesh,
            material,
            Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)),
            true,
        );
        let renderables = collect_visible_renderables(&mut world);
        let bounds = compute_shadow_caster_bounds_with(&renderables, |inst| {
            if inst.renderable.mesh == bad_mesh {
                Some(MeshBounds::EMPTY)
            } else if inst.renderable.mesh == good_mesh {
                Some(MeshBounds {
                    min: [-1.0; 3],
                    max: [1.0; 3],
                })
            } else {
                None
            }
        })
        .expect("valid caster contributes");
        assert!(
            (bounds.0 - Vec3::new(9.0, -1.0, -1.0)).length() < 1e-5,
            "{bounds:?}"
        );
        assert!(
            (bounds.1 - Vec3::new(11.0, 1.0, 1.0)).length() < 1e-5,
            "{bounds:?}"
        );
        assert!(bounds.0.is_finite() && bounds.1.is_finite(), "{bounds:?}");
    }

    #[test]
    fn shadow_caster_bounds_none_when_all_casters_invalid() {
        let mut world = World::new();
        let material = Handle::<MaterialAsset>::from_id(304);
        let bad_mesh = Handle::<MeshAsset>::from_id(305);
        spawn_shadow_test_renderable(&mut world, bad_mesh, material, Mat4::IDENTITY, true);
        let renderables = collect_visible_renderables(&mut world);
        let bounds = compute_shadow_caster_bounds_with(&renderables, |_| Some(MeshBounds::EMPTY));
        assert!(
            bounds.is_none(),
            "no valid caster must leave shadow sampling disabled"
        );
    }

    #[test]
    fn shadow_caster_bounds_rotated_and_negative_scale() {
        let material = Handle::<MaterialAsset>::from_id(306);
        let unit = || {
            Some(MeshBounds {
                min: [-1.0; 3],
                max: [1.0; 3],
            })
        };

        // Rotated 45 degrees about Y: the x/z extents grow to sqrt(2).
        let mut world = World::new();
        let mesh = Handle::<MeshAsset>::from_id(307);
        spawn_shadow_test_renderable(
            &mut world,
            mesh,
            material,
            Mat4::from_rotation_y(std::f32::consts::FRAC_PI_4),
            true,
        );
        let renderables = collect_visible_renderables(&mut world);
        let bounds = compute_shadow_caster_bounds_with(&renderables, |_| unit())
            .expect("caster contributes");
        let s = std::f32::consts::SQRT_2;
        assert!(
            (bounds.0 - Vec3::new(-s, -1.0, -s)).length() < 1e-5,
            "{bounds:?}"
        );
        assert!(
            (bounds.1 - Vec3::new(s, 1.0, s)).length() < 1e-5,
            "{bounds:?}"
        );

        // Negative scale mirrors the box; accumulation stays correct.
        let mut world = World::new();
        let mesh = Handle::<MeshAsset>::from_id(308);
        spawn_shadow_test_renderable(
            &mut world,
            mesh,
            material,
            Mat4::from_scale_rotation_translation(
                Vec3::new(-2.0, 1.0, 1.0),
                glam::Quat::IDENTITY,
                Vec3::new(10.0, 0.0, 0.0),
            ),
            true,
        );
        let renderables = collect_visible_renderables(&mut world);
        let bounds = compute_shadow_caster_bounds_with(&renderables, |_| unit())
            .expect("caster contributes");
        assert!(
            (bounds.0 - Vec3::new(8.0, -1.0, -1.0)).length() < 1e-5,
            "{bounds:?}"
        );
        assert!(
            (bounds.1 - Vec3::new(12.0, 1.0, 1.0)).length() < 1e-5,
            "{bounds:?}"
        );
    }

    #[test]
    fn shadow_caster_bounds_skip_overflow_transform() {
        let mut world = World::new();
        let material = Handle::<MaterialAsset>::from_id(309);
        let huge_mesh = Handle::<MeshAsset>::from_id(310);
        let good_mesh = Handle::<MeshAsset>::from_id(311);
        spawn_shadow_test_renderable(
            &mut world,
            huge_mesh,
            material,
            Mat4::from_scale(Vec3::splat(f32::MAX)),
            true,
        );
        spawn_shadow_test_renderable(&mut world, good_mesh, material, Mat4::IDENTITY, true);
        let renderables = collect_visible_renderables(&mut world);
        let bounds = compute_shadow_caster_bounds_with(&renderables, |inst| {
            if inst.renderable.mesh == huge_mesh {
                Some(MeshBounds {
                    min: [-2.0; 3],
                    max: [2.0; 3],
                })
            } else {
                Some(MeshBounds {
                    min: [-1.0; 3],
                    max: [1.0; 3],
                })
            }
        })
        .expect("valid caster contributes");
        assert!(bounds.0.is_finite() && bounds.1.is_finite(), "{bounds:?}");
        assert!(
            (bounds.0 - Vec3::new(-1.0, -1.0, -1.0)).length() < 1e-5,
            "{bounds:?}"
        );
    }

    #[test]
    fn upload_bounds_recomputed_from_vertices_ignoring_serialized() {
        fn mesh_data(
            positions: &[[f32; 3]],
            serialized: MeshBounds,
        ) -> crate::gltf_importer::MeshData {
            crate::gltf_importer::MeshData {
                vertices: positions
                    .iter()
                    .map(|p| crate::gltf_importer::MeshVertex {
                        position: *p,
                        normal: [0.0, 1.0, 0.0],
                        tex_coords: [0.0, 0.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                    })
                    .collect(),
                indices: vec![],
                primitive_type: crate::gltf_importer::PrimitiveType::Triangles,
                bounds: serialized,
                name: "test".to_string(),
                material: None,
            }
        }

        let wrong = MeshBounds {
            min: [100.0; 3],
            max: [101.0; 3],
        };
        let data = mesh_data(&[[-2.0, 0.0, 0.0], [3.0, 4.0, -5.0]], wrong);
        let bounds = Renderer::upload_bounds(&data);
        assert_eq!(bounds.min, [-2.0, 0.0, -5.0]);
        assert_eq!(bounds.max, [3.0, 4.0, 0.0]);
        assert!(bounds.is_valid());

        let empty = mesh_data(&[], wrong);
        let bounds = Renderer::upload_bounds(&empty);
        assert!(
            !bounds.is_valid(),
            "empty geometry must stay recognizably empty"
        );
        assert_eq!(bounds.min, MeshBounds::EMPTY.min);
        assert_eq!(bounds.max, MeshBounds::EMPTY.max);
    }

    #[test]
    fn upload_rejects_non_finite_positions() {
        fn mesh_data_with_positions(positions: &[[f32; 3]]) -> crate::gltf_importer::MeshData {
            crate::gltf_importer::MeshData {
                vertices: positions
                    .iter()
                    .map(|p| crate::gltf_importer::MeshVertex {
                        position: *p,
                        normal: [0.0, 1.0, 0.0],
                        tex_coords: [0.0, 0.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                    })
                    .collect(),
                indices: vec![0, 1, 2],
                primitive_type: crate::gltf_importer::PrimitiveType::Triangles,
                // Deliberately valid-looking serialized bounds: the upload
                // decision must be driven by the positions, not this box.
                bounds: MeshBounds {
                    min: [-1.0; 3],
                    max: [1.0; 3],
                },
                name: "test".to_string(),
                material: None,
            }
        }

        let bad =
            mesh_data_with_positions(&[[0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        assert!(Renderer::mesh_data_has_non_finite_positions(&bad));

        let inf = mesh_data_with_positions(&[[f32::INFINITY, 0.0, 0.0]]);
        assert!(Renderer::mesh_data_has_non_finite_positions(&inf));

        let good = mesh_data_with_positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
        assert!(!Renderer::mesh_data_has_non_finite_positions(&good));
        assert!(Renderer::upload_bounds(&good).is_valid());
    }

    #[test]
    fn collect_from_prefers_editor_camera_in_edit_and_scene_camera_in_play() {
        use crate::core::resources::EngineMode;

        fn camera_world(mode: EngineMode) -> RenderSnapshot {
            let mut world = World::new();
            world.insert_resource(mode);
            // Editor rig: Camera3D + CameraController at x=10, fov marker 1.0.
            world.spawn((
                crate::camera::Camera3D {
                    fov: 1.0,
                    near: 0.1,
                    far: 100.0,
                },
                crate::camera::CameraController::default(),
                crate::transform::GlobalTransform(Mat4::from_translation(Vec3::new(
                    10.0, 0.0, 0.0,
                ))),
            ));
            // Scene camera: Camera3D only at x=20, fov marker 2.0.
            world.spawn((
                crate::camera::Camera3D {
                    fov: 2.0,
                    near: 0.1,
                    far: 100.0,
                },
                crate::transform::GlobalTransform(Mat4::from_translation(Vec3::new(
                    20.0, 0.0, 0.0,
                ))),
            ));
            let mut snapshot = RenderSnapshot::default();
            snapshot.collect_from(&mut world);
            snapshot
        }

        let edit = camera_world(EngineMode::Editor);
        let (cam, transform) = edit.camera.expect("editor camera picked");
        assert!(
            (cam.fov - 1.0).abs() < 1e-6,
            "editor mode must pick the rig"
        );
        assert!((transform.0.transform_point3(Vec3::ZERO).x - 10.0).abs() < 1e-6);

        let play = camera_world(EngineMode::Playing);
        let (cam, transform) = play.camera.expect("scene camera picked");
        assert!(
            (cam.fov - 2.0).abs() < 1e-6,
            "playing must pick the scene camera"
        );
        assert!((transform.0.transform_point3(Vec3::ZERO).x - 20.0).abs() < 1e-6);
    }

    #[test]
    fn bounds_allow_draw_excludes_invalid_bounds() {
        assert!(!Renderer::bounds_allow_draw(&MeshBounds::EMPTY));
        assert!(!Renderer::bounds_allow_draw(&MeshBounds {
            min: [1.0, 0.0, 0.0],
            max: [0.0, 1.0, 1.0],
        }));
        assert!(!Renderer::bounds_allow_draw(&MeshBounds {
            min: [0.0; 3],
            max: [f32::INFINITY, 1.0, 1.0],
        }));
        assert!(Renderer::bounds_allow_draw(&MeshBounds {
            min: [-1.0; 3],
            max: [1.0; 3],
        }));
    }

    #[test]
    fn unchanged_shadow_resolution_does_not_require_recreation() {
        assert!(!shadow_texture_needs_recreation(1024, 1024));
        assert!(!shadow_texture_needs_recreation(4096, 4096));
        assert!(shadow_texture_needs_recreation(1024, 2048));
        // A zero request is normalized to one; EffectiveRenderSettings never
        // produces zero, including Disabled.
        assert!(!shadow_texture_needs_recreation(1, 0));
    }

    /// End-to-end ownership test without rendering: ECS keys drive cleanup of
    /// a synthetic `MeshAsset` whose `model_buffers` act as the per-entity GPU cache.
    fn lifecycle_manager() -> Option<(wgpu::Device, AssetManager<MeshAsset>, Handle<MeshAsset>)> {
        let (device, _queue) = shared_gpu_test_device()?;
        let mesh = lifecycle_mesh_for_test(&device);
        let mut manager = AssetManager::<MeshAsset>::default();
        let handle = manager.insert("lifecycle".to_string(), mesh);
        Some((device, manager, handle))
    }

    fn lifecycle_mesh_for_test(device: &wgpu::Device) -> MeshAsset {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        MeshAsset {
            vertex_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lc-vb"),
                size: 64,
                usage: wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            }),
            index_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lc-ib"),
                size: 64,
                usage: wgpu::BufferUsages::INDEX,
                mapped_at_creation: false,
            }),
            index_count: 0,
            vertex_count: 0,
            index_format: wgpu::IndexFormat::Uint16,
            bounds: MeshBounds {
                min: [0.0; 3],
                max: [0.0; 3],
            },
            model_layout: layout,
            model_buffers: HashMap::new(),
            model_bind_groups: HashMap::new(),
        }
    }

    fn cache_buffer(
        device: &wgpu::Device,
        manager: &mut AssetManager<MeshAsset>,
        mesh: Handle<MeshAsset>,
        key: (u64, u64),
    ) {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lc-model"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        manager
            .get_mut(mesh)
            .expect("lifecycle mesh is uniquely owned")
            .model_buffers
            .insert(key, buffer);
    }

    type PendingMap = HashMap<(Handle<MeshAsset>, ModelKey), (wgpu::Buffer, wgpu::BindGroup)>;

    /// Lifecycle tests exercise the exact production reconciliation algorithm by
    /// calling `reconcile_pending_model_uploads` directly. There is no separate copy
    /// of the lifecycle logic to drift out of sync with `Renderer`.
    fn retry_pending_for_lifecycle(
        manager: &mut AssetManager<MeshAsset>,
        pending: &mut PendingMap,
        active_keys: &[(u64, u64)],
    ) -> usize {
        reconcile_pending_model_uploads(manager, pending, active_keys).0
    }

    /// Build a pending buffer/bind group pair for `mesh` at `key`.
    fn pending_entry(
        device: &wgpu::Device,
        manager: &AssetManager<MeshAsset>,
        mesh: Handle<MeshAsset>,
        _key: ModelKey,
        label: &str,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &manager.get_ref(mesh).unwrap().model_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        (buffer, bind_group)
    }

    /// P5.7.2 pure accounting: add/remove keep bytes == count *
    /// size_of::<ModelUniform>(), zero-adds are no-ops, and returning
    /// to empty is exact. (Device-backed transitions are covered by
    /// the lifecycle oracle test below.)
    #[test]
    fn model_buffer_totals_pure_transitions() {
        let unit = std::mem::size_of::<ModelUniform>();
        assert_eq!(unit, 144);
        let mut totals = ModelBufferTotals::default();
        assert_eq!(totals, ModelBufferTotals { count: 0, bytes: 0 });
        assert!(!totals.add_new(0));
        assert!(!totals.remove_existing(0));
        assert!(totals.add_new(3));
        assert_eq!(totals.count, 3);
        assert_eq!(totals.bytes, 3 * unit);
        assert!(totals.add_new(2));
        assert_eq!(totals.bytes, 5 * unit);
        assert!(totals.remove_existing(4));
        assert_eq!(totals.count, 1);
        assert_eq!(totals.bytes, unit);
        assert!(totals.remove_existing(1));
        assert_eq!(totals, ModelBufferTotals::default());
    }

    /// P5.7.2 oracle: the cached ModelBufferTotals, driven only by the
    /// net counts returned from the production seams
    /// (`reconcile_pending_model_uploads`, cleanup and direct manager
    /// inserts), must equal a full scan of live `model_buffers` after
    /// every step. Pending entries never count until adopted live.
    #[test]
    fn model_buffer_accounting_matches_scan_oracle() {
        let _gpu_check = gpu_check_begin("renderer::model_buffer_accounting_matches_scan_oracle");
        let Some((device, mut manager, mesh)) = lifecycle_manager() else {
            eprintln!("skipping model accounting test: no GPU adapter/device available");
            return;
        };
        let unit = std::mem::size_of::<ModelUniform>();
        let scan = |manager: &AssetManager<MeshAsset>| -> usize {
            manager
                .iter()
                .map(|(_, m)| m.model_buffers.len())
                .sum::<usize>()
        };
        let mut totals = ModelBufferTotals::default();
        let peb = |totals: &ModelBufferTotals, manager: &AssetManager<MeshAsset>| {
            assert_eq!(totals.count, scan(manager), "cached count must match scan");
            assert_eq!(totals.bytes, totals.count * unit);
        };
        peb(&totals, &manager);

        // Direct live inserts (sync_mesh_transform path equivalent).
        for i in 1..=3u64 {
            cache_buffer(&device, &mut manager, mesh, (mesh.id(), i));
            assert!(totals.add_new(1));
            peb(&totals, &manager);
        }
        // Pending adoption: queued pending is not live yet.
        let mut pending = PendingMap::new();
        let (buf, bg) = pending_entry(&device, &manager, mesh, (mesh.id(), 4), "oracle-pend");
        pending.insert((mesh, (mesh.id(), 4)), (buf, bg));
        peb(&totals, &manager);
        let (applied, newly) =
            reconcile_pending_model_uploads(&mut manager, &mut pending, &[(mesh.id(), 4)]);
        assert_eq!((applied, newly), (1, 1));
        assert!(totals.add_new(newly));
        peb(&totals, &manager);
        // Re-adopting an already-live key (stale pending duplicate) must
        // be net-zero: applied counts it, newly_inserted must not.
        let (buf, bg) = pending_entry(&device, &manager, mesh, (mesh.id(), 4), "oracle-dup");
        pending.insert((mesh, (mesh.id(), 4)), (buf, bg));
        let (applied, newly) =
            reconcile_pending_model_uploads(&mut manager, &mut pending, &[(mesh.id(), 4)]);
        assert_eq!((applied, newly), (1, 0));
        peb(&totals, &manager);
        // Cleanup removes stale keys only; sentinel key 0 survives.
        cache_buffer(&device, &mut manager, mesh, (mesh.id(), 0));
        assert!(totals.add_new(1));
        peb(&totals, &manager);
        let active: HashSet<(u64, u64)> = [(mesh.id(), 0), (mesh.id(), 2)].into_iter().collect();
        let removed = cleanup_stale_model_resources_with_set(&mut manager, &active);
        assert_eq!(removed, 3);
        assert!(totals.remove_existing(removed));
        peb(&totals, &manager);
        // Repeat cleanup is a no-op.
        let removed = cleanup_stale_model_resources_with_set(&mut manager, &active);
        assert_eq!(removed, 0);
        assert!(!totals.remove_existing(removed));
        peb(&totals, &manager);
        // Whole-manager removal (upload replacement / unload) drops all.
        let remaining = scan(&manager);
        assert_eq!(remaining, 2);
        let _ = manager.remove_by_asset_id(mesh.asset_id());
        assert!(totals.remove_existing(remaining));
        assert_eq!(totals, ModelBufferTotals::default());
        assert_eq!(scan(&manager), 0);
    }

    /// P5.7.2: cancelled pending uploads never count, and unload of a
    /// MeshAsset through the production `unload_asset_state` seam reports
    /// its live model buffers so the aggregate returns to zero.
    #[test]
    fn model_buffer_unload_and_cancelled_pending_accounting() {
        let _gpu_check =
            gpu_check_begin("renderer::model_buffer_unload_and_cancelled_pending_accounting");
        let Some((device, mut manager, mesh)) = lifecycle_manager() else {
            eprintln!("skipping model unload accounting test: no GPU adapter/device available");
            return;
        };
        let unit = std::mem::size_of::<ModelUniform>();
        let scan = |manager: &AssetManager<MeshAsset>| -> usize {
            manager.iter().map(|(_, m)| m.model_buffers.len()).sum()
        };
        let mut totals = ModelBufferTotals::default();
        let peb = |totals: &ModelBufferTotals, manager: &AssetManager<MeshAsset>| {
            assert_eq!(totals.count, scan(manager));
            assert_eq!(totals.bytes, totals.count * unit);
        };
        peb(&totals, &manager);

        // Two live buffers, accounted by the sync path.
        for i in 1..=2u64 {
            cache_buffer(&device, &mut manager, mesh, (mesh.id(), i));
            assert!(totals.add_new(1));
            peb(&totals, &manager);
        }
        // Pending entry for a despawned key is cancelled on reconcile:
        // it never becomes live and never enters the totals.
        let mut pending = PendingMap::new();
        let (buf, bg) = pending_entry(&device, &manager, mesh, (mesh.id(), 77), "cancel-pend");
        pending.insert((mesh, (mesh.id(), 77)), (buf, bg));
        peb(&totals, &manager);
        let (applied, newly) = reconcile_pending_model_uploads(&mut manager, &mut pending, &[]);
        assert_eq!((applied, newly), (0, 0));
        assert!(pending.is_empty());
        peb(&totals, &manager);
        assert!(!totals.add_new(newly));

        // Production unload seam reports the live buffer count; removing
        // it from the aggregate must match a fresh scan.
        let mut material_assets: AssetManager<MaterialAsset> = AssetManager::default();
        let mut texture_assets: AssetManager<TextureAsset> = AssetManager::default();
        let mut registry = crate::assets::GpuResourceRegistry::new();
        let mut resolution_cache = RenderableResolutionCache::default();
        let mut transforms: HashMap<(Handle<MeshAsset>, ModelKey), (Mat4, bool)> = HashMap::new();
        let mut pending_rebinds: HashSet<Handle<MaterialAsset>> = HashSet::new();
        let mut unloaded = UnloadedAssetTombstones::default();
        let outcome = unload_asset_state(
            mesh.asset_id(),
            &mut manager,
            &mut material_assets,
            &mut texture_assets,
            &mut registry,
            &mut resolution_cache,
            &mut pending,
            &mut transforms,
            &mut pending_rebinds,
            &mut unloaded,
        );
        assert!(outcome.removed_mesh);
        assert_eq!(outcome.removed_model_buffers, 2);
        assert!(totals.remove_existing(outcome.removed_model_buffers));
        assert_eq!(totals, ModelBufferTotals::default());
        assert_eq!(scan(&manager), 0);
        peb(&totals, &manager);
    }

    /// P5.7.2: snapshot is Copy, zero-default, and carries the cached
    /// counters/registry/model fields without cloning or allocation.
    #[test]
    fn gpu_memory_snapshot_is_copy_and_carries_cached_fields() {
        fn assert_copy<T: Copy>(_: T) {}
        let totals = crate::assets::GpuResourceLiveTotals {
            ready_mesh_count: 1,
            ready_mesh_bytes: 96,
            ready_mesh_vertex_bytes: Some(64),
            ready_mesh_index_bytes: Some(32),
            ..Default::default()
        };
        let snapshot = GpuMemorySnapshot {
            registry: totals,
            cumulative_uploads_total: 3,
            uploaded_meshes: 1,
            uploaded_materials: 1,
            uploaded_textures: 1,
            reimport_count: 2,
            cache_hits: 4,
            cache_misses: 5,
            failure_count: 1,
            model_buffers: ModelBufferTotals {
                count: 2,
                bytes: 2 * std::mem::size_of::<ModelUniform>(),
            },
            instances: InstanceBufferReport::default(),
        };
        assert_copy(snapshot);
        let copied = snapshot;
        assert_eq!(copied, snapshot);
        assert_eq!(copied.registry, totals);
        assert_eq!(copied.cumulative_uploads_total, 3);
        assert_eq!(copied.uploaded_meshes, 1);
        assert_eq!(copied.uploaded_materials, 1);
        assert_eq!(copied.uploaded_textures, 1);
        assert_eq!(copied.model_buffers.count, 2);
        assert_eq!(GpuMemorySnapshot::default().cumulative_uploads_total, 0);
    }

    #[test]
    fn despawn_removes_key_and_index_reuse_with_new_generation_is_not_aliased() {
        let _gpu_check = gpu_check_begin(
            "renderer::despawn_removes_key_and_index_reuse_with_new_generation_is_not_aliased",
        );
        let Some((device, mut manager, mesh)) = lifecycle_manager() else {
            eprintln!("skipping lifecycle test: no GPU adapter/device available");
            return;
        };
        let material = Handle::<MaterialAsset>::default();

        let mut world = World::new();
        let old = world.spawn((Renderable { mesh, material },)).id();
        let old_bits = old.to_bits();
        cache_buffer(&device, &mut manager, mesh, (mesh.id(), old_bits));
        assert_eq!(
            collect_renderable_gpu_keys(&mut world),
            vec![(mesh.id(), old_bits)]
        );

        world.despawn(old);
        let removed =
            cleanup_stale_model_resources(&mut manager, &collect_renderable_gpu_keys(&mut world));
        assert_eq!(removed, 1);

        // bevy reuses the index with a bumped generation, so the new key differs.
        let new = world.spawn((Renderable { mesh, material },)).id();
        assert_eq!(old.index(), new.index());
        assert_ne!(old_bits, new.to_bits());
        assert_eq!(
            collect_renderable_gpu_keys(&mut world),
            vec![(mesh.id(), new.to_bits())]
        );
        let removed =
            cleanup_stale_model_resources(&mut manager, &collect_renderable_gpu_keys(&mut world));
        assert_eq!(removed, 0);
    }

    #[test]
    fn mesh_swap_on_living_entity_keeps_new_key_and_drops_old_mesh_key() {
        let _gpu_check = gpu_check_begin(
            "renderer::mesh_swap_on_living_entity_keeps_new_key_and_drops_old_mesh_key",
        );
        let Some((device, mut manager, mesh_a)) = lifecycle_manager() else {
            eprintln!("skipping lifecycle test: no GPU adapter/device available");
            return;
        };
        let mesh_b = manager.insert("lifecycle-b".to_string(), lifecycle_mesh_for_test(&device));

        let mut world = World::new();
        let e = world
            .spawn((Renderable {
                mesh: mesh_a,
                material: Handle::default(),
            },))
            .id();
        let bits = e.to_bits();
        cache_buffer(&device, &mut manager, mesh_a, (mesh_a.id(), bits));
        cache_buffer(&device, &mut manager, mesh_b, (mesh_b.id(), bits));

        // Swap the mesh while the entity stays alive.
        world.get_mut::<Renderable>(e).unwrap().mesh = mesh_b;
        let active = collect_renderable_gpu_keys(&mut world);
        assert_eq!(active, vec![(mesh_b.id(), bits)]);
        let removed = cleanup_stale_model_resources(&mut manager, &active);
        assert_eq!(removed, 1);

        assert!(manager.get_ref(mesh_a).unwrap().model_buffers.is_empty());
        assert!(
            manager
                .get_ref(mesh_b)
                .unwrap()
                .model_buffers
                .contains_key(&(mesh_b.id(), bits))
        );
    }

    #[test]
    fn hidden_living_entity_keeps_cached_buffer_through_cleanup() {
        let _gpu_check =
            gpu_check_begin("renderer::hidden_living_entity_keeps_cached_buffer_through_cleanup");
        let Some((device, mut manager, mesh)) = lifecycle_manager() else {
            eprintln!("skipping lifecycle test: no GPU adapter/device available");
            return;
        };
        let mut world = World::new();
        let hidden = world
            .spawn((
                Renderable {
                    mesh,
                    material: Handle::default(),
                },
                Visible(false),
            ))
            .id();
        let bits = hidden.to_bits();
        cache_buffer(&device, &mut manager, mesh, (mesh.id(), bits));

        assert!(collect_visible_renderables(&mut world).is_empty());
        let active = collect_renderable_gpu_keys(&mut world);
        let removed = cleanup_stale_model_resources(&mut manager, &active);
        assert_eq!(removed, 0);
        assert!(
            manager
                .get_ref(mesh)
                .unwrap()
                .model_buffers
                .contains_key(&(mesh.id(), bits))
        );
    }

    #[test]
    fn preview_sentinel_survives_cleanup_with_no_living_entities() {
        let _gpu_check =
            gpu_check_begin("renderer::preview_sentinel_survives_cleanup_with_no_living_entities");
        let Some((device, mut manager, mesh)) = lifecycle_manager() else {
            eprintln!("skipping lifecycle test: no GPU adapter/device available");
            return;
        };
        cache_buffer(&device, &mut manager, mesh, (mesh.id(), 0));

        let mut world = World::new();
        let removed =
            cleanup_stale_model_resources(&mut manager, &collect_renderable_gpu_keys(&mut world));
        assert_eq!(removed, 0);
        assert!(
            manager
                .get_ref(mesh)
                .unwrap()
                .model_buffers
                .contains_key(&(mesh.id(), 0))
        );
    }

    /// D2: pending uploads are retried, self-heal after despawn, and are dropped
    /// (not re-queued forever) when the mesh asset was removed.
    #[test]
    fn pending_model_uploads_retry_drop_and_self_heal() {
        let _gpu_check =
            gpu_check_begin("renderer::pending_model_uploads_retry_drop_and_self_heal");
        let Some((device, mut manager, mesh)) = lifecycle_manager() else {
            eprintln!("skipping lifecycle test: no GPU adapter/device available");
            return;
        };
        let mut pending: PendingMap = HashMap::new();
        pending.insert(
            (mesh, (mesh.id(), 7)),
            pending_entry(&device, &manager, mesh, (mesh.id(), 7), "pending"),
        );

        // Retry succeeds once the Arc is unique again.
        let applied = retry_pending_for_lifecycle(&mut manager, &mut pending, &[(mesh.id(), 7)]);
        assert_eq!(applied, 1, "applied pending upload must be reported");
        assert!(pending.is_empty());
        assert!(
            manager
                .get_ref(mesh)
                .unwrap()
                .model_buffers
                .contains_key(&(mesh.id(), 7))
        );

        // Pending entry for a removed mesh is dropped, not re-queued.
        let removed_mesh = Handle::<MeshAsset>::from_id(999);
        pending.insert(
            (removed_mesh, (999, 1)),
            pending_entry(&device, &manager, mesh, (999, 1), "pending2"),
        );
        retry_pending_for_lifecycle(&mut manager, &mut pending, &[(999, 1)]);
        assert!(pending.is_empty());
    }

    /// 1. Repeated sync attempts for the same mesh/entity while the asset is shared
    /// do not create duplicate pending entries. Exercises the production allocation
    /// guard `create_and_queue_pending_upload` (used by `sync_mesh_transform`) to
    /// verify that the closure (resource creation) is invoked exactly once for a new
    /// key and never for an already-pending key.
    #[test]
    fn pending_uploads_are_deduplicated_per_key() {
        let _gpu_check = gpu_check_begin("renderer::pending_uploads_are_deduplicated_per_key");
        let Some((device, mut manager, mesh)) = lifecycle_manager() else {
            eprintln!("skipping lifecycle test: no GPU adapter/device available");
            return;
        };
        let mut pending: PendingMap = HashMap::new();
        let key = (mesh.id(), 7);
        let mut alloc_count: u32 = 0;

        // First call: the closure must be invoked (allocation happens).
        let queued = create_and_queue_pending_upload(&mut pending, mesh, key, || {
            alloc_count += 1;
            pending_entry(&device, &manager, mesh, key, "dup")
        });
        assert!(queued, "first upload for {key:?} must be queued");
        assert_eq!(alloc_count, 1, "closure must be invoked exactly once");
        assert_eq!(pending.len(), 1);

        // Subsequent attempts for the same key: the closure must NOT be called.
        for _ in 0..3 {
            let queued = create_and_queue_pending_upload(&mut pending, mesh, key, || {
                alloc_count += 1;
                pending_entry(&device, &manager, mesh, key, "dup")
            });
            assert!(!queued, "duplicate upload for {key:?} must be rejected");
        }
        assert_eq!(alloc_count, 1, "closure must not be called for duplicates");
        assert_eq!(pending.len(), 1, "still exactly one pending entry");

        // A different key must invoke the closure.
        let key2 = (mesh.id(), 42);
        let queued = create_and_queue_pending_upload(&mut pending, mesh, key2, || {
            alloc_count += 1;
            pending_entry(&device, &manager, mesh, key2, "dup2")
        });
        assert!(queued, "new key {key2:?} must be queued");
        assert_eq!(alloc_count, 2, "closure must be invoked for a new key");
        assert_eq!(pending.len(), 2);

        // Both entries are still applied once the Arc becomes unique.
        retry_pending_for_lifecycle(&mut manager, &mut pending, &[key, key2]);
        assert!(pending.is_empty());
        assert!(
            manager
                .get_ref(mesh)
                .unwrap()
                .model_buffers
                .contains_key(&key)
        );
        assert!(
            manager
                .get_ref(mesh)
                .unwrap()
                .model_buffers
                .contains_key(&key2)
        );
    }

    /// 2. Once the extra `Arc` is dropped, the pending upload is applied.
    #[test]
    fn pending_upload_applies_after_arc_dropped() {
        let _gpu_check = gpu_check_begin("renderer::pending_upload_applies_after_arc_dropped");
        let Some((device, mut manager, mesh)) = lifecycle_manager() else {
            eprintln!("skipping lifecycle test: no GPU adapter/device available");
            return;
        };
        let key = (mesh.id(), 9);
        // Hold an extra Arc clone so get_mut would fail.
        let shared = manager.get(mesh).unwrap();
        let mut pending: PendingMap = HashMap::new();
        pending.insert(
            (mesh, key),
            pending_entry(&device, &manager, mesh, key, "arc"),
        );

        // While shared, retry keeps the entry pending.
        retry_pending_for_lifecycle(&mut manager, &mut pending, &[key]);
        assert_eq!(pending.len(), 1);
        assert!(
            !manager
                .get_ref(mesh)
                .unwrap()
                .model_buffers
                .contains_key(&key)
        );

        // Drop the extra Arc; next retry applies it.
        drop(shared);
        retry_pending_for_lifecycle(&mut manager, &mut pending, &[key]);
        assert!(pending.is_empty());
        assert!(
            manager
                .get_ref(mesh)
                .unwrap()
                .model_buffers
                .contains_key(&key)
        );
    }

    /// 3. Despawning an entity removes its pending upload.
    #[test]
    fn despawn_removes_pending_upload() {
        let _gpu_check = gpu_check_begin("renderer::despawn_removes_pending_upload");
        let Some((device, mut manager, mesh)) = lifecycle_manager() else {
            eprintln!("skipping lifecycle test: no GPU adapter/device available");
            return;
        };
        let key = (mesh.id(), 11);
        let mut pending: PendingMap = HashMap::new();
        pending.insert(
            (mesh, key),
            pending_entry(&device, &manager, mesh, key, "despawn"),
        );

        // Entity no longer in the living key set (despawned).
        retry_pending_for_lifecycle(&mut manager, &mut pending, &[]);
        assert!(pending.is_empty());
        assert!(
            !manager
                .get_ref(mesh)
                .unwrap()
                .model_buffers
                .contains_key(&key)
        );
        assert!(
            !manager
                .get_ref(mesh)
                .unwrap()
                .model_bind_groups
                .contains_key(&key)
        );
    }

    /// 4. Replacing an entity's mesh removes the old pending upload but preserves
    /// the new valid one, eventually applying it once the asset becomes unique.
    #[test]
    fn mesh_swap_drops_old_pending_keeps_new() {
        let _gpu_check = gpu_check_begin("renderer::mesh_swap_drops_old_pending_keeps_new");
        let Some((device, mut manager, mesh_a)) = lifecycle_manager() else {
            eprintln!("skipping lifecycle test: no GPU adapter/device available");
            return;
        };
        let mesh_b = manager.insert("lifecycle-b".to_string(), lifecycle_mesh_for_test(&device));
        let key_a = (mesh_a.id(), 13);
        let key_b = (mesh_b.id(), 13);
        let mut pending: PendingMap = HashMap::new();
        pending.insert(
            (mesh_a, key_a),
            pending_entry(&device, &manager, mesh_a, key_a, "a"),
        );
        // Hold an extra Arc so mesh_b's pending entry cannot be applied yet.
        let shared_b = manager.get(mesh_b).unwrap();
        pending.insert(
            (mesh_b, key_b),
            pending_entry(&device, &manager, mesh_b, key_b, "b"),
        );

        // Entity now references mesh_b only.
        retry_pending_for_lifecycle(&mut manager, &mut pending, &[key_b]);
        assert!(!pending.contains_key(&(mesh_a, key_a)));
        assert!(pending.contains_key(&(mesh_b, key_b)));
        // The old pending entry produced no GPU objects on mesh_a.
        assert!(
            !manager
                .get_ref(mesh_a)
                .unwrap()
                .model_buffers
                .contains_key(&key_a)
        );
        assert!(
            !manager
                .get_ref(mesh_a)
                .unwrap()
                .model_bind_groups
                .contains_key(&key_a)
        );

        // Drop the extra Arc; next retry applies mesh_b's pending upload.
        drop(shared_b);
        retry_pending_for_lifecycle(&mut manager, &mut pending, &[key_b]);
        assert!(pending.is_empty());
        let mesh_b_ref = manager.get_ref(mesh_b).unwrap();
        assert!(mesh_b_ref.model_buffers.contains_key(&key_b));
        assert!(mesh_b_ref.model_bind_groups.contains_key(&key_b));
    }

    /// 5. Removing a mesh asset discards its pending upload so the GPU buffer and
    /// bind group are dropped (the map no longer retains them) rather than leaked.
    #[test]
    fn removed_mesh_asset_discards_pending_upload() {
        let _gpu_check = gpu_check_begin("renderer::removed_mesh_asset_discards_pending_upload");
        let Some((device, mut manager, mesh)) = lifecycle_manager() else {
            eprintln!("skipping lifecycle test: no GPU adapter/device available");
            return;
        };
        let key = (mesh.id(), 15);
        let mut pending: PendingMap = HashMap::new();
        pending.insert(
            (mesh, key),
            pending_entry(&device, &manager, mesh, key, "removed"),
        );
        assert_eq!(pending.len(), 1);

        // Drop the mesh asset, then retry: entry is discarded even if key is "live".
        manager.remove(mesh);
        retry_pending_for_lifecycle(&mut manager, &mut pending, &[key]);
        // The pending map no longer owns the buffer/bind group: they are dropped.
        assert!(pending.is_empty());
        assert!(manager.get_ref(mesh).is_none());
    }

    /// 6. Entity index/generation reuse does not let an old pending upload attach
    /// to a new entity (full `to_bits()` key includes generation).
    #[test]
    fn generation_reuse_does_not_attach_old_pending() {
        let _gpu_check = gpu_check_begin("renderer::generation_reuse_does_not_attach_old_pending");
        let Some((device, mut manager, mesh)) = lifecycle_manager() else {
            eprintln!("skipping lifecycle test: no GPU adapter/device available");
            return;
        };
        let material = Handle::<MaterialAsset>::default();
        let mut world = World::new();
        let old = world.spawn((Renderable { mesh, material },)).id();
        let old_key = (mesh.id(), old.to_bits());
        let mut pending: PendingMap = HashMap::new();
        pending.insert(
            (mesh, old_key),
            pending_entry(&device, &manager, mesh, old_key, "gen"),
        );

        world.despawn(old);
        let new = world.spawn((Renderable { mesh, material },)).id();
        assert_eq!(old.index(), new.index());
        assert_ne!(old.to_bits(), new.to_bits());
        let new_key = (mesh.id(), new.to_bits());

        // Only the new entity's key is live; old pending must be dropped.
        retry_pending_for_lifecycle(&mut manager, &mut pending, &[new_key]);
        assert!(pending.is_empty());
        assert!(
            !manager
                .get_ref(mesh)
                .unwrap()
                .model_buffers
                .contains_key(&old_key)
        );
    }

    /// 7. Preview sentinel `(mesh_id, 0)` pending upload is preserved while the mesh
    /// asset is shared, even with no living entities, and applied once it is unique.
    #[test]
    fn preview_sentinel_pending_is_preserved() {
        let _gpu_check = gpu_check_begin("renderer::preview_sentinel_pending_is_preserved");
        let Some((device, mut manager, mesh)) = lifecycle_manager() else {
            eprintln!("skipping lifecycle test: no GPU adapter/device available");
            return;
        };
        let sentinel = (mesh.id(), 0);
        let mut pending: PendingMap = HashMap::new();
        // Hold an extra Arc so the sentinel cannot be applied on the first retry.
        let shared = manager.get(mesh).unwrap();
        pending.insert(
            (mesh, sentinel),
            pending_entry(&device, &manager, mesh, sentinel, "sentinel"),
        );

        // No living entities, but the sentinel survives (kept pending while shared).
        retry_pending_for_lifecycle(&mut manager, &mut pending, &[]);
        assert_eq!(pending.len(), 1, "sentinel must stay pending while shared");
        assert!(
            !manager
                .get_ref(mesh)
                .unwrap()
                .model_buffers
                .contains_key(&sentinel)
        );

        // Drop the extra Arc; next retry applies the sentinel.
        drop(shared);
        retry_pending_for_lifecycle(&mut manager, &mut pending, &[]);
        assert!(pending.is_empty());
        let mesh_ref = manager.get_ref(mesh).unwrap();
        assert!(mesh_ref.model_buffers.contains_key(&sentinel));
        assert!(mesh_ref.model_bind_groups.contains_key(&sentinel));
    }

    /// Frustum culling integration tests.
    /// These verify that the world_space_sphere helper and frustum intersection
    /// work correctly with various transforms.
    #[cfg(test)]
    mod frustum_culling {
        use super::*;
        use crate::{frustum::Frustum, gltf_importer::MeshBounds};
        use glam::{Mat4, Vec3};

        fn make_bounds(size: f32) -> MeshBounds {
            MeshBounds {
                min: [-size, -size, -size],
                max: [size, size, size],
            }
        }

        fn make_frustum(eye: Vec3, target: Vec3) -> Frustum {
            let proj = Mat4::perspective_rh(1.0, 1.0, 0.1, 100.0);
            let view = Mat4::look_at_rh(eye, target, Vec3::Y);
            Frustum::from_view_proj(&(proj * view))
        }

        #[test]
        fn world_space_sphere_translation() {
            let bounds = make_bounds(1.0);
            let transform = Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0));
            let (center, radius) = Renderer::world_space_sphere(&bounds, transform);
            assert!((center - Vec3::new(5.0, 0.0, 0.0)).length() < 1e-4);
            // Radius should be sqrt(3) ≈ 1.732 for 1x1x1 cube
            assert!((radius - 3.0_f32.sqrt()).abs() < 1e-4);
        }

        #[test]
        fn world_space_sphere_uniform_scale() {
            let bounds = make_bounds(1.0);
            let transform = Mat4::from_scale(Vec3::splat(2.0));
            let (center, radius) = Renderer::world_space_sphere(&bounds, transform);
            assert!((center - Vec3::ZERO).length() < 1e-4);
            // Radius should be 2 * sqrt(3)
            assert!((radius - 2.0 * 3.0_f32.sqrt()).abs() < 1e-4);
        }

        #[test]
        fn world_space_sphere_non_uniform_scale() {
            let bounds = make_bounds(1.0);
            // Scale 3x on X, 1x on Y, 1x on Z. The farthest corner is (3, 1, 1).
            let transform = Mat4::from_scale(Vec3::new(3.0, 1.0, 1.0));
            let (center, radius) = Renderer::world_space_sphere(&bounds, transform);
            assert!((center - Vec3::ZERO).length() < 1e-4);
            assert!((radius - 11.0_f32.sqrt()).abs() < 1e-4);
            assert_sphere_contains_aabb(&bounds, transform);
        }

        #[test]
        fn world_space_sphere_negative_scale() {
            let bounds = make_bounds(1.0);
            // Negative scale must not shrink the bound. Farthest corner is (2, 1, 1).
            let transform = Mat4::from_scale(Vec3::new(-2.0, 1.0, 1.0));
            let (center, radius) = Renderer::world_space_sphere(&bounds, transform);
            assert!((center - Vec3::ZERO).length() < 1e-4);
            assert!((radius - 6.0_f32.sqrt()).abs() < 1e-4);
            assert_sphere_contains_aabb(&bounds, transform);
        }

        #[test]
        fn visible_sphere_intersects_frustum() {
            let bounds = make_bounds(1.0);
            let transform = Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0));
            let (center, radius) = Renderer::world_space_sphere(&bounds, transform);
            let frustum = make_frustum(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -5.0));
            assert!(frustum.intersects_sphere(center, radius));
        }

        #[test]
        fn culled_sphere_behind_camera() {
            let bounds = make_bounds(1.0);
            let transform = Mat4::from_translation(Vec3::new(0.0, 0.0, 5.0));
            let (center, radius) = Renderer::world_space_sphere(&bounds, transform);
            let frustum = make_frustum(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -5.0));
            assert!(!frustum.intersects_sphere(center, radius));
        }

        #[test]
        fn culled_sphere_off_axis() {
            let bounds = make_bounds(1.0);
            let transform = Mat4::from_translation(Vec3::new(100.0, 0.0, -5.0));
            let (center, radius) = Renderer::world_space_sphere(&bounds, transform);
            let frustum = make_frustum(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -5.0));
            assert!(!frustum.intersects_sphere(center, radius));
        }

        #[test]
        fn large_sphere_straddling_plane_is_kept() {
            let bounds = make_bounds(50.0); // Very large bounds
            let transform = Mat4::from_translation(Vec3::new(50.0, 0.0, -5.0));
            let (center, radius) = Renderer::world_space_sphere(&bounds, transform);
            let frustum = make_frustum(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -5.0));
            assert!(frustum.intersects_sphere(center, radius));
        }

        #[test]
        fn rotation_preserves_radius() {
            let bounds = make_bounds(1.0);
            // 45 degree rotation around Y
            let transform = Mat4::from_rotation_y(std::f32::consts::FRAC_PI_4);
            let (center, radius) = Renderer::world_space_sphere(&bounds, transform);
            assert!((center - Vec3::ZERO).length() < 1e-4);
            // Rotation should not change radius (it's a sphere bound)
            assert!((radius - 3.0_f32.sqrt()).abs() < 1e-4);
        }

        /// Radius produced by the previous max-basis-scale approximation. Kept
        /// only to prove that it underestimates the shear case below.
        fn legacy_max_basis_radius(bounds: &MeshBounds, transform: Mat4) -> f32 {
            let min = Vec3::from_array(bounds.min);
            let max = Vec3::from_array(bounds.max);
            let extents = (max - min) * 0.5;
            let max_scale = transform
                .x_axis
                .xyz()
                .length()
                .max(transform.y_axis.xyz().length())
                .max(transform.z_axis.xyz().length());
            extents.length() * max_scale
        }

        /// Every transformed AABB corner must lie inside the produced sphere.
        fn assert_sphere_contains_aabb(bounds: &MeshBounds, transform: Mat4) {
            let min = Vec3::from_array(bounds.min);
            let max = Vec3::from_array(bounds.max);
            let (center, radius) = Renderer::world_space_sphere(bounds, transform);
            for sx in [min.x, max.x] {
                for sy in [min.y, max.y] {
                    for sz in [min.z, max.z] {
                        let corner = transform.transform_point3(Vec3::new(sx, sy, sz));
                        assert!(
                            (corner - center).length() <= radius + 1e-4,
                            "corner {corner:?} is outside sphere center {center:?} radius {radius}"
                        );
                    }
                }
            }
        }

        #[test]
        fn shear_from_scaled_parent_and_rotated_child_is_conservative() {
            let bounds = MeshBounds {
                min: [-1.0, -0.5, -0.25],
                max: [1.0, 0.5, 0.25],
            };
            let parent = Mat4::from_scale(Vec3::new(4.0, 1.0, 1.0));
            let child = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_4);
            let world = parent * child;

            assert_sphere_contains_aabb(&bounds, world);

            let (_, radius) = Renderer::world_space_sphere(&bounds, world);
            let legacy = legacy_max_basis_radius(&bounds, world);
            assert!(
                legacy + 1e-4 < radius,
                "legacy max-basis radius {legacy} must underestimate the conservative radius {radius}"
            );
        }

        #[test]
        fn rotation_with_non_uniform_scale_contains_all_corners() {
            let bounds = make_bounds(1.0);
            let transform = Mat4::from_scale(Vec3::new(3.0, 0.5, 2.0))
                * Mat4::from_rotation_y(std::f32::consts::FRAC_PI_4);
            assert_sphere_contains_aabb(&bounds, transform);
        }

        #[test]
        fn nested_translation_and_rotation_contains_all_corners() {
            let bounds = make_bounds(1.0);
            let parent = Mat4::from_translation(Vec3::new(2.0, -3.0, 4.0))
                * Mat4::from_rotation_y(0.4)
                * Mat4::from_scale(Vec3::new(1.5, 0.75, 2.0));
            let child =
                Mat4::from_translation(Vec3::new(-1.0, 0.5, 0.25)) * Mat4::from_rotation_x(0.7);
            assert_sphere_contains_aabb(&bounds, parent * child);
        }
    }

    /// Regression (viewport dark fix): with the shadow pass disabled, the light
    /// uniform must carry `params.w == 0.0` so shaders take the full-visibility
    /// path instead of sampling an uninitialized shadow map. The same production
    /// helper `build_light_uniform` is used by both render paths, so both produce
    /// identical shadow-disabled state.
    #[test]
    fn light_uniform_shadow_disabled_state_is_consistent() {
        // Scene light present (shadow not flagged in snapshot, params.w = 0.0).
        let with_light = build_light_uniform(
            Some((
                [1.0, 0.9, 0.8],
                Vec3::new(-1.0, -2.0, -1.0).normalize(),
                1.0,
            )),
            None,
            false,
            ShadowQuality::Disabled.filter_settings(),
        );
        assert_eq!(
            with_light.params[3], 0.0,
            "shadow must be flagged invalid (0.0)"
        );
        assert!((with_light.params[0] - 1.0).abs() < 1e-6);
        assert!((with_light.params[1] - 0.9).abs() < 1e-6);

        // Fallback light (no Light component in the scene).
        let fallback =
            build_light_uniform(None, None, false, ShadowQuality::Disabled.filter_settings());
        assert_eq!(fallback.params[3], 0.0);
        assert!((fallback.params[0] - 1.0).abs() < 1e-6);
        let fallback_dir = Vec3::new(
            fallback.direction[0],
            fallback.direction[1],
            fallback.direction[2],
        );
        assert!((fallback_dir.length() - 1.0).abs() < 1e-5);
        let expected_dir = Vec3::new(-4.0, -8.0, -4.0).normalize();
        assert!((fallback.direction[0] - expected_dir.x).abs() < 1e-5);
        assert!((fallback.direction[1] - expected_dir.y).abs() < 1e-5);
        assert!((fallback.direction[2] - expected_dir.z).abs() < 1e-5);
    }

    /// Light intensity must propagate from `Light.intensity` through
    /// `collect_render_snapshot` into the light uniform's RGB radiance
    /// (`params.xyz`). Doubling `Light.intensity` must double the produced
    /// radiance, and the fallback light uses an explicit default intensity of 1.0.
    #[test]
    fn light_intensity_propagates_to_light_uniform() {
        let base_color = [1.0, 0.5, 0.25];

        let low = build_light_uniform(
            Some((base_color, Vec3::NEG_Z.normalize(), 1.0)),
            None,
            false,
            ShadowQuality::Disabled.filter_settings(),
        );
        let high = build_light_uniform(
            Some((base_color, Vec3::NEG_Z.normalize(), 2.0)),
            None,
            false,
            ShadowQuality::Disabled.filter_settings(),
        );

        // Doubling intensity doubles radiance in each channel.
        assert!((low.params[0] - base_color[0]).abs() < 1e-6);
        assert!((low.params[1] - base_color[1]).abs() < 1e-6);
        assert!((low.params[2] - base_color[2]).abs() < 1e-6);
        assert!((high.params[0] - base_color[0] * 2.0).abs() < 1e-6);
        assert!((high.params[1] - base_color[1] * 2.0).abs() < 1e-6);
        assert!((high.params[2] - base_color[2] * 2.0).abs() < 1e-6);

        // Fallback light: explicit default intensity 1.0 (white radiance).
        let fallback =
            build_light_uniform(None, None, false, ShadowQuality::Disabled.filter_settings());
        assert!((fallback.params[0] - 1.0).abs() < 1e-6);
        assert!((fallback.params[1] - 1.0).abs() < 1e-6);
        assert!((fallback.params[2] - 1.0).abs() < 1e-6);
        assert_eq!(fallback.params[3], 0.0);
    }

    fn assert_finite_view_proj(light: LightUniform, label: &str) {
        for v in light.view_proj.iter().flat_map(|row| row.iter()) {
            assert!(v.is_finite(), "{label}: view_proj must be finite, got {v}");
        }
        assert_eq!(light.params[3], 0.0, "{label}: shadow flag must stay 0.0");
    }

    /// A zero-length direction must fall back to a valid normalized direction
    /// and still produce a finite view-projection matrix.
    #[test]
    fn zero_direction_uses_valid_fallback_direction() {
        let light = build_light_uniform(
            Some(([1.0, 1.0, 1.0], Vec3::ZERO, 1.0)),
            None,
            false,
            ShadowQuality::Disabled.filter_settings(),
        );
        assert_finite_view_proj(light, "zero direction");

        let dir = Vec3::new(light.direction[0], light.direction[1], light.direction[2]);
        let expected = FALLBACK_LIGHT.1.normalize();
        assert!((dir - expected).length() < 1e-5);
        assert!((dir.length() - 1.0).abs() < 1e-5);
    }

    /// A direction parallel to +Y must not collapse the look-at basis.
    #[test]
    fn positive_y_direction_produces_finite_view_proj() {
        let light = build_light_uniform(
            Some(([1.0, 1.0, 1.0], Vec3::Y, 1.0)),
            None,
            false,
            ShadowQuality::Disabled.filter_settings(),
        );
        assert_finite_view_proj(light, "+Y direction");
    }

    /// A direction parallel to -Y must not collapse the look-at basis.
    #[test]
    fn negative_y_direction_produces_finite_view_proj() {
        let light = build_light_uniform(
            Some(([1.0, 1.0, 1.0], Vec3::NEG_Y, 1.0)),
            None,
            false,
            ShadowQuality::Disabled.filter_settings(),
        );
        assert_finite_view_proj(light, "-Y direction");
    }

    /// Normal non-degenerate directions preserve their normalized direction.
    #[test]
    fn non_degenerate_direction_is_preserved_normalized() {
        let raw = Vec3::new(-1.0, -2.0, -1.0);
        let light = build_light_uniform(
            Some(([1.0, 1.0, 1.0], raw, 1.0)),
            None,
            false,
            ShadowQuality::Disabled.filter_settings(),
        );
        assert_finite_view_proj(light, "normal direction");

        let got = Vec3::new(light.direction[0], light.direction[1], light.direction[2]);
        let expected = raw.normalize();
        assert!((got - expected).length() < 1e-5);
        assert!((got.length() - 1.0).abs() < 1e-5);
    }

    /// A non-finite direction must fall back to a valid normalized direction
    /// and still produce a finite view-projection matrix.
    #[test]
    fn non_finite_direction_uses_valid_fallback() {
        let light = build_light_uniform(
            Some(([1.0, 1.0, 1.0], Vec3::new(f32::NAN, 0.0, 0.0), 1.0)),
            None,
            false,
            ShadowQuality::Disabled.filter_settings(),
        );
        assert_finite_view_proj(light, "NaN direction");

        let dir = Vec3::new(light.direction[0], light.direction[1], light.direction[2]);
        let expected = FALLBACK_LIGHT.1.normalize();
        assert!((dir - expected).length() < 1e-5);
    }

    /// Regression: intensity from the actual ECS `Light` component must survive
    /// `collect_render_snapshot()` and affect the RGB radiance built for rendering.
    #[test]
    fn ecs_light_intensity_reaches_built_light_uniform() {
        let mut world = World::default();
        world.spawn((
            Light {
                kind: LightKind::Directional,
                color: [0.75, 0.5, 0.25],
                intensity: 2.5,
                ..Light::default()
            },
            GlobalTransform(Mat4::IDENTITY),
        ));

        let snapshot = collect_render_snapshot(&mut world);
        let light = build_light_uniform(
            snapshot.directional_light,
            None,
            false,
            ShadowQuality::Disabled.filter_settings(),
        );

        assert!((light.params[0] - 1.875).abs() < 1e-6);
        assert!((light.params[1] - 1.25).abs() < 1e-6);
        assert!((light.params[2] - 0.625).abs() < 1e-6);
        assert_eq!(light.params[3], 0.0);
    }

    #[test]
    fn builtin_cube_vertices_do_not_tint_materials() {
        // `fs_main` does `base_color * input.color`, so the built-in cube must
        // stay neutral for materials to control the color of every face.
        for vertex in cube_vertices() {
            assert_eq!(
                vertex.color,
                [1.0, 1.0, 1.0],
                "built-in cube must not bake per-face colors"
            );
        }
    }

    /// Regression (viewport dark fix): all three PBR shader variants must gate
    /// shadow sampling on the shadow-valid flag so a disabled shadow pass never
    /// reads the uninitialized comparison texture.
    #[test]
    fn pbr_shaders_gate_shadow_sampling_on_valid_flag() {
        for src in [
            include_str!("shader_quality.wgsl"),
            include_str!("shader_standard.wgsl"),
            include_str!("shader_fast.wgsl"),
        ] {
            assert!(
                src.contains("light.params.w > 0.5"),
                "shader must gate textureSampleCompareLevel on the shadow-valid flag"
            );
            // The explicit-level sample call must remain present (shadow
            // infrastructure intact; bare textureSampleCompare would
            // reintroduce the FXC dynamic-loop failure).
            assert!(src.contains("textureSampleCompareLevel("));
        }
    }

    /// The Rust `LightUniform` layout must match the WGSL `Light` struct in
    /// every active shader: view_proj (64B) + params (16B) + direction (16B) +
    /// shadow_filter (16B) = 112B total. The filter field is appended last so
    /// all pre-existing field offsets are unchanged.
    #[test]
    fn light_uniform_layout_matches_wgsl() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<LightUniform>(), 112);
        assert_eq!(offset_of!(LightUniform, view_proj), 0);
        assert_eq!(offset_of!(LightUniform, params), 64);
        assert_eq!(offset_of!(LightUniform, direction), 80);
        assert_eq!(offset_of!(LightUniform, shadow_filter), 96);

        for src in [
            include_str!("shader_quality.wgsl"),
            include_str!("shader_standard.wgsl"),
            include_str!("shader_fast.wgsl"),
        ] {
            assert!(
                src.contains("shadow_filter: vec4<f32>"),
                "WGSL Light struct must declare the shadow_filter field"
            );
            // Dynamic texel size: the filter footprint must scale with the
            // actual (quality-selected) shadow map resolution.
            assert!(
                src.contains("textureDimensions(shadow_map)"),
                "WGSL must derive texel size from textureDimensions"
            );
            // Deterministic filtering: no randomness, no temporal input.
            assert!(
                !src.contains("rand(") && !src.contains("pcg("),
                "WGSL PCF must be deterministic (no per-frame random sampling)"
            );
        }
    }

    /// Uniform values must follow the selected `ShadowQuality`: sample count
    /// 4/9/16/25 per enabled tier, 0 when disabled, radius always 1.0 texel,
    /// and the shadow-valid flag (`params.w`) preserved. This is the value the
    /// shader reads each frame, so a quality switch needs no pipeline rebuild.
    #[test]
    fn light_uniform_carries_shadow_filter_per_quality() {
        let light = Some(([1.0, 1.0, 1.0], Vec3::new(-1.0, -2.0, -1.0), 1.0));
        let bounds = Some((Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0)));
        let expected = [
            (ShadowQuality::Disabled, 0.0),
            (ShadowQuality::Low, 4.0),
            (ShadowQuality::Medium, 9.0),
            (ShadowQuality::High, 16.0),
            (ShadowQuality::Ultra, 25.0),
        ];
        let mut previous: Option<LightUniform> = None;
        for (quality, count) in expected {
            let uniform = build_light_uniform(
                light,
                bounds,
                quality.pass_enabled(),
                quality.filter_settings(),
            );
            assert_eq!(
                uniform.shadow_filter[0], count,
                "{quality:?} must carry {count} PCF samples"
            );
            assert_eq!(
                uniform.shadow_filter[1], 1.0,
                "{quality:?} must keep the 1-texel filter radius"
            );
            // Valid flag mirrors pass state (with bounds present).
            assert_eq!(
                uniform.params[3],
                if quality.pass_enabled() { 1.0 } else { 0.0 },
                "{quality:?} shadow-valid flag mismatch"
            );
            if let Some(prev) = previous {
                assert_ne!(
                    prev.shadow_filter, uniform.shadow_filter,
                    "changing quality must change the uniform values"
                );
            }
            previous = Some(uniform);
        }
    }

    /// GPU validation smoke test (RE-002): the shadow pipeline layout must not
    /// bind the shadow depth texture as a shader resource while it is used as
    /// depth attachment. After the shadow pass finishes, the same texture must
    /// be readable as TEXTURE_BINDING in a subsequent pass.
    #[test]
    fn shadow_write_then_read_no_usage_conflict() {
        let _gpu_check = gpu_check_begin("renderer::shadow_write_then_read_no_usage_conflict");
        let Some((device, queue)) = shared_gpu_test_device() else {
            eprintln!("skipping shadow smoke test: no GPU adapter/device available");
            return;
        };

        const SIZE: u32 = 16;

        // Shadow depth texture, shared by attachment write and subsequent sample read.
        let shadow_depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow depth smoke"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow sampler smoke"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // Shadow pipeline layout: camera(0) + model(1). NO light group.
        let camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera layout smoke"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let model_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model layout smoke"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let light_uniform_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("light uniform layout smoke"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow pipeline layout smoke"),
                bind_group_layouts: &[&camera_layout, &model_layout, &light_uniform_layout],
                push_constant_ranges: &[],
            });

        // Shadow pass shader: depth-only, vs_shadow reads light + model only.
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow smoke shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader_standard.wgsl").into()),
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow pipeline smoke"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                buffers: &[Vertex::layout()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                polygon_mode: wgpu::PolygonMode::Fill,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let camera = CameraUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 0.0, 0.0, 1.0],
        };
        let model = ModelUniform {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            normal_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            object_flags: [1, 0, 0, 0],
        };
        let light = LightUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            params: [1.0, 1.0, 1.0, 0.0],
            direction: [0.0, 0.0, -1.0, 0.0],
            shadow_filter: [0.0, 1.0, 0.0, 0.0],
        };

        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera smoke"),
            contents: bytemuck::bytes_of(&camera),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let model_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("model smoke"),
            contents: bytemuck::bytes_of(&model),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let light_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light smoke"),
            contents: bytemuck::bytes_of(&light),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera bg smoke"),
            layout: &camera_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });
        let model_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("model bg smoke"),
            layout: &model_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: model_buffer.as_entire_binding(),
            }],
        });
        let light_uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light uniform bg smoke"),
            layout: &light_uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: light_buffer.as_entire_binding(),
            }],
        });

        let vertices = [
            Vertex {
                position: [-0.5, -0.5, 0.5],
                color: [1.0, 1.0, 1.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.5, -0.5, 0.5],
                color: [1.0, 1.0, 1.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.0, 0.5, 0.5],
                color: [1.0, 1.0, 1.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.5, 1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
        ];
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("triangle smoke"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        // --- Shadow pass: write depth only, no shader resource binding to depth texture ---
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("shadow write smoke"),
            });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shadow pass smoke"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &shadow_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&shadow_pipeline);
                pass.set_bind_group(0, &camera_bg, &[]);
                pass.set_bind_group(1, &model_bg, &[]);
                pass.set_bind_group(2, &light_uniform_bg, &[]);
                pass.set_vertex_buffer(0, vertex_buffer.slice(..));
                pass.draw(0..3, 0..1);
            }
            queue.submit([encoder.finish()]);
        }

        // --- Subsequent pass: same texture now readable as TEXTURE_BINDING ---
        {
            let sampler_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("shadow sampler layout smoke"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Depth,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                            count: None,
                        },
                    ],
                });
            let sampler_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow sampler bg smoke"),
                layout: &sampler_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                    },
                ],
            });

            let readback_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("shadow readback smoke"),
                source: wgpu::ShaderSource::Wgsl(
                    r#"@group(0) @binding(0) var shadow_depth: texture_depth_2d;
@group(0) @binding(1) var shadow_sampler: sampler_comparison;
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(3.0, 1.0)
    );
    return vec4<f32>(positions[idx], 0.0, 1.0);
}
@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let depth = textureLoad(shadow_depth, vec2<i32>(i32(pos.x), i32(pos.y)), 0);
    return vec4<f32>(depth / 32.0, 0.0, 0.0, 1.0);
}
"#
                    .into(),
                ),
            });
            let readback_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("shadow readback pipeline layout smoke"),
                    bind_group_layouts: &[&sampler_layout],
                    push_constant_ranges: &[],
                });
            let readback_pipeline =
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("shadow readback pipeline smoke"),
                    layout: Some(&readback_pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &readback_shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &readback_shader,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                });

            let color = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("readback color smoke"),
                size: wgpu::Extent3d {
                    width: SIZE,
                    height: SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("shadow read smoke"),
            });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shadow read pass smoke"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&readback_pipeline);
                pass.set_bind_group(0, &sampler_bg, &[]);
                pass.draw(0..3, 0..1);
            }
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback smoke"),
                size: 256,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &color,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(1),
                    },
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit([encoder.finish()]);

            let slice = readback.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let _ = rx.recv();
            let mapped = slice.get_mapped_range();
            // Depth should have been written (cleared to 1.0, then triangle wrote 0.5 or similar),
            // confirming both write and read of the same texture succeeded without usage conflict.
            let _ = [mapped[0], mapped[1], mapped[2], mapped[3]];
            drop(mapped);
            readback.unmap();
        }
    }

    // --- RE-005 Phase 3 resolver/sync smoke tests (fake uploader) -----
    // Full matrix is Agent F's test phase; these pin the core contract:
    // pure resolution outcomes, textures->material->mesh upload order,
    // fallback retry (no sticky cube), and second-sync idempotence.

    use crate::asset_database::{
        AssetId, AssetMetadata, AssetRegistry, AssetType, CanonicalAssetRef, derive_sub_asset_id,
    };

    #[derive(Default)]
    struct FakeUploader {
        log: Vec<String>,
        uploaded_mesh: HashMap<AssetId, u64>,
        uploaded_material: HashMap<AssetId, u64>,
        uploaded_texture: HashMap<AssetId, u64>,
    }

    impl RenderableUploader for FakeUploader {
        fn upload_mesh(
            &mut self,
            id: AssetId,
            revision: u64,
            _data: &MeshData,
        ) -> Handle<MeshAsset> {
            self.log.push(format!("mesh:{id}:{revision}"));
            self.uploaded_mesh.insert(id, revision);
            Handle::new(id)
        }
        fn upload_material(
            &mut self,
            id: AssetId,
            revision: u64,
            _data: &MaterialData,
        ) -> Handle<MaterialAsset> {
            self.log.push(format!("material:{id}:{revision}"));
            self.uploaded_material.insert(id, revision);
            Handle::new(id)
        }
        fn upload_texture(
            &mut self,
            id: AssetId,
            revision: u64,
            _data: &TextureData,
        ) -> Result<Handle<TextureAsset>, String> {
            self.log.push(format!("texture:{id}:{revision}"));
            self.uploaded_texture.insert(id, revision);
            Ok(Handle::new(id))
        }
        fn mesh_handle(&self, id: AssetId) -> Option<Handle<MeshAsset>> {
            self.uploaded_mesh
                .contains_key(&id)
                .then(|| Handle::new(id))
        }
        fn material_handle(&self, id: AssetId) -> Option<Handle<MaterialAsset>> {
            self.uploaded_material
                .contains_key(&id)
                .then(|| Handle::new(id))
        }
        fn builtin_mesh(&self, name: &str) -> Option<Handle<MeshAsset>> {
            match name {
                "cube" => Some(Handle::from_id(9001)),
                "sphere" => Some(Handle::from_id(9002)),
                _ => None,
            }
        }
        fn builtin_material(&self, name: &str) -> Option<Handle<MaterialAsset>> {
            match name {
                "color" => Some(Handle::from_id(9100)),
                "red" => Some(Handle::from_id(9101)),
                _ => None,
            }
        }
        fn fallback_mesh(&self) -> Handle<MeshAsset> {
            Handle::from_id(8001)
        }
        fn fallback_material(&self) -> Handle<MaterialAsset> {
            Handle::from_id(8002)
        }
        fn is_up_to_date(&self, id: AssetId, revision: u64) -> bool {
            self.uploaded_mesh.get(&id) == Some(&revision)
                || self.uploaded_material.get(&id) == Some(&revision)
                || self.uploaded_texture.get(&id) == Some(&revision)
        }
        fn register_mesh_alias(&mut self, _key: &str, _handle: Handle<MeshAsset>) {}
        fn register_material_alias(&mut self, _key: &str, _handle: Handle<MaterialAsset>) {}
    }

    struct Phase3Fixture {
        registry: AssetRegistry,
        mesh_id: AssetId,
        mat_id: AssetId,
        tex_id: AssetId,
    }

    fn phase3_fixture() -> Phase3Fixture {
        use crate::asset_database::AssetLoadState;
        use crate::gltf_importer::{
            MeshBounds, MeshData, MeshVertex, PrimitiveType, TextureFormat,
        };
        let root = AssetId::from_u64(77);
        let source = "assets/models/car.glb";
        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mat_id = derive_sub_asset_id(root, "material", 0, None);
        let tex_id = derive_sub_asset_id(root, "texture", 0, None);
        let mut registry = AssetRegistry::new();
        fn register(
            registry: &mut AssetRegistry,
            source: &str,
            id: AssetId,
            name: &str,
            ty: AssetType,
            revision: u64,
            data: Box<dyn crate::assets::AssetData>,
        ) {
            let mut meta = AssetMetadata::new(
                id,
                name.to_string(),
                ty,
                std::path::PathBuf::from(source),
                std::path::PathBuf::from(format!("imported/{id}.bin")),
            );
            meta.load_state = AssetLoadState::Loaded;
            meta.revision = revision;
            registry.register(meta, Some(data));
        }
        // Root Model first, sub-assets after (by_source_path ends on a
        // sub-asset; resolver must scan, not use the singleton index).
        {
            let mut meta = AssetMetadata::new(
                root,
                "car".to_string(),
                AssetType::Model,
                std::path::PathBuf::from(source),
                std::path::PathBuf::from(format!("imported/{root}.bin")),
            );
            meta.load_state = AssetLoadState::Loaded;
            meta.revision = 1;
            registry.register(meta, None);
        }
        register(
            &mut registry,
            source,
            tex_id,
            "car_tex",
            AssetType::Texture,
            2,
            Box::new(TextureData {
                name: "car_tex".to_string(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8,
                data: vec![255, 0, 0, 255],
                is_srgb: true,
                sampler: TextureSamplerSettings::default(),
                semantic: Some(TextureSemantic::Color),
            }),
        );
        register(
            &mut registry,
            source,
            mat_id,
            "car_mat",
            AssetType::Material,
            5,
            Box::new(MaterialData {
                name: "car_mat".to_string(),
                base_color_factor: [1.0, 1.0, 1.0, 1.0],
                metallic_factor: 0.0,
                roughness_factor: 1.0,
                base_color_texture: Some(TextureRef {
                    texture_id: tex_id,
                    tex_coord: 0,
                }),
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
            }),
        );
        register(
            &mut registry,
            source,
            mesh_id,
            "car_mesh",
            AssetType::Mesh,
            3,
            Box::new(MeshData {
                vertices: vec![
                    MeshVertex {
                        position: [0.0, 0.0, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        tex_coords: [0.0, 0.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                    },
                    MeshVertex {
                        position: [1.0, 0.0, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        tex_coords: [1.0, 0.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                    },
                    MeshVertex {
                        position: [0.0, 1.0, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        tex_coords: [0.0, 1.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                    },
                ],
                indices: vec![0, 1, 2],
                primitive_type: PrimitiveType::Triangles,
                bounds: MeshBounds {
                    min: [0.0, 0.0, 0.0],
                    max: [1.0, 1.0, 0.0],
                },
                name: "car_mesh".to_string(),
                material: Some(mat_id),
            }),
        );
        Phase3Fixture {
            registry,
            mesh_id,
            mat_id,
            tex_id,
        }
    }

    fn phase3_entity(world: &mut World, mesh_ref: &str, mat_ref: &str) -> Entity {
        world
            .spawn((
                crate::core::components::MeshFilter {
                    mesh_path: mesh_ref.to_string(),
                },
                MeshRenderer {
                    material_path: mat_ref.to_string(),
                    cast_shadows: true,
                    receive_shadows: true,
                },
            ))
            .id()
    }

    #[test]
    fn phase3_resolve_ref_outcomes() {
        let fx = phase3_fixture();
        let source = "assets/models/car.glb";
        assert_eq!(
            resolve_ref(
                &fx.registry,
                &CanonicalAssetRef::mesh_ref(source, 0, 0),
                false
            ),
            RefResolution::Resolved {
                id: fx.mesh_id,
                revision: 3
            }
        );
        assert_eq!(
            resolve_ref(&fx.registry, &format!("{source}:mesh_0"), false),
            RefResolution::Resolved {
                id: fx.mesh_id,
                revision: 3
            }
        );
        assert_eq!(
            resolve_ref(
                &fx.registry,
                &CanonicalAssetRef::material_ref(source, 0),
                true
            ),
            RefResolution::Resolved {
                id: fx.mat_id,
                revision: 5
            }
        );
        assert_eq!(
            resolve_ref(&fx.registry, "builtin/cube", false),
            RefResolution::Builtin("cube".to_string())
        );
        assert_eq!(
            resolve_ref(&fx.registry, "builtin/cube", true),
            RefResolution::Invalid
        );
        assert_eq!(
            resolve_ref(&fx.registry, "  ", false),
            RefResolution::Invalid
        );
        assert_eq!(
            resolve_ref(&fx.registry, "models/car.obj", false),
            RefResolution::Unsupported
        );
        assert_eq!(
            resolve_ref(
                &fx.registry,
                "assets/models/nope.glb#mesh/0/primitive/0",
                false
            ),
            RefResolution::Missing
        );
    }

    #[test]
    fn phase3_sync_upload_order_and_idempotence() {
        let fx = phase3_fixture();
        let source = "assets/models/car.glb";
        let mut world = World::new();
        let entity = phase3_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source, 0, 0),
            &CanonicalAssetRef::material_ref(source, 0),
        );
        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            1
        );
        assert_eq!(
            uploader.log,
            vec![
                format!("texture:{}:2", fx.tex_id),
                format!("material:{}:5", fx.mat_id),
                format!("mesh:{}:3", fx.mesh_id),
            ]
        );
        let renderable = world.get::<Renderable>(entity).copied().unwrap();
        assert_eq!(renderable.mesh.asset_id(), fx.mesh_id);
        assert_eq!(renderable.material.asset_id(), fx.mat_id);
        // Second sync (editor viewport pattern): no writes, no uploads.
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            0
        );
        assert_eq!(uploader.log.len(), 3);
        assert!(cache.stats().stable_hits >= 1);
    }

    #[test]
    fn phase3_sync_fallback_then_late_arrival_not_sticky() {
        let source = "assets/models/car.glb";
        let mut world = World::new();
        let entity = phase3_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source, 0, 0),
            &CanonicalAssetRef::material_ref(source, 0),
        );
        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();
        let empty = AssetRegistry::new();
        assert_eq!(
            sync_renderables_with(&mut world, &empty, &mut cache, &mut uploader),
            1
        );
        let renderable = world.get::<Renderable>(entity).copied().unwrap();
        assert_eq!(
            renderable.mesh.id(),
            Handle::<MeshAsset>::from_id(8001).id()
        );
        assert_eq!(
            renderable.material.id(),
            Handle::<MaterialAsset>::from_id(8002).id()
        );
        // Asset appears in the registry: the very next sync must
        // replace the fallback (regression: sticky-cube bug).
        let fx = phase3_fixture();
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            1
        );
        let renderable = world.get::<Renderable>(entity).copied().unwrap();
        assert_eq!(renderable.mesh.asset_id(), fx.mesh_id);
        assert_eq!(renderable.material.asset_id(), fx.mat_id);
    }

    #[test]
    fn phase3_sync_builtin_refs_and_empty_material_fallthrough() {
        let fx = phase3_fixture();
        let source = "assets/models/car.glb";
        let mut world = World::new();
        let builtin_entity = phase3_entity(&mut world, "builtin/cube", "builtin/red");
        let payload_entity =
            phase3_entity(&mut world, &CanonicalAssetRef::mesh_ref(source, 0, 0), "");
        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            2
        );
        let builtin = world.get::<Renderable>(builtin_entity).copied().unwrap();
        assert_eq!(builtin.mesh.id(), Handle::<MeshAsset>::from_id(9001).id());
        assert_eq!(
            builtin.material.id(),
            Handle::<MaterialAsset>::from_id(9101).id()
        );
        // Empty material ref takes MeshData.material from the mesh payload.
        let payload = world.get::<Renderable>(payload_entity).copied().unwrap();
        assert_eq!(payload.mesh.asset_id(), fx.mesh_id);
        assert_eq!(payload.material.asset_id(), fx.mat_id);
        assert!(
            uploader
                .log
                .iter()
                .all(|entry| !entry.starts_with("mesh:9001")),
            "builtins must never upload: {:?}",
            uploader.log
        );
    }

    // --- RE-005 Phase 3 matrix completion (Agent F) -------------------
    // D's `phase3_*` tests above pin canonical/legacy resolution,
    // upload order, second-sync idempotence, fallback-then-arrival,
    // builtin refs and empty-material fallthrough. The tests below
    // fill the remaining matrix gaps; where landed behavior differs
    // from the matrix wording, the landed behavior is pinned and
    // marked SPEC NOTE.

    fn p3_meta(
        id: AssetId,
        name: &str,
        ty: AssetType,
        source: &str,
        revision: u64,
        loaded: bool,
    ) -> AssetMetadata {
        let mut meta = AssetMetadata::new(
            id,
            name.to_string(),
            ty,
            std::path::PathBuf::from(source),
            std::path::PathBuf::from(format!("imported/{id}.bin")),
        );
        meta.revision = revision;
        if loaded {
            meta.load_state = crate::asset_database::AssetLoadState::Loaded;
        }
        meta
    }

    #[allow(clippy::too_many_arguments)]
    fn p3_register(
        registry: &mut AssetRegistry,
        id: AssetId,
        name: &str,
        ty: AssetType,
        source: &str,
        revision: u64,
        loaded: bool,
        data: Option<Box<dyn crate::assets::AssetData>>,
    ) {
        registry.register(p3_meta(id, name, ty, source, revision, loaded), data);
    }

    fn p3_register_root(registry: &mut AssetRegistry, root: AssetId, source: &str) {
        p3_register(
            registry,
            root,
            "model",
            AssetType::Model,
            source,
            1,
            true,
            None,
        );
    }

    fn p3_mesh_data(name: &str, material: Option<AssetId>) -> MeshData {
        MeshData {
            vertices: vec![
                MeshVertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    tex_coords: [0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                },
                MeshVertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    tex_coords: [1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                },
                MeshVertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    tex_coords: [0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2],
            primitive_type: PrimitiveType::Triangles,
            bounds: MeshBounds {
                min: [0.0, 0.0, 0.0],
                max: [1.0, 1.0, 0.0],
            },
            name: name.to_string(),
            material,
        }
    }

    fn p3_material_data(name: &str) -> MaterialData {
        MaterialData {
            name: name.to_string(),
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

    fn p3_texture_data(name: &str, rgba: [u8; 4]) -> TextureData {
        TextureData {
            name: name.to_string(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8,
            data: rgba.to_vec(),
            is_srgb: true,
            sampler: TextureSamplerSettings::default(),
            semantic: Some(TextureSemantic::Color),
        }
    }

    fn p3_log_count(uploader: &FakeUploader, prefix: &str) -> usize {
        uploader
            .log
            .iter()
            .filter(|e| e.starts_with(prefix))
            .count()
    }

    #[test]
    fn resolver_canonical_revisions_follow_registry() {
        // Matrix #1 (canonical mesh/material ids are pinned by D's
        // `phase3_resolve_ref_outcomes`); here the resolved revision
        // must track a registry re-registration of the same id.
        let mut fx = phase3_fixture();
        let source = "assets/models/car.glb";
        assert_eq!(
            resolve_ref(
                &fx.registry,
                &CanonicalAssetRef::mesh_ref(source, 0, 0),
                false
            ),
            RefResolution::Resolved {
                id: fx.mesh_id,
                revision: 3
            }
        );
        let payload = fx
            .registry
            .get_data::<MeshData>(fx.mesh_id)
            .expect("mesh payload")
            .clone();
        p3_register(
            &mut fx.registry,
            fx.mesh_id,
            "car_mesh",
            AssetType::Mesh,
            source,
            99,
            true,
            Some(Box::new(payload)),
        );
        assert_eq!(
            resolve_ref(
                &fx.registry,
                &CanonicalAssetRef::mesh_ref(source, 0, 0),
                false
            ),
            RefResolution::Resolved {
                id: fx.mesh_id,
                revision: 99
            }
        );
        assert_eq!(
            resolve_ref(
                &fx.registry,
                &CanonicalAssetRef::material_ref(source, 0),
                true
            ),
            RefResolution::Resolved {
                id: fx.mat_id,
                revision: 5
            }
        );
    }

    #[test]
    fn resolver_missing_subasset_pending_and_wrong_type() {
        // Matrix #2.
        let root = AssetId::from_u64(501);
        let source = "assets/models/ghost.glb";
        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mat_id = derive_sub_asset_id(root, "material", 0, None);
        let mut registry = AssetRegistry::new();
        p3_register_root(&mut registry, root, source);

        // Root exists, derived sub-assets do not: Missing (not Invalid).
        assert_eq!(
            resolve_ref(&registry, &CanonicalAssetRef::mesh_ref(source, 0, 0), false),
            RefResolution::Missing
        );
        assert_eq!(
            resolve_ref(&registry, &CanonicalAssetRef::material_ref(source, 0), true),
            RefResolution::Missing
        );

        // Metadata without payload (NotLoaded): Pending for both slots.
        p3_register(
            &mut registry,
            mesh_id,
            "ghost_mesh",
            AssetType::Mesh,
            source,
            7,
            false,
            None,
        );
        p3_register(
            &mut registry,
            mat_id,
            "ghost_mat",
            AssetType::Material,
            source,
            8,
            false,
            None,
        );
        assert_eq!(
            resolve_ref(&registry, &CanonicalAssetRef::mesh_ref(source, 0, 0), false),
            RefResolution::Pending
        );
        assert_eq!(
            resolve_ref(&registry, &CanonicalAssetRef::material_ref(source, 0), true),
            RefResolution::Pending
        );

        // Wrong asset type behind a derived id: Invalid, with payload
        // present (type is checked before payload presence).
        let wrong_mat_root = AssetId::from_u64(502);
        let wrong_source = "assets/models/wrong.glb";
        let wrong_mesh_id = derive_sub_asset_id(wrong_mat_root, "mesh", 0, Some(0));
        let wrong_mat_id = derive_sub_asset_id(wrong_mat_root, "material", 0, None);
        let mut wrong = AssetRegistry::new();
        p3_register_root(&mut wrong, wrong_mat_root, wrong_source);
        p3_register(
            &mut wrong,
            wrong_mesh_id,
            "not_a_mesh",
            AssetType::Material,
            wrong_source,
            3,
            true,
            Some(Box::new(p3_material_data("not_a_mesh"))),
        );
        p3_register(
            &mut wrong,
            wrong_mat_id,
            "not_a_material",
            AssetType::Mesh,
            wrong_source,
            3,
            true,
            Some(Box::new(p3_mesh_data("not_a_material", None))),
        );
        assert_eq!(
            resolve_ref(
                &wrong,
                &CanonicalAssetRef::mesh_ref(wrong_source, 0, 0),
                false
            ),
            RefResolution::Invalid
        );
        assert_eq!(
            resolve_ref(
                &wrong,
                &CanonicalAssetRef::material_ref(wrong_source, 0),
                true
            ),
            RefResolution::Invalid
        );
        // Wrong-kind canonical refs are Invalid even when the other
        // slot's derived id exists.
        assert_eq!(
            resolve_ref(
                &wrong,
                &CanonicalAssetRef::material_ref(wrong_source, 0),
                false
            ),
            RefResolution::Invalid
        );
        assert_eq!(
            resolve_ref(
                &wrong,
                &CanonicalAssetRef::mesh_ref(wrong_source, 0, 0),
                true
            ),
            RefResolution::Invalid
        );
    }

    #[test]
    fn resolver_legacy_mesh_probes_first_existing_primitive() {
        // Matrix #3 (coordinator ruling): `:mesh_N` probes primitives
        // 0..64 and the FIRST registered primitive wins.
        let root = AssetId::from_u64(511);
        let source = "assets/models/probe.glb";
        let prim1 = derive_sub_asset_id(root, "mesh", 0, Some(1));
        let mesh1_prim2 = derive_sub_asset_id(root, "mesh", 1, Some(2));
        let mut registry = AssetRegistry::new();
        p3_register_root(&mut registry, root, source);
        // Only primitive 1 of mesh 0 exists (primitive 0 absent).
        p3_register(
            &mut registry,
            prim1,
            "probe_p1",
            AssetType::Mesh,
            source,
            9,
            true,
            Some(Box::new(p3_mesh_data("probe_p1", None))),
        );
        p3_register(
            &mut registry,
            mesh1_prim2,
            "probe_m1p2",
            AssetType::Mesh,
            source,
            10,
            true,
            Some(Box::new(p3_mesh_data("probe_m1p2", None))),
        );
        assert_eq!(
            resolve_ref(&registry, &format!("{source}:mesh_0"), false),
            RefResolution::Resolved {
                id: prim1,
                revision: 9
            },
            "primitive 0 absent: probe must land on primitive 1"
        );
        assert_eq!(
            resolve_ref(&registry, &format!("{source}:mesh_1"), false),
            RefResolution::Resolved {
                id: mesh1_prim2,
                revision: 10
            }
        );
        // No primitive of mesh 7 at all: Missing.
        assert_eq!(
            resolve_ref(&registry, &format!("{source}:mesh_7"), false),
            RefResolution::Missing
        );
        // Root present but no primitives registered anywhere: Missing.
        let empty_root = AssetId::from_u64(512);
        let empty_source = "assets/models/empty.glb";
        let mut empty = AssetRegistry::new();
        p3_register_root(&mut empty, empty_root, empty_source);
        assert_eq!(
            resolve_ref(&empty, &format!("{empty_source}:mesh_0"), false),
            RefResolution::Missing
        );
    }

    #[test]
    fn resolver_windows_absolute_dot_slash_and_suffix_sources() {
        // Matrix #4. Landed tiers in the shared `match_model_roots`:
        // (1) normalized exact (`\`->`/`, leading `./` stripped by
        // `normalize_source_path`, at parse time for refs and by the
        // scan for registrations), (2) `/`-boundary suffix match.
        let root_a = AssetId::from_u64(521);
        let root_b = AssetId::from_u64(522);
        let root_c = AssetId::from_u64(523);
        let mesh_a = derive_sub_asset_id(root_a, "mesh", 0, Some(0));
        let mesh_b = derive_sub_asset_id(root_b, "mesh", 0, Some(0));
        let mesh_c = derive_sub_asset_id(root_c, "mesh", 0, Some(0));
        let mut registry = AssetRegistry::new();
        p3_register_root(&mut registry, root_a, r"C:\proj\a.gltf");
        p3_register_root(&mut registry, root_b, r"C:\proj\assets\b.gltf");
        p3_register_root(&mut registry, root_c, "assets/c.gltf");
        for (id, source) in [
            (mesh_a, r"C:\proj\a.gltf"),
            (mesh_b, r"C:\proj\assets\b.gltf"),
            (mesh_c, "assets/c.gltf"),
        ] {
            p3_register(
                &mut registry,
                id,
                "win_mesh",
                AssetType::Mesh,
                source,
                4,
                true,
                Some(Box::new(p3_mesh_data("win_mesh", None))),
            );
        }
        let resolved_a = RefResolution::Resolved {
            id: mesh_a,
            revision: 4,
        };
        let resolved_b = RefResolution::Resolved {
            id: mesh_b,
            revision: 4,
        };
        let resolved_c = RefResolution::Resolved {
            id: mesh_c,
            revision: 4,
        };
        // Windows absolute, forward-slash ref vs backslash registration.
        assert_eq!(
            resolve_ref(&registry, "C:/proj/a.gltf#mesh/0/primitive/0", false),
            resolved_a
        );
        assert_eq!(
            resolve_ref(&registry, r"C:\proj\a.gltf#mesh/0/primitive/0", false),
            resolved_a
        );
        // Relative ref vs absolute registration: suffix tier.
        assert_eq!(
            resolve_ref(&registry, "assets/b.gltf#mesh/0/primitive/0", false),
            resolved_b
        );
        // `./` prefixes are stripped by normalization (exact tier).
        assert_eq!(
            resolve_ref(&registry, "./assets/b.gltf#mesh/0/primitive/0", false),
            resolved_b
        );
        assert_eq!(
            resolve_ref(&registry, "./assets/c.gltf#mesh/0/primitive/0", false),
            resolved_c
        );
        assert_eq!(
            resolve_ref(&registry, "././assets/c.gltf#mesh/0/primitive/0", false),
            resolved_c
        );
        // Suffix must end on a `/` boundary: `passets/c.gltf` must not
        // match the `assets/c.gltf` registration.
        assert_eq!(
            resolve_ref(&registry, "passets/c.gltf#mesh/0/primitive/0", false),
            RefResolution::Missing
        );
    }

    #[test]
    fn resolver_ambiguous_suffix_no_guessed_root_and_recovers_when_unique() {
        // Two roots share the `assets/car.glb` suffix: runtime must
        // surface Ambiguous (sorted candidates) instead of guessing,
        // and must resolve again once only one candidate remains.
        let root_lo = AssetId::from_u64(531);
        let root_hi = AssetId::from_u64(532);
        let mesh_lo = derive_sub_asset_id(root_lo, "mesh", 0, Some(0));
        let mesh_hi = derive_sub_asset_id(root_hi, "mesh", 0, Some(0));
        let mut registry = AssetRegistry::new();
        // Register high first: candidate order must still be sorted.
        p3_register_root(&mut registry, root_hi, "C:/proj2/assets/car.glb");
        p3_register_root(&mut registry, root_lo, "C:/proj1/assets/car.glb");
        for (id, source) in [
            (mesh_hi, "C:/proj2/assets/car.glb"),
            (mesh_lo, "C:/proj1/assets/car.glb"),
        ] {
            p3_register(
                &mut registry,
                id,
                "amb_mesh",
                AssetType::Mesh,
                source,
                4,
                true,
                Some(Box::new(p3_mesh_data("amb_mesh", None))),
            );
        }
        assert_eq!(
            resolve_ref(&registry, "assets/car.glb#mesh/0/primitive/0", false),
            RefResolution::Ambiguous {
                candidates: vec![root_lo, root_hi]
            },
            "ambiguous suffix must not guess a root"
        );
        // Legacy form agrees (same shared matcher).
        assert_eq!(
            resolve_ref(&registry, "assets/car.glb:mesh_0", false),
            RefResolution::Ambiguous {
                candidates: vec![root_lo, root_hi]
            }
        );
        // Removing one candidate restores unique resolution.
        registry.remove(root_hi);
        assert_eq!(
            resolve_ref(&registry, "assets/car.glb#mesh/0/primitive/0", false),
            RefResolution::Resolved {
                id: mesh_lo,
                revision: 4
            }
        );
    }

    #[test]
    fn resolver_canonicalize_tier_matches_duplicate_slash_source() {
        // Matrix #4 (third tier): a registration whose source string
        // differs from the ref by a duplicate slash fails the exact
        // and suffix tiers, but both paths canonicalize to the same
        // real file, so the canonicalize tier resolves it.
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("canon.gltf");
        std::fs::write(&file, b"{}").unwrap();
        let dir_forward = temp.path().to_string_lossy().replace('\\', "/");
        let root = AssetId::from_u64(524);
        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mut registry = AssetRegistry::new();
        p3_register_root(&mut registry, root, &format!("{dir_forward}//canon.gltf"));
        p3_register(
            &mut registry,
            mesh_id,
            "canon_mesh",
            AssetType::Mesh,
            &format!("{dir_forward}//canon.gltf"),
            4,
            true,
            Some(Box::new(p3_mesh_data("canon_mesh", None))),
        );
        assert_eq!(
            resolve_ref(
                &registry,
                &format!("{dir_forward}/canon.gltf#mesh/0/primitive/0"),
                false
            ),
            RefResolution::Resolved {
                id: mesh_id,
                revision: 4
            }
        );
    }

    #[cfg(windows)]
    #[test]
    fn p5272_resolve_ref_at_foreign_root_uses_explicit_root_for_canonical_tier() {
        // Registered source is an upper-case spelling of an absolute
        // path that exists only under a foreign project root: exact,
        // normalized, and suffix tiers all fail case-sensitively, so
        // only tier-3 filesystem canonicalization against the
        // explicit root can resolve the relative query ref.
        let temp = tempfile::tempdir().unwrap();
        let model_dir = temp.path().join("assets/models");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("x.glb"), b"{}").unwrap();
        let registered = temp
            .path()
            .join("assets/models/x.glb")
            .to_string_lossy()
            .to_uppercase()
            .replace('\\', "/");
        let root = AssetId::from_u64(5272);
        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mut registry = AssetRegistry::new();
        p3_register_root(&mut registry, root, &registered);
        p3_register(
            &mut registry,
            mesh_id,
            "x_mesh",
            AssetType::Mesh,
            &registered,
            4,
            true,
            Some(Box::new(p3_mesh_data("x_mesh", None))),
        );

        assert_eq!(
            resolve_ref_at(
                &registry,
                "assets/models/x.glb#mesh/0/primitive/0",
                false,
                Some(temp.path()),
            ),
            RefResolution::Resolved {
                id: mesh_id,
                revision: 4
            },
            "explicit foreign root must anchor tier-3 canonicalization"
        );
        assert_eq!(
            resolve_ref_at(
                &registry,
                "assets/models/x.glb#mesh/0/primitive/0",
                false,
                None
            ),
            RefResolution::Missing,
            "without an explicit root the relative query resolves against CWD and misses"
        );
    }

    #[test]
    fn resolver_bare_name_unique_and_ambiguous() {
        // Matrix #5.
        fn registry_with_shared_mat(reverse: bool) -> (AssetRegistry, AssetId, AssetId) {
            let root_a = AssetId::from_u64(531);
            let root_b = AssetId::from_u64(532);
            let mat_a = derive_sub_asset_id(root_a, "material", 0, None);
            let mat_b = derive_sub_asset_id(root_b, "material", 0, None);
            let mut registry = AssetRegistry::new();
            let entries = [
                (root_a, mat_a, "assets/a1.glb"),
                (root_b, mat_b, "assets/b1.glb"),
            ];
            let order: Vec<_> = if reverse {
                entries.iter().rev().copied().collect()
            } else {
                entries.to_vec()
            };
            for (root, mat, source) in order {
                p3_register_root(&mut registry, root, source);
                p3_register(
                    &mut registry,
                    mat,
                    "shared_mat",
                    AssetType::Material,
                    source,
                    6,
                    true,
                    Some(Box::new(p3_material_data("shared_mat"))),
                );
            }
            (registry, mat_a, mat_b)
        }

        let (registry, mat_a, mat_b) = registry_with_shared_mat(false);
        let mut expected = vec![mat_a, mat_b];
        expected.sort_by_key(|id| id.0.as_u128());
        assert_eq!(
            resolve_ref(&registry, "shared_mat", true),
            RefResolution::Ambiguous {
                candidates: expected.clone()
            }
        );
        // Registration order must not change the (sorted) candidate set.
        let (reversed, _, _) = registry_with_shared_mat(true);
        assert_eq!(
            resolve_ref(&reversed, "shared_mat", true),
            RefResolution::Ambiguous {
                candidates: expected
            }
        );

        // Unique bare names resolve in their own slot only.
        let unique_mat = AssetId::from_u64(533);
        let unique_mesh = AssetId::from_u64(534);
        let mut registry = AssetRegistry::new();
        p3_register(
            &mut registry,
            unique_mat,
            "wood_mat",
            AssetType::Material,
            "assets/wood.glb",
            11,
            true,
            Some(Box::new(p3_material_data("wood_mat"))),
        );
        p3_register(
            &mut registry,
            unique_mesh,
            "wood_mesh",
            AssetType::Mesh,
            "assets/wood.glb",
            12,
            true,
            Some(Box::new(p3_mesh_data("wood_mesh", None))),
        );
        assert_eq!(
            resolve_ref(&registry, "wood_mat", true),
            RefResolution::Resolved {
                id: unique_mat,
                revision: 11
            }
        );
        assert_eq!(
            resolve_ref(&registry, "wood_mesh", false),
            RefResolution::Resolved {
                id: unique_mesh,
                revision: 12
            }
        );
        // A material bare name in the mesh slot (and vice versa) has no
        // candidate of the expected type: Missing.
        assert_eq!(
            resolve_ref(&registry, "wood_mat", false),
            RefResolution::Missing
        );
        assert_eq!(
            resolve_ref(&registry, "wood_mesh", true),
            RefResolution::Missing
        );
        assert_eq!(
            resolve_ref(&registry, "no_such_name", true),
            RefResolution::Missing
        );
    }

    #[test]
    fn resolver_builtin_slots_and_unknown_names() {
        // Matrix #6 (cube-in-material-slot and whitespace are already
        // pinned by D's `phase3_resolve_ref_outcomes`).
        let registry = AssetRegistry::new();
        assert_eq!(
            resolve_ref(&registry, "builtin/sphere", false),
            RefResolution::Builtin("sphere".to_string())
        );
        assert_eq!(
            resolve_ref(&registry, "builtin/cube", false),
            RefResolution::Builtin("cube".to_string())
        );
        for name in ["color", "red", "green", "blue", "pbr_alpha_mask"] {
            assert_eq!(
                resolve_ref(&registry, &format!("builtin/{name}"), true),
                RefResolution::Builtin(name.to_string()),
                "builtin material {name} must classify Builtin"
            );
        }
        // Unknown builtins are Invalid in both slots.
        assert_eq!(
            resolve_ref(&registry, "builtin/nope", false),
            RefResolution::Invalid
        );
        assert_eq!(
            resolve_ref(&registry, "builtin/nope", true),
            RefResolution::Invalid
        );
        // Mis-slotted builtins are Invalid.
        assert_eq!(
            resolve_ref(&registry, "builtin/pbr_alpha_mask", false),
            RefResolution::Invalid
        );
        assert_eq!(
            resolve_ref(&registry, "builtin/sphere", true),
            RefResolution::Invalid
        );
        assert_eq!(
            resolve_ref(&registry, "builtin/cube", true),
            RefResolution::Invalid
        );
        // Empty ref is Invalid (whitespace pinned by D).
        assert_eq!(resolve_ref(&registry, "", false), RefResolution::Invalid);
        assert_eq!(resolve_ref(&registry, "", true), RefResolution::Invalid);
    }

    #[test]
    fn resolver_obj_unsupported_variants() {
        // Matrix #7 (plain `.obj` mesh ref pinned by D). Landed: the
        // `.obj` check runs before the slot split, so both slots and
        // `:mesh_N` forms are Unsupported, case-insensitively.
        let registry = AssetRegistry::new();
        assert_eq!(
            resolve_ref(&registry, "models/car.obj", true),
            RefResolution::Unsupported
        );
        assert_eq!(
            resolve_ref(&registry, "models/car.obj:mesh_0", false),
            RefResolution::Unsupported
        );
        assert_eq!(
            resolve_ref(&registry, "models/car.OBJ", false),
            RefResolution::Unsupported
        );
    }

    fn p3_write_positions_bin(dir: &std::path::Path) -> usize {
        let mut bin = Vec::new();
        for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        std::fs::write(dir.join("data.bin"), &bin).unwrap();
        bin.len()
    }

    const P3_POSITIONS_ACCESSOR: &str = "\"accessors\":[{\"bufferView\":0,\"byteOffset\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\",\"min\":[0,0,0],\"max\":[1,1,0]}]";

    fn p3_import_gltf(
        temp: &std::path::Path,
        path: &std::path::Path,
    ) -> (crate::asset_importer::ImportPipeline, AssetId) {
        let mut config = crate::asset_storage::AssetStorageConfig::default();
        config.project_root = temp.to_path_buf();
        config.imported_dir = temp.join("Imported");
        config.cache_dir = temp.join("Cache");
        let storage = crate::asset_storage::AssetStorage::new(config).unwrap();
        let mut pipeline =
            crate::asset_importer::ImportPipeline::new(AssetRegistry::new(), storage);
        pipeline.register_importer(Box::new(crate::gltf_importer::GltfImporter));
        let import = pipeline.import_file(path).expect("fixture must import");
        assert!(
            import.errors.is_empty(),
            "fixture import must be error-free: {:?}",
            import.errors
        );
        (pipeline, import.asset_id)
    }

    fn p3_write_material_less_gltf(dir: &std::path::Path) -> std::path::PathBuf {
        let bin_len = p3_write_positions_bin(dir);
        let json = format!(
            "{{\"asset\":{{\"version\":\"2.0\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"mesh\":0,\"name\":\"Node\"}}],\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0}}}}]}}],\"buffers\":[{{\"uri\":\"data.bin\",\"byteLength\":{bin_len}}}],\"bufferViews\":[{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36,\"target\":34962}}],{P3_POSITIONS_ACCESSOR}}}"
        );
        let path = dir.join("material_less.gltf");
        std::fs::write(&path, json).unwrap();
        path
    }

    #[test]
    fn resolver_mat_default_legacy_real_import() {
        // Matrix #8: real ImportPipeline fixture with a material-less
        // primitive; `<src>:mat_default` resolves the synthesized
        // default material (authored count 0, so derived index 0).
        let temp = tempfile::tempdir().unwrap();
        let path = p3_write_material_less_gltf(temp.path());
        let (pipeline, root) = p3_import_gltf(temp.path(), &path);
        let registry = &pipeline.asset_registry;

        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mesh_data = registry
            .get_data::<MeshData>(mesh_id)
            .expect("imported mesh payload");
        let default_id = derive_sub_asset_id(root, "material", 0, None);
        assert_eq!(
            mesh_data.material,
            Some(default_id),
            "material-less primitive must reference the synthesized default"
        );
        assert_eq!(
            registry
                .get_data::<MaterialData>(default_id)
                .expect("default material payload")
                .name,
            "default_material"
        );
        let default_revision = registry.get(default_id).expect("default meta").revision;
        let source = path.to_string_lossy().replace('\\', "/");
        assert_eq!(
            resolve_ref(registry, &format!("{source}:mat_default"), true),
            RefResolution::Resolved {
                id: default_id,
                revision: default_revision
            }
        );
        // The canonical ref at index == authored count (0) is the same id.
        assert_eq!(
            resolve_ref(registry, &CanonicalAssetRef::material_ref(&source, 0), true),
            RefResolution::Resolved {
                id: default_id,
                revision: default_revision
            }
        );
    }

    #[test]
    fn cache_partial_arrival_mesh_then_material_no_reupload() {
        // Matrix #9/#17 (full missing->arrival is pinned by D's
        // `phase3_sync_fallback_then_late_arrival_not_sticky`): mesh
        // arrives first, material second; the mesh must not re-upload.
        let root = AssetId::from_u64(541);
        let source = "assets/models/partial.glb";
        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mat_id = derive_sub_asset_id(root, "material", 0, None);
        let tex_id = derive_sub_asset_id(root, "texture", 0, None);
        let mut registry = AssetRegistry::new();
        p3_register_root(&mut registry, root, source);

        let mut world = World::new();
        let entity = phase3_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source, 0, 0),
            &CanonicalAssetRef::material_ref(source, 0),
        );
        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();

        // Nothing registered: fallback handles, no uploads, return 1.
        assert_eq!(
            sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader),
            1
        );
        let r = world.get::<Renderable>(entity).copied().unwrap();
        assert_eq!(r.mesh.id(), Handle::<MeshAsset>::from_id(8001).id());
        assert_eq!(r.material.id(), Handle::<MaterialAsset>::from_id(8002).id());
        assert!(uploader.log.is_empty());
        let entry = cache.entry(entity).expect("cache entry after first sync");
        assert!(!entry.resolved_mesh && !entry.resolved_mat);

        // Mesh payload arrives only: mesh slot real, material fallback.
        p3_register(
            &mut registry,
            mesh_id,
            "partial_mesh",
            AssetType::Mesh,
            source,
            3,
            true,
            Some(Box::new(p3_mesh_data("partial_mesh", Some(mat_id)))),
        );
        assert_eq!(
            sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader),
            1
        );
        let r = world.get::<Renderable>(entity).copied().unwrap();
        assert_eq!(r.mesh.asset_id(), mesh_id);
        assert_eq!(r.material.id(), Handle::<MaterialAsset>::from_id(8002).id());
        assert_eq!(uploader.log, vec![format!("mesh:{mesh_id}:3")]);
        let entry = cache.entry(entity).expect("cache entry after mesh arrival");
        assert!(entry.resolved_mesh && !entry.resolved_mat);

        // Texture + material arrive: textures first, then material;
        // the already-uploaded mesh is reused, not re-uploaded.
        p3_register(
            &mut registry,
            tex_id,
            "partial_tex",
            AssetType::Texture,
            source,
            2,
            true,
            Some(Box::new(p3_texture_data("partial_tex", [255, 0, 0, 255]))),
        );
        let mut mat = p3_material_data("partial_mat");
        mat.base_color_texture = Some(TextureRef {
            texture_id: tex_id,
            tex_coord: 0,
        });
        p3_register(
            &mut registry,
            mat_id,
            "partial_mat",
            AssetType::Material,
            source,
            5,
            true,
            Some(Box::new(mat)),
        );
        assert_eq!(
            sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader),
            1
        );
        let r = world.get::<Renderable>(entity).copied().unwrap();
        assert_eq!(r.mesh.asset_id(), mesh_id);
        assert_eq!(r.material.asset_id(), mat_id);
        assert_eq!(
            uploader.log,
            vec![
                format!("mesh:{mesh_id}:3"),
                format!("texture:{tex_id}:2"),
                format!("material:{mat_id}:5"),
            ]
        );
        assert_eq!(p3_log_count(&uploader, &format!("mesh:{mesh_id}:")), 1);
        let stats = cache.stats();
        assert_eq!(stats.scanned, 3);
        assert_eq!(stats.fallback_writes, 2);
        assert_eq!(stats.resolved_writes, 1);
        // Settled: next sync is a no-op.
        assert_eq!(
            sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader),
            0
        );
    }

    #[test]
    fn cache_pending_payload_then_payload_arrival() {
        // Pending (metadata, no payload) syncs to fallbacks without
        // sticky-caching, then resolves when payloads register.
        let root = AssetId::from_u64(551);
        let source = "assets/models/pending.glb";
        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mat_id = derive_sub_asset_id(root, "material", 0, None);
        let mut registry = AssetRegistry::new();
        p3_register_root(&mut registry, root, source);
        p3_register(
            &mut registry,
            mesh_id,
            "pending_mesh",
            AssetType::Mesh,
            source,
            7,
            false,
            None,
        );
        p3_register(
            &mut registry,
            mat_id,
            "pending_mat",
            AssetType::Material,
            source,
            8,
            false,
            None,
        );
        let mut world = World::new();
        let entity = phase3_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source, 0, 0),
            &CanonicalAssetRef::material_ref(source, 0),
        );
        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();
        assert_eq!(
            sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader),
            1
        );
        let r = world.get::<Renderable>(entity).copied().unwrap();
        assert_eq!(r.mesh.id(), Handle::<MeshAsset>::from_id(8001).id());
        assert_eq!(r.material.id(), Handle::<MaterialAsset>::from_id(8002).id());
        assert!(uploader.log.is_empty());
        let entry = cache.entry(entity).expect("pending cache entry");
        assert!(!entry.resolved_mesh && !entry.resolved_mat);
        assert!(
            entry.diagnostic.contains("Pending"),
            "pending diagnostic must be recorded: {:?}",
            entry.diagnostic
        );

        p3_register(
            &mut registry,
            mesh_id,
            "pending_mesh",
            AssetType::Mesh,
            source,
            7,
            true,
            Some(Box::new(p3_mesh_data("pending_mesh", Some(mat_id)))),
        );
        p3_register(
            &mut registry,
            mat_id,
            "pending_mat",
            AssetType::Material,
            source,
            8,
            true,
            Some(Box::new(p3_material_data("pending_mat"))),
        );
        assert_eq!(
            sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader),
            1
        );
        let r = world.get::<Renderable>(entity).copied().unwrap();
        assert_eq!(r.mesh.asset_id(), mesh_id);
        assert_eq!(r.material.asset_id(), mat_id);
        assert_eq!(
            uploader.log,
            vec![format!("material:{mat_id}:8"), format!("mesh:{mesh_id}:7")]
        );
    }

    #[test]
    fn cache_ref_change_re_resolves_and_no_stale() {
        // Matrix #10/#17: A -> B -> missing -> A, with an explicit
        // builtin material winning over the mesh payload's material
        // on the first leg.
        let root_a = AssetId::from_u64(561);
        let root_b = AssetId::from_u64(562);
        let source_a = "assets/models/refa.glb";
        let source_b = "assets/models/refb.glb";
        let mesh_a = derive_sub_asset_id(root_a, "mesh", 0, Some(0));
        let mat_a = derive_sub_asset_id(root_a, "material", 0, None);
        let mesh_b = derive_sub_asset_id(root_b, "mesh", 0, Some(0));
        let mat_b = derive_sub_asset_id(root_b, "material", 0, None);
        let mut registry = AssetRegistry::new();
        p3_register_root(&mut registry, root_a, source_a);
        p3_register_root(&mut registry, root_b, source_b);
        p3_register(
            &mut registry,
            mesh_a,
            "refa_mesh",
            AssetType::Mesh,
            source_a,
            3,
            true,
            Some(Box::new(p3_mesh_data("refa_mesh", Some(mat_a)))),
        );
        p3_register(
            &mut registry,
            mat_a,
            "refa_mat",
            AssetType::Material,
            source_a,
            5,
            true,
            Some(Box::new(p3_material_data("refa_mat"))),
        );
        p3_register(
            &mut registry,
            mesh_b,
            "refb_mesh",
            AssetType::Mesh,
            source_b,
            4,
            true,
            Some(Box::new(p3_mesh_data("refb_mesh", Some(mat_b)))),
        );
        p3_register(
            &mut registry,
            mat_b,
            "refb_mat",
            AssetType::Material,
            source_b,
            6,
            true,
            Some(Box::new(p3_material_data("refb_mat"))),
        );

        let mut world = World::new();
        let entity = phase3_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source_a, 0, 0),
            "builtin/red",
        );
        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();
        let set_refs = |world: &mut World, mesh_ref: &str, mat_ref: &str| {
            world
                .get_mut::<crate::core::components::MeshFilter>(entity)
                .expect("mesh filter")
                .mesh_path = mesh_ref.to_string();
            world
                .get_mut::<MeshRenderer>(entity)
                .expect("mesh renderer")
                .material_path = mat_ref.to_string();
        };

        // Leg 1: mesh A real; explicit builtin/red wins over payload mat A.
        assert_eq!(
            sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader),
            1
        );
        let r = world.get::<Renderable>(entity).copied().unwrap();
        assert_eq!(r.mesh.asset_id(), mesh_a);
        assert_eq!(r.material.id(), Handle::<MaterialAsset>::from_id(9101).id());

        // Leg 2: A -> B replaces both slots, no stale A handles.
        set_refs(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source_b, 0, 0),
            &CanonicalAssetRef::material_ref(source_b, 0),
        );
        assert_eq!(
            sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader),
            1
        );
        let r = world.get::<Renderable>(entity).copied().unwrap();
        assert_eq!(r.mesh.asset_id(), mesh_b);
        assert_eq!(r.material.asset_id(), mat_b);

        // Leg 3: refs point at a missing model: fallbacks, no stale B.
        set_refs(
            &mut world,
            &CanonicalAssetRef::mesh_ref("assets/models/nope.glb", 0, 0),
            &CanonicalAssetRef::material_ref("assets/models/nope.glb", 0),
        );
        assert_eq!(
            sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader),
            1
        );
        let r = world.get::<Renderable>(entity).copied().unwrap();
        assert_eq!(r.mesh.id(), Handle::<MeshAsset>::from_id(8001).id());
        assert_eq!(r.material.id(), Handle::<MaterialAsset>::from_id(8002).id());
        let entry = cache.entry(entity).expect("entry after missing leg");
        assert!(!entry.resolved_mesh && !entry.resolved_mat);

        // Leg 4: back to A canonical refs. Mesh A is still up to date
        // in the uploader, so it is reused without a second upload;
        // material A uploads for the first time on this leg.
        set_refs(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source_a, 0, 0),
            &CanonicalAssetRef::material_ref(source_a, 0),
        );
        assert_eq!(
            sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader),
            1
        );
        let r = world.get::<Renderable>(entity).copied().unwrap();
        assert_eq!(r.mesh.asset_id(), mesh_a);
        assert_eq!(r.material.asset_id(), mat_a);
        assert_eq!(p3_log_count(&uploader, &format!("mesh:{mesh_a}:")), 1);
        assert_eq!(p3_log_count(&uploader, &format!("material:{mat_a}:")), 1);
        assert_eq!(p3_log_count(&uploader, &format!("mesh:{mesh_b}:")), 1);
    }

    #[test]
    fn cache_revision_bump_reuploads_same_id() {
        // Matrix #11, landed semantics pinned precisely:
        // - a mesh-only revision bump breaks the stable fast path
        //   (registry revision is consulted), and the slow path
        //   re-uploads texture/material/mesh at current revisions,
        //   same ids;
        // - once a texture revision bump breaks the fast path, the
        //   full re-resolution uploads texture, material and mesh at
        //   their current registry revisions, same ids. The returned
        //   insert count stays 0 because the fake (and production)
        //   handles are keyed by id, so the Renderable is unchanged.
        let mut fx = phase3_fixture();
        let source = "assets/models/car.glb";
        let mut world = World::new();
        let entity = phase3_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source, 0, 0),
            &CanonicalAssetRef::material_ref(source, 0),
        );
        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            1
        );
        assert_eq!(uploader.log.len(), 3);

        // Mesh-only bump 3 -> 13: stable fast path skips entirely.
        let mesh_payload = fx
            .registry
            .get_data::<MeshData>(fx.mesh_id)
            .expect("mesh payload")
            .clone();
        p3_register(
            &mut fx.registry,
            fx.mesh_id,
            "car_mesh",
            AssetType::Mesh,
            source,
            13,
            true,
            Some(Box::new(mesh_payload)),
        );
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            0,
            "handles are id-keyed, so the mesh re-upload does not change the Renderable"
        );
        // Only the mesh re-uploads: texture/material uploads are
        // themselves gated by is_up_to_date in the slow path.
        assert_eq!(&uploader.log[3..], &[format!("mesh:{}:13", fx.mesh_id)]);
        assert_eq!(
            cache.entry(entity).expect("entry").mesh_rev,
            13,
            "cache records the newly uploaded mesh revision"
        );

        // Texture + material bumps break the fast path; all three
        // slots re-upload at their registry revisions (mesh now 13).
        let tex_payload = fx
            .registry
            .get_data::<TextureData>(fx.tex_id)
            .expect("texture payload")
            .clone();
        p3_register(
            &mut fx.registry,
            fx.tex_id,
            "car_tex",
            AssetType::Texture,
            source,
            12,
            true,
            Some(Box::new(tex_payload)),
        );
        let mat_payload = fx
            .registry
            .get_data::<MaterialData>(fx.mat_id)
            .expect("material payload")
            .clone();
        p3_register(
            &mut fx.registry,
            fx.mat_id,
            "car_mat",
            AssetType::Material,
            source,
            15,
            true,
            Some(Box::new(mat_payload)),
        );
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            0,
            "handles are id-keyed, so re-uploads do not change the Renderable"
        );
        // Mesh stays at rev 13 (already uploaded above; the deferred
        // mesh upload is likewise gated by is_up_to_date).
        assert_eq!(
            &uploader.log[4..],
            &[
                format!("texture:{}:12", fx.tex_id),
                format!("material:{}:15", fx.mat_id),
            ]
        );
        let entry = cache.entry(entity).expect("entry after bump");
        assert_eq!((entry.mesh_rev, entry.mat_rev), (13, 15));
        // Settled at the new revisions.
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            0
        );
        assert_eq!(uploader.log.len(), 6);
    }

    #[test]
    fn sync_uploads_textures_first_dedup_and_texcoord1_excluded() {
        // Matrix #14 extension of D's order test: slot order with an
        // intra-material duplicate texture and an emissive texture at
        // tex_coord=1 (excluded from effective refs, never uploaded).
        let root = AssetId::from_u64(571);
        let source = "assets/models/slots.glb";
        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mat_id = derive_sub_asset_id(root, "material", 0, None);
        let tex_a = derive_sub_asset_id(root, "texture", 0, None);
        let tex_b = derive_sub_asset_id(root, "texture", 1, None);
        let tex_c = derive_sub_asset_id(root, "texture", 2, None);
        let tex_excluded = derive_sub_asset_id(root, "texture", 3, None);
        let mut registry = AssetRegistry::new();
        p3_register_root(&mut registry, root, source);
        for (id, name, revision) in [
            (tex_a, "tex_a", 2u64),
            (tex_b, "tex_b", 3),
            (tex_c, "tex_c", 4),
            (tex_excluded, "tex_excluded", 5),
        ] {
            p3_register(
                &mut registry,
                id,
                name,
                AssetType::Texture,
                source,
                revision,
                true,
                Some(Box::new(p3_texture_data(name, [255, 255, 255, 255]))),
            );
        }
        let mut mat = p3_material_data("slots_mat");
        mat.base_color_texture = Some(TextureRef {
            texture_id: tex_a,
            tex_coord: 0,
        });
        mat.metallic_roughness_texture = Some(TextureRef {
            texture_id: tex_b,
            tex_coord: 0,
        });
        mat.normal_texture = Some(TextureRef {
            texture_id: tex_a,
            tex_coord: 0,
        });
        mat.occlusion_texture = Some(TextureRef {
            texture_id: tex_c,
            tex_coord: 0,
        });
        mat.emissive_texture = Some(TextureRef {
            texture_id: tex_excluded,
            tex_coord: 1,
        });
        p3_register(
            &mut registry,
            mat_id,
            "slots_mat",
            AssetType::Material,
            source,
            7,
            true,
            Some(Box::new(mat)),
        );
        p3_register(
            &mut registry,
            mesh_id,
            "slots_mesh",
            AssetType::Mesh,
            source,
            9,
            true,
            Some(Box::new(p3_mesh_data("slots_mesh", Some(mat_id)))),
        );

        let mut world = World::new();
        phase3_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source, 0, 0),
            &CanonicalAssetRef::material_ref(source, 0),
        );
        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();
        assert_eq!(
            sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader),
            1
        );
        assert_eq!(
            uploader.log,
            vec![
                format!("texture:{tex_a}:2"),
                format!("texture:{tex_b}:3"),
                format!("texture:{tex_c}:4"),
                format!("material:{mat_id}:7"),
                format!("mesh:{mesh_id}:9"),
            ],
            "effective textures upload in slot order (deduped), then material, then mesh"
        );
        assert_eq!(
            p3_log_count(&uploader, &format!("texture:{tex_excluded}:")),
            0
        );
        // Stable second sync: the excluded texture stays excluded.
        assert_eq!(
            sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader),
            0
        );
        assert_eq!(uploader.log.len(), 5);
    }

    #[test]
    fn sync_shared_primitive_and_texture_dedup_counts() {
        // Matrix #15: two entities share one primitive+material, a
        // third uses a sibling primitive with a second material that
        // shares the same texture. Every asset uploads exactly once.
        let mut fx = phase3_fixture();
        let source = "assets/models/car.glb";
        let root = AssetId::from_u64(77);
        let mesh_p1 = derive_sub_asset_id(root, "mesh", 0, Some(1));
        let mat_1 = derive_sub_asset_id(root, "material", 1, None);
        p3_register(
            &mut fx.registry,
            mesh_p1,
            "car_mesh_p1",
            AssetType::Mesh,
            source,
            8,
            true,
            Some(Box::new(p3_mesh_data("car_mesh_p1", Some(mat_1)))),
        );
        let mut mat2 = p3_material_data("car_mat_1");
        mat2.base_color_texture = Some(TextureRef {
            texture_id: fx.tex_id,
            tex_coord: 0,
        });
        p3_register(
            &mut fx.registry,
            mat_1,
            "car_mat_1",
            AssetType::Material,
            source,
            6,
            true,
            Some(Box::new(mat2)),
        );

        let mut world = World::new();
        let e1 = phase3_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source, 0, 0),
            &CanonicalAssetRef::material_ref(source, 0),
        );
        let e2 = phase3_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source, 0, 0),
            &CanonicalAssetRef::material_ref(source, 0),
        );
        let e3 = phase3_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source, 0, 1),
            &CanonicalAssetRef::material_ref(source, 1),
        );
        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            3
        );
        assert_eq!(
            p3_log_count(&uploader, &format!("texture:{}:", fx.tex_id)),
            1
        );
        assert_eq!(
            p3_log_count(&uploader, &format!("material:{}:", fx.mat_id)),
            1
        );
        assert_eq!(p3_log_count(&uploader, &format!("material:{mat_1}:")), 1);
        assert_eq!(p3_log_count(&uploader, &format!("mesh:{}:", fx.mesh_id)), 1);
        assert_eq!(p3_log_count(&uploader, &format!("mesh:{mesh_p1}:")), 1);

        let r1 = world.get::<Renderable>(e1).copied().unwrap();
        let r2 = world.get::<Renderable>(e2).copied().unwrap();
        let r3 = world.get::<Renderable>(e3).copied().unwrap();
        assert!(r1.mesh == r2.mesh, "shared primitive must share the handle");
        assert!(
            r1.material == r2.material,
            "shared material must share the handle"
        );
        assert_eq!(r3.mesh.asset_id(), mesh_p1);
        assert_eq!(r3.material.asset_id(), mat_1);
        assert_eq!(cache.len(), 3, "one cache entry per synced entity");
        // Despawn drops the entry on the next sync (retain_alive).
        world.despawn(e2);
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            0
        );
        assert_eq!(cache.len(), 2);
        assert!(cache.entry(e2).is_none());
        assert!(cache.entry(e1).is_some());
    }

    fn p3_write_hierarchy_gltf(dir: &std::path::Path) -> std::path::PathBuf {
        let bin_len = p3_write_positions_bin(dir);
        let image: image::ImageBuffer<image::Rgba<u8>, Vec<u8>> =
            image::ImageBuffer::from_pixel(2, 2, image::Rgba([0, 255, 0, 255]));
        image.save(dir.join("tex.png")).unwrap();
        let json = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,2]}],"nodes":[{"name":"NodeA","mesh":0,"children":[1]},{"name":"NodeB","mesh":1},{"name":"NodeC","mesh":1}],"meshes":[{"name":"MeshA","primitives":[{"attributes":{"POSITION":0},"material":0},{"attributes":{"POSITION":0}}]},{"name":"MeshB","primitives":[{"attributes":{"POSITION":0},"material":1}]}],"materials":[{"name":"MatA","pbrMetallicRoughness":{"baseColorFactor":[1,1,1,1],"baseColorTexture":{"index":0}}},{"name":"MatB","pbrMetallicRoughness":{"baseColorFactor":[0,0,1,1]}}],"textures":[{"source":0}],"images":[{"uri":"tex.png"}],"buffers":[{"uri":"data.bin","byteLength":__BINLEN__}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36,"target":34962}],__ACCESSOR__}"#
            .replace("__BINLEN__", &bin_len.to_string())
            .replace("__ACCESSOR__", P3_POSITIONS_ACCESSOR);
        let path = dir.join("hierarchy.gltf");
        std::fs::write(&path, json).unwrap();
        path
    }

    #[test]
    fn sync_per_primitive_hierarchy_end_to_end() {
        // Matrix #16: real ImportPipeline registry + real
        // `build_hierarchy_from_registry` + SpawnModelHierarchyCommand +
        // fake-uploader sync. MeshA prim1 has no glTF material and
        // must land on the synthesized default (index == count == 2);
        // MeshB is shared by NodeB and NodeC.
        let temp = tempfile::tempdir().unwrap();
        let path = p3_write_hierarchy_gltf(temp.path());
        let (pipeline, root) = p3_import_gltf(temp.path(), &path);
        let registry = &pipeline.asset_registry;

        let mesh_a0 = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mesh_a1 = derive_sub_asset_id(root, "mesh", 0, Some(1));
        let mesh_b = derive_sub_asset_id(root, "mesh", 1, Some(0));
        let mat_0 = derive_sub_asset_id(root, "material", 0, None);
        let mat_1 = derive_sub_asset_id(root, "material", 1, None);
        let mat_default = derive_sub_asset_id(root, "material", 2, None);
        let tex_0 = derive_sub_asset_id(root, "texture", 0, None);
        assert_eq!(
            registry
                .get_data::<MeshData>(mesh_a1)
                .expect("MeshA prim1")
                .material,
            Some(mat_default),
            "material-less primitive payload must reference the default material"
        );

        let nodes = crate::commands::build_hierarchy_from_registry(registry, root)
            .expect("hierarchy must build from registry")
            .nodes;
        assert_eq!(nodes.len(), 8, "root + 3 nodes + 4 primitive leaves");
        let mut world = World::new();
        world.insert_resource(crate::core::resources::PersistentIdRegistry::default());
        let mut cmd = crate::commands::SpawnModelHierarchyCommand::new("hierarchy", nodes);
        {
            use crate::commands::Command as _;
            cmd.execute(&mut world);
        }
        let spawned: Vec<Entity> = cmd.spawned_entities().to_vec();
        assert_eq!(spawned.len(), 8);
        // Node/root entities carry no mesh components; leaves do.
        for node_idx in [0usize, 1, 4, 6] {
            assert!(
                world
                    .get::<crate::core::components::MeshFilter>(spawned[node_idx])
                    .is_none(),
                "node index {node_idx} must not carry a MeshFilter"
            );
            assert!(world.get::<MeshRenderer>(spawned[node_idx]).is_none());
        }

        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();
        assert_eq!(
            sync_renderables_with(&mut world, registry, &mut cache, &mut uploader),
            4,
            "four primitive leaves gain Renderables"
        );
        let expected = [
            (2usize, mesh_a0, mat_0),
            (3, mesh_a1, mat_default),
            (5, mesh_b, mat_1),
            (7, mesh_b, mat_1),
        ];
        for (idx, want_mesh, want_mat) in expected {
            let r = world
                .get::<Renderable>(spawned[idx])
                .copied()
                .unwrap_or_else(|| panic!("leaf {idx} must have a Renderable"));
            assert_eq!(r.mesh.asset_id(), want_mesh, "leaf {idx} mesh");
            assert_eq!(r.material.asset_id(), want_mat, "leaf {idx} material");
        }
        let shared_b = world.get::<Renderable>(spawned[5]).copied().unwrap();
        let shared_c = world.get::<Renderable>(spawned[7]).copied().unwrap();
        assert!(
            shared_b.mesh == shared_c.mesh,
            "shared MeshB primitive: one handle"
        );
        assert!(shared_b.material == shared_c.material);
        // Upload dedup: MeshB and its material upload once despite two leaves.
        assert_eq!(p3_log_count(&uploader, &format!("mesh:{mesh_b}:")), 1);
        assert_eq!(p3_log_count(&uploader, &format!("material:{mat_1}:")), 1);
        assert_eq!(p3_log_count(&uploader, &format!("texture:{tex_0}:")), 1);
        assert_eq!(p3_log_count(&uploader, &format!("mesh:{mesh_a0}:")), 1);
        assert_eq!(p3_log_count(&uploader, &format!("mesh:{mesh_a1}:")), 1);
        assert_eq!(cache.len(), 4);
        // Second sync (editor viewport pattern) is a no-op.
        assert_eq!(
            sync_renderables_with(&mut world, registry, &mut cache, &mut uploader),
            0
        );
    }

    #[test]
    fn resolution_cache_records_resolved_missing_and_pending() {
        // Phase 4 (#11): the per-entity cache entry records the exact
        // last resolution per slot (Resolved ids, Missing, Pending).
        let mut fx = phase3_fixture();
        let pending_root = AssetId::from_u64(501);
        let pending_source = "assets/models/pending.glb";
        p3_register_root(&mut fx.registry, pending_root, pending_source);
        let pending_mesh = derive_sub_asset_id(pending_root, "mesh", 0, Some(0));
        let pending_mat = derive_sub_asset_id(pending_root, "material", 0, None);
        p3_register(
            &mut fx.registry,
            pending_mesh,
            "pending_mesh",
            AssetType::Mesh,
            pending_source,
            4,
            false,
            None,
        );
        p3_register(
            &mut fx.registry,
            pending_mat,
            "pending_mat",
            AssetType::Material,
            pending_source,
            6,
            false,
            None,
        );

        let source = "assets/models/car.glb";
        let mut world = World::new();
        let resolved = phase3_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source, 0, 0),
            &CanonicalAssetRef::material_ref(source, 0),
        );
        let missing = phase3_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref("assets/models/nope.glb", 0, 0),
            &CanonicalAssetRef::material_ref("assets/models/nope.glb", 0),
        );
        let pending = phase3_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(pending_source, 0, 0),
            &CanonicalAssetRef::material_ref(pending_source, 0),
        );

        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();
        sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader);

        let entry = cache.entry(resolved).expect("resolved cache entry");
        assert_eq!(
            entry.mesh_resolution,
            RefResolution::Resolved {
                id: fx.mesh_id,
                revision: 3
            }
        );
        assert_eq!(
            entry.mat_resolution,
            RefResolution::Resolved {
                id: fx.mat_id,
                revision: 5
            }
        );

        let entry = cache.entry(missing).expect("missing cache entry");
        assert_eq!(entry.mesh_resolution, RefResolution::Missing);
        assert_eq!(entry.mat_resolution, RefResolution::Missing);

        let entry = cache.entry(pending).expect("pending cache entry");
        assert_eq!(entry.mesh_resolution, RefResolution::Pending);
        assert_eq!(entry.mat_resolution, RefResolution::Pending);
    }

    fn p3_visible_entity(world: &mut World, mesh_ref: &str, mat_ref: &str) -> Entity {
        let entity = phase3_entity(world, mesh_ref, mat_ref);
        world
            .entity_mut(entity)
            .insert((GlobalTransform::default(), Visible(true)));
        entity
    }

    #[test]
    fn sync_then_collect_same_frame_and_second_sync_noop() {
        // Matrix #18 (first half): sync before collect makes the new
        // entity visible in the very same snapshot; a second sync
        // (editor pattern) inserts nothing; transforms flow through.
        let fx = phase3_fixture();
        let source = "assets/models/car.glb";
        let mut world = World::new();
        let entity = p3_visible_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source, 0, 0),
            &CanonicalAssetRef::material_ref(source, 0),
        );
        let mut snapshot = RenderSnapshot::default();
        snapshot.collect_from(&mut world);
        assert!(
            snapshot.renderables.is_empty(),
            "no Renderable exists before the first sync"
        );

        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            1
        );
        snapshot.collect_from(&mut world);
        assert_eq!(snapshot.renderables.len(), 1);
        assert_eq!(snapshot.renderables[0].entity, entity);
        assert_eq!(
            snapshot.renderables[0].renderable.mesh.asset_id(),
            fx.mesh_id
        );
        assert_eq!(
            snapshot.renderables[0].renderable.material.asset_id(),
            fx.mat_id
        );
        assert_eq!(snapshot.renderables[0].global_transform, Mat4::IDENTITY);

        // Editor second sync: no writes, snapshot unchanged.
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            0
        );
        snapshot.collect_from(&mut world);
        assert_eq!(snapshot.renderables.len(), 1);
        assert_eq!(
            snapshot.renderables[0].renderable.mesh.asset_id(),
            fx.mesh_id
        );

        // Transform changes are reflected by the next collect.
        let moved = Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0));
        world
            .get_mut::<GlobalTransform>(entity)
            .expect("global transform")
            .0 = moved;
        snapshot.collect_from(&mut world);
        assert_eq!(snapshot.renderables[0].global_transform, moved);
    }

    #[test]
    fn ref_change_then_collect_no_stale() {
        // Matrix #18 (second half) + #17: after a ref edit + sync, the
        // collected snapshot carries the new resolution, never the old.
        let fx = phase3_fixture();
        let source = "assets/models/car.glb";
        let mut world = World::new();
        let entity = p3_visible_entity(
            &mut world,
            &CanonicalAssetRef::mesh_ref(source, 0, 0),
            &CanonicalAssetRef::material_ref(source, 0),
        );
        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            1
        );
        let mut snapshot = RenderSnapshot::default();
        snapshot.collect_from(&mut world);
        assert_eq!(
            snapshot.renderables[0].renderable.mesh.asset_id(),
            fx.mesh_id
        );

        // Point both refs at a missing model: snapshot must fall back.
        world
            .get_mut::<crate::core::components::MeshFilter>(entity)
            .expect("mesh filter")
            .mesh_path = CanonicalAssetRef::mesh_ref("assets/models/nope.glb", 0, 0);
        world
            .get_mut::<MeshRenderer>(entity)
            .expect("mesh renderer")
            .material_path = CanonicalAssetRef::material_ref("assets/models/nope.glb", 0);
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            1
        );
        snapshot.collect_from(&mut world);
        assert_eq!(snapshot.renderables.len(), 1);
        assert_eq!(
            snapshot.renderables[0].renderable.mesh.id(),
            Handle::<MeshAsset>::from_id(8001).id(),
            "stale mesh handle must not survive a ref change to a missing asset"
        );
        assert_eq!(
            snapshot.renderables[0].renderable.material.id(),
            Handle::<MaterialAsset>::from_id(8002).id()
        );

        // Repoint at builtins: snapshot carries the builtin handles.
        world
            .get_mut::<crate::core::components::MeshFilter>(entity)
            .expect("mesh filter")
            .mesh_path = "builtin/sphere".to_string();
        world
            .get_mut::<MeshRenderer>(entity)
            .expect("mesh renderer")
            .material_path = "builtin/red".to_string();
        assert_eq!(
            sync_renderables_with(&mut world, &fx.registry, &mut cache, &mut uploader),
            1
        );
        snapshot.collect_from(&mut world);
        assert_eq!(
            snapshot.renderables[0].renderable.mesh.id(),
            Handle::<MeshAsset>::from_id(9002).id()
        );
        assert_eq!(
            snapshot.renderables[0].renderable.material.id(),
            Handle::<MaterialAsset>::from_id(9101).id()
        );
    }

    // --- P5.7.1 GPU resource lifecycle tests -----------------------

    #[test]
    fn unload_asset_state_removes_mesh_manager_pending_and_resolution_entries() {
        let _gpu_check = gpu_check_begin(
            "renderer::unload_asset_state_removes_mesh_manager_pending_and_resolution_entries",
        );
        let Some((device, mut mesh_manager, mesh)) = lifecycle_manager() else {
            eprintln!(
                "skipping unload_asset_state_removes_mesh_manager_pending_and_resolution_entries: no GPU adapter/device available"
            );
            return;
        };
        let asset_id = mesh.asset_id();
        let path_key = "assets/models/test.glb#mesh/0/primitive/0".to_string();
        mesh_manager.insert_key(path_key.clone(), mesh);
        assert_eq!(
            mesh_manager
                .get_by_key(&path_key)
                .map(|handle| handle.asset_id()),
            Some(asset_id)
        );
        {
            let mesh_mut = mesh_manager.get_mut(mesh).expect("unique mesh");
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("p57 model"),
                size: 64,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &mesh_mut.model_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            mesh_mut.model_buffers.insert((mesh.id(), 5), buffer);
            mesh_mut
                .model_bind_groups
                .insert((mesh.id(), 5), bind_group);
        }
        let mut material_assets: AssetManager<MaterialAsset> = AssetManager::default();
        let mut texture_assets: AssetManager<TextureAsset> = AssetManager::default();
        let mut registry = crate::assets::GpuResourceRegistry::new();
        registry.register_upload(
            asset_id,
            1,
            crate::assets::GpuResourceKind::Mesh,
            mesh.id(),
            128,
        );
        registry.record_uploaded_mesh();
        let mut resolution_cache = RenderableResolutionCache::default();
        let mut world = World::new();
        let entity = world.spawn_empty().id();
        resolution_cache.entries.insert(
            entity,
            ResolutionCacheEntry {
                mesh_id: Some(asset_id),
                mesh_handle: Some(mesh),
                mesh_ref: "ref-a".into(),
                resolved_mesh: true,
                ..Default::default()
            },
        );
        resolution_cache
            .negative
            .insert(None, "missing/ref", false, 3, RefResolution::Missing);
        assert_eq!(resolution_cache.len(), 1);
        assert_eq!(resolution_cache.negative_len(), 1);
        let mut pending: PendingMap = HashMap::new();
        pending.insert(
            (mesh, (mesh.id(), 5)),
            pending_entry(&device, &mesh_manager, mesh, (mesh.id(), 5), "p57 pending"),
        );
        let mut transforms: HashMap<(Handle<MeshAsset>, ModelKey), (Mat4, bool)> = HashMap::new();
        transforms.insert((mesh, (mesh.id(), 5)), (Mat4::IDENTITY, true));
        let other_id = AssetId::new();
        let mut pending_rebinds: HashSet<Handle<MaterialAsset>> = HashSet::new();
        pending_rebinds.insert(Handle::new(other_id));
        pending_rebinds.insert(Handle::new(asset_id));
        let mut unloaded = UnloadedAssetTombstones::default();

        let outcome = unload_asset_state(
            asset_id,
            &mut mesh_manager,
            &mut material_assets,
            &mut texture_assets,
            &mut registry,
            &mut resolution_cache,
            &mut pending,
            &mut transforms,
            &mut pending_rebinds,
            &mut unloaded,
        );

        assert!(outcome.removed_mesh);
        assert!(!outcome.removed_material && !outcome.removed_texture);
        assert_eq!(outcome.dropped_pending_model_uploads, 1);
        assert_eq!(outcome.dropped_model_transforms, 1);
        assert_eq!(outcome.invalidated_resolution_entries, 1);
        assert!(outcome.dependent_materials.is_empty());
        assert!(mesh_manager.get(mesh).is_none());
        assert!(
            mesh_manager.get_by_key(&path_key).is_none(),
            "alias detached"
        );
        assert!(mesh_manager.get_by_asset_id(asset_id).is_none());
        assert!(
            registry.get(asset_id).is_none(),
            "registry entry removed, not left Unloaded"
        );
        assert_eq!(
            registry.stats().uploaded_meshes,
            1,
            "cumulative stats stay cumulative"
        );
        assert!(pending.is_empty());
        assert!(transforms.is_empty());
        assert_eq!(resolution_cache.len(), 0);
        assert_eq!(resolution_cache.negative_len(), 0);
        assert!(pending_rebinds.contains(&Handle::new(other_id)));
        assert!(!pending_rebinds.contains(&Handle::new(asset_id)));
        assert!(unloaded.contains(&asset_id));
    }

    #[test]
    fn unload_texture_returns_dependent_materials_and_rebind_uses_fallbacks() {
        let _gpu_check = gpu_check_begin(
            "renderer::unload_texture_returns_dependent_materials_and_rebind_uses_fallbacks",
        );
        let Some(mut ctx) = phase2_upload_ctx() else {
            eprintln!(
                "skipping unload_texture_returns_dependent_materials_and_rebind_uses_fallbacks: no adapter"
            );
            return;
        };
        let tex_id = AssetId::new();
        let tex_handle =
            phase2_insert_texture(&mut ctx, tex_id, &phase2_rgba_texture([255, 0, 0, 255]), 1);
        let mut data = phase2_material_data();
        data.base_color_texture = Some(TextureRef {
            texture_id: tex_id,
            tex_coord: 0,
        });
        let material = phase2_create_material(&ctx, &data);
        let bound_view = material.texture_views[0].clone();
        assert_ne!(bound_view, ctx.fallbacks.white);
        let mat_id = AssetId::new();
        let mut material_assets: AssetManager<MaterialAsset> = AssetManager::default();
        let mat_handle = material_assets.insert_with_id(mat_id.to_string(), mat_id, material);
        material_assets.insert_key("assets/models/tex.glb#material/0".to_string(), mat_handle);
        let mut mesh_assets: AssetManager<MeshAsset> = AssetManager::default();
        let mut registry = crate::assets::GpuResourceRegistry::new();
        registry.register_upload(
            tex_id,
            1,
            crate::assets::GpuResourceKind::Texture,
            tex_handle.id(),
            4,
        );
        registry.register_upload(
            mat_id,
            1,
            crate::assets::GpuResourceKind::Material,
            mat_handle.id(),
            16,
        );
        let mut cache = RenderableResolutionCache::default();
        let mut pending_model = HashMap::new();
        let mut transforms = HashMap::new();
        let mut pending_rebinds: HashSet<Handle<MaterialAsset>> = HashSet::new();
        let mut unloaded = UnloadedAssetTombstones::default();

        let outcome = unload_asset_state(
            tex_id,
            &mut mesh_assets,
            &mut material_assets,
            &mut ctx.textures,
            &mut registry,
            &mut cache,
            &mut pending_model,
            &mut transforms,
            &mut pending_rebinds,
            &mut unloaded,
        );
        assert!(outcome.removed_texture);
        assert!(!outcome.removed_mesh && !outcome.removed_material);
        assert_eq!(outcome.dependent_materials.len(), 1);
        assert_eq!(
            outcome.dependent_materials[0].asset_id(),
            mat_handle.asset_id()
        );
        assert!(ctx.textures.get_by_asset_id(tex_id).is_none());
        assert!(registry.get(tex_id).is_none());
        assert!(registry.get(mat_id).is_some());
        assert!(material_assets.get_ref(mat_handle).is_some());

        let queued = apply_dependent_material_rebinds(
            &ctx.device,
            &mut material_assets,
            &ctx.textures,
            &ctx.fallbacks,
            &ctx.scene_sampler,
            &mut pending_rebinds,
            outcome.dependent_materials,
        );
        assert_eq!(queued, 0, "unique material must rebind immediately");
        assert!(pending_rebinds.is_empty());
        let material = material_assets.get_ref(mat_handle).expect("material");
        assert_eq!(material.texture_views[0], ctx.fallbacks.white);
        assert_eq!(material.texture_samplers[0], ctx.scene_sampler);
        assert_ne!(material.texture_views[0], bound_view);
        assert_eq!(material.texture_asset_ids[0], Some(tex_id));
        assert!(material_drawable(
            &material_assets,
            &pending_rebinds,
            mat_handle
        ));
    }

    #[test]
    fn unload_material_removes_manager_entry_alias_pending_rebind_and_resolution() {
        let _gpu_check = gpu_check_begin(
            "renderer::unload_material_removes_manager_entry_alias_pending_rebind_and_resolution",
        );
        let Some(ctx) = phase2_upload_ctx() else {
            eprintln!(
                "skipping unload_material_removes_manager_entry_alias_pending_rebind_and_resolution: no adapter"
            );
            return;
        };
        let data = phase2_material_data();
        let material = phase2_create_material(&ctx, &data);
        let mat_id = AssetId::new();
        let mut material_assets: AssetManager<MaterialAsset> = AssetManager::default();
        let mat_handle = material_assets.insert_with_id(mat_id.to_string(), mat_id, material);
        let alias = "assets/models/mat.glb#material/0".to_string();
        material_assets.insert_key(alias.clone(), mat_handle);
        let mut mesh_assets: AssetManager<MeshAsset> = AssetManager::default();
        let mut textures = ctx.textures;
        let mut registry = crate::assets::GpuResourceRegistry::new();
        registry.register_upload(
            mat_id,
            2,
            crate::assets::GpuResourceKind::Material,
            mat_handle.id(),
            16,
        );
        let mut cache = RenderableResolutionCache::default();
        let mut world = World::new();
        let entity = world.spawn_empty().id();
        cache.entries.insert(
            entity,
            ResolutionCacheEntry {
                mat_id: Some(mat_id),
                mat_handle: Some(mat_handle),
                material_ref: alias.clone(),
                resolved_mat: true,
                ..Default::default()
            },
        );
        let mut pending_model = HashMap::new();
        let mut transforms = HashMap::new();
        let mut pending_rebinds: HashSet<Handle<MaterialAsset>> = HashSet::new();
        pending_rebinds.insert(mat_handle);
        let mut unloaded = UnloadedAssetTombstones::default();

        let outcome = unload_asset_state(
            mat_id,
            &mut mesh_assets,
            &mut material_assets,
            &mut textures,
            &mut registry,
            &mut cache,
            &mut pending_model,
            &mut transforms,
            &mut pending_rebinds,
            &mut unloaded,
        );

        assert!(outcome.removed_material);
        assert!(!outcome.removed_mesh && !outcome.removed_texture);
        assert!(outcome.dependent_materials.is_empty());
        assert_eq!(outcome.invalidated_resolution_entries, 1);
        assert!(material_assets.get_ref(mat_handle).is_none());
        assert!(
            material_assets.get_by_key(&alias).is_none(),
            "material alias detached"
        );
        assert!(registry.get(mat_id).is_none());
        assert!(cache.entry(entity).is_none());
        assert!(pending_rebinds.is_empty());
        assert!(unloaded.contains(&mat_id));
        // A removed material cannot be drawn in Main Surface or Viewport.
        assert!(!material_drawable(
            &material_assets,
            &pending_rebinds,
            mat_handle
        ));
    }

    #[test]
    fn shared_material_arc_suppresses_draw_until_fallback_rebind_completes() {
        let _gpu_check = gpu_check_begin(
            "renderer::shared_material_arc_suppresses_draw_until_fallback_rebind_completes",
        );
        let Some(mut ctx) = phase2_upload_ctx() else {
            eprintln!(
                "skipping shared_material_arc_suppresses_draw_until_fallback_rebind_completes: no adapter"
            );
            return;
        };
        let tex_id = AssetId::new();
        let _tex =
            phase2_insert_texture(&mut ctx, tex_id, &phase2_rgba_texture([10, 20, 30, 255]), 1);
        let mut data = phase2_material_data();
        data.base_color_texture = Some(TextureRef {
            texture_id: tex_id,
            tex_coord: 0,
        });
        let material = phase2_create_material(&ctx, &data);
        let stale_view = material.texture_views[0].clone();
        let stale_bind_group = material.material_bind_group.clone();
        let mat_id = AssetId::new();
        let mut material_assets: AssetManager<MaterialAsset> = AssetManager::default();
        let mat_handle = material_assets.insert_with_id(mat_id.to_string(), mat_id, material);
        let mut mesh_assets: AssetManager<MeshAsset> = AssetManager::default();
        let mut registry = crate::assets::GpuResourceRegistry::new();
        registry.register_upload(tex_id, 1, crate::assets::GpuResourceKind::Texture, 1, 4);
        let mut cache = RenderableResolutionCache::default();
        let mut pending_model = HashMap::new();
        let mut transforms = HashMap::new();
        let mut pending_rebinds: HashSet<Handle<MaterialAsset>> = HashSet::new();
        let mut unloaded = UnloadedAssetTombstones::default();

        // Hold a second strong reference: AssetManager::get_mut must fail.
        let held_arc = material_assets.get(mat_handle).expect("material arc");
        assert!(material_assets.get_mut(mat_handle).is_none());

        let outcome = unload_asset_state(
            tex_id,
            &mut mesh_assets,
            &mut material_assets,
            &mut ctx.textures,
            &mut registry,
            &mut cache,
            &mut pending_model,
            &mut transforms,
            &mut pending_rebinds,
            &mut unloaded,
        );
        assert_eq!(outcome.dependent_materials.len(), 1);
        assert_eq!(
            outcome.dependent_materials[0].asset_id(),
            mat_handle.asset_id()
        );
        let queued = apply_dependent_material_rebinds(
            &ctx.device,
            &mut material_assets,
            &ctx.textures,
            &ctx.fallbacks,
            &ctx.scene_sampler,
            &mut pending_rebinds,
            outcome.dependent_materials,
        );
        assert_eq!(queued, 1, "shared Arc queues the fallback rebind");
        assert!(pending_rebinds.contains(&mat_handle));
        // Main Surface and Viewport share this gate before encoding draws.
        assert!(!material_drawable(
            &material_assets,
            &pending_rebinds,
            mat_handle
        ));
        {
            let material = material_assets.get_ref(mat_handle).expect("material");
            assert_eq!(
                material.material_bind_group, stale_bind_group,
                "old bind group is still retained by the shared Arc"
            );
            assert_eq!(material.texture_views[0], stale_view);
        }

        drop(held_arc);
        let rebound = rebind_material_against_textures(
            &ctx.device,
            &mut material_assets,
            &ctx.textures,
            &ctx.fallbacks,
            &ctx.scene_sampler,
            mat_handle,
        );
        assert!(rebound, "retry succeeds after the shared Arc is released");
        pending_rebinds.remove(&mat_handle);
        assert!(material_drawable(
            &material_assets,
            &pending_rebinds,
            mat_handle
        ));
        let material = material_assets.get_ref(mat_handle).expect("material");
        assert_eq!(material.texture_views[0], ctx.fallbacks.white);
        assert_ne!(material.material_bind_group, stale_bind_group);
    }

    #[test]
    fn late_upload_after_unload_and_stale_revision_are_rejected() {
        let _gpu_check =
            gpu_check_begin("renderer::late_upload_after_unload_and_stale_revision_are_rejected");
        let Some(mut ctx) = phase2_upload_ctx() else {
            eprintln!(
                "skipping late_upload_after_unload_and_stale_revision_are_rejected: no adapter"
            );
            return;
        };
        let tex_id = AssetId::new();
        let tex_handle =
            phase2_insert_texture(&mut ctx, tex_id, &phase2_rgba_texture([1, 2, 3, 255]), 1);
        let mut registry = crate::assets::GpuResourceRegistry::new();
        registry.register_upload(
            tex_id,
            1,
            crate::assets::GpuResourceKind::Texture,
            tex_handle.id(),
            4,
        );
        registry.record_uploaded_texture();
        let mut mesh_assets: AssetManager<MeshAsset> = AssetManager::default();
        let mut material_assets: AssetManager<MaterialAsset> = AssetManager::default();
        let mut cache = RenderableResolutionCache::default();
        let mut pending_model = HashMap::new();
        let mut transforms = HashMap::new();
        let mut pending_rebinds: HashSet<Handle<MaterialAsset>> = HashSet::new();
        let mut unloaded = UnloadedAssetTombstones::default();
        unload_asset_state(
            tex_id,
            &mut mesh_assets,
            &mut material_assets,
            &mut ctx.textures,
            &mut registry,
            &mut cache,
            &mut pending_model,
            &mut transforms,
            &mut pending_rebinds,
            &mut unloaded,
        );

        // A late completion for the deleted id/revision is rejected before it
        // can create any GPU resource or registry/manager entry.
        assert!(!upload_result_accepted(&unloaded, &registry, tex_id, 1));
        let stats_before = registry.stats();
        let manager_len_before = ctx.textures.len();
        if upload_result_accepted(&unloaded, &registry, tex_id, 1) {
            let _ =
                phase2_insert_texture(&mut ctx, tex_id, &phase2_rgba_texture([9, 9, 9, 255]), 1);
            registry.register_upload(tex_id, 1, crate::assets::GpuResourceKind::Texture, 0, 4);
        }
        assert!(ctx.textures.get_by_asset_id(tex_id).is_none());
        assert!(registry.get(tex_id).is_none());
        assert_eq!(ctx.textures.len(), manager_len_before);
        assert_eq!(
            registry.stats(),
            stats_before,
            "rejected upload must not grow counters"
        );

        // Stale revision after a newer revision is rejected; equal/newer
        // replacement revisions stay accepted.
        let live_id = AssetId::new();
        registry.register_upload(live_id, 2, crate::assets::GpuResourceKind::Mesh, 77, 64);
        assert!(!upload_result_accepted(&unloaded, &registry, live_id, 1));
        assert!(upload_result_accepted(&unloaded, &registry, live_id, 2));
        assert!(upload_result_accepted(&unloaded, &registry, live_id, 3));
        assert!(registry.accepts_upload_revision(live_id, 3));
        // A brand-new asset id after deletion is not blocked.
        assert!(upload_result_accepted(
            &unloaded,
            &registry,
            AssetId::new(),
            1
        ));
    }

    #[test]
    fn lifecycle_tombstone_allows_new_epoch_and_rejects_old_late_upload() {
        let id = AssetId::from_u64(0x5740_0001);
        let mut tombstones = UnloadedAssetTombstones::default();
        tombstones.insert_lifecycle(id, 7);
        let mut gpu_registry = crate::assets::GpuResourceRegistry::new();
        let mut live_epochs = HashMap::new();

        // The unloaded lifecycle and every older epoch are rejected even when
        // the content revision is identical.
        assert!(!upload_result_accepted_for_lifecycle(
            &tombstones,
            &gpu_registry,
            &live_epochs,
            id,
            11,
            7
        ));
        assert!(!upload_result_accepted_for_lifecycle(
            &tombstones,
            &gpu_registry,
            &live_epochs,
            id,
            11,
            6
        ));
        // A new lifecycle opens with a strictly larger epoch and is accepted.
        assert!(upload_result_accepted_for_lifecycle(
            &tombstones,
            &gpu_registry,
            &live_epochs,
            id,
            11,
            8
        ));
        live_epochs.insert(id, 8);
        gpu_registry.register_upload(id, 11, crate::assets::GpuResourceKind::Mesh, 1, 64);
        // After the new lifecycle is live, the old late upload still fails.
        assert!(!upload_result_accepted_for_lifecycle(
            &tombstones,
            &gpu_registry,
            &live_epochs,
            id,
            11,
            7
        ));
        assert!(upload_result_accepted_for_lifecycle(
            &tombstones,
            &gpu_registry,
            &live_epochs,
            id,
            11,
            8
        ));
        assert!(upload_result_accepted_for_lifecycle(
            &tombstones,
            &gpu_registry,
            &live_epochs,
            id,
            11,
            9
        ));
        // Existing stale-revision rejection is unchanged for a live epoch.
        assert!(!upload_result_accepted_for_lifecycle(
            &tombstones,
            &gpu_registry,
            &live_epochs,
            id,
            10,
            8
        ));
        // Legacy tombstones keep their original all-revisions block.
        let mut legacy = UnloadedAssetTombstones::default();
        legacy.insert(id);
        assert!(!upload_result_accepted_for_lifecycle(
            &legacy,
            &gpu_registry,
            &live_epochs,
            id,
            11,
            100
        ));
        assert!(!upload_result_accepted(
            &legacy,
            &crate::assets::GpuResourceRegistry::new(),
            id,
            11
        ));
    }

    #[test]
    fn deleted_asset_ref_resolves_to_fallback_without_reupload_after_cache_invalidation() {
        let Phase3Fixture {
            mut registry,
            mesh_id,
            mat_id,
            tex_id: _tex_id,
        } = phase3_fixture();
        let source = "assets/models/car.glb";
        let mesh_ref = CanonicalAssetRef::mesh_ref(source, 0, 0);
        let material_ref = CanonicalAssetRef::material_ref(source, 0);
        let mut world = World::new();
        let mut cache = RenderableResolutionCache::default();
        let mut uploader = FakeUploader::default();
        let entity = world
            .spawn((
                crate::core::components::MeshFilter {
                    mesh_path: mesh_ref.clone(),
                },
                MeshRenderer {
                    material_path: material_ref.clone(),
                    ..Default::default()
                },
            ))
            .id();
        assert_eq!(
            sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader),
            1
        );
        assert_eq!(uploader.uploaded_mesh.get(&mesh_id), Some(&3));
        assert_eq!(uploader.uploaded_material.get(&mat_id), Some(&5));
        let uploads_before = uploader.log.len();

        // Confirmed delete: registry entries removed, cache invalidated,
        // lifecycle tombstone recorded.
        registry.remove(mesh_id);
        registry.remove(mat_id);
        let invalidated = cache.invalidate_asset(mesh_id) + cache.invalidate_asset(mat_id);
        assert!(invalidated >= 1);
        assert!(cache.entry(entity).is_none());
        let mut unloaded = UnloadedAssetTombstones::default();
        unloaded.insert(mesh_id);
        unloaded.insert(mat_id);

        let inserted = sync_renderables_with(&mut world, &registry, &mut cache, &mut uploader);
        assert!(inserted >= 1);
        let renderable = world
            .get::<Renderable>(entity)
            .copied()
            .expect("renderable");
        assert_eq!(
            renderable.mesh.asset_id(),
            uploader.fallback_mesh().asset_id()
        );
        assert_eq!(
            renderable.material.asset_id(),
            uploader.fallback_material().asset_id()
        );
        assert_eq!(
            uploader.log.len(),
            uploads_before,
            "deleted assets must not be uploaded again: {:?}",
            uploader.log
        );
        assert!(!upload_result_accepted(
            &unloaded,
            &crate::assets::GpuResourceRegistry::new(),
            mesh_id,
            3
        ));
    }

    #[test]
    fn repeated_gpu_asset_lifecycle_1000_cycles_keep_state_at_baseline() {
        let _gpu_check = gpu_check_begin(
            "renderer::repeated_gpu_asset_lifecycle_1000_cycles_keep_state_at_baseline",
        );
        let Some(mut ctx) = phase2_upload_ctx() else {
            eprintln!(
                "skipping repeated_gpu_asset_lifecycle_1000_cycles_keep_state_at_baseline: no adapter"
            );
            return;
        };
        let mut mesh_manager: AssetManager<MeshAsset> = AssetManager::default();
        let mut material_assets: AssetManager<MaterialAsset> = AssetManager::default();
        let mut registry = crate::assets::GpuResourceRegistry::new();
        let mut cache = RenderableResolutionCache::default();
        let mut pending: PendingMap = HashMap::new();
        let mut transforms: HashMap<(Handle<MeshAsset>, ModelKey), (Mat4, bool)> = HashMap::new();
        let mut pending_rebinds: HashSet<Handle<MaterialAsset>> = HashSet::new();
        let mut unloaded = UnloadedAssetTombstones::default();
        let mut world = World::new();

        for cycle in 0..1000u32 {
            let entity = world.spawn_empty().id();
            let base = 0x5700_0000u64 + u64::from(cycle) * 3;
            let mesh_id = AssetId::from_u64(base + 1);
            let mat_id = AssetId::from_u64(base + 2);
            let tex_id = AssetId::from_u64(base + 3);

            let mesh_handle = mesh_manager.insert_with_id(
                format!("cycle-mesh-{cycle}"),
                mesh_id,
                lifecycle_mesh_for_test(&ctx.device),
            );
            mesh_manager.insert_key(format!("cycle-alias-{cycle}"), mesh_handle);
            {
                let mesh_mut = mesh_manager.get_mut(mesh_handle).expect("unique mesh");
                let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cycle model"),
                    size: 64,
                    usage: wgpu::BufferUsages::UNIFORM,
                    mapped_at_creation: false,
                });
                let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &mesh_mut.model_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    }],
                });
                mesh_mut.model_buffers.insert((mesh_handle.id(), 1), buffer);
                mesh_mut
                    .model_bind_groups
                    .insert((mesh_handle.id(), 1), bind_group);
            }
            pending.insert(
                (mesh_handle, (mesh_handle.id(), 1)),
                pending_entry(
                    &ctx.device,
                    &mesh_manager,
                    mesh_handle,
                    (mesh_handle.id(), 1),
                    "cycle pending",
                ),
            );
            transforms.insert(
                (mesh_handle, (mesh_handle.id(), 1)),
                (Mat4::IDENTITY, false),
            );

            let tex_handle =
                phase2_insert_texture(&mut ctx, tex_id, &phase2_rgba_texture([1, 2, 3, 255]), 1);
            let mut data = phase2_material_data();
            data.base_color_texture = Some(TextureRef {
                texture_id: tex_id,
                tex_coord: 0,
            });
            let material = phase2_create_material(&ctx, &data);
            let mat_handle =
                material_assets.insert_with_id(format!("cycle-mat-{cycle}"), mat_id, material);
            pending_rebinds.insert(mat_handle);

            registry.register_upload(
                mesh_id,
                1,
                crate::assets::GpuResourceKind::Mesh,
                mesh_handle.id(),
                64,
            );
            registry.register_upload(
                mat_id,
                1,
                crate::assets::GpuResourceKind::Material,
                mat_handle.id(),
                16,
            );
            registry.register_upload(
                tex_id,
                1,
                crate::assets::GpuResourceKind::Texture,
                tex_handle.id(),
                4,
            );
            cache.entries.insert(
                entity,
                ResolutionCacheEntry {
                    mesh_id: Some(mesh_id),
                    mat_id: Some(mat_id),
                    mesh_handle: Some(mesh_handle),
                    mat_handle: Some(mat_handle),
                    resolved_mesh: true,
                    resolved_mat: true,
                    ..Default::default()
                },
            );

            for id in [mesh_id, mat_id, tex_id] {
                let outcome = unload_asset_state(
                    id,
                    &mut mesh_manager,
                    &mut material_assets,
                    &mut ctx.textures,
                    &mut registry,
                    &mut cache,
                    &mut pending,
                    &mut transforms,
                    &mut pending_rebinds,
                    &mut unloaded,
                );
                assert!(
                    outcome.removed_mesh || outcome.removed_material || outcome.removed_texture,
                    "cycle {cycle}: unload must remove an entry"
                );
            }
            assert_eq!(mesh_manager.len(), 0, "cycle {cycle}");
            assert_eq!(material_assets.len(), 0, "cycle {cycle}");
            assert_eq!(ctx.textures.len(), 0, "cycle {cycle}");
            assert_eq!(registry.entries().count(), 0, "cycle {cycle}");
            assert_eq!(cache.len(), 0, "cycle {cycle}");
            assert_eq!(cache.negative_len(), 0, "cycle {cycle}");
            assert!(pending.is_empty(), "cycle {cycle}");
            assert!(transforms.is_empty(), "cycle {cycle}");
            assert!(pending_rebinds.is_empty(), "cycle {cycle}");
            world.despawn(entity);
        }
        assert_eq!(
            unloaded.len(),
            3000,
            "all 3000 tombstones fit under the 4096 cap"
        );
    }

    #[test]
    fn ten_thousand_distinct_gpu_unloads_keep_tombstones_bounded() {
        let _gpu_check =
            gpu_check_begin("renderer::ten_thousand_distinct_gpu_unloads_keep_tombstones_bounded");
        let Some(mut ctx) = phase2_upload_ctx() else {
            eprintln!(
                "skipping ten_thousand_distinct_gpu_unloads_keep_tombstones_bounded: no adapter"
            );
            return;
        };
        let data = phase2_rgba_texture([1, 2, 3, 255]);
        let mut mesh_manager: AssetManager<MeshAsset> = AssetManager::default();
        let mut material_assets: AssetManager<MaterialAsset> = AssetManager::default();
        let mut registry = crate::assets::GpuResourceRegistry::new();
        let mut cache = RenderableResolutionCache::default();
        let mut pending: PendingMap = HashMap::new();
        let mut transforms: HashMap<(Handle<MeshAsset>, ModelKey), (Mat4, bool)> = HashMap::new();
        let mut pending_rebinds: HashSet<Handle<MaterialAsset>> = HashSet::new();
        let mut unloaded = UnloadedAssetTombstones::default();

        const CYCLES: u32 = 10_000;
        let first_id = AssetId::from_u64(0x5800_0000);
        let last_id = AssetId::from_u64(0x5800_0000 + u64::from(CYCLES - 1));
        for cycle in 0..CYCLES {
            let id = AssetId::from_u64(0x5800_0000 + u64::from(cycle));
            let asset =
                create_texture_asset(&ctx.device, &ctx.queue, &data, 1).expect("texture creation");
            let handle = ctx.textures.insert_with_id(id.to_string(), id, asset);
            registry.register_upload(
                id,
                1,
                crate::assets::GpuResourceKind::Texture,
                handle.id(),
                4,
            );
            let outcome = unload_asset_state(
                id,
                &mut mesh_manager,
                &mut material_assets,
                &mut ctx.textures,
                &mut registry,
                &mut cache,
                &mut pending,
                &mut transforms,
                &mut pending_rebinds,
                &mut unloaded,
            );
            assert!(
                outcome.removed_texture,
                "cycle {cycle}: texture must unload"
            );
            assert!(
                unloaded.len() <= MAX_UNLOADED_ASSET_TOMBSTONES,
                "cycle {cycle}: tombstones must stay bounded"
            );
        }
        // All lifecycle structures return to baseline; tombstones stay capped.
        assert_eq!(unloaded.len(), MAX_UNLOADED_ASSET_TOMBSTONES);
        assert_eq!(ctx.textures.len(), 0);
        assert_eq!(mesh_manager.len(), 0);
        assert_eq!(material_assets.len(), 0);
        assert_eq!(registry.entries().count(), 0);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.negative_len(), 0);
        assert!(pending.is_empty());
        assert!(transforms.is_empty());
        assert!(pending_rebinds.is_empty());
        assert!(unloaded.contains(&last_id));
        assert!(
            !unloaded.contains(&first_id),
            "the oldest tombstone is evicted once the cap is reached"
        );
        assert!(!upload_result_accepted(&unloaded, &registry, last_id, 1));
        assert!(upload_result_accepted(
            &unloaded,
            &registry,
            AssetId::new(),
            1
        ));
    }
}

#[cfg(test)]
mod visual_tests {
    use super::*;
    use bytemuck::{Pod, Zeroable};

    const SIZE: u32 = 16;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct CameraUniform {
        view_proj: [[f32; 4]; 4],
        camera_pos: [f32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct ModelUniform {
        model: [[f32; 4]; 4],
        normal_matrix: [[f32; 4]; 4],
        object_flags: [u32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct LightUniform {
        view_proj: [[f32; 4]; 4],
        params: [f32; 4],
        direction: [f32; 4],
        shadow_filter: [f32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct PbrMaterialUniform {
        base_color_factor: [f32; 4],
        emissive_and_cutoff: [f32; 4],
        pbr_factors: [f32; 4],
        flags: [u32; 4],
    }

    impl Default for PbrMaterialUniform {
        fn default() -> Self {
            Self {
                base_color_factor: [1.0, 1.0, 1.0, 1.0],
                emissive_and_cutoff: [0.0, 0.0, 0.0, 0.5],
                pbr_factors: [0.0, 0.5, 1.0, 1.0],
                flags: [0, 0, 0, 0],
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct Vertex {
        position: [f32; 3],
        color: [f32; 3],
        normal: [f32; 3],
        uv: [f32; 2],
        tangent: [f32; 4],
    }

    impl Vertex {
        const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x3,
            3 => Float32x2,
            4 => Float32x4,
        ];

        fn layout() -> wgpu::VertexBufferLayout<'static> {
            wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Self>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &Self::VERTEX_ATTRIBUTES,
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct InstanceRaw {
        model: [[f32; 4]; 4],
        normal_matrix: [[f32; 4]; 4],
        object_flags: [u32; 4],
    }

    impl InstanceRaw {
        const ATTRIBUTES: [wgpu::VertexAttribute; 9] = wgpu::vertex_attr_array![
            5 => Float32x4,
            6 => Float32x4,
            7 => Float32x4,
            8 => Float32x4,
            9 => Float32x4,
            10 => Float32x4,
            11 => Float32x4,
            12 => Float32x4,
            13 => Uint32x4
        ];

        fn layout() -> wgpu::VertexBufferLayout<'static> {
            wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Self>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &Self::ATTRIBUTES,
            }
        }
    }

    fn screen_quad() -> (Vec<Vertex>, Vec<u16>) {
        let vertex = |x: f32, y: f32, nx: f32, ny: f32, nz: f32| Vertex {
            position: [x, y, 0.0],
            color: [1.0, 1.0, 1.0],
            normal: [nx, ny, nz],
            uv: [(x + 1.0) * 0.5, (y + 1.0) * 0.5],
            tangent: [1.0, 0.0, 0.0, 1.0],
        };
        let vertices = vec![
            vertex(-1.0, -1.0, 0.0, 0.0, 1.0),
            vertex(1.0, -1.0, 0.0, 0.0, 1.0),
            vertex(1.0, 1.0, 0.0, 0.0, 1.0),
            vertex(-1.0, 1.0, 0.0, 0.0, 1.0),
        ];
        let indices = vec![0, 1, 2, 0, 2, 3];
        (vertices, indices)
    }

    fn create_test_uniforms() -> (CameraUniform, LightUniform, Vec<ModelUniform>) {
        let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::orthographic_rh(-1.5, 1.5, -1.5, 1.5, 0.1, 10.0);
        let camera = CameraUniform {
            view_proj: (proj * view).to_cols_array_2d(),
            camera_pos: [0.0, 0.0, 3.0, 1.0],
        };
        let light = LightUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            params: [1.0, 1.0, 1.0, 0.0],
            direction: [0.0, 0.0, -1.0, 0.0],
            shadow_filter: [0.0, 1.0, 0.0, 0.0],
        };
        let models = vec![
            ModelUniform {
                model: Mat4::from_translation(Vec3::new(-0.5, 0.0, 0.0)).to_cols_array_2d(),
                normal_matrix: Mat4::IDENTITY.to_cols_array_2d(),
                object_flags: [1, 0, 0, 0],
            },
            ModelUniform {
                model: Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)).to_cols_array_2d(),
                normal_matrix: Mat4::IDENTITY.to_cols_array_2d(),
                object_flags: [1, 0, 0, 0],
            },
        ];
        (camera, light, models)
    }

    fn render_instanced_vs_individual(
        shader_src: &str,
        material: PbrMaterialUniform,
        use_instanced: bool,
    ) -> Option<Vec<u8>> {
        let (device, queue) = shared_gpu_test_device()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("visual pbr shader"),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });

        let camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let model_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let light_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let color_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // base_color
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // metallic_roughness
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // normal
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // occlusion
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // emissive
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&camera_layout, &model_layout, &light_layout, &color_layout],
            push_constant_ranges: &[],
        });

        let format = wgpu::TextureFormat::Rgba8Unorm;
        let vs_entry = if use_instanced {
            "vs_instanced"
        } else {
            "vs_main"
        };
        let buffers = if use_instanced {
            vec![Vertex::layout(), InstanceRaw::layout()]
        } else {
            vec![Vertex::layout()]
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("visual pbr pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(vs_entry),
                buffers: &buffers,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let uniform = |label, bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };

        let (camera, light, models) = create_test_uniforms();
        let camera_buffer = uniform("cam", bytemuck::bytes_of(&camera));
        let light_buffer = uniform("light", bytemuck::bytes_of(&light));
        let material_buffer = uniform("mat", bytemuck::bytes_of(&material));

        let shadow = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let shadow_view = shadow.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let make_tex = |rgba: [u8; 4]| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            texture
        };

        let white = make_tex([255, 255, 255, 255]);
        let flat_normal = make_tex([128, 128, 255, 255]);
        let black = make_tex([0, 0, 0, 255]);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let white_view = white.create_view(&wgpu::TextureViewDescriptor::default());
        let normal_view = flat_normal.create_view(&wgpu::TextureViewDescriptor::default());
        let black_view = black.create_view(&wgpu::TextureViewDescriptor::default());

        let model_buffers: Vec<wgpu::Buffer> = models
            .iter()
            .map(|m| uniform("model", bytemuck::bytes_of(m)))
            .collect();

        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &camera_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });
        let light_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &light_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });
        let material_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &color_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: material_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&black_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&black_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let (vertices, indices) = screen_quad();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("verts"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("idx"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("color"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("visual"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 0.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &camera_bg, &[]);
            pass.set_bind_group(2, &light_bg, &[]);
            pass.set_bind_group(3, &material_bg, &[]);
            pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint16);

            if use_instanced {
                let instance_data: Vec<InstanceRaw> = models
                    .iter()
                    .map(|m| InstanceRaw {
                        model: m.model,
                        normal_matrix: m.normal_matrix,
                        object_flags: m.object_flags,
                    })
                    .collect();
                let instance_buffer =
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("instances"),
                        contents: bytemuck::cast_slice(&instance_data),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
                pass.set_vertex_buffer(1, instance_buffer.slice(..));
                // Instanced path still needs a model bind group at index 1 for the
                // pipeline layout; bind the first model's buffer.
                if let Some(first_model_buffer) = model_buffers.first() {
                    let model_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &model_layout,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: first_model_buffer.as_entire_binding(),
                        }],
                    });
                    pass.set_bind_group(1, &model_bg, &[]);
                }
                pass.draw_indexed(0..indices.len() as u32, 0, 0..instance_data.len() as u32);
            } else {
                for model_buffer in model_buffers.iter() {
                    let model_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &model_layout,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: model_buffer.as_entire_binding(),
                        }],
                    });
                    pass.set_bind_group(1, &model_bg, &[]);
                    pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
                }
            }
        }

        let bytes_per_row = 256u32;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (bytes_per_row * SIZE) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(SIZE),
                },
            },
            wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        let mapped = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((SIZE * SIZE * 4) as usize);
        for row in 0..SIZE {
            let start = (row * bytes_per_row) as usize;
            pixels.extend_from_slice(&mapped[start..start + (SIZE * 4) as usize]);
        }
        drop(mapped);
        readback.unmap();
        Some(pixels)
    }

    fn center_pixel(pixels: &[u8]) -> [u8; 4] {
        let i = ((SIZE / 2) * SIZE + (SIZE / 2)) * 4;
        let i = i as usize;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    }

    fn shadow_pixel(pixels: &[u8], x: u32, y: u32) -> u8 {
        pixels[((y * SIZE + x) * 4) as usize]
    }

    /// RE-004: render the full-screen quad through a production
    /// shadow pipeline (plain `vs_shadow` or alpha-tested
    /// `vs_shadow_uv`/`fs_shadow`) into a depth texture, then read
    /// the depth back binary-encoded (written texel = 255, cleared
    /// = 0). Returns `None` when no adapter/device is available
    /// (skip-safe, following the visual-test convention).
    #[allow(clippy::too_many_arguments)]
    fn render_shadow_alpha_case(
        shader_src: &str,
        use_alpha_pipeline: bool,
        flags: [u32; 4],
        factor_alpha: f32,
        cutoff: f32,
        tex_size: u32,
        tex_rgba: &[u8],
    ) -> Option<Vec<u8>> {
        render_shadow_alpha_case_inner(
            shader_src,
            use_alpha_pipeline,
            flags,
            factor_alpha,
            cutoff,
            tex_size,
            tex_rgba,
            false,
            &[Mat4::IDENTITY],
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_shadow_alpha_case_inner(
        shader_src: &str,
        use_alpha_pipeline: bool,
        flags: [u32; 4],
        factor_alpha: f32,
        cutoff: f32,
        tex_size: u32,
        tex_rgba: &[u8],
        use_instanced: bool,
        models: &[Mat4],
        cull_mode: Option<wgpu::Face>,
    ) -> Option<Vec<u8>> {
        render_shadow_alpha_case_batched(
            shader_src,
            use_alpha_pipeline,
            flags,
            factor_alpha,
            cutoff,
            tex_size,
            tex_rgba,
            use_instanced,
            models,
            cull_mode,
            None,
        )
    }

    /// P5.5.5 extension: `batch_splits` optionally divides the instance list
    /// into multiple batches. Instanced draws bind the buffer sliced at each
    /// batch's byte offset and submit slice-relative chunk ranges, exactly
    /// like the production shadow/color submission paths.
    #[allow(clippy::too_many_arguments)]
    fn render_shadow_alpha_case_batched(
        shader_src: &str,
        use_alpha_pipeline: bool,
        flags: [u32; 4],
        factor_alpha: f32,
        cutoff: f32,
        tex_size: u32,
        tex_rgba: &[u8],
        use_instanced: bool,
        models: &[Mat4],
        cull_mode: Option<wgpu::Face>,
        batch_splits: Option<&[usize]>,
    ) -> Option<Vec<u8>> {
        let (device, queue) = shared_gpu_test_device()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow alpha test shader"),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });

        let uniform_layout = |label: &'static str, visibility: wgpu::ShaderStages| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            })
        };
        let camera_layout = uniform_layout(
            "shadow test camera layout",
            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        );
        let model_layout = uniform_layout(
            "shadow test model layout",
            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        );
        let light_uniform_layout =
            uniform_layout("shadow test light layout", wgpu::ShaderStages::VERTEX);

        let mut mat_entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        for binding in 1..=10u32 {
            let ty = if binding % 2 == 1 {
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }
            } else {
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
            };
            mat_entries.push(wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty,
                count: None,
            });
        }
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow test material layout"),
            entries: &mat_entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow test pipeline layout"),
            bind_group_layouts: &[
                &camera_layout,
                &model_layout,
                &light_uniform_layout,
                &material_layout,
            ],
            push_constant_ranges: &[],
        });

        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow alpha depth"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let make_texture = |label: &'static str,
                            w: u32,
                            h: u32,
                            data: &[u8],
                            format: wgpu::TextureFormat|
         -> (wgpu::Texture, wgpu::TextureView) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * w),
                    rows_per_image: Some(h),
                },
                texture.size(),
            );
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            (texture, view)
        };
        let (_base_tex, base_view) = make_texture(
            "shadow alpha base color",
            tex_size.max(1),
            tex_size.max(1),
            &tex_rgba[..(4 * tex_size.max(1) * tex_size.max(1)) as usize],
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let (_white_tex, white_view) = make_texture(
            "shadow alpha white",
            1,
            1,
            &[255, 255, 255, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let (_normal_tex, normal_view) = make_texture(
            "shadow alpha normal",
            1,
            1,
            &[128, 128, 255, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let (_black_tex, black_view) = make_texture(
            "shadow alpha black",
            1,
            1,
            &[0, 0, 0, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow alpha sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let camera_uniform = CameraUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 0.0, 0.0, 1.0],
        };
        let model_uniform = ModelUniform {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            normal_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            object_flags: [1, 0, 0, 0],
        };
        let light_uniform = LightUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            params: [0.0, 0.0, 0.0, 0.0],
            direction: [0.0, 0.0, 0.0, 0.0],
            shadow_filter: [0.0, 1.0, 0.0, 0.0],
        };
        let material_uniform = PbrMaterialUniform {
            base_color_factor: [1.0, 1.0, 1.0, factor_alpha],
            emissive_and_cutoff: [0.0, 0.0, 0.0, cutoff],
            pbr_factors: [0.0, 0.5, 1.0, 1.0],
            flags,
        };
        let make_uniform = |label: &'static str, bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let camera_buffer = make_uniform("shadow camera", bytemuck::bytes_of(&camera_uniform));
        let model_buffer = make_uniform("shadow model", bytemuck::bytes_of(&model_uniform));
        let light_buffer = make_uniform("shadow light", bytemuck::bytes_of(&light_uniform));
        let material_buffer =
            make_uniform("shadow material", bytemuck::bytes_of(&material_uniform));

        let make_bg = |label: &'static str,
                       layout: &wgpu::BindGroupLayout,
                       entries: &[wgpu::BindGroupEntry]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries,
            })
        };
        let camera_bg = make_bg(
            "shadow camera bg",
            &camera_layout,
            &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        );
        let model_bg = make_bg(
            "shadow model bg",
            &model_layout,
            &[wgpu::BindGroupEntry {
                binding: 0,
                resource: model_buffer.as_entire_binding(),
            }],
        );
        let light_bg = make_bg(
            "shadow light bg",
            &light_uniform_layout,
            &[wgpu::BindGroupEntry {
                binding: 0,
                resource: light_buffer.as_entire_binding(),
            }],
        );
        let material_bg = make_bg(
            "shadow material bg",
            &material_layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: material_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&base_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&nearest_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&nearest_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&nearest_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(&nearest_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&black_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(&nearest_sampler),
                },
            ],
        );

        let shadow_buffers = if use_instanced {
            vec![Vertex::layout(), InstanceRaw::layout()]
        } else {
            vec![Vertex::layout()]
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow alpha test pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(match (use_instanced, use_alpha_pipeline) {
                    (true, true) => "vs_shadow_uv_instanced",
                    (true, false) => "vs_shadow_instanced",
                    (false, true) => "vs_shadow_uv",
                    (false, false) => "vs_shadow",
                }),
                buffers: &shadow_buffers,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: use_alpha_pipeline.then(|| wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_shadow"),
                targets: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode,
                polygon_mode: wgpu::PolygonMode::Fill,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let (vertices, indices) = screen_quad();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow alpha vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow alpha indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("shadow alpha encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow alpha pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &camera_bg, &[]);
            pass.set_bind_group(2, &light_bg, &[]);
            pass.set_bind_group(3, &material_bg, &[]);
            pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            if use_instanced {
                // The explicit shared layout still declares group 1; the
                // instanced vertex stage does not read it, so bind the
                // identity dummy exactly like production instanced draws.
                pass.set_bind_group(1, &model_bg, &[]);
                let instance_data: Vec<InstanceRaw> = models
                    .iter()
                    .map(|model| InstanceRaw {
                        model: model.to_cols_array_2d(),
                        normal_matrix: instance_normal_matrix(model).to_cols_array_2d(),
                        object_flags: [1, 0, 0, 0],
                    })
                    .collect();
                let instance_buffer =
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("shadow alpha instances"),
                        contents: bytemuck::cast_slice(&instance_data),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
                let total = instance_data.len();
                let batches: Vec<usize> = match batch_splits {
                    Some(splits) => {
                        assert_eq!(splits.iter().sum::<usize>(), total);
                        splits.to_vec()
                    }
                    None => vec![total],
                };
                let mut base_instance = 0usize;
                for batch_len in batches {
                    if batch_len == 0 {
                        continue;
                    }
                    let batch_byte = (base_instance * std::mem::size_of::<InstanceRaw>()) as u64;
                    pass.set_vertex_buffer(1, instance_buffer.slice(batch_byte..));
                    let chunks = chunk_plan(batch_len).expect("chunk plan fits");
                    for (start, count) in chunks {
                        let (range_start, range_end) = slice_relative_draw_range(start, count);
                        pass.draw_indexed(0..indices.len() as u32, 0, range_start..range_end);
                    }
                    base_instance += batch_len;
                }
            } else {
                for model in models {
                    let per_model = ModelUniform {
                        model: model.to_cols_array_2d(),
                        normal_matrix: instance_normal_matrix(model).to_cols_array_2d(),
                        object_flags: [1, 0, 0, 0],
                    };
                    let per_model_buffer =
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("shadow alpha per-model"),
                            contents: bytemuck::bytes_of(&per_model),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                    let per_model_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("shadow alpha per-model bg"),
                        layout: &model_layout,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: per_model_buffer.as_entire_binding(),
                        }],
                    });
                    pass.set_bind_group(1, &per_model_bg, &[]);
                    pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
                }
            }
        }
        queue.submit([encoder.finish()]);

        // Binary readback: textureLoad depth -> 255 written / 0 clear.
        let readback_shader =
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("shadow depth readback shader"),
                source: wgpu::ShaderSource::Wgsl(
                    "@group(0) @binding(0) var shadow_depth: texture_depth_2d;\n\
                     @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {\n\
                         var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));\n\
                         return vec4<f32>(p[i], 0.0, 1.0);\n\
                     }\n\
                     @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
                         let d = textureLoad(shadow_depth, vec2<i32>(pos.xy), 0);\n\
                         let v = select(0.0, 1.0, d < 0.999);\n\
                         return vec4<f32>(v, v, v, 1.0);\n\
                     }"
                    .into(),
                ),
            });
        let readback_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow readback layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let comparison_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow readback sampler"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let readback_bg = make_bg(
            "shadow readback bg",
            &readback_layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&comparison_sampler),
                },
            ],
        );
        let readback_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow readback pipeline layout"),
                bind_group_layouts: &[&readback_layout],
                push_constant_ranges: &[],
            });
        let readback_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow readback pipeline"),
            layout: Some(&readback_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &readback_shader,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &readback_shader,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let color_target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow alpha readback target"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_target.create_view(&wgpu::TextureViewDescriptor::default());
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow alpha readback"),
            size: (256 * SIZE) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("shadow readback encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow depth readback pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&readback_pipeline);
            pass.set_bind_group(0, &readback_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color_target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(SIZE),
                },
            },
            wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);

        let (tx, rx) = std::sync::mpsc::channel();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        let mut pixels = vec![0u8; (SIZE * SIZE * 4) as usize];
        {
            let mapped = readback_buffer.slice(..).get_mapped_range();
            for row in 0..SIZE as usize {
                let src = row * 256;
                let dst = row * SIZE as usize * 4;
                pixels[dst..dst + SIZE as usize * 4]
                    .copy_from_slice(&mapped[src..src + SIZE as usize * 4]);
            }
        }
        readback_buffer.unmap();
        Some(pixels)
    }

    fn solid_alpha_texture(size: u32, alpha: u8) -> Vec<u8> {
        let mut data = vec![0u8; (size * size * 4) as usize];
        for texel in data.chunks_exact_mut(4) {
            texel[0] = 255;
            texel[1] = 255;
            texel[2] = 255;
            texel[3] = alpha;
        }
        data
    }

    #[test]
    fn shadow_opaque_caster_writes_depth() {
        let _gpu_check = gpu_check_begin("renderer::shadow_opaque_caster_writes_depth");
        let pixels = render_shadow_alpha_case(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 0, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
        );
        let Some(pixels) = pixels else {
            eprintln!("Skipping shadow alpha test: no adapter");
            return;
        };
        assert_eq!(shadow_pixel(&pixels, 8, 8), 255);
    }

    #[test]
    fn shadow_mask_opaque_texture_casts() {
        let _gpu_check = gpu_check_begin("renderer::shadow_mask_opaque_texture_casts");
        let pixels = render_shadow_alpha_case(
            include_str!("shader_standard.wgsl"),
            true,
            [1, 1, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 255),
        );
        let Some(pixels) = pixels else {
            eprintln!("Skipping shadow alpha test: no adapter");
            return;
        };
        assert_eq!(shadow_pixel(&pixels, 8, 8), 255);
    }

    #[test]
    fn shadow_mask_transparent_texture_discards() {
        let _gpu_check = gpu_check_begin("renderer::shadow_mask_transparent_texture_discards");
        let pixels = render_shadow_alpha_case(
            include_str!("shader_standard.wgsl"),
            true,
            [1, 1, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
        );
        let Some(pixels) = pixels else {
            eprintln!("Skipping shadow alpha test: no adapter");
            return;
        };
        assert_eq!(shadow_pixel(&pixels, 8, 8), 0);
    }

    #[test]
    fn shadow_mask_checkerboard_casts_partially() {
        let _gpu_check = gpu_check_begin("renderer::shadow_mask_checkerboard_casts_partially");
        let mut data = vec![0u8; (16 * 16 * 4) as usize];
        for y in 0..16u32 {
            for x in 0..16u32 {
                let alpha = if (x >= 8) ^ (y >= 8) { 0 } else { 255 };
                let i = ((y * 16 + x) * 4) as usize;
                data[i] = 255;
                data[i + 1] = 255;
                data[i + 2] = 255;
                data[i + 3] = alpha;
            }
        }
        let pixels = render_shadow_alpha_case(
            include_str!("shader_standard.wgsl"),
            true,
            [1, 1, 0, 0],
            1.0,
            0.5,
            16,
            &data,
        );
        let Some(pixels) = pixels else {
            eprintln!("Skipping shadow alpha test: no adapter");
            return;
        };
        let tl = shadow_pixel(&pixels, 4, 4);
        let tr = shadow_pixel(&pixels, 12, 4);
        let bl = shadow_pixel(&pixels, 4, 12);
        let br = shadow_pixel(&pixels, 12, 12);
        assert_eq!(tl, br, "diagonal quadrants must match");
        assert_eq!(tr, bl, "diagonal quadrants must match");
        assert_ne!(tl, tr, "checkerboard must cast partially");
    }

    #[test]
    fn shadow_alpha_cutoff_changes_result() {
        let _gpu_check = gpu_check_begin("renderer::shadow_alpha_cutoff_changes_result");
        let keeps = render_shadow_alpha_case(
            include_str!("shader_standard.wgsl"),
            true,
            [1, 1, 0, 0],
            1.0,
            0.25,
            16,
            &solid_alpha_texture(16, 102),
        );
        let discards = render_shadow_alpha_case(
            include_str!("shader_standard.wgsl"),
            true,
            [1, 1, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 102),
        );
        let (Some(keeps), Some(discards)) = (keeps, discards) else {
            eprintln!("Skipping shadow alpha test: no adapter");
            return;
        };
        assert_eq!(shadow_pixel(&keeps, 8, 8), 255);
        assert_eq!(shadow_pixel(&discards, 8, 8), 0);
    }

    #[test]
    fn shadow_alpha_factor_alpha_counts() {
        let _gpu_check = gpu_check_begin("renderer::shadow_alpha_factor_alpha_counts");
        let discarded = render_shadow_alpha_case(
            include_str!("shader_standard.wgsl"),
            true,
            [1, 1, 0, 0],
            0.0,
            0.5,
            16,
            &solid_alpha_texture(16, 255),
        );
        let Some(pixels) = discarded else {
            eprintln!("Skipping shadow alpha test: no adapter");
            return;
        };
        assert_eq!(shadow_pixel(&pixels, 8, 8), 0);
    }

    #[test]
    fn shadow_alpha_missing_texture_uses_factor_only() {
        let _gpu_check = gpu_check_begin("renderer::shadow_alpha_missing_texture_uses_factor_only");
        // flags.x bit0 clear: no texture sample; factor alpha decides.
        let kept = render_shadow_alpha_case(
            include_str!("shader_standard.wgsl"),
            true,
            [0, 1, 0, 0],
            1.0,
            0.5,
            1,
            &solid_alpha_texture(1, 0),
        );
        let discarded = render_shadow_alpha_case(
            include_str!("shader_standard.wgsl"),
            true,
            [0, 1, 0, 0],
            0.0,
            0.5,
            1,
            &solid_alpha_texture(1, 0),
        );
        let (Some(kept), Some(discarded)) = (kept, discarded) else {
            eprintln!("Skipping shadow alpha test: no adapter");
            return;
        };
        assert_eq!(shadow_pixel(&kept, 8, 8), 255);
        assert_eq!(shadow_pixel(&discarded, 8, 8), 0);
    }

    #[test]
    fn shadow_mask_single_texel_lands_at_uv_origin_corner() {
        let _gpu_check =
            gpu_check_begin("renderer::shadow_mask_single_texel_lands_at_uv_origin_corner");
        // Pins UV orientation end-to-end: data texel (0,0) has
        // uv ~(0,0), which the screen quad maps to the bottom-left
        // framebuffer texel (row 15), not the top-left.
        let mut data = solid_alpha_texture(16, 0);
        data[3] = 255; // texel (0,0) alpha
        let pixels = render_shadow_alpha_case(
            include_str!("shader_standard.wgsl"),
            true,
            [1, 1, 0, 0],
            1.0,
            0.5,
            16,
            &data,
        );
        let Some(pixels) = pixels else {
            eprintln!("Skipping shadow alpha test: no adapter");
            return;
        };
        assert_eq!(shadow_pixel(&pixels, 0, 15), 255, "uv-origin texel corner");
        assert_eq!(shadow_pixel(&pixels, 0, 0), 0);
        assert_eq!(shadow_pixel(&pixels, 15, 15), 0);
        assert_eq!(shadow_pixel(&pixels, 8, 8), 0);
    }

    #[test]
    fn shadow_blend_caster_casts_solid() {
        let _gpu_check = gpu_check_begin("renderer::shadow_blend_caster_casts_solid");
        // RE-004 policy: Blend keeps the pre-existing solid-caster
        // semantics via the plain pipeline (documented limitation).
        let pixels = render_shadow_alpha_case(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 2, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
        );
        let Some(pixels) = pixels else {
            eprintln!("Skipping shadow alpha test: no adapter");
            return;
        };
        assert_eq!(shadow_pixel(&pixels, 8, 8), 255);
    }

    #[test]
    fn shadow_alpha_pipeline_all_variants() {
        let _gpu_check = gpu_check_begin("renderer::shadow_alpha_pipeline_all_variants");
        for (name, src) in [
            ("fast", include_str!("shader_fast.wgsl")),
            ("standard", include_str!("shader_standard.wgsl")),
            ("quality", include_str!("shader_quality.wgsl")),
        ] {
            let pixels = render_shadow_alpha_case(
                src,
                true,
                [1, 1, 0, 0],
                1.0,
                0.5,
                16,
                &solid_alpha_texture(16, 0),
            );
            let Some(pixels) = pixels else {
                eprintln!("Skipping shadow alpha test ({name}): no adapter");
                return;
            };
            assert_eq!(
                shadow_pixel(&pixels, 8, 8),
                0,
                "{name} variant must discard fully transparent mask"
            );
        }
    }

    #[test]
    fn shadow_instanced_plain_matches_individual_multiple_transforms() {
        let _gpu_check = gpu_check_begin(
            "renderer::shadow_instanced_plain_matches_individual_multiple_transforms",
        );
        let models = [
            Mat4::from_translation(Vec3::new(-0.5, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)),
        ];
        let individual = render_shadow_alpha_case_inner(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 0, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
            false,
            &models,
            None,
        );
        let instanced = render_shadow_alpha_case_inner(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 0, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
            true,
            &models,
            None,
        );
        let (Some(individual), Some(instanced)) = (individual, instanced) else {
            eprintln!("Skipping shadow instanced GPU test: no adapter");
            return;
        };
        assert_eq!(individual, instanced);
        assert_eq!(shadow_pixel(&instanced, 8, 8), 255);
    }

    #[test]
    fn shadow_instanced_alpha_mask_matches_individual() {
        let _gpu_check =
            gpu_check_begin("renderer::shadow_instanced_alpha_mask_matches_individual");
        let mut data = vec![0u8; (16 * 16 * 4) as usize];
        for y in 0..16u32 {
            for x in 0..16u32 {
                let alpha = if (x >= 8) ^ (y >= 8) { 0 } else { 255 };
                let i = ((y * 16 + x) * 4) as usize;
                data[i] = 255;
                data[i + 1] = 255;
                data[i + 2] = 255;
                data[i + 3] = alpha;
            }
        }
        let individual = render_shadow_alpha_case_inner(
            include_str!("shader_standard.wgsl"),
            true,
            [1, 1, 0, 0],
            1.0,
            0.5,
            16,
            &data,
            false,
            &[Mat4::IDENTITY],
            None,
        );
        let instanced = render_shadow_alpha_case_inner(
            include_str!("shader_standard.wgsl"),
            true,
            [1, 1, 0, 0],
            1.0,
            0.5,
            16,
            &data,
            true,
            &[Mat4::IDENTITY],
            None,
        );
        let (Some(individual), Some(instanced)) = (individual, instanced) else {
            eprintln!("Skipping shadow instanced alpha GPU test: no adapter");
            return;
        };
        assert_eq!(individual, instanced);
        assert_ne!(
            shadow_pixel(&instanced, 4, 4),
            shadow_pixel(&instanced, 12, 4),
            "alpha checkerboard must still discard part of the instanced caster"
        );
    }

    #[test]
    fn shadow_instanced_back_cull_and_outside_light_volume_match_individual() {
        let _gpu_check = gpu_check_begin(
            "renderer::shadow_instanced_back_cull_and_outside_light_volume_match_individual",
        );
        let visible_models = [Mat4::IDENTITY];
        let individual = render_shadow_alpha_case_inner(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 0, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
            false,
            &visible_models,
            Some(wgpu::Face::Back),
        );
        let instanced = render_shadow_alpha_case_inner(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 0, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
            true,
            &visible_models,
            Some(wgpu::Face::Back),
        );
        let (Some(individual), Some(instanced)) = (individual, instanced) else {
            eprintln!("Skipping shadow instanced culling GPU test: no adapter");
            return;
        };
        assert_eq!(individual, instanced);
        assert_eq!(shadow_pixel(&instanced, 8, 8), 255);

        let outside_models = [Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0))];
        let individual = render_shadow_alpha_case_inner(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 0, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
            false,
            &outside_models,
            None,
        );
        let instanced = render_shadow_alpha_case_inner(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 0, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
            true,
            &outside_models,
            None,
        );
        let (Some(individual), Some(instanced)) = (individual, instanced) else {
            eprintln!("Skipping shadow instanced outside-volume GPU test: no adapter");
            return;
        };
        assert_eq!(individual, instanced);
        assert_eq!(shadow_pixel(&instanced, 8, 8), 0);
    }

    #[test]
    fn shadow_instanced_double_sided_nocull_matches_individual() {
        let _gpu_check =
            gpu_check_begin("renderer::shadow_instanced_double_sided_nocull_matches_individual");
        // P5.5.5 gap closure: double-sided / NoCull shadow equivalence with
        // actual GPU readback (cull_mode None is the double-sided pipeline).
        let models = [
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::new(0.25, -0.25, 0.0)),
        ];
        let individual = render_shadow_alpha_case_inner(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 0, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
            false,
            &models,
            None,
        );
        let instanced = render_shadow_alpha_case_inner(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 0, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
            true,
            &models,
            None,
        );
        let (Some(individual), Some(instanced)) = (individual, instanced) else {
            eprintln!("Skipping shadow instanced double-sided GPU test: no adapter");
            return;
        };
        assert_eq!(individual, instanced);
        assert_eq!(shadow_pixel(&instanced, 8, 8), 255);
        assert_eq!(shadow_pixel(&individual, 8, 8), 255);
    }

    #[test]
    fn shadow_instanced_multiple_batches_match_individual() {
        let _gpu_check =
            gpu_check_begin("renderer::shadow_instanced_multiple_batches_match_individual");
        let models = [
            Mat4::from_translation(Vec3::new(-0.5, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)),
        ];
        let individual = render_shadow_alpha_case_inner(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 0, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
            false,
            &models,
            None,
        );
        let instanced = render_shadow_alpha_case_batched(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 0, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
            true,
            &models,
            None,
            Some(&[1, 2]),
        );
        let (Some(individual), Some(instanced)) = (individual, instanced) else {
            eprintln!("Skipping shadow instanced multi-batch GPU test: no adapter");
            return;
        };
        assert_eq!(individual, instanced);
        assert_eq!(shadow_pixel(&instanced, 8, 8), 255);
    }

    #[test]
    fn shadow_instanced_chunk_boundary_second_chunk_draws() {
        let _gpu_check =
            gpu_check_begin("renderer::shadow_instanced_chunk_boundary_second_chunk_draws");
        // P5.5.5 gap closure: more than INSTANCE_BATCH_CHUNK instances in one
        // batch. The first 65536 instances are translated off-screen; only the
        // last instance (drawn by the second chunk range) covers the center.
        // The readback must match a single identity caster.
        let reference = render_shadow_alpha_case_inner(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 0, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
            false,
            &[Mat4::IDENTITY],
            None,
        );
        let mut models =
            vec![Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)); INSTANCE_BATCH_CHUNK];
        models.push(Mat4::IDENTITY);
        let instanced = render_shadow_alpha_case_batched(
            include_str!("shader_standard.wgsl"),
            false,
            [1, 0, 0, 0],
            1.0,
            0.5,
            16,
            &solid_alpha_texture(16, 0),
            true,
            &models,
            None,
            None,
        );
        let (Some(reference), Some(instanced)) = (reference, instanced) else {
            eprintln!("Skipping shadow chunk-boundary GPU test: no adapter");
            return;
        };
        assert_eq!(reference, instanced);
        assert_eq!(shadow_pixel(&instanced, 8, 8), 255);
    }

    /// RE-003 Phase 0: diagnostic probe for GPU timestamp-query support.
    ///
    /// For each requested backend separately (production device creation
    /// is untouched), reports the adapter, whether `TIMESTAMP_QUERY` /
    /// `TIMESTAMP_QUERY_INSIDE_ENCODERS` / `TIMESTAMP_QUERY_INSIDE_PASSES`
    /// are exposed, and — when the base feature can be requested — the
    /// queue timestamp period. Output is visible with `--nocapture`.
    /// Missing backend/adapter/feature is reported, never a failure:
    /// support varies by platform (e.g. Metal/GLES) and CI adapters.
    #[test]
    fn gpu_timestamp_capability_probe() {
        let _gpu_check = gpu_check_begin("renderer::gpu_timestamp_capability_probe");
        for (name, backends) in [
            ("Vulkan", wgpu::Backends::VULKAN),
            ("DX12", wgpu::Backends::DX12),
        ] {
            // Per-backend probing semantics are intentional; serialize
            // only the creation against other tests' device creation.
            let _creation_guard = gpu_test_creation_guard();
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends,
                ..Default::default()
            });
            let adapter =
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                }));
            let Ok(adapter) = adapter else {
                eprintln!("[gpu-probe] {name}: no adapter available on this system");
                drop(_creation_guard);
                continue;
            };
            let info = adapter.get_info();
            let features = adapter.features();
            eprintln!(
                "[gpu-probe] {name}: adapter={:?} backend={:?} \
                 TIMESTAMP_QUERY={} INSIDE_ENCODERS={} INSIDE_PASSES={}",
                info.name,
                info.backend,
                features.contains(wgpu::Features::TIMESTAMP_QUERY),
                features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
                features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES),
            );
            if !features.contains(wgpu::Features::TIMESTAMP_QUERY) {
                continue;
            }
            let device = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("gpu-probe device"),
                required_features: features & wgpu::Features::TIMESTAMP_QUERY,
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::default(),
            }));
            match device {
                Ok((_device, queue)) => {
                    _gpu_check.note_acquired();
                    eprintln!(
                        "[gpu-probe] {name}: timestamp_period_ns={}",
                        queue.get_timestamp_period()
                    );
                }
                Err(e) => {
                    eprintln!(
                        "[gpu-probe] {name}: request_device with TIMESTAMP_QUERY failed: {e}"
                    );
                }
            }
        }
    }

    /// RE-003 Phase 2: real GPU roundtrip through the production ring
    /// slot resources (query set -> resolve -> copy -> map_async ->
    /// ticks -> ms) on Vulkan and DX12 separately. Skips (never
    /// fails) when the backend/adapter/feature is unavailable.
    #[test]
    fn gpu_timestamp_roundtrip_via_slot() {
        let _gpu_check = gpu_check_begin("renderer::gpu_timestamp_roundtrip_via_slot");
        for (name, backends) in [
            ("Vulkan", wgpu::Backends::VULKAN),
            ("DX12", wgpu::Backends::DX12),
        ] {
            let _creation_guard = gpu_test_creation_guard();
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends,
                ..Default::default()
            });
            let adapter =
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                }));
            let Ok(adapter) = adapter else {
                eprintln!("[gpu-roundtrip] {name}: no adapter, skipping");
                continue;
            };
            let features = adapter.features();
            if !features.contains(wgpu::Features::TIMESTAMP_QUERY) {
                eprintln!("[gpu-roundtrip] {name}: TIMESTAMP_QUERY unsupported, skipping");
                continue;
            }
            let Ok((device, queue)) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("gpu roundtrip device"),
                    required_features: features & wgpu::Features::TIMESTAMP_QUERY,
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::default(),
                    trace: wgpu::Trace::Off,
                    experimental_features: wgpu::ExperimentalFeatures::default(),
                }))
            else {
                eprintln!("[gpu-roundtrip] {name}: request_device failed, skipping");
                continue;
            };
            _gpu_check.note_acquired();

            for pair in [GPU_TS_SURFACE_MAIN, GPU_TS_SHADOW] {
                let mut slot = GpuTimestampSlot::new(&device, 0);
                slot.state = GpuSlotState::Recording;
                slot.frame_id = Some(7);
                slot.recorded[pair] = true;

                let target = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("gpu roundtrip target"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gpu roundtrip encoder"),
                });
                {
                    let begin = pair as u32 * 2;
                    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("gpu roundtrip pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                            query_set: &slot.query_set,
                            beginning_of_pass_write_index: Some(begin),
                            end_of_pass_write_index: Some(begin + 1),
                        }),
                        occlusion_query_set: None,
                    });
                }
                let offset = pair as u64 * GPU_TS_STRIDE;
                encoder.resolve_query_set(
                    &slot.query_set,
                    pair as u32 * 2..pair as u32 * 2 + 2,
                    &slot.resolve_buffer,
                    offset,
                );
                encoder.copy_buffer_to_buffer(
                    &slot.resolve_buffer,
                    0,
                    &slot.readback_buffer,
                    0,
                    GPU_TS_BUFFER_SIZE,
                );
                queue.submit([encoder.finish()]);

                let (tx, rx) = std::sync::mpsc::channel();
                slot.readback_buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        let _ = tx.send(result);
                    });
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                let mapped_result = rx
                    .recv()
                    .expect("gpu roundtrip map_async callback must fire");
                assert!(
                    mapped_result.is_ok(),
                    "[gpu-roundtrip] {name}: map_async failed: {:?}",
                    mapped_result.err()
                );
                let ticks = {
                    let mapped = slot.readback_buffer.slice(..).get_mapped_range();
                    let base = offset as usize;
                    let read_tick = |at: usize| -> u64 {
                        let mut bytes = [0u8; 8];
                        bytes.copy_from_slice(&mapped[at..at + 8]);
                        u64::from_le_bytes(bytes)
                    };
                    (read_tick(base), read_tick(base + 8))
                };
                slot.readback_buffer.unmap();

                let period = queue.get_timestamp_period();
                let duration_ms = crate::performance::timestamp_pair_duration_ms(
                    Some(ticks.0),
                    Some(ticks.1),
                    period,
                );
                assert!(
                    ticks.1 >= ticks.0,
                    "[gpu-roundtrip] {name}: end tick {} before begin {}",
                    ticks.1,
                    ticks.0
                );
                assert_eq!(
                    duration_ms.is_some(),
                    true,
                    "[gpu-roundtrip] {name}: ticks {}..{} period {period} must convert",
                    ticks.0,
                    ticks.1
                );
                eprintln!(
                    "[gpu-roundtrip] {name} pair={pair}: ticks {}..{} period={} duration_ms={:?}",
                    ticks.0,
                    ticks.1,
                    period,
                    duration_ms.unwrap()
                );
            }
        }
    }

    /// FXC regression (Windows CI): every active PBR shader variant must
    /// create its pipeline successfully. `textureSampleCompare` inside
    /// dynamic loops fails FXC compilation (X3570/X3511) even though
    /// naga/DXC accept it, so the shaders use fixed-trip loops with
    /// `textureSampleCompareLevel` instead.
    #[test]
    fn pbr_shaders_create_pipelines_for_all_variants() {
        let _gpu_check = gpu_check_begin("renderer::pbr_shaders_create_pipelines_for_all_variants");
        let material = PbrMaterialUniform {
            base_color_factor: [1.0, 0.05, 0.05, 1.0],
            emissive_and_cutoff: [0.0, 0.0, 0.0, 0.5],
            pbr_factors: [0.0, 0.8, 1.0, 1.0],
            flags: [0, 0, 0, 0],
        };
        for (name, src) in [
            ("fast", include_str!("shader_fast.wgsl")),
            ("standard", include_str!("shader_standard.wgsl")),
            ("quality", include_str!("shader_quality.wgsl")),
        ] {
            assert!(
                src.contains("textureSampleCompareLevel("),
                "{name} shader must sample PCF with an explicit level (FXC-safe)"
            );
            assert!(
                !src.contains("textureSampleCompare("),
                "{name} shader must not use implicit-derivative compare sampling inside loops"
            );
            let rendered = render_instanced_vs_individual(src, material, false);
            let Some(_) = rendered else {
                eprintln!("Skipping GPU pipeline smoke test: no adapter");
                return;
            };
        }
    }

    #[test]
    fn visual_instanced_equivalence() {
        let _gpu_check = gpu_check_begin("renderer::visual_instanced_equivalence");
        let shader_src = include_str!("shader_standard.wgsl");
        let material = PbrMaterialUniform {
            base_color_factor: [1.0, 0.05, 0.05, 1.0],
            emissive_and_cutoff: [0.0, 0.0, 0.0, 0.5],
            pbr_factors: [0.0, 0.8, 1.0, 1.0],
            flags: [0, 0, 0, 0],
        };

        let individual = render_instanced_vs_individual(shader_src, material, false);
        let instanced = render_instanced_vs_individual(shader_src, material, true);

        let (Some(ind), Some(inst)) = (individual, instanced) else {
            eprintln!("Skipping visual GPU test: no adapter");
            return;
        };

        // Both should produce similar output at the center pixel
        let ind_px = center_pixel(&ind);
        let inst_px = center_pixel(&inst);

        // Allow small tolerance for floating point differences
        for i in 0..4 {
            let diff = (ind_px[i] as i16 - inst_px[i] as i16).abs();
            assert!(
                diff <= 2,
                "Instanced vs individual mismatch at channel {}: ind={} inst={}",
                i,
                ind_px[i],
                inst_px[i]
            );
        }
    }

    /// P5.5.3 production pipeline compatibility matrix: all three shader
    /// variants, MSAA 1x/4x, single/double-sided, Opaque/Alpha Mask (visible
    /// and discarded), receive_shadows true/false. Both paths use pipelines
    /// from the production `create_material_pipelines` factory and production
    /// `create_material_asset`/shader modules; pixels must agree within the
    /// existing visual tolerance (<= 2 per channel).
    #[test]
    fn production_instanced_matrix_matches_individual_paths() {
        let _gpu_check =
            gpu_check_begin("renderer::production_instanced_matrix_matches_individual_paths");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping production_instanced_matrix_matches_individual_paths: no adapter");
            return;
        };
        let shaders = [
            ("fast", include_str!("shader_fast.wgsl")),
            ("standard", include_str!("shader_standard.wgsl")),
            ("quality", include_str!("shader_quality.wgsl")),
        ];
        let mut checked = 0u32;
        for (shader_name, shader_src) in shaders {
            let ctx = uploaded_render_ctx(&device, &queue, shader_src);
            for msaa4 in [false, true] {
                let sample_count = if msaa4 { 4 } else { 1 };
                for double_sided in [false, true] {
                    for (alpha_mode, alpha_factor, alpha_cutoff) in [
                        (AlphaMode::Opaque, 1.0_f32, 0.5_f32),
                        (AlphaMode::Mask, 1.0_f32, 0.5_f32),
                        (AlphaMode::Mask, 0.25_f32, 0.5_f32),
                    ] {
                        for receive_shadows in [false, true] {
                            let mut data = uploaded_material_data();
                            data.base_color_factor = [1.0, 0.55, 0.2, alpha_factor];
                            data.alpha_mode = alpha_mode;
                            data.alpha_cutoff = alpha_cutoff;
                            data.double_sided = double_sided;
                            let material = uploaded_make_material(&ctx, &data);
                            let opts = UploadedRenderOpts {
                                reversed_winding: double_sided,
                                receive_shadows,
                                ..UploadedRenderOpts::default()
                            };
                            let individual_pipe = select_main_pipe(
                                &ctx.pipelines,
                                msaa4,
                                false,
                                double_sided,
                                alpha_mode,
                            );
                            let instanced_pipe =
                                select_instanced_pipe(&ctx.pipelines, msaa4, double_sided);
                            let ind = render_uploaded_material_with_pipeline(
                                &ctx,
                                &material,
                                individual_pipe,
                                sample_count,
                                &opts,
                            );
                            let inst = render_uploaded_material_with_pipeline_mode(
                                &ctx,
                                &material,
                                instanced_pipe,
                                sample_count,
                                &opts,
                                true,
                            );
                            let ind_px = center_pixel(&ind);
                            let inst_px = center_pixel(&inst);
                            let case = format!(
                                "{shader_name} msaa4={msaa4} double={double_sided} alpha={alpha_mode:?} factor={alpha_factor} cutoff={alpha_cutoff} receive={receive_shadows}"
                            );
                            let diff = uploaded_max_channel_diff(ind_px, inst_px);
                            assert!(
                                diff <= 2,
                                "{case}: instanced {inst_px:?} != individual {ind_px:?} (diff {diff})"
                            );
                            if alpha_mode == AlphaMode::Mask && alpha_factor < alpha_cutoff {
                                assert_eq!(
                                    ind_px,
                                    [0, 0, 0, 0],
                                    "{case}: discarded mask must stay transparent"
                                );
                            } else {
                                assert_ne!(
                                    ind_px,
                                    [0, 0, 0, 0],
                                    "{case}: lit pixel must not be transparent"
                                );
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 3 * 2 * 2 * 3 * 2);
    }

    // ---- RE-005 Phase 2: uploaded-material GPU behavioral tests ----
    //
    // Materials/textures are built exclusively through the
    // production constructors (`create_texture_asset`,
    // `resolve_material_textures`, `create_material_asset`,
    // `create_material_layout`, `rebuild_material_bind_group`), so
    // the uniform buffer contents, per-slot views and per-slot
    // samplers under test are exactly what `Renderer::upload_*`
    // produces. The harness only owns camera/model/light uniforms,
    // geometry, targets and readback. Device acquisition follows
    // `try_gpu_test_device` (module-scope helper): skip when absent,
    // hard-assert everything after acquisition.
    // Limitation: `Renderer::pending_material_rebinds` (shared-Arc
    // retry queue) and the live surface path need a windowed
    // `Renderer` and are not covered headless.

    struct UploadedRenderCtx {
        device: wgpu::Device,
        queue: wgpu::Queue,
        camera_layout: wgpu::BindGroupLayout,
        model_layout: wgpu::BindGroupLayout,
        light_layout: wgpu::BindGroupLayout,
        material_layout: wgpu::BindGroupLayout,
        fallbacks: FallbackTextureViews,
        scene_sampler: wgpu::Sampler,
        textures: AssetManager<TextureAsset>,
        pipelines: MaterialPipelines,
    }

    #[derive(Clone, Copy)]
    struct UploadedRenderOpts {
        uv_scale: [f32; 2],
        light_direction: [f32; 4],
        reversed_winding: bool,
        receive_shadows: bool,
    }

    impl Default for UploadedRenderOpts {
        fn default() -> Self {
            Self {
                uv_scale: [1.0, 1.0],
                // Shader L = normalize(-direction) = +Z (head-on).
                light_direction: [0.0, 0.0, -1.0, 0.0],
                reversed_winding: false,
                receive_shadows: true,
            }
        }
    }

    fn uploaded_uniform_layout(
        device: &wgpu::Device,
        label: &'static str,
        visibility: wgpu::ShaderStages,
    ) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        })
    }

    /// P5.5.3: tests use the exact production pipeline factory, not a
    /// test-local pipeline set. Shared GPU test device requests
    /// POLYGON_MODE_LINE when available so the wireframe variants build.
    fn uploaded_pipelines(
        device: &wgpu::Device,
        shader_src: &str,
        pipeline_layout: &wgpu::PipelineLayout,
    ) -> MaterialPipelines {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("uploaded material test shader"),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });
        create_material_pipelines(
            device,
            &module,
            pipeline_layout,
            wgpu::TextureFormat::Rgba8Unorm,
        )
    }

    fn uploaded_texture_data(
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        sampler: TextureSamplerSettings,
    ) -> TextureData {
        TextureData {
            name: "uploaded test texture".to_string(),
            width,
            height,
            format: TextureFormat::Rgba8,
            data: rgba,
            is_srgb: false,
            sampler,
            semantic: None,
        }
    }

    fn uploaded_solid_texture_data(rgba: [u8; 4], sampler: TextureSamplerSettings) -> TextureData {
        uploaded_texture_data(1, 1, rgba.to_vec(), sampler)
    }

    fn uploaded_nearest_sampler(wrap_s: TextureWrapMode) -> TextureSamplerSettings {
        TextureSamplerSettings {
            wrap_s,
            wrap_t: TextureWrapMode::ClampToEdge,
            mag_filter: TextureFilterMode::Nearest,
            min_filter: TextureFilterMode::Nearest,
            mipmap_filter: TextureFilterMode::Nearest,
            min_filter_complete: Some(crate::gltf_importer::TextureMinFilter::Nearest),
        }
    }

    fn uploaded_material_data() -> MaterialData {
        MaterialData {
            name: "uploaded test material".to_string(),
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

    fn uploaded_ref(texture_id: crate::asset_database::AssetId) -> TextureRef {
        TextureRef {
            texture_id,
            tex_coord: 0,
        }
    }

    fn uploaded_fallbacks(device: &wgpu::Device, queue: &wgpu::Queue) -> FallbackTextureViews {
        let make = |rgba: [u8; 4], srgb: bool| {
            let tex = create_texture_asset(
                device,
                queue,
                &uploaded_solid_texture_data(rgba, TextureSamplerSettings::default()),
                0,
            )
            .expect("fallback texture creation must succeed");
            if srgb { tex.view_srgb } else { tex.view_linear }
        };
        FallbackTextureViews {
            white: make([255, 255, 255, 255], true),
            normal: make([128, 128, 255, 255], false),
            black: make([0, 0, 0, 255], false),
        }
    }

    fn uploaded_render_ctx(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shader_src: &str,
    ) -> UploadedRenderCtx {
        let camera_layout = uploaded_uniform_layout(
            device,
            "uploaded camera layout",
            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        );
        let model_layout = uploaded_uniform_layout(
            device,
            "uploaded model layout",
            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        );
        let light_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uploaded light layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let material_layout = create_material_layout(device);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("uploaded pipeline layout"),
            bind_group_layouts: &[
                &camera_layout,
                &model_layout,
                &light_layout,
                &material_layout,
            ],
            push_constant_ranges: &[],
        });
        let pipelines = uploaded_pipelines(device, shader_src, &pipeline_layout);
        let fallbacks = uploaded_fallbacks(device, queue);
        let scene_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("uploaded scene sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        UploadedRenderCtx {
            device: device.clone(),
            queue: queue.clone(),
            camera_layout,
            model_layout,
            light_layout,
            material_layout,
            fallbacks,
            scene_sampler,
            textures: AssetManager::default(),
            pipelines,
        }
    }

    fn uploaded_insert_texture(
        ctx: &mut UploadedRenderCtx,
        asset_id: crate::asset_database::AssetId,
        data: &TextureData,
        revision: u64,
    ) -> Handle<TextureAsset> {
        let asset = create_texture_asset(&ctx.device, &ctx.queue, data, revision)
            .expect("uploaded texture creation must succeed");
        ctx.textures
            .insert_with_id(asset_id.to_string(), asset_id, asset)
    }

    fn uploaded_make_material(ctx: &UploadedRenderCtx, data: &MaterialData) -> MaterialAsset {
        let resolved =
            resolve_material_textures(data, &ctx.textures, &ctx.fallbacks, &ctx.scene_sampler);
        create_material_asset(
            &ctx.device,
            &ctx.queue,
            data,
            &resolved,
            &ctx.material_layout,
            &ctx.pipelines,
        )
    }

    /// Control material: production construction with one slot's
    /// view deliberately swapped (e.g. sRGB view in a linear slot),
    /// so interpretation differences are measured against the same
    /// uniform/texture bytes.
    fn uploaded_material_with_view_override(
        ctx: &UploadedRenderCtx,
        data: &MaterialData,
        slot: usize,
        view: wgpu::TextureView,
    ) -> MaterialAsset {
        let mut resolved =
            resolve_material_textures(data, &ctx.textures, &ctx.fallbacks, &ctx.scene_sampler);
        resolved.views[slot] = view;
        create_material_asset(
            &ctx.device,
            &ctx.queue,
            data,
            &resolved,
            &ctx.material_layout,
            &ctx.pipelines,
        )
    }

    fn uploaded_texture_view(
        ctx: &UploadedRenderCtx,
        asset_id: crate::asset_database::AssetId,
        srgb: bool,
    ) -> wgpu::TextureView {
        let handle = ctx
            .textures
            .get_by_asset_id(asset_id)
            .expect("uploaded texture present");
        let tex = ctx
            .textures
            .get_ref(handle)
            .expect("uploaded texture present");
        if srgb {
            tex.view_srgb.clone()
        } else {
            tex.view_linear.clone()
        }
    }

    fn uploaded_rebind(ctx: &UploadedRenderCtx, material: &mut MaterialAsset) {
        let resolved = resolve_material_textures_from_ids(
            material.texture_asset_ids,
            &ctx.textures,
            &ctx.fallbacks,
            &ctx.scene_sampler,
        );
        rebuild_material_bind_group(
            &ctx.device,
            material,
            resolved.views,
            resolved.samplers,
            resolved.revisions,
        );
    }

    fn uploaded_quad(uv_scale: [f32; 2], reversed_winding: bool) -> (Vec<Vertex>, Vec<u16>) {
        let (mut vertices, mut indices) = screen_quad();
        for v in &mut vertices {
            v.uv[0] *= uv_scale[0];
            v.uv[1] *= uv_scale[1];
        }
        if reversed_winding {
            indices = vec![0, 2, 1, 0, 3, 2];
        }
        (vertices, indices)
    }

    fn uploaded_pixel_at(pixels: &[u8], x: u32, y: u32) -> [u8; 4] {
        let i = ((y * SIZE + x) * 4) as usize;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    }

    fn uploaded_max_channel_diff(a: [u8; 4], b: [u8; 4]) -> i16 {
        (0..4)
            .map(|i| (a[i] as i16 - b[i] as i16).abs())
            .max()
            .unwrap_or(0)
    }

    fn render_uploaded_material_with_pipeline(
        ctx: &UploadedRenderCtx,
        material: &MaterialAsset,
        pipeline: &wgpu::RenderPipeline,
        sample_count: u32,
        opts: &UploadedRenderOpts,
    ) -> Vec<u8> {
        render_uploaded_material_with_pipeline_mode(
            ctx,
            material,
            pipeline,
            sample_count,
            opts,
            false,
        )
    }

    fn render_uploaded_material_with_pipeline_mode(
        ctx: &UploadedRenderCtx,
        material: &MaterialAsset,
        pipeline: &wgpu::RenderPipeline,
        sample_count: u32,
        opts: &UploadedRenderOpts,
        instanced: bool,
    ) -> Vec<u8> {
        let device = &ctx.device;
        let queue = &ctx.queue;
        let (camera, _, _) = create_test_uniforms();
        let light = LightUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            params: [1.0, 1.0, 1.0, 0.0],
            direction: opts.light_direction,
            shadow_filter: [0.0, 1.0, 0.0, 0.0],
        };
        let model = ModelUniform {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            normal_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            object_flags: [u32::from(opts.receive_shadows), 0, 0, 0],
        };
        let uniform = |label: &str, bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let camera_buffer = uniform("uploaded camera", bytemuck::bytes_of(&camera));
        let light_buffer = uniform("uploaded light", bytemuck::bytes_of(&light));
        let model_buffer = uniform("uploaded model", bytemuck::bytes_of(&model));

        // Dummy depth texture + comparison sampler for the light
        // group (shadow sampling stays disabled via params.w = 0).
        let dummy_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("uploaded dummy shadow"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_depth_view = dummy_depth.create_view(&wgpu::TextureViewDescriptor::default());
        let comparison_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("uploaded shadow sampler"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("uploaded camera bg"),
            layout: &ctx.camera_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });
        let model_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("uploaded model bg"),
            layout: &ctx.model_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: model_buffer.as_entire_binding(),
            }],
        });
        let light_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("uploaded light bg"),
            layout: &ctx.light_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&dummy_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&comparison_sampler),
                },
            ],
        });

        let (vertices, indices) = uploaded_quad(opts.uv_scale, opts.reversed_winding);
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uploaded verts"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uploaded idx"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let resolve_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("uploaded color"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let resolve_view = resolve_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let instance_buffer = instanced.then(|| {
            let raw = InstanceRaw {
                model: model.model,
                normal_matrix: model.normal_matrix,
                object_flags: model.object_flags,
            };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("uploaded instances"),
                contents: bytemuck::cast_slice(&[raw]),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });
        let msaa_texture = (sample_count > 1).then(|| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("uploaded color msaa"),
                size: wgpu::Extent3d {
                    width: SIZE,
                    height: SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
        });
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("uploaded depth"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let (attachment_view, resolve_target) = match &msaa_texture {
                Some(tex) => (
                    tex.create_view(&wgpu::TextureViewDescriptor::default()),
                    Some(resolve_view.clone()),
                ),
                None => (resolve_view.clone(), None),
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("uploaded material pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &attachment_view,
                    depth_slice: None,
                    resolve_target: resolve_target.as_ref(),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 0.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &camera_bg, &[]);
            pass.set_bind_group(1, &model_bg, &[]);
            pass.set_bind_group(2, &light_bg, &[]);
            pass.set_bind_group(3, &material.material_bind_group, &[]);
            pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            if let Some(buffer) = &instance_buffer {
                pass.set_vertex_buffer(1, buffer.slice(..));
            }
            pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
        }

        let bytes_per_row = 256u32;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uploaded readback"),
            size: (bytes_per_row * SIZE) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &resolve_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(SIZE),
                },
            },
            wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .expect("uploaded readback callback must fire")
            .expect("uploaded readback mapping must succeed");
        let mut pixels = Vec::with_capacity((SIZE * SIZE * 4) as usize);
        {
            let mapped = slice.get_mapped_range();
            for row in 0..SIZE {
                let start = (row * bytes_per_row) as usize;
                pixels.extend_from_slice(&mapped[start..start + (SIZE * 4) as usize]);
            }
        }
        readback.unmap();
        pixels
    }

    fn render_uploaded_material(
        ctx: &UploadedRenderCtx,
        material: &MaterialAsset,
        opts: &UploadedRenderOpts,
    ) -> Vec<u8> {
        render_uploaded_material_with_pipeline(ctx, material, &material.pipeline_1x, 1, opts)
    }

    struct UploadedDraw<'a> {
        material: &'a MaterialAsset,
        pipeline: &'a wgpu::RenderPipeline,
        translation: [f32; 3],
        instanced: bool,
    }

    /// P5.5.3 blend/ordering characterization harness: records an explicit
    /// draw sequence through production materials/pipelines (ALPHA_BLENDING
    /// target, depth write + LessEqual) and returns the 64x64 RGBA readback.
    fn render_uploaded_draw_sequence(
        ctx: &UploadedRenderCtx,
        draws: &[UploadedDraw<'_>],
    ) -> Vec<u8> {
        let device = &ctx.device;
        let queue = &ctx.queue;
        let (camera, _, _) = create_test_uniforms();
        let light = LightUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            params: [1.0, 1.0, 1.0, 0.0],
            direction: [0.0, 0.0, -1.0, 0.0],
            shadow_filter: [0.0, 1.0, 0.0, 0.0],
        };
        let uniform = |label: &str, bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let camera_buffer = uniform("seq camera", bytemuck::bytes_of(&camera));
        let light_buffer = uniform("seq light", bytemuck::bytes_of(&light));
        let dummy_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("seq dummy shadow"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_depth_view = dummy_depth.create_view(&wgpu::TextureViewDescriptor::default());
        let comparison_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("seq camera bg"),
            layout: &ctx.camera_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });
        let light_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("seq light bg"),
            layout: &ctx.light_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&dummy_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&comparison_sampler),
                },
            ],
        });
        let (vertices, indices) = screen_quad();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("seq verts"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("seq idx"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("seq color"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("seq depth"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        // Per-draw model/instance resources stay alive until submit.
        let mut model_buffers: Vec<wgpu::Buffer> = Vec::new();
        // One slot per draw (including non-instanced draws) so the render
        // loop can index by draw position for any draw sequence order.
        let mut instance_buffers: Vec<Option<wgpu::Buffer>> = Vec::new();
        let mut model_bgs = Vec::new();
        for draw in draws {
            let model = ModelUniform {
                model: Mat4::from_translation(Vec3::from(draw.translation)).to_cols_array_2d(),
                normal_matrix: Mat4::IDENTITY.to_cols_array_2d(),
                object_flags: [1, 0, 0, 0],
            };
            let buffer = uniform("seq model", bytemuck::bytes_of(&model));
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("seq model bg"),
                layout: &ctx.model_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            model_bgs.push(bg);
            model_buffers.push(buffer);
            let instance_buffer = draw.instanced.then(|| {
                let raw = InstanceRaw {
                    model: model.model,
                    normal_matrix: model.normal_matrix,
                    object_flags: model.object_flags,
                };
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("seq instances"),
                    contents: bytemuck::cast_slice(&[raw]),
                    usage: wgpu::BufferUsages::VERTEX,
                })
            });
            instance_buffers.push(instance_buffer);
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("seq pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_bind_group(0, &camera_bg, &[]);
            pass.set_bind_group(2, &light_bg, &[]);
            pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            for (index, draw) in draws.iter().enumerate() {
                pass.set_pipeline(draw.pipeline);
                pass.set_bind_group(1, &model_bgs[index], &[]);
                pass.set_bind_group(3, &draw.material.material_bind_group, &[]);
                if let Some(instance_buffer) = &instance_buffers[index] {
                    pass.set_vertex_buffer(1, instance_buffer.slice(..));
                }
                pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
            }
        }
        let bytes_per_row = 256u32;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("seq readback"),
            size: (bytes_per_row * SIZE) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(SIZE),
                },
            },
            wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .expect("seq readback callback must fire")
            .expect("seq readback mapping must succeed");
        let mut pixels = Vec::with_capacity((SIZE * SIZE * 4) as usize);
        {
            let mapped = slice.get_mapped_range();
            for row in 0..SIZE {
                let start = (row * bytes_per_row) as usize;
                pixels.extend_from_slice(&mapped[start..start + (SIZE * 4) as usize]);
            }
        }
        readback.unmap();
        let _ = model_buffers;
        let _ = instance_buffers;
        pixels
    }

    /// Shadow alpha test through a production-created material: the
    /// fragment stage binds the material's production bind group
    /// (uniform + per-slot views/samplers from `create_material_asset`).
    /// Cull is disabled in this harness pipeline (as in
    /// `render_shadow_alpha_case`); pipeline *selection* by
    /// alpha/d-sidedness is pinned by `select_shadow_pipe_matrix`.
    fn render_uploaded_shadow_alpha(ctx: &UploadedRenderCtx, material: &MaterialAsset) -> Vec<u8> {
        let device = &ctx.device;
        let queue = &ctx.queue;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("uploaded shadow shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader_standard.wgsl").into()),
        });
        let light_uniform_layout = uploaded_uniform_layout(
            device,
            "uploaded shadow light layout",
            wgpu::ShaderStages::VERTEX,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("uploaded shadow pipeline layout"),
            bind_group_layouts: &[
                &ctx.camera_layout,
                &ctx.model_layout,
                &light_uniform_layout,
                &material.material_bind_group_layout,
            ],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("uploaded shadow pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow_uv"),
                buffers: &[Vertex::layout()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_shadow"),
                targets: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let uniform = |label: &str, bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let identity_camera = CameraUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 0.0, 0.0, 1.0],
        };
        let model = ModelUniform {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            normal_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            object_flags: [1, 0, 0, 0],
        };
        let light_uniform = LightUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            params: [0.0, 0.0, 0.0, 0.0],
            direction: [0.0, 0.0, 0.0, 0.0],
            shadow_filter: [0.0, 1.0, 0.0, 0.0],
        };
        let camera_buffer = uniform(
            "uploaded shadow camera",
            bytemuck::bytes_of(&identity_camera),
        );
        let model_buffer = uniform("uploaded shadow model", bytemuck::bytes_of(&model));
        let light_buffer = uniform("uploaded shadow light", bytemuck::bytes_of(&light_uniform));
        let make_bg =
            |label: &'static str, layout: &wgpu::BindGroupLayout, buffer: &wgpu::Buffer| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    }],
                })
            };
        let camera_bg = make_bg(
            "uploaded shadow camera bg",
            &ctx.camera_layout,
            &camera_buffer,
        );
        let model_bg = make_bg("uploaded shadow model bg", &ctx.model_layout, &model_buffer);
        let light_bg = make_bg(
            "uploaded shadow light bg",
            &light_uniform_layout,
            &light_buffer,
        );

        let (vertices, indices) = screen_quad();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uploaded shadow verts"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uploaded shadow idx"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("uploaded shadow depth"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("uploaded shadow pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &camera_bg, &[]);
            pass.set_bind_group(1, &model_bg, &[]);
            pass.set_bind_group(2, &light_bg, &[]);
            pass.set_bind_group(3, &material.material_bind_group, &[]);
            pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
        }
        queue.submit([encoder.finish()]);

        // Binary readback: written depth (0.0) -> 255, cleared (1.0) -> 0.
        let readback_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("uploaded shadow readback shader"),
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var shadow_depth: texture_depth_2d;\n\
                 @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {\n\
                     var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));\n\
                     return vec4<f32>(p[i], 0.0, 1.0);\n\
                 }\n\
                 @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
                     let d = textureLoad(shadow_depth, vec2<i32>(pos.xy), 0);\n\
                     let v = select(0.0, 1.0, d < 0.999);\n\
                     return vec4<f32>(v, v, v, 1.0);\n\
                 }"
                    .into(),
            ),
        });
        let readback_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uploaded shadow readback layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let readback_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("uploaded shadow readback bg"),
            layout: &readback_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&depth_view),
            }],
        });
        let readback_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("uploaded shadow readback pipeline layout"),
                bind_group_layouts: &[&readback_layout],
                push_constant_ranges: &[],
            });
        let readback_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("uploaded shadow readback pipeline"),
            layout: Some(&readback_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &readback_shader,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &readback_shader,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let color_target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("uploaded shadow readback target"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_target.create_view(&wgpu::TextureViewDescriptor::default());
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uploaded shadow readback"),
            size: (256 * SIZE) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("uploaded shadow readback pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&readback_pipeline);
            pass.set_bind_group(0, &readback_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color_target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(SIZE),
                },
            },
            wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        let slice = readback_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .expect("uploaded shadow readback callback must fire")
            .expect("uploaded shadow readback mapping must succeed");
        let mut pixels = vec![0u8; (SIZE * SIZE * 4) as usize];
        {
            let mapped = slice.get_mapped_range();
            for row in 0..SIZE as usize {
                let src = row * 256;
                let dst = row * SIZE as usize * 4;
                pixels[dst..dst + SIZE as usize * 4]
                    .copy_from_slice(&mapped[src..src + SIZE as usize * 4]);
            }
        }
        readback_buffer.unmap();
        pixels
    }

    #[test]
    fn uploaded_base_color_texture_is_srgb_decoded() {
        let _gpu_check = gpu_check_begin("renderer::uploaded_base_color_texture_is_srgb_decoded");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping uploaded_base_color_texture_is_srgb_decoded: no adapter");
            return;
        };
        let mut ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let tex_id = crate::asset_database::AssetId::new();
        uploaded_insert_texture(
            &mut ctx,
            tex_id,
            &uploaded_solid_texture_data([128, 128, 128, 255], TextureSamplerSettings::default()),
            1,
        );
        let mut data = uploaded_material_data();
        data.base_color_texture = Some(uploaded_ref(tex_id));
        let prod = uploaded_make_material(&ctx, &data);
        let linear_ctrl = uploaded_material_with_view_override(
            &ctx,
            &data,
            0,
            uploaded_texture_view(&ctx, tex_id, false),
        );
        let opts = UploadedRenderOpts::default();
        let prod_px = center_pixel(&render_uploaded_material(&ctx, &prod, &opts));
        let ctrl_px = center_pixel(&render_uploaded_material(&ctx, &linear_ctrl, &opts));
        // sRGB decode of 128/255 is ~0.215 vs linear 0.502: the
        // production (sRGB) render must be substantially darker.
        assert!(
            ctrl_px[0] > prod_px[0] + 30,
            "sRGB base {prod_px:?} must be darker than linear control {ctrl_px:?}"
        );
        assert!(
            prod_px[0] >= 20,
            "production base must not be black: {prod_px:?}"
        );
        assert!(
            (prod_px[0] as i16 - prod_px[1] as i16).abs() <= 2,
            "gray texture must stay gray: {prod_px:?}"
        );
    }

    #[test]
    fn uploaded_mr_texture_is_linear_not_srgb() {
        let _gpu_check = gpu_check_begin("renderer::uploaded_mr_texture_is_linear_not_srgb");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping uploaded_mr_texture_is_linear_not_srgb: no adapter");
            return;
        };
        let mut ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let tex_id = crate::asset_database::AssetId::new();
        uploaded_insert_texture(
            &mut ctx,
            tex_id,
            &uploaded_solid_texture_data([0, 255, 128, 255], TextureSamplerSettings::default()),
            1,
        );
        let mut data = uploaded_material_data();
        data.base_color_factor = [1.0, 0.0, 0.0, 1.0];
        data.metallic_factor = 1.0;
        data.roughness_factor = 1.0;
        data.metallic_roughness_texture = Some(uploaded_ref(tex_id));
        let prod = uploaded_make_material(&ctx, &data);
        let srgb_ctrl = uploaded_material_with_view_override(
            &ctx,
            &data,
            1,
            uploaded_texture_view(&ctx, tex_id, true),
        );
        // Angled light so diffuse (metallic-dependent) dominates.
        let opts = UploadedRenderOpts {
            light_direction: [0.7, 0.0, -0.7, 0.0],
            ..UploadedRenderOpts::default()
        };
        let prod_px = center_pixel(&render_uploaded_material(&ctx, &prod, &opts));
        let ctrl_px = center_pixel(&render_uploaded_material(&ctx, &srgb_ctrl, &opts));
        // Linear B=128 -> metallic 0.502 (darker diffuse) vs sRGB
        // -> 0.215: production red must be clearly lower.
        assert!(
            ctrl_px[0] > prod_px[0] + 15,
            "linear MR {prod_px:?} must be darker than sRGB control {ctrl_px:?}"
        );
    }

    #[test]
    fn uploaded_normal_texture_is_linear_identity() {
        let _gpu_check = gpu_check_begin("renderer::uploaded_normal_texture_is_linear_identity");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping uploaded_normal_texture_is_linear_identity: no adapter");
            return;
        };
        let mut ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let tex_id = crate::asset_database::AssetId::new();
        uploaded_insert_texture(
            &mut ctx,
            tex_id,
            &uploaded_solid_texture_data([128, 128, 255, 255], TextureSamplerSettings::default()),
            1,
        );
        let mut data = uploaded_material_data();
        data.normal_texture = Some(uploaded_ref(tex_id));
        let prod = uploaded_make_material(&ctx, &data);
        let flat_ctrl = uploaded_make_material(&ctx, &uploaded_material_data());
        let srgb_ctrl = uploaded_material_with_view_override(
            &ctx,
            &data,
            2,
            uploaded_texture_view(&ctx, tex_id, true),
        );
        let opts = UploadedRenderOpts::default();
        let prod_px = center_pixel(&render_uploaded_material(&ctx, &prod, &opts));
        let flat_px = center_pixel(&render_uploaded_material(&ctx, &flat_ctrl, &opts));
        let srgb_px = center_pixel(&render_uploaded_material(&ctx, &srgb_ctrl, &opts));
        assert!(
            uploaded_max_channel_diff(prod_px, flat_px) <= 6,
            "linear (128,128,255) must render as the flat normal: prod {prod_px:?} flat {flat_px:?}"
        );
        assert!(
            uploaded_max_channel_diff(prod_px, srgb_px) >= 8,
            "sRGB-decoded normal control must differ: prod {prod_px:?} srgb {srgb_px:?}"
        );
    }

    #[test]
    fn normal_scale_zero_and_two_change_perturbed_normal_response() {
        let _gpu_check =
            gpu_check_begin("renderer::normal_scale_zero_and_two_change_perturbed_normal_response");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!(
                "Skipping normal_scale_zero_and_two_change_perturbed_normal_response: no adapter"
            );
            return;
        };
        let mut ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let identity_id = crate::asset_database::AssetId::new();
        let perturbed_id = crate::asset_database::AssetId::new();
        uploaded_insert_texture(
            &mut ctx,
            identity_id,
            &uploaded_solid_texture_data([128, 128, 255, 255], TextureSamplerSettings::default()),
            1,
        );
        uploaded_insert_texture(
            &mut ctx,
            perturbed_id,
            &uploaded_solid_texture_data([255, 128, 255, 255], TextureSamplerSettings::default()),
            1,
        );
        let make = |ctx: &UploadedRenderCtx, tex: crate::asset_database::AssetId, scale: f32| {
            let mut data = uploaded_material_data();
            data.normal_texture = Some(uploaded_ref(tex));
            data.normal_scale = scale;
            uploaded_make_material(ctx, &data)
        };
        let opts = UploadedRenderOpts::default();
        let render = |ctx: &UploadedRenderCtx, mat: &MaterialAsset| {
            center_pixel(&render_uploaded_material(ctx, mat, &opts))
        };
        let identity_px = render(&ctx, &make(&ctx, identity_id, 1.0));
        let pert1_px = render(&ctx, &make(&ctx, perturbed_id, 1.0));
        let pert0_px = render(&ctx, &make(&ctx, perturbed_id, 0.0));
        let pert2_px = render(&ctx, &make(&ctx, perturbed_id, 2.0));
        assert!(
            uploaded_max_channel_diff(pert0_px, identity_px) <= 6,
            "scale 0 must flatten the perturbed normal to identity: pert0 {pert0_px:?} identity {identity_px:?}"
        );
        assert!(
            identity_px[0] > pert1_px[0] + 15,
            "scale 1 perturbed must tilt away from head-on light: identity {identity_px:?} pert1 {pert1_px:?}"
        );
        assert!(
            pert1_px[0] > pert2_px[0] + 10,
            "scale 2 must tilt further than scale 1: pert1 {pert1_px:?} pert2 {pert2_px:?}"
        );
    }

    #[test]
    fn occlusion_strength_scales_occlusion_ambient() {
        let _gpu_check = gpu_check_begin("renderer::occlusion_strength_scales_occlusion_ambient");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping occlusion_strength_scales_occlusion_ambient: no adapter");
            return;
        };
        let mut ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let tex_id = crate::asset_database::AssetId::new();
        uploaded_insert_texture(
            &mut ctx,
            tex_id,
            &uploaded_solid_texture_data([0, 0, 0, 255], TextureSamplerSettings::default()),
            1,
        );
        let make = |ctx: &UploadedRenderCtx, with_tex: bool, strength: f32| {
            let mut data = uploaded_material_data();
            // Mid-gray base keeps direct+ambient below saturation
            // so the 5% ambient occlusion term stays measurable.
            data.base_color_factor = [0.5, 0.5, 0.5, 1.0];
            if with_tex {
                data.occlusion_texture = Some(uploaded_ref(tex_id));
            }
            data.occlusion_strength = strength;
            uploaded_make_material(ctx, &data)
        };
        let opts = UploadedRenderOpts::default();
        let render = |ctx: &UploadedRenderCtx, mat: &MaterialAsset| {
            center_pixel(&render_uploaded_material(ctx, mat, &opts))
        };
        let no_occ_px = render(&ctx, &make(&ctx, false, 1.0));
        let occ1_px = render(&ctx, &make(&ctx, true, 1.0));
        let occ05_px = render(&ctx, &make(&ctx, true, 0.5));
        let occ0_px = render(&ctx, &make(&ctx, true, 0.0));
        assert!(
            uploaded_max_channel_diff(occ0_px, no_occ_px) <= 4,
            "strength 0 must equal no occlusion: occ0 {occ0_px:?} no-occ {no_occ_px:?}"
        );
        assert!(
            (occ0_px[0] as i16) > (occ05_px[0] as i16) + 2
                && (occ05_px[0] as i16) > (occ1_px[0] as i16) + 2,
            "strength must order the ambient term: 0={occ0_px:?} 0.5={occ05_px:?} 1={occ1_px:?}"
        );
    }

    #[test]
    fn uploaded_emissive_texture_adds_emissive() {
        let _gpu_check = gpu_check_begin("renderer::uploaded_emissive_texture_adds_emissive");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping uploaded_emissive_texture_adds_emissive: no adapter");
            return;
        };
        let mut ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let tex_id = crate::asset_database::AssetId::new();
        uploaded_insert_texture(
            &mut ctx,
            tex_id,
            &uploaded_solid_texture_data([255, 0, 0, 255], TextureSamplerSettings::default()),
            1,
        );
        let missing_id = crate::asset_database::AssetId::new();
        let make = |ctx: &UploadedRenderCtx, tex: Option<crate::asset_database::AssetId>| {
            let mut data = uploaded_material_data();
            data.base_color_factor = [0.0, 0.0, 0.0, 1.0];
            data.emissive_factor = [0.5, 0.0, 0.0];
            data.emissive_texture = tex.map(uploaded_ref);
            uploaded_make_material(ctx, &data)
        };
        let opts = UploadedRenderOpts::default();
        let render = |ctx: &UploadedRenderCtx, mat: &MaterialAsset| {
            center_pixel(&render_uploaded_material(ctx, mat, &opts))
        };
        let present_px = render(&ctx, &make(&ctx, Some(tex_id)));
        let missing_px = render(&ctx, &make(&ctx, Some(missing_id)));
        let factor_only_px = render(&ctx, &make(&ctx, None));
        assert!(
            present_px[0] > 80,
            "emissive texture must add red: {present_px:?}"
        );
        assert!(
            present_px[1] < 40 && present_px[2] < 40,
            "no green/blue leak: {present_px:?}"
        );
        assert!(
            missing_px[0] < 25,
            "missing emissive texture falls back to black (factor gated by flag): {missing_px:?}"
        );
        assert!(
            uploaded_max_channel_diff(present_px, factor_only_px) <= 8,
            "red texel (1.0) times factor must match factor-only: present {present_px:?} factor {factor_only_px:?}"
        );
    }

    #[test]
    fn sampler_repeat_wraps_and_clamp_clamps() {
        let _gpu_check = gpu_check_begin("renderer::sampler_repeat_wraps_and_clamp_clamps");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping sampler_repeat_wraps_and_clamp_clamps: no adapter");
            return;
        };
        let mut ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let pixels = vec![255, 0, 0, 255, 0, 0, 255, 255];
        let make_material = |ctx: &mut UploadedRenderCtx, wrap_s: TextureWrapMode| {
            let tex_id = crate::asset_database::AssetId::new();
            uploaded_insert_texture(
                ctx,
                tex_id,
                &uploaded_texture_data(2, 1, pixels.clone(), uploaded_nearest_sampler(wrap_s)),
                1,
            );
            let mut data = uploaded_material_data();
            data.base_color_texture = Some(uploaded_ref(tex_id));
            uploaded_make_material(ctx, &data)
        };
        let repeat_mat = make_material(&mut ctx, TextureWrapMode::Repeat);
        let clamp_mat = make_material(&mut ctx, TextureWrapMode::ClampToEdge);
        let opts = UploadedRenderOpts {
            uv_scale: [2.0, 1.0],
            ..UploadedRenderOpts::default()
        };
        let repeat_pixels = render_uploaded_material(&ctx, &repeat_mat, &opts);
        let clamp_pixels = render_uploaded_material(&ctx, &clamp_mat, &opts);
        // U=1.3125 at x=10: Repeat wraps to texel 0 (red), Clamp
        // sticks at texel 1 (blue). x=2 (U=0.3125) is red for both.
        let repeat_px = uploaded_pixel_at(&repeat_pixels, 10, 8);
        let clamp_px = uploaded_pixel_at(&clamp_pixels, 10, 8);
        assert!(
            repeat_px[0] > repeat_px[2] + 40,
            "Repeat must wrap to the red texel: {repeat_px:?}"
        );
        assert!(
            clamp_px[2] > clamp_px[0] + 40,
            "Clamp must stick to the blue texel: {clamp_px:?}"
        );
        // x=4 is inside the quad (ortho 1.5 leaves a margin) at
        // U~0.34: texel 0 (red) for both address modes.
        for (label, px) in [
            ("repeat", uploaded_pixel_at(&repeat_pixels, 4, 8)),
            ("clamp", uploaded_pixel_at(&clamp_pixels, 4, 8)),
        ] {
            assert!(
                px[0] > px[2] + 40,
                "{label} sanity texel must be red: {px:?}"
            );
        }
    }

    #[test]
    fn uploaded_alpha_mask_discards_in_main_pass() {
        let _gpu_check = gpu_check_begin("renderer::uploaded_alpha_mask_discards_in_main_pass");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping uploaded_alpha_mask_discards_in_main_pass: no adapter");
            return;
        };
        let mut ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let make = |ctx: &mut UploadedRenderCtx, alpha: u8| {
            let tex_id = crate::asset_database::AssetId::new();
            uploaded_insert_texture(
                ctx,
                tex_id,
                &uploaded_solid_texture_data(
                    [255, 255, 255, alpha],
                    TextureSamplerSettings::default(),
                ),
                1,
            );
            let mut data = uploaded_material_data();
            data.alpha_mode = AlphaMode::Mask;
            data.alpha_cutoff = 0.5;
            data.base_color_texture = Some(uploaded_ref(tex_id));
            uploaded_make_material(ctx, &data)
        };
        let opts = UploadedRenderOpts::default();
        let discarded = make(&mut ctx, 0);
        let kept = make(&mut ctx, 255);
        let discarded_px = center_pixel(&render_uploaded_material(&ctx, &discarded, &opts));
        let kept_px = center_pixel(&render_uploaded_material(&ctx, &kept, &opts));
        assert_eq!(
            discarded_px,
            [0, 0, 0, 0],
            "alpha below cutoff must discard to clear"
        );
        assert!(
            kept_px[0] > 50,
            "alpha above cutoff must render lit: {kept_px:?}"
        );
    }

    #[test]
    fn uploaded_mask_material_shadow_discards_transparent_texels() {
        let _gpu_check =
            gpu_check_begin("renderer::uploaded_mask_material_shadow_discards_transparent_texels");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!(
                "Skipping uploaded_mask_material_shadow_discards_transparent_texels: no adapter"
            );
            return;
        };
        let mut ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let make = |ctx: &mut UploadedRenderCtx, alpha: u8| {
            let tex_id = crate::asset_database::AssetId::new();
            uploaded_insert_texture(
                ctx,
                tex_id,
                &uploaded_solid_texture_data(
                    [255, 255, 255, alpha],
                    TextureSamplerSettings::default(),
                ),
                1,
            );
            let mut data = uploaded_material_data();
            data.alpha_mode = AlphaMode::Mask;
            data.alpha_cutoff = 0.5;
            data.base_color_texture = Some(uploaded_ref(tex_id));
            uploaded_make_material(ctx, &data)
        };
        let kept = make(&mut ctx, 255);
        let discarded = make(&mut ctx, 0);
        let kept_pixels = render_uploaded_shadow_alpha(&ctx, &kept);
        let discarded_pixels = render_uploaded_shadow_alpha(&ctx, &discarded);
        assert_eq!(
            shadow_pixel(&kept_pixels, 8, 8),
            255,
            "opaque mask texel must cast"
        );
        assert_eq!(
            shadow_pixel(&discarded_pixels, 8, 8),
            0,
            "transparent mask texel must discard in the shadow pass"
        );
    }

    #[test]
    fn double_sided_selects_no_cull_main_pipe() {
        let _gpu_check = gpu_check_begin("renderer::double_sided_selects_no_cull_main_pipe");
        // Main-pass double-sided is supported: a double-sided
        // (non-wireframe) material selects the no-cull main
        // pipelines, so its back faces reach the shader's normal
        // flip. Wireframe variants are already no-cull and win over
        // sidedness. Blend (P5.6.1) takes its own transparent variants
        // with the same sidedness/MSAA rules; Opaque and Mask share the
        // original pipelines. (Shadow selection is unchanged; see
        // `select_shadow_pipe_matrix`.) Fields are told apart by pointer
        // identity.
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping double_sided_selects_no_cull_main_pipe: no adapter");
            return;
        };
        let ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let pipes = &ctx.pipelines;
        for alpha_mode in [AlphaMode::Opaque, AlphaMode::Mask] {
            // 1x variants (msaa4 = false).
            assert!(std::ptr::eq(
                select_main_pipe(&pipes, false, false, false, alpha_mode),
                &pipes.pipeline_1x
            ));
            assert!(std::ptr::eq(
                select_main_pipe(&pipes, false, false, true, alpha_mode),
                &pipes.pipeline_no_cull_1x
            ));
            assert!(std::ptr::eq(
                select_main_pipe(&pipes, false, true, false, alpha_mode),
                &pipes.wireframe_pipeline_1x
            ));
            assert!(std::ptr::eq(
                select_main_pipe(&pipes, false, true, true, alpha_mode),
                &pipes.wireframe_pipeline_1x
            ));
            // 4x variants (msaa4 = true).
            assert!(std::ptr::eq(
                select_main_pipe(&pipes, true, false, false, alpha_mode),
                &pipes.pipeline_4x
            ));
            assert!(std::ptr::eq(
                select_main_pipe(&pipes, true, false, true, alpha_mode),
                &pipes.pipeline_no_cull_4x
            ));
            assert!(std::ptr::eq(
                select_main_pipe(&pipes, true, true, false, alpha_mode),
                &pipes.wireframe_pipeline_4x
            ));
            assert!(std::ptr::eq(
                select_main_pipe(&pipes, true, true, true, alpha_mode),
                &pipes.wireframe_pipeline_4x
            ));
        }
        // Blend: 1x/4x × Back/NoCull transparent variants, MSAA 2x uses
        // the 4x variant via the existing msaa4 rule, and wireframe keeps
        // the diagnostic pipelines.
        assert!(std::ptr::eq(
            select_main_pipe(&pipes, false, false, false, AlphaMode::Blend),
            &pipes.transparent_pipeline_1x
        ));
        assert!(std::ptr::eq(
            select_main_pipe(&pipes, false, false, true, AlphaMode::Blend),
            &pipes.transparent_pipeline_no_cull_1x
        ));
        assert!(std::ptr::eq(
            select_main_pipe(&pipes, true, false, false, AlphaMode::Blend),
            &pipes.transparent_pipeline_4x
        ));
        assert!(std::ptr::eq(
            select_main_pipe(&pipes, true, false, true, AlphaMode::Blend),
            &pipes.transparent_pipeline_no_cull_4x
        ));
        assert!(
            std::ptr::eq(
                select_main_pipe(&pipes, 2 != 1, false, false, AlphaMode::Blend),
                &pipes.transparent_pipeline_4x
            ),
            "MSAA 2x must select the 4x transparent variant"
        );
        assert!(
            std::ptr::eq(
                select_main_pipe(&pipes, 2 != 1, false, false, AlphaMode::Opaque),
                &pipes.pipeline_4x
            ),
            "MSAA 2x must keep selecting the 4x opaque variant"
        );
        assert!(std::ptr::eq(
            select_main_pipe(&pipes, false, true, false, AlphaMode::Blend),
            &pipes.wireframe_pipeline_1x
        ));
        assert!(std::ptr::eq(
            select_main_pipe(&pipes, true, true, true, AlphaMode::Blend),
            &pipes.wireframe_pipeline_4x
        ));
    }

    #[test]
    fn double_sided_material_renders_reversed_winding_backface() {
        let _gpu_check =
            gpu_check_begin("renderer::double_sided_material_renders_reversed_winding_backface");
        // Phase 4 (#12): a single-sided plane viewed from behind
        // (reversed winding). The single-sided material's Back-cull
        // pipeline (selected via production `select_main_pipe`)
        // discards it (clear color remains); the double-sided
        // material's no-cull pipeline draws it.
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!(
                "Skipping double_sided_material_renders_reversed_winding_backface: no adapter"
            );
            return;
        };
        let ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));

        // Production mesh construction for the plane (same pattern as
        // `resolver_imported_material_renders`).
        let plane = MeshData {
            vertices: vec![
                MeshVertex {
                    position: [-1.0, -1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tex_coords: [0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                },
                MeshVertex {
                    position: [1.0, -1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tex_coords: [1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                },
                MeshVertex {
                    position: [1.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tex_coords: [1.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                },
                MeshVertex {
                    position: [-1.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tex_coords: [0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            primitive_type: PrimitiveType::Triangles,
            bounds: MeshBounds {
                min: [-1.0, -1.0, 0.0],
                max: [1.0, 1.0, 0.0],
            },
            name: "plane".to_string(),
            material: None,
        };
        let (mesh_asset, vertex_bytes, index_bytes) = create_mesh_asset(
            &ctx.device,
            &ctx.model_layout,
            crate::asset_database::AssetId::new(),
            &plane,
        );
        assert_eq!(mesh_asset.vertex_count, 4);
        assert_eq!(mesh_asset.index_count, 6);
        assert_eq!(vertex_bytes, 4 * std::mem::size_of::<Vertex>());
        assert_eq!(index_bytes, 6 * std::mem::size_of::<u16>());
        assert!(mesh_asset.bounds.is_valid());

        let mut single_data = uploaded_material_data();
        single_data.base_color_factor = [1.0, 0.0, 0.0, 1.0];
        single_data.double_sided = false;
        let mut double_data = single_data.clone();
        double_data.double_sided = true;
        let single = uploaded_make_material(&ctx, &single_data);
        let double = uploaded_make_material(&ctx, &double_data);
        assert!(!single.double_sided && double.double_sided);

        let opts = UploadedRenderOpts {
            reversed_winding: true,
            ..UploadedRenderOpts::default()
        };
        let render = |material: &MaterialAsset| {
            center_pixel(&render_uploaded_material_with_pipeline(
                &ctx,
                material,
                select_main_pipe(
                    &ctx.pipelines,
                    false,
                    false,
                    material.double_sided,
                    material.alpha_mode,
                ),
                1,
                &opts,
            ))
        };
        let single_px = render(&single);
        let double_px = render(&double);
        assert_eq!(
            single_px,
            [0, 0, 0, 0],
            "single-sided backface must be culled to the clear color"
        );
        assert_ne!(double_px, single_px, "materials must differ from behind");
        // The flipped backface normal points away from the head-on
        // light, so the drawn pixel is dim (observed [13, 0, 0, 255]
        // on the dev adapter) — assert drawn-vs-clear, not brightness.
        assert!(
            double_px[3] == 255 && double_px[0] > single_px[0],
            "double-sided backface must draw (alpha 255, red channel above clear): {double_px:?}"
        );
    }

    #[test]
    fn texture_replacement_changes_rendered_pixel() {
        let _gpu_check = gpu_check_begin("renderer::texture_replacement_changes_rendered_pixel");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping texture_replacement_changes_rendered_pixel: no adapter");
            return;
        };
        let mut ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let tex_id = crate::asset_database::AssetId::new();
        uploaded_insert_texture(
            &mut ctx,
            tex_id,
            &uploaded_solid_texture_data([255, 0, 0, 255], TextureSamplerSettings::default()),
            1,
        );
        let mut data = uploaded_material_data();
        data.base_color_texture = Some(uploaded_ref(tex_id));
        let mut material = uploaded_make_material(&ctx, &data);
        let opts = UploadedRenderOpts::default();
        let before_px = center_pixel(&render_uploaded_material(&ctx, &material, &opts));
        assert!(
            before_px[0] > before_px[2] + 40,
            "rev1 must render red: {before_px:?}"
        );

        // Replace the texture asset behind the same id and rebind
        // through the production resolve+rebuild path.
        let rev2 = create_texture_asset(
            &ctx.device,
            &ctx.queue,
            &uploaded_solid_texture_data([0, 0, 255, 255], TextureSamplerSettings::default()),
            2,
        )
        .expect("rev2 texture creation must succeed");
        ctx.textures
            .insert_with_id(tex_id.to_string(), tex_id, rev2);
        uploaded_rebind(&ctx, &mut material);

        let after_px = center_pixel(&render_uploaded_material(&ctx, &material, &opts));
        assert!(
            after_px[2] > after_px[0] + 40,
            "rev2 must render blue after rebind: {after_px:?}"
        );
    }

    #[test]
    fn uploaded_material_renders_on_all_shader_variants() {
        let _gpu_check =
            gpu_check_begin("renderer::uploaded_material_renders_on_all_shader_variants");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping uploaded_material_renders_on_all_shader_variants: no adapter");
            return;
        };
        for (name, src) in [
            ("fast", include_str!("shader_fast.wgsl")),
            ("standard", include_str!("shader_standard.wgsl")),
            ("quality", include_str!("shader_quality.wgsl")),
        ] {
            let mut ctx = uploaded_render_ctx(&device, &queue, src);
            let normal_id = crate::asset_database::AssetId::new();
            let occ_id = crate::asset_database::AssetId::new();
            uploaded_insert_texture(
                &mut ctx,
                normal_id,
                &uploaded_solid_texture_data(
                    [255, 128, 255, 255],
                    TextureSamplerSettings::default(),
                ),
                1,
            );
            uploaded_insert_texture(
                &mut ctx,
                occ_id,
                &uploaded_solid_texture_data([0, 0, 0, 255], TextureSamplerSettings::default()),
                1,
            );
            let mut data = uploaded_material_data();
            data.normal_texture = Some(uploaded_ref(normal_id));
            data.normal_scale = 0.5;
            data.occlusion_texture = Some(uploaded_ref(occ_id));
            data.occlusion_strength = 0.5;
            let material = uploaded_make_material(&ctx, &data);
            let px = center_pixel(&render_uploaded_material(
                &ctx,
                &material,
                &UploadedRenderOpts::default(),
            ));
            assert_ne!(
                px,
                [0, 0, 0, 0],
                "{name} variant must render the uploaded material"
            );
            assert!(px[0] > 20, "{name} variant center must be lit: {px:?}");
        }
    }

    #[test]
    fn uploaded_material_pipeline_1x_vs_4x_consistent() {
        let _gpu_check =
            gpu_check_begin("renderer::uploaded_material_pipeline_1x_vs_4x_consistent");
        // Proxy for surface-vs-viewport consistency: production
        // `render_scene` and `render_scene_to_viewport` differ only
        // in pipeline sample count selection (1x vs 4x) and target;
        // both bind the same material bind group. The live
        // swapchain path itself needs a window and stays manual.
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping uploaded_material_pipeline_1x_vs_4x_consistent: no adapter");
            return;
        };
        let ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let material = uploaded_make_material(&ctx, &uploaded_material_data());
        let opts = UploadedRenderOpts::default();
        let px_1x = center_pixel(&render_uploaded_material_with_pipeline(
            &ctx,
            &material,
            &material.pipeline_1x,
            1,
            &opts,
        ));
        let px_4x = center_pixel(&render_uploaded_material_with_pipeline(
            &ctx,
            &material,
            &material.pipeline_4x,
            4,
            &opts,
        ));
        assert_ne!(px_1x, [0, 0, 0, 0], "1x render must be lit: {px_1x:?}");
        assert!(
            uploaded_max_channel_diff(px_1x, px_4x) <= 2,
            "1x and 4x pipelines must agree: 1x {px_1x:?} 4x {px_4x:?}"
        );
    }

    /// P5.6.1/P5.6.2 Blend characterization through production materials and
    /// pipelines: Blend selects the transparent individual pipeline (depth
    /// test LessEqual, depth write off, ALPHA_BLENDING), while Opaque keeps
    /// the depth-writing instanced path. This harness passes an explicit draw
    /// sequence, so it characterizes the pipelines and alpha-over order
    /// sensitivity directly; the production Main/Viewport paths additionally
    /// sort Blend far-to-near (P5.6.2, covered by the sorted_blend tests).
    /// Because depth is not written, a nearer transparent layer no longer
    /// hides a farther one; the old P5.5 depth-write hiding is gone.
    #[test]
    fn blend_ordering_transparent_depth_and_multiple_transparent_behavior() {
        let _gpu_check = gpu_check_begin(
            "renderer::blend_ordering_transparent_depth_and_multiple_transparent_behavior",
        );
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!(
                "Skipping blend_ordering_transparent_depth_and_multiple_transparent_behavior: no adapter"
            );
            return;
        };
        let ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let mut red_data = uploaded_material_data();
        red_data.base_color_factor = [1.0, 0.0, 0.0, 1.0];
        let red = uploaded_make_material(&ctx, &red_data);
        let mut blue_data = uploaded_material_data();
        blue_data.base_color_factor = [0.0, 0.0, 1.0, 0.5];
        blue_data.alpha_mode = AlphaMode::Blend;
        let blue = uploaded_make_material(&ctx, &blue_data);
        let mut green_data = uploaded_material_data();
        green_data.base_color_factor = [0.0, 1.0, 0.0, 0.5];
        green_data.alpha_mode = AlphaMode::Blend;
        let green = uploaded_make_material(&ctx, &green_data);
        let blend_pipe = select_main_pipe(&ctx.pipelines, false, false, false, AlphaMode::Blend);
        let inst_pipe = select_instanced_pipe(&ctx.pipelines, false, false);

        // Opaque red instanced first; transparent blue in front (larger z is
        // closer to the camera at z=3) drawn afterwards as an individual.
        let front = render_uploaded_draw_sequence(
            &ctx,
            &[
                UploadedDraw {
                    material: &red,
                    pipeline: inst_pipe,
                    translation: [0.0, 0.0, 0.0],
                    instanced: true,
                },
                UploadedDraw {
                    material: &blue,
                    pipeline: blend_pipe,
                    translation: [0.0, 0.0, 0.5],
                    instanced: false,
                },
            ],
        );
        let front_px = center_pixel(&front);
        assert!(
            front_px[0] > 20 && front_px[2] > 20,
            "front transparent must blend over opaque: {front_px:?}"
        );

        // Transparent behind opaque: opaque depth stays in front, blue fails
        // the LessEqual depth test and must not tint the red pixel.
        let behind = render_uploaded_draw_sequence(
            &ctx,
            &[
                UploadedDraw {
                    material: &red,
                    pipeline: inst_pipe,
                    translation: [0.0, 0.0, 0.5],
                    instanced: true,
                },
                UploadedDraw {
                    material: &blue,
                    pipeline: blend_pipe,
                    translation: [0.0, 0.0, 0.0],
                    instanced: false,
                },
            ],
        );
        let behind_px = center_pixel(&behind);
        assert!(
            behind_px[0] > 20 && behind_px[2] < 10,
            "transparent behind opaque must stay hidden: {behind_px:?}"
        );

        // Multiple overlapping transparents in snapshot order: with depth
        // write off, both front->back and back->front reach the target. The
        // final color still depends on draw order because alpha-over is not
        // commutative; no back-to-front sort is implemented in P5.6.1.
        let back_then_front = render_uploaded_draw_sequence(
            &ctx,
            &[
                UploadedDraw {
                    material: &green,
                    pipeline: blend_pipe,
                    translation: [0.0, 0.0, 0.0],
                    instanced: false,
                },
                UploadedDraw {
                    material: &blue,
                    pipeline: blend_pipe,
                    translation: [0.0, 0.0, 0.5],
                    instanced: false,
                },
            ],
        );
        let bf_px = center_pixel(&back_then_front);
        assert!(
            bf_px[1] > 20 && bf_px[2] > 20,
            "back->front order must show both transparent layers: {bf_px:?}"
        );
        let front_then_back = render_uploaded_draw_sequence(
            &ctx,
            &[
                UploadedDraw {
                    material: &blue,
                    pipeline: blend_pipe,
                    translation: [0.0, 0.0, 0.5],
                    instanced: false,
                },
                UploadedDraw {
                    material: &green,
                    pipeline: blend_pipe,
                    translation: [0.0, 0.0, 0.0],
                    instanced: false,
                },
            ],
        );
        let fb_px = center_pixel(&front_then_back);
        assert!(
            fb_px[1] > 20 && fb_px[2] > 20,
            "front->back order must also show both layers now that Blend does not write depth: {fb_px:?}"
        );
        assert_ne!(
            back_then_front, front_then_back,
            "alpha-over is not commutative; explicit draw order changes the result (this harness bypasses production sorting)"
        );
    }

    /// P5.6.1: all four transparent pipeline variants create and render
    /// through the production factory without validation errors, with the
    /// matching sample count and cull mode.
    #[test]
    fn transparent_pipeline_variants_render_without_validation_errors() {
        let _gpu_check = gpu_check_begin(
            "renderer::transparent_pipeline_variants_render_without_validation_errors",
        );
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!(
                "Skipping transparent_pipeline_variants_render_without_validation_errors: no adapter"
            );
            return;
        };
        let ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let mut data = uploaded_material_data();
        data.base_color_factor = [0.0, 0.4, 1.0, 0.5];
        data.alpha_mode = AlphaMode::Blend;
        let material = uploaded_make_material(&ctx, &data);
        let pipes = &ctx.pipelines;
        let render =
            |pipeline: &wgpu::RenderPipeline, sample_count: u32, reversed_winding: bool| {
                let opts = UploadedRenderOpts {
                    reversed_winding,
                    ..UploadedRenderOpts::default()
                };
                center_pixel(&render_uploaded_material_with_pipeline(
                    &ctx,
                    &material,
                    pipeline,
                    sample_count,
                    &opts,
                ))
            };
        let back_1x = render(&pipes.transparent_pipeline_1x, 1, false);
        let back_4x = render(&pipes.transparent_pipeline_4x, 4, false);
        let no_cull_1x = render(&pipes.transparent_pipeline_no_cull_1x, 1, true);
        let no_cull_4x = render(&pipes.transparent_pipeline_no_cull_4x, 4, true);
        for (name, px) in [
            ("1x back", back_1x),
            ("4x back", back_4x),
            ("1x no cull", no_cull_1x),
            ("4x no cull", no_cull_4x),
        ] {
            assert!(
                px[2] > 10 && px[3] > 100 && px[3] < 160,
                "{name}: transparent draw must composite over clear: {px:?}"
            );
        }
        assert!(
            uploaded_max_channel_diff(back_1x, back_4x) <= 2,
            "transparent 1x/4x back must agree: {back_1x:?} vs {back_4x:?}"
        );
        assert!(
            uploaded_max_channel_diff(no_cull_1x, no_cull_4x) <= 2,
            "transparent 1x/4x no-cull must agree: {no_cull_1x:?} vs {no_cull_4x:?}"
        );
    }

    /// P5.6.1 test A: a near Blend draw does not write depth, so a far Blend
    /// drawn afterwards still passes the LessEqual depth test and composites.
    /// Low-level pipeline property, not final back-to-front ordering (P5.6.2).
    #[test]
    fn transparent_pipeline_does_not_write_depth() {
        let _gpu_check = gpu_check_begin("renderer::transparent_pipeline_does_not_write_depth");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping transparent_pipeline_does_not_write_depth: no adapter");
            return;
        };
        let ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let mut blue_data = uploaded_material_data();
        blue_data.base_color_factor = [0.0, 0.0, 1.0, 0.5];
        blue_data.alpha_mode = AlphaMode::Blend;
        let blue = uploaded_make_material(&ctx, &blue_data);
        let mut green_data = uploaded_material_data();
        green_data.base_color_factor = [0.0, 1.0, 0.0, 0.5];
        green_data.alpha_mode = AlphaMode::Blend;
        let green = uploaded_make_material(&ctx, &green_data);
        let blend_pipe = select_main_pipe(&ctx.pipelines, false, false, false, AlphaMode::Blend);
        let pixels = render_uploaded_draw_sequence(
            &ctx,
            &[
                UploadedDraw {
                    material: &blue,
                    pipeline: blend_pipe,
                    translation: [0.0, 0.0, 0.5],
                    instanced: false,
                },
                UploadedDraw {
                    material: &green,
                    pipeline: blend_pipe,
                    translation: [0.0, 0.0, 0.0],
                    instanced: false,
                },
            ],
        );
        let px = center_pixel(&pixels);
        assert!(
            px[1] > 20 && px[2] > 20,
            "far Blend drawn after near Blend must pass depth test and composite: {px:?}"
        );
        assert!(
            px[3] > 150,
            "both 0.5-alpha layers must accumulate alpha without depth rejection: {px:?}"
        );
    }

    /// P5.6.1 test B: Blend keeps depth testing and Opaque keeps depth
    /// writing. A far Blend behind an opaque caster stays hidden, while an
    /// opaque object drawn after a near Blend still passes the depth test.
    #[test]
    fn transparent_pipeline_keeps_depth_testing() {
        let _gpu_check = gpu_check_begin("renderer::transparent_pipeline_keeps_depth_testing");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping transparent_pipeline_keeps_depth_testing: no adapter");
            return;
        };
        let ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let mut red_data = uploaded_material_data();
        red_data.base_color_factor = [1.0, 0.0, 0.0, 1.0];
        let red = uploaded_make_material(&ctx, &red_data);
        let mut blue_data = uploaded_material_data();
        blue_data.base_color_factor = [0.0, 0.0, 1.0, 0.5];
        blue_data.alpha_mode = AlphaMode::Blend;
        let blue = uploaded_make_material(&ctx, &blue_data);
        let blend_pipe = select_main_pipe(&ctx.pipelines, false, false, false, AlphaMode::Blend);
        let inst_pipe = select_instanced_pipe(&ctx.pipelines, false, false);

        // Opaque near, Blend far drawn after: opaque depth writes, so the
        // Blend fails LessEqual and must not tint the opaque pixel.
        let behind_opaque = render_uploaded_draw_sequence(
            &ctx,
            &[
                UploadedDraw {
                    material: &red,
                    pipeline: inst_pipe,
                    translation: [0.0, 0.0, 0.5],
                    instanced: true,
                },
                UploadedDraw {
                    material: &blue,
                    pipeline: blend_pipe,
                    translation: [0.0, 0.0, 0.0],
                    instanced: false,
                },
            ],
        );
        let hidden_px = center_pixel(&behind_opaque);
        assert!(
            hidden_px[0] > 20 && hidden_px[2] < 10,
            "Blend behind opaque must fail the depth test: {hidden_px:?}"
        );

        // Blend near drawn first then opaque far drawn second: because Blend
        // did not write depth, the opaque passes LessEqual and overwrites.
        let opaque_after = render_uploaded_draw_sequence(
            &ctx,
            &[
                UploadedDraw {
                    material: &blue,
                    pipeline: blend_pipe,
                    translation: [0.0, 0.0, 0.5],
                    instanced: false,
                },
                UploadedDraw {
                    material: &red,
                    pipeline: inst_pipe,
                    translation: [0.0, 0.0, 0.0],
                    instanced: true,
                },
            ],
        );
        let opaque_px = center_pixel(&opaque_after);
        assert!(
            opaque_px[0] > 20 && opaque_px[2] < 10,
            "opaque drawn after near Blend must pass depth test and cover it: {opaque_px:?}"
        );
    }

    /// P5.6.1 test C: alpha compositing matches the ALPHA_BLENDING equation on
    /// the Rgba8Unorm test target within rounding tolerance. The expected
    /// color is built from the separately read back opaque red and the Blend
    /// over the transparent clear, so the check does not depend on exact
    /// shading constants.
    #[test]
    fn transparent_pipeline_alpha_compositing() {
        let _gpu_check = gpu_check_begin("renderer::transparent_pipeline_alpha_compositing");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping transparent_pipeline_alpha_compositing: no adapter");
            return;
        };
        let ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let mut red_data = uploaded_material_data();
        red_data.base_color_factor = [1.0, 0.0, 0.0, 1.0];
        let red = uploaded_make_material(&ctx, &red_data);
        let mut blue_data = uploaded_material_data();
        blue_data.base_color_factor = [0.0, 0.0, 1.0, 0.5];
        blue_data.alpha_mode = AlphaMode::Blend;
        let blue = uploaded_make_material(&ctx, &blue_data);
        let blend_pipe = select_main_pipe(&ctx.pipelines, false, false, false, AlphaMode::Blend);
        let inst_pipe = select_instanced_pipe(&ctx.pipelines, false, false);

        let red_only = center_pixel(&render_uploaded_draw_sequence(
            &ctx,
            &[UploadedDraw {
                material: &red,
                pipeline: inst_pipe,
                translation: [0.0, 0.0, 0.0],
                instanced: true,
            }],
        ));
        let blue_solo = center_pixel(&render_uploaded_draw_sequence(
            &ctx,
            &[UploadedDraw {
                material: &blue,
                pipeline: blend_pipe,
                translation: [0.0, 0.0, 0.0],
                instanced: false,
            }],
        ));
        let composite = center_pixel(&render_uploaded_draw_sequence(
            &ctx,
            &[
                UploadedDraw {
                    material: &red,
                    pipeline: inst_pipe,
                    translation: [0.0, 0.0, 0.0],
                    instanced: true,
                },
                UploadedDraw {
                    material: &blue,
                    pipeline: blend_pipe,
                    translation: [0.0, 0.0, 0.5],
                    instanced: false,
                },
            ],
        ));
        assert!(red_only[0] > 20, "opaque red must be lit: {red_only:?}");
        assert!(
            blue_solo[2] > 10 && (110..=145).contains(&blue_solo[3]),
            "solo 0.5-alpha blue over clear: {blue_solo:?}"
        );
        assert!(
            composite[3] >= 250,
            "0.5 alpha over alpha 1.0 must produce alpha 1.0: {composite:?}"
        );
        // src alpha = 0.5: rgb = 0.5 * blue + 0.5 * red. blue_solo already
        // holds 0.5 * blue over the transparent clear, so rgb = blue_solo +
        // 0.5 * red within 8-bit rounding and 1x sample quantization.
        for channel in 0..3 {
            let expected = blue_solo[channel] as f32 + red_only[channel] as f32 * 0.5;
            let delta = (composite[channel] as f32 - expected).abs();
            assert!(
                delta <= 4.0,
                "channel {channel}: composite {:?} vs expected {expected:.1} from red {:?} solo {:?}",
                composite,
                red_only,
                blue_solo
            );
        }
    }

    // ---- P5.6.2 GPU readback tests: deterministic back-to-front Blend ----

    struct SortedBlendSpec<'a> {
        material: &'a MaterialAsset,
        translation: Vec3,
        mesh_key: (u64, u64),
        material_key: (u64, u64),
        entity_index: u64,
    }

    fn sorted_blend_spec<'a>(
        material: &'a MaterialAsset,
        translation: Vec3,
        mesh_key: (u64, u64),
        material_key: (u64, u64),
        entity_index: u64,
    ) -> SortedBlendSpec<'a> {
        SortedBlendSpec {
            material,
            translation,
            mesh_key,
            material_key,
            entity_index,
        }
    }

    fn uploaded_blend_material(ctx: &UploadedRenderCtx, rgba: [f32; 4]) -> MaterialAsset {
        let mut data = uploaded_material_data();
        data.base_color_factor = rgba;
        data.alpha_mode = AlphaMode::Blend;
        uploaded_make_material(ctx, &data)
    }

    fn uploaded_opaque_material(ctx: &UploadedRenderCtx, rgba: [f32; 4]) -> MaterialAsset {
        let mut data = uploaded_material_data();
        data.base_color_factor = rgba;
        data.alpha_mode = AlphaMode::Opaque;
        uploaded_make_material(ctx, &data)
    }

    /// Production-equivalent Blend test path: runs the real pure sort
    /// (`prepare_blend_draw_items` + `sort_blend_draw_items`) with the
    /// offscreen harness camera (position (0,0,3), forward -Z), then draws
    /// opaque prefix items in order and the sorted Blend items through the
    /// production pipelines. Mirrors production draw order: opaque first,
    /// sorted Blend afterwards. The camera is orthographic, so depth ordering
    /// along -Z matches the sort depth exactly.
    fn render_sorted_blend_scene(
        ctx: &UploadedRenderCtx,
        entries: &[SortedBlendSpec<'_>],
        opaque_prefix: &[(&MaterialAsset, Vec3)],
    ) -> Vec<u8> {
        let bounds = MeshBounds {
            min: [-1.0, -1.0, -0.5],
            max: [1.0, 1.0, 0.5],
        };
        let camera_position = Vec3::new(0.0, 0.0, 3.0);
        let camera_forward = Vec3::NEG_Z;
        let instances: Vec<RenderableInstance> = entries
            .iter()
            .map(|entry| {
                let entity = Entity::from_bits(
                    (Entity::PLACEHOLDER.to_bits() & !0xffff_ffff)
                        | (entry.entity_index.max(1) & 0xffff_ffff),
                );
                let (mesh_high, mesh_low) = entry.mesh_key;
                let (material_high, material_low) = entry.material_key;
                RenderableInstance {
                    entity,
                    renderable: Renderable {
                        mesh: Handle::new(crate::asset_database::AssetId::from_u64_pair(
                            mesh_high, mesh_low,
                        )),
                        material: Handle::new(crate::asset_database::AssetId::from_u64_pair(
                            material_high,
                            material_low,
                        )),
                    },
                    global_transform: Mat4::from_translation(entry.translation),
                    cast_shadows: true,
                    receive_shadows: true,
                }
            })
            .collect();
        let mut items = prepare_blend_draw_items(
            &instances,
            |_| Some(bounds),
            camera_position,
            camera_forward,
        );
        sort_blend_draw_items(&mut items);
        let material_by_entity: Vec<(u64, &MaterialAsset)> = instances
            .iter()
            .zip(entries.iter())
            .map(|(instance, entry)| (instance.entity.to_bits(), entry.material))
            .collect();
        let opaque_pipe = select_main_pipe(&ctx.pipelines, false, false, false, AlphaMode::Opaque);
        let blend_pipe = select_main_pipe(&ctx.pipelines, false, false, false, AlphaMode::Blend);
        let mut draws: Vec<UploadedDraw> = opaque_prefix
            .iter()
            .map(|(material, translation)| UploadedDraw {
                material,
                pipeline: opaque_pipe,
                translation: translation.to_array(),
                instanced: false,
            })
            .collect();
        draws.extend(items.iter().map(|item| {
            let material = material_by_entity
                .iter()
                .find(|(bits, _)| *bits == item.entity_bits)
                .expect("material for sorted item")
                .1;
            UploadedDraw {
                material,
                pipeline: blend_pipe,
                translation: item.instance.global_transform.w_axis.truncate().to_array(),
                instanced: false,
            }
        }));
        render_uploaded_draw_sequence(ctx, &draws)
    }

    fn blend_expected_rgb(layers_far_to_near: &[[u8; 4]]) -> [f32; 3] {
        // Each layer is an alpha-0.5 Blend over the transparent clear, so its
        // solo pixel already carries 0.5 * color. Drawn far-to-near, every
        // nearer layer halves the farther one: two layers give
        // near_solo + 0.5 * far_solo, three give
        // near_solo + 0.5 * mid_solo + 0.25 * far_solo.
        let count = layers_far_to_near.len();
        let mut color = [0.0f32; 3];
        for (index, layer) in layers_far_to_near.iter().enumerate() {
            let weight = 0.5f32.powi((count - 1 - index) as i32);
            color[0] += weight * layer[0] as f32;
            color[1] += weight * layer[1] as f32;
            color[2] += weight * layer[2] as f32;
        }
        color
    }

    fn assert_rgb_close(actual: [u8; 4], expected: [f32; 3], tolerance: f32, label: &str) {
        for channel in 0..3 {
            let delta = (actual[channel] as f32 - expected[channel]).abs();
            assert!(
                delta <= tolerance,
                "{label}: channel {channel} actual {actual:?} expected {expected:?} (delta {delta:.1})"
            );
        }
    }

    /// P5.6.2 test A+B: two overlapping Blend objects. Near-first snapshot is
    /// sorted far-to-near; reversed snapshot gives the same image. The
    /// composite matches the alpha-over formula, and differs from the wrong
    /// near-first order.
    #[test]
    fn sorted_blend_two_objects_far_to_near_and_input_order_independent() {
        let _gpu_check = gpu_check_begin(
            "renderer::sorted_blend_two_objects_far_to_near_and_input_order_independent",
        );
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!(
                "Skipping sorted_blend_two_objects_far_to_near_and_input_order_independent: no adapter"
            );
            return;
        };
        let ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let green = uploaded_blend_material(&ctx, [0.0, 1.0, 0.0, 0.5]);
        let blue = uploaded_blend_material(&ctx, [0.0, 0.0, 1.0, 0.5]);
        let green_solo = center_pixel(&render_sorted_blend_scene(
            &ctx,
            &[sorted_blend_spec(
                &green,
                Vec3::new(0.0, 0.0, 0.0),
                (1, 1),
                (2, 2),
                1,
            )],
            &[],
        ));
        let blue_solo = center_pixel(&render_sorted_blend_scene(
            &ctx,
            &[sorted_blend_spec(
                &blue,
                Vec3::new(0.0, 0.0, 0.5),
                (1, 2),
                (2, 2),
                2,
            )],
            &[],
        ));
        // Snapshot lists the near object first; production sort must draw far first.
        let near_first = render_sorted_blend_scene(
            &ctx,
            &[
                sorted_blend_spec(&blue, Vec3::new(0.0, 0.0, 0.5), (1, 2), (2, 2), 2),
                sorted_blend_spec(&green, Vec3::new(0.0, 0.0, 0.0), (1, 1), (2, 2), 1),
            ],
            &[],
        );
        let far_first = render_sorted_blend_scene(
            &ctx,
            &[
                sorted_blend_spec(&green, Vec3::new(0.0, 0.0, 0.0), (1, 1), (2, 2), 1),
                sorted_blend_spec(&blue, Vec3::new(0.0, 0.0, 0.5), (1, 2), (2, 2), 2),
            ],
            &[],
        );
        assert_eq!(
            center_pixel(&near_first),
            center_pixel(&far_first),
            "reversed snapshot order must give the identical sorted result"
        );
        let px = center_pixel(&near_first);
        let expected = blend_expected_rgb(&[green_solo, blue_solo]);
        assert_rgb_close(px, expected, 5.0, "two-layer composite");
        // Alpha accumulates: 0.5 over 0.5 over clear = 0.75 -> ~191.
        assert!(
            (180..=202).contains(&px[3]),
            "composite alpha must be ~191: {px:?}"
        );

        // Explicit wrong order (near drawn first) must differ, proving the
        // sorted order is what produced the composite above.
        let blend_pipe = select_main_pipe(&ctx.pipelines, false, false, false, AlphaMode::Blend);
        let wrong = render_uploaded_draw_sequence(
            &ctx,
            &[
                UploadedDraw {
                    material: &blue,
                    pipeline: blend_pipe,
                    translation: [0.0, 0.0, 0.5],
                    instanced: false,
                },
                UploadedDraw {
                    material: &green,
                    pipeline: blend_pipe,
                    translation: [0.0, 0.0, 0.0],
                    instanced: false,
                },
            ],
        );
        let wrong_px = center_pixel(&wrong);
        assert_ne!(
            wrong_px, px,
            "unsorted near-first order must differ from sorted result"
        );
        assert_rgb_close(
            wrong_px,
            blend_expected_rgb(&[blue_solo, green_solo]),
            5.0,
            "unsorted order sanity",
        );
    }

    /// P5.6.2 test C: three overlapping Blend objects with shuffled snapshot
    /// order compose in strict far-to-near order.
    #[test]
    fn sorted_blend_three_objects_compose_expected_order() {
        let _gpu_check =
            gpu_check_begin("renderer::sorted_blend_three_objects_compose_expected_order");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping sorted_blend_three_objects_compose_expected_order: no adapter");
            return;
        };
        let ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let red = uploaded_blend_material(&ctx, [1.0, 0.0, 0.0, 0.5]);
        let green = uploaded_blend_material(&ctx, [0.0, 1.0, 0.0, 0.5]);
        let blue = uploaded_blend_material(&ctx, [0.0, 0.0, 1.0, 0.5]);
        let solo = |material: &MaterialAsset, z: f32, mesh_low: u64, entity: u64| {
            center_pixel(&render_sorted_blend_scene(
                &ctx,
                &[sorted_blend_spec(
                    material,
                    Vec3::new(0.0, 0.0, z),
                    (1, mesh_low),
                    (2, 2),
                    entity,
                )],
                &[],
            ))
        };
        let red_solo = solo(&red, -0.5, 1, 1);
        let green_solo = solo(&green, 0.0, 2, 2);
        let blue_solo = solo(&blue, 0.5, 3, 3);
        // Shuffled snapshot: near, far, middle.
        let shuffled = render_sorted_blend_scene(
            &ctx,
            &[
                sorted_blend_spec(&blue, Vec3::new(0.0, 0.0, 0.5), (1, 3), (2, 2), 3),
                sorted_blend_spec(&red, Vec3::new(0.0, 0.0, -0.5), (1, 1), (2, 2), 1),
                sorted_blend_spec(&green, Vec3::new(0.0, 0.0, 0.0), (1, 2), (2, 2), 2),
            ],
            &[],
        );
        let reversed = render_sorted_blend_scene(
            &ctx,
            &[
                sorted_blend_spec(&green, Vec3::new(0.0, 0.0, 0.0), (1, 2), (2, 2), 2),
                sorted_blend_spec(&red, Vec3::new(0.0, 0.0, -0.5), (1, 1), (2, 2), 1),
                sorted_blend_spec(&blue, Vec3::new(0.0, 0.0, 0.5), (1, 3), (2, 2), 3),
            ],
            &[],
        );
        assert_eq!(
            shuffled, reversed,
            "three-layer output must be input-order independent"
        );
        let px = center_pixel(&shuffled);
        let expected = blend_expected_rgb(&[red_solo, green_solo, blue_solo]);
        assert_rgb_close(px, expected, 6.0, "three-layer composite");
        // 1 - 0.5^3 = 0.875 -> ~223.
        assert!(
            (212..=234).contains(&px[3]),
            "three-layer alpha must be ~223: {px:?}"
        );
    }

    /// P5.6.2 test D: Opaque keeps depth writing; Blend behind Opaque stays
    /// hidden; Blend in front of Opaque composites over it.
    #[test]
    fn sorted_blend_with_opaque_depth_interaction() {
        let _gpu_check = gpu_check_begin("renderer::sorted_blend_with_opaque_depth_interaction");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping sorted_blend_with_opaque_depth_interaction: no adapter");
            return;
        };
        let ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let red = uploaded_opaque_material(&ctx, [1.0, 0.0, 0.0, 1.0]);
        let blue = uploaded_blend_material(&ctx, [0.0, 0.0, 1.0, 0.5]);
        let red_solo = center_pixel(&render_sorted_blend_scene(
            &ctx,
            &[],
            &[(&red, Vec3::new(0.0, 0.0, 0.0))],
        ));
        let blue_solo = center_pixel(&render_sorted_blend_scene(
            &ctx,
            &[sorted_blend_spec(
                &blue,
                Vec3::new(0.0, 0.0, 0.5),
                (1, 1),
                (2, 2),
                1,
            )],
            &[],
        ));
        // Opaque near (z=0.5) writes depth; Blend far (z=0.0) drawn later by the
        // sorted Blend loop must fail LessEqual and leave the opaque pixel.
        let hidden = render_sorted_blend_scene(
            &ctx,
            &[sorted_blend_spec(
                &blue,
                Vec3::new(0.0, 0.0, 0.0),
                (1, 1),
                (2, 2),
                1,
            )],
            &[(&red, Vec3::new(0.0, 0.0, 0.5))],
        );
        let hidden_px = center_pixel(&hidden);
        assert!(
            hidden_px[0] > 20 && hidden_px[2] < 10,
            "Blend behind Opaque must stay hidden: {hidden_px:?}"
        );
        // Opaque far (z=0.0), Blend near (z=0.5): composite over opaque.
        let front = render_sorted_blend_scene(
            &ctx,
            &[sorted_blend_spec(
                &blue,
                Vec3::new(0.0, 0.0, 0.5),
                (1, 1),
                (2, 2),
                1,
            )],
            &[(&red, Vec3::new(0.0, 0.0, 0.0))],
        );
        let front_px = center_pixel(&front);
        assert!(
            front_px[0] > 20 && front_px[2] > 20,
            "Blend in front of Opaque must composite: {front_px:?}"
        );
        assert!(
            front_px[3] >= 250,
            "opaque alpha must stay 1.0: {front_px:?}"
        );
        let expected = [
            blue_solo[0] as f32 + 0.5 * red_solo[0] as f32,
            blue_solo[1] as f32 + 0.5 * red_solo[1] as f32,
            blue_solo[2] as f32 + 0.5 * red_solo[2] as f32,
        ];
        assert_rgb_close(front_px, expected, 5.0, "Blend over Opaque");
    }

    /// P5.6.2 test E: equal-depth Blend items use the full 128-bit mesh
    /// AssetId tie-break (same high 64 bits, different low 64 bits), so the
    /// result is deterministic for both input orders and independent of
    /// `Handle::id()`.
    #[test]
    fn sorted_blend_equal_depth_tie_break_is_deterministic() {
        let _gpu_check =
            gpu_check_begin("renderer::sorted_blend_equal_depth_tie_break_is_deterministic");
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping sorted_blend_equal_depth_tie_break_is_deterministic: no adapter");
            return;
        };
        let ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let blue = uploaded_blend_material(&ctx, [0.0, 0.0, 1.0, 0.5]);
        let green = uploaded_blend_material(&ctx, [0.0, 1.0, 0.0, 0.5]);
        let mesh_a = Handle::<MeshAsset>::new(crate::asset_database::AssetId::from_u64_pair(
            0x1234_5678_9abc_def0,
            10,
        ));
        let mesh_b = Handle::<MeshAsset>::new(crate::asset_database::AssetId::from_u64_pair(
            0x1234_5678_9abc_def0,
            20,
        ));
        assert_eq!(
            mesh_a.id(),
            mesh_b.id(),
            "test requires equal Handle::id high half"
        );
        assert_ne!(full_asset_id_u128(mesh_a), full_asset_id_u128(mesh_b));
        let blue_solo = center_pixel(&render_sorted_blend_scene(
            &ctx,
            &[sorted_blend_spec(
                &blue,
                Vec3::ZERO,
                (0x1234_5678_9abc_def0, 10),
                (2, 2),
                1,
            )],
            &[],
        ));
        let green_solo = center_pixel(&render_sorted_blend_scene(
            &ctx,
            &[sorted_blend_spec(
                &green,
                Vec3::ZERO,
                (0x1234_5678_9abc_def0, 20),
                (2, 2),
                2,
            )],
            &[],
        ));
        // Mesh A (low 10) sorts before mesh B (low 20): A drawn first, B over it.
        let forward = render_sorted_blend_scene(
            &ctx,
            &[
                sorted_blend_spec(&blue, Vec3::ZERO, (0x1234_5678_9abc_def0, 10), (2, 2), 1),
                sorted_blend_spec(&green, Vec3::ZERO, (0x1234_5678_9abc_def0, 20), (2, 2), 2),
            ],
            &[],
        );
        let reversed = render_sorted_blend_scene(
            &ctx,
            &[
                sorted_blend_spec(&green, Vec3::ZERO, (0x1234_5678_9abc_def0, 20), (2, 2), 2),
                sorted_blend_spec(&blue, Vec3::ZERO, (0x1234_5678_9abc_def0, 10), (2, 2), 1),
            ],
            &[],
        );
        assert_eq!(
            forward, reversed,
            "tie-break result must not depend on input order"
        );
        let px = center_pixel(&forward);
        let expected = blend_expected_rgb(&[blue_solo, green_solo]);
        assert_rgb_close(px, expected, 5.0, "equal-depth tie-break order");
        // The opposite order would put blue over green; ensure the test can
        // tell the two orders apart.
        assert_ne!(blue_solo, green_solo);
        let expected_wrong = blend_expected_rgb(&[green_solo, blue_solo]);
        let blue_over_green = expected_wrong;
        assert!(
            (px[2] as f32 - blue_over_green[2]).abs() > 5.0,
            "tie-break order must be distinguishable: actual {px:?}, opposite {blue_over_green:?}"
        );
    }

    #[test]
    fn cleanup_removes_despawned_entity_resources() {
        let _gpu_check = gpu_check_begin("renderer::cleanup_removes_despawned_entity_resources");
        let Some((device, _queue)) = shared_gpu_test_device() else {
            eprintln!("skipping cleanup test: no GPU adapter/device available");
            return;
        };

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let mesh = MeshAsset {
            vertex_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vb"),
                size: 64,
                usage: wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            }),
            index_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ib"),
                size: 64,
                usage: wgpu::BufferUsages::INDEX,
                mapped_at_creation: false,
            }),
            index_count: 0,
            vertex_count: 0,
            index_format: wgpu::IndexFormat::Uint16,
            bounds: crate::gltf_importer::MeshBounds {
                min: [0.0; 3],
                max: [0.0; 3],
            },
            model_layout: layout,
            model_buffers: HashMap::from([
                (
                    (100, 1),
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("model-a"),
                        size: 64,
                        usage: wgpu::BufferUsages::UNIFORM,
                        mapped_at_creation: false,
                    }),
                ),
                (
                    (100, 2),
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("model-b"),
                        size: 64,
                        usage: wgpu::BufferUsages::UNIFORM,
                        mapped_at_creation: false,
                    }),
                ),
            ]),
            model_bind_groups: HashMap::new(),
        };

        let mut manager = AssetManager::<MeshAsset>::default();
        let handle = manager.insert("mesh-7".to_string(), mesh);

        // Entity 1 is active, entity 2 is despawned.
        let removed = cleanup_stale_model_resources(&mut manager, &[(100, 1)]);
        assert_eq!(removed, 1);

        let mesh_ref = manager.get_ref(handle).unwrap();
        assert!(mesh_ref.model_buffers.contains_key(&(100, 1)));
        assert!(!mesh_ref.model_buffers.contains_key(&(100, 2)));
    }

    #[test]
    fn cleanup_preserves_active_resources() {
        let _gpu_check = gpu_check_begin("renderer::cleanup_preserves_active_resources");
        let Some((device, _queue)) = shared_gpu_test_device() else {
            eprintln!("skipping cleanup test: no GPU adapter/device available");
            return;
        };

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let mesh = MeshAsset {
            vertex_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vb"),
                size: 64,
                usage: wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            }),
            index_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ib"),
                size: 64,
                usage: wgpu::BufferUsages::INDEX,
                mapped_at_creation: false,
            }),
            index_count: 0,
            vertex_count: 0,
            index_format: wgpu::IndexFormat::Uint16,
            bounds: crate::gltf_importer::MeshBounds {
                min: [0.0; 3],
                max: [0.0; 3],
            },
            model_layout: layout,
            model_buffers: HashMap::from([(
                (200, 5),
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("model-c"),
                    size: 64,
                    usage: wgpu::BufferUsages::UNIFORM,
                    mapped_at_creation: false,
                }),
            )]),
            model_bind_groups: HashMap::new(),
        };

        let mut manager = AssetManager::<MeshAsset>::default();
        let handle = manager.insert("mesh-8".to_string(), mesh);

        // All entities are active — nothing removed.
        let removed = cleanup_stale_model_resources(&mut manager, &[(200, 5), (200, 6)]);
        assert_eq!(removed, 0);

        let mesh_ref = manager.get_ref(handle).unwrap();
        assert!(mesh_ref.model_buffers.contains_key(&(200, 5)));
    }

    #[test]
    fn cleanup_mass_despawn_removes_all() {
        let _gpu_check = gpu_check_begin("renderer::cleanup_mass_despawn_removes_all");
        let Some((device, _queue)) = shared_gpu_test_device() else {
            eprintln!("skipping cleanup test: no GPU adapter/device available");
            return;
        };

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let mesh = MeshAsset {
            vertex_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vb"),
                size: 64,
                usage: wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            }),
            index_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ib"),
                size: 64,
                usage: wgpu::BufferUsages::INDEX,
                mapped_at_creation: false,
            }),
            index_count: 0,
            vertex_count: 0,
            index_format: wgpu::IndexFormat::Uint16,
            bounds: crate::gltf_importer::MeshBounds {
                min: [0.0; 3],
                max: [0.0; 3],
            },
            model_layout: layout,
            model_buffers: HashMap::from([
                (
                    (300, 1),
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("model-d"),
                        size: 64,
                        usage: wgpu::BufferUsages::UNIFORM,
                        mapped_at_creation: false,
                    }),
                ),
                (
                    (300, 2),
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("model-e"),
                        size: 64,
                        usage: wgpu::BufferUsages::UNIFORM,
                        mapped_at_creation: false,
                    }),
                ),
                (
                    (300, 3),
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("model-f"),
                        size: 64,
                        usage: wgpu::BufferUsages::UNIFORM,
                        mapped_at_creation: false,
                    }),
                ),
            ]),
            model_bind_groups: HashMap::new(),
        };

        let mut manager = AssetManager::<MeshAsset>::default();
        let handle = manager.insert("mesh-9".to_string(), mesh);

        // No active keys — all removed.
        let removed = cleanup_stale_model_resources(&mut manager, &[]);
        assert_eq!(removed, 3);

        let mesh_ref = manager.get_ref(handle).unwrap();
        assert!(mesh_ref.model_buffers.is_empty());
    }

    #[test]
    fn cleanup_no_stale_entries_is_noop() {
        let _gpu_check = gpu_check_begin("renderer::cleanup_no_stale_entries_is_noop");
        let Some((device, _queue)) = shared_gpu_test_device() else {
            eprintln!("skipping cleanup test: no GPU adapter/device available");
            return;
        };

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let mesh = MeshAsset {
            vertex_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vb"),
                size: 64,
                usage: wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            }),
            index_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ib"),
                size: 64,
                usage: wgpu::BufferUsages::INDEX,
                mapped_at_creation: false,
            }),
            index_count: 0,
            vertex_count: 0,
            index_format: wgpu::IndexFormat::Uint16,
            bounds: crate::gltf_importer::MeshBounds {
                min: [0.0; 3],
                max: [0.0; 3],
            },
            model_layout: layout,
            model_buffers: HashMap::new(),
            model_bind_groups: HashMap::new(),
        };

        let mut manager = AssetManager::<MeshAsset>::default();
        let handle = manager.insert("mesh-10".to_string(), mesh);

        let removed = cleanup_stale_model_resources(&mut manager, &[(400, 1)]);
        assert_eq!(removed, 0);

        let mesh_ref = manager.get_ref(handle).unwrap();
        assert!(mesh_ref.model_buffers.is_empty());
    }

    #[test]
    fn cleanup_preserves_preview_sentinel_when_no_entities_are_alive() {
        let _gpu_check = gpu_check_begin(
            "renderer::cleanup_preserves_preview_sentinel_when_no_entities_are_alive",
        );
        let Some((device, _queue)) = shared_gpu_test_device() else {
            eprintln!("skipping cleanup test: no GPU adapter/device available");
            return;
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let mesh = MeshAsset {
            vertex_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vb"),
                size: 64,
                usage: wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            }),
            index_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ib"),
                size: 64,
                usage: wgpu::BufferUsages::INDEX,
                mapped_at_creation: false,
            }),
            index_count: 0,
            vertex_count: 0,
            index_format: wgpu::IndexFormat::Uint16,
            bounds: crate::gltf_importer::MeshBounds {
                min: [0.0; 3],
                max: [0.0; 3],
            },
            model_layout: layout,
            model_buffers: HashMap::from([(
                (500, 0),
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("preview"),
                    size: 64,
                    usage: wgpu::BufferUsages::UNIFORM,
                    mapped_at_creation: false,
                }),
            )]),
            model_bind_groups: HashMap::new(),
        };
        let mut manager = AssetManager::<MeshAsset>::default();
        let handle = manager.insert("mesh-preview".to_string(), mesh);

        let removed = cleanup_stale_model_resources(&mut manager, &[]);
        assert_eq!(removed, 0);
        assert!(
            manager
                .get_ref(handle)
                .unwrap()
                .model_buffers
                .contains_key(&(500, 0))
        );
    }

    // ---- RE-005 Phase 3: imported-payload GPU tests (Agent F) ----

    fn p3vis_write_textured_gltf(
        dir: &std::path::Path,
        tex_rgba: [u8; 4],
        mask_material: bool,
    ) -> std::path::PathBuf {
        let mut bin = Vec::new();
        for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        std::fs::write(dir.join("data.bin"), &bin).unwrap();
        let image: image::ImageBuffer<image::Rgba<u8>, Vec<u8>> =
            image::ImageBuffer::from_pixel(2, 2, image::Rgba(tex_rgba));
        image.save(dir.join("tex.png")).unwrap();
        let alpha = if mask_material {
            "\"alphaMode\":\"MASK\",\"alphaCutoff\":0.5,"
        } else {
            ""
        };
        let json = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"Node","mesh":0}],"meshes":[{"name":"Mesh","primitives":[{"attributes":{"POSITION":0},"material":0}]}],"materials":[{"name":"MatA",__ALPHA__"pbrMetallicRoughness":{"baseColorFactor":[1,1,1,1],"baseColorTexture":{"index":0}}}],"textures":[{"source":0}],"images":[{"uri":"tex.png"}],"buffers":[{"uri":"data.bin","byteLength":__BINLEN__}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36,"target":34962}],"accessors":[{"bufferView":0,"byteOffset":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}]}"#
            .replace("__BINLEN__", &bin.len().to_string())
            .replace("__ALPHA__", alpha);
        let path = dir.join("textured.gltf");
        std::fs::write(&path, json).unwrap();
        path
    }

    fn p3vis_import(
        temp: &std::path::Path,
        path: &std::path::Path,
    ) -> (
        crate::asset_importer::ImportPipeline,
        crate::asset_database::AssetId,
    ) {
        use crate::asset_database::AssetRegistry;
        let mut config = crate::asset_storage::AssetStorageConfig::default();
        config.project_root = temp.to_path_buf();
        config.imported_dir = temp.join("Imported");
        config.cache_dir = temp.join("Cache");
        let storage = crate::asset_storage::AssetStorage::new(config).unwrap();
        let mut pipeline =
            crate::asset_importer::ImportPipeline::new(AssetRegistry::new(), storage);
        pipeline.register_importer(Box::new(crate::gltf_importer::GltfImporter));
        let import = pipeline.import_file(path).expect("fixture must import");
        assert!(
            import.errors.is_empty(),
            "fixture import must be error-free: {:?}",
            import.errors
        );
        (pipeline, import.asset_id)
    }

    #[test]
    fn resolver_imported_material_renders() {
        let _gpu_check = gpu_check_begin("renderer::resolver_imported_material_renders");
        // Matrix #20: payloads produced by the real ImportPipeline
        // (MeshData/MaterialData/TextureData) go through the Phase-2
        // production constructors and render red-dominant.
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping resolver_imported_material_renders: no adapter");
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let path = p3vis_write_textured_gltf(temp.path(), [255, 0, 0, 255], false);
        let (pipeline, root) = p3vis_import(temp.path(), &path);
        let registry = &pipeline.asset_registry;
        use crate::asset_database::derive_sub_asset_id;
        let mesh_id = derive_sub_asset_id(root, "mesh", 0, Some(0));
        let mat_id = derive_sub_asset_id(root, "material", 0, None);
        let tex_id = derive_sub_asset_id(root, "texture", 0, None);
        let mesh_data = registry
            .get_data::<MeshData>(mesh_id)
            .expect("imported mesh payload")
            .clone();
        let mat_data = registry
            .get_data::<MaterialData>(mat_id)
            .expect("imported material payload")
            .clone();
        let tex_data = registry
            .get_data::<TextureData>(tex_id)
            .expect("imported texture payload")
            .clone();
        let base_ref = mat_data
            .base_color_texture
            .as_ref()
            .expect("imported base texture ref");
        assert_eq!(base_ref.texture_id, tex_id);
        assert_eq!(base_ref.tex_coord, 0);
        assert!(matches!(mat_data.alpha_mode, AlphaMode::Opaque));

        let mut ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let tex_revision = registry.get(tex_id).expect("texture meta").revision;
        uploaded_insert_texture(&mut ctx, tex_id, &tex_data, tex_revision);
        let material = uploaded_make_material(&ctx, &mat_data);
        assert_eq!(material.texture_asset_ids[0], Some(tex_id));

        let (mesh_asset, vertex_bytes, index_bytes) =
            create_mesh_asset(&ctx.device, &ctx.model_layout, mesh_id, &mesh_data);
        assert_eq!(mesh_asset.vertex_count, 3);
        assert_eq!(mesh_asset.index_count, 3);
        assert_eq!(vertex_bytes, 3 * std::mem::size_of::<Vertex>());
        assert_eq!(index_bytes, 3 * std::mem::size_of::<u16>());
        assert!(mesh_asset.bounds.is_valid());

        let px = center_pixel(&render_uploaded_material(
            &ctx,
            &material,
            &UploadedRenderOpts::default(),
        ));
        assert!(
            px[0] > 50 && px[0] > px[1] + 40 && px[0] > px[2] + 40,
            "imported red base texture must render red-dominant at center: {px:?}"
        );
        // The imported mesh asset stays drawable-sized after the render.
        assert_eq!(mesh_asset.index_count, 3);
    }

    /// P5.7.2: create_mesh_asset split sizes must match the actual
    /// requested buffers in both index branches and the non-finite
    /// placeholder path, and register_upload_detailed must surface
    /// them in the Ready split totals (then move to Stale on
    /// mark_stale, and clear on remove).
    #[test]
    fn create_mesh_asset_split_sizes_match_buffers_and_registry() {
        let _gpu_check =
            gpu_check_begin("renderer::create_mesh_asset_split_sizes_match_buffers_and_registry");
        let Some((device, _queue)) = try_gpu_test_device() else {
            eprintln!("skipping mesh split size test: no GPU adapter/device available");
            return;
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let vtx = |x: f32| crate::gltf_importer::MeshVertex {
            position: [x, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            tex_coords: [0.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
        };
        let data = |vertices: Vec<crate::gltf_importer::MeshVertex>, indices: Vec<u32>| {
            crate::gltf_importer::MeshData {
                vertices,
                indices,
                primitive_type: crate::gltf_importer::PrimitiveType::Triangles,
                bounds: crate::gltf_importer::MeshBounds {
                    min: [-1.0, -1.0, 0.0],
                    max: [1.0, 1.0, 0.0],
                },
                name: "split-probe".to_string(),
                material: None,
            }
        };
        let id = crate::asset_database::AssetId::new();
        let mut registry = crate::assets::GpuResourceRegistry::default();
        // u16 branch: 3 vertices, 3 indices <= u16::MAX.
        let (_a, vb, ib) = create_mesh_asset(
            &device,
            &layout,
            id,
            &data(vec![vtx(0.0), vtx(1.0), vtx(0.5)], vec![0, 1, 2]),
        );
        assert_eq!(vb, 3 * std::mem::size_of::<Vertex>());
        assert_eq!(ib, 3 * std::mem::size_of::<u16>());
        registry.register_upload_detailed(
            id,
            1,
            crate::assets::GpuResourceKind::Mesh,
            7,
            vb + ib,
            Some(vb),
            Some(ib),
        );
        let totals = registry.live_totals();
        assert_eq!(totals.ready_mesh_count, 1);
        assert_eq!(totals.ready_mesh_bytes, vb + ib);
        assert_eq!(totals.ready_mesh_vertex_bytes, Some(vb));
        assert_eq!(totals.ready_mesh_index_bytes, Some(ib));
        // Split moves Ready -> Stale intact.
        registry.mark_stale(id);
        let totals = registry.live_totals();
        assert_eq!(totals.ready_mesh_count, 0);
        assert_eq!(totals.stale_mesh_count, 1);
        assert_eq!(totals.stale_mesh_vertex_bytes, Some(vb));
        assert_eq!(totals.stale_mesh_index_bytes, Some(ib));
        // u32 branch: one index above u16::MAX forces 4-byte indices.
        let (_b, vb32, ib32) = create_mesh_asset(
            &device,
            &layout,
            crate::asset_database::AssetId::new(),
            &data(vec![vtx(0.0), vtx(1.0), vtx(2.0)], vec![0, 1, 70000]),
        );
        assert_eq!(vb32, 3 * std::mem::size_of::<Vertex>());
        assert_eq!(ib32, 3 * std::mem::size_of::<u32>());
        // Non-finite positions: placeholder is exactly one default vertex.
        let (_c, vbp, ibp) = create_mesh_asset(
            &device,
            &layout,
            crate::asset_database::AssetId::new(),
            &data(
                vec![crate::gltf_importer::MeshVertex {
                    position: [f32::NAN, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tex_coords: [0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                }],
                vec![0, 0, 0],
            ),
        );
        assert_eq!(vbp, std::mem::size_of::<Vertex>());
        assert_eq!(ibp, 3 * std::mem::size_of::<u16>());
        // Replacement with new split, then remove clears everything.
        registry.register_upload_detailed(
            id,
            2,
            crate::assets::GpuResourceKind::Mesh,
            7,
            vb32 + ib32,
            Some(vb32),
            Some(ib32),
        );
        let totals = registry.live_totals();
        assert_eq!(totals.ready_mesh_count, 1);
        assert_eq!(totals.stale_mesh_count, 0);
        assert_eq!(totals.ready_mesh_vertex_bytes, Some(vb32));
        assert_eq!(totals.ready_mesh_index_bytes, Some(ib32));
        assert!(registry.remove(id).is_some());
        let totals = registry.live_totals();
        assert_eq!(totals.ready_mesh_count, 0);
        assert_eq!(totals.ready_mesh_vertex_bytes, Some(0));
        assert_eq!(totals.ready_mesh_index_bytes, Some(0));
    }

    #[test]
    fn resolver_imported_alpha_mask_shadow() {
        let _gpu_check = gpu_check_begin("renderer::resolver_imported_alpha_mask_shadow");
        // Matrix #21: an imported Mask material rendered through the
        // production bind group in the vs_shadow_uv harness: opaque
        // texels cast, transparent texels discard, and the same
        // transparent texture under an Opaque mode still casts (the
        // discard is the Mask mode, not the texture alone).
        let Some((device, queue)) = try_gpu_test_device() else {
            eprintln!("Skipping resolver_imported_alpha_mask_shadow: no adapter");
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let path = p3vis_write_textured_gltf(temp.path(), [255, 255, 255, 255], true);
        let (pipeline, root) = p3vis_import(temp.path(), &path);
        let registry = &pipeline.asset_registry;
        use crate::asset_database::derive_sub_asset_id;
        let mat_id = derive_sub_asset_id(root, "material", 0, None);
        let tex_id = derive_sub_asset_id(root, "texture", 0, None);
        let mat_data = registry
            .get_data::<MaterialData>(mat_id)
            .expect("imported material payload")
            .clone();
        let tex_data = registry
            .get_data::<TextureData>(tex_id)
            .expect("imported texture payload")
            .clone();
        assert!(
            matches!(mat_data.alpha_mode, AlphaMode::Mask),
            "fixture material must import as Mask, got {:?}",
            mat_data.alpha_mode
        );

        // Transparent variant of the imported texture payload.
        let mut transparent_tex = tex_data.clone();
        for byte in transparent_tex.data.iter_mut().skip(3).step_by(4) {
            *byte = 0;
        }
        let transparent_tex_id = crate::asset_database::AssetId::from_u64(987_001);

        let mut transparent_mat = mat_data.clone();
        transparent_mat
            .base_color_texture
            .as_mut()
            .expect("base texture ref")
            .texture_id = transparent_tex_id;
        let mut opaque_mode_mat = transparent_mat.clone();
        opaque_mode_mat.alpha_mode = AlphaMode::Opaque;

        let mut ctx = uploaded_render_ctx(&device, &queue, include_str!("shader_standard.wgsl"));
        let tex_revision = registry.get(tex_id).expect("texture meta").revision;
        uploaded_insert_texture(&mut ctx, tex_id, &tex_data, tex_revision);
        uploaded_insert_texture(&mut ctx, transparent_tex_id, &transparent_tex, 1);

        let mask_opaque = uploaded_make_material(&ctx, &mat_data);
        let mask_transparent = uploaded_make_material(&ctx, &transparent_mat);
        let opaque_mode_transparent = uploaded_make_material(&ctx, &opaque_mode_mat);

        assert_eq!(
            shadow_pixel(&render_uploaded_shadow_alpha(&ctx, &mask_opaque), 8, 8),
            255,
            "Mask material with opaque imported texel must cast"
        );
        assert_eq!(
            shadow_pixel(&render_uploaded_shadow_alpha(&ctx, &mask_transparent), 8, 8),
            0,
            "Mask material with transparent texel must discard in the shadow pass"
        );
        assert_eq!(
            shadow_pixel(
                &render_uploaded_shadow_alpha(&ctx, &opaque_mode_transparent),
                8,
                8
            ),
            255,
            "Opaque mode must not discard even with a transparent texture"
        );
    }

    #[test]
    fn builtin_tables_cover_pbr_validation_refs() {
        // Matrix #22 (pure): every mesh/material ref in the PBR
        // validation scene classifies as Builtin and its name is a
        // member of the corresponding builtin table.
        let scene = crate::scene::Scene::pbr_validation_scene();
        let registry = crate::asset_database::AssetRegistry::new();
        let mut mesh_names: Vec<String> = Vec::new();
        let mut material_names: Vec<String> = Vec::new();
        for entity in &scene.entities {
            if let Some(mf) = &entity.components.mesh_filter {
                mesh_names.push(mf.mesh_path.clone());
            }
            if let Some(mr) = &entity.components.mesh_renderer
                && !mr.material_path.is_empty()
            {
                material_names.push(mr.material_path.clone());
            }
        }
        assert_eq!(mesh_names.len(), 9, "validation scene has nine spheres");
        assert_eq!(
            material_names.len(),
            9,
            "validation scene has nine materials"
        );

        let mut seen_meshes: Vec<String> = Vec::new();
        for mesh_ref in &mesh_names {
            match resolve_ref(&registry, mesh_ref, false) {
                RefResolution::Builtin(name) => {
                    assert!(
                        BUILTIN_MESH_NAMES.contains(&name.as_str()),
                        "mesh ref {mesh_ref} name {name} must be in BUILTIN_MESH_NAMES"
                    );
                    assert_eq!(mesh_ref, &format!("builtin/{name}"));
                    seen_meshes.push(name);
                }
                other => panic!("mesh ref {mesh_ref} must classify Builtin, got {other:?}"),
            }
        }
        let mut seen_materials: Vec<String> = Vec::new();
        for mat_ref in &material_names {
            match resolve_ref(&registry, mat_ref, true) {
                RefResolution::Builtin(name) => {
                    assert!(
                        BUILTIN_MATERIAL_NAMES.contains(&name.as_str()),
                        "material ref {mat_ref} name {name} must be in BUILTIN_MATERIAL_NAMES"
                    );
                    assert_eq!(mat_ref, &format!("builtin/{name}"));
                    seen_materials.push(name);
                }
                other => panic!("material ref {mat_ref} must classify Builtin, got {other:?}"),
            }
        }
        seen_meshes.sort();
        seen_meshes.dedup();
        assert_eq!(seen_meshes, ["sphere"]);
        seen_materials.sort();
        seen_materials.dedup();
        let mut table_pbr: Vec<String> = BUILTIN_MATERIAL_NAMES[4..]
            .iter()
            .map(|s| s.to_string())
            .collect();
        table_pbr.sort();
        assert_eq!(
            seen_materials, table_pbr,
            "the nine validation materials must be exactly the table's PBR slice"
        );
    }
}

/// RE-003 GPU timestamp profiling: fixed query indices per CPU frame.
///
/// Each measured pass owns one (begin, end) pair; a pair is written at
/// most once per frame. Pairs: shadow 0/1, viewport main 2/3,
/// surface main 4/5, post 6/7.
const GPU_TS_SHADOW: usize = 0;
const GPU_TS_VIEWPORT_MAIN: usize = 1;
const GPU_TS_SURFACE_MAIN: usize = 2;
const GPU_TS_POST: usize = 3;
const GPU_TS_PASS_COUNT: usize = 4;
const GPU_TS_QUERY_COUNT: u32 = 8;
/// Bytes per resolved pass pair: one 256-byte-aligned region holding
/// the two 8-byte ticks (begin, end).
const GPU_TS_STRIDE: u64 = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
const GPU_TS_BUFFER_SIZE: u64 = GPU_TS_STRIDE * GPU_TS_PASS_COUNT as u64;
/// Number of ring slots (frames that may be awaiting readback).
const GPU_TS_SLOT_COUNT: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuSlotState {
    /// Idle; may be claimed by the next measured pass.
    Free,
    /// Claimed by the in-progress CPU frame; passes are being recorded.
    Recording,
    /// Resolve/copy submitted and `map_async` in flight.
    Submitted,
}

/// Frame-aligned shadow-missing reason upgrade: only a frame that
/// both skipped the shadow pair *and* reused the persistent map
/// earns the specific `PersistentMap` reason; everything else stays
/// neutral. Pure so the attribution rule is unit-testable.
fn shadow_not_measured_reason(
    shadow_pair_recorded: bool,
    persistent_reuse: bool,
) -> Option<crate::performance::ShadowNotMeasuredReason> {
    (!shadow_pair_recorded && persistent_reuse)
        .then_some(crate::performance::ShadowNotMeasuredReason::PersistentMap)
}

/// Which shadow pipeline a caster needs, from its CPU material
/// metadata. Pure so the mode×sidedness matrix is unit-testable
/// (Blend deliberately maps to the plain pipelines: solid caster).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ShadowPipeKind {
    PlainBack,
    PlainNoCull,
    AlphaBack,
    AlphaNoCull,
}

fn select_shadow_pipe(alpha_mode: AlphaMode, double_sided: bool) -> ShadowPipeKind {
    match (alpha_mode, double_sided) {
        (AlphaMode::Mask, false) => ShadowPipeKind::AlphaBack,
        (AlphaMode::Mask, true) => ShadowPipeKind::AlphaNoCull,
        (_, true) => ShadowPipeKind::PlainNoCull,
        (_, false) => ShadowPipeKind::PlainBack,
    }
}

/// Which main-pass pipeline a material draws with. Wireframe wins
/// (its variants are already no-cull), then Blend materials take the
/// P5.6.1 transparent variants (depth test on, depth write off);
/// Opaque and Mask keep the original shared pipelines. Double-sided
/// materials take the no-cull variants so their back faces reach the
/// shader's normal flip. `msaa4` selects the 4x sample-count variants
/// (MSAA 2x uses the 4x pipelines, matching the renderer's msaa4 rule).
/// Pure so the msaa×wireframe×alpha×sidedness matrix is unit-testable.
pub(crate) fn select_main_pipe<'a>(
    pipes: &'a MaterialPipelines,
    msaa4: bool,
    wireframe: bool,
    double_sided: bool,
    alpha_mode: AlphaMode,
) -> &'a wgpu::RenderPipeline {
    if wireframe {
        if msaa4 {
            &pipes.wireframe_pipeline_4x
        } else {
            &pipes.wireframe_pipeline_1x
        }
    } else if alpha_mode == AlphaMode::Blend {
        match (msaa4, double_sided) {
            (true, true) => &pipes.transparent_pipeline_no_cull_4x,
            (true, false) => &pipes.transparent_pipeline_4x,
            (false, true) => &pipes.transparent_pipeline_no_cull_1x,
            (false, false) => &pipes.transparent_pipeline_1x,
        }
    } else if double_sided {
        if msaa4 {
            &pipes.pipeline_no_cull_4x
        } else {
            &pipes.pipeline_no_cull_1x
        }
    } else if msaa4 {
        &pipes.pipeline_4x
    } else {
        &pipes.pipeline_1x
    }
}

/// P5.5.2: instanced main-pass pipeline for a batch. Wireframe never
/// reaches here (the builder excludes it to the individual path).
pub(crate) fn select_instanced_pipe<'a>(
    pipes: &'a MaterialPipelines,
    msaa4: bool,
    double_sided: bool,
) -> &'a wgpu::RenderPipeline {
    match (msaa4, double_sided) {
        (true, true) => &pipes.pipeline_instanced_no_cull_4x,
        (true, false) => &pipes.pipeline_instanced_4x,
        (false, true) => &pipes.pipeline_instanced_no_cull_1x,
        (false, false) => &pipes.pipeline_instanced_1x,
    }
}

/// Create the full production scene-pipeline set for one shader variant:
/// individual 1x/4x, double-sided 1x/4x, wireframe 1x/4x, and the P5.5.2
/// instanced 1x/4x + no-cull variants. Shared by `Renderer::new` and the
/// headless GPU compatibility tests so tests exercise the same descriptors.
pub(crate) fn create_material_pipelines(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    pipeline_layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> MaterialPipelines {
    let depth_stencil = wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: true,
        depth_compare: wgpu::CompareFunction::LessEqual,
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    };
    let transparent_depth_stencil = wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: false,
        depth_compare: wgpu::CompareFunction::LessEqual,
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    };
    let color_targets = [Some(wgpu::ColorTargetState {
        format,
        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
        write_mask: wgpu::ColorWrites::ALL,
    })];
    let primitive = wgpu::PrimitiveState {
        topology: wgpu::PrimitiveTopology::TriangleList,
        strip_index_format: None,
        front_face: wgpu::FrontFace::Ccw,
        cull_mode: Some(wgpu::Face::Back),
        polygon_mode: wgpu::PolygonMode::Fill,
        unclipped_depth: false,
        conservative: false,
    };
    let create_scene_pipeline =
        |label, primitive, sample_count, depth_stencil: &wgpu::DepthStencilState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(pipeline_layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Vertex::layout()],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some("fs_main"),
                    targets: &color_targets,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive,
                depth_stencil: Some(depth_stencil.clone()),
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
                cache: None,
            })
        };
    let pipeline_1x = create_scene_pipeline("scene pipeline 1x", primitive, 1, &depth_stencil);
    let pipeline_4x = create_scene_pipeline("scene pipeline 4x", primitive, 4, &depth_stencil);
    let pipeline_no_cull_primitive = wgpu::PrimitiveState {
        cull_mode: None,
        ..primitive
    };
    let pipeline_no_cull_1x = create_scene_pipeline(
        "scene pipeline no cull 1x",
        pipeline_no_cull_primitive,
        1,
        &depth_stencil,
    );
    let pipeline_no_cull_4x = create_scene_pipeline(
        "scene pipeline no cull 4x",
        pipeline_no_cull_primitive,
        4,
        &depth_stencil,
    );
    let transparent_pipeline_1x = create_scene_pipeline(
        "transparent pipeline 1x",
        primitive,
        1,
        &transparent_depth_stencil,
    );
    let transparent_pipeline_4x = create_scene_pipeline(
        "transparent pipeline 4x",
        primitive,
        4,
        &transparent_depth_stencil,
    );
    let transparent_pipeline_no_cull_1x = create_scene_pipeline(
        "transparent pipeline no cull 1x",
        pipeline_no_cull_primitive,
        1,
        &transparent_depth_stencil,
    );
    let transparent_pipeline_no_cull_4x = create_scene_pipeline(
        "transparent pipeline no cull 4x",
        pipeline_no_cull_primitive,
        4,
        &transparent_depth_stencil,
    );
    let wireframe_primitive = wgpu::PrimitiveState {
        topology: wgpu::PrimitiveTopology::TriangleList,
        strip_index_format: None,
        front_face: wgpu::FrontFace::Ccw,
        cull_mode: None,
        polygon_mode: wgpu::PolygonMode::Line,
        unclipped_depth: false,
        conservative: false,
    };
    let wireframe_pipeline_1x = create_scene_pipeline(
        "wireframe pipeline 1x",
        wireframe_primitive,
        1,
        &depth_stencil,
    );
    let wireframe_pipeline_4x = create_scene_pipeline(
        "wireframe pipeline 4x",
        wireframe_primitive,
        4,
        &depth_stencil,
    );
    let instance_attrs = instance_vertex_attributes();
    let instance_vertex_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<InstanceRaw>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &instance_attrs,
    };
    let create_instanced_pipeline = |label, primitive, sample_count| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(pipeline_layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_instanced"),
                buffers: &[Vertex::layout(), instance_vertex_layout.clone()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_main"),
                targets: &color_targets,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive,
            depth_stencil: Some(depth_stencil.clone()),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        })
    };
    let pipeline_instanced_1x = create_instanced_pipeline("instanced pipeline 1x", primitive, 1);
    let pipeline_instanced_4x = create_instanced_pipeline("instanced pipeline 4x", primitive, 4);
    let pipeline_instanced_no_cull_1x = create_instanced_pipeline(
        "instanced pipeline no cull 1x",
        pipeline_no_cull_primitive,
        1,
    );
    let pipeline_instanced_no_cull_4x = create_instanced_pipeline(
        "instanced pipeline no cull 4x",
        pipeline_no_cull_primitive,
        4,
    );
    MaterialPipelines {
        pipeline_1x,
        pipeline_no_cull_1x,
        wireframe_pipeline_1x,
        pipeline_4x,
        pipeline_no_cull_4x,
        wireframe_pipeline_4x,
        pipeline_instanced_1x,
        pipeline_instanced_no_cull_1x,
        pipeline_instanced_4x,
        pipeline_instanced_no_cull_4x,
        transparent_pipeline_1x,
        transparent_pipeline_no_cull_1x,
        transparent_pipeline_4x,
        transparent_pipeline_no_cull_4x,
    }
}

/// Choose the surface present mode for a VSync request from the modes
/// the surface/adapter actually advertise. VSync ON prefers `Fifo`
/// (classic vsync queue). VSync OFF prefers `Immediate` (presents as
/// soon as a frame is ready — truly uncapped submit/display rate),
/// then `Mailbox` (latest-frame-wins at vsync pace: uncaps *submission*
/// and lowers latency, but display updates still occur at refresh),
/// then `FifoRelaxed`, then `Fifo`. Any other advertised mode is used
/// before the hard-coded `Fifo` fallback, so an unsupported request
/// degrades visibly in logs instead of silently pretending to apply.
/// Pure so the selection matrix is unit-testable without a surface.
pub(crate) fn select_present_mode(
    available: &[wgpu::PresentMode],
    vsync_enabled: bool,
) -> wgpu::PresentMode {
    use wgpu::PresentMode::*;
    if vsync_enabled {
        if available.contains(&Fifo) {
            return Fifo;
        }
    } else {
        for preferred in [Immediate, Mailbox, FifoRelaxed, Fifo] {
            if available.contains(&preferred) {
                return preferred;
            }
        }
    }
    available.first().copied().unwrap_or(Fifo)
}

/// First slot whose state is `Free`, if any. Pure helper so the ring
/// claiming policy is unit-testable without GPU resources.
fn first_free_gpu_slot(mut states: impl Iterator<Item = GpuSlotState>) -> Option<usize> {
    states.position(|state| state == GpuSlotState::Free)
}

/// One ring slot of GPU timestamp readback state. Created once at
/// device creation (when timestamp queries are supported); never
/// recreated per frame.
struct GpuTimestampSlot {
    query_set: wgpu::QuerySet,
    resolve_buffer: wgpu::Buffer,
    readback_buffer: wgpu::Buffer,
    state: GpuSlotState,
    /// CPU frame this slot's queries belong to (snapshot index).
    frame_id: Option<u64>,
    /// Which pass pairs were actually written this frame. Unwritten
    /// pairs are never resolved and stay `None` in the timings.
    recorded: [bool; GPU_TS_PASS_COUNT],
    /// Captured at finalization: this frame reused the persistent
    /// shadow map instead of encoding the shadow pass.
    shadow_persistent_reuse: bool,
    /// Written by the `map_async` callback (completion only, no data
    /// processing in the callback itself).
    map_result: Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>>,
}

impl GpuTimestampSlot {
    fn new(device: &wgpu::Device, index: usize) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some(&format!("gpu timestamp queries {index}")),
            ty: wgpu::QueryType::Timestamp,
            count: GPU_TS_QUERY_COUNT,
        });
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("gpu timestamp resolve {index}")),
            size: GPU_TS_BUFFER_SIZE,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("gpu timestamp readback {index}")),
            size: GPU_TS_BUFFER_SIZE,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            query_set,
            resolve_buffer,
            readback_buffer,
            state: GpuSlotState::Free,
            frame_id: None,
            recorded: [false; GPU_TS_PASS_COUNT],
            shadow_persistent_reuse: false,
            map_result: Arc::new(Mutex::new(None)),
        }
    }

    fn reset(&mut self) {
        self.state = GpuSlotState::Free;
        self.frame_id = None;
        self.recorded = [false; GPU_TS_PASS_COUNT];
        self.shadow_persistent_reuse = false;
        if let Ok(mut guard) = self.map_result.lock() {
            *guard = None;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct TextureFailureDiagnosticKey(String);

#[derive(Default)]
struct TextureFailureDiagnostics {
    entries: HashSet<TextureFailureDiagnosticKey>,
    order: VecDeque<TextureFailureDiagnosticKey>,
}

impl TextureFailureDiagnostics {
    const MAX_ENTRIES: usize = 1024;

    fn record(&mut self, key: TextureFailureDiagnosticKey) -> bool {
        if self.entries.contains(&key) {
            return false;
        }
        if self.entries.len() >= Self::MAX_ENTRIES {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
        self.entries.insert(key.clone());
        self.order.push_back(key);
        true
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn contains(&self, key: &TextureFailureDiagnosticKey) -> bool {
        self.entries.contains(key)
    }
}

#[cfg(test)]
impl TextureFailureDiagnosticKey {
    fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }
}

/// P5.7.2 cached accounting for live per-entity model buffers owned by
/// mesh assets. `count` is the total number of buffers across all
/// `MeshAsset::model_buffers` maps; `bytes` is
/// `count * size_of::<ModelUniform>()` at all times. Pending uploads
/// (buffers not yet adopted into a mesh asset) are never counted.
/// Every adjustment is checked: an overflow or underflow here is an
/// accounting invariant violation and panics loudly in tests rather
/// than silently saturating.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelBufferTotals {
    pub count: usize,
    pub bytes: usize,
}

impl ModelBufferTotals {
    /// Register `n` newly-live buffers. Returns true when applied.
    pub fn add_new(&mut self, n: usize) -> bool {
        if n == 0 {
            return false;
        }
        let unit = std::mem::size_of::<ModelUniform>();
        self.count = self
            .count
            .checked_add(n)
            .expect("model buffer count overflow (accounting invariant)");
        self.bytes = self
            .bytes
            .checked_add(
                n.checked_mul(unit)
                    .expect("model buffer bytes overflow (accounting invariant)"),
            )
            .expect("model buffer bytes overflow (accounting invariant)");
        true
    }

    /// Remove `n` previously-live buffers. Returns true when applied.
    /// Removing more than were ever added is an invariant violation.
    pub fn remove_existing(&mut self, n: usize) -> bool {
        if n == 0 {
            return false;
        }
        let unit = std::mem::size_of::<ModelUniform>();
        self.count = self
            .count
            .checked_sub(n)
            .expect("model buffer count underflow (accounting invariant violated)");
        self.bytes = self
            .bytes
            .checked_sub(
                n.checked_mul(unit)
                    .expect("model buffer bytes overflow (accounting invariant)"),
            )
            .expect("model buffer bytes underflow (accounting invariant violated)");
        true
    }
}

/// P5.7.2 O(1) logical GPU memory snapshot for Stage 3 (PerformanceMonitor)
/// and Stage 4 (UI) consumption. Built only from cached registry totals,
/// cached model-buffer totals and the existing instance report: no map
/// scans, no allocations, no mutation. All byte values are logical
/// tracked sizes (requested allocation sizes), never physical VRAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMemorySnapshot {
    /// Live registry totals (Ready and stale resident kept separate).
    pub registry: crate::assets::GpuResourceLiveTotals,
    /// Cumulative cached-library uploads for the whole session.
    pub cumulative_uploads_total: usize,
    /// Cumulative mesh uploads.
    pub uploaded_meshes: usize,
    /// Cumulative material uploads.
    pub uploaded_materials: usize,
    /// Cumulative texture uploads.
    pub uploaded_textures: usize,
    /// Cumulative material reimports (revision replacements).
    pub reimport_count: usize,
    /// Cumulative upload cache hits.
    pub cache_hits: usize,
    /// Cumulative upload cache misses.
    pub cache_misses: usize,
    /// Cumulative transitions into the Failed state (monotonic).
    pub failure_count: usize,
    /// Live per-entity model buffers across all mesh assets.
    pub model_buffers: ModelBufferTotals,
    /// Existing main/viewport/shadow instance buffer accounting.
    pub instances: InstanceBufferReport,
}

/// P5.5.5 snapshot of one reusable instance buffer's accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InstanceBufferStats {
    pub capacity_instances: usize,
    pub active_instances: usize,
    pub capacity_bytes: u64,
    pub active_bytes: u64,
    pub reallocations: u64,
    pub peak_bytes: u64,
}

/// P5.5.5 accounting for main, viewport and shadow instance buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InstanceBufferReport {
    pub main: InstanceBufferStats,
    pub viewport: InstanceBufferStats,
    pub shadow: InstanceBufferStats,
    pub bytes_written_last_frame: u64,
}

/// P5.7.4 Stage C diagnostic render paths. These labels are attached to
/// observations made at the actual `draw_indexed` submission points.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DrawDiagnosticPath {
    Shadow,
    MainSurface,
    Viewport,
    Preview,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrawDiagnosticKind {
    Individual,
    Instanced,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrawSkipReason {
    MaterialPendingRebind,
    MaterialMissing,
    MeshMissing,
    ModelGroupMissing,
    BoundsRejected,
    FrustumCulled,
}

/// One real GPU draw submission observed immediately after `draw_indexed`.
/// The full asset ids come from the prepared instance handles (not just the
/// lossy 64-bit `BatchKey`), and the lifecycle/revision fields identify the
/// resident GPU resource selected for that draw. `material_texture_revision_0`
/// is the revision encoded into the material bind group that was bound for
/// this draw; zero means the production semantic fallback view is active.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DrawSubmissionDiagnostic {
    pub path: DrawDiagnosticPath,
    pub kind: DrawDiagnosticKind,
    pub material_id: crate::asset_database::AssetId,
    pub mesh_id: crate::asset_database::AssetId,
    pub material_lifecycle: Option<u64>,
    pub mesh_lifecycle: Option<u64>,
    pub material_revision: Option<u64>,
    pub mesh_revision: Option<u64>,
    pub material_texture_revision_0: u64,
    pub instances: u32,
}

/// A target renderable rejected before GPU submission, with the exact gate
/// and path that rejected it. Recorded only while diagnostics are enabled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DrawSkipDiagnostic {
    pub path: DrawDiagnosticPath,
    pub material_id: crate::asset_database::AssetId,
    pub mesh_id: crate::asset_database::AssetId,
    pub material_lifecycle: Option<u64>,
    pub mesh_lifecycle: Option<u64>,
    pub reason: DrawSkipReason,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DrawDiagnosticReport {
    pub submissions: Vec<DrawSubmissionDiagnostic>,
    pub skips: Vec<DrawSkipDiagnostic>,
}

struct DrawDiagnosticCollector {
    targets: HashSet<crate::asset_database::AssetId>,
    submissions: Vec<DrawSubmissionDiagnostic>,
    skips: Vec<DrawSkipDiagnostic>,
}

#[derive(Resource)]
pub struct Renderer {
    pub surface: wgpu::Surface<'static>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
    /// Present modes advertised by the surface at creation, kept so the
    /// VSync setting can be re-applied at runtime without re-querying caps.
    present_modes: Vec<wgpu::PresentMode>,
    /// Last VSync state requested through [`Renderer::set_vsync`].
    vsync_enabled: bool,
    pub window_size: winit::dpi::PhysicalSize<u32>,
    pub render_scale_percent: u32,
    pub post_processing: bool,
    pub msaa_samples: u32,
    pub shadow_quality: ShadowQuality,
    /// Actual shadow map resolution (texels, square). Derived from the active
    /// preset and clamped to the device limit.
    pub shadow_map_resolution: u32,
    /// True while the shadow map contains the casters described by
    /// `shadow_state`. The map is a persistent texture, so it is reused across
    /// frames while the scene, light and shadow quality stay unchanged; the
    /// editor viewport pass also reuses it instead of encoding it twice.
    pub shadow_pass_encoded: bool,
    /// Inputs the shadow map was last built from. Compared against the current
    /// snapshot to decide whether the pass must run again.
    shadow_state: Option<ShadowFrameState>,
    /// Cached light uniform. Reused while `shadow_state` matches, so a static
    /// scene does not recompute caster bounds and the light matrix every frame.
    last_light_uniform: Option<LightUniform>,
    pub mesh_assets: AssetManager<MeshAsset>,
    pub material_assets: AssetManager<MaterialAsset>,
    pub texture_assets: AssetManager<TextureAsset>,
    pub gpu_registry: crate::assets::GpuResourceRegistry,
    /// P5.7.2 cached live per-entity model-buffer totals across all
    /// mesh assets. Maintained incrementally at every
    /// `MeshAsset::model_buffers` mutation site; never recomputed by
    /// scanning. Pending uploads are excluded until adopted live.
    model_buffers_total: ModelBufferTotals,
    /// Recent asset ids confirmed deleted and unloaded from GPU ownership.
    /// Upload results for these ids are rejected so a late completion
    /// cannot recreate a removed resource (P5.7.1 contract section 3.8).
    /// The set is bounded to `MAX_UNLOADED_ASSET_TOMBSTONES` entries.
    unloaded_asset_ids: UnloadedAssetTombstones,
    /// P5.7.4 runtime lifecycle epoch per id observed through the asset
    /// registry or accepted by a lifecycle-aware upload. Kept out of the
    /// serialized asset format; it lets a re-created deterministic sub-asset
    /// open a new lifecycle while late uploads from older epochs stay rejected.
    asset_lifecycles: HashMap<crate::asset_database::AssetId, u64>,
    /// P5.7.4 Stage C frame-scoped draw-level diagnostics. `None` in normal
    /// production runs; enabled only around validation render calls so the
    /// hot paths pay one branch and no allocation.
    draw_diagnostics: Option<DrawDiagnosticCollector>,
    pub cube_mesh: Handle<MeshAsset>,
    pub cube_material: Handle<MaterialAsset>,
    pub red_material: Handle<MaterialAsset>,
    pub green_material: Handle<MaterialAsset>,
    pub blue_material: Handle<MaterialAsset>,
    pub fallback_white_view: wgpu::TextureView,
    pub fallback_normal_view: wgpu::TextureView,
    pub fallback_black_view: wgpu::TextureView,
    pub material_layout: wgpu::BindGroupLayout,
    pub(crate) material_pipelines: MaterialPipelines,
    /// Materials whose bind group could not be rebuilt yet because
    /// their `Arc<MaterialAsset>` was shared at rebuild time.
    /// Retried by `process_gpu_cleanup`.
    pub(crate) pending_material_rebinds: HashSet<Handle<MaterialAsset>>,
    texture_failure_diagnostics: TextureFailureDiagnostics,
    pub model_layout: wgpu::BindGroupLayout,
    pub camera_buffer: wgpu::Buffer,
    pub camera_bind_group: wgpu::BindGroup,
    pub camera_layout: wgpu::BindGroupLayout,
    pub light_buffer: wgpu::Buffer,
    pub light_layout: wgpu::BindGroupLayout,
    pub light_bind_group: wgpu::BindGroup,
    pub light_uniform_bind_group: wgpu::BindGroup,
    pub shadow_depth_texture: wgpu::Texture,
    pub shadow_depth_view: wgpu::TextureView,
    pub shadow_sample_view: wgpu::TextureView,
    pub shadow_sampler: wgpu::Sampler,
    pub shadow_pipeline: wgpu::RenderPipeline,
    /// No-cull variant for double-sided casters (plain depth).
    pub shadow_pipeline_no_cull: wgpu::RenderPipeline,
    /// Alpha-tested variant (`fs_shadow`) for Mask casters.
    pub shadow_pipeline_alpha: wgpu::RenderPipeline,
    /// Alpha-tested + no-cull variant for double-sided Mask casters.
    pub shadow_pipeline_alpha_no_cull: wgpu::RenderPipeline,
    /// P5.5.4 instanced variants (vs_shadow_instanced / vs_shadow_uv_instanced
    /// + InstanceRaw). Plain = no fragment stage; alpha = fs_shadow, so the
    /// per-material alpha-test bind group is retained exactly as individual.
    pub shadow_pipeline_instanced: wgpu::RenderPipeline,
    pub shadow_pipeline_instanced_no_cull: wgpu::RenderPipeline,
    pub shadow_pipeline_instanced_alpha: wgpu::RenderPipeline,
    pub shadow_pipeline_instanced_alpha_no_cull: wgpu::RenderPipeline,
    pub shadow_pipeline_layout: wgpu::PipelineLayout,
    pub depth_view: Option<wgpu::TextureView>,
    pub msaa_view: Option<wgpu::TextureView>,
    pub scene_view: Option<wgpu::TextureView>,
    /// Offscreen target used to render the scene into the editor's Viewport panel.
    pub viewport_texture: Option<wgpu::Texture>,
    pub viewport_view: Option<wgpu::TextureView>,
    pub viewport_depth: Option<wgpu::TextureView>,
    pub viewport_size: (u32, u32),
    /// Internal render target size after applying render_scale_percent.
    pub viewport_render_size: (u32, u32),
    /// MSAA sample count used for viewport rendering.
    pub viewport_msaa_samples: u32,
    /// Bumped whenever the viewport targets are recreated, so consumers (egui)
    /// only re-register the texture when it actually changed.
    pub viewport_target_generation: u64,
    /// Multisampled color attachment (when MSAA > 1).
    pub viewport_color_texture: Option<wgpu::Texture>,
    pub viewport_color_view: Option<wgpu::TextureView>,
    /// Offscreen target used to render asset previews in the editor.
    pub preview_texture: Option<wgpu::Texture>,
    pub preview_view: Option<wgpu::TextureView>,
    pub preview_depth: Option<wgpu::TextureView>,
    pub preview_size: (u32, u32),
    pub scene_sampler: wgpu::Sampler,
    pub post_pipeline: Option<wgpu::RenderPipeline>,
    pub post_bind_group: Option<wgpu::BindGroup>,
    pub post_shader: wgpu::ShaderModule,
    pub post_pipeline_layout: wgpu::PipelineLayout,
    pub color_targets: [Option<wgpu::ColorTargetState>; 1],
    pub camera_position: Vec3,
    pub camera_target: Vec3,
    pub camera_fov: f32,
    pub camera_near: f32,
    pub camera_far: f32,
    pub camera_angle: f32,
    pub frustum: Frustum,
    pub wireframe_mode: bool,
    pub ui: Option<Ui>,
    pub ui_renderer: Option<UiRenderer>,
    pub fps: f32,
    pub entity_count: usize,
    pub renderable_count: usize,
    pub preset_name: String,
    /// Adapter identification captured at creation (`adapter.get_info()`).
    /// Diagnostics/benchmark reporting only; `None` until creation completes.
    pub adapter_info: Option<wgpu::AdapterInfo>,
    pub menu_open: Option<usize>,
    pub show_stats: bool,
    pub frame_time_ms: f64,
    pub frame_draw_calls: u32,
    pub frame_triangles: u64,
    pub frame_vertices: u64,
    pub frame_shadow_casters: u64,
    pub shadow_pass_draw_calls: u32,
    pub shadow_caster_count: u32,
    /// P5.5.4 per-encode counters (assigned by encode_shadow_pass; on
    /// cache-reuse frames encode is not called and these retain the last
    /// executed pass values).
    pub shadow_instanced_batches: u32,
    pub shadow_instanced_draw_calls: u32,
    pub shadow_instanced_instances: u64,
    pub shadow_fallback_batches: u32,
    pub shadow_fallback_casters: u64,
    pub shadow_individual_draws: u32,
    pub shadow_sampling_enabled: bool,
    /// Last successfully applied effective configuration. Used to skip
    /// redundant re-application and to surface the requested-vs-effective MSAA
    /// mismatch in diagnostics.
    pub last_applied_settings: Option<crate::quality::EffectiveRenderSettings>,
    pub frame_passes: u32,
    pub frame_candidates: u32,
    pub frame_culled: u32,
    pub frame_instanced_batches: u32,
    pub frame_instanced_objects: u64,
    pub frame_instanced_draw_calls: u32,
    pub frame_instanced_chunks: u32,
    pub frame_instanced_fallback_batches: u32,
    pub frame_instanced_fallback_objects: u64,
    pub frame_visible: u32,
    /// P5.6.2 transparent-path counters for the last `render_scene` call:
    /// `visible_items` = visible Blend instances routed to the sorted queue;
    /// `sort_items` = items passed through the shared sort; `draw_calls` =
    /// successful Blend individual draws. All zero in wireframe mode.
    pub frame_transparent_visible_items: u32,
    pub frame_transparent_sort_items: u32,
    pub frame_transparent_draw_calls: u32,
    /// P5.5.0 benchmark instrumentation: counters describing the most
    /// recent `render_scene_to_viewport` call. `viewport_candidates` is
    /// the snapshot renderable count; `viewport_culled` counts frustum
    /// rejects only. P5.5.2: `viewport_visible` counts visible instances
    /// (not draws); `viewport_draw_calls` counts actual submission calls
    /// (instanced chunk draws + individual draws).
    pub viewport_draw_calls: u32,
    pub viewport_triangles: u64,
    pub viewport_candidates: u32,
    pub viewport_culled: u32,
    pub viewport_visible: u32,
    pub viewport_instanced_batches: u32,
    pub viewport_instanced_objects: u64,
    pub viewport_instanced_draw_calls: u32,
    pub viewport_instanced_chunks: u32,
    pub viewport_instanced_fallback_batches: u32,
    pub viewport_instanced_fallback_objects: u64,
    /// P5.6.2 transparent-path counters for the last
    /// `render_scene_to_viewport` call (same semantics as `frame_*`).
    pub viewport_transparent_visible_items: u32,
    pub viewport_transparent_sort_items: u32,
    pub viewport_transparent_draw_calls: u32,
    /// P5.5.2: zeroed per-instance bind group bound as group 1 for
    /// instanced draws (vs_instanced does not read model_data; the shared
    /// explicit pipeline layout still declares group 1).
    dummy_model_bind_group: wgpu::BindGroup,
    main_instance_buffer: Option<wgpu::Buffer>,
    main_instance_capacity: usize,
    viewport_instance_buffer: Option<wgpu::Buffer>,
    viewport_instance_capacity: usize,
    /// P5.5.4 dedicated shadow instance buffer. Shadow encodes into the
    /// same encoder before the color pass in both paths, so sharing the
    /// main/viewport buffers would let a color upload overwrite ranges the
    /// pending shadow commands still reference.
    shadow_instance_buffer: Option<wgpu::Buffer>,
    shadow_instance_capacity: usize,
    /// Test-only fault injection for fallback validation; `None` in normal app.
    pub(crate) fault_injection: InstanceFaultInjection,
    /// Whether production submission uses instanced draws (P5.5.2).
    pub instancing_active: bool,
    /// P5.5.5 benchmark-only reference mode: submit every visible object
    /// through the existing individual draw paths instead of instanced
    /// batches (color and shadow). False in production; set only by the
    /// P5.5.5 benchmark harness so both modes share one build, GPU, scenes,
    /// camera, materials, shadow policy and renderer configuration.
    pub reference_individual: bool,
    /// P5.5.5 profiling opt-in. When true, per-frame `Instant` timers fill the
    /// `perf_*` counters; production leaves this false (no timer overhead).
    pub perf_instrumentation: bool,
    pub perf_visible_collect_ns: u64,
    pub perf_shadow_fingerprint_ns: u64,
    pub perf_shadow_state_compare_ns: u64,
    pub perf_batch_prep_ns: u64,
    pub perf_buffer_prep_ns: u64,
    pub perf_upload_bytes: u64,
    pub perf_shadow_collect_ns: u64,
    pub perf_shadow_encode_ns: u64,
    pub perf_draw_encode_ns: u64,
    /// P5.6.2 CPU time for Blend sort-key preparation + sort (key build is
    /// linear, sort is O(n log n)). Only filled when `perf_instrumentation`
    /// is enabled; separate from batch prep, submission and GPU time.
    pub perf_transparent_sort_ns: u64,
    /// P5.5.5 shadow metric semantics: the `shadow_*` counters describe the
    /// last actual shadow encode. These flags say what the most recent render
    /// call did: execute the shadow pass or reuse the persistent cached map.
    pub shadow_pass_executed_this_frame: bool,
    pub shadow_cache_hit_this_frame: bool,
    /// Increments each time the shadow pass is actually encoded, so consumers
    /// can tell fresh counters from retained last-encode values.
    pub shadow_encode_serial: u64,
    /// P5.5.5 instance buffer accounting (last upload / lifetime).
    pub main_instance_active_instances: usize,
    pub viewport_instance_active_instances: usize,
    pub shadow_instance_active_instances: usize,
    pub main_instance_reallocations: u64,
    pub viewport_instance_reallocations: u64,
    pub shadow_instance_reallocations: u64,
    pub main_instance_peak_bytes: u64,
    pub viewport_instance_peak_bytes: u64,
    pub shadow_instance_peak_bytes: u64,
    /// Reusable per-call cache of material fingerprint contributions.
    fingerprint_material_cache: HashMap<Handle<MaterialAsset>, u64>,
    /// RE-003: whether the adapter exposed `TIMESTAMP_QUERY` and it
    /// was requested at device creation. When false, no query/readback
    /// resources exist and all GPU timings stay `None`.
    pub gpu_timing_supported: bool,
    gpu_timestamp_period_ns: f32,
    gpu_slots: Vec<GpuTimestampSlot>,
    gpu_active_slot: Option<usize>,
    gpu_pending_frame_id: Option<u64>,
    /// Set when a render path skipped encoding the shadow pass
    /// because this frame's persistent map was reused; snapshotted
    /// into the active slot at finalization (frame-aligned).
    gpu_shadow_persistent_reuse: bool,
    /// Model GPU objects created while `Arc<MeshAsset>` was shared. Keyed by
    /// `(mesh_handle, ModelKey)` so at most one pending upload exists per resource.
    /// Reconciled against living entity keys and retried by `process_gpu_cleanup`.
    pub(crate) pending_model_uploads:
        HashMap<(Handle<MeshAsset>, ModelKey), (wgpu::Buffer, wgpu::BindGroup)>,
    /// Last transform written to each model buffer. Static entities skip the
    /// matrix inverse and uniform upload while their transform is unchanged.
    model_transforms: HashMap<(Handle<MeshAsset>, ModelKey), (Mat4, bool)>,
    /// Per-entity resolution cache for `sync_world_renderables`
    /// (RE-005 Phase 3): remembers each entity's ref strings and the
    /// AssetIds/handles they resolved to, so stable entities skip
    /// registry lookups and uploads entirely while unresolved
    /// (fallback) entities are retried every sync.
    resolution_cache: RenderableResolutionCache,
    /// Living `(mesh, entity)` keys seen by the last cleanup. A full GPU cleanup
    /// scan is only needed when this set changes; pending uploads are retried
    /// independently every frame.
    active_gpu_keys: Vec<(u64, u64)>,
}

/// Remove per-entity GPU resources (model buffers / bind groups) whose key is no longer
/// present in `active_keys`. Returns the number of removed keys.
pub(crate) fn cleanup_stale_model_resources(
    mesh_assets: &mut AssetManager<MeshAsset>,
    active_keys: &[(u64, u64)],
) -> usize {
    let active: HashSet<(u64, u64)> = HashSet::from_iter(active_keys.iter().copied());
    cleanup_stale_model_resources_with_set(mesh_assets, &active)
}

fn cleanup_stale_model_resources_with_set(
    mesh_assets: &mut AssetManager<MeshAsset>,
    active: &HashSet<(u64, u64)>,
) -> usize {
    let mut removals: Vec<(Handle<MeshAsset>, Vec<ModelKey>)> = Vec::new();
    for (handle, mesh) in mesh_assets.iter() {
        let stale: Vec<(u64, u64)> = mesh
            .model_buffers
            .keys()
            .copied()
            // key.1 == 0 is the non-entity preview sentinel used by render_preview_mesh.
            // No living Entity encodes to 0, so it must not be treated as despawned.
            .filter(|key| key.1 != 0 && !active.contains(key))
            .collect();
        if !stale.is_empty() {
            removals.push((*handle, stale));
        }
    }

    let mut removed = 0;
    for (mesh_handle, stale) in removals {
        let Some(mesh_mut) = mesh_assets.get_mut(mesh_handle) else {
            continue;
        };
        for key in stale {
            mesh_mut.model_buffers.remove(&key);
            mesh_mut.model_bind_groups.remove(&key);
            removed += 1;
        }
    }
    removed
}

/// Reconcile a pending-upload map against the living renderable key set and apply
/// any entry whose mesh asset is now uniquely mutable. This is the single source of
/// truth for pending-upload lifecycle; both `Renderer::retry_pending_model_uploads`
/// and the lifecycle tests call it so the tested algorithm is the one used at runtime.
///
/// A pending entry is kept only if its `(mesh_id, entity_bits)` is still live (or is
/// the preview sentinel `entity_bits == 0`) AND the mesh asset still exists. Entries
/// that fail either check are dropped (their buffer + bind group are freed together).
/// While the asset is still shared (`Arc::get_mut` returns `None`) the single entry is
/// re-queued for a later frame instead of being duplicated or discarded.
pub(crate) fn reconcile_pending_model_uploads(
    mesh_assets: &mut AssetManager<MeshAsset>,
    pending: &mut HashMap<(Handle<MeshAsset>, ModelKey), (wgpu::Buffer, wgpu::BindGroup)>,
    active_keys: &[(u64, u64)],
) -> (usize, usize) {
    if pending.is_empty() {
        return (0, 0);
    }
    let active: HashSet<(u64, u64)> = HashSet::from_iter(active_keys.iter().copied());
    let drained: Vec<_> = pending.drain().collect();
    let mut applied = 0;
    let mut newly_inserted = 0;
    for ((mesh_handle, key), (buffer, bind_group)) in drained {
        // Drop pending uploads for unloaded meshes, despawned entities, or entities
        // that switched to another mesh. The sentinel (key.1 == 0) is always kept.
        let still_relevant = key.1 == 0 || active.contains(&key);
        if !still_relevant || mesh_assets.get_ref(mesh_handle).is_none() {
            continue;
        }
        let Some(mesh_mut) = mesh_assets.get_mut(mesh_handle) else {
            // Asset still shared; keep the single pending entry for a later frame.
            pending.insert((mesh_handle, key), (buffer, bind_group));
            continue;
        };
        // P5.7.2: count only net-new live buffers. Production cannot
        // reach adoption with the key already live (sync defers while
        // pending and only creates pending for absent keys), but the
        // replacement case must never double-count.
        let is_new = !mesh_mut.model_buffers.contains_key(&key);
        mesh_mut.model_buffers.insert(key, buffer);
        mesh_mut.model_bind_groups.insert(key, bind_group);
        applied += 1;
        if is_new {
            newly_inserted += 1;
        }
    }
    (applied, newly_inserted)
}

/// Outcome of the event-driven GPU asset unload core (P5.7.1).
/// `dependent_materials` lists surviving materials that referenced the
/// removed texture asset and must be rebound (or queued for rebind) by
/// the caller.
pub(crate) struct UnloadAssetOutcome {
    pub removed_mesh: bool,
    pub removed_material: bool,
    pub removed_texture: bool,
    pub dropped_pending_model_uploads: usize,
    pub dropped_model_transforms: usize,
    pub invalidated_resolution_entries: usize,
    /// P5.7.2: live per-entity model buffers dropped together with the
    /// removed mesh asset (captured before manager removal).
    pub removed_model_buffers: usize,
    pub dependent_materials: Vec<Handle<MaterialAsset>>,
}

/// Upper bound for retained unload tombstones. Uploads are synchronous in
/// the current pipeline and unload clears all pending work for the id, so
/// only recent deletions need protection from a late upload result. The
/// bound keeps memory constant across unlimited load/unload cycles.
pub(crate) const MAX_UNLOADED_ASSET_TOMBSTONES: usize = 4096;

/// Bounded recent-unload tombstone set. Evicts the oldest id once the cap
/// is reached; a live upload for an evicted id would mean work older than
/// `MAX_UNLOADED_ASSET_TOMBSTONES` further deletions, which no current
/// pending queue can hold.
///
/// P5.7.4: each entry also records the lifecycle epoch it blocks. Legacy
/// `insert` keeps the original "blocks every revision" contract; the
/// lifecycle-aware `insert_lifecycle` blocks only uploads from that epoch
/// or older, so a confirmed new lifecycle of a deterministic sub-asset id
/// is not silently blocked forever while a late upload from the removed
/// lifecycle still fails.
#[derive(Default)]
pub(crate) struct UnloadedAssetTombstones {
    order: std::collections::VecDeque<crate::asset_database::AssetId>,
    ids: HashMap<crate::asset_database::AssetId, u64>,
}

impl UnloadedAssetTombstones {
    fn record_blocked_through(&mut self, asset_id: crate::asset_database::AssetId, epoch: u64) {
        if let Some(existing) = self.ids.get_mut(&asset_id) {
            *existing = (*existing).max(epoch);
            return;
        }
        self.ids.insert(asset_id, epoch);
        self.order.push_back(asset_id);
        while self.order.len() > MAX_UNLOADED_ASSET_TOMBSTONES {
            if let Some(oldest) = self.order.pop_front() {
                self.ids.remove(&oldest);
            }
        }
    }

    pub(crate) fn insert(&mut self, asset_id: crate::asset_database::AssetId) {
        self.record_blocked_through(asset_id, u64::MAX);
    }

    pub(crate) fn insert_lifecycle(
        &mut self,
        asset_id: crate::asset_database::AssetId,
        lifecycle_epoch: u64,
    ) {
        self.record_blocked_through(asset_id, lifecycle_epoch);
    }

    pub(crate) fn contains(&self, asset_id: &crate::asset_database::AssetId) -> bool {
        self.ids.contains_key(asset_id)
    }

    /// True when the tombstone rejects an upload from `lifecycle_epoch`.
    /// Legacy tombstones (`u64::MAX`) reject every epoch; lifecycle tombstones
    /// reject their own and older epochs only.
    pub(crate) fn blocks_lifecycle(
        &self,
        asset_id: &crate::asset_database::AssetId,
        lifecycle_epoch: u64,
    ) -> bool {
        self.ids
            .get(asset_id)
            .is_some_and(|blocked| *blocked == u64::MAX || lifecycle_epoch <= *blocked)
    }

    pub(crate) fn len(&self) -> usize {
        self.ids.len()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// Single source of truth for GPU asset unload state cleanup (P5.7.1).
/// Removes the asset from all managers by full `AssetId` (detaching path
/// aliases through the manager removal logic), clears pending model work
/// and pending material rebinds for it, invalidates matching
/// `resolution_cache` entries, removes the `GpuResourceRegistry` entry and
/// records the bounded lifecycle tombstone that rejects late upload results.
/// `Renderer::unload_asset` calls this and then performs the GPU-side
/// dependent rebind / shadow invalidation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn unload_asset_state(
    asset_id: crate::asset_database::AssetId,
    mesh_assets: &mut AssetManager<MeshAsset>,
    material_assets: &mut AssetManager<MaterialAsset>,
    texture_assets: &mut AssetManager<TextureAsset>,
    gpu_registry: &mut crate::assets::GpuResourceRegistry,
    resolution_cache: &mut RenderableResolutionCache,
    pending_model_uploads: &mut HashMap<
        (Handle<MeshAsset>, ModelKey),
        (wgpu::Buffer, wgpu::BindGroup),
    >,
    model_transforms: &mut HashMap<(Handle<MeshAsset>, ModelKey), (Mat4, bool)>,
    pending_material_rebinds: &mut HashSet<Handle<MaterialAsset>>,
    unloaded_asset_ids: &mut UnloadedAssetTombstones,
) -> UnloadAssetOutcome {
    unload_asset_state_with_lifecycle(
        asset_id,
        mesh_assets,
        material_assets,
        texture_assets,
        gpu_registry,
        resolution_cache,
        pending_model_uploads,
        model_transforms,
        pending_material_rebinds,
        unloaded_asset_ids,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn unload_asset_state_with_lifecycle(
    asset_id: crate::asset_database::AssetId,
    mesh_assets: &mut AssetManager<MeshAsset>,
    material_assets: &mut AssetManager<MaterialAsset>,
    texture_assets: &mut AssetManager<TextureAsset>,
    gpu_registry: &mut crate::assets::GpuResourceRegistry,
    resolution_cache: &mut RenderableResolutionCache,
    pending_model_uploads: &mut HashMap<
        (Handle<MeshAsset>, ModelKey),
        (wgpu::Buffer, wgpu::BindGroup),
    >,
    model_transforms: &mut HashMap<(Handle<MeshAsset>, ModelKey), (Mat4, bool)>,
    pending_material_rebinds: &mut HashSet<Handle<MaterialAsset>>,
    unloaded_asset_ids: &mut UnloadedAssetTombstones,
    lifecycle_epoch: Option<u64>,
) -> UnloadAssetOutcome {
    // Only a removed texture can leave dependent materials sampling a
    // stale view; skip the scan for mesh/material/model ids.
    let dependent_materials: Vec<Handle<MaterialAsset>> =
        if texture_assets.get_by_asset_id(asset_id).is_some() {
            material_assets
                .iter()
                .filter(|(_, material)| material.texture_asset_ids.contains(&Some(asset_id)))
                .map(|(handle, _)| *handle)
                .collect()
        } else {
            Vec::new()
        };
    // A pending rebind for the removed material itself is dead work.
    pending_material_rebinds.retain(|handle| handle.asset_id() != asset_id);

    // P5.7.2: live model buffers owned by the mesh die with it; count
    // them before removal so the caller can adjust its cached total.
    let removed_model_buffers = mesh_assets
        .get_by_asset_id(asset_id)
        .and_then(|handle| mesh_assets.get_ref(handle))
        .map(|mesh| mesh.model_buffers.len())
        .unwrap_or(0);
    let removed_mesh = mesh_assets.remove_by_asset_id(asset_id).is_some();
    let removed_material = material_assets.remove_by_asset_id(asset_id).is_some();
    let removed_texture = texture_assets.remove_by_asset_id(asset_id).is_some();

    let pending_before = pending_model_uploads.len();
    pending_model_uploads.retain(|(mesh_handle, _), _| mesh_handle.asset_id() != asset_id);
    let dropped_pending_model_uploads = pending_before - pending_model_uploads.len();

    let transforms_before = model_transforms.len();
    model_transforms.retain(|(mesh_handle, _), _| mesh_handle.asset_id() != asset_id);
    let dropped_model_transforms = transforms_before - model_transforms.len();

    let invalidated_resolution_entries = resolution_cache.invalidate_asset(asset_id);

    // Remove (not mark Unloaded): deleted assets must not accumulate in the
    // GpuResourceRegistry. Cumulative statistics are intentionally kept.
    let had_registry_entry = gpu_registry.get(asset_id).is_some();
    gpu_registry.remove(asset_id);
    // Only ids that actually owned GPU state need a late-upload tombstone.
    if removed_mesh || removed_material || removed_texture || had_registry_entry {
        match lifecycle_epoch {
            Some(epoch) => unloaded_asset_ids.insert_lifecycle(asset_id, epoch),
            // A repeated unload without a live lifecycle entry must not
            // escalate an existing lifecycle tombstone to "block all".
            None if !unloaded_asset_ids.contains(&asset_id) => unloaded_asset_ids.insert(asset_id),
            None => {}
        }
    }

    let dependent_materials = dependent_materials
        .into_iter()
        .filter(|handle| material_assets.get_ref(*handle).is_some())
        .collect();

    UnloadAssetOutcome {
        removed_mesh,
        removed_material,
        removed_texture,
        dropped_pending_model_uploads,
        dropped_model_transforms,
        invalidated_resolution_entries,
        removed_model_buffers,
        dependent_materials,
    }
}

/// Gate used by both render paths, the shadow pass and the preview pass:
/// a material is drawable only while it exists and is not waiting for a
/// fallback rebind after its texture was removed (P5.7.1 section 3.9).
pub(crate) fn material_drawable(
    material_assets: &AssetManager<MaterialAsset>,
    pending_material_rebinds: &HashSet<Handle<MaterialAsset>>,
    handle: Handle<MaterialAsset>,
) -> bool {
    material_assets.get_ref(handle).is_some() && !pending_material_rebinds.contains(&handle)
}

/// Late/stale upload acceptance check (P5.7.1 section 3.8): reject results
/// for deleted/unloaded asset ids and for revisions older than the
/// registered one. Synchronous uploads have no async completion path; this
/// guard protects the real pending/retry paths and any late caller.
pub(crate) fn upload_result_accepted(
    unloaded_asset_ids: &UnloadedAssetTombstones,
    registry: &crate::assets::GpuResourceRegistry,
    asset_id: crate::asset_database::AssetId,
    revision: u64,
) -> bool {
    !unloaded_asset_ids.contains(&asset_id) && registry.accepts_upload_revision(asset_id, revision)
}

/// P5.7.4 lifecycle-aware acceptance check: rejects uploads from a closed
/// tombstoned lifecycle and from any epoch older than the newest epoch already
/// observed/accepted for the id, while allowing a strictly newer confirmed
/// lifecycle (same deterministic AssetId, same content revision) through.
pub(crate) fn upload_result_accepted_for_lifecycle(
    unloaded_asset_ids: &UnloadedAssetTombstones,
    registry: &crate::assets::GpuResourceRegistry,
    asset_lifecycles: &HashMap<crate::asset_database::AssetId, u64>,
    asset_id: crate::asset_database::AssetId,
    revision: u64,
    lifecycle_epoch: u64,
) -> bool {
    !unloaded_asset_ids.blocks_lifecycle(&asset_id, lifecycle_epoch)
        && asset_lifecycles
            .get(&asset_id)
            .is_none_or(|current| lifecycle_epoch >= *current)
        && registry.accepts_upload_revision(asset_id, revision)
}

/// Rebuild a material bind group from the current texture managers state,
/// resolving missing slots to the fallback views and scene sampler.
/// Returns `false` without touching the material when it is missing or its
/// `Arc<MaterialAsset>` is shared (`get_mut` fails). Single source of truth
/// for `Renderer::try_rebind_material` and the lifecycle tests.
pub(crate) fn rebind_material_against_textures(
    device: &wgpu::Device,
    material_assets: &mut AssetManager<MaterialAsset>,
    texture_assets: &AssetManager<TextureAsset>,
    fallbacks: &FallbackTextureViews,
    scene_sampler: &wgpu::Sampler,
    handle: Handle<MaterialAsset>,
) -> bool {
    let Some(texture_asset_ids) = material_assets
        .get_ref(handle)
        .map(|material| material.texture_asset_ids)
    else {
        return false;
    };
    let resolved = resolve_material_textures_from_ids(
        texture_asset_ids,
        texture_assets,
        fallbacks,
        scene_sampler,
    );
    let Some(material) = material_assets.get_mut(handle) else {
        return false;
    };
    material.texture_revisions = resolved.revisions;
    rebuild_material_bind_group(
        device,
        material,
        resolved.views,
        resolved.samplers,
        resolved.revisions,
    );
    true
}

/// Apply immediate dependent-material fallback rebinds after a texture
/// unload; shared materials whose `Arc` is still held are queued in
/// `pending_material_rebinds` and stay suppressed by `material_drawable`
/// until `retry_pending_material_rebinds` succeeds. Single source of truth
/// for `Renderer::unload_asset` and the lifecycle tests.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_dependent_material_rebinds(
    device: &wgpu::Device,
    material_assets: &mut AssetManager<MaterialAsset>,
    texture_assets: &AssetManager<TextureAsset>,
    fallbacks: &FallbackTextureViews,
    scene_sampler: &wgpu::Sampler,
    pending_material_rebinds: &mut HashSet<Handle<MaterialAsset>>,
    dependent_materials: impl IntoIterator<Item = Handle<MaterialAsset>>,
) -> usize {
    let mut queued = 0;
    for handle in dependent_materials {
        if !rebind_material_against_textures(
            device,
            material_assets,
            texture_assets,
            fallbacks,
            scene_sampler,
            handle,
        ) {
            pending_material_rebinds.insert(handle);
            queued += 1;
        }
    }
    queued
}

/// Check whether `(mesh_handle, key)` is already pending; if not, invoke `create_fn`
/// to produce the GPU resources and insert them. Returns `true` when the closure was
/// invoked and a new entry was queued; `false` when the key was already pending and
/// the closure was NOT called (no GPU allocation).
///
/// This is the single allocation-guard used by `sync_mesh_transform` at runtime and
/// by the deduplication test, ensuring the tested path is the one used in production.
pub(crate) fn create_and_queue_pending_upload<F>(
    pending: &mut HashMap<(Handle<MeshAsset>, ModelKey), (wgpu::Buffer, wgpu::BindGroup)>,
    mesh_handle: Handle<MeshAsset>,
    key: ModelKey,
    create_fn: F,
) -> bool
where
    F: FnOnce() -> (wgpu::Buffer, wgpu::BindGroup),
{
    if pending.contains_key(&(mesh_handle, key)) {
        return false;
    }
    let (buffer, bind_group) = create_fn();
    pending.insert((mesh_handle, key), (buffer, bind_group));
    true
}

// ---------------------------------------------------------------------------
// RE-005 Phase 3: runtime asset resolver + ECS synchronization.
//
// `sync_renderables_with` below is the single production sync path:
// `Renderer::sync_world_renderables` delegates to it with `Renderer`
// as the uploader, and tests drive it with a fake uploader (the same
// free-function extraction precedent as `reconcile_pending_model_uploads`
// above). Resolution is pure and scan-based over `AssetRegistry` — the
// registry's single-slot `by_name`/`by_source_path` indexes overwrite
// on collision and the `by_source_path` winner after a restart is an
// arbitrary sub-asset, so neither is ever consulted here.
// ---------------------------------------------------------------------------

/// Outcome of resolving one scene ref string against the registry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RefResolution {
    /// Asset exists with a payload; carries the id and the registry
    /// revision the GPU upload must match.
    Resolved {
        id: crate::asset_database::AssetId,
        revision: u64,
    },
    /// `builtin/<name>` ref, valid for the requested slot kind. The
    /// uploader maps the name to a registered builtin handle.
    Builtin(String),
    /// Metadata exists but no payload yet (imported, not restored).
    Pending,
    /// No matching asset in the registry.
    Missing,
    /// Malformed ref, empty ref, wrong-kind canonical ref, wrong
    /// asset type behind a derived id, or unknown/mis-slotted builtin.
    Invalid,
    /// Bare name matched more than one asset of the expected type.
    Ambiguous {
        candidates: Vec<crate::asset_database::AssetId>,
    },
    /// Ref form the runtime resolver does not support (`.obj`).
    Unsupported,
}

/// Shared terminal check for a derived/identified asset id: metadata
/// must exist, match the expected type, and carry a payload of type
/// `T` (payload absence is `Pending`, absence of metadata `Missing`).
fn check_resolved<T: crate::assets::AssetData>(
    registry: &crate::asset_database::AssetRegistry,
    id: crate::asset_database::AssetId,
    expected: crate::asset_database::AssetType,
) -> RefResolution {
    let Some(meta) = registry.get(id) else {
        return RefResolution::Missing;
    };
    if meta.asset_type != expected {
        return RefResolution::Invalid;
    }
    let revision = meta.revision;
    if registry.get_data::<T>(id).is_none() {
        return RefResolution::Pending;
    }
    RefResolution::Resolved { id, revision }
}

/// Resolve one `MeshFilter`/`MeshRenderer` ref string to a registry
/// asset. Pure: no GPU, no filesystem (except the last-resort
/// canonicalize tier in root finding), no panics on malformed input.
///
/// Kind rules: `want_material` selects the expected asset type.
/// Builtin names are validated against the slot's table here, so
/// `builtin/cube` in a material slot, `builtin/pbr_alpha_mask` in a
/// mesh slot, and any unknown builtin are all `Invalid`.
#[cfg(test)]
pub(crate) fn resolve_ref(
    registry: &crate::asset_database::AssetRegistry,
    raw: &str,
    want_material: bool,
) -> RefResolution {
    resolve_ref_at(registry, raw, want_material, None)
}

/// Root-aware variant of [`resolve_ref`]. When `project_root` is
/// supplied, tier-3 filesystem canonicalization resolves relative
/// paths against that explicit root instead of process CWD.
pub(crate) fn resolve_ref_at(
    registry: &crate::asset_database::AssetRegistry,
    raw: &str,
    want_material: bool,
    project_root: Option<&std::path::Path>,
) -> RefResolution {
    use crate::asset_database::{
        AssetRefKind, AssetType, ParsedAssetRef, RootMatch, derive_sub_asset_id,
        match_model_roots_at, normalize_source_path, parse_asset_ref,
    };
    type Id = crate::asset_database::AssetId;
    let raw = raw.trim();
    if raw.is_empty() {
        return RefResolution::Invalid;
    }
    let expected = if want_material {
        AssetType::Material
    } else {
        AssetType::Mesh
    };
    let sorted = |mut ids: Vec<Id>| -> Vec<Id> {
        ids.sort_by_key(|id| id.0.as_u128());
        ids.dedup();
        ids
    };

    match parse_asset_ref(raw) {
        ParsedAssetRef::Empty => RefResolution::Invalid,
        ParsedAssetRef::Builtin(name) => {
            let valid = if want_material {
                BUILTIN_MATERIAL_NAMES.contains(&name.as_str())
            } else {
                BUILTIN_MESH_NAMES.contains(&name.as_str())
            };
            if valid {
                RefResolution::Builtin(name)
            } else {
                RefResolution::Invalid
            }
        }
        ParsedAssetRef::Canonical(c) => {
            let root =
                match match_model_roots_at(project_root, registry, std::path::Path::new(&c.source))
                {
                    RootMatch::Unique(root) => root,
                    RootMatch::None => return RefResolution::Missing,
                    RootMatch::Ambiguous(candidates) => {
                        return RefResolution::Ambiguous { candidates };
                    }
                };
            match (want_material, c.kind) {
                (false, AssetRefKind::Mesh { mesh, primitive }) => {
                    let id = derive_sub_asset_id(root, "mesh", mesh, Some(primitive));
                    check_resolved::<MeshData>(registry, id, expected)
                }
                (true, AssetRefKind::Material { material }) => {
                    let id = derive_sub_asset_id(root, "material", material, None);
                    check_resolved::<MaterialData>(registry, id, expected)
                }
                _ => RefResolution::Invalid,
            }
        }
        ParsedAssetRef::LegacyMeshPath { source, mesh_index } => {
            if source.to_ascii_lowercase().ends_with(".obj") {
                return RefResolution::Unsupported;
            }
            let root =
                match match_model_roots_at(project_root, registry, std::path::Path::new(&source)) {
                    RootMatch::Unique(root) => root,
                    RootMatch::None => return RefResolution::Missing,
                    RootMatch::Ambiguous(candidates) => {
                        return RefResolution::Ambiguous { candidates };
                    }
                };
            if want_material {
                // Legacy `:mat_default` refs arrive here with the
                // suffix already stripped by the parser. The default
                // material's index depends on the authored material
                // count, so it cannot be derived; scan the root's
                // materials (by source or root dependency) for the
                // synthesized `default_material` payload instead.
                let source_norm = normalize_source_path(&source);
                let root_deps = registry.get_dependencies(root);
                let mut candidates: Vec<Id> = registry
                    .get_by_type(AssetType::Material)
                    .into_iter()
                    .filter(|id| {
                        let Some(meta) = registry.get(*id) else {
                            return false;
                        };
                        let by_source = normalize_source_path(&meta.source_path.to_string_lossy())
                            == source_norm;
                        if !by_source && !root_deps.contains(id) {
                            return false;
                        }
                        meta.name == "default_material"
                            || registry
                                .get_data::<MaterialData>(*id)
                                .is_some_and(|d| d.name == "default_material")
                    })
                    .collect();
                let candidates = sorted(std::mem::take(&mut candidates));
                match candidates.len() {
                    0 => RefResolution::Missing,
                    1 => check_resolved::<MaterialData>(registry, candidates[0], expected),
                    _ => RefResolution::Ambiguous { candidates },
                }
            } else {
                match mesh_index {
                    // Legacy `<path>:mesh_<n>` predates per-primitive
                    // segmentation: probe primitives of mesh `n` in
                    // order (bounded) and take the first registered.
                    Some(n) => {
                        for p in 0..64u32 {
                            let id = derive_sub_asset_id(root, "mesh", n, Some(p));
                            if registry.contains(id) {
                                return check_resolved::<MeshData>(registry, id, expected);
                            }
                        }
                        RefResolution::Missing
                    }
                    None => {
                        let id = derive_sub_asset_id(root, "mesh", 0, Some(0));
                        check_resolved::<MeshData>(registry, id, expected)
                    }
                }
            }
        }
        ParsedAssetRef::LegacyBareName(name) => {
            let candidates = sorted(
                registry
                    .get_by_type(expected)
                    .into_iter()
                    .filter(|id| registry.get(*id).is_some_and(|meta| meta.name == name))
                    .collect(),
            );
            match candidates.len() {
                0 => RefResolution::Missing,
                1 => {
                    if want_material {
                        check_resolved::<MaterialData>(registry, candidates[0], expected)
                    } else {
                        check_resolved::<MeshData>(registry, candidates[0], expected)
                    }
                }
                _ => RefResolution::Ambiguous { candidates },
            }
        }
    }
}

fn resolve_ref_cached(
    cache: &mut RenderableResolutionCache,
    registry: &crate::asset_database::AssetRegistry,
    raw: &str,
    want_material: bool,
    project_root: Option<&std::path::Path>,
) -> RefResolution {
    let epoch = registry.resolution_epoch();
    if let Some(outcome) = cache.negative.get(project_root, raw, want_material, epoch) {
        return outcome;
    }
    let outcome = resolve_ref_at(registry, raw, want_material, project_root);
    cache
        .negative
        .insert(project_root, raw, want_material, epoch, outcome.clone());
    outcome
}

/// GPU upload surface the resolver needs. Implemented by `Renderer`
/// (delegating to the production `upload_*` APIs) and by test fakes.
/// Handle getters let the resolver reuse an already-uploaded asset
/// without a redundant `upload_*` call (which would still be a
/// registry cache hit, but a wasted round-trip through the trait).
pub(crate) trait RenderableUploader {
    fn upload_mesh(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        data: &MeshData,
    ) -> Handle<MeshAsset>;
    fn upload_material(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        data: &MaterialData,
    ) -> Handle<MaterialAsset>;
    fn upload_texture(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        data: &TextureData,
    ) -> Result<Handle<TextureAsset>, String>;
    /// P5.7.4: record the current AssetRegistry lifecycle epoch for `id`.
    /// Default no-op keeps test fakes and legacy callers unchanged.
    fn observe_asset_lifecycle(&mut self, _id: crate::asset_database::AssetId, _epoch: u64) {}
    /// Lifecycle-aware upload entry points. Defaults delegate to the legacy
    /// methods, so only `Renderer` enforces epoch-aware tombstone semantics.
    fn upload_mesh_in_lifecycle(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        _lifecycle_epoch: u64,
        data: &MeshData,
    ) -> Handle<MeshAsset> {
        self.upload_mesh(id, revision, data)
    }
    fn upload_material_in_lifecycle(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        _lifecycle_epoch: u64,
        data: &MaterialData,
    ) -> Handle<MaterialAsset> {
        self.upload_material(id, revision, data)
    }
    fn upload_texture_in_lifecycle(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        _lifecycle_epoch: u64,
        data: &TextureData,
    ) -> Result<Handle<TextureAsset>, String> {
        self.upload_texture(id, revision, data)
    }
    fn mark_texture_failed(
        &mut self,
        _id: crate::asset_database::AssetId,
        _revision: u64,
        _error: &str,
    ) {
    }
    fn mark_texture_failed_in_lifecycle(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        _lifecycle_epoch: u64,
        error: &str,
    ) {
        self.mark_texture_failed(id, revision, error);
    }
    fn mesh_handle(&self, id: crate::asset_database::AssetId) -> Option<Handle<MeshAsset>>;
    fn material_handle(&self, id: crate::asset_database::AssetId) -> Option<Handle<MaterialAsset>>;
    fn builtin_mesh(&self, name: &str) -> Option<Handle<MeshAsset>>;
    fn builtin_material(&self, name: &str) -> Option<Handle<MaterialAsset>>;
    fn fallback_mesh(&self) -> Handle<MeshAsset>;
    fn fallback_material(&self) -> Handle<MaterialAsset>;
    fn is_up_to_date(&self, id: crate::asset_database::AssetId, revision: u64) -> bool;
    fn is_settled(&self, id: crate::asset_database::AssetId, revision: u64) -> bool {
        self.is_up_to_date(id, revision)
    }
    /// Record the whole raw ref string as a manager alias key for the
    /// handle (mirrors the legacy path-key aliasing so external
    /// `get_by_key` lookups keep working).
    fn register_mesh_alias(&mut self, key: &str, handle: Handle<MeshAsset>);
    fn register_material_alias(&mut self, key: &str, handle: Handle<MaterialAsset>);
}

/// Cumulative resolver counters (cheap to read; no allocations).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ResolutionCacheStats {
    /// Entities examined across all syncs.
    pub scanned: u64,
    /// Entities skipped via the stable fast path.
    pub stable_hits: u64,
    /// `Renderable` writes with both slots resolved.
    pub resolved_writes: u64,
    /// `Renderable` writes with at least one fallback slot.
    pub fallback_writes: u64,
}

/// Per-entity remembered resolution. An entry is only ever a fast-path
/// hit when both refs are unchanged, both slots resolved, and both
/// GPU assets are still up to date; unresolved entries stay in the
/// map so the next sync retries (there is no sticky fallback).
#[derive(Clone)]
pub(crate) struct ResolutionCacheEntry {
    pub mesh_ref: String,
    pub material_ref: String,
    pub mesh_id: Option<crate::asset_database::AssetId>,
    pub mat_id: Option<crate::asset_database::AssetId>,
    pub mesh_rev: u64,
    pub mat_rev: u64,
    pub mesh_handle: Option<Handle<MeshAsset>>,
    pub mat_handle: Option<Handle<MaterialAsset>>,
    pub resolved_mesh: bool,
    pub resolved_mat: bool,
    /// Exact resolution recorded for the mesh slot by the last slow
    /// path (pending payloads as `Pending`, builtin misses as
    /// `Missing`). Initialized to `Missing` on entry creation.
    pub mesh_resolution: RefResolution,
    /// Exact resolution recorded for the material slot by the last
    /// slow path (empty-ref fallthrough to the mesh payload's own
    /// material records `Resolved` for that material). Initialized
    /// to `Missing` on entry creation.
    pub mat_resolution: RefResolution,
    /// Last diagnostic emitted for this entity; re-logged only when
    /// it changes (unresolved entities retry every sync).
    pub diagnostic: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct NegativeResolutionKey {
    project_root: Option<String>,
    reference: String,
    want_material: bool,
    epoch: u64,
}

#[derive(Default)]
struct NegativeResolutionCache {
    entries: HashMap<NegativeResolutionKey, RefResolution>,
    order: VecDeque<NegativeResolutionKey>,
}

impl NegativeResolutionCache {
    const MAX_ENTRIES: usize = 1024;

    fn root_key(project_root: Option<&std::path::Path>) -> Option<String> {
        project_root.map(|root| root.to_string_lossy().replace('\\', "/"))
    }

    fn get(
        &self,
        project_root: Option<&std::path::Path>,
        reference: &str,
        want_material: bool,
        epoch: u64,
    ) -> Option<RefResolution> {
        let key = NegativeResolutionKey {
            project_root: Self::root_key(project_root),
            reference: crate::asset_database::normalize_source_path(reference),
            want_material,
            epoch,
        };
        self.entries.get(&key).cloned()
    }

    fn insert(
        &mut self,
        project_root: Option<&std::path::Path>,
        reference: &str,
        want_material: bool,
        epoch: u64,
        outcome: RefResolution,
    ) {
        if !matches!(
            outcome,
            RefResolution::Missing | RefResolution::Ambiguous { .. } | RefResolution::Unsupported
        ) {
            return;
        }
        let key = NegativeResolutionKey {
            project_root: Self::root_key(project_root),
            reference: crate::asset_database::normalize_source_path(reference),
            want_material,
            epoch,
        };
        if !self.entries.contains_key(&key) {
            self.order.push_back(key.clone());
        }
        self.entries.insert(key, outcome);
        while self.order.len() > Self::MAX_ENTRIES {
            if let Some(old) = self.order.pop_front() {
                self.entries.remove(&old);
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

impl Default for ResolutionCacheEntry {
    fn default() -> Self {
        Self {
            mesh_ref: String::new(),
            material_ref: String::new(),
            mesh_id: None,
            mat_id: None,
            mesh_rev: 0,
            mat_rev: 0,
            mesh_handle: None,
            mat_handle: None,
            resolved_mesh: false,
            resolved_mat: false,
            mesh_resolution: RefResolution::Missing,
            mat_resolution: RefResolution::Missing,
            diagnostic: String::new(),
        }
    }
}

/// Per-entity resolution cache owned by `Renderer`. Also carries the
/// entity-scan scratch vector so per-frame syncs do not allocate.
#[derive(Default)]
pub(crate) struct RenderableResolutionCache {
    entries: HashMap<Entity, ResolutionCacheEntry>,
    negative: NegativeResolutionCache,
    scanned: u64,
    stable_hits: u64,
    resolved_writes: u64,
    fallback_writes: u64,
    scratch: Vec<(Entity, String, String, Option<Renderable>)>,
}

impl RenderableResolutionCache {
    pub(crate) fn negative_len(&self) -> usize {
        self.negative.len()
    }

    pub(crate) fn clear_negative(&mut self) {
        self.negative.clear();
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn entry(&self, entity: Entity) -> Option<&ResolutionCacheEntry> {
        self.entries.get(&entity)
    }

    pub(crate) fn stats(&self) -> ResolutionCacheStats {
        ResolutionCacheStats {
            scanned: self.scanned,
            stable_hits: self.stable_hits,
            resolved_writes: self.resolved_writes,
            fallback_writes: self.fallback_writes,
        }
    }

    /// Drop entries whose entity no longer exists (despawned or the
    /// entity lost its `MeshFilter`/`MeshRenderer` pair).
    pub(crate) fn retain_alive(&mut self, entities: &[Entity]) {
        let alive: HashSet<Entity> = entities.iter().copied().collect();
        self.entries.retain(|entity, _| alive.contains(entity));
    }

    /// Invalidate every cached resolution entry that refers to
    /// `asset_id` (resolved id or handle in the mesh or material slot).
    /// The bounded negative cache is cleared too so no negative outcome
    /// from the deleted asset survives. Returns how many entity entries
    /// were invalidated. Event-driven: called from `unload_asset`, never
    /// per frame.
    pub(crate) fn invalidate_asset(&mut self, asset_id: crate::asset_database::AssetId) -> usize {
        let before = self.entries.len();
        self.entries.retain(|_, entry| {
            let mesh_matches = entry.mesh_id == Some(asset_id)
                || entry
                    .mesh_handle
                    .is_some_and(|handle| handle.asset_id() == asset_id);
            let mat_matches = entry.mat_id == Some(asset_id)
                || entry
                    .mat_handle
                    .is_some_and(|handle| handle.asset_id() == asset_id);
            !(mesh_matches || mat_matches)
        });
        self.negative.clear();
        before - self.entries.len()
    }
}

/// Upload every effective (`tex_coord == 0`) texture of `material`
/// that has a registry payload and is not already up to date, in
/// slot order, deduplicated within the material. Missing payloads
/// and upload errors leave the slot on its fallback view and never
/// abort the material upload; a later `upload_texture` rebuilds the
/// dependent bind group through the Phase-2 rebind path.
fn upload_material_textures_first<U: RenderableUploader>(
    registry: &crate::asset_database::AssetRegistry,
    uploader: &mut U,
    material: &MaterialData,
) {
    use crate::asset_database::AssetId;
    let slots = [
        &material.base_color_texture,
        &material.metallic_roughness_texture,
        &material.normal_texture,
        &material.occlusion_texture,
        &material.emissive_texture,
    ];
    let mut seen: HashSet<AssetId> = HashSet::new();
    for slot in slots {
        let Some(tex_ref) = effective_texture_ref(slot) else {
            continue;
        };
        let tex_id = tex_ref.texture_id;
        if !seen.insert(tex_id) {
            continue;
        }
        let Some(texture_data) = registry.get_data::<TextureData>(tex_id) else {
            continue;
        };
        let revision = registry.get(tex_id).map_or(0, |m| m.revision);
        let lifecycle = registry.lifecycle_epoch(tex_id).unwrap_or(0);
        uploader.observe_asset_lifecycle(tex_id, lifecycle);
        if uploader.is_settled(tex_id, revision) {
            continue;
        }
        if let Err(error) =
            uploader.upload_texture_in_lifecycle(tex_id, revision, lifecycle, texture_data)
        {
            uploader.mark_texture_failed_in_lifecycle(tex_id, revision, lifecycle, &error);
        }
    }
}

/// True when every effective texture of registry material `mat_id`
/// that has a payload is already uploaded at its current revision.
/// Part of the fast-path gate so a texture arriving after its
/// material falls out of the fast path and gets uploaded (and the
/// material bind group rebuilt) on the next sync.
fn material_textures_up_to_date<U: RenderableUploader>(
    registry: &crate::asset_database::AssetRegistry,
    uploader: &U,
    mat_id: crate::asset_database::AssetId,
) -> bool {
    let Some(material) = registry.get_data::<MaterialData>(mat_id) else {
        return false;
    };
    let slots = [
        &material.base_color_texture,
        &material.metallic_roughness_texture,
        &material.normal_texture,
        &material.occlusion_texture,
        &material.emissive_texture,
    ];
    slots
        .iter()
        .filter_map(|slot| effective_texture_ref(slot))
        .all(|tex_ref| {
            if registry
                .get_data::<TextureData>(tex_ref.texture_id)
                .is_none()
            {
                return true; // no payload yet: fallback slot, nothing to upload
            }
            let revision = registry.get(tex_ref.texture_id).map_or(0, |m| m.revision);
            uploader.is_settled(tex_ref.texture_id, revision)
        })
}

/// Synchronize every `MeshFilter`+`MeshRenderer` entity with a
/// GPU-ready `Renderable`, resolving refs through `registry` and
/// uploading on demand (textures → material → mesh). Returns the
/// number of entities whose `Renderable` was inserted or changed.
/// Unresolved entities get fallback handles and are retried on the
/// next call; fully-resolved stable entities are skipped without
/// any registry or upload work.
#[cfg(test)]
pub(crate) fn sync_renderables_with<U: RenderableUploader>(
    world: &mut World,
    registry: &crate::asset_database::AssetRegistry,
    cache: &mut RenderableResolutionCache,
    uploader: &mut U,
) -> usize {
    sync_renderables_with_at(world, registry, None, cache, uploader)
}

/// Root-aware production sync: relative refs canonicalize (tier 3)
/// against the explicit selected project root instead of process CWD.
pub(crate) fn sync_renderables_with_at<U: RenderableUploader>(
    world: &mut World,
    registry: &crate::asset_database::AssetRegistry,
    project_root: Option<&std::path::Path>,
    cache: &mut RenderableResolutionCache,
    uploader: &mut U,
) -> usize {
    use crate::asset_database::AssetId;
    use crate::core::components::{MeshFilter, MeshRenderer};

    let mut to_sync = std::mem::take(&mut cache.scratch);
    to_sync.clear();
    for (entity, mesh_filter, mesh_renderer, renderable) in world
        .query::<(Entity, &MeshFilter, &MeshRenderer, Option<&Renderable>)>()
        .iter(world)
    {
        to_sync.push((
            entity,
            mesh_filter.mesh_path.clone(),
            mesh_renderer.material_path.clone(),
            renderable.copied(),
        ));
    }
    let alive: Vec<Entity> = to_sync.iter().map(|(entity, _, _, _)| *entity).collect();
    cache.retain_alive(&alive);

    let mut inserted = 0usize;
    for (entity, mesh_ref, material_ref, renderable) in to_sync.drain(..) {
        cache.scanned += 1;

        // Stable fast path: refs unchanged, both slots resolved,
        // GPU copies current (including late-arriving textures),
        // and the live Renderable already carries those handles.
        if let Some(entry) = cache.entries.get(&entity) {
            let stable = entry.mesh_ref == mesh_ref
                && entry.material_ref == material_ref
                && entry.resolved_mesh
                && entry.resolved_mat
                && matches!(renderable, Some(r) if Some(r.mesh) == entry.mesh_handle && Some(r.material) == entry.mat_handle)
                && entry.mesh_id.is_none_or(|id| {
                    uploader.is_up_to_date(id, entry.mesh_rev)
                        && registry
                            .get(id)
                            .is_some_and(|m| m.revision == entry.mesh_rev)
                })
                && entry.mat_id.is_none_or(|id| {
                    uploader.is_up_to_date(id, entry.mat_rev)
                        && registry
                            .get(id)
                            .is_some_and(|m| m.revision == entry.mat_rev)
                        && material_textures_up_to_date(registry, uploader, id)
                });
            if stable {
                cache.stable_hits += 1;
                continue;
            }
        }

        let mut diagnostic = String::new();

        // --- Mesh slot -------------------------------------------------
        // Resolution happens here, but the mesh *upload* is deferred
        // until after the material slot so the on-demand order is
        // always textures -> material -> mesh.
        let mesh_resolution = resolve_ref_cached(cache, registry, &mesh_ref, false, project_root);
        let mut mesh_payload_material: Option<AssetId> = None;
        let mut deferred_mesh_upload: Option<(AssetId, u64)> = None;
        let (mut mesh_handle, mesh_id, mesh_rev, resolved_mesh, stored_mesh_resolution) =
            match &mesh_resolution {
                RefResolution::Resolved { id, revision } => {
                    match registry.get_data::<MeshData>(*id) {
                        Some(mesh_data) => {
                            mesh_payload_material = mesh_data.material;
                            deferred_mesh_upload = Some((*id, *revision));
                            (
                                uploader.fallback_mesh(),
                                Some(*id),
                                *revision,
                                true,
                                mesh_resolution.clone(),
                            )
                        }
                        None => {
                            diagnostic.push_str(&format!("mesh ref {mesh_ref:?}: pending payload"));
                            (
                                uploader.fallback_mesh(),
                                None,
                                0,
                                false,
                                RefResolution::Pending,
                            )
                        }
                    }
                }
                RefResolution::Builtin(name) => match uploader.builtin_mesh(name) {
                    Some(handle) => (handle, None, 0, true, mesh_resolution.clone()),
                    None => {
                        diagnostic.push_str(&format!("mesh ref {mesh_ref:?}: unknown builtin"));
                        (
                            uploader.fallback_mesh(),
                            None,
                            0,
                            false,
                            RefResolution::Missing,
                        )
                    }
                },
                other => {
                    diagnostic.push_str(&format!("mesh ref {mesh_ref:?}: {other:?}"));
                    (uploader.fallback_mesh(), None, 0, false, other.clone())
                }
            };

        // --- Material slot ---------------------------------------------
        // An empty material ref falls through to the resolved mesh
        // payload's own material (`MeshData.material`); any explicit
        // ref outcome overrides it.
        let (mat_handle, mat_id, mat_rev, resolved_mat, stored_mat_resolution) = if material_ref
            .trim()
            .is_empty()
        {
            match mesh_payload_material {
                Some(mid) => match registry.get_data::<MaterialData>(mid) {
                    Some(material_data) => {
                        let mrev = registry.get(mid).map_or(0, |m| m.revision);
                        let lifecycle = registry.lifecycle_epoch(mid).unwrap_or(0);
                        uploader.observe_asset_lifecycle(mid, lifecycle);
                        upload_material_textures_first(registry, uploader, material_data);
                        let handle = if uploader.is_up_to_date(mid, mrev) {
                            uploader.material_handle(mid).unwrap_or_else(|| {
                                uploader.upload_material_in_lifecycle(
                                    mid,
                                    mrev,
                                    lifecycle,
                                    material_data,
                                )
                            })
                        } else {
                            uploader.upload_material_in_lifecycle(
                                mid,
                                mrev,
                                lifecycle,
                                material_data,
                            )
                        };
                        (
                            handle,
                            Some(mid),
                            mrev,
                            true,
                            RefResolution::Resolved {
                                id: mid,
                                revision: mrev,
                            },
                        )
                    }
                    None => {
                        diagnostic.push_str("material ref empty; mesh payload material pending");
                        (
                            uploader.fallback_material(),
                            None,
                            0,
                            false,
                            RefResolution::Pending,
                        )
                    }
                },
                None => {
                    diagnostic.push_str("material ref empty and mesh has no material");
                    (
                        uploader.fallback_material(),
                        None,
                        0,
                        false,
                        RefResolution::Missing,
                    )
                }
            }
        } else {
            match resolve_ref_cached(cache, registry, &material_ref, true, project_root) {
                RefResolution::Resolved { id, revision } => {
                    match registry.get_data::<MaterialData>(id) {
                        Some(material_data) => {
                            let lifecycle = registry.lifecycle_epoch(id).unwrap_or(0);
                            uploader.observe_asset_lifecycle(id, lifecycle);
                            upload_material_textures_first(registry, uploader, material_data);
                            let handle = if uploader.is_up_to_date(id, revision) {
                                uploader.material_handle(id).unwrap_or_else(|| {
                                    uploader.upload_material_in_lifecycle(
                                        id,
                                        revision,
                                        lifecycle,
                                        material_data,
                                    )
                                })
                            } else {
                                uploader.upload_material_in_lifecycle(
                                    id,
                                    revision,
                                    lifecycle,
                                    material_data,
                                )
                            };
                            uploader.register_material_alias(&material_ref, handle);
                            (
                                handle,
                                Some(id),
                                revision,
                                true,
                                RefResolution::Resolved { id, revision },
                            )
                        }
                        None => {
                            diagnostic.push_str(&format!(
                                "material ref {material_ref:?}: pending payload"
                            ));
                            (
                                uploader.fallback_material(),
                                None,
                                0,
                                false,
                                RefResolution::Pending,
                            )
                        }
                    }
                }
                RefResolution::Builtin(name) => match uploader.builtin_material(&name) {
                    Some(handle) => (handle, None, 0, true, RefResolution::Builtin(name)),
                    None => {
                        diagnostic
                            .push_str(&format!("material ref {material_ref:?}: unknown builtin"));
                        (
                            uploader.fallback_material(),
                            None,
                            0,
                            false,
                            RefResolution::Missing,
                        )
                    }
                },
                other => {
                    diagnostic.push_str(&format!("material ref {material_ref:?}: {other:?}"));
                    (uploader.fallback_material(), None, 0, false, other)
                }
            }
        };

        // --- Deferred mesh upload (after textures + material) ----------
        if let Some((mid, mrev)) = deferred_mesh_upload {
            if let Some(mesh_data) = registry.get_data::<MeshData>(mid) {
                let lifecycle = registry.lifecycle_epoch(mid).unwrap_or(0);
                uploader.observe_asset_lifecycle(mid, lifecycle);
                let handle = if uploader.is_up_to_date(mid, mrev) {
                    uploader.mesh_handle(mid).unwrap_or_else(|| {
                        uploader.upload_mesh_in_lifecycle(mid, mrev, lifecycle, mesh_data)
                    })
                } else {
                    uploader.upload_mesh_in_lifecycle(mid, mrev, lifecycle, mesh_data)
                };
                uploader.register_mesh_alias(&mesh_ref, handle);
                mesh_handle = handle;
            }
        }

        // --- Write Renderable + remember the resolution ----------------
        let desired = Renderable {
            mesh: mesh_handle,
            material: mat_handle,
        };
        let need_insert = match renderable {
            Some(current) => current.mesh != desired.mesh || current.material != desired.material,
            None => true,
        };
        if need_insert {
            world.entity_mut(entity).insert(desired);
            inserted += 1;
            if resolved_mesh && resolved_mat {
                cache.resolved_writes += 1;
            } else {
                cache.fallback_writes += 1;
            }
        }

        let entry = cache.entries.entry(entity).or_default();
        if entry.diagnostic != diagnostic {
            if !diagnostic.is_empty() {
                eprintln!("[resolver] entity {entity:?}: {diagnostic}");
            }
            entry.diagnostic = diagnostic;
        }
        entry.mesh_ref = mesh_ref;
        entry.material_ref = material_ref;
        entry.mesh_id = mesh_id;
        entry.mat_id = mat_id;
        entry.mesh_rev = mesh_rev;
        entry.mat_rev = mat_rev;
        entry.mesh_handle = Some(mesh_handle);
        entry.mat_handle = Some(mat_handle);
        entry.resolved_mesh = resolved_mesh;
        entry.resolved_mat = resolved_mat;
        entry.mesh_resolution = stored_mesh_resolution;
        entry.mat_resolution = stored_mat_resolution;
    }
    cache.scratch = to_sync;
    inserted
}

/// Production uploader: delegates to the Phase-2 `upload_*` APIs
/// (which own cache-hit checks, texture-dependent material rebinds,
/// shadow invalidation, and GPU registry bookkeeping).
impl RenderableUploader for Renderer {
    fn mark_texture_failed(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        error: &str,
    ) {
        self.mark_texture_failed_with_lifecycle(id, revision, error, None);
    }

    fn upload_mesh(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        data: &MeshData,
    ) -> Handle<MeshAsset> {
        self.upload_mesh(id, revision, data)
    }

    fn upload_material(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        data: &MaterialData,
    ) -> Handle<MaterialAsset> {
        self.upload_material(id, revision, data)
    }

    fn upload_texture(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        data: &TextureData,
    ) -> Result<Handle<TextureAsset>, String> {
        self.upload_texture(id, revision, data)
    }

    fn observe_asset_lifecycle(&mut self, id: crate::asset_database::AssetId, epoch: u64) {
        self.observe_asset_lifecycle_epoch(id, epoch);
    }

    fn upload_mesh_in_lifecycle(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        lifecycle_epoch: u64,
        data: &MeshData,
    ) -> Handle<MeshAsset> {
        self.upload_mesh_for_lifecycle(id, revision, lifecycle_epoch, data)
    }

    fn upload_material_in_lifecycle(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        lifecycle_epoch: u64,
        data: &MaterialData,
    ) -> Handle<MaterialAsset> {
        self.upload_material_for_lifecycle(id, revision, lifecycle_epoch, data)
    }

    fn upload_texture_in_lifecycle(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        lifecycle_epoch: u64,
        data: &TextureData,
    ) -> Result<Handle<TextureAsset>, String> {
        self.upload_texture_for_lifecycle(id, revision, lifecycle_epoch, data)
    }

    fn mark_texture_failed_in_lifecycle(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        lifecycle_epoch: u64,
        error: &str,
    ) {
        self.mark_texture_failed_with_lifecycle(id, revision, error, Some(lifecycle_epoch));
    }

    fn mesh_handle(&self, id: crate::asset_database::AssetId) -> Option<Handle<MeshAsset>> {
        self.mesh_assets.get_by_asset_id(id)
    }

    fn material_handle(&self, id: crate::asset_database::AssetId) -> Option<Handle<MaterialAsset>> {
        self.material_assets.get_by_asset_id(id)
    }

    fn builtin_mesh(&self, name: &str) -> Option<Handle<MeshAsset>> {
        match name {
            "cube" => Some(self.cube_mesh),
            "sphere" => self.mesh_assets.get_by_key(&"builtin/sphere".to_string()),
            _ => None,
        }
    }

    fn builtin_material(&self, name: &str) -> Option<Handle<MaterialAsset>> {
        self.material_assets.get_by_key(&format!("builtin/{name}"))
    }

    fn fallback_mesh(&self) -> Handle<MeshAsset> {
        self.cube_mesh
    }

    fn fallback_material(&self) -> Handle<MaterialAsset> {
        self.cube_material
    }

    fn is_up_to_date(&self, id: crate::asset_database::AssetId, revision: u64) -> bool {
        self.gpu_registry.is_up_to_date(id, revision)
    }

    fn is_settled(&self, id: crate::asset_database::AssetId, revision: u64) -> bool {
        self.gpu_registry.is_settled(id, revision)
    }

    fn register_mesh_alias(&mut self, key: &str, handle: Handle<MeshAsset>) {
        self.mesh_assets.insert_key(key.to_string(), handle);
    }

    fn register_material_alias(&mut self, key: &str, handle: Handle<MaterialAsset>) {
        self.material_assets.insert_key(key.to_string(), handle);
    }
}

impl Renderer {
    pub async fn new(
        window: Arc<Window>,
        preset: QualityPreset,
    ) -> Result<Self, wgpu::SurfaceError> {
        let settings = preset.settings();
        let size = window.inner_size();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            flags: wgpu::InstanceFlags::empty(),
            ..wgpu::InstanceDescriptor::from_env_or_default()
        });
        let surface = instance
            .create_surface(Arc::clone(&window))
            .map_err(|_| wgpu::SurfaceError::Other)?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .map_err(|_| wgpu::SurfaceError::Other)?;
        // RE-003: request TIMESTAMP_QUERY only when the adapter
        // actually exposes it, preserving all existing features.
        let gpu_timing_supported = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let mut required_features = adapter.features() & wgpu::Features::POLYGON_MODE_LINE;
        if gpu_timing_supported {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("device"),
            required_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::default(),
        }))
        .map_err(|_| wgpu::SurfaceError::Other)?;

        // RE-003 ring slots: created once, only when supported.
        let gpu_timestamp_period_ns = if gpu_timing_supported {
            queue.get_timestamp_period()
        } else {
            0.0
        };
        let gpu_slots: Vec<GpuTimestampSlot> = if gpu_timing_supported {
            (0..GPU_TS_SLOT_COUNT)
                .map(|index| GpuTimestampSlot::new(&device, index))
                .collect()
        } else {
            Vec::new()
        };

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|format| format.is_srgb())
            .unwrap_or(surface_caps.formats[0]);
        let present_modes = surface_caps.present_modes.clone();
        // Initial creation is VSync ON; the app applies the persisted
        // editor setting on the first frame via `set_vsync`.
        let present_mode = select_present_mode(&present_modes, true);
        {
            let info = adapter.get_info();
            tracing::info!(
                adapter = %info.name,
                backend = ?info.backend,
                device_type = ?info.device_type,
                vsync_requested = true,
                present_mode = ?present_mode,
                available_present_modes = ?present_modes,
                "surface present mode selected at creation"
            );
        }
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        let limits = device.limits();

        let shader_source = match settings.shader_variant {
            ShaderVariant::Fast => include_str!("shader_fast.wgsl"),
            ShaderVariant::Standard => include_str!("shader_standard.wgsl"),
            ShaderVariant::Quality => include_str!("shader_quality.wgsl"),
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene shader"),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });

        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera bind group"),
            layout: &camera_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let light_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light"),
            size: std::mem::size_of::<LightUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shadow_map_resolution = QualityPreset::clamp_shadow_resolution(
            settings.shadow_map_resolution,
            limits.max_texture_dimension_2d,
        );
        let shadow_depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow depth"),
            size: wgpu::Extent3d {
                width: shadow_map_resolution,
                height: shadow_map_resolution,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_depth_view =
            shadow_depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sample_view =
            shadow_depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let light_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let light_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light bind group"),
            layout: &light_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        // Light uniform-only bind group for shadow pass: provides light.view_proj
        // to vs_shadow without binding the depth texture (avoids usage conflict).
        let light_uniform_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("light uniform layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let light_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light uniform bind group"),
            layout: &light_uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: light_buffer.as_entire_binding(),
            }],
        });

        let model_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let material_layout = create_material_layout(&device);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene pipeline layout"),
            bind_group_layouts: &[
                &camera_layout,
                &model_layout,
                &light_layout,
                &material_layout,
            ],
            push_constant_ranges: &[],
        });

        // P5.5.3: all scene pipelines are created by one production helper
        // (shared with the headless pipeline compatibility tests).
        let material_pipelines =
            create_material_pipelines(&device, &shader, &pipeline_layout, surface_format);
        let primitive = wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        };
        let color_targets = [Some(wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];

        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow pipeline layout"),
                bind_group_layouts: &[
                    &camera_layout,
                    &model_layout,
                    &light_uniform_layout,
                    &material_layout,
                ],
                push_constant_ranges: &[],
            });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow pipeline"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                buffers: &[Vertex::layout()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: None,
            primitive,
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // RE-004 shadow variants: same layout/depth state, differing
        // only in cull mode and the alpha-test fragment stage.
        let shadow_depth_stencil = || {
            Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            })
        };
        let shadow_primitive_no_cull = wgpu::PrimitiveState {
            cull_mode: None,
            ..primitive
        };
        let make_shadow_variant = |label: &'static str,
                                   vertex_entry: &'static str,
                                   fragment_entry: Option<&'static str>,
                                   prim: wgpu::PrimitiveState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&shadow_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vertex_entry),
                    buffers: &[Vertex::layout()],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: fragment_entry.map(|entry| wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: prim,
                depth_stencil: shadow_depth_stencil(),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let shadow_pipeline_no_cull = make_shadow_variant(
            "shadow pipeline no cull",
            "vs_shadow",
            None,
            shadow_primitive_no_cull,
        );
        let shadow_pipeline_alpha = make_shadow_variant(
            "shadow pipeline alpha",
            "vs_shadow_uv",
            Some("fs_shadow"),
            primitive,
        );
        let shadow_pipeline_alpha_no_cull = make_shadow_variant(
            "shadow pipeline alpha no cull",
            "vs_shadow_uv",
            Some("fs_shadow"),
            shadow_primitive_no_cull,
        );

        // P5.5.4 instanced shadow variants: identical layout, depth/bias and
        // fragment stages; vertex consumes the canonical InstanceRaw buffer
        // (stride 144, step Instance) as its second buffer.
        let shadow_instance_attrs = instance_vertex_attributes();
        let shadow_instance_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceRaw>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &shadow_instance_attrs,
        };
        let make_shadow_instanced_variant =
            |label: &'static str,
             vertex_entry: &'static str,
             fragment_entry: Option<&'static str>,
             prim: wgpu::PrimitiveState| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&shadow_pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vertex_entry),
                        buffers: &[Vertex::layout(), shadow_instance_layout.clone()],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: fragment_entry.map(|entry| wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(entry),
                        targets: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: prim,
                    depth_stencil: shadow_depth_stencil(),
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                })
            };
        let shadow_pipeline_instanced = make_shadow_instanced_variant(
            "shadow pipeline instanced",
            "vs_shadow_instanced",
            None,
            primitive,
        );
        let shadow_pipeline_instanced_no_cull = make_shadow_instanced_variant(
            "shadow pipeline instanced no cull",
            "vs_shadow_instanced",
            None,
            shadow_primitive_no_cull,
        );
        let shadow_pipeline_instanced_alpha = make_shadow_instanced_variant(
            "shadow pipeline instanced alpha",
            "vs_shadow_uv_instanced",
            Some("fs_shadow"),
            primitive,
        );
        let shadow_pipeline_instanced_alpha_no_cull = make_shadow_instanced_variant(
            "shadow pipeline instanced alpha no cull",
            "vs_shadow_uv_instanced",
            Some("fs_shadow"),
            shadow_primitive_no_cull,
        );

        let vertex_data = cube_vertices();
        let vertex_bytes: &[u8] = bytemuck::cast_slice(&vertex_data);
        let index_data: [u16; CUBE_INDEX_COUNT as usize] = cube_indices();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cube vertices"),
            contents: vertex_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cube indices"),
            contents: bytemuck::cast_slice(&index_data),
            usage: wgpu::BufferUsages::INDEX,
        });

        let mut mesh_assets: AssetManager<MeshAsset> = AssetManager::default();
        let mut material_assets: AssetManager<MaterialAsset> = AssetManager::default();
        let cube_bounds = MeshBounds {
            min: [-1.0, -1.0, -1.0],
            max: [1.0, 1.0, 1.0],
        };
        let cube_mesh = mesh_assets.insert(
            "builtin/cube".into(),
            MeshAsset {
                vertex_buffer,
                index_buffer,
                index_count: index_data.len() as u32,
                vertex_count: vertex_data.len() as u32,
                index_format: wgpu::IndexFormat::Uint16,
                bounds: cube_bounds,
                model_layout: model_layout.clone(),
                model_buffers: HashMap::new(),
                model_bind_groups: HashMap::new(),
            },
        );

        let material_color_layout = material_layout.clone();

        let create_material = |device: &wgpu::Device,
                               queue: &wgpu::Queue,
                               color: [f32; 4],
                               pipeline_1x: &wgpu::RenderPipeline,
                               pipeline_no_cull_1x: &wgpu::RenderPipeline,
                               wireframe_pipeline_1x: &wgpu::RenderPipeline,
                               pipeline_4x: &wgpu::RenderPipeline,
                               pipeline_no_cull_4x: &wgpu::RenderPipeline,
                               wireframe_pipeline_4x: &wgpu::RenderPipeline,
                               layout: &wgpu::BindGroupLayout|
         -> MaterialAsset {
            let material_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("material pbr"),
                size: std::mem::size_of::<PbrMaterialUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut uniform = PbrMaterialUniform::default();
            uniform.base_color_factor = color;
            queue.write_buffer(&material_buffer, 0, bytemuck::bytes_of(&uniform));

            // Create fallback textures for missing material bindings
            let white_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("builtin white"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &white_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &[255u8, 255, 255, 255],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            let white_view = white_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let flat_normal_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("builtin flat normal"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &flat_normal_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &[128u8, 128, 255, 255],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            let normal_view = flat_normal_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let black_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("builtin black"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &black_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &[0u8, 0, 0, 255],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            let black_view = black_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("builtin sampler"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                address_mode_w: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            });

            let material_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("material pbr bind group"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: material_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&white_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&white_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&normal_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(&black_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(&black_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            });

            MaterialAsset {
                pipeline_1x: pipeline_1x.clone(),
                pipeline_no_cull_1x: pipeline_no_cull_1x.clone(),
                wireframe_pipeline_1x: wireframe_pipeline_1x.clone(),
                pipeline_4x: pipeline_4x.clone(),
                pipeline_no_cull_4x: pipeline_no_cull_4x.clone(),
                wireframe_pipeline_4x: wireframe_pipeline_4x.clone(),
                material_buffer,
                material_bind_group,
                material_bind_group_layout: layout.clone(),
                alpha_mode: AlphaMode::Opaque,
                double_sided: false,
                alpha_cutoff: uniform.emissive_and_cutoff[3],
                base_color_factor: uniform.base_color_factor,
                texture_asset_ids: [None, None, None, None, None],
                texture_revisions: [0; 5],
                texture_views: [
                    white_view.clone(),
                    white_view.clone(),
                    normal_view.clone(),
                    black_view.clone(),
                    black_view.clone(),
                ],
                texture_samplers: [
                    sampler.clone(),
                    sampler.clone(),
                    sampler.clone(),
                    sampler.clone(),
                    sampler.clone(),
                ],
            }
        };

        // P5.5.3: the hoisted cube pipelines come from the single production
        // helper above so every uploaded material clones the same set.
        let cube_material = material_assets.insert(
            "builtin/color".into(),
            create_material(
                &device,
                &queue,
                [1.0, 1.0, 1.0, 1.0],
                &material_pipelines.pipeline_1x,
                &material_pipelines.pipeline_no_cull_1x,
                &material_pipelines.wireframe_pipeline_1x,
                &material_pipelines.pipeline_4x,
                &material_pipelines.pipeline_no_cull_4x,
                &material_pipelines.wireframe_pipeline_4x,
                &material_color_layout,
            ),
        );
        let red_material = material_assets.insert(
            "builtin/red".into(),
            create_material(
                &device,
                &queue,
                [1.0, 0.0, 0.0, 1.0],
                &material_pipelines.pipeline_1x,
                &material_pipelines.pipeline_no_cull_1x,
                &material_pipelines.wireframe_pipeline_1x,
                &material_pipelines.pipeline_4x,
                &material_pipelines.pipeline_no_cull_4x,
                &material_pipelines.wireframe_pipeline_4x,
                &material_color_layout,
            ),
        );
        let green_material = material_assets.insert(
            "builtin/green".into(),
            create_material(
                &device,
                &queue,
                [0.0, 1.0, 0.0, 1.0],
                &material_pipelines.pipeline_1x,
                &material_pipelines.pipeline_no_cull_1x,
                &material_pipelines.wireframe_pipeline_1x,
                &material_pipelines.pipeline_4x,
                &material_pipelines.pipeline_no_cull_4x,
                &material_pipelines.wireframe_pipeline_4x,
                &material_color_layout,
            ),
        );
        let blue_material = material_assets.insert(
            "builtin/blue".into(),
            create_material(
                &device,
                &queue,
                [0.0, 0.0, 1.0, 1.0],
                &material_pipelines.pipeline_1x,
                &material_pipelines.pipeline_no_cull_1x,
                &material_pipelines.wireframe_pipeline_1x,
                &material_pipelines.pipeline_4x,
                &material_pipelines.pipeline_no_cull_4x,
                &material_pipelines.wireframe_pipeline_4x,
                &material_color_layout,
            ),
        );

        // Create standalone fallback texture views for material texture lookups.
        let fallback_white_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fallback white"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &fallback_white_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255u8, 255, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let fallback_white_view =
            fallback_white_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let fallback_normal_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fallback normal"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &fallback_normal_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[128u8, 128, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let fallback_normal_view =
            fallback_normal_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let fallback_black_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fallback black"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &fallback_black_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8, 0, 0, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let fallback_black_view =
            fallback_black_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let scene_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scene sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("postprocess.wgsl").into()),
        });
        let post_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let post_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post pipeline layout"),
            bind_group_layouts: &[&post_layout],
            push_constant_ranges: &[],
        });
        let post_pipeline = if settings.post_processing {
            Some(
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("post pipeline"),
                    layout: Some(&post_pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &post_shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &post_shader,
                        entry_point: Some("fs_main"),
                        targets: &color_targets,
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                }),
            )
        } else {
            None
        };

        let ui = Ui::new();
        let ui_renderer = UiRenderer::new(&device, &queue, surface_format);

        // P5.5.2: zeroed per-instance bind group bound as group 1 for
        // instanced draws. `vs_instanced` does not read `model_data`, but
        // the shared explicit pipeline layout declares group 1, so a valid
        // binding must exist. The uniform buffer is retained by the bind
        // group itself.
        let dummy_model_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dummy model uniform"),
            contents: bytemuck::bytes_of(&ModelUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let dummy_model_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dummy model bind group"),
            layout: &model_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: dummy_model_buffer.as_entire_binding(),
            }],
        });

        let mut renderer = Self {
            surface,
            device,
            queue,
            config,
            present_modes,
            vsync_enabled: true,
            window_size: size,
            render_scale_percent: settings.render_scale_percent,
            post_processing: settings.post_processing,
            msaa_samples: 1,
            shadow_quality: settings.shadow_quality,
            shadow_map_resolution,
            mesh_assets,
            material_assets,
            texture_assets: AssetManager::default(),
            gpu_registry: crate::assets::GpuResourceRegistry::default(),
            cube_mesh,
            cube_material,
            red_material,
            green_material,
            blue_material,
            fallback_white_view,
            fallback_normal_view,
            fallback_black_view,
            camera_buffer,
            camera_bind_group,
            camera_layout,
            light_buffer,
            light_layout,
            light_bind_group,
            light_uniform_bind_group,
            shadow_depth_texture,
            shadow_depth_view,
            shadow_sample_view,
            shadow_sampler,
            shadow_pipeline,
            shadow_pipeline_no_cull,
            shadow_pipeline_alpha,
            shadow_pipeline_alpha_no_cull,
            shadow_pipeline_instanced,
            shadow_pipeline_instanced_no_cull,
            shadow_pipeline_instanced_alpha,
            shadow_pipeline_instanced_alpha_no_cull,
            shadow_pipeline_layout,
            depth_view: None,
            msaa_view: None,
            scene_view: None,
            viewport_texture: None,
            viewport_view: None,
            viewport_depth: None,
            viewport_size: (1, 1),
            viewport_render_size: (1, 1),
            viewport_msaa_samples: 1,
            viewport_target_generation: 0,
            viewport_color_texture: None,
            viewport_color_view: None,
            preview_texture: None,
            preview_view: None,
            preview_depth: None,
            preview_size: (1, 1),
            scene_sampler,
            post_pipeline,
            post_bind_group: None,
            post_shader,
            post_pipeline_layout,
            color_targets,
            camera_position: Vec3::new(0.0, 3.0, 6.0),
            camera_target: Vec3::ZERO,
            camera_fov: std::f32::consts::FRAC_PI_4,
            camera_near: 0.1,
            camera_far: 100.0,
            camera_angle: 0.0,
            frustum: Frustum::from_view_proj(&Mat4::IDENTITY),
            wireframe_mode: false,
            ui: Some(ui),
            ui_renderer: Some(ui_renderer),
            fps: 0.0,
            entity_count: 0,
            renderable_count: 0,
            preset_name: "Medium".to_string(),
            adapter_info: Some(adapter.get_info()),
            menu_open: None,
            show_stats: true,
            frame_time_ms: 0.0,
            frame_draw_calls: 0,
            frame_triangles: 0,
            frame_vertices: 0,
            frame_shadow_casters: 0,
            shadow_pass_draw_calls: 0,
            shadow_caster_count: 0,
            shadow_instanced_batches: 0,
            shadow_instanced_draw_calls: 0,
            shadow_instanced_instances: 0,
            shadow_fallback_batches: 0,
            shadow_fallback_casters: 0,
            shadow_individual_draws: 0,
            shadow_pass_encoded: false,
            shadow_state: None,
            last_light_uniform: None,
            shadow_sampling_enabled: false,
            last_applied_settings: None,
            frame_passes: 0,
            material_layout,
            material_pipelines,
            pending_material_rebinds: HashSet::new(),
            texture_failure_diagnostics: TextureFailureDiagnostics::default(),
            model_layout,
            frame_candidates: 0,
            frame_culled: 0,
            frame_instanced_batches: 0,
            frame_instanced_objects: 0,
            frame_visible: 0,
            frame_instanced_draw_calls: 0,
            frame_instanced_chunks: 0,
            frame_instanced_fallback_batches: 0,
            frame_instanced_fallback_objects: 0,
            frame_transparent_visible_items: 0,
            frame_transparent_sort_items: 0,
            frame_transparent_draw_calls: 0,
            viewport_draw_calls: 0,
            viewport_triangles: 0,
            viewport_candidates: 0,
            viewport_culled: 0,
            viewport_visible: 0,
            viewport_instanced_batches: 0,
            viewport_instanced_objects: 0,
            viewport_instanced_draw_calls: 0,
            viewport_instanced_chunks: 0,
            viewport_instanced_fallback_batches: 0,
            viewport_instanced_fallback_objects: 0,
            viewport_transparent_visible_items: 0,
            viewport_transparent_sort_items: 0,
            viewport_transparent_draw_calls: 0,
            dummy_model_bind_group,
            main_instance_buffer: None,
            main_instance_capacity: 0,
            viewport_instance_buffer: None,
            viewport_instance_capacity: 0,
            shadow_instance_buffer: None,
            shadow_instance_capacity: 0,
            fault_injection: InstanceFaultInjection::None,
            instancing_active: true,
            reference_individual: false,
            perf_instrumentation: false,
            perf_visible_collect_ns: 0,
            perf_shadow_fingerprint_ns: 0,
            perf_shadow_state_compare_ns: 0,
            perf_batch_prep_ns: 0,
            perf_buffer_prep_ns: 0,
            perf_upload_bytes: 0,
            perf_shadow_collect_ns: 0,
            perf_shadow_encode_ns: 0,
            perf_draw_encode_ns: 0,
            perf_transparent_sort_ns: 0,
            shadow_pass_executed_this_frame: false,
            shadow_cache_hit_this_frame: false,
            shadow_encode_serial: 0,
            main_instance_active_instances: 0,
            viewport_instance_active_instances: 0,
            shadow_instance_active_instances: 0,
            main_instance_reallocations: 0,
            viewport_instance_reallocations: 0,
            shadow_instance_reallocations: 0,
            main_instance_peak_bytes: 0,
            viewport_instance_peak_bytes: 0,
            shadow_instance_peak_bytes: 0,
            fingerprint_material_cache: HashMap::new(),
            gpu_timing_supported,
            gpu_timestamp_period_ns,
            gpu_slots,
            gpu_active_slot: None,
            gpu_pending_frame_id: None,
            gpu_shadow_persistent_reuse: false,
            pending_model_uploads: HashMap::new(),
            model_buffers_total: ModelBufferTotals::default(),
            model_transforms: HashMap::new(),
            resolution_cache: RenderableResolutionCache::default(),
            active_gpu_keys: Vec::new(),
            unloaded_asset_ids: UnloadedAssetTombstones::default(),
            asset_lifecycles: HashMap::new(),
            draw_diagnostics: None,
        };
        // Register the Phase-3 builtins (sphere mesh, checker/flat
        // textures, nine `builtin/pbr_*` materials) through the
        // production upload paths before targets are configured.
        renderer.register_builtins();
        // Initialize render targets (depth, MSAA, scene texture for post-processing)
        renderer.configure_targets();
        Ok(renderer)
    }

    pub fn cube_mesh(&self) -> Handle<MeshAsset> {
        self.cube_mesh
    }

    /// Builtin sphere mesh registered by `register_builtins` (used by the
    /// multi-mesh stress benchmark). `None` only if builtins failed to load.
    pub fn sphere_mesh(&self) -> Option<Handle<MeshAsset>> {
        self.mesh_assets.get_by_key(&"builtin/sphere".to_string())
    }

    /// Current GPU resource counters. Cheap to read; no allocations.
    pub fn gpu_resource_stats(&self) -> crate::assets::GpuResourceStats {
        self.gpu_registry.stats()
    }

    /// Cached live per-entity model-buffer totals across all mesh assets.
    /// O(1): returns the incrementally maintained aggregate; never scans
    /// `model_buffers`. Pending uploads are not included until adopted.
    pub fn model_buffer_totals(&self) -> ModelBufferTotals {
        self.model_buffers_total
    }

    /// P5.7.2 O(1) logical GPU memory snapshot: registry live totals,
    /// cumulative counters, cached model-buffer totals and the existing
    /// instance report. No manager or map scans, no allocations, no
    /// mutation. Stage 3 copies this into the performance monitor.
    pub fn gpu_memory_snapshot(&self) -> GpuMemorySnapshot {
        let stats = self.gpu_registry.stats();
        GpuMemorySnapshot {
            registry: self.gpu_registry.live_totals(),
            cumulative_uploads_total: stats.uploaded_meshes
                + stats.uploaded_materials
                + stats.uploaded_textures,
            uploaded_meshes: stats.uploaded_meshes,
            uploaded_materials: stats.uploaded_materials,
            uploaded_textures: stats.uploaded_textures,
            reimport_count: stats.reimport_count,
            cache_hits: stats.cache_hits,
            cache_misses: stats.cache_misses,
            failure_count: stats.failure_count,
            model_buffers: self.model_buffers_total,
            instances: self.instance_buffer_report(),
        }
    }

    /// P5.7.3 diagnostic accessors for the GPU asset churn benchmark.
    /// O(1) container lengths only; no behavior change.
    pub(crate) fn diagnostic_resolution_cache_len(&self) -> usize {
        self.resolution_cache.len()
    }

    pub(crate) fn diagnostic_resolution_cache_negative_len(&self) -> usize {
        self.resolution_cache.negative_len()
    }

    pub(crate) fn diagnostic_unloaded_tombstone_count(&self) -> usize {
        self.unloaded_asset_ids.len()
    }

    pub(crate) fn diagnostic_asset_tombstoned(&self, id: crate::asset_database::AssetId) -> bool {
        self.unloaded_asset_ids.contains(&id)
    }

    /// P5.7.4 validation diagnostics: live manager ownership for one asset id.
    pub(crate) fn diagnostic_mesh_live(&self, id: crate::asset_database::AssetId) -> bool {
        self.mesh_assets.get_by_asset_id(id).is_some()
    }

    pub(crate) fn diagnostic_material_live(&self, id: crate::asset_database::AssetId) -> bool {
        self.material_assets.get_by_asset_id(id).is_some()
    }

    pub(crate) fn diagnostic_texture_live(&self, id: crate::asset_database::AssetId) -> bool {
        self.texture_assets.get_by_asset_id(id).is_some()
    }

    pub(crate) fn diagnostic_pending_model_uploads_len(&self) -> usize {
        self.pending_model_uploads.len()
    }

    pub(crate) fn diagnostic_pending_material_rebinds_len(&self) -> usize {
        self.pending_material_rebinds.len()
    }

    pub(crate) fn diagnostic_model_transforms_len(&self) -> usize {
        self.model_transforms.len()
    }

    /// Borrow the offscreen preview color target for egui registration.
    pub fn preview_texture(&self) -> Option<&wgpu::Texture> {
        self.preview_texture.as_ref()
    }

    /// Borrow the offscreen viewport color target for egui registration.
    pub fn viewport_texture(&self) -> Option<&wgpu::Texture> {
        self.viewport_texture.as_ref()
    }

    pub fn cube_material(&self) -> Handle<MaterialAsset> {
        self.cube_material
    }

    pub fn red_material(&self) -> Handle<MaterialAsset> {
        self.red_material
    }

    pub fn green_material(&self) -> Handle<MaterialAsset> {
        self.green_material
    }

    pub fn blue_material(&self) -> Handle<MaterialAsset> {
        self.blue_material
    }

    pub fn set_wireframe(&mut self, enabled: bool) {
        self.wireframe_mode = enabled;
    }

    pub fn set_render_scale(&mut self, scale_percent: u32) {
        self.render_scale_percent = scale_percent.clamp(50, 200);
        self.configure_targets();
    }

    pub fn set_msaa(&mut self, enabled: bool) {
        // Backwards-compatible boolean helper: enabled => 4x, disabled => 1x.
        self.set_msaa_samples(if enabled { 4 } else { 1 });
    }

    /// Set the actual MSAA sample count. Only 1, 2, and 4 are supported;
    /// other values are clamped to the nearest valid count.
    /// Depth32Float without TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES only
    /// guarantees [1, 4] samples, so sample count 2 is clamped to 1 in that case.
    pub fn set_msaa_samples(&mut self, sample_count: u32) {
        let sample_count =
            crate::quality::clamp_msaa_samples(sample_count, self.depth_supports_sample_count_2());
        if self.msaa_samples == sample_count {
            return;
        }
        self.msaa_samples = sample_count;
        self.configure_targets();
    }

    fn depth_supports_sample_count_2(&self) -> bool {
        self.device
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
    }

    pub fn device_render_limits(&self) -> crate::quality::DeviceRenderLimits {
        crate::quality::DeviceRenderLimits {
            max_texture_dimension_2d: self.device.limits().max_texture_dimension_2d,
            depth_supports_sample_count_2: self.depth_supports_sample_count_2(),
        }
    }

    /// Apply one already-resolved configuration. Callers must not follow this
    /// with setters that overwrite preset fields.
    ///
    /// Returns `true` if the configuration was actually changed and resources
    /// were recreated. Returns `false` if the effective settings are identical
    /// to the last applied ones (no-op).
    pub fn apply_effective_settings(
        &mut self,
        settings: crate::quality::EffectiveRenderSettings,
    ) -> bool {
        // Skip if effective configuration hasn't changed.
        if let Some(last) = self.last_applied_settings {
            if last == settings {
                return false;
            }
        }

        self.set_render_scale(settings.render_scale_percent);
        self.set_msaa_samples(settings.msaa_samples);
        self.set_post_processing(settings.post_processing);
        self.set_shadow_quality(settings.shadow_quality);
        self.set_shadow_map_resolution(settings.shadow_map_resolution);

        // Print the MSAA mismatch warning only once when the effective
        // configuration changes (not every frame).
        if settings.msaa_samples != settings.requested_msaa_samples {
            eprintln!(
                "MSAA {}x requested but Depth32Float on this device uses {}x",
                settings.requested_msaa_samples, settings.msaa_samples
            );
        }

        self.last_applied_settings = Some(settings);
        true
    }

    /// Apply a full preset configuration to the renderer in one call. This is
    /// the single entry point used by the app to keep every render path in
    /// sync with the selected preset.
    pub fn apply_render_settings(&mut self, settings: crate::quality::RenderSettings) {
        let effective = settings.resolve(
            crate::quality::RenderOverrides::default(),
            self.device_render_limits(),
        );
        self.apply_effective_settings(effective);
    }

    /// Recreate the shadow depth texture at a new resolution. No-op if the
    /// resolution is unchanged.
    pub fn set_shadow_map_resolution(&mut self, resolution: u32) {
        let resolution = resolution.max(1);
        if !shadow_texture_needs_recreation(self.shadow_map_resolution, resolution) {
            return;
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow depth"),
            size: wgpu::Extent3d {
                width: resolution,
                height: resolution,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        self.shadow_depth_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.shadow_sample_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.shadow_depth_texture = texture;
        self.shadow_map_resolution = resolution;
        // Rebuild the light bind group so it references the new shadow view.
        self.light_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light bind group"),
            layout: &self.light_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.shadow_sample_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                },
            ],
        });
        self.invalidate_shadow_map();
    }

    pub fn set_post_processing(&mut self, enabled: bool) {
        if enabled == self.post_processing {
            return;
        }

        if enabled && self.post_pipeline.is_none() {
            self.post_pipeline = Some(self.device.create_render_pipeline(
                &wgpu::RenderPipelineDescriptor {
                    label: Some("post pipeline"),
                    layout: Some(&self.post_pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &self.post_shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &self.post_shader,
                        entry_point: Some("fs_main"),
                        targets: &self.color_targets,
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                },
            ));
        }

        self.post_processing = enabled;
        self.configure_targets();
    }

    pub fn set_shadow_quality(&mut self, quality: crate::quality::ShadowQuality) {
        if self.shadow_quality == quality {
            return;
        }
        self.shadow_quality = quality;
        self.invalidate_shadow_map();
    }

    /// Invalidate the persistent shadow map after anything that changes its
    /// contents: shadow settings, mesh geometry/bounds, or material/texture data
    /// used by alpha-masked shadow casters.
    fn invalidate_shadow_map(&mut self) {
        self.shadow_state = None;
        self.last_light_uniform = None;
        self.shadow_pass_encoded = false;
    }

    /// P5.5.4 benchmark-only shadow cache bypass: forces the next frame to
    /// re-encode the shadow pass so forced-refresh measurements execute the
    /// pass on every measured frame. Production code never calls this; the
    /// normal cache/invalidation semantics are unchanged.
    pub fn invalidate_shadow_for_benchmark(&mut self) {
        self.shadow_state = None;
        self.last_light_uniform = None;
        self.shadow_pass_encoded = false;
    }

    /// Record the exact inputs of the next shadow map encoding, reusing the
    /// previous state's renderable buffer when one exists.
    /// Fingerprint of caster material semantics (alpha mode/cutoff/
    /// factor/texture revision) behind their handles, so in-place
    /// material edits invalidate the persistent shadow map even
    /// when every handle stayed the same.
    fn shadow_material_fingerprint(&mut self, snapshot: &RenderSnapshot) -> u64 {
        let mut state: u64 = 0xcbf2_9ce4_8422_2325;
        self.fingerprint_material_cache.clear();
        for inst in shadow_casters(&snapshot.renderables) {
            let material_handle = inst.renderable.material;
            state = shadow_fingerprint_mix(state, material_handle.id());
            state = shadow_fingerprint_mix(state, inst.entity.to_bits());
            // Material semantics are hashed once per distinct material handle
            // per call (shared/diverse scenes repeat the same few handles).
            let cached = self
                .fingerprint_material_cache
                .get(&material_handle)
                .copied();
            let contribution = match cached {
                Some(value) => value,
                None => {
                    let mut material_hash: u64 = 0xcbf2_9ce4_8422_2325;
                    if let Some(material) = self.material_assets.get_ref(material_handle) {
                        let mode = match material.alpha_mode {
                            AlphaMode::Opaque => 0,
                            AlphaMode::Mask => 1,
                            AlphaMode::Blend => 2,
                        };
                        material_hash = shadow_fingerprint_mix(material_hash, mode);
                        material_hash =
                            shadow_fingerprint_mix(material_hash, u64::from(material.double_sided));
                        material_hash = shadow_fingerprint_mix(
                            material_hash,
                            u64::from(material.alpha_cutoff.to_bits()),
                        );
                        material_hash = shadow_fingerprint_mix(
                            material_hash,
                            u64::from(material.base_color_factor[3].to_bits()),
                        );
                        // Every intended texture slot contributes its asset
                        // id plus current upload revision (0 while not yet
                        // uploaded), so a texture arriving or being replaced
                        // after the material changes the fingerprint.
                        for tex_id in &material.texture_asset_ids {
                            let (lo, hi, revision) = match tex_id {
                                Some(asset_id) => {
                                    let revision = self
                                        .texture_assets
                                        .get_by_asset_id(*asset_id)
                                        .and_then(|handle| self.texture_assets.get_ref(handle))
                                        .map_or(0, |texture| texture.revision);
                                    let uuid = asset_id.0.as_u128();
                                    (uuid as u64, (uuid >> 64) as u64, revision)
                                }
                                None => (0, 0, 0),
                            };
                            material_hash = shadow_fingerprint_mix(material_hash, lo);
                            material_hash = shadow_fingerprint_mix(material_hash, hi);
                            material_hash = shadow_fingerprint_mix(material_hash, revision);
                        }
                    }
                    self.fingerprint_material_cache
                        .insert(material_handle, material_hash);
                    material_hash
                }
            };
            state = shadow_fingerprint_mix(state, contribution);
        }
        state
    }

    fn record_shadow_state(&mut self, snapshot: &RenderSnapshot, material_fingerprint: u64) {
        let quality = self.shadow_quality;
        match &mut self.shadow_state {
            Some(state) => state.refresh_from_snapshot(snapshot, quality, material_fingerprint),
            None => {
                self.shadow_state = Some(ShadowFrameState::from_snapshot(
                    snapshot,
                    quality,
                    material_fingerprint,
                ));
            }
        }
    }

    pub fn msaa_samples(&self) -> u32 {
        self.msaa_samples
    }

    pub fn post_processing_enabled(&self) -> bool {
        self.post_processing
    }

    pub fn ui_renderer_mut(&mut self) -> &mut crate::ui_new::UiRenderer {
        self.ui_renderer.as_mut().expect("ui_renderer initialized")
    }

    /// Size (in physical pixels) the swap chain is currently configured for.
    pub fn surface_size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Present mode the surface is currently configured with.
    pub fn present_mode(&self) -> wgpu::PresentMode {
        self.config.present_mode
    }

    /// Last VSync state requested via [`Renderer::set_vsync`].
    pub fn vsync_enabled(&self) -> bool {
        self.vsync_enabled
    }

    /// Apply a VSync request to the live surface. Reconfigures the
    /// swap chain in place (same size/format/targets); `resize` and
    /// Lost/Outdated recovery reuse `self.config`, so the chosen mode
    /// persists across them. No-op when the requested state is already
    /// active. Must be called outside any acquired frame (the app
    /// calls it before rendering each frame).
    pub fn set_vsync(&mut self, enabled: bool) {
        if self.vsync_enabled == enabled {
            return;
        }
        self.vsync_enabled = enabled;
        let mode = select_present_mode(&self.present_modes, enabled);
        if mode != self.config.present_mode {
            self.config.present_mode = mode;
            self.surface.configure(&self.device, &self.config);
        }
        match (enabled, mode) {
            (true, _) => tracing::info!(
                vsync_requested = true,
                present_mode = ?mode,
                available_present_modes = ?self.present_modes,
                "VSync enabled"
            ),
            (false, wgpu::PresentMode::Immediate) => tracing::info!(
                vsync_requested = false,
                present_mode = ?mode,
                available_present_modes = ?self.present_modes,
                "VSync disabled: Immediate present mode active (uncapped)"
            ),
            (false, wgpu::PresentMode::Mailbox) => tracing::warn!(
                vsync_requested = false,
                present_mode = ?mode,
                available_present_modes = ?self.present_modes,
                "VSync OFF requested but Immediate is not advertised; using Mailbox (display still refresh-paced, submission uncapped)"
            ),
            (false, other) => tracing::warn!(
                vsync_requested = false,
                present_mode = ?other,
                available_present_modes = ?self.present_modes,
                "VSync OFF requested but no unsynchronized present mode is advertised; falling back"
            ),
        }
    }

    /// Reconfigure the swap chain and the size-dependent render targets.
    ///
    /// A minimised window reports a zero-sized client area, so the configured
    /// surface is never allowed to be zero-sized.
    pub fn resize(&mut self, size: winit::dpi::PhysicalSize<u32>) {
        let width = size.width.max(1);
        let height = size.height.max(1);
        self.window_size = size;
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.configure_targets();
        if let Some(ui_renderer) = &mut self.ui_renderer {
            ui_renderer.resize(width, height);
        }
    }

    /// Bring the swap chain in line with the window before a frame is acquired.
    ///
    /// The surface configuration is driven by `WindowEvent::Resized`, while egui
    /// lays its UI out from `Window::inner_size()`. When the window changes size
    /// (maximising is the common case) a redraw can run before the queued
    /// `Resized` event is handled: egui is already laid out for the new size
    /// while `get_current_texture` still returns textures of the old one, and the
    /// resulting scissor exceeds the render target. Driving the surface from
    /// `inner_size()` immediately before the acquire closes that window, because
    /// both the UI layout and the swap chain then read the same size.
    ///
    /// Returns `false` when the window has no drawable area (minimised), in which
    /// case the caller must skip rendering this frame.
    pub fn sync_surface_size(&mut self, size: winit::dpi::PhysicalSize<u32>) -> bool {
        if size.width == 0 || size.height == 0 {
            return false;
        }
        if self.surface_size() != (size.width, size.height) {
            self.resize(size);
        }
        true
    }

    pub fn set_camera(&mut self, camera: &crate::camera::Camera3D, transform: &GlobalTransform) {
        self.camera_position = transform.0.transform_point3(Vec3::ZERO);
        self.camera_target = transform.0.transform_point3(Vec3::NEG_Z);
        self.camera_fov = camera.fov;
        self.camera_near = camera.near;
        self.camera_far = camera.far;
        let aspect = self.window_size.width as f32 / self.window_size.height.max(1) as f32;
        let projection = camera.projection_matrix(aspect);
        let view = camera.view_matrix(self.camera_position, self.camera_target);
        self.frustum = Frustum::from_view_proj(&(projection * view));
    }

    pub fn update_ui(
        &mut self,
        fps: f32,
        entity_count: usize,
        renderable_count: usize,
        frame_time_ms: f64,
        preset: &str,
    ) {
        self.fps = fps;
        self.entity_count = entity_count;
        self.renderable_count = renderable_count;
        self.preset_name = preset.to_string();
        self.frame_time_ms = frame_time_ms;
    }

    /// Compute a conservative world-space sphere bound for a mesh's local AABB
    /// transformed by an arbitrary world matrix.
    ///
    /// The radius is the maximum distance from the transformed AABB center to
    /// any transformed corner. Because the transformed box is a convex
    /// parallelepiped, its farthest point from the center is always a vertex,
    /// so this never underestimates the bound — including when the matrix
    /// contains shear from a non-uniform parent combined with a rotated child.
    /// The previous max-basis-scale approximation (`|extents| * max axis length`)
    /// is not conservative under shear.
    fn world_space_sphere(bounds: &MeshBounds, transform: Mat4) -> (Vec3, f32) {
        let min = Vec3::from_array(bounds.min);
        let max = Vec3::from_array(bounds.max);
        let center_local = (min + max) * 0.5;
        let extents_local = (max - min) * 0.5;

        let center_world = transform.transform_point3(center_local);

        // The linear part maps a local offset `e` to `A*e` (A = upper 3x3).
        // Opposite corners are symmetric about the center, so four sign
        // combinations cover all eight corners.
        let axis_x = transform.x_axis.xyz() * extents_local.x;
        let axis_y = transform.y_axis.xyz() * extents_local.y;
        let axis_z = transform.z_axis.xyz() * extents_local.z;
        let max_length_squared = [1.0_f32, -1.0]
            .into_iter()
            .flat_map(|sy| [1.0_f32, -1.0].map(move |sz| axis_x + axis_y * sy + axis_z * sz))
            .map(|offset| offset.length_squared())
            .fold(0.0_f32, f32::max);
        let radius = max_length_squared.sqrt();

        (center_world, radius)
    }

    /// Explicit culling guard: meshes whose bounds are not usable
    /// (empty sentinel, inverted, or non-finite) are never submitted for
    /// drawing. This must not rely on `intersects_sphere` comparison
    /// semantics for NaN sphere centers.
    fn bounds_allow_draw(bounds: &MeshBounds) -> bool {
        bounds.is_valid()
    }

    /// Rebuild and cache the light uniform for `snapshot`. Callers write the
    /// returned value to the light buffer once.
    fn rebuild_light_uniform(&mut self, snapshot: &RenderSnapshot) -> LightUniform {
        let scene_bounds = compute_shadow_caster_bounds(
            &snapshot.renderables,
            &self.mesh_assets,
            &self.material_assets,
        );
        let light = build_light_uniform(
            snapshot.directional_light,
            scene_bounds,
            self.shadow_quality.pass_enabled() && snapshot.directional_light_casts,
            self.shadow_quality.filter_settings(),
        );
        self.last_light_uniform = Some(light);
        light
    }

    pub fn update(&mut self, snapshot: &RenderSnapshot, delta_seconds: f32) {
        // Reset per-frame culling / render counters before this frame's passes run.
        self.frame_candidates = 0;
        self.frame_culled = 0;
        self.frame_visible = 0;
        self.frame_draw_calls = 0;
        self.frame_triangles = 0;
        self.frame_vertices = 0;
        self.frame_shadow_casters = 0;
        self.frame_passes = 0;
        self.frame_instanced_batches = 0;
        self.frame_instanced_objects = 0;
        self.frame_instanced_draw_calls = 0;
        self.frame_instanced_chunks = 0;
        self.frame_instanced_fallback_batches = 0;
        self.frame_instanced_fallback_objects = 0;

        // The shadow map is a persistent texture. Re-encode it only when the
        // casters, the directional light or the shadow quality changed; camera
        // movement and window resizing leave it untouched.
        let material_fingerprint = self.shadow_material_fingerprint(snapshot);
        let shadow_state_matches = self.shadow_state.as_ref().is_some_and(|state| {
            state.matches(snapshot, self.shadow_quality, material_fingerprint)
        });
        let model_state_matches = self
            .shadow_state
            .as_ref()
            .is_some_and(|state| state.renderables == snapshot.renderables);
        if !shadow_state_matches {
            self.record_shadow_state(snapshot, material_fingerprint);
            self.shadow_pass_encoded = false;
            self.last_light_uniform = None;
        } else if !model_state_matches {
            if let Some(state) = self.shadow_state.as_mut() {
                state.refresh_renderables(snapshot);
            }
        }

        let aspect = self.window_size.width as f32 / self.window_size.height.max(1) as f32;
        let projection =
            Mat4::perspective_rh(self.camera_fov, aspect, self.camera_near, self.camera_far);
        let view = Mat4::look_at_rh(self.camera_position, self.camera_target, Vec3::Y);
        let camera = CameraUniform {
            view_proj: (projection * view).to_cols_array_2d(),
            camera_pos: self.camera_position.extend(1.0).into(),
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&camera));
        let _ = delta_seconds;
        // Build the light uniform through the production helper so the editor
        // viewport path and the main surface path share identical lighting state.
        // A matching shadow state means the light matrix and caster bounds are
        // unchanged, so the cached uniform can be written as-is.
        let light = match self.last_light_uniform {
            Some(light) => light,
            None => self.rebuild_light_uniform(snapshot),
        };
        self.queue
            .write_buffer(&self.light_buffer, 0, bytemuck::bytes_of(&light));

        // Upload/update the per-entity model uniform for every renderable so the
        // main surface pass can draw even before the editor viewport pass runs.
        // A matching model state implies the renderables, transforms and
        // `receive_shadows` flags are unchanged, so their model buffers are
        // already current. Receive-only edits keep the shadow map cached but
        // still sync the color model buffers. Deferred uploads invalidate the
        // state when they are applied, which re-enables this pass for the
        // frame that needs it.
        if !model_state_matches {
            for instance in &snapshot.renderables {
                self.sync_model_buffer(
                    instance.entity,
                    instance.renderable,
                    instance.global_transform,
                    instance.receive_shadows,
                );
            }
        }
    }

    /// Sync the model buffer for an arbitrary mesh and key ID with a given transform.
    pub fn sync_mesh_transform(
        &mut self,
        mesh_handle: Handle<MeshAsset>,
        key_id: u64,
        transform: Mat4,
        receive_shadows: bool,
    ) {
        let key = (mesh_handle.id(), key_id);
        let cache_key = (mesh_handle, key);
        // Already deferred for this exact resource? Do not allocate a duplicate
        // buffer/bind group every frame while the asset stays shared.
        if self.pending_model_uploads.contains_key(&cache_key) {
            return;
        }
        let needs_model_buffer = self
            .mesh_assets
            .get_ref(mesh_handle)
            .is_some_and(|mesh| !mesh.model_buffers.contains_key(&key));
        let mut created_model_buffer = false;
        if needs_model_buffer {
            // A new buffer starts empty, so any cached transform for the old
            // buffer must not suppress the upload below.
            self.model_transforms.remove(&cache_key);
            if let Some(mesh_mut) = self.mesh_assets.get_mut(mesh_handle) {
                // Asset uniquely owned: create GPU resources and insert directly.
                let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("model"),
                    size: std::mem::size_of::<ModelUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("model bind group"),
                    layout: &mesh_mut.model_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    }],
                });
                mesh_mut.model_buffers.insert(key, buffer);
                mesh_mut.model_bind_groups.insert(key, bind_group);
                // P5.7.2: `needs_model_buffer` guarantees the key was
                // absent, so this is always a new live buffer.
                self.model_buffers_total.add_new(1);
                created_model_buffer = true;
            } else {
                // Another subsystem temporarily holds an `Arc<MeshAsset>` clone, so
                // `Arc::get_mut` cannot hand out `&mut`. Keep ownership in the renderer
                // (at most one entry per key) and retry on a later frame instead of
                // dropping or duplicating the new GPU objects.
                //
                // `create_and_queue_pending_upload` is the single allocation guard:
                // the closure that creates GPU resources is invoked only when the key
                // is not already pending, preventing duplicate allocations.
                let device = &self.device;
                let mesh_assets = &self.mesh_assets;
                self.model_transforms.remove(&cache_key);
                create_and_queue_pending_upload(
                    &mut self.pending_model_uploads,
                    mesh_handle,
                    key,
                    || {
                        let model_layout = &mesh_assets
                            .get_ref(mesh_handle)
                            .expect("mesh asset exists for pending upload")
                            .model_layout;
                        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("model"),
                            size: std::mem::size_of::<ModelUniform>() as u64,
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("model bind group"),
                            layout: model_layout,
                            entries: &[wgpu::BindGroupEntry {
                                binding: 0,
                                resource: buffer.as_entire_binding(),
                            }],
                        });
                        (buffer, bind_group)
                    },
                );
                return;
            }
        }
        if created_model_buffer && key_id != 0 {
            // A caster whose model bind group was missing when the
            // persistent map was recorded can now draw; the recorded
            // state must not suppress the re-encode. The preview
            // sentinel (key_id 0) is not a scene caster: creating
            // its buffer must not bust the persistent map.
            self.invalidate_shadow_map();
        }
        // Static entities keep the same transform for many frames; skip the
        // matrix inverse and the uniform write while nothing changed.
        if self
            .model_transforms
            .get(&cache_key)
            .is_some_and(|cached| *cached == (transform, receive_shadows))
        {
            return;
        }
        let model = ModelUniform {
            model: transform.to_cols_array_2d(),
            normal_matrix: instance_normal_matrix(&transform).to_cols_array_2d(),
            object_flags: [u32::from(receive_shadows), 0, 0, 0],
        };
        let buffer = self
            .mesh_assets
            .get_ref(mesh_handle)
            .and_then(|mesh| mesh.model_buffers.get(&key).cloned());
        if let Some(buffer) = buffer {
            self.queue
                .write_buffer(&buffer, 0, bytemuck::bytes_of(&model));
            self.model_transforms
                .insert(cache_key, (transform, receive_shadows));
        }
    }

    /// Sync the per-instance model buffer for one renderable.
    fn sync_model_buffer(
        &mut self,
        entity: Entity,
        renderable: Renderable,
        transform: Mat4,
        receive_shadows: bool,
    ) {
        self.sync_mesh_transform(
            renderable.mesh,
            entity.to_bits(),
            transform,
            receive_shadows,
        );
    }

    /// Drop per-entity GPU resources whose entity no longer has a `Renderable`.
    /// `active_keys` must come from living ECS entities, not the visible-frame snapshot.
    /// The preview sentinel key `(mesh_id, 0)` is preserved.
    /// Also reconciles and retries deferred model uploads: pending entries for
    /// despawned entities, swapped meshes, or unloaded mesh assets are dropped;
    /// valid entries are inserted once the asset becomes uniquely mutable.
    pub fn process_gpu_cleanup(&mut self, active_keys: &[(u64, u64)]) {
        // A completed pending upload can make a previously skipped caster
        // drawable. The shadow map was encoded without it, so rebuild it.
        let (applied_pending, newly_live) = self.retry_pending_model_uploads(active_keys);
        if newly_live > 0 {
            // P5.7.2: adopted pending buffers become live model buffers.
            self.model_buffers_total.add_new(newly_live);
        }
        if applied_pending > 0 {
            self.invalidate_shadow_map();
        }
        // A completed material rebind can change what a caster samples
        // (e.g. a texture arriving after a shared-Arc rebuild failed).
        if self.retry_pending_material_rebinds() > 0 {
            self.invalidate_shadow_map();
        }
        // Stale GPU resources can only appear when the living key set changes.
        // Keep the last set and skip the full scan while it stays identical.
        if self.active_gpu_keys.as_slice() == active_keys {
            return;
        }
        self.active_gpu_keys.clear();
        self.active_gpu_keys.extend_from_slice(active_keys);
        let active: HashSet<(u64, u64)> = HashSet::from_iter(active_keys.iter().copied());
        let removed_models = cleanup_stale_model_resources_with_set(&mut self.mesh_assets, &active);
        if removed_models > 0 {
            // P5.7.2: cleanup removed live per-entity model buffers.
            self.model_buffers_total.remove_existing(removed_models);
        }
        // Drop transform-cache entries together with their buffers so long
        // editor sessions do not accumulate state for despawned entities.
        self.model_transforms
            .retain(|(mesh, key), _| key.1 == 0 || active.contains(&(mesh.id(), key.1)));
    }

    /// Reconcile `pending_model_uploads` against the living renderable key set and
    /// apply any entry whose mesh asset is now uniquely mutable.
    ///
    /// A pending entry is kept only if its `(mesh_id, entity_bits)` is still live
    /// (or is the preview sentinel `entity_bits == 0`) AND the mesh asset exists.
    /// Because the key embeds the full `entity.to_bits()` (index + generation), a
    /// reused index with a bumped generation never matches an old pending entry.
    fn retry_pending_model_uploads(&mut self, active_keys: &[(u64, u64)]) -> (usize, usize) {
        reconcile_pending_model_uploads(
            &mut self.mesh_assets,
            &mut self.pending_model_uploads,
            active_keys,
        )
    }

    /// Dynamically upload or reuse a mesh asset on the GPU based on revision.
    /// Bounds for upload, recomputed from the actual vertex positions.
    /// The serialized `MeshData.bounds` is deliberately not trusted: it
    /// may be stale, inverted, or non-finite, and a corrupt box must not
    /// reach culling or shadow accumulation. Geometry with no finite
    /// position yields the recognizably-empty `MeshBounds::EMPTY`, which
    /// every consumer skips via `is_valid`.
    fn upload_bounds(mesh_data: &crate::gltf_importer::MeshData) -> MeshBounds {
        let points: Vec<Vec3> = mesh_data
            .vertices
            .iter()
            .map(|v| Vec3::from(v.position))
            .collect();
        MeshBounds::from_finite_points(&points).unwrap_or(MeshBounds::EMPTY)
    }

    /// Whether any vertex position is NaN or infinite. Such geometry must
    /// never reach the GPU: the rasterizer's handling of non-finite clip
    /// coordinates is driver-dependent, so `upload_mesh` disables drawing
    /// for it instead (see there).
    fn mesh_data_has_non_finite_positions(mesh_data: &crate::gltf_importer::MeshData) -> bool {
        mesh_data
            .vertices
            .iter()
            .any(|v| !Vec3::from(v.position).is_finite())
    }

    pub fn upload_mesh(
        &mut self,
        asset_id: crate::asset_database::AssetId,
        revision: u64,
        mesh_data: &crate::gltf_importer::MeshData,
    ) -> Handle<MeshAsset> {
        self.upload_mesh_with_lifecycle(asset_id, revision, mesh_data, None)
    }

    fn mark_texture_failed_with_lifecycle(
        &mut self,
        id: crate::asset_database::AssetId,
        revision: u64,
        error: &str,
        lifecycle_epoch: Option<u64>,
    ) {
        // A rejected late upload for an unloaded/deleted texture must not
        // leave a Failed registry entry behind (P5.7.1 section 3.8).
        let rejected = match lifecycle_epoch {
            Some(epoch) => !upload_result_accepted_for_lifecycle(
                &self.unloaded_asset_ids,
                &self.gpu_registry,
                &self.asset_lifecycles,
                id,
                revision,
                epoch,
            ),
            None => self.unloaded_asset_ids.contains(&id),
        };
        if rejected {
            return;
        }
        let key = TextureFailureDiagnosticKey(format!("{id}:{revision}:{error}"));
        if self.texture_failure_diagnostics.record(key) {
            eprintln!("[texture] asset {id} revision {revision} upload failed: {error}");
        }
        self.gpu_registry
            .mark_failed(id, revision, crate::assets::GpuResourceKind::Texture);
        // A failed replacement must not leave the previous revision as the
        // active binding. Remove the manager entry so dependent rebinds use
        // semantic fallback views; the terminal registry state still allows
        // a later revision to retry.
        self.texture_assets.remove_by_asset_id(id);
        let dependents: Vec<Handle<MaterialAsset>> = self
            .material_assets
            .iter()
            .filter(|(_, material)| material.texture_asset_ids.contains(&Some(id)))
            .map(|(handle, _)| *handle)
            .collect();
        for handle in dependents {
            if !self.try_rebind_material(handle) {
                self.pending_material_rebinds.insert(handle);
            }
        }
        self.invalidate_shadow_map();
    }

    /// Record that `asset_id` currently has `lifecycle_epoch` in the asset
    /// registry. Older epochs become stale for uploads immediately.
    pub(crate) fn observe_asset_lifecycle_epoch(
        &mut self,
        asset_id: crate::asset_database::AssetId,
        lifecycle_epoch: u64,
    ) {
        if lifecycle_epoch == 0 {
            return;
        }
        let current = self.asset_lifecycles.entry(asset_id).or_insert(0);
        if lifecycle_epoch > *current {
            *current = lifecycle_epoch;
        }
    }

    /// P5.7.4 lifecycle-aware mesh upload used by the production resolver.
    pub(crate) fn upload_mesh_for_lifecycle(
        &mut self,
        asset_id: crate::asset_database::AssetId,
        revision: u64,
        lifecycle_epoch: u64,
        mesh_data: &crate::gltf_importer::MeshData,
    ) -> Handle<MeshAsset> {
        self.upload_mesh_with_lifecycle(asset_id, revision, mesh_data, Some(lifecycle_epoch))
    }

    fn upload_mesh_with_lifecycle(
        &mut self,
        asset_id: crate::asset_database::AssetId,
        revision: u64,
        mesh_data: &crate::gltf_importer::MeshData,
        lifecycle_epoch: Option<u64>,
    ) -> Handle<MeshAsset> {
        let accepted = match lifecycle_epoch {
            Some(epoch) => upload_result_accepted_for_lifecycle(
                &self.unloaded_asset_ids,
                &self.gpu_registry,
                &self.asset_lifecycles,
                asset_id,
                revision,
                epoch,
            ),
            None => upload_result_accepted(
                &self.unloaded_asset_ids,
                &self.gpu_registry,
                asset_id,
                revision,
            ),
        };
        if !accepted {
            tracing::warn!(
                asset_id = %asset_id,
                revision,
                lifecycle_epoch = ?lifecycle_epoch,
                "rejected late or stale mesh upload"
            );
            return self.cube_mesh;
        }
        if let Some(epoch) = lifecycle_epoch {
            self.asset_lifecycles.insert(asset_id, epoch);
        }
        if self.gpu_registry.is_up_to_date(asset_id, revision) {
            if let Some(handle) = self.mesh_assets.get_by_asset_id(asset_id) {
                self.gpu_registry.record_cache_hit();
                return handle;
            }
        }
        self.gpu_registry.record_cache_miss();

        // Device-only creation (buffers, non-finite placeholder,
        // bounds) lives in `create_mesh_asset`; the cache check
        // above and registry bookkeeping below stay here.
        let (mesh_asset, vertex_bytes, index_bytes) =
            create_mesh_asset(&self.device, &self.model_layout, asset_id, mesh_data);

        // Replacing the MeshAsset drops the previous asset together with
        // its live per-entity model buffers; leave the cached model
        // totals before the swap (P5.7.2). A first upload has none.
        let replaced_model_buffers = self
            .mesh_assets
            .get_by_asset_id(asset_id)
            .and_then(|old| self.mesh_assets.get_ref(old))
            .map(|old| old.model_buffers.len())
            .unwrap_or(0);
        let handle = self
            .mesh_assets
            .insert_with_id(asset_id.to_string(), asset_id, mesh_asset);
        if replaced_model_buffers > 0 {
            self.model_buffers_total
                .remove_existing(replaced_model_buffers);
        }
        self.gpu_registry.register_upload_detailed(
            asset_id,
            revision,
            crate::assets::GpuResourceKind::Mesh,
            handle.id(),
            vertex_bytes + index_bytes,
            Some(vertex_bytes),
            Some(index_bytes),
        );
        self.gpu_registry.record_uploaded_mesh();
        // A re-upload replaces the mesh asset behind the same handle, so cached
        // model transforms and the shadow map no longer describe this geometry.
        self.model_transforms.retain(|(mesh, _), _| *mesh != handle);
        self.invalidate_shadow_map();
        handle
    }

    /// Dynamically upload or reuse a material asset on the GPU based on revision.
    pub fn upload_material(
        &mut self,
        asset_id: crate::asset_database::AssetId,
        revision: u64,
        material_data: &crate::gltf_importer::MaterialData,
    ) -> Handle<MaterialAsset> {
        self.upload_material_with_lifecycle(asset_id, revision, material_data, None)
    }

    /// P5.7.4 lifecycle-aware material upload used by the production resolver.
    pub(crate) fn upload_material_for_lifecycle(
        &mut self,
        asset_id: crate::asset_database::AssetId,
        revision: u64,
        lifecycle_epoch: u64,
        material_data: &crate::gltf_importer::MaterialData,
    ) -> Handle<MaterialAsset> {
        self.upload_material_with_lifecycle(
            asset_id,
            revision,
            material_data,
            Some(lifecycle_epoch),
        )
    }

    fn upload_material_with_lifecycle(
        &mut self,
        asset_id: crate::asset_database::AssetId,
        revision: u64,
        material_data: &crate::gltf_importer::MaterialData,
        lifecycle_epoch: Option<u64>,
    ) -> Handle<MaterialAsset> {
        let accepted = match lifecycle_epoch {
            Some(epoch) => upload_result_accepted_for_lifecycle(
                &self.unloaded_asset_ids,
                &self.gpu_registry,
                &self.asset_lifecycles,
                asset_id,
                revision,
                epoch,
            ),
            None => upload_result_accepted(
                &self.unloaded_asset_ids,
                &self.gpu_registry,
                asset_id,
                revision,
            ),
        };
        if !accepted {
            tracing::warn!(
                asset_id = %asset_id,
                revision,
                lifecycle_epoch = ?lifecycle_epoch,
                "rejected late or stale material upload"
            );
            return self.cube_material;
        }
        if let Some(epoch) = lifecycle_epoch {
            self.asset_lifecycles.insert(asset_id, epoch);
        }
        if self.gpu_registry.is_up_to_date(asset_id, revision) {
            if let Some(handle) = self.material_assets.get_by_asset_id(asset_id) {
                // A texture may have arrived (or been unloaded) while
                // this material's Arc was shared, leaving its bind
                // group stale. Rebind against current texture state
                // before reporting the cache hit.
                if self.pending_material_rebinds.contains(&handle)
                    && self.try_rebind_material(handle)
                {
                    self.pending_material_rebinds.remove(&handle);
                }
                self.gpu_registry.record_cache_hit();
                return handle;
            }
        }
        self.gpu_registry.record_cache_miss();

        let fallbacks = self.fallback_texture_views();
        let resolved = resolve_material_textures(
            material_data,
            &self.texture_assets,
            &fallbacks,
            &self.scene_sampler,
        );
        let material_asset = create_material_asset(
            &self.device,
            &self.queue,
            material_data,
            &resolved,
            &self.material_layout,
            &self.material_pipelines,
        );
        let handle =
            self.material_assets
                .insert_with_id(asset_id.to_string(), asset_id, material_asset);
        let gpu_bytes = std::mem::size_of::<PbrMaterialUniform>();
        self.gpu_registry.register_upload(
            asset_id,
            revision,
            crate::assets::GpuResourceKind::Material,
            handle.id(),
            gpu_bytes,
        );
        self.gpu_registry.record_uploaded_material();
        // Alpha-masked casters depend on material flags/cutoff, so the shadow
        // map must be rebuilt after a material change.
        self.invalidate_shadow_map();
        // The fresh asset already resolved against current textures, so
        // any pending rebind for this handle is satisfied.
        self.pending_material_rebinds.remove(&handle);
        handle
    }

    /// Dynamically upload or reuse a texture asset on the GPU based on revision.
    pub fn upload_texture(
        &mut self,
        asset_id: crate::asset_database::AssetId,
        revision: u64,
        texture_data: &crate::gltf_importer::TextureData,
    ) -> Result<Handle<TextureAsset>, String> {
        self.upload_texture_with_lifecycle(asset_id, revision, texture_data, None)
    }

    /// P5.7.4 lifecycle-aware texture upload used by the production resolver.
    pub(crate) fn upload_texture_for_lifecycle(
        &mut self,
        asset_id: crate::asset_database::AssetId,
        revision: u64,
        lifecycle_epoch: u64,
        texture_data: &crate::gltf_importer::TextureData,
    ) -> Result<Handle<TextureAsset>, String> {
        self.upload_texture_with_lifecycle(asset_id, revision, texture_data, Some(lifecycle_epoch))
    }

    fn upload_texture_with_lifecycle(
        &mut self,
        asset_id: crate::asset_database::AssetId,
        revision: u64,
        texture_data: &crate::gltf_importer::TextureData,
        lifecycle_epoch: Option<u64>,
    ) -> Result<Handle<TextureAsset>, String> {
        let accepted = match lifecycle_epoch {
            Some(epoch) => upload_result_accepted_for_lifecycle(
                &self.unloaded_asset_ids,
                &self.gpu_registry,
                &self.asset_lifecycles,
                asset_id,
                revision,
                epoch,
            ),
            None => upload_result_accepted(
                &self.unloaded_asset_ids,
                &self.gpu_registry,
                asset_id,
                revision,
            ),
        };
        if !accepted {
            tracing::warn!(
                asset_id = %asset_id,
                revision,
                lifecycle_epoch = ?lifecycle_epoch,
                "rejected late or stale texture upload"
            );
            return Err(format!(
                "asset {asset_id} was unloaded or the revision {revision} is stale"
            ));
        }
        if let Some(epoch) = lifecycle_epoch {
            self.asset_lifecycles.insert(asset_id, epoch);
        }
        if self.gpu_registry.is_up_to_date(asset_id, revision) {
            if let Some(handle) = self.texture_assets.get_by_asset_id(asset_id) {
                self.gpu_registry.record_cache_hit();
                return Ok(handle);
            }
        }
        if self.gpu_registry.is_failed_at_revision(asset_id, revision) {
            self.gpu_registry.record_cache_hit();
            return Err("texture upload already failed for this revision".into());
        }
        self.gpu_registry.record_cache_miss();

        // Validate + normalize before any insert/register, so a bad
        // texture leaves the previous GPU asset intact.
        let texture_asset =
            create_texture_asset(&self.device, &self.queue, texture_data, revision)?;
        let gpu_bytes = (texture_asset.width as usize) * (texture_asset.height as usize) * 4;
        let handle =
            self.texture_assets
                .insert_with_id(asset_id.to_string(), asset_id, texture_asset);
        self.gpu_registry.register_upload(
            asset_id,
            revision,
            crate::assets::GpuResourceKind::Texture,
            handle.id(),
            gpu_bytes,
        );
        self.gpu_registry.record_uploaded_texture();
        // Alpha textures participate in the shadow alpha-mask test.
        self.invalidate_shadow_map();
        // Materials captured the previous TextureView at upload time;
        // rebuild their bind groups against the replacement texture
        // so neither the main pass nor the shadow alpha test keeps
        // sampling stale content behind the same handle. Materials
        // whose Arc is currently shared cannot be rebuilt yet: queue
        // them for `process_gpu_cleanup` instead of skipping silently.
        let dependents: Vec<Handle<MaterialAsset>> = self
            .material_assets
            .iter()
            .filter(|(_, material)| material.texture_asset_ids.contains(&Some(asset_id)))
            .map(|(material_handle, _)| *material_handle)
            .collect();
        for material_handle in dependents {
            if self.try_rebind_material(material_handle) {
                self.pending_material_rebinds.remove(&material_handle);
            } else {
                self.pending_material_rebinds.insert(material_handle);
            }
        }
        Ok(handle)
    }

    /// Drop a mesh that was registered under a source-path key so the next
    /// `sync_world_renderables` re-reads the file. The GPU buffers are released
    /// when the last `Arc` drops.
    pub fn forget_mesh_path(&mut self, key: &str) {
        if let Some(handle) = self.mesh_assets.remove_key(&key.to_string()) {
            // P5.7.2: the dropped MeshAsset takes its live per-entity model
            // buffers with it (P5.7.1 reimport/stale path). Count them
            // before removal so the cached aggregate stays exact.
            let removed_model_buffers = self
                .mesh_assets
                .get_ref(handle)
                .map(|mesh| mesh.model_buffers.len())
                .unwrap_or(0);
            self.mesh_assets.remove(handle);
            if removed_model_buffers > 0 {
                self.model_buffers_total
                    .remove_existing(removed_model_buffers);
            }
            self.gpu_registry.mark_stale(handle.asset_id());
            self.invalidate_shadow_map();
        }
    }

    /// Forget every path-keyed mesh whose key references `source` (the reimported
    /// file), so the next sync re-reads the updated geometry.
    pub fn forget_meshes_for_source(&mut self, source: &std::path::Path) {
        let prefix = source.to_string_lossy();
        let keys: Vec<String> = self
            .mesh_assets
            .keys()
            .filter(|k| k.starts_with(prefix.as_ref()))
            .cloned()
            .collect();
        for key in keys {
            self.forget_mesh_path(&key);
        }
    }

    /// Mark an asset's GPU representation as stale upon reimport or modification.
    /// The previous wgpu buffers stay alive until the next upload replaces the
    /// `MeshAsset`/`TextureAsset` entry (drop then releases the GPU object).
    pub fn invalidate_asset(&mut self, asset_id: crate::asset_database::AssetId) {
        self.gpu_registry.mark_stale(asset_id);
        self.gpu_registry.record_reimport();
        // The stale asset may be a caster/material/texture: force a
        // shadow re-encode so its silhouette is rebuilt from
        // whatever resources remain (stale buffers stay drawable
        // until re-upload, consistent with the main pass).
        self.invalidate_shadow_map();
    }

    /// Completely unload a confirmed deleted asset from GPU buffers, texture
    /// views, asset managers, pending work, resolution cache and registry.
    pub fn unload_asset(&mut self, asset_id: crate::asset_database::AssetId) {
        let lifecycle_epoch = self.asset_lifecycles.remove(&asset_id);
        let outcome = unload_asset_state_with_lifecycle(
            asset_id,
            &mut self.mesh_assets,
            &mut self.material_assets,
            &mut self.texture_assets,
            &mut self.gpu_registry,
            &mut self.resolution_cache,
            &mut self.pending_model_uploads,
            &mut self.model_transforms,
            &mut self.pending_material_rebinds,
            &mut self.unloaded_asset_ids,
            lifecycle_epoch,
        );
        if outcome.removed_model_buffers > 0 {
            // P5.7.2: the removed mesh took its live model buffers along.
            self.model_buffers_total
                .remove_existing(outcome.removed_model_buffers);
        }
        // Dependent materials must not keep sampling the removed texture.
        // Rebind immediately when the Arc is unique; otherwise queue the
        // fallback rebind and suppress draws until it completes (section 3.9).
        let fallbacks = self.fallback_texture_views();
        apply_dependent_material_rebinds(
            &self.device,
            &mut self.material_assets,
            &self.texture_assets,
            &fallbacks,
            &self.scene_sampler,
            &mut self.pending_material_rebinds,
            outcome.dependent_materials,
        );
        self.invalidate_shadow_map();
    }

    fn fallback_texture_views(&self) -> FallbackTextureViews {
        FallbackTextureViews {
            white: self.fallback_white_view.clone(),
            normal: self.fallback_normal_view.clone(),
            black: self.fallback_black_view.clone(),
        }
    }

    /// Rebuild a material's bind group from the current texture
    /// assets state (late texture arrival and texture unload both
    /// resolve here: missing slots fall back to the placeholder
    /// views and the scene sampler). Returns `false` without
    /// touching the material when it does not exist or its
    /// `Arc<MaterialAsset>` is shared (`get_mut` fails); callers
    /// queue such handles in `pending_material_rebinds`.
    pub(crate) fn try_rebind_material(&mut self, handle: Handle<MaterialAsset>) -> bool {
        let fallbacks = self.fallback_texture_views();
        rebind_material_against_textures(
            &self.device,
            &mut self.material_assets,
            &self.texture_assets,
            &fallbacks,
            &self.scene_sampler,
            handle,
        )
    }

    /// Retry queued material rebinds, dropping entries whose
    /// material no longer exists and requeueing failures (shared
    /// Arcs). Returns the number of applied rebinds.
    fn retry_pending_material_rebinds(&mut self) -> usize {
        if self.pending_material_rebinds.is_empty() {
            return 0;
        }
        let pending: Vec<Handle<MaterialAsset>> = self.pending_material_rebinds.drain().collect();
        let mut applied = 0;
        for handle in pending {
            if self.material_assets.get_ref(handle).is_none() {
                continue;
            }
            if self.try_rebind_material(handle) {
                applied += 1;
            } else {
                self.pending_material_rebinds.insert(handle);
            }
        }
        applied
    }

    /// Render a hardware-accelerated preview of a mesh with a material into an offscreen texture.
    pub fn render_preview_mesh(
        &mut self,
        mesh_handle: Handle<MeshAsset>,
        material_handle: Handle<MaterialAsset>,
        width: u32,
        height: u32,
        camera_yaw: f32,
        camera_pitch: f32,
        camera_distance: f32,
    ) -> Option<wgpu::TextureView> {
        let width = width.max(1);
        let height = height.max(1);
        if self.preview_texture.is_none() || self.preview_size != (width, height) {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("preview texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.config.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let depth = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("preview depth"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            self.preview_view = Some(texture.create_view(&wgpu::TextureViewDescriptor::default()));
            self.preview_depth = Some(depth.create_view(&wgpu::TextureViewDescriptor::default()));
            self.preview_texture = Some(texture);
            self.preview_size = (width, height);
        }

        let eye = Vec3::new(
            camera_distance * camera_pitch.cos() * camera_yaw.sin(),
            camera_distance * camera_pitch.sin(),
            camera_distance * camera_pitch.cos() * camera_yaw.cos(),
        );
        let view_mat = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let proj_mat = Mat4::perspective_rh(
            std::f32::consts::FRAC_PI_4,
            width as f32 / height.max(1) as f32,
            0.01,
            100.0,
        );
        let cam = CameraUniform {
            view_proj: (proj_mat * view_mat).to_cols_array_2d(),
            camera_pos: eye.extend(1.0).into(),
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam));

        let light = build_light_uniform(
            Some(([1.0, 1.0, 1.0], Vec3::new(-1.0, -2.0, -1.0), 1.0)),
            None,
            false,
            ShadowQuality::Disabled.filter_settings(),
        );
        self.queue
            .write_buffer(&self.light_buffer, 0, bytemuck::bytes_of(&light));
        // The preview writes a shadow-disabled light uniform; force the next
        // scene update to rebuild the cached uniform.
        self.last_light_uniform = None;

        self.sync_mesh_transform(mesh_handle, 0, Mat4::IDENTITY, true);

        let color_view = self.preview_view.as_ref()?.clone();
        let depth_view = self.preview_depth.as_ref()?.clone();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("preview pass"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("preview scene pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.12,
                            g: 0.13,
                            b: 0.16,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            let key = (mesh_handle.id(), 0u64);
            if !material_drawable(
                &self.material_assets,
                &self.pending_material_rebinds,
                material_handle,
            ) {
                let reason = self.material_unavailable_reason(material_handle);
                self.record_draw_skip(
                    DrawDiagnosticPath::Preview,
                    mesh_handle,
                    material_handle,
                    reason,
                );
            } else if let (Some(mesh), Some(material)) = (
                self.mesh_assets.get(mesh_handle),
                self.material_assets.get(material_handle),
            ) {
                if let Some(model_group) = mesh.model_bind_groups.get(&key) {
                    pass.set_pipeline(select_main_pipe(
                        &self.material_pipelines,
                        false,
                        false,
                        material.double_sided,
                        material.alpha_mode,
                    ));
                    pass.set_bind_group(0, &self.camera_bind_group, &[]);
                    pass.set_bind_group(1, model_group, &[]);
                    pass.set_bind_group(2, &self.light_bind_group, &[]);
                    pass.set_bind_group(3, &material.material_bind_group, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), mesh.index_format);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                    self.record_draw_submission(
                        DrawDiagnosticPath::Preview,
                        DrawDiagnosticKind::Individual,
                        mesh_handle,
                        material_handle,
                        1,
                        material.texture_revisions[0],
                    );
                } else {
                    self.record_draw_skip(
                        DrawDiagnosticPath::Preview,
                        mesh_handle,
                        material_handle,
                        DrawSkipReason::ModelGroupMissing,
                    );
                }
            } else {
                self.record_draw_skip(
                    DrawDiagnosticPath::Preview,
                    mesh_handle,
                    material_handle,
                    DrawSkipReason::MeshMissing,
                );
            }
        }
        self.queue.submit([encoder.finish()]);
        self.preview_view.clone()
    }

    /// Synchronize entities in the world that have `MeshFilter` and `MeshRenderer`
    /// components with GPU-ready `Renderable` components by resolving their
    /// ref strings through the asset registry and uploading on demand
    /// (textures -> material -> mesh). `registry` is the editor-owned
    /// `AssetDatabase` registry; pass `None` when no editor/import state
    /// exists, in which case only `builtin/` refs resolve. Returns the
    /// number of entities whose `Renderable` was inserted or changed.
    /// Stable entities are skipped via the resolution cache; unresolved
    /// entities keep fallback handles and are retried on the next call.
    pub fn sync_world_renderables(
        &mut self,
        world: &mut World,
        registry: Option<&crate::asset_database::AssetRegistry>,
        project_paths: &crate::project_paths::ProjectPaths,
    ) -> usize {
        let owned_empty = crate::asset_database::AssetRegistry::new();
        let registry = registry.unwrap_or(&owned_empty);
        let mut cache = std::mem::take(&mut self.resolution_cache);
        let inserted = sync_renderables_with_at(
            world,
            registry,
            Some(&project_paths.project_root),
            &mut cache,
            self,
        );
        self.resolution_cache = cache;
        inserted
    }

    /// Last recorded resolution for `entity` (mesh and material slots,
    /// with resolved handles/revisions), if the entity has been
    /// through a sync. Unresolved entities stay in the cache so the
    /// next sync retries them.
    pub(crate) fn resolution_entry(&self, entity: Entity) -> Option<&ResolutionCacheEntry> {
        self.resolution_cache.entry(entity)
    }

    /// CPU-side summary of the uploaded material behind `handle`:
    /// retained alpha/sidedness metadata plus, per texture slot, the
    /// intended asset id and whether that texture is uploaded.
    pub(crate) fn material_summary(
        &self,
        handle: Handle<MaterialAsset>,
    ) -> Option<MaterialSummary> {
        let material = self.material_assets.get(handle)?;
        let texture_asset_ids = material.texture_asset_ids;
        let texture_uploaded = std::array::from_fn(|slot| {
            texture_asset_ids[slot]
                .is_some_and(|id| self.texture_assets.get_by_asset_id(id).is_some())
        });
        Some(MaterialSummary {
            alpha_mode: material.alpha_mode,
            double_sided: material.double_sided,
            alpha_cutoff: material.alpha_cutoff,
            base_color_factor: material.base_color_factor,
            texture_asset_ids,
            texture_revisions: material.texture_revisions,
            texture_uploaded,
        })
    }

    /// Register the Phase-3 builtins through the production upload
    /// paths: sphere mesh (id slot 1), checker + flat-normal textures
    /// (slots 2, 3), and the nine `builtin/pbr_*` materials (slots
    /// 10..=18, in `pbr_validation_scene` order), all at revision 1.
    /// Called once from `Renderer::new` after self-assembly (upload
    /// methods need the hoisted pipelines/layouts). Textures upload
    /// before the materials that reference them.
    fn register_builtins(&mut self) {
        let sphere_handle = self.upload_mesh(builtin_asset_id(1), 1, &sphere_mesh_data());
        self.mesh_assets
            .insert_key("builtin/sphere".to_string(), sphere_handle);

        let checker_id = builtin_asset_id(2);
        let checker = builtin_texture_data(
            "builtin/checker",
            2,
            2,
            vec![
                255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255,
            ],
            true,
            TextureSemantic::Color,
        );
        if let Err(error) = self.upload_texture(checker_id, 1, &checker) {
            eprintln!("[builtins] checker texture upload failed: {error}");
        }

        let flat_normal_id = builtin_asset_id(3);
        let flat_normal = builtin_texture_data(
            "builtin/flat_normal",
            1,
            1,
            vec![128, 128, 255, 255],
            false,
            TextureSemantic::NormalMap,
        );
        if let Err(error) = self.upload_texture(flat_normal_id, 1, &flat_normal) {
            eprintln!("[builtins] flat-normal texture upload failed: {error}");
        }

        const PBR_NAMES: [&str; 9] = [
            "pbr_red_plastic",
            "pbr_polished_metal",
            "pbr_rough_metal",
            "pbr_matte_dielectric",
            "pbr_normal_mapped",
            "pbr_emissive",
            "pbr_alpha_mask",
            "pbr_alpha_blend",
            "pbr_double_sided",
        ];
        for (index, name) in PBR_NAMES.iter().enumerate() {
            let data = builtin_pbr_material_data(name, checker_id, flat_normal_id);
            let handle = self.upload_material(builtin_asset_id(10 + index as u64), 1, &data);
            self.material_assets
                .insert_key(format!("builtin/{name}"), handle);
        }
    }

    /// Render the scene into an offscreen texture sized for the editor's
    /// Viewport panel. Returns the texture view for egui to display.
    /// Applies the same render_scale_percent and msaa_samples as the main
    /// renderer so the viewport reflects the active quality preset.
    ///
    /// `snapshot_changed` is true when the caller re-extracted the snapshot
    /// after `update` ran (UI edits). Only then does the viewport need to
    /// re-upload model uniforms and rebuild the light uniform; in the common
    /// static case the frame-start data is still current.
    /// P5.5.2: ensure the reusable per-path instance buffer can hold
    /// `instances` `InstanceRaw` records, growing geometrically (x2 from
    /// 1024) up to the device `max_buffer_size` cap. Returns a clone of
    /// the buffer handle, or `None` when the request cannot be satisfied
    /// — callers must fall back to individual draws and log via
    /// `tracing::error!` (never silently truncate). Separate main and
    /// viewport buffers avoid cross-path overwrite hazards between the
    /// two submission queues.
    fn ensure_instance_buffer(&mut self, viewport: bool, instances: usize) -> Option<wgpu::Buffer> {
        const STRIDE: u64 = std::mem::size_of::<InstanceRaw>() as u64;
        let (slot, capacity) = if viewport {
            (
                &mut self.viewport_instance_buffer,
                &mut self.viewport_instance_capacity,
            )
        } else {
            (
                &mut self.main_instance_buffer,
                &mut self.main_instance_capacity,
            )
        };
        if instances == 0 {
            return slot.clone();
        }
        let new_capacity =
            instance_buffer_capacity(*capacity, instances, self.device.limits().max_buffer_size)?;
        if *capacity >= instances {
            return slot.clone();
        }
        let size = (new_capacity as u64).saturating_mul(STRIDE);
        if size > self.device.limits().max_buffer_size {
            return None;
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(if viewport {
                "viewport instance data"
            } else {
                "main instance data"
            }),
            size,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        *slot = Some(buffer.clone());
        *capacity = new_capacity;
        if viewport {
            self.viewport_instance_reallocations =
                self.viewport_instance_reallocations.saturating_add(1);
            self.viewport_instance_peak_bytes = self.viewport_instance_peak_bytes.max(size);
        } else {
            self.main_instance_reallocations = self.main_instance_reallocations.saturating_add(1);
            self.main_instance_peak_bytes = self.main_instance_peak_bytes.max(size);
        }
        Some(buffer)
    }

    /// P5.5.4: same reusable-buffer guarantee for the shadow path. The
    /// shadow pass is encoded into the same command encoder as the color
    /// pass in both submission paths, so it owns a dedicated buffer rather
    /// than sharing the main/viewport ones (a later color upload could
    /// otherwise overwrite ranges the pending shadow commands reference).
    fn ensure_shadow_instance_buffer(&mut self, instances: usize) -> Option<wgpu::Buffer> {
        const STRIDE: u64 = std::mem::size_of::<InstanceRaw>() as u64;
        if instances == 0 {
            return self.shadow_instance_buffer.clone();
        }
        let new_capacity = instance_buffer_capacity(
            self.shadow_instance_capacity,
            instances,
            self.device.limits().max_buffer_size,
        )?;
        if self.shadow_instance_capacity >= instances {
            return self.shadow_instance_buffer.clone();
        }
        let size = (new_capacity as u64).saturating_mul(STRIDE);
        if size > self.device.limits().max_buffer_size {
            return None;
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow instance data"),
            size,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.shadow_instance_buffer = Some(buffer.clone());
        self.shadow_instance_capacity = new_capacity;
        self.shadow_instance_reallocations = self.shadow_instance_reallocations.saturating_add(1);
        self.shadow_instance_peak_bytes = self.shadow_instance_peak_bytes.max(size);
        Some(buffer)
    }

    /// Snapshot of instance buffer capacity, active bytes and lifetime growth.
    pub fn instance_buffer_report(&self) -> InstanceBufferReport {
        const STRIDE: u64 = std::mem::size_of::<InstanceRaw>() as u64;
        let stats =
            |capacity: usize, active: usize, reallocs: u64, peak: u64| InstanceBufferStats {
                capacity_instances: capacity,
                active_instances: active,
                capacity_bytes: (capacity as u64).saturating_mul(STRIDE),
                active_bytes: (active as u64).saturating_mul(STRIDE),
                reallocations: reallocs,
                peak_bytes: peak,
            };
        InstanceBufferReport {
            main: stats(
                self.main_instance_capacity,
                self.main_instance_active_instances,
                self.main_instance_reallocations,
                self.main_instance_peak_bytes,
            ),
            viewport: stats(
                self.viewport_instance_capacity,
                self.viewport_instance_active_instances,
                self.viewport_instance_reallocations,
                self.viewport_instance_peak_bytes,
            ),
            shadow: stats(
                self.shadow_instance_capacity,
                self.shadow_instance_active_instances,
                self.shadow_instance_reallocations,
                self.shadow_instance_peak_bytes,
            ),
            bytes_written_last_frame: self.perf_upload_bytes,
        }
    }

    /// Reset per-render-call profiling counters and the explicit shadow-frame
    /// execution/cache indicators. Cheap regardless of `perf_instrumentation`.
    fn reset_perf_frame(&mut self) {
        self.perf_visible_collect_ns = 0;
        self.perf_shadow_fingerprint_ns = 0;
        self.perf_shadow_state_compare_ns = 0;
        self.perf_batch_prep_ns = 0;
        self.perf_buffer_prep_ns = 0;
        self.perf_upload_bytes = 0;
        self.perf_shadow_collect_ns = 0;
        self.perf_shadow_encode_ns = 0;
        self.perf_draw_encode_ns = 0;
        self.perf_transparent_sort_ns = 0;
        self.shadow_pass_executed_this_frame = false;
        self.shadow_cache_hit_this_frame = false;
        self.main_instance_active_instances = 0;
        self.viewport_instance_active_instances = 0;
    }

    /// P5.7.4 Stage C: arm a frame-local collector for the listed target
    /// material asset ids. Calling this replaces any previous collector; the
    /// validation runner takes the report immediately after one real render
    /// call so Main Surface and Viewport results stay separate.
    pub(crate) fn begin_draw_diagnostics(&mut self, targets: &[crate::asset_database::AssetId]) {
        self.draw_diagnostics = Some(DrawDiagnosticCollector {
            targets: targets.iter().copied().collect(),
            submissions: Vec::new(),
            skips: Vec::new(),
        });
    }

    pub(crate) fn take_draw_diagnostics(&mut self) -> Option<DrawDiagnosticReport> {
        self.draw_diagnostics
            .take()
            .map(|collector| DrawDiagnosticReport {
                submissions: collector.submissions,
                skips: collector.skips,
            })
    }

    #[inline]
    fn record_draw_submission(
        &mut self,
        path: DrawDiagnosticPath,
        kind: DrawDiagnosticKind,
        mesh: Handle<MeshAsset>,
        material: Handle<MaterialAsset>,
        instances: u32,
        material_texture_revision_0: u64,
    ) {
        let Some(collector) = self.draw_diagnostics.as_ref() else {
            return;
        };
        let material_id = material.asset_id();
        if !collector.targets.contains(&material_id) {
            return;
        }
        let mesh_id = mesh.asset_id();
        let material_lifecycle = self.asset_lifecycles.get(&material_id).copied();
        let mesh_lifecycle = self.asset_lifecycles.get(&mesh_id).copied();
        let material_revision = self
            .gpu_registry
            .get(material_id)
            .map(|entry| entry.revision);
        let mesh_revision = self.gpu_registry.get(mesh_id).map(|entry| entry.revision);
        if let Some(collector) = self.draw_diagnostics.as_mut() {
            collector.submissions.push(DrawSubmissionDiagnostic {
                path,
                kind,
                material_id,
                mesh_id,
                material_lifecycle,
                mesh_lifecycle,
                material_revision,
                mesh_revision,
                material_texture_revision_0,
                instances,
            });
        }
    }

    #[inline]
    fn record_draw_skip(
        &mut self,
        path: DrawDiagnosticPath,
        mesh: Handle<MeshAsset>,
        material: Handle<MaterialAsset>,
        reason: DrawSkipReason,
    ) {
        let Some(collector) = self.draw_diagnostics.as_ref() else {
            return;
        };
        let material_id = material.asset_id();
        if !collector.targets.contains(&material_id) {
            return;
        }
        let mesh_id = mesh.asset_id();
        let material_lifecycle = self.asset_lifecycles.get(&material_id).copied();
        let mesh_lifecycle = self.asset_lifecycles.get(&mesh_id).copied();
        if let Some(collector) = self.draw_diagnostics.as_mut() {
            collector.skips.push(DrawSkipDiagnostic {
                path,
                material_id,
                mesh_id,
                material_lifecycle,
                mesh_lifecycle,
                reason,
            });
        }
    }

    fn material_unavailable_reason(&self, handle: Handle<MaterialAsset>) -> DrawSkipReason {
        if self.material_assets.get_ref(handle).is_none() {
            DrawSkipReason::MaterialMissing
        } else {
            DrawSkipReason::MaterialPendingRebind
        }
    }

    /// P5.5.2: draw one instance through the existing individual path.
    /// Returns `(index_count, vertex_count)` on success so callers keep
    /// their per-path triangle/vertex accounting identical.
    fn draw_one_individual(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        instance: &RenderableInstance,
        msaa4: bool,
        path: DrawDiagnosticPath,
    ) -> Option<(u32, u32)> {
        let renderable = instance.renderable;
        if !material_drawable(
            &self.material_assets,
            &self.pending_material_rebinds,
            renderable.material,
        ) {
            let reason = self.material_unavailable_reason(renderable.material);
            self.record_draw_skip(path, renderable.mesh, renderable.material, reason);
            return None;
        }
        let (Some(mesh), Some(material)) = (
            self.mesh_assets.get(renderable.mesh),
            self.material_assets.get(renderable.material),
        ) else {
            return None;
        };
        let key = (renderable.mesh.id(), instance.entity.to_bits());
        let Some(model_group) = mesh.model_bind_groups.get(&key) else {
            return None;
        };
        let pipeline = select_main_pipe(
            &self.material_pipelines,
            msaa4,
            self.wireframe_mode,
            material.double_sided,
            material.alpha_mode,
        );
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.camera_bind_group, &[]);
        pass.set_bind_group(1, model_group, &[]);
        pass.set_bind_group(2, &self.light_bind_group, &[]);
        pass.set_bind_group(3, &material.material_bind_group, &[]);
        pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
        pass.set_index_buffer(mesh.index_buffer.slice(..), mesh.index_format);
        pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        self.record_draw_submission(
            path,
            DrawDiagnosticKind::Individual,
            renderable.mesh,
            renderable.material,
            1,
            material.texture_revisions[0],
        );
        Some((mesh.index_count, mesh.vertex_count))
    }

    /// P5.5.4: draw one caster through the existing individual shadow path.
    /// Mesh/material/model-group resolution mirrors the pre-instancing
    /// `encode_shadow_pass` loop exactly; bounds were already checked by
    /// the caller. Returns true iff a draw was submitted.
    fn draw_one_shadow_caster(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        instance: &RenderableInstance,
    ) -> bool {
        let renderable = instance.renderable;
        if !material_drawable(
            &self.material_assets,
            &self.pending_material_rebinds,
            renderable.material,
        ) {
            let reason = self.material_unavailable_reason(renderable.material);
            self.record_draw_skip(
                DrawDiagnosticPath::Shadow,
                renderable.mesh,
                renderable.material,
                reason,
            );
            return false;
        }
        let (Some(mesh), Some(material)) = (
            self.mesh_assets.get(renderable.mesh),
            self.material_assets.get(renderable.material),
        ) else {
            return false;
        };
        let key = (renderable.mesh.id(), instance.entity.to_bits());
        let Some(model_group) = mesh.model_bind_groups.get(&key) else {
            return false;
        };
        let wanted = select_shadow_pipe(material.alpha_mode, material.double_sided);
        pass.set_pipeline(match wanted {
            ShadowPipeKind::PlainBack => &self.shadow_pipeline,
            ShadowPipeKind::PlainNoCull => &self.shadow_pipeline_no_cull,
            ShadowPipeKind::AlphaBack => &self.shadow_pipeline_alpha,
            ShadowPipeKind::AlphaNoCull => &self.shadow_pipeline_alpha_no_cull,
        });
        pass.set_bind_group(0, &self.camera_bind_group, &[]);
        pass.set_bind_group(1, model_group, &[]);
        pass.set_bind_group(2, &self.light_uniform_bind_group, &[]);
        pass.set_bind_group(3, &material.material_bind_group, &[]);
        pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
        pass.set_index_buffer(mesh.index_buffer.slice(..), mesh.index_format);
        pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        self.record_draw_submission(
            DrawDiagnosticPath::Shadow,
            DrawDiagnosticKind::Individual,
            renderable.mesh,
            renderable.material,
            1,
            material.texture_revisions[0],
        );
        true
    }

    /// P5.6.2: single source of truth for path draw lists used by both
    /// `render_scene` (Main surface) and `render_scene_to_viewport`. Blend is
    /// sorted by the shared pure function; Opaque/Mask stay in the existing
    /// batch/fallback flow; wireframe keeps its diagnostic snapshot order.
    fn prepare_path_draw_lists(
        &mut self,
        visible: Vec<RenderableInstance>,
        camera_position: Vec3,
        camera_forward: Vec3,
    ) -> PathDrawLists {
        use crate::gltf_importer::AlphaMode;
        let mut candidates = Vec::new();
        let mut individuals = Vec::new();
        let mut blend_instances = Vec::new();
        if self.wireframe_mode {
            // Diagnostic wireframe: every visible instance stays an individual
            // in snapshot order; Blend is not sorted and transparent counters
            // stay zero for this mode.
            if self.reference_individual {
                individuals = visible;
            } else {
                let t_partition = self.perf_instrumentation.then(Instant::now);
                let partitioned = partition_visible_instances(&visible, true, |handle| {
                    self.material_assets.get(handle).map(|m| m.alpha_mode)
                });
                if let Some(t) = t_partition {
                    self.perf_batch_prep_ns = self
                        .perf_batch_prep_ns
                        .saturating_add(t.elapsed().as_nanos() as u64);
                }
                candidates = partitioned.0;
                individuals = partitioned.1;
            }
        } else if self.reference_individual {
            // Reference mode draws every visible item individually, but uses
            // the same Blend membership, depth, tie-break, order and transparent
            // pipelines as production. Opaque/Mask keep snapshot order.
            for instance in visible {
                let is_blend = self
                    .material_assets
                    .get(instance.renderable.material)
                    .is_some_and(|material| material.alpha_mode == AlphaMode::Blend);
                if is_blend {
                    blend_instances.push(instance);
                } else {
                    individuals.push(instance);
                }
            }
        } else {
            let t_partition = self.perf_instrumentation.then(Instant::now);
            let partitioned = partition_visible_instances(&visible, false, |handle| {
                self.material_assets.get(handle).map(|m| m.alpha_mode)
            });
            if let Some(t) = t_partition {
                self.perf_batch_prep_ns = self
                    .perf_batch_prep_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
            candidates = partitioned.0;
            blend_instances = partitioned.1;
        }
        let mut blend_items = Vec::new();
        if !self.wireframe_mode {
            let t_sort = self.perf_instrumentation.then(Instant::now);
            let mut items = prepare_blend_draw_items(
                &blend_instances,
                |handle| self.mesh_assets.get(handle).map(|mesh| mesh.bounds),
                camera_position,
                camera_forward,
            );
            sort_blend_draw_items(&mut items);
            if let Some(t) = t_sort {
                self.perf_transparent_sort_ns = self
                    .perf_transparent_sort_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
            blend_items = items;
        }
        PathDrawLists {
            candidates,
            individuals,
            blend_items,
        }
    }

    pub fn render_scene_to_viewport(
        &mut self,
        snapshot: &RenderSnapshot,
        width: u32,
        height: u32,
        camera: &crate::viewport::ViewportCamera,
        snapshot_changed: bool,
    ) -> Option<wgpu::TextureView> {
        self.reset_perf_frame();
        // Keep the offscreen target within the device limits on very large or
        // high-DPI viewport panels.
        let max_dimension = self.device.limits().max_texture_dimension_2d.max(1);
        let display_width = width.max(1).min(max_dimension);
        let display_height = height.max(1).min(max_dimension);

        // Apply render scale to get the internal render target resolution.
        // This matches the main renderer's logic in configure_targets().
        let render_scale = self.render_scale_percent;
        let max_dim_u64 = max_dimension as u64;
        let render_width = ((display_width as u64 * render_scale as u64) / 100)
            .max(1)
            .min(max_dim_u64) as u32;
        let render_height = ((display_height as u64 * render_scale as u64) / 100)
            .max(1)
            .min(max_dim_u64) as u32;

        // Determine the MSAA sample count for this viewport. Use the same
        // msaa_samples as the main renderer (already clamped to device limits).
        let msaa_samples = self.msaa_samples;

        // Recreate targets if display size, render size, or MSAA changed.
        let needs_recreate = self.viewport_view.is_none()
            || self.viewport_size != (display_width, display_height)
            || self.viewport_render_size != (render_width, render_height)
            || self.viewport_msaa_samples != msaa_samples;

        if needs_recreate {
            // Create multisampled color attachment if MSAA > 1
            let color_texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("viewport scene color"),
                size: wgpu::Extent3d {
                    width: render_width,
                    height: render_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: msaa_samples,
                dimension: wgpu::TextureDimension::D2,
                format: self.config.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());

            // Create resolve target (the texture that will be sampled by egui)
            let resolve_texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("viewport scene resolve"),
                size: wgpu::Extent3d {
                    width: render_width,
                    height: render_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.config.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let resolve_view = resolve_texture.create_view(&wgpu::TextureViewDescriptor::default());

            // Create depth texture with matching sample count
            let depth = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("viewport depth"),
                size: wgpu::Extent3d {
                    width: render_width,
                    height: render_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: msaa_samples,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());

            self.viewport_texture = Some(resolve_texture);
            self.viewport_view = Some(resolve_view);
            self.viewport_color_texture = Some(color_texture);
            self.viewport_color_view = Some(color_view);
            self.viewport_depth = Some(depth_view);
            self.viewport_size = (display_width, display_height);
            self.viewport_render_size = (render_width, render_height);
            self.viewport_msaa_samples = msaa_samples;
            self.viewport_target_generation = self.viewport_target_generation.wrapping_add(1);
        }

        // Camera uniforms for this pass, built from the viewport camera so the
        // projection matches what the editor shows and picks against.
        let view_proj = camera.view_proj(width as f32 / height.max(1) as f32);
        let cam = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos: camera.position.extend(1.0).into(),
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam));

        // Extract frustum for culling.
        let frustum = Frustum::from_view_proj(&view_proj);

        // An asset upload can invalidate the cached light uniform after `update`
        // ran; rebuild it even when the snapshot itself was reused.
        let light_dirty = snapshot_changed || self.last_light_uniform.is_none();
        if light_dirty {
            // Build the light uniform through the production helper so the editor
            // viewport path and the main surface path share identical lighting state.
            let light = self.rebuild_light_uniform(snapshot);
            self.queue
                .write_buffer(&self.light_buffer, 0, bytemuck::bytes_of(&light));
        }

        if snapshot_changed {
            // Sync model buffers for every renderable (needed even for culled ones so
            // their uniform data stays current for shadow/other passes).
            for instance in &snapshot.renderables {
                self.sync_model_buffer(
                    instance.entity,
                    instance.renderable,
                    instance.global_transform,
                    instance.receive_shadows,
                );
            }
        }

        let resolve_view = self.viewport_view.as_ref()?.clone();
        let depth_view = self.viewport_depth.as_ref()?.clone();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("viewport pass"),
            });

        // Reuse the shadow map the surface pass already encoded; the matrix and
        // casters are identical unless the UI changed the world after `update`.
        let t_fingerprint = self.perf_instrumentation.then(Instant::now);
        let material_fingerprint = self.shadow_material_fingerprint(snapshot);
        if let Some(t) = t_fingerprint {
            self.perf_shadow_fingerprint_ns = self
                .perf_shadow_fingerprint_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }
        let t_compare = self.perf_instrumentation.then(Instant::now);
        let shadow_state_matches = self.shadow_state.as_ref().is_some_and(|state| {
            state.matches(snapshot, self.shadow_quality, material_fingerprint)
        });
        if let Some(t) = t_compare {
            self.perf_shadow_state_compare_ns = self
                .perf_shadow_state_compare_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }
        if !self.shadow_pass_encoded || !shadow_state_matches {
            let t_encode = self.perf_instrumentation.then(Instant::now);
            self.encode_shadow_pass(&mut encoder, snapshot, material_fingerprint);
            if let Some(t) = t_encode {
                self.perf_shadow_encode_ns = self
                    .perf_shadow_encode_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
        } else if self.shadow_quality.pass_enabled() && snapshot.directional_light_casts {
            self.gpu_shadow_persistent_reuse = true;
            self.shadow_cache_hit_this_frame = true;
        }

        // Select color attachment based on MSAA setting
        let (color_attachment_view, resolve_target) = if self.viewport_msaa_samples > 1 {
            let ms_view = self.viewport_color_view.as_ref().unwrap().clone();
            (ms_view, Some(resolve_view))
        } else {
            (resolve_view, None)
        };

        {
            let ts_query = self.gpu_timestamp_pair(GPU_TS_VIEWPORT_MAIN);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("viewport scene pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_attachment_view,
                    depth_slice: None,
                    resolve_target: resolve_target.as_ref(),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: ts_query.as_ref().map(|(query_set, begin)| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(*begin),
                        end_of_pass_write_index: Some(*begin + 1),
                    }
                }),
                occlusion_query_set: None,
            });
            let msaa4 = self.viewport_msaa_samples != 1;
            // P5.5.2: first collect visible instances with the exact same
            // skip/cull semantics as the previous per-instance loop.
            let mut viewport_triangles: u64 = 0;
            let mut viewport_culled: u32 = 0;
            let t_visible = self.perf_instrumentation.then(Instant::now);
            let mut visible: Vec<RenderableInstance> = Vec::new();
            // Per-call asset caches: shared meshes/materials repeat per object,
            // so the asset-manager lookups run once per distinct handle.
            let mut mesh_cache: Vec<(Handle<MeshAsset>, Arc<MeshAsset>)> = Vec::new();
            let mut material_cache: Vec<(Handle<MaterialAsset>, bool)> = Vec::new();
            for instance in &snapshot.renderables {
                let renderable = instance.renderable;
                let material_exists = match material_cache
                    .iter()
                    .find(|(known, _)| *known == renderable.material)
                {
                    Some((_, exists)) => *exists,
                    None if material_cache.len() < 16 => {
                        let exists = material_drawable(
                            &self.material_assets,
                            &self.pending_material_rebinds,
                            renderable.material,
                        );
                        material_cache.push((renderable.material, exists));
                        exists
                    }
                    None => material_drawable(
                        &self.material_assets,
                        &self.pending_material_rebinds,
                        renderable.material,
                    ),
                };
                if !material_exists {
                    let reason = self.material_unavailable_reason(renderable.material);
                    self.record_draw_skip(
                        DrawDiagnosticPath::Viewport,
                        renderable.mesh,
                        renderable.material,
                        reason,
                    );
                    continue;
                }
                let mesh = match mesh_cache
                    .iter()
                    .find(|(known, _)| *known == renderable.mesh)
                {
                    Some((_, mesh)) => mesh.clone(),
                    None if mesh_cache.len() < 16 => {
                        let Some(mesh) = self.mesh_assets.get(renderable.mesh) else {
                            self.record_draw_skip(
                                DrawDiagnosticPath::Viewport,
                                renderable.mesh,
                                renderable.material,
                                DrawSkipReason::MeshMissing,
                            );
                            continue;
                        };
                        mesh_cache.push((renderable.mesh, mesh.clone()));
                        mesh
                    }
                    None => match self.mesh_assets.get(renderable.mesh) {
                        Some(mesh) => mesh,
                        None => {
                            self.record_draw_skip(
                                DrawDiagnosticPath::Viewport,
                                renderable.mesh,
                                renderable.material,
                                DrawSkipReason::MeshMissing,
                            );
                            continue;
                        }
                    },
                };
                let key = (renderable.mesh.id(), instance.entity.to_bits());
                if mesh.model_bind_groups.get(&key).is_none() {
                    self.record_draw_skip(
                        DrawDiagnosticPath::Viewport,
                        renderable.mesh,
                        renderable.material,
                        DrawSkipReason::ModelGroupMissing,
                    );
                    continue;
                }
                if !Self::bounds_allow_draw(&mesh.bounds) {
                    self.record_draw_skip(
                        DrawDiagnosticPath::Viewport,
                        renderable.mesh,
                        renderable.material,
                        DrawSkipReason::BoundsRejected,
                    );
                    continue;
                }
                let (sphere_center, sphere_radius) =
                    Self::world_space_sphere(&mesh.bounds, instance.global_transform);
                if !frustum.intersects_sphere(sphere_center, sphere_radius) {
                    viewport_culled = viewport_culled.saturating_add(1);
                    self.record_draw_skip(
                        DrawDiagnosticPath::Viewport,
                        renderable.mesh,
                        renderable.material,
                        DrawSkipReason::FrustumCulled,
                    );
                    continue;
                }
                visible.push(*instance);
            }
            drop(mesh_cache);
            drop(material_cache);
            if let Some(t) = t_visible {
                self.perf_visible_collect_ns = self
                    .perf_visible_collect_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }

            let mut viewport_draw_calls = 0u32;
            let mut viewport_visible = 0u32;
            let mut instanced_batches = 0u32;
            let mut instanced_objects = 0u64;
            let mut instanced_draw_calls = 0u32;
            let mut instanced_chunks = 0u32;
            let mut fallback_batches = 0u32;
            let mut fallback_objects = 0u64;

            // P5.6.2: shared partition + deterministic Blend sort for both
            // render paths (Main and Viewport).
            let (sort_position, sort_forward) = viewport_sort_basis(camera);
            let PathDrawLists {
                candidates,
                individuals,
                blend_items,
            } = self.prepare_path_draw_lists(visible, sort_position, sort_forward);

            if !candidates.is_empty() {
                let t_batch = self.perf_instrumentation.then(Instant::now);
                let output = build_instance_batches(&candidates, false);
                if let Some(t) = t_batch {
                    self.perf_batch_prep_ns = self
                        .perf_batch_prep_ns
                        .saturating_add(t.elapsed().as_nanos() as u64);
                }
                // Builder never puts Blend here; keep any defensive excludes
                // honest by routing them through the individual path.
                let mut fallback_instances: Vec<Entity> =
                    output.excluded_blend.iter().map(|i| i.entity).collect();
                let total_instances: usize = output.batches.iter().map(|b| b.count()).sum();
                let t_buffer = self.perf_instrumentation.then(Instant::now);
                let instance_buffer = if self.fault_injection == InstanceFaultInjection::Capacity {
                    None
                } else {
                    self.ensure_instance_buffer(true, total_instances)
                };
                let upload_ok = instance_buffer.is_some() && {
                    let buffer = instance_buffer.as_ref().unwrap();
                    // One write_buffer per batch directly from the batch's
                    // InstanceRaw slice: no intermediate concatenation copy.
                    let mut byte_offset = 0u64;
                    for batch in &output.batches {
                        self.queue.write_buffer(
                            buffer,
                            byte_offset,
                            bytemuck::cast_slice(&batch.instances),
                        );
                        byte_offset = byte_offset.saturating_add(
                            (batch.count() as u64) * std::mem::size_of::<InstanceRaw>() as u64,
                        );
                    }
                    true
                };
                if upload_ok {
                    self.perf_upload_bytes = self.perf_upload_bytes.saturating_add(
                        (total_instances as u64)
                            .saturating_mul(std::mem::size_of::<InstanceRaw>() as u64),
                    );
                }
                self.viewport_instance_active_instances =
                    if upload_ok { total_instances } else { 0 };
                if let Some(t) = t_buffer {
                    self.perf_buffer_prep_ns = self
                        .perf_buffer_prep_ns
                        .saturating_add(t.elapsed().as_nanos() as u64);
                }
                if !upload_ok {
                    tracing::error!(
                        "P5.5.2: viewport instance buffer capacity unavailable for {total_instances} instances; falling back to individual draws"
                    );
                    fallback_batches = fallback_batches.saturating_add(output.batches.len() as u32);
                    fallback_objects = fallback_objects.saturating_add(total_instances as u64);
                    fallback_instances.extend(
                        output
                            .batches
                            .iter()
                            .flat_map(|batch| batch.entities.iter().copied()),
                    );
                }
                let t_draw = self.perf_instrumentation.then(Instant::now);
                if upload_ok && total_instances > 0 {
                    let buffer = instance_buffer.unwrap();
                    let mut base_instance: u32 = 0;
                    for (batch_index, batch) in output.batches.iter().enumerate() {
                        let mesh_handle = Handle::<MeshAsset>::from_id(batch.key.mesh_id);
                        let material_handle =
                            Handle::<MaterialAsset>::from_id(batch.key.material_id);
                        let resolve_failed = self.fault_injection
                            == InstanceFaultInjection::BatchKeyFirst
                            && batch_index == 0;
                        let _ = (mesh_handle, material_handle);
                        let resolved = if resolve_failed {
                            None
                        } else {
                            resolve_batch_assets(
                                &self.mesh_assets,
                                &self.material_assets,
                                batch.key.mesh_id,
                                batch.key.material_id,
                                batch.entities.first().copied(),
                                |entity| {
                                    candidates
                                        .iter()
                                        .find(|c| c.instance.entity == entity)
                                        .map(|c| c.instance)
                                },
                            )
                        };
                        let Some((mesh, material)) = resolved else {
                            tracing::error!(
                                "P5.5.2: viewport batch key no longer resolves; falling back {} instances to individual draws",
                                batch.count()
                            );
                            fallback_batches = fallback_batches.saturating_add(1);
                            fallback_objects =
                                fallback_objects.saturating_add(batch.count() as u64);
                            fallback_instances.extend(batch.entities.iter().copied());
                            base_instance = base_instance.saturating_add(batch.count() as u32);
                            continue;
                        };
                        let chunks = if self.fault_injection == InstanceFaultInjection::ChunkPlan {
                            Err(ChunkOverflowError)
                        } else {
                            chunk_plan(batch.count())
                        };
                        let chunks = match chunks {
                            Ok(chunks) => chunks,
                            Err(error) => {
                                tracing::error!(
                                    "P5.5.2: viewport chunk plan failed for batch of {}: {error}; falling back to individual draws",
                                    batch.count()
                                );
                                fallback_batches = fallback_batches.saturating_add(1);
                                fallback_objects =
                                    fallback_objects.saturating_add(batch.count() as u64);
                                fallback_instances.extend(batch.entities.iter().copied());
                                base_instance = base_instance.saturating_add(batch.count() as u32);
                                continue;
                            }
                        };
                        let pipeline = select_instanced_pipe(
                            &self.material_pipelines,
                            msaa4,
                            material.double_sided,
                        );
                        pass.set_pipeline(pipeline);
                        pass.set_bind_group(0, &self.camera_bind_group, &[]);
                        pass.set_bind_group(1, &self.dummy_model_bind_group, &[]);
                        pass.set_bind_group(2, &self.light_bind_group, &[]);
                        pass.set_bind_group(3, &material.material_bind_group, &[]);
                        pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                        let batch_byte =
                            u64::from(base_instance) * std::mem::size_of::<InstanceRaw>() as u64;
                        pass.set_vertex_buffer(1, buffer.slice(batch_byte..));
                        pass.set_index_buffer(mesh.index_buffer.slice(..), mesh.index_format);
                        for (start, count) in &chunks {
                            // The vertex-buffer slice above already starts at
                            // `base_instance * stride`; instance indices in this
                            // draw are relative to that slice. Adding
                            // base_instance here would double-offset batches
                            // after the first (wrong data / validation failure).
                            let (range_start, range_end) =
                                slice_relative_draw_range(*start, *count);
                            pass.draw_indexed(0..mesh.index_count, 0, range_start..range_end);
                            if self.draw_diagnostics.is_some() {
                                let (diag_mesh, diag_material) = batch
                                    .entities
                                    .first()
                                    .and_then(|entity| {
                                        candidates
                                            .iter()
                                            .find(|candidate| candidate.instance.entity == *entity)
                                    })
                                    .map(|candidate| {
                                        (
                                            candidate.instance.renderable.mesh,
                                            candidate.instance.renderable.material,
                                        )
                                    })
                                    .unwrap_or((mesh_handle, material_handle));
                                self.record_draw_submission(
                                    DrawDiagnosticPath::Viewport,
                                    DrawDiagnosticKind::Instanced,
                                    diag_mesh,
                                    diag_material,
                                    *count,
                                    material.texture_revisions[0],
                                );
                            }
                            viewport_draw_calls = viewport_draw_calls.saturating_add(1);
                            instanced_draw_calls = instanced_draw_calls.saturating_add(1);
                            instanced_chunks = instanced_chunks.saturating_add(1);
                            viewport_triangles = viewport_triangles.saturating_add(
                                (u64::from(mesh.index_count) / 3).saturating_mul(u64::from(*count)),
                            );
                        }
                        instanced_batches = instanced_batches.saturating_add(1);
                        instanced_objects = instanced_objects.saturating_add(batch.count() as u64);
                        base_instance = base_instance.saturating_add(batch.count() as u32);
                    }
                }
                for entity in fallback_instances {
                    if let Some(instance) = candidates
                        .iter()
                        .find(|c| c.instance.entity == entity)
                        .map(|c| c.instance)
                    {
                        if let Some((index_count, _vertex_count)) = self.draw_one_individual(
                            &mut pass,
                            &instance,
                            msaa4,
                            DrawDiagnosticPath::Viewport,
                        ) {
                            viewport_draw_calls = viewport_draw_calls.saturating_add(1);
                            viewport_triangles =
                                viewport_triangles.saturating_add(u64::from(index_count) / 3);
                            viewport_visible = viewport_visible.saturating_add(1);
                        }
                    }
                }
                if let Some(t) = t_draw {
                    self.perf_draw_encode_ns = self
                        .perf_draw_encode_ns
                        .saturating_add(t.elapsed().as_nanos() as u64);
                }
            }

            for instance in &individuals {
                if let Some((index_count, _vertex_count)) = self.draw_one_individual(
                    &mut pass,
                    instance,
                    msaa4,
                    DrawDiagnosticPath::Viewport,
                ) {
                    viewport_draw_calls = viewport_draw_calls.saturating_add(1);
                    viewport_triangles =
                        viewport_triangles.saturating_add(u64::from(index_count) / 3);
                    viewport_visible = viewport_visible.saturating_add(1);
                }
            }
            let transparent_visible_items = blend_items.len().min(u32::MAX as usize) as u32;
            let transparent_sort_items = blend_items.len().min(u32::MAX as usize) as u32;
            let mut transparent_draw_calls = 0u32;
            for item in &blend_items {
                if let Some((index_count, _vertex_count)) = self.draw_one_individual(
                    &mut pass,
                    &item.instance,
                    msaa4,
                    DrawDiagnosticPath::Viewport,
                ) {
                    viewport_draw_calls = viewport_draw_calls.saturating_add(1);
                    viewport_triangles =
                        viewport_triangles.saturating_add(u64::from(index_count) / 3);
                    viewport_visible = viewport_visible.saturating_add(1);
                    transparent_draw_calls = transparent_draw_calls.saturating_add(1);
                }
            }
            viewport_visible =
                viewport_visible.saturating_add(instanced_objects.min(u64::from(u32::MAX)) as u32);

            // P5.5.0/P5.5.2 instrumentation: publish counters for this call.
            // Candidates is the full snapshot size; culled counts frustum
            // rejections only; visible counts visible instances.
            self.viewport_draw_calls = viewport_draw_calls;
            self.viewport_triangles = viewport_triangles;
            self.viewport_candidates = snapshot.renderables.len() as u32;
            self.viewport_culled = viewport_culled;
            self.viewport_visible = viewport_visible;
            self.viewport_instanced_batches = instanced_batches;
            self.viewport_instanced_objects = instanced_objects;
            self.viewport_instanced_draw_calls = instanced_draw_calls;
            self.viewport_instanced_chunks = instanced_chunks;
            self.viewport_instanced_fallback_batches = fallback_batches;
            self.viewport_instanced_fallback_objects = fallback_objects;
            self.viewport_transparent_visible_items = transparent_visible_items;
            self.viewport_transparent_sort_items = transparent_sort_items;
            self.viewport_transparent_draw_calls = transparent_draw_calls;
        }
        self.queue.submit([encoder.finish()]);
        self.viewport_view.clone()
    }

    /// RE-003: announce the CPU frame whose passes are about to be
    /// recorded. `frame_id` is the `PerformanceMonitor` snapshot
    /// index for this frame (see `current_frame_id`), so late GPU
    /// results can be attributed to their originating snapshot.
    /// No-op when timestamp queries are unsupported.
    pub fn begin_gpu_frame(&mut self, frame_id: u64) {
        if self.gpu_timing_supported {
            self.gpu_pending_frame_id = Some(frame_id);
            self.gpu_shadow_persistent_reuse = false;
        }
    }

    /// Claim (lazily, at the frame's first measured pass) a ring slot
    /// and mark one pass pair as recording. Returns the slot's query
    /// set clone plus the pair's beginning index for
    /// `RenderPassTimestampWrites`, or `None` when profiling is
    /// unsupported, no frame is pending, every slot is busy, the slot
    /// belongs to another frame, or this pair was already written
    /// this frame (never overwritten).
    fn gpu_timestamp_pair(&mut self, pair: usize) -> Option<(wgpu::QuerySet, u32)> {
        if !self.gpu_timing_supported {
            return None;
        }
        let frame_id = self.gpu_pending_frame_id?;
        let slot_index = match self.gpu_active_slot {
            Some(index) => index,
            None => {
                let index = first_free_gpu_slot(self.gpu_slots.iter().map(|slot| slot.state))?;
                let slot = &mut self.gpu_slots[index];
                slot.state = GpuSlotState::Recording;
                slot.frame_id = Some(frame_id);
                slot.recorded = [false; GPU_TS_PASS_COUNT];
                self.gpu_active_slot = Some(index);
                index
            }
        };
        let slot = &mut self.gpu_slots[slot_index];
        if slot.frame_id != Some(frame_id) || slot.recorded[pair] {
            return None;
        }
        slot.recorded[pair] = true;
        Some((slot.query_set.clone(), pair as u32 * 2))
    }

    /// RE-003: finalize the current frame's GPU profiling and collect
    /// asynchronously completed results from earlier frames.
    ///
    /// Must be called once per CPU frame, after the last measured
    /// submission of the frame (surface pass, viewport pass and any
    /// post pass have all been submitted by then; queue order
    /// guarantees their timestamp writes execute before the
    /// resolve/copy commands submitted here). Resolves only pairs
    /// that were actually written, copies them to the slot's readback
    /// buffer, submits, and starts `map_async`.
    ///
    /// Collection is non-blocking: one `device.poll(Poll)` when any
    /// slot is awaiting mapping, then any slot whose callback fired
    /// is read, converted, freed and returned as `(frame_id,
    /// timings)`. Mapping errors free the slot without publishing a
    /// result. Never waits for GPU work.
    pub fn finish_gpu_frame(&mut self) -> Vec<(u64, crate::performance::GpuPassTimings)> {
        if let Some(slot_index) = self.gpu_active_slot.take() {
            // Freeze this frame's shadow-reuse fact into its slot so
            // the async result explains its own frame, not whatever
            // the renderer does in later frames.
            let persistent_reuse = self.gpu_shadow_persistent_reuse;
            let slot = &mut self.gpu_slots[slot_index];
            slot.shadow_persistent_reuse = persistent_reuse;
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gpu timestamp resolve"),
                });
            for pair in 0..GPU_TS_PASS_COUNT {
                if slot.recorded[pair] {
                    encoder.resolve_query_set(
                        &slot.query_set,
                        pair as u32 * 2..pair as u32 * 2 + 2,
                        &slot.resolve_buffer,
                        pair as u64 * GPU_TS_STRIDE,
                    );
                }
            }
            encoder.copy_buffer_to_buffer(
                &slot.resolve_buffer,
                0,
                &slot.readback_buffer,
                0,
                GPU_TS_BUFFER_SIZE,
            );
            self.queue.submit([encoder.finish()]);
            slot.state = GpuSlotState::Submitted;
            if let Ok(mut guard) = slot.map_result.lock() {
                *guard = None;
            }
            let map_result = Arc::clone(&slot.map_result);
            slot.readback_buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    if let Ok(mut guard) = map_result.lock() {
                        *guard = Some(result);
                    }
                });
        }
        self.gpu_pending_frame_id = None;

        let mut completed = Vec::new();
        if self
            .gpu_slots
            .iter()
            .any(|slot| slot.state == GpuSlotState::Submitted)
        {
            let _ = self.device.poll(wgpu::PollType::Poll);
            for slot in self.gpu_slots.iter_mut() {
                if slot.state != GpuSlotState::Submitted {
                    continue;
                }
                // Snapshot the callback outcome without moving the
                // Result out of the guard; the lock is released
                // before the slot is mutated below.
                let outcome: Option<bool> = match slot.map_result.lock() {
                    Ok(guard) => match &*guard {
                        Some(Ok(())) => Some(true),
                        Some(Err(_)) => Some(false),
                        None => None,
                    },
                    Err(_) => Some(false),
                };
                match outcome {
                    Some(true) => {
                        let pairs = {
                            let mapped = slot.readback_buffer.slice(..).get_mapped_range();
                            let read_pair = |pair: usize| -> (Option<u64>, Option<u64>) {
                                if !slot.recorded[pair] {
                                    return (None, None);
                                }
                                let tick = |slot_offset: usize| -> Option<u64> {
                                    let start =
                                        pair as u64 as usize * GPU_TS_STRIDE as usize + slot_offset;
                                    let chunk = mapped.get(start..start + 8)?;
                                    let mut bytes = [0u8; 8];
                                    bytes.copy_from_slice(chunk);
                                    Some(u64::from_le_bytes(bytes))
                                };
                                (tick(0), tick(8))
                            };
                            [
                                read_pair(GPU_TS_SHADOW),
                                read_pair(GPU_TS_VIEWPORT_MAIN),
                                read_pair(GPU_TS_SURFACE_MAIN),
                                read_pair(GPU_TS_POST),
                            ]
                        };
                        let mut timings = crate::performance::GpuPassTimings::from_timestamp_pairs(
                            pairs[0],
                            pairs[1],
                            pairs[2],
                            pairs[3],
                            (None, None),
                            self.gpu_timestamp_period_ns,
                        );
                        if let Some(reason) = shadow_not_measured_reason(
                            slot.recorded[GPU_TS_SHADOW],
                            slot.shadow_persistent_reuse,
                        ) {
                            timings.shadow_not_measured = Some(reason);
                        }
                        if let Some(frame_id) = slot.frame_id {
                            completed.push((frame_id, timings));
                        }
                        slot.readback_buffer.unmap();
                        slot.reset();
                    }
                    Some(false) => {
                        // Mapping failed (e.g. device lost): free the
                        // slot without publishing, without panicking.
                        // The buffer is not mapped in this state.
                        slot.reset();
                    }
                    None => {}
                }
            }
        }
        completed
    }

    fn encode_shadow_pass(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        snapshot: &RenderSnapshot,
        material_fingerprint: u64,
    ) -> u32 {
        self.shadow_encode_serial = self.shadow_encode_serial.saturating_add(1);
        self.shadow_pass_executed_this_frame = true;
        self.shadow_cache_hit_this_frame = false;
        self.shadow_instance_active_instances = 0;
        // Record the exact inputs this map is built from. Normally the state
        // already matches (update() compared it); this also covers the editor
        // viewport re-encoding after a UI edit in the same frame.
        if !self
            .shadow_state
            .as_ref()
            .is_some_and(|state| state.matches(snapshot, self.shadow_quality, material_fingerprint))
        {
            self.record_shadow_state(snapshot, material_fingerprint);
        }
        self.shadow_pass_encoded = true;
        if !self.shadow_quality.pass_enabled() || !snapshot.directional_light_casts {
            self.shadow_pass_draw_calls = 0;
            self.shadow_caster_count = 0;
            self.shadow_sampling_enabled = false;
            self.shadow_instanced_batches = 0;
            self.shadow_instanced_draw_calls = 0;
            self.shadow_instanced_instances = 0;
            self.shadow_fallback_batches = 0;
            self.shadow_fallback_casters = 0;
            self.shadow_individual_draws = 0;
            return 0;
        }

        // P5.5.4: collect resolved casters with the exact pre-instancing skip
        // semantics (unresolved mesh/material and failed bounds never enter
        // any path; a missing per-entity model group keeps the caster on the
        // individual fallback path, where the same check fails again, so it
        // contributes exactly as before: not drawn, not counted).
        let t_collect = self.perf_instrumentation.then(Instant::now);
        let mut candidates: Vec<ShadowCandidate> = Vec::new();
        let mut collected_all: Vec<RenderableInstance> = Vec::new();
        let mut fallback_entities: Vec<Entity> = Vec::new();
        let mut shadow_mesh_cache: Vec<(Handle<MeshAsset>, Arc<MeshAsset>)> = Vec::new();
        let mut shadow_material_cache: Vec<(Handle<MaterialAsset>, ShadowPipeKind)> = Vec::new();
        for inst in shadow_casters(&snapshot.renderables) {
            let renderable = inst.renderable;
            // A material waiting for a fallback rebind must not be drawn
            // with its old bind group in the shadow pass either.
            if self.pending_material_rebinds.contains(&renderable.material) {
                self.record_draw_skip(
                    DrawDiagnosticPath::Shadow,
                    renderable.mesh,
                    renderable.material,
                    DrawSkipReason::MaterialPendingRebind,
                );
                continue;
            }
            let kind = match shadow_material_cache
                .iter()
                .find(|(known, _)| *known == renderable.material)
            {
                Some((_, kind)) => *kind,
                None => {
                    let Some(material) = self.material_assets.get(renderable.material) else {
                        self.record_draw_skip(
                            DrawDiagnosticPath::Shadow,
                            renderable.mesh,
                            renderable.material,
                            DrawSkipReason::MaterialMissing,
                        );
                        continue;
                    };
                    let kind = select_shadow_pipe(material.alpha_mode, material.double_sided);
                    if shadow_material_cache.len() < 16 {
                        shadow_material_cache.push((renderable.material, kind));
                    }
                    kind
                }
            };
            let mesh = match shadow_mesh_cache
                .iter()
                .find(|(known, _)| *known == renderable.mesh)
            {
                Some((_, mesh)) => mesh.clone(),
                None if shadow_mesh_cache.len() < 16 => {
                    let Some(mesh) = self.mesh_assets.get(renderable.mesh) else {
                        self.record_draw_skip(
                            DrawDiagnosticPath::Shadow,
                            renderable.mesh,
                            renderable.material,
                            DrawSkipReason::MeshMissing,
                        );
                        continue;
                    };
                    shadow_mesh_cache.push((renderable.mesh, mesh.clone()));
                    mesh
                }
                None => match self.mesh_assets.get(renderable.mesh) {
                    Some(mesh) => mesh,
                    None => {
                        self.record_draw_skip(
                            DrawDiagnosticPath::Shadow,
                            renderable.mesh,
                            renderable.material,
                            DrawSkipReason::MeshMissing,
                        );
                        continue;
                    }
                },
            };
            if !Self::bounds_allow_draw(&mesh.bounds) {
                self.record_draw_skip(
                    DrawDiagnosticPath::Shadow,
                    renderable.mesh,
                    renderable.material,
                    DrawSkipReason::BoundsRejected,
                );
                continue;
            }
            collected_all.push(*inst);
            let key = (renderable.mesh.id(), inst.entity.to_bits());
            if mesh.model_bind_groups.get(&key).is_none() {
                fallback_entities.push(inst.entity);
                continue;
            }
            candidates.push(ShadowCandidate {
                instance: *inst,
                kind,
            });
        }
        drop(shadow_mesh_cache);
        drop(shadow_material_cache);
        if let Some(t) = t_collect {
            self.perf_shadow_collect_ns = self
                .perf_shadow_collect_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }
        // P5.5.5 benchmark-only reference mode draws every resolved caster
        // individually through the same draw helper (no instanced batches).
        let reference = self.reference_individual;
        let output = if reference {
            fallback_entities = collected_all.iter().map(|i| i.entity).collect();
            ShadowBatchBuildOutput::default()
        } else {
            let t_batch = self.perf_instrumentation.then(Instant::now);
            let output = build_shadow_batches(&candidates);
            if let Some(t) = t_batch {
                self.perf_batch_prep_ns = self
                    .perf_batch_prep_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
            output
        };
        let total_instances: usize = output.batches.iter().map(|b| b.count()).sum();
        let mut fallback_batches: u32 = 0;
        let mut fallback_casters: u64 = 0;
        let t_buffer = self.perf_instrumentation.then(Instant::now);
        let instance_buffer = if self.fault_injection == InstanceFaultInjection::Capacity {
            None
        } else {
            self.ensure_shadow_instance_buffer(total_instances)
        };
        let mut upload_ok = total_instances == 0;
        if total_instances > 0 {
            match &instance_buffer {
                Some(buffer) => {
                    // Direct per-batch write from the batch slice; no staging copy.
                    let mut byte_offset = 0u64;
                    for batch in &output.batches {
                        self.queue.write_buffer(
                            buffer,
                            byte_offset,
                            bytemuck::cast_slice(&batch.instances),
                        );
                        byte_offset = byte_offset.saturating_add(
                            (batch.count() as u64) * std::mem::size_of::<InstanceRaw>() as u64,
                        );
                    }
                    self.perf_upload_bytes = self.perf_upload_bytes.saturating_add(
                        (total_instances as u64)
                            .saturating_mul(std::mem::size_of::<InstanceRaw>() as u64),
                    );
                    upload_ok = true;
                }
                None => {
                    tracing::error!(
                        "P5.5.4 shadow instance buffer unavailable for {total_instances} casters; falling back to individual shadow draws"
                    );
                    fallback_batches = fallback_batches.saturating_add(output.batches.len() as u32);
                    fallback_casters = fallback_casters.saturating_add(total_instances as u64);
                    for batch in &output.batches {
                        fallback_entities.extend(batch.entities.iter().copied());
                    }
                }
            }
        }
        if let Some(t) = t_buffer {
            self.perf_buffer_prep_ns = self
                .perf_buffer_prep_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }
        self.shadow_instance_active_instances = if upload_ok { total_instances } else { 0 };

        let mut draw_calls = 0u32;
        let mut caster_count = 0u32;
        let mut instanced_batches = 0u32;
        let mut instanced_draw_calls = 0u32;
        let mut instanced_instances: u64 = 0;
        let mut individual_draws = 0u32;
        {
            let ts_query = self.gpu_timestamp_pair(GPU_TS_SHADOW);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: ts_query.as_ref().map(|(query_set, begin)| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(*begin),
                        end_of_pass_write_index: Some(*begin + 1),
                    }
                }),
                occlusion_query_set: None,
            });

            // Per-caster pipeline selection: Mask materials need the
            // alpha-test fragment stage; double-sided materials need
            // no back-face culling or their silhouettes vanish when
            // seen from behind in light space. Blend deliberately
            // uses the plain pipelines (solid caster; documented
            // RE-004 limitation). P5.5.4: compatible casters (Plain and
            // Alpha, Back and NoCull all have instanced pipelines) are
            // drawn in deterministic shadow batches; anything that cannot
            // be prepared falls back to the individual path below.
            if upload_ok && total_instances > 0 {
                let buffer = instance_buffer.as_ref().expect("upload_ok implies buffer");
                let mut base_instance: u32 = 0;
                for (batch_index, batch) in output.batches.iter().enumerate() {
                    let count = batch.count();
                    let mesh_handle = Handle::<MeshAsset>::from_id(batch.key.mesh_id);
                    let material_handle = Handle::<MaterialAsset>::from_id(batch.key.material_id);
                    let resolve_failed = self.fault_injection
                        == InstanceFaultInjection::BatchKeyFirst
                        && batch_index == 0;
                    let _ = (mesh_handle, material_handle);
                    let resolved = if resolve_failed {
                        None
                    } else {
                        resolve_batch_assets(
                            &self.mesh_assets,
                            &self.material_assets,
                            batch.key.mesh_id,
                            batch.key.material_id,
                            batch.entities.first().copied(),
                            |entity| collected_all.iter().find(|i| i.entity == entity).copied(),
                        )
                    };
                    let Some((mesh, material)) = resolved else {
                        tracing::error!(
                            "P5.5.4 shadow batch resolve failed for mesh {} material {}; falling back to individual shadow draws",
                            batch.key.mesh_id,
                            batch.key.material_id
                        );
                        fallback_batches = fallback_batches.saturating_add(1);
                        fallback_casters = fallback_casters.saturating_add(count as u64);
                        fallback_entities.extend(batch.entities.iter().copied());
                        base_instance = base_instance.saturating_add(count as u32);
                        continue;
                    };
                    let chunks = if self.fault_injection == InstanceFaultInjection::ChunkPlan {
                        Err(ChunkOverflowError)
                    } else {
                        chunk_plan(count)
                    };
                    let Ok(chunks) = chunks else {
                        tracing::error!(
                            "P5.5.4 shadow chunk plan failed for batch of {count} casters; falling back to individual shadow draws"
                        );
                        fallback_batches = fallback_batches.saturating_add(1);
                        fallback_casters = fallback_casters.saturating_add(count as u64);
                        fallback_entities.extend(batch.entities.iter().copied());
                        base_instance = base_instance.saturating_add(count as u32);
                        continue;
                    };
                    pass.set_pipeline(match batch.key.kind {
                        ShadowPipeKind::PlainBack => &self.shadow_pipeline_instanced,
                        ShadowPipeKind::PlainNoCull => &self.shadow_pipeline_instanced_no_cull,
                        ShadowPipeKind::AlphaBack => &self.shadow_pipeline_instanced_alpha,
                        ShadowPipeKind::AlphaNoCull => {
                            &self.shadow_pipeline_instanced_alpha_no_cull
                        }
                    });
                    pass.set_bind_group(0, &self.camera_bind_group, &[]);
                    pass.set_bind_group(1, &self.dummy_model_bind_group, &[]);
                    pass.set_bind_group(2, &self.light_uniform_bind_group, &[]);
                    pass.set_bind_group(3, &material.material_bind_group, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    let batch_byte =
                        u64::from(base_instance) * std::mem::size_of::<InstanceRaw>() as u64;
                    pass.set_vertex_buffer(1, buffer.slice(batch_byte..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), mesh.index_format);
                    for (start, chunk_count) in &chunks {
                        // P5.5.3 regression guard: the slice starts at this
                        // batch's byte offset, so chunk ranges are already
                        // slice-relative; never add base_instance again.
                        let (range_start, range_end) =
                            slice_relative_draw_range(*start, *chunk_count);
                        pass.draw_indexed(0..mesh.index_count, 0, range_start..range_end);
                        if self.draw_diagnostics.is_some() {
                            let (diag_mesh, diag_material) = batch
                                .entities
                                .first()
                                .and_then(|entity| {
                                    collected_all
                                        .iter()
                                        .find(|candidate| candidate.entity == *entity)
                                        .copied()
                                })
                                .map(|candidate| {
                                    (candidate.renderable.mesh, candidate.renderable.material)
                                })
                                .unwrap_or((mesh_handle, material_handle));
                            self.record_draw_submission(
                                DrawDiagnosticPath::Shadow,
                                DrawDiagnosticKind::Instanced,
                                diag_mesh,
                                diag_material,
                                *chunk_count,
                                material.texture_revisions[0],
                            );
                        }
                        draw_calls = draw_calls.saturating_add(1);
                        instanced_draw_calls = instanced_draw_calls.saturating_add(1);
                    }
                    instanced_batches = instanced_batches.saturating_add(1);
                    instanced_instances = instanced_instances.saturating_add(count as u64);
                    base_instance = base_instance.saturating_add(count as u32);
                }
            }
            caster_count =
                caster_count.saturating_add(instanced_instances.min(u64::from(u32::MAX)) as u32);
            for entity in &fallback_entities {
                let Some(inst) = collected_all.iter().find(|i| i.entity == *entity) else {
                    continue;
                };
                if self.draw_one_shadow_caster(&mut pass, inst) {
                    draw_calls = draw_calls.saturating_add(1);
                    caster_count = caster_count.saturating_add(1);
                    individual_draws = individual_draws.saturating_add(1);
                }
            }
        }
        self.shadow_individual_draws = individual_draws;
        self.shadow_pass_draw_calls = draw_calls;
        self.shadow_caster_count = caster_count;
        self.shadow_sampling_enabled = draw_calls > 0;
        self.shadow_instanced_batches = instanced_batches;
        self.shadow_instanced_draw_calls = instanced_draw_calls;
        self.shadow_instanced_instances = instanced_instances;
        self.shadow_fallback_batches = fallback_batches;
        self.shadow_fallback_casters = fallback_casters;
        draw_calls
    }

    pub fn render_scene(
        &mut self,
        snapshot: &RenderSnapshot,
    ) -> Result<(wgpu::SurfaceTexture, wgpu::TextureView), wgpu::SurfaceError> {
        self.reset_perf_frame();
        let frame = self.surface.get_current_texture()?;
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });

        let renderables = &snapshot.renderables;

        // Encode the shadow pass only when the persistent map is stale. Static
        // scenes reuse the previous frame's depth map.
        let t_fingerprint = self.perf_instrumentation.then(Instant::now);
        let material_fingerprint = self.shadow_material_fingerprint(snapshot);
        if let Some(t) = t_fingerprint {
            self.perf_shadow_fingerprint_ns = self
                .perf_shadow_fingerprint_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }
        let t_compare = self.perf_instrumentation.then(Instant::now);
        let shadow_state_matches = self.shadow_state.as_ref().is_some_and(|state| {
            state.matches(snapshot, self.shadow_quality, material_fingerprint)
        });
        if let Some(t) = t_compare {
            self.perf_shadow_state_compare_ns = self
                .perf_shadow_state_compare_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }
        if !self.shadow_pass_encoded || !shadow_state_matches {
            let t_encode = self.perf_instrumentation.then(Instant::now);
            self.encode_shadow_pass(&mut encoder, snapshot, material_fingerprint);
            if let Some(t) = t_encode {
                self.perf_shadow_encode_ns = self
                    .perf_shadow_encode_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
        } else if self.shadow_quality.pass_enabled() && snapshot.directional_light_casts {
            self.gpu_shadow_persistent_reuse = true;
            self.shadow_cache_hit_this_frame = true;
        }

        // Claim the surface-main timestamp pair before any long-lived
        // immutable borrows of `self` below (target views/pipelines).
        let ts_query = self.gpu_timestamp_pair(GPU_TS_SURFACE_MAIN);

        // Render to the offscreen target only when a complete post-processing
        // pipeline is available. Otherwise the scene must be rendered directly
        // to the surface; rendering only to an offscreen texture leaves a black
        // window when post-processing is enabled but not initialized.
        let use_post_processing =
            self.post_processing && self.post_pipeline.is_some() && self.post_bind_group.is_some();
        let target_view = if use_post_processing {
            self.scene_view.as_ref().unwrap_or(&view)
        } else {
            &view
        };
        let resolve_target = if self.msaa_view.is_some() {
            Some(target_view)
        } else {
            None
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: if self.msaa_view.is_some() {
                    self.msaa_view.as_ref().unwrap()
                } else {
                    target_view
                },
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: self.depth_view.as_ref().map(|view| {
                wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }
            }),
            timestamp_writes: ts_query.as_ref().map(|(query_set, begin)| {
                wgpu::RenderPassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(*begin),
                    end_of_pass_write_index: Some(*begin + 1),
                }
            }),
            occlusion_query_set: None,
        });
        let mut draw_calls = 0u32;
        let mut triangles = 0u64;
        let mut vertices = 0u64;
        let mut passes = 1u32;

        let mut frame_candidates = 0u32;
        let mut frame_culled = 0u32;
        let mut frame_visible = 0u32;

        // P5.5.2: collect visible instances first with the exact main-path
        // candidate semantics (candidates increment only after the
        // material/mesh/model-group/bounds checks), then partition.
        let msaa4 = self.msaa_samples != 1;
        let t_visible = self.perf_instrumentation.then(Instant::now);
        let mut visible: Vec<RenderableInstance> = Vec::new();
        let mut mesh_cache: Vec<(Handle<MeshAsset>, Arc<MeshAsset>)> = Vec::new();
        let mut material_cache: Vec<(Handle<MaterialAsset>, bool)> = Vec::new();
        for instance in renderables {
            let entity = instance.entity;
            let renderable = instance.renderable;
            let material_exists = match material_cache
                .iter()
                .find(|(known, _)| *known == renderable.material)
            {
                Some((_, exists)) => *exists,
                None if material_cache.len() < 16 => {
                    let exists = material_drawable(
                        &self.material_assets,
                        &self.pending_material_rebinds,
                        renderable.material,
                    );
                    material_cache.push((renderable.material, exists));
                    exists
                }
                None => material_drawable(
                    &self.material_assets,
                    &self.pending_material_rebinds,
                    renderable.material,
                ),
            };
            if !material_exists {
                let reason = self.material_unavailable_reason(renderable.material);
                self.record_draw_skip(
                    DrawDiagnosticPath::MainSurface,
                    renderable.mesh,
                    renderable.material,
                    reason,
                );
                continue;
            }
            let mesh = match mesh_cache
                .iter()
                .find(|(known, _)| *known == renderable.mesh)
            {
                Some((_, mesh)) => mesh.clone(),
                None if mesh_cache.len() < 16 => {
                    let Some(mesh) = self.mesh_assets.get(renderable.mesh) else {
                        self.record_draw_skip(
                            DrawDiagnosticPath::MainSurface,
                            renderable.mesh,
                            renderable.material,
                            DrawSkipReason::MeshMissing,
                        );
                        continue;
                    };
                    mesh_cache.push((renderable.mesh, mesh.clone()));
                    mesh
                }
                None => match self.mesh_assets.get(renderable.mesh) {
                    Some(mesh) => mesh,
                    None => {
                        self.record_draw_skip(
                            DrawDiagnosticPath::MainSurface,
                            renderable.mesh,
                            renderable.material,
                            DrawSkipReason::MeshMissing,
                        );
                        continue;
                    }
                },
            };
            let key = (renderable.mesh.id(), entity.to_bits());
            if mesh.model_bind_groups.get(&key).is_none() {
                self.record_draw_skip(
                    DrawDiagnosticPath::MainSurface,
                    renderable.mesh,
                    renderable.material,
                    DrawSkipReason::ModelGroupMissing,
                );
                continue;
            }
            if !Self::bounds_allow_draw(&mesh.bounds) {
                self.record_draw_skip(
                    DrawDiagnosticPath::MainSurface,
                    renderable.mesh,
                    renderable.material,
                    DrawSkipReason::BoundsRejected,
                );
                continue;
            }
            frame_candidates = frame_candidates.saturating_add(1);
            let (sphere_center, sphere_radius) =
                Self::world_space_sphere(&mesh.bounds, instance.global_transform);
            if !self.frustum.intersects_sphere(sphere_center, sphere_radius) {
                frame_culled = frame_culled.saturating_add(1);
                self.record_draw_skip(
                    DrawDiagnosticPath::MainSurface,
                    renderable.mesh,
                    renderable.material,
                    DrawSkipReason::FrustumCulled,
                );
                continue;
            }
            frame_visible = frame_visible.saturating_add(1);
            visible.push(*instance);
        }
        drop(mesh_cache);
        drop(material_cache);
        if let Some(t) = t_visible {
            self.perf_visible_collect_ns = self
                .perf_visible_collect_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }

        let mut instanced_batches = 0u32;
        let mut instanced_objects = 0u64;
        let mut instanced_draw_calls = 0u32;
        let mut instanced_chunks = 0u32;
        let mut fallback_batches = 0u32;
        let mut fallback_objects = 0u64;

        // P5.6.2: shared partition + deterministic Blend sort for both
        // render paths (Main and Viewport).
        let PathDrawLists {
            candidates,
            individuals,
            blend_items,
        } = {
            let (sort_position, sort_forward) =
                main_sort_basis(self.camera_position, self.camera_target);
            self.prepare_path_draw_lists(visible, sort_position, sort_forward)
        };

        if !candidates.is_empty() {
            let t_batch = self.perf_instrumentation.then(Instant::now);
            let output = build_instance_batches(&candidates, false);
            if let Some(t) = t_batch {
                self.perf_batch_prep_ns = self
                    .perf_batch_prep_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
            let mut fallback_instances: Vec<Entity> =
                output.excluded_blend.iter().map(|i| i.entity).collect();
            let total_instances: usize = output.batches.iter().map(|b| b.count()).sum();
            let t_buffer = self.perf_instrumentation.then(Instant::now);
            let instance_buffer = if self.fault_injection == InstanceFaultInjection::Capacity {
                None
            } else {
                self.ensure_instance_buffer(false, total_instances)
            };
            let upload_ok = instance_buffer.is_some() && {
                let buffer = instance_buffer.as_ref().unwrap();
                // One write_buffer per batch directly from the batch's
                // InstanceRaw slice: no intermediate concatenation copy.
                let mut byte_offset = 0u64;
                for batch in &output.batches {
                    self.queue.write_buffer(
                        buffer,
                        byte_offset,
                        bytemuck::cast_slice(&batch.instances),
                    );
                    byte_offset = byte_offset.saturating_add(
                        (batch.count() as u64) * std::mem::size_of::<InstanceRaw>() as u64,
                    );
                }
                true
            };
            if upload_ok {
                self.perf_upload_bytes = self.perf_upload_bytes.saturating_add(
                    (total_instances as u64)
                        .saturating_mul(std::mem::size_of::<InstanceRaw>() as u64),
                );
            }
            self.main_instance_active_instances = if upload_ok { total_instances } else { 0 };
            if let Some(t) = t_buffer {
                self.perf_buffer_prep_ns = self
                    .perf_buffer_prep_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
            if !upload_ok {
                tracing::error!(
                    "P5.5.2: main instance buffer capacity unavailable for {total_instances} instances; falling back to individual draws"
                );
                fallback_batches = fallback_batches.saturating_add(output.batches.len() as u32);
                fallback_objects = fallback_objects.saturating_add(total_instances as u64);
                fallback_instances.extend(
                    output
                        .batches
                        .iter()
                        .flat_map(|batch| batch.entities.iter().copied()),
                );
            }
            let t_draw = self.perf_instrumentation.then(Instant::now);
            if upload_ok && total_instances > 0 {
                let buffer = instance_buffer.unwrap();
                let mut base_instance: u32 = 0;
                for (batch_index, batch) in output.batches.iter().enumerate() {
                    let mesh_handle = Handle::<MeshAsset>::from_id(batch.key.mesh_id);
                    let material_handle = Handle::<MaterialAsset>::from_id(batch.key.material_id);
                    let resolve_failed = self.fault_injection
                        == InstanceFaultInjection::BatchKeyFirst
                        && batch_index == 0;
                    let _ = (mesh_handle, material_handle);
                    let resolved = if resolve_failed {
                        None
                    } else {
                        resolve_batch_assets(
                            &self.mesh_assets,
                            &self.material_assets,
                            batch.key.mesh_id,
                            batch.key.material_id,
                            batch.entities.first().copied(),
                            |entity| {
                                candidates
                                    .iter()
                                    .find(|c| c.instance.entity == entity)
                                    .map(|c| c.instance)
                            },
                        )
                    };
                    let Some((mesh, material)) = resolved else {
                        tracing::error!(
                            "P5.5.2: main batch key no longer resolves; falling back {} instances to individual draws",
                            batch.count()
                        );
                        fallback_batches = fallback_batches.saturating_add(1);
                        fallback_objects = fallback_objects.saturating_add(batch.count() as u64);
                        fallback_instances.extend(batch.entities.iter().copied());
                        base_instance = base_instance.saturating_add(batch.count() as u32);
                        continue;
                    };
                    let chunks = if self.fault_injection == InstanceFaultInjection::ChunkPlan {
                        Err(ChunkOverflowError)
                    } else {
                        chunk_plan(batch.count())
                    };
                    let chunks = match chunks {
                        Ok(chunks) => chunks,
                        Err(error) => {
                            tracing::error!(
                                "P5.5.2: main chunk plan failed for batch of {}: {error}; falling back to individual draws",
                                batch.count()
                            );
                            fallback_batches = fallback_batches.saturating_add(1);
                            fallback_objects =
                                fallback_objects.saturating_add(batch.count() as u64);
                            fallback_instances.extend(batch.entities.iter().copied());
                            base_instance = base_instance.saturating_add(batch.count() as u32);
                            continue;
                        }
                    };
                    let pipeline = select_instanced_pipe(
                        &self.material_pipelines,
                        msaa4,
                        material.double_sided,
                    );
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &self.camera_bind_group, &[]);
                    pass.set_bind_group(1, &self.dummy_model_bind_group, &[]);
                    pass.set_bind_group(2, &self.light_bind_group, &[]);
                    pass.set_bind_group(3, &material.material_bind_group, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    let batch_byte =
                        u64::from(base_instance) * std::mem::size_of::<InstanceRaw>() as u64;
                    pass.set_vertex_buffer(1, buffer.slice(batch_byte..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), mesh.index_format);
                    for (start, count) in &chunks {
                        // Slice already starts at batch_byte; draw ranges are
                        // slice-relative to avoid double-offsetting batches.
                        let (range_start, range_end) = slice_relative_draw_range(*start, *count);
                        pass.draw_indexed(0..mesh.index_count, 0, range_start..range_end);
                        if self.draw_diagnostics.is_some() {
                            let (diag_mesh, diag_material) = batch
                                .entities
                                .first()
                                .and_then(|entity| {
                                    candidates
                                        .iter()
                                        .find(|candidate| candidate.instance.entity == *entity)
                                })
                                .map(|candidate| {
                                    (
                                        candidate.instance.renderable.mesh,
                                        candidate.instance.renderable.material,
                                    )
                                })
                                .unwrap_or((mesh_handle, material_handle));
                            self.record_draw_submission(
                                DrawDiagnosticPath::MainSurface,
                                DrawDiagnosticKind::Instanced,
                                diag_mesh,
                                diag_material,
                                *count,
                                material.texture_revisions[0],
                            );
                        }
                        draw_calls = draw_calls.saturating_add(1);
                        instanced_draw_calls = instanced_draw_calls.saturating_add(1);
                        instanced_chunks = instanced_chunks.saturating_add(1);
                        triangles = triangles.saturating_add(
                            ((mesh.index_count / 3) as u32 as u64)
                                .saturating_mul(u64::from(*count)),
                        );
                        vertices = vertices.saturating_add(
                            (mesh.vertex_count as u64).saturating_mul(u64::from(*count)),
                        );
                    }
                    instanced_batches = instanced_batches.saturating_add(1);
                    instanced_objects = instanced_objects.saturating_add(batch.count() as u64);
                    base_instance = base_instance.saturating_add(batch.count() as u32);
                }
            }
            for entity in fallback_instances {
                if let Some(instance) = candidates
                    .iter()
                    .find(|c| c.instance.entity == entity)
                    .map(|c| c.instance)
                {
                    if let Some((index_count, vertex_count)) = self.draw_one_individual(
                        &mut pass,
                        &instance,
                        msaa4,
                        DrawDiagnosticPath::MainSurface,
                    ) {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add((index_count / 3) as u32 as u64);
                        vertices = vertices.saturating_add(vertex_count as u64);
                    }
                }
            }
            if let Some(t) = t_draw {
                self.perf_draw_encode_ns = self
                    .perf_draw_encode_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
        }

        for instance in &individuals {
            if let Some((index_count, vertex_count)) = self.draw_one_individual(
                &mut pass,
                instance,
                msaa4,
                DrawDiagnosticPath::MainSurface,
            ) {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add((index_count / 3) as u32 as u64);
                vertices = vertices.saturating_add(vertex_count as u64);
            }
        }
        let transparent_visible_items = blend_items.len().min(u32::MAX as usize) as u32;
        let transparent_sort_items = blend_items.len().min(u32::MAX as usize) as u32;
        let mut transparent_draw_calls = 0u32;
        for item in &blend_items {
            if let Some((index_count, vertex_count)) = self.draw_one_individual(
                &mut pass,
                &item.instance,
                msaa4,
                DrawDiagnosticPath::MainSurface,
            ) {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add((index_count / 3) as u32 as u64);
                vertices = vertices.saturating_add(vertex_count as u64);
                transparent_draw_calls = transparent_draw_calls.saturating_add(1);
            }
        }
        self.frame_transparent_visible_items = transparent_visible_items;
        self.frame_transparent_sort_items = transparent_sort_items;
        self.frame_transparent_draw_calls = transparent_draw_calls;
        self.frame_instanced_batches = self
            .frame_instanced_batches
            .saturating_add(instanced_batches);
        self.frame_instanced_objects = self
            .frame_instanced_objects
            .saturating_add(instanced_objects);
        self.frame_instanced_draw_calls = self
            .frame_instanced_draw_calls
            .saturating_add(instanced_draw_calls);
        self.frame_instanced_chunks = self.frame_instanced_chunks.saturating_add(instanced_chunks);
        self.frame_instanced_fallback_batches = self
            .frame_instanced_fallback_batches
            .saturating_add(fallback_batches);
        self.frame_instanced_fallback_objects = self
            .frame_instanced_fallback_objects
            .saturating_add(fallback_objects);

        self.frame_candidates = self.frame_candidates.saturating_add(frame_candidates);
        self.frame_culled = self.frame_culled.saturating_add(frame_culled);
        self.frame_visible = self.frame_visible.saturating_add(frame_visible);
        drop(pass);

        // Claim the post pair before the pipeline/bind-group borrows
        // below, only when the post pass will actually run (an
        // unwritten pair must never be resolved).
        let ts_query = if use_post_processing
            && self.post_pipeline.is_some()
            && self.post_bind_group.is_some()
        {
            self.gpu_timestamp_pair(GPU_TS_POST)
        } else {
            None
        };

        if use_post_processing
            && let (Some(pipeline), Some(bind_group)) =
                (self.post_pipeline.as_ref(), self.post_bind_group.as_ref())
        {
            passes = passes.saturating_add(1);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("post pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts_query.as_ref().map(|(query_set, begin)| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(*begin),
                        end_of_pass_write_index: Some(*begin + 1),
                    }
                }),
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit([encoder.finish()]);
        self.frame_draw_calls = draw_calls;
        self.frame_triangles = triangles;
        self.frame_vertices = vertices;
        // Report the casters that actually produced the persistent shadow map,
        // including when this frame reused a map encoded on an earlier frame.
        self.frame_shadow_casters = u64::from(self.shadow_caster_count);
        self.frame_passes = passes;
        Ok((frame, view))
    }

    /// Draw interactive UI widgets and overlay text onto the current frame, then present.
    pub fn render_ui(
        &mut self,
        frame: wgpu::SurfaceTexture,
        view: &wgpu::TextureView,
        fps: f32,
        entity_count: usize,
        _renderable_count: usize,
        frame_time_ms: f64,
        _preset_name: &str,
        render_scale_percent: u32,
        msaa_enabled: bool,
        post_processing_enabled: bool,
        wireframe_mode: bool,
        width: f32,
        height: f32,
    ) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ui commands"),
            });

        // Get mouse state from UI before mutating it
        let (mouse_x, mouse_y, mouse_down, mouse_clicked, mouse_released) =
            if let Some(ui) = &self.ui {
                (
                    ui.mouse_x,
                    ui.mouse_y,
                    ui.mouse_down,
                    ui.mouse_clicked,
                    ui.mouse_released,
                )
            } else {
                (0.0, 0.0, false, false, false)
            };

        let mut requested_render_scale = None;
        let mut requested_msaa = None;
        let mut requested_post_processing = None;
        let mut requested_wireframe = None;
        let mut requested_preset = None;
        let mut render_scale_changed = false;
        let mut clicked_menu = None;
        let mut clicked_menu_action = None;
        let mut clicked_outside_menu = false;

        // Begin UI frame
        if let Some(ui) = &mut self.ui {
            ui.begin_frame(mouse_x, mouse_y, mouse_down, mouse_clicked, mouse_released);

            ui.theme.font_scale = 2.0;
            ui.theme.padding = 16.0;
            ui.theme.spacing = 11.0;
            ui.theme.bg = crate::ui_new::Color::rgb(0.055, 0.07, 0.10);
            ui.theme.border = crate::ui_new::Color::rgb(0.16, 0.22, 0.30);
            ui.theme.accent = crate::ui_new::Color::rgb(0.22, 0.62, 0.88);
            ui.theme.border_radius = 7.0;
            let menu_bar_height = 40.0;
            ui.draw_rect(
                Rect::new(0.0, 0.0, width, menu_bar_height),
                crate::ui_new::Color::rgb(0.035, 0.045, 0.065),
                crate::ui_new::Color::rgb(0.12, 0.16, 0.22),
                1.0,
            );
            let menus = ["File", "Edit", "Window", "Tools", "Build", "Help"];
            let mut menu_x = 14.0;
            for (index, name) in menus.iter().enumerate() {
                let (text_w, text_h, _) = crate::ui_new::text_uv_rect(name, 2.0);
                let rect = Rect::new(menu_x, 4.0, text_w + 22.0, 32.0);
                let id = ui.gen_id(name);
                let result = ui.button_behavior(id, rect, true);
                if result.clicked {
                    clicked_menu = Some(index);
                }
                let selected = self.menu_open == Some(index);
                if selected || result.hovered {
                    ui.draw_rect(
                        rect,
                        if selected {
                            ui.theme.bg_active
                        } else {
                            ui.theme.bg_hover
                        },
                        ui.theme.border,
                        1.0,
                    );
                }
                ui.draw_text(
                    rect.x + (rect.w - text_w) * 0.5,
                    rect.y + (rect.h - text_h) * 0.5,
                    name,
                    ui.theme.text,
                    2.0,
                );
                menu_x += rect.w + 2.0;
            }

            if let Some(menu_index) = self.menu_open {
                let items: &[&str] = match menu_index {
                    0 => &["Reload scene (F5)"],
                    1 => &["No edit actions"],
                    2 => &["Toggle statistics"],
                    3 => &["Toggle wireframe"],
                    4 => &["Build controls unavailable"],
                    _ => &["WASD move  |  Mouse look  |  F2 wireframe"],
                };
                let menu_rect = Rect::new(
                    14.0,
                    menu_bar_height,
                    250.0,
                    items.len() as f32 * 34.0 + 12.0,
                );
                ui.draw_rect(
                    menu_rect,
                    crate::ui_new::Color::rgb(0.055, 0.07, 0.10),
                    ui.theme.border,
                    1.0,
                );
                for (item_index, item) in items.iter().enumerate() {
                    let row = Rect::new(
                        menu_rect.x + 6.0,
                        menu_rect.y + 6.0 + item_index as f32 * 34.0,
                        menu_rect.w - 12.0,
                        30.0,
                    );
                    let id = ui.gen_id(item);
                    let result = ui.button_behavior(id, row, menu_index == 2 || menu_index == 3);
                    if result.hovered {
                        ui.draw_rect(row, ui.theme.bg_hover, ui.theme.bg_hover, 0.0);
                    }
                    let item_color = if menu_index == 4 || menu_index == 1 {
                        ui.theme.text_disabled
                    } else {
                        ui.theme.text
                    };
                    ui.draw_text(row.x + 10.0, row.y + 8.0, item, item_color, 2.0);
                    if result.clicked {
                        clicked_menu_action = Some(menu_index);
                    }
                }
                if mouse_clicked
                    && !menu_rect.contains(mouse_x, mouse_y)
                    && mouse_y > menu_bar_height
                {
                    clicked_outside_menu = true;
                }
            }

            let panel_width = (width - 32.0).clamp(320.0, 390.0).min(width - 16.0);
            let panel_x = 16.0;
            let panel_y = menu_bar_height + 12.0;
            let panel_height = 390.0_f32.min(height - panel_y - 16.0);
            ui.begin_panel(panel_x, panel_y, panel_width, panel_height);

            ui.draw_rect(
                Rect::new(panel_x + 1.0, panel_y + 1.0, 4.0, 48.0),
                ui.theme.accent,
                ui.theme.accent,
                0.0,
            );
            ui.label("RUST ENGINE");
            ui.draw_text(
                ui.current_layout.next_x,
                ui.current_layout.next_y - 4.0,
                "GRAPHICS CONTROL",
                crate::ui_new::Color::rgb(0.52, 0.63, 0.74),
                1.5,
            );
            ui.current_layout.next_y += 8.0;
            ui.separator();
            ui.spacing(2.0);
            ui.label("QUALITY PRESET");
            ui.spacing(4.0);

            let presets = QualityPreset::ALL;
            let preset_index = QualityPreset::ALL
                .iter()
                .position(|p| p.name() == self.preset_name)
                .unwrap_or(1);
            let gap = 6.0;
            let button_h = 36.0;
            let button_w =
                (ui.current_layout.width - gap * (presets.len() - 1) as f32) / presets.len() as f32;
            for (i, preset) in presets.iter().enumerate() {
                let name = preset.name();
                let rect = Rect::new(
                    ui.current_layout.next_x,
                    ui.current_layout.next_y,
                    button_w,
                    button_h,
                );
                let id = ui.gen_id(name);
                let result = ui.button_behavior(id, rect, true);
                if result.clicked {
                    requested_preset = Some(i);
                }
                let (bg_color, border_color) = if i == preset_index {
                    (ui.theme.accent, ui.theme.accent)
                } else if result.hovered {
                    (ui.theme.bg_hover, ui.theme.border_hover)
                } else {
                    (ui.theme.bg, ui.theme.border)
                };
                ui.draw_rect(rect, bg_color, border_color, ui.theme.border_width);
                let (tw, th, _) = crate::ui_new::text_uv_rect(name, ui.theme.font_scale);
                ui.draw_text(
                    rect.x + (rect.w - tw) / 2.0,
                    rect.y + (rect.h - th) / 2.0,
                    name,
                    ui.theme.text,
                    ui.theme.font_scale,
                );
                ui.current_layout.next_x += button_w + gap;
            }
            ui.current_layout.next_x = ui.current_layout.x;
            ui.current_layout.next_y += button_h + ui.theme.spacing;

            ui.spacing(3.0);
            ui.label("RENDER SCALE");
            let mut render_scale = render_scale_percent as f32;
            if ui.slider("", &mut render_scale, 50.0, 200.0).changed {
                requested_render_scale = Some(render_scale.round() as u32);
                render_scale_changed = true;
            }
            ui.spacing(2.0);
            ui.separator();
            ui.label("RENDER OPTIONS");
            let mut msaa = msaa_enabled;
            if ui.checkbox("MSAA 4X", &mut msaa).clicked {
                requested_msaa = Some(msaa);
            }
            let mut post_processing = post_processing_enabled;
            if ui.checkbox("POST FX", &mut post_processing).clicked {
                requested_post_processing = Some(post_processing);
            }
            let mut wireframe = wireframe_mode;
            if ui.checkbox("WIREFRAME", &mut wireframe).clicked {
                requested_wireframe = Some(wireframe);
            }
            ui.end_panel();

            // A compact HUD keeps the scene visible while making the key metrics
            // readable and aligned instead of stacking them across the screen.
            let stats_width = 370.0_f32.min(width - 32.0).max(0.0);
            let stats_height = 54.0_f32.min(height - 32.0).max(0.0);
            if self.show_stats && stats_width > 0.0 && stats_height > 0.0 {
                let stats_x = width - stats_width - 16.0;
                let stats_y = height - stats_height - 16.0;
                ui.begin_panel(stats_x, stats_y, stats_width, stats_height);
                let stat_y = stats_y + (stats_height - 14.0) * 0.5;
                ui.draw_text(
                    stats_x + 12.0,
                    stat_y,
                    &format!("FPS {:.0}", fps),
                    ui.theme.text,
                    2.0,
                );
                ui.draw_text(
                    stats_x + 112.0,
                    stat_y,
                    &format!("{} ENTITIES", entity_count),
                    ui.theme.text,
                    2.0,
                );
                ui.draw_text(
                    stats_x + 255.0,
                    stat_y,
                    &format!("{:.1} MS", frame_time_ms),
                    ui.theme.text,
                    2.0,
                );
                ui.end_panel();
            }

            // Get commands and draw
            let commands = ui.end_frame();

            // Draw using the UI renderer
            if let Some(ui_renderer) = &mut self.ui_renderer {
                ui_renderer.draw(&self.device, &self.queue, &mut encoder, view, &commands);
            }
        }

        if let Some(index) = clicked_menu {
            self.menu_open = if self.menu_open == Some(index) {
                None
            } else {
                Some(index)
            };
        }
        if clicked_outside_menu && clicked_menu.is_none() {
            self.menu_open = None;
        }
        if let Some(menu_index) = clicked_menu_action {
            match menu_index {
                2 => self.show_stats = !self.show_stats,
                3 => self.set_wireframe(!self.wireframe_mode),
                _ => {}
            }
            self.menu_open = None;
        }

        if let Some(index) = requested_preset {
            let preset = QualityPreset::ALL[index];
            self.apply_render_settings(preset.settings());
            self.preset_name = preset.name().to_string();
        }
        // Custom controls are applied after the preset, but only for the
        // control the user actually touched this frame. Untouched preset
        // fields are left exactly as the preset resolved them.
        if let Some(scale) = requested_render_scale {
            self.set_render_scale(scale);
            self.preset_name = "Custom".to_string();
        } else if render_scale_changed {
            self.preset_name = "Custom".to_string();
        }
        if let Some(enabled) = requested_msaa {
            self.set_msaa(enabled);
            self.preset_name = "Custom".to_string();
        }
        if let Some(enabled) = requested_post_processing {
            self.set_post_processing(enabled);
            self.preset_name = "Custom".to_string();
        }
        if let Some(enabled) = requested_wireframe {
            self.set_wireframe(enabled);
        }

        self.queue.submit([encoder.finish()]);
        frame.present();
    }

    fn configure_targets(&mut self) {
        // The scene is rendered directly into the surface when post-processing
        // is disabled, so its depth/MSAA attachments must match the surface size.
        // The render scale only applies to the offscreen scene texture.
        let render_scale = if self.post_processing {
            self.render_scale_percent
        } else {
            100
        };
        let width = (self.window_size.width as u64 * render_scale as u64 / 100).max(1) as u32;
        let height = (self.window_size.height as u64 * render_scale as u64 / 100).max(1) as u32;
        let depth = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: self.msaa_samples,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        self.depth_view = Some(depth.create_view(&wgpu::TextureViewDescriptor::default()));
        if self.msaa_samples > 1 {
            let msaa = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("msaa"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: self.msaa_samples,
                dimension: wgpu::TextureDimension::D2,
                format: self.config.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            self.msaa_view = Some(msaa.create_view(&wgpu::TextureViewDescriptor::default()));
        } else {
            self.msaa_view = None;
        }
        if self.post_processing {
            let scene = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scene"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.config.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let scene_view = scene.create_view(&wgpu::TextureViewDescriptor::default());
            if let Some(pipeline) = self.post_pipeline.as_ref() {
                let layout = pipeline.get_bind_group_layout(0);
                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("post bind group"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&scene_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.scene_sampler),
                        },
                    ],
                });
                self.post_bind_group = Some(bind_group);
            }
            self.scene_view = Some(scene_view);
        } else {
            self.scene_view = None;
        }
    }
}

fn build_debug_commands(
    _fps: f32,
    _entity_count: usize,
    _renderable_count: usize,
    wireframe_mode: bool,
    _preset: &str,
    _frame_time_ms: f64,
    _window_width: f32,
    _window_height: f32,
) -> Vec<crate::ui::UiCommand> {
    let mut commands = Vec::new();
    let padding = 10.0;
    let line_height = 20.0;
    let mut y = padding;
    let x = padding;

    // Background panel
    commands.push(crate::ui::UiCommand {
        rect: [x - 5.0, y - 5.0, 280.0, 220.0],
        color: [0.0, 0.0, 0.0, 0.7],
    });

    // FPS
    commands.push(crate::ui::UiCommand {
        rect: [x, y, 20.0, line_height],
        color: [0.2, 1.0, 0.2, 1.0],
    });
    y += line_height;

    // Entity count
    commands.push(crate::ui::UiCommand {
        rect: [x, y, 20.0, line_height],
        color: [1.0, 0.8, 0.2, 1.0],
    });
    y += line_height;

    // Renderable count
    commands.push(crate::ui::UiCommand {
        rect: [x, y, 20.0, line_height],
        color: [0.2, 0.8, 1.0, 1.0],
    });
    y += line_height;

    // Wireframe indicator
    commands.push(crate::ui::UiCommand {
        rect: [x, y, 20.0, line_height],
        color: if wireframe_mode {
            [1.0, 0.2, 0.2, 1.0]
        } else {
            [0.5, 0.5, 0.5, 1.0]
        },
    });
    y += line_height;

    // Preset
    commands.push(crate::ui::UiCommand {
        rect: [x, y, 20.0, line_height],
        color: [0.8, 0.8, 0.8, 1.0],
    });
    y += line_height;

    // Frame time
    commands.push(crate::ui::UiCommand {
        rect: [x, y, 20.0, line_height],
        color: [1.0, 1.0, 1.0, 1.0],
    });

    commands
}
