use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex},
};

use crate::{
    assets::{AssetManager, Handle},
    camera::Camera3D,
    core::components::{CameraMarker, Light, LightKind, MeshRenderer, Visible},
    frustum::Frustum,
    gltf_importer::{AlphaMode, MeshBounds},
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
            pbr_factors: [0.0, 0.5, 0.0, 0.0],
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

pub struct MaterialAsset {
    pub pipeline_1x: wgpu::RenderPipeline,
    pub wireframe_pipeline_1x: wgpu::RenderPipeline,
    pub pipeline_4x: wgpu::RenderPipeline,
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
    /// Texture views in bind-group order (base, metallic-roughness,
    /// normal, occlusion, emissive) and the shared sampler, retained
    /// so the bind group can be rebuilt when a texture is replaced.
    pub texture_views: [wgpu::TextureView; 5],
    pub material_sampler: wgpu::Sampler,
}

pub struct TextureAsset {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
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

#[derive(Component, Clone, Copy, PartialEq)]
pub struct Renderable {
    pub mesh: Handle<MeshAsset>,
    pub material: Handle<MaterialAsset>,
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
            && self.renderables == snapshot.renderables
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::Transform;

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

    #[test]
    fn shadow_state_matches_tracks_cast_receive_and_fingerprint() {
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

        // receive_shadows flip carried into the snapshot.
        let mut no_receive = snapshot.clone();
        no_receive.renderables[0].receive_shadows = false;
        assert!(!state.matches(&no_receive, ShadowQuality::High, 7));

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
    fn lifecycle_manager() -> (wgpu::Device, AssetManager<MeshAsset>, Handle<MeshAsset>) {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .unwrap();
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let mesh = lifecycle_mesh_for_test(&device);
        let mut manager = AssetManager::<MeshAsset>::default();
        let handle = manager.insert("lifecycle".to_string(), mesh);
        (device, manager, handle)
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
        reconcile_pending_model_uploads(manager, pending, active_keys)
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

    #[test]
    fn despawn_removes_key_and_index_reuse_with_new_generation_is_not_aliased() {
        let (device, mut manager, mesh) = lifecycle_manager();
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
        let (device, mut manager, mesh_a) = lifecycle_manager();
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
        let (device, mut manager, mesh) = lifecycle_manager();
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
        let (device, mut manager, mesh) = lifecycle_manager();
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
        let (device, mut manager, mesh) = lifecycle_manager();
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
        let (device, mut manager, mesh) = lifecycle_manager();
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
        let (device, mut manager, mesh) = lifecycle_manager();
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
        let (device, mut manager, mesh) = lifecycle_manager();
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
        let (device, mut manager, mesh_a) = lifecycle_manager();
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
        let (device, mut manager, mesh) = lifecycle_manager();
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
        let (device, mut manager, mesh) = lifecycle_manager();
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
        let (device, mut manager, mesh) = lifecycle_manager();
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
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .expect("adapter must be available");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("device must be available");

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
                pbr_factors: [0.0, 0.5, 0.0, 0.0],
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
    }

    impl InstanceRaw {
        const ATTRIBUTES: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
            5 => Float32x4,
            6 => Float32x4,
            7 => Float32x4,
            8 => Float32x4,
            9 => Float32x4,
            10 => Float32x4,
            11 => Float32x4,
            12 => Float32x4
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
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("visual test device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::default(),
        }))
        .ok()?;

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
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("shadow alpha test device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::default(),
        }))
        .ok()?;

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
            pbr_factors: [0.0, 0.5, 0.0, 0.0],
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

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow alpha test pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(if use_alpha_pipeline {
                    "vs_shadow_uv"
                } else {
                    "vs_shadow"
                }),
                buffers: &[Vertex::layout()],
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
                cull_mode: None,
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
            pass.set_bind_group(1, &model_bg, &[]);
            pass.set_bind_group(2, &light_bg, &[]);
            pass.set_bind_group(3, &material_bg, &[]);
            pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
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
        for (name, backends) in [
            ("Vulkan", wgpu::Backends::VULKAN),
            ("DX12", wgpu::Backends::DX12),
        ] {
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
        for (name, backends) in [
            ("Vulkan", wgpu::Backends::VULKAN),
            ("DX12", wgpu::Backends::DX12),
        ] {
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
        let material = PbrMaterialUniform {
            base_color_factor: [1.0, 0.05, 0.05, 1.0],
            emissive_and_cutoff: [0.0, 0.0, 0.0, 0.5],
            pbr_factors: [0.0, 0.8, 0.0, 0.0],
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
        let shader_src = include_str!("shader_standard.wgsl");
        let material = PbrMaterialUniform {
            base_color_factor: [1.0, 0.05, 0.05, 1.0],
            emissive_and_cutoff: [0.0, 0.0, 0.0, 0.5],
            pbr_factors: [0.0, 0.8, 0.0, 0.0],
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

    #[test]
    fn cleanup_removes_despawned_entity_resources() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .unwrap();
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();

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
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .unwrap();
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();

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
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .unwrap();
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();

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
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .unwrap();
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();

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
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .unwrap();
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShadowPipeKind {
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

#[derive(Resource)]
pub struct Renderer {
    pub surface: wgpu::Surface<'static>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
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
    pub cube_mesh: Handle<MeshAsset>,
    pub cube_material: Handle<MaterialAsset>,
    pub red_material: Handle<MaterialAsset>,
    pub green_material: Handle<MaterialAsset>,
    pub blue_material: Handle<MaterialAsset>,
    pub fallback_white_view: wgpu::TextureView,
    pub fallback_normal_view: wgpu::TextureView,
    pub fallback_black_view: wgpu::TextureView,
    pub material_layout: wgpu::BindGroupLayout,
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
    pub menu_open: Option<usize>,
    pub show_stats: bool,
    pub frame_time_ms: f64,
    pub frame_draw_calls: u32,
    pub frame_triangles: u64,
    pub frame_vertices: u64,
    pub frame_shadow_casters: u64,
    pub shadow_pass_draw_calls: u32,
    pub shadow_caster_count: u32,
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
    pub frame_visible: u32,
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
    /// Scratch buffer for `sync_world_renderables`; keeps the per-viewport-frame
    /// entity scan allocation-free.
    sync_scratch: Vec<(Entity, Option<Renderable>)>,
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
) -> usize {
    if pending.is_empty() {
        return 0;
    }
    let active: HashSet<(u64, u64)> = HashSet::from_iter(active_keys.iter().copied());
    let drained: Vec<_> = pending.drain().collect();
    let mut applied = 0;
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
        mesh_mut.model_buffers.insert(key, buffer);
        mesh_mut.model_bind_groups.insert(key, bind_group);
        applied += 1;
    }
    applied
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
        let present_mode = if surface_caps
            .present_modes
            .contains(&wgpu::PresentMode::Fifo)
        {
            wgpu::PresentMode::Fifo
        } else {
            surface_caps.present_modes[0]
        };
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
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
        });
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

        let depth_stencil = wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };
        let color_targets = [Some(wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let create_scene_pipeline = |label, primitive, sample_count| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Vertex::layout()],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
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

        let pipeline_1x = create_scene_pipeline("scene pipeline 1x", primitive, 1);
        let pipeline_4x = create_scene_pipeline("scene pipeline 4x", primitive, 4);

        let wireframe_primitive = wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Line,
            unclipped_depth: false,
            conservative: false,
        };

        let wireframe_pipeline_1x =
            create_scene_pipeline("wireframe pipeline 1x", wireframe_primitive, 1);
        let wireframe_pipeline_4x =
            create_scene_pipeline("wireframe pipeline 4x", wireframe_primitive, 4);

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
                               wireframe_pipeline_1x: &wgpu::RenderPipeline,
                               pipeline_4x: &wgpu::RenderPipeline,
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
                wireframe_pipeline_1x: wireframe_pipeline_1x.clone(),
                pipeline_4x: pipeline_4x.clone(),
                wireframe_pipeline_4x: wireframe_pipeline_4x.clone(),
                material_buffer,
                material_bind_group,
                material_bind_group_layout: layout.clone(),
                alpha_mode: AlphaMode::Opaque,
                double_sided: false,
                alpha_cutoff: uniform.emissive_and_cutoff[3],
                base_color_factor: uniform.base_color_factor,
                texture_asset_ids: [None, None, None, None, None],
                texture_views: [
                    white_view.clone(),
                    white_view.clone(),
                    normal_view.clone(),
                    black_view.clone(),
                    black_view.clone(),
                ],
                material_sampler: sampler.clone(),
            }
        };

        let cube_material = material_assets.insert(
            "builtin/color".into(),
            create_material(
                &device,
                &queue,
                [1.0, 1.0, 1.0, 1.0],
                &pipeline_1x,
                &wireframe_pipeline_1x,
                &pipeline_4x,
                &wireframe_pipeline_4x,
                &material_color_layout,
            ),
        );
        let red_material = material_assets.insert(
            "builtin/red".into(),
            create_material(
                &device,
                &queue,
                [1.0, 0.0, 0.0, 1.0],
                &pipeline_1x,
                &wireframe_pipeline_1x,
                &pipeline_4x,
                &wireframe_pipeline_4x,
                &material_color_layout,
            ),
        );
        let green_material = material_assets.insert(
            "builtin/green".into(),
            create_material(
                &device,
                &queue,
                [0.0, 1.0, 0.0, 1.0],
                &pipeline_1x,
                &wireframe_pipeline_1x,
                &pipeline_4x,
                &wireframe_pipeline_4x,
                &material_color_layout,
            ),
        );
        let blue_material = material_assets.insert(
            "builtin/blue".into(),
            create_material(
                &device,
                &queue,
                [0.0, 0.0, 1.0, 1.0],
                &pipeline_1x,
                &wireframe_pipeline_1x,
                &pipeline_4x,
                &wireframe_pipeline_4x,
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

        let mut renderer = Self {
            surface,
            device,
            queue,
            config,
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
            menu_open: None,
            show_stats: true,
            frame_time_ms: 0.0,
            frame_draw_calls: 0,
            frame_triangles: 0,
            frame_vertices: 0,
            frame_shadow_casters: 0,
            shadow_pass_draw_calls: 0,
            shadow_caster_count: 0,
            shadow_pass_encoded: false,
            shadow_state: None,
            last_light_uniform: None,
            shadow_sampling_enabled: false,
            last_applied_settings: None,
            frame_passes: 0,
            material_layout,
            model_layout,
            frame_candidates: 0,
            frame_culled: 0,
            frame_instanced_batches: 0,
            frame_instanced_objects: 0,
            frame_visible: 0,
            gpu_timing_supported,
            gpu_timestamp_period_ns,
            gpu_slots,
            gpu_active_slot: None,
            gpu_pending_frame_id: None,
            gpu_shadow_persistent_reuse: false,
            pending_model_uploads: HashMap::new(),
            model_transforms: HashMap::new(),
            sync_scratch: Vec::new(),
            active_gpu_keys: Vec::new(),
        };
        // Initialize render targets (depth, MSAA, scene texture for post-processing)
        renderer.configure_targets();
        Ok(renderer)
    }

    pub fn cube_mesh(&self) -> Handle<MeshAsset> {
        self.cube_mesh
    }

    /// Current GPU resource counters. Cheap to read; no allocations.
    pub fn gpu_resource_stats(&self) -> crate::assets::GpuResourceStats {
        self.gpu_registry.stats()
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

    /// Record the exact inputs of the next shadow map encoding, reusing the
    /// previous state's renderable buffer when one exists.
    /// Fingerprint of caster material semantics (alpha mode/cutoff/
    /// factor/texture revision) behind their handles, so in-place
    /// material edits invalidate the persistent shadow map even
    /// when every handle stayed the same.
    fn shadow_material_fingerprint(&self, snapshot: &RenderSnapshot) -> u64 {
        let mut state: u64 = 0xcbf2_9ce4_8422_2325;
        for inst in shadow_casters(&snapshot.renderables) {
            state = shadow_fingerprint_mix(state, inst.renderable.material.id());
            state = shadow_fingerprint_mix(state, inst.entity.to_bits());
            if let Some(material) = self.material_assets.get_ref(inst.renderable.material) {
                let mode = match material.alpha_mode {
                    AlphaMode::Opaque => 0,
                    AlphaMode::Mask => 1,
                    AlphaMode::Blend => 2,
                };
                state = shadow_fingerprint_mix(state, mode);
                state = shadow_fingerprint_mix(state, u64::from(material.double_sided));
                state = shadow_fingerprint_mix(state, u64::from(material.alpha_cutoff.to_bits()));
                state = shadow_fingerprint_mix(
                    state,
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
                    state = shadow_fingerprint_mix(state, lo);
                    state = shadow_fingerprint_mix(state, hi);
                    state = shadow_fingerprint_mix(state, revision);
                }
            }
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
        let radius = [1.0_f32, -1.0]
            .into_iter()
            .flat_map(|sy| [1.0_f32, -1.0].map(move |sz| axis_x + axis_y * sy + axis_z * sz))
            .map(|offset| offset.length())
            .fold(0.0_f32, f32::max);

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

        // The shadow map is a persistent texture. Re-encode it only when the
        // casters, the directional light or the shadow quality changed; camera
        // movement and window resizing leave it untouched.
        let material_fingerprint = self.shadow_material_fingerprint(snapshot);
        let shadow_state_matches = self.shadow_state.as_ref().is_some_and(|state| {
            state.matches(snapshot, self.shadow_quality, material_fingerprint)
        });
        if !shadow_state_matches {
            self.record_shadow_state(snapshot, material_fingerprint);
            self.shadow_pass_encoded = false;
            self.last_light_uniform = None;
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
        // A matching shadow state implies the renderables and transforms are
        // unchanged, so their model buffers are already current. Deferred
        // uploads invalidate the state when they are applied, which re-enables
        // this pass for the frame that needs it.
        if !shadow_state_matches {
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
            normal_matrix: glam::Mat4::from_mat3(
                glam::Mat3::from_mat4(transform.inverse()).transpose(),
            )
            .to_cols_array_2d(),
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
        if self.retry_pending_model_uploads(active_keys) > 0 {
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
        cleanup_stale_model_resources_with_set(&mut self.mesh_assets, &active);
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
    fn retry_pending_model_uploads(&mut self, active_keys: &[(u64, u64)]) -> usize {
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
        if self.gpu_registry.is_up_to_date(asset_id, revision) {
            if let Some(handle) = self.mesh_assets.get_by_asset_id(asset_id) {
                self.gpu_registry.record_cache_hit();
                return handle;
            }
        }
        self.gpu_registry.record_cache_miss();

        // Defense-in-depth for MeshData that bypassed the importer (e.g.
        // legacy serialized caches): a single non-finite position makes
        // the asset non-drawable. Upload a placeholder zero vertex with
        // zero index count and EMPTY bounds instead of sending NaN or
        // infinite positions to the GPU.
        let has_non_finite_position = Self::mesh_data_has_non_finite_positions(mesh_data);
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
        let vertex_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("mesh vertices {}", asset_id)),
                contents: vertex_bytes,
                usage: wgpu::BufferUsages::VERTEX,
            });

        let fits_u16 = mesh_data.indices.iter().all(|&idx| idx <= u16::MAX as u32);
        let (index_buffer, index_format, index_bytes_len) = if fits_u16 {
            let indices_u16: Vec<u16> = mesh_data.indices.iter().map(|&i| i as u16).collect();
            let index_bytes: &[u8] = bytemuck::cast_slice(&indices_u16);
            let buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("mesh indices {}", asset_id)),
                    contents: index_bytes,
                    usage: wgpu::BufferUsages::INDEX,
                });
            (buf, wgpu::IndexFormat::Uint16, index_bytes.len())
        } else {
            let index_bytes: &[u8] = bytemuck::cast_slice(&mesh_data.indices);
            let buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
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
                Self::upload_bounds(mesh_data)
            },
            model_layout: self.model_layout.clone(),
            model_buffers: HashMap::new(),
            model_bind_groups: HashMap::new(),
        };

        let handle = self
            .mesh_assets
            .insert_with_id(asset_id.to_string(), asset_id, mesh_asset);
        let gpu_bytes = vertex_bytes.len() + index_bytes_len;
        self.gpu_registry.register_upload(
            asset_id,
            revision,
            crate::assets::GpuResourceKind::Mesh,
            handle.id(),
            gpu_bytes,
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
        if self.gpu_registry.is_up_to_date(asset_id, revision) {
            if let Some(handle) = self.material_assets.get_by_asset_id(asset_id) {
                self.gpu_registry.record_cache_hit();
                return handle;
            }
        }
        self.gpu_registry.record_cache_miss();

        let (p1, wp1, p4, wp4) =
            if let Some(cube_mat) = self.material_assets.get(self.cube_material) {
                (
                    cube_mat.pipeline_1x.clone(),
                    cube_mat.wireframe_pipeline_1x.clone(),
                    cube_mat.pipeline_4x.clone(),
                    cube_mat.wireframe_pipeline_4x.clone(),
                )
            } else {
                panic!("Cube material missing in Renderer");
            };

        // Build PBR material uniform
        let mut uniform = PbrMaterialUniform::default();
        uniform.base_color_factor = material_data.base_color_factor;
        uniform.emissive_and_cutoff = [
            material_data.emissive_factor[0],
            material_data.emissive_factor[1],
            material_data.emissive_factor[2],
            material_data.alpha_cutoff,
        ];
        uniform.pbr_factors = [
            material_data.metallic_factor,
            material_data.roughness_factor,
            0.0,
            0.0,
        ];
        // Pack flags in the layout the shaders read (texture bits in
        // flags[0], alpha mode in flags[1], double-sided in flags[2]).
        uniform.flags = pack_material_flags(
            material_data.base_color_texture.is_some(),
            material_data.metallic_roughness_texture.is_some(),
            material_data.normal_texture.is_some(),
            material_data.occlusion_texture.is_some(),
            material_data.emissive_texture.is_some(),
            material_data.alpha_mode,
            material_data.double_sided,
        );

        let material_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("material pbr {}", asset_id)),
            size: std::mem::size_of::<PbrMaterialUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&material_buffer, 0, bytemuck::bytes_of(&uniform));

        let resolve_view = |tex_ref: &Option<crate::gltf_importer::TextureRef>,
                            fallback: &wgpu::TextureView|
         -> wgpu::TextureView {
            if let Some(tr) = tex_ref {
                if let Some(h) = self.texture_assets.get_by_asset_id(tr.texture_id) {
                    if let Some(t) = self.texture_assets.get(h) {
                        return t.view.clone();
                    }
                }
            }
            fallback.clone()
        };
        let base_color_view =
            resolve_view(&material_data.base_color_texture, &self.fallback_white_view);
        let mr_view = resolve_view(
            &material_data.metallic_roughness_texture,
            &self.fallback_white_view,
        );
        let normal_view = resolve_view(&material_data.normal_texture, &self.fallback_normal_view);
        let occlusion_view =
            resolve_view(&material_data.occlusion_texture, &self.fallback_white_view);
        let emissive_view =
            resolve_view(&material_data.emissive_texture, &self.fallback_black_view);

        let material_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("material bind group {}", asset_id)),
            layout: &self.material_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &material_buffer,
                        offset: 0,
                        size: None,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&base_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.scene_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&mr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.scene_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&self.scene_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&occlusion_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(&self.scene_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&emissive_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(&self.scene_sampler),
                },
            ],
        });

        // (fallback handling now done via resolve_view closures above)
        let texture_asset_ids = [
            material_data
                .base_color_texture
                .as_ref()
                .map(|tr| tr.texture_id),
            material_data
                .metallic_roughness_texture
                .as_ref()
                .map(|tr| tr.texture_id),
            material_data
                .normal_texture
                .as_ref()
                .map(|tr| tr.texture_id),
            material_data
                .occlusion_texture
                .as_ref()
                .map(|tr| tr.texture_id),
            material_data
                .emissive_texture
                .as_ref()
                .map(|tr| tr.texture_id),
        ];
        let material_asset = MaterialAsset {
            material_buffer,
            material_bind_group,
            material_bind_group_layout: self.material_layout.clone(),
            pipeline_1x: p1.clone(),
            pipeline_4x: p4.clone(),
            wireframe_pipeline_1x: wp1.clone(),
            wireframe_pipeline_4x: wp4.clone(),
            alpha_mode: material_data.alpha_mode,
            double_sided: material_data.double_sided,
            alpha_cutoff: material_data.alpha_cutoff,
            base_color_factor: material_data.base_color_factor,
            texture_asset_ids,
            texture_views: [
                base_color_view.clone(),
                mr_view.clone(),
                normal_view.clone(),
                occlusion_view.clone(),
                emissive_view.clone(),
            ],
            material_sampler: self.scene_sampler.clone(),
        };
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
        handle
    }

    /// Dynamically upload or reuse a texture asset on the GPU based on revision.
    pub fn upload_texture(
        &mut self,
        asset_id: crate::asset_database::AssetId,
        revision: u64,
        texture_data: &crate::gltf_importer::TextureData,
    ) -> Result<Handle<TextureAsset>, String> {
        if self.gpu_registry.is_up_to_date(asset_id, revision) {
            if let Some(handle) = self.texture_assets.get_by_asset_id(asset_id) {
                self.gpu_registry.record_cache_hit();
                return Ok(handle);
            }
        }
        self.gpu_registry.record_cache_miss();

        let width = texture_data.width.max(1);
        let height = texture_data.height.max(1);
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("texture {}", asset_id)),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &texture_data.data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: Some(height),
            },
            size,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let texture_asset = TextureAsset {
            texture,
            view,
            sampler,
            bind_group: None,
            width,
            height,
            is_srgb: true,
            is_normal_map: false,
            mip_levels: 1,
            revision,
        };
        let handle =
            self.texture_assets
                .insert_with_id(asset_id.to_string(), asset_id, texture_asset);
        let gpu_bytes = (width * height * 4) as usize;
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
        // sampling stale content behind the same handle.
        let new_view = self
            .texture_assets
            .get(handle)
            .map(|texture| texture.view.clone());
        if let Some(new_view) = new_view {
            let dependents: Vec<Handle<MaterialAsset>> = self
                .material_assets
                .iter()
                .filter(|(_, material)| material.texture_asset_ids.contains(&Some(asset_id)))
                .map(|(material_handle, _)| *material_handle)
                .collect();
            for material_handle in dependents {
                let Some(material) = self.material_assets.get_mut(material_handle) else {
                    continue;
                };
                for (view, intended) in material
                    .texture_views
                    .iter_mut()
                    .zip(material.texture_asset_ids.iter())
                {
                    if *intended == Some(asset_id) {
                        *view = new_view.clone();
                    }
                }
                let views = &material.texture_views;
                let sampler = &material.material_sampler;
                material.material_bind_group =
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("material bind group (texture refreshed)"),
                        layout: &material.material_bind_group_layout.clone(),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: material.material_buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&views[0]),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(&views[1]),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::Sampler(sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::TextureView(&views[2]),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: wgpu::BindingResource::Sampler(sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: wgpu::BindingResource::TextureView(&views[3]),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: wgpu::BindingResource::Sampler(sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 9,
                                resource: wgpu::BindingResource::TextureView(&views[4]),
                            },
                            wgpu::BindGroupEntry {
                                binding: 10,
                                resource: wgpu::BindingResource::Sampler(sampler),
                            },
                        ],
                    });
            }
        }
        Ok(handle)
    }

    /// Drop a mesh that was registered under a source-path key so the next
    /// `sync_world_renderables` re-reads the file. The GPU buffers are released
    /// when the last `Arc` drops.
    pub fn forget_mesh_path(&mut self, key: &str) {
        if let Some(handle) = self.mesh_assets.remove_key(&key.to_string()) {
            self.mesh_assets.remove(handle);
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

    /// Completely unload an asset from GPU buffers, texture views, and asset managers.
    pub fn unload_asset(&mut self, asset_id: crate::asset_database::AssetId) {
        self.mesh_assets.remove_by_asset_id(asset_id);
        self.material_assets.remove_by_asset_id(asset_id);
        self.texture_assets.remove_by_asset_id(asset_id);
        self.gpu_registry.mark_unloaded(asset_id);
        self.invalidate_shadow_map();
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
            if let (Some(mesh), Some(material)) = (
                self.mesh_assets.get(mesh_handle),
                self.material_assets.get(material_handle),
            ) {
                if let Some(model_group) = mesh.model_bind_groups.get(&key) {
                    pass.set_pipeline(&material.pipeline_1x);
                    pass.set_bind_group(0, &self.camera_bind_group, &[]);
                    pass.set_bind_group(1, model_group, &[]);
                    pass.set_bind_group(2, &self.light_bind_group, &[]);
                    pass.set_bind_group(3, &material.material_bind_group, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), mesh.index_format);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
        }
        self.queue.submit([encoder.finish()]);
        self.preview_view.clone()
    }

    /// Synchronize entities in the world that have `MeshFilter` and `MeshRenderer`
    /// components with GPU-ready `Renderable` components. If a mesh hasn't been uploaded
    /// yet or is stale, it will be uploaded to the GPU using its registered `AssetId`.
    /// Returns the number of entities whose `Renderable` was inserted or
    /// changed, so callers can tell whether the world gained render content.
    pub fn sync_world_renderables(&mut self, world: &mut World) -> usize {
        let mut inserted = 0usize;
        // Collect only the entity and its current Renderable. The path strings
        // are cloned below, and only for entities that actually need resolving;
        // cloning MeshFilter/MeshRenderer for every entity every frame was pure
        // per-frame allocation. The scan buffer itself is reused across calls.
        let mut to_sync = std::mem::take(&mut self.sync_scratch);
        to_sync.clear();
        for (entity, _mf, _mr, renderable) in world
            .query::<(
                Entity,
                &crate::core::components::MeshFilter,
                &crate::core::components::MeshRenderer,
                Option<&Renderable>,
            )>()
            .iter(world)
        {
            to_sync.push((entity, renderable.copied()));
        }

        for (entity, renderable) in to_sync.drain(..) {
            let mut mesh_handle = renderable.map(|r| r.mesh);
            let mut material_handle = renderable.map(|r| r.material);

            let is_stale = mesh_handle
                .and_then(|h| self.gpu_registry.get(h.asset_id()))
                .is_some_and(|e| e.status == crate::assets::GpuResourceStatus::Stale);

            // Stable renderables already point at live handles; skip the path
            // lookup entirely instead of cloning their components.
            if renderable.is_some() && !is_stale && material_handle.is_some() {
                continue;
            }

            let Some((mesh_path, material_path)) = ({
                let mesh_path = world.get::<crate::core::components::MeshFilter>(entity);
                let material_path = world.get::<crate::core::components::MeshRenderer>(entity);
                mesh_path
                    .zip(material_path)
                    .map(|(mf, mr)| (mf.mesh_path.clone(), mr.material_path.clone()))
            }) else {
                continue;
            };

            if mesh_handle.is_none() || is_stale {
                if let Some(existing) = self.mesh_assets.get_by_key(&mesh_path) {
                    mesh_handle = Some(existing);
                } else {
                    let clean_path = mesh_path.split(':').next().unwrap_or(&mesh_path);
                    let path = std::path::Path::new(clean_path);
                    if path.exists() {
                        let parsed = if path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                            e.eq_ignore_ascii_case("gltf") || e.eq_ignore_ascii_case("glb")
                        }) {
                            crate::assets_ui::ObjMesh::parse_gltf(path).map(Some)
                        } else if path
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("obj"))
                        {
                            match std::fs::read_to_string(path) {
                                Ok(t) => crate::assets_ui::ObjMesh::parse(&t).map(Some),
                                Err(e) => Err(format!("failed to read {}: {e}", path.display())),
                            }
                        } else {
                            Ok(None)
                        };

                        match parsed {
                            Ok(Some(mesh)) => {
                                let mesh_data = mesh.to_mesh_data(clean_path.to_string());
                                let asset_id = crate::asset_database::AssetId::new();
                                let handle = self.upload_mesh(asset_id, 1, &mesh_data);
                                self.mesh_assets.insert_key(mesh_path.clone(), handle);
                                mesh_handle = Some(handle);
                            }
                            Ok(None) => {}
                            Err(error) => {
                                eprintln!("[bounds] failed to parse mesh {clean_path}: {error}");
                            }
                        }
                    }
                }
            }

            if material_handle.is_none() {
                material_handle = self.material_assets.get_by_key(&material_path);
            }

            let final_mesh = mesh_handle.unwrap_or(self.cube_mesh);
            let final_material = material_handle.unwrap_or(self.cube_material);

            let need_insert = match renderable {
                Some(r) => r.mesh != final_mesh || r.material != final_material,
                None => true,
            };

            if need_insert {
                world.entity_mut(entity).insert(Renderable {
                    mesh: final_mesh,
                    material: final_material,
                });
                inserted += 1;
            }
        }
        self.sync_scratch = to_sync;
        inserted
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
    pub fn render_scene_to_viewport(
        &mut self,
        snapshot: &RenderSnapshot,
        width: u32,
        height: u32,
        camera: &crate::viewport::ViewportCamera,
        snapshot_changed: bool,
    ) -> Option<wgpu::TextureView> {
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
        let material_fingerprint = self.shadow_material_fingerprint(snapshot);
        let shadow_state_matches = self.shadow_state.as_ref().is_some_and(|state| {
            state.matches(snapshot, self.shadow_quality, material_fingerprint)
        });
        if !self.shadow_pass_encoded || !shadow_state_matches {
            self.encode_shadow_pass(&mut encoder, snapshot);
        } else if self.shadow_quality.pass_enabled() && snapshot.directional_light_casts {
            self.gpu_shadow_persistent_reuse = true;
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
            let mut viewport_draw_calls = 0u32;
            for instance in &snapshot.renderables {
                let renderable = instance.renderable;
                let (Some(mesh), Some(material)) = (
                    self.mesh_assets.get(renderable.mesh),
                    self.material_assets.get(renderable.material),
                ) else {
                    continue;
                };
                let key = (renderable.mesh.id(), instance.entity.to_bits());
                let Some(model_group) = mesh.model_bind_groups.get(&key) else {
                    continue;
                };
                if !Self::bounds_allow_draw(&mesh.bounds) {
                    continue;
                }
                // Frustum culling: skip renderables completely outside the frustum.
                let (sphere_center, sphere_radius) =
                    Self::world_space_sphere(&mesh.bounds, instance.global_transform);
                if !frustum.intersects_sphere(sphere_center, sphere_radius) {
                    continue;
                }
                // Select pipeline based on MSAA sample count and wireframe mode (same as main renderer)
                let pipeline = match (self.viewport_msaa_samples, self.wireframe_mode) {
                    (1, true) => &material.wireframe_pipeline_1x,
                    (1, false) => &material.pipeline_1x,
                    (_, true) => &material.wireframe_pipeline_4x,
                    (_, false) => &material.pipeline_4x,
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.camera_bind_group, &[]);
                pass.set_bind_group(1, model_group, &[]);
                pass.set_bind_group(2, &self.light_bind_group, &[]);
                pass.set_bind_group(3, &material.material_bind_group, &[]);
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), mesh.index_format);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                viewport_draw_calls = viewport_draw_calls.saturating_add(1);
            }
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
    ) -> u32 {
        // Record the exact inputs this map is built from. Normally the state
        // already matches (update() compared it); this also covers the editor
        // viewport re-encoding after a UI edit in the same frame.
        let material_fingerprint = self.shadow_material_fingerprint(snapshot);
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
            return 0;
        }

        let mut draw_calls = 0;
        let mut caster_count = 0;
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
            // RE-004 limitation).
            let mut current_pipe: Option<ShadowPipeKind> = None;

            for inst in shadow_casters(&snapshot.renderables) {
                let renderable = inst.renderable;
                let (Some(mesh), Some(material)) = (
                    self.mesh_assets.get(renderable.mesh),
                    self.material_assets.get(renderable.material),
                ) else {
                    continue;
                };
                if !Self::bounds_allow_draw(&mesh.bounds) {
                    continue;
                }
                let key = (renderable.mesh.id(), inst.entity.to_bits());
                let Some(model_group) = mesh.model_bind_groups.get(&key) else {
                    continue;
                };

                let wanted = select_shadow_pipe(material.alpha_mode, material.double_sided);
                if current_pipe != Some(wanted) {
                    pass.set_pipeline(match wanted {
                        ShadowPipeKind::PlainBack => &self.shadow_pipeline,
                        ShadowPipeKind::PlainNoCull => &self.shadow_pipeline_no_cull,
                        ShadowPipeKind::AlphaBack => &self.shadow_pipeline_alpha,
                        ShadowPipeKind::AlphaNoCull => &self.shadow_pipeline_alpha_no_cull,
                    });
                    current_pipe = Some(wanted);
                }

                caster_count += 1;
                pass.set_bind_group(0, &self.camera_bind_group, &[]);
                pass.set_bind_group(1, model_group, &[]);
                pass.set_bind_group(2, &self.light_uniform_bind_group, &[]);
                pass.set_bind_group(3, &material.material_bind_group, &[]);
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), mesh.index_format);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                draw_calls += 1;
            }
        }
        self.shadow_pass_draw_calls = draw_calls;
        self.shadow_caster_count = caster_count;
        self.shadow_sampling_enabled = draw_calls > 0;
        draw_calls
    }

    pub fn render_scene(
        &mut self,
        snapshot: &RenderSnapshot,
    ) -> Result<(wgpu::SurfaceTexture, wgpu::TextureView), wgpu::SurfaceError> {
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
        let material_fingerprint = self.shadow_material_fingerprint(snapshot);
        let shadow_state_matches = self.shadow_state.as_ref().is_some_and(|state| {
            state.matches(snapshot, self.shadow_quality, material_fingerprint)
        });
        if !self.shadow_pass_encoded || !shadow_state_matches {
            self.encode_shadow_pass(&mut encoder, snapshot);
        } else if self.shadow_quality.pass_enabled() && snapshot.directional_light_casts {
            self.gpu_shadow_persistent_reuse = true;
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

        for instance in renderables {
            let entity = instance.entity;
            let renderable = instance.renderable;
            let Some(material) = self.material_assets.get(renderable.material) else {
                continue;
            };
            let Some(mesh) = self.mesh_assets.get(renderable.mesh) else {
                continue;
            };
            let key = (renderable.mesh.id(), entity.to_bits());
            let Some(bind_group) = mesh.model_bind_groups.get(&key) else {
                continue;
            };
            if !Self::bounds_allow_draw(&mesh.bounds) {
                continue;
            }
            // Frustum culling: skip renderables completely outside the camera frustum.
            frame_candidates = frame_candidates.saturating_add(1);
            let (sphere_center, sphere_radius) =
                Self::world_space_sphere(&mesh.bounds, instance.global_transform);
            if !self.frustum.intersects_sphere(sphere_center, sphere_radius) {
                frame_culled = frame_culled.saturating_add(1);
                continue;
            }
            frame_visible = frame_visible.saturating_add(1);
            pass.set_pipeline(match (self.msaa_samples, self.wireframe_mode) {
                (1, true) => &material.wireframe_pipeline_1x,
                (1, false) => &material.pipeline_1x,
                (_, true) => &material.wireframe_pipeline_4x,
                (_, false) => &material.pipeline_4x,
            });
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            pass.set_bind_group(1, bind_group, &[]);
            pass.set_bind_group(2, &self.light_bind_group, &[]);
            pass.set_bind_group(3, &material.material_bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), mesh.index_format);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            draw_calls = draw_calls.saturating_add(1);
            triangles = triangles.saturating_add((mesh.index_count / 3) as u32 as u64);
            vertices = vertices.saturating_add(mesh.vertex_count as u64);
        }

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
