use crate::{
    camera::Camera3D,
    core::{
        components::{FolderGroup, Light, Locked, MeshFilter, MeshRenderer, Visible},
        uid::Uid,
    },
    ecs::Name,
    transform::Transform,
};
use bevy_ecs::component::Component;
use bevy_ecs::entity::Entity;
use glam::Vec3;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::collections::{BTreeMap, HashMap};

fn default_rotation() -> [f32; 4] {
    [0.0, 0.0, 0.0, 1.0]
}
fn default_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}
fn default_visible() -> bool {
    true
}

const CURRENT_SCENE_VERSION: u32 = 2;

pub trait SceneComponent:
    Component + Clone + Serialize + DeserializeOwned + Send + Sync + 'static
{
    const KEY: &'static str;
}

#[derive(Default)]
pub struct SceneComponentRegistry {
    serializers: BTreeMap<
        &'static str,
        Box<dyn Fn(&bevy_ecs::world::World, Entity) -> Option<ron::Value> + Send + Sync>,
    >,
    restorers: BTreeMap<
        &'static str,
        Box<
            dyn Fn(&mut bevy_ecs::world::World, Entity, &ron::Value) -> Result<(), String>
                + Send
                + Sync,
        >,
    >,
}

impl SceneComponentRegistry {
    pub fn register<T: SceneComponent>(&mut self) {
        self.serializers.insert(
            T::KEY,
            Box::new(|world, entity| {
                world
                    .get::<T>(entity)
                    .and_then(|component| ron::from_str(&ron::to_string(component).ok()?).ok())
            }),
        );
        self.restorers.insert(
            T::KEY,
            Box::new(|world, entity, value| {
                let component: T =
                    ron::from_str(&ron::to_string(value).map_err(|error| error.to_string())?)
                        .map_err(|error| error.to_string())?;
                world.entity_mut(entity).insert(component);
                Ok(())
            }),
        );
    }

    pub fn serialize_entity(
        &self,
        world: &bevy_ecs::world::World,
        entity: Entity,
    ) -> BTreeMap<String, ron::Value> {
        self.serializers
            .iter()
            .filter_map(|(key, serializer)| {
                serializer(world, entity).map(|value| ((*key).to_string(), value))
            })
            .collect()
    }

    pub fn restore_entity(
        &self,
        world: &mut bevy_ecs::world::World,
        entity: Entity,
        values: &BTreeMap<String, ron::Value>,
    ) -> Result<(), String> {
        for (key, value) in values {
            if let Some(restorer) = self.restorers.get(key.as_str()) {
                restorer(world, entity, value)?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SerializedComponents {
    #[serde(default)]
    pub custom: BTreeMap<String, ron::Value>,
    #[serde(default)]
    pub mesh_filter: Option<MeshFilter>,
    #[serde(default)]
    pub mesh_renderer: Option<MeshRenderer>,
    #[serde(default)]
    pub camera: Option<Camera3D>,
    #[serde(default)]
    pub light: Option<Light>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SceneEntity {
    pub name: String,
    #[serde(default)]
    pub uid: Option<Uid>,
    pub translation: [f32; 3],
    #[serde(default = "default_rotation")]
    pub rotation: [f32; 4],
    #[serde(default = "default_scale")]
    pub scale: [f32; 3],
    pub parent: Option<usize>,
    #[serde(default = "default_visible")]
    pub visible: bool,
    #[serde(default)]
    pub locked: bool,
    #[serde(default)]
    pub folder: Option<String>,
    #[serde(default)]
    pub components: SerializedComponents,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Scene {
    #[serde(default = "default_scene_version")]
    pub version: u32,
    pub entities: Vec<SceneEntity>,
}

fn default_scene_version() -> u32 {
    1
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            version: CURRENT_SCENE_VERSION,
            entities: Vec::new(),
        }
    }
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.version == 0 || self.version > CURRENT_SCENE_VERSION {
            return Err(format!(
                "unsupported scene version {}; supported versions are 1..={CURRENT_SCENE_VERSION}",
                self.version
            ));
        }
        let mut uids = std::collections::HashSet::with_capacity(self.entities.len());
        for (index, entity) in self.entities.iter().enumerate() {
            if let Some(uid) = entity.uid {
                if !uid.is_valid() {
                    return Err(format!("entity {index} has an invalid persistent UID"));
                }
                if !uids.insert(uid) {
                    return Err(format!("entity {index} duplicates persistent UID {uid}"));
                }
            }
            // Zero scale is allowed (degenerate but representable); only
            // non-finite transform data is invalid. See the P5.4.3
            // zero-scale policy test in this module.
            if !entity.translation.iter().all(|value| value.is_finite())
                || !entity.rotation.iter().all(|value| value.is_finite())
                || !entity.scale.iter().all(|value| value.is_finite())
            {
                return Err(format!("entity {index} contains non-finite transform data"));
            }
            if let Some(parent) = entity.parent {
                if parent >= self.entities.len() {
                    return Err(format!("entity {index} has invalid parent index {parent}"));
                }
                if parent == index {
                    return Err(format!("entity {index} cannot parent itself"));
                }
            }
        }
        for start in 0..self.entities.len() {
            let mut current = Some(start);
            let mut seen = std::collections::HashSet::new();
            while let Some(index) = current {
                if !seen.insert(index) {
                    return Err(format!("scene contains a parent cycle at entity {index}"));
                }
                current = self.entities[index].parent;
            }
        }
        Ok(())
    }
    pub fn add_entity(
        &mut self,
        name: impl Into<String>,
        translation: Vec3,
        parent: Option<usize>,
    ) -> usize {
        let index = self.entities.len();
        self.entities.push(SceneEntity {
            name: name.into(),
            uid: Some(Uid::new()),
            translation: translation.to_array(),
            rotation: default_rotation(),
            scale: default_scale(),
            parent,
            visible: true,
            locked: false,
            folder: None,
            components: SerializedComponents::default(),
        });
        index
    }

    /// Construct a deterministic PBR validation scene with 9 distinct material types
    /// arranged in a 3x3 grid, plus a directional key light and a fill light.
    pub fn pbr_validation_scene() -> Self {
        let mut scene = Self::new();

        // Key light
        let key_light_entity = SceneEntity {
            name: "Key Directional Light".into(),
            uid: Some(Uid::new()),
            translation: [5.0, 10.0, 7.0],
            rotation: default_rotation(),
            scale: default_scale(),
            parent: None,
            visible: true,
            locked: false,
            folder: Some("Lighting".into()),
            components: SerializedComponents {
                light: Some(Light {
                    kind: crate::core::components::LightKind::Directional,
                    color: [1.0, 0.98, 0.95],
                    intensity: 2.5,
                    range: 50.0,
                    cast_shadows: true,
                }),
                ..Default::default()
            },
        };
        scene.entities.push(key_light_entity);

        // Fill light
        let fill_light_entity = SceneEntity {
            name: "Fill Directional Light".into(),
            uid: Some(Uid::new()),
            translation: [-5.0, 5.0, -5.0],
            rotation: default_rotation(),
            scale: default_scale(),
            parent: None,
            visible: true,
            locked: false,
            folder: Some("Lighting".into()),
            components: SerializedComponents {
                light: Some(Light {
                    kind: crate::core::components::LightKind::Directional,
                    color: [0.6, 0.7, 0.85],
                    intensity: 0.8,
                    range: 50.0,
                    cast_shadows: false,
                }),
                ..Default::default()
            },
        };
        scene.entities.push(fill_light_entity);

        // 9 PBR Materials
        let pbr_configs = [
            (
                "PBR Red Plastic",
                "builtin/pbr_red_plastic",
                [-3.0, 3.0, 0.0],
            ),
            (
                "PBR Polished Metal",
                "builtin/pbr_polished_metal",
                [0.0, 3.0, 0.0],
            ),
            (
                "PBR Rough Metal",
                "builtin/pbr_rough_metal",
                [3.0, 3.0, 0.0],
            ),
            (
                "PBR Matte Dielectric",
                "builtin/pbr_matte_dielectric",
                [-3.0, 0.0, 0.0],
            ),
            (
                "PBR Normal Mapped",
                "builtin/pbr_normal_mapped",
                [0.0, 0.0, 0.0],
            ),
            ("PBR Emissive", "builtin/pbr_emissive", [3.0, 0.0, 0.0]),
            (
                "PBR Alpha Mask",
                "builtin/pbr_alpha_mask",
                [-3.0, -3.0, 0.0],
            ),
            (
                "PBR Alpha Blend",
                "builtin/pbr_alpha_blend",
                [0.0, -3.0, 0.0],
            ),
            (
                "PBR Double Sided",
                "builtin/pbr_double_sided",
                [3.0, -3.0, 0.0],
            ),
        ];

        for (name, mat_path, pos) in pbr_configs {
            let entity = SceneEntity {
                name: name.into(),
                uid: Some(Uid::new()),
                translation: pos,
                rotation: default_rotation(),
                scale: default_scale(),
                parent: None,
                visible: true,
                locked: false,
                folder: Some("Validation Objects".into()),
                components: SerializedComponents {
                    mesh_filter: Some(MeshFilter {
                        mesh_path: "builtin/sphere".into(),
                    }),
                    mesh_renderer: Some(MeshRenderer {
                        material_path: mat_path.into(),
                        cast_shadows: true,
                        receive_shadows: true,
                    }),
                    ..Default::default()
                },
            };
            scene.entities.push(entity);
        }

        scene
    }

    pub fn to_ron(&self) -> Result<String, ron::Error> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
    }
    pub fn from_ron(source: &str) -> Result<Self, ron::de::SpannedError> {
        ron::from_str(source)
    }

    pub fn from_ron_validated(source: &str) -> Result<Self, String> {
        let mut scene: Self =
            ron::from_str(source).map_err(|error| format!("RON parse error: {error}"))?;
        if scene.version == 0 {
            scene.version = 1;
        }
        scene.validate()?;
        // Version 1 remains readable; normalize it in memory so every newly
        // persisted scene uses the current schema version.
        scene.version = CURRENT_SCENE_VERSION;
        Ok(scene)
    }
}

/// Whether an entity belongs to the persisted scene.
///
/// Every scene-creation path (editor actor spawn, scene load, model
/// hierarchy spawn, `GameObject`) assigns a persistent `Uid`, and scene
/// actors are expected to carry a `Name`. Editor-only/runtime entities
/// such as the camera (`Camera3D` + `CameraController` + `Transform`,
/// no `Name`, no `Uid`) have neither and are not scene-owned.
pub(crate) fn is_scene_owned_entity(world: &bevy_ecs::world::World, entity: Entity) -> bool {
    world.get::<Name>(entity).is_some() || world.get::<Uid>(entity).is_some()
}

/// Stable placeholder name for a scene-owned entity that has no `Name`.
///
/// Derived from the persistent `Uid` when available so the label is
/// stable across sessions and distinct per entity; existing RON scenes
/// are unaffected (the placeholder is just a name string).
pub(crate) fn unnamed_entity_name(uid: Option<Uid>) -> String {
    match uid {
        Some(uid) => format!("Unnamed Entity ({uid})"),
        None => "Unnamed Entity".to_string(),
    }
}

/// Validate the live `Parent` chain starting at `start`.
///
/// Walks ancestors with a visited set: a self-parent or a cycle is an
/// error. The walk ends (successfully) at an entity without `Parent`
/// or at a dangling parent (parent entity no longer exists) — dangling
/// links are the caller's representability concern, but a cycle must
/// never be silently accepted or traversed forever.
pub(crate) fn check_parent_chain(
    world: &bevy_ecs::world::World,
    start: Entity,
) -> Result<(), String> {
    let mut visited = std::collections::HashSet::new();
    let mut current = start;
    loop {
        if !visited.insert(current) {
            return Err(format!(
                "entity {current:?} is part of a parent cycle (chain starts at {start:?})"
            ));
        }
        match world.get::<crate::transform::Parent>(current) {
            Some(parent) if parent.0 == current => {
                return Err(format!("entity {current:?} is its own parent"));
            }
            Some(parent) => current = parent.0,
            None => return Ok(()),
        }
    }
}

#[derive(Debug, Default)]
pub struct SceneManager {
    scenes: HashMap<String, Scene>,
    active: Option<String>,
    active_entities: Vec<Entity>,
    play_snapshot: Option<Scene>,
    play_entities: Vec<Entity>,
    /// Why the last enter_play/stop_play failed, for the caller to
    /// surface. Replaces the old `eprintln!`-only reporting: a failed
    /// Play click must reach the user, not just stderr.
    last_play_error: Option<String>,
}

impl SceneManager {
    pub fn create(&mut self, name: impl Into<String>) -> &mut Scene {
        let name = name.into();
        self.scenes.entry(name).or_default()
    }
    pub fn insert(&mut self, name: impl Into<String>, scene: Scene) {
        self.scenes.insert(name.into(), scene);
    }
    pub fn get(&self, name: &str) -> Option<&Scene> {
        self.scenes.get(name)
    }
    pub fn activate(&mut self, name: &str) -> bool {
        if self.scenes.contains_key(name) {
            self.active = Some(name.into());
            true
        } else {
            false
        }
    }
    pub fn active(&self) -> Option<&Scene> {
        self.active
            .as_deref()
            .and_then(|name| self.scenes.get(name))
    }
    pub fn spawn_into(
        &self,
        name: &str,
        world: &mut bevy_ecs::world::World,
    ) -> Option<Vec<Entity>> {
        let scene = self.scenes.get(name)?;
        self.spawn_scene(scene, world)
    }

    /// Whether `scene` could be spawned into `world` right now: valid
    /// hierarchy, unique valid UIDs, and no UID already registered to a
    /// live entity outside `replaceable`. Pure check — mutates nothing,
    /// so callers can gate despawns on it (play-mode atomicity).
    fn can_spawn_scene(
        &self,
        scene: &Scene,
        world: &bevy_ecs::world::World,
        replaceable: &[Entity],
    ) -> bool {
        if scene.validate().is_err() {
            return false;
        }
        let mut seen_uids = std::collections::HashSet::with_capacity(scene.entities.len());
        for item in &scene.entities {
            let uid = item.uid.unwrap_or_default();
            if !uid.is_valid() || !seen_uids.insert(uid) {
                return false;
            }
            if let Some(existing) = world
                .get_resource::<crate::core::resources::PersistentIdRegistry>()
                .and_then(|registry| registry.resolve(uid))
            {
                if !replaceable.contains(&existing) {
                    return false;
                }
            }
        }
        true
    }

    pub fn can_spawn(
        &self,
        name: &str,
        world: &bevy_ecs::world::World,
        replaceable: &[Entity],
    ) -> bool {
        self.scenes
            .get(name)
            .is_some_and(|scene| self.can_spawn_scene(scene, world, replaceable))
    }

    fn spawn_scene(
        &self,
        scene: &Scene,
        world: &mut bevy_ecs::world::World,
    ) -> Option<Vec<Entity>> {
        if !self.can_spawn_scene(scene, world, &[]) {
            return None;
        }
        let mut entities = Vec::with_capacity(scene.entities.len());
        for item in &scene.entities {
            let uid = item.uid.unwrap_or_default();
            let entity = world
                .spawn((
                    Name(item.name.clone()),
                    uid,
                    Transform {
                        translation: Vec3::from_array(item.translation),
                        rotation: glam::Quat::from_xyzw(
                            item.rotation[0],
                            item.rotation[1],
                            item.rotation[2],
                            item.rotation[3],
                        ),
                        scale: Vec3::from_array(item.scale),
                    },
                    Visible(item.visible),
                    Locked(item.locked),
                ))
                .id();
            if let Some(component) = &item.components.mesh_filter {
                world.entity_mut(entity).insert(component.clone());
            }
            if let Some(component) = &item.components.mesh_renderer {
                world.entity_mut(entity).insert(component.clone());
            }
            if let Some(component) = item.components.camera {
                world.entity_mut(entity).insert(component);
            }
            if let Some(component) = item.components.light {
                world.entity_mut(entity).insert(component);
            }
            if let Some(mut registry) =
                world.get_resource_mut::<crate::core::resources::PersistentIdRegistry>()
            {
                if registry.register(uid, entity).is_err() {
                    // Roll back the partial spawn: nothing from this
                    // call may leak into the world on failure.
                    world.despawn(entity);
                    Self::despawn_entities(world, &mut entities);
                    return None;
                }
            }
            entities.push(entity);
            if let Some(folder) = &item.folder {
                world.entity_mut(entity).insert(FolderGroup(folder.clone()));
            }
        }
        for (index, item) in scene.entities.iter().enumerate() {
            if let Some(parent) = item.parent {
                world
                    .entity_mut(entities[index])
                    .insert(crate::transform::Parent(entities[parent]));
            }
        }
        Some(entities)
    }

    pub fn spawn_active(&mut self, world: &mut bevy_ecs::world::World) -> Option<&[Entity]> {
        let name = self.active.clone()?;
        let entities = self.spawn_into(&name, world)?;
        self.active_entities = entities;
        Some(&self.active_entities)
    }

    pub fn active_entities(&self) -> &[Entity] {
        &self.active_entities
    }

    pub fn unload_active(&mut self, world: &mut bevy_ecs::world::World) {
        Self::despawn_entities(world, &mut self.active_entities);
    }

    /// Adopt a scene that was spawned outside the manager (editor file
    /// load) as the active scene: store its description and make the
    /// already-live entities the tracked active set, so play entry /
    /// exit snapshots and restores exactly this scene.
    pub fn register_loaded_scene(&mut self, name: String, scene: Scene, entities: Vec<Entity>) {
        self.scenes.insert(name.clone(), scene);
        self.active = Some(name);
        self.active_entities = entities;
    }

    fn despawn_entities(world: &mut bevy_ecs::world::World, entities: &mut Vec<Entity>) {
        for entity in entities.drain(..) {
            if let Some(uid) = world.get::<Uid>(entity).copied() {
                if let Some(mut registry) =
                    world.get_resource_mut::<crate::core::resources::PersistentIdRegistry>()
                {
                    registry.unregister(uid);
                }
            }
            if !world.despawn(entity) {
                tracing::error!(
                    "could not despawn entity {entity:?} during scene teardown; \
                     tracking entry dropped"
                );
            }
        }
    }

    /// Enter play mode from the caller-supplied snapshot of the live
    /// editor world (serialized by the app before the call, so play
    /// starts from the current edited state). Atomic: the snapshot is
    /// validated against the world *before* anything is despawned, so
    /// a failure leaves the editor world fully intact.
    fn record_play_failure(&mut self, message: String) {
        tracing::error!("{message}");
        self.last_play_error = Some(message);
    }

    /// Take the reason the last Play/Stop transition failed, if any.
    /// The app layer turns this into a user-visible notification.
    pub fn take_last_play_error(&mut self) -> Option<String> {
        self.last_play_error.take()
    }

    pub fn enter_play(&mut self, world: &mut bevy_ecs::world::World, snapshot: Scene) -> bool {
        if self.play_snapshot.is_some() {
            self.record_play_failure("enter_play: already in play mode".into());
            return false;
        }
        let Some(name) = self.active.clone() else {
            self.record_play_failure("enter_play: no active scene".into());
            return false;
        };
        if !self.can_spawn_scene(&snapshot, world, &self.active_entities) {
            self.record_play_failure(format!(
                "enter_play: snapshot scene '{name}' cannot spawn; editor world untouched"
            ));
            return false;
        }
        Self::despawn_entities(world, &mut self.active_entities);
        let Some(entities) = self.spawn_scene(&snapshot, world) else {
            // Precheck passed, so this is unreachable in practice; the
            // snapshot scene itself is kept by the caller for diagnosis.
            self.record_play_failure(format!(
                "enter_play: spawn of '{name}' failed after precheck"
            ));
            return false;
        };
        self.play_snapshot = Some(snapshot);
        self.play_entities = entities;
        self.last_play_error = None;
        true
    }

    pub fn stop_play(&mut self, world: &mut bevy_ecs::world::World) -> bool {
        let Some(snapshot_ref) = self.play_snapshot.as_ref() else {
            self.record_play_failure("stop_play: not in play mode".into());
            return false;
        };
        let Some(name) = self.active.clone() else {
            // Never silently drop the only copy of the editor scene
            // while a play session is live.
            self.record_play_failure(
                "stop_play: no active scene name; play snapshot preserved".into(),
            );
            return false;
        };
        // Precheck the restored scene before tearing down the play
        // session: on failure the snapshot and play entities stay
        // intact and the caller can retry.
        if !self.can_spawn_scene(snapshot_ref, world, &self.play_entities) {
            self.record_play_failure(format!(
                "stop_play: restored scene '{name}' cannot spawn; play session kept"
            ));
            return false;
        }
        let snapshot = self.play_snapshot.take().unwrap();
        Self::despawn_entities(world, &mut self.play_entities);
        self.scenes.insert(name.clone(), snapshot);
        match self.spawn_into(&name, world) {
            Some(entities) => {
                self.active_entities = entities;
                self.last_play_error = None;
                true
            }
            None => {
                // Precheck passed, so this is unreachable in practice.
                // Keep the scene recoverable from the stored copy
                // instead of falsely claiming success with an empty world.
                self.record_play_failure(format!(
                    "stop_play: respawn of '{name}' failed after precheck"
                ));
                self.play_snapshot = self.scenes.get(&name).cloned();
                false
            }
        }
    }

    pub fn is_playing(&self) -> bool {
        self.play_snapshot.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_scale_is_allowed_but_non_finite_transform_is_rejected() {
        // P5.4.3 policy: no documented non-zero-scale requirement was
        // found (renderer/picking tolerate degenerate finite scale),
        // so zero scale stays valid input; the previous error text
        // claiming zero-scale rejection was corrected to match.
        let mut scene = Scene::new();
        scene.add_entity("flat", Vec3::ZERO, None);
        scene.entities[0].scale = [0.0, 0.0, 0.0];
        assert!(scene.validate().is_ok(), "zero scale must validate");

        scene.entities[0].scale = [f32::NAN, 1.0, 1.0];
        let err = scene.validate().expect_err("NaN scale must be rejected");
        assert!(err.contains("non-finite"), "error must name cause: {err}");
    }

    #[test]
    fn duplicate_uids_and_future_versions_are_rejected() {
        let uid = Uid::new();
        let mut scene = Scene::new();
        scene.entities.push(SceneEntity {
            name: "one".into(),
            uid: Some(uid),
            translation: [0.0; 3],
            rotation: default_rotation(),
            scale: default_scale(),
            parent: None,
            visible: true,
            locked: false,
            folder: None,
            components: SerializedComponents::default(),
        });
        let mut duplicate = scene.entities[0].clone();
        duplicate.name = "two".into();
        scene.entities.push(duplicate);
        assert!(
            scene
                .validate()
                .unwrap_err()
                .contains("duplicates persistent UID")
        );

        scene.entities.pop();
        scene.version = CURRENT_SCENE_VERSION + 1;
        assert!(
            scene
                .validate()
                .unwrap_err()
                .contains("unsupported scene version")
        );
    }

    #[test]
    fn validated_legacy_scene_normalizes_version() {
        let mut scene = Scene::new();
        scene.version = 1;
        let ron = scene.to_ron().unwrap();
        let loaded = Scene::from_ron_validated(&ron).unwrap();
        assert_eq!(loaded.version, CURRENT_SCENE_VERSION);
    }

    #[test]
    fn invalid_scene_parents_are_rejected() {
        let mut scene = Scene::new();
        scene.add_entity("child", Vec3::ZERO, Some(1));
        assert!(scene.validate().is_err());
        scene.entities[0].parent = Some(0);
        assert!(scene.validate().is_err());
    }

    #[test]
    fn scene_parent_cycle_is_rejected_by_validate() {
        let mut scene = Scene::new();
        scene.add_entity("a", Vec3::ZERO, Some(1));
        scene.add_entity("b", Vec3::ZERO, Some(0));
        let err = scene
            .validate()
            .expect_err("two-node cycle must be rejected");
        assert!(err.contains("cycle"), "error must name the cycle: {err}");
    }

    #[test]
    fn check_parent_chain_detects_cycle_and_ends_at_dangling_parent() {
        let mut world = bevy_ecs::world::World::new();
        let a = world
            .spawn((Name("a".to_string()), Transform::default()))
            .id();
        let b = world
            .spawn((
                Name("b".to_string()),
                Transform::default(),
                crate::transform::Parent(a),
            ))
            .id();
        assert!(check_parent_chain(&world, b).is_ok());

        // Dangling parent (despawned) terminates the walk successfully;
        // representability is the serializer's separate check.
        let gone = world.spawn((Name("gone".to_string()),)).id();
        let orphan = world
            .spawn((Name("orphan".to_string()), crate::transform::Parent(gone)))
            .id();
        world.despawn(gone);
        assert!(check_parent_chain(&world, orphan).is_ok());

        // Closing A -> B makes a cycle for both.
        world.entity_mut(a).insert(crate::transform::Parent(b));
        assert!(check_parent_chain(&world, a).is_err());
        assert!(check_parent_chain(&world, b).is_err());
    }

    #[test]
    fn spawn_active_unloads_previous_entities() {
        let mut manager = SceneManager::default();
        let mut world = bevy_ecs::world::World::new();
        manager.create("first").add_entity("first", Vec3::X, None);
        manager.activate("first");
        let first = manager.spawn_active(&mut world).unwrap()[0];
        assert!(world.get::<Transform>(first).is_some());

        manager.create("second").add_entity("second", Vec3::Y, None);
        manager.activate("second");
        manager.unload_active(&mut world);
        assert!(world.get::<Transform>(first).is_none());
        let second = manager.spawn_active(&mut world).unwrap()[0];
        assert!(world.get::<Transform>(second).is_some());
    }

    #[test]
    fn scene_round_trip_and_activation() {
        let mut manager = SceneManager::default();
        manager.create("level").add_entity("root", Vec3::X, None);
        let source = manager.get("level").unwrap().to_ron().unwrap();
        manager.insert("copy", Scene::from_ron(&source).unwrap());
        assert!(manager.activate("copy"));
        assert_eq!(manager.active().unwrap().entities.len(), 1);
    }

    #[test]
    fn scene_round_trip_preserves_hierarchy_and_components() {
        let mut manager = SceneManager::default();
        let scene = manager.create("model");
        let root = scene.add_entity("Root", Vec3::ZERO, None);
        let child = scene.add_entity("Child", Vec3::Y * 2.0, Some(root));
        let grandchild = scene.add_entity("Grandchild", Vec3::Z * 3.0, Some(child));

        scene.entities[root].components.mesh_filter = Some(MeshFilter {
            mesh_path: "meshes/root.obj".to_string(),
        });
        scene.entities[root].components.mesh_renderer = Some(MeshRenderer {
            material_path: "materials/root.mat".to_string(),
            cast_shadows: true,
            receive_shadows: false,
        });
        scene.entities[child].components.camera = Some(Camera3D::default());
        scene.entities[grandchild].components.light = Some(Light {
            color: [1.0, 0.5, 0.25],
            intensity: 3.5,
            range: 20.0,
            ..Default::default()
        });

        let serialized = scene.to_ron().unwrap();
        let mut manager2 = SceneManager::default();
        manager2.insert("copy", Scene::from_ron(&serialized).unwrap());
        assert!(manager2.get("copy").unwrap().validate().is_ok());

        let mut world = bevy_ecs::world::World::new();
        world.insert_resource(crate::core::resources::PersistentIdRegistry::default());
        manager2.activate("copy");
        let entities = manager2.spawn_active(&mut world).unwrap();
        assert_eq!(entities.len(), 3);

        let e_root = entities[root];
        let e_child = entities[child];
        let e_grandchild = entities[grandchild];

        // Hierarchy restored
        assert_eq!(world.get::<crate::transform::Parent>(e_root), None);
        assert_eq!(
            world.get::<crate::transform::Parent>(e_child),
            Some(&crate::transform::Parent(e_root))
        );
        assert_eq!(
            world.get::<crate::transform::Parent>(e_grandchild),
            Some(&crate::transform::Parent(e_child))
        );

        // Transforms restored
        assert_eq!(
            world.get::<Transform>(e_child).map(|t| t.translation),
            Some(Vec3::Y * 2.0)
        );

        // Components restored
        assert_eq!(
            world
                .get::<MeshFilter>(e_root)
                .map(|c| c.mesh_path.as_str()),
            Some("meshes/root.obj")
        );
        assert!(world.get::<MeshRenderer>(e_root).is_some());
        assert!(world.get::<Camera3D>(e_child).is_some());
        assert_eq!(
            world.get::<Light>(e_grandchild).map(|l| l.intensity),
            Some(3.5)
        );

        // UIDs registered
        {
            let registry = world.resource::<crate::core::resources::PersistentIdRegistry>();
            assert!(
                registry
                    .resolve(manager2.get("copy").unwrap().entities[root].uid.unwrap())
                    .is_some()
            );
        }
    }

    #[test]
    fn pbr_validation_scene_has_9_distinct_materials_and_lighting() {
        let scene = Scene::pbr_validation_scene();
        assert!(scene.validate().is_ok());

        // 2 lights + 9 validation spheres = 11 entities
        assert_eq!(scene.entities.len(), 11);

        let lights: Vec<_> = scene
            .entities
            .iter()
            .filter(|e| e.components.light.is_some())
            .collect();
        assert_eq!(lights.len(), 2, "must have key and fill lights");

        let pbr_objects: Vec<_> = scene
            .entities
            .iter()
            .filter(|e| e.components.mesh_renderer.is_some())
            .collect();
        assert_eq!(pbr_objects.len(), 9, "must have 9 PBR validation spheres");

        let mut material_paths = std::collections::HashSet::new();
        for obj in &pbr_objects {
            let mr = obj.components.mesh_renderer.as_ref().unwrap();
            material_paths.insert(mr.material_path.clone());
            assert_eq!(
                obj.components.mesh_filter.as_ref().unwrap().mesh_path,
                "builtin/sphere"
            );
        }
        assert_eq!(
            material_paths.len(),
            9,
            "all 9 objects must have distinct material assets"
        );

        // Serialize and deserialize roundtrip
        let ron_str = scene.to_ron().expect("serialize pbr validation scene");
        let deserialized = Scene::from_ron(&ron_str).expect("deserialize pbr validation scene");
        assert_eq!(deserialized.entities.len(), 11);

        // The serialized scene must round-trip through a file. Write to a
        // temp dir instead of the tracked assets/scenes/pbr_validation.ron
        // so running tests never modifies the checked-in scene.
        let temp = tempfile::TempDir::new().expect("create temp dir");
        let pbr_path = temp.path().join("pbr_validation.ron");
        std::fs::write(&pbr_path, &ron_str).expect("write pbr_validation.ron to temp dir");
        assert_eq!(
            std::fs::read_to_string(&pbr_path).expect("read back written scene"),
            ron_str
        );
    }

    fn scene_with_mesh_light_camera() -> Scene {
        let mut scene = Scene::new();
        let mesh = scene.add_entity("mesh", Vec3::new(1.0, 0.0, 0.0), None);
        scene.entities[mesh].components.mesh_filter = Some(crate::core::components::MeshFilter {
            mesh_path: "builtin/cube".into(),
        });
        scene.entities[mesh].components.mesh_renderer =
            Some(crate::core::components::MeshRenderer {
                material_path: "builtin/red".into(),
                cast_shadows: true,
                receive_shadows: true,
            });
        let light = scene.add_entity("light", Vec3::new(0.0, 5.0, 0.0), None);
        scene.entities[light].components.light = Some(crate::core::components::Light {
            kind: crate::core::components::LightKind::Directional,
            color: [1.0, 0.9, 0.8],
            intensity: 2.5,
            range: 10.0,
            cast_shadows: true,
        });
        let cam = scene.add_entity("camera", Vec3::new(0.0, 1.0, 8.0), None);
        scene.entities[cam].components.camera = Some(crate::camera::Camera3D::default());
        scene
    }

    fn count_with<T: bevy_ecs::component::Component>(world: &mut bevy_ecs::world::World) -> usize {
        world.query::<&T>().iter(world).count()
    }

    fn mesh_world() -> bevy_ecs::world::World {
        let mut world = bevy_ecs::world::World::new();
        crate::core::resources::init_core_resources(&mut world);
        world
    }

    #[test]
    fn enter_stop_round_trip_preserves_components() {
        let mut manager = SceneManager::default();
        manager.insert("test", scene_with_mesh_light_camera());
        assert!(manager.activate("test"));
        let mut world = mesh_world();
        manager.spawn_active(&mut world).expect("spawn active");
        assert_eq!(
            count_with::<crate::core::components::MeshFilter>(&mut world),
            1
        );
        assert_eq!(count_with::<crate::core::components::Light>(&mut world), 1);

        let snapshot = manager.active().unwrap().clone();
        assert!(manager.enter_play(&mut world, snapshot));
        assert!(manager.is_playing());
        assert_eq!(
            count_with::<crate::core::components::MeshFilter>(&mut world),
            1,
            "play scene must keep exactly one mesh, no duplicates"
        );
        assert_eq!(count_with::<crate::core::components::Light>(&mut world), 1);
        assert_eq!(count_with::<crate::camera::Camera3D>(&mut world), 1);
        let play_light = world
            .query::<&crate::core::components::Light>()
            .iter(&world)
            .next()
            .unwrap();
        assert_eq!(play_light.intensity, 2.5);
        let play_material = world
            .query::<&crate::core::components::MeshRenderer>()
            .iter(&world)
            .next()
            .unwrap();
        assert_eq!(play_material.material_path, "builtin/red");

        assert!(manager.stop_play(&mut world));
        assert!(!manager.is_playing());
        assert_eq!(
            count_with::<crate::core::components::MeshFilter>(&mut world),
            1
        );
        assert_eq!(count_with::<crate::core::components::Light>(&mut world), 1);
        assert_eq!(count_with::<crate::camera::Camera3D>(&mut world), 1);

        // A second cycle is stable as well (no leaked/duplicated entities).
        let snapshot = manager.active().unwrap().clone();
        assert!(manager.enter_play(&mut world, snapshot));
        assert!(manager.stop_play(&mut world));
        assert_eq!(
            count_with::<crate::core::components::MeshFilter>(&mut world),
            1
        );
        assert_eq!(count_with::<crate::transform::Transform>(&mut world), 3);
    }

    #[test]
    fn enter_play_failure_leaves_world_intact() {
        let mut manager = SceneManager::default();
        manager.insert("test", scene_with_mesh_light_camera());
        assert!(manager.activate("test"));
        let mut world = mesh_world();
        let editor_entity = manager.spawn_active(&mut world).unwrap()[0];

        let mut bad = scene_with_mesh_light_camera();
        bad.entities[1].parent = Some(99);
        assert!(
            !manager.enter_play(&mut world, bad),
            "unspawnable snapshot must be rejected before any despawn"
        );
        assert!(!manager.is_playing());
        assert!(
            world.get::<Transform>(editor_entity).is_some(),
            "editor entity must survive failed enter_play"
        );
        assert_eq!(
            count_with::<crate::core::components::MeshFilter>(&mut world),
            1
        );
    }

    #[test]
    fn spawn_into_failure_rolls_back_partial_spawn() {
        let mut manager = SceneManager::default();
        let scene = scene_with_mesh_light_camera();
        let second_uid = scene.entities[1].uid.unwrap();
        manager.insert("test", scene);
        let mut world = mesh_world();
        let dummy = world.spawn((Transform::default(),)).id();
        {
            let mut registry = world
                .get_resource_mut::<crate::core::resources::PersistentIdRegistry>()
                .unwrap();
            registry.register(second_uid, dummy).unwrap();
        }
        let before = count_with::<Transform>(&mut world);
        assert!(
            manager.spawn_into("test", &mut world).is_none(),
            "conflicting UID must reject the spawn"
        );
        assert_eq!(
            count_with::<Transform>(&mut world),
            before,
            "no partially spawned entities may leak"
        );
    }

    #[test]
    fn stop_play_preserves_snapshot_when_active_missing() {
        let mut manager = SceneManager::default();
        manager.insert("test", scene_with_mesh_light_camera());
        assert!(manager.activate("test"));
        let mut world = mesh_world();
        manager.spawn_active(&mut world).unwrap();
        let snapshot = manager.active().unwrap().clone();
        assert!(manager.enter_play(&mut world, snapshot));
        let play_entity = manager.play_entities[0];

        manager.active = None;
        assert!(!manager.stop_play(&mut world));
        assert!(
            manager.is_playing(),
            "snapshot must be preserved when active is missing"
        );
        assert!(
            world.get::<Transform>(play_entity).is_some(),
            "play entities must survive failed stop"
        );
    }

    #[test]
    fn stop_play_precheck_failure_preserves_snapshot() {
        let mut manager = SceneManager::default();
        manager.insert("test", scene_with_mesh_light_camera());
        assert!(manager.activate("test"));
        let mut world = mesh_world();
        manager.spawn_active(&mut world).unwrap();
        let snapshot = manager.active().unwrap().clone();
        assert!(manager.enter_play(&mut world, snapshot));
        let play_entity = manager.play_entities[0];
        let uid = manager.play_snapshot.as_ref().unwrap().entities[0]
            .uid
            .unwrap();

        // A dummy live entity now owns the snapshot's first UID, so the
        // restored scene can no longer spawn.
        let dummy = world.spawn((Transform::default(),)).id();
        {
            let mut registry = world
                .get_resource_mut::<crate::core::resources::PersistentIdRegistry>()
                .unwrap();
            registry.unregister(uid);
            registry.register(uid, dummy).unwrap();
        }

        assert!(!manager.stop_play(&mut world));
        assert!(manager.is_playing(), "snapshot must survive failed stop");
        assert!(
            world.get::<Transform>(play_entity).is_some(),
            "play entities must survive failed stop"
        );
    }

    #[test]
    fn register_loaded_scene_then_play_uses_it() {
        let mut manager = SceneManager::default();
        let mut world = mesh_world();
        let scene = scene_with_mesh_light_camera();
        // Simulate the editor load path: entities already spawned live.
        let entities: Vec<Entity> = scene
            .entities
            .iter()
            .map(|item| {
                let e = world
                    .spawn((
                        crate::ecs::Name(item.name.clone()),
                        Transform {
                            translation: Vec3::from_array(item.translation),
                            rotation: glam::Quat::from_array(item.rotation),
                            scale: Vec3::from_array(item.scale),
                        },
                    ))
                    .id();
                if let Some(mf) = &item.components.mesh_filter {
                    world.entity_mut(e).insert(mf.clone());
                }
                e
            })
            .collect();

        manager.register_loaded_scene("loaded".into(), scene.clone(), entities.clone());
        assert_eq!(manager.active_entities(), entities.as_slice());
        assert!(manager.active().is_some());

        assert!(manager.enter_play(&mut world, scene));
        assert_eq!(
            count_with::<crate::core::components::MeshFilter>(&mut world),
            1,
            "play must run the registered loaded scene exactly once"
        );
        assert!(manager.stop_play(&mut world));
        assert_eq!(
            count_with::<crate::core::components::MeshFilter>(&mut world),
            1
        );
    }

    // --- RE-005 Phase 4: pbr_validation is read-only ---------------

    #[test]
    fn pbr_validation_scene_file_is_read_only_and_resolves_to_builtins() {
        use crate::renderer::{RefResolution, resolve_ref};

        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("assets/scenes/pbr_validation.ron");
        let bytes_before = std::fs::read(&path).expect("pbr_validation.ron must exist");
        let hash_before = crate::asset_storage::compute_file_hash(&path).expect("hash before");
        let text = String::from_utf8(bytes_before.clone()).expect("scene ron is utf-8");

        let scene = Scene::from_ron(&text).expect("pbr_validation scene must parse");
        assert!(!scene.entities.is_empty());

        let mut world = bevy_ecs::world::World::new();
        world.insert_resource(crate::core::resources::PersistentIdRegistry::default());
        let mut manager = SceneManager::default();
        manager.insert("pbr_validation", scene.clone());
        assert!(manager.activate("pbr_validation"));
        let spawned = manager
            .spawn_active(&mut world)
            .expect("pbr_validation scene must spawn")
            .to_vec();
        assert_eq!(spawned.len(), scene.entities.len());

        // Every mesh/material ref in the shipped scene is a builtin
        // that resolves against an empty registry.
        let empty = crate::asset_database::AssetRegistry::new();
        let mut checked = 0usize;
        for entity in &scene.entities {
            if let Some(mf) = &entity.components.mesh_filter {
                assert_eq!(
                    resolve_ref(&empty, &mf.mesh_path, false),
                    RefResolution::Builtin(
                        mf.mesh_path.strip_prefix("builtin/").unwrap().to_string()
                    ),
                    "mesh ref {} must resolve to Builtin",
                    mf.mesh_path
                );
                checked += 1;
            }
            if let Some(mr) = &entity.components.mesh_renderer {
                assert_eq!(
                    resolve_ref(&empty, &mr.material_path, true),
                    RefResolution::Builtin(
                        mr.material_path
                            .strip_prefix("builtin/")
                            .unwrap()
                            .to_string()
                    ),
                    "material ref {} must resolve to Builtin",
                    mr.material_path
                );
                checked += 1;
            }
        }
        assert!(checked > 0, "scene must contain mesh/material refs");

        let bytes_after = std::fs::read(&path).expect("scene file must still exist");
        let hash_after = crate::asset_storage::compute_file_hash(&path).expect("hash after");
        assert_eq!(
            bytes_after, bytes_before,
            "scene file bytes must be unchanged"
        );
        assert_eq!(hash_after, hash_before, "scene file hash must be unchanged");
    }
}
