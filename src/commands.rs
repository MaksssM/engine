//! # Undo/Redo Command System
//!
//! Provides a Command Pattern implementation for undoable operations in the editor.
//! Each command stores enough information to execute, undo, and redo an action.

use crate::asset_database::{
    AssetId, AssetRegistry, AssetType, CanonicalAssetRef, RootMatch, derive_sub_asset_id,
};
use crate::core::components::{FolderGroup, Locked, MeshRenderer, Visible};
use crate::core::resources::PersistentIdRegistry;
use crate::core::uid::Uid;
use crate::ecs::Name;
use crate::gltf_importer::{MaterialData, MeshData, NodeData, SceneData};
use crate::renderer::RefResolution;
use crate::transform::{Parent, Transform};
use bevy_ecs::entity::Entity;
use bevy_ecs::world::World;
use glam::Vec3;
use std::path::{Path, PathBuf};

/// Maximum number of commands to keep in history by default.
pub const DEFAULT_HISTORY_CAPACITY: usize = 256;

/// Trait for all undoable commands.
///
/// Each command knows how to:
/// - Execute (perform) the action
/// - Undo (reverse) the action
/// - Optionally provide custom redo logic
pub trait Command: Send + Sync {
    /// Human-readable name of the command for UI display.
    fn name(&self) -> &str;

    /// Brief description of what the command does.
    fn description(&self) -> &str {
        ""
    }

    /// Execute the command on the given world.
    fn execute(&mut self, world: &mut World);

    /// Undo the command, restoring the previous state.
    fn undo(&mut self, world: &mut World);

    /// Redo the command. Defaults to re-executing.
    fn redo(&mut self, world: &mut World) {
        self.execute(world);
    }

    /// Downcast to Any for accessing command-specific data.
    fn as_any(&self) -> &dyn std::any::Any;
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

/// Centralized history manager for undo/redo operations.
///
/// Uses two separate stacks:
/// - **Undo Stack**: contains executed commands that can be undone
/// - **Redo Stack**: contains commands that were undone and can be redone
pub struct HistoryManager {
    /// Stack of executed commands that can be undone (LIFO).
    undo_stack: Vec<Box<dyn Command>>,
    /// Stack of undone commands that can be redone (LIFO).
    redo_stack: Vec<Box<dyn Command>>,
    /// Maximum number of commands to keep in each stack.
    capacity: usize,
}

impl Default for HistoryManager {
    fn default() -> Self {
        Self::new(DEFAULT_HISTORY_CAPACITY)
    }
}

impl HistoryManager {
    /// Create a new HistoryManager with the specified capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            undo_stack: Vec::with_capacity(capacity),
            redo_stack: Vec::new(),
            capacity,
        }
    }

    /// Push a new command to the history.
    /// This executes the command and clears the redo stack.
    pub fn push(&mut self, mut command: Box<dyn Command>, world: &mut World) {
        command.execute(world);

        self.undo_stack.push(command);

        // Clear redo stack when a new command is executed
        self.redo_stack.clear();

        // Trim if exceeding capacity
        if self.undo_stack.len() > self.capacity {
            self.undo_stack.remove(0);
        }
    }

    /// Undo the last command.
    /// Returns the name of the undone command, or None if nothing to undo.
    pub fn undo(&mut self, world: &mut World) -> Option<String> {
        let mut command = self.undo_stack.pop()?;
        let name = command.name().to_string();
        command.undo(world);
        self.redo_stack.push(command);
        Some(name)
    }

    /// Redo the last undone command.
    /// Returns the name of the redone command, or None if nothing to redo.
    pub fn redo(&mut self, world: &mut World) -> Option<String> {
        let mut command = self.redo_stack.pop()?;
        let name = command.name().to_string();
        command.redo(world);
        self.undo_stack.push(command);
        if self.undo_stack.len() > self.capacity {
            self.undo_stack.remove(0);
        }
        Some(name)
    }

    /// Check if undo is available.
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Check if redo is available.
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Clear all history.
    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }

    /// Get the name of the next command that would be undone.
    pub fn next_undo_name(&self) -> Option<&str> {
        self.undo_stack.last().map(|c| c.name())
    }

    /// Get the name of the next command that would be redone.
    pub fn next_redo_name(&self) -> Option<&str> {
        self.redo_stack.last().map(|c| c.name())
    }

    /// Set a new capacity (truncates if new capacity is smaller).
    pub fn set_capacity(&mut self, new_capacity: usize) {
        self.capacity = new_capacity;
        while self.undo_stack.len() > self.capacity {
            self.undo_stack.remove(0);
        }
    }

    /// Get the current capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Get the number of commands in the undo stack.
    pub fn undo_count(&self) -> usize {
        self.undo_stack.len()
    }

    /// Get the number of commands in the redo stack.
    pub fn redo_count(&self) -> usize {
        self.redo_stack.len()
    }

    /// Get the name of the next command that would be undone.
    pub fn undo_name(&self) -> Option<&str> {
        self.next_undo_name()
    }

    /// Get the name of the next command that would be redone.
    pub fn redo_name(&self) -> Option<&str> {
        self.next_redo_name()
    }

    /// Get a reference to the undo stack for UI display.
    pub fn undo_stack(&self) -> &Vec<Box<dyn Command>> {
        &self.undo_stack
    }

    /// Get a reference to the redo stack for UI display.
    pub fn redo_stack(&self) -> &Vec<Box<dyn Command>> {
        &self.redo_stack
    }

    pub fn last_undo_command(&self) -> Option<&dyn Command> {
        self.undo_stack.last().map(|command| command.as_ref())
    }
}

// ============================================================================
// Helper functions
// ============================================================================

/// Check if an entity exists in the world.
fn entity_exists(world: &World, entity: Entity) -> bool {
    world.get::<Transform>(entity).is_some() || world.get::<crate::ecs::Name>(entity).is_some()
}

/// Check if an entity exists and has a Transform component.
fn entity_has_transform(world: &World, entity: Entity) -> bool {
    world.get::<Transform>(entity).is_some()
}

/// Check if an entity has a Name component.
fn entity_has_name(world: &World, entity: Entity) -> bool {
    world.get::<crate::ecs::Name>(entity).is_some()
}

/// Command to set an entity's transform.
pub struct SetTransformCommand {
    entity: Entity,
    old_transform: Transform,
    new_transform: Transform,
}

impl SetTransformCommand {
    pub fn new(world: &World, entity: Entity, new_transform: Transform) -> Option<Self> {
        let old_transform = world.get::<Transform>(entity).copied()?;
        if old_transform == new_transform {
            return None;
        }
        Some(Self {
            entity,
            old_transform,
            new_transform,
        })
    }

    /// Build a command from an already-known before/after pair.
    ///
    /// Used by gestures (such as a gizmo drag) that mutate the transform in
    /// place and only know the starting value afterwards.
    pub fn from_pair(
        entity: Entity,
        old_transform: Transform,
        new_transform: Transform,
    ) -> Option<Self> {
        if old_transform == new_transform {
            return None;
        }
        Some(Self {
            entity,
            old_transform,
            new_transform,
        })
    }
}

impl Command for SetTransformCommand {
    fn name(&self) -> &str {
        "Set Transform"
    }

    fn execute(&mut self, world: &mut World) {
        if let Some(mut t) = world.get_mut::<Transform>(self.entity) {
            *t = self.new_transform;
        }
    }

    fn undo(&mut self, world: &mut World) {
        if let Some(mut t) = world.get_mut::<Transform>(self.entity) {
            *t = self.old_transform;
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Command to spawn a new entity with specified components.
pub struct SpawnEntityCommand {
    entity: Option<Entity>,
    uid: Option<Uid>,
    name: Option<String>,
    transform: Option<Transform>,
    visible: bool,
    locked: bool,
    group: Option<String>,
    parent: Option<Entity>,
    components: crate::scene::SerializedComponents,
    executed: bool,
}

impl SpawnEntityCommand {
    /// Create a new spawn command with all necessary data
    pub fn new(
        name: impl Into<String>,
        transform: Transform,
        parent: Option<Entity>,
        components: crate::scene::SerializedComponents,
        visible: bool,
        locked: bool,
        group: Option<String>,
    ) -> Self {
        Self {
            entity: None,
            uid: Some(Uid::new()),
            name: Some(name.into()),
            transform: Some(transform),
            visible,
            locked,
            group,
            parent,
            components,
            executed: false,
        }
    }

    /// Simple constructor for backwards compatibility
    pub fn simple<F>(_components: F) -> Self
    where
        F: FnOnce(&mut World) -> Entity + Send + Sync + 'static,
    {
        Self {
            entity: None,
            uid: None,
            name: None,
            transform: None,
            visible: true,
            locked: false,
            group: None,
            parent: None,
            components: crate::scene::SerializedComponents::default(),
            executed: false,
        }
    }

    /// Get the spawned entity after execution
    pub fn entity(&self) -> Option<Entity> {
        self.entity
    }
}

impl Command for SpawnEntityCommand {
    fn name(&self) -> &str {
        "Spawn Entity"
    }

    fn description(&self) -> &str {
        "Create a new entity in the scene"
    }

    fn execute(&mut self, world: &mut World) {
        if self.executed {
            return;
        }

        let mut cmd = world.spawn_empty();
        cmd.insert(Transform::default());

        if let Some(uid) = self.uid {
            cmd.insert(uid);
        }

        if let Some(name) = &self.name {
            cmd.insert(Name(name.clone()));
        }
        if let Some(t) = self.transform {
            cmd.insert(t);
        }
        if self.visible {
            cmd.insert(Visible(true));
        } else {
            cmd.insert(Visible(false));
        }
        if self.locked {
            cmd.insert(Locked(true));
        } else {
            cmd.insert(Locked(false));
        }
        if let Some(group) = &self.group {
            cmd.insert(FolderGroup(group.clone()));
        }

        // Restore components
        if let Some(mesh_filter) = &self.components.mesh_filter {
            cmd.insert(mesh_filter.clone());
        }
        if let Some(mesh_renderer) = &self.components.mesh_renderer {
            cmd.insert(mesh_renderer.clone());
        }
        if let Some(camera) = self.components.camera {
            cmd.insert(camera);
        }
        if let Some(light) = self.components.light {
            cmd.insert(light);
        }

        let new_entity = cmd.id();

        // Set parent
        if let Some(parent) = self.parent {
            world.entity_mut(new_entity).insert(Parent(parent));
        }

        // Register in PersistentIdRegistry
        if let Some(uid) = self.uid {
            if let Some(mut registry) = world.get_resource_mut::<PersistentIdRegistry>() {
                if registry.register(uid, new_entity).is_err() {
                    drop(registry);
                    let _ = world.despawn(new_entity);
                    return;
                }
            }
        }

        self.entity = Some(new_entity);
        self.executed = true;
    }

    fn undo(&mut self, world: &mut World) {
        if !self.executed {
            return;
        }
        if let Some(entity) = self.entity {
            if let Some(uid) = self.uid {
                if let Some(mut registry) = world.get_resource_mut::<PersistentIdRegistry>() {
                    registry.unregister(uid);
                }
            }
            world.despawn(entity);
            self.entity = None;
        }
        self.executed = false;
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

// ============================================================================
// Spawn Model Hierarchy Command
// ============================================================================

/// Node description for spawning a multi-entity model hierarchy
#[derive(Clone, Debug)]
pub struct ModelNodeDesc {
    pub name: String,
    pub uid: Uid,
    pub transform: Transform,
    pub parent_index: Option<usize>,
    pub external_parent: Option<Entity>,
    pub visible: bool,
    pub locked: bool,
    pub group: Option<String>,
    pub components: crate::scene::SerializedComponents,
}

/// Command to spawn an imported model's entity hierarchy as a single undoable action.
pub struct SpawnModelHierarchyCommand {
    name: String,
    nodes: Vec<ModelNodeDesc>,
    spawned_entities: Vec<Entity>,
    executed: bool,
}

impl SpawnModelHierarchyCommand {
    pub fn new(model_name: impl Into<String>, nodes: Vec<ModelNodeDesc>) -> Self {
        Self {
            name: format!("Spawn Model '{}'", model_name.into()),
            nodes,
            spawned_entities: Vec::new(),
            executed: false,
        }
    }

    pub fn spawned_entities(&self) -> &[Entity] {
        &self.spawned_entities
    }
}

impl Command for SpawnModelHierarchyCommand {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        "Spawn imported model hierarchy into the scene"
    }

    fn execute(&mut self, world: &mut World) {
        if self.executed {
            return;
        }

        self.spawned_entities.clear();
        let mut new_entities = Vec::with_capacity(self.nodes.len());

        for node in &self.nodes {
            let uid = node.uid;
            let mut cmd = world.spawn_empty();
            cmd.insert((
                Name(node.name.clone()),
                uid,
                node.transform,
                Visible(node.visible),
                Locked(node.locked),
            ));
            if let Some(group) = &node.group {
                cmd.insert(FolderGroup(group.clone()));
            }

            if let Some(parent) = node.external_parent {
                cmd.insert(Parent(parent));
            }

            if let Some(mf) = &node.components.mesh_filter {
                cmd.insert(mf.clone());
            }
            if let Some(mr) = &node.components.mesh_renderer {
                cmd.insert(mr.clone());
            }
            if let Some(cam) = node.components.camera {
                cmd.insert(cam);
            }
            if let Some(light) = node.components.light {
                cmd.insert(light);
            }

            let entity = cmd.id();
            if let Some(mut registry) = world.get_resource_mut::<PersistentIdRegistry>() {
                if registry.register(uid, entity).is_err() {
                    drop(registry);
                    world.despawn(entity);
                    for spawned in new_entities.drain(..).rev() {
                        if let Some(old_uid) = world.get::<Uid>(spawned).copied()
                            && let Some(mut registry) =
                                world.get_resource_mut::<PersistentIdRegistry>()
                        {
                            registry.unregister(old_uid);
                        }
                        let _ = world.despawn(spawned);
                    }
                    return;
                }
            }
            new_entities.push(entity);
        }

        // Hook up parent-child relationships
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some(parent_idx) = node.parent_index {
                if parent_idx < new_entities.len() {
                    let parent_entity = new_entities[parent_idx];
                    world
                        .entity_mut(new_entities[i])
                        .insert(Parent(parent_entity));
                }
            }
        }

        self.spawned_entities = new_entities;
        self.executed = true;
    }

    fn undo(&mut self, world: &mut World) {
        if !self.executed {
            return;
        }

        // Despawn in reverse order (children before parents)
        for (i, &entity) in self.spawned_entities.iter().enumerate().rev() {
            if let Some(mut registry) = world.get_resource_mut::<PersistentIdRegistry>() {
                let uid = self.nodes[i].uid;
                registry.unregister(uid);
            }
            world.despawn(entity);
        }

        self.spawned_entities.clear();
        self.executed = false;
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Source path relative to `root` when it lives under it (lexical,
/// component-wise `strip_prefix`, handling Windows `\\?\` verbatim
/// prefix mismatches), verbatim otherwise. Registry sources and
/// spawned canonical refs agree after normalization through this
/// helper; the resolver's suffix/canonicalize tiers still match
/// absolute registrations.
pub(crate) fn project_relative_path_with_root(path: &Path, root: &Path) -> PathBuf {
    if let Ok(rel) = path.strip_prefix(root) {
        return rel.to_path_buf();
    }
    let p_stripped = crate::asset_storage::strip_windows_verbatim_prefix(path);
    let r_stripped = crate::asset_storage::strip_windows_verbatim_prefix(root);
    p_stripped
        .strip_prefix(&r_stripped)
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|_| path.to_path_buf())
}

/// Legacy test-only wrapper: relativize against the current directory.
/// Production code MUST use [`project_relative_path_with_root`] or
/// [`crate::project_paths::ProjectPaths::project_relative`].
#[cfg(test)]
pub(crate) fn project_relative_path(path: &Path) -> PathBuf {
    match std::env::current_dir() {
        Ok(cwd) => project_relative_path_with_root(path, &cwd),
        Err(_) => path.to_path_buf(),
    }
}

/// Result of building a model hierarchy: the node descriptions in
/// spawn order (synthetic root first) plus non-fatal diagnostics
/// collected while probing the registry/model.
pub struct HierarchyBuild {
    pub nodes: Vec<ModelNodeDesc>,
    pub diagnostics: Vec<String>,
}

/// Local transform for a glTF node payload: a stored matrix is
/// decomposed, otherwise the TRS fields are taken verbatim. Used by
/// the registry hierarchy builder (`build_hierarchy_from_registry`,
/// via `build_hierarchy_core`) — its only caller.
fn node_transform(data: &NodeData) -> Transform {
    if data.transform.matrix.is_some() {
        let (scale, rotation, translation) =
            data.transform.to_matrix().to_scale_rotation_translation();
        Transform {
            translation,
            rotation,
            scale,
        }
    } else {
        Transform {
            translation: Vec3::from(data.transform.translation),
            rotation: glam::Quat::from_xyzw(
                data.transform.rotation[0],
                data.transform.rotation[1],
                data.transform.rotation[2],
                data.transform.rotation[3],
            ),
            scale: Vec3::from(data.transform.scale),
        }
    }
}

/// Counts of Mesh/Material/Scene assets among a root's registered
/// dependencies. Used only to bound canonical-ref probes.
fn root_dependency_counts(registry: &AssetRegistry, root_id: AssetId) -> (usize, usize, usize) {
    let mut meshes = 0usize;
    let mut materials = 0usize;
    let mut scenes = 0usize;
    for dep in registry.get_dependencies(root_id) {
        match registry.get(dep).map(|m| m.asset_type) {
            Some(AssetType::Mesh) => meshes += 1,
            Some(AssetType::Material) => materials += 1,
            Some(AssetType::Scene) => scenes += 1,
            _ => {}
        }
    }
    (meshes, materials, scenes)
}

/// Inverse-probe a primitive mesh asset id under `root`: scan
/// `m in 0..max(64, 4 * mesh_count)`, `p in 0..64` for the derived id
/// matching `mesh_id`. Returns the canonical ref string on a hit.
fn probe_mesh_ref(
    root_id: AssetId,
    source: &str,
    mesh_id: AssetId,
    mesh_count_root: usize,
) -> Option<String> {
    let bound = (mesh_count_root as u32).saturating_mul(4).max(64);
    for m in 0..bound {
        for p in 0..64u32 {
            if derive_sub_asset_id(root_id, "mesh", m, Some(p)) == mesh_id {
                return Some(CanonicalAssetRef::mesh_ref(source, m, p));
            }
        }
    }
    None
}

/// Inverse-probe a material asset id under `root`: scan
/// `i in 0..=material_count_root` (inclusive: the synthesized default
/// material lives at the authored count, which is `<= count` when the
/// default itself is registered). With no dependency count to bound
/// the scan, fall back to `0..=64`.
fn probe_material_ref(
    root_id: AssetId,
    source: &str,
    material_id: AssetId,
    material_count_root: usize,
) -> Option<String> {
    let bound = if material_count_root == 0 {
        64u32
    } else {
        material_count_root as u32
    };
    for i in 0..=bound {
        if derive_sub_asset_id(root_id, "material", i, None) == material_id {
            return Some(CanonicalAssetRef::material_ref(source, i));
        }
    }
    None
}

/// Canonical scene ref for a registered mesh/material asset anchored
/// to `project_paths`, found by inverse-probing derived ids under the
/// asset's model root (located via root-aware source matching).
/// `None` when the asset has no root or no derived index under it —
/// callers must not invent a ref.
pub(crate) fn canonical_ref_for_asset_in_project(
    registry: &AssetRegistry,
    asset_id: AssetId,
    want_material: bool,
    project_paths: &crate::project_paths::ProjectPaths,
) -> Option<String> {
    canonical_ref_for_asset_impl(
        registry,
        asset_id,
        want_material,
        Some(&project_paths.project_root),
    )
}

/// Legacy test-only wrapper without explicit project root.
#[cfg(test)]
pub(crate) fn canonical_ref_for_asset(
    registry: &AssetRegistry,
    asset_id: AssetId,
    want_material: bool,
) -> Option<String> {
    canonical_ref_for_asset_impl(registry, asset_id, want_material, None)
}

fn canonical_ref_for_asset_impl(
    registry: &AssetRegistry,
    asset_id: AssetId,
    want_material: bool,
    project_root: Option<&Path>,
) -> Option<String> {
    let meta = registry.get(asset_id)?;
    let expected = if want_material {
        AssetType::Material
    } else {
        AssetType::Mesh
    };
    if meta.asset_type != expected {
        return None;
    }
    // The asset's own stored source must identify exactly one root;
    // an ambiguous suffix match must not invent a canonical ref under
    // a guessed root's index space.
    let root_id = match crate::asset_database::match_model_roots_at(
        project_root,
        registry,
        &meta.source_path,
    ) {
        RootMatch::Unique(root) => root,
        RootMatch::Ambiguous(_) | RootMatch::None => return None,
    };
    let root_meta = registry.get(root_id)?;
    let source = match project_root {
        Some(root) => project_relative_path_with_root(&root_meta.source_path, root),
        None => {
            #[cfg(test)]
            {
                project_relative_path(&root_meta.source_path)
            }
            #[cfg(not(test))]
            {
                root_meta.source_path.clone()
            }
        }
    }
    .to_string_lossy()
    .into_owned();
    let (mesh_count, material_count, _) = root_dependency_counts(registry, root_id);
    if want_material {
        probe_material_ref(root_id, &source, asset_id, material_count)
    } else {
        probe_mesh_ref(root_id, &source, asset_id, mesh_count)
    }
}

struct HierarchyLeaf {
    name: String,
    mesh_ref: String,
    material_ref: String,
}

/// Hierarchy walk used by `build_hierarchy_from_registry` (its only
/// caller): synthetic root first, then per scene root node a node
/// entity followed by its primitive leaves and then its children
/// (depth-first). `resolve_leaf` returning `Err` aborts the build
/// (never emit a wrong mesh ref); `Ok(None)` would skip a leaf, which
/// the sole caller never does.
/// Cycle guard is stack-based with occurrence semantics: a node id
/// already on the current ancestor stack skips its subtree, but the
/// same node reached through a sibling subtree is emitted again.
fn build_hierarchy_core<FNode, FLeaf>(
    root_name: String,
    root_nodes: Vec<AssetId>,
    get_node: FNode,
    mut resolve_leaf: FLeaf,
    mut diagnostics: Vec<String>,
) -> Result<HierarchyBuild, String>
where
    FNode: Fn(AssetId) -> Option<NodeData>,
    FLeaf: FnMut(AssetId, &mut Vec<String>) -> Result<Option<HierarchyLeaf>, String>,
{
    fn visit<FNode, FLeaf>(
        node_id: AssetId,
        parent_idx: usize,
        get_node: &FNode,
        resolve_leaf: &mut FLeaf,
        nodes: &mut Vec<ModelNodeDesc>,
        diagnostics: &mut Vec<String>,
        stack: &mut Vec<AssetId>,
    ) -> Result<(), String>
    where
        FNode: Fn(AssetId) -> Option<NodeData>,
        FLeaf: FnMut(AssetId, &mut Vec<String>) -> Result<Option<HierarchyLeaf>, String>,
    {
        if stack.contains(&node_id) {
            diagnostics.push(format!("cycle detected at node {node_id}; subtree skipped"));
            return Ok(());
        }
        let data = get_node(node_id).ok_or_else(|| format!("node {node_id} has no payload"))?;
        let current_idx = nodes.len();
        nodes.push(ModelNodeDesc {
            name: if data.name.is_empty() {
                "Node".to_string()
            } else {
                data.name.clone()
            },
            uid: Uid::new(),
            transform: node_transform(&data),
            parent_index: Some(parent_idx),
            external_parent: None,
            visible: true,
            locked: false,
            group: None,
            components: crate::scene::SerializedComponents::default(),
        });

        let leaf_ids: Vec<AssetId> = if !data.meshes.is_empty() {
            data.meshes.clone()
        } else {
            data.mesh.into_iter().collect()
        };
        for leaf_id in leaf_ids {
            if let Some(leaf) = resolve_leaf(leaf_id, diagnostics)? {
                nodes.push(ModelNodeDesc {
                    name: leaf.name,
                    uid: Uid::new(),
                    transform: Transform::default(),
                    parent_index: Some(current_idx),
                    external_parent: None,
                    visible: true,
                    locked: false,
                    group: None,
                    components: crate::scene::SerializedComponents {
                        mesh_filter: Some(crate::core::components::MeshFilter {
                            mesh_path: leaf.mesh_ref,
                        }),
                        mesh_renderer: Some(crate::core::components::MeshRenderer {
                            material_path: leaf.material_ref,
                            cast_shadows: true,
                            receive_shadows: true,
                        }),
                        ..Default::default()
                    },
                });
            }
        }

        stack.push(node_id);
        for child in &data.children {
            visit(
                *child,
                current_idx,
                get_node,
                resolve_leaf,
                nodes,
                diagnostics,
                stack,
            )?;
        }
        stack.pop();
        Ok(())
    }

    let mut nodes = vec![ModelNodeDesc {
        name: root_name,
        uid: Uid::new(),
        transform: Transform::default(),
        parent_index: None,
        external_parent: None,
        visible: true,
        locked: false,
        group: None,
        components: crate::scene::SerializedComponents::default(),
    }];
    let mut stack: Vec<AssetId> = Vec::new();
    for root_node in &root_nodes {
        visit(
            *root_node,
            0,
            &get_node,
            &mut resolve_leaf,
            &mut nodes,
            &mut diagnostics,
            &mut stack,
        )?;
    }
    Ok(HierarchyBuild { nodes, diagnostics })
}

/// Build the spawn hierarchy for an imported model purely from the
/// asset registry (no glTF re-parse): the default scene's node tree
/// (see scene selection below) with one leaf entity per primitive
/// carrying canonical mesh/material refs proven by inverse-probing
/// derived ids under the model root.
/// A mesh asset that cannot be probed aborts the build with `Err`
/// rather than emitting a wrong ref; a material that cannot be
/// probed degrades to an empty ref plus a diagnostic.
/// Build a model hierarchy anchored to `project_paths` (never reads CWD).
pub fn build_hierarchy_from_registry_in_project(
    registry: &AssetRegistry,
    root_id: AssetId,
    project_paths: &crate::project_paths::ProjectPaths,
) -> Result<HierarchyBuild, String> {
    build_hierarchy_from_registry_impl(registry, root_id, Some(&project_paths.project_root))
}

/// Legacy test-only wrapper without explicit project root.
#[cfg(test)]
pub fn build_hierarchy_from_registry(
    registry: &AssetRegistry,
    root_id: AssetId,
) -> Result<HierarchyBuild, String> {
    build_hierarchy_from_registry_impl(registry, root_id, None)
}

fn build_hierarchy_from_registry_impl(
    registry: &AssetRegistry,
    root_id: AssetId,
    project_root: Option<&Path>,
) -> Result<HierarchyBuild, String> {
    let root_meta = registry
        .get(root_id)
        .ok_or_else(|| format!("model root {root_id} not found in registry"))?;
    if root_meta.asset_type != AssetType::Model {
        return Err(format!(
            "asset {root_id} is not a Model root (got {:?})",
            root_meta.asset_type
        ));
    }
    let root_source = root_meta.source_path.clone();
    let root_name = root_meta.name.clone();
    let source = match project_root {
        Some(root) => project_relative_path_with_root(&root_source, root),
        None => {
            #[cfg(test)]
            {
                project_relative_path(&root_source)
            }
            #[cfg(not(test))]
            {
                root_source.clone()
            }
        }
    }
    .to_string_lossy()
    .into_owned();
    let (mesh_count, material_count, _) = root_dependency_counts(registry, root_id);

    // Scenes are minted sequentially (0..n-1) by the importer; probe
    // while present (bounded), stopping at the first missing index,
    // collecting each probed scene's payload in index order.
    let mut probed_scenes: Vec<(u32, SceneData)> = Vec::new();
    for i in 0..64u32 {
        let scene_id = derive_sub_asset_id(root_id, "scene", i, None);
        if !registry.contains(scene_id) {
            break;
        }
        let scene_data = registry
            .get_data::<SceneData>(scene_id)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "scene {i} payload missing for model root {root_id} (import incomplete or pending)"
                )
            })?;
        probed_scenes.push((i, scene_data));
    }

    // Scene selection: the first scene marked default wins; with no
    // marked scene the lowest-index scene is used (without claiming
    // it is the document default).
    let mut diagnostics = Vec::new();
    let scene_data = match probed_scenes.iter().position(|(_, data)| data.is_default) {
        Some(pos) => {
            let index = probed_scenes[pos].0;
            if probed_scenes
                .iter()
                .filter(|(_, data)| data.is_default)
                .count()
                > 1
            {
                diagnostics.push(format!(
                    "multiple scenes marked default; using scene {index}"
                ));
            }
            probed_scenes[pos].1.clone()
        }
        None => match probed_scenes.into_iter().next() {
            Some((index, data)) => {
                diagnostics.push(format!(
                    "document has no default scene; using first scene (index {index})"
                ));
                data
            }
            None => {
                return Err(format!(
                    "scene 0 payload missing for model root {root_id} (import incomplete or pending)"
                ));
            }
        },
    };

    // Synthesized default material (lowest id among the root's
    // materials named `default_material`), for material-less meshes.
    let default_material_id: Option<AssetId> = {
        let mut candidates: Vec<AssetId> = registry
            .get_dependencies(root_id)
            .into_iter()
            .filter(|id| {
                registry
                    .get(*id)
                    .is_some_and(|m| m.asset_type == AssetType::Material)
                    && (registry
                        .get(*id)
                        .is_some_and(|m| m.name == "default_material")
                        || registry
                            .get_data::<MaterialData>(*id)
                            .is_some_and(|d| d.name == "default_material"))
            })
            .collect();
        candidates.sort_by_key(|id| id.0.as_u128());
        candidates.into_iter().next()
    };

    let synthetic_root_name = root_source
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or(root_name);

    build_hierarchy_core(
        synthetic_root_name,
        scene_data.root_nodes,
        |id| registry.get_data::<NodeData>(id).cloned(),
        |mesh_id, diagnostics| {
            let mesh_data = registry
                .get_data::<MeshData>(mesh_id)
                .ok_or_else(|| format!("mesh {mesh_id} has no payload in registry"))?;
            let mesh_ref = probe_mesh_ref(root_id, &source, mesh_id, mesh_count).ok_or_else(|| {
                format!(
                    "mesh asset {mesh_id} could not be probed under model root {root_id}; refusing to emit a wrong mesh ref"
                )
            })?;
            let material_ref = match mesh_data.material {
                Some(material_id) => {
                    match probe_material_ref(root_id, &source, material_id, material_count) {
                        Some(reference) => reference,
                        None => {
                            diagnostics.push(format!(
                                "material probe failed for mesh {mesh_id}: material {material_id} not found under model root {root_id}; using empty material ref"
                            ));
                            String::new()
                        }
                    }
                }
                None => match default_material_id {
                    Some(default_id) => {
                        match probe_material_ref(root_id, &source, default_id, material_count) {
                            Some(reference) => reference,
                            None => {
                                diagnostics.push(format!(
                                    "material probe failed for mesh {mesh_id}: default material {default_id} not found under model root {root_id}; using empty material ref"
                                ));
                                String::new()
                            }
                        }
                    }
                    None => {
                        diagnostics.push(format!(
                            "material probe failed for mesh {mesh_id}: no default_material found under model root {root_id}; using empty material ref"
                        ));
                        String::new()
                    }
                },
            };
            Ok(Some(HierarchyLeaf {
                name: mesh_data.name.clone(),
                mesh_ref,
                material_ref,
            }))
        },
        diagnostics,
    )
}

/// Command to change a [`MeshRenderer`]'s material ref, preserving
/// the whole component (cast/receive shadows) across undo/redo.
pub struct SetMeshRendererMaterialCommand {
    entity: Entity,
    old: MeshRenderer,
    new: MeshRenderer,
}

impl SetMeshRendererMaterialCommand {
    /// `None` when the entity has no `MeshRenderer` or the new path
    /// equals the current one.
    pub fn new(world: &World, entity: Entity, new_path: impl Into<String>) -> Option<Self> {
        let old = world.get::<MeshRenderer>(entity)?.clone();
        let new_path = new_path.into();
        if old.material_path == new_path {
            return None;
        }
        let new = MeshRenderer {
            material_path: new_path,
            ..old.clone()
        };
        Some(Self { entity, old, new })
    }
}

impl Command for SetMeshRendererMaterialCommand {
    fn name(&self) -> &str {
        "Set MeshRenderer Material"
    }

    fn execute(&mut self, world: &mut World) {
        if let Some(mut renderer) = world.get_mut::<MeshRenderer>(self.entity) {
            *renderer = self.new.clone();
        }
    }

    fn undo(&mut self, world: &mut World) {
        if let Some(mut renderer) = world.get_mut::<MeshRenderer>(self.entity) {
            *renderer = self.old.clone();
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Materials assignable in the inspector, anchored to `project_paths`
/// (never reads CWD).
pub(crate) fn list_assignable_materials_in_project(
    registry: &AssetRegistry,
    project_paths: &crate::project_paths::ProjectPaths,
) -> Vec<(String, String)> {
    list_assignable_materials_impl(registry, Some(&project_paths.project_root))
}

/// Legacy test-only wrapper without explicit project root.
#[cfg(test)]
pub(crate) fn list_assignable_materials(registry: &AssetRegistry) -> Vec<(String, String)> {
    list_assignable_materials_impl(registry, None)
}

fn list_assignable_materials_impl(
    registry: &AssetRegistry,
    project_root: Option<&Path>,
) -> Vec<(String, String)> {
    let mut imported: Vec<(String, u128, String)> = Vec::new();
    for id in registry.get_by_type(AssetType::Material) {
        let Some(meta) = registry.get(id) else {
            continue;
        };
        let label = registry
            .get_data::<MaterialData>(id)
            .map(|d| d.name.clone())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| meta.name.clone());
        let Some(reference) = canonical_ref_for_asset_impl(registry, id, true, project_root) else {
            continue;
        };
        imported.push((label, id.0.as_u128(), reference));
    }
    imported.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut out: Vec<(String, String)> = imported
        .into_iter()
        .map(|(label, _, r)| (label, r))
        .collect();
    for name in crate::renderer::BUILTIN_MATERIAL_NAMES {
        out.push((name.to_string(), format!("builtin/{name}")));
    }
    out
}

/// The canonical material ref a mesh was imported with, anchored to
/// `project_paths` (never reads CWD).
pub(crate) fn imported_material_ref_for_mesh_in_project(
    registry: &AssetRegistry,
    mesh_ref: &str,
    project_paths: &crate::project_paths::ProjectPaths,
) -> Option<String> {
    imported_material_ref_for_mesh_impl(registry, mesh_ref, Some(&project_paths.project_root))
}

/// Legacy test-only wrapper without explicit project root.
#[cfg(test)]
pub(crate) fn imported_material_ref_for_mesh(
    registry: &AssetRegistry,
    mesh_ref: &str,
) -> Option<String> {
    imported_material_ref_for_mesh_impl(registry, mesh_ref, None)
}

fn imported_material_ref_for_mesh_impl(
    registry: &AssetRegistry,
    mesh_ref: &str,
    project_root: Option<&Path>,
) -> Option<String> {
    match crate::renderer::resolve_ref_at(registry, mesh_ref, false, project_root) {
        RefResolution::Resolved { id, .. } => {
            let material_id = registry.get_data::<MeshData>(id)?.material?;
            canonical_ref_for_asset_impl(registry, material_id, true, project_root)
        }
        _ => None,
    }
}

/// Command to despawn an entity.
pub struct DespawnEntityCommand {
    entity: Entity,
    // Store enough to recreate the entity
    uid: Option<Uid>,
    name: Option<String>,
    transform: Option<Transform>,
    parent: Option<Entity>,
    children: Vec<Entity>,
    visible: bool,
    locked: bool,
    group: Option<String>,
    // Serialized components
    components: crate::scene::SerializedComponents,
}

impl DespawnEntityCommand {
    pub fn new(world: &mut World, entity: Entity) -> Option<Self> {
        let name = world.get::<Name>(entity).map(|n| n.0.clone());
        let transform = world.get::<Transform>(entity).copied();
        let uid = world.get::<Uid>(entity).copied();
        let parent = world.get::<Parent>(entity).map(|p| p.0);
        let visible = world.get::<Visible>(entity).map(|v| v.0).unwrap_or(true);
        let locked = world.get::<Locked>(entity).map(|l| l.0).unwrap_or(false);
        let group = world.get::<FolderGroup>(entity).map(|g| g.0.clone());

        // Collect children
        let children: Vec<Entity> = world
            .query::<(Entity, &Parent)>()
            .iter(world)
            .filter_map(|(child, child_parent)| (child_parent.0 == entity).then_some(child))
            .collect();

        // Serialize components using scene serialization
        let mut components = crate::scene::SerializedComponents::default();
        if let Some(mesh_filter) = world.get::<crate::core::components::MeshFilter>(entity) {
            components.mesh_filter = Some(mesh_filter.clone());
        }
        if let Some(mesh_renderer) = world.get::<crate::core::components::MeshRenderer>(entity) {
            components.mesh_renderer = Some(mesh_renderer.clone());
        }
        if let Some(camera) = world.get::<crate::camera::Camera3D>(entity) {
            components.camera = Some(*camera);
        }
        if let Some(light) = world.get::<crate::core::components::Light>(entity) {
            components.light = Some(*light);
        }

        Some(Self {
            entity,
            uid,
            name,
            transform,
            parent,
            children,
            visible,
            locked,
            group,
            components,
        })
    }
}

impl Command for DespawnEntityCommand {
    fn name(&self) -> &str {
        "Despawn Entity"
    }

    fn description(&self) -> &str {
        "Delete an entity and all its children from the scene"
    }

    fn execute(&mut self, world: &mut World) {
        // Despawn children first
        for child in &self.children {
            world.despawn(*child);
        }
        world.despawn(self.entity);
    }

    fn undo(&mut self, world: &mut World) {
        // Recreate the entity with the same UID
        let mut cmd = world.spawn_empty();
        cmd.insert(Transform::default());

        if let Some(uid) = self.uid {
            cmd.insert(uid);
        }

        if let Some(name) = &self.name {
            cmd.insert(Name(name.clone()));
        }
        if let Some(t) = self.transform {
            cmd.insert(t);
        }
        if self.visible {
            cmd.insert(Visible(true));
        } else {
            cmd.insert(Visible(false));
        }
        if self.locked {
            cmd.insert(Locked(true));
        } else {
            cmd.insert(Locked(false));
        }
        if let Some(group) = &self.group {
            cmd.insert(FolderGroup(group.clone()));
        }

        // Restore components
        if let Some(mesh_filter) = &self.components.mesh_filter {
            cmd.insert(mesh_filter.clone());
        }
        if let Some(mesh_renderer) = &self.components.mesh_renderer {
            cmd.insert(mesh_renderer.clone());
        }
        if let Some(camera) = self.components.camera {
            cmd.insert(camera);
        }
        if let Some(light) = self.components.light {
            cmd.insert(light);
        }

        let new_entity = cmd.id();

        // Register in PersistentIdRegistry
        if let Some(uid) = self.uid {
            if let Some(mut registry) = world.get_resource_mut::<PersistentIdRegistry>() {
                let _ = registry.register(uid, new_entity);
            }
        }

        // Restore parent relationship
        if let Some(parent) = self.parent {
            world.entity_mut(new_entity).insert(Parent(parent));
        }

        // Recreate children - for now we just mark that they need recreation
        // A full implementation would recursively restore children
        // For now, the children are lost on delete but the parent is restored
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Command to rename an entity.
pub struct RenameEntityCommand {
    entity: Entity,
    old_name: String,
    new_name: String,
}

impl RenameEntityCommand {
    pub fn new(world: &World, entity: Entity, new_name: String) -> Option<Self> {
        let old_name = world.get::<Name>(entity)?.0.clone();
        if old_name == new_name {
            return None;
        }
        Some(Self {
            entity,
            old_name,
            new_name,
        })
    }
}

impl Command for RenameEntityCommand {
    fn name(&self) -> &str {
        "Rename Entity"
    }

    fn description(&self) -> &str {
        "Rename an entity in the scene"
    }

    fn execute(&mut self, world: &mut World) {
        if let Some(mut name) = world.get_mut::<Name>(self.entity) {
            name.0 = self.new_name.clone();
        }
    }

    fn undo(&mut self, world: &mut World) {
        if let Some(mut name) = world.get_mut::<Name>(self.entity) {
            name.0 = self.old_name.clone();
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

// ============================================================================
// Add / Remove Component Commands
// ============================================================================

/// Command to add a component to an entity.
///
/// Stores the component so it can be removed on undo.
pub struct AddComponentCommand {
    entity: Entity,
    component: AddableComponent,
    added: bool,
}

/// A component that can be added/removed via the command system.
///
/// Only supports the component types the editor can currently serialize.
#[derive(Clone)]
pub enum AddableComponent {
    FolderGroup(String),
    Visible(bool),
    Locked(bool),
    Parent(Entity),
    MeshFilter(crate::core::components::MeshFilter),
    MeshRenderer(crate::core::components::MeshRenderer),
    Light(crate::core::components::Light),
    Camera(crate::camera::Camera3D),
    Collider(crate::core::components::Collider),
    RigidBody(crate::core::components::RigidBody),
    AudioSource(crate::core::components::AudioSource),
    Tag(crate::core::components::Tag),
}

impl AddComponentCommand {
    pub fn new(entity: Entity, component: AddableComponent) -> Self {
        Self {
            entity,
            component,
            added: false,
        }
    }
}

impl Command for AddComponentCommand {
    fn name(&self) -> &str {
        "Add Component"
    }

    fn description(&self) -> &str {
        "Add a component to an entity"
    }

    fn execute(&mut self, world: &mut World) {
        if self.added {
            return;
        }
        insert_component(world, self.entity, self.component.clone());
        self.added = true;
    }

    fn undo(&mut self, world: &mut World) {
        if !self.added {
            return;
        }
        remove_component(world, self.entity, &self.component);
        self.added = false;
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Command to remove a component from an entity.
///
/// Stores the removed component so it can be restored on undo.
pub struct RemoveComponentCommand {
    entity: Entity,
    component: Option<AddableComponent>,
    removed: bool,
}

impl RemoveComponentCommand {
    pub fn new(world: &World, entity: Entity, component: AddableComponent) -> Option<Self> {
        if !has_component(world, entity, &component) {
            return None;
        }
        Some(Self {
            entity,
            component: Some(component),
            removed: false,
        })
    }
}

impl Command for RemoveComponentCommand {
    fn name(&self) -> &str {
        "Remove Component"
    }

    fn description(&self) -> &str {
        "Remove a component from an entity"
    }

    fn execute(&mut self, world: &mut World) {
        if self.removed {
            return;
        }
        if let Some(component) = self.component.take() {
            remove_component(world, self.entity, &component);
            self.removed = true;
        }
    }

    fn undo(&mut self, world: &mut World) {
        if !self.removed {
            return;
        }
        if let Some(component) = self.component.take() {
            insert_component(world, self.entity, component);
            self.removed = false;
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn has_component(world: &World, entity: Entity, component: &AddableComponent) -> bool {
    match component {
        AddableComponent::FolderGroup(_) => world.get::<FolderGroup>(entity).is_some(),
        AddableComponent::Visible(_) => world.get::<Visible>(entity).is_some(),
        AddableComponent::Locked(_) => world.get::<Locked>(entity).is_some(),
        AddableComponent::Parent(_) => world.get::<Parent>(entity).is_some(),
        AddableComponent::MeshFilter(_) => world
            .get::<crate::core::components::MeshFilter>(entity)
            .is_some(),
        AddableComponent::MeshRenderer(_) => world
            .get::<crate::core::components::MeshRenderer>(entity)
            .is_some(),
        AddableComponent::Light(_) => world
            .get::<crate::core::components::Light>(entity)
            .is_some(),
        AddableComponent::Camera(_) => world.get::<crate::camera::Camera3D>(entity).is_some(),
        AddableComponent::Collider(_) => world
            .get::<crate::core::components::Collider>(entity)
            .is_some(),
        AddableComponent::RigidBody(_) => world
            .get::<crate::core::components::RigidBody>(entity)
            .is_some(),
        AddableComponent::AudioSource(_) => world
            .get::<crate::core::components::AudioSource>(entity)
            .is_some(),
        AddableComponent::Tag(_) => world.get::<crate::core::components::Tag>(entity).is_some(),
    }
}

fn insert_component(world: &mut World, entity: Entity, component: AddableComponent) {
    match component {
        AddableComponent::FolderGroup(name) => {
            world.entity_mut(entity).insert(FolderGroup(name));
        }
        AddableComponent::Visible(v) => {
            world.entity_mut(entity).insert(Visible(v));
        }
        AddableComponent::Locked(v) => {
            world.entity_mut(entity).insert(Locked(v));
        }
        AddableComponent::Parent(parent) => {
            world.entity_mut(entity).insert(Parent(parent));
        }
        AddableComponent::MeshFilter(mf) => {
            world.entity_mut(entity).insert(mf);
        }
        AddableComponent::MeshRenderer(mr) => {
            world.entity_mut(entity).insert(mr);
        }
        AddableComponent::Light(l) => {
            world.entity_mut(entity).insert(l);
        }
        AddableComponent::Camera(c) => {
            world.entity_mut(entity).insert(c);
        }
        AddableComponent::Collider(c) => {
            world.entity_mut(entity).insert(c);
        }
        AddableComponent::RigidBody(rb) => {
            world.entity_mut(entity).insert(rb);
        }
        AddableComponent::AudioSource(a) => {
            world.entity_mut(entity).insert(a);
        }
        AddableComponent::Tag(t) => {
            world.entity_mut(entity).insert(t);
        }
    }
}

fn remove_component(world: &mut World, entity: Entity, component: &AddableComponent) {
    match component {
        AddableComponent::FolderGroup(_) => {
            world.entity_mut(entity).remove::<FolderGroup>();
        }
        AddableComponent::Visible(_) => {
            world.entity_mut(entity).remove::<Visible>();
        }
        AddableComponent::Locked(_) => {
            world.entity_mut(entity).remove::<Locked>();
        }
        AddableComponent::Parent(_) => {
            world.entity_mut(entity).remove::<Parent>();
        }
        AddableComponent::MeshFilter(_) => {
            world
                .entity_mut(entity)
                .remove::<crate::core::components::MeshFilter>();
        }
        AddableComponent::MeshRenderer(_) => {
            world
                .entity_mut(entity)
                .remove::<crate::core::components::MeshRenderer>();
        }
        AddableComponent::Light(_) => {
            world
                .entity_mut(entity)
                .remove::<crate::core::components::Light>();
        }
        AddableComponent::Camera(_) => {
            world.entity_mut(entity).remove::<crate::camera::Camera3D>();
        }
        AddableComponent::Collider(_) => {
            world
                .entity_mut(entity)
                .remove::<crate::core::components::Collider>();
        }
        AddableComponent::RigidBody(_) => {
            world
                .entity_mut(entity)
                .remove::<crate::core::components::RigidBody>();
        }
        AddableComponent::AudioSource(_) => {
            world
                .entity_mut(entity)
                .remove::<crate::core::components::AudioSource>();
        }
        AddableComponent::Tag(_) => {
            world
                .entity_mut(entity)
                .remove::<crate::core::components::Tag>();
        }
    }
}

// ============================================================================
// Reparent Command
// ============================================================================

/// Command to change an entity's parent.
///
/// Stores the old and new parent so the operation can be reversed.
pub struct ReparentEntityCommand {
    entity: Entity,
    old_parent: Option<Entity>,
    new_parent: Option<Entity>,
    old_index: Option<usize>,
    new_index: Option<usize>,
    applied: bool,
}

impl ReparentEntityCommand {
    pub fn new(world: &mut World, entity: Entity, new_parent: Option<Entity>) -> Option<Self> {
        if entity == new_parent.unwrap_or(entity) {
            return None;
        }
        // Reject cycles: new parent must not be a descendant of entity.
        if let Some(parent) = new_parent {
            if is_descendant(world, parent, entity) {
                return None;
            }
        }
        let old_parent = world.get::<Parent>(entity).map(|p| p.0);

        // Calculate old and new indices among siblings
        let old_index = old_parent.and_then(|p| get_child_index(world, p, entity));
        let new_index = new_parent.and_then(|p| get_child_index(world, p, entity));

        Some(Self {
            entity,
            old_parent,
            new_parent,
            old_index,
            new_index,
            applied: false,
        })
    }
}

fn is_descendant(world: &World, entity: Entity, ancestor: Entity) -> bool {
    let mut current = entity;
    loop {
        if current == ancestor {
            return true;
        }
        match world.get::<Parent>(current) {
            Some(parent) => current = parent.0,
            None => return false,
        }
    }
}

fn get_child_index(world: &mut World, parent: Entity, child: Entity) -> Option<usize> {
    let children: Vec<Entity> = world
        .query::<(Entity, &Parent)>()
        .iter(world)
        .filter_map(|(c, p)| (p.0 == parent).then_some(c))
        .collect();
    children.iter().position(|&c| c == child)
}

impl Command for ReparentEntityCommand {
    fn name(&self) -> &str {
        "Reparent Entity"
    }

    fn description(&self) -> &str {
        "Change an entity's parent in the hierarchy"
    }

    fn execute(&mut self, world: &mut World) {
        if self.applied {
            return;
        }
        set_parent(world, self.entity, self.new_parent);
        self.applied = true;
    }

    fn undo(&mut self, world: &mut World) {
        if !self.applied {
            return;
        }
        set_parent(world, self.entity, self.old_parent);
        self.applied = false;
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn set_parent(world: &mut World, entity: Entity, parent: Option<Entity>) {
    let mut e = world.entity_mut(entity);
    match parent {
        Some(p) => {
            e.insert(Parent(p));
        }
        None => {
            e.remove::<Parent>();
        }
    }
}

// ============================================================================
// Composite Command (Transaction)
// ============================================================================

/// Command that groups multiple commands into a single undoable operation.
///
/// All sub-commands are executed in order. Undo reverses them in reverse order.
pub struct CompositeCommand {
    name: String,
    commands: Vec<Box<dyn Command>>,
    executed: bool,
}

impl CompositeCommand {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            commands: Vec::new(),
            executed: false,
        }
    }

    pub fn add(&mut self, command: Box<dyn Command>) {
        self.commands.push(command);
    }

    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }
}

impl Command for CompositeCommand {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        "A group of operations treated as a single undoable action"
    }

    fn execute(&mut self, world: &mut World) {
        if self.executed {
            return;
        }
        for cmd in &mut self.commands {
            cmd.execute(world);
        }
        self.executed = true;
    }

    fn undo(&mut self, world: &mut World) {
        if !self.executed {
            return;
        }
        for cmd in self.commands.iter_mut().rev() {
            cmd.undo(world);
        }
        self.executed = false;
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::world::World;

    #[test]
    fn spawn_model_hierarchy_execute_undo_redo() {
        let mut world = World::new();
        world.insert_resource(PersistentIdRegistry::default());

        let uid0 = Uid::new();
        let uid1 = Uid::new();
        let uid2 = Uid::new();

        let nodes = vec![
            ModelNodeDesc {
                name: "Root".to_string(),
                uid: uid0,
                transform: Transform::default(),
                parent_index: None,
                external_parent: None,
                visible: true,
                locked: false,
                group: None,
                components: crate::scene::SerializedComponents::default(),
            },
            ModelNodeDesc {
                name: "Child".to_string(),
                uid: uid1,
                transform: Transform::from_translation(glam::vec3(0.0, 1.0, 0.0)),
                parent_index: Some(0),
                external_parent: None,
                visible: true,
                locked: false,
                group: None,
                components: crate::scene::SerializedComponents::default(),
            },
            ModelNodeDesc {
                name: "Grandchild".to_string(),
                uid: uid2,
                transform: Transform::from_translation(glam::vec3(0.0, 2.0, 0.0)),
                parent_index: Some(1),
                external_parent: None,
                visible: true,
                locked: false,
                group: None,
                components: crate::scene::SerializedComponents::default(),
            },
        ];

        let mut cmd = SpawnModelHierarchyCommand::new("TestHierarchy", nodes);

        // 1. Execute
        cmd.execute(&mut world);
        assert_eq!(cmd.spawned_entities().len(), 3);
        let e0 = cmd.spawned_entities()[0];
        let e1 = cmd.spawned_entities()[1];
        let e2 = cmd.spawned_entities()[2];

        // Verify entities and names
        assert_eq!(world.get::<Name>(e0).map(|n| n.0.as_str()), Some("Root"));
        assert_eq!(world.get::<Name>(e1).map(|n| n.0.as_str()), Some("Child"));
        assert_eq!(
            world.get::<Name>(e2).map(|n| n.0.as_str()),
            Some("Grandchild")
        );

        // Verify parent hierarchy
        assert_eq!(world.get::<Parent>(e0), None);
        assert_eq!(world.get::<Parent>(e1), Some(&Parent(e0)));
        assert_eq!(world.get::<Parent>(e2), Some(&Parent(e1)));

        // Verify registry UIDs
        {
            let reg = world.resource::<PersistentIdRegistry>();
            assert_eq!(reg.resolve(uid0), Some(e0));
            assert_eq!(reg.resolve(uid1), Some(e1));
            assert_eq!(reg.resolve(uid2), Some(e2));
        }

        // 2. Undo
        cmd.undo(&mut world);
        assert!(world.get_entity(e0).is_err());
        assert!(world.get_entity(e1).is_err());
        assert!(world.get_entity(e2).is_err());

        // Registry should no longer have the UIDs
        {
            let reg = world.resource::<PersistentIdRegistry>();
            assert_eq!(reg.resolve(uid0), None);
            assert_eq!(reg.resolve(uid1), None);
            assert_eq!(reg.resolve(uid2), None);
        }

        // 3. Redo
        cmd.redo(&mut world);
        assert_eq!(cmd.spawned_entities().len(), 3);
        let new_e0 = cmd.spawned_entities()[0];
        let new_e1 = cmd.spawned_entities()[1];
        let new_e2 = cmd.spawned_entities()[2];

        assert_eq!(
            world.get::<Name>(new_e0).map(|n| n.0.as_str()),
            Some("Root")
        );
        assert_eq!(
            world.get::<Name>(new_e1).map(|n| n.0.as_str()),
            Some("Child")
        );
        assert_eq!(
            world.get::<Name>(new_e2).map(|n| n.0.as_str()),
            Some("Grandchild")
        );

        assert_eq!(world.get::<Parent>(new_e0), None);
        assert_eq!(world.get::<Parent>(new_e1), Some(&Parent(new_e0)));
        assert_eq!(world.get::<Parent>(new_e2), Some(&Parent(new_e1)));

        {
            let reg = world.resource::<PersistentIdRegistry>();
            assert_eq!(reg.resolve(uid0), Some(new_e0));
            assert_eq!(reg.resolve(uid1), Some(new_e1));
            assert_eq!(reg.resolve(uid2), Some(new_e2));
        }
    }

    // --- RE-005 Phase 4: registry hierarchy expansion (Agent F) ---

    #[test]
    fn build_hierarchy_from_registry_expands_per_primitive_entities() {
        // Matrix #19: root + one entity per glTF node (no mesh
        // components) + one leaf per supported primitive (identity
        // transform, canonical refs). MeshA prim1 has no glTF
        // material, so its material ref uses the authored count (2)
        // as the synthesized-default index. MeshB is shared by two
        // nodes and both leaves carry identical refs.
        let temp = tempfile::tempdir().unwrap();
        let path = crate::test_support::write_two_mesh_gltf(temp.path());
        let (registry, result) = crate::test_support::import_via_editor(temp.path(), &path);
        let root = result.asset_id;
        let nodes = build_hierarchy_from_registry(&registry, root)
            .expect("hierarchy must build")
            .nodes;

        let names: Vec<&str> = nodes.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "hierarchy",
                "NodeA",
                "MeshA_primitive_0",
                "MeshA_primitive_1",
                "NodeB",
                "MeshB",
                "NodeC",
                "MeshB",
            ]
        );
        let parents: Vec<Option<usize>> = nodes.iter().map(|n| n.parent_index).collect();
        assert_eq!(
            parents,
            [
                None,
                Some(0),
                Some(1),
                Some(1),
                Some(1),
                Some(4),
                Some(0),
                Some(6)
            ]
        );

        // Node (and root) entities carry no mesh components.
        for idx in [0usize, 1, 4, 6] {
            assert!(
                nodes[idx].components.mesh_filter.is_none(),
                "node {idx} must not carry a mesh_filter"
            );
            assert!(nodes[idx].components.mesh_renderer.is_none());
        }

        // Leaves carry canonical refs with identity transforms.
        let source = crate::asset_database::normalize_source_path(
            &registry
                .get(root)
                .expect("root meta")
                .source_path
                .to_string_lossy(),
        );
        let expected_refs = [
            (
                2usize,
                format!("{source}#mesh/0/primitive/0"),
                format!("{source}#material/0"),
            ),
            (
                3,
                format!("{source}#mesh/0/primitive/1"),
                format!("{source}#material/2"),
            ),
            (
                5,
                format!("{source}#mesh/1/primitive/0"),
                format!("{source}#material/1"),
            ),
            (
                7,
                format!("{source}#mesh/1/primitive/0"),
                format!("{source}#material/1"),
            ),
        ];
        for (idx, want_mesh, want_mat) in &expected_refs {
            let node = &nodes[*idx];
            let mf = node
                .components
                .mesh_filter
                .as_ref()
                .unwrap_or_else(|| panic!("leaf {idx} must carry a mesh_filter"));
            let mr = node
                .components
                .mesh_renderer
                .as_ref()
                .unwrap_or_else(|| panic!("leaf {idx} must carry a mesh_renderer"));
            assert_eq!(&mf.mesh_path, want_mesh, "leaf {idx} mesh ref");
            assert_eq!(&mr.material_path, want_mat, "leaf {idx} material ref");
            assert!(mr.cast_shadows && mr.receive_shadows);
            assert_eq!(
                node.transform.translation,
                Vec3::ZERO,
                "leaf {idx} translation"
            );
            assert_eq!(
                node.transform.rotation,
                glam::Quat::IDENTITY,
                "leaf {idx} rotation"
            );
            assert_eq!(node.transform.scale, Vec3::ONE, "leaf {idx} scale");
        }
        // Shared MeshB leaves reference identical strings.
        assert_eq!(
            nodes[5].components.mesh_filter, nodes[7].components.mesh_filter,
            "shared primitive leaves must carry identical mesh refs"
        );
        assert_eq!(
            nodes[5].components.mesh_renderer,
            nodes[7].components.mesh_renderer
        );

        // Spawning materializes the same shape: leaves carry the
        // components and are parented under their node entities.
        let mut world = World::new();
        world.insert_resource(PersistentIdRegistry::default());
        let mut cmd = SpawnModelHierarchyCommand::new("hierarchy", nodes);
        cmd.execute(&mut world);
        let spawned = cmd.spawned_entities();
        assert_eq!(spawned.len(), 8);
        for node_idx in [0usize, 1, 4, 6] {
            assert!(
                world
                    .get::<crate::core::components::MeshFilter>(spawned[node_idx])
                    .is_none()
            );
            assert!(
                world
                    .get::<crate::core::components::MeshRenderer>(spawned[node_idx])
                    .is_none()
            );
        }
        for (idx, want_mesh, want_mat) in &expected_refs {
            let mf = world
                .get::<crate::core::components::MeshFilter>(spawned[*idx])
                .unwrap_or_else(|| panic!("spawned leaf {idx} must carry MeshFilter"));
            let mr = world
                .get::<crate::core::components::MeshRenderer>(spawned[*idx])
                .unwrap_or_else(|| panic!("spawned leaf {idx} must carry MeshRenderer"));
            assert_eq!(&mf.mesh_path, want_mesh);
            assert_eq!(&mr.material_path, want_mat);
        }
        assert_eq!(world.get::<Parent>(spawned[2]), Some(&Parent(spawned[1])));
        assert_eq!(world.get::<Parent>(spawned[5]), Some(&Parent(spawned[4])));
        assert_eq!(world.get::<Parent>(spawned[7]), Some(&Parent(spawned[6])));
        assert_eq!(
            world.get::<Name>(spawned[7]).map(|n| n.0.as_str()),
            Some("MeshB")
        );
    }

    // (OBJ coverage now lives in
    // `build_hierarchy_from_registry_unsupported_obj_root` below.)

    #[test]
    fn build_hierarchy_from_registry_spawns_canonical_leaves() {
        use crate::asset_database::{AssetMetadata, AssetType};
        use crate::gltf_importer::{MeshBounds, PrimitiveType};
        use std::path::PathBuf;

        let source = PathBuf::from("assets/models/tri.glb");
        let root_id = AssetId::new();
        let scene_id = derive_sub_asset_id(root_id, "scene", 0, None);
        let node_a = derive_sub_asset_id(root_id, "node", 0, None);
        let node_b = derive_sub_asset_id(root_id, "node", 1, None);
        let mesh0 = derive_sub_asset_id(root_id, "mesh", 0, Some(0));
        let mesh1 = derive_sub_asset_id(root_id, "mesh", 1, Some(0));
        let mat0 = derive_sub_asset_id(root_id, "material", 0, None);
        let default_mat = derive_sub_asset_id(root_id, "material", 1, None);

        let node_transform = |x: f32| crate::gltf_importer::NodeTransform {
            translation: [x, 2.0, 3.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            matrix: None,
        };
        let mesh_data = |name: &str, material: Option<AssetId>| MeshData {
            vertices: Vec::new(),
            indices: Vec::new(),
            primitive_type: PrimitiveType::Triangles,
            bounds: MeshBounds::EMPTY,
            name: name.to_string(),
            material,
        };
        let material_data = |name: &str| MaterialData {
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
            alpha_mode: crate::gltf_importer::AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
        };

        let mut registry = AssetRegistry::new();
        let mut register =
            |id: AssetId,
             name: &str,
             ty: AssetType,
             data: Option<Box<dyn crate::assets::AssetData>>| {
                registry.register(
                    AssetMetadata::new(
                        id,
                        name.to_string(),
                        ty,
                        source.clone(),
                        PathBuf::from(format!("Imported/{id}.asset")),
                    ),
                    data,
                );
            };
        register(root_id, "tri", AssetType::Model, None);
        register(
            scene_id,
            "scene_0",
            AssetType::Scene,
            Some(Box::new(SceneData {
                name: "scene_0".to_string(),
                root_nodes: vec![node_a],
                is_default: false,
            })),
        );
        register(
            node_a,
            "NodeA",
            AssetType::Node,
            Some(Box::new(NodeData {
                name: "NodeA".to_string(),
                transform: node_transform(0.0),
                mesh: Some(mesh0),
                meshes: vec![mesh0],
                skin: None,
                children: vec![node_b],
                camera: None,
            })),
        );
        register(
            node_b,
            "NodeB",
            AssetType::Node,
            Some(Box::new(NodeData {
                name: String::new(),
                transform: node_transform(1.0),
                mesh: Some(mesh1),
                meshes: vec![mesh1],
                skin: None,
                children: Vec::new(),
                camera: None,
            })),
        );
        register(
            mesh0,
            "Tri",
            AssetType::Mesh,
            Some(Box::new(mesh_data("Tri", Some(mat0)))),
        );
        register(
            mesh1,
            "TriB",
            AssetType::Mesh,
            Some(Box::new(mesh_data("TriB", None))),
        );
        register(
            mat0,
            "Mat0",
            AssetType::Material,
            Some(Box::new(material_data("Mat0"))),
        );
        register(
            default_mat,
            "default_material",
            AssetType::Material,
            Some(Box::new(material_data("default_material"))),
        );
        for dep in [scene_id, node_a, node_b, mesh0, mesh1, mat0, default_mat] {
            registry.add_dependency(root_id, dep);
        }

        let build = build_hierarchy_from_registry(&registry, root_id)
            .expect("registry hierarchy must build");
        let names: Vec<&str> = build.nodes.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(names, ["tri", "NodeA", "Tri", "Node", "TriB"]);
        let parents: Vec<Option<usize>> = build.nodes.iter().map(|n| n.parent_index).collect();
        assert_eq!(parents, [None, Some(0), Some(1), Some(1), Some(3)]);
        assert_eq!(
            build.nodes[2]
                .components
                .mesh_filter
                .as_ref()
                .unwrap()
                .mesh_path,
            "assets/models/tri.glb#mesh/0/primitive/0"
        );
        assert_eq!(
            build.nodes[2]
                .components
                .mesh_renderer
                .as_ref()
                .unwrap()
                .material_path,
            "assets/models/tri.glb#material/0"
        );
        // Material-less mesh falls back to the synthesized default
        // material at the authored count (1).
        assert_eq!(
            build.nodes[4]
                .components
                .mesh_renderer
                .as_ref()
                .unwrap()
                .material_path,
            "assets/models/tri.glb#material/1"
        );
        assert_eq!(
            build.nodes[3].transform.translation,
            Vec3::new(1.0, 2.0, 3.0)
        );
    }

    // --- RE-005 Phase 4: registry hierarchy / assignment ---------

    fn hierarchy_descs(
        nodes: &[ModelNodeDesc],
    ) -> Vec<(
        String,
        Option<usize>,
        Transform,
        crate::scene::SerializedComponents,
    )> {
        nodes
            .iter()
            .map(|n| {
                (
                    n.name.clone(),
                    n.parent_index,
                    n.transform,
                    n.components.clone(),
                )
            })
            .collect()
    }

    fn import_hierarchy_fixture(
        temp: &std::path::Path,
    ) -> (AssetRegistry, AssetId, std::path::PathBuf) {
        let path = crate::test_support::write_two_mesh_gltf(temp);
        let (registry, result) = crate::test_support::import_via_editor(temp, &path);
        (registry, result.asset_id, path)
    }

    #[test]
    fn build_hierarchy_from_registry_restart_equivalence() {
        let temp = tempfile::tempdir().unwrap();
        let (registry, root, _path) = import_hierarchy_fixture(temp.path());
        let first = build_hierarchy_from_registry(&registry, root)
            .expect("hierarchy must build before restart")
            .nodes;
        let first_descs = hierarchy_descs(&first);

        let db_path = temp.path().join("asset_database.ron");
        crate::asset_database::AssetDatabase {
            registry,
            ..Default::default()
        }
        .save_to_file(&db_path)
        .unwrap();

        let fresh_storage = crate::test_support::temp_storage(temp.path());
        let loaded = crate::asset_database::AssetDatabase::load_from_file_with_storage(
            &db_path,
            &fresh_storage,
        )
        .expect("database must reload after restart");
        assert!(loaded.registry.contains(root), "root id survives restart");

        let second = build_hierarchy_from_registry(&loaded.registry, root)
            .expect("hierarchy must build after restart")
            .nodes;
        assert_eq!(hierarchy_descs(&second), first_descs);
    }

    #[test]
    fn build_hierarchy_from_registry_does_not_reparse_source() {
        let temp = tempfile::tempdir().unwrap();
        let (registry, root, path) = import_hierarchy_fixture(temp.path());
        let first = build_hierarchy_from_registry(&registry, root)
            .expect("hierarchy must build")
            .nodes;

        // Removing the source files after import must not affect the
        // registry builder (no glTF re-parse on this path).
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(temp.path().join("data.bin")).unwrap();

        let second = build_hierarchy_from_registry(&registry, root)
            .expect("registry hierarchy must build without source files")
            .nodes;
        assert_eq!(hierarchy_descs(&second), hierarchy_descs(&first));
    }

    #[test]
    fn build_hierarchy_from_registry_missing_root_err() {
        let registry = AssetRegistry::new();
        let err = match build_hierarchy_from_registry(&registry, AssetId::new()) {
            Ok(_) => panic!("missing root must error"),
            Err(e) => e,
        };
        assert!(err.contains("not found"), "error must say not found: {err}");
    }

    #[test]
    fn build_hierarchy_from_registry_unsupported_obj_root() {
        use crate::asset_database::{AssetMetadata, AssetType};
        use std::path::PathBuf;

        // `.obj` content has no Model root: in an empty registry the
        // builder reports the bogus root as missing...
        let empty = AssetRegistry::new();
        let err = match build_hierarchy_from_registry(&empty, AssetId::new()) {
            Ok(_) => panic!("bogus root must error"),
            Err(e) => e,
        };
        assert!(err.contains("not found"), "got: {err}");

        // ...and a non-Model asset under an .obj source is rejected
        // by the builder's Model-root type check.
        let mut registry = AssetRegistry::new();
        let mesh_id = AssetId::new();
        registry.register(
            AssetMetadata::new(
                mesh_id,
                "car".to_string(),
                AssetType::Mesh,
                PathBuf::from("assets/models/car.obj"),
                PathBuf::from("imported/car.asset"),
            ),
            None,
        );
        let err = match build_hierarchy_from_registry(&registry, mesh_id) {
            Ok(_) => panic!("non-Model root must error"),
            Err(e) => e,
        };
        assert!(err.contains("not a Model root"), "got: {err}");
    }

    #[test]
    fn spawn_model_hierarchy_history_undo_redo_preserves_refs() {
        let temp = tempfile::tempdir().unwrap();
        let (registry, root, _path) = import_hierarchy_fixture(temp.path());
        let build = build_hierarchy_from_registry(&registry, root).expect("build");
        let uids: Vec<Uid> = build.nodes.iter().map(|n| n.uid).collect();
        let leaf_refs: Vec<(Option<String>, Option<String>)> = build
            .nodes
            .iter()
            .map(|n| {
                (
                    n.components
                        .mesh_filter
                        .as_ref()
                        .map(|mf| mf.mesh_path.clone()),
                    n.components
                        .mesh_renderer
                        .as_ref()
                        .map(|mr| mr.material_path.clone()),
                )
            })
            .collect();

        let mut world = World::new();
        world.insert_resource(PersistentIdRegistry::default());
        let mut history = HistoryManager::default();
        history.push(
            Box::new(SpawnModelHierarchyCommand::new("hierarchy", build.nodes)),
            &mut world,
        );
        let resolved_refs = |world: &World| {
            uids.iter()
                .map(|uid| {
                    let reg = world.resource::<PersistentIdRegistry>();
                    let entity = reg.resolve(*uid).expect("uid must resolve");
                    (
                        world
                            .get::<crate::core::components::MeshFilter>(entity)
                            .map(|mf| mf.mesh_path.clone()),
                        world
                            .get::<MeshRenderer>(entity)
                            .map(|mr| mr.material_path.clone()),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(resolved_refs(&world), leaf_refs);

        history.undo(&mut world).expect("undo must run");
        {
            let reg = world.resource::<PersistentIdRegistry>();
            for uid in &uids {
                assert_eq!(reg.resolve(*uid), None, "undo must unregister UIDs");
            }
        }
        let mut query = world.query::<Entity>();
        assert_eq!(query.iter(&world).count(), 0, "undo despawns everything");

        history.redo(&mut world).expect("redo must run");
        assert_eq!(resolved_refs(&world), leaf_refs, "redo restores same refs");
    }

    #[test]
    fn set_mesh_renderer_material_command_preserves_flags_and_undoes() {
        let mut world = World::new();
        let entity = world
            .spawn(crate::core::components::MeshRenderer {
                material_path: "assets/models/h.glb#material/0".to_string(),
                cast_shadows: true,
                receive_shadows: false,
            })
            .id();

        assert!(
            SetMeshRendererMaterialCommand::new(&world, entity, "assets/models/h.glb#material/0")
                .is_none(),
            "no-op material change must not create a command"
        );

        let mut cmd =
            SetMeshRendererMaterialCommand::new(&world, entity, "builtin/red").expect("command");
        cmd.execute(&mut world);
        let mr = world.get::<MeshRenderer>(entity).unwrap();
        assert_eq!(mr.material_path, "builtin/red");
        assert!(
            mr.cast_shadows && !mr.receive_shadows,
            "flags preserved on execute"
        );

        cmd.undo(&mut world);
        let mr = world.get::<MeshRenderer>(entity).unwrap();
        assert_eq!(mr.material_path, "assets/models/h.glb#material/0");
        assert!(
            mr.cast_shadows && !mr.receive_shadows,
            "flags preserved on undo"
        );

        cmd.redo(&mut world);
        let mr = world.get::<MeshRenderer>(entity).unwrap();
        assert_eq!(mr.material_path, "builtin/red");
        assert!(
            mr.cast_shadows && !mr.receive_shadows,
            "flags preserved on redo"
        );
    }

    #[test]
    fn imported_material_ref_for_mesh_canonical_and_none_cases() {
        let temp = tempfile::tempdir().unwrap();
        let (registry, root, _path) = import_hierarchy_fixture(temp.path());
        let source = crate::asset_database::normalize_source_path(
            &registry
                .get(root)
                .expect("root meta")
                .source_path
                .to_string_lossy(),
        );

        assert_eq!(
            imported_material_ref_for_mesh(&registry, &CanonicalAssetRef::mesh_ref(&source, 0, 0),),
            Some(CanonicalAssetRef::material_ref(&source, 0))
        );
        // Material-less primitive payload points at the synthesized
        // default material (authored count == 2).
        assert_eq!(
            imported_material_ref_for_mesh(&registry, &CanonicalAssetRef::mesh_ref(&source, 0, 1),),
            Some(CanonicalAssetRef::material_ref(&source, 2))
        );
        assert_eq!(
            imported_material_ref_for_mesh(&registry, "builtin/cube"),
            None
        );
        assert_eq!(
            imported_material_ref_for_mesh(
                &registry,
                &CanonicalAssetRef::mesh_ref("assets/models/nope.glb", 0, 0),
            ),
            None
        );
    }

    #[test]
    fn list_assignable_materials_sorted_canonical_and_builtins() {
        use crate::renderer::{BUILTIN_MATERIAL_NAMES, RefResolution, resolve_ref};

        let temp = tempfile::tempdir().unwrap();
        let (registry, root, _path) = import_hierarchy_fixture(temp.path());
        let source = crate::asset_database::normalize_source_path(
            &registry
                .get(root)
                .expect("root meta")
                .source_path
                .to_string_lossy(),
        );

        let list = list_assignable_materials(&registry);
        let again = list_assignable_materials(&registry);
        assert_eq!(list, again, "assignable list must be deterministic");

        let refs: Vec<&str> = list.iter().map(|(_, r)| r.as_str()).collect();
        let unique: std::collections::HashSet<&str> = refs.iter().copied().collect();
        assert_eq!(
            unique.len(),
            refs.len(),
            "refs must not duplicate: {refs:?}"
        );

        let imported_count = registry.get_by_type(AssetType::Material).len();
        assert_eq!(list.len(), imported_count + BUILTIN_MATERIAL_NAMES.len());

        // Imported prefix: sorted by label, canonical refs that resolve.
        let imported_labels: Vec<&str> = list[..imported_count]
            .iter()
            .map(|(label, _)| label.as_str())
            .collect();
        let mut sorted_labels = imported_labels.clone();
        sorted_labels.sort_unstable();
        assert_eq!(imported_labels, sorted_labels);
        for (_, reference) in &list[..imported_count] {
            assert!(
                matches!(
                    resolve_ref(&registry, reference, true),
                    RefResolution::Resolved { .. }
                ),
                "imported assignable ref {reference} must resolve"
            );
        }
        for want in [
            CanonicalAssetRef::material_ref(&source, 0),
            CanonicalAssetRef::material_ref(&source, 1),
            CanonicalAssetRef::material_ref(&source, 2),
        ] {
            assert!(refs.contains(&want.as_str()), "missing canonical {want}");
        }
        assert!(imported_labels.contains(&"MatA"));
        assert!(imported_labels.contains(&"MatB"));

        // Builtin tail in table order.
        let builtin_refs: Vec<String> = BUILTIN_MATERIAL_NAMES
            .iter()
            .map(|name| format!("builtin/{name}"))
            .collect();
        assert_eq!(
            list[imported_count..]
                .iter()
                .map(|(_, r)| r.clone())
                .collect::<Vec<_>>(),
            builtin_refs
        );
    }

    #[test]
    fn list_assignable_materials_excludes_unprobeable_orphan_material() {
        use crate::asset_database::{AssetMetadata, AssetType};
        use crate::gltf_importer::{AlphaMode, MaterialData};
        use std::path::PathBuf;

        // Real imported materials (existing coverage) plus an orphan
        // material whose source has no Model root: its canonical ref
        // cannot be probed, so it must be excluded entirely (F7 — no
        // bare-name fallback entry).
        let temp = tempfile::tempdir().unwrap();
        let (mut registry, _root, _path) = import_hierarchy_fixture(temp.path());

        let orphan_id = AssetId::new();
        registry.register(
            AssetMetadata::new(
                orphan_id,
                "OrphanMat".to_string(),
                AssetType::Material,
                PathBuf::from("assets/models/orphan.glb"),
                PathBuf::from(format!("Imported/{orphan_id}.asset")),
            ),
            Some(Box::new(MaterialData {
                name: "OrphanMat".to_string(),
                base_color_factor: [1.0, 0.0, 0.0, 1.0],
                metallic_factor: 0.0,
                roughness_factor: 1.0,
                base_color_texture: None,
                metallic_roughness_texture: None,
                normal_texture: None,
                occlusion_texture: None,
                emissive_texture: None,
                emissive_factor: [0.0; 3],
                alpha_mode: AlphaMode::Opaque,
                alpha_cutoff: 0.5,
                double_sided: false,
                normal_scale: 1.0,
                occlusion_strength: 1.0,
            })),
        );

        let list = list_assignable_materials(&registry);
        assert!(
            list.iter().all(|(label, reference)| label != "OrphanMat"
                && !reference.contains("OrphanMat")
                && !reference.contains("orphan")),
            "orphan material must be excluded, got: {list:?}"
        );
        // Imported materials from the real root remain present...
        assert!(
            list.iter().any(|(label, _)| label == "MatA"),
            "MatA must remain assignable: {list:?}"
        );
        assert!(
            list.iter().any(|(label, _)| label == "MatB"),
            "MatB must remain assignable: {list:?}"
        );
        // ...and every builtin remains present.
        for name in crate::renderer::BUILTIN_MATERIAL_NAMES {
            let reference = format!("builtin/{name}");
            assert!(
                list.iter().any(|(_, r)| r == &reference),
                "builtin {reference} must remain assignable"
            );
        }
    }

    // --- Phase 4.1: default-scene selection ------------------------

    fn write_two_scene_gltf(
        dir: &std::path::Path,
        default_scene: Option<u32>,
    ) -> std::path::PathBuf {
        let scene_field = match default_scene {
            Some(index) => format!("\"scene\": {index},"),
            None => String::new(),
        };
        let json = r#"{"asset":{"version":"2.0"},__SCENE__"scenes":[{"nodes":[0]},{"nodes":[1]}],"nodes":[{"name":"First"},{"name":"Second"}]}"#
            .replace("__SCENE__", &scene_field);
        let path = dir.join("scenes.gltf");
        std::fs::write(&path, json).unwrap();
        path
    }

    fn scene_data_of(
        registry: &AssetRegistry,
        root: AssetId,
        index: u32,
    ) -> crate::gltf_importer::SceneData {
        let id = derive_sub_asset_id(root, "scene", index, None);
        registry
            .get_data::<SceneData>(id)
            .unwrap_or_else(|| panic!("scene {index} payload must be registered"))
            .clone()
    }

    #[test]
    fn build_hierarchy_from_registry_uses_marked_default_scene() {
        let temp = tempfile::tempdir().unwrap();
        let path = write_two_scene_gltf(temp.path(), Some(1));
        let (registry, result) = crate::test_support::import_via_editor(temp.path(), &path);
        let root = result.asset_id;

        assert!(
            scene_data_of(&registry, root, 1).is_default,
            "scene 1 is marked default"
        );
        assert!(!scene_data_of(&registry, root, 0).is_default);

        let build = build_hierarchy_from_registry(&registry, root)
            .expect("hierarchy must build from marked default scene");
        let names: Vec<&str> = build.nodes.iter().map(|n| n.name.as_str()).collect();
        assert!(
            names.contains(&"Second"),
            "marked scene nodes must win: {names:?}"
        );
        assert!(
            !names.contains(&"First"),
            "scene 0 must not be used: {names:?}"
        );
        assert!(
            build
                .diagnostics
                .iter()
                .all(|d| !d.contains("no default scene")),
            "marked default must not diagnose missing default: {:?}",
            build.diagnostics
        );
    }

    #[test]
    fn build_hierarchy_from_registry_default_scene_survives_restart() {
        let temp = tempfile::tempdir().unwrap();
        let path = write_two_scene_gltf(temp.path(), Some(1));
        let (registry, result) = crate::test_support::import_via_editor(temp.path(), &path);
        let root = result.asset_id;

        let db_path = temp.path().join("asset_database.ron");
        crate::asset_database::AssetDatabase {
            registry,
            ..Default::default()
        }
        .save_to_file(&db_path)
        .unwrap();
        let fresh_storage = crate::test_support::temp_storage(temp.path());
        let loaded = crate::asset_database::AssetDatabase::load_from_file_with_storage(
            &db_path,
            &fresh_storage,
        )
        .expect("database must reload after restart");

        assert!(
            scene_data_of(&loaded.registry, root, 1).is_default,
            "is_default must survive the storage round-trip"
        );
        let build = build_hierarchy_from_registry(&loaded.registry, root)
            .expect("hierarchy must build after restart");
        let names: Vec<&str> = build.nodes.iter().map(|n| n.name.as_str()).collect();
        assert!(
            names.contains(&"Second"),
            "still Second after restart: {names:?}"
        );
        assert!(!names.contains(&"First"));
    }

    #[test]
    fn build_hierarchy_from_registry_without_default_scene_uses_first() {
        let temp = tempfile::tempdir().unwrap();
        let path = write_two_scene_gltf(temp.path(), None);
        let (registry, result) = crate::test_support::import_via_editor(temp.path(), &path);
        let root = result.asset_id;

        assert!(!scene_data_of(&registry, root, 0).is_default);
        assert!(!scene_data_of(&registry, root, 1).is_default);

        let build = build_hierarchy_from_registry(&registry, root)
            .expect("hierarchy must build from first scene");
        let names: Vec<&str> = build.nodes.iter().map(|n| n.name.as_str()).collect();
        assert!(names.contains(&"First"), "scene 0 must be used: {names:?}");
        assert!(!names.contains(&"Second"));
        assert!(
            build
                .diagnostics
                .iter()
                .any(|d| d.contains("no default scene")),
            "missing default must be diagnosed: {:?}",
            build.diagnostics
        );
    }

    #[test]
    fn p5272_hierarchy_and_canonical_refs_anchor_to_explicit_foreign_root() {
        use crate::asset_database::{AssetMetadata, AssetType};
        use crate::gltf_importer::{MeshBounds, PrimitiveType};
        use std::path::PathBuf;

        // The project lives outside the process CWD; registered
        // sources are absolute under that foreign root. Production
        // `_in_project` APIs must still emit project-relative refs.
        let temp = tempfile::tempdir().unwrap();
        let paths = crate::project_paths::ProjectPaths::from_root(temp.path()).unwrap();
        let source = temp.path().join("assets/models/tri.glb");
        let root_id = AssetId::new();
        let scene_id = derive_sub_asset_id(root_id, "scene", 0, None);
        let node_a = derive_sub_asset_id(root_id, "node", 0, None);
        let mesh0 = derive_sub_asset_id(root_id, "mesh", 0, Some(0));
        let mat0 = derive_sub_asset_id(root_id, "material", 0, None);

        let identity_transform = || crate::gltf_importer::NodeTransform {
            translation: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            matrix: None,
        };
        let mut registry = AssetRegistry::new();
        let mut register =
            |id: AssetId,
             name: &str,
             ty: AssetType,
             data: Option<Box<dyn crate::assets::AssetData>>| {
                registry.register(
                    AssetMetadata::new(
                        id,
                        name.to_string(),
                        ty,
                        source.clone(),
                        PathBuf::from(format!("Imported/{id}.asset")),
                    ),
                    data,
                );
            };
        register(root_id, "tri", AssetType::Model, None);
        register(
            scene_id,
            "scene_0",
            AssetType::Scene,
            Some(Box::new(SceneData {
                name: "scene_0".to_string(),
                root_nodes: vec![node_a],
                is_default: true,
            })),
        );
        register(
            node_a,
            "NodeA",
            AssetType::Node,
            Some(Box::new(NodeData {
                name: "NodeA".to_string(),
                transform: identity_transform(),
                mesh: Some(mesh0),
                meshes: vec![mesh0],
                skin: None,
                children: Vec::new(),
                camera: None,
            })),
        );
        register(
            mesh0,
            "Tri",
            AssetType::Mesh,
            Some(Box::new(MeshData {
                vertices: Vec::new(),
                indices: Vec::new(),
                primitive_type: PrimitiveType::Triangles,
                bounds: MeshBounds::EMPTY,
                name: "Tri".to_string(),
                material: Some(mat0),
            })),
        );
        register(
            mat0,
            "Mat0",
            AssetType::Material,
            Some(Box::new(MaterialData {
                name: "Mat0".to_string(),
                base_color_factor: [1.0, 1.0, 1.0, 1.0],
                metallic_factor: 0.0,
                roughness_factor: 1.0,
                base_color_texture: None,
                metallic_roughness_texture: None,
                normal_texture: None,
                occlusion_texture: None,
                emissive_texture: None,
                emissive_factor: [0.0, 0.0, 0.0],
                alpha_mode: crate::gltf_importer::AlphaMode::Opaque,
                alpha_cutoff: 0.5,
                double_sided: false,
                normal_scale: 1.0,
                occlusion_strength: 1.0,
            })),
        );
        for dep in [scene_id, node_a, mesh0, mat0] {
            registry.add_dependency(root_id, dep);
        }

        let normalize = |s: &str| s.replace('\\', "/");
        let canonical = canonical_ref_for_asset_in_project(&registry, mesh0, false, &paths)
            .expect("canonical mesh ref must probe under the foreign root");
        assert_eq!(
            normalize(&canonical),
            "assets/models/tri.glb#mesh/0/primitive/0"
        );
        assert!(
            !canonical.contains(&temp.path().to_string_lossy().replace('\\', "/")),
            "ref must not leak the absolute foreign root: {canonical}"
        );

        let build = build_hierarchy_from_registry_in_project(&registry, root_id, &paths)
            .expect("hierarchy must build from the foreign-root registry");
        let leaf = build
            .nodes
            .iter()
            .find(|n| n.components.mesh_filter.is_some())
            .expect("one primitive leaf");
        assert_eq!(
            normalize(&leaf.components.mesh_filter.as_ref().unwrap().mesh_path),
            "assets/models/tri.glb#mesh/0/primitive/0"
        );
        assert_eq!(
            normalize(
                &leaf
                    .components
                    .mesh_renderer
                    .as_ref()
                    .unwrap()
                    .material_path
            ),
            "assets/models/tri.glb#material/0"
        );
    }
}
