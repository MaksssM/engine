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

    /// Validate the command against the current world before execution.
    ///
    /// `HistoryManager::push`/`redo` refuse commands whose validation
    /// fails (nothing is executed or recorded), so an invalid command
    /// can never masquerade as a successful history entry. Direct
    /// `execute` callers should treat a failed validation as "do not
    /// run"; implementations also re-check defensively in `execute`.
    fn validate(&self, _world: &World) -> Result<(), String> {
        Ok(())
    }

    /// Execute the command on the given world.
    ///
    /// Returns `Err` when the operation could not be applied (missing
    /// entity/component, registry conflict, ...). Implementations must
    /// leave the world unchanged on failure where feasible; callers
    /// must not treat a failed command as an applied one.
    fn execute(&mut self, world: &mut World) -> Result<(), String>;

    /// Undo the command, restoring the previous state.
    ///
    /// Returns `Err` when the inverse operation could not be applied.
    /// `HistoryManager` keeps the command on its stack on failure so
    /// the operation can be retried or diagnosed instead of silently
    /// moving to the redo stack.
    fn undo(&mut self, world: &mut World) -> Result<(), String>;

    /// Redo the command. Defaults to re-executing.
    fn redo(&mut self, world: &mut World) -> Result<(), String> {
        self.execute(world)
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
    ///
    /// Returns `Err` (and records nothing) when validation refuses the
    /// command or execution fails: a failed command must never appear
    /// as a successful history entry. The redo stack is cleared only
    /// after a successful execution.
    pub fn push(&mut self, mut command: Box<dyn Command>, world: &mut World) -> Result<(), String> {
        let name = command.name().to_string();
        if let Err(e) = command.validate(world) {
            tracing::error!("command '{name}' refused: {e}");
            return Err(format!("command '{name}' refused: {e}"));
        }
        if let Err(e) = command.execute(world) {
            tracing::error!("command '{name}' failed: {e}");
            return Err(format!("command '{name}' failed: {e}"));
        }

        self.undo_stack.push(command);

        // Clear redo stack when a new command is executed
        self.redo_stack.clear();

        self.trim_stacks();
        Ok(())
    }

    /// Enforce `capacity` on *both* stacks (the field contract is
    /// "maximum number of commands to keep in each stack"). Oldest
    /// entries are dropped first: front of the undo stack, front of
    /// the redo stack (the end popped by `redo` stays newest).
    fn trim_stacks(&mut self) {
        while self.undo_stack.len() > self.capacity {
            self.undo_stack.remove(0);
        }
        while self.redo_stack.len() > self.capacity {
            self.redo_stack.remove(0);
        }
    }

    /// Undo the last command.
    /// Returns the name of the undone command, or None if nothing to undo.
    ///
    /// On failure the command is restored to the undo stack (not moved
    /// to redo) and `Err` is returned, so the failure is visible and
    /// the operation stays retryable instead of being silently lost.
    pub fn undo(&mut self, world: &mut World) -> Result<Option<String>, String> {
        let Some(mut command) = self.undo_stack.pop() else {
            return Ok(None);
        };
        let name = command.name().to_string();
        match command.undo(world) {
            Ok(()) => {
                self.redo_stack.push(command);
                self.trim_stacks();
                Ok(Some(name))
            }
            Err(e) => {
                tracing::error!("undo of '{name}' failed: {e}");
                self.undo_stack.push(command);
                Err(format!("undo of '{name}' failed: {e}"))
            }
        }
    }

    /// Redo the last undone command.
    /// Returns the name of the redone command, or None if nothing to redo.
    ///
    /// On validation or execution failure the command is restored to
    /// the redo stack and `Err` is returned (previously it was dropped
    /// with only a log line, losing the operation silently).
    pub fn redo(&mut self, world: &mut World) -> Result<Option<String>, String> {
        let Some(mut command) = self.redo_stack.pop() else {
            return Ok(None);
        };
        let name = command.name().to_string();
        // The world may have changed (outside history) since undo;
        // re-validate instead of blindly re-applying.
        if let Err(e) = command.validate(world) {
            tracing::error!("redo of '{name}' refused: {e}");
            self.redo_stack.push(command);
            return Err(format!("redo of '{name}' refused: {e}"));
        }
        match command.redo(world) {
            Ok(()) => {
                self.undo_stack.push(command);
                self.trim_stacks();
                Ok(Some(name))
            }
            Err(e) => {
                tracing::error!("redo of '{name}' failed: {e}");
                self.redo_stack.push(command);
                Err(format!("redo of '{name}' failed: {e}"))
            }
        }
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

    /// Set a new capacity (truncates both stacks if the new capacity
    /// is smaller than their current lengths).
    pub fn set_capacity(&mut self, new_capacity: usize) {
        self.capacity = new_capacity;
        self.trim_stacks();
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

    fn execute(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(mut t) = world.get_mut::<Transform>(self.entity) {
            *t = self.new_transform;
            Ok(())
        } else {
            Err(format!("entity {:?} has no Transform", self.entity))
        }
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(mut t) = world.get_mut::<Transform>(self.entity) {
            *t = self.old_transform;
            Ok(())
        } else {
            Err(format!("entity {:?} has no Transform", self.entity))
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

    fn validate(&self, world: &World) -> Result<(), String> {
        // A freshly spawned entity has no descendants and cannot be
        // its own ancestor, so no cycle check is needed — but the
        // requested parent must exist at execution time.
        if let Some(parent) = self.parent
            && world.get_entity(parent).is_err()
        {
            return Err(format!("parent entity {parent:?} does not exist"));
        }
        Ok(())
    }

    fn execute(&mut self, world: &mut World) -> Result<(), String> {
        if self.executed {
            return Ok(());
        }
        // Defensive re-check for direct execute() callers: refuse to
        // spawn at all rather than attach to a missing parent.
        if let Err(e) = self.validate(world) {
            return Err(format!("Spawn Entity refused: {e}"));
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
                if let Err(e) = registry.register(uid, new_entity) {
                    drop(registry);
                    world.despawn(new_entity);
                    return Err(format!(
                        "Spawn Entity failed: could not register persistent UID {uid:?}: {e:?}"
                    ));
                }
            }
        }

        self.entity = Some(new_entity);
        self.executed = true;
        Ok(())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if !self.executed {
            return Ok(());
        }
        if let Some(entity) = self.entity {
            if let Some(uid) = self.uid {
                if let Some(mut registry) = world.get_resource_mut::<PersistentIdRegistry>() {
                    registry.unregister(uid);
                }
            }
            // bevy 0.16 despawn returns bool, not Result; an already-gone
            // entity already satisfies the undo end-state (absent).
            world.despawn(entity);
            self.entity = None;
        }
        self.executed = false;
        Ok(())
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

/// Validate a spawn-hierarchy node graph before anything is spawned:
/// every `parent_index` must be in range, must not be the node itself,
/// the parent graph must be acyclic (three-color walk, iterative),
/// and any effective `external_parent` (no internal parent overriding
/// it) must reference an existing entity.
fn validate_model_node_graph(nodes: &[ModelNodeDesc], world: &World) -> Result<(), String> {
    for (i, node) in nodes.iter().enumerate() {
        if let Some(parent_idx) = node.parent_index {
            if parent_idx >= nodes.len() {
                return Err(format!(
                    "node {i} ('{}') has parent_index {parent_idx} out of range ({} nodes)",
                    node.name,
                    nodes.len()
                ));
            }
            if parent_idx == i {
                return Err(format!("node {i} ('{}') is its own parent", node.name));
            }
        } else if let Some(external) = node.external_parent
            && world.get_entity(external).is_err()
        {
            return Err(format!(
                "node {i} ('{}') has external_parent {external:?} which does not exist",
                node.name
            ));
        }
    }

    // Three-color cycle detection over the parent-index graph.
    const DONE: u8 = 2;
    let mut state = vec![0u8; nodes.len()];
    for start in 0..nodes.len() {
        if state[start] == DONE {
            continue;
        }
        let mut path: Vec<usize> = Vec::new();
        let mut current = Some(start);
        while let Some(idx) = current {
            match state[idx] {
                DONE => break,
                1 => {
                    return Err(format!(
                        "parent_index graph contains a cycle involving node {idx} ('{}')",
                        nodes[idx].name
                    ));
                }
                _ => {
                    state[idx] = 1;
                    path.push(idx);
                    current = nodes[idx].parent_index;
                }
            }
        }
        for idx in path {
            state[idx] = DONE;
        }
    }
    Ok(())
}

impl Command for SpawnModelHierarchyCommand {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        "Spawn imported model hierarchy into the scene"
    }

    fn validate(&self, world: &World) -> Result<(), String> {
        validate_model_node_graph(&self.nodes, world)
    }

    fn execute(&mut self, world: &mut World) -> Result<(), String> {
        if self.executed {
            return Ok(());
        }
        // Validate the whole graph before the first spawn so an
        // invalid hierarchy can never leak partial entities.
        if let Err(e) = self.validate(world) {
            return Err(format!("Spawn Model Hierarchy refused: {e}"));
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
                if let Err(e) = registry.register(uid, entity) {
                    drop(registry);
                    world.despawn(entity);
                    for spawned in new_entities.drain(..).rev() {
                        if let Some(old_uid) = world.get::<Uid>(spawned).copied()
                            && let Some(mut registry) =
                                world.get_resource_mut::<PersistentIdRegistry>()
                        {
                            registry.unregister(old_uid);
                        }
                        world.despawn(spawned);
                    }
                    return Err(format!(
                        "Spawn Model Hierarchy failed: could not register UID for node '{}': {e:?}",
                        node.name
                    ));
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
        Ok(())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if !self.executed {
            return Ok(());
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
        Ok(())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Source path relative to `root` when it lives under it, verbatim
/// otherwise. Delegates to [`crate::project_paths::project_relative_path_with_root`],
/// which compares both sides lexically and then after resolving
/// existing ancestors, so registry sources registered under a
/// non-canonical spelling of the same explicit root (Windows 8.3
/// short names, junctions/symlinks, verbatim prefixes, case) still
/// yield project-relative canonical refs. Paths outside the root
/// stay absolute; no CWD is consulted.
pub(crate) fn project_relative_path_with_root(path: &Path, root: &Path) -> PathBuf {
    crate::project_paths::project_relative_path_with_root(path, root)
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
    // Iterative DFS with an explicit stack (enter/exit frames) so deep
    // asset hierarchies cannot overflow the call stack. Emission order
    // and the ancestor-stack cycle guard match the former recursion:
    // a node already on the ancestor path skips its subtree, while the
    // same node reached via a sibling subtree is emitted again.
    enum Frame {
        Enter(AssetId, usize),
        Exit(AssetId),
    }

    fn emit_node<FNode, FLeaf>(
        node_id: AssetId,
        parent_idx: usize,
        get_node: &FNode,
        resolve_leaf: &mut FLeaf,
        nodes: &mut Vec<ModelNodeDesc>,
        diagnostics: &mut Vec<String>,
        ancestor_stack: &[AssetId],
        work: &mut Vec<Frame>,
    ) -> Result<bool, String>
    where
        FNode: Fn(AssetId) -> Option<NodeData>,
        FLeaf: FnMut(AssetId, &mut Vec<String>) -> Result<Option<HierarchyLeaf>, String>,
    {
        if ancestor_stack.contains(&node_id) {
            diagnostics.push(format!("cycle detected at node {node_id}; subtree skipped"));
            return Ok(false);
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

        work.push(Frame::Exit(node_id));
        for child in data.children.iter().rev() {
            work.push(Frame::Enter(*child, current_idx));
        }
        Ok(true)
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
    let mut ancestor_stack: Vec<AssetId> = Vec::new();
    let mut work: Vec<Frame> = root_nodes
        .iter()
        .rev()
        .map(|id| Frame::Enter(*id, 0))
        .collect();
    while let Some(frame) = work.pop() {
        match frame {
            Frame::Enter(node_id, parent_idx) => {
                let emitted = emit_node(
                    node_id,
                    parent_idx,
                    &get_node,
                    &mut resolve_leaf,
                    &mut nodes,
                    &mut diagnostics,
                    &ancestor_stack,
                    &mut work,
                )?;
                if emitted {
                    ancestor_stack.push(node_id);
                }
            }
            Frame::Exit(node_id) => {
                debug_assert_eq!(ancestor_stack.last(), Some(&node_id));
                ancestor_stack.pop();
            }
        }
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

    fn execute(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(mut renderer) = world.get_mut::<MeshRenderer>(self.entity) {
            *renderer = self.new.clone();
            Ok(())
        } else {
            Err(format!("entity {:?} has no MeshRenderer", self.entity))
        }
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(mut renderer) = world.get_mut::<MeshRenderer>(self.entity) {
            *renderer = self.old.clone();
            Ok(())
        } else {
            Err(format!("entity {:?} has no MeshRenderer", self.entity))
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// One of the two [`MeshRenderer`] shadow flags edited by
/// [`SetMeshRendererShadowFlagCommand`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshRendererShadowFlag {
    CastShadows,
    ReceiveShadows,
}

/// Command to flip one [`MeshRenderer`] shadow flag, preserving the
/// material path and the other flag across execute/undo/redo.
pub struct SetMeshRendererShadowFlagCommand {
    entity: Entity,
    flag: MeshRendererShadowFlag,
    old: MeshRenderer,
    new: MeshRenderer,
}

impl SetMeshRendererShadowFlagCommand {
    /// `None` when the entity has no `MeshRenderer` or the target flag
    /// already equals `value`.
    pub fn new(
        world: &World,
        entity: Entity,
        flag: MeshRendererShadowFlag,
        value: bool,
    ) -> Option<Self> {
        let old = world.get::<MeshRenderer>(entity)?.clone();
        let mut new = old.clone();
        match flag {
            MeshRendererShadowFlag::CastShadows => new.cast_shadows = value,
            MeshRendererShadowFlag::ReceiveShadows => new.receive_shadows = value,
        }
        if new == old {
            return None;
        }
        Some(Self {
            entity,
            flag,
            old,
            new,
        })
    }

    pub fn entity(&self) -> Entity {
        self.entity
    }

    pub fn flag(&self) -> MeshRendererShadowFlag {
        self.flag
    }

    pub fn old_value(&self) -> bool {
        match self.flag {
            MeshRendererShadowFlag::CastShadows => self.old.cast_shadows,
            MeshRendererShadowFlag::ReceiveShadows => self.old.receive_shadows,
        }
    }

    pub fn new_value(&self) -> bool {
        match self.flag {
            MeshRendererShadowFlag::CastShadows => self.new.cast_shadows,
            MeshRendererShadowFlag::ReceiveShadows => self.new.receive_shadows,
        }
    }
}

impl Command for SetMeshRendererShadowFlagCommand {
    fn name(&self) -> &str {
        match self.flag {
            MeshRendererShadowFlag::CastShadows => "Set Cast Shadows",
            MeshRendererShadowFlag::ReceiveShadows => "Set Receive Shadows",
        }
    }

    fn description(&self) -> &str {
        "Change a MeshRenderer shadow flag"
    }

    fn validate(&self, world: &World) -> Result<(), String> {
        if world.get::<MeshRenderer>(self.entity).is_some() {
            Ok(())
        } else {
            Err(format!("entity {:?} has no MeshRenderer", self.entity))
        }
    }

    fn execute(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(mut renderer) = world.get_mut::<MeshRenderer>(self.entity) {
            *renderer = self.new.clone();
            Ok(())
        } else {
            Err(format!("entity {:?} has no MeshRenderer", self.entity))
        }
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(mut renderer) = world.get_mut::<MeshRenderer>(self.entity) {
            *renderer = self.old.clone();
            Ok(())
        } else {
            Err(format!("entity {:?} has no MeshRenderer", self.entity))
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

/// Snapshot of one entity in a despawned subtree, in parent-before-child order.
struct DespawnedNode {
    entity: Entity, // Live handle at snapshot time
    uid: Option<Uid>,
    name: Option<String>,
    transform: Option<Transform>,
    /// Parent index inside the same snapshot. `None` means an external parent.
    parent_index: Option<usize>,
    external_parent: Option<Entity>,
    visible: bool,
    locked: bool,
    group: Option<String>,
    components: crate::scene::SerializedComponents,
}

/// Command to despawn an entity and its full descendant subtree.
pub struct DespawnEntityCommand {
    entity: Entity,
    nodes: Vec<DespawnedNode>,
    /// Live handles of the restored subtree, aligned with `nodes`.
    restored: Vec<Entity>,
    executed: bool,
}

impl DespawnEntityCommand {
    pub fn new(world: &mut World, entity: Entity) -> Option<Self> {
        // Collect children recursively, parent-before-child order
        let mut ordered: Vec<Entity> = Vec::new();
        let mut visited = std::collections::HashSet::new();
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(entity);
        while let Some(current) = queue.pop_front() {
            if !visited.insert(current) {
                continue;
            }
            ordered.push(current);
            let children: Vec<Entity> = world
                .query::<(Entity, &Parent)>()
                .iter(world)
                .filter_map(|(child, child_parent)| (child_parent.0 == current).then_some(child))
                .collect();
            for child in children {
                queue.push_back(child);
            }
        }
        if ordered.is_empty() {
            return None;
        }

        // Map every entity to its snapshot index.
        let index_of: std::collections::HashMap<Entity, usize> =
            ordered.iter().enumerate().map(|(i, e)| (*e, i)).collect();

        let mut nodes: Vec<DespawnedNode> = Vec::with_capacity(ordered.len());
        for e in ordered {
            let uid = world.get::<Uid>(e).copied();
            let name = world.get::<Name>(e).map(|n| n.0.clone());
            let transform = world.get::<Transform>(e).copied();
            let visible = world.get::<Visible>(e).map(|v| v.0).unwrap_or(true);
            let locked = world.get::<Locked>(e).map(|l| l.0).unwrap_or(false);
            let group = world.get::<FolderGroup>(e).map(|g| g.0.clone());

            let parent_entity = world.get::<Parent>(e).map(|p| p.0);
            let parent_index = parent_entity.and_then(|p| index_of.get(&p).copied());
            let external_parent = if parent_index.is_some() {
                None
            } else {
                parent_entity
            };

            let mut components = crate::scene::SerializedComponents::default();
            if let Some(mesh_filter) = world.get::<crate::core::components::MeshFilter>(e) {
                components.mesh_filter = Some(mesh_filter.clone());
            }
            if let Some(mesh_renderer) = world.get::<crate::core::components::MeshRenderer>(e) {
                components.mesh_renderer = Some(mesh_renderer.clone());
            }
            if let Some(camera) = world.get::<crate::camera::Camera3D>(e).copied() {
                components.camera = Some(camera);
            }
            if let Some(light) = world.get::<crate::core::components::Light>(e).copied() {
                components.light = Some(light);
            }

            nodes.push(DespawnedNode {
                entity: e,
                uid,
                name,
                transform,
                parent_index,
                external_parent,
                visible,
                locked,
                group,
                components,
            });
        }

        Some(Self {
            entity,
            nodes,
            restored: Vec::new(),
            executed: false,
        })
    }

    /// Despawn the full subtree and unregister all UIDs.
    fn execute_despawn(&mut self, world: &mut World) -> Result<(), String> {
        // Unregister all UIDs in the subtree before despawning.
        for node in &self.nodes {
            if let Some(uid) = node.uid {
                if let Some(mut registry) = world.get_resource_mut::<PersistentIdRegistry>() {
                    registry.unregister(uid);
                }
            }
        }

        // Despawn all nodes in reverse order (children before parents).
        for node in self.nodes.iter().rev() {
            world.despawn(node.entity);
        }

        self.executed = true;
        Ok(())
    }

    /// Restore the full subtree by spawning all nodes again.
    ///
    /// If any UID registration fails, every entity spawned by this
    /// restore is despawned again (rollback) and `Err` is returned, so
    /// a failed undo never leaves a partial, unregistered subtree.
    fn redo_spawn(&mut self, world: &mut World) -> Result<(), String> {
        // Spawn all nodes in parent-before-child order.
        self.restored.clear();
        let mut spawned: Vec<(Entity, Option<Uid>, Option<usize>, Option<Entity>)> =
            Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let mut cmd = world.spawn_empty();
            cmd.insert(Transform::default());

            if let Some(uid) = node.uid {
                cmd.insert(uid);
            }
            if let Some(name) = &node.name {
                cmd.insert(Name(name.clone()));
            }
            if let Some(t) = node.transform {
                cmd.insert(t);
            }
            if node.visible {
                cmd.insert(Visible(true));
            } else {
                cmd.insert(Visible(false));
            }
            if node.locked {
                cmd.insert(Locked(true));
            } else {
                cmd.insert(Locked(false));
            }
            if let Some(group) = &node.group {
                cmd.insert(FolderGroup(group.clone()));
            }

            if let Some(mesh_filter) = &node.components.mesh_filter {
                cmd.insert(mesh_filter.clone());
            }
            if let Some(mesh_renderer) = &node.components.mesh_renderer {
                cmd.insert(mesh_renderer.clone());
            }
            if let Some(camera) = node.components.camera {
                cmd.insert(camera);
            }
            if let Some(light) = node.components.light {
                cmd.insert(light);
            }

            let new_entity = cmd.id();
            spawned.push((
                new_entity,
                node.uid,
                node.parent_index,
                node.external_parent,
            ));
        }

        // Register UIDs and set parent relationships after all spawns.
        let mut register_failures: Vec<String> = Vec::new();
        for &(new_entity, uid, parent_index, external_parent) in &spawned {
            // Unregister old mapping if it exists (collision case)
            if let Some(uid) = uid {
                if let Some(mut registry) = world.get_resource_mut::<PersistentIdRegistry>() {
                    registry.unregister(uid);
                }
            }

            // Restore parent relationship
            if let Some(parent_idx) = parent_index {
                if let Some(&parent) = self.restored.get(parent_idx) {
                    world.entity_mut(new_entity).insert(Parent(parent));
                }
            } else if let Some(parent) = external_parent {
                // The external parent may have been despawned since the
                // snapshot; never resurrect a dangling Parent link.
                if world.get_entity(parent).is_ok() {
                    world.entity_mut(new_entity).insert(Parent(parent));
                } else {
                    tracing::warn!(
                        "Despawn undo: external parent {parent:?} no longer \
                         exists; restored entity {:?} stays at root",
                        new_entity
                    );
                }
            }

            // Register in PersistentIdRegistry if we had a UID
            if let Some(uid) = uid {
                if let Some(mut registry) = world.get_resource_mut::<PersistentIdRegistry>() {
                    if let Err(e) = registry.register(uid, new_entity) {
                        register_failures.push(format!("UID {uid:?} -> {new_entity:?}: {e:?}"));
                    }
                }
            }

            self.restored.push(new_entity);
        }

        if !register_failures.is_empty() {
            // Rollback: despawn every restored entity again (children
            // first, i.e. reverse spawn order) and drop their UID
            // registrations so no partial subtree remains.
            for &(entity, uid, _, _) in spawned.iter().rev() {
                if let Some(uid) = uid
                    && let Some(mut registry) = world.get_resource_mut::<PersistentIdRegistry>()
                {
                    registry.unregister(uid);
                }
                world.despawn(entity);
            }
            self.restored.clear();
            return Err(format!(
                "Despawn Entity undo failed: could not register UID(s) [{}]; \
                 the partial restore was rolled back",
                register_failures.join("; ")
            ));
        }

        self.executed = true;
        Ok(())
    }
}

impl Command for DespawnEntityCommand {
    fn name(&self) -> &str {
        "Despawn Entity"
    }

    fn description(&self) -> &str {
        "Delete an entity and all its descendants from the scene"
    }

    fn execute(&mut self, world: &mut World) -> Result<(), String> {
        self.execute_despawn(world)
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if self.executed {
            self.redo_spawn(world)?;
            self.executed = false;
        }
        Ok(())
    }

    fn redo(&mut self, world: &mut World) -> Result<(), String> {
        if !self.executed {
            self.execute_despawn(world)
        } else {
            Ok(())
        }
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

    fn execute(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(mut name) = world.get_mut::<Name>(self.entity) {
            name.0 = self.new_name.clone();
            Ok(())
        } else {
            Err(format!("entity {:?} has no Name", self.entity))
        }
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(mut name) = world.get_mut::<Name>(self.entity) {
            name.0 = self.old_name.clone();
            Ok(())
        } else {
            Err(format!("entity {:?} has no Name", self.entity))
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

/// Validate attaching `entity` under `parent` before any mutation:
/// both entities must exist, `parent` must not be the entity itself,
/// and `parent` must not already be a descendant of `entity` (which
/// would close a cycle). Shared by every Parent-setting command path.
fn validate_parent_link(world: &World, entity: Entity, parent: Entity) -> Result<(), String> {
    if world.get_entity(entity).is_err() {
        return Err(format!("entity {entity:?} does not exist"));
    }
    if parent == entity {
        return Err(format!("entity {entity:?} cannot be its own parent"));
    }
    if world.get_entity(parent).is_err() {
        return Err(format!("parent entity {parent:?} does not exist"));
    }
    if is_descendant(world, parent, entity) {
        return Err(format!(
            "parent {parent:?} is a descendant of {entity:?}; \
             attaching would create a cycle"
        ));
    }
    Ok(())
}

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

    fn validate(&self, world: &World) -> Result<(), String> {
        // Parent is the only hierarchy-bearing addable component: it
        // must never attach an entity to itself, to a descendant
        // (cycle), or to a missing entity.
        match &self.component {
            AddableComponent::Parent(parent) => validate_parent_link(world, self.entity, *parent),
            _ => Ok(()),
        }
    }

    fn execute(&mut self, world: &mut World) -> Result<(), String> {
        if self.added {
            return Ok(());
        }
        if world.get_entity(self.entity).is_err() {
            return Err(format!("entity {:?} does not exist", self.entity));
        }
        // Defensive re-check for direct execute() callers that bypass
        // HistoryManager validation: never mutate on invalid input.
        if let Err(e) = self.validate(world) {
            return Err(format!("Add Component refused: {e}"));
        }
        insert_component(world, self.entity, self.component.clone());
        self.added = true;
        Ok(())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if !self.added {
            return Ok(());
        }
        if world.get_entity(self.entity).is_err() {
            return Err(format!("entity {:?} does not exist", self.entity));
        }
        remove_component(world, self.entity, &self.component);
        self.added = false;
        Ok(())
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

    fn execute(&mut self, world: &mut World) -> Result<(), String> {
        if self.removed {
            return Ok(());
        }
        if world.get_entity(self.entity).is_err() {
            return Err(format!("entity {:?} does not exist", self.entity));
        }
        // Keep the stored value for undo/redo cycles (previously the
        // component was taken on execute, so undo could never restore).
        match &self.component {
            Some(component) => {
                remove_component(world, self.entity, component);
                self.removed = true;
                Ok(())
            }
            None => Err("Remove Component has no stored component".to_string()),
        }
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if !self.removed {
            return Ok(());
        }
        if world.get_entity(self.entity).is_err() {
            return Err(format!("entity {:?} does not exist", self.entity));
        }
        if let Some(component) = self.component.clone() {
            // Restoring a Parent must re-validate against the current
            // world: intervening changes may have made it a cycle. On
            // failure return Err and keep `removed` set, so the history
            // entry stays on the undo stack instead of being silently
            // dropped as if the restore had happened.
            if let AddableComponent::Parent(parent) = &component {
                validate_parent_link(world, self.entity, *parent)
                    .map_err(|e| format!("Remove Component undo refused: {e}"))?;
            }
            insert_component(world, self.entity, component);
        }
        self.removed = false;
        Ok(())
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
        if world.get_entity(entity).is_err() {
            return None;
        }
        // Reject self-parent (None means detach-to-root and is valid)
        // and cycles: new parent must not be a descendant of entity.
        if let Some(parent) = new_parent {
            if parent == entity || world.get_entity(parent).is_err() {
                return None;
            }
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

pub(crate) fn is_descendant(world: &World, entity: Entity, ancestor: Entity) -> bool {
    let mut current = entity;
    let mut visited = std::collections::HashSet::new();
    loop {
        if !visited.insert(current) {
            // Cycle detected - cannot have a valid ancestor relationship
            return false;
        }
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

    fn validate(&self, world: &World) -> Result<(), String> {
        // Re-checked at push/redo time against the CURRENT world: the
        // construction-time check alone goes stale if the hierarchy
        // was mutated outside history in between.
        match self.new_parent {
            Some(parent) => validate_parent_link(world, self.entity, parent),
            None => {
                if world.get_entity(self.entity).is_err() {
                    Err(format!("entity {:?} does not exist", self.entity))
                } else {
                    Ok(())
                }
            }
        }
    }

    fn execute(&mut self, world: &mut World) -> Result<(), String> {
        if self.applied {
            return Ok(());
        }
        if let Err(e) = self.validate(world) {
            return Err(format!("Reparent refused: {e}"));
        }
        set_parent(world, self.entity, self.new_parent);
        self.applied = true;
        Ok(())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if !self.applied {
            return Ok(());
        }
        if world.get_entity(self.entity).is_err() {
            return Err(format!("entity {:?} does not exist", self.entity));
        }
        // Restoring the old parent is only safe if it still exists and
        // cannot close a cycle from the current hierarchy state. If it
        // is unusable, fail loudly (the entry stays on the undo stack)
        // instead of silently detaching the entity to root.
        if let Some(parent) = self.old_parent
            && (world.get_entity(parent).is_err()
                || parent == self.entity
                || is_descendant(world, parent, self.entity))
        {
            return Err(format!(
                "Reparent undo refused: old parent {parent:?} no longer usable"
            ));
        }
        set_parent(world, self.entity, self.old_parent);
        self.applied = false;
        Ok(())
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

/// Command to detach an entity from its parent (making it root-level).
pub struct DetachEntityCommand {
    entity: Entity,
    old_parent: Option<Entity>,
    applied: bool,
}

impl DetachEntityCommand {
    pub fn new(world: &World, entity: Entity) -> Option<Self> {
        let old_parent = world.get::<Parent>(entity).map(|p| p.0);
        if old_parent.is_none() {
            return None; // Already detached
        }
        Some(Self {
            entity,
            old_parent,
            applied: false,
        })
    }
}

impl Command for DetachEntityCommand {
    fn name(&self) -> &str {
        "Detach Entity"
    }

    fn description(&self) -> &str {
        "Detach an entity from its parent"
    }

    fn execute(&mut self, world: &mut World) -> Result<(), String> {
        if self.applied {
            return Ok(());
        }
        if world.get_entity(self.entity).is_err() {
            return Err(format!("entity {:?} no longer exists", self.entity));
        }
        world.entity_mut(self.entity).remove::<Parent>();
        self.applied = true;
        Ok(())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if !self.applied {
            return Ok(());
        }
        // Re-attaching must re-validate: the old parent may have been
        // despawned, or the hierarchy mutated into a cycle meanwhile.
        // LIFO history alone is not a guarantee — check explicitly. On
        // failure `applied` stays set and Err propagates, so the entry
        // remains on the undo stack instead of being silently dropped.
        let Some(parent) = self.old_parent else {
            self.applied = false;
            return Ok(());
        };
        if world.get_entity(self.entity).is_err() {
            return Err(format!("entity {:?} no longer exists", self.entity));
        }
        validate_parent_link(world, self.entity, parent)
            .map_err(|e| format!("Detach undo refused: {e}"))?;
        world.entity_mut(self.entity).insert(Parent(parent));
        self.applied = false;
        Ok(())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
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

    fn validate(&self, world: &World) -> Result<(), String> {
        for cmd in &self.commands {
            cmd.validate(world)
                .map_err(|e| format!("{}: {e}", cmd.name()))?;
        }
        Ok(())
    }

    fn execute(&mut self, world: &mut World) -> Result<(), String> {
        if self.executed {
            return Ok(());
        }
        if let Err(e) = self.validate(world) {
            return Err(format!("Composite command '{}' refused: {e}", self.name));
        }
        for index in 0..self.commands.len() {
            let sub_name = self.commands[index].name().to_string();
            if let Err(e) = self.commands[index].execute(world) {
                // Roll back the subcommands already applied (reverse
                // order) so a failed composite leaves no partial result.
                let mut rollback_failures: Vec<String> = Vec::new();
                for previous in (0..index).rev() {
                    if let Err(rb) = self.commands[previous].undo(world) {
                        rollback_failures.push(format!("{}: {rb}", self.commands[previous].name()));
                    }
                }
                let rollback_note = if rollback_failures.is_empty() {
                    format!("; rolled back {index} subcommand(s)")
                } else {
                    format!(
                        "; rollback of {} subcommand(s) failed: {}",
                        index,
                        rollback_failures.join("; ")
                    )
                };
                return Err(format!(
                    "Composite command '{}' failed at subcommand '{sub_name}': {e}{rollback_note}",
                    self.name
                ));
            }
        }
        self.executed = true;
        Ok(())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if !self.executed {
            return Ok(());
        }
        let mut failures: Vec<String> = Vec::new();
        for cmd in self.commands.iter_mut().rev() {
            if let Err(e) = cmd.undo(world) {
                failures.push(format!("{}: {e}", cmd.name()));
            }
        }
        if !failures.is_empty() {
            // `executed` stays set: the composite is neither fully
            // applied nor fully undone, and the entry stays retryable.
            return Err(format!(
                "Composite command '{}' undo failed: {}",
                self.name,
                failures.join("; ")
            ));
        }
        self.executed = false;
        Ok(())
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
        history
            .push(
                Box::new(SpawnModelHierarchyCommand::new("hierarchy", build.nodes)),
                &mut world,
            )
            .expect("hierarchy spawn push must succeed");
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
    fn shadow_flag_commands_toggle_undo_redo_and_preserve_other_fields() {
        let mut world = World::new();
        let entity = world
            .spawn(crate::core::components::MeshRenderer {
                material_path: "builtin/color".to_string(),
                cast_shadows: true,
                receive_shadows: true,
            })
            .id();
        let other = world
            .spawn(crate::core::components::MeshRenderer {
                material_path: "builtin/red".to_string(),
                cast_shadows: true,
                receive_shadows: true,
            })
            .id();
        let mut history = HistoryManager::default();

        // No-op values create no command.
        assert!(
            SetMeshRendererShadowFlagCommand::new(
                &world,
                entity,
                MeshRendererShadowFlag::CastShadows,
                true
            )
            .is_none()
        );
        assert!(
            SetMeshRendererShadowFlagCommand::new(
                &world,
                entity,
                MeshRendererShadowFlag::ReceiveShadows,
                true
            )
            .is_none()
        );

        // Cast shadows: true -> false, undo, redo.
        let cast_cmd = SetMeshRendererShadowFlagCommand::new(
            &world,
            entity,
            MeshRendererShadowFlag::CastShadows,
            false,
        )
        .expect("cast command");
        assert_eq!(cast_cmd.name(), "Set Cast Shadows");
        assert_eq!(cast_cmd.old_value(), true);
        assert_eq!(cast_cmd.new_value(), false);
        history.push(Box::new(cast_cmd), &mut world).unwrap();
        let mr = world.get::<MeshRenderer>(entity).unwrap();
        assert!(!mr.cast_shadows);
        assert!(mr.receive_shadows, "receive flag must not change");
        assert_eq!(mr.material_path, "builtin/color");
        let other_mr = world.get::<MeshRenderer>(other).unwrap();
        assert!(other_mr.cast_shadows && other_mr.receive_shadows);

        history.undo(&mut world).unwrap();
        let mr = world.get::<MeshRenderer>(entity).unwrap();
        assert!(mr.cast_shadows, "undo restores cast");
        assert!(mr.receive_shadows);
        history.redo(&mut world).unwrap();
        let mr = world.get::<MeshRenderer>(entity).unwrap();
        assert!(!mr.cast_shadows, "redo reapplies cast");
        assert!(mr.receive_shadows);

        // Receive shadows: true -> false, undo, redo.
        let receive_cmd = SetMeshRendererShadowFlagCommand::new(
            &world,
            entity,
            MeshRendererShadowFlag::ReceiveShadows,
            false,
        )
        .expect("receive command");
        assert_eq!(receive_cmd.name(), "Set Receive Shadows");
        history.push(Box::new(receive_cmd), &mut world).unwrap();
        let mr = world.get::<MeshRenderer>(entity).unwrap();
        assert!(!mr.receive_shadows);
        assert!(!mr.cast_shadows, "cast flag must stay as it was");
        assert_eq!(mr.material_path, "builtin/color");
        history.undo(&mut world).unwrap();
        let mr = world.get::<MeshRenderer>(entity).unwrap();
        assert!(mr.receive_shadows, "undo restores receive");
        assert!(!mr.cast_shadows);
        history.redo(&mut world).unwrap();
        let mr = world.get::<MeshRenderer>(entity).unwrap();
        assert!(!mr.receive_shadows, "redo reapplies receive");
        assert!(!mr.cast_shadows);
    }

    #[test]
    fn shadow_flag_command_handles_missing_renderer_and_despawned_entity() {
        let mut world = World::new();
        let without_renderer = world.spawn_empty().id();
        assert!(
            SetMeshRendererShadowFlagCommand::new(
                &world,
                without_renderer,
                MeshRendererShadowFlag::CastShadows,
                false
            )
            .is_none()
        );

        let entity = world
            .spawn(crate::core::components::MeshRenderer::default())
            .id();
        let mut cmd = SetMeshRendererShadowFlagCommand::new(
            &world,
            entity,
            MeshRendererShadowFlag::CastShadows,
            false,
        )
        .expect("command");
        world.despawn(entity);
        assert!(cmd.validate(&world).is_err());
        assert!(cmd.execute(&mut world).is_err());
        assert!(cmd.redo(&mut world).is_err());
        assert!(cmd.undo(&mut world).is_err());

        // History push of a command whose entity vanished is refused and
        // recorded nowhere.
        let live = world
            .spawn(crate::core::components::MeshRenderer::default())
            .id();
        let mut history = HistoryManager::default();
        let stale = SetMeshRendererShadowFlagCommand::new(
            &world,
            live,
            MeshRendererShadowFlag::ReceiveShadows,
            false,
        )
        .expect("command");
        world.despawn(live);
        assert!(history.push(Box::new(stale), &mut world).is_err());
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

    /// Minimal registry with one Model root and its derived primitive
    /// mesh (0/0) registered at `source`, enough for the canonical-ref
    /// probe path used by the `p5441_*` tests below.
    fn canonical_mesh_fixture(source: &Path) -> (AssetRegistry, AssetId) {
        use crate::asset_database::{AssetMetadata, AssetType};
        let root_id = AssetId::new();
        let mesh0 = derive_sub_asset_id(root_id, "mesh", 0, Some(0));
        let mut registry = AssetRegistry::new();
        let meta = |id: AssetId, name: &str, ty: AssetType| {
            AssetMetadata::new(
                id,
                name.to_string(),
                ty,
                source.to_path_buf(),
                PathBuf::from(format!("Imported/{id}.asset")),
            )
        };
        registry.register(meta(root_id, "tri", AssetType::Model), None);
        registry.register(meta(mesh0, "Tri", AssetType::Mesh), None);
        registry.add_dependency(root_id, mesh0);
        (registry, mesh0)
    }

    fn normalized(s: &str) -> String {
        s.replace('\\', "/")
    }

    #[test]
    fn p5441_canonical_refs_agree_for_noncanonical_root_spellings() {
        let temp = tempfile::tempdir().unwrap();
        let raw_root = temp.path().join("long_project_directory_name");
        std::fs::create_dir_all(raw_root.join("assets/models")).unwrap();
        std::fs::write(raw_root.join("assets/models/tri.glb"), b"glb").unwrap();
        let paths = crate::project_paths::ProjectPaths::from_root(&raw_root).unwrap();

        // Alias spelling of the SAME root: Windows 8.3 short path when
        // available, otherwise a junction/symlink. Skip when the
        // environment cannot produce one.
        let mut link_guard: Option<PathBuf> = None;
        #[cfg(windows)]
        let alias_root = match crate::test_support::windows_short_path(&paths.project_root) {
            Some(short) => short,
            None => {
                let link = temp.path().join("proj_alias");
                if !crate::test_support::make_dir_alias(&link, &paths.project_root) {
                    eprintln!("SKIP: no 8.3 short path and no junction available");
                    return;
                }
                link_guard = Some(link.clone());
                link
            }
        };
        #[cfg(not(windows))]
        let alias_root = {
            let link = temp.path().join("proj_alias");
            if !crate::test_support::make_dir_alias(&link, &paths.project_root) {
                eprintln!("SKIP: symlink unavailable");
                return;
            }
            link_guard = Some(link.clone());
            link
        };
        assert_ne!(
            alias_root, paths.project_root,
            "alias spelling must differ from the canonical root"
        );

        let canonical_source = paths.project_root.join("assets/models/tri.glb");
        let alias_source = alias_root.join("assets/models/tri.glb");
        let want = "assets/models/tri.glb#mesh/0/primitive/0";

        let (canon_registry, canon_mesh) = canonical_mesh_fixture(&canonical_source);
        let canon_ref =
            canonical_ref_for_asset_in_project(&canon_registry, canon_mesh, false, &paths)
                .expect("canonical spelling must probe");
        assert_eq!(normalized(&canon_ref), want);

        let (alias_registry, alias_mesh) = canonical_mesh_fixture(&alias_source);
        let alias_ref =
            canonical_ref_for_asset_in_project(&alias_registry, alias_mesh, false, &paths)
                .expect("non-canonical spelling of the same root must still probe");
        assert_eq!(normalized(&alias_ref), want);
        assert_eq!(normalized(&alias_ref), normalized(&canon_ref));
        assert!(
            !alias_ref.contains(&alias_root.to_string_lossy().replace('\\', "/")),
            "ref must not leak the aliased absolute root: {alias_ref}"
        );

        // Both directions normalize to the same project-relative path,
        // including a leaf that does not exist on disk yet.
        assert_eq!(
            project_relative_path_with_root(&alias_source, &paths.project_root),
            PathBuf::from("assets/models/tri.glb")
        );
        assert_eq!(
            project_relative_path_with_root(&canonical_source, &alias_root),
            PathBuf::from("assets/models/tri.glb")
        );
        assert_eq!(
            project_relative_path_with_root(
                &alias_root.join("assets/models/not_yet_exported.glb"),
                &paths.project_root
            ),
            PathBuf::from("assets/models/not_yet_exported.glb")
        );

        if let Some(link) = link_guard {
            crate::test_support::remove_reparse_link(&link);
        }
    }

    #[test]
    fn p5441_canonical_refs_keep_outside_and_traversal_paths_external() {
        let temp = tempfile::tempdir().unwrap();
        let raw_root = temp.path().join("proj");
        std::fs::create_dir_all(raw_root.join("assets/models")).unwrap();
        let paths = crate::project_paths::ProjectPaths::from_root(&raw_root).unwrap();

        let outside_dir = temp.path().join("outside/models");
        std::fs::create_dir_all(&outside_dir).unwrap();
        let outside = outside_dir.join("ext.glb");
        std::fs::write(&outside, b"glb").unwrap();

        assert_eq!(
            project_relative_path_with_root(&outside, &paths.project_root),
            outside,
            "external asset must stay absolute"
        );
        let traversal = paths.project_root.join("..").join("outside/models/ext.glb");
        assert_eq!(
            project_relative_path_with_root(&traversal, &paths.project_root),
            traversal,
            "path traversal leaving the explicit root must stay external"
        );

        let (registry, mesh) = canonical_mesh_fixture(&outside);
        let reference = canonical_ref_for_asset_in_project(&registry, mesh, false, &paths)
            .expect("external asset keeps its existing canonical probe");
        let expected_prefix =
            crate::asset_database::normalize_source_path(&outside.to_string_lossy());
        assert_eq!(
            reference,
            format!("{expected_prefix}#mesh/0/primitive/0"),
            "external canonical ref stays anchored to its absolute source"
        );
        assert!(!reference.starts_with("assets/"));
    }

    #[test]
    fn p5441_reparse_alias_leaving_root_stays_external() {
        let temp = tempfile::tempdir().unwrap();
        let raw_root = temp.path().join("proj");
        std::fs::create_dir_all(raw_root.join("assets")).unwrap();
        let paths = crate::project_paths::ProjectPaths::from_root(&raw_root).unwrap();

        let outside_dir = temp.path().join("outside");
        std::fs::create_dir_all(&outside_dir).unwrap();
        std::fs::write(outside_dir.join("ext.glb"), b"glb").unwrap();
        let link = paths.project_root.join("assets/escape");
        if !crate::test_support::make_dir_alias(&link, &outside_dir) {
            eprintln!("SKIP: cannot create junction/symlink in this environment");
            return;
        }
        let alias_source = link.join("ext.glb");
        assert_eq!(
            project_relative_path_with_root(&alias_source, &paths.project_root),
            alias_source,
            "a reparse alias that leaves the root must not become project-relative"
        );
        let (registry, mesh) = canonical_mesh_fixture(&alias_source);
        let reference = canonical_ref_for_asset_in_project(&registry, mesh, false, &paths)
            .expect("external asset keeps its existing canonical probe");
        assert!(
            !reference.starts_with("assets/escape"),
            "reparse escape must not leak a project-relative ref: {reference}"
        );

        crate::test_support::remove_reparse_link(&link);
    }

    #[test]
    fn p5441_dangling_reparse_inside_root_does_not_become_project_relative() {
        let temp = tempfile::tempdir().unwrap();
        let raw_root = temp.path().join("proj");
        std::fs::create_dir_all(raw_root.join("assets")).unwrap();
        let paths = crate::project_paths::ProjectPaths::from_root(&raw_root).unwrap();
        let link = paths.project_root.join("assets/dangling");
        if !crate::test_support::make_dangling_alias(&link, &temp.path().join("missing_target")) {
            eprintln!("SKIP: cannot create dangling junction/symlink in this environment");
            return;
        }

        let unreachable = link.join("child.glb");
        assert_eq!(
            project_relative_path_with_root(&unreachable, &paths.project_root),
            unreachable,
            "a dangling reparse point must not be treated as a missing component"
        );

        crate::test_support::remove_reparse_link(&link);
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

    #[test]
    fn despawn_entity_removes_full_subtree() {
        use crate::ecs::Name;
        use crate::transform::Parent;

        let mut world = World::new();

        // Create a hierarchy: root -> child -> grandchild
        let root = world
            .spawn((
                Name("root".to_string()),
                Transform::from_translation(Vec3::new(1.0, 0.0, 0.0)),
            ))
            .id();

        let child = world
            .spawn((
                Name("child".to_string()),
                Transform::from_translation(Vec3::new(2.0, 0.0, 0.0)),
                Parent(root),
            ))
            .id();

        let grandchild = world
            .spawn((
                Name("grandchild".to_string()),
                Transform::from_translation(Vec3::new(3.0, 0.0, 0.0)),
                Parent(child),
            ))
            .id();

        // Verify hierarchy exists
        assert!(world.get::<Parent>(child).is_some());
        assert!(world.get::<Parent>(grandchild).is_some());

        // Despawn root (should remove all descendants)
        let cmd = DespawnEntityCommand::new(&mut world, root).unwrap();
        let mut cmd_box: Box<dyn Command> = Box::new(cmd);
        cmd_box.execute(&mut world);

        // All entities in subtree should be gone
        assert!(world.get::<Name>(root).is_none());
        assert!(world.get::<Name>(child).is_none());
        assert!(world.get::<Name>(grandchild).is_none());
    }

    #[test]
    fn detach_entity_removes_parent() {
        use crate::ecs::Name;
        use crate::transform::Parent;

        let mut world = World::new();

        // Create a parent-child relationship: parent -> child
        let parent = world.spawn(Name("parent".to_string())).id();
        let child = world
            .spawn((Name("child".to_string()), Parent(parent)))
            .id();

        // Verify parent relationship exists
        assert!(world.get::<Parent>(child).is_some());

        // Detach the child
        let cmd = DetachEntityCommand::new(&world, child).unwrap();
        let mut cmd_box: Box<dyn Command> = Box::new(cmd);
        cmd_box.execute(&mut world);

        // Child should have no parent now
        assert!(world.get::<Parent>(child).is_none());
    }

    #[test]
    fn detach_entity_undo_restores_parent() {
        use crate::ecs::Name;
        use crate::transform::Parent;

        let mut world = World::new();

        // Create a parent-child relationship: parent -> child
        let parent = world.spawn(Name("parent".to_string())).id();
        let child = world
            .spawn((Name("child".to_string()), Parent(parent)))
            .id();

        // Detach the child
        let cmd = DetachEntityCommand::new(&world, child).unwrap();
        let mut cmd_box: Box<dyn Command> = Box::new(cmd);
        cmd_box.execute(&mut world);

        // Child should have no parent now
        assert!(world.get::<Parent>(child).is_none());

        // Undo should restore parent
        cmd_box.undo(&mut world);
        assert_eq!(world.get::<Parent>(child), Some(&Parent(parent)));
    }

    #[test]
    fn detach_entity_returns_none_if_already_detached() {
        use crate::ecs::Name;

        let mut world = World::new();

        // Create a root entity (no parent)
        let root = world.spawn(Name("root".to_string())).id();

        // Detach command should return None for already-detached entity
        assert!(DetachEntityCommand::new(&world, root).is_none());
    }

    #[test]
    fn is_descendant_detects_cycles() {
        use crate::ecs::Name;
        use crate::transform::Parent;

        let mut world = World::new();

        // Create a cycle: A -> B -> A
        // A's parent is B, B's parent is A - a cycle in the hierarchy
        let a = world.spawn((Name("A".to_string()),)).id();
        let b = world.spawn((Name("B".to_string()), Parent(a))).id();
        world.entity_mut(a).insert(Parent(b));

        // In a cycle, each entity can reach the other via parent traversal.
        // is_descendant should NOT hang or panic on cycles - it should return
        // a result (even if semantically debatable for cycles) by stopping
        // traversal when a visited node is encountered.
        //
        // From A: A's parent is B, so is_descendant(A, B) = true (A reaches B)
        // From B: B's parent is A, so is_descendant(B, A) = true (B reaches A)
        //
        // But if we started from B checking if B is descendant of A:
        // B -> A (first step) -> A == A, so true.
        // However, when we continue from A to B, then try to go back to A,
        // we detect the cycle.

        // The key test: function should terminate without hanging
        let result_ab = is_descendant(&world, a, b);
        let result_ba = is_descendant(&world, b, a);

        // In a 2-node cycle, both can reach each other
        assert!(result_ab, "A should be able to reach B in a cycle");
        assert!(result_ba, "B should be able to reach A in a cycle");
    }

    #[test]
    fn is_descendant_finds_ancestry() {
        use crate::ecs::Name;
        use crate::transform::Parent;

        let mut world = World::new();

        // Create hierarchy: A -> B -> C
        let a = world.spawn(Name("A".to_string())).id();
        let b = world.spawn((Name("B".to_string()), Parent(a))).id();
        let c = world.spawn((Name("C".to_string()), Parent(b))).id();

        assert!(is_descendant(&world, c, a), "C should be descendant of A");
        assert!(is_descendant(&world, b, a), "B should be descendant of A");
        assert!(
            !is_descendant(&world, a, c),
            "A should not be descendant of C"
        );
        assert!(
            !is_descendant(&world, a, b),
            "A should not be descendant of B"
        );
        assert!(
            !is_descendant(&world, b, c),
            "B should not be descendant of C"
        );
    }

    fn test_model_node(
        name: &str,
        parent_index: Option<usize>,
        external_parent: Option<Entity>,
    ) -> ModelNodeDesc {
        ModelNodeDesc {
            name: name.to_string(),
            uid: Uid::new(),
            transform: Transform::default(),
            parent_index,
            external_parent,
            visible: true,
            locked: false,
            group: None,
            components: crate::scene::SerializedComponents::default(),
        }
    }

    fn entity_count(world: &mut World) -> usize {
        world.query::<Entity>().iter(world).count()
    }

    #[test]
    fn add_component_parent_validates_self_descendant_and_missing() {
        let mut world = World::new();
        let root = world.spawn(Name("root".to_string())).id();
        let child = world.spawn((Name("child".to_string()), Parent(root))).id();
        let loner = world.spawn(Name("loner".to_string())).id();

        // Valid parent: loner under root.
        let mut ok = AddComponentCommand::new(loner, AddableComponent::Parent(root));
        assert!(ok.validate(&world).is_ok());
        ok.execute(&mut world);
        assert_eq!(world.get::<Parent>(loner), Some(&Parent(root)));

        // Self-parent: refused, World unchanged.
        let mut selfish = AddComponentCommand::new(loner, AddableComponent::Parent(loner));
        assert!(selfish.validate(&world).is_err());
        selfish.execute(&mut world);
        assert_eq!(world.get::<Parent>(loner), Some(&Parent(root)));

        // Descendant cycle: root under its own child must refuse.
        let mut cyclic = AddComponentCommand::new(root, AddableComponent::Parent(child));
        assert!(cyclic.validate(&world).is_err());
        cyclic.execute(&mut world);
        assert!(world.get::<Parent>(root).is_none());

        // Missing parent entity.
        let ghost = world.spawn(Name("ghost".to_string())).id();
        world.despawn(ghost);
        let mut dangling = AddComponentCommand::new(root, AddableComponent::Parent(ghost));
        assert!(dangling.validate(&world).is_err());
        dangling.execute(&mut world);
        assert!(world.get::<Parent>(root).is_none());
    }

    #[test]
    fn history_push_refuses_invalid_add_component_parent() {
        let mut world = World::new();
        let entity = world.spawn(Name("e".to_string())).id();
        let cmd = AddComponentCommand::new(entity, AddableComponent::Parent(entity));
        let mut history = HistoryManager::default();
        let err = history
            .push(Box::new(cmd), &mut world)
            .expect_err("invalid parent must be refused with an error");
        assert!(
            err.contains("refused"),
            "error must identify the refusal: {err}"
        );
        assert!(
            !history.can_undo(),
            "refused command must not be recorded as executed"
        );
        assert!(world.get::<Parent>(entity).is_none());
    }

    fn push_alternating_transform(
        history: &mut HistoryManager,
        world: &mut World,
        entity: Entity,
        x: f32,
    ) {
        let current = *world
            .get::<Transform>(entity)
            .expect("test entity has a transform");
        let cmd = SetTransformCommand::from_pair(
            entity,
            current,
            Transform::from_translation(Vec3::new(x, 0.0, 0.0)),
        )
        .expect("alternating transform must differ from current");
        history
            .push(Box::new(cmd), world)
            .expect("alternating transform push must succeed");
    }

    fn transform_x(world: &World, entity: Entity) -> Option<f32> {
        world.get::<Transform>(entity).map(|t| t.translation.x)
    }

    #[test]
    fn history_capacity_limits_undo_stack_on_push() {
        let mut world = World::new();
        let e = world.spawn((Name("e".into()), Transform::default())).id();
        let mut history = HistoryManager::new(2);
        push_alternating_transform(&mut history, &mut world, e, 1.0);
        push_alternating_transform(&mut history, &mut world, e, 2.0);
        push_alternating_transform(&mut history, &mut world, e, 1.0);
        assert_eq!(history.undo_count(), 2, "oldest entry must be trimmed");
        assert!(
            history
                .undo(&mut world)
                .expect("undo must succeed")
                .is_some()
        );
        assert!(
            history
                .undo(&mut world)
                .expect("undo must succeed")
                .is_some()
        );
        assert!(
            history
                .undo(&mut world)
                .expect("undo must succeed")
                .is_none(),
            "trimmed entry must not be undoable"
        );
    }

    #[test]
    fn history_capacity_limits_redo_stack_on_undo_and_set_capacity() {
        let mut world = World::new();
        let e = world.spawn((Name("e".into()), Transform::default())).id();
        let mut history = HistoryManager::new(3);
        push_alternating_transform(&mut history, &mut world, e, 1.0);
        push_alternating_transform(&mut history, &mut world, e, 2.0);
        push_alternating_transform(&mut history, &mut world, e, 1.0);
        for _ in 0..3 {
            assert!(
                history
                    .undo(&mut world)
                    .expect("undo must succeed")
                    .is_some()
            );
        }
        assert_eq!(history.redo_count(), 3);
        // Shrinking capacity must trim BOTH stacks.
        history.set_capacity(1);
        assert_eq!(history.undo_count(), 0);
        assert_eq!(history.redo_count(), 1, "redo stack must respect capacity");
        // The surviving redo entry is the most recently undone one.
        assert!(
            history
                .redo(&mut world)
                .expect("redo must succeed")
                .is_some()
        );
        assert_eq!(transform_x(&world, e), Some(1.0));
    }

    #[test]
    fn history_set_capacity_growth_keeps_entries() {
        let mut world = World::new();
        let e = world.spawn((Name("e".into()), Transform::default())).id();
        let mut history = HistoryManager::new(1);
        push_alternating_transform(&mut history, &mut world, e, 1.0);
        push_alternating_transform(&mut history, &mut world, e, 2.0);
        assert_eq!(history.undo_count(), 1);
        history.set_capacity(10);
        push_alternating_transform(&mut history, &mut world, e, 1.0);
        push_alternating_transform(&mut history, &mut world, e, 2.0);
        assert_eq!(history.undo_count(), 3);
    }

    #[test]
    fn history_push_after_undo_clears_redo() {
        let mut world = World::new();
        let e = world.spawn((Name("e".into()), Transform::default())).id();
        let mut history = HistoryManager::new(8);
        push_alternating_transform(&mut history, &mut world, e, 1.0);
        assert!(
            history
                .undo(&mut world)
                .expect("undo must succeed")
                .is_some()
        );
        assert!(history.can_redo());
        push_alternating_transform(&mut history, &mut world, e, 2.0);
        assert!(!history.can_redo(), "new push must clear the redo stack");
        assert!(
            history
                .redo(&mut world)
                .expect("redo must succeed")
                .is_none()
        );
    }

    #[test]
    fn history_empty_undo_redo_return_none() {
        // The editor dirty contract keys off this: None = nothing
        // changed, so dirty must not be set on a no-op Ctrl+Z/Y.
        let mut world = World::new();
        let mut history = HistoryManager::new(8);
        assert!(
            history
                .undo(&mut world)
                .expect("undo must succeed")
                .is_none()
        );
        assert!(
            history
                .redo(&mut world)
                .expect("redo must succeed")
                .is_none()
        );
    }

    #[test]
    fn history_consecutive_undo_redo_roundtrip_restores_values() {
        let mut world = World::new();
        let e = world.spawn((Name("e".into()), Transform::default())).id();
        let mut history = HistoryManager::new(8);
        push_alternating_transform(&mut history, &mut world, e, 1.0);
        push_alternating_transform(&mut history, &mut world, e, 2.0);
        assert_eq!(transform_x(&world, e), Some(2.0));
        assert!(
            history
                .undo(&mut world)
                .expect("undo must succeed")
                .is_some()
        );
        assert_eq!(transform_x(&world, e), Some(1.0));
        assert!(
            history
                .undo(&mut world)
                .expect("undo must succeed")
                .is_some()
        );
        assert_eq!(transform_x(&world, e), Some(0.0));
        assert!(
            history
                .redo(&mut world)
                .expect("redo must succeed")
                .is_some()
        );
        assert_eq!(transform_x(&world, e), Some(1.0));
        assert!(
            history
                .redo(&mut world)
                .expect("redo must succeed")
                .is_some()
        );
        assert_eq!(transform_x(&world, e), Some(2.0));
    }

    #[test]
    fn history_clear_empties_both_stacks_for_scene_transition() {
        let mut world = World::new();
        let e = world.spawn((Name("e".into()), Transform::default())).id();
        let mut history = HistoryManager::new(8);
        push_alternating_transform(&mut history, &mut world, e, 1.0);
        assert!(
            history
                .undo(&mut world)
                .expect("undo must succeed")
                .is_some()
        );
        assert!(history.can_redo());
        history.clear();
        assert!(!history.can_undo());
        assert!(!history.can_redo());
        assert!(
            history
                .undo(&mut world)
                .expect("undo must succeed")
                .is_none()
        );
        assert!(
            history
                .redo(&mut world)
                .expect("redo must succeed")
                .is_none()
        );
    }

    #[test]
    fn remove_component_parent_undo_restores_and_redo_removes() {
        let mut world = World::new();
        let parent = world.spawn(Name("p".to_string())).id();
        let child = world.spawn((Name("c".to_string()), Parent(parent))).id();

        let cmd = RemoveComponentCommand::new(&world, child, AddableComponent::Parent(parent))
            .expect("parent present");
        let mut cmd_box: Box<dyn Command> = Box::new(cmd);
        cmd_box.execute(&mut world);
        assert!(world.get::<Parent>(child).is_none());

        cmd_box.undo(&mut world);
        assert_eq!(world.get::<Parent>(child), Some(&Parent(parent)));

        cmd_box.redo(&mut world);
        assert!(world.get::<Parent>(child).is_none());
    }

    #[test]
    fn spawn_model_hierarchy_rejects_invalid_graphs_without_spawning() {
        let cases: Vec<Vec<ModelNodeDesc>> = vec![
            // Self-parent.
            vec![test_model_node("a", Some(0), None)],
            // Two-node cycle.
            vec![
                test_model_node("a", Some(1), None),
                test_model_node("b", Some(0), None),
            ],
            // Three-node cycle.
            vec![
                test_model_node("a", Some(2), None),
                test_model_node("b", Some(0), None),
                test_model_node("c", Some(1), None),
            ],
            // Out-of-range parent_index.
            vec![test_model_node("a", Some(7), None)],
        ];
        for nodes in cases {
            let mut world = World::new();
            world.insert_resource(PersistentIdRegistry::default());
            let mut cmd = SpawnModelHierarchyCommand::new("bad", nodes);
            assert!(cmd.validate(&world).is_err());
            cmd.execute(&mut world);
            assert_eq!(
                entity_count(&mut world),
                0,
                "invalid graph must spawn nothing (not even partial)"
            );
            assert!(cmd.spawned_entities().is_empty());
        }

        // Dead external parent is rejected the same way.
        let mut world = World::new();
        world.insert_resource(PersistentIdRegistry::default());
        let ghost = world.spawn(Name("ghost".to_string())).id();
        world.despawn(ghost);
        let mut cmd = SpawnModelHierarchyCommand::new(
            "bad-external",
            vec![test_model_node("a", None, Some(ghost))],
        );
        assert!(cmd.validate(&world).is_err());
        cmd.execute(&mut world);
        assert_eq!(entity_count(&mut world), 0);
    }

    #[test]
    fn spawn_entity_with_missing_parent_refuses_to_spawn() {
        let mut world = World::new();
        world.insert_resource(PersistentIdRegistry::default());
        let ghost = world.spawn(Name("ghost".to_string())).id();
        world.despawn(ghost);

        let mut cmd = SpawnEntityCommand::new(
            "orphan",
            Transform::default(),
            Some(ghost),
            crate::scene::SerializedComponents::default(),
            true,
            false,
            None,
        );
        assert!(cmd.validate(&world).is_err());
        cmd.execute(&mut world);
        assert!(cmd.entity().is_none());
        assert_eq!(entity_count(&mut world), 0);
    }

    #[test]
    fn reparent_execute_undo_redo_and_none_parent() {
        let mut world = World::new();
        let p1 = world.spawn(Name("p1".to_string())).id();
        let p2 = world.spawn(Name("p2".to_string())).id();
        let child = world.spawn((Name("c".to_string()), Parent(p1))).id();

        let cmd = ReparentEntityCommand::new(&mut world, child, Some(p2)).expect("valid reparent");
        let mut cmd_box: Box<dyn Command> = Box::new(cmd);
        cmd_box.execute(&mut world);
        assert_eq!(world.get::<Parent>(child), Some(&Parent(p2)));
        cmd_box.undo(&mut world);
        assert_eq!(world.get::<Parent>(child), Some(&Parent(p1)));
        cmd_box.redo(&mut world);
        assert_eq!(world.get::<Parent>(child), Some(&Parent(p2)));

        // Regression: new_parent=None (detach to root) must be accepted.
        assert!(ReparentEntityCommand::new(&mut world, child, None).is_some());
        // Missing parent entity is rejected at construction.
        let ghost = world.spawn(Name("ghost".to_string())).id();
        world.despawn(ghost);
        assert!(ReparentEntityCommand::new(&mut world, child, Some(ghost)).is_none());
        // Self-parent rejected.
        assert!(ReparentEntityCommand::new(&mut world, child, Some(child)).is_none());
    }

    #[test]
    fn reparent_execute_revalidates_stale_construction() {
        let mut world = World::new();
        let root = world.spawn(Name("root".to_string())).id();
        let child = world.spawn((Name("child".to_string()), Parent(root))).id();
        let other = world.spawn(Name("other".to_string())).id();

        // Valid at construction time...
        let cmd = ReparentEntityCommand::new(&mut world, child, Some(other))
            .expect("valid at construction");
        let mut cmd_box: Box<dyn Command> = Box::new(cmd);
        // ...but the hierarchy changes outside history before execute:
        // 'other' becomes a descendant of 'child', so applying the
        // command would create a cycle. Execute must refuse.
        world.entity_mut(other).insert(Parent(child));
        cmd_box.execute(&mut world);
        assert_eq!(
            world.get::<Parent>(child),
            Some(&Parent(root)),
            "stale reparent must leave the previous parent intact"
        );
        assert_eq!(world.get::<Parent>(other), Some(&Parent(child)));
    }

    #[test]
    fn detach_undo_skips_dead_old_parent() {
        let mut world = World::new();
        let parent = world.spawn(Name("p".to_string())).id();
        let child = world.spawn((Name("c".to_string()), Parent(parent))).id();

        let cmd = DetachEntityCommand::new(&world, child).expect("has parent");
        let mut cmd_box: Box<dyn Command> = Box::new(cmd);
        cmd_box.execute(&mut world);
        assert!(world.get::<Parent>(child).is_none());

        world.despawn(parent);
        cmd_box.undo(&mut world);
        assert!(
            world.get::<Parent>(child).is_none(),
            "undo must not resurrect a dangling Parent"
        );
    }

    #[test]
    fn build_hierarchy_core_skips_cycle_and_handles_deep_chain() {
        use std::collections::HashMap;

        let root_id = AssetId::new();
        let node = |i: u32| derive_sub_asset_id(root_id, "node", i, None);
        let identity = || crate::gltf_importer::NodeTransform {
            translation: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            matrix: None,
        };
        let make = |name: &str, children: Vec<AssetId>| NodeData {
            name: name.to_string(),
            transform: identity(),
            mesh: None,
            meshes: Vec::new(),
            skin: None,
            children,
            camera: None,
        };

        // Cycle A -> B -> A: second visit to A is skipped with a diagnostic.
        let (a, b) = (node(0), node(1));
        let mut by_id: HashMap<AssetId, NodeData> = HashMap::new();
        by_id.insert(a, make("A", vec![b]));
        by_id.insert(b, make("B", vec![a]));
        let build = build_hierarchy_core(
            "root".to_string(),
            vec![a],
            |id| by_id.get(&id).cloned(),
            |_, _| Ok(None),
            Vec::new(),
        )
        .expect("cycle must degrade to diagnostic, not error/hang");
        assert_eq!(build.nodes.len(), 3, "root synthetic + A + B");
        assert!(
            build
                .diagnostics
                .iter()
                .any(|d| d.contains("cycle detected")),
            "diagnostics: {:?}",
            build.diagnostics
        );

        // Deep acyclic chain: iterative traversal must not overflow.
        let depth = 1000u32;
        let mut by_id: HashMap<AssetId, NodeData> = HashMap::new();
        for i in 0..depth {
            let children = if i + 1 < depth {
                vec![node(i + 1)]
            } else {
                Vec::new()
            };
            by_id.insert(node(i), make("N", children));
        }
        let build = build_hierarchy_core(
            "root".to_string(),
            vec![node(0)],
            |id| by_id.get(&id).cloned(),
            |_, _| Ok(None),
            Vec::new(),
        )
        .expect("deep chain must build");
        assert_eq!(build.nodes.len(), depth as usize + 1);
        assert!(build.diagnostics.is_empty());
        // Parent links form the chain: last node's parent is second-last.
        let last = build.nodes.len() - 1;
        assert_eq!(build.nodes[last].parent_index, Some(last - 1));
    }

    // --- P5.4.4 failure-injection stubs ---------------------------------
    //
    // Minimal commands whose execute/undo can be made to fail on
    // demand, so composite rollback and HistoryManager retention
    // behavior are tested against real world state, not log text.

    /// Spawns a `Name` entity on execute and despawns it on undo.
    struct SpawnNamed {
        label: String,
        spawned: Option<Entity>,
    }

    impl SpawnNamed {
        fn new(label: &str) -> Self {
            Self {
                label: label.to_string(),
                spawned: None,
            }
        }
    }

    impl Command for SpawnNamed {
        fn name(&self) -> &str {
            &self.label
        }

        fn execute(&mut self, world: &mut World) -> Result<(), String> {
            self.spawned = Some(
                world
                    .spawn((Name(self.label.clone()), Transform::default()))
                    .id(),
            );
            Ok(())
        }

        fn undo(&mut self, world: &mut World) -> Result<(), String> {
            if let Some(entity) = self.spawned.take() {
                let _ = world.despawn(entity);
            }
            Ok(())
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    /// Always fails to execute, without touching the world.
    struct FailExecute {
        label: String,
    }

    impl Command for FailExecute {
        fn name(&self) -> &str {
            &self.label
        }

        fn execute(&mut self, _world: &mut World) -> Result<(), String> {
            Err(format!("injected execute failure in {}", self.label))
        }

        fn undo(&mut self, _world: &mut World) -> Result<(), String> {
            Ok(())
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    /// Executes (spawns) but always fails to undo, leaking its entity.
    struct FailUndo {
        label: String,
        spawned: Option<Entity>,
    }

    impl FailUndo {
        fn new(label: &str) -> Self {
            Self {
                label: label.to_string(),
                spawned: None,
            }
        }
    }

    impl Command for FailUndo {
        fn name(&self) -> &str {
            &self.label
        }

        fn execute(&mut self, world: &mut World) -> Result<(), String> {
            self.spawned = Some(
                world
                    .spawn((Name(self.label.clone()), Transform::default()))
                    .id(),
            );
            Ok(())
        }

        fn undo(&mut self, _world: &mut World) -> Result<(), String> {
            Err(format!("injected undo failure in {}", self.label))
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    fn named_count(world: &mut World) -> usize {
        world.query::<&Name>().iter(world).count()
    }

    #[test]
    fn composite_success_executes_and_undoes_via_history() {
        let mut world = World::new();
        world.insert_resource(PersistentIdRegistry::default());
        let mut history = HistoryManager::new(DEFAULT_HISTORY_CAPACITY);

        let mut composite = CompositeCommand::new("spawn pair");
        composite.add(Box::new(SpawnNamed::new("first")));
        composite.add(Box::new(SpawnNamed::new("second")));

        history
            .push(Box::new(composite), &mut world)
            .expect("composite push must succeed");
        assert_eq!(named_count(&mut world), 2);
        assert_eq!(history.undo_count(), 1);

        let undone = history.undo(&mut world).expect("undo must succeed");
        assert_eq!(undone.as_deref(), Some("spawn pair"));
        assert_eq!(named_count(&mut world), 0);
        assert_eq!(history.redo_count(), 1);
    }

    #[test]
    fn composite_failure_rolls_back_completed_subcommands() {
        let mut world = World::new();
        world.insert_resource(PersistentIdRegistry::default());
        let mut history = HistoryManager::new(DEFAULT_HISTORY_CAPACITY);

        let mut composite = CompositeCommand::new("spawn trio");
        composite.add(Box::new(SpawnNamed::new("first")));
        composite.add(Box::new(SpawnNamed::new("second")));
        composite.add(Box::new(FailExecute {
            label: "third".to_string(),
        }));

        let error = history
            .push(Box::new(composite), &mut world)
            .expect_err("composite with failing third subcommand must be refused");
        assert!(error.contains("'third'"), "names the failure: {error}");
        assert!(
            error.contains("rolled back 2 subcommand(s)"),
            "reports rollback: {error}"
        );
        // No partial result: both spawned entities were rolled back,
        // and nothing was recorded as a successful history entry.
        assert_eq!(named_count(&mut world), 0);
        assert_eq!(history.undo_count(), 0);
        assert_eq!(history.redo_count(), 0);
    }

    #[test]
    fn composite_rollback_failure_is_reported_in_error() {
        let mut world = World::new();
        world.insert_resource(PersistentIdRegistry::default());
        let mut history = HistoryManager::new(DEFAULT_HISTORY_CAPACITY);

        let mut composite = CompositeCommand::new("fragile pair");
        composite.add(Box::new(FailUndo::new("first")));
        composite.add(Box::new(FailExecute {
            label: "second".to_string(),
        }));

        let error = history
            .push(Box::new(composite), &mut world)
            .expect_err("composite must fail");
        assert!(
            error.contains("rollback of 1 subcommand(s) failed"),
            "rollback failure must be explicit: {error}"
        );
        assert!(
            error.contains("injected undo failure in first"),
            "rollback cause preserved: {error}"
        );
        // The editor classifies this marker as a degraded cause
        // (see feedback::degraded_cause_for_error).
        assert!(crate::feedback::degraded_cause_for_error(&error).is_some());
        assert_eq!(history.undo_count(), 0);
    }

    #[test]
    fn failed_execute_is_not_recorded_in_history() {
        let mut world = World::new();
        world.insert_resource(PersistentIdRegistry::default());
        let mut history = HistoryManager::new(DEFAULT_HISTORY_CAPACITY);

        let error = history
            .push(
                Box::new(FailExecute {
                    label: "bad".to_string(),
                }),
                &mut world,
            )
            .expect_err("failed execute must be refused");
        assert!(error.contains("injected execute failure"), "{error}");
        assert_eq!(history.undo_count(), 0);
        assert_eq!(named_count(&mut world), 0);
    }

    #[test]
    fn failed_undo_keeps_command_on_undo_stack() {
        let mut world = World::new();
        world.insert_resource(PersistentIdRegistry::default());
        let mut history = HistoryManager::new(DEFAULT_HISTORY_CAPACITY);

        history
            .push(Box::new(FailUndo::new("stubborn")), &mut world)
            .expect("execute succeeds");
        assert_eq!(history.undo_count(), 1);

        let error = history.undo(&mut world).expect_err("undo must fail");
        assert!(error.contains("injected undo failure"), "{error}");
        // The command stays on the undo stack (retryable); it must
        // not silently move to redo or vanish.
        assert_eq!(history.undo_count(), 1);
        assert_eq!(history.redo_count(), 0);
    }
}
