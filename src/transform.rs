use bevy_ecs::{component::Component, entity::Entity, world::World};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    pub fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            ..Self::default()
        }
    }
    pub fn matrix(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct Parent(pub Entity);

#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct GlobalTransform(pub Mat4);

impl Default for GlobalTransform {
    fn default() -> Self {
        Self(Mat4::IDENTITY)
    }
}

/// Why a `Parent` chain fails to produce a valid global transform.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HierarchyBreak {
    /// `Parent` entity no longer exists.
    Orphan,
    /// Entity is its own parent.
    SelfParent,
    /// Ancestor chain loops.
    Cycle,
    /// An ancestor (or the entity itself) has no `Transform`.
    MissingTransform,
}

impl HierarchyBreak {
    fn tag(self) -> u8 {
        match self {
            HierarchyBreak::Orphan => 1,
            HierarchyBreak::SelfParent => 2,
            HierarchyBreak::Cycle => 3,
            HierarchyBreak::MissingTransform => 4,
        }
    }
    fn label(self) -> &'static str {
        match self {
            HierarchyBreak::Orphan => "orphan Parent (parent entity missing)",
            HierarchyBreak::SelfParent => "entity is its own parent",
            HierarchyBreak::Cycle => "parent cycle",
            HierarchyBreak::MissingTransform => "ancestor without Transform",
        }
    }
}

/// Classify why `entity` did not receive a valid global transform by
/// walking its ancestor chain. Returns `(reason, break_entity,
/// related_parent)` where `break_entity` is the node at which the
/// chain breaks (shared by the whole affected subtree, which the
/// diagnostic dedup relies on). `None` means the chain reaches a
/// valid root — the entity should have propagated.
fn classify_hierarchy_break(
    world: &World,
    entity: Entity,
) -> Option<(HierarchyBreak, Entity, Option<Entity>)> {
    let mut path: Vec<Entity> = Vec::new();
    let mut current = entity;
    loop {
        if let Some(pos) = path.iter().position(|&e| e == current) {
            // Cycle members are path[pos..]; key the diagnostic on the
            // smallest-bits member so every start point dedups together.
            let break_entity = *path[pos..]
                .iter()
                .min_by_key(|e| e.to_bits())
                .expect("cycle slice is non-empty");
            return Some((HierarchyBreak::Cycle, break_entity, None));
        }
        path.push(current);
        if world.get::<Transform>(current).is_none() {
            return Some((HierarchyBreak::MissingTransform, current, None));
        }
        match world.get::<Parent>(current) {
            None => return None,
            Some(parent) if parent.0 == current => {
                return Some((HierarchyBreak::SelfParent, current, Some(parent.0)));
            }
            Some(parent) => {
                if world.get_entity(parent.0).is_err() {
                    return Some((HierarchyBreak::Orphan, current, Some(parent.0)));
                }
                current = parent.0;
            }
        }
    }
}

/// Dedup for hierarchy diagnostics: propagation runs every frame, so
/// each distinct break (entity × related parent × reason) warns once
/// until the break entity propagates validly again.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct HierarchyWarningKey {
    break_entity: u64,
    related: u64,
    reason: u8,
}

fn hierarchy_warnings() -> &'static std::sync::Mutex<std::collections::HashSet<HierarchyWarningKey>>
{
    static WARNINGS: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashSet<HierarchyWarningKey>>,
    > = std::sync::OnceLock::new();
    WARNINGS.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
}

fn warn_hierarchy_break_once(
    reason: HierarchyBreak,
    break_entity: Entity,
    related: Option<Entity>,
    affected: Entity,
) {
    let key = HierarchyWarningKey {
        break_entity: break_entity.to_bits(),
        related: related.map(|e| e.to_bits()).unwrap_or(0),
        reason: reason.tag(),
    };
    let mut warnings = hierarchy_warnings()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if warnings.insert(key) {
        tracing::warn!(
            "broken hierarchy for entity {affected:?}: {} at {break_entity:?} (related: {related:?}); \
             stale GlobalTransform removed",
            reason.label()
        );
    }
}

fn clear_hierarchy_warnings_for(entity: Entity) {
    let mut warnings = hierarchy_warnings()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    warnings.retain(|key| key.break_entity != entity.to_bits());
}

/// Propagate global transforms from roots to descendants (iterative,
/// explicit stack — deep hierarchies cannot overflow the call stack).
///
/// Policy: a chain is valid only when every ancestor, including the
/// entity itself, exists and carries a `Transform` (the scene format
/// requires `Transform` on every persisted entity, so a transform-less
/// ancestor is a broken link, never an implicit identity). Entities
/// whose chain is broken (orphan, self-parent, cycle, transform-less
/// ancestor) receive NO `GlobalTransform`: any pre-existing component
/// is removed rather than left rendering a stale pose, and the break
/// is diagnosed once per distinct cause. Valid branches are always
/// propagated independently of broken ones.
pub fn propagate_transforms(world: &mut World) {
    let roots: Vec<Entity> = world
        .query_filtered::<Entity, (
            bevy_ecs::query::With<Transform>,
            bevy_ecs::query::Without<Parent>,
        )>()
        .iter(world)
        .collect();

    let mut seen: std::collections::HashSet<Entity> = std::collections::HashSet::new();
    let mut propagated: std::collections::HashSet<Entity> = std::collections::HashSet::new();
    let mut stack: Vec<(Entity, Mat4)> = roots
        .into_iter()
        .rev()
        .map(|root| (root, Mat4::IDENTITY))
        .collect();

    while let Some((entity, parent_global)) = stack.pop() {
        if !seen.insert(entity) {
            continue;
        }
        let Some(local) = world.get::<Transform>(entity).copied() else {
            // Child without Transform: broken branch root. Its subtree
            // is not expanded; cleanup + diagnosis happen below.
            continue;
        };
        let global = parent_global * local.matrix();
        if let Some(mut component) = world.get_mut::<GlobalTransform>(entity) {
            component.0 = global;
        } else {
            world.entity_mut(entity).insert(GlobalTransform(global));
        }
        propagated.insert(entity);
        clear_hierarchy_warnings_for(entity);
        let children: Vec<Entity> = world
            .query::<(Entity, &Parent)>()
            .iter(world)
            .filter_map(|(child, child_parent)| (child_parent.0 == entity).then_some(child))
            .collect();
        for child in children.into_iter().rev() {
            stack.push((child, global));
        }
    }

    // Remove stale GlobalTransforms anywhere the chain is broken, and
    // diagnose each affected entity (deduped per break cause).
    let mut affected: Vec<Entity> = world
        .query::<(Entity, &GlobalTransform)>()
        .iter(world)
        .filter_map(|(e, _)| (!propagated.contains(&e)).then_some(e))
        .collect();
    for entity in &affected {
        world.entity_mut(*entity).remove::<GlobalTransform>();
    }
    let unpropagated_with_transform: Vec<Entity> = world
        .query::<(Entity, &Transform)>()
        .iter(world)
        .filter_map(|(e, _)| (!propagated.contains(&e)).then_some(e))
        .collect();
    for entity in unpropagated_with_transform {
        if !affected.contains(&entity) {
            affected.push(entity);
        }
    }
    for entity in affected {
        if let Some((reason, break_entity, related)) = classify_hierarchy_break(world, entity) {
            warn_hierarchy_break_once(reason, break_entity, related, entity);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_child_world_transform_propagates() {
        let mut world = World::new();
        let parent = world
            .spawn((Transform::from_translation(Vec3::new(10.0, 0.0, 0.0)),))
            .id();
        let child = world
            .spawn((
                Transform::from_translation(Vec3::new(2.0, 3.0, 0.0)),
                Parent(parent),
            ))
            .id();
        propagate_transforms(&mut world);
        let position = world
            .get::<GlobalTransform>(child)
            .unwrap()
            .0
            .transform_point3(Vec3::ZERO);
        assert_eq!(position, Vec3::new(12.0, 3.0, 0.0));
    }

    fn at(x: f32) -> Transform {
        Transform::from_translation(Vec3::new(x, 0.0, 0.0))
    }

    fn seed_stale(world: &mut World, entity: Entity) {
        world
            .entity_mut(entity)
            .insert(GlobalTransform(Mat4::from_translation(Vec3::new(
                999.0, 999.0, 999.0,
            ))));
    }

    fn global_x(world: &World, entity: Entity) -> Option<f32> {
        world
            .get::<GlobalTransform>(entity)
            .map(|g| g.0.transform_point3(Vec3::ZERO).x)
    }

    #[test]
    fn root_and_multilevel_descendants_update() {
        let mut world = World::new();
        let root = world.spawn((at(10.0),)).id();
        let child = world.spawn((at(1.0), Parent(root))).id();
        let grandchild = world.spawn((at(2.0), Parent(child))).id();

        propagate_transforms(&mut world);
        assert_eq!(global_x(&world, root), Some(10.0));
        assert_eq!(global_x(&world, child), Some(11.0));
        assert_eq!(global_x(&world, grandchild), Some(13.0));
    }

    #[test]
    fn orphan_parent_removes_stale_global_and_valid_branch_survives() {
        let mut world = World::new();
        let root = world.spawn((at(10.0),)).id();
        let valid_child = world.spawn((at(1.0), Parent(root))).id();

        let gone = world.spawn((at(5.0),)).id();
        let orphan = world.spawn((at(2.0), Parent(gone))).id();
        let orphan_child = world.spawn((at(3.0), Parent(orphan))).id();
        seed_stale(&mut world, orphan);
        seed_stale(&mut world, orphan_child);
        world.despawn(gone);

        propagate_transforms(&mut world);
        assert_eq!(global_x(&world, valid_child), Some(11.0));
        assert_eq!(
            global_x(&world, orphan),
            None,
            "stale GlobalTransform must be removed for orphans"
        );
        assert_eq!(global_x(&world, orphan_child), None);
    }

    #[test]
    fn self_parent_removes_stale_global() {
        let mut world = World::new();
        let entity = world.spawn((at(4.0),)).id();
        world.entity_mut(entity).insert(Parent(entity));
        seed_stale(&mut world, entity);

        propagate_transforms(&mut world);
        assert_eq!(global_x(&world, entity), None);
    }

    #[test]
    fn two_node_cycle_removes_stale_globals() {
        let mut world = World::new();
        let a = world.spawn((at(1.0),)).id();
        let b = world.spawn((at(2.0), Parent(a))).id();
        world.entity_mut(a).insert(Parent(b));
        seed_stale(&mut world, a);
        seed_stale(&mut world, b);
        let root = world.spawn((at(7.0),)).id();

        propagate_transforms(&mut world);
        assert_eq!(global_x(&world, a), None);
        assert_eq!(global_x(&world, b), None);
        assert_eq!(global_x(&world, root), Some(7.0));
    }

    #[test]
    fn parent_without_transform_breaks_subtree() {
        let mut world = World::new();
        let root = world.spawn((at(10.0),)).id();
        // Transform-less parent with a stale global.
        let parent = world.spawn(()).id();
        seed_stale(&mut world, parent);
        let child = world.spawn((at(1.0), Parent(parent))).id();
        seed_stale(&mut world, child);
        let grandchild = world.spawn((at(2.0), Parent(child))).id();
        seed_stale(&mut world, grandchild);

        propagate_transforms(&mut world);
        assert_eq!(global_x(&world, root), Some(10.0));
        assert_eq!(global_x(&world, parent), None);
        assert_eq!(
            global_x(&world, child),
            None,
            "descendant of transform-less parent must not keep stale pose"
        );
        assert_eq!(global_x(&world, grandchild), None);
    }

    #[test]
    fn transformless_mid_chain_breaks_below_valid_root() {
        let mut world = World::new();
        let root = world.spawn((at(10.0),)).id();
        let mid = world.spawn((Parent(root),)).id();
        let leaf = world.spawn((at(1.0), Parent(mid))).id();
        seed_stale(&mut world, leaf);

        propagate_transforms(&mut world);
        assert_eq!(global_x(&world, root), Some(10.0));
        assert_eq!(global_x(&world, mid), None);
        assert_eq!(global_x(&world, leaf), None);
    }

    #[test]
    fn recovery_after_fixing_parent_restores_global() {
        let mut world = World::new();
        let gone = world.spawn((at(5.0),)).id();
        let orphan = world.spawn((at(2.0), Parent(gone))).id();
        seed_stale(&mut world, orphan);
        world.despawn(gone);

        propagate_transforms(&mut world);
        assert_eq!(global_x(&world, orphan), None);

        // Detach the orphan (now a root): next propagation is valid.
        world.entity_mut(orphan).remove::<Parent>();
        propagate_transforms(&mut world);
        assert_eq!(global_x(&world, orphan), Some(2.0));
    }

    #[test]
    fn deep_chain_propagates_without_stack_overflow() {
        let mut world = World::new();
        let mut parent = world.spawn((at(1.0),)).id();
        for _ in 0..300 {
            parent = world.spawn((at(1.0), Parent(parent))).id();
        }
        propagate_transforms(&mut world);
        assert_eq!(global_x(&world, parent), Some(301.0));
    }
}
