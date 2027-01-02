use bevy_ecs::{component::Component, entity::Entity, world::World};

pub type EngineEntity = Entity;

#[derive(Component, Clone, Debug, PartialEq)]
pub struct Name(pub String);

impl Default for Name {
    fn default() -> Self {
        Self("entity".into())
    }
}

/// Editor World container.
///
/// Runtime schedules live in `crate::runtime::RuntimeSchedules`; `Ecs` no
/// longer owns a second set of schedules.
#[derive(Default)]
pub struct Ecs {
    pub world: World,
}

impl Ecs {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_resource<R: bevy_ecs::resource::Resource>(&mut self, resource: R) -> &mut Self {
        self.world.insert_resource(resource);
        self
    }

    pub fn resource<R: bevy_ecs::resource::Resource>(&self) -> &R {
        self.world.resource::<R>()
    }

    pub fn resource_mut<R: bevy_ecs::resource::Resource>(
        &mut self,
    ) -> bevy_ecs::change_detection::Mut<'_, R> {
        self.world.resource_mut::<R>()
    }

    pub fn spawn<B: bevy_ecs::bundle::Bundle>(&mut self, bundle: B) -> EngineEntity {
        self.world.spawn(bundle).id()
    }

    pub fn despawn(&mut self, entity: EngineEntity) -> bool {
        self.world.despawn(entity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::component::Component;

    #[derive(Component, PartialEq, Debug)]
    struct Health(u32);

    #[test]
    fn entity_component_flow() {
        let mut ecs = Ecs::new();
        let entity = ecs.spawn((Health(100),));
        assert_eq!(ecs.world.get::<Health>(entity), Some(&Health(100)));
        ecs.world.entity_mut(entity).insert(Health(75));
        assert_eq!(ecs.world.get::<Health>(entity), Some(&Health(75)));
        assert!(ecs.despawn(entity));
        assert!(!ecs.despawn(entity));
    }

    #[test]
    fn container_exposes_resources_and_world_queries() {
        #[derive(bevy_ecs::resource::Resource)]
        struct Counter(u32);

        let mut ecs = Ecs::new();
        ecs.insert_resource(Counter(0));
        ecs.spawn((Health(10),));
        ecs.spawn((Health(20),));
        ecs.resource_mut::<Counter>().0 +=
            ecs.world.query::<&Health>().iter(&ecs.world).count() as u32;
        assert_eq!(ecs.resource::<Counter>().0, 2);
    }
}
