//! P6.6 gameplay messaging on the native Bevy ECS buffered event API.
//!
//! `bevy_ecs 0.16.1` names the buffered API `Event` / `Events<T>` /
//! `EventReader<T>` / `EventWriter<T>` (`Messages`/`MessageReader` do not
//! exist in this version). This module keeps no event queue of its own: it
//! only stores type-erased native registration callbacks in
//! [`crate::runtime::RuntimeRegistration`] and owns the small internal
//! maintenance schedule that runs Bevy's `event_update_system` once per active
//! Running application frame.
//!
//! The maintenance schedule is not a public gameplay phase. It contains the
//! single native exclusive system and is run by
//! [`crate::runtime::GameplayRuntime`] before the Running frame's gameplay
//! phases (`FixedUpdate` batch, `Update`, `PostUpdate`), including frames with
//! zero fixed ticks. Startup, Pause, Resume and Step never update the message
//! buffers.

use bevy_ecs::event::{Event, EventRegistry, event_update_system};
use bevy_ecs::schedule::{
    ExecutorKind, LogLevel, Schedule, ScheduleBuildError, ScheduleBuildSettings, ScheduleLabel,
};
use bevy_ecs::world::World;
use std::any::{TypeId, type_name};

/// Type-erased recipe entry for one registered native `Event` type.
///
/// The callback only calls `EventRegistry::register_event::<T>`, which
/// initializes `Events<T>` and adds one native buffer-update callback to
/// `EventRegistry`. Registration is applied to each fresh Runtime World before
/// `Startup`; it is never applied to the Editor World.
#[derive(Clone, Copy)]
pub(crate) struct MessageRegistration {
    type_id: TypeId,
    type_name: &'static str,
    install: fn(&mut World),
}

impl MessageRegistration {
    pub(crate) fn new<T: Event>() -> Self {
        fn install<T: Event>(world: &mut World) {
            EventRegistry::register_event::<T>(world);
        }
        Self {
            type_id: TypeId::of::<T>(),
            type_name: type_name::<T>(),
            install: install::<T>,
        }
    }

    pub(crate) fn type_id(&self) -> TypeId {
        self.type_id
    }

    pub(crate) fn type_name(&self) -> &'static str {
        self.type_name
    }

    pub(crate) fn install(&self, world: &mut World) {
        (self.install)(world);
    }
}

/// Private schedule label for the internal message maintenance boundary.
#[derive(ScheduleLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct RuntimeMessageMaintenance;

/// Internal native schedule that runs Bevy's `event_update_system` exactly once
/// per active Running application frame.
///
/// The schedule keeps the native system's `Local<Tick>` state across frames,
/// so change detection and the two-buffer `Events::update` lifecycle stay
/// identical to the upstream Bevy implementation. The label is private: no
/// public gameplay phase is added and user systems cannot register into it.
pub(crate) struct MessageMaintenance {
    schedule: Schedule,
}

impl MessageMaintenance {
    pub(crate) fn new() -> Self {
        let mut schedule = Schedule::new(RuntimeMessageMaintenance);
        schedule.set_executor_kind(ExecutorKind::SingleThreaded);
        schedule.set_build_settings(ScheduleBuildSettings {
            ambiguity_detection: LogLevel::Warn,
            ..Default::default()
        });
        schedule.add_systems(event_update_system);
        Self { schedule }
    }

    pub(crate) fn initialize(&mut self, world: &mut World) -> Result<(), ScheduleBuildError> {
        self.schedule.initialize(world)
    }

    pub(crate) fn run(&mut self, world: &mut World) {
        self.schedule.run(world);
    }

    /// P6.7 audit-only: select the executor kind of the internal maintenance
    /// schedule. Production paths always keep `SingleThreaded`.
    pub(crate) fn set_executor_kind_for_audit(&mut self, kind: ExecutorKind) {
        self.schedule.set_executor_kind(kind);
    }

    #[cfg(test)]
    pub(crate) fn system_count(&self) -> usize {
        self.schedule.systems_len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::event::{EventReader, Events};
    use bevy_ecs::system::Res;

    #[derive(Event, Debug, PartialEq)]
    struct TestMessage(u32);

    #[derive(Event, Debug, PartialEq)]
    struct OtherMessage;

    #[derive(bevy_ecs::resource::Resource, Default)]
    struct Seen(Vec<u32>);

    #[test]
    fn message_registration_is_type_erased_but_unique_per_type() {
        let first = MessageRegistration::new::<TestMessage>();
        let again = MessageRegistration::new::<TestMessage>();
        let other = MessageRegistration::new::<OtherMessage>();
        assert_eq!(first.type_id(), again.type_id());
        assert_eq!(first.type_name(), again.type_name());
        assert_ne!(first.type_id(), other.type_id());
        assert!(first.type_name().ends_with("TestMessage"));
    }

    #[test]
    fn installing_a_message_registration_creates_native_events_and_registry() {
        let mut world = World::new();
        assert!(!world.contains_resource::<Events<TestMessage>>());
        assert!(!world.contains_resource::<EventRegistry>());

        MessageRegistration::new::<TestMessage>().install(&mut world);

        assert!(world.contains_resource::<Events<TestMessage>>());
        assert!(world.contains_resource::<EventRegistry>());
        assert!(!world.contains_resource::<Events<OtherMessage>>());
    }

    #[test]
    fn maintenance_schedule_contains_one_native_event_update_system() {
        let maintenance = MessageMaintenance::new();
        assert_eq!(maintenance.system_count(), 1);
    }

    #[test]
    fn maintenance_advances_native_event_lifetime_once_per_run() {
        let mut world = World::new();
        EventRegistry::register_event::<TestMessage>(&mut world);
        world.insert_resource(Seen::default());
        let mut maintenance = MessageMaintenance::new();
        maintenance.initialize(&mut world).expect("initialize");

        // Native reader system param observes the buffer lifetime.
        let mut reader_schedule = Schedule::default();
        reader_schedule.add_systems(
            |mut reader: EventReader<TestMessage>, mut seen: bevy_ecs::system::ResMut<Seen>| {
                for message in reader.read() {
                    seen.0.push(message.0);
                }
            },
        );
        world
            .resource_mut::<Events<TestMessage>>()
            .send(TestMessage(1));

        // First maintenance moves the message sent before it into the older
        // buffer; it stays readable for one update boundary.
        maintenance.run(&mut world);
        reader_schedule.run(&mut world);
        assert_eq!(world.resource::<Seen>().0, vec![1]);
        assert_eq!(world.resource::<Events<TestMessage>>().len(), 1);

        // A new message sent afterwards shares the newer buffer. The second
        // maintenance drops TestMessage(1) and keeps TestMessage(2).
        world
            .resource_mut::<Events<TestMessage>>()
            .send(TestMessage(2));
        maintenance.run(&mut world);
        reader_schedule.run(&mut world);
        assert_eq!(world.resource::<Seen>().0, vec![1, 2]);
        assert_eq!(world.resource::<Events<TestMessage>>().len(), 1);

        // Third maintenance drops the last buffered message and the reader has
        // nothing new to read.
        maintenance.run(&mut world);
        reader_schedule.run(&mut world);
        assert_eq!(world.resource::<Seen>().0, vec![1, 2]);
        assert_eq!(world.resource::<Events<TestMessage>>().len(), 0);

        let _: Option<Res<Events<TestMessage>>> = None;
        let _ = OtherMessage;
    }
}
