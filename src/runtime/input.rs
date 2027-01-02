//! P6.5 gameplay input: platform collector, `InputFrame`, `FixedInput` and
//! fixed-tick edge latching.
//!
//! The collector is the only place that reads OS/window device events. It
//! keeps the physical device state and builds one gameplay snapshot per
//! application frame. Gameplay systems read only the ECS resources
//! [`InputFrame`] (Update/PostUpdate) and [`FixedInput`] (FixedUpdate) from the
//! Runtime World. No global singleton is used.
//!
//! Keyboard queries use physical `winit::keyboard::KeyCode` values. Mouse
//! buttons reuse [`crate::input::MouseButton`], the engine's existing enum.
//! Gamepad types from `crate::input::GamepadButton` are kept, but this stage
//! does not poll gamepad hardware.

use crate::input::MouseButton;
use bevy_ecs::resource::Resource;
use std::collections::HashSet;
use winit::{
    event::{ElementState, MouseScrollDelta, WindowEvent},
    keyboard::{KeyCode, ModifiersState, PhysicalKey},
};

/// Modifier-key snapshot carried by [`InputFrame`] and [`FixedInput`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InputModifiers {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub super_key: bool,
}

impl InputModifiers {
    fn from_winit(state: ModifiersState) -> Self {
        Self {
            shift: state.shift_key(),
            ctrl: state.control_key(),
            alt: state.alt_key(),
            super_key: state.super_key(),
        }
    }
}

/// Map a winit mouse button onto the engine's existing [`MouseButton`].
pub(crate) fn mouse_button_from_winit(button: winit::event::MouseButton) -> MouseButton {
    match button {
        winit::event::MouseButton::Left => MouseButton::Left,
        winit::event::MouseButton::Right => MouseButton::Right,
        winit::event::MouseButton::Middle => MouseButton::Middle,
        winit::event::MouseButton::Back => MouseButton::Other(3),
        winit::event::MouseButton::Forward => MouseButton::Other(4),
        winit::event::MouseButton::Other(value) => MouseButton::Other(value),
    }
}

/// Device-level input event accepted by [`InputCollector`], independent of
/// winit so deterministic tests can inject synthetic events directly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlatformInputEvent {
    KeyPressed { key: KeyCode, repeat: bool },
    KeyReleased { key: KeyCode },
    MouseButtonPressed(MouseButton),
    MouseButtonReleased(MouseButton),
    CursorMoved { x: f32, y: f32 },
    Scroll { x: f32, y: f32 },
    ModifiersChanged(InputModifiers),
    FocusLost,
    FocusGained,
}

impl PlatformInputEvent {
    /// Convert a winit window event into a platform device event.
    ///
    /// Non-input window events return `None`. Synthetic key presses generated
    /// by winit on focus gain are ignored so they cannot create false edges.
    pub(crate) fn from_window_event(event: &WindowEvent) -> Option<Self> {
        match event {
            WindowEvent::KeyboardInput {
                event,
                is_synthetic,
                ..
            } => {
                let PhysicalKey::Code(key) = event.physical_key else {
                    return None;
                };
                match event.state {
                    ElementState::Pressed => {
                        if *is_synthetic {
                            None
                        } else {
                            Some(Self::KeyPressed {
                                key,
                                repeat: event.repeat,
                            })
                        }
                    }
                    ElementState::Released => Some(Self::KeyReleased { key }),
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let button = mouse_button_from_winit(*button);
                Some(match state {
                    ElementState::Pressed => Self::MouseButtonPressed(button),
                    ElementState::Released => Self::MouseButtonReleased(button),
                })
            }
            WindowEvent::CursorMoved { position, .. } => Some(Self::CursorMoved {
                x: position.x as f32,
                y: position.y as f32,
            }),
            WindowEvent::MouseWheel { delta, .. } => {
                let (x, y) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (*x, *y),
                    MouseScrollDelta::PixelDelta(position) => {
                        (position.x as f32, position.y as f32)
                    }
                };
                Some(Self::Scroll { x, y })
            }
            WindowEvent::ModifiersChanged(modifiers) => Some(Self::ModifiersChanged(
                InputModifiers::from_winit(modifiers.state()),
            )),
            WindowEvent::Focused(false) => Some(Self::FocusLost),
            WindowEvent::Focused(true) => Some(Self::FocusGained),
            _ => None,
        }
    }
}

/// Per-application-frame gameplay input snapshot (Runtime World resource).
///
/// Coordinate system for mouse values: logical window coordinates in physical
/// device pixels as delivered by winit `CursorMoved` (origin top-left, +x
/// right, +y down). The same device-pixel units are used for cursor delta and
/// scroll. No conversion to egui points or viewport pixels is done here.
///
/// `cursor_delta` and `scroll_delta` cover only the current application frame;
/// they are reset when the next frame snapshot is collected.
#[derive(Resource, Debug, Clone, Default, PartialEq)]
pub struct InputFrame {
    keyboard_down: HashSet<KeyCode>,
    mouse_buttons_down: HashSet<MouseButton>,
    keys_just_pressed: HashSet<KeyCode>,
    keys_just_released: HashSet<KeyCode>,
    mouse_buttons_just_pressed: HashSet<MouseButton>,
    mouse_buttons_just_released: HashSet<MouseButton>,
    modifiers: InputModifiers,
    cursor_position: (f32, f32),
    cursor_delta: (f32, f32),
    scroll_delta: (f32, f32),
}

impl InputFrame {
    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.keyboard_down.contains(&key)
    }

    pub fn is_key_just_pressed(&self, key: KeyCode) -> bool {
        self.keys_just_pressed.contains(&key)
    }

    pub fn is_key_just_released(&self, key: KeyCode) -> bool {
        self.keys_just_released.contains(&key)
    }

    pub fn is_mouse_button_down(&self, button: MouseButton) -> bool {
        self.mouse_buttons_down.contains(&button)
    }

    pub fn is_mouse_button_just_pressed(&self, button: MouseButton) -> bool {
        self.mouse_buttons_just_pressed.contains(&button)
    }

    pub fn is_mouse_button_just_released(&self, button: MouseButton) -> bool {
        self.mouse_buttons_just_released.contains(&button)
    }

    pub fn modifiers(&self) -> InputModifiers {
        self.modifiers
    }

    pub fn cursor_position(&self) -> (f32, f32) {
        self.cursor_position
    }

    pub fn cursor_delta(&self) -> (f32, f32) {
        self.cursor_delta
    }

    pub fn scroll_delta(&self) -> (f32, f32) {
        self.scroll_delta
    }

    /// Drop edges and per-frame deltas while keeping held state and cursor
    /// position. Used at Play, Pause/Resume and Step synchronization.
    pub(crate) fn clear_transients(&mut self) {
        self.keys_just_pressed.clear();
        self.keys_just_released.clear();
        self.mouse_buttons_just_pressed.clear();
        self.mouse_buttons_just_released.clear();
        self.cursor_delta = (0.0, 0.0);
        self.scroll_delta = (0.0, 0.0);
    }

    /// Copy of this frame with edges/deltas removed (held state only).
    pub(crate) fn held_only(&self) -> Self {
        let mut frame = self.clone();
        frame.clear_transients();
        frame
    }
}

/// FixedUpdate gameplay input snapshot (Runtime World resource).
///
/// Held state is refreshed before every FixedUpdate tick from the current
/// `InputFrame`. Edge flags are latched per FixedUpdate batch: every tick in
/// one batch sees the same edges, and edges are cleared after the batch ends.
/// Mouse deltas are deliberately not present here; read them from
/// [`InputFrame`] in Update/PostUpdate so one physical movement is not
/// multiplied by the number of fixed ticks.
#[derive(Resource, Debug, Clone, Default, PartialEq)]
pub struct FixedInput {
    keyboard_down: HashSet<KeyCode>,
    mouse_buttons_down: HashSet<MouseButton>,
    keys_just_pressed: HashSet<KeyCode>,
    keys_just_released: HashSet<KeyCode>,
    mouse_buttons_just_pressed: HashSet<MouseButton>,
    mouse_buttons_just_released: HashSet<MouseButton>,
    modifiers: InputModifiers,
}

impl FixedInput {
    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.keyboard_down.contains(&key)
    }

    pub fn is_key_just_pressed(&self, key: KeyCode) -> bool {
        self.keys_just_pressed.contains(&key)
    }

    pub fn is_key_just_released(&self, key: KeyCode) -> bool {
        self.keys_just_released.contains(&key)
    }

    pub fn is_mouse_button_down(&self, button: MouseButton) -> bool {
        self.mouse_buttons_down.contains(&button)
    }

    pub fn is_mouse_button_just_pressed(&self, button: MouseButton) -> bool {
        self.mouse_buttons_just_pressed.contains(&button)
    }

    pub fn is_mouse_button_just_released(&self, button: MouseButton) -> bool {
        self.mouse_buttons_just_released.contains(&button)
    }

    pub fn modifiers(&self) -> InputModifiers {
        self.modifiers
    }

    pub(crate) fn from_held_and_edges(frame: &InputFrame, edges: &PendingInputEdges) -> Self {
        Self {
            keyboard_down: frame.keyboard_down.clone(),
            mouse_buttons_down: frame.mouse_buttons_down.clone(),
            keys_just_pressed: edges.keys_just_pressed.clone(),
            keys_just_released: edges.keys_just_released.clone(),
            mouse_buttons_just_pressed: edges.mouse_buttons_just_pressed.clone(),
            mouse_buttons_just_released: edges.mouse_buttons_just_released.clone(),
            modifiers: frame.modifiers,
        }
    }

    pub(crate) fn clear_edges(&mut self) {
        self.keys_just_pressed.clear();
        self.keys_just_released.clear();
        self.mouse_buttons_just_pressed.clear();
        self.mouse_buttons_just_released.clear();
    }
}

/// Pending keyboard/mouse edge latch for the next FixedUpdate batch.
///
/// Edges are OR-accumulated across application frames until a frame runs at
/// least one FixedUpdate; they are cleared only after the whole batch. This
/// keeps a press or release that happens between fixed ticks.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PendingInputEdges {
    keys_just_pressed: HashSet<KeyCode>,
    keys_just_released: HashSet<KeyCode>,
    mouse_buttons_just_pressed: HashSet<MouseButton>,
    mouse_buttons_just_released: HashSet<MouseButton>,
}

impl PendingInputEdges {
    pub(crate) fn or_frame(&mut self, frame: &InputFrame) {
        self.keys_just_pressed.extend(&frame.keys_just_pressed);
        self.keys_just_released.extend(&frame.keys_just_released);
        self.mouse_buttons_just_pressed
            .extend(&frame.mouse_buttons_just_pressed);
        self.mouse_buttons_just_released
            .extend(&frame.mouse_buttons_just_released);
    }

    pub(crate) fn clear(&mut self) {
        self.keys_just_pressed.clear();
        self.keys_just_released.clear();
        self.mouse_buttons_just_pressed.clear();
        self.mouse_buttons_just_released.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.keys_just_pressed.is_empty()
            && self.keys_just_released.is_empty()
            && self.mouse_buttons_just_pressed.is_empty()
            && self.mouse_buttons_just_released.is_empty()
    }
}

/// Platform-level input collector owned by `EngineApp`.
///
/// Physical device state is always updated, including events captured by the
/// Editor UI. Gameplay transitions are delivered only for events that were not
/// captured by the UI; a release is always delivered when the matching press
/// was delivered, so a gameplay button cannot stick if the pointer moves over
/// the UI before release. Focus loss clears physical state and emits synthetic
/// gameplay releases for keys/buttons that gameplay had seen as held.
#[derive(Debug, Default)]
pub struct InputCollector {
    physical_keys: HashSet<KeyCode>,
    physical_mouse_buttons: HashSet<MouseButton>,
    physical_modifiers: InputModifiers,
    physical_cursor_position: (f32, f32),
    cursor_known: bool,

    gameplay_keys_down: HashSet<KeyCode>,
    gameplay_mouse_buttons_down: HashSet<MouseButton>,
    gameplay_modifiers: InputModifiers,
    gameplay_cursor_position: (f32, f32),
    keys_just_pressed: HashSet<KeyCode>,
    keys_just_released: HashSet<KeyCode>,
    mouse_buttons_just_pressed: HashSet<MouseButton>,
    mouse_buttons_just_released: HashSet<MouseButton>,
    cursor_delta: (f32, f32),
    scroll_delta: (f32, f32),
}

impl InputCollector {
    pub fn process_window_event(&mut self, event: &WindowEvent, captured_by_ui: bool) {
        if let Some(platform_event) = PlatformInputEvent::from_window_event(event) {
            self.process_event(platform_event, captured_by_ui);
        }
    }

    /// Process one device event. `captured_by_ui` suppresses new gameplay
    /// presses, cursor delta and scroll for Editor UI consumption; physical
    /// device state is always updated.
    pub fn process_event(&mut self, event: PlatformInputEvent, captured_by_ui: bool) {
        match event {
            PlatformInputEvent::KeyPressed { key, repeat } => {
                if repeat {
                    // Winit repeat is not a new Up -> Down transition.
                    return;
                }
                if self.physical_keys.insert(key)
                    && !captured_by_ui
                    && self.gameplay_keys_down.insert(key)
                {
                    self.keys_just_pressed.insert(key);
                }
            }
            PlatformInputEvent::KeyReleased { key } => {
                self.physical_keys.remove(&key);
                if self.gameplay_keys_down.remove(&key) {
                    // Always close a gameplay-held key, even if the matching
                    // release arrived while the UI was capturing input.
                    self.keys_just_released.insert(key);
                }
            }
            PlatformInputEvent::MouseButtonPressed(button) => {
                if self.physical_mouse_buttons.insert(button)
                    && !captured_by_ui
                    && self.gameplay_mouse_buttons_down.insert(button)
                {
                    self.mouse_buttons_just_pressed.insert(button);
                }
            }
            PlatformInputEvent::MouseButtonReleased(button) => {
                self.physical_mouse_buttons.remove(&button);
                if self.gameplay_mouse_buttons_down.remove(&button) {
                    self.mouse_buttons_just_released.insert(button);
                }
            }
            PlatformInputEvent::CursorMoved { x, y } => {
                if !x.is_finite() || !y.is_finite() {
                    return;
                }
                if !self.cursor_known {
                    // First observed position establishes the origin; it is
                    // not a gameplay movement delta.
                    self.cursor_known = true;
                    self.physical_cursor_position = (x, y);
                    self.gameplay_cursor_position = (x, y);
                    return;
                }
                self.physical_cursor_position = (x, y);
                if captured_by_ui {
                    // Skip the captured motion from future gameplay deltas so
                    // pointer travel over UI is not attributed to gameplay.
                    self.gameplay_cursor_position = (x, y);
                } else {
                    let dx = x - self.gameplay_cursor_position.0;
                    let dy = y - self.gameplay_cursor_position.1;
                    self.cursor_delta.0 += dx;
                    self.cursor_delta.1 += dy;
                    self.gameplay_cursor_position = (x, y);
                }
            }
            PlatformInputEvent::Scroll { x, y } => {
                if captured_by_ui || !x.is_finite() || !y.is_finite() {
                    return;
                }
                self.scroll_delta.0 += x;
                self.scroll_delta.1 += y;
            }
            PlatformInputEvent::ModifiersChanged(modifiers) => {
                self.physical_modifiers = modifiers;
                self.gameplay_modifiers = modifiers;
            }
            PlatformInputEvent::FocusLost => self.focus_lost(),
            PlatformInputEvent::FocusGained => {
                // Focus gain itself creates no press. Winit synthetic presses
                // are ignored during event conversion.
            }
        }
    }

    fn focus_lost(&mut self) {
        self.physical_keys.clear();
        self.physical_mouse_buttons.clear();
        self.physical_modifiers = InputModifiers::default();

        // Predictable reset: gameplay-held keys/buttons get one release edge.
        let released_keys: Vec<KeyCode> = self.gameplay_keys_down.drain().collect();
        self.keys_just_released.extend(released_keys);
        let released_buttons: Vec<MouseButton> = self.gameplay_mouse_buttons_down.drain().collect();
        self.mouse_buttons_just_released.extend(released_buttons);

        self.gameplay_modifiers = InputModifiers::default();
        self.gameplay_cursor_position = self.physical_cursor_position;
        self.cursor_delta = (0.0, 0.0);
        self.scroll_delta = (0.0, 0.0);
    }

    /// Build the gameplay snapshot for the current application frame and reset
    /// per-frame edges/deltas for the next frame. Held state, cursor position
    /// and modifiers persist.
    pub fn take_frame(&mut self) -> InputFrame {
        let frame = InputFrame {
            keyboard_down: self.gameplay_keys_down.clone(),
            mouse_buttons_down: self.gameplay_mouse_buttons_down.clone(),
            keys_just_pressed: std::mem::take(&mut self.keys_just_pressed),
            keys_just_released: std::mem::take(&mut self.keys_just_released),
            mouse_buttons_just_pressed: std::mem::take(&mut self.mouse_buttons_just_pressed),
            mouse_buttons_just_released: std::mem::take(&mut self.mouse_buttons_just_released),
            modifiers: self.gameplay_modifiers,
            cursor_position: self.gameplay_cursor_position,
            cursor_delta: self.cursor_delta,
            scroll_delta: self.scroll_delta,
        };
        self.cursor_delta = (0.0, 0.0);
        self.scroll_delta = (0.0, 0.0);
        frame
    }

    /// Held-only gameplay snapshot from the current physical device state.
    /// Used at Play/Resume/Step so already-held devices are synchronized with
    /// no artificial just_pressed edges and no stale deltas.
    pub fn held_only_frame(&self) -> InputFrame {
        InputFrame {
            keyboard_down: self.physical_keys.clone(),
            mouse_buttons_down: self.physical_mouse_buttons.clone(),
            keys_just_pressed: HashSet::new(),
            keys_just_released: HashSet::new(),
            mouse_buttons_just_pressed: HashSet::new(),
            mouse_buttons_just_released: HashSet::new(),
            modifiers: self.physical_modifiers,
            cursor_position: self.physical_cursor_position,
            cursor_delta: (0.0, 0.0),
            scroll_delta: (0.0, 0.0),
        }
    }

    /// Discard accumulated gameplay edges/deltas and synchronize gameplay held
    /// state to the current physical devices. Used after Play/Pause/Resume/
    /// Stop so old transitions can never replay.
    pub fn sync_gameplay_held_only(&mut self) {
        self.gameplay_keys_down = self.physical_keys.clone();
        self.gameplay_mouse_buttons_down = self.physical_mouse_buttons.clone();
        self.gameplay_modifiers = self.physical_modifiers;
        self.gameplay_cursor_position = self.physical_cursor_position;
        self.keys_just_pressed.clear();
        self.keys_just_released.clear();
        self.mouse_buttons_just_pressed.clear();
        self.mouse_buttons_just_released.clear();
        self.cursor_delta = (0.0, 0.0);
        self.scroll_delta = (0.0, 0.0);
    }

    /// Update only the physical cursor position from the OS cursor when the
    /// initial first-move event was not observed. Test/diagnostic helper.
    #[allow(dead_code)]
    pub(crate) fn has_cursor_position(&self) -> bool {
        self.cursor_known
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key_pressed(key: KeyCode) -> PlatformInputEvent {
        PlatformInputEvent::KeyPressed { key, repeat: false }
    }

    fn key_released(key: KeyCode) -> PlatformInputEvent {
        PlatformInputEvent::KeyReleased { key }
    }

    #[test]
    fn winit_mouse_buttons_map_to_existing_engine_mouse_button() {
        use winit::event::MouseButton as WinitMouseButton;
        assert_eq!(
            mouse_button_from_winit(WinitMouseButton::Left),
            MouseButton::Left
        );
        assert_eq!(
            mouse_button_from_winit(WinitMouseButton::Right),
            MouseButton::Right
        );
        assert_eq!(
            mouse_button_from_winit(WinitMouseButton::Middle),
            MouseButton::Middle
        );
        assert_eq!(
            mouse_button_from_winit(WinitMouseButton::Back),
            MouseButton::Other(3)
        );
        assert_eq!(
            mouse_button_from_winit(WinitMouseButton::Forward),
            MouseButton::Other(4)
        );
        assert_eq!(
            mouse_button_from_winit(WinitMouseButton::Other(7)),
            MouseButton::Other(7)
        );
    }

    #[test]
    fn keyboard_edges_ignore_duplicates_and_repeat() {
        let mut collector = InputCollector::default();
        collector.process_event(key_pressed(KeyCode::Space), false);
        let frame = collector.take_frame();
        assert!(frame.is_key_down(KeyCode::Space));
        assert!(frame.is_key_just_pressed(KeyCode::Space));
        assert!(!frame.is_key_just_released(KeyCode::Space));

        // Duplicate press and repeat do not create another just_pressed.
        collector.process_event(key_pressed(KeyCode::Space), false);
        collector.process_event(
            PlatformInputEvent::KeyPressed {
                key: KeyCode::Space,
                repeat: true,
            },
            false,
        );
        let frame = collector.take_frame();
        assert!(frame.is_key_down(KeyCode::Space));
        assert!(!frame.is_key_just_pressed(KeyCode::Space));

        collector.process_event(key_released(KeyCode::Space), false);
        let frame = collector.take_frame();
        assert!(!frame.is_key_down(KeyCode::Space));
        assert!(frame.is_key_just_released(KeyCode::Space));

        // A duplicate release does nothing.
        collector.process_event(key_released(KeyCode::Space), false);
        let frame = collector.take_frame();
        assert!(!frame.is_key_just_released(KeyCode::Space));
    }

    #[test]
    fn keyboard_press_and_release_in_one_frame_sets_both_edges() {
        let mut collector = InputCollector::default();
        collector.process_event(key_pressed(KeyCode::KeyA), false);
        collector.process_event(key_released(KeyCode::KeyA), false);
        let frame = collector.take_frame();
        assert!(!frame.is_key_down(KeyCode::KeyA));
        assert!(frame.is_key_just_pressed(KeyCode::KeyA));
        assert!(frame.is_key_just_released(KeyCode::KeyA));
        let next = collector.take_frame();
        assert!(!next.is_key_just_pressed(KeyCode::KeyA));
        assert!(!next.is_key_just_released(KeyCode::KeyA));
    }

    #[test]
    fn multiple_keys_and_modifiers_are_reported() {
        let mut collector = InputCollector::default();
        collector.process_event(key_pressed(KeyCode::ShiftLeft), false);
        collector.process_event(key_pressed(KeyCode::KeyW), false);
        collector.process_event(
            PlatformInputEvent::ModifiersChanged(InputModifiers {
                shift: true,
                ctrl: false,
                alt: false,
                super_key: false,
            }),
            false,
        );
        let frame = collector.take_frame();
        assert!(frame.is_key_down(KeyCode::ShiftLeft));
        assert!(frame.is_key_down(KeyCode::KeyW));
        assert!(frame.modifiers().shift);
        assert!(!frame.modifiers().ctrl);
        assert!(frame.is_key_just_pressed(KeyCode::KeyW));
    }

    #[test]
    fn mouse_buttons_held_edges_and_cursor_delta() {
        let mut collector = InputCollector::default();
        collector.process_event(
            PlatformInputEvent::MouseButtonPressed(MouseButton::Left),
            false,
        );
        let frame = collector.take_frame();
        assert!(frame.is_mouse_button_down(MouseButton::Left));
        assert!(frame.is_mouse_button_just_pressed(MouseButton::Left));
        assert!(!frame.is_mouse_button_just_released(MouseButton::Left));

        collector.process_event(
            PlatformInputEvent::MouseButtonPressed(MouseButton::Left),
            false,
        );
        let frame = collector.take_frame();
        assert!(!frame.is_mouse_button_just_pressed(MouseButton::Left));
        assert!(frame.is_mouse_button_down(MouseButton::Left));

        collector.process_event(
            PlatformInputEvent::MouseButtonReleased(MouseButton::Left),
            false,
        );
        let frame = collector.take_frame();
        assert!(!frame.is_mouse_button_down(MouseButton::Left));
        assert!(frame.is_mouse_button_just_released(MouseButton::Left));
    }

    #[test]
    fn cursor_and_scroll_accumulate_within_frame_and_reset_next_frame() {
        let mut collector = InputCollector::default();
        // First observed position is not a delta.
        collector.process_event(PlatformInputEvent::CursorMoved { x: 10.0, y: 20.0 }, false);
        let frame = collector.take_frame();
        assert_eq!(frame.cursor_position(), (10.0, 20.0));
        assert_eq!(frame.cursor_delta(), (0.0, 0.0));

        collector.process_event(PlatformInputEvent::CursorMoved { x: 13.0, y: 16.0 }, false);
        collector.process_event(PlatformInputEvent::CursorMoved { x: 15.0, y: 18.0 }, false);
        collector.process_event(PlatformInputEvent::Scroll { x: 1.0, y: -2.0 }, false);
        collector.process_event(PlatformInputEvent::Scroll { x: 0.5, y: 1.0 }, false);
        let frame = collector.take_frame();
        assert_eq!(frame.cursor_position(), (15.0, 18.0));
        assert_eq!(frame.cursor_delta(), (5.0, -2.0));
        assert_eq!(frame.scroll_delta(), (1.5, -1.0));

        let next = collector.take_frame();
        assert_eq!(next.cursor_position(), (15.0, 18.0));
        assert_eq!(next.cursor_delta(), (0.0, 0.0));
        assert_eq!(next.scroll_delta(), (0.0, 0.0));
        // Delta was reported once, not repeatedly.
        assert_eq!(next.cursor_delta(), (0.0, 0.0));
    }

    #[test]
    fn ui_captured_click_is_not_visible_to_gameplay() {
        let mut collector = InputCollector::default();
        collector.process_event(
            PlatformInputEvent::MouseButtonPressed(MouseButton::Left),
            true,
        );
        collector.process_event(
            PlatformInputEvent::MouseButtonReleased(MouseButton::Left),
            true,
        );
        let frame = collector.take_frame();
        assert!(!frame.is_mouse_button_down(MouseButton::Left));
        assert!(!frame.is_mouse_button_just_pressed(MouseButton::Left));
        assert!(!frame.is_mouse_button_just_released(MouseButton::Left));

        // A physical hold still releases cleanly if focus is lost later.
        collector.process_event(
            PlatformInputEvent::MouseButtonPressed(MouseButton::Left),
            true,
        );
        collector.process_event(PlatformInputEvent::FocusLost, false);
        let frame = collector.take_frame();
        assert!(!frame.is_mouse_button_just_released(MouseButton::Left));
        assert!(!frame.is_mouse_button_down(MouseButton::Left));
    }

    #[test]
    fn gameplay_press_release_is_closed_even_if_release_is_ui_captured() {
        let mut collector = InputCollector::default();
        collector.process_event(
            PlatformInputEvent::MouseButtonPressed(MouseButton::Left),
            false,
        );
        let pressed = collector.take_frame();
        assert!(pressed.is_mouse_button_just_pressed(MouseButton::Left));
        collector.process_event(
            PlatformInputEvent::MouseButtonReleased(MouseButton::Left),
            true,
        );
        let released = collector.take_frame();
        assert!(released.is_mouse_button_just_released(MouseButton::Left));
        assert!(!released.is_mouse_button_down(MouseButton::Left));
    }

    #[test]
    fn ui_captured_keyboard_and_scroll_do_not_leak() {
        let mut collector = InputCollector::default();
        collector.process_event(key_pressed(KeyCode::KeyA), true);
        collector.process_event(PlatformInputEvent::Scroll { x: 2.0, y: 3.0 }, true);
        collector.process_event(PlatformInputEvent::CursorMoved { x: 4.0, y: 5.0 }, false);
        collector.process_event(PlatformInputEvent::CursorMoved { x: 8.0, y: 5.0 }, true);
        collector.process_event(PlatformInputEvent::CursorMoved { x: 12.0, y: 5.0 }, false);
        let frame = collector.take_frame();
        assert!(!frame.is_key_down(KeyCode::KeyA));
        assert!(!frame.is_key_just_pressed(KeyCode::KeyA));
        assert_eq!(frame.scroll_delta(), (0.0, 0.0));
        // Only the uncaptured movement after the captured gap contributes.
        assert_eq!(frame.cursor_delta(), (4.0, 0.0));

        // The captured press's release is ignored too.
        collector.process_event(key_released(KeyCode::KeyA), true);
        let frame = collector.take_frame();
        assert!(!frame.is_key_just_released(KeyCode::KeyA));
    }

    #[test]
    fn focus_loss_releases_held_devices_and_focus_gain_creates_no_press() {
        let mut collector = InputCollector::default();
        collector.process_event(key_pressed(KeyCode::KeyD), false);
        collector.process_event(
            PlatformInputEvent::MouseButtonPressed(MouseButton::Right),
            false,
        );
        collector.process_event(PlatformInputEvent::CursorMoved { x: 1.0, y: 1.0 }, false);
        let _ = collector.take_frame();
        collector.process_event(PlatformInputEvent::CursorMoved { x: 4.0, y: 2.0 }, false);
        collector.process_event(PlatformInputEvent::Scroll { x: 1.0, y: 1.0 }, false);

        collector.process_event(PlatformInputEvent::FocusLost, false);
        let frame = collector.take_frame();
        assert!(!frame.is_key_down(KeyCode::KeyD));
        assert!(frame.is_key_just_released(KeyCode::KeyD));
        assert!(!frame.is_mouse_button_down(MouseButton::Right));
        assert!(frame.is_mouse_button_just_released(MouseButton::Right));
        assert_eq!(frame.cursor_delta(), (0.0, 0.0));
        assert_eq!(frame.scroll_delta(), (0.0, 0.0));

        collector.process_event(PlatformInputEvent::FocusGained, false);
        let frame = collector.take_frame();
        assert!(!frame.is_key_down(KeyCode::KeyD));
        assert!(!frame.is_key_just_pressed(KeyCode::KeyD));
        assert!(!frame.is_key_just_released(KeyCode::KeyD));
        assert!(!frame.is_mouse_button_down(MouseButton::Right));
        assert!(!frame.is_mouse_button_just_pressed(MouseButton::Right));

        // A stale synthetic release after focus gain is ignored.
        collector.process_event(key_released(KeyCode::KeyD), false);
        collector.process_event(
            PlatformInputEvent::MouseButtonReleased(MouseButton::Right),
            false,
        );
        let frame = collector.take_frame();
        assert!(!frame.is_key_just_released(KeyCode::KeyD));
        assert!(!frame.is_mouse_button_just_released(MouseButton::Right));
    }

    #[test]
    fn held_only_frame_synchronizes_physical_hold_without_edges() {
        let mut collector = InputCollector::default();
        collector.process_event(key_pressed(KeyCode::KeyW), false);
        let stale = collector.take_frame();
        assert!(stale.is_key_just_pressed(KeyCode::KeyW));

        let held = collector.held_only_frame();
        assert!(held.is_key_down(KeyCode::KeyW));
        assert!(!held.is_key_just_pressed(KeyCode::KeyW));
        assert_eq!(held.cursor_delta(), (0.0, 0.0));

        // A key tapped and released before Play is not retained.
        collector.process_event(key_released(KeyCode::KeyW), false);
        collector.process_event(key_pressed(KeyCode::KeyE), false);
        collector.process_event(key_released(KeyCode::KeyE), false);
        collector.sync_gameplay_held_only();
        let frame = collector.take_frame();
        assert!(!frame.is_key_down(KeyCode::KeyW));
        assert!(!frame.is_key_down(KeyCode::KeyE));
        assert!(!frame.is_key_just_pressed(KeyCode::KeyE));
        assert!(!frame.is_key_just_released(KeyCode::KeyE));
    }
}
