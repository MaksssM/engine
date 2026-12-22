use bevy_ecs::entity::Entity;
use egui::{
    Align, Align2, Area, Color32, Context, CornerRadius, Frame, Id, Key, Layout, Order, Rect,
    Response, RichText, Stroke, Ui, Vec2,
};
use std::{path::PathBuf, time::Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotificationLevel {
    Success,
    Info,
    Warning,
    Error,
}

impl NotificationLevel {
    pub fn icon(&self) -> &'static str {
        match self {
            Self::Success => "✓",
            Self::Info => "ℹ",
            Self::Warning => "⚠",
            Self::Error => "✕",
        }
    }

    pub fn color(&self) -> Color32 {
        match self {
            Self::Success => Color32::from_rgb(60, 180, 100),
            Self::Info => Color32::from_rgb(70, 145, 230),
            Self::Warning => Color32::from_rgb(235, 175, 45),
            Self::Error => Color32::from_rgb(235, 65, 65),
        }
    }

    pub fn bg_color(&self) -> Color32 {
        match self {
            Self::Success => Color32::from_rgb(25, 45, 32),
            Self::Info => Color32::from_rgb(24, 38, 54),
            Self::Warning => Color32::from_rgb(48, 38, 20),
            Self::Error => Color32::from_rgb(48, 22, 22),
        }
    }

    /// Seconds a toast of this level stays visible. Errors — the ones
    /// the user must act on — get the longest window; a flat duration
    /// for every level made errors disappear as fast as confirmations.
    pub fn duration(&self) -> f32 {
        match self {
            Self::Success | Self::Info => 4.5,
            Self::Warning => 7.0,
            Self::Error => 10.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Notification {
    pub id: u64,
    pub level: NotificationLevel,
    pub title: String,
    pub message: String,
    pub created_at: Instant,
    pub duration: f32,
    pub repeat_count: u32,
}

impl Notification {
    /// Suffix shown next to the title when identical notifications
    /// were coalesced, e.g. `×3` after the third repeat. `None` for a
    /// notification that was sent once.
    pub fn repeat_suffix(&self) -> Option<String> {
        (self.repeat_count > 1).then(|| format!("×{}", self.repeat_count))
    }
}

/// Maximum number of toasts shown at once.
pub const MAX_VISIBLE_NOTIFICATIONS: usize = 5;

/// Outer gap between the toast stack and the screen edges.
pub const TOAST_MARGIN: f32 = 16.0;
/// Logical content width of one toast.
pub const TOAST_WIDTH: f32 = 320.0;
/// Horizontal frame chrome (inner margins + stroke) added on top of
/// [`TOAST_WIDTH`] to get the outer stack width.
pub const TOAST_FRAME_OVERHEAD: f32 = 18.0;
/// Height of the "+N older notification(s) hidden" summary row.
pub const TOAST_SUMMARY_HEIGHT: f32 = 18.0;

/// Pure geometry of the toast stack for one screen size.
///
/// The stack is anchored to the bottom-right corner, but laid out
/// top-down inside a bounded scroll viewport, so a growing toast can
/// never push the stack past the top of the window. Keeping the math
/// here (independent of egui's layout state) makes it testable for
/// every supported window size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NotificationStackLayout {
    /// Rectangle the stack occupies on screen (clamped to the screen).
    pub stack_rect: Rect,
    /// Outer width of the stack (toast + frame chrome).
    pub total_width: f32,
    /// Content width inside one toast frame.
    pub inner_width: f32,
    /// Vertical space available for the stack (screen minus margins).
    pub available_height: f32,
    /// Max height of the scroll viewport (available minus summary).
    pub scroll_max_height: f32,
    /// True when a `+N older` summary row is shown above the toasts.
    pub summary_visible: bool,
    /// Anchor offset for `Area::anchor(Align2::RIGHT_BOTTOM, ..)`.
    pub anchor_offset: Vec2,
}

impl NotificationStackLayout {
    pub fn compute(screen: Rect, bottom_offset: f32, hidden_count: u64) -> Self {
        let inner_width = TOAST_WIDTH;
        let total_width = TOAST_WIDTH + TOAST_FRAME_OVERHEAD;
        let summary_visible = hidden_count > 0;
        let anchor_offset = Vec2::new(-TOAST_MARGIN, -(bottom_offset + TOAST_MARGIN));
        let available_height = (screen.height() - bottom_offset - 2.0 * TOAST_MARGIN).max(0.0);
        let top = screen.top() + TOAST_MARGIN;
        let bottom = top + available_height;
        let right = (screen.right() - TOAST_MARGIN).max(screen.left());
        let left = (right - total_width).max(screen.left());
        let stack_rect = Rect::from_min_max(egui::pos2(left, top), egui::pos2(right, bottom));
        let scroll_max_height = if summary_visible {
            (available_height - TOAST_SUMMARY_HEIGHT).max(0.0)
        } else {
            available_height
        };
        Self {
            stack_rect,
            total_width,
            inner_width,
            available_height,
            scroll_max_height,
            summary_visible,
            anchor_offset,
        }
    }
}

#[derive(Default)]
pub struct NotificationManager {
    pub notifications: Vec<Notification>,
    next_id: u64,
    /// Notifications dropped by the cap since the queue last emptied.
    /// Surfaced in the UI as "+N older notification(s) hidden" so the
    /// truncation is known instead of silent.
    hidden_count: u64,
}

impl NotificationManager {
    pub fn push(
        &mut self,
        level: NotificationLevel,
        title: impl Into<String>,
        message: impl Into<String>,
    ) {
        let title = title.into();
        let message = message.into();
        if let Some(existing) = self.notifications.iter_mut().find(|notification| {
            notification.level == level
                && notification.title == title
                && notification.message == message
        }) {
            existing.created_at = Instant::now();
            existing.repeat_count = existing.repeat_count.saturating_add(1);
            return;
        }
        let notif = Notification {
            id: self.next_id,
            level,
            title,
            message,
            created_at: Instant::now(),
            duration: level.duration(),
            repeat_count: 1,
        };
        self.next_id = self.next_id.wrapping_add(1);
        self.notifications.push(notif);

        // Cap the visible queue. Evict the oldest non-Error first so a
        // burst of confirmations cannot push an actionable error out
        // of sight; fall back to the oldest entry when all are errors.
        // Every eviction is counted and shown to the user.
        if self.notifications.len() > MAX_VISIBLE_NOTIFICATIONS {
            let evict_at = self
                .notifications
                .iter()
                .position(|n| n.level != NotificationLevel::Error)
                .unwrap_or(0);
            self.notifications.remove(evict_at);
            self.hidden_count = self.hidden_count.saturating_add(1);
        }
    }

    /// Notifications rolled up out of view since the queue last emptied.
    pub fn hidden_count(&self) -> u64 {
        self.hidden_count
    }

    pub fn success(&mut self, title: impl Into<String>, message: impl Into<String>) {
        self.push(NotificationLevel::Success, title, message);
    }

    pub fn info(&mut self, title: impl Into<String>, message: impl Into<String>) {
        self.push(NotificationLevel::Info, title, message);
    }

    pub fn warning(&mut self, title: impl Into<String>, message: impl Into<String>) {
        self.push(NotificationLevel::Warning, title, message);
    }

    pub fn error(&mut self, title: impl Into<String>, message: impl Into<String>) {
        self.push(NotificationLevel::Error, title, message);
    }

    pub fn update(&mut self) {
        self.notifications
            .retain(|n| n.created_at.elapsed().as_secs_f32() < n.duration);
        if self.notifications.is_empty() {
            self.hidden_count = 0;
        }
    }

    pub fn dismiss(&mut self, id: u64) {
        self.notifications.retain(|n| n.id != id);
    }

    pub fn show(&mut self, ctx: &Context, bottom_offset: f32) {
        self.update();
        if self.notifications.is_empty() {
            return;
        }

        ctx.request_repaint();

        let layout =
            NotificationStackLayout::compute(ctx.content_rect(), bottom_offset, self.hidden_count);

        // The Area keeps the rect it measured last frame. When the
        // content changes (a long error arrives, the stack overflows,
        // the window resizes) force one sizing pass so the bounded
        // ScrollArea gets a viewport that fits the new content instead
        // of staying stuck at the old height and clipping the toast.
        let signature = format!(
            "{:?}|{}|{}|{}|{}|{}|{}",
            self.notifications
                .iter()
                .map(|n| (
                    n.id,
                    n.level,
                    n.title.as_str(),
                    n.message.as_str(),
                    n.repeat_count
                ))
                .collect::<Vec<_>>(),
            self.hidden_count,
            layout.total_width,
            layout.available_height,
            layout.summary_visible,
            ctx.pixels_per_point(),
            bottom_offset,
        );
        let signature_id = Id::new("toast_notification_layout_signature");
        let sizing_pass = ctx
            .data(|data| data.get_temp::<String>(signature_id))
            .as_deref()
            != Some(signature.as_str());
        if sizing_pass {
            ctx.data_mut(|data| data.insert_temp(signature_id, signature));
        }

        let mut to_dismiss = None;

        Area::new(Id::new("toast_notification_area"))
            .order(Order::Foreground)
            .anchor(Align2::RIGHT_BOTTOM, layout.anchor_offset)
            .sizing_pass(sizing_pass)
            .show(ctx, |ui| {
                ui.set_width(layout.total_width);

                if layout.summary_visible {
                    ui.horizontal(|ui| {
                        ui.set_height(TOAST_SUMMARY_HEIGHT);
                        ui.label(
                            RichText::new(format!(
                                "+{} older notification(s) hidden",
                                self.hidden_count
                            ))
                            .color(Color32::from_rgb(130, 135, 145))
                            .size(10.5),
                        );
                    });
                }

                egui::ScrollArea::vertical()
                    .id_salt("toast_notification_scroll")
                    .max_height(layout.scroll_max_height)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.set_width(layout.total_width);
                        for notif in self.notifications.iter().rev() {
                            let age = notif.created_at.elapsed().as_secs_f32();
                            let remaining = (notif.duration - age).max(0.0);
                            let alpha = if remaining < 0.5 {
                                (remaining / 0.5).clamp(0.0, 1.0)
                            } else if age < 0.2 {
                                (age / 0.2).clamp(0.0, 1.0)
                            } else {
                                1.0
                            };

                            let border_color = notif.level.color();
                            let bg_color = Color32::from_rgb(26, 28, 33);

                            Frame::new()
                                .fill(bg_color.gamma_multiply(alpha))
                                .stroke(Stroke::new(1.0_f32, border_color.gamma_multiply(alpha)))
                                .corner_radius(CornerRadius::same(5))
                                .inner_margin(8.0)
                                .show(ui, |ui| {
                                    ui.set_width(layout.inner_width);
                                    ui.horizontal(|ui| {
                                        // Accent level badge
                                        let badge =
                                            RichText::new(format!(" {} ", notif.level.icon()))
                                                .color(Color32::WHITE)
                                                .background_color(notif.level.color())
                                                .strong();
                                        ui.label(badge);

                                        // Text column plus a dedicated gutter
                                        // for the dismiss button, so a long
                                        // title cannot push `✕` out of view.
                                        let gutter = 20.0;
                                        let text_width = (ui.available_width() - gutter).max(0.0);
                                        ui.allocate_ui_with_layout(
                                            Vec2::new(text_width, 0.0),
                                            Layout::top_down(Align::Min),
                                            |ui| {
                                                ui.set_max_width(text_width);
                                                ui.horizontal_wrapped(|ui| {
                                                    ui.label(
                                                        RichText::new(&notif.title)
                                                            .strong()
                                                            .color(Color32::WHITE)
                                                            .size(12.5),
                                                    );
                                                    if let Some(suffix) = notif.repeat_suffix() {
                                                        ui.label(
                                                            RichText::new(suffix)
                                                                .color(Color32::from_rgb(
                                                                    150, 155, 165,
                                                                ))
                                                                .size(11.0),
                                                        );
                                                    }
                                                });

                                                if !notif.message.is_empty() {
                                                    ui.add(
                                                        egui::Label::new(
                                                            RichText::new(&notif.message)
                                                                .color(Color32::from_rgb(
                                                                    180, 185, 195,
                                                                ))
                                                                .size(11.0),
                                                        )
                                                        .wrap(),
                                                    );
                                                }
                                            },
                                        );

                                        ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                                            if ui
                                                .add_sized(
                                                    [gutter, 18.0],
                                                    egui::Button::new(
                                                        RichText::new("✕").color(
                                                            Color32::from_rgb(170, 175, 185),
                                                        ),
                                                    )
                                                    .frame(false),
                                                )
                                                .on_hover_text("Dismiss")
                                                .clicked()
                                            {
                                                to_dismiss = Some(notif.id);
                                            }
                                        });
                                    });

                                    // Progress bar indicating time left
                                    let progress = if notif.duration > 0.0 {
                                        (remaining / notif.duration).clamp(0.0, 1.0)
                                    } else {
                                        0.0
                                    };
                                    let bar_rect = Rect::from_min_size(
                                        ui.cursor().min,
                                        Vec2::new(ui.available_width() * progress, 2.0),
                                    );
                                    ui.painter().rect_filled(
                                        bar_rect,
                                        CornerRadius::same(1),
                                        border_color.gamma_multiply(alpha),
                                    );
                                    ui.add_space(2.0);
                                });

                            ui.add_space(6.0);
                        }
                    });
            });

        if let Some(id) = to_dismiss {
            self.dismiss(id);
        }
    }
}

pub fn apply_feedback_styles(ctx: &Context) {
    ctx.style_mut(|style| {
        style.interaction.tooltip_delay = 0.35;
        // Fine-tune interaction visual states
        style.visuals.widgets.hovered.bg_stroke =
            Stroke::new(1.0_f32, Color32::from_rgb(82, 166, 235));
        style.visuals.widgets.active.bg_stroke =
            Stroke::new(1.5_f32, Color32::from_rgb(100, 190, 255));
        style.visuals.widgets.inactive.bg_stroke =
            Stroke::new(1.0_f32, Color32::from_rgb(70, 74, 80));
        style.visuals.widgets.open.bg_stroke =
            Stroke::new(1.0_f32, Color32::from_rgb(82, 166, 235));
        style.visuals.selection.bg_fill = Color32::from_rgb(38, 79, 120);
        style.visuals.selection.stroke = Stroke::new(1.0_f32, Color32::from_rgb(82, 166, 235));
        // Disabled text should be clearly muted
        style.visuals.widgets.inactive.fg_stroke =
            Stroke::new(1.0_f32, Color32::from_rgb(110, 115, 125));
    });
}

pub trait TooltipExt {
    fn engine_tooltip(
        self,
        title: &str,
        description: impl AsRef<str>,
        shortcut: Option<&str>,
    ) -> Self;
}

impl TooltipExt for Response {
    fn engine_tooltip(
        self,
        title: &str,
        description: impl AsRef<str>,
        shortcut: Option<&str>,
    ) -> Self {
        self.on_hover_ui(|ui| {
            render_tooltip_content(ui, title, description, shortcut);
        })
    }
}

pub fn render_tooltip_content(
    ui: &mut Ui,
    title: &str,
    description: impl AsRef<str>,
    shortcut: Option<&str>,
) {
    ui.set_max_width(280.0);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(title)
                .strong()
                .color(Color32::from_rgb(230, 235, 245))
                .size(12.5),
        );
        if let Some(key) = shortcut {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let badge = RichText::new(format!(" {key} "))
                    .size(10.5)
                    .color(Color32::from_rgb(180, 205, 240))
                    .background_color(Color32::from_rgb(42, 46, 54));
                ui.label(badge);
            });
        }
    });

    let desc = description.as_ref();
    if !desc.is_empty() {
        ui.add_space(2.0);
        ui.label(
            RichText::new(desc)
                .color(Color32::from_rgb(165, 172, 185))
                .size(11.0),
        );
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PendingAction {
    /// Reload the active scene file (path resolved at execution time
    /// from the editor's active scene path).
    LoadScene,
    /// Open a different scene file (target carried with the action
    /// so it survives the dirty-confirmation round trip).
    OpenScene(PathBuf),
    NewScene,
    ResetLayout,
}

#[derive(Clone, Debug)]
pub enum ConfirmDialog {
    DeleteEntities {
        targets: Vec<Entity>,
        names: Vec<String>,
    },
    DeleteContent {
        path: PathBuf,
        is_dir: bool,
    },
    UnsavedChanges {
        action: PendingAction,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DialogResult {
    Confirmed,
    Cancelled,
    SaveAndProceed,
    DiscardAndProceed,
}

impl ConfirmDialog {
    pub fn delete_entities(targets: Vec<Entity>, names: Vec<String>) -> Self {
        Self::DeleteEntities { targets, names }
    }

    pub fn delete_content(path: PathBuf) -> Self {
        let is_dir = path.is_dir();
        Self::DeleteContent { path, is_dir }
    }

    pub fn unsaved_changes(action: PendingAction) -> Self {
        Self::UnsavedChanges { action }
    }

    pub fn show(&self, ctx: &Context) -> Option<DialogResult> {
        let mut result = None;

        // Dim backdrop
        let screen_rect = ctx.content_rect();
        ctx.layer_painter(egui::LayerId::new(Order::Middle, Id::new("modal_backdrop")))
            .rect_filled(
                screen_rect,
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(10, 12, 16, 170),
            );

        let title = match self {
            Self::DeleteEntities { targets, .. } => {
                if targets.len() == 1 {
                    "Delete Actor"
                } else {
                    "Delete Actors"
                }
            }
            Self::DeleteContent { is_dir, .. } => {
                if *is_dir {
                    "Delete Folder"
                } else {
                    "Delete File"
                }
            }
            Self::UnsavedChanges { .. } => "Unsaved Scene Changes",
        };

        egui::Window::new(title)
            .id(Id::new("confirm_dialog_window"))
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .frame(
                Frame::new()
                    .fill(Color32::from_rgb(32, 34, 40))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(60, 65, 75)))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(16.0),
            )
            .order(Order::Foreground)
            .show(ctx, |ui| {
                ui.set_min_width(360.0);
                ui.set_max_width(420.0);

                match self {
                    Self::DeleteEntities { targets, names } => {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("⚠").size(24.0).color(Color32::from_rgb(235, 80, 80)));
                            ui.vertical(|ui| {
                                if targets.len() == 1 {
                                    let name = names.first().map(|s| s.as_str()).unwrap_or("selected actor");
                                    ui.label(RichText::new(format!("Are you sure you want to delete '{name}'?")).strong());
                                } else {
                                    ui.label(RichText::new(format!("Are you sure you want to delete {} actors?", targets.len())).strong());
                                    ui.label(RichText::new(names.join(", ")).size(11.0).color(Color32::GRAY));
                                }
                                ui.label(RichText::new("This action removes the entity from the active scene.").size(11.0).color(Color32::from_rgb(160, 165, 175)));
                            });
                        });

                        ui.add_space(14.0);
                        ui.separator();
                        ui.add_space(6.0);

                        ui.horizontal(|ui| {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let delete_btn = egui::Button::new(
                                    RichText::new("Delete").color(Color32::WHITE),
                                )
                                .fill(Color32::from_rgb(180, 40, 40));
                                if ui.add(delete_btn).clicked() {
                                    result = Some(DialogResult::Confirmed);
                                }
                                if ui.button("Cancel").clicked() {
                                    result = Some(DialogResult::Cancelled);
                                }
                            });
                        });
                    }
                    Self::DeleteContent { path, is_dir } => {
                        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("resource");
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("⚠").size(24.0).color(Color32::from_rgb(235, 80, 80)));
                            ui.vertical(|ui| {
                                ui.label(RichText::new(format!("Permanently delete '{name}'?")).strong());
                                if *is_dir {
                                    ui.label(RichText::new("All files inside this folder will be deleted permanently.").size(11.0).color(Color32::from_rgb(235, 120, 120)));
                                } else {
                                    ui.label(RichText::new("This file will be deleted from disk.").size(11.0).color(Color32::from_rgb(160, 165, 175)));
                                }
                            });
                        });

                        ui.add_space(14.0);
                        ui.separator();
                        ui.add_space(6.0);

                        ui.horizontal(|ui| {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let delete_btn = egui::Button::new(
                                    RichText::new("Delete Permanently").color(Color32::WHITE),
                                )
                                .fill(Color32::from_rgb(180, 40, 40));
                                if ui.add(delete_btn).clicked() {
                                    result = Some(DialogResult::Confirmed);
                                }
                                if ui.button("Cancel").clicked() {
                                    result = Some(DialogResult::Cancelled);
                                }
                            });
                        });
                    }
                    Self::UnsavedChanges { action } => {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("●").size(24.0).color(Color32::from_rgb(235, 175, 45)));
                            ui.vertical(|ui| {
                                ui.label(RichText::new("Scene has unsaved changes!").strong());
                                let action_desc = match action {
                                    PendingAction::LoadScene => "reload the scene".to_string(),
                                    PendingAction::OpenScene(path) => format!(
                                        "open '{}'",
                                        path.file_name()
                                            .map(|name| name.to_string_lossy().into_owned())
                                            .unwrap_or_else(|| path.display().to_string())
                                    ),
                                    PendingAction::NewScene => "create a new scene".to_string(),
                                    PendingAction::ResetLayout => "reset editor".to_string(),
                                };
                                ui.label(RichText::new(format!("Do you want to save before you {action_desc}?")).size(11.5));
                            });
                        });

                        ui.add_space(14.0);
                        ui.separator();
                        ui.add_space(6.0);

                        ui.horizontal(|ui| {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let save_btn = egui::Button::new(
                                    RichText::new("Save & Continue").color(Color32::WHITE),
                                )
                                .fill(Color32::from_rgb(45, 120, 75));
                                if ui.add(save_btn).clicked() {
                                    result = Some(DialogResult::SaveAndProceed);
                                }

                                let discard_btn = egui::Button::new(
                                    RichText::new("Discard").color(Color32::from_rgb(230, 200, 200)),
                                )
                                .fill(Color32::from_rgb(110, 40, 40));
                                if ui.add(discard_btn).clicked() {
                                    result = Some(DialogResult::DiscardAndProceed);
                                }

                                if ui.button("Cancel").clicked() {
                                    result = Some(DialogResult::Cancelled);
                                }
                            });
                        });
                    }
                }

                // Keyboard shortcuts for modal
                ctx.input(|i| {
                    if i.key_pressed(Key::Escape) {
                        result = Some(DialogResult::Cancelled);
                    }
                });
            });

        result
    }
}

/// Persistent Editor health state. Set when an operation (e.g. a
/// scene-load rollback) fails in a way that may leave the World and
/// the UID registry inconsistent. While degraded, operations that
/// require a consistent World/Registry are gated off; diagnostics,
/// preview and viewing remain available. There is deliberately no
/// in-session recovery: `enter_degraded` latches the first cause and
/// only a restart (which rebuilds state from disk) clears it.
#[derive(Clone, Debug, Default)]
pub struct EditorHealthState {
    degraded_cause: Option<String>,
}

impl EditorHealthState {
    /// Latch the degraded state. Returns `true` only for the first
    /// cause; later causes are logged by the caller but do not
    /// replace the latched one.
    pub fn enter_degraded(&mut self, cause: impl Into<String>) -> bool {
        if self.degraded_cause.is_some() {
            return false;
        }
        self.degraded_cause = Some(cause.into());
        true
    }

    pub fn is_degraded(&self) -> bool {
        self.degraded_cause.is_some()
    }

    pub fn cause(&self) -> Option<&str> {
        self.degraded_cause.as_deref()
    }

    /// Gate for one dangerous operation. `Ok(())` when healthy,
    /// otherwise an actionable error naming the operation and cause.
    pub fn gate(&self, operation: &str) -> Result<(), String> {
        match &self.degraded_cause {
            Some(cause) => Err(format!(
                "{operation} blocked: editor is degraded ({cause}); \
                 restart the editor to recover safely"
            )),
            None => Ok(()),
        }
    }
}

/// Classify an operation error as a rollback failure that may leave
/// World/Registry inconsistent. Markers are the explicit strings the
/// transaction/rollback paths already produce, so detection does not
/// depend on call-site bookkeeping. Ordinary parse/validation/load
/// failures return `None` and stay recoverable toasts.
pub fn degraded_cause_for_error(message: &str) -> Option<String> {
    let is_rollback_failure = message.contains("ROLLBACK FAILED")
        || message.contains("ROLLBACK PARTIAL")
        || (message.contains("rollback of") && message.contains("failed"))
        || (message.contains("Composite command") && message.contains("undo failed"));
    is_rollback_failure.then(|| message.to_string())
}

/// Deduplicates repeated preview/viewport failures so a broken asset
/// does not emit a new toast every frame. Only an *identical* key is
/// suppressed until `clear` (a successful preview) or a different key
/// (new/different failure) appears.
#[derive(Clone, Debug, Default)]
pub struct PreviewErrorTracker {
    last_key: Option<String>,
}

impl PreviewErrorTracker {
    /// Returns `true` (and remembers `key`) when this failure has not
    /// been reported since the last successful preview.
    pub fn should_report(&mut self, key: &str) -> bool {
        if self.last_key.as_deref() == Some(key) {
            return false;
        }
        self.last_key = Some(key.to_string());
        true
    }

    pub fn clear(&mut self) {
        self.last_key = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_notification_manager_push_and_limit() {
        let mut mgr = NotificationManager::default();

        mgr.success("Title 1", "Msg 1");
        mgr.info("Title 2", "Msg 2");
        mgr.warning("Title 3", "Msg 3");
        mgr.error("Title 4", "Msg 4");
        mgr.info("Title 5", "Msg 5");
        assert_eq!(mgr.notifications.len(), 5);

        // Push 6th notification: should cap at 5 and remove oldest
        mgr.success("Title 6", "Msg 6");
        assert_eq!(mgr.notifications.len(), 5);
        assert_eq!(mgr.notifications[0].title, "Title 2");
        assert_eq!(mgr.notifications[4].title, "Title 6");
    }

    #[test]
    fn duplicate_notifications_are_coalesced() {
        let mut mgr = NotificationManager::default();
        mgr.error("Load Failed", "broken scene");
        mgr.error("Load Failed", "broken scene");
        assert_eq!(mgr.notifications.len(), 1);
        assert_eq!(mgr.notifications[0].repeat_count, 2);
    }

    #[test]
    fn test_notification_expiry() {
        let mut mgr = NotificationManager::default();

        mgr.success("Save", "Scene saved");
        assert_eq!(mgr.notifications.len(), 1);

        // Not expired immediately
        mgr.update();
        assert_eq!(mgr.notifications.len(), 1);

        // Manually adjust duration to 0 to simulate expiration
        mgr.notifications[0].duration = 0.0;
        mgr.update();
        assert_eq!(mgr.notifications.len(), 0);
    }

    #[test]
    fn test_notification_dismiss() {
        let mut mgr = NotificationManager::default();

        mgr.info("Test", "Dismiss me");
        let id = mgr.notifications[0].id;
        mgr.dismiss(id);
        assert_eq!(mgr.notifications.len(), 0);
    }

    #[test]
    fn level_durations_give_errors_the_longest_window() {
        assert_eq!(NotificationLevel::Success.duration(), 4.5);
        assert_eq!(NotificationLevel::Info.duration(), 4.5);
        assert_eq!(NotificationLevel::Warning.duration(), 7.0);
        assert_eq!(NotificationLevel::Error.duration(), 10.0);
        // And push() actually applies the per-level duration.
        let mut mgr = NotificationManager::default();
        mgr.error("Boom", "bad");
        assert_eq!(mgr.notifications[0].duration, 10.0);
    }

    #[test]
    fn repeat_suffix_is_shown_only_after_coalescing() {
        let mut mgr = NotificationManager::default();
        mgr.error("Load Failed", "broken scene");
        assert_eq!(mgr.notifications[0].repeat_suffix(), None);
        mgr.error("Load Failed", "broken scene");
        mgr.error("Load Failed", "broken scene");
        assert_eq!(mgr.notifications[0].repeat_suffix().as_deref(), Some("×3"));
    }

    #[test]
    fn eviction_prefers_oldest_non_error_and_counts_hidden() {
        let mut mgr = NotificationManager::default();
        mgr.error("Important", "keep me");
        for i in 0..5 {
            mgr.info(format!("Info {i}"), "filler");
        }
        // 6 pushed into a cap of 5: the oldest Info is evicted, the
        // Error survives even though it is the oldest entry overall.
        assert_eq!(mgr.notifications.len(), MAX_VISIBLE_NOTIFICATIONS);
        assert!(
            mgr.notifications.iter().any(|n| n.title == "Important"),
            "error toast must survive eviction: {:?}",
            mgr.notifications
                .iter()
                .map(|n| &n.title)
                .collect::<Vec<_>>()
        );
        assert_eq!(mgr.hidden_count(), 1);
        // Once the queue drains, the hidden counter resets.
        mgr.notifications.clear();
        mgr.update();
        assert_eq!(mgr.hidden_count(), 0);
    }

    #[test]
    fn repeat_coalescing_works_for_info_and_warning() {
        for level in [
            NotificationLevel::Info,
            NotificationLevel::Warning,
            NotificationLevel::Error,
        ] {
            let mut mgr = NotificationManager::default();
            mgr.push(level, "Same", "same message");
            mgr.push(level, "Same", "same message");
            mgr.push(level, "Same", "same message");
            assert_eq!(mgr.notifications.len(), 1, "{level:?} must coalesce");
            assert_eq!(mgr.notifications[0].repeat_count, 3, "{level:?}");
            assert_eq!(
                mgr.notifications[0].repeat_suffix().as_deref(),
                Some("×3"),
                "{level:?} must surface the repeat count"
            );
        }
    }

    #[test]
    fn same_message_after_dismiss_starts_a_fresh_record() {
        let mut mgr = NotificationManager::default();
        mgr.error("Load Failed", "broken scene");
        mgr.error("Load Failed", "broken scene");
        assert_eq!(mgr.notifications[0].repeat_count, 2);
        let id = mgr.notifications[0].id;
        mgr.dismiss(id);
        // The problem was addressed and came back: a fresh record,
        // not a suppressed duplicate of the dismissed one.
        mgr.error("Load Failed", "broken scene");
        assert_eq!(mgr.notifications.len(), 1);
        assert_eq!(mgr.notifications[0].repeat_count, 1);
        assert_eq!(mgr.notifications[0].repeat_suffix(), None);
    }

    #[test]
    fn same_message_after_expiry_starts_a_fresh_record() {
        let mut mgr = NotificationManager::default();
        mgr.warning("Viewport", "unavailable");
        mgr.warning("Viewport", "unavailable");
        assert_eq!(mgr.notifications[0].repeat_count, 2);
        mgr.notifications[0].duration = 0.0;
        mgr.update();
        assert!(mgr.notifications.is_empty());
        mgr.warning("Viewport", "unavailable");
        assert_eq!(mgr.notifications.len(), 1);
        assert_eq!(mgr.notifications[0].repeat_count, 1);
    }

    #[test]
    fn health_state_latches_first_cause_and_gates_operations() {
        let mut health = EditorHealthState::default();
        assert!(!health.is_degraded());
        assert!(health.gate("Save").is_ok());

        assert!(health.enter_degraded("Scene load rejected: x; ROLLBACK FAILED: y"));
        assert!(health.is_degraded());
        // A second cause does not replace the latched first cause.
        assert!(!health.enter_degraded("another failure"));
        let cause = health.cause().expect("degraded cause latched");
        assert!(cause.contains("ROLLBACK FAILED"), "{cause}");

        let err = health.gate("Save").expect_err("Save must be gated");
        assert!(err.contains("Save blocked"), "{err}");
        assert!(err.contains("restart the editor"), "{err}");
        assert!(health.gate("Play").is_err());
        assert!(health.gate("Undo").is_err());
    }

    #[test]
    fn rollback_failure_markers_classify_as_degraded_causes() {
        for message in [
            "Scene load rejected: conflict; ROLLBACK FAILED: could not restore UID",
            "Delete cleanup failed; ROLLBACK PARTIAL: registry restore failed",
            "Composite command execution failed at subcommand 1: x; rollback of 1 subcommand(s) failed: y",
            "Composite command undo failed: ...",
        ] {
            assert_eq!(
                degraded_cause_for_error(message).as_deref(),
                Some(message),
                "must classify: {message}"
            );
        }
    }

    #[test]
    fn ordinary_failures_do_not_classify_as_degraded() {
        for message in [
            "Scene load rejected: failed to parse scene file: expected value",
            "Validation refused: command is not valid",
            "Import failed: unsupported file type",
        ] {
            assert_eq!(degraded_cause_for_error(message), None, "{message}");
        }
    }

    #[test]
    fn preview_error_tracker_dedupes_until_cleared_or_changed() {
        let mut tracker = PreviewErrorTracker::default();
        assert!(tracker.should_report("texture|a.png|decode failed"));
        assert!(!tracker.should_report("texture|a.png|decode failed"));
        assert!(!tracker.should_report("texture|a.png|decode failed"));
        // A different failure is a new report, not suppressed.
        assert!(tracker.should_report("model|b.gltf|read failed"));
        // Success clears: the same failure may be reported again later.
        tracker.clear();
        assert!(tracker.should_report("model|b.gltf|read failed"));
    }

    #[test]
    fn test_notification_levels() {
        assert_eq!(NotificationLevel::Success.icon(), "✓");
        assert_eq!(NotificationLevel::Info.icon(), "ℹ");
        assert_eq!(NotificationLevel::Warning.icon(), "⚠");
        assert_eq!(NotificationLevel::Error.icon(), "✕");
    }

    // ---- Toast layout / geometry (headless egui) --------------------

    /// One text run painted by egui in the last frame.
    #[derive(Debug)]
    struct PaintedText {
        text: String,
        rect: Rect,
        clip: Rect,
    }

    fn painted_texts(output: &egui::FullOutput) -> Vec<PaintedText> {
        output
            .shapes
            .iter()
            .filter_map(|clipped| match &clipped.shape {
                egui::epaint::Shape::Text(shape) => Some(PaintedText {
                    text: shape.galley.text().to_string(),
                    rect: shape.galley.rect.translate(shape.pos.to_vec2()),
                    clip: clipped.clip_rect,
                }),
                _ => None,
            })
            .collect()
    }

    fn run_toast_frames(
        ctx: &Context,
        mgr: &mut NotificationManager,
        screen: Vec2,
        frames: usize,
    ) -> Vec<PaintedText> {
        let screen_rect = Rect::from_min_size(egui::pos2(0.0, 0.0), screen);
        let mut last = Vec::new();
        for _ in 0..frames {
            let mut raw_input = egui::RawInput::default();
            raw_input.screen_rect = Some(screen_rect);
            let output = ctx.run(raw_input, |ctx| {
                mgr.show(ctx, 28.0);
            });
            last = painted_texts(&output);
        }
        last
    }

    fn toast_area_rect(ctx: &Context) -> Rect {
        ctx.memory(|memory| memory.area_rect(Id::new("toast_notification_area")))
            .expect("toast area must exist after a frame")
    }

    fn approx_inside(inner: Rect, outer: Rect, tolerance: f32) -> bool {
        inner.min.x >= outer.min.x - tolerance
            && inner.min.y >= outer.min.y - tolerance
            && inner.max.x <= outer.max.x + tolerance
            && inner.max.y <= outer.max.y + tolerance
    }

    fn find_text<'a>(texts: &'a [PaintedText], expected: &str) -> &'a PaintedText {
        texts
            .iter()
            .find(|text| text.text == expected)
            .unwrap_or_else(|| {
                panic!(
                    "expected text {expected:?} was not painted; painted: {:?}",
                    texts.iter().map(|t| &t.text).collect::<Vec<_>>()
                )
            })
    }

    fn assert_visible_inside(texts: &[PaintedText], expected: &str, area: Rect, screen: Rect) {
        let painted = find_text(texts, expected);
        assert!(
            approx_inside(painted.rect, area, 1.0),
            "{expected:?} rect {:?} escapes toast area {:?}",
            painted.rect,
            area
        );
        assert!(
            approx_inside(painted.rect, screen, 1.0),
            "{expected:?} rect {:?} escapes screen {:?}",
            painted.rect,
            screen
        );
        assert!(
            approx_inside(painted.rect, painted.clip, 1.0),
            "{expected:?} rect {:?} is clipped by {:?}",
            painted.rect,
            painted.clip
        );
    }

    #[test]
    fn notification_stack_geometry_fits_supported_window_sizes() {
        for size in [
            Vec2::new(1920.0, 1080.0),
            Vec2::new(1400.0, 787.0),
            Vec2::new(1280.0, 720.0),
            Vec2::new(1024.0, 576.0),
            Vec2::new(640.0, 360.0),
            Vec2::new(320.0, 240.0),
        ] {
            let screen = Rect::from_min_size(egui::pos2(0.0, 0.0), size);
            for hidden in [0_u64, 3] {
                let layout = NotificationStackLayout::compute(screen, 28.0, hidden);
                assert!(layout.total_width <= TOAST_WIDTH + TOAST_FRAME_OVERHEAD + 0.01);
                assert!(layout.inner_width > 0.0);
                assert!(layout.available_height >= 0.0);
                assert!(layout.scroll_max_height >= 0.0);
                assert!(layout.anchor_offset.x <= 0.0);
                assert!(layout.anchor_offset.y <= 0.0);
                assert!(layout.stack_rect.min.x >= screen.min.x - 0.01);
                assert!(layout.stack_rect.min.y >= screen.min.y - 0.01);
                assert!(layout.stack_rect.max.x <= screen.max.x + 0.01);
                assert!(layout.stack_rect.max.y <= screen.max.y + 0.01);
                assert!(
                    layout.stack_rect.max.y <= screen.max.y - 28.0 + 0.01,
                    "{size:?} hidden={hidden}: {:?}",
                    layout.stack_rect
                );
                assert_eq!(layout.summary_visible, hidden > 0);
            }
        }

        // Reference geometry for the 1400x787 editor window.
        let screen = Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(1400.0, 787.0));
        let layout = NotificationStackLayout::compute(screen, 28.0, 0);
        assert_eq!(layout.total_width, 338.0);
        assert_eq!(layout.inner_width, 320.0);
        assert_eq!(layout.available_height, 727.0);
        assert_eq!(layout.scroll_max_height, 727.0);
        assert_eq!(layout.anchor_offset, Vec2::new(-16.0, -44.0));
        assert_eq!(layout.stack_rect.min, egui::pos2(1046.0, 16.0));
        assert_eq!(layout.stack_rect.max, egui::pos2(1384.0, 743.0));

        let with_hidden = NotificationStackLayout::compute(screen, 28.0, 3);
        assert!(with_hidden.summary_visible);
        assert_eq!(with_hidden.scroll_max_height, 727.0 - TOAST_SUMMARY_HEIGHT);
    }

    #[test]
    fn single_short_toast_is_fully_inside_screen_and_stable() {
        let ctx = Context::default();
        let mut mgr = NotificationManager::default();
        mgr.info("Layout Reset", "Editor layout restored to defaults");
        let screen = Vec2::new(1400.0, 787.0);
        let texts = run_toast_frames(&ctx, &mut mgr, screen, 4);
        let area = toast_area_rect(&ctx);
        let screen_rect = Rect::from_min_size(egui::pos2(0.0, 0.0), screen);
        assert!(approx_inside(area, screen_rect, 0.5), "area {area:?}");
        assert_visible_inside(&texts, "Layout Reset", area, screen_rect);
        assert_visible_inside(
            &texts,
            "Editor layout restored to defaults",
            area,
            screen_rect,
        );
        assert_visible_inside(&texts, "✕", area, screen_rect);
        // Re-running frames must not move or resize the settled area.
        let _ = run_toast_frames(&ctx, &mut mgr, screen, 2);
        let again = toast_area_rect(&ctx);
        assert!(
            (again.height() - area.height()).abs() < 1.0,
            "{area:?} -> {again:?}"
        );
    }

    #[test]
    fn long_message_wraps_and_increases_toast_height() {
        let screen = Vec2::new(1400.0, 787.0);
        let screen_rect = Rect::from_min_size(egui::pos2(0.0, 0.0), screen);

        let short_ctx = Context::default();
        let mut short_mgr = NotificationManager::default();
        short_mgr.info("Import", "short");
        run_toast_frames(&short_ctx, &mut short_mgr, screen, 4);
        let short_area = toast_area_rect(&short_ctx);

        let long = "import failed: the mesh file could not be parsed because the vertex stream ended unexpectedly before the declared element count was reached";
        let ctx = Context::default();
        let mut mgr = NotificationManager::default();
        mgr.info("Import", long);
        let texts = run_toast_frames(&ctx, &mut mgr, screen, 4);
        let area = toast_area_rect(&ctx);
        assert!(
            area.height() > short_area.height() + 20.0,
            "long toast must grow: short={} long={}",
            short_area.height(),
            area.height()
        );
        assert_visible_inside(&texts, "Import", area, screen_rect);
        assert_visible_inside(&texts, long, area, screen_rect);
        let message = find_text(&texts, long);
        let single_line = find_text(&texts, "Import").rect.height();
        assert!(
            message.rect.height() > single_line * 1.5,
            "message must wrap over several lines: {:?}",
            message.rect
        );
    }

    #[test]
    fn repeat_count_header_stays_inside_toast() {
        let ctx = Context::default();
        let mut mgr = NotificationManager::default();
        mgr.error("Load Failed", "broken scene");
        mgr.error("Load Failed", "broken scene");
        assert_eq!(mgr.notifications[0].repeat_suffix().as_deref(), Some("×2"));
        let screen = Vec2::new(1400.0, 787.0);
        let texts = run_toast_frames(&ctx, &mut mgr, screen, 4);
        let area = toast_area_rect(&ctx);
        let screen_rect = Rect::from_min_size(egui::pos2(0.0, 0.0), screen);
        assert_visible_inside(&texts, "Load Failed", area, screen_rect);
        assert_visible_inside(&texts, "×2", area, screen_rect);
        assert_visible_inside(&texts, "✕", area, screen_rect);
    }

    #[test]
    fn stack_of_five_notifications_stays_inside_available_rect() {
        let ctx = Context::default();
        let mut mgr = NotificationManager::default();
        for i in 0..MAX_VISIBLE_NOTIFICATIONS {
            mgr.info(format!("Note {i}"), "short message");
        }
        let screen = Vec2::new(1400.0, 787.0);
        let screen_rect = Rect::from_min_size(egui::pos2(0.0, 0.0), screen);
        run_toast_frames(&ctx, &mut mgr, screen, 4);
        let area = toast_area_rect(&ctx);
        let layout = NotificationStackLayout::compute(screen_rect, 28.0, 0);
        assert_eq!(mgr.notifications.len(), MAX_VISIBLE_NOTIFICATIONS);
        assert!(
            area.height() <= layout.available_height + 0.75,
            "stack height {} exceeds available {}",
            area.height(),
            layout.available_height
        );
        assert!(approx_inside(area, screen_rect, 0.5));
    }

    #[test]
    fn overflow_summary_and_new_error_stay_visible_in_small_viewport() {
        let ctx = Context::default();
        let mut mgr = NotificationManager::default();
        let verbose = "a long status line that fills space so the stack overflows the viewport quickly and the scroll area has to clip some rows";
        for i in 0..MAX_VISIBLE_NOTIFICATIONS {
            mgr.info(format!("Info {i}"), verbose);
        }
        mgr.error("Critical Failure", verbose);
        assert_eq!(mgr.hidden_count(), 1);

        let screen = Vec2::new(640.0, 360.0);
        let screen_rect = Rect::from_min_size(egui::pos2(0.0, 0.0), screen);
        let texts = run_toast_frames(&ctx, &mut mgr, screen, 4);
        let area = toast_area_rect(&ctx);
        assert!(approx_inside(area, screen_rect, 0.5), "area {area:?}");

        let summary = "+1 older notification(s) hidden";
        assert_visible_inside(&texts, summary, area, screen_rect);
        // Newest first: the actionable error is at the top of the scroll
        // viewport and is not clipped away by the overflow.
        let error = find_text(&texts, "Critical Failure");
        assert!(
            approx_inside(error.rect, error.clip, 1.0),
            "error title {:?} clipped by {:?}",
            error.rect,
            error.clip
        );
        assert!(approx_inside(error.rect, area, 1.0));
        assert!(approx_inside(error.rect, screen_rect, 1.0));
    }

    #[test]
    fn single_long_error_fits_small_window() {
        let ctx = Context::default();
        let mut mgr = NotificationManager::default();
        let message = "Validation refused: the actor hierarchy contains a cycle and the scene cannot be saved until the parent link is removed";
        mgr.error("Scene Save Failed", message);
        let screen = Vec2::new(480.0, 320.0);
        let screen_rect = Rect::from_min_size(egui::pos2(0.0, 0.0), screen);
        let texts = run_toast_frames(&ctx, &mut mgr, screen, 4);
        let area = toast_area_rect(&ctx);
        assert!(approx_inside(area, screen_rect, 0.5), "area {area:?}");
        assert_visible_inside(&texts, "Scene Save Failed", area, screen_rect);
        assert_visible_inside(&texts, message, area, screen_rect);
        assert_visible_inside(&texts, "✕", area, screen_rect);
    }

    /// Regression: after a short toast settled the Area at a small
    /// height, a long error toast used to keep the old scroll viewport
    /// and clip its header / close button. The sizing pass on content
    /// change must give the new toast the full viewport.
    #[test]
    fn long_error_after_short_toast_keeps_header_and_close_visible() {
        let ctx = Context::default();
        let mut mgr = NotificationManager::default();
        let screen = Vec2::new(1400.0, 787.0);
        let screen_rect = Rect::from_min_size(egui::pos2(0.0, 0.0), screen);

        mgr.success("Scene Saved", "Saved 3 actor(s) to scene_a.ron");
        run_toast_frames(&ctx, &mut mgr, screen, 4);

        let long = "import failed: unsupported file type; the selected file is not a supported mesh, texture or scene format for this project";
        mgr.error("Import Failed", long);
        let texts = run_toast_frames(&ctx, &mut mgr, screen, 4);
        let area = toast_area_rect(&ctx);
        assert!(approx_inside(area, screen_rect, 0.5), "area {area:?}");
        assert_visible_inside(&texts, "Import Failed", area, screen_rect);
        assert_visible_inside(&texts, "✕", area, screen_rect);
        assert!(
            texts
                .iter()
                .any(|t| t.text.contains("failed to parse") || t.text == long),
            "long error message missing: {:?}",
            texts.iter().map(|t| &t.text).collect::<Vec<_>>()
        );
        let message = find_text(&texts, long);
        assert!(
            approx_inside(message.rect, message.clip, 1.0),
            "long message {:?} clipped by {:?}",
            message.rect,
            message.clip
        );
    }
}
