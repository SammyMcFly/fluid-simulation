//! Notification cards shown over the simulation viewport.
//!
//! The zone is rendered as the top layer of the viewport stack, aligned
//! to the bottom left. It holds two kinds of cards:
//!
//! - *Transient* cards announce one-off events (e.g. "State saved"). They
//!   expire on their own after [`TRANSIENT_LIFETIME`], swept on the
//!   application tick, or when their close button is used.
//! - *Status* cards are not stored at all: they are derived from the armed
//!   process states ([`InfoData`]) on every frame, so a card stays visible
//!   exactly as long as its state is current -- "queued but not started"
//!   and "in progress" included.
//!
//! Replaces the libcosmic `Toasts` widget used previously, which anchors
//! hard-coded to the bottom center and cannot show state-derived cards.

use std::time::{Duration, Instant};

use cosmic::iced::alignment::{Horizontal, Vertical};
use cosmic::iced::core::Element;
use cosmic::iced::widget::container::Style as ContainerStyle;
use cosmic::iced::{Alignment, Background, Border, Length};
use cosmic::style;
use cosmic::widget::{self, icon};
use cosmic::{Renderer, Theme, cosmic_theme, theme};

use crate::app::Message;
use crate::app::inspector::InfoData;
use crate::fl;
use simulation_lib::measurement::RecordingStatus;

/// How long a transient card stays on screen before it is swept away.
const TRANSIENT_LIFETIME: Duration = Duration::from_secs(5);

/// Maximum number of transient cards shown at once; the oldest one gets
/// evicted when another arrives.
const MAX_TRANSIENT_CARDS: usize = 5;

#[derive(Debug, Default)]
pub struct Notifications {
    /// Transient cards, oldest first: rendering them in order puts the
    /// newest closest to the bottom of the stack.
    transient: Vec<TransientCard>,
    next_id: usize,
}

#[derive(Debug)]
struct TransientCard {
    id: usize,
    message: String,
    expires_at: Instant,
}

/// Visual state encoded by the leading dot of a status card.
#[derive(Clone, Copy)]
enum StatusTone {
    /// Waiting to start (yellow dot).
    Queued,
    /// Actively running (red dot).
    Active,
}

struct StatusCard {
    text: String,
    tone: StatusTone,
}

impl Notifications {
    /// Show a transient card announcing `message`.
    pub fn push(&mut self, message: impl Into<String>) {
        if self.transient.len() >= MAX_TRANSIENT_CARDS {
            self.transient.remove(0);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.transient.push(TransientCard {
            id,
            message: message.into(),
            expires_at: Instant::now() + TRANSIENT_LIFETIME,
        });
    }

    /// Remove a transient card before its lifetime ends (close button).
    pub fn remove(&mut self, id: usize) {
        self.transient.retain(|card| card.id != id);
    }

    /// Drop every transient card whose lifetime has elapsed.
    pub fn sweep(&mut self) {
        let now = Instant::now();
        self.transient.retain(|card| card.expires_at > now);
    }

    /// The notification zone as it overlays the simulation viewport:
    /// transient cards stacked above the persistent status cards, both
    /// aligned to the bottom left. Empty when there is nothing to show.
    pub fn view<'a>(&'a self, info: &InfoData) -> Element<'a, Message, Theme, Renderer> {
        let spacing = theme::active().cosmic().spacing;

        let status_cards = status_cards(info);

        let mut column = widget::column::with_capacity(self.transient.len() + status_cards.len())
            .spacing(spacing.space_xxs);

        for card in &self.transient {
            column = column.push(transient_card(card, &spacing));
        }
        // The persistent status cards form a stable group pinned to the
        // very corner; transient cards stack upward above them.
        for card in status_cards {
            column = column.push(status_card(card, &spacing));
        }

        widget::container(column)
            .width(Length::Fill)
            .height(Length::Fill)
            .align_x(Horizontal::Left)
            .align_y(Vertical::Bottom)
            .padding(spacing.space_s)
            .into()
    }
}

/// One transient card: message on the left, close button on the right
/// (same visual language as the libcosmic toasts this replaces).
fn transient_card<'a>(
    card: &'a TransientCard,
    spacing: &cosmic_theme::Spacing,
) -> Element<'a, Message, Theme, Renderer> {
    let row = widget::row::with_capacity(2)
        .push(widget::text(card.message.as_str()))
        .push(
            widget::button::icon(icon::from_name("window-close-symbolic"))
                .on_press(Message::ToastClosed(card.id)),
        )
        .align_y(Alignment::Center)
        .spacing(spacing.space_s);

    widget::container(row)
        .padding([
            spacing.space_xxs,
            spacing.space_s,
            spacing.space_xxs,
            spacing.space_s,
        ])
        .class(style::Container::Tooltip)
        .into()
}

/// One persistent status card: colored state dot + text. No close button:
/// it disappears on its own as soon as the state it reports no longer
/// holds. Takes the card by value so it owns the text and borrows nothing
/// from the caller.
fn status_card<'a>(
    card: StatusCard,
    spacing: &cosmic_theme::Spacing,
) -> Element<'a, Message, Theme, Renderer> {
    let row = widget::row::with_capacity(2)
        .push(status_dot(card.tone, spacing))
        .push(widget::text::body(card.text))
        .align_y(Alignment::Center)
        .spacing(spacing.space_xs);

    widget::container(row)
        .padding([
            spacing.space_xxs,
            spacing.space_s,
            spacing.space_xxs,
            spacing.space_s,
        ])
        .class(style::Container::Tooltip)
        .into()
}

/// Small round status indicator: yellow while queued, red while running.
fn status_dot<'a>(
    tone: StatusTone,
    spacing: &cosmic_theme::Spacing,
) -> Element<'a, Message, Theme, Renderer> {
    let diameter = (spacing.space_m as f32) * 2. / 3.;

    widget::container(widget::space())
        .width(Length::Fixed(diameter))
        .height(Length::Fixed(diameter))
        .class(style::Container::custom(move |theme| {
            let palette = &theme.cosmic().palette;
            let color = match tone {
                StatusTone::Queued => palette.accent_yellow,
                StatusTone::Active => palette.bright_red,
            };
            ContainerStyle {
                background: Some(Background::Color(color.into())),
                border: Border {
                    radius: (diameter / 2.0).into(),
                    ..Default::default()
                },
                ..Default::default()
            }
        }))
        .into()
}

/// Derive the persistent status cards from the armed processes: one card
/// per armed process while it is queued (`NotStarted`) or running
/// (`InProgress`); nothing once it is finished or not armed at all.
///
/// Measurement and state-recording share `InfoData::recording_status` (they
/// are started and finished together by the same start/finish times), so
/// with both armed both cards show the same state -- legitimately, since
/// both processes really are in that state.
fn status_cards(info: &InfoData) -> Vec<StatusCard> {
    let mut cards = Vec::new();

    let mut push_for = |armed: bool, status: RecordingStatus, process: &str| {
        if armed {
            match status {
                RecordingStatus::NotStarted => cards.push(StatusCard {
                    text: format!("{process} {}", fl!("notifications", "status-queued")),
                    tone: StatusTone::Queued,
                }),
                RecordingStatus::InProgress => cards.push(StatusCard {
                    text: format!("{process} {}", fl!("notifications", "status-in-progress")),
                    tone: StatusTone::Active,
                }),
                RecordingStatus::None | RecordingStatus::Finished => {}
            }
        }
    };

    push_for(
        info.is_measurement_saved,
        info.recording_status,
        &fl!("notifications", "process-measurement"),
    );
    push_for(
        info.is_recorded,
        info.recording_status,
        &fl!("notifications", "process-recording"),
    );
    push_for(
        info.is_rendered_to_file,
        info.rendering_status,
        &fl!("notifications", "process-rendering"),
    );

    cards
}
