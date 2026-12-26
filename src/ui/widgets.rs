use crate::ui::help::HelpTopic;
use crate::ui::state::{EditField, StudioApp};
use crate::ui::theme::*;
use gpui::{
    div, prelude::*, px, rgb, rgba, ClickEvent, Context, Div, ElementId, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, SharedString, Stateful,
};
use std::sync::Arc;

/// Attach a global hover explanation rendered in high-contrast yellow (`#F5D565`) in the bottom status bar,
/// plus an `F1` Wii-style visual help modal for that exact control.
pub fn with_hover_hint(
    el: Stateful<Div>,
    help: HelpTopic,
    cx: &mut Context<StudioApp>,
) -> Stateful<Div> {
    el.on_hover(cx.listener(move |this, hovered: &bool, _window, cx| {
        if *hovered {
            this.set_hover_topic(help);
        } else {
            this.clear_hover_topic(help);
        }
        cx.notify();
    }))
}

/// 48x48px Activity Bar icon button: borderless when inactive (breathes with negative space),
/// with a crisp 3px side indicator bar and soft highlight only when active.
pub fn rail_icon_button(
    id: impl Into<ElementId>,
    glyph: &'static str,
    short_tag: &'static str,
    active: bool,
    status_dot: Option<u32>,
    indicator_on_left: bool,
    help: HelpTopic,
    on_click: impl Fn(&mut StudioApp, &ClickEvent, &mut gpui::Window, &mut Context<StudioApp>) + 'static,
    cx: &mut Context<StudioApp>,
) -> Stateful<Div> {
    let mut btn = div()
        .id(id)
        .relative()
        .w(px(RAIL_ICON_SIZE))
        .h(px(RAIL_ICON_SIZE))
        .rounded_lg()
        .cursor_pointer()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap(px(2.0))
        .bg(rgb(if active { ACCENT_SOFT } else { L1_CHROME }))
        .text_color(rgb(if active { CTA_TEXT } else { TEXT_SECONDARY }))
        .hover(|s| s.bg(rgb(if active { ACCENT_SOFT } else { L2_DRAWER })))
        .on_click(cx.listener(on_click))
        .child(div().text_size(px(16.0)).child(glyph))
        .child(
            div()
                .text_size(px(9.0))
                .text_color(rgb(if active { ACCENT } else { TEXT_MUTED }))
                .child(short_tag),
        );

    if active {
        let mut bar = div()
            .absolute()
            .top(px(10.0))
            .w(px(3.0))
            .h(px(28.0))
            .rounded_full()
            .bg(rgb(ACCENT));
        bar = if indicator_on_left {
            bar.left(px(-4.0))
        } else {
            bar.right(px(-4.0))
        };
        btn = btn.child(bar);
    }

    if let Some(col) = status_dot {
        btn = btn.child(
            div()
                .absolute()
                .top(px(5.0))
                .right(px(5.0))
                .w(px(7.0))
                .h(px(7.0))
                .rounded_full()
                .bg(rgb(col)),
        );
    }

    with_hover_hint(btn, help, cx)
}

/// Primary Call-to-Action button with optional live Braille spinner + glowing 3px bottom progress bar.
pub fn cta_progress_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    disabled: bool,
    progress: Option<(f32, &'static str)>,
    help: HelpTopic,
    on_click: impl Fn(&mut StudioApp, &ClickEvent, &mut gpui::Window, &mut Context<StudioApp>) + 'static,
    cx: &mut Context<StudioApp>,
) -> Stateful<Div> {
    let is_running = progress.is_some();
    let bg = if is_running {
        ACCENT_SOFT
    } else if disabled {
        L3_SURFACE
    } else {
        CTA_PRIMARY
    };
    let fg = if is_running {
        CTA_TEXT
    } else if disabled {
        TEXT_MUTED
    } else {
        CTA_TEXT
    };
    let display_label: SharedString = if let Some((frac, spin)) = progress {
        let pct = (frac.clamp(0.0, 1.0) * 100.0).round();
        format!("{}  {} · {:.0}%", spin, label.into(), pct).into()
    } else {
        label.into()
    };

    let mut el = div()
        .id(id)
        .relative()
        .flex_shrink_0()
        .w_full()
        .h(px(36.0))
        .min_h(px(36.0))
        .px_3()
        .rounded_md()
        .overflow_hidden()
        .bg(rgb(bg))
        .when(is_running, |d| d.border_1().border_color(rgb(ACCENT)))
        .text_color(rgb(fg))
        .text_sm()
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .flex()
        .items_center()
        .justify_center()
        .child(display_label)
        .when_some(progress, |d, (frac, _)| {
            d.child(
                div()
                    .absolute()
                    .bottom_0()
                    .left_0()
                    .right_0()
                    .h(px(3.0))
                    .bg(rgba(0xFFFFFF22))
                    .child(
                        div()
                            .h_full()
                            .w(gpui::relative(frac.clamp(0.05, 1.0)))
                            .bg(rgb(0x58C4FF)),
                    ),
            )
        });

    if !disabled && !is_running {
        el = el
            .cursor_pointer()
            .hover(|s| s.bg(rgb(CTA_PRIMARY_HOVER)))
            .on_click(cx.listener(on_click));
    }
    with_hover_hint(el, help, cx)
}

/// Persistent top-right Wizard progression CTA: ALWAYS vibrant Primary Blue, bold, elevated,
/// and visually unmistakable (never demoted to dull grey), with an integrated arrow badge pill
/// and optional live spinner + bottom progress bar.
pub fn wizard_next_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    progress: Option<(f32, &'static str)>,
    help: HelpTopic,
    on_click: impl Fn(&mut StudioApp, &ClickEvent, &mut gpui::Window, &mut Context<StudioApp>) + 'static,
    cx: &mut Context<StudioApp>,
) -> Stateful<Div> {
    let is_running = progress.is_some();
    let display_label: SharedString = if let Some((frac, spin)) = progress {
        let pct = (frac.clamp(0.0, 1.0) * 100.0).round();
        format!("{}  {} · {:.0}%", spin, label.into(), pct).into()
    } else {
        label.into()
    };

    let mut el = div()
        .id(id)
        .relative()
        .flex_shrink_0()
        .h(px(38.0))
        .min_h(px(38.0))
        .px_4()
        .rounded_lg()
        .overflow_hidden()
        .when(!is_running, |d| d.shadow_md())
        .bg(rgb(if is_running { ACCENT_SOFT } else { CTA_PRIMARY }))
        .border_1()
        .border_color(rgb(if is_running { ACCENT } else { 0x6CB4FF }))
        .text_sm()
        .font_weight(gpui::FontWeight::BOLD)
        .text_color(rgb(CTA_TEXT))
        .flex()
        .items_center()
        .justify_center()
        .gap_2()
        .child(display_label)
        .when(!is_running, |d| {
            d.child(
                div()
                    .px_1p5()
                    .py(px(1.0))
                    .rounded_sm()
                    .bg(rgba(0xFFFFFF2A))
                    .text_xs()
                    .font_weight(gpui::FontWeight::BOLD)
                    .text_color(rgb(CTA_TEXT))
                    .child("→"),
            )
        })
        .when_some(progress, |d, (frac, _)| {
            d.child(
                div()
                    .absolute()
                    .bottom_0()
                    .left_0()
                    .right_0()
                    .h(px(3.0))
                    .bg(rgba(0xFFFFFF26))
                    .child(
                        div()
                            .h_full()
                            .w(gpui::relative(frac.clamp(0.05, 1.0)))
                            .bg(rgb(0x90D5FF)),
                    ),
            )
        });

    if !is_running {
        el = el
            .cursor_pointer()
            .hover(|s| s.bg(rgb(CTA_PRIMARY_HOVER)))
            .on_click(cx.listener(on_click));
    }

    with_hover_hint(el, help, cx)
}

/// Secondary action button with optional live Braille spinner + glowing bottom progress bar.
pub fn secondary_progress_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    progress: Option<(f32, &'static str)>,
    help: HelpTopic,
    on_click: impl Fn(&mut StudioApp, &ClickEvent, &mut gpui::Window, &mut Context<StudioApp>) + 'static,
    cx: &mut Context<StudioApp>,
) -> Stateful<Div> {
    let is_running = progress.is_some();
    let display_label: SharedString = if let Some((frac, spin)) = progress {
        let pct = (frac.clamp(0.0, 1.0) * 100.0).round();
        format!("{} {} · {:.0}%", spin, label.into(), pct).into()
    } else {
        label.into()
    };

    let mut el = div()
        .id(id)
        .relative()
        .flex_shrink_0()
        .h(px(30.0))
        .min_h(px(30.0))
        .px_3()
        .rounded_md()
        .overflow_hidden()
        .bg(rgb(if is_running { ACCENT_SOFT } else { L3_SURFACE }))
        .border_1()
        .border_color(rgb(if is_running { ACCENT } else { BORDER_CONTROL }))
        .text_xs()
        .text_color(rgb(if is_running { CTA_TEXT } else { TEXT_PRIMARY }))
        .flex()
        .items_center()
        .justify_center()
        .child(display_label)
        .when_some(progress, |d, (frac, _)| {
            d.child(
                div()
                    .absolute()
                    .bottom_0()
                    .left_0()
                    .right_0()
                    .h(px(3.0))
                    .bg(rgba(0xFFFFFF22))
                    .child(
                        div()
                            .h_full()
                            .w(gpui::relative(frac.clamp(0.05, 1.0)))
                            .bg(rgb(0x58C4FF)),
                    ),
            )
        });

    if !is_running {
        el = el
            .cursor_pointer()
            .hover(|s| s.bg(rgb(L3_SURFACE_HOVER)))
            .on_click(cx.listener(on_click));
    }
    with_hover_hint(el, help, cx)
}

/// Secondary action button: crisp outline + subtle elevated surface, visually distinct from toggles.
pub fn secondary_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    help: HelpTopic,
    on_click: impl Fn(&mut StudioApp, &ClickEvent, &mut gpui::Window, &mut Context<StudioApp>) + 'static,
    cx: &mut Context<StudioApp>,
) -> Stateful<Div> {
    secondary_progress_button(id, label, None, help, on_click, cx)
}

/// Destructive / Cancel button with dedicated AA red semantics.
pub fn danger_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    help: HelpTopic,
    on_click: impl Fn(&mut StudioApp, &ClickEvent, &mut gpui::Window, &mut Context<StudioApp>) + 'static,
    cx: &mut Context<StudioApp>,
) -> Stateful<Div> {
    with_hover_hint(
        div()
            .id(id)
            .h(px(30.0))
            .px_3()
            .rounded_md()
            .cursor_pointer()
            .bg(rgb(DANGER_BG))
            .border_1()
            .border_color(rgb(DANGER))
            .text_xs()
            .text_color(rgb(0xFFB4B0))
            .flex()
            .items_center()
            .justify_center()
            .hover(|s| s.bg(rgb(0x422023)))
            .on_click(cx.listener(on_click))
            .child(label.into()),
        help,
        cx,
    )
}

/// Explicit ON/OFF toggle switch row (unmistakable state via switch thumb + accent track).
pub fn toggle_row(
    id: impl Into<ElementId>,
    label: &'static str,
    checked: bool,
    help: HelpTopic,
    on_toggle: impl Fn(&mut StudioApp, &ClickEvent, &mut gpui::Window, &mut Context<StudioApp>) + 'static,
    cx: &mut Context<StudioApp>,
) -> Stateful<Div> {
    with_hover_hint(
        div()
            .id(id)
            .w_full()
            .py_1()
            .cursor_pointer()
            .flex()
            .items_center()
            .justify_between()
            .on_click(cx.listener(on_toggle))
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(if checked { TEXT_PRIMARY } else { TEXT_SECONDARY }))
                    .child(label),
            )
            .child(
                div()
                    .w(px(36.0))
                    .h(px(20.0))
                    .rounded_full()
                    .p(px(2.0))
                    .bg(rgb(if checked { CTA_PRIMARY } else { TRACK_BG }))
                    .border_1()
                    .border_color(rgb(if checked { ACCENT } else { BORDER_CONTROL }))
                    .flex()
                    .items_center()
                    .when(checked, |d| d.justify_end())
                    .when(!checked, |d| d.justify_start())
                    .child(
                        div()
                            .w(px(14.0))
                            .h(px(14.0))
                            .rounded_full()
                            .bg(rgb(if checked { CTA_TEXT } else { TEXT_MUTED })),
                    ),
            ),
        help,
        cx,
    )
}

/// Segmented option chip inside a darker track (`TRACK_BG`) so selected vs unselected is unmistakable.
pub fn segment_item(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    selected: bool,
    help: HelpTopic,
    on_click: impl Fn(&mut StudioApp, &ClickEvent, &mut gpui::Window, &mut Context<StudioApp>) + 'static,
    cx: &mut Context<StudioApp>,
) -> Stateful<Div> {
    with_hover_hint(
        div()
            .id(id)
            .px_2p5()
            .py_1()
            .rounded_sm()
            .cursor_pointer()
            .text_xs()
            .bg(rgb(if selected { ACCENT_SOFT } else { TRACK_BG }))
            .border_1()
            .border_color(rgb(if selected { ACCENT } else { TRACK_BG }))
            .text_color(rgb(if selected { CTA_TEXT } else { TEXT_MUTED }))
            .font_weight(if selected {
                gpui::FontWeight::SEMIBOLD
            } else {
                gpui::FontWeight::NORMAL
            })
            .hover(|s| {
                s.bg(rgb(if selected {
                    ACCENT_SOFT
                } else {
                    L3_SURFACE
                }))
            })
            .on_click(cx.listener(on_click))
            .child(label.into()),
        help,
        cx,
    )
}

/// Inset editable text box with native cursor caret, blue selection highlight,
/// arrow/word navigation, `Ctrl+A/C/X/V`, double/triple click, and mouse click-and-drag selection.
pub fn inset_input(
    id: impl Into<ElementId>,
    field: EditField,
    app: &StudioApp,
    value: &str,
    placeholder: &'static str,
    is_editing: bool,
    help: HelpTopic,
    cx: &mut Context<StudioApp>,
) -> Div {
    let bounds_ref = Arc::clone(&app.text_input.active_bounds);
    let inner = with_hover_hint(
        div()
            .id(id)
            .w_full()
            .min_h(px(32.0))
            .px_2p5()
            .py_1p5()
            .rounded_md()
            .cursor_text()
            .bg(rgb(INPUT_INSET_BG))
            .border_1()
            .border_color(rgb(if is_editing { BORDER_FOCUS } else { BORDER_INPUT }))
            .text_xs()
            .overflow_hidden()
            .flex()
            .items_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                    let was_active = this.active_field == Some(field);
                    if !was_active {
                        this.begin_edit(field);
                    }
                    let idx = if was_active {
                        this.text_input.char_index_for_x(ev.position.x)
                    } else {
                        this.text_input.char_len()
                    };
                    if ev.click_count >= 3 {
                        this.text_input.select_all();
                        this.text_input.dragging = false;
                    } else if ev.click_count == 2 {
                        this.text_input.select_word_at(idx);
                        this.text_input.dragging = false;
                    } else {
                        if ev.modifiers.shift {
                            if this.text_input.anchor.is_none() {
                                this.text_input.anchor = Some(this.text_input.cursor);
                            }
                            this.text_input.cursor = idx;
                        } else {
                            this.text_input.cursor = idx;
                            this.text_input.anchor = Some(idx);
                        }
                        this.text_input.dragging = true;
                    }
                    cx.notify();
                }),
            )
            .on_mouse_move(cx.listener(move |this, ev: &MouseMoveEvent, _, cx| {
                if this.active_field == Some(field)
                    && this.text_input.dragging
                    && ev.pressed_button == Some(MouseButton::Left)
                {
                    this.text_input.cursor = this.text_input.char_index_for_x(ev.position.x);
                    cx.notify();
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(move |this, _ev: &MouseUpEvent, _, cx| {
                    if this.active_field == Some(field) && this.text_input.dragging {
                        this.text_input.dragging = false;
                        if this.text_input.anchor == Some(this.text_input.cursor) {
                            this.text_input.anchor = None;
                        }
                        cx.notify();
                    }
                }),
            )
            .child(if is_editing {
                let (before, selected, after, has_sel) = app.text_input.visual_parts();
                div()
                    .w_full()
                    .flex()
                    .items_center()
                    .overflow_hidden()
                    .when(!before.is_empty(), |d| {
                        d.child(div().text_color(rgb(TEXT_PRIMARY)).child(before))
                    })
                    .when(has_sel, |d| {
                        d.child(
                            div()
                                .bg(rgba(0x2F81F788))
                                .rounded(px(2.0))
                                .text_color(rgb(CTA_TEXT))
                                .child(selected),
                        )
                    })
                    .when(!has_sel, |d| {
                        d.child(
                            div()
                                .w(px(1.5))
                                .h(px(14.0))
                                .bg(rgb(ACCENT)),
                        )
                    })
                    .when(!after.is_empty(), |d| {
                        d.child(div().text_color(rgb(TEXT_PRIMARY)).child(after))
                    })
            } else if value.is_empty() {
                div().text_color(rgb(TEXT_MUTED)).child(placeholder.to_string())
            } else {
                div().text_color(rgb(TEXT_PRIMARY)).child(value.to_string())
            }),
        help,
        cx,
    );

    if is_editing {
        div()
            .w_full()
            .on_children_prepainted(move |bounds_list, _window, _cx| {
                if let Some(b) = bounds_list.first() {
                    if let Ok(mut g) = bounds_ref.lock() {
                        *g = Some(*b);
                    }
                }
            })
            .child(inner)
    } else {
        div().w_full().child(inner)
    }
}

/// Read-only informational badge (never has button border or hover highlight).
pub fn readonly_badge(label: impl Into<SharedString>, text_color: u32, bg_color: u32) -> Div {
    div()
        .px_2()
        .py(px(2.0))
        .rounded_sm()
        .bg(rgb(bg_color))
        .text_size(px(10.0))
        .text_color(rgb(text_color))
        .child(label.into())
}

/// Uppercase section header with generous vertical separation for negative space.
pub fn section_heading(title: &'static str) -> Div {
    div()
        .pt_2()
        .pb_1()
        .text_size(px(10.0))
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .text_color(rgb(TEXT_MUTED))
        .child(title)
}

/// Collapsible "Avançado" accordion (progressive disclosure — collapsed by default).
pub fn advanced_accordion(
    id: impl Into<ElementId>,
    title: &'static str,
    open: bool,
    help: HelpTopic,
    on_toggle: impl Fn(&mut StudioApp, &ClickEvent, &mut gpui::Window, &mut Context<StudioApp>) + 'static,
    cx: &mut Context<StudioApp>,
) -> Stateful<Div> {
    let arrow = if open { "▾" } else { "▸" };
    with_hover_hint(
        div()
            .id(id)
            .w_full()
            .pt_2()
            .pb_1()
            .border_t_1()
            .border_color(rgb(BORDER_DIVIDER))
            .cursor_pointer()
            .flex()
            .items_center()
            .justify_between()
            .on_click(cx.listener(on_toggle))
            .child(
                div()
                    .text_size(px(11.0))
                    .text_color(rgb(TEXT_SECONDARY))
                    .child(format!("{} {}", arrow, title)),
            )
            .child(
                div()
                    .text_size(px(10.0))
                    .text_color(rgb(TEXT_MUTED))
                    .child(if open { "ocultar" } else { "expandir" }),
            ),
        help,
        cx,
    )
}
