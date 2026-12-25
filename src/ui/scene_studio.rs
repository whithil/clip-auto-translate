use crate::ui::canvas::render_canvas_stage;
use crate::ui::help::HelpTopic;
use crate::ui::left_panels::{render_export_panel, render_subtitles_panel};
use crate::ui::right_panels::{render_right_drawer, render_right_rail};
use crate::ui::state::{LeftTab, StudioApp};
use crate::ui::theme::*;
use crate::ui::widgets::{rail_icon_button, with_hover_hint};
use gpui::{div, prelude::*, px, rgb, Context, IntoElement};

/// Scene 4 — Estúdio & Export:
/// Full-bleed video canvas with VS Code / Obsidian-style 48px collapsible rails (collapsed by default)
/// dedicated strictly to final polish: Subtitles, Style/Typography, ASS FX/Reframe, and FFmpeg Export.
pub fn render_scene_studio(app: &StudioApp, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let open_drawers = usize::from(matches!(
        app.active_left_tab,
        Some(LeftTab::Subtitles | LeftTab::Export)
    )) + usize::from(app.active_right_tab.is_some());
    let (max_w, max_h) = match open_drawers {
        0 => (1060, 600),
        1 => (780, 560),
        _ => (580, 520),
    };

    div()
        .flex_1()
        .min_h_0()
        .w_full()
        .flex()
        .flex_row()
        // Left 48px Rail (strictly Studio tools: Subtitles + monochrome Export glyph!)
        .child(
            div()
                .w(px(RAIL_WIDTH))
                .h_full()
                .py_2()
                .bg(rgb(L1_CHROME))
                .border_r_1()
                .border_color(rgb(BORDER_DIVIDER))
                .flex()
                .flex_col()
                .items_center()
                .gap_2()
                .child(rail_icon_button(
                    "studio-rail-subs",
                    "≡",
                    "Texto",
                    app.active_left_tab == Some(LeftTab::Subtitles),
                    if !app.ocr_events.is_empty() {
                        Some(ACCENT)
                    } else {
                        None
                    },
                    true,
                    HelpTopic::StudioRailSubtitles,
                    |this, _, _, cx| {
                        this.toggle_left_tab(LeftTab::Subtitles);
                        cx.notify();
                    },
                    cx,
                ))
                .child(rail_icon_button(
                    "studio-rail-export",
                    "↗",
                    "Export",
                    app.active_left_tab == Some(LeftTab::Export),
                    None,
                    true,
                    HelpTopic::StudioRailExport,
                    |this, _, _, cx| {
                        this.toggle_left_tab(LeftTab::Export);
                        cx.notify();
                    },
                    cx,
                )),
        )
        // Optional Left Drawer (Subtitles or Export)
        .when(
            matches!(
                app.active_left_tab,
                Some(LeftTab::Subtitles | LeftTab::Export)
            ),
            |d| {
                let is_export = app.active_left_tab == Some(LeftTab::Export);
                let title = if is_export {
                    "Exportação (FFmpeg)"
                } else {
                    "Legendas & Roteiro"
                };
                let body = if is_export {
                    render_export_panel(app, cx).into_any_element()
                } else {
                    render_subtitles_panel(app, cx).into_any_element()
                };
                d.child(
                    div()
                        .id("studio-left-drawer")
                        .w(px(LEFT_DRAWER_WIDTH))
                        .h_full()
                        .bg(rgb(L2_DRAWER))
                        .border_r_1()
                        .border_color(rgb(BORDER_DIVIDER))
                        .p_4()
                        .flex()
                        .flex_col()
                        .gap_3()
                        .overflow_y_scroll()
                        .child(
                            div()
                                .pb_2()
                                .border_b_1()
                                .border_color(rgb(BORDER_DIVIDER))
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_sm()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child(title),
                                )
                                .child(with_hover_hint(
                                    div()
                                        .id("studio-close-left")
                                        .px_1p5()
                                        .py_0p5()
                                        .rounded_sm()
                                        .cursor_pointer()
                                        .text_xs()
                                        .text_color(rgb(TEXT_MUTED))
                                        .hover(|s| s.bg(rgb(L3_SURFACE)))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.active_left_tab = None;
                                            cx.notify();
                                        }))
                                        .child("✕"),
                                    HelpTopic::CloseDrawer,
                                    cx,
                                )),
                        )
                        .child(body),
                )
            },
        )
        // Center: Full Canvas with Preview 1:1 libass toggle enabled
        .child(render_canvas_stage(app, max_w, max_h, true, cx))
        // Optional Right Drawer (Style/Typography or Reframe/ASS FX)
        .when(app.active_right_tab.is_some(), |d| {
            d.child(render_right_drawer(app, cx))
        })
        // Right 48px Rail
        .child(render_right_rail(app, cx))
}
