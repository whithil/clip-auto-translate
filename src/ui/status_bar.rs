use crate::model::VramState;
use crate::ui::help::HelpTopic;
use crate::ui::state::StudioApp;
use crate::ui::theme::*;
use crate::ui::widgets::readonly_badge;
use gpui::{div, prelude::*, px, rgb, Context, IntoElement};

pub fn render_status_bar(app: &StudioApp, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let vram_color = match app.vram_state {
        VramState::Idle => SUCCESS,
        VramState::VsrOnnx | VramState::LlmVulkan | VramState::TtsVulkan => HINT_YELLOW,
        VramState::FfmpegExport => ACCENT,
    };

    let res_label = if app.video_info.width > 0 {
        format!(
            "{}×{} · {:.0}fps",
            app.video_info.width, app.video_info.height, app.video_info.fps
        )
    } else {
        "Sem vídeo".into()
    };

    let hovered_topic = app.hover_topic;

    div()
        .w_full()
        .h(px(STATUS_BAR_HEIGHT))
        .px_3()
        .bg(rgb(L1_CHROME))
        .border_t_1()
        .border_color(rgb(BORDER_DIVIDER))
        .flex()
        .items_center()
        .justify_between()
        .gap_3()
        // Left / Center: High-contrast yellow hover explanation + [F1] visual guide badge
        .child(if let Some(topic) = hovered_topic {
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    div()
                        .w(px(3.0))
                        .h(px(13.0))
                        .rounded_full()
                        .bg(rgb(HINT_YELLOW)),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_xs()
                        .text_color(rgb(HINT_YELLOW))
                        .truncate()
                        .child(topic.status_hint()),
                )
                .child(
                    div()
                        .id("status-f1-hovered")
                        .px_1p5()
                        .py(px(1.0))
                        .rounded_sm()
                        .cursor_pointer()
                        .bg(rgb(ACCENT_SOFT))
                        .border_1()
                        .border_color(rgb(ACCENT))
                        .text_size(px(10.0))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(0x7FD8FF))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.active_help_topic = Some(topic);
                            cx.notify();
                        }))
                        .child("F1 · Guia visual"),
                )
        } else {
            let scene_topic = HelpTopic::Scene(app.current_scene);
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_xs()
                        .text_color(rgb(TEXT_SECONDARY))
                        .truncate()
                        .child(app.status_msg.clone()),
                )
                .child(
                    div()
                        .id("status-f1-scene")
                        .px_1p5()
                        .py(px(1.0))
                        .rounded_sm()
                        .cursor_pointer()
                        .bg(rgb(L2_DRAWER))
                        .border_1()
                        .border_color(rgb(BORDER_CONTROL))
                        .text_size(px(10.0))
                        .text_color(rgb(TEXT_SECONDARY))
                        .hover(|s| s.bg(rgb(L3_SURFACE)))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.active_help_topic = Some(scene_topic);
                            cx.notify();
                        }))
                        .child("F1 · Ajuda"),
                )
        })
        // Right: Read-only telemetry badges
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(readonly_badge(app.vram_state.badge_label(), vram_color, L2_DRAWER))
                .child(readonly_badge(res_label, TEXT_MUTED, L2_DRAWER)),
        )
}
