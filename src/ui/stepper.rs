use crate::model::AppScene;
use crate::ui::help::HelpTopic;
use crate::ui::state::StudioApp;
use crate::ui::theme::*;
use crate::ui::widgets::{readonly_badge, with_hover_hint};
use gpui::{div, prelude::*, px, rgb, Context, IntoElement};

/// Top 44px Game-Scene Stepper bar: clear stage progression with free back/forth navigation.
pub fn render_top_stepper(app: &StudioApp, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let has_video = app.source_video.is_some();
    let has_ocr = !app.ocr_events.is_empty();
    let has_clean = app.clean_video.is_some();
    let has_trans = app
        .ocr_events
        .iter()
        .any(|e| e.enabled && !e.translated_text.trim().is_empty());
    let has_dub = app.dubbed_mix_wav.is_some();

    div()
        .w_full()
        .h(px(44.0))
        .px_4()
        .bg(rgb(L1_CHROME))
        .border_b_1()
        .border_color(rgb(BORDER_DIVIDER))
        .flex()
        .items_center()
        .justify_between()
        .gap_4()
        // Left: Brand mark
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    div()
                        .w(px(8.0))
                        .h(px(8.0))
                        .rounded_full()
                        .bg(rgb(CTA_PRIMARY)),
                )
                .child(
                    div()
                        .text_xs()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(TEXT_PRIMARY))
                        .child("Clip Auto-Translate"),
                ),
        )
        // Center: 4 Game-Scene steps
        .child(
            div()
                .flex()
                .items_center()
                .gap_1p5()
                .children(AppScene::ALL.iter().map(|&scene| {
                    let active = app.current_scene == scene;
                    let unlocked = scene == AppScene::Ingest || has_video;
                    let completed = match scene {
                        AppScene::Ingest => has_video,
                        AppScene::DetectClean => has_ocr || has_clean,
                        AppScene::TranslateAi => has_trans,
                        AppScene::DubbingAi => has_dub,
                        AppScene::StudioExport => false,
                    };

                    let step_badge = if completed && !active {
                        "✓".to_string()
                    } else {
                        scene.step_number().to_string()
                    };

                    let mut item = div()
                        .id(("scene-step", scene as usize))
                        .px_3()
                        .py_1()
                        .rounded_md()
                        .flex()
                        .items_center()
                        .gap_2()
                        .bg(rgb(if active { ACCENT_SOFT } else { L1_CHROME }))
                        .border_1()
                        .border_color(rgb(if active { ACCENT } else { L1_CHROME }))
                        .child(
                            div()
                                .w(px(18.0))
                                .h(px(18.0))
                                .rounded_full()
                                .bg(rgb(if active {
                                    CTA_PRIMARY
                                } else if completed {
                                    SUCCESS_BG
                                } else {
                                    L2_DRAWER
                                }))
                                .text_size(px(10.0))
                                .font_weight(gpui::FontWeight::BOLD)
                                .text_color(rgb(if active {
                                    CTA_TEXT
                                } else if completed {
                                    SUCCESS
                                } else {
                                    TEXT_MUTED
                                }))
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(step_badge),
                        )
                        .child(
                            div()
                                .text_xs()
                                .font_weight(if active {
                                    gpui::FontWeight::SEMIBOLD
                                } else {
                                    gpui::FontWeight::NORMAL
                                })
                                .text_color(rgb(if active {
                                    CTA_TEXT
                                } else if unlocked {
                                    TEXT_SECONDARY
                                } else {
                                    TEXT_MUTED
                                }))
                                .child(scene.label()),
                        );

                    if unlocked {
                        item = item
                            .cursor_pointer()
                            .hover(|s| {
                                s.bg(rgb(if active { ACCENT_SOFT } else { L2_DRAWER }))
                            })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.request_scene_transition(scene);
                                cx.notify();
                            }));
                    }

                    with_hover_hint(item, HelpTopic::Scene(scene), cx)
                })),
        )
        // Right: Active clip title badge
        .child(if !app.metadata.title.is_empty() {
            readonly_badge(
                app.metadata.title.chars().take(30).collect::<String>(),
                TEXT_SECONDARY,
                L2_DRAWER,
            )
        } else {
            readonly_badge("Sem clipe", TEXT_MUTED, L2_DRAWER)
        })
}
