use crate::model::{AppScene, CleanMethod, OcrScriptPack, RoiKind};
use crate::subtitles::format_ui_time;
use crate::ui::canvas::render_canvas_stage;
use crate::ui::help::HelpTopic;
use crate::ui::state::{ActiveJobKind, StudioApp};
use crate::ui::theme::*;
use crate::ui::widgets::*;
use gpui::{div, prelude::*, px, rgb, Context, IntoElement};

/// Scene 2 — Detecção & Limpeza (Multi-Texto OCR + ROI + VSR):
/// Focused workspace where the original video stays 100% clean (no premature text overlay),
/// showing only numbered bounding-boxes & ROIs so the user can review/dismiss detections before cleaning.
pub fn render_scene_detect(app: &StudioApp, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let enabled_count = app.ocr_events.iter().filter(|e| e.enabled).count();
    let active_bbox_count = app
        .ocr_events
        .iter()
        .filter(|e| e.enabled && e.bbox_px.is_some())
        .count();
    let has_any_events = !app.ocr_events.is_empty();
    let needs_cleaning = active_bbox_count > 0
        && app.clean_video.is_none()
        && app.clean_method != CleanMethod::AssBackdrop;
    let ocr_ok = app.ocr_models_ready();
    let migan_ok = app.migan_ready();
    let lama_ok = app.lama_ready();

    div()
        .flex_1()
        .min_h_0()
        .w_full()
        .flex()
        .flex_row()
        // Focused left control panel (360px)
        .child(
            div()
                .id("scene-detect-panel")
                .w(px(360.0))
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
                                .child("Detecção & Limpeza (VSR)"),
                        )
                        .child(readonly_badge(
                            format!("{} ativos", enabled_count),
                            if enabled_count > 0 { SUCCESS } else { TEXT_MUTED },
                            L1_CHROME,
                        )),
                )
                // Step 1: OCR Script + ROI + Detect CTA (demotes to secondary once blocks are detected!)
                .child(section_heading("1. DETECTAR TEXTOS NA TELA (MULTI-BBOX)"))
                .child(
                    div()
                        .p_1()
                        .rounded_md()
                        .bg(rgb(TRACK_BG))
                        .flex()
                        .flex_wrap()
                        .gap_1()
                        .children(OcrScriptPack::ALL.iter().map(|&pack| {
                            segment_item(
                                ("s2-ocr-pack", pack as usize),
                                pack.label(),
                                app.ocr_script == pack,
                                HelpTopic::OcrScript(pack),
                                move |this, _, _, cx| {
                                    this.ocr_script = pack;
                                    cx.notify();
                                },
                                cx,
                            )
                        })),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap_1p5()
                        .child(segment_item(
                            "s2-roi-inc",
                            "+ Área Legenda",
                            app.roi_draw_mode == Some(RoiKind::Include),
                            HelpTopic::RoiInclude,
                            |this, _, _, cx| {
                                this.roi_draw_mode = if this.roi_draw_mode == Some(RoiKind::Include)
                                {
                                    None
                                } else {
                                    Some(RoiKind::Include)
                                };
                                cx.notify();
                            },
                            cx,
                        ))
                        .child(segment_item(
                            "s2-roi-exc",
                            "- Ignorar Zona",
                            app.roi_draw_mode == Some(RoiKind::Exclude),
                            HelpTopic::RoiExclude,
                            |this, _, _, cx| {
                                this.roi_draw_mode = if this.roi_draw_mode == Some(RoiKind::Exclude)
                                {
                                    None
                                } else {
                                    Some(RoiKind::Exclude)
                                };
                                cx.notify();
                            },
                            cx,
                        ))
                        .when(!app.rois.is_empty(), |d| {
                            d.child(danger_button(
                                "s2-roi-clear",
                                "Limpar ROIs",
                                HelpTopic::RoiClear,
                                |this, _, _, cx| {
                                    this.rois.clear();
                                    this.roi_draw_mode = None;
                                    this.preview_dirty = true;
                                    cx.notify();
                                },
                                cx,
                            ))
                        }),
                )
                .child(if !has_any_events {
                    cta_progress_button(
                        "s2-cta-ocr",
                        if app.job_progress(ActiveJobKind::Ocr).is_some() {
                            "Detectando OCR"
                        } else {
                            "Detectar Blocos de Texto (OCR)"
                        },
                        app.is_busy() || app.source_video.is_none(),
                        app.job_progress(ActiveJobKind::Ocr),
                        HelpTopic::OcrDetectCta,
                        |this, _, _, cx| {
                            this.start_ocr_only();
                            cx.notify();
                        },
                        cx,
                    )
                    .into_any_element()
                } else {
                    secondary_progress_button(
                        "s2-cta-ocr",
                        if app.job_progress(ActiveJobKind::Ocr).is_some() {
                            "Detectando OCR"
                        } else {
                            "Re-detectar Blocos (OCR)"
                        },
                        app.job_progress(ActiveJobKind::Ocr),
                        HelpTopic::OcrDetectCta,
                        |this, _, _, cx| {
                            this.start_ocr_only();
                            cx.notify();
                        },
                        cx,
                    )
                    .into_any_element()
                })
                // Quiet, demoted soft-sub option (never highlighted in blue — honest ASR warning!)
                .when_some(app.detected_soft_sub.clone(), |d, soft_path| {
                    d.child(
                        div()
                            .p_2()
                            .rounded_md()
                            .bg(rgb(L1_CHROME))
                            .border_1()
                            .border_color(rgb(BORDER_DIVIDER))
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child("Legenda de texto disponível no link"),
                            )
                            .child(
                                div()
                                    .text_size(px(10.0))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child("Atenção: no Reddit/TikTok costuma ser ASR imprecisa e não apaga textos gravados na imagem."),
                            )
                            .child(secondary_button(
                                "detect-import-soft",
                                "Importar soft-sub mesmo assim",
                                HelpTopic::ImportSoftSub,
                                move |this, _, _, cx| {
                                    this.load_local_subtitles(soft_path.clone());
                                    this.go_to_scene(AppScene::TranslateAi);
                                    cx.notify();
                                },
                                cx,
                            )),
                    )
                })
                // Detected blocks review list (toggle enable/disable false positives before cleaning!)
                .when(!app.ocr_events.is_empty(), |d| {
                    d.child(section_heading("BLOCOS DETECTADOS (CLIQUE PARA REVISAR)"))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap_1p5()
                                .children(app.ocr_events.iter().enumerate().map(|(idx, ev)| {
                                    let start = ev.start_ms;
                                    let enabled = ev.enabled;
                                    let region_tag = if ev.has_box_bg {
                                        format!("{} · Caixa", ev.block_label)
                                    } else {
                                        ev.block_label.clone()
                                    };
                                    div()
                                        .w_full()
                                        .p_2()
                                        .rounded_md()
                                        .bg(rgb(if enabled { L3_SURFACE } else { L1_CHROME }))
                                        .border_1()
                                        .border_color(rgb(if idx == app.selected_event_idx {
                                            ACCENT
                                        } else {
                                            BORDER_DIVIDER
                                        }))
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .gap_2()
                                        .child(with_hover_hint(
                                            div()
                                                .id(("s2-blk-seek", idx))
                                                .flex_1()
                                                .min_w_0()
                                                .cursor_pointer()
                                                .flex()
                                                .flex_col()
                                                .gap_0p5()
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.selected_event_idx = idx;
                                                    this.seek_to_ms(start);
                                                    cx.notify();
                                                }))
                                                .child(
                                                    div()
                                                        .flex()
                                                        .flex_wrap()
                                                        .items_center()
                                                        .gap_1p5()
                                                        .text_size(px(10.0))
                                                        .text_color(rgb(TEXT_MUTED))
                                                        .child(format!(
                                                            "#{} · {} · {}",
                                                            ev.id,
                                                            region_tag,
                                                            format_ui_time(ev.start_ms)
                                                        ))
                                                        .when(ev.reveal_steps.len() >= 2, |d| {
                                                            d.child(
                                                                div()
                                                                    .px_1p5()
                                                                    .py(px(1.0))
                                                                    .rounded_sm()
                                                                    .bg(rgb(ACCENT_SOFT))
                                                                    .text_size(px(9.5))
                                                                    .text_color(rgb(ACCENT))
                                                                    .child("Progressivo"),
                                                            )
                                                        })
                                                        .when(!enabled, |d| {
                                                            d.when_some(
                                                                ev.filter_reason.clone(),
                                                                |d2, reason| {
                                                                    d2.child(
                                                                        div()
                                                                            .px_1p5()
                                                                            .py(px(1.0))
                                                                            .rounded_sm()
                                                                            .bg(rgb(0x332A12))
                                                                            .text_size(px(9.5))
                                                                            .text_color(rgb(
                                                                                HINT_YELLOW,
                                                                            ))
                                                                            .child(reason),
                                                                    )
                                                                },
                                                            )
                                                        }),
                                                )
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .text_color(rgb(if enabled {
                                                            TEXT_PRIMARY
                                                        } else {
                                                            TEXT_MUTED
                                                        }))
                                                        .truncate()
                                                        .child(ev.raw_text.replace('\n', " ")),
                                                ),
                                            HelpTopic::BlockSeek,
                                            cx,
                                        ))
                                        .child(with_hover_hint(
                                            div()
                                                .id(("s2-blk-toggle", idx))
                                                .w(px(24.0))
                                                .h(px(24.0))
                                                .rounded_sm()
                                                .cursor_pointer()
                                                .bg(rgb(if enabled { SUCCESS_BG } else { DANGER_BG }))
                                                .text_xs()
                                                .text_color(rgb(if enabled { SUCCESS } else { DANGER }))
                                                .flex()
                                                .items_center()
                                                .justify_center()
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if let Some(e) = this.ocr_events.get_mut(idx) {
                                                        e.enabled = !e.enabled;
                                                        if e.enabled {
                                                            e.filter_reason = None;
                                                        }
                                                        this.bump_ass_preview();
                                                        cx.notify();
                                                    }
                                                }))
                                                .child(if enabled { "✓" } else { "✕" }),
                                            HelpTopic::BlockToggle,
                                            cx,
                                        ))
                                })),
                        )
                })
                // Step 2: Hardsub Cleanup (takes Primary Blue CTA spotlight whenever hardsubs are detected & uncleaned!)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(section_heading("2. REMOVER HARDSUBS DO VÍDEO"))
                        .when(needs_cleaning, |d| {
                            d.child(readonly_badge(
                                format!("⚠ {} sem limpar", active_bbox_count),
                                HINT_YELLOW,
                                0x332A12,
                            ))
                        })
                        .when(app.clean_video.is_some(), |d| {
                            d.child(readonly_badge("✓ Limpo", SUCCESS, SUCCESS_BG))
                        }),
                )
                .child(
                    div()
                        .p_1()
                        .rounded_md()
                        .bg(rgb(TRACK_BG))
                        .flex()
                        .flex_wrap()
                        .gap_1()
                        .children(CleanMethod::ALL.iter().map(|&method| {
                            segment_item(
                                ("s2-clean-m", method as usize),
                                method.label(),
                                app.clean_method == method,
                                HelpTopic::CleanMethod(method),
                                move |this, _, _, cx| {
                                    this.clean_method = method;
                                    this.bump_ass_preview();
                                    cx.notify();
                                },
                                cx,
                            )
                        })),
                )
                .child(if needs_cleaning {
                    cta_progress_button(
                        "s2-run-clean",
                        if app.job_progress(ActiveJobKind::Clean).is_some() {
                            "Limpando hardsubs".to_string()
                        } else {
                            format!("Limpar Hardsubs ({}) →", app.clean_method.label())
                        },
                        app.is_busy() || app.source_video.is_none(),
                        app.job_progress(ActiveJobKind::Clean),
                        HelpTopic::CleanHardsubsCta,
                        |this, _, _, cx| {
                            this.start_clean_hardsubs();
                            cx.notify();
                        },
                        cx,
                    )
                    .into_any_element()
                } else {
                    secondary_progress_button(
                        "s2-run-clean",
                        if app.job_progress(ActiveJobKind::Clean).is_some() {
                            "Limpando hardsubs"
                        } else if app.clean_video.is_some() {
                            "Re-limpar Hardsubs"
                        } else {
                            "Limpar Hardsubs Agora"
                        },
                        app.job_progress(ActiveJobKind::Clean),
                        HelpTopic::CleanHardsubsCta,
                        |this, _, _, cx| {
                            this.start_clean_hardsubs();
                            cx.notify();
                        },
                        cx,
                    )
                    .into_any_element()
                })
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap_1p5()
                        .child(readonly_badge(
                            if ocr_ok { "PP-OCR: Local" } else { "PP-OCR: Sob demanda" },
                            if ocr_ok { SUCCESS } else { TEXT_MUTED },
                            L1_CHROME,
                        ))
                        .child(readonly_badge(
                            if migan_ok { "MI-GAN: Local" } else { "MI-GAN: 28 MB" },
                            if migan_ok { SUCCESS } else { TEXT_MUTED },
                            L1_CHROME,
                        ))
                        .child(readonly_badge(
                            if lama_ok { "LaMa: Local" } else { "LaMa: 208 MB" },
                            if lama_ok { SUCCESS } else { TEXT_MUTED },
                            L1_CHROME,
                        )),
                )
                .child(advanced_accordion(
                    "s2-adv-ocr",
                    "Avançado (FPS OCR, dilatação e importar .SRT)",
                    app.adv_ocr,
                    HelpTopic::AdvancedOcr,
                    |this, _, _, cx| {
                        this.adv_ocr = !this.adv_ocr;
                        cx.notify();
                    },
                    cx,
                ))
                .when(app.adv_ocr, |d| {
                    d.child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_2()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(TEXT_SECONDARY))
                                            .child(format!("FPS OCR: {:.1}", app.config.ocr_sample_fps)),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .gap_1()
                                            .child(secondary_button(
                                                "s2-fps-dec",
                                                "-",
                                                HelpTopic::OcrFps,
                                                |this, _, _, cx| {
                                                    this.config.ocr_sample_fps =
                                                        (this.config.ocr_sample_fps - 0.5).max(0.5);
                                                    cx.notify();
                                                },
                                                cx,
                                            ))
                                            .child(secondary_button(
                                                "s2-fps-inc",
                                                "+",
                                                HelpTopic::OcrFps,
                                                |this, _, _, cx| {
                                                    this.config.ocr_sample_fps =
                                                        (this.config.ocr_sample_fps + 0.5).min(5.0);
                                                    cx.notify();
                                                },
                                                cx,
                                            )),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(TEXT_SECONDARY))
                                            .child(format!("Dilatação: {} px", app.config.mask_dilation_px)),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .gap_1()
                                            .child(secondary_button(
                                                "s2-dil-dec",
                                                "-",
                                                HelpTopic::MaskDilation,
                                                |this, _, _, cx| {
                                                    this.config.mask_dilation_px =
                                                        this.config.mask_dilation_px.saturating_sub(2);
                                                    cx.notify();
                                                },
                                                cx,
                                            ))
                                            .child(secondary_button(
                                                "s2-dil-inc",
                                                "+",
                                                HelpTopic::MaskDilation,
                                                |this, _, _, cx| {
                                                    this.config.mask_dilation_px =
                                                        (this.config.mask_dilation_px + 2).min(32);
                                                    cx.notify();
                                                },
                                                cx,
                                            )),
                                    ),
                            )
                            .child(secondary_button(
                                "s2-import-manual-sub",
                                "Importar .SRT / .ASS / .YML...",
                                HelpTopic::ImportManualSub,
                                |this, _, _, cx| {
                                    if let Some(p) = rfd::FileDialog::new()
                                        .add_filter("Legendas", &["srt", "ass", "vtt", "yml", "yaml"])
                                        .pick_file()
                                    {
                                        this.load_local_subtitles(p);
                                        cx.notify();
                                    }
                                },
                                cx,
                            )),
                    )
                }),
        )
        // Center: Clean Video Canvas (no premature text overlay!)
        .child(render_canvas_stage(app, 860, 560, false, cx))
}
