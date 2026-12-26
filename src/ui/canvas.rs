use crate::model::{AppScene, RoiBox, RoiKind};
use crate::subtitles::format_ui_time;
use crate::ui::help::HelpTopic;
use crate::ui::state::{ActiveJobKind, StudioApp};
use crate::ui::theme::*;
use crate::ui::widgets::{
    danger_button, readonly_badge, secondary_button, secondary_progress_button, segment_item,
    with_hover_hint, wizard_next_button,
};
use crate::video::fit_preview_size;
use gpui::{
    div, img, prelude::*, px, rgb, rgba, Context, IntoElement, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent,
};
use std::sync::Arc;

/// Reusable video canvas + fluid timeline scrubber used by Scene 2 (`DetectClean`) and Scene 4 (`StudioExport`).
/// Uses `on_children_prepainted` to capture exact window-space `Bounds` for pixel-accurate ROI dragging & seeking.
pub fn render_canvas_stage(
    app: &StudioApp,
    max_w: u32,
    max_h: u32,
    show_libass_toggle: bool,
    cx: &mut Context<StudioApp>,
) -> impl IntoElement {
    let has_video = app.source_video.is_some();
    let is_playing = app.audio_player.is_playing();
    let dur_ms = (app.video_info.duration_sec.max(0.01) * 1000.0) as u64;
    let time_frac = if dur_ms > 0 {
        (app.current_time_ms as f32 / dur_ms as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let (disp_w, disp_h) = if has_video {
        fit_preview_size(app.video_info.width, app.video_info.height, max_w, max_h)
    } else {
        (760, 428)
    };

    let active_sub_text = app
        .ocr_events
        .iter()
        .filter(|e| {
            e.enabled
                && app.current_time_ms >= e.start_ms
                && (app.current_time_ms < e.end_ms || e.start_ms == e.end_ms)
        })
        .map(|e| e.display_text().replace('\n', " · "))
        .collect::<Vec<_>>()
        .join("  |  ");

    let canvas_bounds_ref = Arc::clone(&app.canvas_bounds);
    let scrubber_bounds_ref = Arc::clone(&app.scrubber_bounds);

    div()
        .flex_1()
        .min_w(px(360.0))
        .h_full()
        .bg(rgb(L0_CANVAS))
        .flex()
        .flex_col()
        .justify_between()
        .p_4()
        .gap_3()
        // Top minimal stage toolbar
        .child(
            div()
                .w_full()
                .flex()
                .items_center()
                .justify_between()
                .gap_3()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        // Tiny unobtrusive BBoxes checkbox outside the canvas itself (no obtrusive toggle button!)
                        .child(with_hover_hint(
                            div()
                                .id("stage-show-bboxes")
                                .cursor_pointer()
                                .flex()
                                .items_center()
                                .gap_1p5()
                                .px_1()
                                .py_0p5()
                                .rounded_sm()
                                .hover(|s| s.bg(rgb(L1_CHROME)))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_bboxes = !this.show_bboxes;
                                    this.preview_dirty = true;
                                    cx.notify();
                                }))
                                .child(
                                    div()
                                        .w(px(13.0))
                                        .h(px(13.0))
                                        .rounded(px(3.0))
                                        .bg(rgb(if app.show_bboxes {
                                            ACCENT_SOFT
                                        } else {
                                            L1_CHROME
                                        }))
                                        .border_1()
                                        .border_color(rgb(if app.show_bboxes {
                                            ACCENT
                                        } else {
                                            BORDER_CONTROL
                                        }))
                                        .text_size(px(9.0))
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(ACCENT))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .child(if app.show_bboxes { "✓" } else { "" }),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.0))
                                        .text_color(rgb(if app.show_bboxes {
                                            TEXT_SECONDARY
                                        } else {
                                            TEXT_MUTED
                                        }))
                                        .child("BBoxes"),
                                ),
                            HelpTopic::CanvasBboxes,
                            cx,
                        ))
                        .when(app.clean_video.is_some(), |d| {
                            d.child(readonly_badge("Vídeo Limpo Pronto", SUCCESS, SUCCESS_BG))
                        })
                        .when(
                            app.current_scene == AppScene::StudioExport
                                && app.ocr_events.iter().any(|e| e.enabled)
                                && !app
                                    .ocr_events
                                    .iter()
                                    .any(|e| e.enabled && !e.translated_text.trim().is_empty()),
                            |d| {
                                d.child(
                                    div()
                                        .id("studio-untranslated-pill")
                                        .px_2()
                                        .py(px(2.0))
                                        .rounded_sm()
                                        .cursor_pointer()
                                        .bg(rgb(0x332A12))
                                        .border_1()
                                        .border_color(rgb(HINT_YELLOW))
                                        .text_size(px(10.0))
                                        .text_color(rgb(HINT_YELLOW))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.go_to_scene(AppScene::TranslateAi);
                                            cx.notify();
                                        }))
                                        .child("⚠ Legendas sem tradução · Ir para Etapa 3"),
                                )
                            },
                        )
                        .when(app.roi_draw_mode == Some(RoiKind::Include), |d| {
                            d.child(readonly_badge("Desenhando ROI Inclusão (arraste no vídeo)", SUCCESS, SUCCESS_BG))
                        })
                        .when(app.roi_draw_mode == Some(RoiKind::Exclude), |d| {
                            d.child(readonly_badge("Desenhando ROI Exclusão (arraste no vídeo)", DANGER, DANGER_BG))
                        }),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .when(app.clean_video.is_some() || show_libass_toggle, |d| {
                            d.child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_1p5()
                                    .bg(rgb(L1_CHROME))
                                    .p_1()
                                    .rounded_md()
                                    .border_1()
                                    .border_color(rgb(BORDER_DIVIDER))
                                    .when(app.clean_video.is_some(), |d| {
                                        d.child(segment_item(
                                            "stage-before-after",
                                            if app.show_clean_video { "Depois (Limpo)" } else { "Antes (Original)" },
                                            app.show_clean_video,
                                            HelpTopic::CanvasBeforeAfter,
                                            |this, _, _, cx| {
                                                this.show_clean_video = !this.show_clean_video;
                                                this.request_current_frame();
                                                cx.notify();
                                            },
                                            cx,
                                        ))
                                    })
                                    .when(show_libass_toggle, |d| {
                                        d.child(segment_item(
                                            "stage-ass-1to1",
                                            "Preview 1:1 libass",
                                            app.preview_ass_1to1,
                                            HelpTopic::CanvasPreview1to1,
                                            |this, _, _, cx| {
                                                this.preview_ass_1to1 = !this.preview_ass_1to1;
                                                this.request_current_frame();
                                                cx.notify();
                                            },
                                            cx,
                                        ))
                                    }),
                            )
                        })
                        .when(app.dubbed_mix_wav.is_some() && has_video, |d| {
                            d.child(
                                div()
                                    .p_1()
                                    .rounded_md()
                                    .bg(rgb(TRACK_BG))
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .child(segment_item(
                                        "ab-audio-orig",
                                        "Áudio Original",
                                        !app.preview_dubbed_audio,
                                        HelpTopic::DubAudioAbSwitch,
                                        |this, _, _, cx| {
                                            this.set_preview_dubbed_audio(false);
                                            cx.notify();
                                        },
                                        cx,
                                    ))
                                    .child(segment_item(
                                        "ab-audio-dub",
                                        "Dublado PT-BR",
                                        app.preview_dubbed_audio,
                                        HelpTopic::DubAudioAbSwitch,
                                        |this, _, _, cx| {
                                            this.set_preview_dubbed_audio(true);
                                            cx.notify();
                                        },
                                        cx,
                                    )),
                            )
                        })
                        .when(app.current_scene == AppScene::DetectClean && has_video, |d| {
                            d.child(wizard_next_button(
                                "stage-next-translate",
                                if app.is_busy() {
                                    app.active_job_short_label()
                                } else {
                                    "Avançar para Localização IA"
                                },
                                app.any_job_progress(),
                                HelpTopic::NextToTranslate,
                                |this, _, _, cx| {
                                    this.request_scene_transition(AppScene::TranslateAi);
                                    cx.notify();
                                },
                                cx,
                            ))
                        })
                        .when(app.current_scene == AppScene::DubbingAi && has_video, |d| {
                            let has_dub = app.dubbed_mix_wav.is_some();
                            let has_active_speech = app
                                .ocr_events
                                .iter()
                                .any(|e| e.enabled && !e.effective_dub_text().is_empty());
                            d.child(secondary_progress_button(
                                "stage-run-dubbing",
                                if app.job_progress(ActiveJobKind::Dubbing).is_some() {
                                    "Dublando PT-BR"
                                } else if has_dub {
                                    "Regerar Dublagem"
                                } else {
                                    "Gerar Dublagem PT-BR"
                                },
                                app.job_progress(ActiveJobKind::Dubbing),
                                HelpTopic::DubGenerateCta,
                                move |this, _, _, cx| {
                                    if !this.is_busy() && has_active_speech {
                                        this.commit_edit();
                                        this.start_dubbing();
                                        cx.notify();
                                    }
                                },
                                cx,
                            ))
                            .child(wizard_next_button(
                                "stage-next-studio",
                                if app.is_busy() {
                                    app.active_job_short_label()
                                } else if has_dub {
                                    "Avançar para Estúdio"
                                } else {
                                    "Pular para Estúdio"
                                },
                                app.any_job_progress(),
                                HelpTopic::NextToStudio,
                                |this, _, _, cx| {
                                    this.request_scene_transition(AppScene::StudioExport);
                                    cx.notify();
                                },
                                cx,
                            ))
                        })
                        .when(app.current_scene == AppScene::StudioExport && has_video, |d| {
                            d.child(wizard_next_button(
                                "stage-export-final",
                                if app.is_busy() {
                                    app.active_job_short_label()
                                } else {
                                    "Exportar Vídeo Final"
                                },
                                app.any_job_progress(),
                                HelpTopic::ExportCta,
                                |this, _, _, cx| {
                                    if this.is_busy() {
                                        return;
                                    }
                                    let ext = this.export_cfg.format.extension();
                                    let default_name = format!(
                                        "{}_ptbr.{}",
                                        if this.metadata.title.is_empty() {
                                            "clip".to_string()
                                        } else {
                                            this.metadata
                                                .title
                                                .chars()
                                                .filter(|c| {
                                                    c.is_alphanumeric()
                                                        || *c == '-'
                                                        || *c == '_'
                                                        || *c == ' '
                                                })
                                                .take(40)
                                                .collect::<String>()
                                                .trim()
                                                .replace(' ', "_")
                                        },
                                        ext
                                    );
                                    if let Some(out) = rfd::FileDialog::new()
                                        .set_file_name(&default_name)
                                        .save_file()
                                    {
                                        this.start_export(out);
                                        cx.notify();
                                    }
                                },
                                cx,
                            ))
                        }),
                ),
        )
        // Center video viewport with exact `on_children_prepainted` bounds tracking
        .child(
            div()
                .flex_1()
                .min_h_0()
                .w_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap_2()
                .child(
                    div()
                        .on_children_prepainted(move |bounds_list, _window, _cx| {
                            if let Some(b) = bounds_list.first() {
                                if let Ok(mut g) = canvas_bounds_ref.lock() {
                                    *g = Some(*b);
                                }
                            }
                        })
                        .child(with_hover_hint(
                            div()
                                .id("video-canvas-frame")
                                .relative()
                                .w(px(disp_w as f32))
                                .h(px(disp_h as f32))
                                .rounded_lg()
                                .overflow_hidden()
                                .bg(rgb(0x050608))
                                .border_1()
                                .border_color(rgb(if app.roi_draw_mode.is_some() {
                                    ACCENT
                                } else {
                                    BORDER_DIVIDER
                                }))
                                .flex()
                                .items_center()
                                .justify_center()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                        if this.roi_draw_mode.is_some() {
                                            if let Some((nx, ny)) =
                                                norm_in_bounds(&this.canvas_bounds, ev.position)
                                            {
                                                this.roi_drag_start = Some((nx, ny));
                                                cx.notify();
                                            }
                                            return;
                                        }
                                        if let Some((nx, ny)) =
                                            norm_in_bounds(&this.canvas_bounds, ev.position)
                                        {
                                            if this.current_scene == AppScene::DetectClean
                                                && this.show_bboxes
                                            {
                                                if let Some(idx) = this.hit_test_event_at(nx, ny) {
                                                    this.selected_event_idx = idx;
                                                    if let Some(sub) = this.ocr_events.get_mut(idx) {
                                                        sub.enabled = !sub.enabled;
                                                        if sub.enabled {
                                                            sub.filter_reason = None;
                                                        }
                                                        let state_lbl = if sub.enabled {
                                                            "ativado"
                                                        } else {
                                                            "ignorado"
                                                        };
                                                        let id = sub.id;
                                                        this.status_msg = format!(
                                                            "Bloco #{} {} (clique na caixa novamente para alternar).",
                                                            id, state_lbl
                                                        );
                                                    }
                                                    this.bump_ass_preview();
                                                    cx.notify();
                                                    return;
                                                }
                                            } else if this.current_scene == AppScene::StudioExport {
                                                if let Some(idx) = this.hit_test_event_at(nx, ny) {
                                                    this.selected_event_idx = idx;
                                                    if let Some(sub) = this.ocr_events.get(idx) {
                                                        this.drag_event = Some((
                                                            idx,
                                                            (nx, ny),
                                                            (sub.offset_x_px, sub.offset_y_px),
                                                            false,
                                                        ));
                                                        this.preview_dirty = true;
                                                        cx.notify();
                                                        return;
                                                    }
                                                }
                                            }
                                        }
                                        this.toggle_play_pause();
                                        cx.notify();
                                    }),
                                )
                                .on_mouse_down(
                                    MouseButton::Right,
                                    cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                        if matches!(
                                            this.current_scene,
                                            AppScene::DetectClean | AppScene::StudioExport
                                        ) {
                                            if let Some((nx, ny)) =
                                                norm_in_bounds(&this.canvas_bounds, ev.position)
                                            {
                                                if let Some(idx) = this.hit_test_event_at(nx, ny) {
                                                    this.selected_event_idx = idx;
                                                    if let Some(sub) = this.ocr_events.get_mut(idx) {
                                                        sub.enabled = !sub.enabled;
                                                        if sub.enabled {
                                                            sub.filter_reason = None;
                                                        }
                                                        let state_lbl = if sub.enabled {
                                                            "ativado"
                                                        } else {
                                                            "ignorado"
                                                        };
                                                        let id = sub.id;
                                                        this.status_msg = format!(
                                                            "Bloco #{} {} via clique direito.",
                                                            id, state_lbl
                                                        );
                                                    }
                                                    this.bump_ass_preview();
                                                    cx.notify();
                                                }
                                            }
                                        }
                                    }),
                                )
                                .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _, cx| {
                                    if let (Some(kind), Some((sx, sy))) =
                                        (this.roi_draw_mode, this.roi_drag_start)
                                    {
                                        if let Some((nx, ny)) =
                                            norm_in_bounds(&this.canvas_bounds, ev.position)
                                        {
                                            this.roi_drag_current =
                                                Some(RoiBox::normalized(kind, sx, sy, nx, ny));
                                            this.preview_dirty = true;
                                            cx.notify();
                                        }
                                    } else if let Some((idx, (sx, sy), (ox, oy), ref mut moved)) =
                                        this.drag_event
                                    {
                                        if let Some((nx, ny)) =
                                            norm_in_bounds(&this.canvas_bounds, ev.position)
                                        {
                                            let dx = ((nx - sx) * this.video_info.width.max(1) as f32)
                                                .round() as i32;
                                            let dy = ((ny - sy) * this.video_info.height.max(1) as f32)
                                                .round() as i32;
                                            if dx.abs() > 2 || dy.abs() > 2 {
                                                *moved = true;
                                                if let Some(sub) = this.ocr_events.get_mut(idx) {
                                                    sub.offset_x_px = (ox + dx).clamp(-400, 400);
                                                    sub.offset_y_px = (oy + dy).clamp(-400, 400);
                                                }
                                                this.preview_dirty = true;
                                                cx.notify();
                                            }
                                        }
                                    }
                                }))
                                .on_mouse_up(
                                    MouseButton::Left,
                                    cx.listener(|this, _ev: &MouseUpEvent, _, cx| {
                                        if let Some(box_done) = this.roi_drag_current.take() {
                                            if (box_done.x1 - box_done.x0) > 0.025
                                                && (box_done.y1 - box_done.y0) > 0.025
                                            {
                                                this.rois.push(box_done);
                                            }
                                        }
                                        this.roi_drag_start = None;
                                        if let Some((_, _, _, moved)) = this.drag_event.take() {
                                            if moved {
                                                this.bump_ass_preview();
                                            }
                                        }
                                        this.preview_dirty = true;
                                        cx.notify();
                                    }),
                                )
                                .when_some(app.preview_image.clone(), |d, render_img| {
                                    d.child(
                                        img(render_img)
                                            .w(px(disp_w as f32))
                                            .h(px(disp_h as f32)),
                                    )
                                }),
                            if app.roi_draw_mode == Some(RoiKind::Include) {
                                HelpTopic::RoiInclude
                            } else if app.roi_draw_mode == Some(RoiKind::Exclude) {
                                HelpTopic::RoiExclude
                            } else if app.current_scene == AppScene::DetectClean {
                                HelpTopic::CanvasStageDetect
                            } else if app.current_scene == AppScene::StudioExport {
                                HelpTopic::CanvasStageStudio
                            } else {
                                HelpTopic::CanvasStageGeneric
                            },
                            cx,
                        )),
                )
                // Active worker progress bar
                .when_some(app.busy_label.clone(), |d, label| {
                    let pct = (app.busy_progress.clamp(0.0, 1.0) * 100.0).round();
                    d.child(
                        div()
                            .w(px((disp_w as f32).max(420.0)))
                            .p_2()
                            .rounded_md()
                            .bg(rgb(L2_DRAWER))
                            .border_1()
                            .border_color(rgb(BORDER_DIVIDER))
                            .flex()
                            .items_center()
                            .gap_3()
                            .child(
                                div()
                                    .flex_1()
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .child(
                                        div()
                                            .flex()
                                            .justify_between()
                                            .text_xs()
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .child(label)
                                            .child(format!("{:.0}%", pct)),
                                    )
                                    .child(
                                        div()
                                            .w_full()
                                            .h(px(6.0))
                                            .rounded_full()
                                            .bg(rgb(TRACK_BG))
                                            .overflow_hidden()
                                            .child(
                                                div()
                                                    .h_full()
                                                    .w(gpui::relative(app.busy_progress.clamp(0.02, 1.0)))
                                                    .bg(rgb(CTA_PRIMARY)),
                                            ),
                                    ),
                            )
                            .child(danger_button(
                                "cancel-active-worker",
                                "Cancelar",
                                HelpTopic::CancelJob,
                                |this, _, _, cx| {
                                    this.express_running = false;
                                    this.cancel_active_worker();
                                    cx.notify();
                                },
                                cx,
                            )),
                    )
                }),
        )
        // Bottom transport bar + pixel-exact fluid scrubber
        .child(
            div()
                .w_full()
                .p_3()
                .rounded_lg()
                .bg(rgb(L1_CHROME))
                .border_1()
                .border_color(rgb(BORDER_DIVIDER))
                .flex()
                .flex_col()
                .gap_2p5()
                // Scene 4: Color-coded Acoustic Speech/Pause Waveform Strip
                .when(
                    app.current_scene == AppScene::DubbingAi && app.dub_waveform.is_some(),
                    |d| {
                        let wf = app.dub_waveform.as_ref().unwrap();
                        let wf_dur = wf.duration_ms.max(1) as f32;
                        let island_palette: &[(u32, u32)] = &[
                            (0x2F81F738, 0x4FA3FF), // studio blue
                            (0x1EA89638, 0x3FD8C6), // teal
                            (0xD2992238, 0xF5B942), // amber
                            (0xA371F738, 0xC49BFF), // purple
                            (0x3FB95038, 0x62E276), // emerald
                        ];
                        let islands = wf.islands.clone();
                        let peaks = wf.peaks.clone();
                        let island_cnt = islands.len();
                        let pause_cnt = wf.pauses.len();
                        d.child(
                            div()
                                .w_full()
                                .flex()
                                .flex_col()
                                .gap_1()
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .child(
                                            div()
                                                .text_size(px(10.0))
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(TEXT_SECONDARY))
                                                .child(format!(
                                                    "WAVEFORM VOCAL · {} ZONAS DE FALA · {} PAUSAS",
                                                    island_cnt, pause_cnt
                                                )),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.0))
                                                .text_color(rgb(TEXT_MUTED))
                                                .child("Colorido = fala · Cinza = pausa dramática"),
                                        ),
                                )
                                .child(
                                    div()
                                        .relative()
                                        .w_full()
                                        .h(px(46.0))
                                        .rounded_md()
                                        .bg(rgb(L0_CANVAS))
                                        .border_1()
                                        .border_color(rgb(BORDER_DIVIDER))
                                        .overflow_hidden()
                                        // Colored speech-island zone overlays
                                        .children(islands.into_iter().enumerate().map(|(i, isl)| {
                                            let left_f = (isl.start_ms as f32 / wf_dur).clamp(0.0, 1.0);
                                            let w_f = ((isl.end_ms.saturating_sub(isl.start_ms)) as f32 / wf_dur)
                                                .clamp(0.004, 1.0 - left_f);
                                            let (fill_rgba, border_rgb) =
                                                island_palette[i % island_palette.len()];
                                            div()
                                                .absolute()
                                                .top_0()
                                                .bottom_0()
                                                .left(gpui::relative(left_f))
                                                .w(gpui::relative(w_f))
                                                .bg(rgba(fill_rgba))
                                                .border_l_1()
                                                .border_r_1()
                                                .border_color(rgb(border_rgb))
                                        }))
                                        // Real amplitude waveform bars
                                        .child(
                                            div()
                                                .absolute()
                                                .inset_0()
                                                .px_1()
                                                .flex()
                                                .items_center()
                                                .justify_between()
                                                .gap(px(1.0))
                                                .children(peaks.into_iter().map(|amp| {
                                                    let bar_h = (amp * 38.0).clamp(2.0, 38.0);
                                                    div()
                                                        .flex_1()
                                                        .h(px(bar_h))
                                                        .rounded_sm()
                                                        .bg(rgba(0xE6F1FFAA))
                                                })),
                                        )
                                        // Live playhead line
                                        .child(
                                            div()
                                                .absolute()
                                                .top_0()
                                                .bottom_0()
                                                .left(gpui::relative(time_frac))
                                                .w(px(2.0))
                                                .bg(rgb(CTA_TEXT)),
                                        ),
                                ),
                        )
                    },
                )
                .child(
                    div()
                        .w_full()
                        .on_children_prepainted(move |bounds_list, _window, _cx| {
                            if let Some(b) = bounds_list.first() {
                                if let Ok(mut g) = scrubber_bounds_ref.lock() {
                                    *g = Some(*b);
                                }
                            }
                        })
                        .child(with_hover_hint(
                            div()
                                .id("timeline-scrubber")
                                .relative()
                                .w_full()
                                .h(px(22.0))
                                .rounded_md()
                                .bg(rgb(TRACK_BG))
                                .border_1()
                                .border_color(rgb(BORDER_INPUT))
                                .cursor_pointer()
                                .overflow_hidden()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                        if let Some((frac, _)) =
                                            norm_in_bounds(&this.scrubber_bounds, ev.position)
                                        {
                                            let target_ms = (frac as f64
                                                * this.video_info.duration_sec
                                                * 1000.0)
                                                .round()
                                                as u64;
                                            this.seek_to_ms(target_ms);
                                            cx.notify();
                                        }
                                    }),
                                )
                                .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _, cx| {
                                    if ev.pressed_button == Some(MouseButton::Left) {
                                        if let Some((frac, _)) =
                                            norm_in_bounds(&this.scrubber_bounds, ev.position)
                                        {
                                            let target_ms = (frac as f64
                                                * this.video_info.duration_sec
                                                * 1000.0)
                                                .round()
                                                as u64;
                                            this.seek_to_ms(target_ms);
                                            cx.notify();
                                        }
                                    }
                                }))
                                .children(app.ocr_events.iter().filter(|e| e.enabled).map(|ev| {
                                    let s = (ev.start_ms as f32 / dur_ms.max(1) as f32).clamp(0.0, 1.0);
                                    let e = (ev.end_ms as f32 / dur_ms.max(1) as f32).clamp(s + 0.005, 1.0);
                                    let translated = !ev.translated_text.trim().is_empty();
                                    div()
                                        .absolute()
                                        .top(px(4.0))
                                        .bottom(px(4.0))
                                        .left(gpui::relative(s))
                                        .w(gpui::relative((e - s).max(0.008)))
                                        .rounded_sm()
                                        .bg(rgb(if translated { SUCCESS } else { HINT_YELLOW }))
                                }))
                                .child(
                                    div()
                                        .absolute()
                                        .top_0()
                                        .bottom_0()
                                        .left_0()
                                        .w(gpui::relative(time_frac))
                                        .bg(gpui::rgba(0x4FA3FF38)),
                                )
                                .child(
                                    div()
                                        .absolute()
                                        .top_0()
                                        .bottom_0()
                                        .left(gpui::relative(time_frac))
                                        .w(px(2.0))
                                        .bg(rgb(CTA_TEXT)),
                                ),
                            HelpTopic::TimelineScrubber,
                            cx,
                        )),
                )
                .child(
                    div()
                        .w_full()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_3()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .child(secondary_button(
                                    "transport-play",
                                    if is_playing { "❚❚ Pausar" } else { "▶ Reproduzir" },
                                    HelpTopic::TransportPlay,
                                    |this, _, _, cx| {
                                        this.toggle_play_pause();
                                        cx.notify();
                                    },
                                    cx,
                                ))
                                .child(secondary_button(
                                    "transport-prev-f",
                                    "◀ -1f",
                                    HelpTopic::TransportStepFrame,
                                    |this, _, _, cx| {
                                        this.step_frames(-1);
                                        cx.notify();
                                    },
                                    cx,
                                ))
                                .child(secondary_button(
                                    "transport-next-f",
                                    "+1f ▶",
                                    HelpTopic::TransportStepFrame,
                                    |this, _, _, cx| {
                                        this.step_frames(1);
                                        cx.notify();
                                    },
                                    cx,
                                )),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .text_xs()
                                .text_color(rgb(TEXT_SECONDARY))
                                .truncate()
                                .child(active_sub_text),
                        )
                        .child(
                            div()
                                .text_xs()
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(rgb(TEXT_PRIMARY))
                                .child(format!(
                                    "{} / {}",
                                    format_ui_time(app.current_time_ms),
                                    format_ui_time(dur_ms)
                                )),
                        ),
                ),
        )
}

fn norm_in_bounds(
    cell: &Arc<std::sync::Mutex<Option<gpui::Bounds<gpui::Pixels>>>>,
    pos: gpui::Point<gpui::Pixels>,
) -> Option<(f32, f32)> {
    let b = (*cell.lock().ok()?)?;
    let w = f32::from(b.size.width).max(1.0);
    let h = f32::from(b.size.height).max(1.0);
    let nx = ((f32::from(pos.x) - f32::from(b.origin.x)) / w).clamp(0.0, 1.0);
    let ny = ((f32::from(pos.y) - f32::from(b.origin.y)) / h).clamp(0.0, 1.0);
    Some((nx, ny))
}
