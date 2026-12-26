use crate::model::{
    ExportAudioTrack, ExportFormat, SubtitleEvent, TextAlign, VideoEncoderChoice,
};
use crate::subtitles::format_ui_time;
use crate::ui::help::HelpTopic;
use crate::ui::state::{ActiveJobKind, EditField, StudioApp};
use crate::ui::theme::*;
use crate::ui::widgets::*;
use gpui::{div, prelude::*, px, rgb, Context, IntoElement};

/// Subtitles & Script drawer panel used in Scene 4 (Estúdio & Export).
pub fn render_subtitles_panel(app: &StudioApp, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let cur = app.ocr_events.get(app.selected_event_idx);
    let (raw_v, raw_e) = app.field_display(
        EditField::SubRawText,
        cur.map(|e| e.raw_text.as_str()).unwrap_or(""),
    );
    let (tr_v, tr_e) = app.field_display(
        EditField::SubTransText,
        cur.map(|e| e.translated_text.as_str()).unwrap_or(""),
    );
    let (st_v, st_e) = app.field_display(
        EditField::SubStartMs,
        &cur.map(|e| format!("{:.2}", e.start_ms as f64 / 1000.0))
            .unwrap_or_else(|| "0.00".into()),
    );
    let (en_v, en_e) = app.field_display(
        EditField::SubEndMs,
        &cur.map(|e| format!("{:.2}", e.end_ms as f64 / 1000.0))
            .unwrap_or_else(|| "1.00".into()),
    );

    div()
        .flex()
        .flex_col()
        .gap_3()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(readonly_badge(
                    format!(
                        "{} ativos / {}",
                        app.ocr_events.iter().filter(|e| e.enabled).count(),
                        app.ocr_events.len()
                    ),
                    TEXT_SECONDARY,
                    L1_CHROME,
                ))
                .child(secondary_button(
                    "btn-add-sub",
                    "+ Nova Linha",
                    HelpTopic::SubAddLine,
                    |this, _, _, cx| {
                        let next_id = this.ocr_events.iter().map(|e| e.id).max().unwrap_or(0) + 1;
                        let start = this.current_time_ms;
                        this.ocr_events.push(SubtitleEvent {
                            id: next_id,
                            start_ms: start,
                            end_ms: start + 2000,
                            raw_text: "Nova legenda".into(),
                            translated_text: String::new(),
                            confidence: 1.0,
                            bbox_px: None,
                            line_bboxes_px: Vec::new(),
                            estimated_font_px: None,
                            fg_color: None,
                            bold_original: None,
                            has_box_bg: false,
                            box_bg_color: None,
                            block_label: "Rodapé".into(),
                            enabled: true,
                            font_scale: 1.0,
                            offset_x_px: 0,
                            offset_y_px: 0,
                            text_align: None,
                            ass_override: String::new(),
                            motion_jitter_px: 0.0,
                            pixel_instability: 0.0,
                            filter_reason: None,
                            reveal_steps: Vec::new(),
                            dub_script: String::new(),
                            dub_emotion: None,
                            dub_enabled: true,
                        });
                        this.selected_event_idx = this.ocr_events.len() - 1;
                        this.bump_ass_preview();
                        cx.notify();
                    },
                    cx,
                )),
        )
        .when(cur.is_some(), |d| {
            let cps = cur.map(|e| e.cps()).unwrap_or(0.0);
            let has_bbox = cur.and_then(|e| e.bbox_px).is_some();
            let ev_enabled = cur.map(|e| e.enabled).unwrap_or(true);
            let ev_scale_pct = (cur.map(|e| e.font_scale).unwrap_or(1.0) * 100.0).round() as i32;
            let ev_off_x = cur.map(|e| e.offset_x_px).unwrap_or(0);
            let ev_off_y = cur.map(|e| e.offset_y_px).unwrap_or(0);
            let ev_align = cur.and_then(|e| e.text_align);
            d.child(
                div()
                    .p_2p5()
                    .rounded_md()
                    .bg(rgb(L1_CHROME))
                    .border_1()
                    .border_color(rgb(BORDER_DIVIDER))
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(section_heading("EVENTO SELECIONADO"))
                            .child(readonly_badge(
                                format!("{:.1} CPS{}", cps, if has_bbox { " · BBox" } else { "" }),
                                if cps > 22.0 { WARNING } else { SUCCESS },
                                L2_DRAWER,
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_between()
                            .gap_1p5()
                            .child(segment_item(
                                "sub-toggle-active",
                                if ev_enabled { "✓ Ativo" } else { "✕ Ignorado" },
                                ev_enabled,
                                HelpTopic::SubToggleActive,
                                |this, _, _, cx| {
                                    if let Some(ev) = this.ocr_events.get_mut(this.selected_event_idx) {
                                        ev.enabled = !ev.enabled;
                                        if ev.enabled {
                                            ev.filter_reason = None;
                                        }
                                        this.bump_ass_preview();
                                        cx.notify();
                                    }
                                },
                                cx,
                            ))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_size(px(11.0))
                                            .text_color(rgb(TEXT_SECONDARY))
                                            .child(format!("Escala {}%", ev_scale_pct)),
                                    )
                                    .child(secondary_button(
                                        "sub-scale-dec",
                                        "-",
                                        HelpTopic::SubPerBlockScale,
                                        |this, _, _, cx| {
                                            if let Some(ev) = this.ocr_events.get_mut(this.selected_event_idx) {
                                                ev.font_scale = (ev.font_scale - 0.05).max(0.5);
                                                this.bump_ass_preview();
                                                cx.notify();
                                            }
                                        },
                                        cx,
                                    ))
                                    .child(secondary_button(
                                        "sub-scale-inc",
                                        "+",
                                        HelpTopic::SubPerBlockScale,
                                        |this, _, _, cx| {
                                            if let Some(ev) = this.ocr_events.get_mut(this.selected_event_idx) {
                                                ev.font_scale = (ev.font_scale + 0.05).min(2.0);
                                                this.bump_ass_preview();
                                                cx.notify();
                                            }
                                        },
                                        cx,
                                    )),
                            )
                            .when(ev_off_x != 0 || ev_off_y != 0, |d| {
                                d.child(secondary_button(
                                    "sub-reset-pos",
                                    format!("Reset Pos ({},{})", ev_off_x, ev_off_y),
                                    HelpTopic::SubResetPos,
                                    |this, _, _, cx| {
                                        if let Some(ev) = this.ocr_events.get_mut(this.selected_event_idx) {
                                            ev.offset_x_px = 0;
                                            ev.offset_y_px = 0;
                                            this.bump_ass_preview();
                                            cx.notify();
                                        }
                                    },
                                    cx,
                                ))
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
                            .child(segment_item(
                                "sub-align-auto",
                                "Auto",
                                ev_align.is_none(),
                                HelpTopic::TextAlign(app.style.text_align),
                                |this, _, _, cx| {
                                    if let Some(ev) = this.ocr_events.get_mut(this.selected_event_idx) {
                                        ev.text_align = None;
                                        this.bump_ass_preview();
                                        cx.notify();
                                    }
                                },
                                cx,
                            ))
                            .children(TextAlign::ALL.iter().map(|&al| {
                                segment_item(
                                    ("sub-align-ov", al as usize),
                                    al.label(),
                                    ev_align == Some(al),
                                    HelpTopic::TextAlign(al),
                                    move |this, _, _, cx| {
                                        if let Some(ev) = this.ocr_events.get_mut(this.selected_event_idx) {
                                            ev.text_align = Some(al);
                                            this.bump_ass_preview();
                                            cx.notify();
                                        }
                                    },
                                    cx,
                                )
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .gap_2()
                            .child(inset_input(
                                "sub-start",
                                EditField::SubStartMs,
                                app,
                                &st_v,
                                "Início (s)",
                                st_e,
                                HelpTopic::SubTiming,
                                cx,
                            ))
                            .child(inset_input(
                                "sub-end",
                                EditField::SubEndMs,
                                app,
                                &en_v,
                                "Fim (s)",
                                en_e,
                                HelpTopic::SubTiming,
                                cx,
                            )),
                    )
                    .child(inset_input(
                        "sub-raw",
                        EditField::SubRawText,
                        app,
                        &raw_v,
                        "Texto original (OCR)",
                        raw_e,
                        HelpTopic::SubRawText,
                        cx,
                    ))
                    .child(inset_input(
                        "sub-trans",
                        EditField::SubTransText,
                        app,
                        &tr_v,
                        "Tradução PT-BR",
                        tr_e,
                        HelpTopic::SubTransText,
                        cx,
                    ))
                    .child(danger_button(
                        "btn-del-sub",
                        "Remover Evento",
                        HelpTopic::SubDelete,
                        |this, _, _, cx| {
                            if this.selected_event_idx < this.ocr_events.len() {
                                this.ocr_events.remove(this.selected_event_idx);
                                if this.selected_event_idx >= this.ocr_events.len()
                                    && this.selected_event_idx > 0
                                {
                                    this.selected_event_idx -= 1;
                                }
                                this.bump_ass_preview();
                                cx.notify();
                            }
                        },
                        cx,
                    )),
            )
        })
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1p5()
                .children(app.ocr_events.iter().enumerate().map(|(idx, ev)| {
                    let selected = idx == app.selected_event_idx;
                    let start = ev.start_ms;
                    with_hover_hint(
                        div()
                            .id(("sub-row", idx))
                            .w_full()
                            .p_2()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(if selected { ACCENT_SOFT } else { L3_SURFACE }))
                            .border_1()
                            .border_color(rgb(if selected { ACCENT } else { BORDER_DIVIDER }))
                            .flex()
                            .flex_col()
                            .gap_1()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.commit_edit();
                                this.selected_event_idx = idx;
                                this.seek_to_ms(start);
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .text_size(px(10.0))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child(format!(
                                        "#{} · {} · {} → {}",
                                        ev.id,
                                        ev.block_label,
                                        format_ui_time(ev.start_ms),
                                        format_ui_time(ev.end_ms)
                                    )),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(if ev.enabled { TEXT_PRIMARY } else { TEXT_MUTED }))
                                    .child(ev.display_text().to_string()),
                            ),
                        HelpTopic::SubSelectRow,
                        cx,
                    )
                })),
        )
}

/// Export drawer panel used in Scene 4 (Estúdio & Export).
pub fn render_export_panel(app: &StudioApp, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let (out_w, out_h) = app
        .reframe
        .output_dimensions(app.video_info.width, app.video_info.height);

    div()
        .flex()
        .flex_col()
        .gap_3()
        .child(section_heading("FORMATO DE SAÍDA"))
        .child(
            div()
                .p_1()
                .rounded_md()
                .bg(rgb(TRACK_BG))
                .flex()
                .flex_wrap()
                .gap_1()
                .children(ExportFormat::ALL.iter().map(|&fmt| {
                    segment_item(
                        ("exp-fmt", fmt as usize),
                        fmt.label(),
                        app.export_cfg.format == fmt,
                        HelpTopic::ExportFormat(fmt),
                        move |this, _, _, cx| {
                            this.export_cfg.format = fmt;
                            cx.notify();
                        },
                        cx,
                    )
                })),
        )
        .child(section_heading("CODIFICADOR DE VÍDEO"))
        .child(
            div()
                .p_1()
                .rounded_md()
                .bg(rgb(TRACK_BG))
                .flex()
                .flex_wrap()
                .gap_1()
                .children(VideoEncoderChoice::ALL.iter().map(|&enc| {
                    segment_item(
                        ("exp-enc", enc as usize),
                        enc.label(),
                        app.export_cfg.encoder == enc,
                        HelpTopic::VideoEncoder(enc),
                        move |this, _, _, cx| {
                            this.export_cfg.encoder = enc;
                            cx.notify();
                        },
                        cx,
                    )
                })),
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
                        .child(format!("Qualidade CRF: {} (menor = melhor)", app.export_cfg.crf)),
                )
                .child(
                    div()
                        .flex()
                        .gap_1()
                        .child(secondary_button(
                            "crf-dec",
                            "-",
                            HelpTopic::ExportCrf,
                            |this, _, _, cx| {
                                this.export_cfg.crf = this.export_cfg.crf.saturating_sub(1).max(14);
                                cx.notify();
                            },
                            cx,
                        ))
                        .child(secondary_button(
                            "crf-inc",
                            "+",
                            HelpTopic::ExportCrf,
                            |this, _, _, cx| {
                                this.export_cfg.crf = (this.export_cfg.crf + 1).min(30);
                                cx.notify();
                            },
                            cx,
                        )),
                ),
        )
        .child(section_heading("TRILHA DE ÁUDIO NA EXPORTAÇÃO"))
        .child(
            div()
                .p_1()
                .rounded_md()
                .bg(rgb(TRACK_BG))
                .flex()
                .flex_wrap()
                .gap_1()
                .children(ExportAudioTrack::ALL.iter().map(|&track| {
                    let dub_ready = app.dubbed_mix_wav.is_some();
                    let label = if track == ExportAudioTrack::DubbedPtBr && !dub_ready {
                        "Dublado (gere na Etapa 4)"
                    } else {
                        track.label()
                    };
                    segment_item(
                        ("exp-audio-track", track as usize),
                        label,
                        app.export_cfg.audio_track == track,
                        HelpTopic::ExportAudio,
                        move |this, _, _, cx| {
                            if track == ExportAudioTrack::DubbedPtBr && this.dubbed_mix_wav.is_none()
                            {
                                this.status_msg =
                                    "Gere a dublagem na Etapa 4 primeiro para exportar com áudio PT-BR."
                                        .into();
                                cx.notify();
                                return;
                            }
                            this.export_cfg.audio_track = track;
                            this.export_cfg.include_audio = track != ExportAudioTrack::Mute;
                            cx.notify();
                        },
                        cx,
                    )
                })),
        )
        .child(readonly_badge(
            format!("Resolução final: {} × {}", out_w, out_h),
            TEXT_SECONDARY,
            L1_CHROME,
        ))
        .child(cta_progress_button(
            "cta-export-video",
            if app.job_progress(ActiveJobKind::Export).is_some() {
                "Exportando"
            } else {
                "Exportar via FFmpeg..."
            },
            app.is_busy() || app.source_video.is_none(),
            app.job_progress(ActiveJobKind::Export),
            HelpTopic::ExportCta,
            |this, _, _, cx| {
                let ext = this.export_cfg.format.extension();
                let default_name = format!(
                    "{}_ptbr.{}",
                    if this.metadata.title.is_empty() {
                        "clip".to_string()
                    } else {
                        this.metadata
                            .title
                            .chars()
                            .filter(|c| c.is_alphanumeric() || *c == '-' || *c == '_' || *c == ' ')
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
}
