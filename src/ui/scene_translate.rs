use crate::llm::{detect_companion_mmproj, ModelPreset, ModelSelection, TargetLang};
use crate::model::{AppScene, EditorialProfile};
use crate::subtitles::format_ui_time;
use crate::ui::help::HelpTopic;
use crate::ui::state::{ActiveJobKind, EditField, StudioApp};
use crate::ui::theme::*;
use crate::ui::widgets::*;
use crate::video::fit_preview_size;
use gpui::{div, img, prelude::*, px, rgb, rgba, Context, IntoElement};

/// Scene 3 — Localização IA:
/// Left column: compact mini-player + visual strip of the 3–5 proportional keyframes + GGUF/mmproj picker + editable Context Brief.
/// Right column: clean side-by-side table (`Original` -> `Localização PT-BR`) synced to the video player.
pub fn render_scene_translate(app: &StudioApp, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let (brief_val, brief_ed) = app.field_display(
        EditField::ContextBrief,
        &app.context_brief.editable_summary,
    );
    let cur = app.ocr_events.get(app.selected_event_idx);
    let (tr_v, tr_e) = app.field_display(
        EditField::SubTransText,
        cur.map(|e| e.translated_text.as_str()).unwrap_or(""),
    );

    let (mw, mh) = fit_preview_size(app.video_info.width, app.video_info.height, 340, 190);
    let has_translations = app
        .ocr_events
        .iter()
        .any(|e| e.enabled && !e.translated_text.trim().is_empty());
    let active_model_label = match &app.model_selection {
        ModelSelection::Preset(p) => {
            if p.mmproj_filename().is_some() {
                format!("Preset: {} (+visão)", p.short_label())
            } else {
                format!("Preset: {}", p.short_label())
            }
        }
        ModelSelection::CustomLocal {
            gguf_path,
            mmproj_path,
        } => {
            let name = gguf_path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy();
            if mmproj_path.is_some() {
                format!("Local: {} (+visão)", name)
            } else {
                format!("Local: {}", name)
            }
        }
    };
    let enabled_count = app.ocr_events.iter().filter(|e| e.enabled).count();

    div()
        .flex_1()
        .min_h_0()
        .w_full()
        .bg(rgb(L0_CANVAS))
        .flex()
        .flex_row()
        // Left column: Mini-preview + Keyframes Strip + GGUF Picker + Editable Context Brief
        .child(
            div()
                .id("scene-translate-left")
                .w(px(390.0))
                .h_full()
                .bg(rgb(L2_DRAWER))
                .border_r_1()
                .border_color(rgb(BORDER_DIVIDER))
                .p_4()
                .flex()
                .flex_col()
                .gap_3()
                .overflow_y_scroll()
                // Compact mini-player
                .child(
                    div()
                        .w_full()
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap_1p5()
                        .child(with_hover_hint(
                            div()
                                .id("s3-mini-player")
                                .w(px(mw as f32))
                                .h(px(mh as f32))
                                .rounded_md()
                                .overflow_hidden()
                                .bg(rgb(L0_CANVAS))
                                .border_1()
                                .border_color(rgb(BORDER_DIVIDER))
                                .cursor_pointer()
                                .flex()
                                .items_center()
                                .justify_center()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.toggle_play_pause();
                                    cx.notify();
                                }))
                                .when_some(app.preview_image.clone(), |d, render_img| {
                                    d.child(img(render_img).w(px(mw as f32)).h(px(mh as f32)))
                                }),
                            HelpTopic::MiniPlayer,
                            cx,
                        )),
                )
                // Visual strip of the 3-5 proportional keyframes sent to multimodal GGUF
                .child(section_heading("KEYFRAMES DE CONTEXTO VISUAL"))
                .child(
                    div()
                        .w_full()
                        .flex()
                        .flex_wrap()
                        .gap_1p5()
                        .when(app.keyframe_thumbs.is_empty(), |d| {
                            d.child(readonly_badge(
                                "Keyframes serão extraídos ao traduzir",
                                TEXT_MUTED,
                                L1_CHROME,
                            ))
                        })
                        .children(app.keyframe_thumbs.iter().enumerate().map(|(i, (_p, thumb))| {
                            div()
                                .id(("kf-thumb", i))
                                .w(px(76.0))
                                .h(px(48.0))
                                .rounded_sm()
                                .overflow_hidden()
                                .bg(rgb(L0_CANVAS))
                                .border_1()
                                .border_color(rgb(BORDER_DIVIDER))
                                .child(img(thumb.clone()).w(px(76.0)).h(px(48.0)))
                        })),
                )
                // GGUF Model Picker
                .child(section_heading("MODELO LOCAL GGUF (GEMMA 4 & QWEN 3.5)"))
                .child(readonly_badge(active_model_label, ACCENT, ACCENT_SOFT))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1p5()
                        .children(ModelPreset::ALL.iter().map(|&preset| {
                            let installed = app.preset_ready(preset);
                            let selected = app.model_selection == ModelSelection::Preset(preset);
                            div()
                                .w_full()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap_1p5()
                                .child(segment_item(
                                    ("s3-preset-gguf", preset as usize),
                                    format!(
                                        "{} {}",
                                        preset.short_label(),
                                        if installed { "✓" } else { "↓" }
                                    ),
                                    selected,
                                    HelpTopic::ModelPreset(preset),
                                    move |this, _, _, cx| {
                                        this.model_selection = ModelSelection::Preset(preset);
                                        cx.notify();
                                    },
                                    cx,
                                ))
                                .when(!installed, |d| {
                                    d.child(secondary_progress_button(
                                        ("s3-dl-gguf", preset as usize),
                                        if app.job_progress(ActiveJobKind::ModelDownload).is_some() {
                                            "Baixando"
                                        } else {
                                            "Baixar"
                                        },
                                        app.job_progress(ActiveJobKind::ModelDownload),
                                        HelpTopic::DownloadPresetGguf,
                                        move |this, _, _, cx| {
                                            this.start_download_preset_gguf(preset);
                                            cx.notify();
                                        },
                                        cx,
                                    ))
                                })
                        })),
                )
                .child(secondary_button(
                    "s3-pick-gguf",
                    "Abrir .GGUF Local...",
                    HelpTopic::PickLocalGguf,
                    |this, _, _, cx| {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("GGUF Model", &["gguf"])
                            .pick_file()
                        {
                            let mm = detect_companion_mmproj(&path);
                            this.model_selection = ModelSelection::CustomLocal {
                                gguf_path: path,
                                mmproj_path: mm,
                            };
                            this.persist_config();
                            cx.notify();
                        }
                    },
                    cx,
                ))
                // Target Lang + Context Brief
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(section_heading("IDIOMA-ALVO"))
                        .child(
                            div()
                                .p_1()
                                .rounded_md()
                                .bg(rgb(TRACK_BG))
                                .flex()
                                .gap_1()
                                .children(TargetLang::ALL.iter().map(|&lang| {
                                    segment_item(
                                        ("s3-lang", lang as usize),
                                        lang.label(),
                                        app.target_lang == lang,
                                        HelpTopic::TargetLang(lang),
                                        move |this, _, _, cx| {
                                            this.target_lang = lang;
                                            cx.notify();
                                        },
                                        cx,
                                    )
                                })),
                        ),
                )
                .child(section_heading("PERFIL EDITORIAL"))
                .child(
                    div()
                        .p_1()
                        .rounded_md()
                        .bg(rgb(TRACK_BG))
                        .flex()
                        .flex_wrap()
                        .gap_1()
                        .children(EditorialProfile::ALL.iter().map(|&prof| {
                            segment_item(
                                ("s3-ed-prof", prof as usize),
                                prof.label(),
                                app.style.editorial_profile == prof,
                                HelpTopic::EditorialProfile(prof),
                                move |this, _, _, cx| {
                                    this.style.editorial_profile = prof;
                                    this.bump_ass_preview();
                                    cx.notify();
                                },
                                cx,
                            )
                        })),
                )
                .child(section_heading("BRIEFING DE CONTEXTO & GLOSSÁRIO (EDITÁVEL)"))
                .child(inset_input(
                    "s3-brief",
                    EditField::ContextBrief,
                    app,
                    &brief_val,
                    "Gerado no Passe 1 (ou escreva tom, contexto e termos fixos antes de traduzir)...",
                    brief_ed,
                    HelpTopic::ContextBrief,
                    cx,
                )),
        )
        // Right main column: Top Action Bar (Translate CTA + Next Step) + Original -> PT-BR table
        .child(
            div()
                .flex_1()
                .min_w_0()
                .h_full()
                .p_4()
                .flex()
                .flex_col()
                .gap_3()
                // Header bar with primary Translate CTA right above the fold (zero scrolling!)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_3()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .child(
                                    div()
                                        .text_sm()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child("Revisão de Localização (Original → PT-BR)"),
                                )
                                .child(readonly_badge(
                                    format!("{} blocos ativos", enabled_count),
                                    TEXT_SECONDARY,
                                    L2_DRAWER,
                                )),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .child(if !has_translations {
                                    let tr_prog = app.job_progress(ActiveJobKind::Translate);
                                    let is_running = tr_prog.is_some();
                                    let disabled = app.is_busy() || enabled_count == 0;
                                    let lbl = if let Some((frac, spin)) = tr_prog {
                                        format!("{}  Traduzindo · {:.0}%", spin, (frac * 100.0).round())
                                    } else {
                                        "Localizar para PT-BR (2 Passes)".to_string()
                                    };
                                    let mut btn = div()
                                        .id("s3-cta-translate")
                                        .relative()
                                        .h(px(36.0))
                                        .px_3p5()
                                        .rounded_md()
                                        .overflow_hidden()
                                        .bg(rgb(if is_running {
                                            ACCENT_SOFT
                                        } else if disabled {
                                            L3_SURFACE
                                        } else {
                                            ACCENT_SOFT
                                        }))
                                        .border_1()
                                        .border_color(rgb(if is_running || !disabled {
                                            ACCENT
                                        } else {
                                            BORDER_CONTROL
                                        }))
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(rgb(if is_running || !disabled {
                                            CTA_TEXT
                                        } else {
                                            TEXT_MUTED
                                        }))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .child(lbl)
                                        .when_some(tr_prog, |d, (frac, _)| {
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
                                        btn = btn
                                            .cursor_pointer()
                                            .hover(|s| s.bg(rgb(0x243E63)))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.commit_edit();
                                                this.start_translation();
                                                cx.notify();
                                            }));
                                    }
                                    with_hover_hint(btn, HelpTopic::TranslateCta, cx).into_any_element()
                                } else {
                                    secondary_progress_button(
                                        "s3-cta-translate",
                                        if app.job_progress(ActiveJobKind::Translate).is_some() {
                                            "Traduzindo"
                                        } else {
                                            "Re-traduzir"
                                        },
                                        app.job_progress(ActiveJobKind::Translate),
                                        HelpTopic::TranslateCta,
                                        |this, _, _, cx| {
                                            this.commit_edit();
                                            this.start_translation();
                                            cx.notify();
                                        },
                                        cx,
                                    )
                                    .into_any_element()
                                })
                                .child(wizard_next_button(
                                    "s3-next-studio",
                                    if app.is_busy() {
                                        app.active_job_short_label()
                                    } else {
                                        "Avançar para Estúdio & Export"
                                    },
                                    app.any_job_progress(),
                                    HelpTopic::NextToStudio,
                                    |this, _, _, cx| {
                                        this.request_scene_transition(AppScene::StudioExport);
                                        cx.notify();
                                    },
                                    cx,
                                )),
                        ),
                )
                // Active worker progress strip if translating
                .when_some(app.busy_label.clone(), |d, label| {
                    let pct = (app.busy_progress.clamp(0.0, 1.0) * 100.0).round();
                    d.child(
                        div()
                            .p_2p5()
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
                                "s3-cancel-ai",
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
                })
                // Inline editor for selected translation row
                .when(cur.is_some(), |d| {
                    d.child(
                        div()
                            .p_3()
                            .rounded_md()
                            .bg(rgb(L2_DRAWER))
                            .border_1()
                            .border_color(rgb(BORDER_DIVIDER))
                            .flex()
                            .flex_col()
                            .gap_1p5()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(TEXT_MUTED))
                                    .child(format!(
                                        "Editando Tradução do Bloco #{}:",
                                        cur.map(|e| e.id).unwrap_or(0)
                                    )),
                            )
                            .child(inset_input(
                                "s3-edit-trans",
                                EditField::SubTransText,
                                app,
                                &tr_v,
                                "Digite ou refine a localização em PT-BR...",
                                tr_e,
                                HelpTopic::TranslationRowEdit,
                                cx,
                            )),
                    )
                })
                // Scrollable side-by-side table
                .child(
                    div()
                        .id("s3-table-scroll")
                        .flex_1()
                        .min_h_0()
                        .overflow_y_scroll()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .children(
                            app.ocr_events
                                .iter()
                                .enumerate()
                                .filter(|(_, e)| e.enabled)
                                .map(|(idx, ev)| {
                                    let selected = idx == app.selected_event_idx;
                                    let start = ev.start_ms;
                                    let region = if ev.has_box_bg {
                                        format!("{} · Caixa", ev.block_label)
                                    } else {
                                        ev.block_label.clone()
                                    };
                                    with_hover_hint(
                                        div()
                                            .id(("s3-row", idx))
                                            .w_full()
                                            .p_3()
                                            .rounded_md()
                                            .cursor_pointer()
                                            .bg(rgb(if selected { ACCENT_SOFT } else { L2_DRAWER }))
                                            .border_1()
                                            .border_color(rgb(if selected {
                                                ACCENT
                                            } else {
                                                BORDER_DIVIDER
                                            }))
                                            .flex()
                                            .flex_col()
                                            .gap_1p5()
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.commit_edit();
                                                this.selected_event_idx = idx;
                                                this.seek_to_ms(start);
                                                cx.notify();
                                            }))
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .justify_between()
                                                    .child(
                                                        div()
                                                            .text_size(px(10.0))
                                                            .text_color(rgb(TEXT_MUTED))
                                                            .child(format!(
                                                                "#{} · {} · {} → {}",
                                                                ev.id,
                                                                region,
                                                                format_ui_time(ev.start_ms),
                                                                format_ui_time(ev.end_ms)
                                                            )),
                                                    )
                                                    .child(readonly_badge(
                                                        format!("{:.1} CPS", ev.cps()),
                                                        if ev.cps() > 22.0 { WARNING } else { SUCCESS },
                                                        L1_CHROME,
                                                    )),
                                            )
                                            .child(
                                                div()
                                                    .w_full()
                                                    .flex()
                                                    .gap_3()
                                                    .child(
                                                        div()
                                                            .flex_1()
                                                            .text_xs()
                                                            .text_color(rgb(TEXT_SECONDARY))
                                                            .child(ev.raw_text.clone()),
                                                    )
                                                    .child(
                                                        div()
                                                            .w(px(1.0))
                                                            .bg(rgb(BORDER_DIVIDER)),
                                                    )
                                                    .child(
                                                        div()
                                                            .flex_1()
                                                            .text_xs()
                                                            .font_weight(gpui::FontWeight::MEDIUM)
                                                            .text_color(rgb(if ev
                                                                .translated_text
                                                                .trim()
                                                                .is_empty()
                                                            {
                                                                TEXT_MUTED
                                                            } else {
                                                                TEXT_PRIMARY
                                                            }))
                                                            .child(if ev
                                                                .translated_text
                                                                .trim()
                                                                .is_empty()
                                                            {
                                                                "(aguardando tradução)".to_string()
                                                            } else {
                                                                ev.translated_text.clone()
                                                            }),
                                                    ),
                                            ),
                                        HelpTopic::TranslationRowSelect,
                                        cx,
                                    )
                                }),
                        ),
                ),
        )
}
