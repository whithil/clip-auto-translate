use crate::dubbing::kitten_asr::find_installed_kitten_model_dir;
use crate::dubbing::markup::badge_display;
use crate::dubbing::tts_engine::{is_tts_preset_downloaded, TtsModelSelection, TtsPreset};
use crate::dubbing::DubVoiceMode;
use crate::ui::canvas::render_canvas_stage;
use crate::ui::help::HelpTopic;
use crate::ui::state::{ActiveJobKind, EditField, StudioApp};
use crate::ui::theme::*;
use crate::ui::widgets::{
    cta_progress_button, inset_input, readonly_badge, secondary_button, section_heading,
    segment_item, toggle_row, with_hover_hint,
};
use gpui::{div, prelude::*, px, rgb, Context, IntoElement};

/// Game-Scene 4: Optional Expressive PT-BR AI Dubbing (Kitten-ASR Emotions + Ephemeral Vulkan TTS).
pub fn render_scene_dubbing(app: &StudioApp, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let has_dub = app.dubbed_mix_wav.is_some();
    let kitten_installed = find_installed_kitten_model_dir().is_some();
    let custom_tts_name = match &app.dub_cfg.model {
        TtsModelSelection::LocalFile { model_path, .. } => model_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string()),
        TtsModelSelection::Preset(_) => None,
    };
    let custom_voice_name = match &app.dub_cfg.voice_mode {
        DubVoiceMode::CustomSample(p) => p.file_name().map(|s| s.to_string_lossy().to_string()),
        DubVoiceMode::CloneOriginalSpeaker => None,
    };

    let enabled_events: Vec<(usize, &crate::model::SubtitleEvent)> = app
        .ocr_events
        .iter()
        .enumerate()
        .filter(|(_, e)| e.enabled && !e.effective_dub_text().is_empty())
        .collect();
    let has_enabled_events = enabled_events.iter().any(|(_, e)| e.dub_enabled);

    div()
        .flex_1()
        .min_h_0()
        .w_full()
        .flex()
        .flex_row()
        // Left 370px Dubbing Director panel (scrollable body + sticky bottom CTA footer!)
        .child(
            div()
                .flex_shrink_0()
                .w(px(370.0))
                .min_w(px(370.0))
                .h_full()
                .bg(rgb(L1_CHROME))
                .border_r_1()
                .border_color(rgb(BORDER_DIVIDER))
                .flex()
                .flex_col()
                .child(
                    div()
                        .id("s4-dub-left-panel")
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .p_4()
                        .flex()
                        .flex_col()
                        .gap_3()
                        .overflow_y_scroll()
                // Header
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .pb_2()
                        .border_b_1()
                        .border_color(rgb(BORDER_DIVIDER))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(TEXT_PRIMARY))
                                .child("Dublagem IA (PT-BR)"),
                        )
                        .child(readonly_badge(
                            if has_dub {
                                format!("{} falas prontas", app.dub_block_wavs.len())
                            } else {
                                "Opcional".into()
                            },
                            if has_dub { SUCCESS } else { TEXT_SECONDARY },
                            if has_dub { SUCCESS_BG } else { L2_DRAWER },
                        )),
                )
                // 1. TTS Model Picker
                .child(section_heading("1. MOTOR DE VOZ (GGUF VULKAN)"))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1p5()
                        .children(TtsPreset::ALL.iter().map(|&preset| {
                            let selected = matches!(
                                app.dub_cfg.model,
                                TtsModelSelection::Preset(p) if p == preset
                            );
                            let installed = is_tts_preset_downloaded(preset);
                            let card = div()
                                .id(("tts-preset", preset as usize))
                                .px_2p5()
                                .py_2()
                                .rounded_md()
                                .bg(rgb(if selected { ACCENT_SOFT } else { L2_DRAWER }))
                                .border_1()
                                .border_color(rgb(if selected { ACCENT } else { BORDER_CONTROL }))
                                .cursor_pointer()
                                .hover(|s| s.border_color(rgb(ACCENT)))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.dub_cfg.model = TtsModelSelection::Preset(preset);
                                    cx.notify();
                                }))
                                .flex()
                                .flex_col()
                                .gap_0p5()
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(if selected {
                                                    CTA_TEXT
                                                } else {
                                                    TEXT_PRIMARY
                                                }))
                                                .child(preset.label()),
                                        )
                                        .child(readonly_badge(
                                            if installed {
                                                "Instalado"
                                            } else {
                                                preset.total_size_label()
                                            },
                                            if installed { SUCCESS } else { TEXT_MUTED },
                                            if installed { SUCCESS_BG } else { L1_CHROME },
                                        )),
                                )
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(rgb(TEXT_SECONDARY))
                                        .child(preset.short_tagline()),
                                );
                            with_hover_hint(card, HelpTopic::DubTtsPreset(preset), cx)
                        })),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .child(secondary_button(
                            "btn-pick-local-tts",
                            "Abrir TTS GGUF local...",
                            HelpTopic::DubLocalGguf,
                            |this, _, _, cx| {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("GGUF", &["gguf"])
                                    .pick_file()
                                {
                                    this.set_custom_tts_model(path);
                                    cx.notify();
                                }
                            },
                            cx,
                        ))
                        .when_some(custom_tts_name, |d, name| {
                            d.child(readonly_badge(
                                format!("Local: {}", name),
                                ACCENT,
                                ACCENT_SOFT,
                            ))
                        }),
                )
                // 2. Emotion & Audio Mix Options
                .child(section_heading("2. EMOÇÃO, VOZ & FUNDO"))
                .child(toggle_row(
                    "toggle-kitten-emotions",
                    if kitten_installed {
                        "Emoções originais (Kitten-ASR · local)"
                    } else {
                        "Emoções originais (Kitten-ASR ONNX)"
                    },
                    app.dub_cfg.use_kitten_emotions,
                    HelpTopic::DubKittenEmotions,
                    |this, _, _, cx| {
                        this.dub_cfg.use_kitten_emotions = !this.dub_cfg.use_kitten_emotions;
                        cx.notify();
                    },
                    cx,
                ))
                .child(toggle_row(
                    "toggle-preserve-bg",
                    "Preservar música/SFX (auto-ducking)",
                    app.dub_cfg.preserve_background,
                    HelpTopic::DubPreserveBg,
                    |this, _, _, cx| {
                        this.dub_cfg.preserve_background = !this.dub_cfg.preserve_background;
                        cx.notify();
                    },
                    cx,
                ))
                .when(app.dub_cfg.preserve_background, |d| {
                    let pct = (app.dub_cfg.bg_volume * 100.0).round() as i32;
                    d.child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .px_1()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(format!("Volume do fundo: {}%", pct)),
                            )
                            .child(
                                div()
                                    .flex()
                                    .gap_1()
                                    .child(secondary_button(
                                        "bg-vol-dec",
                                        "-",
                                        HelpTopic::DubBgVolume,
                                        |this, _, _, cx| {
                                            this.dub_cfg.bg_volume =
                                                (this.dub_cfg.bg_volume - 0.05).clamp(0.0, 1.0);
                                            cx.notify();
                                        },
                                        cx,
                                    ))
                                    .child(secondary_button(
                                        "bg-vol-inc",
                                        "+",
                                        HelpTopic::DubBgVolume,
                                        |this, _, _, cx| {
                                            this.dub_cfg.bg_volume =
                                                (this.dub_cfg.bg_volume + 0.05).clamp(0.0, 1.0);
                                            cx.notify();
                                        },
                                        cx,
                                    )),
                            ),
                    )
                })
                .child(
                    div()
                        .p_1()
                        .rounded_md()
                        .bg(rgb(TRACK_BG))
                        .flex()
                        .gap_1()
                        .child(segment_item(
                            "voice-clone-orig",
                            "Clonar Voz Original",
                            matches!(app.dub_cfg.voice_mode, DubVoiceMode::CloneOriginalSpeaker),
                            HelpTopic::DubVoiceMode,
                            |this, _, _, cx| {
                                this.dub_cfg.voice_mode = DubVoiceMode::CloneOriginalSpeaker;
                                cx.notify();
                            },
                            cx,
                        ))
                        .child(segment_item(
                            "voice-custom-wav",
                            if let Some(ref n) = custom_voice_name {
                                n.as_str()
                            } else {
                                "Amostra WAV..."
                            },
                            matches!(app.dub_cfg.voice_mode, DubVoiceMode::CustomSample(_)),
                            HelpTopic::DubVoiceMode,
                            |this, _, _, cx| {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("Áudio", &["wav", "mp3", "flac", "ogg", "m4a"])
                                    .pick_file()
                                {
                                    this.dub_cfg.voice_mode = DubVoiceMode::CustomSample(path);
                                    cx.notify();
                                }
                            },
                            cx,
                        )),
                )
                // 3. Per-block emotion chips & editable dub_script
                .child(section_heading("3. FALAS & EMOÇÕES"))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1p5()
                        .children(enabled_events.into_iter().map(|(idx, ev)| {
                            let is_sel = app.selected_event_idx == idx;
                            let ev_id = ev.id;
                            let start_ms = ev.start_ms;
                            let dub_on = ev.dub_enabled;
                            let has_wav = app.dub_block_wavs.contains_key(&ev_id);
                            let spoken_text = ev.effective_dub_text().to_string();

                            // Collect WCAG emotion/delivery/non-verbal badges
                            let mut pills: Vec<(&'static str, (u32, u32))> = Vec::new();
                            if let Some(ref prof) = ev.dub_emotion {
                                if !prof.primary_emotion.is_empty()
                                    && prof.primary_emotion != "neutral"
                                {
                                    pills.push(badge_display(&prof.primary_emotion));
                                }
                                for d in &prof.deliveries {
                                    pills.push(badge_display(d));
                                }
                                for nv in &prof.non_verbals {
                                    pills.push(badge_display(nv));
                                }
                                if pills.is_empty() {
                                    pills.push(badge_display("neutral"));
                                }
                            }

                            div()
                                .id(("dub-block-card", ev_id))
                                .p_2()
                                .rounded_md()
                                .bg(rgb(if is_sel { L3_SURFACE } else { L2_DRAWER }))
                                .border_1()
                                .border_color(rgb(if is_sel { ACCENT } else { BORDER_CONTROL }))
                                .cursor_pointer()
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.commit_edit();
                                    this.selected_event_idx = idx;
                                    this.seek_to_ms(start_ms + 50);
                                    cx.notify();
                                }))
                                .flex()
                                .flex_col()
                                .gap_1()
                                // Top meta row: #id, time, emotion pills, play/regen buttons
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .gap_1()
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .flex_wrap()
                                                .gap_1()
                                                .child(
                                                    div()
                                                        .text_size(px(10.0))
                                                        .text_color(rgb(TEXT_MUTED))
                                                        .child(format!(
                                                            "#{} · {:.1}s",
                                                            ev_id,
                                                            start_ms as f64 / 1000.0
                                                        )),
                                                )
                                                .children(pills.into_iter().map(
                                                    |(lbl, (bg, fg))| {
                                                        readonly_badge(lbl.to_string(), fg, bg)
                                                    },
                                                )),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap_1()
                                                .child(with_hover_hint(
                                                    div()
                                                        .id(("dub-toggle-speak", ev_id))
                                                        .px_1p5()
                                                        .py(px(2.0))
                                                        .rounded_sm()
                                                        .cursor_pointer()
                                                        .bg(rgb(if dub_on {
                                                            SUCCESS_BG
                                                        } else {
                                                            L1_CHROME
                                                        }))
                                                        .border_1()
                                                        .border_color(rgb(if dub_on {
                                                            SUCCESS
                                                        } else {
                                                            BORDER_CONTROL
                                                        }))
                                                        .text_size(px(9.5))
                                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                                        .text_color(rgb(if dub_on {
                                                            SUCCESS
                                                        } else {
                                                            TEXT_MUTED
                                                        }))
                                                        .on_click(cx.listener(
                                                            move |this, _, _, cx| {
                                                                if let Some(e) =
                                                                    this.ocr_events.get_mut(idx)
                                                                {
                                                                    e.dub_enabled = !e.dub_enabled;
                                                                }
                                                                cx.notify();
                                                            },
                                                        ))
                                                        .child(if dub_on {
                                                            "✓ Falar"
                                                        } else {
                                                            "✕ Título"
                                                        }),
                                                    HelpTopic::DubToggleBlock,
                                                    cx,
                                                ))
                                                .when(has_wav && dub_on, |d| {
                                                    d.child(secondary_button(
                                                        ("dub-play", ev_id),
                                                        "▶",
                                                        HelpTopic::DubAuditionBlock,
                                                        move |this, _, _, cx| {
                                                            this.audition_dub_block(ev_id);
                                                            cx.notify();
                                                        },
                                                        cx,
                                                    ))
                                                    .child(secondary_button(
                                                        ("dub-regen", ev_id),
                                                        "↻",
                                                        HelpTopic::DubRegenBlock,
                                                        move |this, _, _, cx| {
                                                            this.commit_edit();
                                                            this.start_regenerate_dub_block(ev_id);
                                                            cx.notify();
                                                        },
                                                        cx,
                                                    ))
                                                }),
                                        ),
                                )
                                // Spoken text (editable when selected!)
                                .child(if is_sel {
                                    let (val, editing) =
                                        app.field_display(EditField::SubDubScript, &spoken_text);
                                    inset_input(
                                        ("dub-script-input", ev_id),
                                        EditField::SubDubScript,
                                        app,
                                        &val,
                                        "Texto falado na dublagem PT-BR...",
                                        editing,
                                        HelpTopic::DubScriptEdit,
                                        cx,
                                    )
                                    .into_any_element()
                                } else {
                                    div()
                                        .text_xs()
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child(spoken_text)
                                        .into_any_element()
                                })
                        })),
                ),
                )
                // Sticky bottom footer: primary "Gerar Dublagem PT-BR" CTA always visible without scrolling!
                .child(
                    div()
                        .flex_shrink_0()
                        .w_full()
                        .p_3()
                        .bg(rgb(L2_DRAWER))
                        .border_t_1()
                        .border_color(rgb(BORDER_DIVIDER))
                        .child(cta_progress_button(
                            "cta-run-dubbing",
                            if app.job_progress(ActiveJobKind::Dubbing).is_some() {
                                "Dublando PT-BR"
                            } else if has_dub {
                                "Regerar Dublagem PT-BR"
                            } else {
                                "Gerar Dublagem PT-BR"
                            },
                            app.is_busy() || !has_enabled_events,
                            app.job_progress(ActiveJobKind::Dubbing),
                            HelpTopic::DubGenerateCta,
                            |this, _, _, cx| {
                                this.commit_edit();
                                this.start_dubbing();
                                cx.notify();
                            },
                            cx,
                        )),
                ),
        )
        // Center: live video canvas with A/B audio switcher + top-right Skip/Next CTA
        .child(render_canvas_stage(app, 960, 620, false, cx))
}
