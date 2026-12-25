use crate::model::{
    AspectPreset, EditorialProfile, FillMode, PalettePreset, PositionMode, TextAlign,
};
use crate::ui::help::HelpTopic;
use crate::ui::state::{EditField, RightTab, StudioApp};
use crate::ui::theme::*;
use crate::ui::widgets::*;
use gpui::{div, prelude::*, px, rgb, Context, IntoElement};

pub fn render_right_rail(app: &StudioApp, cx: &mut Context<StudioApp>) -> impl IntoElement {
    div()
        .w(px(RAIL_WIDTH))
        .h_full()
        .py_2()
        .bg(rgb(L1_CHROME))
        .border_l_1()
        .border_color(rgb(BORDER_DIVIDER))
        .flex()
        .flex_col()
        .items_center()
        .gap_2()
        .child(rail_icon_button(
            "rail-right-style",
            "Aa",
            "Estilo",
            app.active_right_tab == Some(RightTab::StyleTypography),
            None,
            false,
            HelpTopic::StudioRailStyle,
            |this, _, _, cx| {
                this.toggle_right_tab(RightTab::StyleTypography);
                cx.notify();
            },
            cx,
        ))
        .child(rail_icon_button(
            "rail-right-reframe",
            "⬚",
            "ASS FX",
            app.active_right_tab == Some(RightTab::ReframeAssFx),
            if app.reframe.aspect != AspectPreset::Original || app.style.ass_fx.vector_backdrop {
                Some(ACCENT)
            } else {
                None
            },
            false,
            HelpTopic::StudioRailAssFx,
            |this, _, _, cx| {
                this.toggle_right_tab(RightTab::ReframeAssFx);
                cx.notify();
            },
            cx,
        ))
}

pub fn render_right_drawer(app: &StudioApp, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let Some(tab) = app.active_right_tab else {
        return div().into_any_element();
    };

    let title = match tab {
        RightTab::StyleTypography => "Estilo & Tipografia",
        RightTab::ReframeAssFx => "Enquadramento & ASS FX",
    };

    let body = match tab {
        RightTab::StyleTypography => render_style_panel(app, cx).into_any_element(),
        RightTab::ReframeAssFx => render_reframe_ass_panel(app, cx).into_any_element(),
    };

    div()
        .id("right-drawer-scroll")
        .w(px(RIGHT_DRAWER_WIDTH))
        .h_full()
        .bg(rgb(L2_DRAWER))
        .border_l_1()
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
                        .id("close-right-drawer")
                        .px_1p5()
                        .py_0p5()
                        .rounded_sm()
                        .cursor_pointer()
                        .text_xs()
                        .text_color(rgb(TEXT_MUTED))
                        .hover(|s| s.bg(rgb(L3_SURFACE)))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.active_right_tab = None;
                            cx.notify();
                        }))
                        .child("✕"),
                    HelpTopic::CloseDrawer,
                    cx,
                )),
        )
        .child(body)
        .into_any_element()
}

fn render_style_panel(app: &StudioApp, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let font_idx = app
        .system_fonts
        .iter()
        .position(|f| f == &app.style.font_family)
        .unwrap_or(0);

    div()
        .flex()
        .flex_col()
        .gap_3()
        .child(section_heading("PERFIL EDITORIAL (ETIQUETA)"))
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
                        ("ed-prof", prof as usize),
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
        .child(section_heading("PALETAS CURADAS"))
        .child(
            div()
                .p_1()
                .rounded_md()
                .bg(rgb(TRACK_BG))
                .flex()
                .flex_wrap()
                .gap_1()
                .children(PalettePreset::ALL.iter().map(|&preset| {
                    segment_item(
                        ("pal-preset", preset as usize),
                        preset.label(),
                        false,
                        HelpTopic::Palette(preset),
                        move |this, _, _, cx| {
                            preset.apply_to(&mut this.style);
                            this.bump_ass_preview();
                            cx.notify();
                        },
                        cx,
                    )
                })),
        )
        .child(section_heading("FONTE & TAMANHO"))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(secondary_button(
                    "font-prev",
                    "◀",
                    HelpTopic::FontFamily,
                    move |this, _, _, cx| {
                        if !this.system_fonts.is_empty() {
                            let next = if font_idx == 0 {
                                this.system_fonts.len() - 1
                            } else {
                                font_idx - 1
                            };
                            this.style.font_family = this.system_fonts[next].clone();
                            this.bump_ass_preview();
                            cx.notify();
                        }
                    },
                    cx,
                ))
                .child(
                    div()
                        .flex_1()
                        .text_xs()
                        .text_color(rgb(TEXT_PRIMARY))
                        .truncate()
                        .child(app.style.font_family.clone()),
                )
                .child(secondary_button(
                    "font-next",
                    "▶",
                    HelpTopic::FontFamily,
                    move |this, _, _, cx| {
                        if !this.system_fonts.is_empty() {
                            let next = (font_idx + 1) % this.system_fonts.len();
                            this.style.font_family = this.system_fonts[next].clone();
                            this.bump_ass_preview();
                            cx.notify();
                        }
                    },
                    cx,
                )),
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
                        .child(format!("Tamanho: {:.0} px", app.style.font_size)),
                )
                .child(
                    div()
                        .flex()
                        .gap_1()
                        .child(secondary_button(
                            "fs-dec",
                            "-",
                            HelpTopic::FontSize,
                            |this, _, _, cx| {
                                this.style.font_size = (this.style.font_size - 2.0).max(16.0);
                                this.bump_ass_preview();
                                cx.notify();
                            },
                            cx,
                        ))
                        .child(secondary_button(
                            "fs-inc",
                            "+",
                            HelpTopic::FontSize,
                            |this, _, _, cx| {
                                this.style.font_size = (this.style.font_size + 2.0).min(110.0);
                                this.bump_ass_preview();
                                cx.notify();
                            },
                            cx,
                        )),
                ),
        )
        .child(toggle_row(
            "toggle-auto-scale-bbox",
            "Auto-escala pela BBox original",
            app.style.auto_scale_from_bbox,
            HelpTopic::AutoScaleBbox,
            |this, _, _, cx| {
                this.style.auto_scale_from_bbox = !this.style.auto_scale_from_bbox;
                this.bump_ass_preview();
                cx.notify();
            },
            cx,
        ))
        .child(toggle_row(
            "toggle-match-orig-typo",
            "Espelhar cor/peso original por bloco",
            app.style.match_original_typography,
            HelpTopic::MatchOrigTypo,
            |this, _, _, cx| {
                this.style.match_original_typography = !this.style.match_original_typography;
                this.bump_ass_preview();
                cx.notify();
            },
            cx,
        ))
        .child(toggle_row(
            "toggle-replace-pill",
            "Substituir tarja original por tarja PT-BR",
            app.style.replace_original_box_bg,
            HelpTopic::ReplaceOrigBoxBg,
            |this, _, _, cx| {
                this.style.replace_original_box_bg = !this.style.replace_original_box_bg;
                this.bump_ass_preview();
                cx.notify();
            },
            cx,
        ))
        .child(toggle_row(
            "toggle-safe-zone-guide",
            "Guias Safe-Zone 9:16 (preview)",
            app.style.show_safe_zone_guide,
            HelpTopic::SafeZoneGuide,
            |this, _, _, cx| {
                this.style.show_safe_zone_guide = !this.style.show_safe_zone_guide;
                this.preview_dirty = true;
                cx.notify();
            },
            cx,
        ))
        .child(toggle_row(
            "toggle-bold",
            "Negrito (Bold)",
            app.style.bold,
            HelpTopic::ToggleBold,
            |this, _, _, cx| {
                this.style.bold = !this.style.bold;
                this.bump_ass_preview();
                cx.notify();
            },
            cx,
        ))
        .child(toggle_row(
            "toggle-italic",
            "Itálico",
            app.style.italic,
            HelpTopic::ToggleItalic,
            |this, _, _, cx| {
                this.style.italic = !this.style.italic;
                this.bump_ass_preview();
                cx.notify();
            },
            cx,
        ))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(TEXT_SECONDARY))
                        .child(format!("Contorno: {:.1} · Sombra: {:.1}", app.style.outline_width, app.style.shadow_depth)),
                )
                .child(
                    div()
                        .flex()
                        .gap_1()
                        .child(secondary_button(
                            "ow-dec",
                            "B-",
                            HelpTopic::OutlineWidth,
                            |this, _, _, cx| {
                                this.style.outline_width = (this.style.outline_width - 0.4).max(0.0);
                                this.bump_ass_preview();
                                cx.notify();
                            },
                            cx,
                        ))
                        .child(secondary_button(
                            "ow-inc",
                            "B+",
                            HelpTopic::OutlineWidth,
                            |this, _, _, cx| {
                                this.style.outline_width = (this.style.outline_width + 0.4).min(8.0);
                                this.bump_ass_preview();
                                cx.notify();
                            },
                            cx,
                        )),
                ),
        )
        .child(section_heading("ALINHAMENTO DO TEXTO"))
        .child(
            div()
                .p_1()
                .rounded_md()
                .bg(rgb(TRACK_BG))
                .flex()
                .gap_1()
                .children(TextAlign::ALL.iter().map(|&align| {
                    segment_item(
                        ("text-align", align as usize),
                        align.label(),
                        app.style.text_align == align,
                        HelpTopic::TextAlign(align),
                        move |this, _, _, cx| {
                            this.style.text_align = align;
                            this.bump_ass_preview();
                            cx.notify();
                        },
                        cx,
                    )
                })),
        )
        .child(section_heading("POSICIONAMENTO"))
        .child(
            div()
                .p_1()
                .rounded_md()
                .bg(rgb(TRACK_BG))
                .flex()
                .gap_1()
                .children(PositionMode::ALL.iter().map(|&mode| {
                    segment_item(
                        ("pos-mode", mode as usize),
                        mode.label(),
                        app.style.position_mode == mode,
                        HelpTopic::PositionMode(mode),
                        move |this, _, _, cx| {
                            this.style.position_mode = mode;
                            this.bump_ass_preview();
                            cx.notify();
                        },
                        cx,
                    )
                })),
        )
        .child(
            div()
                .flex()
                .gap_2()
                .child(secondary_button(
                    "btn-save-preset",
                    "Salvar Preset",
                    HelpTopic::SaveStylePreset,
                    |this, _, _, cx| {
                        match this.save_style_preset() {
                            Ok(p) => this.status_msg = format!("Preset salvo em {}", p.display()),
                            Err(e) => this.status_msg = format!("Erro ao salvar preset: {}", e),
                        }
                        cx.notify();
                    },
                    cx,
                ))
                .child(secondary_button(
                    "btn-load-preset",
                    "Carregar Preset",
                    HelpTopic::LoadStylePreset,
                    |this, _, _, cx| {
                        match this.load_style_preset() {
                            Ok(()) => this.status_msg = "Preset de estilo restaurado.".into(),
                            Err(e) => this.status_msg = format!("Nenhum preset salvo: {}", e),
                        }
                        cx.notify();
                    },
                    cx,
                )),
        )
}

fn render_reframe_ass_panel(app: &StudioApp, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let (cw_v, cw_e) =
        app.field_display(EditField::CustomWidth, &app.reframe.custom_w.to_string());
    let (ch_v, ch_e) =
        app.field_display(EditField::CustomHeight, &app.reframe.custom_h.to_string());
    let (raw_v, raw_e) = app.field_display(
        EditField::GlobalAssRawTags,
        &app.style.ass_fx.global_raw_tags,
    );

    div()
        .flex()
        .flex_col()
        .gap_3()
        .child(section_heading("ENQUADRAMENTO (ASPECT RATIO)"))
        .child(
            div()
                .p_1()
                .rounded_md()
                .bg(rgb(TRACK_BG))
                .flex()
                .flex_wrap()
                .gap_1()
                .children(AspectPreset::ALL.iter().map(|&asp| {
                    segment_item(
                        ("asp-preset", asp as usize),
                        asp.label(),
                        app.reframe.aspect == asp,
                        HelpTopic::Aspect(asp),
                        move |this, _, _, cx| {
                            this.reframe.aspect = asp;
                            this.bump_ass_preview();
                            cx.notify();
                        },
                        cx,
                    )
                })),
        )
        .when(app.reframe.aspect == AspectPreset::Custom, |d| {
            d.child(
                div()
                    .flex()
                    .gap_2()
                    .child(inset_input(
                        "custom-w",
                        EditField::CustomWidth,
                        app,
                        &cw_v,
                        "Largura",
                        cw_e,
                        HelpTopic::CustomResolution,
                        cx,
                    ))
                    .child(inset_input(
                        "custom-h",
                        EditField::CustomHeight,
                        app,
                        &ch_v,
                        "Altura",
                        ch_e,
                        HelpTopic::CustomResolution,
                        cx,
                    )),
            )
        })
        .when(app.reframe.aspect != AspectPreset::Original, |d| {
            d.child(section_heading("MODO DE PREENCHIMENTO"))
                .child(
                    div()
                        .p_1()
                        .rounded_md()
                        .bg(rgb(TRACK_BG))
                        .flex()
                        .flex_wrap()
                        .gap_1()
                        .children(FillMode::ALL.iter().map(|&fm| {
                            segment_item(
                                ("fill-mode", fm as usize),
                                fm.label(),
                                app.reframe.fill_mode == fm,
                                HelpTopic::FillMode(fm),
                                move |this, _, _, cx| {
                                    this.reframe.fill_mode = fm;
                                    this.bump_ass_preview();
                                    cx.notify();
                                },
                                cx,
                            )
                        })),
                )
        })
        .child(section_heading("DESENHOS VETORIAIS & TRANSIÇÕES ASS"))
        .child(toggle_row(
            "toggle-vec-backdrop",
            "Caixa vetorial ASS (\\p1) atrás do texto",
            app.style.ass_fx.vector_backdrop,
            HelpTopic::VectorBackdrop,
            |this, _, _, cx| {
                this.style.ass_fx.vector_backdrop = !this.style.ass_fx.vector_backdrop;
                this.bump_ass_preview();
                cx.notify();
            },
            cx,
        ))
        .child(toggle_row(
            "toggle-subtle-pop",
            "Transição pop suave (\\t)",
            app.style.ass_fx.subtle_pop,
            HelpTopic::SubtlePop,
            |this, _, _, cx| {
                this.style.ass_fx.subtle_pop = !this.style.ass_fx.subtle_pop;
                this.bump_ass_preview();
                cx.notify();
            },
            cx,
        ))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(TEXT_SECONDARY))
                        .child(format!(
                            "Fade ASS: {}ms / {}ms",
                            app.style.ass_fx.fade_in_ms, app.style.ass_fx.fade_out_ms
                        )),
                )
                .child(
                    div()
                        .flex()
                        .gap_1()
                        .child(secondary_button(
                            "fad-dec",
                            "-",
                            HelpTopic::AssFade,
                            |this, _, _, cx| {
                                this.style.ass_fx.fade_in_ms =
                                    this.style.ass_fx.fade_in_ms.saturating_sub(30);
                                this.style.ass_fx.fade_out_ms =
                                    this.style.ass_fx.fade_out_ms.saturating_sub(30);
                                this.bump_ass_preview();
                                cx.notify();
                            },
                            cx,
                        ))
                        .child(secondary_button(
                            "fad-inc",
                            "+",
                            HelpTopic::AssFade,
                            |this, _, _, cx| {
                                this.style.ass_fx.fade_in_ms =
                                    (this.style.ass_fx.fade_in_ms + 30).min(400);
                                this.style.ass_fx.fade_out_ms =
                                    (this.style.ass_fx.fade_out_ms + 30).min(400);
                                this.bump_ass_preview();
                                cx.notify();
                            },
                            cx,
                        )),
                ),
        )
        .child(advanced_accordion(
            "adv-ass-acc",
            "Avançado (tags ASS globais e raio vetorial)",
            app.adv_ass_fx,
            HelpTopic::AdvancedAssFx,
            |this, _, _, cx| {
                this.adv_ass_fx = !this.adv_ass_fx;
                cx.notify();
            },
            cx,
        ))
        .when(app.adv_ass_fx, |d| {
            d.child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(inset_input(
                        "input-global-ass-tags",
                        EditField::GlobalAssRawTags,
                        app,
                        &raw_v,
                        "Ex.: \\blur0.8\\fsp1",
                        raw_e,
                        HelpTopic::GlobalAssTags,
                        cx,
                    )),
            )
        })
}
