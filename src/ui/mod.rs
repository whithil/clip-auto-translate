pub mod canvas;
pub mod help;
pub mod left_panels;
pub mod right_panels;
pub mod scene_detect;
pub mod scene_dubbing;
pub mod scene_ingest;
pub mod scene_studio;
pub mod scene_translate;
pub mod state;
pub mod status_bar;
pub mod stepper;
pub mod text_input;
pub mod theme;
pub mod widgets;

use crate::model::{AppScene, BrowserCookieChoice, CleanMethod, ImpersonateMode};
use gpui::{
    div, prelude::*, px, rgb, rgba, size, App, Bounds, ClipboardItem, Context, IntoElement,
    KeyDownEvent, MouseButton, Render, TitlebarOptions, Window, WindowBounds, WindowOptions,
};
use gpui_platform::application;
use help::{render_help_modal, HelpTopic};
use scene_detect::render_scene_detect;
use scene_dubbing::render_scene_dubbing;
use scene_ingest::render_scene_ingest;
use scene_studio::render_scene_studio;
use scene_translate::render_scene_translate;
use state::{GuardrailModal, StudioApp};
use status_bar::render_status_bar;
use stepper::render_top_stepper;
use std::path::PathBuf;
use theme::*;

impl Render for StudioApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let active_scene = match self.current_scene {
            AppScene::Ingest => render_scene_ingest(self, cx).into_any_element(),
            AppScene::DetectClean => render_scene_detect(self, cx).into_any_element(),
            AppScene::TranslateAi => render_scene_translate(self, cx).into_any_element(),
            AppScene::DubbingAi => render_scene_dubbing(self, cx).into_any_element(),
            AppScene::StudioExport => render_scene_studio(self, cx).into_any_element(),
        };

        div()
            .key_context("ClipAutoTranslate")
            .track_focus(&self.focus_handle)
            .relative()
            .size_full()
            .bg(rgb(L0_CANVAS))
            .flex()
            .flex_col()
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, _window, cx| {
                this.handle_key_down(ev, cx);
                cx.notify();
            }))
            // Top 44px Game-Scene Stepper bar
            .child(render_top_stepper(self, cx))
            // Active Game-Scene body
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .flex()
                    .flex_col()
                    .child(active_scene),
            )
            // Bottom 26px status bar with yellow hover explanations + F1 help trigger
            .child(render_status_bar(self, cx))
            // Optional Wii-style F1 visual help modal overlay
            .when_some(self.active_help_topic, |d, topic| {
                d.child(render_help_modal(topic, cx))
            })
            // Optional soft guardrail confirmation modal (uncleaned hardsubs / empty OCR)
            .when_some(self.active_guardrail, |d, guard| {
                d.child(render_guardrail_modal(guard, cx))
            })
    }
}

impl StudioApp {
    fn handle_key_down(&mut self, ev: &KeyDownEvent, cx: &mut Context<Self>) {
        let key = ev.keystroke.key.as_str();
        let ctrl = ev.keystroke.modifiers.control || ev.keystroke.modifiers.platform;

        // Global F1 visual help card toggle (works anywhere, even while editing a field!)
        if key.eq_ignore_ascii_case("f1") {
            if self.active_help_topic.is_some() {
                self.active_help_topic = None;
            } else {
                self.active_help_topic =
                    Some(self.hover_topic.unwrap_or(HelpTopic::Scene(self.current_scene)));
            }
            return;
        }
        if self.active_help_topic.is_some() {
            if key == "escape" {
                self.active_help_topic = None;
            }
            return;
        }
        if self.active_guardrail.is_some() {
            if key == "escape" {
                self.active_guardrail = None;
            }
            return;
        }

        if self.active_field.is_some() {
            let shift = ev.keystroke.modifiers.shift;
            let alt = ev.keystroke.modifiers.alt;

            if ctrl && key.eq_ignore_ascii_case("a") {
                self.text_input.select_all();
                return;
            }
            if ctrl && key.eq_ignore_ascii_case("c") {
                let to_copy = if self.text_input.selection_range().is_some() {
                    self.text_input.selected_text().to_string()
                } else {
                    self.text_input.text.clone()
                };
                if !to_copy.is_empty() {
                    cx.write_to_clipboard(ClipboardItem::new_string(to_copy));
                }
                return;
            }
            if ctrl && key.eq_ignore_ascii_case("x") {
                if self.text_input.selection_range().is_some() {
                    let sel = self.text_input.selected_text().to_string();
                    cx.write_to_clipboard(ClipboardItem::new_string(sel));
                    self.text_input.delete_selection();
                    self.sync_live_edit();
                }
                return;
            }
            if ctrl && key.eq_ignore_ascii_case("v") {
                if let Some(item) = cx.read_from_clipboard() {
                    if let Some(txt) = item.text() {
                        self.text_input.insert_str(txt.trim());
                        self.sync_live_edit();
                    }
                }
                return;
            }
            match key {
                "left" => self.text_input.move_left(shift, ctrl),
                "right" => self.text_input.move_right(shift, ctrl),
                "home" => self.text_input.move_home(shift),
                "end" => self.text_input.move_end(shift),
                "enter" => self.commit_edit(),
                "escape" => self.cancel_edit(),
                "backspace" => {
                    self.text_input.backspace(ctrl);
                    self.sync_live_edit();
                }
                "delete" => {
                    self.text_input.delete_forward();
                    self.sync_live_edit();
                }
                _ => {
                    if !ctrl && !alt {
                        if let Some(ref ch) = ev.keystroke.key_char {
                            if !ch.chars().all(|c| c.is_control()) {
                                self.text_input.insert_str(ch);
                                self.sync_live_edit();
                            }
                        }
                    }
                }
            }
            return;
        }

        // Global studio shortcuts when no text input is active
        match key {
            "space" => self.toggle_play_pause(),
            "left" => self.step_frames(-1),
            "right" => self.step_frames(1),
            "escape" => {
                self.roi_draw_mode = None;
                self.roi_drag_start = None;
                self.roi_drag_current = None;
            }
            _ => {}
        }
    }
}

fn render_guardrail_modal(guard: GuardrailModal, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let (badge, title, body) = match guard {
        GuardrailModal::UncleanedHardsubs { active_count, .. } => (
            "ATENÇÃO ANTES DE AVANÇAR",
            "Textos originais ainda estão no vídeo",
            format!(
                "Há {} blocos gravados na imagem sem limpeza. Se avançar agora, a tradução PT-BR ficará sobreposta ao texto antigo.",
                active_count
            ),
        ),
        GuardrailModal::NoSubtitlesDetected { .. } => (
            "ETAPA SEM TEXTOS",
            "Nenhum bloco de legenda detectado",
            "Sem blocos detectados, a IA na Etapa 3 não terá legendas para traduzir.".into(),
        ),
        GuardrailModal::UntranslatedSubtitles { active_count, .. } => (
            "ATENÇÃO ANTES DE AVANÇAR",
            "Legendas ainda não foram traduzidas",
            format!(
                "Há {} blocos ativos ainda no idioma original. Traduzir para PT-BR agora antes de ir para o Estúdio?",
                active_count
            ),
        ),
    };

    div()
        .id("guardrail-backdrop")
        .absolute()
        .inset_0()
        .bg(rgba(0x050608D8))
        .flex()
        .items_center()
        .justify_center()
        .p_6()
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(|this, _, _, cx| {
                this.active_guardrail = None;
                cx.notify();
            }),
        )
        .child(
            div()
                .id("guardrail-card")
                .w(px(520.0))
                .rounded_xl()
                .bg(rgb(L2_DRAWER))
                .border_1()
                .border_color(rgb(HINT_YELLOW))
                .p_5()
                .flex()
                .flex_col()
                .gap_3p5()
                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                    cx.stop_propagation();
                })
                .child(
                    div()
                        .flex()
                        .items_start()
                        .justify_between()
                        .gap_3()
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .items_start()
                                .gap_1()
                                .child(
                                    div()
                                        .px_2()
                                        .py(px(2.0))
                                        .rounded_sm()
                                        .bg(rgb(0x332A12))
                                        .text_size(px(10.0))
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(HINT_YELLOW))
                                        .child(badge),
                                )
                                .child(
                                    div()
                                        .text_lg()
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child(title),
                                ),
                        )
                        .child(
                            div()
                                .id("guardrail-close-x")
                                .px_2()
                                .py_1()
                                .rounded_md()
                                .cursor_pointer()
                                .bg(rgb(L3_SURFACE))
                                .text_xs()
                                .text_color(rgb(TEXT_SECONDARY))
                                .hover(|s| s.bg(rgb(L3_SURFACE_HOVER)))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.active_guardrail = None;
                                    cx.notify();
                                }))
                                .child("✕ Esc"),
                        ),
                )
                .child(div().text_sm().text_color(rgb(TEXT_PRIMARY)).child(body))
                .child(match guard {
                    GuardrailModal::UncleanedHardsubs { target, .. } => div()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .child(
                            div()
                                .id("guard-clean-migan")
                                .w_full()
                                .h(px(36.0))
                                .px_3()
                                .rounded_md()
                                .cursor_pointer()
                                .bg(rgb(CTA_PRIMARY))
                                .hover(|s| s.bg(rgb(CTA_PRIMARY_HOVER)))
                                .text_sm()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(CTA_TEXT))
                                .flex()
                                .items_center()
                                .justify_center()
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.active_guardrail = None;
                                    if this.clean_method == CleanMethod::AssBackdrop {
                                        this.clean_method = CleanMethod::MiganTight;
                                    }
                                    this.clean_then_advance_to = Some(target);
                                    this.start_clean_hardsubs();
                                    cx.notify();
                                }))
                                .child("Limpar com MI-GAN IA e avançar (Recomendado)"),
                        )
                        .child(
                            div()
                                .flex()
                                .gap_2()
                                .child(
                                    div()
                                        .id("guard-use-backdrop")
                                        .flex_1()
                                        .h(px(32.0))
                                        .px_3()
                                        .rounded_md()
                                        .cursor_pointer()
                                        .bg(rgb(L3_SURFACE))
                                        .border_1()
                                        .border_color(rgb(BORDER_CONTROL))
                                        .hover(|s| s.bg(rgb(L3_SURFACE_HOVER)))
                                        .text_xs()
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.active_guardrail = None;
                                            this.clean_method = CleanMethod::AssBackdrop;
                                            this.style.ass_fx.vector_backdrop = true;
                                            this.bump_ass_preview();
                                            this.go_to_scene(target);
                                            cx.notify();
                                        }))
                                        .child("Cobrir com Tarja Escura (0s)"),
                                )
                                .child(
                                    div()
                                        .id("guard-skip-anyway")
                                        .px_3()
                                        .h(px(32.0))
                                        .rounded_md()
                                        .cursor_pointer()
                                        .hover(|s| s.bg(rgb(L3_SURFACE)))
                                        .text_xs()
                                        .text_color(rgb(TEXT_MUTED))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.active_guardrail = None;
                                            this.go_to_scene(target);
                                            cx.notify();
                                        }))
                                        .child("Avançar mesmo assim"),
                                ),
                        ),
                    GuardrailModal::NoSubtitlesDetected { target } => div()
                        .flex()
                        .gap_2()
                        .child(
                            div()
                                .id("guard-run-ocr")
                                .flex_1()
                                .h(px(36.0))
                                .px_3()
                                .rounded_md()
                                .cursor_pointer()
                                .bg(rgb(CTA_PRIMARY))
                                .hover(|s| s.bg(rgb(CTA_PRIMARY_HOVER)))
                                .text_sm()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(CTA_TEXT))
                                .flex()
                                .items_center()
                                .justify_center()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.active_guardrail = None;
                                    this.start_ocr_only();
                                    cx.notify();
                                }))
                                .child("Detectar Blocos (OCR) agora"),
                        )
                        .child(
                            div()
                                .id("guard-empty-skip")
                                .px_3()
                                .h(px(36.0))
                                .rounded_md()
                                .cursor_pointer()
                                .hover(|s| s.bg(rgb(L3_SURFACE)))
                                .text_xs()
                                .text_color(rgb(TEXT_MUTED))
                                .flex()
                                .items_center()
                                .justify_center()
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.active_guardrail = None;
                                    this.go_to_scene(target);
                                    cx.notify();
                                }))
                                .child("Avançar mesmo assim"),
                        ),
                    GuardrailModal::UntranslatedSubtitles { target, .. } => div()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .child(
                            div()
                                .id("guard-translate-now")
                                .w_full()
                                .h(px(36.0))
                                .px_3()
                                .rounded_md()
                                .cursor_pointer()
                                .bg(rgb(CTA_PRIMARY))
                                .hover(|s| s.bg(rgb(CTA_PRIMARY_HOVER)))
                                .text_sm()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(CTA_TEXT))
                                .flex()
                                .items_center()
                                .justify_center()
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.active_guardrail = None;
                                    this.commit_edit();
                                    this.translate_then_advance_to = Some(target);
                                    this.start_translation();
                                    cx.notify();
                                }))
                                .child("Traduzir agora (2 Passes) e avançar (Recomendado)"),
                        )
                        .child(
                            div()
                                .id("guard-untranslated-skip")
                                .w_full()
                                .h(px(30.0))
                                .px_3()
                                .rounded_md()
                                .cursor_pointer()
                                .hover(|s| s.bg(rgb(L3_SURFACE)))
                                .text_xs()
                                .text_color(rgb(TEXT_MUTED))
                                .flex()
                                .items_center()
                                .justify_center()
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.active_guardrail = None;
                                    this.go_to_scene(target);
                                    cx.notify();
                                }))
                                .child("Ir para o Estúdio mesmo assim"),
                        ),
                }),
        )
}

pub fn run_gui(
    initial_url: Option<String>,
    initial_video: Option<PathBuf>,
    initial_sub: Option<PathBuf>,
    cookies: Option<BrowserCookieChoice>,
    impersonate: Option<ImpersonateMode>,
    control_dir: Option<PathBuf>,
    ipc_socket: Option<PathBuf>,
) {
    application()
        .with_quit_mode(gpui::QuitMode::LastWindowClosed)
        .run(move |cx: &mut App| {
            #[cfg(target_os = "linux")]
            if cx.compositor_name() == "Headless" {
                eprintln!(
                    "Aviso: GPUI iniciou em modo Headless (verifique WAYLAND_DISPLAY / DISPLAY)."
                );
            }

            let bounds = Bounds::centered(None, size(px(1440.0), px(860.0)), cx);
            let url_c = initial_url.clone();
            let vid_c = initial_video.clone();
            let sub_c = initial_sub.clone();
            let ctrl_c = control_dir.clone();
            let sock_c = ipc_socket.clone();

            let opening = cx.open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    titlebar: Some(TitlebarOptions {
                        title: Some(
                            "Clip Auto-Translate — Contextual PT-BR Localization Studio".into(),
                        ),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                move |window, cx| {
                    let view = cx.new(|cx| {
                        StudioApp::new(url_c, vid_c, sub_c, cookies, impersonate, ctrl_c, sock_c, cx)
                    });
                    let fh = view.read(cx).focus_handle.clone();
                    window.focus(&fh, cx);
                    view
                },
            );
            cx.spawn(async move |_cx| {
                if let Err(err) = opening.await {
                    eprintln!("Erro ao abrir janela GPUI: {:?}", err);
                }
            })
            .detach();
        });
}
