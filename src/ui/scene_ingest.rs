use crate::model::{AppScene, BrowserCookieChoice, ImpersonateMode, WorkflowMode};
use crate::ui::help::HelpTopic;
use crate::ui::state::{ActiveJobKind, EditField, StudioApp};
use crate::ui::theme::*;
use crate::ui::widgets::*;
use gpui::{div, prelude::*, px, rgb, Context, IntoElement};

/// Scene 1 — Ingestão: clean, focused entry screen with generous negative space and zero irrelevant clutter.
pub fn render_scene_ingest(app: &StudioApp, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let (url_val, url_ed) = app.field_display(EditField::UrlInput, &app.url_text);
    let (extra_val, extra_ed) = app.field_display(EditField::ExtraYtDlpArgs, &app.extra_ytdlp_args);

    div()
        .id("scene-ingest-scroll")
        .flex_1()
        .size_full()
        .bg(rgb(L0_CANVAS))
        .overflow_y_scroll()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .p_6()
        .child(
            div()
                .w(px(620.0))
                .p_6()
                .rounded_xl()
                .bg(rgb(L2_DRAWER))
                .border_1()
                .border_color(rgb(BORDER_DIVIDER))
                .flex()
                .flex_col()
                .gap_4()
                // Header
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div()
                                .text_lg()
                                .font_weight(gpui::FontWeight::BOLD)
                                .text_color(rgb(TEXT_PRIMARY))
                                .child("Localizar Clipe da Web para PT-BR"),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(TEXT_SECONDARY))
                                .child("Cole qualquer link compatível com yt-dlp ou abra um vídeo local. O vídeo abrirá 100% limpo na etapa seguinte."),
                        ),
                )
                // URL input + quick actions
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .child(section_heading("LINK DO VÍDEO (YT-DLP)"))
                        .child(inset_input(
                            "ingest-url",
                            EditField::UrlInput,
                            app,
                            &url_val,
                            "https://www.reddit.com/...  ou YouTube / X / TikTok / Instagram",
                            url_ed,
                            HelpTopic::UrlInput,
                            cx,
                        ))
                        .child(
                            div()
                                .flex()
                                .gap_2()
                                .child(secondary_button(
                                    "ingest-paste",
                                    "Colar Link",
                                    HelpTopic::PasteUrl,
                                    |this, _, _, cx| {
                                        if let Some(item) = cx.read_from_clipboard() {
                                            if let Some(txt) = item.text() {
                                                this.url_text = txt.trim().to_string();
                                                this.active_field = None;
                                                this.status_msg = "URL colada da área de transferência.".into();
                                                cx.notify();
                                            }
                                        }
                                    },
                                    cx,
                                ))
                                .child(secondary_button(
                                    "ingest-open-local",
                                    "Abrir Vídeo Local...",
                                    HelpTopic::OpenLocalVideo,
                                    |this, _, _, cx| {
                                        if let Some(path) = rfd::FileDialog::new()
                                            .add_filter("Vídeo", &["mp4", "mkv", "webm", "mov", "avi"])
                                            .pick_file()
                                        {
                                            this.load_local_video(path);
                                            cx.notify();
                                        }
                                    },
                                    cx,
                                )),
                        ),
                )
                // Cookies + Impersonate row
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .child(section_heading("COOKIES DO NAVEGADOR & ANTI-BLOQUEIO"))
                        .child(
                            div()
                                .p_1()
                                .rounded_md()
                                .bg(rgb(TRACK_BG))
                                .flex()
                                .flex_wrap()
                                .gap_1()
                                .children(BrowserCookieChoice::ALL.iter().map(|&choice| {
                                    segment_item(
                                        ("ingest-cookie", choice as usize),
                                        choice.label(),
                                        app.cookies == choice,
                                        HelpTopic::CookieBrowser(choice),
                                        move |this, _, _, cx| {
                                            this.cookies = choice;
                                            this.persist_config();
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
                                .gap_2()
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(TEXT_SECONDARY))
                                        .child("Impersonate TLS:"),
                                )
                                .child(
                                    div()
                                        .p_1()
                                        .rounded_md()
                                        .bg(rgb(TRACK_BG))
                                        .flex()
                                        .gap_1()
                                        .children(ImpersonateMode::ALL.iter().map(|&mode| {
                                            segment_item(
                                                ("ingest-imp", mode as usize),
                                                mode.label(),
                                                app.impersonate == mode,
                                                HelpTopic::Impersonate(mode),
                                                move |this, _, _, cx| {
                                                    this.impersonate = mode;
                                                    this.persist_config();
                                                    cx.notify();
                                                },
                                                cx,
                                            )
                                        })),
                                ),
                        ),
                )
                // Workflow Mode selector (Step-by-step vs Express 1-Click)
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1p5()
                        .child(section_heading("MODO DE FLUXO"))
                        .child(
                            div()
                                .p_1()
                                .rounded_md()
                                .bg(rgb(TRACK_BG))
                                .flex()
                                .gap_1()
                                .children(WorkflowMode::ALL.iter().map(|&mode| {
                                    segment_item(
                                        ("wf-mode", mode as usize),
                                        mode.label(),
                                        app.workflow_mode == mode,
                                        HelpTopic::WorkflowMode(mode),
                                        move |this, _, _, cx| {
                                            this.workflow_mode = mode;
                                            cx.notify();
                                        },
                                        cx,
                                    )
                                })),
                        ),
                )
                // Primary CTA with live URL enable + in-button Braille spinner & bottom progress bar
                .child(cta_progress_button(
                    "ingest-cta-download",
                    if app.job_progress(ActiveJobKind::Download).is_some() {
                        "Baixando"
                    } else if app.workflow_mode == WorkflowMode::ExpressAuto {
                        "Baixar & Auto-Localizar Clipe →"
                    } else {
                        "Baixar Clipe & Avançar →"
                    },
                    app.is_busy() || url_val.trim().is_empty(),
                    app.job_progress(ActiveJobKind::Download),
                    HelpTopic::DownloadCta,
                    |this, _, _, cx| {
                        this.commit_edit();
                        this.start_download_url();
                        cx.notify();
                    },
                    cx,
                ))
                .when_some(app.busy_label.clone(), |d, label| {
                    let pct = (app.busy_progress.clamp(0.0, 1.0) * 100.0).round();
                    d.child(
                        div()
                            .p_2p5()
                            .rounded_md()
                            .bg(rgb(L1_CHROME))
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
                                "ingest-cancel",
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
                .when(app.source_video.is_some() && !app.is_busy(), |d| {
                    d.child(secondary_button(
                        "ingest-continue-current",
                        "Continuar com o vídeo já carregado →",
                        HelpTopic::ContinueCurrentVideo,
                        |this, _, _, cx| {
                            this.go_to_scene(AppScene::DetectClean);
                            cx.notify();
                        },
                        cx,
                    ))
                })
                // Progressive disclosure: Advanced
                .child(advanced_accordion(
                    "ingest-adv",
                    "Avançado (flags yt-dlp e diagnóstico do ambiente)",
                    app.adv_source,
                    HelpTopic::AdvancedIngest,
                    |this, _, _, cx| {
                        this.adv_source = !this.adv_source;
                        cx.notify();
                    },
                    cx,
                ))
                .when(app.adv_source, |d| {
                    d.child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_2()
                            .child(inset_input(
                                "ingest-extra-args",
                                EditField::ExtraYtDlpArgs,
                                app,
                                &extra_val,
                                "Ex.: --proxy socks5://127.0.0.1:1080",
                                extra_ed,
                                HelpTopic::ExtraYtDlpArgs,
                                cx,
                            ))
                            .child(readonly_badge(
                                format!(
                                    "ffmpeg: {} · ffprobe: {} · yt-dlp: {}",
                                    if app.host_tools.ffmpeg.is_some() { "OK" } else { "AUSENTE" },
                                    if app.host_tools.ffprobe.is_some() { "OK" } else { "AUSENTE" },
                                    if app.host_tools.yt_dlp.is_some() { "OK" } else { "AUSENTE" },
                                ),
                                TEXT_SECONDARY,
                                L1_CHROME,
                            )),
                    )
                }),
        )
}
