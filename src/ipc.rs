use crate::ass::{escape_ffmpeg_filter_path, generate_ass_script, save_ass_file};
use crate::model::{
    AppScene, AspectPreset, BrowserCookieChoice, CleanMethod, EditorialProfile, FillMode,
    ImpersonateMode, PalettePreset, PositionMode, RoiBox,
};
use crate::ui::state::{LeftTab, RightTab, StudioApp};
use anyhow::{anyhow, Context, Result};
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{self, Receiver, SyncSender};

/// Default local user-only Unix domain socket path for live GUI MCP attachment.
pub fn default_ipc_socket_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("clip-auto-translate.sock");
        }
    }
    let user = std::env::var("USER").unwrap_or_else(|_| "user".into());
    std::env::temp_dir().join(format!("clip-auto-translate-{}.sock", user))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum GuiIpcRequest {
    GetState,
    GetEvents {
        enabled_only: bool,
        at_ms: Option<u64>,
    },
    GetAssScript,
    CurateBlock {
        id: usize,
        enabled: Option<bool>,
        raw_text: Option<String>,
        translated_text: Option<String>,
        start_ms: Option<u64>,
        end_ms: Option<u64>,
        font_scale: Option<f32>,
        offset_x_px: Option<i32>,
        offset_y_px: Option<i32>,
        ass_override: Option<String>,
    },
    ManageRois {
        clear: bool,
        add: Option<RoiBox>,
    },
    ConfigureStyle {
        editorial_profile: Option<String>,
        palette: Option<String>,
        font_family: Option<String>,
        font_size: Option<f32>,
        position_mode: Option<String>,
        auto_scale_from_bbox: Option<bool>,
        match_original_typography: Option<bool>,
        replace_original_box_bg: Option<bool>,
        vector_backdrop: Option<bool>,
        fade_in_ms: Option<u32>,
        fade_out_ms: Option<u32>,
        reframe_aspect: Option<String>,
        reframe_fill: Option<String>,
    },
    GuiControl {
        scene: Option<String>,
        seek_ms: Option<u64>,
        url: Option<String>,
        cookies: Option<String>,
        impersonate: Option<String>,
        clean_method: Option<String>,
        show_clean_video: Option<bool>,
        preview_ass_1to1: Option<bool>,
        show_bboxes: Option<bool>,
        show_safe_zone_guide: Option<bool>,
        left_tab: Option<String>,
        right_tab: Option<String>,
    },
    TriggerAction {
        action: String,
        out_path: Option<PathBuf>,
    },
    RenderFramePng {
        timestamp_ms: u64,
        mode: String,
        max_width: Option<u32>,
        save_path: Option<PathBuf>,
    },
    Quit,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuiIpcResponse {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl GuiIpcResponse {
    pub fn ok(data: Value) -> Self {
        Self {
            ok: true,
            data: Some(data),
            error: None,
        }
    }

    pub fn err(msg: impl Into<String>) -> Self {
        Self {
            ok: false,
            data: None,
            error: Some(msg.into()),
        }
    }
}

pub struct GuiIpcIncoming {
    pub request: GuiIpcRequest,
    pub reply: SyncSender<GuiIpcResponse>,
}

/// Local Unix-domain socket server embedded inside the live GPUI desktop app.
/// Listens on a user-only `0600` socket (zero TCP ports) and dispatches typed requests
/// directly to `StudioApp` on the UI thread.
pub struct GuiIpcServer {
    pub socket_path: PathBuf,
    pub rx: Receiver<GuiIpcIncoming>,
}

impl Drop for GuiIpcServer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

#[cfg(unix)]
impl GuiIpcServer {
    pub fn start(socket_path: PathBuf) -> Result<Self> {
        use std::io::{BufRead, BufReader, Write};
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::net::UnixListener;

        if let Some(parent) = socket_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::remove_file(&socket_path);

        let listener = UnixListener::bind(&socket_path)
            .with_context(|| format!("Falha ao abrir socket IPC em {}", socket_path.display()))?;
        let _ = std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600));

        let (tx, rx) = mpsc::channel::<GuiIpcIncoming>();
        std::thread::spawn(move || {
            for stream_res in listener.incoming() {
                let Ok(stream) = stream_res else {
                    break;
                };
                let tx_c = tx.clone();
                std::thread::spawn(move || {
                    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(15)));
                    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(15)));
                    let mut reader = BufReader::new(&stream);
                    let mut line = String::new();
                    if reader.read_line(&mut line).is_ok() && !line.trim().is_empty() {
                        let resp = match serde_json::from_str::<GuiIpcRequest>(line.trim()) {
                            Ok(req) => {
                                let (rtx, rrx) = mpsc::sync_channel::<GuiIpcResponse>(1);
                                if tx_c.send(GuiIpcIncoming { request: req, reply: rtx }).is_ok() {
                                    rrx.recv_timeout(std::time::Duration::from_secs(30))
                                        .unwrap_or_else(|_| {
                                            GuiIpcResponse::err("Timeout aguardando resposta da UI.")
                                        })
                                } else {
                                    GuiIpcResponse::err("Aplicação GUI encerrada.")
                                }
                            }
                            Err(e) => GuiIpcResponse::err(format!("JSON IPC inválido: {}", e)),
                        };
                        if let Ok(mut out_s) = serde_json::to_string(&resp) {
                            out_s.push('\n');
                            let mut writer = &stream;
                            let _ = writer.write_all(out_s.as_bytes());
                            let _ = writer.flush();
                        }
                    }
                });
            }
        });

        Ok(Self { socket_path, rx })
    }
}

#[cfg(not(unix))]
impl GuiIpcServer {
    pub fn start(socket_path: PathBuf) -> Result<Self> {
        let (_tx, rx) = mpsc::channel();
        Ok(Self { socket_path, rx })
    }
}

#[cfg(unix)]
pub fn call_gui_ipc(socket_path: &Path, req: &GuiIpcRequest) -> Result<GuiIpcResponse> {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixStream;

    let mut stream = UnixStream::connect(socket_path).with_context(|| {
        format!(
            "Não foi possível conectar à janela GUI em {} (o app está aberto?)",
            socket_path.display()
        )
    })?;
    stream.set_read_timeout(Some(std::time::Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(std::time::Duration::from_secs(10)))?;

    let mut payload = serde_json::to_string(req)?;
    payload.push('\n');
    stream.write_all(payload.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    if line.trim().is_empty() {
        return Err(anyhow!("Resposta vazia do socket IPC da GUI."));
    }
    let resp: GuiIpcResponse = serde_json::from_str(line.trim())?;
    Ok(resp)
}

#[cfg(not(unix))]
pub fn call_gui_ipc(_socket_path: &Path, _req: &GuiIpcRequest) -> Result<GuiIpcResponse> {
    Err(anyhow!("Attach via Unix socket IPC é suportado apenas em Unix/Linux."))
}

/// Handle a live IPC request inside `StudioApp`. Returns `(response, should_quit)`.
pub fn handle_gui_ipc_request(app: &mut StudioApp, req: GuiIpcRequest) -> (GuiIpcResponse, bool) {
    match req {
        GuiIpcRequest::GetState => {
            let data = json!({
                "mode": "live_gui",
                "scene": format!("{:?}", app.current_scene),
                "busy": app.is_busy(),
                "busy_label": app.busy_label,
                "busy_progress": app.busy_progress,
                "vram_state": format!("{:?}", app.vram_state),
                "status_msg": app.status_msg,
                "source_video": app.source_video,
                "clean_video": app.clean_video,
                "video_info": app.video_info,
                "current_time_ms": app.current_time_ms,
                "show_clean_video": app.show_clean_video,
                "preview_ass_1to1": app.preview_ass_1to1,
                "show_bboxes": app.show_bboxes,
                "editorial_profile": format!("{:?}", app.style.editorial_profile),
                "clean_method": format!("{:?}", app.clean_method),
                "context_brief": app.context_brief.editable_summary,
                "events_total": app.ocr_events.len(),
                "events_enabled": app.ocr_events.iter().filter(|e| e.enabled).count(),
            });
            (GuiIpcResponse::ok(data), false)
        }
        GuiIpcRequest::GetEvents { enabled_only, at_ms } => {
            let vw = app.video_info.width.max(480);
            let prof = app.style.editorial_profile;
            let list: Vec<Value> = app
                .ocr_events
                .iter()
                .filter(|e| !enabled_only || e.enabled)
                .filter(|e| at_ms.map(|t| t >= e.start_ms && t <= e.end_ms).unwrap_or(true))
                .map(|e| {
                    json!({
                        "id": e.id,
                        "start_ms": e.start_ms,
                        "end_ms": e.end_ms,
                        "block_label": e.block_label,
                        "enabled": e.enabled,
                        "has_box_bg": e.has_box_bg,
                        "estimated_font_px": e.estimated_font_px,
                        "bbox_px": e.bbox_px,
                        "raw_text": e.raw_text,
                        "translated_text": e.translated_text,
                        "cps": (e.cps() * 10.0).round() / 10.0,
                        "char_budget": e.char_budget_for_profile(vw, prof),
                        "font_scale": e.font_scale,
                        "offset_x_px": e.offset_x_px,
                        "offset_y_px": e.offset_y_px,
                        "ass_override": e.ass_override,
                    })
                })
                .collect();
            (GuiIpcResponse::ok(json!({ "events": list })), false)
        }
        GuiIpcRequest::GetAssScript => {
            let script = generate_ass_script(
                &app.ocr_events,
                app.video_info.width.max(320),
                app.video_info.height.max(240),
                &app.style,
                &app.reframe,
                app.clean_method,
            );
            (GuiIpcResponse::ok(json!({ "ass": script })), false)
        }
        GuiIpcRequest::CurateBlock {
            id,
            enabled,
            raw_text,
            translated_text,
            start_ms,
            end_ms,
            font_scale,
            offset_x_px,
            offset_y_px,
            ass_override,
        } => {
            let Some(ev) = app.ocr_events.iter_mut().find(|e| e.id == id) else {
                return (
                    GuiIpcResponse::err(format!("Bloco #{} não encontrado.", id)),
                    false,
                );
            };
            if let Some(v) = enabled {
                ev.enabled = v;
            }
            if let Some(v) = raw_text {
                ev.raw_text = v;
            }
            if let Some(v) = translated_text {
                ev.translated_text = v;
            }
            if let Some(v) = start_ms {
                ev.start_ms = v;
            }
            if let Some(v) = end_ms {
                ev.end_ms = v.max(ev.start_ms + 100);
            }
            if let Some(v) = font_scale {
                ev.font_scale = v.clamp(0.5, 2.0);
            }
            if let Some(v) = offset_x_px {
                ev.offset_x_px = v.clamp(-600, 600);
            }
            if let Some(v) = offset_y_px {
                ev.offset_y_px = v.clamp(-600, 600);
            }
            if let Some(v) = ass_override {
                ev.ass_override = v;
            }
            let updated = serde_json::to_value(&*ev).unwrap_or(Value::Null);
            app.bump_ass_preview();
            (GuiIpcResponse::ok(json!({ "updated": updated })), false)
        }
        GuiIpcRequest::ManageRois { clear, add } => {
            if clear {
                app.rois.clear();
            }
            if let Some(roi) = add {
                app.rois.push(roi);
            }
            app.preview_dirty = true;
            (GuiIpcResponse::ok(json!({ "rois_count": app.rois.len() })), false)
        }
        GuiIpcRequest::ConfigureStyle {
            editorial_profile,
            palette,
            font_family,
            font_size,
            position_mode,
            auto_scale_from_bbox,
            match_original_typography,
            replace_original_box_bg,
            vector_backdrop,
            fade_in_ms,
            fade_out_ms,
            reframe_aspect,
            reframe_fill,
        } => {
            if let Some(ref p) = editorial_profile {
                if let Some(ep) = EditorialProfile::from_str_loose(p) {
                    app.style.editorial_profile = ep;
                }
            }
            if let Some(ref pal) = palette {
                let matched = match pal.to_ascii_lowercase().as_str() {
                    "cinema_amber" | "cinemaamber" => Some(PalettePreset::CinemaAmber),
                    "clean_white" | "cleanwhite" => Some(PalettePreset::CleanWhite),
                    "broadcast_box" | "broadcastbox" => Some(PalettePreset::BroadcastBox),
                    "neon_cyan" | "neoncyan" => Some(PalettePreset::NeonCyan),
                    "editorial_warm" | "editorialwarm" => Some(PalettePreset::EditorialWarm),
                    "high_contrast_yellow" | "highcontrastyellow" => {
                        Some(PalettePreset::HighContrastYellow)
                    }
                    _ => None,
                };
                if let Some(m) = matched {
                    m.apply_to(&mut app.style);
                }
            }
            if let Some(ff) = font_family {
                app.style.font_family = ff;
            }
            if let Some(fs) = font_size {
                app.style.font_size = fs.clamp(16.0, 110.0);
            }
            if let Some(ref pm) = position_mode {
                app.style.position_mode = match pm.to_ascii_lowercase().as_str() {
                    "global" | "global_aligned" => PositionMode::GlobalAligned,
                    _ => PositionMode::FollowOriginalBBox,
                };
            }
            if let Some(v) = auto_scale_from_bbox {
                app.style.auto_scale_from_bbox = v;
            }
            if let Some(v) = match_original_typography {
                app.style.match_original_typography = v;
            }
            if let Some(v) = replace_original_box_bg {
                app.style.replace_original_box_bg = v;
            }
            if let Some(v) = vector_backdrop {
                app.style.ass_fx.vector_backdrop = v;
            }
            if let Some(v) = fade_in_ms {
                app.style.ass_fx.fade_in_ms = v.min(1000);
            }
            if let Some(v) = fade_out_ms {
                app.style.ass_fx.fade_out_ms = v.min(1000);
            }
            if let Some(ref asp) = reframe_aspect {
                app.reframe.aspect = match asp.to_ascii_lowercase().as_str() {
                    "9:16" | "portrait" => AspectPreset::Portrait9x16,
                    "1:1" | "square" => AspectPreset::Square1x1,
                    "16:9" | "landscape" => AspectPreset::Landscape16x9,
                    _ => AspectPreset::Original,
                };
            }
            if let Some(ref fm) = reframe_fill {
                app.reframe.fill_mode = match fm.to_ascii_lowercase().as_str() {
                    "blur" | "blur_fill" => FillMode::BlurFill,
                    "solid" | "solid_color" => FillMode::SolidColor,
                    _ => FillMode::Crop,
                };
            }
            app.bump_ass_preview();
            (
                GuiIpcResponse::ok(json!({
                    "editorial_profile": format!("{:?}", app.style.editorial_profile),
                    "font_family": app.style.font_family,
                    "font_size": app.style.font_size,
                    "replace_original_box_bg": app.style.replace_original_box_bg,
                })),
                false,
            )
        }
        GuiIpcRequest::GuiControl {
            scene,
            seek_ms,
            url,
            cookies,
            impersonate,
            clean_method,
            show_clean_video,
            preview_ass_1to1,
            show_bboxes,
            show_safe_zone_guide,
            left_tab,
            right_tab,
        } => {
            if let Some(s) = scene {
                let target = match s.to_ascii_lowercase().as_str() {
                    "ingest" => Some(AppScene::Ingest),
                    "detect" | "detectclean" => Some(AppScene::DetectClean),
                    "translate" | "translateai" => Some(AppScene::TranslateAi),
                    "dub" | "dubbing" | "dubbingai" => Some(AppScene::DubbingAi),
                    "studio" | "studioexport" => Some(AppScene::StudioExport),
                    _ => None,
                };
                if let Some(t) = target {
                    app.go_to_scene(t);
                }
            }
            if let Some(ms) = seek_ms {
                app.seek_to_ms(ms);
            }
            if let Some(u) = url {
                app.url_text = u;
            }
            if let Some(c) = cookies {
                app.cookies = match c.to_ascii_lowercase().as_str() {
                    "none" => BrowserCookieChoice::None,
                    "firefox" => BrowserCookieChoice::Firefox,
                    "chrome" => BrowserCookieChoice::Chrome,
                    "chromium" => BrowserCookieChoice::Chromium,
                    "brave" => BrowserCookieChoice::Brave,
                    "edge" => BrowserCookieChoice::Edge,
                    "opera" => BrowserCookieChoice::Opera,
                    "vivaldi" => BrowserCookieChoice::Vivaldi,
                    _ => app.cookies,
                };
            }
            if let Some(m) = impersonate {
                app.impersonate = match m.to_ascii_lowercase().as_str() {
                    "auto" => ImpersonateMode::Auto,
                    "chrome" => ImpersonateMode::Chrome,
                    "off" => ImpersonateMode::Off,
                    _ => app.impersonate,
                };
            }
            if let Some(cm) = clean_method {
                app.clean_method = match cm.to_ascii_lowercase().as_str() {
                    "migan" | "migan_tight" => CleanMethod::MiganTight,
                    "temporal_lama" | "lama" => CleanMethod::TemporalLama,
                    "patch_match" | "patchmatch" => CleanMethod::PatchMatch,
                    "ass_backdrop" | "backdrop" => CleanMethod::AssBackdrop,
                    _ => app.clean_method,
                };
            }
            if let Some(v) = show_clean_video {
                app.show_clean_video = v;
                app.request_current_frame();
            }
            if let Some(v) = preview_ass_1to1 {
                app.preview_ass_1to1 = v;
                app.request_current_frame();
            }
            if let Some(v) = show_bboxes {
                app.show_bboxes = v;
                app.preview_dirty = true;
            }
            if let Some(v) = show_safe_zone_guide {
                app.style.show_safe_zone_guide = v;
                app.preview_dirty = true;
            }
            if let Some(lt) = left_tab {
                app.active_left_tab = match lt.to_ascii_lowercase().as_str() {
                    "subtitles" | "subs" => Some(LeftTab::Subtitles),
                    "export" => Some(LeftTab::Export),
                    _ => None,
                };
            }
            if let Some(rt) = right_tab {
                app.active_right_tab = match rt.to_ascii_lowercase().as_str() {
                    "style" | "typography" => Some(RightTab::StyleTypography),
                    "reframe" | "ass" | "ass_fx" => Some(RightTab::ReframeAssFx),
                    _ => None,
                };
            }
            (
                GuiIpcResponse::ok(json!({
                    "scene": format!("{:?}", app.current_scene),
                    "current_time_ms": app.current_time_ms,
                })),
                false,
            )
        }
        GuiIpcRequest::TriggerAction { action, out_path } => {
            match action.to_ascii_lowercase().as_str() {
                "download" => app.start_download_url(),
                "ocr" => app.start_ocr_only(),
                "clean" => app.start_clean_hardsubs(),
                "translate" => app.start_translation(),
                "export" => {
                    let Some(out) = out_path else {
                        return (
                            GuiIpcResponse::err("`out_path` é obrigatório para action=export."),
                            false,
                        );
                    };
                    app.start_export(out);
                }
                other => {
                    return (
                        GuiIpcResponse::err(format!("Ação desconhecida: {}", other)),
                        false,
                    );
                }
            }
            (
                GuiIpcResponse::ok(json!({ "started": action, "busy": app.is_busy() })),
                false,
            )
        }
        GuiIpcRequest::RenderFramePng {
            timestamp_ms,
            mode,
            max_width,
            save_path,
        } => {
            let base_video = match mode.to_ascii_lowercase().as_str() {
                "original" => app.source_video.clone(),
                "clean" => app.clean_video.clone().or_else(|| app.source_video.clone()),
                _ => app.clean_video.clone().or_else(|| app.source_video.clone()),
            };
            let Some(vid) = base_video else {
                return (
                    GuiIpcResponse::err("Nenhum vídeo carregado na GUI."),
                    false,
                );
            };
            let tmp_png = app
                .session_dir
                .join(format!("ipc_frame_{}_{}.png", mode, timestamp_ms));
            let sec = format!("{:.3}", timestamp_ms as f64 / 1000.0);
            let mut vf_parts: Vec<String> = Vec::new();
            if mode.eq_ignore_ascii_case("final") {
                let ass_p = app.session_dir.join("ipc_preview.ass");
                if let Err(e) = save_ass_file(
                    &ass_p,
                    &app.ocr_events,
                    app.video_info.width.max(320),
                    app.video_info.height.max(240),
                    &app.style,
                    &app.reframe,
                    app.clean_method,
                ) {
                    return (GuiIpcResponse::err(e.to_string()), false);
                }
                vf_parts.push(format!("setpts=PTS+{}/TB", sec));
                vf_parts.push(format!("ass='{}'", escape_ffmpeg_filter_path(&ass_p)));
            }
            if let Some(mw) = max_width {
                if mw >= 160 && mw < app.video_info.width {
                    vf_parts.push(format!("scale={}:-2", mw));
                }
            }
            let mut cmd = Command::new("ffmpeg");
            cmd.args(["-y", "-hide_banner", "-loglevel", "error", "-ss", &sec, "-i"])
                .arg(&vid);
            if !vf_parts.is_empty() {
                cmd.args(["-vf", &vf_parts.join(",")]);
            }
            cmd.args(["-frames:v", "1"]).arg(&tmp_png);
            match cmd.status() {
                Ok(st) if st.success() => match std::fs::read(&tmp_png) {
                    Ok(bytes) => {
                        if let Some(sp) = save_path {
                            let _ = std::fs::write(&sp, &bytes);
                        }
                        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                        let _ = std::fs::remove_file(&tmp_png);
                        (
                            GuiIpcResponse::ok(json!({
                                "mime_type": "image/png",
                                "bytes": bytes.len(),
                                "base64": b64,
                            })),
                            false,
                        )
                    }
                    Err(e) => (GuiIpcResponse::err(e.to_string()), false),
                },
                Ok(st) => (
                    GuiIpcResponse::err(format!("ffmpeg falhou ao renderizar quadro ({:?})", st.code())),
                    false,
                ),
                Err(e) => (GuiIpcResponse::err(e.to_string()), false),
            }
        }
        GuiIpcRequest::Quit => (GuiIpcResponse::ok(json!({ "quitting": true })), true),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn test_unix_ipc_roundtrip() {
        let sock = std::env::temp_dir().join(format!("cat_ipc_test_{}.sock", std::process::id()));
        let server = GuiIpcServer::start(sock.clone()).unwrap();

        let client_sock = sock.clone();
        let handle = std::thread::spawn(move || {
            call_gui_ipc(&client_sock, &GuiIpcRequest::GetState).unwrap()
        });

        let incoming = server.rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        assert!(matches!(incoming.request, GuiIpcRequest::GetState));
        incoming
            .reply
            .send(GuiIpcResponse::ok(json!({ "scene": "StudioExport" })))
            .unwrap();

        let resp = handle.join().unwrap();
        assert!(resp.ok);
        assert_eq!(resp.data.unwrap()["scene"], "StudioExport");
        drop(server);
        assert!(!sock.exists());
    }
}
