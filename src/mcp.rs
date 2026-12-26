use crate::ass::{escape_ffmpeg_filter_path, generate_ass_script, save_ass_file};
use crate::exporter::export_project;
use crate::ingest::{download_url, extract_keyframes, probe_video, HostToolsStatus};
use crate::inpaint::{clean_hardsubs, is_lama_installed, is_migan_installed};
use crate::ipc::{call_gui_ipc, default_ipc_socket_path, GuiIpcRequest};
use crate::llm::{
    detect_companion_mmproj, discover_local_models, find_llama_server, is_preset_installed,
    run_two_pass_translation, ModelPreset, ModelSelection, TargetLang,
};
use crate::model::{
    create_session_dir, AspectPreset, BrowserCookieChoice, CleanMethod, ContextBrief,
    EditorialProfile, ExportConfig, ExportFormat, FillMode, ImpersonateMode, OcrScriptPack,
    PalettePreset, PositionMode, ReframeConfig, RoiBox, RoiKind, StyleConfig, SubtitleEvent,
    VideoEncoderChoice, VideoInfo, VideoMetadata,
};
use crate::ocr::{are_ocr_models_installed, run_video_ocr};
use crate::subtitles::save_ocr_cache_yaml;
use anyhow::{anyhow, Context, Result};
use base64::Engine;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::Command;

const MCP_SUPPORTED_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];

/// Stateful headless studio session backing standalone `clip-auto-translate mcp`.
pub struct McpSession {
    pub session_dir: PathBuf,
    pub attach_socket: Option<PathBuf>,
    pub source_video: Option<PathBuf>,
    pub clean_video: Option<PathBuf>,
    pub video_info: VideoInfo,
    pub metadata: VideoMetadata,
    pub keyframes: Vec<PathBuf>,
    pub rois: Vec<RoiBox>,
    pub events: Vec<SubtitleEvent>,
    pub context_brief: ContextBrief,
    pub style: StyleConfig,
    pub reframe: ReframeConfig,
    pub clean_method: CleanMethod,
}

impl McpSession {
    pub fn new(attach_socket: Option<PathBuf>) -> Result<Self> {
        let session_dir = create_session_dir()?;
        Ok(Self {
            session_dir,
            attach_socket,
            source_video: None,
            clean_video: None,
            video_info: VideoInfo::default(),
            metadata: VideoMetadata::default(),
            keyframes: Vec::new(),
            rois: Vec::new(),
            events: Vec::new(),
            context_brief: ContextBrief::default(),
            style: StyleConfig::default(),
            reframe: ReframeConfig::default(),
            clean_method: CleanMethod::MiganTight,
        })
    }
}

/// Entry point for `clip-auto-translate mcp [--attach] [--socket <PATH>]`.
/// Speaks official Model Context Protocol (JSON-RPC 2.0 over newline-delimited stdio).
/// Stdout is reserved strictly for JSON-RPC frames; diagnostics go exclusively to stderr.
pub fn run_mcp_stdio_server(attach: bool, socket: Option<PathBuf>) -> Result<()> {
    let attach_socket = if attach || socket.is_some() {
        Some(socket.unwrap_or_else(default_ipc_socket_path))
    } else {
        None
    };

    let mut session = McpSession::new(attach_socket)?;
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out_lock = stdout.lock();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {}", e) }
                });
                writeln!(out_lock, "{}", err_resp)?;
                out_lock.flush()?;
                continue;
            }
        };

        if let Some(resp) = handle_jsonrpc_message(&mut session, &req) {
            writeln!(out_lock, "{}", resp)?;
            out_lock.flush()?;
        }
    }

    Ok(())
}

/// Process a single JSON-RPC 2.0 request/notification. Returns `None` for notifications.
pub fn handle_jsonrpc_message(session: &mut McpSession, req: &Value) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications (no `id`) must never receive a JSON-RPC response
    let req_id = match id {
        Some(v) if !v.is_null() => v,
        _ => return None,
    };

    let result = match method {
        "initialize" => {
            let client_ver = params
                .get("protocolVersion")
                .and_then(|v| v.as_str())
                .unwrap_or("2025-03-26");
            let chosen = if MCP_SUPPORTED_VERSIONS.contains(&client_ver) {
                client_ver
            } else {
                "2025-03-26"
            };
            Ok(json!({
                "protocolVersion": chosen,
                "capabilities": {
                    "tools": { "listChanged": false },
                    "resources": { "subscribe": false, "listChanged": false }
                },
                "serverInfo": {
                    "name": "clip-auto-translate",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "instructions": "Studio local de localização audiovisual PT-BR (yt-dlp, PP-OCR ONNX, MI-GAN/LaMa VSR, GGUF Vulkan 2-pass, libass/ffmpeg). Use ingest_clip -> detect_subtitles -> curate_subtitle_block -> clean_hardsubs -> translate_subtitles -> render_preview_frame -> export_video."
            }))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": mcp_tool_definitions() })),
        "tools/call" => {
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match call_mcp_tool(session, name, &args) {
                Ok(tool_res) => Ok(tool_res),
                Err(e) => Ok(json!({
                    "content": [{ "type": "text", "text": format!("Erro: {}", e) }],
                    "isError": true
                })),
            }
        }
        "resources/list" => Ok(json!({
            "resources": [
                {
                    "uri": "project://state",
                    "name": "Project State",
                    "description": "Estado atual do estúdio (vídeo, cena, perfil editorial, método VSR, contagem de blocos).",
                    "mimeType": "application/json"
                },
                {
                    "uri": "project://events",
                    "name": "Subtitle Blocks",
                    "description": "Lista estruturada de todos os blocos OCR/traduzidos com bboxes, CPS, orçamento de caracteres e status ativo/ignorado.",
                    "mimeType": "application/json"
                },
                {
                    "uri": "project://ass",
                    "name": "Live ASS Script",
                    "description": "Script .ASS completo gerado em tempo real com tarjas vetoriais \\p1, tipografia e posicionamento.",
                    "mimeType": "text/plain"
                },
                {
                    "uri": "project://models",
                    "name": "Installed Models & Tools",
                    "description": "Disponibilidade local de modelos PP-OCR, MI-GAN, LaMa, GGUF, llama-server, ffmpeg e yt-dlp.",
                    "mimeType": "application/json"
                }
            ]
        })),
        "resources/read" => {
            let uri = params.get("uri").and_then(|v| v.as_str()).unwrap_or("");
            read_mcp_resource(session, uri)
        }
        other => Err((-32601, format!("Method not found: {}", other))),
    };

    match result {
        Ok(val) => Some(json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": val
        })),
        Err((code, msg)) => Some(json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": { "code": code, "message": msg }
        })),
    }
}

fn read_mcp_resource(session: &McpSession, uri: &str) -> std::result::Result<Value, (i32, String)> {
    match uri {
        "project://state" => {
            let val = get_state_json(session).map_err(|e| (-32603, e.to_string()))?;
            Ok(json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": serde_json::to_string_pretty(&val).unwrap_or_default()
                }]
            }))
        }
        "project://events" => {
            let val = get_events_json(session, false, None).map_err(|e| (-32603, e.to_string()))?;
            Ok(json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": serde_json::to_string_pretty(&val).unwrap_or_default()
                }]
            }))
        }
        "project://ass" => {
            let ass_text = get_ass_text(session).map_err(|e| (-32603, e.to_string()))?;
            Ok(json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "text/plain",
                    "text": ass_text
                }]
            }))
        }
        "project://models" => {
            let val = get_models_json();
            Ok(json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": serde_json::to_string_pretty(&val).unwrap_or_default()
                }]
            }))
        }
        _ => Err((-32602, format!("Resource URI desconhecida: {}", uri))),
    }
}

fn text_result(val: Value) -> Value {
    json!({
        "content": [{
            "type": "text",
            "text": serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string())
        }]
    })
}

fn get_models_json() -> Value {
    let tools = HostToolsStatus::detect();
    let presets: Vec<Value> = ModelPreset::ALL
        .iter()
        .map(|&p| {
            json!({
                "id": match p {
                    ModelPreset::Qwen35_4B => "qwen35-4b",
                    ModelPreset::Gemma4_E2B => "gemma4-e2b",
                    ModelPreset::Gemma4_E4B => "gemma4-e4b",
                    ModelPreset::Qwen35_2B => "qwen35-2b",
                },
                "label": p.detail_label(),
                "installed": is_preset_installed(p),
            })
        })
        .collect();
    json!({
        "host_tools": {
            "ffmpeg": tools.ffmpeg,
            "ffprobe": tools.ffprobe,
            "yt_dlp": tools.yt_dlp,
        },
        "onnx": {
            "pp_ocr_latin": are_ocr_models_installed(OcrScriptPack::Latin),
            "pp_ocr_cjk": are_ocr_models_installed(OcrScriptPack::CjkMultilingual),
            "migan_28mb": is_migan_installed(),
            "lama_208mb": is_lama_installed(),
        },
        "llm": {
            "llama_server": find_llama_server(),
            "presets": presets,
            "discovered_local_ggufs": discover_local_models(),
        }
    })
}

fn get_state_json(session: &McpSession) -> Result<Value> {
    if let Some(ref sock) = session.attach_socket {
        let resp = call_gui_ipc(sock, &GuiIpcRequest::GetState)?;
        if !resp.ok {
            return Err(anyhow!(resp.error.unwrap_or_else(|| "Erro IPC".into())));
        }
        return Ok(resp.data.unwrap_or(Value::Null));
    }
    Ok(json!({
        "mode": "standalone_headless",
        "session_dir": session.session_dir,
        "source_video": session.source_video,
        "clean_video": session.clean_video,
        "video_info": session.video_info,
        "metadata": session.metadata,
        "keyframes_count": session.keyframes.len(),
        "rois_count": session.rois.len(),
        "editorial_profile": format!("{:?}", session.style.editorial_profile),
        "clean_method": format!("{:?}", session.clean_method),
        "replace_original_box_bg": session.style.replace_original_box_bg,
        "context_brief": session.context_brief.editable_summary,
        "events_total": session.events.len(),
        "events_enabled": session.events.iter().filter(|e| e.enabled).count(),
    }))
}

fn get_events_json(session: &McpSession, enabled_only: bool, at_ms: Option<u64>) -> Result<Value> {
    if let Some(ref sock) = session.attach_socket {
        let resp = call_gui_ipc(sock, &GuiIpcRequest::GetEvents { enabled_only, at_ms })?;
        if !resp.ok {
            return Err(anyhow!(resp.error.unwrap_or_else(|| "Erro IPC".into())));
        }
        return Ok(resp.data.unwrap_or(Value::Null));
    }
    let vw = session.video_info.width.max(480);
    let prof = session.style.editorial_profile;
    let list: Vec<Value> = session
        .events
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
    Ok(json!({ "events": list }))
}

fn get_ass_text(session: &McpSession) -> Result<String> {
    if let Some(ref sock) = session.attach_socket {
        let resp = call_gui_ipc(sock, &GuiIpcRequest::GetAssScript)?;
        if !resp.ok {
            return Err(anyhow!(resp.error.unwrap_or_else(|| "Erro IPC".into())));
        }
        return Ok(resp
            .data
            .and_then(|d| d.get("ass").and_then(|v| v.as_str()).map(|s| s.to_string()))
            .unwrap_or_default());
    }
    Ok(generate_ass_script(
        &session.events,
        session.video_info.width.max(320),
        session.video_info.height.max(240),
        &session.style,
        &session.reframe,
        session.clean_method,
    ))
}

fn call_mcp_tool(session: &mut McpSession, name: &str, args: &Value) -> Result<Value> {
    match name {
        "get_project_state" => Ok(text_result(get_state_json(session)?)),
        "list_models" => Ok(text_result(get_models_json())),
        "list_subtitle_blocks" => {
            let enabled_only = args
                .get("enabled_only")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let at_ms = args.get("at_ms").and_then(|v| v.as_u64());
            Ok(text_result(get_events_json(session, enabled_only, at_ms)?))
        }
        "get_ass_script" => {
            let ass = get_ass_text(session)?;
            Ok(json!({ "content": [{ "type": "text", "text": ass }] }))
        }
        "ingest_clip" => {
            if let Some(ref sock) = session.attach_socket {
                let url = args.get("url").and_then(|v| v.as_str()).map(|s| s.to_string());
                let cookies = args.get("cookies").and_then(|v| v.as_str()).map(|s| s.to_string());
                let impersonate = args
                    .get("impersonate")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                let _ = call_gui_ipc(
                    sock,
                    &GuiIpcRequest::GuiControl {
                        scene: Some("ingest".into()),
                        seek_ms: None,
                        url,
                        cookies,
                        impersonate,
                        clean_method: None,
                        show_clean_video: None,
                        preview_ass_1to1: None,
                        show_bboxes: None,
                        show_safe_zone_guide: None,
                        left_tab: None,
                        right_tab: None,
                    },
                )?;
                let r = call_gui_ipc(
                    sock,
                    &GuiIpcRequest::TriggerAction {
                        action: "download".into(),
                        out_path: None,
                    },
                )?;
                return Ok(text_result(r.data.unwrap_or_else(|| json!({ "ok": r.ok }))));
            }

            if let Some(vp) = args.get("video_path").and_then(|v| v.as_str()) {
                let p = PathBuf::from(vp);
                let info = probe_video(&p)?;
                let kfs = extract_keyframes(
                    &p,
                    info.duration_sec,
                    4,
                    &session.session_dir.join("keyframes"),
                )
                .unwrap_or_default();
                session.source_video = Some(p.clone());
                session.clean_video = None;
                session.video_info = info.clone();
                session.keyframes = kfs;
                session.style.font_size =
                    StyleConfig::base_font_size_for_video(info.width, info.height);
                session.style.margin_h = (info.width as f32 * 0.06).round() as u32;
                return Ok(text_result(json!({
                    "video_path": p,
                    "video_info": info,
                    "keyframes": session.keyframes.len(),
                })));
            }

            let url = args
                .get("url")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Informe `url` ou `video_path`."))?;
            let cookies = match args
                .get("cookies")
                .and_then(|v| v.as_str())
                .unwrap_or("firefox")
                .to_ascii_lowercase()
                .as_str()
            {
                "none" => BrowserCookieChoice::None,
                "chrome" => BrowserCookieChoice::Chrome,
                "chromium" => BrowserCookieChoice::Chromium,
                "brave" => BrowserCookieChoice::Brave,
                "edge" => BrowserCookieChoice::Edge,
                "opera" => BrowserCookieChoice::Opera,
                "vivaldi" => BrowserCookieChoice::Vivaldi,
                _ => BrowserCookieChoice::Firefox,
            };
            let impersonate = match args
                .get("impersonate")
                .and_then(|v| v.as_str())
                .unwrap_or("auto")
                .to_ascii_lowercase()
                .as_str()
            {
                "chrome" => ImpersonateMode::Chrome,
                "off" => ImpersonateMode::Off,
                _ => ImpersonateMode::Auto,
            };
            let soft_subs = args
                .get("soft_subs")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);

            let out_dir = session.session_dir.join("ingest");
            let dl = download_url(url, cookies, impersonate, soft_subs, &out_dir, &[], None, None)?;
            let info = probe_video(&dl.video_path)?;
            let kfs = extract_keyframes(
                &dl.video_path,
                info.duration_sec,
                4,
                &session.session_dir.join("keyframes"),
            )
            .unwrap_or_default();

            session.source_video = Some(dl.video_path.clone());
            session.clean_video = None;
            session.video_info = info.clone();
            session.metadata = dl.metadata.clone();
            session.keyframes = kfs;
            session.style.font_size =
                StyleConfig::base_font_size_for_video(info.width, info.height);
            session.style.margin_h = (info.width as f32 * 0.06).round() as u32;

            Ok(text_result(json!({
                "video_path": dl.video_path,
                "video_info": info,
                "title": dl.metadata.title,
                "uploader": dl.metadata.uploader,
                "keyframes": session.keyframes.len(),
                "soft_sub_path": dl.soft_sub_path,
            })))
        }
        "detect_subtitles" => {
            if let Some(ref sock) = session.attach_socket {
                let r = call_gui_ipc(
                    sock,
                    &GuiIpcRequest::TriggerAction {
                        action: "ocr".into(),
                        out_path: None,
                    },
                )?;
                return Ok(text_result(r.data.unwrap_or_else(|| json!({ "ok": r.ok }))));
            }
            let vp = session
                .source_video
                .clone()
                .ok_or_else(|| anyhow!("Chame `ingest_clip` antes de `detect_subtitles`."))?;
            let script = match args
                .get("script")
                .and_then(|v| v.as_str())
                .unwrap_or("latin")
                .to_ascii_lowercase()
                .as_str()
            {
                "cjk" | "cjk_multilingual" => OcrScriptPack::CjkMultilingual,
                _ => OcrScriptPack::Latin,
            };
            let fps = args
                .get("fps")
                .and_then(|v| v.as_f64())
                .unwrap_or(2.0) as f32;

            let events = run_video_ocr(&vp, &session.video_info, script, fps, &session.rois, None, None)?;
            let cache_p = session.session_dir.join("ocr_cache.yml");
            let _ = save_ocr_cache_yaml(&cache_p, &session.video_info, &events);
            session.events = events;
            Ok(text_result(json!({
                "detected_count": session.events.len(),
                "cache_path": cache_p,
                "events": get_events_json(session, false, None)?["events"],
            })))
        }
        "curate_subtitle_block" => {
            let id = args
                .get("id")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow!("Parâmetro `id` obrigatório."))? as usize;
            let enabled = args.get("enabled").and_then(|v| v.as_bool());
            let raw_text = args.get("raw_text").and_then(|v| v.as_str()).map(|s| s.to_string());
            let translated_text = args
                .get("translated_text")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let start_ms = args.get("start_ms").and_then(|v| v.as_u64());
            let end_ms = args.get("end_ms").and_then(|v| v.as_u64());
            let font_scale = args.get("font_scale").and_then(|v| v.as_f64()).map(|v| v as f32);
            let offset_x_px = args.get("offset_x_px").and_then(|v| v.as_i64()).map(|v| v as i32);
            let offset_y_px = args.get("offset_y_px").and_then(|v| v.as_i64()).map(|v| v as i32);
            let ass_override = args
                .get("ass_override")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());

            if let Some(ref sock) = session.attach_socket {
                let r = call_gui_ipc(
                    sock,
                    &GuiIpcRequest::CurateBlock {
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
                    },
                )?;
                if !r.ok {
                    return Err(anyhow!(r.error.unwrap_or_else(|| "Erro IPC".into())));
                }
                return Ok(text_result(r.data.unwrap_or(Value::Null)));
            }

            let ev = session
                .events
                .iter_mut()
                .find(|e| e.id == id)
                .ok_or_else(|| anyhow!("Bloco #{} não encontrado.", id))?;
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
            Ok(text_result(json!({ "updated": ev })))
        }
        "manage_rois" => {
            let action = args
                .get("action")
                .and_then(|v| v.as_str())
                .unwrap_or("add");
            let clear = action.eq_ignore_ascii_case("clear");
            let add = if !clear {
                let kind = if args
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("include")
                    .eq_ignore_ascii_case("exclude")
                {
                    RoiKind::Exclude
                } else {
                    RoiKind::Include
                };
                let x0 = args.get("x0").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let y0 = args.get("y0").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let x1 = args.get("x1").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                let y1 = args.get("y1").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                Some(RoiBox::normalized(kind, x0, y0, x1, y1))
            } else {
                None
            };
            if let Some(ref sock) = session.attach_socket {
                let r = call_gui_ipc(sock, &GuiIpcRequest::ManageRois { clear, add })?;
                return Ok(text_result(r.data.unwrap_or(Value::Null)));
            }
            if clear {
                session.rois.clear();
            }
            if let Some(r) = add {
                session.rois.push(r);
            }
            Ok(text_result(json!({ "rois_count": session.rois.len() })))
        }
        "clean_hardsubs" => {
            if let Some(ref sock) = session.attach_socket {
                if let Some(m) = args.get("method").and_then(|v| v.as_str()) {
                    let _ = call_gui_ipc(
                        sock,
                        &GuiIpcRequest::GuiControl {
                            scene: None,
                            seek_ms: None,
                            url: None,
                            cookies: None,
                            impersonate: None,
                            clean_method: Some(m.to_string()),
                            show_clean_video: None,
                            preview_ass_1to1: None,
                            show_bboxes: None,
                            show_safe_zone_guide: None,
                            left_tab: None,
                            right_tab: None,
                        },
                    );
                }
                let r = call_gui_ipc(
                    sock,
                    &GuiIpcRequest::TriggerAction {
                        action: "clean".into(),
                        out_path: None,
                    },
                )?;
                return Ok(text_result(r.data.unwrap_or(Value::Null)));
            }
            let vp = session
                .source_video
                .clone()
                .ok_or_else(|| anyhow!("Nenhum vídeo carregado."))?;
            let method = match args
                .get("method")
                .and_then(|v| v.as_str())
                .unwrap_or("migan_tight")
                .to_ascii_lowercase()
                .as_str()
            {
                "temporal_lama" | "lama" => CleanMethod::TemporalLama,
                "lama_per_frame" => CleanMethod::LamaPerFrame,
                "patch_match" | "patchmatch" => CleanMethod::PatchMatch,
                "ass_backdrop" | "backdrop" => CleanMethod::AssBackdrop,
                _ => CleanMethod::MiganTight,
            };
            let dilation = args
                .get("dilation_px")
                .and_then(|v| v.as_u64())
                .unwrap_or(8) as u32;
            let replace_box = args
                .get("replace_original_box_bg")
                .and_then(|v| v.as_bool())
                .unwrap_or(session.style.replace_original_box_bg);
            session.clean_method = method;
            session.style.replace_original_box_bg = replace_box;
            let out_clean = session.session_dir.join("clean.mp4");
            let cleaned = clean_hardsubs(
                &vp,
                &out_clean,
                &session.video_info,
                &session.events,
                method,
                dilation,
                replace_box,
                None,
                None,
            )?;
            session.clean_video = Some(cleaned.clone());
            Ok(text_result(json!({
                "clean_video": cleaned,
                "method": format!("{:?}", method),
                "replace_original_box_bg": replace_box,
            })))
        }
        "translate_subtitles" => {
            if let Some(ref sock) = session.attach_socket {
                let r = call_gui_ipc(
                    sock,
                    &GuiIpcRequest::TriggerAction {
                        action: "translate".into(),
                        out_path: None,
                    },
                )?;
                return Ok(text_result(r.data.unwrap_or(Value::Null)));
            }
            let lang = match args
                .get("lang")
                .and_then(|v| v.as_str())
                .unwrap_or("pt-br")
                .to_ascii_lowercase()
                .as_str()
            {
                "en" => TargetLang::En,
                "es" => TargetLang::Es,
                _ => TargetLang::PtBr,
            };
            let profile = args
                .get("editorial_profile")
                .and_then(|v| v.as_str())
                .and_then(EditorialProfile::from_str_loose)
                .unwrap_or(session.style.editorial_profile);
            session.style.editorial_profile = profile;

            let selection = if let Some(gp) = args.get("gguf_path").and_then(|v| v.as_str()) {
                let p = PathBuf::from(gp);
                let mm = args
                    .get("mmproj_path")
                    .and_then(|v| v.as_str())
                    .map(PathBuf::from)
                    .or_else(|| detect_companion_mmproj(&p));
                ModelSelection::CustomLocal {
                    gguf_path: p,
                    mmproj_path: mm,
                }
            } else {
                let preset = match args
                    .get("model_preset")
                    .and_then(|v| v.as_str())
                    .unwrap_or("qwen35-4b")
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "gemma4-e2b" => ModelPreset::Gemma4_E2B,
                    "gemma4-e4b" => ModelPreset::Gemma4_E4B,
                    "qwen35-2b" => ModelPreset::Qwen35_2B,
                    _ => ModelPreset::Qwen35_4B,
                };
                ModelSelection::Preset(preset)
            };

            let existing_brief = args
                .get("context_brief_override")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(|s| ContextBrief {
                    editable_summary: s.to_string(),
                    ..Default::default()
                });
            let temp = args
                .get("temperature")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.25) as f32;

            let (brief, translations, secs) = run_two_pass_translation(
                &session.events,
                &session.metadata,
                session.video_info.width.max(480),
                &session.keyframes,
                existing_brief.as_ref(),
                &selection,
                lang,
                profile,
                temp,
                None,
                None,
            )?;
            for (id, txt) in &translations {
                if let Some(ev) = session.events.iter_mut().find(|e| e.id == *id) {
                    ev.translated_text = txt.clone();
                }
            }
            session.context_brief = brief.clone();
            Ok(text_result(json!({
                "elapsed_sec": (secs * 10.0).round() / 10.0,
                "editorial_profile": format!("{:?}", profile),
                "context_brief": brief.editable_summary,
                "translated_count": translations.len(),
                "events": get_events_json(session, true, None)?["events"],
            })))
        }
        "configure_style" => {
            let editorial_profile = args
                .get("editorial_profile")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let palette = args.get("palette").and_then(|v| v.as_str()).map(|s| s.to_string());
            let font_family = args
                .get("font_family")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let font_size = args.get("font_size").and_then(|v| v.as_f64()).map(|v| v as f32);
            let position_mode = args
                .get("position_mode")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let auto_scale_from_bbox = args.get("auto_scale_from_bbox").and_then(|v| v.as_bool());
            let match_original_typography = args
                .get("match_original_typography")
                .and_then(|v| v.as_bool());
            let replace_original_box_bg = args
                .get("replace_original_box_bg")
                .and_then(|v| v.as_bool());
            let vector_backdrop = args.get("vector_backdrop").and_then(|v| v.as_bool());
            let fade_in_ms = args.get("fade_in_ms").and_then(|v| v.as_u64()).map(|v| v as u32);
            let fade_out_ms = args.get("fade_out_ms").and_then(|v| v.as_u64()).map(|v| v as u32);
            let reframe_aspect = args
                .get("reframe_aspect")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let reframe_fill = args
                .get("reframe_fill")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());

            if let Some(ref sock) = session.attach_socket {
                let r = call_gui_ipc(
                    sock,
                    &GuiIpcRequest::ConfigureStyle {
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
                    },
                )?;
                return Ok(text_result(r.data.unwrap_or(Value::Null)));
            }

            if let Some(ref p) = editorial_profile {
                if let Some(ep) = EditorialProfile::from_str_loose(p) {
                    session.style.editorial_profile = ep;
                }
            }
            if let Some(ref pal) = palette {
                match pal.to_ascii_lowercase().as_str() {
                    "cinema_amber" | "cinemaamber" => PalettePreset::CinemaAmber.apply_to(&mut session.style),
                    "clean_white" | "cleanwhite" => PalettePreset::CleanWhite.apply_to(&mut session.style),
                    "broadcast_box" | "broadcastbox" => PalettePreset::BroadcastBox.apply_to(&mut session.style),
                    "neon_cyan" | "neoncyan" => PalettePreset::NeonCyan.apply_to(&mut session.style),
                    "editorial_warm" | "editorialwarm" => PalettePreset::EditorialWarm.apply_to(&mut session.style),
                    "high_contrast_yellow" | "highcontrastyellow" => {
                        PalettePreset::HighContrastYellow.apply_to(&mut session.style)
                    }
                    _ => {}
                }
            }
            if let Some(ff) = font_family {
                session.style.font_family = ff;
            }
            if let Some(fs) = font_size {
                session.style.font_size = fs.clamp(16.0, 110.0);
            }
            if let Some(ref pm) = position_mode {
                session.style.position_mode = match pm.to_ascii_lowercase().as_str() {
                    "global" | "global_aligned" => PositionMode::GlobalAligned,
                    _ => PositionMode::FollowOriginalBBox,
                };
            }
            if let Some(v) = auto_scale_from_bbox {
                session.style.auto_scale_from_bbox = v;
            }
            if let Some(v) = match_original_typography {
                session.style.match_original_typography = v;
            }
            if let Some(v) = replace_original_box_bg {
                session.style.replace_original_box_bg = v;
            }
            if let Some(v) = vector_backdrop {
                session.style.ass_fx.vector_backdrop = v;
            }
            if let Some(v) = fade_in_ms {
                session.style.ass_fx.fade_in_ms = v.min(1000);
            }
            if let Some(v) = fade_out_ms {
                session.style.ass_fx.fade_out_ms = v.min(1000);
            }
            if let Some(ref asp) = reframe_aspect {
                session.reframe.aspect = match asp.to_ascii_lowercase().as_str() {
                    "9:16" | "portrait" => AspectPreset::Portrait9x16,
                    "1:1" | "square" => AspectPreset::Square1x1,
                    "16:9" | "landscape" => AspectPreset::Landscape16x9,
                    _ => AspectPreset::Original,
                };
            }
            if let Some(ref fm) = reframe_fill {
                session.reframe.fill_mode = match fm.to_ascii_lowercase().as_str() {
                    "blur" | "blur_fill" => FillMode::BlurFill,
                    "solid" | "solid_color" => FillMode::SolidColor,
                    _ => FillMode::Crop,
                };
            }
            Ok(text_result(json!({
                "editorial_profile": format!("{:?}", session.style.editorial_profile),
                "font_family": session.style.font_family,
                "font_size": session.style.font_size,
                "replace_original_box_bg": session.style.replace_original_box_bg,
            })))
        }
        "render_preview_frame" => {
            let timestamp_ms = args
                .get("timestamp_ms")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow!("Parâmetro `timestamp_ms` obrigatório."))?;
            let mode = args
                .get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("final")
                .to_string();
            let max_width = args.get("max_width").and_then(|v| v.as_u64()).map(|v| v as u32);
            let save_path = args
                .get("save_path")
                .and_then(|v| v.as_str())
                .map(PathBuf::from);

            if let Some(ref sock) = session.attach_socket {
                let r = call_gui_ipc(
                    sock,
                    &GuiIpcRequest::RenderFramePng {
                        timestamp_ms,
                        mode: mode.clone(),
                        max_width,
                        save_path,
                    },
                )?;
                if !r.ok {
                    return Err(anyhow!(r.error.unwrap_or_else(|| "Erro IPC".into())));
                }
                let data = r.data.unwrap_or(Value::Null);
                let b64 = data
                    .get("base64")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let bytes_len = data.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
                return Ok(json!({
                    "content": [
                        {
                            "type": "text",
                            "text": format!("Frame {} renderizado em {}ms ({} bytes PNG).", mode, timestamp_ms, bytes_len)
                        },
                        {
                            "type": "image",
                            "data": b64,
                            "mimeType": "image/png"
                        }
                    ]
                }));
            }

            let base_video = match mode.to_ascii_lowercase().as_str() {
                "original" => session.source_video.clone(),
                "clean" => session.clean_video.clone().or_else(|| session.source_video.clone()),
                _ => session.clean_video.clone().or_else(|| session.source_video.clone()),
            };
            let vid = base_video.ok_or_else(|| anyhow!("Nenhum vídeo carregado na sessão."))?;
            let tmp_png = session
                .session_dir
                .join(format!("mcp_frame_{}_{}.png", mode, timestamp_ms));

            let sec = format!("{:.3}", timestamp_ms as f64 / 1000.0);
            let mut vf_parts: Vec<String> = Vec::new();
            if mode.eq_ignore_ascii_case("final") {
                let ass_p = session.session_dir.join("mcp_preview.ass");
                save_ass_file(
                    &ass_p,
                    &session.events,
                    session.video_info.width.max(320),
                    session.video_info.height.max(240),
                    &session.style,
                    &session.reframe,
                    session.clean_method,
                )?;
                // Shift PTS back to original timeline timestamp so libass renders the exact cue at `timestamp_ms`
                vf_parts.push(format!("setpts=PTS+{}/TB", sec));
                vf_parts.push(format!("ass='{}'", escape_ffmpeg_filter_path(&ass_p)));
            }
            if let Some(mw) = max_width {
                if mw >= 160 && mw < session.video_info.width {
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
            let st = cmd.status().context("Falha ao executar ffmpeg para render_preview_frame")?;
            if !st.success() {
                return Err(anyhow!("ffmpeg falhou ao renderizar quadro em {}ms", timestamp_ms));
            }
            let bytes = std::fs::read(&tmp_png)?;
            if let Some(ref sp) = save_path {
                if let Some(parent) = sp.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                std::fs::write(sp, &bytes)?;
            }
            let _ = std::fs::remove_file(&tmp_png);
            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            Ok(json!({
                "content": [
                    {
                        "type": "text",
                        "text": format!("Frame '{}' renderizado em {}ms ({} bytes PNG).", mode, timestamp_ms, bytes.len())
                    },
                    {
                        "type": "image",
                        "data": b64,
                        "mimeType": "image/png"
                    }
                ]
            }))
        }
        "export_video" => {
            let out_path = PathBuf::from(
                args.get("out_path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("Parâmetro `out_path` obrigatório."))?,
            );
            if let Some(ref sock) = session.attach_socket {
                let r = call_gui_ipc(
                    sock,
                    &GuiIpcRequest::TriggerAction {
                        action: "export".into(),
                        out_path: Some(out_path),
                    },
                )?;
                return Ok(text_result(r.data.unwrap_or(Value::Null)));
            }
            let vid = session
                .clean_video
                .clone()
                .or_else(|| session.source_video.clone())
                .ok_or_else(|| anyhow!("Nenhum vídeo carregado."))?;
            let format = match args
                .get("format")
                .and_then(|v| v.as_str())
                .unwrap_or("mp4-h264")
                .to_ascii_lowercase()
                .as_str()
            {
                "mp4-h265" => ExportFormat::Mp4H265,
                "webm-vp9" => ExportFormat::WebmVp9,
                "soft-sub-mkv" => ExportFormat::SoftSubMkv,
                "ass-only" => ExportFormat::AssOnly,
                "srt-only" => ExportFormat::SrtOnly,
                _ => ExportFormat::Mp4H264,
            };
            let crf = args.get("crf").and_then(|v| v.as_u64()).unwrap_or(19) as u32;
            let encoder = match args
                .get("encoder")
                .and_then(|v| v.as_str())
                .unwrap_or("cpu")
                .to_ascii_lowercase()
                .as_str()
            {
                "nvenc" => VideoEncoderChoice::Nvenc,
                "vaapi" => VideoEncoderChoice::Vaapi,
                _ => VideoEncoderChoice::CpuX264,
            };
            let include_audio = args
                .get("include_audio")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let cfg = ExportConfig {
                format,
                crf,
                encoder,
                include_audio,
                audio_track: if include_audio {
                    crate::model::ExportAudioTrack::Original
                } else {
                    crate::model::ExportAudioTrack::Mute
                },
            };
            export_project(
                &vid,
                &out_path,
                &session.video_info,
                &session.events,
                &session.style,
                &session.reframe,
                session.clean_method,
                &cfg,
                None,
                None,
                None,
            )?;
            let sz = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
            Ok(text_result(json!({
                "out_path": out_path,
                "bytes": sz,
                "format": format!("{:?}", format),
            })))
        }
        "gui_control" => {
            let sock = session
                .attach_socket
                .as_ref()
                .ok_or_else(|| anyhow!("`gui_control` requer iniciar o servidor com `--attach`."))?;
            let r = call_gui_ipc(
                sock,
                &GuiIpcRequest::GuiControl {
                    scene: args.get("scene").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    seek_ms: args.get("seek_ms").and_then(|v| v.as_u64()),
                    url: args.get("url").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    cookies: args.get("cookies").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    impersonate: args.get("impersonate").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    clean_method: args.get("clean_method").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    show_clean_video: args.get("show_clean_video").and_then(|v| v.as_bool()),
                    preview_ass_1to1: args.get("preview_ass_1to1").and_then(|v| v.as_bool()),
                    show_bboxes: args.get("show_bboxes").and_then(|v| v.as_bool()),
                    show_safe_zone_guide: args.get("show_safe_zone_guide").and_then(|v| v.as_bool()),
                    left_tab: args.get("left_tab").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    right_tab: args.get("right_tab").and_then(|v| v.as_str()).map(|s| s.to_string()),
                },
            )?;
            if !r.ok {
                return Err(anyhow!(r.error.unwrap_or_else(|| "Erro IPC".into())));
            }
            Ok(text_result(r.data.unwrap_or(Value::Null)))
        }
        other => Err(anyhow!("Tool desconhecida: {}", other)),
    }
}

fn mcp_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "get_project_state",
            "description": "Retorna o estado atual da sessão ou janela GUI (vídeo carregado, cena, perfil editorial, blocos ativos e status VRAM).",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        }),
        json!({
            "name": "ingest_clip",
            "description": "Baixa um clipe web via yt-dlp (`url`) ou abre um arquivo de vídeo local (`video_path`), extrai metadados e keyframes proporcionais.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "url": { "type": "string", "description": "URL compatível com yt-dlp (Reddit, TikTok, YouTube, Instagram, X, etc.)." },
                    "video_path": { "type": "string", "description": "Caminho de vídeo local (alternativa a `url`)." },
                    "cookies": { "type": "string", "enum": ["none", "firefox", "chrome", "chromium", "brave", "edge", "opera", "vivaldi"] },
                    "impersonate": { "type": "string", "enum": ["auto", "chrome", "off"] },
                    "soft_subs": { "type": "boolean", "description": "Se true, tenta baixar legendas humanas soft-sub da plataforma." }
                }
            }
        }),
        json!({
            "name": "detect_subtitles",
            "description": "Executa detecção multi-bloco PP-OCR ONNX sobre o vídeo carregado e retorna os blocos com bbox_px, line_bboxes_px, cor e tamanho estimado.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "script": { "type": "string", "enum": ["latin", "cjk"] },
                    "fps": { "type": "number", "description": "Taxa de amostragem de quadros por segundo (padrão 2.0)." }
                }
            }
        }),
        json!({
            "name": "list_subtitle_blocks",
            "description": "Lista os blocos de legenda detectados/traduzidos com CPS, orçamento de caracteres, escala e offsets.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "enabled_only": { "type": "boolean" },
                    "at_ms": { "type": "integer", "description": "Filtra blocos ativos neste timestamp em milissegundos." }
                }
            }
        }),
        json!({
            "name": "curate_subtitle_block",
            "description": "Curadoria editorial de um bloco específico por `id`: ativar/ignorar (ex.: descartar estampa de camiseta), editar texto/tempo, escala da fonte ou deslocamento X/Y.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "integer" },
                    "enabled": { "type": "boolean" },
                    "raw_text": { "type": "string" },
                    "translated_text": { "type": "string" },
                    "start_ms": { "type": "integer" },
                    "end_ms": { "type": "integer" },
                    "font_scale": { "type": "number", "minimum": 0.5, "maximum": 2.0 },
                    "offset_x_px": { "type": "integer" },
                    "offset_y_px": { "type": "integer" },
                    "ass_override": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "manage_rois",
            "description": "Adiciona ou limpa regiões normalizadas [0..1] de inclusão ou exclusão para o OCR.",
            "inputSchema": {
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["add", "clear"] },
                    "kind": { "type": "string", "enum": ["include", "exclude"] },
                    "x0": { "type": "number" },
                    "y0": { "type": "number" },
                    "x1": { "type": "number" },
                    "y1": { "type": "number" }
                }
            }
        }),
        json!({
            "name": "clean_hardsubs",
            "description": "Remove hardsubs dos blocos ativos usando MI-GAN ONNX (28MB, máscara justa + remoção de tarja guiada por cor), LaMa, PatchMatch CPU ou Backdrop ASS; libera 100% da VRAM.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "method": { "type": "string", "enum": ["migan_tight", "temporal_lama", "lama_per_frame", "patch_match", "ass_backdrop"] },
                    "dilation_px": { "type": "integer" },
                    "replace_original_box_bg": { "type": "boolean", "description": "Se true, apaga a tarja/pílula sólida original (poupando mãos/pele) para desenhar uma nova tarja PT-BR sob medida." }
                }
            }
        }),
        json!({
            "name": "translate_subtitles",
            "description": "Executa localização contextual em 2 passes via GGUF Vulkan efêmero (Qwen3.5/Gemma4) respeitando o perfil editorial (`short_form_mobile`, `faithful_mirror`, `classic_cinema`) e libera 100% da VRAM.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "lang": { "type": "string", "enum": ["pt-br", "en", "es"] },
                    "editorial_profile": { "type": "string", "enum": ["short_form_mobile", "faithful_mirror", "classic_cinema"] },
                    "model_preset": { "type": "string", "enum": ["qwen35-4b", "gemma4-e2b", "gemma4-e4b", "qwen35-2b"] },
                    "gguf_path": { "type": "string" },
                    "mmproj_path": { "type": "string" },
                    "context_brief_override": { "type": "string" },
                    "temperature": { "type": "number" }
                }
            }
        }),
        json!({
            "name": "configure_style",
            "description": "Ajusta perfil editorial, paleta, fonte, posicionamento, substituição de tarja PT-BR, transições ASS e enquadramento (9:16, 1:1, 16:9).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "editorial_profile": { "type": "string", "enum": ["short_form_mobile", "faithful_mirror", "classic_cinema"] },
                    "palette": { "type": "string", "enum": ["cinema_amber", "clean_white", "broadcast_box", "neon_cyan", "editorial_warm", "high_contrast_yellow"] },
                    "font_family": { "type": "string" },
                    "font_size": { "type": "number" },
                    "position_mode": { "type": "string", "enum": ["follow_original_bbox", "global_aligned"] },
                    "auto_scale_from_bbox": { "type": "boolean" },
                    "match_original_typography": { "type": "boolean" },
                    "replace_original_box_bg": { "type": "boolean" },
                    "vector_backdrop": { "type": "boolean" },
                    "fade_in_ms": { "type": "integer" },
                    "fade_out_ms": { "type": "integer" },
                    "reframe_aspect": { "type": "string", "enum": ["original", "9:16", "1:1", "16:9"] },
                    "reframe_fill": { "type": "string", "enum": ["crop", "blur_fill", "solid"] }
                }
            }
        }),
        json!({
            "name": "render_preview_frame",
            "description": "Renderiza um quadro exato (1:1 via ffmpeg + libass ou vídeo limpo/original) em `timestamp_ms` e retorna a imagem PNG diretamente como bloco MCP `image/png` para inspeção visual.",
            "inputSchema": {
                "type": "object",
                "required": ["timestamp_ms"],
                "properties": {
                    "timestamp_ms": { "type": "integer" },
                    "mode": { "type": "string", "enum": ["final", "clean", "original"] },
                    "max_width": { "type": "integer" },
                    "save_path": { "type": "string", "description": "Opcional: também salva o PNG neste caminho em disco." }
                }
            }
        }),
        json!({
            "name": "get_ass_script",
            "description": "Retorna o script .ASS completo gerado para os blocos ativos e configuração atual.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        }),
        json!({
            "name": "export_video",
            "description": "Exporta o vídeo localizado final (MP4 H.264/H.265, WebM, MKV Soft-Sub ou .ASS/.SRT) via ffmpeg.",
            "inputSchema": {
                "type": "object",
                "required": ["out_path"],
                "properties": {
                    "out_path": { "type": "string" },
                    "format": { "type": "string", "enum": ["mp4-h264", "mp4-h265", "webm-vp9", "soft-sub-mkv", "ass-only", "srt-only"] },
                    "crf": { "type": "integer" },
                    "encoder": { "type": "string", "enum": ["cpu", "nvenc", "vaapi"] },
                    "include_audio": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "list_models",
            "description": "Lista ferramentas do sistema (ffmpeg, yt-dlp) e modelos ONNX/GGUF instalados localmente.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        }),
        json!({
            "name": "gui_control",
            "description": "Controla a janela GPUI ao vivo (requer `--attach`): troca cena, posiciona cursor de tempo, alterna overlays e abre painéis.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": { "type": "string", "enum": ["ingest", "detect", "translate", "studio"] },
                    "seek_ms": { "type": "integer" },
                    "show_clean_video": { "type": "boolean" },
                    "preview_ass_1to1": { "type": "boolean" },
                    "show_bboxes": { "type": "boolean" },
                    "show_safe_zone_guide": { "type": "boolean" },
                    "left_tab": { "type": "string", "enum": ["none", "subtitles", "export"] },
                    "right_tab": { "type": "string", "enum": ["none", "style", "ass_fx"] }
                }
            }
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mcp_jsonrpc_handshake_tools_and_resources() {
        let mut session = McpSession::new(None).unwrap();

        // 1. Initialize handshake
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26", "clientInfo": { "name": "test", "version": "1.0" } }
        });
        let init_resp = handle_jsonrpc_message(&mut session, &init_req).unwrap();
        assert_eq!(init_resp["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(init_resp["result"]["serverInfo"]["name"], "clip-auto-translate");

        // 2. Notification must produce None
        let notif = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
        assert!(handle_jsonrpc_message(&mut session, &notif).is_none());

        // 3. tools/list
        let tools_resp = handle_jsonrpc_message(
            &mut session,
            &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        )
        .unwrap();
        let tools = tools_resp["result"]["tools"].as_array().unwrap();
        assert!(tools.len() >= 14);

        // 4. resources/list & resources/read
        let res_list = handle_jsonrpc_message(
            &mut session,
            &json!({ "jsonrpc": "2.0", "id": 3, "method": "resources/list" }),
        )
        .unwrap();
        assert_eq!(res_list["result"]["resources"].as_array().unwrap().len(), 4);

        let res_read = handle_jsonrpc_message(
            &mut session,
            &json!({ "jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": { "uri": "project://models" } }),
        )
        .unwrap();
        assert!(res_read["result"]["contents"][0]["text"]
            .as_str()
            .unwrap()
            .contains("migan_28mb"));

        // 5. Seed an event, curate via tools/call, and verify ASS output
        session.video_info = VideoInfo {
            width: 480,
            height: 854,
            fps: 30.0,
            duration_sec: 10.0,
            has_audio: true,
            codec_name: "h264".into(),
        };
        session.style.font_size = StyleConfig::base_font_size_for_video(480, 854);
        session.style.margin_h = (480.0 * 0.06_f32).round() as u32;
        session.events.push(SubtitleEvent {
            id: 1,
            start_ms: 0,
            end_ms: 3000,
            raw_text: "19 year olds in\n2025".into(),
            translated_text: "Aos 19 anos em\n2025".into(),
            confidence: 0.99,
            bbox_px: Some([80, 380, 400, 480]),
            line_bboxes_px: vec![[80, 380, 400, 430], [190, 435, 290, 480]],
            estimated_font_px: Some(36.0),
            fg_color: None,
            bold_original: Some(true),
            has_box_bg: true,
            box_bg_color: None,
            block_label: "Centro".into(),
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

        let curate_resp = handle_jsonrpc_message(
            &mut session,
            &json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "curate_subtitle_block",
                    "arguments": { "id": 1, "font_scale": 1.15, "offset_y_px": -12 }
                }
            }),
        )
        .unwrap();
        assert!(curate_resp["result"].get("isError").is_none());
        assert!((session.events[0].font_scale - 1.15).abs() < 0.001);
        assert_eq!(session.events[0].offset_y_px, -12);

        let ass_resp = handle_jsonrpc_message(
            &mut session,
            &json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": { "name": "get_ass_script", "arguments": {} }
            }),
        )
        .unwrap();
        assert!(ass_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Aos 19 anos em\\N2025"));

        let _ = std::fs::remove_dir_all(&session.session_dir);
    }
}
