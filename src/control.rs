use crate::model::{
    AppScene, BrowserCookieChoice, CleanMethod, ImpersonateMode, PalettePreset, RoiBox, RoiKind,
};
use crate::ui::help::HelpTopic;
use crate::ui::state::{LeftTab, RightTab, StudioApp};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Local opt-in automation/accessibility command protocol (`--control-dir <DIR>`).
/// Caller writes `<DIR>/cmd.json` atomically; `StudioApp` consumes it in its 33ms UI loop
/// and publishes `<DIR>/state.json` atomically. Zero network ports are opened.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum ControlCommand {
    SetScene { scene: String },
    SetUrl { url: String },
    SetCookies { browser: String },
    SetImpersonate { mode: String },
    ClickDownload,
    SeekMs { ms: u64 },
    AddRoi {
        kind: String,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
    },
    ClearRois,
    ClickOcr,
    ToggleEvent { index: usize },
    SetCleanMethod { method: String },
    ClickClean,
    SetShowClean { enabled: bool },
    ClickTranslate,
    OpenLeftTab { tab: String },
    OpenRightTab { tab: String },
    SetPalette { preset: String },
    #[serde(rename = "set_preview_1to1")]
    SetPreview1to1 { enabled: bool },
    SetShowBboxes { enabled: bool },
    OpenHelp { topic: Option<String> },
    Export { out: PathBuf },
    Quit,
}

#[derive(Debug, Clone, Serialize)]
pub struct EventSnapshot {
    pub id: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub block_label: String,
    pub has_box_bg: bool,
    pub estimated_font_px: Option<f32>,
    pub bbox_px: Option<[u32; 4]>,
    pub raw_text: String,
    pub translated_text: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct StateSnapshot {
    pub scene: String,
    pub busy: bool,
    pub busy_label: Option<String>,
    pub busy_progress: f32,
    pub vram_state: String,
    pub status_msg: String,
    pub video_w: u32,
    pub video_h: u32,
    pub duration_sec: f64,
    pub current_time_ms: u64,
    pub show_clean_video: bool,
    pub preview_ass_1to1: bool,
    pub show_bboxes: bool,
    pub keyframes_loaded: usize,
    pub context_brief: String,
    pub events_total: usize,
    pub events_enabled: usize,
    pub events: Vec<EventSnapshot>,
}

/// Poll and consume `<dir>/cmd.json` if present.
pub fn poll_control_command(dir: &Path) -> Option<ControlCommand> {
    let cmd_path = dir.join("cmd.json");
    if !cmd_path.exists() {
        return None;
    }
    let raw = fs::read_to_string(&cmd_path).ok()?;
    let _ = fs::remove_file(&cmd_path);
    serde_json::from_str::<ControlCommand>(&raw).ok()
}

/// Atomically write `<dir>/state.json` from the live `StudioApp`.
pub fn write_state_snapshot(dir: &Path, app: &StudioApp) {
    let _ = fs::create_dir_all(dir);
    let snap = StateSnapshot {
        scene: format!("{:?}", app.current_scene),
        busy: app.is_busy(),
        busy_label: app.busy_label.clone(),
        busy_progress: app.busy_progress,
        vram_state: format!("{:?}", app.vram_state),
        status_msg: app.status_msg.clone(),
        video_w: app.video_info.width,
        video_h: app.video_info.height,
        duration_sec: app.video_info.duration_sec,
        current_time_ms: app.current_time_ms,
        show_clean_video: app.show_clean_video,
        preview_ass_1to1: app.preview_ass_1to1,
        show_bboxes: app.show_bboxes,
        keyframes_loaded: app.keyframe_thumbs.len(),
        context_brief: app.context_brief.editable_summary.clone(),
        events_total: app.ocr_events.len(),
        events_enabled: app.ocr_events.iter().filter(|e| e.enabled).count(),
        events: app
            .ocr_events
            .iter()
            .map(|e| EventSnapshot {
                id: e.id,
                start_ms: e.start_ms,
                end_ms: e.end_ms,
                block_label: e.block_label.clone(),
                has_box_bg: e.has_box_bg,
                estimated_font_px: e.estimated_font_px,
                bbox_px: e.bbox_px,
                raw_text: e.raw_text.clone(),
                translated_text: e.translated_text.clone(),
                enabled: e.enabled,
            })
            .collect(),
    };

    if let Ok(json) = serde_json::to_string_pretty(&snap) {
        let tmp = dir.join("state.json.tmp");
        let dst = dir.join("state.json");
        if fs::write(&tmp, json).is_ok() {
            let _ = fs::rename(&tmp, &dst);
        }
    }
}

/// Apply a `ControlCommand` to the live `StudioApp`. Returns `true` if `Quit` was requested.
pub fn apply_control_command(app: &mut StudioApp, cmd: ControlCommand) -> bool {
    match cmd {
        ControlCommand::SetScene { scene } => {
            let target = match scene.to_ascii_lowercase().as_str() {
                "ingest" => AppScene::Ingest,
                "detect" | "detectclean" => AppScene::DetectClean,
                "translate" | "translateai" => AppScene::TranslateAi,
                "dub" | "dubbing" | "dubbingai" => AppScene::DubbingAi,
                "studio" | "studioexport" => AppScene::StudioExport,
                _ => return false,
            };
            app.go_to_scene(target);
        }
        ControlCommand::SetUrl { url } => {
            app.url_text = url;
            app.active_field = None;
        }
        ControlCommand::SetCookies { browser } => {
            app.cookies = match browser.to_ascii_lowercase().as_str() {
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
        ControlCommand::SetImpersonate { mode } => {
            app.impersonate = match mode.to_ascii_lowercase().as_str() {
                "auto" => ImpersonateMode::Auto,
                "chrome" => ImpersonateMode::Chrome,
                "off" => ImpersonateMode::Off,
                _ => app.impersonate,
            };
        }
        ControlCommand::ClickDownload => {
            app.start_download_url();
        }
        ControlCommand::SeekMs { ms } => {
            app.seek_to_ms(ms);
        }
        ControlCommand::AddRoi {
            kind,
            x0,
            y0,
            x1,
            y1,
        } => {
            let k = if kind.eq_ignore_ascii_case("exclude") {
                RoiKind::Exclude
            } else {
                RoiKind::Include
            };
            app.rois.push(RoiBox::normalized(k, x0, y0, x1, y1));
            app.preview_dirty = true;
        }
        ControlCommand::ClearRois => {
            app.rois.clear();
            app.preview_dirty = true;
        }
        ControlCommand::ClickOcr => {
            app.start_ocr_only();
        }
        ControlCommand::ToggleEvent { index } => {
            if let Some(ev) = app.ocr_events.get_mut(index) {
                ev.enabled = !ev.enabled;
                app.bump_ass_preview();
            }
        }
        ControlCommand::SetCleanMethod { method } => {
            app.clean_method = match method.to_ascii_lowercase().as_str() {
                "migan" | "migan_tight" => CleanMethod::MiganTight,
                "temporal_lama" | "sttn" => CleanMethod::TemporalLama,
                "lama_per_frame" | "lama" => CleanMethod::LamaPerFrame,
                "patch_match" | "patchmatch" | "fast_patch" | "fast" => CleanMethod::PatchMatch,
                "ass_backdrop" | "backdrop" => CleanMethod::AssBackdrop,
                _ => app.clean_method,
            };
            app.bump_ass_preview();
        }
        ControlCommand::ClickClean => {
            app.start_clean_hardsubs();
        }
        ControlCommand::SetShowClean { enabled } => {
            app.show_clean_video = enabled;
            app.request_current_frame();
        }
        ControlCommand::ClickTranslate => {
            app.start_translation();
        }
        ControlCommand::OpenLeftTab { tab } => {
            app.active_left_tab = match tab.to_ascii_lowercase().as_str() {
                "subtitles" | "subs" => Some(LeftTab::Subtitles),
                "export" => Some(LeftTab::Export),
                _ => None,
            };
        }
        ControlCommand::OpenRightTab { tab } => {
            app.active_right_tab = match tab.to_ascii_lowercase().as_str() {
                "style" | "typography" => Some(RightTab::StyleTypography),
                "reframe" | "ass" | "ass_fx" => Some(RightTab::ReframeAssFx),
                _ => None,
            };
        }
        ControlCommand::SetPalette { preset } => {
            let p = match preset.to_ascii_lowercase().as_str() {
                "cinemaamber" => Some(PalettePreset::CinemaAmber),
                "cleanwhite" => Some(PalettePreset::CleanWhite),
                "broadcastbox" => Some(PalettePreset::BroadcastBox),
                "neoncyan" => Some(PalettePreset::NeonCyan),
                "editorialwarm" => Some(PalettePreset::EditorialWarm),
                "highcontrastyellow" => Some(PalettePreset::HighContrastYellow),
                _ => None,
            };
            if let Some(pal) = p {
                pal.apply_to(&mut app.style);
                app.bump_ass_preview();
            }
        }
        ControlCommand::SetPreview1to1 { enabled } => {
            app.preview_ass_1to1 = enabled;
            app.request_current_frame();
        }
        ControlCommand::SetShowBboxes { enabled } => {
            app.show_bboxes = enabled;
            app.preview_dirty = true;
        }
        ControlCommand::OpenHelp { topic } => {
            app.active_help_topic = topic.map(|t| HelpTopic::from_control_str(&t));
        }
        ControlCommand::Export { out } => {
            app.start_export(out);
        }
        ControlCommand::Quit => return true,
    }
    false
}
