use crate::ass::save_ass_file;
use crate::audio::{extract_audio_wav, AudioPlayer};
use crate::control::{apply_control_command, poll_control_command, write_state_snapshot};
use crate::dubbing::mixer::SpeakerReference;
use crate::dubbing::tts_engine::TtsModelSelection;
use crate::dubbing::waveform::{analyze_video_waveform, WaveformProfile};
use crate::dubbing::{
    auto_classify_dub_spoken_blocks, regenerate_single_dub_block, run_dubbing_pipeline,
    DubbingConfig, DubbingOutcome,
};
use crate::exporter::export_project;
use crate::ingest::{download_url, extract_keyframes, probe_video, HostToolsStatus};
use crate::inpaint::{clean_hardsubs, is_lama_installed, is_migan_installed};
use crate::ipc::{default_ipc_socket_path, handle_gui_ipc_request, GuiIpcServer};
use crate::llm::{
    detect_companion_mmproj, discover_local_models, download_preset_model, find_llama_server,
    is_preset_installed, run_two_pass_translation, DownloadProgress, ModelPreset, ModelSelection,
    TargetLang,
};
use crate::model::{
    create_session_dir, load_app_config, presets_dir, save_app_config, AppConfig, AppScene,
    BrowserCookieChoice, CleanMethod, ContextBrief, ExportAudioTrack, ExportConfig,
    ImpersonateMode, OcrScriptPack, ReframeConfig, RoiBox, RoiKind, StyleConfig, SubtitleEvent,
    VideoInfo, VideoMetadata, VramState, WorkflowMode,
};
use crate::ocr::{are_ocr_models_installed, run_video_ocr};
use crate::renderer::{
    composite_preview_bgra, list_system_fonts, rgba_to_gpui_bgra, PreviewOverlayOptions,
};
use crate::subtitles::{load_subtitle_file, save_ocr_cache_yaml};
use crate::ui::help::HelpTopic;
use crate::ui::text_input::TextInputState;
use crate::video::{fit_preview_size, AsyncFrameDecoder, DecodeRequest, DecodedFrame};
use cosmic_text::{FontSystem, SwashCache};
use gpui::{Bounds, Context, FocusHandle, Pixels, RenderImage};
use image::{Frame, RgbaImage};
use smallvec::smallvec;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftTab {
    Source,
    OcrVsr,
    AiTranslate,
    Subtitles,
    Export,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightTab {
    StyleTypography,
    ReframeAssFx,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveJobKind {
    Download,
    Ocr,
    Clean,
    Translate,
    Dubbing,
    DubBlockRegen,
    Export,
    ModelDownload,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardrailModal {
    UncleanedHardsubs {
        target: AppScene,
        active_count: usize,
    },
    NoSubtitlesDetected {
        target: AppScene,
    },
    UntranslatedSubtitles {
        target: AppScene,
        active_count: usize,
    },
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditField {
    UrlInput,
    ExtraYtDlpArgs,
    ContextBrief,
    SubRawText,
    SubTransText,
    SubDubScript,
    SubStartMs,
    SubEndMs,
    SubAssOverride,
    GlobalAssRawTags,
    CustomWidth,
    CustomHeight,
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    Progress {
        fraction: f32,
        message: String,
    },
    DownloadDone {
        video_path: PathBuf,
        info: VideoInfo,
        metadata: VideoMetadata,
        soft_sub: Option<PathBuf>,
        wav_path: Option<PathBuf>,
    },
    OcrDone {
        events: Vec<SubtitleEvent>,
        cache_path: PathBuf,
    },
    CleanDone {
        clean_video: PathBuf,
    },
    TranslateDone {
        brief: ContextBrief,
        translations: Vec<(usize, String)>,
        elapsed_sec: f64,
    },
    DubbingDone {
        events: Vec<SubtitleEvent>,
        outcome: DubbingOutcome,
    },
    DubBlockRegenDone {
        event_id: usize,
        block_wav: PathBuf,
        dubbed_mix_wav: PathBuf,
    },
    ExportDone {
        out_path: PathBuf,
    },
    ModelDownloadDone {
        message: String,
    },
    Error(String),
}

pub struct StudioApp {
    pub focus_handle: FocusHandle,
    pub config: AppConfig,
    pub host_tools: HostToolsStatus,
    pub session_dir: PathBuf,

    // Game-Scene navigation & workflow mode
    pub current_scene: AppScene,
    pub workflow_mode: WorkflowMode,
    pub express_running: bool,

    // Pixel-exact element bounds captured via `on_children_prepainted`
    pub canvas_bounds: Arc<Mutex<Option<Bounds<Pixels>>>>,
    pub scrubber_bounds: Arc<Mutex<Option<Bounds<Pixels>>>>,
    pub keyframe_thumbs: Vec<(PathBuf, Arc<RenderImage>)>,

    // Sidebars in Scene 4 (Studio) — BOTH collapsed by default (Obsidian/VS Code style)
    pub active_left_tab: Option<LeftTab>,
    pub active_right_tab: Option<RightTab>,
    pub adv_source: bool,
    pub adv_ocr: bool,
    pub adv_ass_fx: bool,

    // Ingest & source state
    pub url_text: String,
    pub cookies: BrowserCookieChoice,
    pub impersonate: ImpersonateMode,
    pub download_soft_subs: bool,
    pub extra_ytdlp_args: String,
    pub source_video: Option<PathBuf>,
    pub clean_video: Option<PathBuf>,
    pub detected_soft_sub: Option<PathBuf>,
    pub video_info: VideoInfo,
    pub metadata: VideoMetadata,

    // Canvas, async video & audio
    pub decoder: AsyncFrameDecoder,
    pub audio_player: AudioPlayer,
    pub current_time_ms: u64,
    pub last_decoded_frame: Option<DecodedFrame>,
    pub preview_image: Option<Arc<RenderImage>>,
    pub preview_dirty: bool,
    pub show_clean_video: bool,
    pub preview_ass_1to1: bool,
    pub show_bboxes: bool,
    pub ass_generation: u64,
    pub last_preview_ass_path: PathBuf,
    pub font_system: FontSystem,
    pub swash_cache: SwashCache,
    pub system_fonts: Vec<String>,

    // ROI interactive drawing & direct block dragging on canvas
    pub rois: Vec<RoiBox>,
    pub roi_draw_mode: Option<RoiKind>,
    pub roi_drag_start: Option<(f32, f32)>,
    pub roi_drag_current: Option<RoiBox>,
    pub drag_event: Option<(usize, (f32, f32), (i32, i32), bool)>,

    // OCR & VSR state
    pub ocr_script: OcrScriptPack,
    pub clean_method: CleanMethod,
    pub ocr_events: Vec<SubtitleEvent>,
    pub selected_event_idx: usize,

    // LLM / GGUF state
    pub model_selection: ModelSelection,
    pub target_lang: TargetLang,
    pub context_brief: ContextBrief,
    pub discovered_local_models: Vec<PathBuf>,

    // PT-BR Expressive AI Dubbing state (Scene 4)
    pub dub_cfg: DubbingConfig,
    pub original_wav: Option<PathBuf>,
    pub dubbed_mix_wav: Option<PathBuf>,
    pub dub_block_wavs: HashMap<usize, PathBuf>,
    pub dub_bg_bed_wav: Option<PathBuf>,
    pub dub_speaker_ref: Option<SpeakerReference>,
    pub dub_waveform: Option<WaveformProfile>,
    pub preview_dubbed_audio: bool,

    // Style, ASS & Reframe & Export
    pub style: StyleConfig,
    pub reframe: ReframeConfig,
    pub export_cfg: ExportConfig,

    // Inline editing (UTF-8 cursor, keyboard/mouse selection & clipboard)
    pub active_field: Option<EditField>,
    pub text_input: TextInputState,

    // Background worker coordination & VRAM state machine
    pub vram_state: VramState,
    pub active_job: Option<ActiveJobKind>,
    pub spinner_tick: u32,
    pub busy_label: Option<String>,
    pub busy_progress: f32,
    pub worker_cancel: Option<Arc<AtomicBool>>,
    pub download_progress: Option<Arc<DownloadProgress>>,
    pub worker_inbox: Arc<Mutex<Vec<WorkerEvent>>>,

    // Status bar, hover explanations, F1 visual help & anti-self-sabotage guardrails
    pub status_msg: String,
    pub hover_topic: Option<HelpTopic>,
    pub active_help_topic: Option<HelpTopic>,
    pub active_guardrail: Option<GuardrailModal>,
    pub clean_then_advance_to: Option<AppScene>,
    pub translate_then_advance_to: Option<AppScene>,

    // Optional local automation / accessibility control dir (`--control-dir`)
    pub control_dir: Option<PathBuf>,
    pub control_tick: u32,
    // Local Unix-domain IPC server for live MCP `--attach`
    pub ipc_server: Option<GuiIpcServer>,
}

impl StudioApp {
    pub fn new(
        initial_url: Option<String>,
        initial_video: Option<PathBuf>,
        initial_sub: Option<PathBuf>,
        cookies_override: Option<BrowserCookieChoice>,
        impersonate_override: Option<ImpersonateMode>,
        control_dir: Option<PathBuf>,
        ipc_socket: Option<PathBuf>,
        cx: &mut Context<Self>,
    ) -> Self {
        let config = load_app_config();
        let host_tools = HostToolsStatus::detect();
        let session_dir = create_session_dir().unwrap_or_else(|_| std::env::temp_dir());
        let last_preview_ass_path = session_dir.join("preview_1to1.ass");

        let cookies = cookies_override.unwrap_or(config.default_cookies);
        let impersonate = impersonate_override.unwrap_or(config.default_impersonate);

        let model_selection = if let Some(ref custom) = config.custom_gguf_path {
            if custom.exists() {
                ModelSelection::CustomLocal {
                    gguf_path: custom.clone(),
                    mmproj_path: config
                        .custom_mmproj_path
                        .clone()
                        .or_else(|| detect_companion_mmproj(custom)),
                }
            } else {
                ModelSelection::Preset(ModelPreset::Qwen35_4B)
            }
        } else {
            ModelSelection::Preset(ModelPreset::Qwen35_4B)
        };

        let status_msg = host_tools.missing_summary().unwrap_or_else(|| {
            "Pronto. Abra o painel Fonte à esquerda ou cole uma URL compatível com yt-dlp.".into()
        });

        let mut app = Self {
            focus_handle: cx.focus_handle(),
            config,
            host_tools,
            session_dir,
            current_scene: AppScene::Ingest,
            workflow_mode: WorkflowMode::StepByStep,
            express_running: false,
            canvas_bounds: Arc::new(Mutex::new(None)),
            scrubber_bounds: Arc::new(Mutex::new(None)),
            keyframe_thumbs: Vec::new(),
            active_left_tab: None,
            active_right_tab: None,
            adv_source: false,
            adv_ocr: false,
            adv_ass_fx: false,
            url_text: initial_url.clone().unwrap_or_default(),
            cookies,
            impersonate,
            download_soft_subs: true,
            extra_ytdlp_args: String::new(),
            source_video: None,
            clean_video: None,
            detected_soft_sub: None,
            video_info: VideoInfo::default(),
            metadata: VideoMetadata::default(),
            decoder: AsyncFrameDecoder::new(),
            audio_player: AudioPlayer::new(),
            current_time_ms: 0,
            last_decoded_frame: None,
            preview_image: None,
            preview_dirty: false,
            show_clean_video: false,
            preview_ass_1to1: false,
            show_bboxes: true,
            ass_generation: 1,
            last_preview_ass_path,
            font_system: FontSystem::new(),
            swash_cache: SwashCache::new(),
            system_fonts: list_system_fonts(),
            rois: Vec::new(),
            roi_draw_mode: None,
            roi_drag_start: None,
            roi_drag_current: None,
            drag_event: None,
            ocr_script: OcrScriptPack::Latin,
            clean_method: CleanMethod::MiganTight,
            ocr_events: Vec::new(),
            selected_event_idx: 0,
            model_selection,
            target_lang: TargetLang::PtBr,
            context_brief: ContextBrief::default(),
            discovered_local_models: discover_local_models(),
            dub_cfg: DubbingConfig::default(),
            original_wav: None,
            dubbed_mix_wav: None,
            dub_block_wavs: HashMap::new(),
            dub_bg_bed_wav: None,
            dub_speaker_ref: None,
            dub_waveform: None,
            preview_dubbed_audio: false,
            style: StyleConfig::default(),
            reframe: ReframeConfig::default(),
            export_cfg: ExportConfig::default(),
            active_field: None,
            text_input: TextInputState::default(),
            vram_state: VramState::Idle,
            active_job: None,
            spinner_tick: 0,
            busy_label: None,
            busy_progress: 0.0,
            worker_cancel: None,
            download_progress: None,
            worker_inbox: Arc::new(Mutex::new(Vec::new())),
            status_msg,
            hover_topic: None,
            active_help_topic: None,
            active_guardrail: None,
            clean_then_advance_to: None,
            translate_then_advance_to: None,
            control_dir,
            control_tick: 0,
            ipc_server: GuiIpcServer::start(ipc_socket.unwrap_or_else(default_ipc_socket_path)).ok(),
        };

        if let Some(vid) = initial_video {
            app.load_local_video(vid);
            app.current_scene = AppScene::DetectClean;
        }
        if let Some(sub) = initial_sub {
            app.load_local_subtitles(sub);
            app.current_scene = AppScene::StudioExport;
        }
        if initial_url.is_some() {
            app.current_scene = AppScene::Ingest;
        }

        // Start 33ms background UI ticker for smooth playback, async frame arrival, worker events & opt-in control IPC
        cx.spawn(async move |this, cx| loop {
            cx.background_executor()
                .timer(Duration::from_millis(33))
                .await;
            let mut should_quit = false;
            let keep_going = this.update(cx, |app, cx| {
                let mut changed = app.poll_background_updates();
                if app.is_busy() {
                    app.spinner_tick = app.spinner_tick.wrapping_add(1);
                    if app.spinner_tick % 3 == 0 {
                        changed = true;
                    }
                }
                // Drain live Unix-socket IPC requests from `clip-auto-translate mcp --attach`
                let ipc_batch: Vec<_> = app
                    .ipc_server
                    .as_ref()
                    .map(|srv| {
                        let mut v = Vec::new();
                        while let Ok(item) = srv.rx.try_recv() {
                            v.push(item);
                        }
                        v
                    })
                    .unwrap_or_default();
                for item in ipc_batch {
                    let (resp, quit_req) = handle_gui_ipc_request(app, item.request);
                    let _ = item.reply.send(resp);
                    if quit_req {
                        should_quit = true;
                    }
                    changed = true;
                }
                if let Some(dir) = app.control_dir.clone() {
                    if let Some(cmd) = poll_control_command(&dir) {
                        should_quit = apply_control_command(app, cmd);
                        write_state_snapshot(&dir, app);
                        changed = true;
                    } else {
                        app.control_tick = app.control_tick.wrapping_add(1);
                        if changed || app.control_tick % 10 == 0 {
                            write_state_snapshot(&dir, app);
                        }
                    }
                }
                if app.audio_player.is_playing() {
                    let sec = app.audio_player.current_sec();
                    let dur = app.video_info.duration_sec.max(0.1);
                    if sec >= dur {
                        app.audio_player.pause();
                        app.current_time_ms = (dur * 1000.0) as u64;
                    } else {
                        app.current_time_ms = (sec * 1000.0) as u64;
                    }
                    app.request_current_frame();
                    changed = true;
                }
                if app.preview_dirty {
                    app.recomposite_preview();
                    app.preview_dirty = false;
                    changed = true;
                }
                if changed {
                    cx.notify();
                }
                if should_quit {
                    cx.quit();
                }
            });
            if keep_going.is_err() || should_quit {
                break;
            }
        })
        .detach();

        app
    }

    pub fn set_hover_topic(&mut self, topic: HelpTopic) {
        self.hover_topic = Some(topic);
    }

    pub fn clear_hover_topic(&mut self, topic: HelpTopic) {
        if self.hover_topic == Some(topic) {
            self.hover_topic = None;
        }
    }

    /// Guarded scene transition: warns gently before skipping hardsub cleanup or advancing with 0 blocks.
    pub fn request_scene_transition(&mut self, target: AppScene) {
        if self.is_busy() {
            self.status_msg = "Aguarde o processamento terminar (ou cancele na barra inferior).".into();
            return;
        }
        if self.current_scene == AppScene::DetectClean
            && matches!(
                target,
                AppScene::TranslateAi | AppScene::DubbingAi | AppScene::StudioExport
            )
        {
            let active_bboxes = self
                .ocr_events
                .iter()
                .filter(|e| e.enabled && e.bbox_px.is_some())
                .count();
            if active_bboxes > 0
                && self.clean_video.is_none()
                && self.clean_method != CleanMethod::AssBackdrop
            {
                self.active_guardrail = Some(GuardrailModal::UncleanedHardsubs {
                    target,
                    active_count: active_bboxes,
                });
                return;
            }
            if self.ocr_events.is_empty() && target == AppScene::TranslateAi {
                self.active_guardrail = Some(GuardrailModal::NoSubtitlesDetected { target });
                return;
            }
        }
        if self.current_scene == AppScene::TranslateAi
            && matches!(target, AppScene::DubbingAi | AppScene::StudioExport)
        {
            let enabled_count = self.ocr_events.iter().filter(|e| e.enabled).count();
            let has_translations = self
                .ocr_events
                .iter()
                .any(|e| e.enabled && !e.translated_text.trim().is_empty());
            if enabled_count > 0 && !has_translations {
                self.active_guardrail = Some(GuardrailModal::UntranslatedSubtitles {
                    target,
                    active_count: enabled_count,
                });
                return;
            }
        }
        // Note: DubbingAi -> StudioExport is ALWAYS 1-click optional with ZERO guardrail modal!
        self.go_to_scene(target);
    }

    pub fn spinner_glyph(&self) -> &'static str {
        const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        FRAMES[((self.spinner_tick / 3) as usize) % FRAMES.len()]
    }

    pub fn job_progress(&self, kind: ActiveJobKind) -> Option<(f32, &'static str)> {
        if self.is_busy() && self.active_job == Some(kind) {
            Some((self.busy_progress, self.spinner_glyph()))
        } else {
            None
        }
    }

    pub fn any_job_progress(&self) -> Option<(f32, &'static str)> {
        if self.is_busy() {
            Some((self.busy_progress, self.spinner_glyph()))
        } else {
            None
        }
    }

    pub fn active_job_short_label(&self) -> &'static str {
        match self.active_job {
            Some(ActiveJobKind::Download) => "Baixando clipe",
            Some(ActiveJobKind::Ocr) => "Detectando OCR",
            Some(ActiveJobKind::Clean) => match self.clean_method {
                CleanMethod::MiganTight => "Limpando MI-GAN",
                CleanMethod::TemporalLama | CleanMethod::LamaPerFrame => "Limpando LaMa",
                CleanMethod::PatchMatch => "Limpando PatchMatch",
                CleanMethod::UpstreamVsrUv => "Limpando VSR",
                CleanMethod::AssBackdrop => "Aplicando tarja",
            },
            Some(ActiveJobKind::Translate) => "Traduzindo IA",
            Some(ActiveJobKind::Dubbing) => "Dublando PT-BR",
            Some(ActiveJobKind::DubBlockRegen) => "Regerando fala",
            Some(ActiveJobKind::Export) => "Exportando MP4",
            Some(ActiveJobKind::ModelDownload) => "Baixando modelo",
            None => "Processando",
        }
    }

    pub fn toggle_left_tab(&mut self, tab: LeftTab) {
        if self.active_left_tab == Some(tab) {
            self.active_left_tab = None;
        } else {
            self.active_left_tab = Some(tab);
        }
    }

    pub fn toggle_right_tab(&mut self, tab: RightTab) {
        if self.active_right_tab == Some(tab) {
            self.active_right_tab = None;
        } else {
            self.active_right_tab = Some(tab);
        }
    }

    pub fn active_video_path(&self) -> Option<&PathBuf> {
        if self.show_clean_video {
            self.clean_video.as_ref().or(self.source_video.as_ref())
        } else {
            self.source_video.as_ref()
        }
    }

    pub fn go_to_scene(&mut self, scene: AppScene) {
        if scene != AppScene::Ingest && self.source_video.is_none() {
            self.status_msg = "Carregue ou baixe um vídeo na Etapa 1 (Ingestão) primeiro.".into();
            return;
        }
        self.commit_edit();
        self.roi_draw_mode = None;
        self.current_scene = scene;
        if scene == AppScene::TranslateAi && self.keyframe_thumbs.is_empty() {
            self.load_keyframe_thumbs();
        }
        if scene == AppScene::DubbingAi {
            self.ensure_dub_waveform();
        }
        self.preview_dirty = true;
        self.request_current_frame();
    }

    /// Lazily compute the vocal-band speech/pause WaveformProfile & auto-classify visual titles
    /// when entering Scene 4 (`DubbingAi`).
    pub fn ensure_dub_waveform(&mut self) {
        let _ = auto_classify_dub_spoken_blocks(&mut self.ocr_events);
        if self.dub_waveform.is_some() || !self.video_info.has_audio {
            return;
        }
        if let Some(ref vp) = self.source_video {
            let dub_dir = self.session_dir.join("dubbing");
            if let Ok(prof) = analyze_video_waveform(vp, &dub_dir) {
                self.dub_waveform = Some(prof);
            }
        }
    }

    /// Extract 3..5 proportional keyframes and decode them into BGRA thumbnails for Scene 3.
    pub fn load_keyframe_thumbs(&mut self) {
        let Some(ref vp) = self.source_video else {
            return;
        };
        let kf_dir = self.session_dir.join("keyframes");
        let paths = extract_keyframes(
            vp,
            self.video_info.duration_sec,
            self.config.keyframe_count,
            &kf_dir,
        )
        .unwrap_or_default();
        let mut thumbs = Vec::new();
        for p in paths {
            if let Ok(dyn_img) = image::open(&p) {
                let thumb = dyn_img.thumbnail(160, 100).to_rgba8();
                let (w, h) = thumb.dimensions();
                let bgra = rgba_to_gpui_bgra(thumb.as_raw());
                if let Some(img) = RgbaImage::from_raw(w, h, bgra) {
                    thumbs.push((p, Arc::new(RenderImage::new(smallvec![Frame::new(img)]))));
                }
            }
        }
        self.keyframe_thumbs = thumbs;
    }

    pub fn load_local_video(&mut self, path: PathBuf) {
        match probe_video(&path) {
            Ok(info) => {
                self.video_info = info.clone();
                self.style.font_size = StyleConfig::base_font_size_for_video(info.width, info.height);
                self.metadata = VideoMetadata {
                    source_url: None,
                    title: path
                        .file_stem()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_string(),
                    duration_sec: info.duration_sec,
                    ..Default::default()
                };
                self.source_video = Some(path.clone());
                self.clean_video = None;
                self.detected_soft_sub = None;
                self.keyframe_thumbs.clear();
                self.ocr_events.clear();
                self.show_clean_video = false;
                self.current_time_ms = 0;

                // Extract audio WAV in background for synced rodio playback
                self.dubbed_mix_wav = None;
                self.dub_block_wavs.clear();
                self.dub_bg_bed_wav = None;
                self.dub_speaker_ref = None;
                self.dub_waveform = None;
                self.preview_dubbed_audio = false;
                if info.has_audio {
                    let wav = self.session_dir.join("audio.wav");
                    if extract_audio_wav(&path, &wav).is_ok() {
                        self.original_wav = Some(wav.clone());
                        self.audio_player.load(wav);
                    }
                } else {
                    self.original_wav = None;
                    self.audio_player.clear();
                }

                self.status_msg = format!(
                    "Vídeo carregado: {} ({}×{} @ {:.1} fps, {:.1}s)",
                    path.file_name().unwrap_or_default().to_string_lossy(),
                    info.width,
                    info.height,
                    info.fps,
                    info.duration_sec
                );
                self.current_scene = AppScene::DetectClean;
                self.request_current_frame();
            }
            Err(e) => {
                self.status_msg = format!("Erro ao abrir vídeo: {}", e);
            }
        }
    }

    pub fn load_local_subtitles(&mut self, path: PathBuf) {
        match load_subtitle_file(&path) {
            Ok(evs) => {
                self.ocr_events = evs;
                self.selected_event_idx = 0;
                self.bump_ass_preview();
                self.status_msg = format!(
                    "Carregadas {} legendas de {}",
                    self.ocr_events.len(),
                    path.file_name().unwrap_or_default().to_string_lossy()
                );
            }
            Err(e) => {
                self.status_msg = format!("Erro ao carregar legendas: {}", e);
            }
        }
    }

    pub fn seek_to_ms(&mut self, ms: u64) {
        let max_ms = (self.video_info.duration_sec.max(0.0) * 1000.0) as u64;
        self.current_time_ms = ms.min(max_ms);
        self.audio_player
            .seek(self.current_time_ms as f64 / 1000.0);
        self.request_current_frame();
        self.preview_dirty = true;
    }

    pub fn toggle_play_pause(&mut self) {
        if self.source_video.is_none() {
            return;
        }
        if self.audio_player.is_playing() {
            self.audio_player.pause();
        } else {
            self.audio_player
                .play_from(self.current_time_ms as f64 / 1000.0);
        }
    }

    pub fn step_frames(&mut self, delta: i64) {
        let fps = self.video_info.fps.max(1.0);
        let step_ms = (1000.0 / fps).round() as i64;
        let next = (self.current_time_ms as i64 + delta * step_ms).max(0) as u64;
        self.seek_to_ms(next);
    }

    pub fn bump_ass_preview(&mut self) {
        self.ass_generation = self.ass_generation.wrapping_add(1);
        self.preview_dirty = true;
        if self.preview_ass_1to1 {
            self.request_current_frame();
        }
    }

    pub fn request_current_frame(&mut self) {
        let Some(video_path) = self.active_video_path().cloned() else {
            return;
        };
        let (pw, ph) = fit_preview_size(self.video_info.width, self.video_info.height, 960, 540);
        let ass_opt = if self.preview_ass_1to1 && !self.ocr_events.is_empty() {
            let _ = save_ass_file(
                &self.last_preview_ass_path,
                &self.ocr_events,
                self.video_info.width,
                self.video_info.height,
                &self.style,
                &self.reframe,
                self.clean_method,
            );
            Some(self.last_preview_ass_path.clone())
        } else {
            None
        };

        self.decoder.request_frame(DecodeRequest {
            video_path,
            timestamp_ms: self.current_time_ms,
            target_w: pw,
            target_h: ph,
            ass_preview_path: ass_opt,
            ass_generation: self.ass_generation,
        });
    }

    pub fn recomposite_preview(&mut self) {
        let Some(ref frame) = self.last_decoded_frame else {
            return;
        };
        let show_subs = matches!(
            self.current_scene,
            AppScene::TranslateAi | AppScene::DubbingAi | AppScene::StudioExport
        );
        let opts = PreviewOverlayOptions {
            src_w: self.video_info.width,
            src_h: self.video_info.height,
            timestamp_ms: self.current_time_ms,
            events: &self.ocr_events,
            style: &self.style,
            reframe: &self.reframe,
            clean_method: self.clean_method,
            rois: &self.rois,
            drag_roi: self.roi_drag_current,
            show_bboxes: self.show_bboxes,
            selected_event_idx: Some(self.selected_event_idx),
            show_subtitles_overlay: show_subs,
            is_ass_baked: frame.is_ass_baked,
        };
        let bgra = composite_preview_bgra(
            &frame.rgba,
            frame.width,
            frame.height,
            &opts,
            &mut self.font_system,
            &mut self.swash_cache,
        );
        if let Some(img) = RgbaImage::from_raw(frame.width, frame.height, bgra) {
            self.preview_image = Some(Arc::new(RenderImage::new(smallvec![Frame::new(img)])));
        }
    }

    /// Hit-test normalized canvas coordinates `(nx, ny)` against active subtitle bounding boxes.
    pub fn hit_test_event_at(&self, nx: f32, ny: f32) -> Option<usize> {
        let px = nx * self.video_info.width.max(1) as f32;
        let py = ny * self.video_info.height.max(1) as f32;
        let apply_offset = self.current_scene == AppScene::StudioExport;
        let mut best: Option<(usize, f32)> = None;
        for (idx, ev) in self.ocr_events.iter().enumerate() {
            if self.current_time_ms < ev.start_ms || self.current_time_ms > ev.end_ms {
                continue;
            }
            if let Some([x0, y0, x1, y1]) = ev.bbox_px {
                let ox = if apply_offset { ev.offset_x_px as f32 } else { 0.0 };
                let oy = if apply_offset { ev.offset_y_px as f32 } else { 0.0 };
                let rx0 = x0 as f32 + ox - 8.0;
                let ry0 = y0 as f32 + oy - 8.0;
                let rx1 = x1 as f32 + ox + 8.0;
                let ry1 = y1 as f32 + oy + 8.0;
                if px >= rx0 && px <= rx1 && py >= ry0 && py <= ry1 {
                    let area = (rx1 - rx0) * (ry1 - ry0);
                    if best.map(|(_, a)| area < a).unwrap_or(true) {
                        best = Some((idx, area));
                    }
                }
            }
        }
        best.map(|(idx, _)| idx)
    }

    pub fn is_busy(&self) -> bool {
        self.busy_label.is_some()
    }

    pub fn cancel_active_worker(&mut self) {
        self.clean_then_advance_to = None;
        self.translate_then_advance_to = None;
        self.active_job = None;
        if let Some(ref c) = self.worker_cancel {
            c.store(true, Ordering::Relaxed);
        }
        if let Some(ref dp) = self.download_progress {
            dp.cancelled.store(true, Ordering::Relaxed);
        }
        self.status_msg = "Cancelando operação em andamento...".into();
    }

    fn poll_background_updates(&mut self) -> bool {
        let mut changed = false;

        if let Some(frame) = self.decoder.take_latest() {
            self.last_decoded_frame = Some(frame);
            self.preview_dirty = true;
            changed = true;
        }

        if let Some(ref dp) = self.download_progress {
            self.busy_progress = dp.fraction();
            changed = true;
        }

        let drained: Vec<WorkerEvent> = {
            if let Ok(mut inbox) = self.worker_inbox.lock() {
                std::mem::take(&mut *inbox)
            } else {
                Vec::new()
            }
        };

        for ev in drained {
            changed = true;
            match ev {
                WorkerEvent::Progress { fraction, message } => {
                    self.busy_progress = fraction;
                    self.busy_label = Some(message.clone());
                    self.status_msg = message;
                }
                WorkerEvent::DownloadDone {
                    video_path,
                    info,
                    metadata,
                    soft_sub,
                    wav_path,
                } => {
                    self.active_job = None;
                    self.busy_label = None;
                    self.busy_progress = 0.0;
                    self.worker_cancel = None;
                    self.style.font_size =
                        StyleConfig::base_font_size_for_video(info.width, info.height);
                    self.source_video = Some(video_path);
                    self.clean_video = None;
                    self.keyframe_thumbs.clear();
                    self.ocr_events.clear();
                    self.show_clean_video = false;
                    self.video_info = info;
                    self.metadata = metadata;
                    // Never auto-inject soft subs onto the canvas; offer them explicitly in Scene 2.
                    self.detected_soft_sub = soft_sub;
                    self.current_time_ms = 0;
                    self.dubbed_mix_wav = None;
                    self.dub_block_wavs.clear();
                    self.dub_bg_bed_wav = None;
                    self.dub_speaker_ref = None;
                    self.dub_waveform = None;
                    self.preview_dubbed_audio = false;
                    if let Some(wav) = wav_path {
                        self.original_wav = Some(wav.clone());
                        self.audio_player.load(wav);
                    } else {
                        self.original_wav = None;
                        self.audio_player.clear();
                    }
                    self.current_scene = AppScene::DetectClean;
                    self.request_current_frame();
                    self.status_msg = format!(
                        "Clipe pronto: {} ({:.1}s). Vídeo limpo na Etapa 2.",
                        self.metadata.title, self.video_info.duration_sec
                    );
                    if self.workflow_mode == WorkflowMode::ExpressAuto {
                        self.express_running = true;
                        self.start_ocr_only();
                    }
                }
                WorkerEvent::OcrDone { events, cache_path } => {
                    self.vram_state = VramState::Idle;
                    self.active_job = None;
                    self.busy_label = None;
                    self.worker_cancel = None;
                    let filtered_cnt = events.iter().filter(|e| !e.enabled).count();
                    self.ocr_events = events;
                    self.selected_event_idx = 0;
                    self.bump_ass_preview();
                    self.status_msg = if filtered_cnt > 0 {
                        format!(
                            "OCR concluído: {} blocos ({} filtrados automaticamente — revise ou avance)",
                            self.ocr_events.len(),
                            filtered_cnt
                        )
                    } else {
                        format!(
                            "OCR concluído: {} blocos detectados ({})",
                            self.ocr_events.len(),
                            cache_path.display()
                        )
                    };
                    if self.express_running {
                        self.start_clean_hardsubs();
                    }
                }
                WorkerEvent::CleanDone { clean_video } => {
                    self.vram_state = VramState::Idle;
                    self.active_job = None;
                    self.busy_label = None;
                    self.worker_cancel = None;
                    self.clean_video = Some(clean_video);
                    self.show_clean_video = true;
                    self.request_current_frame();
                    self.status_msg = "Remoção de hardsubs concluída (VRAM liberada).".into();
                    if self.express_running {
                        self.load_keyframe_thumbs();
                        self.current_scene = AppScene::TranslateAi;
                        self.start_translation();
                    } else if let Some(next_scene) = self.clean_then_advance_to.take() {
                        self.go_to_scene(next_scene);
                    }
                }
                WorkerEvent::TranslateDone {
                    brief,
                    translations,
                    elapsed_sec,
                } => {
                    self.vram_state = VramState::Idle;
                    self.active_job = None;
                    self.busy_label = None;
                    self.worker_cancel = None;
                    self.context_brief = brief;
                    for (id, text) in translations {
                        if let Some(ev) = self.ocr_events.iter_mut().find(|e| e.id == id) {
                            ev.translated_text = text;
                        }
                    }
                    self.bump_ass_preview();
                    self.status_msg = format!(
                        "Localização PT-BR concluída em {:.1}s (VRAM/RAM liberadas).",
                        elapsed_sec
                    );
                    if self.express_running {
                        self.express_running = false;
                        self.current_scene = AppScene::StudioExport;
                        self.preview_dirty = true;
                        self.request_current_frame();
                    } else if let Some(next_scene) = self.translate_then_advance_to.take() {
                        self.go_to_scene(next_scene);
                    }
                }
                WorkerEvent::DubbingDone { events, outcome } => {
                    self.vram_state = VramState::Idle;
                    self.active_job = None;
                    self.busy_label = None;
                    self.worker_cancel = None;
                    self.download_progress = None;
                    self.ocr_events = events;
                    self.dubbed_mix_wav = Some(outcome.dubbed_mix_wav.clone());
                    self.dub_block_wavs = outcome.block_wavs;
                    self.dub_bg_bed_wav = outcome.bg_bed_wav;
                    self.dub_speaker_ref = outcome.speaker_ref;
                    if outcome.waveform.is_some() {
                        self.dub_waveform = outcome.waveform;
                    }
                    self.export_cfg.audio_track = ExportAudioTrack::DubbedPtBr;
                    self.set_preview_dubbed_audio(true);
                    self.status_msg = format!(
                        "Dublagem PT-BR pronta ({} falas, {} emoções · VRAM liberada).",
                        outcome.blocks_synthesized, outcome.emotions_detected
                    );
                }
                WorkerEvent::DubBlockRegenDone {
                    event_id,
                    block_wav,
                    dubbed_mix_wav,
                } => {
                    self.vram_state = VramState::Idle;
                    self.active_job = None;
                    self.busy_label = None;
                    self.worker_cancel = None;
                    self.download_progress = None;
                    self.dub_block_wavs.insert(event_id, block_wav);
                    self.dubbed_mix_wav = Some(dubbed_mix_wav);
                    if self.preview_dubbed_audio {
                        self.set_preview_dubbed_audio(true);
                    }
                    self.status_msg = format!("Fala #{} regerada e mixada.", event_id);
                }
                WorkerEvent::ExportDone { out_path } => {
                    self.vram_state = VramState::Idle;
                    self.active_job = None;
                    self.busy_label = None;
                    self.worker_cancel = None;
                    self.status_msg = format!("Exportado com sucesso -> {}", out_path.display());
                }
                WorkerEvent::ModelDownloadDone { message } => {
                    self.active_job = None;
                    self.busy_label = None;
                    self.download_progress = None;
                    self.discovered_local_models = discover_local_models();
                    self.status_msg = message;
                }
                WorkerEvent::Error(err) => {
                    self.express_running = false;
                    self.clean_then_advance_to = None;
                    self.translate_then_advance_to = None;
                    self.active_job = None;
                    self.vram_state = VramState::Idle;
                    self.busy_label = None;
                    self.worker_cancel = None;
                    self.download_progress = None;
                    self.status_msg = format!("Erro: {}", err);
                }
            }
        }

        changed
    }

    // -----------------------------------------------------------------------
    // Async Worker Launchers
    // -----------------------------------------------------------------------

    pub fn start_download_url(&mut self) {
        if self.is_busy() || self.url_text.trim().is_empty() {
            return;
        }
        let url = self.url_text.trim().to_string();
        let cookies = self.cookies;
        let impersonate = self.impersonate;
        let dl_subs = self.download_soft_subs;
        let extra: Vec<String> = self
            .extra_ytdlp_args
            .split_whitespace()
            .map(|s| s.to_string())
            .collect();
        let out_dir = self.session_dir.join("ingest");
        let wav_path = self.session_dir.join("audio.wav");
        let cancel = Arc::new(AtomicBool::new(false));
        let inbox = Arc::clone(&self.worker_inbox);

        self.active_job = Some(ActiveJobKind::Download);
        self.worker_cancel = Some(Arc::clone(&cancel));
        self.busy_label = Some("Iniciando yt-dlp...".into());
        self.busy_progress = 0.02;

        std::thread::spawn(move || {
            let mut cb = |frac: f32, msg: &str| {
                if let Ok(mut g) = inbox.lock() {
                    g.push(WorkerEvent::Progress {
                        fraction: frac,
                        message: msg.to_string(),
                    });
                }
            };
            match download_url(
                &url,
                cookies,
                impersonate,
                dl_subs,
                &out_dir,
                &extra,
                Some(&mut cb),
                Some(cancel),
            ) {
                Ok(outcome) => match probe_video(&outcome.video_path) {
                    Ok(info) => {
                        let wav_opt = if info.has_audio
                            && extract_audio_wav(&outcome.video_path, &wav_path).is_ok()
                        {
                            Some(wav_path)
                        } else {
                            None
                        };
                        if let Ok(mut g) = inbox.lock() {
                            g.push(WorkerEvent::DownloadDone {
                                video_path: outcome.video_path,
                                info,
                                metadata: outcome.metadata,
                                soft_sub: outcome.soft_sub_path,
                                wav_path: wav_opt,
                            });
                        }
                    }
                    Err(e) => {
                        if let Ok(mut g) = inbox.lock() {
                            g.push(WorkerEvent::Error(e.to_string()));
                        }
                    }
                },
                Err(e) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::Error(e.to_string()));
                    }
                }
            }
        });
    }

    pub fn start_ocr_only(&mut self) {
        if self.is_busy() || self.vram_state != VramState::Idle {
            return;
        }
        let Some(video_path) = self.source_video.clone() else {
            self.status_msg = "Carregue ou baixe um vídeo antes de executar o OCR.".into();
            return;
        };
        let info = self.video_info.clone();
        let metadata = self.metadata.clone();
        let model_selection = self.model_selection.clone();
        let session_dir = self.session_dir.clone();
        let script = self.ocr_script;
        let sample_fps = self.config.ocr_sample_fps;
        let rois = self.rois.clone();
        let cache_path = self.session_dir.join("ocr_cache.yml");
        let cancel = Arc::new(AtomicBool::new(false));
        let inbox = Arc::clone(&self.worker_inbox);

        self.vram_state = VramState::VsrOnnx;
        self.active_job = Some(ActiveJobKind::Ocr);
        self.worker_cancel = Some(Arc::clone(&cancel));
        self.busy_label = Some("Executando OCR PP-OCR ONNX...".into());
        self.busy_progress = 0.02;

        std::thread::spawn(move || {
            let mut ocr_cb = |frac: f32, msg: &str| {
                if let Ok(mut g) = inbox.lock() {
                    g.push(WorkerEvent::Progress {
                        fraction: (frac * 0.80).clamp(0.02, 0.80),
                        message: msg.to_string(),
                    });
                }
            };
            match run_video_ocr(
                &video_path,
                &info,
                script,
                sample_fps,
                &rois,
                Some(&mut ocr_cb),
                Some(Arc::clone(&cancel)),
            ) {
                Ok(mut events) => {
                    // Layer 1: 0 ms physical & heuristic pre-arbitration (always runs)
                    let report =
                        crate::ocr::apply_physical_pre_arbitration(&mut events, info.width, info.height);

                    // Layer 2: Set-of-Mark AI Arbiter (runs silently inside last 18% of OCR ONLY if
                    // suspects or glued OCR words exist AND a local GGUF is already installed)
                    if report.needs_ai()
                        && !cancel.load(Ordering::Relaxed)
                        && crate::llm::try_resolve_installed_model(&model_selection).is_some()
                    {
                        let mut arb_cb = |frac: f32, msg: &str| {
                            if let Ok(mut g) = inbox.lock() {
                                g.push(WorkerEvent::Progress {
                                    fraction: 0.82 + (frac.clamp(0.0, 1.0) * 0.16),
                                    message: msg.to_string(),
                                });
                            }
                        };
                        if let Ok(decisions) = crate::llm::run_ai_block_arbitration(
                            &video_path,
                            &info,
                            &session_dir,
                            &events,
                            &report,
                            &metadata,
                            &model_selection,
                            Some(&mut arb_cb),
                            Some(Arc::clone(&cancel)),
                        ) {
                            crate::llm::apply_arbitration_decisions(
                                &mut events,
                                &decisions,
                                &report.filter_suspect_ids,
                            );
                        }
                    }

                    let _ = save_ocr_cache_yaml(&cache_path, &info, &events);
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::OcrDone { events, cache_path });
                    }
                }
                Err(e) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::Error(e.to_string()));
                    }
                }
            }
        });
    }

    pub fn start_clean_hardsubs(&mut self) {
        if self.is_busy() || self.vram_state != VramState::Idle {
            return;
        }
        let Some(video_path) = self.source_video.clone() else {
            self.status_msg = "Carregue um vídeo primeiro.".into();
            return;
        };
        if self.clean_method == CleanMethod::AssBackdrop {
            self.style.ass_fx.vector_backdrop = true;
            self.bump_ass_preview();
            self.status_msg = "Modo Backdrop ASS ativado sobre as bounding-boxes.".into();
            return;
        }
        let info = self.video_info.clone();
        let events = self.ocr_events.clone();
        let method = self.clean_method;
        let dilation = self.config.mask_dilation_px;
        let replace_box = self.style.replace_original_box_bg;
        let out_clean = self.session_dir.join("clean.mp4");
        let cancel = Arc::new(AtomicBool::new(false));
        let inbox = Arc::clone(&self.worker_inbox);

        self.vram_state = VramState::VsrOnnx;
        self.active_job = Some(ActiveJobKind::Clean);
        self.worker_cancel = Some(Arc::clone(&cancel));
        self.busy_label = Some("Removendo hardsubs...".into());
        self.busy_progress = 0.02;

        std::thread::spawn(move || {
            let mut cb = |frac: f32, msg: &str| {
                if let Ok(mut g) = inbox.lock() {
                    g.push(WorkerEvent::Progress {
                        fraction: frac,
                        message: msg.to_string(),
                    });
                }
            };
            match clean_hardsubs(
                &video_path,
                &out_clean,
                &info,
                &events,
                method,
                dilation,
                replace_box,
                Some(&mut cb),
                Some(cancel),
            ) {
                Ok(clean_video) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::CleanDone { clean_video });
                    }
                }
                Err(e) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::Error(e.to_string()));
                    }
                }
            }
        });
    }

    pub fn start_download_preset_gguf(&mut self, preset: ModelPreset) {
        if self.is_busy() {
            return;
        }
        let dp = DownloadProgress::new(3_400_000_000);
        self.download_progress = Some(Arc::clone(&dp));
        self.active_job = Some(ActiveJobKind::ModelDownload);
        self.busy_label = Some(format!("Baixando {} (+ visão)...", preset.short_label()));
        let inbox = Arc::clone(&self.worker_inbox);

        std::thread::spawn(move || {
            match download_preset_model(preset, true, Some(dp)) {
                Ok(p) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::ModelDownloadDone {
                            message: format!("Modelo pronto em {}", p.display()),
                        });
                    }
                }
                Err(e) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::Error(e.to_string()));
                    }
                }
            }
        });
    }

    pub fn start_translation(&mut self) {
        if self.is_busy() || self.vram_state != VramState::Idle {
            return;
        }
        if self.ocr_events.is_empty() {
            self.status_msg = "Nenhuma legenda para traduzir. Execute o OCR ou carregue um .SRT/.ASS.".into();
            return;
        }
        let events = self.ocr_events.clone();
        let metadata = self.metadata.clone();
        let video_w = self.video_info.width.max(1280);
        let duration = self.video_info.duration_sec;
        let video_opt = self.source_video.clone();
        let kf_dir = self.session_dir.join("keyframes");
        let kf_count = self.config.keyframe_count;
        let brief_opt = if self.context_brief.editable_summary.trim().is_empty() {
            None
        } else {
            Some(self.context_brief.clone())
        };
        let selection = self.model_selection.clone();
        let lang = self.target_lang;
        let editorial_profile = self.style.editorial_profile;
        let temp = self.config.llm_temperature;
        let cancel = Arc::new(AtomicBool::new(false));
        let inbox = Arc::clone(&self.worker_inbox);

        self.vram_state = VramState::LlmVulkan;
        self.active_job = Some(ActiveJobKind::Translate);
        self.worker_cancel = Some(Arc::clone(&cancel));
        self.busy_label = Some("Iniciando tradução contextual GGUF...".into());
        self.busy_progress = 0.03;

        std::thread::spawn(move || {
            let keyframes = if let Some(ref vp) = video_opt {
                extract_keyframes(vp, duration, kf_count, &kf_dir).unwrap_or_default()
            } else {
                Vec::new()
            };
            let mut cb = |frac: f32, msg: &str| {
                if let Ok(mut g) = inbox.lock() {
                    g.push(WorkerEvent::Progress {
                        fraction: frac,
                        message: msg.to_string(),
                    });
                }
            };
            match run_two_pass_translation(
                &events,
                &metadata,
                video_w,
                &keyframes,
                brief_opt.as_ref(),
                &selection,
                lang,
                editorial_profile,
                temp,
                Some(&mut cb),
                Some(cancel),
            ) {
                Ok((brief, translations, elapsed_sec)) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::TranslateDone {
                            brief,
                            translations,
                            elapsed_sec,
                        });
                    }
                }
                Err(e) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::Error(e.to_string()));
                    }
                }
            }
        });
    }

    /// Switch live canvas playback audio between Original and Dubbed PT-BR preserving seek position.
    pub fn set_preview_dubbed_audio(&mut self, use_dub: bool) {
        let target_path = if use_dub {
            self.dubbed_mix_wav.clone()
        } else {
            self.original_wav.clone()
        };
        let was_playing = self.audio_player.is_playing();
        let pos_sec = self.current_time_ms as f64 / 1000.0;
        self.preview_dubbed_audio = use_dub && target_path.is_some();
        if let Some(p) = target_path {
            self.audio_player.load(p);
            if was_playing {
                self.audio_player.play_from(pos_sec);
            }
        }
    }

    pub fn audition_dub_block(&mut self, event_id: usize) {
        if let Some(wav) = self.dub_block_wavs.get(&event_id).cloned() {
            if wav.is_file() {
                self.audio_player.play_oneshot_wav(&wav);
            }
        }
    }

    pub fn start_dubbing(&mut self) {
        if self.is_busy() || self.vram_state != VramState::Idle {
            return;
        }
        let Some(video_path) = self.source_video.clone() else {
            self.status_msg = "Nenhum vídeo carregado para dublar.".into();
            return;
        };
        let info = self.video_info.clone();
        let mut events = self.ocr_events.clone();
        let work_dir = self.session_dir.clone();
        let cfg = self.dub_cfg.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let dl_prog = DownloadProgress::new(0);
        let inbox = Arc::clone(&self.worker_inbox);

        self.vram_state = VramState::TtsVulkan;
        self.active_job = Some(ActiveJobKind::Dubbing);
        self.worker_cancel = Some(Arc::clone(&cancel));
        self.download_progress = Some(Arc::clone(&dl_prog));
        self.busy_label = Some("Iniciando dublagem PT-BR...".into());
        self.busy_progress = 0.02;

        std::thread::spawn(move || {
            let cb = |frac: f32, msg: &str| {
                if let Ok(mut g) = inbox.lock() {
                    g.push(WorkerEvent::Progress {
                        fraction: frac,
                        message: msg.to_string(),
                    });
                }
            };
            match run_dubbing_pipeline(
                &video_path,
                &info,
                &mut events,
                &work_dir,
                &cfg,
                Some(dl_prog),
                cb,
                Some(cancel.as_ref()),
            ) {
                Ok(outcome) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::DubbingDone { events, outcome });
                    }
                }
                Err(e) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::Error(e.to_string()));
                    }
                }
            }
        });
    }

    pub fn start_regenerate_dub_block(&mut self, event_id: usize) {
        if self.is_busy() || self.vram_state != VramState::Idle {
            return;
        }
        let info = self.video_info.clone();
        let events = self.ocr_events.clone();
        let work_dir = self.session_dir.clone();
        let cfg = self.dub_cfg.clone();
        let existing_wavs = self.dub_block_wavs.clone();
        let bg_bed = self.dub_bg_bed_wav.clone();
        let speaker_ref = self.dub_speaker_ref.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let dl_prog = DownloadProgress::new(0);
        let inbox = Arc::clone(&self.worker_inbox);

        self.vram_state = VramState::TtsVulkan;
        self.active_job = Some(ActiveJobKind::DubBlockRegen);
        self.worker_cancel = Some(Arc::clone(&cancel));
        self.download_progress = Some(Arc::clone(&dl_prog));
        self.busy_label = Some(format!("Regerando fala #{}...", event_id));
        self.busy_progress = 0.05;

        std::thread::spawn(move || {
            let cb = |frac: f32, msg: &str| {
                if let Ok(mut g) = inbox.lock() {
                    g.push(WorkerEvent::Progress {
                        fraction: frac,
                        message: msg.to_string(),
                    });
                }
            };
            match regenerate_single_dub_block(
                event_id,
                &info,
                &events,
                &work_dir,
                &cfg,
                &existing_wavs,
                bg_bed.as_deref(),
                speaker_ref.as_ref(),
                Some(dl_prog),
                cb,
                Some(cancel.as_ref()),
            ) {
                Ok((block_wav, dubbed_mix_wav)) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::DubBlockRegenDone {
                            event_id,
                            block_wav,
                            dubbed_mix_wav,
                        });
                    }
                }
                Err(e) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::Error(e.to_string()));
                    }
                }
            }
        });
    }

    pub fn set_custom_tts_model(&mut self, gguf: PathBuf) {
        let mmproj = detect_companion_mmproj(&gguf);
        let style_preset = self.dub_cfg.model.style_preset();
        self.dub_cfg.model = TtsModelSelection::LocalFile {
            model_path: gguf.clone(),
            mmproj_path: mmproj,
            style_preset,
        };
        self.status_msg = format!(
            "Modelo TTS local selecionado: {}",
            gguf.file_name().unwrap_or_default().to_string_lossy()
        );
    }

    pub fn start_export(&mut self, out_path: PathBuf) {
        if self.is_busy() || self.vram_state != VramState::Idle {
            return;
        }
        let Some(input_video) = self.active_video_path().cloned() else {
            self.status_msg = "Nenhum vídeo carregado para exportar.".into();
            return;
        };
        let info = self.video_info.clone();
        let events = self.ocr_events.clone();
        let style = self.style.clone();
        let reframe = self.reframe.clone();
        let clean_method = self.clean_method;
        let export_cfg = self.export_cfg.clone();
        let dubbed_audio = self.dubbed_mix_wav.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let inbox = Arc::clone(&self.worker_inbox);

        self.vram_state = VramState::FfmpegExport;
        self.active_job = Some(ActiveJobKind::Export);
        self.worker_cancel = Some(Arc::clone(&cancel));
        self.busy_label = Some("Exportando via ffmpeg...".into());
        self.busy_progress = 0.02;

        std::thread::spawn(move || {
            let mut cb = |frac: f32, msg: &str| {
                if let Ok(mut g) = inbox.lock() {
                    g.push(WorkerEvent::Progress {
                        fraction: frac,
                        message: msg.to_string(),
                    });
                }
            };
            match export_project(
                &input_video,
                &out_path,
                &info,
                &events,
                &style,
                &reframe,
                clean_method,
                &export_cfg,
                dubbed_audio.as_deref(),
                Some(&mut cb),
                Some(cancel),
            ) {
                Ok(path) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::ExportDone { out_path: path });
                    }
                }
                Err(e) => {
                    if let Ok(mut g) = inbox.lock() {
                        g.push(WorkerEvent::Error(e.to_string()));
                    }
                }
            }
        });
    }

    // -----------------------------------------------------------------------
    // Inline Text Editing Helpers
    // -----------------------------------------------------------------------

    pub fn begin_edit(&mut self, field: EditField) {
        if self.active_field == Some(field) {
            return;
        }
        self.commit_edit();
        let initial = match field {
            EditField::UrlInput => self.url_text.clone(),
            EditField::ExtraYtDlpArgs => self.extra_ytdlp_args.clone(),
            EditField::ContextBrief => self.context_brief.editable_summary.clone(),
            EditField::SubRawText => self
                .ocr_events
                .get(self.selected_event_idx)
                .map(|e| e.raw_text.clone())
                .unwrap_or_default(),
            EditField::SubTransText => self
                .ocr_events
                .get(self.selected_event_idx)
                .map(|e| e.translated_text.clone())
                .unwrap_or_default(),
            EditField::SubDubScript => self
                .ocr_events
                .get(self.selected_event_idx)
                .map(|e| e.effective_dub_text().to_string())
                .unwrap_or_default(),
            EditField::SubStartMs => self
                .ocr_events
                .get(self.selected_event_idx)
                .map(|e| format!("{:.2}", e.start_ms as f64 / 1000.0))
                .unwrap_or_else(|| "0.00".into()),
            EditField::SubEndMs => self
                .ocr_events
                .get(self.selected_event_idx)
                .map(|e| format!("{:.2}", e.end_ms as f64 / 1000.0))
                .unwrap_or_else(|| "1.00".into()),
            EditField::SubAssOverride => self
                .ocr_events
                .get(self.selected_event_idx)
                .map(|e| e.ass_override.clone())
                .unwrap_or_default(),
            EditField::GlobalAssRawTags => self.style.ass_fx.global_raw_tags.clone(),
            EditField::CustomWidth => self.reframe.custom_w.to_string(),
            EditField::CustomHeight => self.reframe.custom_h.to_string(),
        };
        self.text_input.set_text(initial);
        self.active_field = Some(field);
    }

    /// Mirror live edits into fields whose buttons depend immediately on non-empty state (e.g. URL input!).
    pub fn sync_live_edit(&mut self) {
        match self.active_field {
            Some(EditField::UrlInput) => {
                self.url_text = self.text_input.text.clone();
            }
            Some(EditField::ContextBrief) => {
                self.context_brief.editable_summary = self.text_input.text.clone();
            }
            Some(EditField::ExtraYtDlpArgs) => {
                self.extra_ytdlp_args = self.text_input.text.clone();
            }
            _ => {}
        }
    }

    pub fn commit_edit(&mut self) {
        let Some(field) = self.active_field.take() else {
            return;
        };
        let buf = self.text_input.text.trim().to_string();
        match field {
            EditField::UrlInput => self.url_text = buf,
            EditField::ExtraYtDlpArgs => self.extra_ytdlp_args = buf,
            EditField::ContextBrief => self.context_brief.editable_summary = buf,
            EditField::SubRawText => {
                if let Some(ev) = self.ocr_events.get_mut(self.selected_event_idx) {
                    ev.raw_text = buf;
                    self.bump_ass_preview();
                }
            }
            EditField::SubTransText => {
                if let Some(ev) = self.ocr_events.get_mut(self.selected_event_idx) {
                    ev.translated_text = buf;
                    self.bump_ass_preview();
                }
            }
            EditField::SubDubScript => {
                if let Some(ev) = self.ocr_events.get_mut(self.selected_event_idx) {
                    ev.dub_script = buf;
                }
            }
            EditField::SubStartMs => {
                if let Ok(sec) = buf.replace(',', ".").parse::<f64>() {
                    if let Some(ev) = self.ocr_events.get_mut(self.selected_event_idx) {
                        ev.start_ms = (sec.max(0.0) * 1000.0).round() as u64;
                        self.bump_ass_preview();
                    }
                }
            }
            EditField::SubEndMs => {
                if let Ok(sec) = buf.replace(',', ".").parse::<f64>() {
                    if let Some(ev) = self.ocr_events.get_mut(self.selected_event_idx) {
                        ev.end_ms = ((sec.max(0.0) * 1000.0).round() as u64).max(ev.start_ms + 150);
                        self.bump_ass_preview();
                    }
                }
            }
            EditField::SubAssOverride => {
                if let Some(ev) = self.ocr_events.get_mut(self.selected_event_idx) {
                    ev.ass_override = buf;
                    self.bump_ass_preview();
                }
            }
            EditField::GlobalAssRawTags => {
                self.style.ass_fx.global_raw_tags = buf;
                self.bump_ass_preview();
            }
            EditField::CustomWidth => {
                if let Ok(v) = buf.parse::<u32>() {
                    self.reframe.custom_w = crate::model::snap_even_dim(v);
                    self.bump_ass_preview();
                }
            }
            EditField::CustomHeight => {
                if let Ok(v) = buf.parse::<u32>() {
                    self.reframe.custom_h = crate::model::snap_even_dim(v);
                    self.bump_ass_preview();
                }
            }
        }
    }

    pub fn cancel_edit(&mut self) {
        self.active_field = None;
        self.text_input.clear();
    }

    pub fn field_display(&self, field: EditField, current: &str) -> (String, bool) {
        if self.active_field == Some(field) {
            (self.text_input.text.clone(), true)
        } else {
            (current.to_string(), false)
        }
    }

    pub fn persist_config(&mut self) {
        self.config.default_cookies = self.cookies;
        self.config.default_impersonate = self.impersonate;
        if let ModelSelection::CustomLocal {
            ref gguf_path,
            ref mmproj_path,
        } = self.model_selection
        {
            self.config.custom_gguf_path = Some(gguf_path.clone());
            self.config.custom_mmproj_path = mmproj_path.clone();
        }
        let _ = save_app_config(&self.config);
    }

    pub fn save_style_preset(&self) -> anyhow::Result<PathBuf> {
        let dir = presets_dir();
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("default_style.json");
        std::fs::write(&path, serde_json::to_string_pretty(&self.style)?)?;
        Ok(path)
    }

    pub fn load_style_preset(&mut self) -> anyhow::Result<()> {
        let path = presets_dir().join("default_style.json");
        let raw = std::fs::read_to_string(path)?;
        self.style = serde_json::from_str(&raw)?;
        self.bump_ass_preview();
        Ok(())
    }

    pub fn ocr_models_ready(&self) -> bool {
        are_ocr_models_installed(self.ocr_script)
    }

    pub fn migan_ready(&self) -> bool {
        is_migan_installed()
    }

    pub fn lama_ready(&self) -> bool {
        is_lama_installed()
    }

    #[allow(dead_code)]
    pub fn llama_ready(&self) -> bool {
        find_llama_server().is_some()
    }

    pub fn preset_ready(&self, p: ModelPreset) -> bool {
        is_preset_installed(p)
    }
}

impl Drop for StudioApp {
    fn drop(&mut self) {
        self.cancel_active_worker();
        if !self.config.retain_session_cache {
            let _ = std::fs::remove_dir_all(&self.session_dir);
        }
    }
}
