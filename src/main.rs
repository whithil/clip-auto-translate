mod ass;
mod audio;
mod control;
mod dubbing;
mod exporter;
mod ingest;
mod inpaint;
mod ipc;
mod llm;
mod mcp;
mod model;
mod ocr;
mod renderer;
mod subtitles;
mod ui;
mod video;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use llm::{detect_companion_mmproj, ModelPreset, ModelSelection, TargetLang};
use model::{
    AspectPreset, BrowserCookieChoice, CleanMethod, EditorialProfile, ExportConfig, ExportFormat,
    FillMode, ImpersonateMode, OcrScriptPack, ReframeConfig, StyleConfig, VideoEncoderChoice,
    VideoMetadata,
};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "clip-auto-translate",
    version,
    about = "GPUI desktop studio & headless CLI for localizing web clips to PT-BR with ONNX OCR/VSR, ephemeral Vulkan GGUF LLMs, and ASS typography"
)]
struct Cli {
    /// Preload a URL in the GUI
    #[arg(long)]
    url: Option<String>,

    /// Preload a local video file in the GUI
    #[arg(long)]
    video: Option<PathBuf>,

    /// Preload a subtitle/cache file (.srt, .ass, .vtt, .yml) in the GUI
    #[arg(long)]
    sub: Option<PathBuf>,

    /// Browser cookies source for yt-dlp
    #[arg(long, value_enum)]
    cookies: Option<CliBrowser>,

    /// Impersonate mode for yt-dlp
    #[arg(long, value_enum)]
    impersonate: Option<CliImpersonate>,

    /// Opt-in local control directory for scriptable UI automation / accessibility (reads cmd.json, writes state.json)
    #[arg(long)]
    control_dir: Option<PathBuf>,

    /// Explicit local Unix domain socket path for live MCP `--attach` IPC
    #[arg(long)]
    ipc_socket: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Download a web clip and metadata via yt-dlp
    Download {
        #[arg(long)]
        url: String,
        #[arg(long, value_enum, default_value_t = CliBrowser::Firefox)]
        cookies: CliBrowser,
        #[arg(long, value_enum, default_value_t = CliImpersonate::Auto)]
        impersonate: CliImpersonate,
        #[arg(long, default_value_t = true)]
        soft_subs: bool,
        #[arg(short, long)]
        out: PathBuf,
    },

    /// Extract hardsubs + pixel bounding-boxes via PP-OCR ONNX into YAML cache
    Ocr {
        #[arg(long)]
        video: PathBuf,
        #[arg(long, value_enum, default_value_t = CliOcrScript::Latin)]
        script: CliOcrScript,
        #[arg(long, default_value_t = 2.0)]
        fps: f32,
        #[arg(short, long)]
        out: PathBuf,
    },

    /// Remove hardsubs from video using bounding-boxes from ocr_cache.yml
    Clean {
        #[arg(long)]
        video: PathBuf,
        #[arg(long)]
        ocr: PathBuf,
        #[arg(long, value_enum, default_value_t = CliCleanMethod::MiganTight)]
        method: CliCleanMethod,
        #[arg(long, default_value_t = 10)]
        dilation: u32,
        #[arg(short, long)]
        out: PathBuf,
    },

    /// Translate subtitles contextually (2-pass GGUF Vulkan ephemeral, frees 100% VRAM)
    Translate {
        #[arg(long)]
        ocr: PathBuf,
        #[arg(long)]
        meta: Option<PathBuf>,
        #[arg(long)]
        video: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliModel::Qwen35_4b)]
        model: CliModel,
        /// Optional path to a custom local .gguf file (overrides --model preset)
        #[arg(long)]
        gguf: Option<PathBuf>,
        /// Optional path to a multimodal projector mmproj .gguf
        #[arg(long)]
        mmproj: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliLang::PtBr)]
        lang: CliLang,
        #[arg(short, long)]
        out: PathBuf,
    },

    /// Synthesize expressive PT-BR AI dubbing (Kitten-ASR emotions + Vulkan llama-server /tts)
    Dub {
        #[arg(long)]
        video: PathBuf,
        #[arg(long)]
        ocr: PathBuf,
        #[arg(long, value_enum, default_value_t = CliTtsModel::Qwen3Tts17b)]
        model: CliTtsModel,
        /// Optional custom local TTS .gguf file (overrides --model preset)
        #[arg(long)]
        gguf: Option<PathBuf>,
        /// Optional companion mmproj .gguf for custom TTS model
        #[arg(long)]
        mmproj: Option<PathBuf>,
        /// Enable Kitten-ASR Enhanced ONNX emotion/delivery analysis from original audio
        #[arg(long, default_value_t = true)]
        kitten_emotions: bool,
        /// Only run Kitten-ASR emotion analysis and write enriched YAML to --out (skips TTS)
        #[arg(long, default_value_t = false)]
        emotions_only: bool,
        /// Preserve vocal-attenuated background music/SFX underneath PT-BR dub
        #[arg(long, default_value_t = true)]
        preserve_bg: bool,
        /// Background bed volume ratio (0.0..1.0)
        #[arg(long, default_value_t = 0.35)]
        bg_volume: f32,
        /// Optional custom speaker reference WAV/MP3 for voice cloning
        #[arg(long)]
        voice_sample: Option<PathBuf>,
        #[arg(short, long)]
        out: PathBuf,
    },

    /// Export final localized video (or .ass/.srt) via ffmpeg
    Export {
        #[arg(long)]
        video: PathBuf,
        #[arg(long)]
        ass: PathBuf,
        #[arg(long, value_enum, default_value_t = CliAspect::Original)]
        reframe: CliAspect,
        #[arg(long, value_enum, default_value_t = CliFill::Crop)]
        fill: CliFill,
        #[arg(long, value_enum, default_value_t = CliExportFormat::Mp4H264)]
        format: CliExportFormat,
        #[arg(long, value_enum, default_value_t = CliCleanMethod::MiganTight)]
        clean_method: CliCleanMethod,
        #[arg(long, default_value_t = 19)]
        crf: u32,
        #[arg(short, long)]
        out: PathBuf,
    },

    /// End-to-end headless pipeline: download -> ocr -> clean -> translate -> export
    Pipeline {
        #[arg(long)]
        url: String,
        #[arg(long, value_enum, default_value_t = CliBrowser::Firefox)]
        cookies: CliBrowser,
        #[arg(long, value_enum, default_value_t = CliImpersonate::Auto)]
        impersonate: CliImpersonate,
        #[arg(long, value_enum, default_value_t = CliOcrScript::Latin)]
        script: CliOcrScript,
        #[arg(long, value_enum, default_value_t = CliCleanMethod::MiganTight)]
        clean_method: CliCleanMethod,
        #[arg(long, value_enum, default_value_t = CliModel::Qwen35_4b)]
        model: CliModel,
        #[arg(long)]
        gguf: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliLang::PtBr)]
        lang: CliLang,
        #[arg(short, long)]
        out: PathBuf,
    },

    /// Run a standard Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio
    Mcp {
        /// Attach to a running GPUI desktop window over its local Unix IPC socket
        #[arg(long, default_value_t = false)]
        attach: bool,
        /// Explicit Unix IPC socket path for --attach (defaults to XDG_RUNTIME_DIR/clip-auto-translate.sock)
        #[arg(long)]
        socket: Option<PathBuf>,
    },
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliTtsModel {
    Qwen3Tts17b,
    Zonos3Mini,
    FishS2Pro,
}

impl From<CliTtsModel> for dubbing::tts_engine::TtsPreset {
    fn from(v: CliTtsModel) -> Self {
        match v {
            CliTtsModel::Qwen3Tts17b => Self::Qwen3Tts17B,
            CliTtsModel::Zonos3Mini => Self::Zonos3Mini,
            CliTtsModel::FishS2Pro => Self::FishS2Pro,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliBrowser {
    None,
    Firefox,
    Chrome,
    Chromium,
    Brave,
    Edge,
    Opera,
    Vivaldi,
}

impl From<CliBrowser> for BrowserCookieChoice {
    fn from(v: CliBrowser) -> Self {
        match v {
            CliBrowser::None => Self::None,
            CliBrowser::Firefox => Self::Firefox,
            CliBrowser::Chrome => Self::Chrome,
            CliBrowser::Chromium => Self::Chromium,
            CliBrowser::Brave => Self::Brave,
            CliBrowser::Edge => Self::Edge,
            CliBrowser::Opera => Self::Opera,
            CliBrowser::Vivaldi => Self::Vivaldi,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliImpersonate {
    Auto,
    Chrome,
    Off,
}

impl From<CliImpersonate> for ImpersonateMode {
    fn from(v: CliImpersonate) -> Self {
        match v {
            CliImpersonate::Auto => Self::Auto,
            CliImpersonate::Chrome => Self::Chrome,
            CliImpersonate::Off => Self::Off,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliOcrScript {
    Latin,
    Cjk,
}

impl From<CliOcrScript> for OcrScriptPack {
    fn from(v: CliOcrScript) -> Self {
        match v {
            CliOcrScript::Latin => Self::Latin,
            CliOcrScript::Cjk => Self::CjkMultilingual,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliCleanMethod {
    MiganTight,
    TemporalLama,
    LamaPerFrame,
    #[value(alias = "fast-patch")]
    PatchMatch,
    AssBackdrop,
    UpstreamVsrUv,
}

impl From<CliCleanMethod> for CleanMethod {
    fn from(v: CliCleanMethod) -> Self {
        match v {
            CliCleanMethod::MiganTight => Self::MiganTight,
            CliCleanMethod::TemporalLama => Self::TemporalLama,
            CliCleanMethod::LamaPerFrame => Self::LamaPerFrame,
            CliCleanMethod::PatchMatch => Self::PatchMatch,
            CliCleanMethod::AssBackdrop => Self::AssBackdrop,
            CliCleanMethod::UpstreamVsrUv => Self::UpstreamVsrUv,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliModel {
    Qwen35_4b,
    Gemma4E2b,
    Gemma4E4b,
    Qwen35_2b,
}

impl From<CliModel> for ModelPreset {
    fn from(v: CliModel) -> Self {
        match v {
            CliModel::Qwen35_4b => Self::Qwen35_4B,
            CliModel::Gemma4E2b => Self::Gemma4_E2B,
            CliModel::Gemma4E4b => Self::Gemma4_E4B,
            CliModel::Qwen35_2b => Self::Qwen35_2B,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliLang {
    PtBr,
    En,
    Es,
}

impl From<CliLang> for TargetLang {
    fn from(v: CliLang) -> Self {
        match v {
            CliLang::PtBr => Self::PtBr,
            CliLang::En => Self::En,
            CliLang::Es => Self::Es,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliAspect {
    Original,
    #[value(name = "9:16")]
    Portrait9x16,
    #[value(name = "1:1")]
    Square1x1,
    #[value(name = "16:9")]
    Landscape16x9,
}

impl From<CliAspect> for AspectPreset {
    fn from(v: CliAspect) -> Self {
        match v {
            CliAspect::Original => Self::Original,
            CliAspect::Portrait9x16 => Self::Portrait9x16,
            CliAspect::Square1x1 => Self::Square1x1,
            CliAspect::Landscape16x9 => Self::Landscape16x9,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliFill {
    Crop,
    BlurFill,
    Solid,
}

impl From<CliFill> for FillMode {
    fn from(v: CliFill) -> Self {
        match v {
            CliFill::Crop => Self::Crop,
            CliFill::BlurFill => Self::BlurFill,
            CliFill::Solid => Self::SolidColor,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliExportFormat {
    Mp4H264,
    Mp4H265,
    WebmVp9,
    SoftSubMkv,
    AssOnly,
    SrtOnly,
}

impl From<CliExportFormat> for ExportFormat {
    fn from(v: CliExportFormat) -> Self {
        match v {
            CliExportFormat::Mp4H264 => Self::Mp4H264,
            CliExportFormat::Mp4H265 => Self::Mp4H265,
            CliExportFormat::WebmVp9 => Self::WebmVp9,
            CliExportFormat::SoftSubMkv => Self::SoftSubMkv,
            CliExportFormat::AssOnly => Self::AssOnly,
            CliExportFormat::SrtOnly => Self::SrtOnly,
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        None => {
            ui::run_gui(
                cli.url,
                cli.video,
                cli.sub,
                cli.cookies.map(Into::into),
                cli.impersonate.map(Into::into),
                cli.control_dir,
                cli.ipc_socket,
            );
            Ok(())
        }
        Some(Commands::Mcp { attach, socket }) => mcp::run_mcp_stdio_server(attach, socket),
        Some(Commands::Download {
            url,
            cookies,
            impersonate,
            soft_subs,
            out,
        }) => {
            let mut cb = |p: f32, msg: &str| eprintln!("[{:3.0}%] {}", p * 100.0, msg);
            let outcome = ingest::download_url(
                &url,
                cookies.into(),
                impersonate.into(),
                soft_subs,
                &out,
                &[],
                Some(&mut cb),
                None,
            )?;
            println!("video={}", outcome.video_path.display());
            println!("metadata={}", outcome.metadata_json_path.display());
            if let Some(sub) = outcome.soft_sub_path {
                println!("soft_sub={}", sub.display());
            }
            Ok(())
        }
        Some(Commands::Ocr {
            video,
            script,
            fps,
            out,
        }) => {
            let info = ingest::probe_video(&video)?;
            let mut cb = |p: f32, msg: &str| eprintln!("[{:3.0}%] {}", p * 100.0, msg);
            let mut events = ocr::run_video_ocr(
                &video,
                &info,
                script.into(),
                fps,
                &[],
                Some(&mut cb),
                None,
            )?;
            let _ = ocr::apply_physical_pre_arbitration(&mut events, info.width, info.height);
            subtitles::save_ocr_cache_yaml(&out, &info, &events)?;
            eprintln!("Salvo {} eventos em {}", events.len(), out.display());
            Ok(())
        }
        Some(Commands::Clean {
            video,
            ocr: ocr_path,
            method,
            dilation,
            out,
        }) => {
            let info = ingest::probe_video(&video)?;
            let events = subtitles::load_subtitle_file(&ocr_path)?;
            let mut cb = |p: f32, msg: &str| eprintln!("[{:3.0}%] {}", p * 100.0, msg);
            let cleaned = inpaint::clean_hardsubs(
                &video,
                &out,
                &info,
                &events,
                method.into(),
                dilation,
                true,
                Some(&mut cb),
                None,
            )?;
            eprintln!("Vídeo limpo salvo em {}", cleaned.display());
            Ok(())
        }
        Some(Commands::Translate {
            ocr: ocr_path,
            meta,
            video,
            model,
            gguf,
            mmproj,
            lang,
            out,
        }) => {
            let mut events = subtitles::load_subtitle_file(&ocr_path)?;
            let metadata: VideoMetadata = if let Some(mp) = meta {
                let raw = std::fs::read_to_string(&mp)
                    .with_context(|| format!("Falha ao ler metadata {}", mp.display()))?;
                serde_json::from_str(&raw)?
            } else {
                VideoMetadata::default()
            };

            let (video_w, video_h, keyframes) = if let Some(ref vp) = video {
                let info = ingest::probe_video(vp)?;
                let kf_dir = std::env::temp_dir().join("clip-auto-translate-cli-kf");
                let kfs = ingest::extract_keyframes(vp, info.duration_sec, 4, &kf_dir)
                    .unwrap_or_default();
                (info.width, info.height, kfs)
            } else {
                (1280, 720, Vec::new())
            };

            let selection = if let Some(g) = gguf {
                let mm = mmproj.or_else(|| detect_companion_mmproj(&g));
                ModelSelection::CustomLocal {
                    gguf_path: g,
                    mmproj_path: mm,
                }
            } else {
                ModelSelection::Preset(model.into())
            };

            let mut cb = |p: f32, msg: &str| eprintln!("[{:3.0}%] {}", p * 100.0, msg);
            let (brief, translations, secs) = llm::run_two_pass_translation(
                &events,
                &metadata,
                video_w,
                &keyframes,
                None,
                &selection,
                lang.into(),
                EditorialProfile::ShortFormMobile,
                0.25,
                Some(&mut cb),
                None,
            )?;

            for (id, txt) in translations {
                if let Some(ev) = events.iter_mut().find(|e| e.id == id) {
                    ev.translated_text = txt;
                }
            }

            let ext = out
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("ass")
                .to_ascii_lowercase();
            match ext.as_str() {
                "yml" | "yaml" => {
                    let info = model::VideoInfo {
                        width: video_w,
                        height: video_h,
                        ..Default::default()
                    };
                    subtitles::save_ocr_cache_yaml(&out, &info, &events)?;
                }
                "srt" => subtitles::save_srt_file(&out, &events)?,
                _ => {
                    let mut style = StyleConfig::default();
                    style.font_size = StyleConfig::base_font_size_for_video(video_w, video_h);
                    style.margin_h = (video_w as f32 * 0.06).round() as u32;
                    ass::save_ass_file(
                        &out,
                        &events,
                        video_w,
                        video_h,
                        &style,
                        &ReframeConfig::default(),
                        CleanMethod::TemporalLama,
                    )?;
                }
            }
            eprintln!(
                "Tradução concluída em {:.1}s (VRAM liberada). Contexto: {} -> {}",
                secs,
                brief.topic,
                out.display()
            );
            Ok(())
        }
        Some(Commands::Dub {
            video,
            ocr,
            model,
            gguf,
            mmproj,
            kitten_emotions,
            emotions_only,
            preserve_bg,
            bg_volume,
            voice_sample,
            out,
        }) => {
            let info = ingest::probe_video(&video)?;
            let mut events = subtitles::load_subtitle_file(&ocr)?;
            let sess = model::create_session_dir()?;
            let mut cb = |p: f32, msg: &str| eprintln!("[{:3.0}%] {}", p * 100.0, msg);

            if emotions_only {
                let vocals_16k = sess.join("vocals_16k.wav");
                dubbing::mixer::extract_audio_16k_mono(&video, &vocals_16k)?;
                let n = dubbing::kitten_asr::analyze_clip_emotions(
                    &vocals_16k,
                    &mut events,
                    None,
                    &mut cb,
                    None,
                )?;
                if let Some(parent) = out.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                subtitles::save_ocr_cache_yaml(&out, &info, &events)?;
                let _ = std::fs::remove_dir_all(&sess);
                eprintln!("Kitten-ASR analisou {} blocos -> {}", n, out.display());
                return Ok(());
            }

            let style_preset: dubbing::tts_engine::TtsPreset = model.into();
            let selection = if let Some(g) = gguf {
                dubbing::tts_engine::TtsModelSelection::LocalFile {
                    model_path: g,
                    mmproj_path: mmproj,
                    style_preset,
                }
            } else {
                dubbing::tts_engine::TtsModelSelection::Preset(style_preset)
            };
            let cfg = dubbing::DubbingConfig {
                model: selection,
                use_kitten_emotions: kitten_emotions,
                preserve_background: preserve_bg,
                bg_volume: bg_volume.clamp(0.0, 1.0),
                voice_mode: match voice_sample {
                    Some(p) => dubbing::DubVoiceMode::CustomSample(p),
                    None => dubbing::DubVoiceMode::CloneOriginalSpeaker,
                },
            };
            let outcome = dubbing::run_dubbing_pipeline(
                &video,
                &info,
                &mut events,
                &sess,
                &cfg,
                None,
                &mut cb,
                None,
            )?;
            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::copy(&outcome.dubbed_mix_wav, &out)?;
            let _ = std::fs::remove_dir_all(&sess);
            eprintln!(
                "Dublagem PT-BR concluída ({} falas, {} emoções) -> {}",
                outcome.blocks_synthesized,
                outcome.emotions_detected,
                out.display()
            );
            Ok(())
        }
        Some(Commands::Export {
            video,
            ass: sub_path,
            reframe,
            fill,
            format,
            clean_method,
            crf,
            out,
        }) => {
            let info = ingest::probe_video(&video)?;
            let events = subtitles::load_subtitle_file(&sub_path)?;
            let reframe_cfg = ReframeConfig {
                aspect: reframe.into(),
                fill_mode: fill.into(),
                ..Default::default()
            };
            let (out_w, out_h) = reframe_cfg.output_dimensions(info.width, info.height);
            let mut style = StyleConfig::default();
            style.font_size = StyleConfig::base_font_size_for_video(out_w, out_h);
            style.margin_h = (out_w as f32 * 0.06).round() as u32;
            let export_cfg = ExportConfig {
                format: format.into(),
                crf,
                encoder: VideoEncoderChoice::CpuX264,
                include_audio: true,
                audio_track: model::ExportAudioTrack::Original,
            };
            let mut cb = |p: f32, msg: &str| eprintln!("[{:3.0}%] {}", p * 100.0, msg);
            exporter::export_project(
                &video,
                &out,
                &info,
                &events,
                &style,
                &reframe_cfg,
                clean_method.into(),
                &export_cfg,
                None,
                Some(&mut cb),
                None,
            )?;
            eprintln!("Exportado -> {}", out.display());
            Ok(())
        }
        Some(Commands::Pipeline {
            url,
            cookies,
            impersonate,
            script,
            clean_method,
            model,
            gguf,
            lang,
            out,
        }) => {
            let sess = model::create_session_dir()?;
            let mut cb = |p: f32, msg: &str| eprintln!("[{:3.0}%] {}", p * 100.0, msg);
            let dl = ingest::download_url(
                &url,
                cookies.into(),
                impersonate.into(),
                true,
                &sess.join("ingest"),
                &[],
                Some(&mut cb),
                None,
            )?;
            let info = ingest::probe_video(&dl.video_path)?;
            let (mut events, clean_vid) = if let Some(ref sub_p) = dl.soft_sub_path {
                (subtitles::load_subtitle_file(sub_p)?, dl.video_path.clone())
            } else {
                let mut evs = ocr::run_video_ocr(
                    &dl.video_path,
                    &info,
                    script.into(),
                    2.0,
                    &[],
                    Some(&mut cb),
                    None,
                )?;
                let _ = ocr::apply_physical_pre_arbitration(&mut evs, info.width, info.height);
                let c = inpaint::clean_hardsubs(
                    &dl.video_path,
                    &sess.join("clean.mp4"),
                    &info,
                    &evs,
                    clean_method.into(),
                    10,
                    true,
                    Some(&mut cb),
                    None,
                )?;
                (evs, c)
            };

            let kfs = ingest::extract_keyframes(
                &dl.video_path,
                info.duration_sec,
                4,
                &sess.join("keyframes"),
            )
            .unwrap_or_default();
            let selection = if let Some(g) = gguf {
                let mm = detect_companion_mmproj(&g);
                ModelSelection::CustomLocal {
                    gguf_path: g,
                    mmproj_path: mm,
                }
            } else {
                ModelSelection::Preset(model.into())
            };
            let (_brief, trans, _secs) = llm::run_two_pass_translation(
                &events,
                &dl.metadata,
                info.width,
                &kfs,
                None,
                &selection,
                lang.into(),
                EditorialProfile::ShortFormMobile,
                0.25,
                Some(&mut cb),
                None,
            )?;
            for (id, txt) in trans {
                if let Some(ev) = events.iter_mut().find(|e| e.id == id) {
                    ev.translated_text = txt;
                }
            }

            let mut style = StyleConfig::default();
            style.font_size = StyleConfig::base_font_size_for_video(info.width, info.height);
            style.margin_h = (info.width as f32 * 0.06).round() as u32;
            exporter::export_project(
                &clean_vid,
                &out,
                &info,
                &events,
                &style,
                &ReframeConfig::default(),
                clean_method.into(),
                &ExportConfig::default(),
                None,
                Some(&mut cb),
                None,
            )?;
            let _ = std::fs::remove_dir_all(&sess);
            eprintln!("Pipeline concluído -> {}", out.display());
            Ok(())
        }
    }
}
