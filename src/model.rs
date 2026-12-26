use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Snap a video dimension to an even positive integer >= 16 (required by H.264/yuv420p).
pub fn snap_even_dim(v: u32) -> u32 {
    let clamped = v.max(16);
    clamped - (clamped % 2)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AppScene {
    #[default]
    Ingest,
    DetectClean,
    TranslateAi,
    DubbingAi,
    StudioExport,
}

impl AppScene {
    pub const ALL: &'static [Self] = &[
        Self::Ingest,
        Self::DetectClean,
        Self::TranslateAi,
        Self::DubbingAi,
        Self::StudioExport,
    ];

    pub fn step_number(self) -> u8 {
        match self {
            Self::Ingest => 1,
            Self::DetectClean => 2,
            Self::TranslateAi => 3,
            Self::DubbingAi => 4,
            Self::StudioExport => 5,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Ingest => "Ingestão",
            Self::DetectClean => "Detecção & Limpeza",
            Self::TranslateAi => "Localização IA",
            Self::DubbingAi => "Dublagem IA",
            Self::StudioExport => "Estúdio & Export",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum WorkflowMode {
    #[default]
    StepByStep,
    ExpressAuto,
}

impl WorkflowMode {
    pub const ALL: &'static [Self] = &[Self::StepByStep, Self::ExpressAuto];

    pub fn label(self) -> &'static str {
        match self {
            Self::StepByStep => "Passo a Passo",
            Self::ExpressAuto => "Modo Expresso (1 Clique)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RgbaColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

#[allow(dead_code)]
impl RgbaColor {
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    pub fn from_rgb_u32(hex: u32, a: u8) -> Self {
        Self {
            r: ((hex >> 16) & 0xFF) as u8,
            g: ((hex >> 8) & 0xFF) as u8,
            b: (hex & 0xFF) as u8,
            a,
        }
    }

    pub fn to_rgb_u32(self) -> u32 {
        ((self.r as u32) << 16) | ((self.g as u32) << 8) | (self.b as u32)
    }

    pub fn to_hex(self) -> String {
        format!("#{:02X}{:02X}{:02X}", self.r, self.g, self.b)
    }

    pub fn from_hex(raw: &str, alpha: u8) -> Option<Self> {
        let s = raw.trim().trim_start_matches('#');
        if s.len() == 6 {
            let v = u32::from_str_radix(s, 16).ok()?;
            Some(Self::from_rgb_u32(v, alpha))
        } else if s.len() == 8 {
            let r = u8::from_str_radix(&s[0..2], 16).ok()?;
            let g = u8::from_str_radix(&s[2..4], 16).ok()?;
            let b = u8::from_str_radix(&s[4..6], 16).ok()?;
            let a = u8::from_str_radix(&s[6..8], 16).ok()?;
            Some(Self::new(r, g, b, a))
        } else {
            None
        }
    }

    /// Convert to ASS color format `&HAABBGGRR` where ASS alpha is inverted (`00` = opaque, `FF` = transparent).
    pub fn to_ass_color(self) -> String {
        let ass_a = 255u8.saturating_sub(self.a);
        format!("&H{:02X}{:02X}{:02X}{:02X}", ass_a, self.b, self.g, self.r)
    }

    /// Convert to ASS 3-byte BGR color `&HBBGGRR&` for inline `\c` / `\3c` / `\4c` tags.
    pub fn to_ass_bgr(self) -> String {
        format!("&H{:02X}{:02X}{:02X}&", self.b, self.g, self.r)
    }

    /// Convert alpha to ASS `\alpha&HXX&` byte (`00` = opaque, `FF` = transparent).
    pub fn to_ass_alpha_hex(self) -> String {
        let ass_a = 255u8.saturating_sub(self.a);
        format!("&H{:02X}&", ass_a)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum BrowserCookieChoice {
    None,
    #[default]
    Firefox,
    Chrome,
    Chromium,
    Brave,
    Edge,
    Opera,
    Vivaldi,
}

impl BrowserCookieChoice {
    pub const ALL: &'static [Self] = &[
        Self::None,
        Self::Firefox,
        Self::Chrome,
        Self::Chromium,
        Self::Brave,
        Self::Edge,
        Self::Opera,
        Self::Vivaldi,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "Nenhum",
            Self::Firefox => "Firefox",
            Self::Chrome => "Chrome",
            Self::Chromium => "Chromium",
            Self::Brave => "Brave",
            Self::Edge => "Edge",
            Self::Opera => "Opera",
            Self::Vivaldi => "Vivaldi",
        }
    }

    pub fn yt_dlp_arg(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Firefox => Some("firefox"),
            Self::Chrome => Some("chrome"),
            Self::Chromium => Some("chromium"),
            Self::Brave => Some("brave"),
            Self::Edge => Some("edge"),
            Self::Opera => Some("opera"),
            Self::Vivaldi => Some("vivaldi"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ImpersonateMode {
    #[default]
    Auto,
    Chrome,
    Off,
}

impl ImpersonateMode {
    pub const ALL: &'static [Self] = &[Self::Auto, Self::Chrome, Self::Off];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Chrome => "Chrome",
            Self::Off => "Desligado",
        }
    }

    pub fn should_impersonate_chrome(self, url: &str) -> bool {
        match self {
            Self::Chrome => true,
            Self::Off => false,
            Self::Auto => {
                let lower = url.to_ascii_lowercase();
                lower.contains("reddit.com")
                    || lower.contains("redd.it")
                    || lower.contains("tiktok.com")
                    || lower.contains("instagram.com")
                    || lower.contains("x.com")
                    || lower.contains("twitter.com")
                    || lower.contains("bilibili.com")
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum OcrScriptPack {
    #[default]
    Latin,
    CjkMultilingual,
}

impl OcrScriptPack {
    pub const ALL: &'static [Self] = &[Self::Latin, Self::CjkMultilingual];

    pub fn label(self) -> &'static str {
        match self {
            Self::Latin => "Latim (EN/ES/PT)",
            Self::CjkMultilingual => "CJK + Latim (JP/ZH/KO)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CleanMethod {
    #[default]
    MiganTight,
    TemporalLama,
    LamaPerFrame,
    PatchMatch,
    AssBackdrop,
    UpstreamVsrUv,
}

#[allow(dead_code)]
impl CleanMethod {
    pub const ALL: &'static [Self] = &[
        Self::MiganTight,
        Self::TemporalLama,
        Self::PatchMatch,
        Self::AssBackdrop,
        Self::UpstreamVsrUv,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::MiganTight => "MI-GAN IA (Contorno)",
            Self::TemporalLama => "LaMa IA (Contorno)",
            Self::LamaPerFrame => "LaMa Frame",
            Self::PatchMatch => "PatchMatch CPU",
            Self::AssBackdrop => "Backdrop ASS",
            Self::UpstreamVsrUv => "VSR uv (ProPainter)",
        }
    }

    pub fn requires_video_rewrite(self) -> bool {
        !matches!(self, Self::AssBackdrop)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum VramState {
    #[default]
    Idle,
    VsrOnnx,
    LlmVulkan,
    TtsVulkan,
    FfmpegExport,
}

impl VramState {
    pub fn badge_label(self) -> &'static str {
        match self {
            Self::Idle => "VRAM: Livre",
            Self::VsrOnnx => "VRAM: VSR/ONNX",
            Self::LlmVulkan => "VRAM: LLM Vulkan",
            Self::TtsVulkan => "VRAM: TTS Vulkan",
            Self::FfmpegExport => "Encode: FFmpeg",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoiKind {
    Include,
    Exclude,
}

/// Normalized [0.0..1.0] region of interest on the source video frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoiBox {
    pub kind: RoiKind,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl RoiBox {
    pub fn normalized(kind: RoiKind, a_x: f32, a_y: f32, b_x: f32, b_y: f32) -> Self {
        Self {
            kind,
            x0: a_x.min(b_x).clamp(0.0, 1.0),
            y0: a_y.min(b_y).clamp(0.0, 1.0),
            x1: a_x.max(b_x).clamp(0.0, 1.0),
            y1: a_y.max(b_y).clamp(0.0, 1.0),
        }
    }

    pub fn contains_center(&self, cx_norm: f32, cy_norm: f32) -> bool {
        cx_norm >= self.x0 && cx_norm <= self.x1 && cy_norm >= self.y0 && cy_norm <= self.y1
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_sec: f64,
    pub has_audio: bool,
    pub codec_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SoftSubTrack {
    pub lang: String,
    pub is_auto: bool,
    pub ext: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VideoMetadata {
    pub source_url: Option<String>,
    pub title: String,
    pub description: String,
    pub uploader: String,
    pub tags: Vec<String>,
    pub duration_sec: f64,
    pub available_soft_subs: Vec<SoftSubTrack>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum EditorialProfile {
    #[default]
    ShortFormMobile,
    FaithfulMirror,
    ClassicCinema,
}

impl EditorialProfile {
    pub const ALL: &'static [Self] = &[
        Self::ShortFormMobile,
        Self::FaithfulMirror,
        Self::ClassicCinema,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::ShortFormMobile => "Short-form 9:16",
            Self::FaithfulMirror => "Espelho 1:1",
            Self::ClassicCinema => "Cinema",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "short_form_mobile" | "short-form" | "shortform" | "mobile" | "9:16" => {
                Some(Self::ShortFormMobile)
            }
            "faithful_mirror" | "faithful" | "mirror" | "1:1" => Some(Self::FaithfulMirror),
            "classic_cinema" | "cinema" | "classic" => Some(Self::ClassicCinema),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RevealStep {
    pub start_ms: u64,
    /// Cumulative fraction of full text revealed by this step in `(0.0..=1.0]`.
    pub progress: f32,
    /// Active bounding box up to this step in source video pixels (used for surgical cleaning).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox_px: Option<[u32; 4]>,
}

/// Structured emotion & delivery direction extracted from the original audio by Kitten-ASR.
/// Used strictly to direct expressive PT-BR TTS dubbing — NEVER injected into subtitle files.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct DubEmotionProfile {
    /// Dominant emotion tag (e.g. `"angry"`, `"excited"`, `"sad"`, `"happy"`, `"fearful"`, `"surprised"`, `"disgusted"`, `"neutral"`).
    #[serde(default)]
    pub primary_emotion: String,
    /// Delivery style tags (e.g. `"whispering"`, `"shouting"`, `"sarcastic"`).
    #[serde(default)]
    pub deliveries: Vec<String>,
    /// Non-verbal vocalizations (e.g. `"laugh"`, `"sigh"`, `"gasp"`, `"crying"`, `"chuckle"`).
    #[serde(default)]
    pub non_verbals: Vec<String>,
    /// Emphasized source words extracted from `((...))` markers.
    #[serde(default)]
    pub emphasized_words: Vec<String>,
    /// Number of pause markers detected inside this block.
    #[serde(default)]
    pub pause_count: usize,
    /// Raw enriched Kitten-ASR transcript for user inspection / debugging.
    #[serde(default)]
    pub raw_enriched: String,
}

impl DubEmotionProfile {
    #[allow(dead_code)]
    pub fn is_expressive(&self) -> bool {
        (!self.primary_emotion.is_empty() && self.primary_emotion != "neutral")
            || !self.deliveries.is_empty()
            || !self.non_verbals.is_empty()
            || !self.emphasized_words.is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubtitleEvent {
    pub id: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub raw_text: String,
    #[serde(default)]
    pub translated_text: String,
    #[serde(default = "default_confidence")]
    pub confidence: f32,
    /// Bounding box in source video pixels: `[xmin, ymin, xmax, ymax]`.
    #[serde(default)]
    pub bbox_px: Option<[u32; 4]>,
    /// Exact per-line bounding boxes inside a multi-line block (enables tight T-shaped masks!).
    #[serde(default)]
    pub line_bboxes_px: Vec<[u32; 4]>,
    /// Estimated ASS `Fontsize` in source video pixels calibrated 1:1 for `libass` cap height.
    #[serde(default)]
    pub estimated_font_px: Option<f32>,
    /// Dominant foreground color sampled from the original letters (e.g., `#FFFFFF`).
    #[serde(default)]
    pub fg_color: Option<RgbaColor>,
    /// Estimated bold/heavy weight of the original text block.
    #[serde(default)]
    pub bold_original: Option<bool>,
    /// Whether OCR detected a solid/rounded backdrop box behind this text block.
    #[serde(default)]
    pub has_box_bg: bool,
    /// Sampled backdrop box color when `has_box_bg` is true.
    #[serde(default)]
    pub box_bg_color: Option<RgbaColor>,
    /// Spatial region label (e.g., "Topo", "Centro", "Rodapé").
    #[serde(default)]
    pub block_label: String,
    /// Whether this detected block is active (users can disable false positives in Scene 2).
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Per-block manual font scale multiplier (`0.5..=2.0`, default `1.0`).
    #[serde(default = "default_one")]
    pub font_scale: f32,
    /// Per-block manual horizontal position offset in source video pixels.
    #[serde(default)]
    pub offset_x_px: i32,
    /// Per-block manual vertical position offset in source video pixels.
    #[serde(default)]
    pub offset_y_px: i32,
    /// Optional per-block horizontal text alignment override (`None` inherits global `StyleConfig::text_align`).
    #[serde(default)]
    pub text_align: Option<TextAlign>,
    /// Optional raw ASS override tags for this single event (e.g. `\an8\fs42`).
    #[serde(default)]
    pub ass_override: String,
    /// Mean frame-to-frame center displacement (in source px) measured during OCR tracking.
    #[serde(default)]
    pub motion_jitter_px: f32,
    /// Temporal luminance MAD (0..255) on letter-stroke pixels between consecutive OCR frames.
    /// Digital overlay captions stay locked near `0..5`; physical shirt/prop text shifts (`>= 12+`).
    #[serde(default)]
    pub pixel_instability: f32,
    /// Optional concise arbitration reason explaining why a block was auto-disabled
    /// (e.g. "IA: Estampa de roupa", "Auto: Marca d'água"). Cleared when manually re-enabled.
    #[serde(default)]
    pub filter_reason: Option<String>,
    /// Non-empty when OCR detected incremental/typewriter word-by-word text growth.
    /// Consolidates the whole sentence into 1 clean event while preserving creator pacing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reveal_steps: Vec<RevealStep>,
    /// Optional spoken PT-BR script override for AI dubbing (defaults to `translated_text` when empty).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub dub_script: String,
    /// Optional Kitten-ASR emotion/delivery profile strictly for AI dubbing direction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dub_emotion: Option<DubEmotionProfile>,
    /// Whether this block should be spoken in Scene 4 AI dubbing (independent of visual subtitle `enabled`).
    #[serde(default = "default_true")]
    pub dub_enabled: bool,
}

fn default_confidence() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

impl SubtitleEvent {
    pub fn display_text(&self) -> &str {
        if !self.translated_text.trim().is_empty() {
            &self.translated_text
        } else {
            &self.raw_text
        }
    }

    /// Text spoken by the PT-BR AI dubbing engine (falls back to `display_text()` when `dub_script` is empty).
    pub fn effective_dub_text(&self) -> &str {
        if !self.dub_script.trim().is_empty() {
            self.dub_script.trim()
        } else {
            self.display_text().trim()
        }
    }

    pub fn duration_sec(&self) -> f64 {
        self.end_ms.saturating_sub(self.start_ms) as f64 / 1000.0
    }

    /// Characters per second of the displayed text.
    pub fn cps(&self) -> f32 {
        let dur = self.duration_sec().max(0.25);
        (self.display_text().chars().count() as f64 / dur) as f32
    }

    /// Suggested character budget based on editorial profile, original text length, and duration.
    pub fn char_budget_for_profile(&self, video_w: u32, profile: EditorialProfile) -> usize {
        let en_chars = self
            .raw_text
            .chars()
            .filter(|&c| c != '\n' && c != '\r')
            .count()
            .max(6);
        let by_time = (self.duration_sec().max(0.8) * 18.0).round() as usize;
        let upper = ((en_chars as f32 * 1.35).ceil() as usize).clamp(72, 260);
        match profile {
            EditorialProfile::ShortFormMobile => {
                let target = ((en_chars as f32 * 1.15).round() as usize).clamp(14, upper);
                target.min(by_time.max(14)).clamp(14, upper)
            }
            EditorialProfile::FaithfulMirror | EditorialProfile::ClassicCinema => {
                let by_orig = ((en_chars as f32 * 1.38).round() as usize).clamp(20, 96);
                let by_box = if let Some([x0, _, x1, _]) = self.bbox_px {
                    let bw = x1.saturating_sub(x0).max(120) as f32;
                    let vw = video_w.max(320) as f32;
                    let ratio = (bw / vw).clamp(0.28, 0.95);
                    (ratio * 92.0).round() as usize
                } else {
                    84
                };
                by_orig.max(by_box).min(by_time.max(24)).clamp(20, 96)
            }
        }
    }

    /// Suggested character budget using the default short-form profile.
    #[allow(dead_code)]
    pub fn char_budget(&self, video_w: u32) -> usize {
        self.char_budget_for_profile(video_w, EditorialProfile::ShortFormMobile)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ContextBrief {
    pub topic: String,
    pub speakers: String,
    pub tone_register: String,
    pub visual_notes: String,
    pub glossary: Vec<(String, String)>,
    pub editable_summary: String,
}

impl ContextBrief {
    pub fn format_for_prompt(&self) -> String {
        if !self.editable_summary.trim().is_empty() {
            return self.editable_summary.trim().to_string();
        }
        let mut out = String::new();
        if !self.topic.is_empty() {
            out.push_str(&format!("Tema: {}\n", self.topic));
        }
        if !self.speakers.is_empty() {
            out.push_str(&format!("Interlocutores: {}\n", self.speakers));
        }
        if !self.tone_register.is_empty() {
            out.push_str(&format!("Tom/Registro: {}\n", self.tone_register));
        }
        if !self.visual_notes.is_empty() {
            out.push_str(&format!("Contexto Visual: {}\n", self.visual_notes));
        }
        if !self.glossary.is_empty() {
            out.push_str("Glossário:\n");
            for (src, dst) in &self.glossary {
                out.push_str(&format!("- {} => {}\n", src, dst));
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PalettePreset {
    #[default]
    CinemaAmber,
    CleanWhite,
    BroadcastBox,
    NeonCyan,
    EditorialWarm,
    HighContrastYellow,
}

impl PalettePreset {
    pub const ALL: &'static [Self] = &[
        Self::CinemaAmber,
        Self::CleanWhite,
        Self::BroadcastBox,
        Self::NeonCyan,
        Self::EditorialWarm,
        Self::HighContrastYellow,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::CinemaAmber => "Cinema Âmbar",
            Self::CleanWhite => "Branco Limpo",
            Self::BroadcastBox => "Broadcast Box",
            Self::NeonCyan => "Ciano Studio",
            Self::EditorialWarm => "Editorial",
            Self::HighContrastYellow => "Amarelo Clássico",
        }
    }

    pub fn apply_to(self, style: &mut StyleConfig) {
        match self {
            Self::CinemaAmber => {
                style.primary_color = RgbaColor::new(250, 242, 224, 255);
                style.outline_color = RgbaColor::new(14, 16, 22, 255);
                style.shadow_color = RgbaColor::new(0, 0, 0, 175);
                style.backdrop_color = RgbaColor::new(12, 14, 20, 195);
                style.outline_width = 2.6;
                style.shadow_depth = 1.6;
                style.ass_fx.vector_backdrop = false;
            }
            Self::CleanWhite => {
                style.primary_color = RgbaColor::new(255, 255, 255, 255);
                style.outline_color = RgbaColor::new(10, 12, 16, 255);
                style.shadow_color = RgbaColor::new(0, 0, 0, 160);
                style.backdrop_color = RgbaColor::new(10, 12, 16, 180);
                style.outline_width = 2.4;
                style.shadow_depth = 1.4;
                style.ass_fx.vector_backdrop = false;
            }
            Self::BroadcastBox => {
                style.primary_color = RgbaColor::new(248, 250, 252, 255);
                style.outline_color = RgbaColor::new(12, 14, 18, 255);
                style.shadow_color = RgbaColor::new(0, 0, 0, 120);
                style.backdrop_color = RgbaColor::new(12, 15, 22, 225);
                style.outline_width = 1.2;
                style.shadow_depth = 0.0;
                style.ass_fx.vector_backdrop = true;
                style.ass_fx.backdrop_radius = 10.0;
            }
            Self::NeonCyan => {
                style.primary_color = RgbaColor::new(230, 248, 255, 255);
                style.outline_color = RgbaColor::new(12, 42, 68, 255);
                style.shadow_color = RgbaColor::new(4, 16, 28, 200);
                style.backdrop_color = RgbaColor::new(8, 20, 34, 205);
                style.outline_width = 2.8;
                style.shadow_depth = 1.8;
            }
            Self::EditorialWarm => {
                style.primary_color = RgbaColor::new(245, 236, 220, 255);
                style.outline_color = RgbaColor::new(28, 22, 18, 255);
                style.shadow_color = RgbaColor::new(0, 0, 0, 165);
                style.backdrop_color = RgbaColor::new(24, 19, 16, 215);
                style.outline_width = 1.8;
                style.shadow_depth = 1.2;
                style.ass_fx.vector_backdrop = true;
                style.ass_fx.backdrop_radius = 6.0;
            }
            Self::HighContrastYellow => {
                style.primary_color = RgbaColor::new(255, 224, 72, 255);
                style.outline_color = RgbaColor::new(10, 10, 12, 255);
                style.shadow_color = RgbaColor::new(0, 0, 0, 200);
                style.backdrop_color = RgbaColor::new(10, 10, 12, 210);
                style.outline_width = 2.8;
                style.shadow_depth = 1.8;
                style.ass_fx.vector_backdrop = false;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TextAlign {
    Left,
    #[default]
    Center,
    Right,
    Justify,
}

impl TextAlign {
    pub const ALL: &'static [Self] = &[Self::Left, Self::Center, Self::Right, Self::Justify];

    pub fn label(self) -> &'static str {
        match self {
            Self::Left => "Esq",
            Self::Center => "Centro",
            Self::Right => "Dir",
            Self::Justify => "Justif",
        }
    }

    /// Map `(vertical band from ASS numpad 1..=9, horizontal TextAlign)` into ASS `\an1..=9`.
    pub fn ass_numpad_for_band(self, base_alignment: u8) -> u8 {
        let band_base = match base_alignment {
            7..=9 => 7,
            4..=6 => 4,
            _ => 1,
        };
        match self {
            Self::Left => band_base,
            Self::Center | Self::Justify => band_base + 1,
            Self::Right => band_base + 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PositionMode {
    #[default]
    FollowOriginalBBox,
    GlobalAligned,
}

impl PositionMode {
    pub const ALL: &'static [Self] = &[Self::FollowOriginalBBox, Self::GlobalAligned];

    pub fn label(self) -> &'static str {
        match self {
            Self::FollowOriginalBBox => "Seguir BBox Original",
            Self::GlobalAligned => "Posição Global",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssFxConfig {
    /// Draw a rounded ASS vector `\p1` backdrop behind subtitles (or over original bbox).
    pub vector_backdrop: bool,
    pub backdrop_padding_x: f32,
    pub backdrop_padding_y: f32,
    pub backdrop_radius: f32,
    /// Fade-in / fade-out duration in milliseconds (`\fad(in,out)`).
    pub fade_in_ms: u32,
    pub fade_out_ms: u32,
    /// Subtle scale pop-in transition (`\t`).
    pub subtle_pop: bool,
    /// Optional global custom ASS override tags prepended to every dialogue line.
    pub global_raw_tags: String,
}

impl Default for AssFxConfig {
    fn default() -> Self {
        Self {
            vector_backdrop: false,
            backdrop_padding_x: 16.0,
            backdrop_padding_y: 8.0,
            backdrop_radius: 10.0,
            fade_in_ms: 90,
            fade_out_ms: 80,
            subtle_pop: false,
            global_raw_tags: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleConfig {
    pub font_family: String,
    pub font_size: f32,
    pub bold: bool,
    pub italic: bool,
    pub letter_spacing: f32,
    pub primary_color: RgbaColor,
    pub outline_color: RgbaColor,
    pub shadow_color: RgbaColor,
    pub backdrop_color: RgbaColor,
    pub outline_width: f32,
    pub shadow_depth: f32,
    /// ASS numpad alignment 1..=9 (2 = bottom-center, 8 = top-center, 5 = middle-center).
    pub alignment: u8,
    /// Horizontal text alignment (`Left`, `Center`, `Right`, `Justify`) applied in both preview and ASS.
    #[serde(default)]
    pub text_align: TextAlign,
    pub margin_h: u32,
    pub margin_v: u32,
    pub position_mode: PositionMode,
    /// Editorial etiquette profile balancing mobile readability vs 1:1 mirror vs cinema style.
    #[serde(default)]
    pub editorial_profile: EditorialProfile,
    /// Automatically scale font size per block from detected OCR bbox height & video dimensions.
    #[serde(default = "default_true")]
    pub auto_scale_from_bbox: bool,
    /// Mirror original text color and weight per block when detected by OCR.
    #[serde(default = "default_true")]
    pub match_original_typography: bool,
    /// When true, inpainting erases the full original solid pill backdrop via color-gated mask growth
    /// so `libass` draws a fresh pill sized cleanly to the localized PT-BR text.
    #[serde(default = "default_true")]
    pub replace_original_box_bg: bool,
    /// Show subtle 9:16 mobile Safe-Zone guides in the Studio preview (never exported to video).
    #[serde(default = "default_true")]
    pub show_safe_zone_guide: bool,
    pub ass_fx: AssFxConfig,
}

impl StyleConfig {
    /// Compute a comfortable proportional base font size (in visual EM pixels) for a video of `(w, h)`.
    /// Keeps vertical `9:16` clips crisp and prevents oversized overflow.
    pub fn base_font_size_for_video(w: u32, h: u32) -> f32 {
        let min_dim = w.min(h).max(320) as f32;
        (min_dim * 0.062).clamp(26.0, 72.0).round()
    }

    /// Resolve effective visual EM font size in output pixels for a specific `SubtitleEvent`.
    pub fn effective_font_size(&self, ev: &SubtitleEvent, out_w: u32, out_h: u32) -> f32 {
        let base = Self::base_font_size_for_video(out_w, out_h);
        let ev_scale = ev.font_scale.clamp(0.5, 2.0);
        let ceiling = (out_w.min(out_h) as f32 * 0.20).max(68.0);

        if self.editorial_profile == EditorialProfile::ClassicCinema {
            let user_mult = (self.font_size / 36.0).clamp(0.7, 1.8);
            return (base * user_mult * ev_scale).clamp(24.0, 80.0);
        }

        let mut size = if self.auto_scale_from_bbox {
            if let Some(est) = ev.estimated_font_px {
                let user_mult = (self.font_size / base.max(18.0)).clamp(0.55, 2.0);
                est * user_mult
            } else {
                self.font_size
            }
        } else {
            self.font_size
        };

        size *= ev_scale;

        if self.editorial_profile == EditorialProfile::ShortFormMobile {
            // Mobile readability floor: never let localized text shrink to unreadable micro-text!
            let floor = if ev.has_box_bg || ev.estimated_font_px.unwrap_or(0.0) >= 36.0 {
                (out_h as f32 * 0.046).clamp(32.0, 68.0)
            } else {
                (out_h as f32 * 0.036).clamp(26.0, 52.0)
            };
            size = size.max(floor);
        }

        size.clamp(20.0, ceiling)
    }
}

impl Default for StyleConfig {
    fn default() -> Self {
        let mut s = Self {
            font_family: "Noto Sans".into(),
            font_size: 36.0,
            bold: true,
            italic: false,
            letter_spacing: 0.4,
            primary_color: RgbaColor::new(250, 242, 224, 255),
            outline_color: RgbaColor::new(14, 16, 22, 255),
            shadow_color: RgbaColor::new(0, 0, 0, 175),
            backdrop_color: RgbaColor::new(12, 14, 20, 205),
            outline_width: 2.6,
            shadow_depth: 1.6,
            alignment: 2,
            text_align: TextAlign::Center,
            margin_h: 40,
            margin_v: 44,
            position_mode: PositionMode::FollowOriginalBBox,
            editorial_profile: EditorialProfile::ShortFormMobile,
            auto_scale_from_bbox: true,
            match_original_typography: true,
            replace_original_box_bg: true,
            show_safe_zone_guide: true,
            ass_fx: AssFxConfig::default(),
        };
        PalettePreset::CinemaAmber.apply_to(&mut s);
        s
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AspectPreset {
    #[default]
    Original,
    Portrait9x16,
    Square1x1,
    Landscape16x9,
    Custom,
}

impl AspectPreset {
    pub const ALL: &'static [Self] = &[
        Self::Original,
        Self::Portrait9x16,
        Self::Square1x1,
        Self::Landscape16x9,
        Self::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Original => "Original",
            Self::Portrait9x16 => "9:16",
            Self::Square1x1 => "1:1",
            Self::Landscape16x9 => "16:9",
            Self::Custom => "Custom",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum FillMode {
    #[default]
    Crop,
    BlurFill,
    SolidColor,
}

impl FillMode {
    pub const ALL: &'static [Self] = &[Self::Crop, Self::BlurFill, Self::SolidColor];

    pub fn label(self) -> &'static str {
        match self {
            Self::Crop => "Crop / Preencher",
            Self::BlurFill => "Blur-Fill",
            Self::SolidColor => "Cor Sólida",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReframeConfig {
    pub aspect: AspectPreset,
    pub custom_w: u32,
    pub custom_h: u32,
    pub fill_mode: FillMode,
    /// Pan offset normalized [-1.0 .. 1.0].
    pub pan_x: f32,
    pub pan_y: f32,
    /// Zoom factor >= 1.0.
    pub zoom: f32,
    pub fill_color: RgbaColor,
}

impl Default for ReframeConfig {
    fn default() -> Self {
        Self {
            aspect: AspectPreset::Original,
            custom_w: 1080,
            custom_h: 1920,
            fill_mode: FillMode::Crop,
            pan_x: 0.0,
            pan_y: 0.0,
            zoom: 1.0,
            fill_color: RgbaColor::new(10, 11, 14, 255),
        }
    }
}

impl ReframeConfig {
    /// Resolve final output `(width, height)` in even pixels given source video dimensions.
    pub fn output_dimensions(&self, src_w: u32, src_h: u32) -> (u32, u32) {
        let sw = snap_even_dim(src_w.max(320));
        let sh = snap_even_dim(src_h.max(240));
        match self.aspect {
            AspectPreset::Original => (sw, sh),
            AspectPreset::Portrait9x16 => (1080, 1920),
            AspectPreset::Square1x1 => (1080, 1080),
            AspectPreset::Landscape16x9 => (1920, 1080),
            AspectPreset::Custom => (snap_even_dim(self.custom_w), snap_even_dim(self.custom_h)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ExportFormat {
    #[default]
    Mp4H264,
    Mp4H265,
    WebmVp9,
    SoftSubMkv,
    AssOnly,
    SrtOnly,
}

impl ExportFormat {
    pub const ALL: &'static [Self] = &[
        Self::Mp4H264,
        Self::Mp4H265,
        Self::WebmVp9,
        Self::SoftSubMkv,
        Self::AssOnly,
        Self::SrtOnly,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Mp4H264 => "MP4 H.264",
            Self::Mp4H265 => "MP4 H.265",
            Self::WebmVp9 => "WebM VP9",
            Self::SoftSubMkv => "MKV Soft-Sub",
            Self::AssOnly => "Só .ASS",
            Self::SrtOnly => "Só .SRT",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Mp4H264 | Self::Mp4H265 => "mp4",
            Self::WebmVp9 => "webm",
            Self::SoftSubMkv => "mkv",
            Self::AssOnly => "ass",
            Self::SrtOnly => "srt",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum VideoEncoderChoice {
    #[default]
    CpuX264,
    Nvenc,
    Vaapi,
}

impl VideoEncoderChoice {
    pub const ALL: &'static [Self] = &[Self::CpuX264, Self::Nvenc, Self::Vaapi];

    pub fn label(self) -> &'static str {
        match self {
            Self::CpuX264 => "CPU (libx264)",
            Self::Nvenc => "NVIDIA NVENC",
            Self::Vaapi => "VA-API",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ExportAudioTrack {
    #[default]
    Original,
    DubbedPtBr,
    Mute,
}

impl ExportAudioTrack {
    pub const ALL: &'static [Self] = &[Self::DubbedPtBr, Self::Original, Self::Mute];

    pub fn label(self) -> &'static str {
        match self {
            Self::DubbedPtBr => "Dublado PT-BR",
            Self::Original => "Original",
            Self::Mute => "Sem áudio",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportConfig {
    pub format: ExportFormat,
    pub crf: u32,
    pub encoder: VideoEncoderChoice,
    pub include_audio: bool,
    #[serde(default)]
    pub audio_track: ExportAudioTrack,
}

impl Default for ExportConfig {
    fn default() -> Self {
        Self {
            format: ExportFormat::Mp4H264,
            crf: 19,
            encoder: VideoEncoderChoice::CpuX264,
            include_audio: true,
            audio_track: ExportAudioTrack::Original,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub default_cookies: BrowserCookieChoice,
    pub default_impersonate: ImpersonateMode,
    pub custom_gguf_path: Option<PathBuf>,
    pub custom_mmproj_path: Option<PathBuf>,
    pub retain_session_cache: bool,
    pub ocr_sample_fps: f32,
    pub mask_dilation_px: u32,
    pub keyframe_count: usize,
    pub llm_temperature: f32,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            default_cookies: BrowserCookieChoice::Firefox,
            default_impersonate: ImpersonateMode::Auto,
            custom_gguf_path: None,
            custom_mmproj_path: None,
            retain_session_cache: false,
            ocr_sample_fps: 2.0,
            mask_dilation_px: 10,
            keyframe_count: 4,
            llm_temperature: 0.25,
        }
    }
}

/// Application persistent data directory (`~/.local/share/clip-auto-translate`).
pub fn data_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("clip-auto-translate")
}

/// Sibling LRC-Kara data directory (`~/.local/share/lrc-kara`) for zero-copy model/runtime reuse.
pub fn lrc_kara_data_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("lrc-kara")
}

/// Sibling Kitten-ASR accessibility data directory (`~/.local/share/kitten-discord-accessibility`)
/// for zero-copy reuse of the ONNX Enhanced emotion model when already installed.
pub fn kitten_discord_data_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("kitten-discord-accessibility")
}

pub fn gguf_models_dir() -> PathBuf {
    data_dir().join("models").join("gguf")
}

pub fn tts_models_dir() -> PathBuf {
    data_dir().join("models").join("tts")
}

pub fn onnx_models_dir() -> PathBuf {
    data_dir().join("models").join("onnx")
}

pub fn runtime_dir() -> PathBuf {
    data_dir().join("runtime")
}

pub fn presets_dir() -> PathBuf {
    data_dir().join("presets")
}

pub fn config_path() -> PathBuf {
    data_dir().join("config.json")
}

pub fn load_app_config() -> AppConfig {
    let p = config_path();
    std::fs::read_to_string(p)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_app_config(cfg: &AppConfig) -> anyhow::Result<()> {
    let p = config_path();
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(p, serde_json::to_string_pretty(cfg)?)?;
    Ok(())
}

/// Create a unique ephemeral session workspace under `/tmp/clip-auto-translate/<job-id>`.
pub fn create_session_dir() -> anyhow::Result<PathBuf> {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let pid = std::process::id();
    let dir = std::env::temp_dir()
        .join("clip-auto-translate")
        .join(format!("job-{}-{}", pid, ts));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ass_color_conversion() {
        // Pure white opaque -> &H00FFFFFF
        let w = RgbaColor::new(255, 255, 255, 255);
        assert_eq!(w.to_ass_color(), "&H00FFFFFF");

        // Pure red half alpha -> ASS alpha ~0x80, BGR = 0000FF
        let r = RgbaColor::new(255, 0, 0, 128);
        assert_eq!(r.to_ass_color(), "&H7F0000FF");
        assert_eq!(r.to_ass_bgr(), "&H0000FF&");
    }

    #[test]
    fn test_impersonate_auto_domains() {
        assert!(ImpersonateMode::Auto.should_impersonate_chrome("https://www.reddit.com/r/rust/comments/123"));
        assert!(ImpersonateMode::Auto.should_impersonate_chrome("https://v.redd.it/abc"));
        assert!(!ImpersonateMode::Auto.should_impersonate_chrome("https://www.youtube.com/watch?v=123"));
        assert!(ImpersonateMode::Chrome.should_impersonate_chrome("https://www.youtube.com/watch?v=123"));
        assert!(!ImpersonateMode::Off.should_impersonate_chrome("https://www.reddit.com/r/rust/"));
    }

    #[test]
    fn test_reframe_dimensions_even() {
        let mut r = ReframeConfig::default();
        assert_eq!(r.output_dimensions(1281, 721), (1280, 720));
        r.aspect = AspectPreset::Portrait9x16;
        assert_eq!(r.output_dimensions(1920, 1080), (1080, 1920));
        r.aspect = AspectPreset::Custom;
        r.custom_w = 501;
        r.custom_h = 889;
        assert_eq!(r.output_dimensions(1920, 1080), (500, 888));
    }
}
