use crate::model::{
    gguf_models_dir, lrc_kara_data_dir, runtime_dir, ContextBrief, EditorialProfile, SubtitleEvent,
    VideoInfo, VideoMetadata,
};
use anyhow::{anyhow, Context, Result};
use base64::Engine;
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::TcpListener;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tar::Archive;

const LLAMA_BIN_NAME: &str = "llama-server";
const FALLBACK_LLAMA_VULKAN_URL: &str =
    "https://github.com/ggml-org/llama.cpp/releases/download/b13417/llama-b13417-bin-ubuntu-vulkan-x64.tar.gz";

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ModelPreset {
    #[default]
    Qwen35_4B,
    Gemma4_E2B,
    Gemma4_E4B,
    Qwen35_2B,
}

#[allow(dead_code)]
impl ModelPreset {
    pub const ALL: &'static [Self] = &[
        Self::Qwen35_4B,
        Self::Gemma4_E2B,
        Self::Gemma4_E4B,
        Self::Qwen35_2B,
    ];

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Qwen35_4B => "Qwen3.5-4B",
            Self::Gemma4_E2B => "Gemma-4-E2B",
            Self::Gemma4_E4B => "Gemma-4-E4B",
            Self::Qwen35_2B => "Qwen3.5-2B",
        }
    }

    pub fn detail_label(self) -> &'static str {
        match self {
            Self::Qwen35_4B => "Qwen3.5-4B · Q4_K_M · 2.74 GB (Recomendado 6GB)",
            Self::Gemma4_E2B => "Gemma-4-E2B · Q4_K_M · 3.11 GB (Multimodal)",
            Self::Gemma4_E4B => "Gemma-4-E4B · Q4_K_M · 4.98 GB (Alta Precisão)",
            Self::Qwen35_2B => "Qwen3.5-2B · Q4_K_M · 1.28 GB (Leve / CPU)",
        }
    }

    pub fn filename(self) -> &'static str {
        match self {
            Self::Qwen35_4B => "Qwen3.5-4B-Q4_K_M.gguf",
            Self::Gemma4_E2B => "gemma-4-E2B-it-Q4_K_M.gguf",
            Self::Gemma4_E4B => "gemma-4-E4B-it-Q4_K_M.gguf",
            Self::Qwen35_2B => "Qwen3.5-2B-Q4_K_M.gguf",
        }
    }

    pub fn download_url(self) -> &'static str {
        match self {
            Self::Qwen35_4B => {
                "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf"
            }
            Self::Gemma4_E2B => {
                "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf"
            }
            Self::Gemma4_E4B => {
                "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf"
            }
            Self::Qwen35_2B => {
                "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf"
            }
        }
    }

    pub fn mmproj_filename(self) -> Option<&'static str> {
        match self {
            Self::Qwen35_4B => Some("Qwen3.5-4B-mmproj-F16.gguf"),
            Self::Gemma4_E2B => Some("gemma-4-E2B-mmproj-F16.gguf"),
            Self::Gemma4_E4B => Some("gemma-4-E4B-mmproj-F16.gguf"),
            Self::Qwen35_2B => None,
        }
    }

    pub fn mmproj_download_url(self) -> Option<&'static str> {
        match self {
            Self::Qwen35_4B => {
                Some("https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/mmproj-F16.gguf")
            }
            Self::Gemma4_E2B => {
                Some("https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/mmproj-F16.gguf")
            }
            Self::Gemma4_E4B => {
                Some("https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/mmproj-F16.gguf")
            }
            Self::Qwen35_2B => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSelection {
    Preset(ModelPreset),
    CustomLocal {
        gguf_path: PathBuf,
        mmproj_path: Option<PathBuf>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TargetLang {
    #[default]
    PtBr,
    En,
    Es,
}

impl TargetLang {
    pub const ALL: &'static [Self] = &[Self::PtBr, Self::En, Self::Es];

    pub fn label(self) -> &'static str {
        match self {
            Self::PtBr => "PT-BR",
            Self::En => "EN",
            Self::Es => "ES",
        }
    }

    pub fn full_name(self) -> &'static str {
        match self {
            Self::PtBr => "Português do Brasil (PT-BR)",
            Self::En => "English",
            Self::Es => "Español",
        }
    }
}

pub struct DownloadProgress {
    pub bytes_done: AtomicU64,
    pub bytes_total: AtomicU64,
    pub cancelled: AtomicBool,
}

#[allow(dead_code)]
impl DownloadProgress {
    pub fn new(approx_total: u64) -> Arc<Self> {
        Arc::new(Self {
            bytes_done: AtomicU64::new(0),
            bytes_total: AtomicU64::new(approx_total),
            cancelled: AtomicBool::new(false),
        })
    }

    pub fn fraction(&self) -> f32 {
        let tot = self.bytes_total.load(Ordering::Relaxed);
        if tot == 0 {
            return 0.0;
        }
        (self.bytes_done.load(Ordering::Relaxed) as f64 / tot as f64).clamp(0.0, 1.0) as f32
    }

    pub fn summary(&self) -> String {
        let done = self.bytes_done.load(Ordering::Relaxed) as f64 / 1_048_576.0;
        let tot = self.bytes_total.load(Ordering::Relaxed) as f64 / 1_048_576.0;
        if tot > 0.0 {
            format!("{:.1} / {:.1} MB ({:.0}%)", done, tot, self.fraction() * 100.0)
        } else {
            format!("{:.1} MB", done)
        }
    }
}

/// Resolve a preset `.gguf` path, checking our own dir first and then `~/.local/share/lrc-kara/models/`.
pub fn resolve_preset_model_path(preset: ModelPreset) -> Option<PathBuf> {
    let own = gguf_models_dir().join(preset.filename());
    if is_valid_gguf(&own) {
        return Some(own);
    }
    let lrc_kara = lrc_kara_data_dir().join("models").join(preset.filename());
    if is_valid_gguf(&lrc_kara) {
        return Some(lrc_kara);
    }
    None
}

pub fn resolve_preset_mmproj_path(preset: ModelPreset) -> Option<PathBuf> {
    let name = preset.mmproj_filename()?;
    let own = gguf_models_dir().join(name);
    if is_valid_gguf(&own) {
        return Some(own);
    }
    let lrc_kara = lrc_kara_data_dir().join("models").join(name);
    if is_valid_gguf(&lrc_kara) {
        return Some(lrc_kara);
    }
    None
}

pub fn is_valid_gguf(p: &Path) -> bool {
    fs::metadata(p)
        .map(|m| m.is_file() && m.len() > 10_000_000)
        .unwrap_or(false)
}

pub fn is_preset_installed(preset: ModelPreset) -> bool {
    resolve_preset_model_path(preset).is_some()
}

/// Auto-detect a companion `mmproj*.gguf` in the same directory as a custom local `.gguf`.
pub fn detect_companion_mmproj(gguf_path: &Path) -> Option<PathBuf> {
    let parent = gguf_path.parent()?;
    for entry in fs::read_dir(parent).ok()?.flatten() {
        let p = entry.path();
        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
            let lower = name.to_ascii_lowercase();
            if lower.contains("mmproj") && lower.ends_with(".gguf") && is_valid_gguf(&p) {
                return Some(p);
            }
        }
    }
    None
}

/// Discover all local `.gguf` models across our folder and `lrc-kara` (excluding `mmproj`).
pub fn discover_local_models() -> Vec<PathBuf> {
    let mut found = Vec::new();
    for dir in [gguf_models_dir(), lrc_kara_data_dir().join("models")] {
        if let Ok(entries) = fs::read_dir(&dir) {
            for e in entries.flatten() {
                let p = e.path();
                if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    let lower = name.to_ascii_lowercase();
                    if lower.ends_with(".gguf") && !lower.contains("mmproj") && is_valid_gguf(&p) {
                        found.push(p);
                    }
                }
            }
        }
    }
    found
}

/// Locate `llama-server` across our runtime dir, `lrc-kara`'s runtime dir, or host `PATH`.
pub fn find_llama_server() -> Option<PathBuf> {
    for dir in [runtime_dir(), lrc_kara_data_dir().join("runtime")] {
        if dir.exists() {
            if let Some(found) = find_file_recursive(&dir, LLAMA_BIN_NAME) {
                return Some(found);
            }
        }
    }
    Command::new("which")
        .arg(LLAMA_BIN_NAME)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if s.is_empty() {
                None
            } else {
                Some(PathBuf::from(s))
            }
        })
}

fn find_file_recursive(dir: &Path, name: &str) -> Option<PathBuf> {
    for entry in fs::read_dir(dir).ok()?.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if let Some(f) = find_file_recursive(&p, name) {
                return Some(f);
            }
        } else if p.file_name().and_then(|n| n.to_str()) == Some(name) {
            return Some(p);
        }
    }
    None
}

/// Stream-download a file to `<dest>.part` and atomically rename on completion.
pub fn download_file_streaming(
    url: &str,
    dest: &Path,
    progress: Option<Arc<DownloadProgress>>,
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let part_path = dest.with_extension("part");

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(25)))
        .build()
        .into();

    let mut resp = agent
        .get(url)
        .header("User-Agent", "clip-auto-translate/0.1.0")
        .call()
        .with_context(|| format!("Falha ao conectar em {}", url))?;

    if let Some(len) = resp.body().content_length() {
        if let Some(ref p) = progress {
            p.bytes_total.store(len, Ordering::Relaxed);
        }
    }

    let mut reader = resp.body_mut().as_reader();
    let mut file = File::create(&part_path)
        .with_context(|| format!("Falha ao criar {}", part_path.display()))?;

    let mut buf = vec![0u8; 256 * 1024];
    let mut total_read = 0u64;
    loop {
        if let Some(ref p) = progress {
            if p.cancelled.load(Ordering::Relaxed) {
                drop(file);
                let _ = fs::remove_file(&part_path);
                return Err(anyhow!("Download cancelado pelo usuário."));
            }
        }
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        total_read += n as u64;
        if let Some(ref p) = progress {
            p.bytes_done.store(total_read, Ordering::Relaxed);
        }
    }
    file.flush()?;
    drop(file);
    fs::rename(&part_path, dest)?;
    Ok(())
}

/// Ensure the companion multimodal vision projector (`mmproj`) for a preset is installed locally.
/// Automatically downloads it once on demand; returns `None` gracefully if offline so text-only still works.
pub fn ensure_preset_mmproj(
    preset: ModelPreset,
    progress: Option<Arc<DownloadProgress>>,
) -> Option<PathBuf> {
    if let Some(existing) = resolve_preset_mmproj_path(preset) {
        return Some(existing);
    }
    let (mm_name, mm_url) = (preset.mmproj_filename()?, preset.mmproj_download_url()?);
    let dest = gguf_models_dir().join(mm_name);
    if download_file_streaming(mm_url, &dest, progress).is_ok() && is_valid_gguf(&dest) {
        Some(dest)
    } else {
        None
    }
}

pub fn download_preset_model(
    preset: ModelPreset,
    with_mmproj: bool,
    progress: Option<Arc<DownloadProgress>>,
) -> Result<PathBuf> {
    let dest = gguf_models_dir().join(preset.filename());
    if !is_valid_gguf(&dest) {
        download_file_streaming(preset.download_url(), &dest, progress.clone())?;
    }
    if with_mmproj {
        if let (Some(mm_name), Some(mm_url)) = (preset.mmproj_filename(), preset.mmproj_download_url())
        {
            let mm_dest = gguf_models_dir().join(mm_name);
            if !is_valid_gguf(&mm_dest) {
                download_file_streaming(mm_url, &mm_dest, progress)?;
            }
        }
    }
    Ok(dest)
}

#[derive(Deserialize)]
struct GhRelease {
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Deserialize)]
struct GhAsset {
    #[serde(default)]
    name: String,
    #[serde(default)]
    browser_download_url: String,
}

fn resolve_llama_vulkan_url() -> String {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(10)))
        .build()
        .into();

    if let Ok(mut resp) = agent
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5")
        .header("User-Agent", "clip-auto-translate/0.1.0")
        .call()
    {
        if let Ok(body) = resp.body_mut().read_to_string() {
            if let Ok(releases) = serde_json::from_str::<Vec<GhRelease>>(&body) {
                for rel in releases {
                    for asset in rel.assets {
                        if asset.name.ends_with("-bin-ubuntu-vulkan-x64.tar.gz") {
                            return asset.browser_download_url;
                        }
                    }
                }
            }
        }
    }
    FALLBACK_LLAMA_VULKAN_URL.to_string()
}

pub fn download_vulkan_runtime(progress: Option<Arc<DownloadProgress>>) -> Result<PathBuf> {
    let rdir = runtime_dir();
    fs::create_dir_all(&rdir)?;
    let url = resolve_llama_vulkan_url();
    let archive_path = rdir.join("llama-vulkan.tar.gz");
    download_file_streaming(&url, &archive_path, progress)?;

    let tar_gz = File::open(&archive_path)?;
    let dec = GzDecoder::new(tar_gz);
    let mut archive = Archive::new(dec);
    archive.unpack(&rdir)?;
    let _ = fs::remove_file(&archive_path);

    let bin = find_file_recursive(&rdir, LLAMA_BIN_NAME)
        .ok_or_else(|| anyhow!("Binário {} não encontrado após extração.", LLAMA_BIN_NAME))?;
    #[cfg(unix)]
    {
        let mut perms = fs::metadata(&bin)?.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&bin, perms)?;
    }
    Ok(bin)
}

// ---------------------------------------------------------------------------
// Ephemeral One-Shot llama-server (RAII guard frees 100% VRAM & RAM on drop!)
// ---------------------------------------------------------------------------
struct EphemeralServer {
    child: Child,
}

impl Drop for EphemeralServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_llama_server(
    bin: &Path,
    model: &Path,
    mmproj: Option<&Path>,
    port: u16,
    gpu_layers: i32,
) -> Result<EphemeralServer> {
    let mut cmd = Command::new(bin);
    #[cfg(unix)]
    if let Some(parent) = bin.parent() {
        let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let combined = if existing.is_empty() {
            parent.display().to_string()
        } else {
            format!("{}:{}", parent.display(), existing)
        };
        cmd.env("LD_LIBRARY_PATH", combined);
    }

    cmd.args([
        "--model",
        &model.to_string_lossy(),
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "-ngl",
        &gpu_layers.to_string(),
        "-fa",
        "on",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-c",
        "8192",
        "--no-webui",
    ]);

    if let Some(mm) = mmproj {
        cmd.args(["--mmproj", &mm.to_string_lossy()]);
    }

    cmd.stdout(Stdio::null()).stderr(Stdio::null());

    let child = cmd
        .spawn()
        .with_context(|| format!("Falha ao iniciar llama-server em {}", bin.display()))?;
    Ok(EphemeralServer { child })
}

fn wait_server_healthy(
    server: &mut EphemeralServer,
    port: u16,
    cancelled: Option<&AtomicBool>,
) -> Result<()> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(2)))
        .build()
        .into();
    let url = format!("http://127.0.0.1:{}/health", port);
    let start = Instant::now();

    while start.elapsed() < Duration::from_secs(75) {
        if cancelled.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false) {
            return Err(anyhow!("Tradução cancelada pelo usuário."));
        }
        if let Some(status) = server.child.try_wait()? {
            return Err(anyhow!(
                "llama-server encerrou antes de ficar pronto (código {:?}).",
                status.code()
            ));
        }
        if let Ok(resp) = agent.get(&url).call() {
            if resp.status().as_u16() == 200 {
                return Ok(());
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    Err(anyhow!("Timeout aguardando llama-server carregar o modelo."))
}

fn start_ephemeral_llama(
    model: &Path,
    mmproj: Option<&Path>,
    cancelled: Option<&AtomicBool>,
) -> Result<(EphemeralServer, u16)> {
    let llama_bin = match find_llama_server() {
        Some(p) => p,
        None => download_vulkan_runtime(None)?,
    };

    let port = {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.local_addr()?.port()
    };

    // Try Vulkan GPU offload (-ngl 99) first; fallback cleanly to CPU (-ngl 0)
    let mut server = spawn_llama_server(&llama_bin, model, mmproj, port, 99)?;
    if wait_server_healthy(&mut server, port, cancelled).is_err() {
        drop(server);
        if cancelled.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false) {
            return Err(anyhow!("Tradução cancelada pelo usuário."));
        }
        server = spawn_llama_server(&llama_bin, model, mmproj, port, 0)?;
        wait_server_healthy(&mut server, port, cancelled)?;
    }

    Ok((server, port))
}

#[derive(Deserialize)]
struct ChatResp {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Deserialize)]
struct ChatMessage {
    #[serde(default)]
    content: String,
}

#[derive(Deserialize)]
struct BriefJson {
    #[serde(default)]
    topic: String,
    #[serde(default)]
    speakers: String,
    #[serde(default)]
    tone_register: String,
    #[serde(default)]
    visual_notes: String,
    #[serde(default)]
    glossary: Vec<GlossaryPair>,
}

#[derive(Deserialize)]
struct GlossaryPair {
    #[serde(default)]
    src: String,
    #[serde(default)]
    dst: String,
}

#[derive(Deserialize)]
struct TranslationEnvelope {
    lines: Vec<TranslatedLineOut>,
}

#[derive(Deserialize)]
struct TranslatedLineOut {
    id: usize,
    #[serde(default)]
    text: String,
}

#[derive(Serialize)]
struct TranslationLineIn<'a> {
    id: usize,
    region: &'a str,
    text: &'a str,
    en_chars: usize,
    line_count: usize,
    max_chars: usize,
}

/// Strip `<think>...</think>` blocks and markdown fences, extracting the outer JSON object.
pub fn extract_json_object(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    if let Some(end_think) = s.find("</think>") {
        s = s[end_think + 8..].trim().to_string();
    }
    if s.starts_with("```") {
        if let Some(nl) = s.find('\n') {
            s = s[nl + 1..].to_string();
        }
        if let Some(end_fence) = s.rfind("```") {
            s = s[..end_fence].to_string();
        }
        s = s.trim().to_string();
    }
    if let (Some(a), Some(b)) = (s.find('{'), s.rfind('}')) {
        s = s[a..=b].to_string();
    }
    s
}

pub fn parse_translation_json(raw: &str) -> Result<Vec<(usize, String)>> {
    let cleaned = extract_json_object(raw);
    let env: TranslationEnvelope = serde_json::from_str(&cleaned).with_context(|| {
        format!(
            "JSON inválido retornado pelo LLM: {}",
            &cleaned[..cleaned.len().min(220)]
        )
    })?;
    Ok(env
        .lines
        .into_iter()
        .map(|l| (l.id, l.text.trim().to_string()))
        .collect())
}

pub fn resolve_selection_paths(selection: &ModelSelection) -> Result<(PathBuf, Option<PathBuf>)> {
    match selection {
        ModelSelection::Preset(p) => {
            let gguf = resolve_preset_model_path(*p).ok_or_else(|| {
                anyhow!(
                    "Modelo {} não está instalado. Clique em 'Baixar Modelo' ou selecione um .gguf local.",
                    p.short_label()
                )
            })?;
            let mmproj = resolve_preset_mmproj_path(*p);
            Ok((gguf, mmproj))
        }
        ModelSelection::CustomLocal {
            gguf_path,
            mmproj_path,
        } => {
            if !is_valid_gguf(gguf_path) {
                return Err(anyhow!(
                    "Arquivo GGUF inválido ou ausente: {}",
                    gguf_path.display()
                ));
            }
            let mm = mmproj_path
                .clone()
                .filter(|p| is_valid_gguf(p))
                .or_else(|| detect_companion_mmproj(gguf_path));
            Ok((gguf_path.clone(), mm))
        }
    }
}

/// Run the full 2-pass contextual localization inside ONE ephemeral `llama-server` lifecycle.
/// When this function returns (or errors), `EphemeralServer::drop` kills `llama-server` and
/// releases 100% of VRAM and RAM immediately.
pub fn run_two_pass_translation(
    events: &[SubtitleEvent],
    metadata: &VideoMetadata,
    video_width: u32,
    keyframes: &[PathBuf],
    existing_brief: Option<&ContextBrief>,
    selection: &ModelSelection,
    lang: TargetLang,
    editorial_profile: EditorialProfile,
    temperature: f32,
    mut on_progress: Option<&mut dyn FnMut(f32, &str)>,
    cancelled: Option<Arc<AtomicBool>>,
) -> Result<(ContextBrief, Vec<(usize, String)>, f64)> {
    let active_events: Vec<&SubtitleEvent> = events.iter().filter(|e| e.enabled).collect();
    if active_events.is_empty() {
        return Ok((ContextBrief::default(), Vec::new(), 0.0));
    }

    let (model_path, mut mmproj_path) = resolve_selection_paths(selection)?;
    if mmproj_path.is_none() && !keyframes.is_empty() {
        if let ModelSelection::Preset(preset) = selection {
            if preset.mmproj_download_url().is_some() {
                if let Some(ref mut cb) = on_progress {
                    cb(
                        0.03,
                        &format!(
                            "Baixando visão (mmproj) de {} (1ª vez, automático)...",
                            preset.short_label()
                        ),
                    );
                }
                mmproj_path = ensure_preset_mmproj(*preset, None);
            }
        }
    }
    let use_vision = mmproj_path.is_some() && !keyframes.is_empty();

    if let Some(ref mut cb) = on_progress {
        cb(
            0.05,
            if use_vision {
                "Iniciando llama-server Vulkan (com visão mmproj)..."
            } else {
                "Iniciando llama-server Vulkan..."
            },
        );
    }

    let t0 = Instant::now();
    let (_guard, port) = start_ephemeral_llama(
        &model_path,
        if use_vision { mmproj_path.as_deref() } else { None },
        cancelled.as_deref(),
    )?;

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(240)))
        .build()
        .into();
    let endpoint = format!("http://127.0.0.1:{}/v1/chat/completions", port);

    // -----------------------------------------------------------------------
    // PASS 1: Context Brief (metadata + full transcript + 3..5 preview frames)
    // -----------------------------------------------------------------------
    let brief = if let Some(user_brief) = existing_brief.filter(|b| !b.editable_summary.trim().is_empty())
    {
        user_brief.clone()
    } else {
        if let Some(ref mut cb) = on_progress {
            cb(0.18, "Passe 1/2: Analisando contexto, metadados e quadros-chave...");
        }
        run_pass1_context_brief(
            &agent,
            &endpoint,
            events,
            metadata,
            if use_vision { keyframes } else { &[] },
            lang,
        )?
    };

    if cancelled
        .as_ref()
        .map(|c| c.load(Ordering::Relaxed))
        .unwrap_or(false)
    {
        return Err(anyhow!("Tradução cancelada pelo usuário."));
    }

    // -----------------------------------------------------------------------
    // PASS 2: Sliding-window professional localization into target language
    // -----------------------------------------------------------------------
    let brief_text = brief.format_for_prompt();
    let profile_rules = match editorial_profile {
        EditorialProfile::ShortFormMobile => {
            "PERFIL EDITORIAL: SHORT-FORM VERTICAL (Reels / TikTok / Shorts — leitura rápida em celular).\n\
            - Seja CONCISO e natural: mantenha a tradução próxima de `en_chars` (alvo <= `max_chars`, no máximo ±15% do original) para que a fonte nunca precise encolher no celular.\n\
            - Corte palavras de enchimento sem perder a intenção nem a piada (ex.: \"19 year olds in\\n2025\" -> \"Aos 19 anos em\\n2025\"; \"wow I just created my own website with HTML\" -> \"Uau, criei meu próprio site em HTML!\").\n\
            - Se `line_count >= 2` e o texto original tiver quebra `\\n` (ex.: título/hook terminando com ano ou punchline), PRESERVE a quebra `\\n` na mesma estrutura.\n\
            - Priorize fala espontânea e direta que se lê em <1.5 segundo."
        }
        EditorialProfile::FaithfulMirror => {
            "PERFIL EDITORIAL: ESPELHO FIEL (1:1).\n\
            - Priorize fidelidade completa ao texto original, preservando nuances, termos técnicos e quebras `\\n` originais quando natural.\n\
            - Respeite `max_chars` como guia suave sem cortar informação relevante."
        }
        EditorialProfile::ClassicCinema => {
            "PERFIL EDITORIAL: CINEMA / BROADCAST CLÁSSICO.\n\
            - Registro claro, fluente e neutro de legendagem profissional (~17-20 CPS), evitando gírias excessivas a menos que façam parte da caracterização."
        }
    };

    let system_prompt = format!(
        "Você é um tradutor audiovisual profissional especializado em localização de legendas para {}.\n\
        {}\n\n\
        REGRAS EDITORIAIS ESTRITAS:\n\
        1. Traduza com precisão profissional, preservando fielmente a intenção, ênfase, ironia e registro da fala original.\n\
        2. NUNCA faça tradução robótica literal palavra-por-palavra, mas TAMBÉM NÃO invente nem adote liberdade poética excessiva.\n\
        3. Use {} natural e idiomático condizente com o contexto e os interlocutores.\n\
        4. Observe o campo `region`: blocos de `Topo`/`Centro` costumam ser títulos, rótulos ou legendas de meme na tela (traduza de forma concisa e impactante); blocos de `Rodapé` costumam ser falas.\n\
        5. Mantenha consistência com o Briefing de Contexto e Glossário fornecidos.\n\
        6. Retorne APENAS JSON válido no formato: {{\"lines\": [{{\"id\": 1, \"text\": \"...\"}}]}} preservando exatamente cada `id` recebido.\n\n\
        BRIEFING DE CONTEXTO:\n{}",
        lang.full_name(),
        profile_rules,
        lang.full_name(),
        brief_text
    );

    let chunk_size = 20usize;
    let overlap = 3usize;
    let total_chunks = active_events.len().div_ceil(chunk_size);
    let mut translated_map: std::collections::HashMap<usize, String> =
        std::collections::HashMap::with_capacity(active_events.len());

    for (chunk_idx, chunk_start) in (0..active_events.len()).step_by(chunk_size).enumerate() {
        if cancelled
            .as_ref()
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(false)
        {
            return Err(anyhow!("Tradução cancelada pelo usuário."));
        }

        let chunk_end = (chunk_start + chunk_size).min(active_events.len());
        if let Some(ref mut cb) = on_progress {
            let frac = 0.28 + 0.68 * (chunk_idx as f32 / total_chunks.max(1) as f32);
            cb(
                frac,
                &format!("Passe 2/2: Localizando bloco {}/{}...", chunk_idx + 1, total_chunks),
            );
        }

        let prev_ctx: Vec<String> = active_events[chunk_start.saturating_sub(overlap)..chunk_start]
            .iter()
            .map(|e| {
                let tr = translated_map
                    .get(&e.id)
                    .map(|s| format!(" => {}", s))
                    .unwrap_or_default();
                format!("[{}] ({}) {}{}", e.id, e.block_label, e.raw_text.replace('\n', " "), tr)
            })
            .collect();

        let next_ctx: Vec<String> = active_events[chunk_end..(chunk_end + overlap).min(active_events.len())]
            .iter()
            .map(|e| format!("[{}] ({}) {}", e.id, e.block_label, e.raw_text.replace('\n', " ")))
            .collect();

        let items: Vec<TranslationLineIn> = active_events[chunk_start..chunk_end]
            .iter()
            .map(|e| TranslationLineIn {
                id: e.id,
                region: if e.block_label.is_empty() { "Rodapé" } else { &e.block_label },
                text: &e.raw_text,
                en_chars: e.raw_text.chars().filter(|&c| c != '\n' && c != '\r').count(),
                line_count: e.raw_text.lines().count().max(1),
                max_chars: e.char_budget_for_profile(video_width, editorial_profile),
            })
            .collect();

        let user_payload = serde_json::json!({
            "previous_context": prev_ctx,
            "translate_these": items,
            "following_context": next_ctx,
        });

        let pairs = call_translation_chunk(
            &agent,
            &endpoint,
            &system_prompt,
            &serde_json::to_string(&user_payload)?,
            temperature,
        )?;
        for (id, txt) in pairs {
            if !txt.is_empty() {
                translated_map.insert(id, txt);
            }
        }

        // Surgical retry for any missing IDs in this chunk
        let missing: Vec<TranslationLineIn> = active_events[chunk_start..chunk_end]
            .iter()
            .filter(|e| !translated_map.contains_key(&e.id))
            .map(|e| TranslationLineIn {
                id: e.id,
                region: if e.block_label.is_empty() { "Rodapé" } else { &e.block_label },
                text: &e.raw_text,
                en_chars: e.raw_text.chars().filter(|&c| c != '\n' && c != '\r').count(),
                line_count: e.raw_text.lines().count().max(1),
                max_chars: e.char_budget_for_profile(video_width, editorial_profile),
            })
            .collect();

        if !missing.is_empty() {
            let retry_payload = serde_json::json!({ "translate_these": missing });
            if let Ok(retry_pairs) = call_translation_chunk(
                &agent,
                &endpoint,
                &system_prompt,
                &serde_json::to_string(&retry_payload)?,
                (temperature * 0.7).max(0.1),
            ) {
                for (id, txt) in retry_pairs {
                    if !txt.is_empty() {
                        translated_map.insert(id, txt);
                    }
                }
            }
        }
    }

    let ordered: Vec<(usize, String)> = events
        .iter()
        .map(|e| {
            let tr = translated_map
                .remove(&e.id)
                .unwrap_or_else(|| e.raw_text.clone());
            (e.id, tr)
        })
        .collect();

    if let Some(ref mut cb) = on_progress {
        cb(1.0, "Tradução concluída (VRAM/RAM liberadas).");
    }
    Ok((brief, ordered, t0.elapsed().as_secs_f64()))
}

fn run_pass1_context_brief(
    agent: &ureq::Agent,
    endpoint: &str,
    events: &[SubtitleEvent],
    metadata: &VideoMetadata,
    keyframes: &[PathBuf],
    lang: TargetLang,
) -> Result<ContextBrief> {
    let transcript: String = events
        .iter()
        .take(120)
        .map(|e| format!("[{}] {}", e.id, e.raw_text.replace('\n', " ")))
        .collect::<Vec<_>>()
        .join("\n");

    let prompt_text = format!(
        "Analise o vídeo abaixo para preparar um briefing de localização audiovisual para {}.\n\
        Metadados:\n- Título: {}\n- Canal/Uploader: {}\n- Tags: {}\n- Descrição: {}\n\n\
        Roteiro original:\n{}\n\n\
        Retorne APENAS JSON válido no formato:\n\
        {{\"topic\": \"...\", \"speakers\": \"...\", \"tone_register\": \"...\", \"visual_notes\": \"...\", \"glossary\": [{{\"src\": \"...\", \"dst\": \"...\"}}]}}",
        lang.full_name(),
        metadata.title,
        metadata.uploader,
        metadata.tags.join(", "),
        metadata.description.chars().take(600).collect::<String>(),
        transcript
    );

    let user_content = if keyframes.is_empty() {
        serde_json::Value::String(prompt_text)
    } else {
        let mut parts = vec![serde_json::json!({ "type": "text", "text": prompt_text })];
        for kf in keyframes.iter().take(5) {
            if let Ok(bytes) = fs::read(kf) {
                let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": { "url": format!("data:image/jpeg;base64,{}", b64) }
                }));
            }
        }
        serde_json::Value::Array(parts)
    };

    let payload = serde_json::json!({
        "model": "local-gguf",
        "temperature": 0.2,
        "chat_template_kwargs": { "enable_thinking": false },
        "response_format": { "type": "json_object" },
        "messages": [
            {
                "role": "system",
                "content": "Você é um diretor de localização audiovisual. Produza um briefing conciso e objetivo em JSON."
            },
            {
                "role": "user",
                "content": user_content
            }
        ]
    });

    let mut resp = agent
        .post(endpoint)
        .send_json(&payload)
        .context("Falha no Passe 1 (Context Brief) com llama-server")?;
    let body = resp.body_mut().read_to_string()?;
    let chat: ChatResp = serde_json::from_str(&body)?;
    let raw = chat
        .choices
        .first()
        .map(|c| c.message.content.as_str())
        .unwrap_or("{}");

    let cleaned = extract_json_object(raw);
    let parsed: BriefJson = serde_json::from_str(&cleaned).unwrap_or(BriefJson {
        topic: metadata.title.clone(),
        speakers: metadata.uploader.clone(),
        tone_register: "Natural e preciso".into(),
        visual_notes: String::new(),
        glossary: Vec::new(),
    });

    let mut brief = ContextBrief {
        topic: parsed.topic,
        speakers: parsed.speakers,
        tone_register: parsed.tone_register,
        visual_notes: parsed.visual_notes,
        glossary: parsed
            .glossary
            .into_iter()
            .filter(|g| !g.src.trim().is_empty())
            .map(|g| (g.src, g.dst))
            .collect(),
        editable_summary: String::new(),
    };
    brief.editable_summary = brief.format_for_prompt();
    Ok(brief)
}

fn call_translation_chunk(
    agent: &ureq::Agent,
    endpoint: &str,
    system_prompt: &str,
    user_json: &str,
    temperature: f32,
) -> Result<Vec<(usize, String)>> {
    let payload = serde_json::json!({
        "model": "local-gguf",
        "temperature": temperature.clamp(0.0, 1.0),
        "chat_template_kwargs": { "enable_thinking": false },
        "response_format": { "type": "json_object" },
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_json }
        ]
    });

    let mut resp = agent
        .post(endpoint)
        .send_json(&payload)
        .context("Falha no Passe 2 (Tradução) com llama-server")?;
    let body = resp.body_mut().read_to_string()?;
    let chat: ChatResp = serde_json::from_str(&body)?;
    let raw = chat
        .choices
        .first()
        .map(|c| c.message.content.as_str())
        .unwrap_or("");
    parse_translation_json(raw)
}

// ---------------------------------------------------------------------------
// Layer 2: Set-of-Mark AI Block Arbitration (Filters scene props / watermarks
// & fixes glued OCR spacing without ever deleting blocks)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BlockArbitrationDecision {
    pub id: usize,
    pub keep: bool,
    #[allow(dead_code)]
    pub category: String,
    pub reason_pt: String,
    pub cleaned_text: Option<String>,
}

#[derive(Deserialize)]
struct ArbitrationEnvelope {
    #[serde(default)]
    blocks: Vec<ArbitrationBlockOut>,
}

#[derive(Deserialize)]
struct ArbitrationBlockOut {
    id: usize,
    #[serde(default = "default_arb_keep")]
    keep: bool,
    #[serde(default)]
    category: String,
    #[serde(default)]
    reason_pt: String,
    #[serde(default)]
    cleaned_text: String,
}

fn default_arb_keep() -> bool {
    true
}

/// Resolve an already-installed local GGUF (+ optional companion `mmproj`) without ever downloading.
/// Falls back to the first installed preset if the currently selected preset is not yet downloaded.
pub fn try_resolve_installed_model(selection: &ModelSelection) -> Option<(PathBuf, Option<PathBuf>)> {
    if let Ok(paths) = resolve_selection_paths(selection) {
        return Some(paths);
    }
    for &preset in ModelPreset::ALL {
        if let Some(gguf) = resolve_preset_model_path(preset) {
            let mm = resolve_preset_mmproj_path(preset);
            return Some((gguf, mm));
        }
    }
    None
}

pub fn parse_arbitration_json(raw: &str) -> Result<Vec<BlockArbitrationDecision>> {
    let cleaned = extract_json_object(raw);
    let env: ArbitrationEnvelope = serde_json::from_str(&cleaned).with_context(|| {
        format!(
            "JSON de triagem IA inválido: {}",
            &cleaned[..cleaned.len().min(220)]
        )
    })?;
    Ok(env
        .blocks
        .into_iter()
        .map(|b| {
            let cleaned_text = {
                let t = b.cleaned_text.trim().to_string();
                if t.is_empty() {
                    None
                } else {
                    Some(t)
                }
            };
            BlockArbitrationDecision {
                id: b.id,
                keep: b.keep,
                category: b.category.trim().to_string(),
                reason_pt: b.reason_pt.trim().to_string(),
                cleaned_text,
            }
        })
        .collect())
}

fn curated_ai_filter_badge(category: &str) -> &'static str {
    match category.trim().to_ascii_lowercase().as_str() {
        "scene_prop" | "clothing" | "shirt" | "prop" | "background" | "sign" => {
            "IA: Texto na cena"
        }
        "watermark_ui" | "watermark" | "logo" | "ui" | "handle" => "IA: Marca d'água",
        "ocr_noise" | "noise" | "artifact" | "garbage" => "IA: Ruído de OCR",
        _ => "IA: Fora da legenda",
    }
}

/// Apply Layer 2 AI arbitration decisions to `events` with deterministic safety rails:
/// - Never deletes blocks; only sets `enabled = false` + concise `IA: ...` badge.
/// - Anti-false-watermark guard: rejects `watermark_ui` / "Marca d'água" vetoes on spoken sentences
///   or glued OCR captions that fail `is_plausible_watermark`.
/// - Non-suspect protection guard: blocks outside `filter_suspect_ids` (such as sequential spoken
///   captions with glued words) cannot be disabled by the LLM unless they are plausible watermarks,
///   while still receiving safe OCR spacing restoration.
/// - Restores glued OCR spacing in `raw_text` ONLY when whitespace-stripped similarity is `>= 0.72`.
pub fn apply_arbitration_decisions(
    events: &mut [SubtitleEvent],
    decisions: &[BlockArbitrationDecision],
    filter_suspect_ids: &[usize],
) {
    for d in decisions {
        let Some(ev) = events.iter_mut().find(|e| e.id == d.id) else {
            continue;
        };

        let mut keep = d.keep;
        if !keep {
            let reason_lower = d.reason_pt.to_ascii_lowercase();
            let claims_watermark = d.category.eq_ignore_ascii_case("watermark_ui")
                || reason_lower.contains("marca")
                || reason_lower.contains("água")
                || reason_lower.contains("agua")
                || reason_lower.contains("watermark")
                || reason_lower.contains("logo")
                || reason_lower.contains("arroba")
                || reason_lower.contains("handle");

            let plausible_wm = crate::ocr::is_plausible_watermark(&ev.raw_text);
            if claims_watermark && !plausible_wm {
                keep = true;
            } else if !filter_suspect_ids.contains(&ev.id) && !plausible_wm {
                keep = true;
            }
        }

        if !keep {
            ev.enabled = false;
            ev.filter_reason = Some(curated_ai_filter_badge(&d.category).to_string());
        } else {
            ev.enabled = true;
            ev.filter_reason = None;
        }

        if let Some(ref cleaned) = d.cleaned_text {
            let trimmed = cleaned.trim();
            if !trimmed.is_empty() && trimmed != ev.raw_text {
                let orig_compact: String = ev
                    .raw_text
                    .chars()
                    .filter(|c| !c.is_whitespace())
                    .flat_map(|c| c.to_lowercase())
                    .collect();
                let clean_compact: String = trimmed
                    .chars()
                    .filter(|c| !c.is_whitespace())
                    .flat_map(|c| c.to_lowercase())
                    .collect();
                if !orig_compact.is_empty()
                    && crate::ocr::normalized_similarity(&orig_compact, &clean_compact) >= 0.72
                {
                    ev.raw_text = trimmed.to_string();
                }
            }
        }
    }
}

#[derive(Deserialize)]
struct VisualCropDecisionOut {
    #[serde(default = "default_arb_keep", alias = "keep")]
    is_digital_caption: bool,
    #[serde(default)]
    category: String,
    #[serde(default)]
    reason_pt: String,
}

pub fn parse_visual_crop_decision_json(raw: &str, id: usize) -> Result<BlockArbitrationDecision> {
    let cleaned = extract_json_object(raw);
    let parsed: VisualCropDecisionOut = serde_json::from_str(&cleaned).with_context(|| {
        format!(
            "JSON de comparação visual inválido: {}",
            &cleaned[..cleaned.len().min(220)]
        )
    })?;
    Ok(BlockArbitrationDecision {
        id,
        keep: parsed.is_digital_caption,
        category: parsed.category.trim().to_string(),
        reason_pt: parsed.reason_pt.trim().to_string(),
        cleaned_text: None,
    })
}

fn draw_crop_box_outline(img: &mut image::RgbImage, bbox: [u32; 4], color: [u8; 3]) {
    let w = img.width();
    let h = img.height();
    let x0 = bbox[0].min(w.saturating_sub(1));
    let y0 = bbox[1].min(h.saturating_sub(1));
    let x1 = bbox[2].min(w.saturating_sub(1));
    let y1 = bbox[3].min(h.saturating_sub(1));
    if x1 <= x0 + 2 || y1 <= y0 + 2 {
        return;
    }
    for t in 0..2u32 {
        let top = (y0 + t).min(h - 1);
        let bot = y1.saturating_sub(t);
        for x in x0..=x1 {
            img.put_pixel(x, top, image::Rgb(color));
            img.put_pixel(x, bot, image::Rgb(color));
        }
        let left = (x0 + t).min(w - 1);
        let right = x1.saturating_sub(t);
        for y in y0..=y1 {
            img.put_pixel(left, y, image::Rgb(color));
            img.put_pixel(right, y, image::Rgb(color));
        }
    }
}

/// Decode a native-resolution frame at the midpoint of `ev`, crop generously around `ev.bbox_px`
/// (so fabric folds, collar, skin, or digital pill edges are unmistakably visible), draw a crisp
/// 2px cyan frame around the target text, and upscale to ~448px wide for small 2B-4B VLMs.
fn render_zoomed_block_crop(
    video_path: &Path,
    video_info: &VideoInfo,
    ev: &SubtitleEvent,
    out_path: &Path,
) -> Option<PathBuf> {
    let [x0, y0, x1, y1] = ev.bbox_px?;
    let w = video_info.width.max(16);
    let h = video_info.height.max(16);
    let ts_ms = (ev.start_ms + ev.end_ms) / 2;
    let frame = crate::video::decode_single_frame_rgba(video_path, ts_ms, w, h, None).ok()?;
    let rgba_img = image::RgbaImage::from_raw(frame.width, frame.height, (*frame.rgba).clone())?;
    let full_rgb: image::RgbImage = image::DynamicImage::ImageRgba8(rgba_img).to_rgb8();

    let bw = x1.saturating_sub(x0).max(8);
    let bh = y1.saturating_sub(y0).max(8);
    let pad_x = ((bw as f32 * 0.45).max(48.0)).round() as u32;
    let pad_y = ((bh as f32 * 1.15).max(56.0)).round() as u32;
    let cx0 = x0.saturating_sub(pad_x);
    let cy0 = y0.saturating_sub(pad_y);
    let cx1 = (x1 + pad_x).min(full_rgb.width());
    let cy1 = (y1 + pad_y).min(full_rgb.height());
    let cw = cx1.saturating_sub(cx0).max(16);
    let ch = cy1.saturating_sub(cy0).max(16);

    let mut crop = image::imageops::crop_imm(&full_rgb, cx0, cy0, cw, ch).to_image();
    let local_box = [
        x0.saturating_sub(cx0),
        y0.saturating_sub(cy0),
        x1.saturating_sub(cx0).min(cw.saturating_sub(1)),
        y1.saturating_sub(cy0).min(ch.saturating_sub(1)),
    ];
    draw_crop_box_outline(&mut crop, local_box, [79, 163, 255]);

    // Upscale so tiny shirt prints become large, clear, and show cloth/lighting texture
    let target_w = 448u32;
    let target_h = ((ch as f32 * (target_w as f32 / cw as f32)).round() as u32).clamp(96, 512);
    let zoomed = image::imageops::resize(
        &crop,
        target_w,
        target_h,
        image::imageops::FilterType::Triangle,
    );
    if zoomed.save(out_path).is_ok() {
        Some(out_path.to_path_buf())
    } else {
        None
    }
}

/// Run Layer 2 AI block arbitration inside ONE ephemeral `llama-server` lifecycle:
/// - **Pass A (Visual Pairwise Zoomed-Crop Comparison):** compares a zoomed crop of each
///   `filter_suspect_ids` block against a zoomed reference digital caption from the same video.
/// - **Pass B (Dedicated Fast Text-Only OCR Spacing Cleanup):** restores glued OCR spaces on
///   100% of `glued_text_ids` on the same warm server (~0.4s, zero extra startup cost).
/// Returns `Ok(Vec::new())` if no local GGUF model is installed (never downloads on Step 2).
pub fn run_ai_block_arbitration(
    video_path: &Path,
    video_info: &VideoInfo,
    session_dir: &Path,
    events: &[SubtitleEvent],
    report: &crate::ocr::PreArbitrationReport,
    metadata: &VideoMetadata,
    selection: &ModelSelection,
    mut on_progress: Option<&mut dyn FnMut(f32, &str)>,
    cancelled: Option<Arc<AtomicBool>>,
) -> Result<Vec<BlockArbitrationDecision>> {
    if events.is_empty() || !report.needs_ai() {
        return Ok(Vec::new());
    }
    let Some((model_path, mmproj_path)) = try_resolve_installed_model(selection) else {
        return Ok(Vec::new());
    };

    let has_suspects = !report.filter_suspect_ids.is_empty();
    let use_vision = mmproj_path.is_some() && has_suspects;

    if let Some(ref mut cb) = on_progress {
        cb(
            0.15,
            if use_vision {
                "Iniciando triagem visual IA (crop ampliado 3×)..."
            } else {
                "Iniciando triagem IA local..."
            },
        );
    }

    let (_guard, port) = start_ephemeral_llama(
        &model_path,
        if use_vision {
            mmproj_path.as_deref()
        } else {
            None
        },
        cancelled.as_deref(),
    )?;

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(120)))
        .build()
        .into();
    let endpoint = format!("http://127.0.0.1:{}/v1/chat/completions", port);

    let mut decisions: Vec<BlockArbitrationDecision> = Vec::new();

    // -----------------------------------------------------------------------
    // PASS A: Suspect Block Visual Verification (Pairwise Zoomed-Crop 3x)
    // -----------------------------------------------------------------------
    if has_suspects && use_vision {
        // Pick one known-good digital caption from the same video as visual Reference (Image A)
        let ref_ev = events
            .iter()
            .filter(|e| {
                e.enabled
                    && e.bbox_px.is_some()
                    && !report.filter_suspect_ids.contains(&e.id)
            })
            .max_by(|a, b| {
                (a.has_box_bg, (a.confidence * 1000.0) as i32)
                    .cmp(&(b.has_box_bg, (b.confidence * 1000.0) as i32))
            });

        let mut temp_files: Vec<PathBuf> = Vec::new();
        let ref_b64: Option<String> = ref_ev.and_then(|re| {
            let p = session_dir.join("arb_ref_crop.jpg");
            let saved = render_zoomed_block_crop(video_path, video_info, re, &p)?;
            temp_files.push(saved.clone());
            let bytes = fs::read(&saved).ok()?;
            Some(base64::engine::general_purpose::STANDARD.encode(bytes))
        });

        let transcript_summary: String = events
            .iter()
            .take(20)
            .map(|e| format!("#{} ({}): {}", e.id, e.block_label, e.raw_text.replace('\n', " ")))
            .collect::<Vec<_>>()
            .join(" | ");

        let visual_sys_prompt = "Você é um especialista em visão computacional para localização de vídeos curtos (TikTok/Reels/Shorts).\n\
Compare visualmente a IMAGEM A (uma legenda digital real inserida na edição deste vídeo) com o texto marcado pela caixa azul na IMAGEM B (recorte ampliado do bloco candidato).\n\
Decida se o texto dentro da caixa azul na IMAGEM B é:\n\
- `is_digital_caption: true`: texto DIGITAL inserido na edição do vídeo (legenda falada, título/hook com fonte digital nítida sobreposta ao vídeo) OU texto físico que seja explicitamente a punchline central da piada.\n\
- `is_digital_caption: false`: texto FÍSICO impresso no mundo real da cena (estampa de camiseta/moletom, tecido dobrado, quadro/placa de fundo, embalagem, rótulo, tela), marca d'água `@handle` ou ruído de OCR.\n\
Dica visual decisiva: legendas digitais têm fonte perfeitamente horizontal, cor digital uniforme e bordas/tarja limpas (iguais ou compatíveis com a IMAGEM A); estampas em roupa acompanham dobras/iluminação/perspectiva do tecido e diferem da tipografia da edição.\n\
Retorne APENAS JSON válido: {\"is_digital_caption\": false, \"category\": \"scene_prop\", \"reason_pt\": \"Estampa na roupa\"} (motivo curto de 2 a 4 palavras em PT-BR).";

        let suspects_to_check: Vec<&SubtitleEvent> = report
            .filter_suspect_ids
            .iter()
            .filter_map(|&sid| events.iter().find(|e| e.id == sid))
            .filter(|e| e.bbox_px.is_some() && !crate::ocr::is_plausible_watermark(&e.raw_text))
            .take(5)
            .collect();

        let total_s = suspects_to_check.len().max(1);
        for (idx, ev) in suspects_to_check.into_iter().enumerate() {
            if cancelled
                .as_ref()
                .map(|c| c.load(Ordering::Relaxed))
                .unwrap_or(false)
            {
                break;
            }
            if let Some(ref mut cb) = on_progress {
                let f = 0.30 + 0.45 * (idx as f32 / total_s as f32);
                cb(f, &format!("Inspecionando bloco suspeito #{} (zoom 3×)...", ev.id));
            }
            let cand_path = session_dir.join(format!("arb_cand_{}.jpg", ev.id));
            let Some(saved_cand) = render_zoomed_block_crop(video_path, video_info, ev, &cand_path)
            else {
                continue;
            };
            temp_files.push(saved_cand.clone());
            let Ok(cand_bytes) = fs::read(&saved_cand) else {
                continue;
            };
            let cand_b64 = base64::engine::general_purpose::STANDARD.encode(cand_bytes);

            let prompt_txt = format!(
                "Título do vídeo: {}\nRoteiro detectado: {}\n{}\nBloco candidato #{} (região: {}, tarja: {}, instabilidade_pixel: {:.1}, jitter_px: {:.1}): \"{}\"\nO texto dentro da caixa azul na IMAGEM B é legenda digital da edição ou texto físico na cena/roupa?",
                metadata.title,
                transcript_summary,
                ref_ev
                    .map(|re| format!("IMAGEM A (referência de legenda digital real #{}): \"{}\"", re.id, re.raw_text.replace('\n', " ")))
                    .unwrap_or_default(),
                ev.id,
                ev.block_label,
                ev.has_box_bg,
                ev.pixel_instability,
                ev.motion_jitter_px,
                ev.raw_text.replace('\n', " ")
            );

            let mut parts = vec![serde_json::json!({ "type": "text", "text": prompt_txt })];
            if let Some(ref rb64) = ref_b64 {
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": { "url": format!("data:image/jpeg;base64,{}", rb64) }
                }));
            }
            parts.push(serde_json::json!({
                "type": "image_url",
                "image_url": { "url": format!("data:image/jpeg;base64,{}", cand_b64) }
            }));

            let payload = serde_json::json!({
                "model": "local-gguf",
                "temperature": 0.05,
                "chat_template_kwargs": { "enable_thinking": false },
                "response_format": { "type": "json_object" },
                "messages": [
                    { "role": "system", "content": visual_sys_prompt },
                    { "role": "user", "content": parts }
                ]
            });

            if let Ok(mut resp) = agent.post(&endpoint).send_json(&payload) {
                if let Ok(body) = resp.body_mut().read_to_string() {
                    if let Ok(chat) = serde_json::from_str::<ChatResp>(&body) {
                        let raw = chat
                            .choices
                            .first()
                            .map(|c| c.message.content.as_str())
                            .unwrap_or("{}");
                        if let Ok(dec) = parse_visual_crop_decision_json(raw, ev.id) {
                            decisions.push(dec);
                        }
                    }
                }
            }
        }

        for tf in temp_files {
            let _ = fs::remove_file(tf);
        }
    } else if has_suspects {
        // Text-only fallback when mmproj is not installed
        if let Some(ref mut cb) = on_progress {
            cb(0.50, "Analisando blocos suspeitos (modo texto)...");
        }
        let blocks_json: Vec<serde_json::Value> = events
            .iter()
            .map(|e| {
                serde_json::json!({
                    "id": e.id,
                    "start_s": (e.start_ms as f64 / 1000.0 * 100.0).round() / 100.0,
                    "end_s": (e.end_ms as f64 / 1000.0 * 100.0).round() / 100.0,
                    "region": if e.block_label.is_empty() { "Rodapé" } else { &e.block_label },
                    "has_box_bg": e.has_box_bg,
                    "pixel_instability": (e.pixel_instability * 10.0).round() / 10.0,
                    "jitter_px": (e.motion_jitter_px * 10.0).round() / 10.0,
                    "text": e.raw_text,
                })
            })
            .collect();
        let text_sys = "Separe legendas reais da edição (`keep: true`) de texto físico irrelevante da cena (estampa de roupa, placa de fundo) ou `@handle` (`keep: false`). Na dúvida sobre frases faladas, use `keep: true`. Retorne APENAS JSON: {\"blocks\": [{\"id\": 1, \"keep\": true, \"category\": \"caption\", \"reason_pt\": \"Legenda principal\", \"cleaned_text\": \"\"}]}";
        let payload = serde_json::json!({
            "model": "local-gguf",
            "temperature": 0.1,
            "chat_template_kwargs": { "enable_thinking": false },
            "response_format": { "type": "json_object" },
            "messages": [
                { "role": "system", "content": text_sys },
                { "role": "user", "content": format!("Título: {}\nBlocos:\n{}", metadata.title, serde_json::to_string(&blocks_json)?) }
            ]
        });
        if let Ok(mut resp) = agent.post(&endpoint).send_json(&payload) {
            if let Ok(body) = resp.body_mut().read_to_string() {
                if let Ok(chat) = serde_json::from_str::<ChatResp>(&body) {
                    let raw = chat
                        .choices
                        .first()
                        .map(|c| c.message.content.as_str())
                        .unwrap_or("{}");
                    if let Ok(parsed) = parse_arbitration_json(raw) {
                        decisions.extend(parsed);
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // PASS B: Dedicated Fast Text-Only OCR Spacing Cleanup (~0.4s on same warm server)
    // -----------------------------------------------------------------------
    if !report.glued_text_ids.is_empty()
        && !cancelled
            .as_ref()
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(false)
    {
        if let Some(ref mut cb) = on_progress {
            cb(0.84, "Corrigindo espaços colados pelo OCR...");
        }
        let glued_items: Vec<serde_json::Value> = report
            .glued_text_ids
            .iter()
            .filter_map(|&gid| events.iter().find(|e| e.id == gid))
            .map(|e| serde_json::json!({ "id": e.id, "text": e.raw_text }))
            .collect();

        if !glued_items.is_empty() {
            let spacing_sys = "Restaure APENAS os espaços faltantes entre palavras coladas pelo OCR no idioma original. NUNCA traduza, NUNCA remova palavras, NUNCA altere nomes próprios ou números.\n\
Exemplos:\n\
- \"wowIjustcreatedmyown WebsiteWithHTML\" -> \"wow I just created my own Website With HTML\"\n\
- \"IshouldcreatethenextUber\" -> \"I should create the next Uber\"\n\
Retorne APENAS JSON válido no formato: {\"lines\": [{\"id\": 2, \"text\": \"...\"}]}";

            let payload = serde_json::json!({
                "model": "local-gguf",
                "temperature": 0.0,
                "chat_template_kwargs": { "enable_thinking": false },
                "response_format": { "type": "json_object" },
                "messages": [
                    { "role": "system", "content": spacing_sys },
                    { "role": "user", "content": serde_json::to_string(&serde_json::json!({ "lines": glued_items }))? }
                ]
            });

            if let Ok(mut resp) = agent.post(&endpoint).send_json(&payload) {
                if let Ok(body) = resp.body_mut().read_to_string() {
                    if let Ok(chat) = serde_json::from_str::<ChatResp>(&body) {
                        let raw = chat
                            .choices
                            .first()
                            .map(|c| c.message.content.as_str())
                            .unwrap_or("{}");
                        if let Ok(pairs) = parse_translation_json(raw) {
                            for (id, cleaned) in pairs {
                                if cleaned.trim().is_empty() {
                                    continue;
                                }
                                if let Some(existing) = decisions.iter_mut().find(|d| d.id == id) {
                                    existing.cleaned_text = Some(cleaned);
                                } else {
                                    decisions.push(BlockArbitrationDecision {
                                        id,
                                        keep: true,
                                        category: "caption".into(),
                                        reason_pt: String::new(),
                                        cleaned_text: Some(cleaned),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some(ref mut cb) = on_progress {
        cb(1.0, "Triagem IA concluída.");
    }
    Ok(decisions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_json_strips_think_and_fences() {
        let raw = "<think>reasoning here</think>\n```json\n{\"lines\": [{\"id\": 1, \"text\": \"Olá mundo\"}]}\n```";
        let parsed = parse_translation_json(raw).unwrap();
        assert_eq!(parsed, vec![(1, "Olá mundo".to_string())]);
    }

    #[test]
    fn test_arbitration_json_parse_and_safe_spacing_cleanup() {
        let raw = r#"```json
        {
          "blocks": [
            {"id": 5, "keep": false, "category": "scene_prop", "reason_pt": "Erro de janela de aplicativo", "cleaned_text": ""},
            {"id": 6, "keep": false, "category": "watermark_ui", "reason_pt": "Marca d'água", "cleaned_text": "wow I just created my own iPhone app"},
            {"id": 7, "keep": true, "category": "caption", "reason_pt": "Legenda principal", "cleaned_text": "Eu deveria criar o próximo Uber"}
          ]
        }
        ```"#;
        let decisions = parse_arbitration_json(raw).unwrap();
        assert_eq!(decisions.len(), 3);
        assert!(!decisions[0].keep);
        assert_eq!(decisions[0].reason_pt, "Erro de janela de aplicativo");

        let mk = |id: usize, text: &str| SubtitleEvent {
            id,
            start_ms: 5500,
            end_ms: 7500,
            raw_text: text.into(),
            translated_text: String::new(),
            confidence: 0.94,
            bbox_px: None,
            line_bboxes_px: Vec::new(),
            estimated_font_px: Some(30.0),
            fg_color: None,
            bold_original: None,
            has_box_bg: false,
            box_bg_color: None,
            block_label: "Rodapé".into(),
            enabled: true,
            font_scale: 1.0,
            offset_x_px: 0,
            offset_y_px: 0,
            text_align: None,
            ass_override: String::new(),
            motion_jitter_px: 0.5,
            pixel_instability: 0.0,
            filter_reason: None,
            reveal_steps: Vec::new(),
            dub_script: String::new(),
            dub_emotion: None,
            dub_enabled: true,
        };
        let mut events = vec![
            mk(5, "I DO NOT WANT TO"),
            mk(6, "wowIjustcreatedmyown iPhoneapp"),
            mk(7, "IshouldcreatethenextUber"),
        ];
        // Only #5 is a filter_suspect; #6 & #7 are normal Rodapé captions with glued words
        apply_arbitration_decisions(&mut events, &decisions, &[5]);
        // #5 disabled with sanitized closed-vocabulary IA badge (never raw scary LLM string!)
        assert_eq!(events.len(), 3);
        assert!(!events[0].enabled);
        assert_eq!(events[0].filter_reason.as_deref(), Some("IA: Texto na cena"));
        // #6 false watermark_ui veto MUST be overridden back to enabled=true AND spaces restored!
        assert!(events[1].enabled, "False watermark veto on spoken glued caption must be rejected");
        assert!(events[1].filter_reason.is_none());
        assert_eq!(events[1].raw_text, "wow I just created my own iPhone app");
        // #7 premature Portuguese translation MUST be rejected by the compact similarity guard!
        assert_eq!(events[2].raw_text, "IshouldcreatethenextUber");
    }

    #[test]
    fn test_visual_crop_decision_and_dedicated_spacing_cleanup() {
        let vis_raw = r#"{"is_digital_caption": false, "category": "scene_prop", "reason_pt": "Estampa na roupa"}"#;
        let dec = parse_visual_crop_decision_json(vis_raw, 5).unwrap();
        assert_eq!(dec.id, 5);
        assert!(!dec.keep);
        assert_eq!(dec.reason_pt, "Estampa na roupa");

        let spacing_raw = r#"{"lines": [{"id": 2, "text": "wow I just created my own Website With HTML"}, {"id": 7, "text": "I should create the next Uber"}]}"#;
        let pairs = parse_translation_json(spacing_raw).unwrap();
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0], (2, "wow I just created my own Website With HTML".into()));
        assert_eq!(pairs[1], (7, "I should create the next Uber".into()));
    }
}
