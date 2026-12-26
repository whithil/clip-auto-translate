use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::llm::{
    download_file_streaming, download_vulkan_runtime, find_llama_server, DownloadProgress,
};
use crate::model::tts_models_dir;

use super::markup::DirectedTtsRequest;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TtsPreset {
    #[default]
    Qwen3Tts17B,
    Zonos3Mini,
    FishS2Pro,
}

impl TtsPreset {
    pub const ALL: &'static [Self] = &[Self::Qwen3Tts17B, Self::Zonos3Mini, Self::FishS2Pro];

    pub fn label(self) -> &'static str {
        match self {
            Self::Qwen3Tts17B => "Qwen3-TTS 1.7B",
            Self::Zonos3Mini => "ZONOS3-Mini",
            Self::FishS2Pro => "Fish Audio S2 Pro",
        }
    }

    pub fn short_tagline(self) -> &'static str {
        match self {
            Self::Qwen3Tts17B => "PT-BR + Clonagem fiel (1.5 GB) · Recomendado",
            Self::Zonos3Mini => "Rápido + Controle velocidade/volume (2.0 GB)",
            Self::FishS2Pro => "Máxima expressividade + tags [risada]/[sussurro] (6.3 GB)",
        }
    }

    pub fn filename(self) -> &'static str {
        match self {
            Self::Qwen3Tts17B => "Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf",
            Self::Zonos3Mini => "ZONOS3-Mini-Q8_0.gguf",
            Self::FishS2Pro => "s2-pro-Q8_0.gguf",
        }
    }

    pub fn mmproj_filename(self) -> &'static str {
        match self {
            Self::Qwen3Tts17B => "mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf",
            Self::Zonos3Mini => "mmproj-ZONOS3-Mini-F32.gguf",
            Self::FishS2Pro => "mmproj-s2-pro-BF16.gguf",
        }
    }

    pub fn download_url(self) -> &'static str {
        match self {
            Self::Qwen3Tts17B => "https://huggingface.co/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf",
            Self::Zonos3Mini => "https://huggingface.co/ggml-org/ZONOS3-Mini-GGUF/resolve/main/ZONOS3-Mini-Q8_0.gguf",
            Self::FishS2Pro => "https://huggingface.co/ggml-org/s2-pro-GGUF/resolve/main/s2-pro-Q8_0.gguf",
        }
    }

    pub fn mmproj_url(self) -> &'static str {
        match self {
            Self::Qwen3Tts17B => "https://huggingface.co/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/resolve/main/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf",
            Self::Zonos3Mini => "https://huggingface.co/ggml-org/ZONOS3-Mini-GGUF/resolve/main/mmproj-ZONOS3-Mini-F32.gguf",
            Self::FishS2Pro => "https://huggingface.co/ggml-org/s2-pro-GGUF/resolve/main/mmproj-s2-pro-BF16.gguf",
        }
    }

    /// Whether this model accepts `speaker_ref_text` alongside `speaker_ref_b64` for ICL voice cloning.
    pub fn supports_speaker_ref_text(self) -> bool {
        matches!(self, Self::Qwen3Tts17B | Self::FishS2Pro)
    }

    pub fn total_size_label(self) -> &'static str {
        match self {
            Self::Qwen3Tts17B => "~1.48 GB",
            Self::Zonos3Mini => "~2.00 GB",
            Self::FishS2Pro => "~6.34 GB",
        }
    }
}

#[derive(Debug, Clone)]
pub enum TtsModelSelection {
    Preset(TtsPreset),
    LocalFile {
        model_path: PathBuf,
        mmproj_path: Option<PathBuf>,
        style_preset: TtsPreset,
    },
}

impl Default for TtsModelSelection {
    fn default() -> Self {
        Self::Preset(TtsPreset::Qwen3Tts17B)
    }
}

impl TtsModelSelection {
    pub fn style_preset(&self) -> TtsPreset {
        match self {
            Self::Preset(p) => *p,
            Self::LocalFile { style_preset, .. } => *style_preset,
        }
    }
}

pub fn is_tts_preset_downloaded(preset: TtsPreset) -> bool {
    let dir = tts_models_dir();
    let m = dir.join(preset.filename());
    let mm = dir.join(preset.mmproj_filename());
    m.is_file()
        && fs::metadata(&m).map(|x| x.len() > 1_000_000).unwrap_or(false)
        && mm.is_file()
        && fs::metadata(&mm).map(|x| x.len() > 1_000_000).unwrap_or(false)
}

/// Download (if missing) the GGUF + companion mmproj for `selection`, returning `(model_path, mmproj_path)`.
pub fn ensure_tts_model(
    selection: &TtsModelSelection,
    progress: Option<Arc<DownloadProgress>>,
    cancel: Option<&AtomicBool>,
) -> Result<(PathBuf, Option<PathBuf>)> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        bail!("Download do modelo TTS cancelado.");
    }
    match selection {
        TtsModelSelection::LocalFile {
            model_path,
            mmproj_path,
            ..
        } => {
            if !model_path.is_file() {
                bail!("Arquivo TTS GGUF não encontrado: {}", model_path.display());
            }
            let auto_mmproj = mmproj_path
                .clone()
                .or_else(|| crate::llm::detect_companion_mmproj(model_path));
            Ok((model_path.clone(), auto_mmproj))
        }
        TtsModelSelection::Preset(preset) => {
            let dir = tts_models_dir();
            fs::create_dir_all(&dir)?;
            let model_dest = dir.join(preset.filename());
            let mmproj_dest = dir.join(preset.mmproj_filename());

            if !model_dest.is_file()
                || fs::metadata(&model_dest).map(|m| m.len()).unwrap_or(0) < 1_000_000
            {
                download_file_streaming(preset.download_url(), &model_dest, progress.clone())?;
            }
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                bail!("Download do modelo TTS cancelado.");
            }
            if !mmproj_dest.is_file()
                || fs::metadata(&mmproj_dest).map(|m| m.len()).unwrap_or(0) < 1_000_000
            {
                download_file_streaming(preset.mmproj_url(), &mmproj_dest, progress)?;
            }
            Ok((model_dest, Some(mmproj_dest)))
        }
    }
}

/// Ephemeral one-shot `llama-server` process for `/tts`. Kills & reaps the process on `Drop`
/// so 100% of Vulkan VRAM and system RAM are released immediately after dubbing finishes.
pub struct EphemeralTtsServer {
    child: Child,
    port: u16,
    preset: TtsPreset,
}

impl Drop for EphemeralTtsServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl EphemeralTtsServer {
    pub fn start(
        selection: &TtsModelSelection,
        progress: Option<Arc<DownloadProgress>>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Self> {
        let (model_path, mmproj_path) = ensure_tts_model(selection, progress.clone(), cancel)?;
        let bin = match find_llama_server() {
            Some(b) => b,
            None => download_vulkan_runtime(progress)?,
        };

        let preset = selection.style_preset();
        // Try Vulkan GPU offload first (-ngl 99), fall back to CPU (-ngl 0) if GPU init fails.
        for &ngl in &[99i32, 0i32] {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                bail!("Inicialização do servidor TTS cancelada.");
            }
            let port = find_free_port()?;
            let mut server = spawn_tts_server(&bin, &model_path, mmproj_path.as_deref(), port, ngl, preset)?;
            if wait_for_tts_health(&mut server.child, port, Duration::from_secs(90), cancel)? {
                return Ok(server);
            }
        }

        bail!("Falha ao iniciar servidor efêmero llama-server /tts (Vulkan e CPU falharam).")
    }

    /// Synthesize a single directed block into raw WAV bytes via `POST /tts`.
    pub fn synthesize_wav(
        &self,
        directed: &DirectedTtsRequest,
        speaker_ref_b64: Option<&str>,
        speaker_ref_text: Option<&str>,
    ) -> Result<Vec<u8>> {
        let mut body = Map::new();
        body.insert("input".into(), json!(directed.text));
        body.insert("lang".into(), json!("pt"));
        body.insert("response_format".into(), json!("wav"));
        body.insert("repeat_penalty".into(), json!(1.05));
        body.insert("seed".into(), json!(42));

        if let Some(ref_b64) = speaker_ref_b64 {
            if !ref_b64.is_empty() {
                body.insert("speaker_ref_b64".into(), json!(ref_b64));
                if self.preset.supports_speaker_ref_text() {
                    if let Some(ref_txt) = speaker_ref_text.map(str::trim).filter(|s| !s.is_empty())
                    {
                        body.insert("speaker_ref_text".into(), json!(ref_txt));
                    }
                }
            }
        }

        // CRITICAL: Only ZONOS3-Mini supports speed/loudness on llama-server /tts;
        // other models return HTTP 400 if non-default speed or loudness is sent.
        if self.preset == TtsPreset::Zonos3Mini {
            if let Some(sp) = directed.speed {
                body.insert("speed".into(), json!(sp));
            }
            if let Some(ld) = directed.loudness_lufs {
                body.insert("loudness".into(), json!(ld));
            }
        }

        let url = format!("http://127.0.0.1:{}/tts", self.port);
        let agent = ureq::Agent::new_with_config(
            ureq::config::Config::builder()
                .timeout_global(Some(Duration::from_secs(180)))
                .build(),
        );
        let mut resp = agent
            .post(&url)
            .send_json(Value::Object(body))
            .with_context(|| format!("Erro ao chamar POST {}", url))?;

        let wav_bytes = resp
            .body_mut()
            .with_config()
            .limit(64 * 1024 * 1024)
            .read_to_vec()
            .context("Erro ao ler resposta WAV do llama-server /tts")?;

        if wav_bytes.len() < 44 || &wav_bytes[0..4] != b"RIFF" {
            let preview = String::from_utf8_lossy(&wav_bytes[..wav_bytes.len().min(200)]);
            bail!(
                "Resposta inválida do servidor TTS (esperado WAV RIFF, recebido {} bytes): {}",
                wav_bytes.len(),
                preview
            );
        }
        Ok(wav_bytes)
    }
}

fn find_free_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

fn spawn_tts_server(
    bin: &Path,
    model: &Path,
    mmproj: Option<&Path>,
    port: u16,
    gpu_layers: i32,
    preset: TtsPreset,
) -> Result<EphemeralTtsServer> {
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
        "-c",
        "4096",
        "--tts-lang",
        "pt",
    ]);

    if let Some(mm) = mmproj {
        cmd.args(["--mmproj", &mm.to_string_lossy()]);
    }

    let log_dir = std::env::temp_dir().join("clip-auto-translate");
    let _ = fs::create_dir_all(&log_dir);
    let stderr_cfg = fs::File::create(log_dir.join("llama_tts_stderr.log"))
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());
    cmd.stdout(Stdio::null()).stderr(stderr_cfg);
    let child = cmd
        .spawn()
        .with_context(|| format!("Falha ao iniciar {}", bin.display()))?;
    Ok(EphemeralTtsServer {
        child,
        port,
        preset,
    })
}

fn wait_for_tts_health(
    child: &mut Child,
    port: u16,
    timeout: Duration,
    cancel: Option<&AtomicBool>,
) -> Result<bool> {
    let deadline = Instant::now() + timeout;
    let url = format!("http://127.0.0.1:{}/health", port);
    let agent = ureq::Agent::new_with_config(
        ureq::config::Config::builder()
            .timeout_global(Some(Duration::from_secs(2)))
            .http_status_as_error(false)
            .build(),
    );

    while Instant::now() < deadline {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            bail!("Inicialização do servidor TTS cancelada.");
        }
        if let Some(_status) = child.try_wait()? {
            return Ok(false);
        }
        if let Ok(resp) = agent.get(&url).call() {
            if resp.status().as_u16() == 200 {
                return Ok(true);
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    Err(anyhow!(
        "Tempo esgotado aguardando llama-server /tts na porta {}",
        port
    ))
}
