use anyhow::{anyhow, bail, Context, Result};
use fancy_regex::Regex;
use memmap2::Mmap;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorRef};
use rayon::prelude::*;
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use serde::Deserialize;
use std::borrow::Cow;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::llm::{download_file_streaming, DownloadProgress};
use crate::model::{
    kitten_discord_data_dir, onnx_models_dir, DubEmotionProfile, SubtitleEvent,
};

use super::markup::parse_kitten_markup;
use super::mixer::read_wav_mono_f32;

pub const SAMPLE_RATE: usize = 16_000;
const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;
const NUM_MEL_BINS: usize = 128;
const CHUNK_SECS: usize = 30;
const NUM_SAMPLES: usize = CHUNK_SECS * SAMPLE_RATE; // 480_000
const NUM_MEL_FRAMES: usize = NUM_SAMPLES / HOP_LENGTH; // 3_000
const NUM_FREQ_BINS: usize = N_FFT / 2 + 1; // 201

const KITTEN_MODEL_FOLDER: &str = "kitten-asr-small-enhanced-onnx-int8";
const KITTEN_HF_BASE: &str =
    "https://huggingface.co/zhaoyang-jia/kitten-asr-small-enhanced-onnx-int8/resolve/main";

const KITTEN_REQUIRED_FILES: &[&str] = &[
    "config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "kitten_asr_small_enhanced_audio_encoder.onnx",
    "kitten_asr_small_enhanced_audio_encoder.onnx.data",
    "kitten_asr_small_enhanced_decoder.onnx",
    "kitten_asr_small_enhanced_decoder.onnx.data",
    "kitten_asr_small_enhanced_embed_tokens.bin",
];

const PRETOKENIZE_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Locate an already-installed Kitten-ASR Enhanced ONNX directory, preferring zero-copy reuse
/// from `~/.local/share/kitten-discord-accessibility/models/kitten-asr-small-enhanced-onnx-int8`.
pub fn find_installed_kitten_model_dir() -> Option<PathBuf> {
    let candidates = [
        kitten_discord_data_dir()
            .join("models")
            .join(KITTEN_MODEL_FOLDER),
        onnx_models_dir().join(KITTEN_MODEL_FOLDER),
    ];
    candidates
        .into_iter()
        .find(|dir| is_valid_kitten_dir(dir))
}

pub fn is_valid_kitten_dir(dir: &Path) -> bool {
    KITTEN_REQUIRED_FILES.iter().all(|f| {
        let p = dir.join(f);
        p.is_file() && fs::metadata(&p).map(|m| m.len() > 0).unwrap_or(false)
    })
}

/// Ensure Kitten-ASR Enhanced ONNX is available locally, zero-copy reusing the sibling install
/// or downloading from Hugging Face on demand.
pub fn ensure_kitten_model_dir(
    progress: Option<Arc<DownloadProgress>>,
    cancel: Option<&AtomicBool>,
) -> Result<PathBuf> {
    if let Some(existing) = find_installed_kitten_model_dir() {
        return Ok(existing);
    }

    let target_dir = onnx_models_dir().join(KITTEN_MODEL_FOLDER);
    fs::create_dir_all(&target_dir)?;

    for (idx, file_name) in KITTEN_REQUIRED_FILES.iter().enumerate() {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            bail!("Download do Kitten-ASR cancelado.");
        }
        let dest = target_dir.join(file_name);
        if dest.is_file() && fs::metadata(&dest).map(|m| m.len() > 0).unwrap_or(false) {
            continue;
        }
        let url = format!("{}/{}", KITTEN_HF_BASE, file_name);
        download_file_streaming(&url, &dest, progress.clone())
            .with_context(|| format!("Falha ao baixar Kitten-ASR ({}/{}) {}", idx + 1, KITTEN_REQUIRED_FILES.len(), file_name))?;
    }

    if !is_valid_kitten_dir(&target_dir) {
        bail!("Diretório Kitten-ASR incompleto após download.");
    }
    Ok(target_dir)
}

/// Analyze emotions, delivery style, non-verbals and emphasis for each enabled `SubtitleEvent`
/// from a 16 kHz mono WAV track. Drops ONNX sessions cleanly before returning.
pub fn analyze_clip_emotions<F>(
    vocals_16k_wav: &Path,
    events: &mut [SubtitleEvent],
    download_progress: Option<Arc<DownloadProgress>>,
    mut on_progress: F,
    cancel: Option<&AtomicBool>,
) -> Result<usize>
where
    F: FnMut(f32, &str),
{
    on_progress(0.02, "Carregando Kitten-ASR Enhanced ONNX...");
    let model_dir = ensure_kitten_model_dir(download_progress.clone(), cancel)?;
    let (samples, sr) = read_wav_mono_f32(vocals_16k_wav)?;
    if sr != SAMPLE_RATE as u32 {
        bail!(
            "Kitten-ASR exige WAV 16 kHz mono (recebido {} Hz)",
            sr
        );
    }
    if samples.is_empty() {
        return Ok(0);
    }

    let mut engine = KittenAsrEngine::load(&model_dir, download_progress)?;

    let enabled_indices: Vec<usize> = events
        .iter()
        .enumerate()
        .filter(|(_, e)| e.enabled && e.dub_enabled && !e.effective_dub_text().is_empty())
        .map(|(i, _)| i)
        .collect();
    let total = enabled_indices.len().max(1);
    let mut analyzed = 0usize;

    for (pos, &ev_idx) in enabled_indices.iter().enumerate() {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            bail!("Análise de emoções Kitten-ASR cancelada.");
        }
        let ev = &events[ev_idx];
        // Add 250ms context padding on each side without exceeding audio bounds
        let start_s = (ev.start_ms.saturating_sub(250) as usize * SAMPLE_RATE) / 1000;
        let end_s = (((ev.end_ms + 250) as usize * SAMPLE_RATE) / 1000).min(samples.len());
        if end_s <= start_s + 1600 {
            continue;
        }
        let slice = &samples[start_s..end_s];
        // Skip near-silent slices
        let rms = (slice.iter().map(|s| s * s).sum::<f32>() / slice.len() as f32).sqrt();
        if rms < 0.004 {
            continue;
        }

        let frac = 0.08 + 0.88 * (pos as f32 / total as f32);
        on_progress(
            frac,
            &format!("Kitten-ASR analisando emoção {}/{}...", pos + 1, total),
        );

        let ref_text = ev.raw_text.replace('\n', " ");
        let ref_opt = if ref_text.trim().is_empty() {
            None
        } else {
            Some(ref_text.trim())
        };

        match engine.transcribe_chunk_cancellable(slice, ref_opt, cancel) {
            Ok(enriched) => {
                let profile: DubEmotionProfile = parse_kitten_markup(&enriched);
                events[ev_idx].dub_emotion = Some(profile);
                analyzed += 1;
            }
            Err(err) => {
                eprintln!("[kitten-asr] bloco #{} ignorado: {}", ev.id, err);
            }
        }
    }

    // Explicitly drop ONNX sessions before returning to guarantee zero VRAM/RAM retention
    drop(engine);
    on_progress(1.0, &format!("Kitten-ASR concluiu {} blocos.", analyzed));
    Ok(analyzed)
}

#[derive(Debug, Clone)]
struct ModelConfig {
    audio_token_id: i32,
    eos_token_id: i32,
    n_window: usize,
    hidden_size: usize,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    tie_word_embeddings: bool,
}

#[derive(Debug, Deserialize)]
struct RawConfig {
    eos_token_id: i32,
    thinker_config: RawThinkerConfig,
}

#[derive(Debug, Deserialize)]
struct RawThinkerConfig {
    audio_token_id: i32,
    audio_config: RawAudioConfig,
    text_config: RawTextConfig,
}

#[derive(Debug, Deserialize)]
struct RawAudioConfig {
    n_window: usize,
}

#[derive(Debug, Deserialize)]
struct RawTextConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    tie_word_embeddings: bool,
}

impl ModelConfig {
    fn load(dir: &Path) -> Result<Self> {
        let raw_str = fs::read_to_string(dir.join("config.json"))
            .context("erro ao ler config.json do Kitten-ASR")?;
        let raw: RawConfig =
            serde_json::from_str(&raw_str).context("erro ao parsear config.json do Kitten-ASR")?;
        Ok(Self {
            audio_token_id: raw.thinker_config.audio_token_id,
            eos_token_id: raw.eos_token_id,
            n_window: raw.thinker_config.audio_config.n_window,
            hidden_size: raw.thinker_config.text_config.hidden_size,
            num_layers: raw.thinker_config.text_config.num_hidden_layers,
            num_kv_heads: raw.thinker_config.text_config.num_key_value_heads,
            head_dim: raw.thinker_config.text_config.head_dim,
            vocab_size: raw.thinker_config.text_config.vocab_size,
            tie_word_embeddings: raw.thinker_config.text_config.tie_word_embeddings,
        })
    }

    fn audio_out_len(&self) -> usize {
        let chunk_len = self.n_window * 2;
        let n = NUM_MEL_FRAMES;
        let leave = n % chunk_len;
        let feat_len = (leave as isize - 1).div_euclid(2) + 1;
        let step1 = (feat_len - 1).div_euclid(2) + 1;
        let step2 = (step1 - 1).div_euclid(2) + 1;
        (step2 as usize) + (n / chunk_len) * 13
    }
}

pub struct KittenAsrEngine {
    cfg: ModelConfig,
    tokenizer: BpeTokenizer,
    feature: FeatureExtractor,
    encoder: Session,
    decoder: Session,
    embed_mmap: Mmap,
    decoder_first_output: &'static str,
    decoder_in_names: Vec<String>,
    decoder_kv_out_names: Vec<String>,
}

impl KittenAsrEngine {
    pub fn load(model_dir: &Path, download_progress: Option<Arc<DownloadProgress>>) -> Result<Self> {
        let env = crate::ocr::init_ort_dynamic(download_progress)?;
        let cfg = ModelConfig::load(model_dir)?;
        let tokenizer = BpeTokenizer::load_from_dir(model_dir)?;

        let embed_path = find_file_with_suffix(model_dir, "_embed_tokens.bin")?;
        let embed_file = File::open(&embed_path)
            .with_context(|| format!("erro ao abrir {}", embed_path.display()))?;
        let expected_bytes = cfg.vocab_size * cfg.hidden_size * 4;
        let actual_bytes = embed_file.metadata()?.len() as usize;
        if actual_bytes != expected_bytes {
            bail!(
                "tamanho inválido para {}: {} bytes (esperado {})",
                embed_path.display(),
                actual_bytes,
                expected_bytes
            );
        }
        // SAFETY: read-only weight file remains immutable for the lifetime of Mmap.
        let embed_mmap = unsafe { Mmap::map(&embed_file) }
            .context("erro ao mapear embed_tokens.bin em memória")?;

        let encoder_path = find_file_with_suffix(model_dir, "_audio_encoder.onnx")?;
        let decoder_path = find_file_with_suffix(model_dir, "_decoder.onnx")?;

        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(4);

        let encoder = Session::builder(&env)?
            .with_optimization_level(GraphOptimizationLevel::All)
            .unwrap_or_else(|e| e.recover())
            .with_intra_threads(threads)
            .unwrap_or_else(|e| e.recover())
            .with_inter_threads(1)
            .unwrap_or_else(|e| e.recover())
            .commit_from_file(&encoder_path)
            .with_context(|| format!("falha ao carregar {}", encoder_path.display()))?;

        let decoder = Session::builder(&env)?
            .with_optimization_level(GraphOptimizationLevel::All)
            .unwrap_or_else(|e| e.recover())
            .with_intra_threads(threads)
            .unwrap_or_else(|e| e.recover())
            .with_inter_threads(1)
            .unwrap_or_else(|e| e.recover())
            .with_memory_pattern(false)
            .unwrap_or_else(|e| e.recover())
            .commit_from_file(&decoder_path)
            .with_context(|| format!("falha ao carregar {}", decoder_path.display()))?;

        let decoder_first_output = if cfg.tie_word_embeddings {
            "hidden_states"
        } else {
            "logits"
        };

        let mut decoder_in_names = Vec::with_capacity(2 + 2 * cfg.num_layers);
        decoder_in_names.push("inputs_embeds".to_string());
        decoder_in_names.push("attention_mask".to_string());
        let mut decoder_kv_out_names = Vec::with_capacity(2 * cfg.num_layers);
        for i in 0..cfg.num_layers {
            decoder_in_names.push(format!("past_key_{i}"));
            decoder_in_names.push(format!("past_value_{i}"));
            decoder_kv_out_names.push(format!("present_key_{i}"));
            decoder_kv_out_names.push(format!("present_value_{i}"));
        }

        Ok(Self {
            cfg,
            tokenizer,
            feature: FeatureExtractor::new(),
            encoder,
            decoder,
            embed_mmap,
            decoder_first_output,
            decoder_in_names,
            decoder_kv_out_names,
        })
    }

    pub fn transcribe_chunk_cancellable(
        &mut self,
        samples_16k: &[f32],
        reference_transcript: Option<&str>,
        cancel: Option<&AtomicBool>,
    ) -> Result<String> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            bail!("inferência Kitten cancelada");
        }
        let max_new_tokens = if let Some(ref_txt) = reference_transcript {
            (ref_txt.split_whitespace().count() * 3 + 32).clamp(48, 192)
        } else {
            160
        };

        let mel = self.feature.log_mel_spectrogram(samples_16k);
        let audio_pad_count = self.cfg.audio_out_len();
        let hidden_size = self.cfg.hidden_size;

        let audio_embeds: Vec<f32> = {
            let in_tensor = TensorRef::from_array_view((
                [1usize, NUM_MEL_BINS, NUM_MEL_FRAMES],
                mel.as_slice(),
            ))
            .context("erro ao criar tensor input_features")?;
            let outputs = self
                .encoder
                .run(ort::inputs! { "input_features" => in_tensor })
                .context("erro ao executar audio_encoder.onnx")?;
            let (_, slice) = outputs["audio_embeds"]
                .try_extract_tensor::<f32>()
                .context("erro ao extrair tensor audio_embeds")?;
            slice.to_vec()
        };

        let expected_embeds = audio_pad_count * hidden_size;
        if audio_embeds.len() != expected_embeds {
            bail!(
                "audio_encoder retornou {} floats, esperado {}",
                audio_embeds.len(),
                expected_embeds
            );
        }

        let system_text = match reference_transcript.map(str::trim).filter(|s| !s.is_empty()) {
            Some(reference) => format!("Reference Transcript: {reference}\nEnriched Transcript:"),
            None => String::new(),
        };
        let prompt = build_prompt(&system_text, audio_pad_count);
        let prompt_ids = self.tokenizer.encode(&prompt)?;
        let seq_len = prompt_ids.len();
        let mut inputs_embeds = vec![0.0f32; seq_len * hidden_size];
        let mut audio_cursor = 0usize;
        for (i, &id) in prompt_ids.iter().enumerate() {
            let dst = &mut inputs_embeds[i * hidden_size..(i + 1) * hidden_size];
            if id == self.cfg.audio_token_id {
                let src = &audio_embeds[audio_cursor * hidden_size..(audio_cursor + 1) * hidden_size];
                dst.copy_from_slice(src);
                audio_cursor += 1;
            } else {
                self.copy_embed_row(id, dst);
            }
        }

        let mut kv_tensors: Vec<DynValue> = Vec::with_capacity(self.cfg.num_layers * 2);
        let empty_shape = [1usize, self.cfg.num_kv_heads, 0, self.cfg.head_dim];
        for _ in 0..(self.cfg.num_layers * 2) {
            let empty_t = Tensor::<f32>::from_array((empty_shape, Vec::<f32>::new()))
                .context("erro ao criar tensor KV vazio")?
                .into_dyn();
            kv_tensors.push(empty_t);
        }

        let mut cache_len = 0usize;
        let mut next_id =
            self.run_decoder_step(&mut kv_tensors, &mut cache_len, &inputs_embeds, seq_len)?;

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut token_embed = vec![0.0f32; hidden_size];
        for _ in 0..max_new_tokens {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                bail!("inferência Kitten cancelada");
            }
            generated.push(next_id);
            if next_id == self.cfg.eos_token_id {
                break;
            }
            self.copy_embed_row(next_id, &mut token_embed);
            next_id =
                self.run_decoder_step(&mut kv_tensors, &mut cache_len, &token_embed, 1)?;
        }

        Ok(self.parse_generated_text(&generated))
    }

    fn run_decoder_step(
        &mut self,
        kv_tensors: &mut [DynValue],
        cache_len: &mut usize,
        inputs_embeds: &[f32],
        seq_len: usize,
    ) -> Result<i32> {
        let total_len = *cache_len + seq_len;
        let mask_data = vec![1i64; total_len];

        let embeds_t = TensorRef::from_array_view((
            [1usize, seq_len, self.cfg.hidden_size],
            inputs_embeds,
        ))
        .context("erro ao criar tensor inputs_embeds")?;
        let mask_t = TensorRef::from_array_view(([1usize, total_len], mask_data.as_slice()))
            .context("erro ao criar tensor attention_mask")?;

        let mut run_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(self.decoder_in_names.len());
        run_inputs.push((Cow::Borrowed("inputs_embeds"), embeds_t.into()));
        run_inputs.push((Cow::Borrowed("attention_mask"), mask_t.into()));
        for (idx, kv) in kv_tensors.iter().enumerate() {
            run_inputs.push((
                Cow::Borrowed(self.decoder_in_names[2 + idx].as_str()),
                kv.into(),
            ));
        }

        let mut outputs = self
            .decoder
            .run(run_inputs)
            .context("erro ao executar passo do decoder.onnx")?;

        let next_id = {
            let (_, out_slice) = outputs[self.decoder_first_output]
                .try_extract_tensor::<f32>()
                .context("erro ao extrair saída do decoder")?;
            let last_hidden = if out_slice.len() > self.cfg.hidden_size && self.cfg.tie_word_embeddings
            {
                &out_slice[out_slice.len() - self.cfg.hidden_size..]
            } else {
                out_slice
            };
            if self.cfg.tie_word_embeddings {
                argmax_tied_projection(
                    &self.embed_mmap,
                    self.cfg.vocab_size,
                    self.cfg.hidden_size,
                    last_hidden,
                )
            } else {
                argmax_slice(out_slice)
            }
        };

        for (idx, out_name) in self.decoder_kv_out_names.iter().enumerate() {
            let updated = outputs
                .remove(out_name.as_str())
                .ok_or_else(|| anyhow!("saída KV ausente no decoder: {out_name}"))?;
            kv_tensors[idx] = updated;
        }
        *cache_len = total_len;
        Ok(next_id)
    }

    fn copy_embed_row(&self, token_id: i32, dst: &mut [f32]) {
        if token_id < 0 || (token_id as usize) >= self.cfg.vocab_size {
            dst.fill(0.0);
            return;
        }
        let row_bytes = self.cfg.hidden_size * 4;
        let start = (token_id as usize) * row_bytes;
        let row_raw = &self.embed_mmap[start..start + row_bytes];
        for (out, chunk4) in dst.iter_mut().zip(row_raw.chunks_exact(4)) {
            *out = f32::from_le_bytes([chunk4[0], chunk4[1], chunk4[2], chunk4[3]]);
        }
    }

    fn parse_generated_text(&self, ids: &[i32]) -> String {
        if let Some(asr_id) = self.tokenizer.special_token_id("<asr_text>") {
            if let Some(pos) = ids.iter().position(|&id| id == asr_id) {
                return self.tokenizer.decode(&ids[pos + 1..], true);
            }
        }
        self.tokenizer.decode(ids, true)
    }
}

fn find_file_with_suffix(dir: &Path, suffix: &str) -> Result<PathBuf> {
    for entry in fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_file() {
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                if name.ends_with(suffix) {
                    return Ok(p);
                }
            }
        }
    }
    bail!("Arquivo com sufixo '{}' não encontrado em {}", suffix, dir.display())
}

fn argmax_slice(slice: &[f32]) -> i32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as i32
}

fn argmax_tied_projection(
    embed_mmap: &[u8],
    vocab_size: usize,
    hidden_size: usize,
    hidden: &[f32],
) -> i32 {
    let row_bytes = hidden_size * 4;
    let vocab_bytes = &embed_mmap[..vocab_size * row_bytes];

    let (best_id, _) = vocab_bytes
        .par_chunks_exact(row_bytes)
        .enumerate()
        .map(|(vocab_id, row_raw)| {
            let mut sum = 0.0f32;
            for (&h, chunk4) in hidden.iter().zip(row_raw.chunks_exact(4)) {
                let w = f32::from_le_bytes([chunk4[0], chunk4[1], chunk4[2], chunk4[3]]);
                sum += h * w;
            }
            (vocab_id as i32, sum)
        })
        .reduce(
            || (0i32, f32::NEG_INFINITY),
            |a, b| if b.1 > a.1 { b } else { a },
        );

    best_id
}

fn build_prompt(system_text: &str, audio_pad_count: usize) -> String {
    let mut s = String::with_capacity(128 + audio_pad_count * 13);
    s.push_str("<|im_start|>system\n");
    s.push_str(system_text);
    s.push_str("<|im_end|>\n<|im_start|>user\n<|audio_start|>");
    for _ in 0..audio_pad_count {
        s.push_str("<|audio_pad|>");
    }
    s.push_str("<|audio_end|><|im_end|>\n<|im_start|>assistant\n");
    s
}

// ---------------------------------------------------------------------------
// 128-bin Slaney Log-Mel Feature Extractor (bit-exact with WhisperFeatureExtractor)
// ---------------------------------------------------------------------------

struct FeatureExtractor {
    window: Vec<f64>,
    filters: Vec<f64>,
    fft: Arc<dyn Fft<f64>>,
}

impl FeatureExtractor {
    fn new() -> Self {
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        Self {
            window: hann_window(N_FFT),
            filters: mel_filter_bank(),
            fft,
        }
    }

    fn log_mel_spectrogram(&self, samples: &[f32]) -> Vec<f32> {
        let mut wave = vec![0.0f64; NUM_SAMPLES];
        let n = samples.len().min(NUM_SAMPLES);
        for (dst, &src) in wave[..n].iter_mut().zip(&samples[..n]) {
            *dst = src as f64;
        }

        let padded = reflect_pad(&wave, N_FFT / 2);
        let mut frame_mel = vec![0.0f64; NUM_MEL_FRAMES * NUM_MEL_BINS];
        let mut fft_buf = vec![Complex::new(0.0f64, 0.0f64); N_FFT];
        let mut power = vec![0.0f64; NUM_FREQ_BINS];

        let mut max_val = f64::NEG_INFINITY;
        for f in 0..NUM_MEL_FRAMES {
            let start = f * HOP_LENGTH;
            for i in 0..N_FFT {
                fft_buf[i] = Complex::new(padded[start + i] * self.window[i], 0.0);
            }
            self.fft.process(&mut fft_buf);

            for i in 0..NUM_FREQ_BINS {
                let c = fft_buf[i];
                power[i] = c.re * c.re + c.im * c.im;
            }

            let row_offset = f * NUM_MEL_BINS;
            for k in 0..NUM_MEL_BINS {
                let mut sum = 0.0f64;
                for i in 0..NUM_FREQ_BINS {
                    sum += self.filters[i * NUM_MEL_BINS + k] * power[i];
                }
                if sum < 1e-10 {
                    sum = 1e-10;
                }
                let log_val = sum.log10();
                if log_val > max_val {
                    max_val = log_val;
                }
                frame_mel[row_offset + k] = log_val;
            }
        }

        let floor = max_val - 8.0;
        let mut mel = vec![0.0f32; NUM_MEL_BINS * NUM_MEL_FRAMES];
        for f in 0..NUM_MEL_FRAMES {
            let row_offset = f * NUM_MEL_BINS;
            for k in 0..NUM_MEL_BINS {
                let mut v = frame_mel[row_offset + k];
                if v < floor {
                    v = floor;
                }
                v = (v + 4.0) / 4.0;
                mel[k * NUM_MEL_FRAMES + f] = v as f32;
            }
        }
        mel
    }
}

fn hertz_to_mel_slaney(freq: f64) -> f64 {
    const MIN_LOG_HERTZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 27.0 / 6.4f64.ln();
    if freq >= MIN_LOG_HERTZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HERTZ).ln() * logstep
    } else {
        3.0 * freq / 200.0
    }
}

fn mel_to_hertz_slaney(mel: f64) -> f64 {
    const MIN_LOG_HERTZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 6.4f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HERTZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

fn mel_filter_bank() -> Vec<f64> {
    let mel_min = hertz_to_mel_slaney(0.0);
    let mel_max = hertz_to_mel_slaney(8000.0);

    let mut filter_freqs = vec![0.0f64; NUM_MEL_BINS + 2];
    for (i, item) in filter_freqs.iter_mut().enumerate() {
        let mel = mel_min + (mel_max - mel_min) * (i as f64) / ((NUM_MEL_BINS + 1) as f64);
        *item = mel_to_hertz_slaney(mel);
    }

    let mut fft_freqs = vec![0.0f64; NUM_FREQ_BINS];
    for (i, item) in fft_freqs.iter_mut().enumerate() {
        *item = ((SAMPLE_RATE / 2) as f64) * (i as f64) / ((NUM_FREQ_BINS - 1) as f64);
    }

    let mut filters = vec![0.0f64; NUM_FREQ_BINS * NUM_MEL_BINS];
    for k in 0..NUM_MEL_BINS {
        let diff_down = filter_freqs[k + 1] - filter_freqs[k];
        let diff_up = filter_freqs[k + 2] - filter_freqs[k + 1];
        let enorm = 2.0 / (filter_freqs[k + 2] - filter_freqs[k]);
        for i in 0..NUM_FREQ_BINS {
            let down_slope = -(filter_freqs[k] - fft_freqs[i]) / diff_down;
            let up_slope = (filter_freqs[k + 2] - fft_freqs[i]) / diff_up;
            let v = down_slope.min(up_slope).max(0.0);
            filters[i * NUM_MEL_BINS + k] = v * enorm;
        }
    }
    filters
}

fn hann_window(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f64) / (n as f64)).cos())
        .collect()
}

fn reflect_pad(x: &[f64], pad: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![0.0f64; n + 2 * pad];
    for i in 0..pad {
        out[pad - 1 - i] = x[(i + 1) % n];
        out[pad + n + i] = x[n - 2 - i];
    }
    out[pad..pad + n].copy_from_slice(x);
    out
}

// ---------------------------------------------------------------------------
// Qwen2 / Kitten-ASR Byte-Level BPE Tokenizer
// ---------------------------------------------------------------------------

struct BpeTokenizer {
    token_to_id: HashMap<String, i32>,
    id_to_token: Vec<String>,
    merge_rank: HashMap<(String, String), usize>,
    special: HashMap<String, i32>,
    special_by_id: HashMap<i32, String>,
    special_sorted: Vec<String>,
    split_re: Regex,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl BpeTokenizer {
    fn load_from_dir(dir: &Path) -> Result<Self> {
        let (byte_to_char, char_to_byte) = build_byte_level_mapping();
        let split_re =
            Regex::new(PRETOKENIZE_PATTERN).context("erro ao compilar regex do tokenizador")?;

        let vocab_raw = fs::read_to_string(dir.join("vocab.json"))
            .context("erro ao ler vocab.json do Kitten-ASR")?;
        let vocab: HashMap<String, i32> =
            serde_json::from_str(&vocab_raw).context("erro ao parsear vocab.json")?;

        let max_id = vocab.values().copied().max().unwrap_or(-1);
        let mut id_to_token = vec![String::new(); (max_id + 1).max(0) as usize];
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (tok, id) in vocab {
            if id >= 0 && (id as usize) < id_to_token.len() {
                id_to_token[id as usize] = tok.clone();
            }
            token_to_id.insert(tok, id);
        }

        let merges_file = File::open(dir.join("merges.txt"))
            .context("erro ao abrir merges.txt do Kitten-ASR")?;
        let mut merge_rank = HashMap::new();
        let mut rank = 0usize;
        for line in BufReader::new(merges_file).lines() {
            let line = line?;
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                merge_rank.insert((a.to_string(), b.to_string()), rank);
                rank += 1;
            }
        }

        let added_raw = fs::read_to_string(dir.join("added_tokens.json"))
            .context("erro ao ler added_tokens.json do Kitten-ASR")?;
        let added: HashMap<String, i32> =
            serde_json::from_str(&added_raw).context("erro ao parsear added_tokens.json")?;

        let mut special = HashMap::with_capacity(added.len());
        let mut special_by_id = HashMap::with_capacity(added.len());
        for (content, id) in added {
            special.insert(content.clone(), id);
            special_by_id.insert(id, content.clone());
            if id >= 0 {
                let idx = id as usize;
                if idx >= id_to_token.len() {
                    id_to_token.resize(idx + 1, String::new());
                }
                if id_to_token[idx].is_empty() {
                    id_to_token[idx] = content.clone();
                }
            }
            token_to_id.entry(content).or_insert(id);
        }

        let mut special_sorted: Vec<String> = special.keys().cloned().collect();
        special_sorted.sort_by_key(|s| std::cmp::Reverse(s.len()));

        Ok(Self {
            token_to_id,
            id_to_token,
            merge_rank,
            special,
            special_by_id,
            special_sorted,
            split_re,
            byte_to_char,
            char_to_byte,
        })
    }

    fn special_token_id(&self, token: &str) -> Option<i32> {
        self.special.get(token).copied()
    }

    fn encode(&self, mut text: &str) -> Result<Vec<i32>> {
        let mut ids = Vec::new();
        while !text.is_empty() {
            let mut earliest: Option<(usize, &str)> = None;
            for spec in &self.special_sorted {
                if let Some(pos) = text.find(spec.as_str()) {
                    match earliest {
                        None => earliest = Some((pos, spec.as_str())),
                        Some((best_pos, _)) if pos < best_pos => {
                            earliest = Some((pos, spec.as_str()));
                        }
                        _ => {}
                    }
                }
            }

            let (segment, spec_opt, rest) = match earliest {
                None => (text, None, ""),
                Some((pos, spec)) => (&text[..pos], Some(spec), &text[pos + spec.len()..]),
            };

            if !segment.is_empty() {
                self.encode_no_special(segment, &mut ids)?;
            }
            if let Some(spec) = spec_opt {
                if let Some(&id) = self.special.get(spec) {
                    ids.push(id);
                }
            }
            text = rest;
        }
        Ok(ids)
    }

    fn encode_no_special(&self, text: &str, out: &mut Vec<i32>) -> Result<()> {
        for mat in self.split_re.find_iter(text) {
            let mat = mat.context("erro ao aplicar pretokenizer regex")?;
            let piece = mat.as_str();
            let symbols: Vec<String> = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect();
            let merged = self.bpe_merge(symbols);
            for tok in merged {
                if let Some(&id) = self.token_to_id.get(&tok) {
                    out.push(id);
                } else {
                    for ch in tok.chars() {
                        let single = ch.to_string();
                        if let Some(&id) = self.token_to_id.get(&single) {
                            out.push(id);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn bpe_merge(&self, mut symbols: Vec<String>) -> Vec<String> {
        if symbols.len() < 2 {
            return symbols;
        }
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..symbols.len() - 1 {
                if let Some(&rank) = self
                    .merge_rank
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                {
                    match best {
                        None => best = Some((rank, i)),
                        Some((best_rank, _)) if rank < best_rank => best = Some((rank, i)),
                        _ => {}
                    }
                }
            }
            let Some((_, idx)) = best else {
                return symbols;
            };
            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols[idx] = merged;
            symbols.remove(idx + 1);
            if symbols.len() < 2 {
                return symbols;
            }
        }
    }

    fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();

        let flush_bytes = |buf: &mut Vec<u8>, dst: &mut String| {
            if !buf.is_empty() {
                dst.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };

        for &id in ids {
            if skip_special && self.special_by_id.contains_key(&id) {
                continue;
            }
            if id < 0 || (id as usize) >= self.id_to_token.len() {
                continue;
            }
            let tok = &self.id_to_token[id as usize];
            if tok.is_empty() {
                continue;
            }
            if self.special_by_id.contains_key(&id) {
                flush_bytes(&mut byte_buf, &mut out);
                out.push_str(tok);
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    byte_buf.push(b);
                }
            }
        }
        flush_bytes(&mut byte_buf, &mut out);
        out
    }
}

fn build_byte_level_mapping() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut next_cp = 256u32;
    for (b, slot) in byte_to_char.iter_mut().enumerate() {
        let is_nice = (0x21..=0x7E).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b);
        if is_nice {
            *slot = char::from_u32(b as u32).unwrap();
        } else {
            *slot = char::from_u32(next_cp).unwrap();
            next_cp += 1;
        }
    }
    let mut char_to_byte = HashMap::with_capacity(256);
    for (b, &ch) in byte_to_char.iter().enumerate() {
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}
