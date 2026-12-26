pub mod kitten_asr;
pub mod markup;
pub mod mixer;
pub mod tts_engine;

use anyhow::{bail, Result};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::llm::DownloadProgress;
use crate::model::{DubEmotionProfile, SubtitleEvent, VideoInfo};

use self::kitten_asr::analyze_clip_emotions;
use self::markup::direct_text_for_tts;
use self::mixer::{
    extract_audio_16k_mono, extract_best_speaker_reference, load_custom_speaker_reference,
    mix_dubbed_timeline, prepare_background_bed, trim_and_fit_block_wav, PlacedDubClip,
    SpeakerReference,
};
use self::tts_engine::{EphemeralTtsServer, TtsModelSelection};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DubVoiceMode {
    #[default]
    CloneOriginalSpeaker,
    CustomSample(PathBuf),
}

#[derive(Debug, Clone)]
pub struct DubbingConfig {
    pub model: TtsModelSelection,
    pub use_kitten_emotions: bool,
    pub preserve_background: bool,
    pub bg_volume: f32,
    pub voice_mode: DubVoiceMode,
}

impl Default for DubbingConfig {
    fn default() -> Self {
        Self {
            model: TtsModelSelection::default(),
            use_kitten_emotions: true,
            preserve_background: true,
            bg_volume: 0.35,
            voice_mode: DubVoiceMode::CloneOriginalSpeaker,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DubbingOutcome {
    pub dubbed_mix_wav: PathBuf,
    pub block_wavs: HashMap<usize, PathBuf>,
    pub bg_bed_wav: Option<PathBuf>,
    pub speaker_ref: Option<SpeakerReference>,
    pub emotions_detected: usize,
    pub blocks_synthesized: usize,
}

/// A fluid spoken utterance formed by coalescing consecutive non-punctuated subtitle fragments
/// (e.g. 7 rapid 2-word TikTok captions become 1 natural, continuous PT-BR sentence for TTS!).
#[derive(Debug, Clone)]
pub struct DubUtterance {
    pub event_ids: Vec<usize>,
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub emotion: Option<DubEmotionProfile>,
}

impl DubUtterance {
    pub fn duration_sec(&self) -> f64 {
        self.end_ms.saturating_sub(self.start_ms) as f64 / 1000.0
    }
}

/// Group consecutive enabled subtitle blocks belonging to the same continuous sentence
/// (same spatial region, gap <= 550ms, previous block lacks terminal punctuation `. ! ? …`,
/// total merged duration <= 12s) so TTS speaks smoothly instead of chopping every 2 words.
pub fn coalesce_dub_utterances(events: &[SubtitleEvent]) -> Vec<DubUtterance> {
    let mut active: Vec<&SubtitleEvent> = events
        .iter()
        .filter(|e| e.enabled && !e.effective_dub_text().is_empty())
        .collect();
    active.sort_by_key(|e| (e.start_ms, e.id));

    let mut out: Vec<DubUtterance> = Vec::new();
    let mut last_label = String::new();

    for ev in active {
        let ev_text = ev
            .effective_dub_text()
            .replace('\n', " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if ev_text.is_empty() {
            continue;
        }

        let can_merge = if let Some(prev) = out.last() {
            let gap = ev.start_ms.saturating_sub(prev.end_ms);
            let total_dur = ev.end_ms.saturating_sub(prev.start_ms);
            let prev_trimmed = prev.text.trim_end();
            let prev_terminated = prev_trimmed.ends_with(['.', '!', '?', '…']);
            let same_region = last_label == ev.block_label;
            same_region && !prev_terminated && gap <= 550 && total_dur <= 12_000
        } else {
            false
        };

        if can_merge {
            let prev = out.last_mut().unwrap();
            prev.event_ids.push(ev.id);
            prev.end_ms = prev.end_ms.max(ev.end_ms);
            prev.text.push(' ');
            prev.text.push_str(&ev_text);
            // Prefer the most expressive emotion profile across constituent blocks
            if let Some(ref em) = ev.dub_emotion {
                let replace = match &prev.emotion {
                    None => true,
                    Some(cur) => !cur.is_expressive() && em.is_expressive(),
                };
                if replace {
                    prev.emotion = Some(em.clone());
                }
            }
        } else {
            last_label = ev.block_label.clone();
            out.push(DubUtterance {
                event_ids: vec![ev.id],
                start_ms: ev.start_ms,
                end_ms: ev.end_ms,
                text: ev_text,
                emotion: ev.dub_emotion.clone(),
            });
        }
    }
    out
}

/// End-to-end sequential, VRAM-clean PT-BR expressive dubbing pipeline:
/// 1) Extract 16 kHz mono audio
/// 2) Kitten-ASR ONNX emotion/delivery analysis (dropped immediately after)
/// 3) Speaker voice reference & vocal-attenuated background bed
/// 4) Ephemeral Vulkan `llama-server /tts` synthesis + isochronous `atempo` fitting (killed on Drop)
/// 5) Full-timeline FFmpeg mix with auto-ducking `sidechaincompress` -> `dubbed_mix.wav`
pub fn run_dubbing_pipeline<F>(
    video_path: &Path,
    video_info: &VideoInfo,
    events: &mut [SubtitleEvent],
    work_dir: &Path,
    cfg: &DubbingConfig,
    download_progress: Option<Arc<DownloadProgress>>,
    mut on_progress: F,
    cancel: Option<&AtomicBool>,
) -> Result<DubbingOutcome>
where
    F: FnMut(f32, &str),
{
    let dub_dir = work_dir.join("dubbing");
    fs::create_dir_all(&dub_dir)?;

    let vocals_16k = dub_dir.join("vocals_16k.wav");
    if video_info.has_audio {
        on_progress(0.04, "Extraindo áudio original (16 kHz)...");
        extract_audio_16k_mono(video_path, &vocals_16k)?;
    }

    // Phase 1: Kitten-ASR Enhanced ONNX Emotion Analysis (strictly for dubbing direction)
    let mut emotions_detected = 0usize;
    if cfg.use_kitten_emotions && video_info.has_audio && vocals_16k.is_file() {
        emotions_detected = analyze_clip_emotions(
            &vocals_16k,
            events,
            download_progress.clone(),
            |p, msg| on_progress(0.06 + p * 0.28, msg),
            cancel,
        )?;
    }

    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        bail!("Dublagem cancelada.");
    }

    // Phase 2: Speaker voice reference + optional background music/SFX bed
    on_progress(0.36, "Preparando referência de voz e cama de fundo...");
    let speaker_ref = match &cfg.voice_mode {
        DubVoiceMode::CloneOriginalSpeaker => {
            if video_info.has_audio && vocals_16k.is_file() {
                extract_best_speaker_reference(video_path, &vocals_16k, events, &dub_dir)?
            } else {
                None
            }
        }
        DubVoiceMode::CustomSample(path) => {
            if path.is_file() {
                Some(load_custom_speaker_reference(path, &dub_dir)?)
            } else {
                None
            }
        }
    };

    let bg_bed_wav = if cfg.preserve_background && video_info.has_audio {
        let bed_path = dub_dir.join("bg_bed.wav");
        prepare_background_bed(video_path, &bed_path)?;
        Some(bed_path)
    } else {
        None
    };

    // Phase 3: Coalesce continuous phrases & synthesize via ephemeral Vulkan `llama-server /tts`
    let utterances = coalesce_dub_utterances(events);
    if utterances.is_empty() {
        bail!("Nenhum bloco de texto ativo encontrado para dublar.");
    }

    on_progress(
        0.42,
        &format!(
            "Iniciando servidor efêmero {} (Vulkan)...",
            cfg.model.style_preset().label()
        ),
    );
    let server = EphemeralTtsServer::start(&cfg.model, download_progress, cancel)?;

    let preset = cfg.model.style_preset();
    let ref_b64 = speaker_ref.as_ref().map(|s| s.b64.as_str());
    let ref_text = speaker_ref.as_ref().map(|s| s.ref_text.as_str());

    let mut block_wavs: HashMap<usize, PathBuf> = HashMap::new();
    let mut placed_clips: Vec<PlacedDubClip> = Vec::new();
    let total_utt = utterances.len();

    for (pos, utt) in utterances.iter().enumerate() {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            bail!("Dublagem cancelada.");
        }
        let first_id = utt.event_ids[0];
        let frac = 0.46 + 0.44 * (pos as f32 / total_utt as f32);
        on_progress(
            frac,
            &format!("Sintetizando fala {}/{} (#{})...", pos + 1, total_utt, first_id),
        );

        let directed = direct_text_for_tts(
            &utt.text,
            utt.emotion.as_ref(),
            preset,
            utt.duration_sec(),
        );
        if directed.text.is_empty() {
            continue;
        }

        let wav_bytes = server.synthesize_wav(&directed, ref_b64, ref_text)?;
        let raw_path = dub_dir.join(format!("utt_{}_raw.wav", first_id));
        let fit_path = dub_dir.join(format!("utt_{}_fit.wav", first_id));
        fs::write(&raw_path, &wav_bytes)?;

        let _fitted_dur = trim_and_fit_block_wav(&raw_path, &fit_path, utt.duration_sec())?;
        let _ = fs::remove_file(&raw_path);

        placed_clips.push(PlacedDubClip {
            event_id: first_id,
            start_ms: utt.start_ms,
            wav_path: fit_path.clone(),
        });
        for &eid in &utt.event_ids {
            block_wavs.insert(eid, fit_path.clone());
        }
    }

    // Explicitly drop ephemeral TTS server -> frees 100% Vulkan VRAM immediately!
    drop(server);

    // Phase 4: Mix full timeline with auto-ducking
    on_progress(0.93, "Mixando trilha dublada PT-BR com auto-ducking...");
    let dubbed_mix_wav = dub_dir.join("dubbed_mix.wav");
    mix_dubbed_timeline(
        bg_bed_wav.as_deref(),
        &placed_clips,
        video_info.duration_sec,
        cfg.bg_volume,
        &dubbed_mix_wav,
    )?;

    let blocks_synthesized = placed_clips.len();
    on_progress(
        1.0,
        &format!("Dublagem PT-BR concluída ({} falas).", blocks_synthesized),
    );

    Ok(DubbingOutcome {
        dubbed_mix_wav,
        block_wavs,
        bg_bed_wav,
        speaker_ref,
        emotions_detected,
        blocks_synthesized,
    })
}

/// Re-synthesize a single subtitle block and re-mix the full dubbed timeline.
pub fn regenerate_single_dub_block<F>(
    event_id: usize,
    video_info: &VideoInfo,
    events: &[SubtitleEvent],
    work_dir: &Path,
    cfg: &DubbingConfig,
    existing_block_wavs: &HashMap<usize, PathBuf>,
    bg_bed_wav: Option<&Path>,
    speaker_ref: Option<&SpeakerReference>,
    download_progress: Option<Arc<DownloadProgress>>,
    mut on_progress: F,
    cancel: Option<&AtomicBool>,
) -> Result<(PathBuf, PathBuf)>
where
    F: FnMut(f32, &str),
{
    let ev = events
        .iter()
        .find(|e| e.id == event_id)
        .ok_or_else(|| anyhow::anyhow!("Bloco #{} não encontrado.", event_id))?;
    let dub_dir = work_dir.join("dubbing");
    fs::create_dir_all(&dub_dir)?;

    on_progress(0.15, &format!("Regerando fala #{}...", event_id));
    let server = EphemeralTtsServer::start(&cfg.model, download_progress, cancel)?;
    let directed = direct_text_for_tts(
        ev.effective_dub_text(),
        ev.dub_emotion.as_ref(),
        cfg.model.style_preset(),
        ev.duration_sec(),
    );
    let wav_bytes = server.synthesize_wav(
        &directed,
        speaker_ref.map(|s| s.b64.as_str()),
        speaker_ref.map(|s| s.ref_text.as_str()),
    )?;
    drop(server);

    let raw_path = dub_dir.join(format!("block_{}_raw.wav", ev.id));
    let fit_path = dub_dir.join(format!("block_{}_fit.wav", ev.id));
    fs::write(&raw_path, &wav_bytes)?;
    let _ = trim_and_fit_block_wav(&raw_path, &fit_path, ev.duration_sec())?;
    let _ = fs::remove_file(&raw_path);

    on_progress(0.80, "Atualizando mixagem dublada...");
    let mut placed_clips = Vec::new();
    for item in events.iter().filter(|e| e.enabled) {
        let p = if item.id == event_id {
            Some(fit_path.clone())
        } else {
            existing_block_wavs.get(&item.id).cloned()
        };
        if let Some(wav_path) = p {
            if wav_path.is_file() {
                placed_clips.push(PlacedDubClip {
                    event_id: item.id,
                    start_ms: item.start_ms,
                    wav_path,
                });
            }
        }
    }

    let dubbed_mix_wav = dub_dir.join("dubbed_mix.wav");
    mix_dubbed_timeline(
        if cfg.preserve_background { bg_bed_wav } else { None },
        &placed_clips,
        video_info.duration_sec,
        cfg.bg_volume,
        &dubbed_mix_wav,
    )?;

    on_progress(1.0, &format!("Fala #{} atualizada!", event_id));
    Ok((fit_path, dubbed_mix_wav))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_ev(id: usize, start: u64, end: u64, txt: &str, label: &str) -> SubtitleEvent {
        SubtitleEvent {
            id,
            start_ms: start,
            end_ms: end,
            raw_text: txt.into(),
            translated_text: txt.into(),
            confidence: 0.99,
            bbox_px: None,
            line_bboxes_px: Vec::new(),
            estimated_font_px: None,
            fg_color: None,
            bold_original: None,
            has_box_bg: false,
            box_bg_color: None,
            block_label: label.into(),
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
        }
    }

    #[test]
    fn test_coalesce_dub_utterances_merges_continuous_sentence_but_splits_punctuated() {
        let evs = vec![
            mk_ev(1, 67, 1133, "A neurociência mostra", "Topo"),
            mk_ev(3, 1133, 1500, "que quando você", "Topo"),
            mk_ev(4, 1500, 2167, "foca no", "Topo"),
            mk_ev(5, 2167, 2633, "lado bom", "Topo"),
            mk_ev(6, 2633, 3000, "da vida,", "Topo"),
            mk_ev(7, 3000, 4167, "seu cérebro pode", "Topo"),
            mk_ev(8, 4167, 5000, "literalmente mudar.", "Topo"),
            mk_ev(9, 5100, 6200, "Comece hoje!", "Topo"),
        ];
        let utts = coalesce_dub_utterances(&evs);
        assert_eq!(utts.len(), 2, "Expected 2 fluid sentences, got {:?}", utts);
        assert_eq!(utts[0].event_ids.len(), 7);
        assert!(utts[0].text.contains("lado bom da vida, seu cérebro pode"));
        assert_eq!(utts[1].text, "Comece hoje!");
    }
}
