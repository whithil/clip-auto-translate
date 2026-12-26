pub mod kitten_asr;
pub mod markup;
pub mod mixer;
pub mod tts_engine;
pub mod waveform;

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
use self::waveform::{analyze_video_waveform, WaveformProfile};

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
    pub waveform: Option<WaveformProfile>,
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

/// A waveform-paced synthesis segment aligned to real speech islands and dramatic pause zones.
#[derive(Debug, Clone)]
pub struct PacedSegment {
    pub event_ids: Vec<usize>,
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub emotion: Option<DubEmotionProfile>,
    pub internal_pauses_ms: Vec<u64>,
}

impl PacedSegment {
    pub fn duration_sec(&self) -> f64 {
        self.end_ms.saturating_sub(self.start_ms) as f64 / 1000.0
    }
}

/// Automatically disable persistent visual-only title cards from AI dubbing (`dub_enabled = false`)
/// when they overlap spoken subtitles in another vertical region (e.g. `"19 year olds in 2005"` in
/// `Centro` sitting above spoken lines in `Rodapé`), and propagate to repeating-family siblings
/// (e.g. `"19 year olds in 2035"` during a non-speech gunshot finale).
///
/// Only runs when all enabled blocks currently have `dub_enabled == true` so manual UI toggles win.
pub fn auto_classify_dub_spoken_blocks(events: &mut [SubtitleEvent]) -> usize {
    let any_manual_off = events.iter().any(|e| e.enabled && !e.dub_enabled);
    if any_manual_off {
        return 0;
    }

    let snap: Vec<(usize, u64, u64, String, String, Option<bool>)> = events
        .iter()
        .enumerate()
        .filter(|(_, e)| e.enabled && !e.effective_dub_text().is_empty())
        .map(|(idx, e)| {
            (
                idx,
                e.start_ms,
                e.end_ms,
                e.block_label.clone(),
                e.raw_text.replace('\n', " "),
                e.bold_original,
            )
        })
        .collect();

    let mut visual_title_indices: Vec<usize> = Vec::new();
    for &(idx, s, e, ref lbl, ref raw, bold) in &snap {
        let dur = e.saturating_sub(s);
        let words = raw.split_whitespace().count();
        let overlapping_other_region: Vec<_> = snap
            .iter()
            .filter(|&&(oi, os, oe, ref olbl, _, _)| {
                oi != idx && olbl != lbl && s < oe && os < e
            })
            .collect();
        if overlapping_other_region.is_empty() {
            continue;
        }
        let spans_multiple = overlapping_other_region.len() >= 2;
        let longer_center_header = lbl == "Centro"
            && overlapping_other_region
                .iter()
                .any(|&&(_, os, oe, ref olbl, _, _)| {
                    olbl == "Rodapé" && dur as f64 >= (oe.saturating_sub(os) as f64) * 1.10
                });
        if words <= 7 && (spans_multiple || longer_center_header || bold == Some(true)) {
            visual_title_indices.push(idx);
        }
    }

    if visual_title_indices.is_empty() {
        return 0;
    }

    // Collect normalized non-digit skeletons of confirmed visual titles (e.g. "year olds in")
    // so repeating siblings like "19 year olds in 2035" (without overlapping speech) also mute!
    let title_skeletons: Vec<(String, String)> = visual_title_indices
        .iter()
        .map(|&idx| {
            let skel = title_alpha_skeleton(&events[idx].raw_text);
            (events[idx].block_label.clone(), skel)
        })
        .filter(|(_, skel)| skel.len() >= 5)
        .collect();

    let mut muted = 0usize;
    for (idx, ev) in events.iter_mut().enumerate() {
        if !ev.enabled {
            continue;
        }
        let is_direct = visual_title_indices.contains(&idx);
        let is_sibling = if !is_direct {
            let skel = title_alpha_skeleton(&ev.raw_text);
            !skel.is_empty()
                && title_skeletons
                    .iter()
                    .any(|(lbl, tskel)| lbl == &ev.block_label && tskel == &skel)
        } else {
            false
        };
        if is_direct || is_sibling {
            ev.dub_enabled = false;
            muted += 1;
        }
    }
    muted
}

fn title_alpha_skeleton(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_alphabetic() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Group consecutive enabled & dub-enabled subtitle blocks belonging to the same continuous sentence
/// (same spatial region, gap <= 550ms, previous block lacks terminal punctuation `. ! ? …`,
/// total merged duration <= 12s) so TTS speaks smoothly instead of chopping every 2 words.
pub fn coalesce_dub_utterances(events: &[SubtitleEvent]) -> Vec<DubUtterance> {
    let mut active: Vec<&SubtitleEvent> = events
        .iter()
        .filter(|e| e.enabled && e.dub_enabled && !e.effective_dub_text().is_empty())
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
            let prev_word_count = prev_trimmed.split_whitespace().count();
            let next_word_count = ev_text.split_whitespace().count();
            let next_starts_sentence = ev_text.chars().next().is_some_and(|c| c.is_uppercase());
            let same_region = last_label == ev.block_label;
            let looks_like_new_sentence =
                prev_word_count >= 4 && next_word_count >= 3 && next_starts_sentence;
            same_region
                && !prev_terminated
                && !looks_like_new_sentence
                && gap <= 550
                && total_dur <= 12_000
        } else {
            false
        };

        if can_merge {
            let prev = out.last_mut().unwrap();
            prev.event_ids.push(ev.id);
            prev.end_ms = prev.end_ms.max(ev.end_ms);
            prev.text.push(' ');
            prev.text.push_str(&ev_text);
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

/// Split long dramatic-pause utterances (e.g. 15s YouTube Horse clip with 480–900ms dramatic silences)
/// into pause-anchored `PacedSegment`s aligned 1:1 to the waveform's real speech islands, while
/// keeping fast continuous speech (`clip5s`) as 1 fluid segment with internal elastic pause hints.
pub fn plan_waveform_paced_clauses(
    utterances: &[DubUtterance],
    wf: Option<&WaveformProfile>,
) -> Vec<PacedSegment> {
    let mut result = Vec::new();
    for utt in utterances {
        let Some(profile) = wf else {
            result.push(PacedSegment {
                event_ids: utt.event_ids.clone(),
                start_ms: utt.start_ms,
                end_ms: utt.end_ms,
                text: utt.text.clone(),
                emotion: utt.emotion.clone(),
                internal_pauses_ms: Vec::new(),
            });
            continue;
        };

        // Find all waveform speech islands overlapping this utterance
        let local_islands: Vec<(u64, u64)> = profile
            .islands
            .iter()
            .filter_map(|isl| {
                let s = isl.start_ms.max(utt.start_ms);
                let e = isl.end_ms.min(utt.end_ms);
                if e > s + 120 {
                    Some((s, e))
                } else {
                    None
                }
            })
            .collect();

        let words: Vec<&str> = utt.text.split_whitespace().collect();
        if utt.duration_sec() < 4.5 || local_islands.len() < 2 || words.len() < 6 {
            // Short or continuous utterance: keep 1 fluid TTS call + pass internal pauses for elastic stretch
            let internal: Vec<u64> = local_islands
                .windows(2)
                .map(|w| w[1].0.saturating_sub(w[0].1))
                .filter(|&g| g >= 240)
                .collect();
            result.push(PacedSegment {
                event_ids: utt.event_ids.clone(),
                start_ms: utt.start_ms,
                end_ms: utt.end_ms,
                text: utt.text.clone(),
                emotion: utt.emotion.clone(),
                internal_pauses_ms: internal,
            });
            continue;
        }

        // Cluster islands separated by major dramatic pauses (>= 440ms)
        let mut clusters: Vec<(u64, u64, u64, Vec<u64>)> = Vec::new();
        for &(s, e) in &local_islands {
            if let Some(last) = clusters.last_mut() {
                let gap = s.saturating_sub(last.1);
                if gap < 440 {
                    last.1 = e;
                    last.2 += e.saturating_sub(s);
                    if gap >= 220 {
                        last.3.push(gap);
                    }
                    continue;
                }
            }
            clusters.push((s, e, e.saturating_sub(s), Vec::new()));
        }

        // Merge tiny clusters (< 450ms speech or if > 4 clusters) into their closest neighbor
        while clusters.len() > 4 || (clusters.len() >= 2 && clusters.iter().any(|c| c.2 < 450)) {
            let merge_idx = if clusters.len() > 4 {
                // Find smallest gap between adjacent clusters
                (0..clusters.len() - 1)
                    .min_by_key(|&i| clusters[i + 1].0.saturating_sub(clusters[i].1))
                    .unwrap_or(0)
            } else {
                let tiny = clusters
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, c)| c.2)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                if tiny == 0 {
                    0
                } else if tiny == clusters.len() - 1 {
                    tiny - 1
                } else {
                    let g_left = clusters[tiny].0.saturating_sub(clusters[tiny - 1].1);
                    let g_right = clusters[tiny + 1].0.saturating_sub(clusters[tiny].1);
                    if g_left <= g_right { tiny - 1 } else { tiny }
                }
            };
            let right = clusters.remove(merge_idx + 1);
            let left = &mut clusters[merge_idx];
            let gap = right.0.saturating_sub(left.1);
            left.1 = right.1;
            left.2 += right.2;
            if gap >= 220 {
                left.3.push(gap);
            }
            left.3.extend(right.3);
        }

        if clusters.len() < 2 {
            let internal = clusters
                .into_iter()
                .next()
                .map(|c| c.3)
                .unwrap_or_default();
            result.push(PacedSegment {
                event_ids: utt.event_ids.clone(),
                start_ms: utt.start_ms,
                end_ms: utt.end_ms,
                text: utt.text.clone(),
                emotion: utt.emotion.clone(),
                internal_pauses_ms: internal,
            });
            continue;
        }

        // Split `utt.text` into `clusters.len()` natural syntactic clauses budgeted by active speech duration
        let budgets: Vec<f64> = clusters.iter().map(|c| c.2.max(100) as f64).collect();
        let clauses = split_text_by_speech_budgets(&utt.text, &budgets);

        for (ci, clause_text) in clauses.into_iter().enumerate() {
            let (cs, ce, _, ref internal_pauses) = clusters[ci];
            if clause_text.trim().is_empty() {
                continue;
            }
            result.push(PacedSegment {
                event_ids: utt.event_ids.clone(),
                start_ms: cs,
                end_ms: ce,
                text: clause_text,
                emotion: utt.emotion.clone(),
                internal_pauses_ms: internal_pauses.clone(),
            });
        }
    }
    result
}

/// Split a PT-BR sentence into `budgets.len()` grammatical clauses preferring punctuation
/// and Portuguese conjunction boundaries (`e`, `que`, `mas`, `porque`, `quando`, `para`, `onde`)
/// closest to each cluster's cumulative character budget.
fn split_text_by_speech_budgets(text: &str, budgets: &[f64]) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let k = budgets.len();
    if k <= 1 || words.len() < k * 2 {
        return vec![text.to_string()];
    }

    let total_budget: f64 = budgets.iter().sum::<f64>().max(1.0);
    let total_chars: usize = words.iter().map(|w| w.chars().count() + 1).sum();

    let mut cut_word_indices: Vec<usize> = Vec::with_capacity(k - 1);
    let mut cum_budget = 0.0f64;
    let mut prev_cut = 0usize;

    for bi in 0..(k - 1) {
        cum_budget += budgets[bi];
        let target_chars = (total_chars as f64 * (cum_budget / total_budget)) as isize;
        let min_w = prev_cut + 2;
        let max_w = words.len().saturating_sub((k - 1 - bi) * 2);
        if min_w > max_w {
            break;
        }

        let mut best_idx = min_w;
        let mut best_cost = f64::INFINITY;
        let mut acc_chars = 0isize;
        for (wi, w) in words.iter().enumerate() {
            acc_chars += w.chars().count() as isize + 1;
            let split_pos = wi + 1;
            if split_pos < min_w || split_pos > max_w {
                continue;
            }
            let dist = (acc_chars - target_chars).abs() as f64;
            // Bonus for natural syntactic breaks: punctuation at end of word, or PT-BR conjunction next
            let punct_bonus = if w.ends_with([',', ';', ':', '—', '.', '!', '?']) {
                -22.0
            } else {
                0.0
            };
            let next_low = words[split_pos].to_ascii_lowercase();
            let conj_bonus = if matches!(
                next_low.as_str(),
                "e" | "mas" | "porém" | "então" | "porque"
            ) {
                -20.0
            } else if matches!(
                next_low.as_str(),
                "que" | "quando" | "para" | "onde"
            ) {
                -12.0
            } else {
                0.0
            };
            let cost = dist + punct_bonus + conj_bonus;
            if cost < best_cost {
                best_cost = cost;
                best_idx = split_pos;
            }
        }
        cut_word_indices.push(best_idx);
        prev_cut = best_idx;
    }

    let mut out = Vec::with_capacity(k);
    let mut start = 0usize;
    for cut in cut_word_indices {
        out.push(words[start..cut].join(" "));
        start = cut;
    }
    out.push(words[start..].join(" "));
    out
}

/// End-to-end sequential, VRAM-clean PT-BR expressive dubbing pipeline:
/// 1) Extract 16 kHz mono audio + vocal-band `WaveformProfile` (Speech Islands vs Pause Zones)
/// 2) Auto-classify persistent visual titles (`dub_enabled = false`) when overlapping speech
/// 3) Kitten-ASR ONNX emotion/delivery analysis (dropped immediately after)
/// 4) Speaker voice reference & vocal-suppressed background bed (Mid-Side stereo or sub-vocal mono)
/// 5) Waveform-paced clause synthesis via ephemeral Vulkan `llama-server /tts` + elastic pause warping
/// 6) Full-timeline FFmpeg mix with auto-ducking `sidechaincompress` -> `dubbed_mix.wav`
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
    let mut waveform_prof: Option<WaveformProfile> = None;
    if video_info.has_audio {
        on_progress(0.03, "Extraindo áudio e mapa acústico de waveform...");
        extract_audio_16k_mono(video_path, &vocals_16k)?;
        waveform_prof = analyze_video_waveform(video_path, &dub_dir).ok();
    }

    // Automatically mute persistent visual-only title overlays when overlapping speech exists
    let _ = auto_classify_dub_spoken_blocks(events);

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

    // Phase 2: Speaker voice reference + optional vocal-suppressed background bed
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

    // Phase 3: Coalesce continuous phrases & pace clauses along waveform speech/pause islands
    let utterances = coalesce_dub_utterances(events);
    let segments = plan_waveform_paced_clauses(&utterances, waveform_prof.as_ref());
    if segments.is_empty() {
        bail!("Nenhum bloco de fala ativo encontrado para dublar.");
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
    let total_seg = segments.len();

    for (pos, seg) in segments.iter().enumerate() {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            bail!("Dublagem cancelada.");
        }
        let first_id = seg.event_ids[0];
        let frac = 0.46 + 0.44 * (pos as f32 / total_seg as f32);
        on_progress(
            frac,
            &format!(
                "Sintetizando zona {}/{} ({:.1}s–{:.1}s)...",
                pos + 1,
                total_seg,
                seg.start_ms as f64 / 1000.0,
                seg.end_ms as f64 / 1000.0
            ),
        );

        let directed = direct_text_for_tts(
            &seg.text,
            seg.emotion.as_ref(),
            preset,
            seg.duration_sec(),
        );
        if directed.text.is_empty() {
            continue;
        }

        let wav_bytes = server.synthesize_wav(&directed, ref_b64, ref_text)?;
        let raw_path = dub_dir.join(format!("seg_{}_{}_raw.wav", first_id, pos));
        let fit_path = dub_dir.join(format!("seg_{}_{}_fit.wav", first_id, pos));
        fs::write(&raw_path, &wav_bytes)?;

        let _fitted_dur = trim_and_fit_block_wav(
            &raw_path,
            &fit_path,
            seg.duration_sec(),
            &seg.internal_pauses_ms,
        )?;
        let _ = fs::remove_file(&raw_path);

        placed_clips.push(PlacedDubClip {
            event_id: first_id,
            start_ms: seg.start_ms,
            wav_path: fit_path.clone(),
        });
        for &eid in &seg.event_ids {
            block_wavs.entry(eid).or_insert_with(|| fit_path.clone());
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
        &format!("Dublagem PT-BR concluída ({} zonas).", blocks_synthesized),
    );

    Ok(DubbingOutcome {
        dubbed_mix_wav,
        block_wavs,
        bg_bed_wav,
        speaker_ref,
        waveform: waveform_prof,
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
    let _ = trim_and_fit_block_wav(&raw_path, &fit_path, ev.duration_sec(), &[])?;
    let _ = fs::remove_file(&raw_path);

    on_progress(0.80, "Atualizando mixagem dublada...");
    let mut placed_clips = Vec::new();
    for item in events.iter().filter(|e| e.enabled && e.dub_enabled) {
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
    use self::waveform::{PauseZone, SpeechIsland};

    fn mk_ev(id: usize, start: u64, end: u64, raw: &str, pt: &str, label: &str, bold: bool) -> SubtitleEvent {
        SubtitleEvent {
            id,
            start_ms: start,
            end_ms: end,
            raw_text: raw.into(),
            translated_text: pt.into(),
            confidence: 0.99,
            bbox_px: None,
            line_bboxes_px: Vec::new(),
            estimated_font_px: None,
            fg_color: None,
            bold_original: Some(bold),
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
            dub_enabled: true,
        }
    }

    #[test]
    fn test_coalesce_dub_utterances_merges_continuous_sentence_but_splits_punctuated() {
        let evs = vec![
            mk_ev(1, 67, 1133, "a", "A neurociência mostra", "Topo", false),
            mk_ev(3, 1133, 1500, "b", "que quando você", "Topo", false),
            mk_ev(4, 1500, 2167, "c", "foca no", "Topo", false),
            mk_ev(5, 2167, 2633, "d", "lado bom", "Topo", false),
            mk_ev(6, 2633, 3000, "e", "da vida,", "Topo", false),
            mk_ev(7, 3000, 4167, "f", "seu cérebro pode", "Topo", false),
            mk_ev(8, 4167, 5000, "g", "literalmente mudar.", "Topo", false),
            mk_ev(9, 5100, 6200, "h", "Comece hoje!", "Topo", false),
        ];
        let utts = coalesce_dub_utterances(&evs);
        assert_eq!(utts.len(), 2, "Expected 2 fluid sentences, got {:?}", utts);
        assert_eq!(utts[0].event_ids.len(), 7);
        assert!(utts[0].text.contains("lado bom da vida, seu cérebro pode"));
        assert_eq!(utts[1].text, "Comece hoje!");
    }

    #[test]
    fn test_coalesce_dub_utterances_splits_unpunctuated_capitalized_scene_lines() {
        let evs = vec![
            mk_ev(2, 0, 3466, "a", "Uau, criei meu próprio site em HTML!", "Rodapé", false),
            mk_ev(3, 3500, 5000, "b", "Devo criar o próximo MySpace", "Rodapé", false),
            mk_ev(6, 5000, 7200, "c", "Uau, criei meu próprio app para iPhone", "Rodapé", false),
            mk_ev(7, 7200, 9000, "d", "Devo criar o próximo Uber", "Rodapé", false),
            mk_ev(9, 9000, 11500, "e", "Uau, criei um envoltório para o ChatGPT", "Rodapé", false),
            mk_ev(10, 11500, 13100, "f", "Devo tomar conta do governo", "Rodapé", false),
        ];
        let utts = coalesce_dub_utterances(&evs);
        assert_eq!(utts.len(), 6, "Expected 6 separate scene lines, got {:?}", utts);
        assert_eq!(utts[1].text, "Devo criar o próximo MySpace");
        assert_eq!(utts[2].text, "Uau, criei meu próprio app para iPhone");
        assert_eq!(utts[5].text, "Devo tomar conta do governo");
    }

    #[test]
    fn test_auto_classify_mutes_simultaneous_visual_titles_and_siblings() {
        let mut evs = vec![
            mk_ev(1, 0, 5000, "19 year olds in 2005", "Jovens de 19 anos em 2005", "Centro", true),
            mk_ev(2, 0, 3466, "wow HTML", "Uau, criei meu site em HTML!", "Rodapé", false),
            mk_ev(3, 3500, 5000, "MySpace", "Devo criar o próximo MySpace", "Rodapé", false),
            mk_ev(4, 13133, 15766, "19 year olds in 2035", "Jovens de 19 anos em 2035", "Centro", true),
        ];
        let muted = auto_classify_dub_spoken_blocks(&mut evs);
        assert_eq!(muted, 2);
        assert!(!evs[0].dub_enabled, "2005 visual title must be muted for dubbing");
        assert!(!evs[3].dub_enabled, "2035 repeating sibling title must also be muted");
        assert!(evs[1].dub_enabled && evs[2].dub_enabled, "Spoken Rodapé lines must stay enabled");
    }

    #[test]
    fn test_plan_waveform_paced_clauses_splits_15s_horse_at_dramatic_pauses() {
        let utt = DubUtterance {
            event_ids: vec![2],
            start_ms: 1667,
            end_ms: 15000,
            text: "Acabei de descobrir que 1 cavalo tem cerca de 15 cavalos de potência e estou tão furioso que não consigo nem pensar direito".into(),
            emotion: None,
        };
        let wf = WaveformProfile {
            duration_ms: 15047,
            peaks: vec![0.5; 60],
            islands: vec![
                SpeechIsland { start_ms: 1680, end_ms: 3600 },
                SpeechIsland { start_ms: 4160, end_ms: 9060 },
                SpeechIsland { start_ms: 9960, end_ms: 12020 },
                SpeechIsland { start_ms: 12500, end_ms: 14180 },
            ],
            pauses: vec![
                PauseZone { start_ms: 3600, end_ms: 4160 },
                PauseZone { start_ms: 9060, end_ms: 9960 },
                PauseZone { start_ms: 12020, end_ms: 12500 },
            ],
        };
        let segs = plan_waveform_paced_clauses(&[utt], Some(&wf));
        assert_eq!(segs.len(), 4, "Expected 4 dramatic-pause clauses, got {:?}", segs);
        assert_eq!(segs[0].start_ms, 1680);
        assert_eq!(segs[2].start_ms, 9960);
        assert!(segs[2].text.starts_with("e ") || segs[2].text.contains("furioso"));
    }
}
