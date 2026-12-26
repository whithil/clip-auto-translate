use anyhow::{bail, Context, Result};
use std::fs;
use std::path::Path;
use std::process::Command;

use super::mixer::read_wav_mono_f32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechIsland {
    pub start_ms: u64,
    pub end_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PauseZone {
    pub start_ms: u64,
    pub end_ms: u64,
}

#[cfg(test)]
impl PauseZone {
    pub fn duration_ms(self) -> u64 {
        self.end_ms.saturating_sub(self.start_ms)
    }
}

/// Acoustic speech/pause map + normalized visual waveform peaks extracted from the original audio.
#[derive(Debug, Clone, Default)]
pub struct WaveformProfile {
    pub duration_ms: u64,
    pub peaks: Vec<f32>,
    pub islands: Vec<SpeechIsland>,
    pub pauses: Vec<PauseZone>,
}

/// Extract 16 kHz mono WAV filtered to the human vocal band (`280..3400 Hz`) for robust speech/pause detection.
pub fn extract_vocal_band_16k(video_path: &Path, out_wav: &Path) -> Result<()> {
    if let Some(parent) = out_wav.parent() {
        fs::create_dir_all(parent)?;
    }
    let out = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &video_path.to_string_lossy(),
            "-vn",
            "-af",
            "highpass=f=280,lowpass=f=3400",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            &out_wav.to_string_lossy(),
        ])
        .output()
        .context("Falha ao extrair banda vocal 16 kHz para análise de waveform")?;
    if !out.status.success() {
        bail!(
            "ffmpeg falhou ao extrair banda vocal: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

/// Analyze normalized mono `f32` audio samples into visual waveform bars, `SpeechIsland`s, and `PauseZone`s.
pub fn analyze_waveform_from_samples(
    samples: &[f32],
    sr: u32,
    num_bars: usize,
) -> WaveformProfile {
    if samples.is_empty() || sr == 0 {
        return WaveformProfile::default();
    }
    let duration_ms = ((samples.len() as u64) * 1000) / sr as u64;

    // 1. Visual waveform peak bars normalized to [0.0..1.0]
    let bars = num_bars.max(16);
    let mut peaks = Vec::with_capacity(bars);
    let step = (samples.len() as f64 / bars as f64).max(1.0);
    let mut max_bar = 1e-6f32;
    for b in 0..bars {
        let s0 = (b as f64 * step) as usize;
        let s1 = (((b + 1) as f64 * step) as usize).min(samples.len()).max(s0 + 1);
        let mut rms_sq = 0.0f32;
        for &v in &samples[s0..s1.min(samples.len())] {
            rms_sq += v * v;
        }
        let rms = (rms_sq / (s1.saturating_sub(s0).max(1)) as f32).sqrt();
        max_bar = max_bar.max(rms);
        peaks.push(rms);
    }
    for p in &mut peaks {
        *p = (*p / max_bar).clamp(0.0, 1.0);
    }

    // 2. 20ms RMS envelope for speech/pause island segmentation
    let win = ((sr as usize) * 20 / 1000).max(1);
    let mut rms_frames = Vec::with_capacity(samples.len() / win + 1);
    let mut i = 0usize;
    while i + win <= samples.len() {
        let mut sum = 0.0f32;
        for &v in &samples[i..i + win] {
            sum += v * v;
        }
        rms_frames.push((sum / win as f32).sqrt());
        i += win;
    }
    if rms_frames.is_empty() {
        return WaveformProfile {
            duration_ms,
            peaks,
            islands: Vec::new(),
            pauses: Vec::new(),
        };
    }

    let mut sorted_rms = rms_frames.clone();
    sorted_rms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p95 = sorted_rms[(sorted_rms.len() * 95) / 100];
    let thr = (p95 * 0.16).max(0.012);

    let mut raw_islands: Vec<SpeechIsland> = Vec::new();
    let mut in_speech = false;
    let mut st_ms = 0u64;
    for (idx, &v) in rms_frames.iter().enumerate() {
        let t_ms = idx as u64 * 20;
        if v >= thr && !in_speech {
            in_speech = true;
            st_ms = t_ms;
        } else if v < thr && in_speech {
            in_speech = false;
            if t_ms.saturating_sub(st_ms) >= 60 {
                raw_islands.push(SpeechIsland {
                    start_ms: st_ms,
                    end_ms: t_ms,
                });
            }
        }
    }
    if in_speech {
        let end_ms = (rms_frames.len() as u64 * 20).min(duration_ms);
        if end_ms.saturating_sub(st_ms) >= 60 {
            raw_islands.push(SpeechIsland {
                start_ms: st_ms,
                end_ms,
            });
        }
    }

    // Merge tiny intra-word gaps (< 220ms)
    let mut islands: Vec<SpeechIsland> = Vec::new();
    for isl in raw_islands {
        if let Some(last) = islands.last_mut() {
            if isl.start_ms.saturating_sub(last.end_ms) < 220 {
                last.end_ms = isl.end_ms;
                continue;
            }
        }
        islands.push(isl);
    }

    // Compute complementary PauseZones (>= 220ms)
    let mut pauses: Vec<PauseZone> = Vec::new();
    for w in islands.windows(2) {
        if w[1].start_ms >= w[0].end_ms + 220 {
            pauses.push(PauseZone {
                start_ms: w[0].end_ms,
                end_ms: w[1].start_ms,
            });
        }
    }

    WaveformProfile {
        duration_ms,
        peaks,
        islands,
        pauses,
    }
}

/// Convenience helper: extract vocal-band WAV into `work_dir` and analyze into `WaveformProfile`.
pub fn analyze_video_waveform(video_path: &Path, work_dir: &Path) -> Result<WaveformProfile> {
    let vocal_wav = work_dir.join("dub_vocal_band.wav");
    extract_vocal_band_16k(video_path, &vocal_wav)?;
    let (samples, sr) = read_wav_mono_f32(&vocal_wav)?;
    Ok(analyze_waveform_from_samples(&samples, sr, 120))
}

/// Write mono `f32` samples in `[-1.0, 1.0]` to a standard 16-bit PCM WAV file.
fn write_wav_mono_pcm16(path: &Path, samples: &[f32], sr: u32) -> Result<()> {
    let data_len = (samples.len() * 2) as u32;
    let riff_len = 36 + data_len;
    let mut buf = Vec::with_capacity(44 + data_len as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_len.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sr.to_le_bytes());
    buf.extend_from_slice(&(sr * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&clamped.to_le_bytes());
    }
    fs::write(path, buf)?;
    Ok(())
}

/// Pure-Rust Elastic Pause Warping:
/// When a TTS clip is naturally shorter than its dramatic slot (`actual_dur < target_dur_sec * 0.90`),
/// instead of slow-motion stretching the spoken vowels (`atempo < 0.92`), we detect the natural
/// low-energy micro-pauses between words inside the TTS WAV and expand ONLY those silences
/// with smooth 10ms fade-out/fade-in ramps!
///
/// Returns the resulting duration in seconds.
pub fn stretch_wav_pauses_elastically(
    in_wav: &Path,
    out_wav: &Path,
    target_dur_sec: f64,
    orig_internal_pauses_ms: &[u64],
) -> Result<f64> {
    let (samples, sr) = read_wav_mono_f32(in_wav)?;
    if samples.is_empty() || sr == 0 {
        bail!("WAV vazio em stretch_wav_pauses_elastically");
    }
    let actual_dur = samples.len() as f64 / sr as f64;
    if actual_dur >= target_dur_sec * 0.90 || actual_dur < 0.35 {
        write_wav_mono_pcm16(out_wav, &samples, sr)?;
        return Ok(actual_dur);
    }

    // 1. Find internal low-energy valleys (15ms RMS windows) excluding first/last 80ms
    let win = ((sr as usize) * 15 / 1000).max(1);
    let margin_samples = ((sr as usize) * 80 / 1000).min(samples.len() / 4);
    let mut rms = Vec::with_capacity(samples.len() / win + 1);
    let mut i = 0usize;
    while i + win <= samples.len() {
        let mut s = 0.0f32;
        for &v in &samples[i..i + win] {
            s += v * v;
        }
        rms.push((s / win as f32).sqrt());
        i += win;
    }
    if rms.len() < 8 {
        write_wav_mono_pcm16(out_wav, &samples, sr)?;
        return Ok(actual_dur);
    }

    let mut sorted = rms.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let peak = sorted[(sorted.len() * 95) / 100].max(1e-4);
    let valley_thr = peak * 0.14;

    // Collect candidate valleys: (center_sample, depth_score, width_frames)
    let mut valleys: Vec<(usize, f32, usize)> = Vec::new();
    let mut in_v = false;
    let mut v_start = 0usize;
    let mut v_min = f32::MAX;
    let mut v_min_idx = 0usize;
    for (fi, &val) in rms.iter().enumerate() {
        let sample_pos = fi * win;
        if sample_pos < margin_samples || sample_pos + margin_samples > samples.len() {
            continue;
        }
        if val <= valley_thr {
            if !in_v {
                in_v = true;
                v_start = fi;
                v_min = val;
                v_min_idx = fi;
            } else if val < v_min {
                v_min = val;
                v_min_idx = fi;
            }
        } else if in_v {
            in_v = false;
            let width = fi.saturating_sub(v_start);
            if width >= 2 {
                // Prefer wider, quieter valleys
                let score = (width as f32) * (1.0 - (v_min / peak).min(1.0));
                let center = (v_min_idx * win + win / 2).min(samples.len().saturating_sub(1));
                valleys.push((center, score, width));
            }
        }
    }

    if valleys.is_empty() {
        write_wav_mono_pcm16(out_wav, &samples, sr)?;
        return Ok(actual_dur);
    }

    // Pick top K valleys (matching number of original internal pauses if available, else up to 6)
    let max_k = if !orig_internal_pauses_ms.is_empty() {
        orig_internal_pauses_ms.len().clamp(1, 8)
    } else {
        6
    };
    valleys.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    valleys.truncate(max_k);
    // Re-sort chronologically by sample position
    valleys.sort_by_key(|v| v.0);

    let extra_needed_sec = (target_dur_sec - actual_dur).min(actual_dur * 1.45);
    let k = valleys.len();
    let weights: Vec<f64> = if orig_internal_pauses_ms.len() == k {
        orig_internal_pauses_ms
            .iter()
            .map(|&ms| (ms as f64).max(80.0))
            .collect()
    } else {
        valleys.iter().map(|v| (v.1 as f64).max(0.1)).collect()
    };
    let w_sum: f64 = weights.iter().sum::<f64>().max(1e-6);

    let fade_samples = ((sr as usize) * 10 / 1000).max(16);
    let mut out = Vec::with_capacity(samples.len() + ((extra_needed_sec * sr as f64) as usize));
    let mut cursor = 0usize;

    for (idx, &(cut_pos, _, _)) in valleys.iter().enumerate() {
        if cut_pos <= cursor || cut_pos >= samples.len() {
            continue;
        }
        let chunk = &samples[cursor..cut_pos];
        let start_out = out.len();
        out.extend_from_slice(chunk);

        // Smooth 10ms fade-out at the end of chunk to avoid any click
        let fo = fade_samples.min(chunk.len());
        for j in 0..fo {
            let gain = 1.0 - (j as f32 / fo as f32);
            let pos = start_out + chunk.len() - fo + j;
            out[pos] *= gain;
        }

        // Insert capped silence (max 0.85s per pause so speech never feels stalled)
        let pause_sec = (extra_needed_sec * (weights[idx] / w_sum)).clamp(0.04, 0.85);
        let silence_samples = (pause_sec * sr as f64).round() as usize;
        out.resize(out.len() + silence_samples, 0.0);

        cursor = cut_pos;
        // Next chunk will get a 10ms fade-in right after we copy it
    }

    if cursor < samples.len() {
        let start_out = out.len();
        let rem = &samples[cursor..];
        out.extend_from_slice(rem);
        let fi = fade_samples.min(rem.len());
        for j in 0..fi {
            let gain = j as f32 / fi as f32;
            out[start_out + j] *= gain;
        }
    }

    write_wav_mono_pcm16(out_wav, &out, sr)?;
    Ok(out.len() as f64 / sr as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_analyze_waveform_segments_speech_islands_and_pauses() {
        let sr = 16_000u32;
        // 3.0s audio: [0.2..0.8s] speech, [0.8..1.5s] 700ms pause, [1.5..2.4s] speech
        let mut samples = vec![0.0f32; (sr * 3) as usize];
        for i in (sr as usize * 2 / 10)..(sr as usize * 8 / 10) {
            samples[i] = 0.5 * ((i as f32) * 0.12).sin();
        }
        for i in (sr as usize * 15 / 10)..(sr as usize * 24 / 10) {
            samples[i] = 0.5 * ((i as f32) * 0.15).sin();
        }

        let prof = analyze_waveform_from_samples(&samples, sr, 60);
        assert_eq!(prof.peaks.len(), 60);
        assert_eq!(prof.islands.len(), 2, "Expected 2 speech islands, got {:?}", prof.islands);
        assert_eq!(prof.pauses.len(), 1, "Expected 1 dramatic pause, got {:?}", prof.pauses);
        assert!(prof.pauses[0].duration_ms() >= 600);
    }

    #[test]
    fn test_elastic_pause_stretching_expands_only_silence() {
        let sr = 16_000u32;
        // 1.5s clip: [0..0.6s] word 1, [0.6..0.7s] 100ms valley, [0.7..1.5s] word 2
        let mut samples = vec![0.0f32; (sr as usize * 15) / 10];
        for i in 0..(sr as usize * 6 / 10) {
            samples[i] = 0.4 * ((i as f32) * 0.1).sin();
        }
        for i in (sr as usize * 7 / 10)..samples.len() {
            samples[i] = 0.4 * ((i as f32) * 0.13).sin();
        }
        let tmp_dir = std::env::temp_dir().join("clip-auto-translate-test-wf");
        let _ = fs::create_dir_all(&tmp_dir);
        let in_p = tmp_dir.join("in.wav");
        let out_p = tmp_dir.join("out.wav");
        write_wav_mono_pcm16(&in_p, &samples, sr).unwrap();

        let new_dur = stretch_wav_pauses_elastically(&in_p, &out_p, 2.1, &[600]).unwrap();
        assert!(
            new_dur >= 2.0 && new_dur <= 2.25,
            "Expected elastic stretch near 2.1s, got {:.3}s",
            new_dur
        );
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
