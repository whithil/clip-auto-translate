use anyhow::{bail, Context, Result};
use base64::Engine as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::model::SubtitleEvent;

#[derive(Debug, Clone)]
pub struct SpeakerReference {
    #[allow(dead_code)]
    pub wav_path: PathBuf,
    pub b64: String,
    pub ref_text: String,
}

#[derive(Debug, Clone)]
pub struct PlacedDubClip {
    #[allow(dead_code)]
    pub event_id: usize,
    pub start_ms: u64,
    pub wav_path: PathBuf,
}

/// Extract the video's audio track as 16 kHz mono 16-bit PCM WAV (for Kitten-ASR & speaker analysis).
pub fn extract_audio_16k_mono(video_path: &Path, out_wav: &Path) -> Result<()> {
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
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            &out_wav.to_string_lossy(),
        ])
        .output()
        .context("Falha ao executar ffmpeg para extrair áudio 16 kHz")?;

    if !out.status.success() {
        bail!(
            "ffmpeg falhou ao extrair áudio 16 kHz: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

/// Pure-Rust WAV reader returning mono normalized `f32` samples in `[-1.0, 1.0]` and sample rate.
pub fn read_wav_mono_f32(path: &Path) -> Result<(Vec<f32>, u32)> {
    let bytes = fs::read(path).with_context(|| format!("Erro ao ler WAV {}", path.display()))?;
    parse_wav_mono_f32(&bytes)
}

pub fn parse_wav_mono_f32(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("Arquivo WAV inválido (cabeçalho RIFF/WAVE ausente)");
    }

    let mut pos = 12usize;
    let mut audio_format = 1u16;
    let mut num_channels = 1u16;
    let mut sample_rate = 16000u32;
    let mut bits_per_sample = 16u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = (pos + chunk_size).min(bytes.len());

        if chunk_id == b"fmt " && chunk_size >= 16 && end >= pos + 16 {
            audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            num_channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]).max(1);
            sample_rate = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[pos..end]);
            break;
        }

        pos = end + (chunk_size % 2);
    }

    let data = data_slice.ok_or_else(|| anyhow::anyhow!("Chunk 'data' ausente no WAV"))?;
    let ch = num_channels as usize;
    let bytes_per_sample = (bits_per_sample / 8).max(1) as usize;
    let frame_bytes = ch * bytes_per_sample;
    if frame_bytes == 0 {
        bail!("WAV com bits_per_sample inválido");
    }

    let num_frames = data.len() / frame_bytes;
    let mut out = Vec::with_capacity(num_frames);

    for f in 0..num_frames {
        let mut sum = 0.0f32;
        for c in 0..ch {
            let off = f * frame_bytes + c * bytes_per_sample;
            let sample = match (audio_format, bits_per_sample) {
                (1, 16) => {
                    let s = i16::from_le_bytes([data[off], data[off + 1]]);
                    s as f32 / 32768.0
                }
                (1, 24) => {
                    let raw = ((data[off + 2] as i32) << 24)
                        | ((data[off + 1] as i32) << 16)
                        | ((data[off] as i32) << 8);
                    (raw >> 8) as f32 / 8_388_608.0
                }
                (3, 32) => f32::from_le_bytes([
                    data[off],
                    data[off + 1],
                    data[off + 2],
                    data[off + 3],
                ]),
                _ => 0.0,
            };
            sum += sample;
        }
        out.push(sum / ch as f32);
    }

    Ok((out, sample_rate))
}

/// Measure duration of a WAV file from its PCM data chunk (fast, no subprocess).
pub fn wav_duration_sec(path: &Path) -> Result<f64> {
    let (samples, sr) = read_wav_mono_f32(path)?;
    Ok(samples.len() as f64 / sr.max(1) as f64)
}

/// Select the cleanest 3–8s speech reference window from the clip for zero-shot voice cloning.
pub fn extract_best_speaker_reference(
    video_path: &Path,
    vocals_16k_wav: &Path,
    events: &[SubtitleEvent],
    out_dir: &Path,
) -> Result<Option<SpeakerReference>> {
    let (samples, sr) = read_wav_mono_f32(vocals_16k_wav)?;
    if samples.is_empty() || sr == 0 {
        return Ok(None);
    }
    let total_ms = (samples.len() as u64 * 1000) / sr as u64;

    let enabled: Vec<&SubtitleEvent> = events.iter().filter(|e| e.enabled).collect();
    let mut best_window: Option<(u64, u64, String, f32)> = None;

    for i in 0..enabled.len() {
        let start_ms = enabled[i].start_ms;
        let mut end_ms = enabled[i].end_ms;
        let mut ref_text = enabled[i].raw_text.replace('\n', " ");

        // Merge with next consecutive block if under 3.0s so the voice clone has rich timbre
        let mut j = i + 1;
        while j < enabled.len()
            && end_ms.saturating_sub(start_ms) < 3500
            && enabled[j].start_ms.saturating_sub(end_ms) <= 1200
            && enabled[j].end_ms.saturating_sub(start_ms) <= 8500
        {
            end_ms = enabled[j].end_ms;
            ref_text.push(' ');
            ref_text.push_str(&enabled[j].raw_text.replace('\n', " "));
            j += 1;
        }

        end_ms = end_ms.min(start_ms + 8000).min(total_ms);
        let dur_ms = end_ms.saturating_sub(start_ms);
        if dur_ms < 1200 {
            continue;
        }

        let s0 = ((start_ms as usize) * sr as usize) / 1000;
        let s1 = (((end_ms as usize) * sr as usize) / 1000).min(samples.len());
        if s1 <= s0 + 1600 {
            continue;
        }
        let slice = &samples[s0..s1];
        let rms = (slice.iter().map(|v| v * v).sum::<f32>() / slice.len() as f32).sqrt();
        // Score prefers 3..7s windows with clear vocal energy
        let dur_bonus = if (3000..=7500).contains(&dur_ms) {
            1.4
        } else {
            1.0
        };
        let score = rms * dur_bonus;

        if best_window.as_ref().map(|b| score > b.3).unwrap_or(true) {
            best_window = Some((start_ms, end_ms, ref_text.trim().to_string(), score));
        }
    }

    // Fallback: first 5 seconds of audio if no enabled events matched
    let (start_ms, end_ms, ref_text) = match best_window {
        Some((s, e, t, rms)) if rms > 0.005 => (s, e, t),
        _ => (0, total_ms.min(5000), String::new()),
    };
    if end_ms <= start_ms + 500 {
        return Ok(None);
    }

    let ref_wav = out_dir.join("speaker_ref.wav");
    let start_s = start_ms as f64 / 1000.0;
    let dur_s = (end_ms - start_ms) as f64 / 1000.0;

    let out = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-ss",
            &format!("{:.3}", start_s),
            "-t",
            &format!("{:.3}", dur_s),
            "-i",
            &video_path.to_string_lossy(),
            "-vn",
            "-af",
            "highpass=f=100,afftdn=nf=-22",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-c:a",
            "pcm_s16le",
            &ref_wav.to_string_lossy(),
        ])
        .output()
        .context("Falha ao extrair referência de voz com ffmpeg")?;

    if !out.status.success() {
        return Ok(None);
    }

    let wav_bytes = fs::read(&ref_wav)?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);
    Ok(Some(SpeakerReference {
        wav_path: ref_wav,
        b64,
        ref_text,
    }))
}

/// Prepare a custom user-provided voice sample WAV/MP3 as base64 24 kHz mono WAV.
pub fn load_custom_speaker_reference(sample_path: &Path, out_dir: &Path) -> Result<SpeakerReference> {
    let ref_wav = out_dir.join("custom_speaker_ref.wav");
    let out = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &sample_path.to_string_lossy(),
            "-t",
            "8",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-c:a",
            "pcm_s16le",
            &ref_wav.to_string_lossy(),
        ])
        .output()
        .context("Falha ao converter amostra de voz personalizada")?;
    if !out.status.success() {
        bail!(
            "ffmpeg falhou ao converter amostra de voz: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let wav_bytes = fs::read(&ref_wav)?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);
    Ok(SpeakerReference {
        wav_path: ref_wav,
        b64,
        ref_text: String::new(),
    })
}

/// Probe the stereo Side-channel (`0.5*(L - R)`) mean volume in dB.
/// Real stereo clips with music/SFX have `side_mean_db > -38 dB`; dual-mono clips sit below `-45 dB`.
fn probe_stereo_side_mean_db(video_path: &Path) -> f32 {
    let Ok(out) = Command::new("ffmpeg")
        .args([
            "-v",
            "info",
            "-i",
            &video_path.to_string_lossy(),
            "-af",
            "pan=mono|c0=0.5*c0-0.5*c1,volumedetect",
            "-f",
            "null",
            "-",
        ])
        .output()
    else {
        return -90.0;
    };
    let stderr = String::from_utf8_lossy(&out.stderr);
    for line in stderr.lines() {
        if let Some(rest) = line.split("mean_volume:").nth(1) {
            if let Some(val_str) = rest.split_whitespace().next() {
                if let Ok(v) = val_str.parse::<f32>() {
                    return v;
                }
            }
        }
    }
    -90.0
}

/// Create a vocal-suppressed background bed (preserving music/SFX/ambience underneath PT-BR dub
/// without leaking intelligible original English speech).
pub fn prepare_background_bed(video_path: &Path, out_wav: &Path) -> Result<()> {
    if let Some(parent) = out_wav.parent() {
        fs::create_dir_all(parent)?;
    }
    let side_db = probe_stereo_side_mean_db(video_path);
    let filter = if side_db > -38.0 {
        // Real stereo: Mid-Side center-channel cancellation removes >20 dB of center-panned vocals
        // while keeping stereo piano/music/SFX alive!
        "aformat=sample_rates=44100:channel_layouts=stereo,\
         pan=stereo|c0=c0-0.94*c1|c1=c1-0.94*c0,\
         highpass=f=45,lowpass=f=11000,volume=0.85"
    } else {
        // Dual-mono clip: retain warm sub-vocal bass/ambience (<220 Hz) with zero intelligible speech bleed
        "aformat=sample_rates=44100:channel_layouts=stereo,\
         lowpass=f=220,lowpass=f=220,volume=0.55"
    };

    let out = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &video_path.to_string_lossy(),
            "-vn",
            "-af",
            filter,
            "-c:a",
            "pcm_s16le",
            &out_wav.to_string_lossy(),
        ])
        .output()
        .context("Falha ao gerar cama de áudio de fundo com ffmpeg")?;

    if !out.status.success() {
        bail!(
            "ffmpeg falhou ao gerar áudio de fundo: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

/// Compute a gentle, pitch-preserving `atempo` factor in `[0.92..=1.25]` so a dubbed block fits its slot naturally.
pub fn compute_isochronous_tempo(actual_sec: f64, target_slot_sec: f64) -> f64 {
    if actual_sec <= 0.1 || target_slot_sec <= 0.2 {
        return 1.0;
    }
    if actual_sec > target_slot_sec * 1.03 {
        (actual_sec / target_slot_sec).clamp(1.0, 1.25)
    } else if actual_sec < target_slot_sec * 0.70 {
        (actual_sec / (target_slot_sec * 0.85)).clamp(0.92, 1.0)
    } else {
        1.0
    }
}

/// Trim leading/trailing silence from a raw TTS WAV, apply elastic silence expansion when
/// naturally shorter than a dramatic slot (keeping 1.0x vocal speed!), and apply gentle
/// pitch-preserving `atempo` fit -> 44.1 kHz stereo WAV.
pub fn trim_and_fit_block_wav(
    raw_wav: &Path,
    fitted_wav: &Path,
    target_slot_sec: f64,
    internal_pauses_ms: &[u64],
) -> Result<f64> {
    let trimmed_tmp = fitted_wav.with_extension("trim.wav");
    let elastic_tmp = fitted_wav.with_extension("elastic.wav");
    let trim_out = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &raw_wav.to_string_lossy(),
            "-af",
            "silenceremove=start_periods=1:start_threshold=-42dB:stop_periods=-1:stop_duration=0.14:stop_threshold=-42dB",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            &trimmed_tmp.to_string_lossy(),
        ])
        .output()
        .context("Falha ao aparar silêncio do bloco TTS")?;

    let trimmed_src = if trim_out.status.success()
        && wav_duration_sec(&trimmed_tmp).unwrap_or(0.0) >= 0.15
    {
        trimmed_tmp.as_path()
    } else {
        raw_wav
    };

    let mut actual_dur = wav_duration_sec(trimmed_src).unwrap_or(target_slot_sec);
    let src_for_fit = if actual_dur < target_slot_sec * 0.90 && actual_dur >= 0.35 {
        match super::waveform::stretch_wav_pauses_elastically(
            trimmed_src,
            &elastic_tmp,
            target_slot_sec,
            internal_pauses_ms,
        ) {
            Ok(stretched_dur) => {
                actual_dur = stretched_dur;
                elastic_tmp.as_path()
            }
            Err(_) => trimmed_src,
        }
    } else {
        trimmed_src
    };

    let tempo = compute_isochronous_tempo(actual_dur, target_slot_sec);

    let af = if (tempo - 1.0).abs() > 0.015 {
        format!(
            "atempo={:.4},afade=t=in:d=0.012,afade=t=out:st={:.3}:d=0.018",
            tempo,
            ((actual_dur / tempo) - 0.02).max(0.01)
        )
    } else {
        format!(
            "afade=t=in:d=0.012,afade=t=out:st={:.3}:d=0.018",
            (actual_dur - 0.02).max(0.01)
        )
    };

    let fit_out = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &src_for_fit.to_string_lossy(),
            "-af",
            &af,
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            &fitted_wav.to_string_lossy(),
        ])
        .output()
        .context("Falha ao ajustar timing (atempo) do bloco TTS")?;

    let _ = fs::remove_file(&trimmed_tmp);
    let _ = fs::remove_file(&elastic_tmp);

    if !fit_out.status.success() {
        bail!(
            "ffmpeg falhou ao ajustar bloco TTS: {}",
            String::from_utf8_lossy(&fit_out.stderr).trim()
        );
    }

    Ok(wav_duration_sec(fitted_wav).unwrap_or(actual_dur / tempo))
}

/// Mix all timed PT-BR dub blocks + optional background bed (with auto-ducking sidechaincompress)
/// into a single 44.1 kHz stereo WAV matching `total_duration_sec`.
pub fn mix_dubbed_timeline(
    bg_bed_wav: Option<&Path>,
    clips: &[PlacedDubClip],
    total_duration_sec: f64,
    bg_volume: f32,
    out_mix_wav: &Path,
) -> Result<()> {
    if let Some(parent) = out_mix_wav.parent() {
        fs::create_dir_all(parent)?;
    }
    let dur = total_duration_sec.max(0.5);
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-v", "error"]);

    // Input 0: silent base canvas of exact clip duration so output length is always exact
    cmd.args([
        "-f",
        "lavfi",
        "-i",
        &format!("anullsrc=r=44100:cl=stereo:d={:.3}", dur),
    ]);

    let has_bg = bg_bed_wav.is_some_and(|p| p.is_file()) && bg_volume > 0.01;
    let bg_input_idx = if has_bg {
        cmd.args(["-i", &bg_bed_wav.unwrap().to_string_lossy()]);
        Some(1usize)
    } else {
        None
    };

    let first_clip_idx = if has_bg { 2usize } else { 1usize };
    for c in clips {
        cmd.args(["-i", &c.wav_path.to_string_lossy()]);
    }

    let mut filter_parts: Vec<String> = Vec::new();
    let mut dub_mix_labels: Vec<String> = Vec::new();

    if clips.is_empty() {
        filter_parts.push("[0:a]acopy[dub]".to_string());
    } else {
        for (i, c) in clips.iter().enumerate() {
            let in_idx = first_clip_idx + i;
            let lbl = format!("d{}", i);
            filter_parts.push(format!(
                "[{}:a]adelay={}|{}[{}]",
                in_idx, c.start_ms, c.start_ms, lbl
            ));
            dub_mix_labels.push(format!("[{}]", lbl));
        }
        // Always include the silent base canvas [0:a] so duration matches total_duration_sec
        dub_mix_labels.insert(0, "[0:a]".to_string());
        filter_parts.push(format!(
            "{}amix=inputs={}:duration=first:normalize=0:dropout_transition=0[dub]",
            dub_mix_labels.join(""),
            dub_mix_labels.len()
        ));
    }

    if let Some(bg_idx) = bg_input_idx {
        let vol = bg_volume.clamp(0.0, 1.0);
        // Split [dub] into sidechain detector + main vocal mix, duck background underneath speech
        filter_parts.push("[dub]asplit=2[dub_sc][dub_main]".to_string());
        filter_parts.push(format!(
            "[{}:a]volume={:.3}[bg_scaled]",
            bg_idx, vol
        ));
        filter_parts.push(
            "[bg_scaled][dub_sc]sidechaincompress=threshold=0.015:ratio=9.0:attack=8:release=180[bg_ducked]"
                .to_string(),
        );
        filter_parts.push(
            "[bg_ducked][dub_main]amix=inputs=2:duration=longest:normalize=0:dropout_transition=0,alimiter=limit=0.95[out]"
                .to_string(),
        );
    } else {
        filter_parts.push("[dub]alimiter=limit=0.95[out]".to_string());
    }

    let filter_complex = filter_parts.join(";");
    cmd.args([
        "-filter_complex",
        &filter_complex,
        "-map",
        "[out]",
        "-t",
        &format!("{:.3}", dur),
        "-ar",
        "44100",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        &out_mix_wav.to_string_lossy(),
    ]);

    let out = cmd
        .output()
        .context("Falha ao mixar trilha dublada com ffmpeg")?;
    if !out.status.success() {
        bail!(
            "ffmpeg falhou ao mixar dublagem: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_isochronous_tempo_bounds() {
        // Fits comfortably -> 1.0
        assert!((compute_isochronous_tempo(2.0, 2.1) - 1.0).abs() < 1e-6);
        // Slightly too long -> clamped <= 1.25
        let fast = compute_isochronous_tempo(4.0, 2.0);
        assert!((fast - 1.25).abs() < 1e-6);
        // Slightly short -> clamped >= 0.92
        let slow = compute_isochronous_tempo(0.8, 3.0);
        assert!((slow - 0.92).abs() < 1e-6);
    }

    #[test]
    fn test_parse_wav_mono_f32_pcm16() {
        // Build a minimal 4-sample 16 kHz mono 16-bit PCM WAV in memory
        let samples: [i16; 4] = [0, 16384, -16384, 32767];
        let data_len = (samples.len() * 2) as u32;
        let riff_len = 36 + data_len;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_len.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&1u16.to_le_bytes()); // mono
        buf.extend_from_slice(&16000u32.to_le_bytes());
        buf.extend_from_slice(&32000u32.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }

        let (parsed, sr) = parse_wav_mono_f32(&buf).unwrap();
        assert_eq!(sr, 16000);
        assert_eq!(parsed.len(), 4);
        assert!((parsed[1] - 0.5).abs() < 0.001);
        assert!((parsed[2] + 0.5).abs() < 0.001);
    }
}
