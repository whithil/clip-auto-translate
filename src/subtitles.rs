use crate::model::{SubtitleEvent, VideoInfo};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Abstraction over subtitle origin (v1: OCR hardsub, yt-dlp softsub, local file; v1.5: Whisper ASR).
#[allow(dead_code)]
pub trait SubtitleSource {
    fn source_name(&self) -> &'static str;
    fn extract(&self) -> Result<Vec<SubtitleEvent>>;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrCacheFile {
    pub version: u32,
    pub video_width: u32,
    pub video_height: u32,
    pub events: Vec<SubtitleEvent>,
}

pub fn save_ocr_cache_yaml(path: &Path, info: &VideoInfo, events: &[SubtitleEvent]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let cache = OcrCacheFile {
        version: 1,
        video_width: info.width,
        video_height: info.height,
        events: events.to_vec(),
    };
    let yaml = serde_yaml::to_string(&cache).context("Falha ao serializar ocr_cache.yml")?;
    std::fs::write(path, yaml)?;
    Ok(())
}

pub fn load_ocr_cache_yaml(path: &Path) -> Result<OcrCacheFile> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("Falha ao ler {}", path.display()))?;
    let cache: OcrCacheFile =
        serde_yaml::from_str(&raw).context("Falha ao parsear YAML de OCR/BBox")?;
    Ok(cache)
}

/// Format milliseconds as `HH:MM:SS,mmm` (SRT format).
pub fn format_srt_time(ms: u64) -> String {
    let h = ms / 3_600_000;
    let m = (ms % 3_600_000) / 60_000;
    let s = (ms % 60_000) / 1_000;
    let rem = ms % 1_000;
    format!("{:02}:{:02}:{:02},{:03}", h, m, s, rem)
}

/// Format milliseconds as `MM:SS.xx` for compact UI display.
pub fn format_ui_time(ms: u64) -> String {
    let total_s = ms as f64 / 1000.0;
    let m = (total_s / 60.0).floor() as u64;
    let s = total_s - (m as f64 * 60.0);
    format!("{:02}:{:05.2}", m, s)
}

/// Parse SRT/VTT timestamp like `00:01:23,450`, `00:01:23.450`, or `01:23.450`.
pub fn parse_sub_timestamp(raw: &str) -> Option<u64> {
    let cleaned = raw.trim().split_whitespace().next()?.replace(',', ".");
    let parts: Vec<&str> = cleaned.split(':').collect();
    let (h, m, s_part) = match parts.len() {
        3 => (
            parts[0].parse::<u64>().ok()?,
            parts[1].parse::<u64>().ok()?,
            parts[2],
        ),
        2 => (0, parts[0].parse::<u64>().ok()?, parts[1]),
        _ => return None,
    };
    let secs: f64 = s_part.parse().ok()?;
    Some(h * 3_600_000 + m * 60_000 + (secs * 1000.0).round() as u64)
}

/// Parse `.srt` or `.vtt` text into `Vec<SubtitleEvent>`.
pub fn parse_srt_or_vtt(content: &str) -> Vec<SubtitleEvent> {
    let normalized = content.replace("\r\n", "\n");
    let mut events = Vec::new();
    let mut id_counter = 1usize;

    for block in normalized.split("\n\n") {
        let lines: Vec<&str> = block
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        // Find the timing line containing `-->`
        let Some(time_idx) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let Some((lhs, rhs)) = lines[time_idx].split_once("-->") else {
            continue;
        };
        let (Some(start_ms), Some(end_ms)) = (parse_sub_timestamp(lhs), parse_sub_timestamp(rhs))
        else {
            continue;
        };
        let text_lines = &lines[time_idx + 1..];
        if text_lines.is_empty() {
            continue;
        }
        let cleaned = strip_html_tags(&text_lines.join("\n"));
        if cleaned.trim().is_empty() {
            continue;
        }
        events.push(SubtitleEvent {
            id: id_counter,
            start_ms,
            end_ms: end_ms.max(start_ms + 250),
            raw_text: cleaned.trim().to_string(),
            translated_text: String::new(),
            confidence: 1.0,
            bbox_px: None,
            line_bboxes_px: Vec::new(),
            estimated_font_px: None,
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
            motion_jitter_px: 0.0,
            pixel_instability: 0.0,
            filter_reason: None,
            reveal_steps: Vec::new(),
            dub_script: String::new(),
            dub_emotion: None,
            dub_enabled: true,
        });
        id_counter += 1;
    }

    events
}

/// Parse basic `Dialogue:` lines from an `.ass` file.
pub fn parse_ass_events(content: &str) -> Vec<SubtitleEvent> {
    let mut events = Vec::new();
    let mut id_counter = 1usize;

    for line in content.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("Dialogue:") else {
            continue;
        };
        // Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
        let fields: Vec<&str> = rest.splitn(10, ',').collect();
        if fields.len() < 10 {
            continue;
        }
        let text_raw = fields[9].trim();
        // Skip pure vector drawing layers (`\p1`)
        if text_raw.contains("\\p1") {
            continue;
        }
        let Some(start_ms) = parse_sub_timestamp(fields[1]) else {
            continue;
        };
        let Some(end_ms) = parse_sub_timestamp(fields[2]) else {
            continue;
        };
        let cleaned = strip_ass_tags(text_raw).replace("\\N", "\n").replace("\\n", "\n");
        if cleaned.trim().is_empty() {
            continue;
        }
        events.push(SubtitleEvent {
            id: id_counter,
            start_ms,
            end_ms: end_ms.max(start_ms + 250),
            raw_text: cleaned.trim().to_string(),
            translated_text: String::new(),
            confidence: 1.0,
            bbox_px: None,
            line_bboxes_px: Vec::new(),
            estimated_font_px: None,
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
            motion_jitter_px: 0.0,
            pixel_instability: 0.0,
            filter_reason: None,
            reveal_steps: Vec::new(),
            dub_script: String::new(),
            dub_emotion: None,
            dub_enabled: true,
        });
        id_counter += 1;
    }

    events
}

/// Load any supported subtitle or cache file (`.yml`/`.yaml`, `.srt`, `.vtt`, `.ass`).
pub fn load_subtitle_file(path: &Path) -> Result<Vec<SubtitleEvent>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "yml" | "yaml" => Ok(load_ocr_cache_yaml(path)?.events),
        "ass" | "ssa" => {
            let content = std::fs::read_to_string(path)?;
            Ok(parse_ass_events(&content))
        }
        _ => {
            let content = std::fs::read_to_string(path)?;
            Ok(parse_srt_or_vtt(&content))
        }
    }
}

/// Save events as standard `.srt` (using translated text when available, else raw text).
pub fn save_srt_file(path: &Path, events: &[SubtitleEvent]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut out = String::new();
    for (idx, ev) in events.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            idx + 1,
            format_srt_time(ev.start_ms),
            format_srt_time(ev.end_ms),
            ev.display_text()
        ));
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn strip_ass_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_brace = false;
    for ch in input.chars() {
        match ch {
            '{' => in_brace = true,
            '}' => in_brace = false,
            _ if !in_brace => out.push(ch),
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_srt_and_vtt() {
        let srt = "1\n00:00:01,200 --> 00:00:03,500\nHello world!\n\n2\n00:00:04,000 --> 00:00:06,250\n<i>Second line</i>\n";
        let evs = parse_srt_or_vtt(srt);
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[0].start_ms, 1200);
        assert_eq!(evs[0].end_ms, 3500);
        assert_eq!(evs[0].raw_text, "Hello world!");
        assert_eq!(evs[1].raw_text, "Second line");

        let vtt = "WEBVTT\n\n00:01.500 --> 00:04.000 align:start\nWebVTT cue\n";
        let vtt_evs = parse_srt_or_vtt(vtt);
        assert_eq!(vtt_evs.len(), 1);
        assert_eq!(vtt_evs[0].start_ms, 1500);
        assert_eq!(vtt_evs[0].raw_text, "WebVTT cue");
    }

    #[test]
    fn test_ocr_cache_yaml_roundtrip() {
        let tmp = std::env::temp_dir().join("cat_test_ocr_cache.yml");
        let info = VideoInfo {
            width: 1280,
            height: 720,
            fps: 30.0,
            duration_sec: 5.0,
            has_audio: true,
            codec_name: "h264".into(),
        };
        let events = vec![SubtitleEvent {
            id: 1,
            start_ms: 500,
            end_ms: 2100,
            raw_text: "Test subtitle".into(),
            translated_text: "Legenda de teste".into(),
            confidence: 0.94,
            bbox_px: Some([120, 600, 1160, 680]),
            line_bboxes_px: vec![[120, 600, 1160, 680]],
            estimated_font_px: Some(34.0),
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
            motion_jitter_px: 0.0,
            pixel_instability: 0.0,
            filter_reason: None,
            reveal_steps: Vec::new(),
            dub_script: String::new(),
            dub_emotion: None,
            dub_enabled: true,
        }];
        save_ocr_cache_yaml(&tmp, &info, &events).unwrap();
        let loaded = load_ocr_cache_yaml(&tmp).unwrap();
        assert_eq!(loaded.events.len(), 1);
        assert_eq!(loaded.events[0].bbox_px, Some([120, 600, 1160, 680]));
        assert_eq!(loaded.events[0].translated_text, "Legenda de teste");
        let _ = std::fs::remove_file(&tmp);
    }
}
