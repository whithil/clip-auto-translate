use crate::model::{
    AspectPreset, CleanMethod, EditorialProfile, PositionMode, ReframeConfig, StyleConfig,
    SubtitleEvent, TextAlign,
};
use anyhow::Result;
use std::path::Path;

/// Format milliseconds into ASS timestamp `H:MM:SS.cc` (centiseconds).
pub fn format_ass_time(ms: u64) -> String {
    let cs_total = (ms + 5) / 10;
    let h = cs_total / 360_000;
    let m = (cs_total % 360_000) / 6_000;
    let s = (cs_total % 6_000) / 100;
    let cs = cs_total % 100;
    format!("{}:{:02}:{:02}.{:02}", h, m, s, cs)
}

/// Escape a filesystem path for use inside an `ffmpeg` filtergraph option like `ass='...'`.
pub fn escape_ffmpeg_filter_path(path: &Path) -> String {
    let s = path.to_string_lossy();
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            ':' => out.push_str("\\:"),
            '\'' => out.push_str("\\'"),
            '[' => out.push_str("\\["),
            ']' => out.push_str("\\]"),
            ',' => out.push_str("\\,"),
            ';' => out.push_str("\\;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Generate an ASS `\p1` vector drawing path for a rounded rectangle of size `(w, h)` and corner radius `r`,
/// in non-negative coordinates `[0..w, 0..h]` so `libass` `\an5\pos(cx,cy)` centers it pixel-accurately.
pub fn ass_rounded_rect_path(w: f32, h: f32, radius: f32) -> String {
    let w = w.max(8.0);
    let h = h.max(8.0);
    let r = radius.clamp(0.0, (w * 0.5).min(h * 0.5));
    if r < 1.0 {
        return format!("m 0.0 0.0 l {:.1} 0.0 {:.1} {:.1} 0.0 {:.1}", w, w, h, h);
    }
    // Kappa for circular arc approximation with cubic Bézier
    let k = r * 0.55228475;
    let x0 = 0.0_f32;
    let x1 = w;
    let y0 = 0.0_f32;
    let y1 = h;

    format!(
        "m {:.1} {:.1} \
         l {:.1} {:.1} \
         b {:.1} {:.1} {:.1} {:.1} {:.1} {:.1} \
         l {:.1} {:.1} \
         b {:.1} {:.1} {:.1} {:.1} {:.1} {:.1} \
         l {:.1} {:.1} \
         b {:.1} {:.1} {:.1} {:.1} {:.1} {:.1} \
         l {:.1} {:.1} \
         b {:.1} {:.1} {:.1} {:.1} {:.1} {:.1}",
        x0 + r, y0,
        x1 - r, y0,
        x1 - r + k, y0, x1, y0 + r - k, x1, y0 + r,
        x1, y1 - r,
        x1, y1 - r + k, x1 - r + k, y1, x1 - r, y1,
        x0 + r, y1,
        x0 + r - k, y1, x0, y1 - r + k, x0, y1 - r,
        x0, y0 + r,
        x0, y0 + r - k, x0 + r - k, y0, x0 + r, y0
    )
}

/// Map a source-video bounding box `[x0, y0, x1, y1]` into the output `(out_w, out_h)` coordinate space.
fn map_bbox_to_output(
    bbox: [u32; 4],
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    reframe: &ReframeConfig,
) -> (f32, f32, f32, f32) {
    let sw = src_w.max(1) as f32;
    let sh = src_h.max(1) as f32;
    let ow = out_w.max(1) as f32;
    let oh = out_h.max(1) as f32;

    if reframe.aspect == AspectPreset::Original && (reframe.zoom - 1.0).abs() < 0.01 {
        let sx = ow / sw;
        let sy = oh / sh;
        return (
            bbox[0] as f32 * sx,
            bbox[1] as f32 * sy,
            bbox[2] as f32 * sx,
            bbox[3] as f32 * sy,
        );
    }

    // For reframed outputs, map proportionally by normalized coordinates clamped to safe margins
    let nx0 = (bbox[0] as f32 / sw).clamp(0.05, 0.95);
    let ny0 = (bbox[1] as f32 / sh).clamp(0.05, 0.95);
    let nx1 = (bbox[2] as f32 / sw).clamp(nx0 + 0.1, 0.95);
    let ny1 = (bbox[3] as f32 / sh).clamp(ny0 + 0.04, 0.95);
    (nx0 * ow, ny0 * oh, nx1 * ow, ny1 * oh)
}

/// Balanced word-wrapper that honors explicit `\n` breaks, avoids ugly 1-word orphan last lines,
/// and keeps lines evenly proportioned for fast mobile reading.
pub fn wrap_text_balanced(text: &str, max_width_px: f32, font_size: f32) -> String {
    let avg_char_w = (font_size * 0.54).max(8.0);
    let max_chars = ((max_width_px / avg_char_w).floor() as usize).clamp(12, 60);

    let mut out_lines = Vec::new();
    for para in text.replace('\r', "").lines() {
        let trimmed = para.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.chars().count() <= max_chars {
            out_lines.push(trimmed.to_string());
            continue;
        }
        let words: Vec<&str> = trimmed.split_whitespace().collect();
        if words.len() <= 1 {
            out_lines.push(trimmed.to_string());
            continue;
        }

        let total_chars: usize =
            words.iter().map(|w| w.chars().count()).sum::<usize>() + words.len().saturating_sub(1);
        let min_lines = ((total_chars + max_chars - 1) / max_chars).clamp(2, 6);
        let n = words.len();
        let word_lens: Vec<usize> = words.iter().map(|w| w.chars().count()).collect();

        // Prefix lengths for O(1) line width lookup
        let mut pref = vec![0usize; n + 1];
        for i in 0..n {
            pref[i + 1] = pref[i] + word_lens[i];
        }
        let line_len = |i: usize, j: usize| -> usize {
            (pref[j] - pref[i]) + j.saturating_sub(i + 1)
        };

        let target_lines = min_lines.min(n);
        let ideal = total_chars as f32 / target_lines as f32;

        // DP: dp[k][j] = min cost to split words[0..j] into k lines
        let inf = f32::INFINITY;
        let mut dp = vec![vec![inf; n + 1]; target_lines + 1];
        let mut split = vec![vec![0usize; n + 1]; target_lines + 1];
        dp[0][0] = 0.0;

        for k in 1..=target_lines {
            for j in k..=n {
                for i in (k - 1)..j {
                    if !dp[k - 1][i].is_finite() {
                        continue;
                    }
                    let len = line_len(i, j);
                    let overflow = if len > max_chars {
                        let ov = (len - max_chars) as f32;
                        ov * ov * 18.0 + 120.0
                    } else {
                        0.0
                    };
                    let diff = len as f32 - ideal;
                    let mut cost = dp[k - 1][i] + diff * diff + overflow;
                    // Strongly penalize a tiny 1-word orphan last line
                    if k == target_lines && (j - i) == 1 && len <= 10 && target_lines >= 2 {
                        cost += 420.0;
                    }
                    if cost < dp[k][j] {
                        dp[k][j] = cost;
                        split[k][j] = i;
                    }
                }
            }
        }

        // Reconstruct balanced lines
        let mut parts = Vec::with_capacity(target_lines);
        let mut cur_j = n;
        for k in (1..=target_lines).rev() {
            let i = split[k][cur_j];
            parts.push(words[i..cur_j].join(" "));
            cur_j = i;
        }
        parts.reverse();
        out_lines.extend(parts);
    }
    out_lines.join("\n")
}

/// Wrap long lines so subtitles never overflow the horizontal safe area (essential for vertical 9:16 clips).
#[allow(dead_code)]
pub fn wrap_text_for_width(text: &str, max_width_px: f32, font_size: f32) -> String {
    wrap_text_balanced(text, max_width_px, font_size)
}

/// Generate a complete `.ass` script string ready for both `libass` 1:1 preview and `ffmpeg` burn-in/muxing.
pub fn generate_ass_script(
    events: &[SubtitleEvent],
    src_w: u32,
    src_h: u32,
    style: &StyleConfig,
    reframe: &ReframeConfig,
    clean_method: CleanMethod,
) -> String {
    let (out_w, out_h) = reframe.output_dimensions(src_w, src_h);
    let bold_flag = if style.bold { -1 } else { 0 };
    let italic_flag = if style.italic { -1 } else { 0 };
    let global_backdrop = style.ass_fx.vector_backdrop || clean_method == CleanMethod::AssBackdrop;

    let mut out = String::with_capacity(4096);
    out.push_str("[Script Info]\n");
    out.push_str("Title: clip-auto-translate\n");
    out.push_str("ScriptType: v4.00+\n");
    out.push_str("WrapStyle: 0\n");
    out.push_str("ScaledBorderAndShadow: yes\n");
    out.push_str(&format!("PlayResX: {}\n", out_w));
    out.push_str(&format!("PlayResY: {}\n", out_h));
    out.push_str("YCbCr Matrix: TV.709\n\n");

    out.push_str("[V4+ Styles]\n");
    out.push_str("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n");
    let default_style_an = style.text_align.ass_numpad_for_band(style.alignment.clamp(1, 9));
    out.push_str(&format!(
        "Style: Default,{},{:.1},{},{},{},{},{},{},0,0,100,100,{:.2},0,1,{:.2},{:.2},{},{},{},{},1\n",
        style.font_family.replace(',', " "),
        style.font_size,
        style.primary_color.to_ass_color(),
        style.primary_color.to_ass_color(),
        style.outline_color.to_ass_color(),
        style.shadow_color.to_ass_color(),
        bold_flag,
        italic_flag,
        style.letter_spacing,
        style.outline_width,
        style.shadow_depth,
        default_style_an,
        style.margin_h,
        style.margin_h,
        style.margin_v
    ));
    out.push_str(&format!(
        "Style: Backdrop,Arial,20,{},{},&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1\n\n",
        style.backdrop_color.to_ass_color(),
        style.backdrop_color.to_ass_color()
    ));

    out.push_str("[Events]\n");
    out.push_str("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n");

    let safe_w = (out_w as f32 - style.margin_h as f32 * 2.0).max(160.0);
    let is_portrait = out_h > out_w;
    let eff_pos_mode = if style.editorial_profile == EditorialProfile::ClassicCinema {
        PositionMode::GlobalAligned
    } else {
        style.position_mode
    };
    let scale_x = out_w as f32 / src_w.max(1) as f32;
    let scale_y = out_h as f32 / src_h.max(1) as f32;

    for ev in events.iter().filter(|e| e.enabled) {
        let raw_display = ev.display_text().trim();
        if raw_display.is_empty() {
            continue;
        }
        let mapped_box = ev
            .bbox_px
            .map(|b| map_bbox_to_output(b, src_w, src_h, out_w, out_h, reframe));

        let eff_fs = style.effective_font_size(ev, out_w, out_h);
        // Under ShortFormMobile, let PT-BR breathe up to mobile safe width (~82%) before shrinking
        // or cramping into 3 narrow lines; under FaithfulMirror, stay closer to original bbox width.
        let wrap_target_w = match style.editorial_profile {
            EditorialProfile::ShortFormMobile => (out_w as f32 * 0.82).min(safe_w).max(180.0),
            EditorialProfile::ClassicCinema => safe_w,
            EditorialProfile::FaithfulMirror => {
                if let Some((x0, _, x1, _)) = mapped_box {
                    ((x1 - x0) * 1.18).clamp(safe_w * 0.48, safe_w)
                } else {
                    safe_w
                }
            }
        };
        let wrapped = wrap_text_balanced(raw_display, wrap_target_w, eff_fs);
        let start = format_ass_time(ev.start_ms);
        let end = format_ass_time(ev.end_ms.max(ev.start_ms + 100));
        let escaped_text = wrapped.replace('\n', "\\N");

        let mut tags = String::new();
        if (eff_fs - style.font_size).abs() >= 1.0 {
            tags.push_str(&format!("\\fs{:.1}", eff_fs));
        }
        if style.match_original_typography && style.editorial_profile != EditorialProfile::ClassicCinema {
            if let Some(fg) = ev.fg_color {
                tags.push_str(&format!("\\1c{}", fg.to_ass_bgr()));
            }
            if ev.bold_original == Some(true) && !style.bold {
                tags.push_str("\\b1");
            }
        }
        if style.ass_fx.fade_in_ms > 0 || style.ass_fx.fade_out_ms > 0 {
            tags.push_str(&format!(
                "\\fad({},{})",
                style.ass_fx.fade_in_ms, style.ass_fx.fade_out_ms
            ));
        }
        if style.ass_fx.subtle_pop {
            tags.push_str("\\fscx94\\fscy94\\t(0,110,\\fscx100\\fscy100)");
        }

        // Compute target center (cx, cy) including per-block manual offset & vertical safe-zone clamp
        let off_x = ev.offset_x_px as f32 * scale_x;
        let off_y = ev.offset_y_px as f32 * scale_y;
        let resolved_pos = if eff_pos_mode == PositionMode::FollowOriginalBBox {
            mapped_box.map(|(x0, y0, x1, y1)| {
                let mut cx = (x0 + x1) * 0.5 + off_x;
                let mut cy = (y0 + y1) * 0.5 + off_y;
                if style.editorial_profile == EditorialProfile::ShortFormMobile && is_portrait {
                    cx = cx.clamp(out_w as f32 * 0.12, out_w as f32 * 0.86);
                    cy = cy.clamp(out_h as f32 * 0.08, out_h as f32 * 0.85);
                } else {
                    cx = cx.clamp(
                        style.margin_h as f32,
                        (out_w as f32) - style.margin_h as f32,
                    );
                    cy = cy.clamp(
                        style.margin_v as f32,
                        (out_h as f32) - style.margin_v as f32,
                    );
                }
                (cx, cy)
            })
        } else {
            None
        };

        // Layer 0: ASS vector `\p1` backdrop box (global OR auto-detected on this block)
        let draw_backdrop = global_backdrop
            || (ev.has_box_bg && style.editorial_profile != EditorialProfile::ClassicCinema);
        if draw_backdrop {
            let mut bg_col = ev.box_bg_color.unwrap_or(style.backdrop_color);
            let extra_pad = if clean_method == CleanMethod::AssBackdrop {
                // Make backdrop opaque with generous margin so original hardsubs are 100% masked out
                bg_col.a = bg_col.a.max(250);
                6.0_f32
            } else if style.replace_original_box_bg && ev.has_box_bg {
                bg_col.a = bg_col.a.max(238);
                2.0_f32
            } else {
                0.0_f32
            };
            let pad_x = style.ass_fx.backdrop_padding_x + extra_pad;
            let pad_y = style.ass_fx.backdrop_padding_y + extra_pad;
            let max_line_chars = wrapped.lines().map(|l| l.chars().count()).max().unwrap_or(8);
            let line_count = wrapped.lines().count().max(1);
            let text_est_w = (max_line_chars as f32 * eff_fs * 0.54).clamp(90.0, safe_w);
            let text_est_h = line_count as f32 * eff_fs * 1.22;

            let (cx, cy, bw, bh) = if let Some((cx, cy)) = resolved_pos {
                if style.replace_original_box_bg && clean_method != CleanMethod::AssBackdrop {
                    // Fresh pill fitted cleanly to the PT-BR wrapped text dimensions!
                    let w = (text_est_w + pad_x * 2.0).min(out_w as f32 - 16.0);
                    let h = text_est_h + pad_y * 2.0;
                    (cx, cy, w, h)
                } else if let Some((x0, y0, x1, y1)) = mapped_box {
                    let w = (x1 - x0).max(text_est_w) + pad_x * 2.0;
                    let h = (y1 - y0).max(text_est_h) + pad_y * 2.0;
                    (cx, cy, w.min(out_w as f32 - 12.0), h)
                } else {
                    (cx, cy, text_est_w + pad_x * 2.0, text_est_h + pad_y * 2.0)
                }
            } else {
                let w = text_est_w + pad_x * 2.0;
                let h = text_est_h + pad_y * 2.0;
                let cy = match style.alignment {
                    7..=9 => style.margin_v as f32 + h * 0.5,
                    4..=6 => out_h as f32 * 0.5,
                    _ => out_h as f32 - style.margin_v as f32 - h * 0.5,
                };
                (out_w as f32 * 0.5 + off_x, cy + off_y, w, h)
            };

            let vec_path = ass_rounded_rect_path(bw, bh, style.ass_fx.backdrop_radius);
            let mut bg_tags = format!(
                "\\an5\\pos({:.1},{:.1})\\1c{}\\1a{}\\bord0\\shad0\\p1",
                cx,
                cy,
                bg_col.to_ass_bgr(),
                bg_col.to_ass_alpha_hex()
            );
            if style.ass_fx.fade_in_ms > 0 || style.ass_fx.fade_out_ms > 0 {
                bg_tags.push_str(&format!(
                    "\\fad({},{})",
                    style.ass_fx.fade_in_ms, style.ass_fx.fade_out_ms
                ));
            }
            out.push_str(&format!(
                "Dialogue: 0,{},{},Backdrop,,0,0,0,,{{{}}}{}{{\\p0}}\n",
                start, end, bg_tags, vec_path
            ));
        }

        // Layer 1: Subtitle text (honors explicit horizontal TextAlign: Left=\an4, Center/Justify=\an5, Right=\an6)
        let eff_align = ev.text_align.unwrap_or(style.text_align);
        if let Some((cx, cy)) = resolved_pos {
            let (an_code, px_pos) = if let Some((x0, _, x1, _)) = mapped_box {
                let min_x = style.margin_h as f32 * 0.5;
                let max_x = (out_w as f32) - min_x;
                match eff_align {
                    TextAlign::Left => (4u8, (x0 + off_x).clamp(min_x, max_x)),
                    TextAlign::Right => (6u8, (x1 + off_x).clamp(min_x, max_x)),
                    TextAlign::Center | TextAlign::Justify => (5u8, cx),
                }
            } else {
                (5u8, cx)
            };
            tags.push_str(&format!("\\an{}\\pos({:.1},{:.1})", an_code, px_pos, cy));
        } else {
            let band_base = if style.editorial_profile == EditorialProfile::ClassicCinema {
                2
            } else {
                style.alignment.clamp(1, 9)
            };
            let target_an = eff_align.ass_numpad_for_band(band_base);
            if target_an != default_style_an {
                tags.push_str(&format!("\\an{}", target_an));
            }
            if off_x.abs() > 0.5 || off_y.abs() > 0.5 {
                let cy = match band_base {
                    7..=9 => style.margin_v as f32 + eff_fs,
                    4..=6 => out_h as f32 * 0.5,
                    _ => out_h as f32 - style.margin_v as f32 - eff_fs,
                };
                let base_x = match eff_align {
                    TextAlign::Left => style.margin_h as f32,
                    TextAlign::Right => (out_w as f32) - style.margin_h as f32,
                    TextAlign::Center | TextAlign::Justify => out_w as f32 * 0.5,
                };
                tags.push_str(&format!(
                    "\\an{}\\pos({:.1},{:.1})",
                    target_an,
                    base_x + off_x,
                    cy + off_y
                ));
            }
        }

        if !style.ass_fx.global_raw_tags.trim().is_empty() {
            tags.push_str(style.ass_fx.global_raw_tags.trim());
        }
        if !ev.ass_override.trim().is_empty() {
            tags.push_str(ev.ass_override.trim());
        }

        let prefix = if tags.is_empty() {
            String::new()
        } else {
            format!("{{{}}}", tags)
        };
        out.push_str(&format!(
            "Dialogue: 1,{},{},Default,,0,0,0,,{}{}\n",
            start, end, prefix, escaped_text
        ));
    }

    out
}

pub fn save_ass_file(
    path: &Path,
    events: &[SubtitleEvent],
    src_w: u32,
    src_h: u32,
    style: &StyleConfig,
    reframe: &ReframeConfig,
    clean_method: CleanMethod,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let content = generate_ass_script(events, src_w, src_h, style, reframe, clean_method);
    std::fs::write(path, content)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_ass_with_vector_backdrop_and_fade() {
        let mut style = StyleConfig::default();
        style.ass_fx.vector_backdrop = true;
        style.ass_fx.fade_in_ms = 100;
        style.ass_fx.fade_out_ms = 80;
        let events = vec![SubtitleEvent {
            id: 1,
            start_ms: 1000,
            end_ms: 3500,
            raw_text: "Hello".into(),
            translated_text: "Olá, pessoal!".into(),
            confidence: 0.98,
            bbox_px: Some([200, 600, 1080, 670]),
            line_bboxes_px: vec![[200, 600, 1080, 670]],
            estimated_font_px: Some(36.0),
            fg_color: Some(crate::model::RgbaColor::new(255, 255, 255, 255)),
            bold_original: Some(true),
            has_box_bg: true,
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
        }];
        let ass = generate_ass_script(
            &events,
            1280,
            720,
            &style,
            &ReframeConfig::default(),
            CleanMethod::AssBackdrop,
        );
        assert!(ass.contains("PlayResX: 1280"));
        assert!(ass.contains("PlayResY: 720"));
        assert!(ass.contains("\\p1"));
        assert!(!ass_rounded_rect_path(200.0, 60.0, 10.0).contains('-'));
        assert!(ass.contains("\\fad(100,80)"));
        assert!(ass.contains("Olá, pessoal!"));
    }

    #[test]
    fn test_vertical_9x16_wrap_and_per_event_font() {
        let wrapped = wrap_text_for_width(
            "Acabei de criar um wrapper de IA incrível para o governo",
            640.0,
            32.0,
        );
        assert!(wrapped.contains('\n'), "Expected line wrap on narrow vertical frame");

        let style = StyleConfig::default();
        let events = vec![
            SubtitleEvent {
                id: 1,
                start_ms: 0,
                end_ms: 3000,
                raw_text: "19 year olds in 2025".into(),
                translated_text: "Jovens de 19 anos em 2025".into(),
                confidence: 0.97,
                bbox_px: Some([120, 500, 600, 590]),
                line_bboxes_px: vec![[120, 500, 600, 542], [240, 546, 480, 590]],
                estimated_font_px: Some(46.0),
                fg_color: Some(crate::model::RgbaColor::new(255, 255, 255, 255)),
                bold_original: Some(true),
                has_box_bg: true,
                box_bg_color: Some(crate::model::RgbaColor::new(10, 10, 12, 230)),
                block_label: "Centro".into(),
                enabled: true,
                font_scale: 1.0,
                offset_x_px: 0,
                offset_y_px: 0,
                text_align: None,
                ass_override: String::new(),
                motion_jitter_px: 0.0,
                pixel_instability: 0.0,
                filter_reason: None,
            },
            SubtitleEvent {
                id: 2,
                start_ms: 0,
                end_ms: 2000,
                raw_text: "Disabled watermark".into(),
                translated_text: "Ignorado".into(),
                confidence: 0.5,
                bbox_px: None,
                line_bboxes_px: Vec::new(),
                estimated_font_px: None,
                fg_color: None,
                bold_original: None,
                has_box_bg: false,
                box_bg_color: None,
                block_label: "Topo".into(),
                enabled: false,
                font_scale: 1.0,
                offset_x_px: 0,
                offset_y_px: 0,
                text_align: None,
                ass_override: String::new(),
                motion_jitter_px: 0.0,
                pixel_instability: 0.0,
                filter_reason: None,
            },
        ];
        let ass = generate_ass_script(
            &events,
            720,
            1280,
            &style,
            &ReframeConfig::default(),
            CleanMethod::TemporalLama,
        );
        assert!(ass.contains("\\fs"));
        assert!(ass.contains("\\p1"));
        assert!(!ass.contains("Ignorado"), "Disabled event must not be emitted");
    }

    #[test]
    fn test_escape_ffmpeg_path() {
        let p = Path::new("/tmp/a'b:c[1]/sub.ass");
        assert_eq!(escape_ffmpeg_filter_path(p), "/tmp/a\\'b\\:c\\[1\\]/sub.ass");
    }

    #[test]
    fn test_balanced_wrap_avoids_orphan_words() {
        let wrapped = wrap_text_balanced(
            "Uau! Acabei de criar um wrapper do ChatGPT.",
            360.0,
            24.0,
        );
        let lines: Vec<&str> = wrapped.lines().collect();
        assert_eq!(lines.len(), 2, "Expected 2 balanced lines, got: {:?}", lines);
        assert!(
            lines[1].split_whitespace().count() >= 2,
            "Last line should not be a 1-word orphan: {:?}",
            lines
        );

        // Must preserve explicit LLM line breaks when each line fits
        let explicit = wrap_text_balanced("Aos 19 anos em\n2025", 360.0, 34.0);
        assert_eq!(explicit, "Aos 19 anos em\n2025");
    }

    #[test]
    fn test_short_form_editorial_floor_and_safe_zone() {
        let mut style = StyleConfig::default();
        style.editorial_profile = EditorialProfile::ShortFormMobile;
        let tiny_ev = SubtitleEvent {
            id: 1,
            start_ms: 0,
            end_ms: 2000,
            raw_text: "tiny".into(),
            translated_text: "Texto pequeno".into(),
            confidence: 0.99,
            bbox_px: Some([20, 810, 460, 845]),
            line_bboxes_px: vec![[20, 810, 460, 845]],
            estimated_font_px: Some(14.0),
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
        };
        let eff = style.effective_font_size(&tiny_ev, 480, 854);
        assert!(eff >= 27.0, "Mobile readability floor expected >= 27px, got {}", eff);
        let ass = generate_ass_script(
            &[tiny_ev],
            480,
            854,
            &style,
            &ReframeConfig::default(),
            CleanMethod::MiganTight,
        );
        // Vertical cy=827.5 should be clamped inside safe zone (<= 854 * 0.85 = 725.9)
        assert!(ass.contains("\\pos(240.0,725.9)"), "Expected safe-zone Y clamp in ASS: {}", ass);
    }

    #[test]
    fn test_text_alignment_left_center_right_in_ass() {
        let mut style = StyleConfig::default();
        let make_ev = |id: usize, align: Option<TextAlign>| SubtitleEvent {
            id,
            start_ms: 0,
            end_ms: 2000,
            raw_text: "Hello".into(),
            translated_text: "Olá mundo".into(),
            confidence: 0.99,
            bbox_px: Some([60, 400, 420, 460]),
            line_bboxes_px: vec![[60, 400, 420, 460]],
            estimated_font_px: Some(32.0),
            fg_color: None,
            bold_original: None,
            has_box_bg: false,
            box_bg_color: None,
            block_label: "Centro".into(),
            enabled: true,
            font_scale: 1.0,
            offset_x_px: 0,
            offset_y_px: 0,
            text_align: align,
            ass_override: String::new(),
            motion_jitter_px: 0.0,
            pixel_instability: 0.0,
            filter_reason: None,
        };
        style.text_align = TextAlign::Center;
        let ass = generate_ass_script(
            &[
                make_ev(1, Some(TextAlign::Left)),
                make_ev(2, None),
                make_ev(3, Some(TextAlign::Right)),
            ],
            480,
            854,
            &style,
            &ReframeConfig::default(),
            CleanMethod::MiganTight,
        );
        assert!(ass.contains("\\an4\\pos(60.0,"), "Expected left anchor \\an4 in ASS: {}", ass);
        assert!(ass.contains("\\an5\\pos(240.0,"), "Expected center anchor \\an5 in ASS: {}", ass);
        assert!(ass.contains("\\an6\\pos(420.0,"), "Expected right anchor \\an6 in ASS: {}", ass);
    }
}
