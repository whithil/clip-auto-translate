use crate::ass::{fit_font_and_wrap, progressive_visible_cutoff_bytes};
use crate::model::{
    AspectPreset, CleanMethod, EditorialProfile, PositionMode, ReframeConfig, RgbaColor, RoiBox,
    RoiKind, StyleConfig, SubtitleEvent, TextAlign,
};
use cosmic_text::{
    fontdb, Align, Attrs, Buffer, Family, FontSystem, Metrics, Shaping, SwashCache, Weight,
};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use tiny_skia::{Color, FillRule, Paint, PathBuilder, Pixmap, Rect, Stroke, StrokeDash, Transform};

static LIBASS_SCALE_CACHE: OnceLock<Mutex<HashMap<String, f32>>> = OnceLock::new();

/// Parse TrueType/OpenType/TTC `head` + `OS/2` (`usWinAscent + usWinDescent`) or `hhea` tables
/// to compute the exact ratio `libass` divides `Fontsize` by (`(usWinAscent + usWinDescent) / unitsPerEm`).
/// Multiplying a visual EM pixel size by this factor makes `libass` render 1:1 with `cosmic-text`
/// and original video cap heights across all font families (e.g. `Noto Sans` ≈ 1.519, `DejaVu Sans` ≈ 1.164).
pub fn parse_ttf_libass_ratio(data: &[u8], face_index: u32) -> Option<f32> {
    if data.len() < 12 {
        return None;
    }
    let off0: usize = if &data[0..4] == b"ttcf" {
        if data.len() < 16 {
            return None;
        }
        let num_fonts = u32::from_be_bytes([data[8], data[9], data[10], data[11]]) as usize;
        if num_fonts == 0 {
            return None;
        }
        let idx = (face_index as usize).min(num_fonts - 1);
        let rec = 12 + idx * 4;
        if data.len() < rec + 4 {
            return None;
        }
        u32::from_be_bytes([data[rec], data[rec + 1], data[rec + 2], data[rec + 3]]) as usize
    } else {
        0
    };

    if data.len() < off0 + 12 {
        return None;
    }
    let num_tables = u16::from_be_bytes([data[off0 + 4], data[off0 + 5]]) as usize;
    let mut head_tbl: Option<(usize, usize)> = None;
    let mut os2_tbl: Option<(usize, usize)> = None;
    let mut hhea_tbl: Option<(usize, usize)> = None;

    for i in 0..num_tables {
        let rec = off0 + 12 + i * 16;
        if data.len() < rec + 16 {
            break;
        }
        let tag = &data[rec..rec + 4];
        let offset =
            u32::from_be_bytes([data[rec + 8], data[rec + 9], data[rec + 10], data[rec + 11]])
                as usize;
        let length =
            u32::from_be_bytes([data[rec + 12], data[rec + 13], data[rec + 14], data[rec + 15]])
                as usize;
        if offset.checked_add(length).map(|end| end <= data.len()).unwrap_or(false) {
            match tag {
                b"head" => head_tbl = Some((offset, length)),
                b"OS/2" => os2_tbl = Some((offset, length)),
                b"hhea" => hhea_tbl = Some((offset, length)),
                _ => {}
            }
        }
    }

    let (head_off, head_len) = head_tbl?;
    if head_len < 20 {
        return None;
    }
    let upm = u16::from_be_bytes([data[head_off + 18], data[head_off + 19]]) as f32;
    if upm < 16.0 {
        return None;
    }

    if let Some((os2_off, os2_len)) = os2_tbl {
        if os2_len >= 78 {
            let win_asc = u16::from_be_bytes([data[os2_off + 74], data[os2_off + 75]]) as f32;
            let win_desc = u16::from_be_bytes([data[os2_off + 76], data[os2_off + 77]]) as f32;
            let win_sum = win_asc + win_desc;
            if win_sum > 0.0 {
                return Some((win_sum / upm).clamp(1.0, 2.2));
            }
        }
    }

    if let Some((hhea_off, hhea_len)) = hhea_tbl {
        if hhea_len >= 8 {
            let asc = i16::from_be_bytes([data[hhea_off + 4], data[hhea_off + 5]]) as i32;
            let desc = i16::from_be_bytes([data[hhea_off + 6], data[hhea_off + 7]]) as i32;
            let h_sum = (asc - desc) as f32;
            if h_sum > 0.0 {
                return Some((h_sum / upm).clamp(1.0, 2.2));
            }
        }
    }

    None
}

/// Return the cached `libass` `Fontsize` compensation multiplier for `font_family`.
pub fn libass_font_scale_factor(font_family: &str) -> f32 {
    let key = font_family.trim().to_string();
    let cache = LIBASS_SCALE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(&cached) = guard.get(&key) {
            return cached;
        }
    }

    let computed = {
        let fs = FontSystem::new();
        let db = fs.db();
        let query = fontdb::Query {
            families: &[fontdb::Family::Name(&key), fontdb::Family::SansSerif],
            weight: fontdb::Weight::NORMAL,
            ..Default::default()
        };
        db.query(&query)
            .and_then(|id| db.with_face_data(id, |data, face_index| parse_ttf_libass_ratio(data, face_index)).flatten())
    }
    .unwrap_or_else(|| {
        let lower = key.to_ascii_lowercase();
        if lower.contains("noto") || lower.contains("inter") || lower.contains("ubuntu") {
            1.52
        } else {
            1.20
        }
    });

    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, computed);
    }
    computed
}

/// Discover installed system font families (sorted, deduplicated) using `cosmic-text`.
pub fn list_system_fonts() -> Vec<String> {
    let font_system = FontSystem::new();
    let mut names: Vec<String> = font_system
        .db()
        .faces()
        .filter_map(|f| f.families.first().map(|(name, _)| name.clone()))
        .collect();
    names.sort();
    names.dedup();
    if names.is_empty() {
        names.push("Noto Sans".into());
        names.push("DejaVu Sans".into());
    }
    names
}

/// Convert a straight RGBA8 buffer into GPUI `0.3.0` `RenderImage` BGRA8 byte order.
pub fn rgba_to_gpui_bgra(rgba: &[u8]) -> Vec<u8> {
    let mut out = rgba.to_vec();
    for px in out.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
    out
}

pub struct PreviewOverlayOptions<'a> {
    pub src_w: u32,
    pub src_h: u32,
    pub timestamp_ms: u64,
    pub events: &'a [SubtitleEvent],
    pub style: &'a StyleConfig,
    pub reframe: &'a ReframeConfig,
    pub clean_method: CleanMethod,
    pub rois: &'a [RoiBox],
    pub drag_roi: Option<RoiBox>,
    pub show_bboxes: bool,
    pub selected_event_idx: Option<usize>,
    /// Only render subtitle overlays when true (disabled in Scenes 1 & 2 so original video stays clean!).
    pub show_subtitles_overlay: bool,
    pub is_ass_baked: bool,
}

/// Composite interactive studio overlays (subtitles when not already baked by libass,
/// bbox rectangles, ROI boxes, and reframe guides) on top of a decoded RGBA8 video frame,
/// returning BGRA8 bytes ready for `gpui::RenderImage`.
pub fn composite_preview_bgra(
    base_rgba: &[u8],
    frame_w: u32,
    frame_h: u32,
    opts: &PreviewOverlayOptions<'_>,
    font_system: &mut FontSystem,
    swash_cache: &mut SwashCache,
) -> Vec<u8> {
    let expected = (frame_w as usize) * (frame_h as usize) * 4;
    if base_rgba.len() < expected {
        return vec![0u8; expected];
    }

    let mut rgba = base_rgba[..expected].to_vec();
    let mut pixmap = match Pixmap::new(frame_w, frame_h) {
        Some(p) => p,
        None => return rgba_to_gpui_bgra(&rgba),
    };

    let sx = frame_w as f32 / opts.src_w.max(1) as f32;
    let sy = frame_h as f32 / opts.src_h.max(1) as f32;

    // 1. Reframe aspect guide (when not Original)
    if opts.reframe.aspect != AspectPreset::Original {
        let (ow, oh) = opts.reframe.output_dimensions(opts.src_w, opts.src_h);
        let target_ar = ow as f32 / oh.max(1) as f32;
        let frame_ar = frame_w as f32 / frame_h.max(1) as f32;
        let (gw, gh) = if target_ar < frame_ar {
            (frame_h as f32 * target_ar, frame_h as f32)
        } else {
            (frame_w as f32, frame_w as f32 / target_ar)
        };
        let gx = ((frame_w as f32 - gw) * 0.5 + opts.reframe.pan_x * (frame_w as f32 - gw) * 0.5)
            .clamp(0.0, (frame_w as f32 - gw).max(0.0));
        let gy = ((frame_h as f32 - gh) * 0.5 + opts.reframe.pan_y * (frame_h as f32 - gh) * 0.5)
            .clamp(0.0, (frame_h as f32 - gh).max(0.0));

        // Dim outside crop region
        let mut dim = Paint::default();
        dim.set_color(Color::from_rgba8(6, 8, 12, 145));
        if gx > 1.0 {
            if let Some(r) = Rect::from_xywh(0.0, 0.0, gx, frame_h as f32) {
                pixmap.fill_rect(r, &dim, Transform::identity(), None);
            }
        }
        if gx + gw < frame_w as f32 - 1.0 {
            if let Some(r) = Rect::from_xywh(gx + gw, 0.0, frame_w as f32 - (gx + gw), frame_h as f32) {
                pixmap.fill_rect(r, &dim, Transform::identity(), None);
            }
        }
        if gy > 1.0 {
            if let Some(r) = Rect::from_xywh(gx, 0.0, gw, gy) {
                pixmap.fill_rect(r, &dim, Transform::identity(), None);
            }
        }
        if gy + gh < frame_h as f32 - 1.0 {
            if let Some(r) = Rect::from_xywh(gx, gy + gh, gw, frame_h as f32 - (gy + gh)) {
                pixmap.fill_rect(r, &dim, Transform::identity(), None);
            }
        }
        stroke_rect(&mut pixmap, gx, gy, gw, gh, RgbaColor::new(79, 163, 255, 220), 2.0);
    }

    // 2. Interactive fast subtitle preview (skipped in Scenes 1/2 or when libass already baked 1:1 subtitles)
    if opts.show_subtitles_overlay && !opts.is_ass_baked {
        let active_events: Vec<&SubtitleEvent> = opts
            .events
            .iter()
            .filter(|e| {
                e.enabled
                    && opts.timestamp_ms >= e.start_ms
                    && (opts.timestamp_ms < e.end_ms || e.start_ms == e.end_ms)
            })
            .collect();

        let global_backdrop =
            opts.style.ass_fx.vector_backdrop || opts.clean_method == CleanMethod::AssBackdrop;
        let eff_pos_mode = if opts.style.editorial_profile == EditorialProfile::ClassicCinema {
            PositionMode::GlobalAligned
        } else {
            opts.style.position_mode
        };

        for ev in &active_events {
            let text_raw = ev.display_text().trim();
            if text_raw.is_empty() {
                continue;
            }
            let eff_fs = opts.style.effective_font_size(ev, opts.src_w, opts.src_h);
            let safe_src_w = (opts.src_w as f32 - opts.style.margin_h as f32 * 2.0).max(160.0);
            let is_landscape = opts.src_w >= opts.src_h;
            let wrap_src_w = match opts.style.editorial_profile {
                EditorialProfile::ShortFormMobile => {
                    let base_w = (opts.src_w as f32 * 0.82).min(safe_src_w).max(180.0);
                    if is_landscape {
                        if let Some([x0, _, x1, _]) = ev.bbox_px {
                            ((x1 - x0) as f32).max(base_w).min(safe_src_w).max(180.0)
                        } else {
                            base_w
                        }
                    } else {
                        base_w
                    }
                }
                EditorialProfile::ClassicCinema => safe_src_w,
                EditorialProfile::FaithfulMirror => {
                    if let Some([x0, _, x1, _]) = ev.bbox_px {
                        ((x1 - x0) as f32 * 1.18).clamp(safe_src_w * 0.48, safe_src_w)
                    } else {
                        safe_src_w
                    }
                }
            };
            let (text, eff_fs) = fit_font_and_wrap(text_raw, wrap_src_w, eff_fs);
            let visible_cutoff = if ev.reveal_steps.len() >= 2 {
                progressive_visible_cutoff_bytes(&text, &ev.reveal_steps, opts.timestamp_ms)
            } else {
                None
            };
            // `eff_fs` is calibrated in visual EM pixels, matching `libass` 1:1 via `libass_font_scale_factor`!
            let scaled_font = (eff_fs * sy).clamp(11.0, 220.0);
            let metrics = Metrics::new(scaled_font, scaled_font * 1.22);
            let mut buffer = Buffer::new(font_system, metrics);
            buffer.set_size(Some((wrap_src_w * sx).max(80.0)), Some(frame_h as f32 * 0.55));

            let mut attrs = Attrs::new().family(Family::Name(&opts.style.font_family));
            if opts.style.bold
                || (opts.style.match_original_typography
                    && opts.style.editorial_profile != EditorialProfile::ClassicCinema
                    && ev.bold_original == Some(true))
            {
                attrs = attrs.weight(Weight::BOLD);
            }
            let eff_align = ev.text_align.unwrap_or(opts.style.text_align);
            let cosmic_align = match eff_align {
                TextAlign::Left => Align::Left,
                TextAlign::Center => Align::Center,
                TextAlign::Right => Align::Right,
                TextAlign::Justify => Align::Justified,
            };
            buffer.set_text(&text, &attrs, Shaping::Advanced, Some(cosmic_align));
            buffer.shape_until_scroll(font_system, false);

            let mut text_w = 0.0_f32;
            let mut text_h = 0.0_f32;
            for run in buffer.layout_runs() {
                text_w = text_w.max(run.line_w);
                text_h = text_h.max(run.line_top + run.line_height);
            }
            if text_w < 1.0 {
                continue;
            }
            let buf_w = (wrap_src_w * sx).max(80.0);

            let off_x = ev.offset_x_px as f32 * sx;
            let off_y = ev.offset_y_px as f32 * sy;
            let (mut cx, mut cy) = if eff_pos_mode == PositionMode::FollowOriginalBBox {
                if let Some([x0, y0, x1, y1]) = ev.bbox_px {
                    (((x0 + x1) as f32 * 0.5) * sx + off_x, ((y0 + y1) as f32 * 0.5) * sy + off_y)
                } else {
                    let (dx, dy) = default_aligned_center(frame_w as f32, frame_h as f32, text_h, opts.style, sy);
                    (dx + off_x, dy + off_y)
                }
            } else {
                let (dx, dy) = default_aligned_center(frame_w as f32, frame_h as f32, text_h, opts.style, sy);
                (dx + off_x, dy + off_y)
            };
            if opts.style.editorial_profile == EditorialProfile::ShortFormMobile && opts.src_h > opts.src_w {
                cx = cx.clamp(frame_w as f32 * 0.12, frame_w as f32 * 0.86);
                cy = cy.clamp(frame_h as f32 * 0.08, frame_h as f32 * 0.85);
            }

            if global_backdrop
                || (ev.has_box_bg && opts.style.editorial_profile != EditorialProfile::ClassicCinema)
            {
                let bg_col = ev.box_bg_color.unwrap_or(opts.style.backdrop_color);
                let pad_x = opts.style.ass_fx.backdrop_padding_x * sx;
                let pad_y = opts.style.ass_fx.backdrop_padding_y * sy;
                let (bx, by, bw, bh) = if opts.style.replace_original_box_bg
                    && opts.clean_method != CleanMethod::AssBackdrop
                {
                    let w = (text_w + pad_x * 2.0).min(frame_w as f32 - 8.0);
                    let h = text_h + pad_y * 2.0;
                    (cx - w * 0.5, cy - h * 0.5, w, h)
                } else if let Some([x0, y0, x1, y1]) = ev.bbox_px {
                    let w = ((x1 - x0) as f32 * sx).max(text_w) + pad_x * 2.0;
                    let h = ((y1 - y0) as f32 * sy).max(text_h) + pad_y * 2.0;
                    (cx - w * 0.5, cy - h * 0.5, w, h)
                } else {
                    let w = text_w + pad_x * 2.0;
                    let h = text_h + pad_y * 2.0;
                    (cx - w * 0.5, cy - h * 0.5, w, h)
                };
                fill_rounded_rect(
                    &mut pixmap,
                    bx,
                    by,
                    bw,
                    bh,
                    opts.style.ass_fx.backdrop_radius * sy,
                    bg_col,
                );
            }

            let origin_x = match eff_align {
                TextAlign::Left => {
                    let anchor_l = if eff_pos_mode == PositionMode::FollowOriginalBBox {
                        ev.bbox_px
                            .map(|b| b[0] as f32 * sx + off_x)
                            .unwrap_or(opts.style.margin_h as f32 * sx + off_x)
                    } else {
                        opts.style.margin_h as f32 * sx + off_x
                    };
                    anchor_l.clamp(4.0, (frame_w as f32 - text_w - 4.0).max(4.0))
                }
                TextAlign::Right => {
                    let anchor_r = if eff_pos_mode == PositionMode::FollowOriginalBBox {
                        ev.bbox_px
                            .map(|b| b[2] as f32 * sx + off_x)
                            .unwrap_or(frame_w as f32 - opts.style.margin_h as f32 * sx + off_x)
                    } else {
                        frame_w as f32 - opts.style.margin_h as f32 * sx + off_x
                    };
                    (anchor_r - buf_w).clamp(4.0 - (buf_w - text_w).max(0.0), (frame_w as f32 - buf_w - 4.0).max(4.0 - (buf_w - text_w).max(0.0)))
                }
                TextAlign::Center | TextAlign::Justify => {
                    (cx - buf_w * 0.5).clamp(4.0 - (buf_w - text_w) * 0.5, frame_w as f32 - 4.0)
                }
            };
            let origin_y = (cy - text_h * 0.5).clamp(4.0, (frame_h as f32 - text_h - 4.0).max(4.0));

            // Shadow + simple 4-way outline + primary fill
            let sh = (opts.style.shadow_depth * sy).round() as i32;
            if sh > 0 {
                draw_buffer_glyphs_clipped(
                    &mut pixmap,
                    font_system,
                    swash_cache,
                    &buffer,
                    origin_x + sh as f32,
                    origin_y + sh as f32,
                    opts.style.shadow_color,
                    visible_cutoff,
                );
            }
            let ow = (opts.style.outline_width * sy).round().clamp(0.0, 4.0) as i32;
            if ow > 0 {
                for &(dx, dy) in &[(-ow, 0), (ow, 0), (0, -ow), (0, ow), (-ow, -ow), (ow, ow)] {
                    draw_buffer_glyphs_clipped(
                        &mut pixmap,
                        font_system,
                        swash_cache,
                        &buffer,
                        origin_x + dx as f32,
                        origin_y + dy as f32,
                        opts.style.outline_color,
                        visible_cutoff,
                    );
                }
            }
            let primary_col = if opts.style.match_original_typography {
                ev.fg_color.unwrap_or(opts.style.primary_color)
            } else {
                opts.style.primary_color
            };
            draw_buffer_glyphs_clipped(
                &mut pixmap,
                font_system,
                swash_cache,
                &buffer,
                origin_x,
                origin_y,
                primary_col,
                visible_cutoff,
            );
        }
    }

    // 3. Optional OCR bounding box overlays (cyan = enabled, amber = selected, dim gray + X = disabled)
    if opts.show_bboxes {
        for (idx, ev) in opts
            .events
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                opts.timestamp_ms >= e.start_ms
                    && (opts.timestamp_ms < e.end_ms || e.start_ms == e.end_ms)
            })
        {
            if let Some([x0, y0, x1, y1]) = ev.bbox_px {
                let off_x = if opts.show_subtitles_overlay {
                    ev.offset_x_px as f32 * sx
                } else {
                    0.0
                };
                let off_y = if opts.show_subtitles_overlay {
                    ev.offset_y_px as f32 * sy
                } else {
                    0.0
                };
                let rx = x0 as f32 * sx + off_x;
                let ry = y0 as f32 * sy + off_y;
                let rw = (x1 - x0) as f32 * sx;
                let rh = (y1 - y0) as f32 * sy;
                let is_sel = opts.selected_event_idx == Some(idx);
                let (col, stroke_w) = if !ev.enabled {
                    (RgbaColor::new(130, 140, 155, 155), 1.5)
                } else if is_sel {
                    (RgbaColor::new(245, 213, 101, 245), 2.6)
                } else {
                    (RgbaColor::new(79, 163, 255, 225), 2.0)
                };
                stroke_rect(&mut pixmap, rx, ry, rw, rh, col, stroke_w);
                if !ev.enabled {
                    stroke_line(&mut pixmap, rx, ry, rx + rw, ry + rh, col, 1.4);
                    stroke_line(&mut pixmap, rx + rw, ry, rx, ry + rh, col, 1.4);
                }
            }
        }
    }

    // 3b. Labeled 9:16 mobile Safe-Zone guide (UI Studio preview only, never exported)
    if opts.show_subtitles_overlay
        && opts.style.show_safe_zone_guide
        && opts.style.editorial_profile == EditorialProfile::ShortFormMobile
        && opts.src_h > opts.src_w
    {
        let bottom_y = frame_h as f32 * 0.85;
        let right_x = frame_w as f32 * 0.87;
        let right_top_y = frame_h as f32 * 0.42;
        let guide_col = RgbaColor::new(240, 148, 66, 220);

        let mut chrome_tint = Paint::default();
        chrome_tint.set_color(Color::from_rgba8(240, 148, 66, 18));
        if let Some(r) = Rect::from_xywh(0.0, bottom_y, frame_w as f32, frame_h as f32 - bottom_y) {
            pixmap.fill_rect(r, &chrome_tint, Transform::identity(), None);
        }
        if let Some(r) = Rect::from_xywh(
            right_x,
            right_top_y,
            frame_w as f32 - right_x,
            bottom_y - right_top_y,
        ) {
            pixmap.fill_rect(r, &chrome_tint, Transform::identity(), None);
        }

        // Crisp dashed guide lines (universally read as non-exported margin guides)
        stroke_dashed_line(
            &mut pixmap,
            0.0,
            bottom_y,
            frame_w as f32,
            bottom_y,
            guide_col,
            1.4,
            6.0,
            4.0,
        );
        stroke_dashed_line(
            &mut pixmap,
            right_x,
            right_top_y,
            frame_w as f32,
            right_top_y,
            guide_col,
            1.4,
            6.0,
            4.0,
        );
        stroke_dashed_line(
            &mut pixmap,
            right_x,
            right_top_y,
            right_x,
            bottom_y,
            guide_col,
            1.4,
            6.0,
            4.0,
        );

        let bottom_font = (frame_w as f32 * 0.030).clamp(9.0, 12.0);
        draw_guide_label(
            &mut pixmap,
            font_system,
            swash_cache,
            "GUIA SAFE-ZONE 9:16 · UI REELS/TIKTOK",
            8.0,
            bottom_y + 5.0,
            (frame_w as f32 - 16.0).max(40.0),
            bottom_font,
            guide_col,
        );

        let right_font = (frame_w as f32 * 0.025).clamp(8.0, 10.5);
        draw_guide_label(
            &mut pixmap,
            font_system,
            swash_cache,
            "UI\nÍCONES",
            right_x + 3.0,
            right_top_y + 5.0,
            (frame_w as f32 - right_x - 4.0).max(20.0),
            right_font,
            guide_col,
        );
    }

    // 4. Interactive ROI boxes (Include = green, Exclude = red)
    for roi in opts.rois.iter().chain(opts.drag_roi.iter()) {
        let x = roi.x0 * frame_w as f32;
        let y = roi.y0 * frame_h as f32;
        let w = (roi.x1 - roi.x0) * frame_w as f32;
        let h = (roi.y1 - roi.y0) * frame_h as f32;
        let (fill_col, border_col) = match roi.kind {
            RoiKind::Include => (
                RgbaColor::new(63, 185, 80, 45),
                RgbaColor::new(63, 185, 80, 230),
            ),
            RoiKind::Exclude => (
                RgbaColor::new(229, 83, 75, 50),
                RgbaColor::new(229, 83, 75, 230),
            ),
        };
        if let Some(r) = Rect::from_xywh(x, y, w.max(2.0), h.max(2.0)) {
            let mut p = Paint::default();
            p.set_color(Color::from_rgba8(fill_col.r, fill_col.g, fill_col.b, fill_col.a));
            pixmap.fill_rect(r, &p, Transform::identity(), None);
        }
        stroke_rect(&mut pixmap, x, y, w.max(2.0), h.max(2.0), border_col, 2.0);
    }

    // Alpha-over premultiplied pixmap onto straight RGBA base frame
    let overlay = pixmap.data();
    for (dst, src) in rgba.chunks_exact_mut(4).zip(overlay.chunks_exact(4)) {
        let sa = src[3] as u32;
        if sa == 0 {
            continue;
        }
        let inv = 255 - sa;
        // src is premultiplied in tiny-skia
        dst[0] = (src[0] as u32 + (dst[0] as u32 * inv) / 255).min(255) as u8;
        dst[1] = (src[1] as u32 + (dst[1] as u32 * inv) / 255).min(255) as u8;
        dst[2] = (src[2] as u32 + (dst[2] as u32 * inv) / 255).min(255) as u8;
        dst[3] = 255;
    }

    rgba_to_gpui_bgra(&rgba)
}

fn default_aligned_center(
    fw: f32,
    fh: f32,
    text_h: f32,
    style: &StyleConfig,
    sy: f32,
) -> (f32, f32) {
    let mv = style.margin_v as f32 * sy;
    let cy = match style.alignment {
        7..=9 => mv + text_h * 0.5,
        4..=6 => fh * 0.5,
        _ => fh - mv - text_h * 0.5,
    };
    (fw * 0.5, cy)
}

fn stroke_line(
    pixmap: &mut Pixmap,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: RgbaColor,
    width: f32,
) {
    let mut pb = PathBuilder::new();
    pb.move_to(x0, y0);
    pb.line_to(x1, y1);
    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color(Color::from_rgba8(color.r, color.g, color.b, color.a));
        paint.anti_alias = true;
        let stroke = Stroke {
            width,
            ..Default::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn stroke_dashed_line(
    pixmap: &mut Pixmap,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: RgbaColor,
    width: f32,
    dash: f32,
    gap: f32,
) {
    let mut pb = PathBuilder::new();
    pb.move_to(x0, y0);
    pb.line_to(x1, y1);
    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color(Color::from_rgba8(color.r, color.g, color.b, color.a));
        paint.anti_alias = true;
        let stroke = Stroke {
            width,
            dash: StrokeDash::new(vec![dash, gap], 0.0),
            ..Default::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn draw_guide_label(
    pixmap: &mut Pixmap,
    font_system: &mut FontSystem,
    swash_cache: &mut SwashCache,
    text: &str,
    x: f32,
    y: f32,
    max_w: f32,
    font_px: f32,
    color: RgbaColor,
) {
    let metrics = Metrics::new(font_px, font_px * 1.2);
    let mut buffer = Buffer::new(font_system, metrics);
    buffer.set_size(Some(max_w), None);
    let attrs = Attrs::new()
        .family(Family::SansSerif)
        .weight(Weight::BOLD);
    buffer.set_text(text, &attrs, Shaping::Advanced, Some(Align::Left));
    buffer.shape_until_scroll(font_system, false);

    let outline = RgbaColor::new(10, 12, 16, 220);
    for &(dx, dy) in &[(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
        draw_buffer_glyphs(
            pixmap,
            font_system,
            swash_cache,
            &buffer,
            x + dx,
            y + dy,
            outline,
        );
    }
    draw_buffer_glyphs(pixmap, font_system, swash_cache, &buffer, x, y, color);
}

fn stroke_rect(pixmap: &mut Pixmap, x: f32, y: f32, w: f32, h: f32, color: RgbaColor, width: f32) {
    let mut pb = PathBuilder::new();
    pb.move_to(x, y);
    pb.line_to(x + w, y);
    pb.line_to(x + w, y + h);
    pb.line_to(x, y + h);
    pb.close();
    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color(Color::from_rgba8(color.r, color.g, color.b, color.a));
        paint.anti_alias = true;
        let stroke = Stroke {
            width,
            ..Default::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn fill_rounded_rect(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    color: RgbaColor,
) {
    let r = radius.clamp(0.0, (w * 0.5).min(h * 0.5));
    let mut pb = PathBuilder::new();
    if r < 1.0 {
        if let Some(rect) = Rect::from_xywh(x, y, w.max(1.0), h.max(1.0)) {
            pb.push_rect(rect);
        }
    } else {
        let k = r * 0.55228475;
        pb.move_to(x + r, y);
        pb.line_to(x + w - r, y);
        pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
        pb.line_to(x + w, y + h - r);
        pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
        pb.line_to(x + r, y + h);
        pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
        pb.line_to(x, y + r);
        pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
        pb.close();
    }
    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color(Color::from_rgba8(color.r, color.g, color.b, color.a));
        paint.anti_alias = true;
        pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
    }
}

fn draw_buffer_glyphs(
    pixmap: &mut Pixmap,
    font_system: &mut FontSystem,
    swash_cache: &mut SwashCache,
    buffer: &Buffer,
    ox: f32,
    oy: f32,
    color: RgbaColor,
) {
    draw_buffer_glyphs_clipped(pixmap, font_system, swash_cache, buffer, ox, oy, color, None);
}

fn draw_buffer_glyphs_clipped(
    pixmap: &mut Pixmap,
    font_system: &mut FontSystem,
    swash_cache: &mut SwashCache,
    buffer: &Buffer,
    ox: f32,
    oy: f32,
    color: RgbaColor,
    max_visible_bytes: Option<usize>,
) {
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let data = pixmap.data_mut();

    // Compute starting byte offset of each logical line in `buffer.lines` for progressive clipping
    let line_offsets: Vec<usize> = if max_visible_bytes.is_some() {
        let mut acc = 0usize;
        buffer
            .lines
            .iter()
            .map(|line| {
                let start = acc;
                acc += line.text().len() + 1; // +1 for '\n' separator
                start
            })
            .collect()
    } else {
        Vec::new()
    };

    for run in buffer.layout_runs() {
        let line_base = line_offsets.get(run.line_i).copied().unwrap_or(0);
        for glyph in run.glyphs.iter() {
            if let Some(cutoff) = max_visible_bytes {
                if line_base + glyph.start >= cutoff {
                    continue;
                }
            }
            let physical = glyph.physical((ox, oy + run.line_y), 1.0);
            let Some(img) = swash_cache.get_image(font_system, physical.cache_key) else {
                continue;
            };
            let gx = physical.x + img.placement.left;
            let gy = physical.y - img.placement.top;
            let gw = img.placement.width as i32;
            let gh = img.placement.height as i32;
            if gw <= 0 || gh <= 0 {
                continue;
            }
            for row in 0..gh {
                let py = gy + row;
                if py < 0 || py >= ph {
                    continue;
                }
                for col in 0..gw {
                    let px = gx + col;
                    if px < 0 || px >= pw {
                        continue;
                    }
                    let mask_a = match img.content {
                        cosmic_text::SwashContent::Mask => {
                            img.data[(row * gw + col) as usize] as u32
                        }
                        cosmic_text::SwashContent::Color => {
                            img.data[((row * gw + col) * 4 + 3) as usize] as u32
                        }
                        cosmic_text::SwashContent::SubpixelMask => {
                            img.data[((row * gw + col) * 3) as usize] as u32
                        }
                    };
                    let sa = (mask_a * color.a as u32) / 255;
                    if sa == 0 {
                        continue;
                    }
                    let idx = ((py * pw + px) * 4) as usize;
                    let inv = 255 - sa;
                    let sr = (color.r as u32 * sa) / 255;
                    let sg = (color.g as u32 * sa) / 255;
                    let sb = (color.b as u32 * sa) / 255;
                    data[idx] = (sr + (data[idx] as u32 * inv) / 255).min(255) as u8;
                    data[idx + 1] = (sg + (data[idx + 1] as u32 * inv) / 255).min(255) as u8;
                    data[idx + 2] = (sb + (data[idx + 2] as u32 * inv) / 255).min(255) as u8;
                    data[idx + 3] = (sa + (data[idx + 3] as u32 * inv) / 255).min(255) as u8;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal synthetic TrueType sfnt buffer containing `head` (UPM) and `OS/2` (winAsc + winDesc).
    fn build_synthetic_ttf(upm: u16, win_asc: u16, win_desc: u16) -> Vec<u8> {
        let mut buf = Vec::new();
        // sfnt header: scalerType (4), numTables=2 (2), searchRange (2), entrySelector (2), rangeShift (2)
        buf.extend_from_slice(&[0x00, 0x01, 0x00, 0x00]);
        buf.extend_from_slice(&2u16.to_be_bytes());
        buf.extend_from_slice(&[0u8; 6]);
        let head_off: u32 = 12 + 2 * 16; // 44
        let head_len: u32 = 54;
        let os2_off: u32 = head_off + head_len; // 98
        let os2_len: u32 = 86;

        // Table directory: head
        buf.extend_from_slice(b"head");
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&head_off.to_be_bytes());
        buf.extend_from_slice(&head_len.to_be_bytes());
        // Table directory: OS/2
        buf.extend_from_slice(b"OS/2");
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&os2_off.to_be_bytes());
        buf.extend_from_slice(&os2_len.to_be_bytes());

        // head table (54 bytes, unitsPerEm at offset 18..20)
        let mut head = vec![0u8; head_len as usize];
        head[18..20].copy_from_slice(&upm.to_be_bytes());
        buf.extend_from_slice(&head);

        // OS/2 table (86 bytes, usWinAscent at 74..76, usWinDescent at 76..78)
        let mut os2 = vec![0u8; os2_len as usize];
        os2[74..76].copy_from_slice(&win_asc.to_be_bytes());
        os2[76..78].copy_from_slice(&win_desc.to_be_bytes());
        buf.extend_from_slice(&os2);
        buf
    }

    #[test]
    fn test_libass_font_scale_factor_matches_ttf() {
        // Noto Sans metrics: UPM=1000, winAsc=1069, winDesc=450 -> 1.519
        let noto_ttf = build_synthetic_ttf(1000, 1069, 450);
        let noto_ratio = parse_ttf_libass_ratio(&noto_ttf, 0).expect("should parse synthetic Noto TTF");
        assert!((noto_ratio - 1.519).abs() < 0.002, "got {}", noto_ratio);

        // DejaVu Sans metrics: UPM=2048, winAsc=1901, winDesc=483 -> 1.164
        let dejavu_ttf = build_synthetic_ttf(2048, 1901, 483);
        let dejavu_ratio = parse_ttf_libass_ratio(&dejavu_ttf, 0).expect("should parse synthetic DejaVu TTF");
        assert!((dejavu_ratio - 1.164).abs() < 0.002, "got {}", dejavu_ratio);

        // Live system font lookup sanity check
        let sys_noto = libass_font_scale_factor("Noto Sans");
        assert!(sys_noto >= 1.30 && sys_noto <= 1.80, "unexpected Noto Sans libass factor: {}", sys_noto);
    }
}
