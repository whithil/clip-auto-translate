use crate::ass::wrap_text_balanced;
use crate::model::{
    AspectPreset, CleanMethod, EditorialProfile, PositionMode, ReframeConfig, RgbaColor, RoiBox,
    RoiKind, StyleConfig, SubtitleEvent, TextAlign,
};
use cosmic_text::{Align, Attrs, Buffer, Family, FontSystem, Metrics, Shaping, SwashCache, Weight};
use tiny_skia::{Color, FillRule, Paint, PathBuilder, Pixmap, Rect, Stroke, StrokeDash, Transform};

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
            .filter(|e| e.enabled && opts.timestamp_ms >= e.start_ms && opts.timestamp_ms <= e.end_ms)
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
            let wrap_src_w = match opts.style.editorial_profile {
                EditorialProfile::ShortFormMobile => (opts.src_w as f32 * 0.82).min(safe_src_w).max(180.0),
                EditorialProfile::ClassicCinema => safe_src_w,
                EditorialProfile::FaithfulMirror => {
                    if let Some([x0, _, x1, _]) = ev.bbox_px {
                        ((x1 - x0) as f32 * 1.18).clamp(safe_src_w * 0.48, safe_src_w)
                    } else {
                        safe_src_w
                    }
                }
            };
            let text = wrap_text_balanced(text_raw, wrap_src_w, eff_fs);
            // Match libass visual cap height (~0.82 of ASS EM Fontsize in cosmic-text)
            let scaled_font = (eff_fs * 0.82 * sy).clamp(11.0, 96.0);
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
                draw_buffer_glyphs(
                    &mut pixmap,
                    font_system,
                    swash_cache,
                    &buffer,
                    origin_x + sh as f32,
                    origin_y + sh as f32,
                    opts.style.shadow_color,
                );
            }
            let ow = (opts.style.outline_width * sy).round().clamp(0.0, 4.0) as i32;
            if ow > 0 {
                for &(dx, dy) in &[(-ow, 0), (ow, 0), (0, -ow), (0, ow), (-ow, -ow), (ow, ow)] {
                    draw_buffer_glyphs(
                        &mut pixmap,
                        font_system,
                        swash_cache,
                        &buffer,
                        origin_x + dx as f32,
                        origin_y + dy as f32,
                        opts.style.outline_color,
                    );
                }
            }
            let primary_col = if opts.style.match_original_typography {
                ev.fg_color.unwrap_or(opts.style.primary_color)
            } else {
                opts.style.primary_color
            };
            draw_buffer_glyphs(
                &mut pixmap,
                font_system,
                swash_cache,
                &buffer,
                origin_x,
                origin_y,
                primary_col,
            );
        }
    }

    // 3. Optional OCR bounding box overlays (cyan = enabled, amber = selected, dim gray + X = disabled)
    if opts.show_bboxes {
        for (idx, ev) in opts
            .events
            .iter()
            .enumerate()
            .filter(|(_, e)| opts.timestamp_ms >= e.start_ms && opts.timestamp_ms <= e.end_ms)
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
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let data = pixmap.data_mut();

    for run in buffer.layout_runs() {
        for glyph in run.glyphs.iter() {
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
