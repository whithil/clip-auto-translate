use crate::llm::{download_file_streaming, DownloadProgress};
use crate::model::{onnx_models_dir, CleanMethod, SubtitleEvent, VideoInfo};
use crate::ocr::init_ort_dynamic;
use anyhow::{anyhow, Context, Result};
use image::{imageops::FilterType, RgbImage};
use ort::session::Session;
use ort::value::Tensor;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const MIGAN_ONNX_URL: &str =
    "https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx";
const LAMA_ONNX_URL: &str = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx";

pub fn migan_model_path() -> PathBuf {
    onnx_models_dir().join("migan_pipeline_v2.onnx")
}

pub fn is_migan_installed() -> bool {
    fs::metadata(migan_model_path())
        .map(|m| m.is_file() && m.len() > 15_000_000)
        .unwrap_or(false)
}

pub fn ensure_migan_model(progress: Option<Arc<DownloadProgress>>) -> Result<PathBuf> {
    let p = migan_model_path();
    if !is_migan_installed() {
        download_file_streaming(MIGAN_ONNX_URL, &p, progress)?;
    }
    Ok(p)
}

pub fn lama_model_path() -> PathBuf {
    onnx_models_dir().join("lama_fp32.onnx")
}

pub fn is_lama_installed() -> bool {
    fs::metadata(lama_model_path())
        .map(|m| m.is_file() && m.len() > 50_000_000)
        .unwrap_or(false)
}

pub fn ensure_lama_model(progress: Option<Arc<DownloadProgress>>) -> Result<PathBuf> {
    let p = lama_model_path();
    if !is_lama_installed() {
        download_file_streaming(LAMA_ONNX_URL, &p, progress)?;
    }
    Ok(p)
}

/// Dilate a `[xmin, ymin, xmax, ymax]` bounding box by `pad` pixels clamped to `(w, h)`.
pub fn dilate_bbox(bbox: [u32; 4], pad: u32, w: u32, h: u32) -> [u32; 4] {
    [
        bbox[0].saturating_sub(pad),
        bbox[1].saturating_sub(pad),
        (bbox[2] + pad).min(w),
        (bbox[3] + pad).min(h),
    ]
}

/// Check whether the 6px outer halo around `box_clamped` is a uniform solid background
/// (e.g. pure black tweet/meme card). When uniform, masking the full dilated `line_bbox`
/// erases 100% of anti-aliased letters and punctuation with zero specks left behind.
fn is_uniform_halo(rgb: &[u8], w: u32, h: u32, box_clamped: [u32; 4]) -> bool {
    let [bx0, by0, bx1, by1] = box_clamped;
    let pad = 6u32;
    let rx0 = bx0.saturating_sub(pad);
    let ry0 = by0.saturating_sub(pad);
    let rx1 = (bx1 + pad).min(w);
    let ry1 = (by1 + pad).min(h);

    let mut samples: Vec<[f32; 3]> = Vec::new();
    for y in (ry0..ry1).step_by(2) {
        for x in (rx0..rx1).step_by(3) {
            if x >= bx0 && x < bx1 && y >= by0 && y < by1 {
                continue;
            }
            let idx = ((y * w + x) * 3) as usize;
            samples.push([rgb[idx] as f32, rgb[idx + 1] as f32, rgb[idx + 2] as f32]);
        }
    }
    if samples.len() < 12 {
        return false;
    }
    let n = samples.len() as f32;
    let mr = samples.iter().map(|s| s[0]).sum::<f32>() / n;
    let mg = samples.iter().map(|s| s[1]).sum::<f32>() / n;
    let mb = samples.iter().map(|s| s[2]).sum::<f32>() / n;
    let var = samples
        .iter()
        .map(|s| {
            let dr = s[0] - mr;
            let dg = s[1] - mg;
            let db = s[2] - mb;
            (dr * dr + dg * dg + db * db) / 3.0
        })
        .sum::<f32>()
        / n;
    var.sqrt() < 15.0
}

/// Build a tight, non-rectangular binary mask (`1 = fill hole`, `0 = keep pixel`) for all active
/// events at the current frame. Uses individual `line_bboxes_px` (T-shaped multi-line masks!)
/// and glyph/stroke refinement on non-boxed text so hands, faces, and clothing around the letters
/// stay 100% untouched.
#[allow(dead_code)]
pub fn build_tight_text_mask(
    rgb: &[u8],
    w: u32,
    h: u32,
    active_events: &[&SubtitleEvent],
    dilation_px: u32,
    replace_original_box_bg: bool,
) -> (Vec<u8>, Option<[u32; 4]>) {
    build_tight_text_mask_at_time(
        rgb,
        w,
        h,
        active_events,
        dilation_px,
        replace_original_box_bg,
        None,
        34,
    )
}

/// Time-aware variant of `build_tight_text_mask` that clips incremental (`reveal_steps`) events
/// to the active reveal region (with 2-frame lookahead) before the final line spawns.
pub fn build_tight_text_mask_at_time(
    rgb: &[u8],
    w: u32,
    h: u32,
    active_events: &[&SubtitleEvent],
    dilation_px: u32,
    replace_original_box_bg: bool,
    ts_ms: Option<u64>,
    frame_ms: u64,
) -> (Vec<u8>, Option<[u32; 4]>) {
    let mut mask = vec![0u8; (w * h) as usize];
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;

    let box_pad = (dilation_px as f32 * 0.55).round().clamp(3.0, 14.0) as u32;

    for ev in active_events {
        let mut sub_boxes: Vec<[u32; 4]> = if !ev.line_bboxes_px.is_empty() {
            ev.line_bboxes_px.clone()
        } else if let Some(b) = ev.bbox_px {
            vec![b]
        } else {
            continue;
        };

        // For multi-line incremental events before the final line spawns, only filter out future
        // lines vertically (NEVER clip horizontally within an active line so narrow words like
        // `"1"` or `"I"` are ALWAYS erased on the exact frame they appear!).
        if sub_boxes.len() >= 2 {
            if let (Some(t), Some(last_step)) = (ts_ms, ev.reveal_steps.last()) {
                if ev.reveal_steps.len() >= 2 && t + frame_ms * 2 < last_step.start_ms {
                    let mut rev_max_y: Option<u32> = None;
                    for st in &ev.reveal_steps {
                        if st.start_ms <= t + frame_ms * 2 {
                            if let Some(sb) = st.bbox_px {
                                rev_max_y = Some(rev_max_y.map_or(sb[3], |m| m.max(sb[3])));
                            }
                        }
                    }
                    if let Some(max_y_rev) = rev_max_y {
                        let y_limit = max_y_rev + box_pad + 24;
                        let active_lines: Vec<[u32; 4]> = sub_boxes
                            .iter()
                            .copied()
                            .filter(|b| b[1] <= y_limit)
                            .collect();
                        if !active_lines.is_empty() {
                            sub_boxes = active_lines;
                        }
                    }
                }
            }
        }

        let stroke_dilate_r: isize = ((ev.estimated_font_px.unwrap_or(32.0) * 0.11).round() as isize)
            .clamp(4, 10);

        for raw_box in sub_boxes {
            let line_h = raw_box[3].saturating_sub(raw_box[1]).max(12) as f32;
            let pad_x = box_pad.max((line_h * 0.18).round() as u32).min(24);
            let pad_top = box_pad.max((line_h * 0.22).round() as u32).min(28);
            let pad_bot = box_pad.max((line_h * 0.48).round() as u32).min(42);
            let box_clamped = [
                raw_box[0].saturating_sub(pad_x),
                raw_box[1].saturating_sub(pad_top),
                (raw_box[2] + pad_x).min(w),
                (raw_box[3] + pad_bot).min(h),
            ];
            let [bx0, by0, bx1, by1] = box_clamped;
            if bx1 <= bx0 || by1 <= by0 {
                continue;
            }

            let mut used_glyph_mask = false;
            if !ev.has_box_bg && !is_uniform_halo(rgb, w, h, box_clamped) {
                if let Some(fg) = ev.fg_color {
                    let bw = (bx1 - bx0) as usize;
                    let bh = (by1 - by0) as usize;
                    let mut local = vec![0u8; bw * bh];
                    let mut fg_hits = 0usize;

                    // Step 1: mark pixels matching the foreground text color
                    for ly in 0..bh {
                        let y = by0 + ly as u32;
                        for lx in 0..bw {
                            let x = bx0 + lx as u32;
                            let idx = ((y * w + x) * 3) as usize;
                            let dr = rgb[idx] as i32 - fg.r as i32;
                            let dg = rgb[idx + 1] as i32 - fg.g as i32;
                            let db = rgb[idx + 2] as i32 - fg.b as i32;
                            let dist_sq = dr * dr + dg * dg + db * db;
                            if dist_sq < 105 * 105 {
                                local[ly * bw + lx] = 1;
                                fg_hits += 1;
                            }
                        }
                    }

                    // Step 2: dilate stroke mask proportionally to font height to swallow dark outlines & halos
                    let total = (bw * bh).max(1);
                    if fg_hits > 8 && (fg_hits as f32 / total as f32) < 0.65 {
                        let mut dilated = vec![0u8; bw * bh];
                        let r = stroke_dilate_r;
                        for ly in 0..bh {
                            for lx in 0..bw {
                                if local[ly * bw + lx] == 1 {
                                    let y_lo = (ly as isize - r).max(0) as usize;
                                    let y_hi = (ly as isize + r).min(bh as isize - 1) as usize;
                                    let x_lo = (lx as isize - r).max(0) as usize;
                                    let x_hi = (lx as isize + r).min(bw as isize - 1) as usize;
                                    for yy in y_lo..=y_hi {
                                        for xx in x_lo..=x_hi {
                                            dilated[yy * bw + xx] = 1;
                                        }
                                    }
                                }
                            }
                        }
                        let covered: usize = dilated.iter().map(|&v| v as usize).sum();
                        // If glyph mask is genuinely tighter than a solid box, apply it!
                        if (covered as f32 / total as f32) < 0.85 {
                            for ly in 0..bh {
                                let y = by0 + ly as u32;
                                for lx in 0..bw {
                                    if dilated[ly * bw + lx] == 1 {
                                        let x = bx0 + lx as u32;
                                        mask[(y * w + x) as usize] = 1;
                                        min_x = min_x.min(x);
                                        min_y = min_y.min(y);
                                        max_x = max_x.max(x + 1);
                                        max_y = max_y.max(y + 1);
                                    }
                                }
                            }
                            used_glyph_mask = true;
                        }
                    }
                }
            }

            if !used_glyph_mask {
                // Solid backdrop box or dense text: fill ONLY this exact sub-line box (T-shape!)
                for y in by0..by1 {
                    for x in bx0..bx1 {
                        mask[(y * w + x) as usize] = 1;
                    }
                }
                min_x = min_x.min(bx0);
                min_y = min_y.min(by0);
                max_x = max_x.max(bx1);
                max_y = max_y.max(by1);

                // When `replace_original_box_bg` is enabled on a pill/boxed subtitle, grow the mask
                // outward into the rounded pill border ONLY where pixels match `box_bg_color`,
                // stopping immediately at skin/fingers/laptop/clothing!
                if ev.has_box_bg && replace_original_box_bg {
                    let bg = ev
                        .box_bg_color
                        .unwrap_or(crate::model::RgbaColor::new(10, 10, 12, 255));
                    let ring = dilate_bbox(raw_box, 16, w, h);
                    let [rx0, ry0, rx1, ry1] = ring;
                    let rw = (rx1 - rx0) as usize;
                    let rh = (ry1 - ry0) as usize;
                    let mut pill_hits = vec![0u8; rw * rh];
                    for ly in 0..rh {
                        let y = ry0 + ly as u32;
                        for lx in 0..rw {
                            let x = rx0 + lx as u32;
                            if x >= bx0 && x < bx1 && y >= by0 && y < by1 {
                                continue;
                            }
                            let idx = ((y * w + x) * 3) as usize;
                            let dr = rgb[idx] as i32 - bg.r as i32;
                            let dg = rgb[idx + 1] as i32 - bg.g as i32;
                            let db = rgb[idx + 2] as i32 - bg.b as i32;
                            if dr * dr + dg * dg + db * db < 38 * 38 {
                                pill_hits[ly * rw + lx] = 1;
                            }
                        }
                    }
                    // Feather-dilate matched pill pixels by 2px to swallow anti-aliased pill edges
                    for ly in 0..rh {
                        for lx in 0..rw {
                            if pill_hits[ly * rw + lx] == 1 {
                                let y_lo = (ly as isize - 2).max(0) as usize;
                                let y_hi = (ly as isize + 2).min(rh as isize - 1) as usize;
                                let x_lo = (lx as isize - 2).max(0) as usize;
                                let x_hi = (lx as isize + 2).min(rw as isize - 1) as usize;
                                for yy in y_lo..=y_hi {
                                    let gy = ry0 + yy as u32;
                                    for xx in x_lo..=x_hi {
                                        let gx = rx0 + xx as u32;
                                        mask[(gy * w + gx) as usize] = 1;
                                        min_x = min_x.min(gx);
                                        min_y = min_y.min(gy);
                                        max_x = max_x.max(gx + 1);
                                        max_y = max_y.max(gy + 1);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if max_x > min_x && max_y > min_y {
        (mask, Some([min_x, min_y, max_x, max_y]))
    } else {
        (mask, None)
    }
}

/// Clean hardsubs from `video_path` into `out_video_path` using the chosen `CleanMethod`.
/// Any ONNX session is dropped before returning so 100% of VRAM/RAM are freed.
pub fn clean_hardsubs(
    video_path: &Path,
    out_video_path: &Path,
    info: &VideoInfo,
    events: &[SubtitleEvent],
    method: CleanMethod,
    dilation_px: u32,
    replace_original_box_bg: bool,
    mut on_progress: Option<&mut dyn FnMut(f32, &str)>,
    cancelled: Option<Arc<AtomicBool>>,
) -> Result<PathBuf> {
    if method == CleanMethod::AssBackdrop {
        if let Some(ref mut cb) = on_progress {
            cb(1.0, "Modo Backdrop ASS selecionado (sem re-encode intermediário).");
        }
        return Ok(video_path.to_path_buf());
    }

    if method == CleanMethod::UpstreamVsrUv {
        return run_upstream_vsr_uv(video_path, out_video_path, on_progress);
    }

    let enabled_events: Vec<&SubtitleEvent> = events
        .iter()
        .filter(|e| e.enabled && (e.bbox_px.is_some() || !e.line_bboxes_px.is_empty()))
        .collect();

    if enabled_events.is_empty() {
        fs::copy(video_path, out_video_path)?;
        if let Some(ref mut cb) = on_progress {
            cb(1.0, "Nenhuma bounding-box encontrada; vídeo original preservado.");
        }
        return Ok(out_video_path.to_path_buf());
    }

    let mut migan_session: Option<Session> = None;
    let mut lama_session: Option<Session> = None;

    match method {
        CleanMethod::MiganTight => {
            if let Some(ref mut cb) = on_progress {
                cb(0.04, "Carregando ONNX Runtime + MI-GAN (28 MB)...");
            }
            let env = init_ort_dynamic(None)?;
            let model_p = ensure_migan_model(None)?;
            let sess = Session::builder(&env)
                .map_err(|e| anyhow!("{}", e))?
                .with_intra_threads(4)
                .map_err(|e| anyhow!("{}", e))?
                .commit_from_file(&model_p)
                .map_err(|e| anyhow!("Falha ao carregar MI-GAN ONNX em {}: {}", model_p.display(), e))?;
            migan_session = Some(sess);
        }
        CleanMethod::TemporalLama | CleanMethod::LamaPerFrame => {
            if let Some(ref mut cb) = on_progress {
                cb(0.04, "Carregando ONNX Runtime + LaMa...");
            }
            let env = init_ort_dynamic(None)?;
            let model_p = ensure_lama_model(None)?;
            let sess = Session::builder(&env)
                .map_err(|e| anyhow!("{}", e))?
                .with_intra_threads(4)
                .map_err(|e| anyhow!("{}", e))?
                .commit_from_file(&model_p)
                .map_err(|e| anyhow!("Falha ao carregar LaMa ONNX em {}: {}", model_p.display(), e))?;
            lama_session = Some(sess);
        }
        CleanMethod::PatchMatch => {}
        CleanMethod::AssBackdrop | CleanMethod::UpstreamVsrUv => unreachable!(),
    }

    if let Some(parent) = out_video_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let w = info.width;
    let h = info.height;
    let fps = info.fps.max(1.0);
    let est_frames = ((info.duration_sec.max(1.0) * fps).ceil() as usize).max(1);
    let frame_bytes = (w as usize) * (h as usize) * 3;

    let mut decoder = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(video_path)
        .args([
            "-vf",
            &format!("fps={:.6}", fps),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("Falha ao iniciar decodificador ffmpeg para limpeza VSR")?;

    let mut encoder = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{}x{}", w, h),
            "-r",
            &format!("{:.6}", fps),
            "-i",
            "pipe:0",
            "-i",
        ])
        .arg(video_path)
        .args([
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
        ])
        .arg(out_video_path)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("Falha ao iniciar codificador ffmpeg para vídeo limpo")?;

    let mut dec_out = decoder.stdout.take().ok_or_else(|| anyhow!("stdout dec indisponível"))?;
    let mut enc_in = encoder.stdin.take().ok_or_else(|| anyhow!("stdin enc indisponível"))?;

    let mut buf = vec![0u8; frame_bytes];
    let mut last_clean_frame: Option<Vec<u8>> = None;
    // (raw_ref, filled_buf, mask_bbox, mask_count, mask_hash)
    let mut prev_inpainted: Option<(Vec<u8>, Vec<u8>, [u32; 4], usize, u64)> = None;
    let mut frame_idx = 0usize;
    let frame_ms = (1000.0 / fps).round().max(8.0) as u64;

    loop {
        if cancelled
            .as_ref()
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(false)
        {
            let _ = decoder.kill();
            let _ = encoder.kill();
            let _ = decoder.wait();
            let _ = encoder.wait();
            return Err(anyhow!("Limpeza de hardsubs cancelada pelo usuário."));
        }

        if dec_out.read_exact(&mut buf).is_err() {
            break;
        }

        let ts_ms = ((frame_idx as f64 / fps) * 1000.0).round() as u64;
        let mut active: Vec<&SubtitleEvent> = enabled_events
            .iter()
            .copied()
            .filter(|e| ts_ms + frame_ms >= e.start_ms && ts_ms <= e.end_ms + frame_ms)
            .collect();

        // Bridge micro cross-fade gaps (<= 380ms) between sequential captions in the same vertical
        // band (cleaning mask ONLY — does NOT alter ASS subtitle timestamps) so fade-out/fade-in
        // tails between rapid CapCut/Reels chunks never flash through!
        for i in 0..enabled_events.len() {
            let prev = enabled_events[i];
            if ts_ms <= prev.end_ms {
                continue;
            }
            for &next in &enabled_events {
                if next.id == prev.id || next.start_ms <= prev.end_ms {
                    continue;
                }
                if ts_ms < next.start_ms
                    && next.start_ms.saturating_sub(prev.end_ms) <= 380
                    && events_same_vertical_band(prev, next)
                {
                    if !active.iter().any(|e| e.id == prev.id) {
                        active.push(prev);
                    }
                    if !active.iter().any(|e| e.id == next.id) {
                        active.push(next);
                    }
                }
            }
        }

        if active.is_empty() {
            // Only cache a clean reference frame when safely clear of any event boundary (>= 180ms)
            // so a slightly early/late hardsub frame can NEVER poison `last_clean_frame`!
            let near_boundary = enabled_events.iter().any(|e| {
                ts_ms + 180 >= e.start_ms && ts_ms <= e.end_ms + 180
            });
            if !near_boundary {
                last_clean_frame = Some(buf.clone());
            }
            prev_inpainted = None;
        } else {
            let (mask, mask_bbox_opt) = build_tight_text_mask_at_time(
                &buf,
                w,
                h,
                &active,
                dilation_px,
                replace_original_box_bg,
                Some(ts_ms),
                frame_ms,
            );
            if let Some(mask_bbox) = mask_bbox_opt {
                let (mask_count, mask_hash) = mask_fingerprint(&mask, w, h, mask_bbox);
                let raw_before = buf.clone();
                let mut done_via_temporal = false;

                // 0. If the outer halo around `mask_bbox` is a smooth solid/gradient (e.g. twilight sky
                //    or black tweet card), bilinear gradient interpolation from the border pixels is
                //    instant, 100% seamless, and immune to neural hallucination or stale-frame ghosts!
                if is_uniform_halo(&buf, w, h, mask_bbox) {
                    fill_smooth_gradient_from_border(&mut buf, &mask, w, h, mask_bbox);
                    done_via_temporal = true;
                }

                // 1. Clean-frame temporal propagation ONLY when halo is static, clean_ref truly differs
                //    from current text, AND clean_ref's own interior is proven free of stray text!
                if !done_via_temporal && matches!(method, CleanMethod::MiganTight | CleanMethod::TemporalLama) {
                    if let Some(ref clean_ref) = last_clean_frame {
                        if halo_sad(clean_ref, &buf, w, h, mask_bbox) < 10.0
                            && mask_interior_sad(clean_ref, &buf, &mask, w, h, mask_bbox) >= 16.0
                            && mask_matches_halo_color(clean_ref, &mask, w, h, mask_bbox)
                        {
                            copy_masked_pixels(clean_ref, &mut buf, &mask, w, h, mask_bbox);
                            done_via_temporal = true;
                        }
                    }
                }

                // 2. Previous-inpainted frame reuse ONLY when mask shape is identical and halo is static
                if !done_via_temporal {
                    if let Some((ref prev_raw, ref prev_filled, prev_box, prev_cnt, prev_h)) =
                        prev_inpainted
                    {
                        if prev_box == mask_bbox
                            && prev_cnt == mask_count
                            && prev_h == mask_hash
                            && halo_sad(prev_raw, &buf, w, h, mask_bbox) < 8.5
                        {
                            copy_masked_pixels(prev_filled, &mut buf, &mask, w, h, mask_bbox);
                            done_via_temporal = true;
                        }
                    }
                }

                // 3. Neural or PatchMatch inpainting on the tight mask
                if !done_via_temporal {
                    match method {
                        CleanMethod::MiganTight => {
                            if let Some(ref mut sess) = migan_session {
                                if inpaint_mask_migan(sess, &mut buf, &mask, w, h, mask_bbox).is_err()
                                {
                                    inpaint_mask_patchmatch(&mut buf, &mask, w, h, mask_bbox);
                                }
                            } else {
                                inpaint_mask_patchmatch(&mut buf, &mask, w, h, mask_bbox);
                            }
                        }
                        CleanMethod::TemporalLama | CleanMethod::LamaPerFrame => {
                            if let Some(ref mut sess) = lama_session {
                                if inpaint_mask_lama(sess, &mut buf, &mask, w, h, mask_bbox).is_err()
                                {
                                    inpaint_mask_patchmatch(&mut buf, &mask, w, h, mask_bbox);
                                }
                            } else {
                                inpaint_mask_patchmatch(&mut buf, &mask, w, h, mask_bbox);
                            }
                        }
                        CleanMethod::PatchMatch => {
                            inpaint_mask_patchmatch(&mut buf, &mask, w, h, mask_bbox);
                        }
                        _ => {}
                    }

                    // Gentle temporal EMA smoothing on masked pixels to eliminate flicker
                    if matches!(method, CleanMethod::MiganTight | CleanMethod::TemporalLama) {
                        if let Some((_, ref prev_filled, prev_box, prev_cnt, prev_h)) = prev_inpainted
                        {
                            if prev_box == mask_bbox && prev_cnt == mask_count && prev_h == mask_hash
                            {
                                blend_masked_ema(&mut buf, prev_filled, &mask, w, h, mask_bbox, 0.22);
                            }
                        }
                    }
                    prev_inpainted = Some((raw_before, buf.clone(), mask_bbox, mask_count, mask_hash));
                }
            }
        }

        enc_in.write_all(&buf)?;
        frame_idx += 1;

        if let Some(ref mut cb) = on_progress {
            if frame_idx % 4 == 0 || frame_idx == est_frames {
                let frac = (0.08 + 0.90 * (frame_idx as f32 / est_frames as f32)).min(0.98);
                cb(
                    frac,
                    &format!("Limpando contorno ({}/~{} quadros)...", frame_idx, est_frames),
                );
            }
        }
    }

    drop(enc_in);
    drop(migan_session);
    drop(lama_session); // Immediately free ONNX session memory
    let _ = decoder.wait();
    let enc_status = encoder.wait()?;
    if !enc_status.success() {
        return Err(anyhow!("ffmpeg falhou ao finalizar vídeo limpo."));
    }

    if let Some(ref mut cb) = on_progress {
        cb(1.0, "Remoção de hardsubs concluída (VRAM liberada).");
    }
    Ok(out_video_path.to_path_buf())
}

fn events_same_vertical_band(a: &SubtitleEvent, b: &SubtitleEvent) -> bool {
    let (Some(ba), Some(bb)) = (a.bbox_px, b.bbox_px) else {
        return !a.block_label.is_empty() && a.block_label == b.block_label;
    };
    let v_overlap = ba[3].min(bb[3]).saturating_sub(ba[1].max(bb[1])) as f32;
    let min_h = ba[3]
        .saturating_sub(ba[1])
        .min(bb[3].saturating_sub(bb[1]))
        .max(1) as f32;
    let h_overlap = ba[2].min(bb[2]).saturating_sub(ba[0].max(bb[0]));
    v_overlap >= min_h * 0.45 && h_overlap > 0
}

/// Seamlessly fill masked pixels on a smooth solid/gradient background (such as a dark tweet card
/// or twilight sky) by vertically interpolating from the nearest unmasked top & bottom border pixels.
fn fill_smooth_gradient_from_border(
    rgb: &mut [u8],
    mask: &[u8],
    w: u32,
    h: u32,
    bbox: [u32; 4],
) {
    let [x0, y0, x1, y1] = bbox;
    let top_y = y0.saturating_sub(2);
    let bot_y = (y1 + 1).min(h.saturating_sub(1));
    let span_y = (bot_y.saturating_sub(top_y)).max(1) as f32;

    for x in x0..x1.min(w) {
        let t_idx = ((top_y * w + x) * 3) as usize;
        let b_idx = ((bot_y * w + x) * 3) as usize;
        let tr = rgb[t_idx] as f32;
        let tg = rgb[t_idx + 1] as f32;
        let tb = rgb[t_idx + 2] as f32;
        let br = rgb[b_idx] as f32;
        let bg = rgb[b_idx + 1] as f32;
        let bb = rgb[b_idx + 2] as f32;

        for y in y0..y1.min(h) {
            if mask[(y * w + x) as usize] == 1 {
                let alpha = ((y.saturating_sub(top_y)) as f32 / span_y).clamp(0.0, 1.0);
                let idx = ((y * w + x) * 3) as usize;
                rgb[idx] = (tr * (1.0 - alpha) + br * alpha).round().clamp(0.0, 255.0) as u8;
                rgb[idx + 1] = (tg * (1.0 - alpha) + bg * alpha).round().clamp(0.0, 255.0) as u8;
                rgb[idx + 2] = (tb * (1.0 - alpha) + bb * alpha).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Verify that `ref_buf` does NOT contain stray high-contrast text inside `mask` by comparing
/// its masked interior pixels against its own outer halo mean color.
fn mask_matches_halo_color(
    ref_buf: &[u8],
    mask: &[u8],
    w: u32,
    h: u32,
    bbox: [u32; 4],
) -> bool {
    let [x0, y0, x1, y1] = bbox;
    let ring = 6u32;
    let rx0 = x0.saturating_sub(ring);
    let ry0 = y0.saturating_sub(ring);
    let rx1 = (x1 + ring).min(w);
    let ry1 = (y1 + ring).min(h);
    let mut hr = 0f32;
    let mut hg = 0f32;
    let mut hb = 0f32;
    let mut hcnt = 0u32;
    for y in (ry0..ry1).step_by(2) {
        for x in (rx0..rx1).step_by(2) {
            if x >= x0 && x < x1 && y >= y0 && y < y1 {
                continue;
            }
            let idx = ((y * w + x) * 3) as usize;
            hr += ref_buf[idx] as f32;
            hg += ref_buf[idx + 1] as f32;
            hb += ref_buf[idx + 2] as f32;
            hcnt += 1;
        }
    }
    if hcnt == 0 {
        return false;
    }
    hr /= hcnt as f32;
    hg /= hcnt as f32;
    hb /= hcnt as f32;

    let mut outliers = 0u32;
    let mut total = 0u32;
    for y in (y0..y1.min(h)).step_by(2) {
        for x in (x0..x1.min(w)).step_by(2) {
            if mask[(y * w + x) as usize] == 1 {
                let idx = ((y * w + x) * 3) as usize;
                let diff = (ref_buf[idx] as f32 - hr).abs()
                    + (ref_buf[idx + 1] as f32 - hg).abs()
                    + (ref_buf[idx + 2] as f32 - hb).abs();
                if diff > 90.0 {
                    outliers += 1;
                }
                total += 1;
            }
        }
    }
    total > 0 && (outliers as f32 / total as f32) < 0.06
}

fn mask_fingerprint(mask: &[u8], w: u32, h: u32, bbox: [u32; 4]) -> (usize, u64) {
    let [x0, y0, x1, y1] = bbox;
    let mut count = 0usize;
    let mut hash: u64 = 0xcbf29ce484222325;
    for y in (y0..y1.min(h)).step_by(2) {
        for x in (x0..x1.min(w)).step_by(2) {
            if mask[(y * w + x) as usize] == 1 {
                count += 1;
                hash ^= ((y as u64) << 16) ^ (x as u64);
                hash = hash.wrapping_mul(0x100000001b3);
            }
        }
    }
    (count, hash)
}

fn mask_interior_sad(
    ref_buf: &[u8],
    cur_buf: &[u8],
    mask: &[u8],
    w: u32,
    h: u32,
    bbox: [u32; 4],
) -> f32 {
    let [x0, y0, x1, y1] = bbox;
    let mut sum = 0u64;
    let mut cnt = 0u64;
    for y in (y0..y1.min(h)).step_by(2) {
        for x in (x0..x1.min(w)).step_by(2) {
            if mask[(y * w + x) as usize] == 1 {
                let idx = ((y * w + x) * 3) as usize;
                sum += ref_buf[idx].abs_diff(cur_buf[idx]) as u64
                    + ref_buf[idx + 1].abs_diff(cur_buf[idx + 1]) as u64
                    + ref_buf[idx + 2].abs_diff(cur_buf[idx + 2]) as u64;
                cnt += 3;
            }
        }
    }
    if cnt == 0 {
        0.0
    } else {
        sum as f32 / cnt as f32
    }
}

fn halo_sad(ref_buf: &[u8], cur_buf: &[u8], w: u32, h: u32, bbox: [u32; 4]) -> f32 {
    let [x0, y0, x1, y1] = bbox;
    let ring = 6u32;
    let rx0 = x0.saturating_sub(ring);
    let ry0 = y0.saturating_sub(ring);
    let rx1 = (x1 + ring).min(w);
    let ry1 = (y1 + ring).min(h);

    let mut sum = 0u64;
    let mut cnt = 0u64;
    for y in (ry0..ry1).step_by(2) {
        for x in (rx0..rx1).step_by(2) {
            if x >= x0 && x < x1 && y >= y0 && y < y1 {
                continue;
            }
            let idx = ((y * w + x) * 3) as usize;
            sum += ref_buf[idx].abs_diff(cur_buf[idx]) as u64
                + ref_buf[idx + 1].abs_diff(cur_buf[idx + 1]) as u64
                + ref_buf[idx + 2].abs_diff(cur_buf[idx + 2]) as u64;
            cnt += 3;
        }
    }
    if cnt == 0 {
        255.0
    } else {
        sum as f32 / cnt as f32
    }
}

fn copy_masked_pixels(
    src: &[u8],
    dst: &mut [u8],
    mask: &[u8],
    w: u32,
    h: u32,
    bbox: [u32; 4],
) {
    let [x0, y0, x1, y1] = bbox;
    for y in y0..y1.min(h) {
        for x in x0..x1.min(w) {
            if mask[(y * w + x) as usize] == 1 {
                let idx = ((y * w + x) * 3) as usize;
                dst[idx] = src[idx];
                dst[idx + 1] = src[idx + 1];
                dst[idx + 2] = src[idx + 2];
            }
        }
    }
}

fn blend_masked_ema(
    cur: &mut [u8],
    prev: &[u8],
    mask: &[u8],
    w: u32,
    h: u32,
    bbox: [u32; 4],
    prev_weight: f32,
) {
    let [x0, y0, x1, y1] = bbox;
    let cw = 1.0 - prev_weight;
    for y in y0..y1.min(h) {
        for x in x0..x1.min(w) {
            if mask[(y * w + x) as usize] == 1 {
                let idx = ((y * w + x) * 3) as usize;
                for c in 0..3 {
                    let v = cur[idx + c] as f32 * cw + prev[idx + c] as f32 * prev_weight;
                    cur[idx + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

/// Run `migan_pipeline_v2.onnx` (28.1 MB neural content-aware fill) on a tight contextual crop.
/// Convention: `image: [1, 3, H, W] u8` RGB `0..255`, `mask: [1, 1, H, W] u8` (`255` = keep, `0` = fill).
fn inpaint_mask_migan(
    session: &mut Session,
    rgb: &mut [u8],
    mask: &[u8],
    w: u32,
    h: u32,
    bbox: [u32; 4],
) -> Result<()> {
    let [bx0, by0, bx1, by1] = bbox;
    let bw = bx1.saturating_sub(bx0).max(8);
    let bh = by1.saturating_sub(by0).max(8);
    let side = (bw.max(bh) as f32 * 2.2).round() as u32;
    let cw = side.clamp(256, w);
    let ch = side.clamp(256, h);

    let cx = (bx0 + bx1) / 2;
    let cy = (by0 + by1) / 2;
    let px0 = cx.saturating_sub(cw / 2).min(w.saturating_sub(cw));
    let py0 = cy.saturating_sub(ch / 2).min(h.saturating_sub(ch));

    let hw = (cw * ch) as usize;
    let mut img_u8 = vec![0u8; 3 * hw];
    let mut mask_u8 = vec![255u8; hw]; // 255 = keep, 0 = fill hole

    for y in 0..ch {
        let sy = py0 + y;
        for x in 0..cw {
            let sx = px0 + x;
            let src_idx = ((sy * w + sx) * 3) as usize;
            let local_idx = (y * cw + x) as usize;
            img_u8[local_idx] = rgb[src_idx];
            img_u8[hw + local_idx] = rgb[src_idx + 1];
            img_u8[2 * hw + local_idx] = rgb[src_idx + 2];
            if mask[(sy * w + sx) as usize] == 1 {
                mask_u8[local_idx] = 0;
            }
        }
    }

    let t_img = Tensor::from_array(([1usize, 3, ch as usize, cw as usize], img_u8))?;
    let t_mask = Tensor::from_array(([1usize, 1, ch as usize, cw as usize], mask_u8))?;
    let outputs = session.run(ort::inputs!["image" => t_img, "mask" => t_mask])?;
    let (_shape, out_data) = outputs[0].try_extract_tensor::<u8>()?;

    // Paste ONLY where tight mask == 1 so every unmasked pixel (hands/face/clothes) stays original!
    for y in by0..by1.min(py0 + ch) {
        let ly = y - py0;
        for x in bx0..bx1.min(px0 + cw) {
            if mask[(y * w + x) as usize] == 1 {
                let lx = x - px0;
                let li = (ly * cw + lx) as usize;
                let di = ((y * w + x) * 3) as usize;
                rgb[di] = out_data[li];
                rgb[di + 1] = out_data[hw + li];
                rgb[di + 2] = out_data[2 * hw + li];
            }
        }
    }

    Ok(())
}

/// Run Big-LaMa 512x512 ONNX on a square contextual crop using the exact tight binary mask.
fn inpaint_mask_lama(
    session: &mut Session,
    rgb: &mut [u8],
    mask: &[u8],
    w: u32,
    h: u32,
    bbox: [u32; 4],
) -> Result<()> {
    let [bx0, by0, bx1, by1] = bbox;
    let bw = bx1.saturating_sub(bx0).max(8);
    let bh = by1.saturating_sub(by0).max(8);
    let side = (bw.max(bh) as f32 * 1.9).round() as u32;
    let side = side.clamp(128, w.max(h)).min(w).min(h);

    let cx = (bx0 + bx1) / 2;
    let cy = (by0 + by1) / 2;
    let px0 = cx.saturating_sub(side / 2).min(w.saturating_sub(side));
    let py0 = cy.saturating_sub(side / 2).min(h.saturating_sub(side));

    let mut patch = RgbImage::new(side, side);
    for y in 0..side {
        let sy = py0 + y;
        let src_off = ((sy * w + px0) * 3) as usize;
        let dst_off = (y * side * 3) as usize;
        let row_len = (side * 3) as usize;
        patch.as_mut()[dst_off..dst_off + row_len].copy_from_slice(&rgb[src_off..src_off + row_len]);
    }

    const LAMA_SZ: usize = 512;
    let resized = image::imageops::resize(&patch, LAMA_SZ as u32, LAMA_SZ as u32, FilterType::Triangle);
    let hw = LAMA_SZ * LAMA_SZ;
    let mut img_tensor = vec![0.0_f32; 3 * hw];
    let mut mask_tensor = vec![0.0_f32; hw];

    for (idx, px) in resized.pixels().enumerate() {
        img_tensor[idx] = px[0] as f32 / 255.0;
        img_tensor[hw + idx] = px[1] as f32 / 255.0;
        img_tensor[2 * hw + idx] = px[2] as f32 / 255.0;
    }

    // Resample exact tight mask into 512x512 LaMa mask tensor (`1.0` = hole)
    let inv_scale = side as f32 / LAMA_SZ as f32;
    for my in 0..LAMA_SZ {
        let sy = (py0 + ((my as f32 * inv_scale) as u32).min(side - 1)).min(h - 1);
        for mx in 0..LAMA_SZ {
            let sx = (px0 + ((mx as f32 * inv_scale) as u32).min(side - 1)).min(w - 1);
            if mask[(sy * w + sx) as usize] == 1 {
                mask_tensor[my * LAMA_SZ + mx] = 1.0;
            }
        }
    }

    let t_img = Tensor::from_array(([1usize, 3, LAMA_SZ, LAMA_SZ], img_tensor))?;
    let t_mask = Tensor::from_array(([1usize, 1, LAMA_SZ, LAMA_SZ], mask_tensor))?;
    let outputs = session.run(ort::inputs!["image" => t_img, "mask" => t_mask])?;
    let (_shape, out_data) = outputs[0].try_extract_tensor::<f32>()?;

    let mut out_img = RgbImage::new(LAMA_SZ as u32, LAMA_SZ as u32);
    for idx in 0..hw {
        let r = out_data[idx].clamp(0.0, 255.0) as u8;
        let g = out_data[hw + idx].clamp(0.0, 255.0) as u8;
        let b = out_data[2 * hw + idx].clamp(0.0, 255.0) as u8;
        let dst = idx * 3;
        out_img.as_mut()[dst] = r;
        out_img.as_mut()[dst + 1] = g;
        out_img.as_mut()[dst + 2] = b;
    }

    let back = image::imageops::resize(&out_img, side, side, FilterType::Triangle);
    for y in by0..by1.min(py0 + side) {
        for x in bx0..bx1.min(px0 + side) {
            if mask[(y * w + x) as usize] == 1 {
                let p_idx = (((y - py0) * side + (x - px0)) * 3) as usize;
                let d_idx = ((y * w + x) * 3) as usize;
                rgb[d_idx] = back.as_raw()[p_idx];
                rgb[d_idx + 1] = back.as_raw()[p_idx + 1];
                rgb[d_idx + 2] = back.as_raw()[p_idx + 2];
            }
        }
    }

    Ok(())
}

/// Pure-Rust PatchMatch-inspired content-aware texture synthesis on a tight binary mask.
/// Copies coherent 5x5 texture neighborhoods from unmasked surrounding pixels instead of
/// producing vertical blur streaks.
pub fn inpaint_mask_patchmatch(
    rgb: &mut [u8],
    mask: &[u8],
    w: u32,
    h: u32,
    bbox: [u32; 4],
) {
    let [x0, y0, x1, y1] = bbox;
    let x1 = x1.min(w);
    let y1 = y1.min(h);
    if x1 <= x0 || y1 <= y0 {
        return;
    }

    // Collect valid unmasked candidate source centers in a ring around `bbox`
    let pad = 22u32;
    let rx0 = x0.saturating_sub(pad).max(2);
    let ry0 = y0.saturating_sub(pad).max(2);
    let rx1 = (x1 + pad).min(w.saturating_sub(2));
    let ry1 = (y1 + pad).min(h.saturating_sub(2));

    let mut candidates: Vec<(u32, u32)> = Vec::new();
    for y in (ry0..ry1).step_by(3) {
        for x in (rx0..rx1).step_by(3) {
            // Keep candidate only if its 5x5 neighborhood is completely unmasked
            let mut clean = true;
            'outer: for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    let ny = (y as i32 + dy) as u32;
                    let nx = (x as i32 + dx) as u32;
                    if mask[(ny * w + nx) as usize] == 1 {
                        clean = false;
                        break 'outer;
                    }
                }
            }
            if clean {
                candidates.push((x, y));
            }
        }
    }

    if candidates.is_empty() {
        return;
    }

    // Onion-peel fill: iteratively fill masked pixels that border already-known pixels
    // by matching the best 5x5 patch among surrounding clean candidates.
    let mut filled = mask.to_vec();
    let max_layers = ((x1 - x0).max(y1 - y0) / 2 + 4).min(48);

    for _ in 0..max_layers {
        let mut frontier: Vec<(u32, u32)> = Vec::new();
        for y in y0.max(2)..y1.min(h.saturating_sub(2)) {
            for x in x0.max(2)..x1.min(w.saturating_sub(2)) {
                if filled[(y * w + x) as usize] == 0 {
                    continue;
                }
                let has_known_neighbor = filled[((y - 1) * w + x) as usize] == 0
                    || filled[((y + 1) * w + x) as usize] == 0
                    || filled[(y * w + (x - 1)) as usize] == 0
                    || filled[(y * w + (x + 1)) as usize] == 0;
                if has_known_neighbor {
                    frontier.push((x, y));
                }
            }
        }
        if frontier.is_empty() {
            break;
        }

        let mut updates: Vec<(u32, u32, [u8; 3])> = Vec::with_capacity(frontier.len());
        for &(fx, fy) in &frontier {
            let mut best_cost = u32::MAX;
            let mut best_rgb = [0u8; 3];

            // Stride candidate pool slightly for speed while preserving texture variety
            let step = (candidates.len() / 64).max(1);
            for &(cx, cy) in candidates.iter().step_by(step) {
                let mut cost = 0u32;
                let mut compared = 0u32;
                for dy in -2i32..=2 {
                    for dx in -2i32..=2 {
                        let ny = (fy as i32 + dy) as u32;
                        let nx = (fx as i32 + dx) as u32;
                        if filled[(ny * w + nx) as usize] == 0 {
                            let ni = ((ny * w + nx) * 3) as usize;
                            let sy = (cy as i32 + dy) as u32;
                            let sx = (cx as i32 + dx) as u32;
                            let si = ((sy * w + sx) * 3) as usize;
                            cost += rgb[ni].abs_diff(rgb[si]) as u32
                                + rgb[ni + 1].abs_diff(rgb[si + 1]) as u32
                                + rgb[ni + 2].abs_diff(rgb[si + 2]) as u32;
                            compared += 1;
                        }
                    }
                }
                // Slight spatial proximity bias so skin matches skin and hoodie matches hoodie
                let dist_pen = (fx.abs_diff(cx) + fy.abs_diff(cy)) / 2;
                let score = if compared > 0 {
                    (cost / compared) + dist_pen
                } else {
                    dist_pen
                };
                if score < best_cost {
                    best_cost = score;
                    let ci = ((cy * w + cx) * 3) as usize;
                    best_rgb = [rgb[ci], rgb[ci + 1], rgb[ci + 2]];
                }
            }
            updates.push((fx, fy, best_rgb));
        }

        for (fx, fy, col) in updates {
            let di = ((fy * w + fx) * 3) as usize;
            rgb[di] = col[0];
            rgb[di + 1] = col[1];
            rgb[di + 2] = col[2];
            filled[(fy * w + fx) as usize] = 0;
        }
    }
}

/// Optional pluggable hook to invoke upstream `YaoFANGUK/video-subtitle-remover` via `uv`.
fn run_upstream_vsr_uv(
    video_path: &Path,
    out_video_path: &Path,
    mut on_progress: Option<&mut dyn FnMut(f32, &str)>,
) -> Result<PathBuf> {
    let vsr_dir = crate::model::data_dir().join("vsr-upstream");
    let main_py = vsr_dir.join("backend").join("main.py");
    if !main_py.exists() {
        return Err(anyhow!(
            "Backend opcional YaoFANGUK/video-subtitle-remover não encontrado em {}. Clone o repo lá ou use o modo nativo MI-GAN / LaMa ONNX.",
            vsr_dir.display()
        ));
    }
    if let Some(ref mut cb) = on_progress {
        cb(0.15, "Executando YaoFANGUK/video-subtitle-remover via uv...");
    }
    let status = Command::new("uv")
        .args(["run", "--python", "3.11"])
        .arg(&main_py)
        .arg(video_path)
        .current_dir(&vsr_dir)
        .status()
        .context("Falha ao invocar uv para VSR upstream")?;
    if !status.success() {
        return Err(anyhow!("VSR upstream encerrou com código {:?}", status.code()));
    }
    let stem = video_path.file_stem().unwrap_or_default().to_string_lossy();
    let expected = video_path.with_file_name(format!("{}_no_sub.mp4", stem));
    if expected.exists() {
        fs::rename(&expected, out_video_path)?;
        return Ok(out_video_path.to_path_buf());
    }
    Err(anyhow!(
        "Arquivo de saída do VSR upstream ({}) não encontrado.",
        expected.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::RgbaColor;

    #[test]
    fn test_tight_t_mask_preserves_corners_and_patchmatch_fills() {
        let w = 80u32;
        let h = 80u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for i in 0..(w * h) as usize {
            rgb[i * 3] = 24;
            rgb[i * 3 + 1] = 44;
            rgb[i * 3 + 2] = 84;
        }
        // T-shaped two-line subtitle: wide top line [10..70, 20..32], narrow bottom line [30..50, 36..48]
        for y in 20..32 {
            for x in 10..70 {
                let idx = ((y * w + x) * 3) as usize;
                rgb[idx] = 250;
                rgb[idx + 1] = 250;
                rgb[idx + 2] = 250;
            }
        }
        for y in 36..48 {
            for x in 30..50 {
                let idx = ((y * w + x) * 3) as usize;
                rgb[idx] = 250;
                rgb[idx + 1] = 250;
                rgb[idx + 2] = 250;
            }
        }
        let ev = SubtitleEvent {
            id: 1,
            start_ms: 0,
            end_ms: 2000,
            raw_text: "19 year olds in\n2025".into(),
            translated_text: String::new(),
            confidence: 0.99,
            bbox_px: Some([10, 20, 70, 48]),
            line_bboxes_px: vec![[10, 20, 70, 32], [30, 36, 50, 48]],
            estimated_font_px: Some(24.0),
            fg_color: Some(RgbaColor::new(250, 250, 250, 255)),
            bold_original: Some(true),
            has_box_bg: true,
            box_bg_color: None,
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
            reveal_steps: Vec::new(),
            dub_script: String::new(),
            dub_emotion: None,
            dub_enabled: true,
        };
        let (mask, bbox_opt) = build_tight_text_mask(&rgb, w, h, &[&ev], 2, false);
        let bbox = bbox_opt.unwrap();
        // Corner beside narrow bottom line (x=12, y=42) MUST stay unmasked (preserves fingers/chin!)
        assert_eq!(mask[(42 * w + 12) as usize], 0);
        // Inside narrow bottom line (x=40, y=42) MUST be masked
        assert_eq!(mask[(42 * w + 40) as usize], 1);

        inpaint_mask_patchmatch(&mut rgb, &mask, w, h, bbox);
        let c_idx = ((42 * w + 40) * 3) as usize;
        assert!(rgb[c_idx] < 40, "expected dark blue fill, got {}", rgb[c_idx]);
        assert!(rgb[c_idx + 2] > 70 && rgb[c_idx + 2] < 95);
    }

    #[test]
    fn test_color_gated_pill_erasure_preserves_adjacent_skin() {
        let w = 80u32;
        let h = 80u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        // Skin-toned background (finger/chin) everywhere
        for i in 0..(w * h) as usize {
            rgb[i * 3] = 215;
            rgb[i * 3 + 1] = 175;
            rgb[i * 3 + 2] = 155;
        }
        // Black TikTok pill [20..60, 25..45] surrounding inner letter bbox [28..52, 30..40]
        for y in 25..45 {
            for x in 20..60 {
                let idx = ((y * w + x) * 3) as usize;
                rgb[idx] = 10;
                rgb[idx + 1] = 10;
                rgb[idx + 2] = 12;
            }
        }
        let ev = SubtitleEvent {
            id: 1,
            start_ms: 0,
            end_ms: 2000,
            raw_text: "2025".into(),
            translated_text: String::new(),
            confidence: 0.99,
            bbox_px: Some([28, 30, 52, 40]),
            line_bboxes_px: vec![[28, 30, 52, 40]],
            estimated_font_px: Some(24.0),
            fg_color: Some(RgbaColor::new(255, 255, 255, 255)),
            bold_original: Some(true),
            has_box_bg: true,
            box_bg_color: Some(RgbaColor::new(10, 10, 12, 255)),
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
            reveal_steps: Vec::new(),
            dub_script: String::new(),
            dub_emotion: None,
            dub_enabled: true,
        };
        let (mask, _) = build_tight_text_mask(&rgb, w, h, &[&ev], 2, true);
        // Black pill border pixel (x=22, y=35) MUST be masked
        assert_eq!(mask[(35 * w + 22) as usize], 1);
        // Adjacent skin pixel just outside pill (x=14, y=35) MUST remain unmasked
        assert_eq!(mask[(35 * w + 14) as usize], 0);
    }
}
