use crate::llm::{download_file_streaming, DownloadProgress};
use crate::model::{
    onnx_models_dir, runtime_dir, OcrScriptPack, RevealStep, RgbaColor, RoiBox, RoiKind,
    SubtitleEvent, TextAlign, VideoInfo,
};
use anyhow::{anyhow, Context, Result};
use flate2::read::GzDecoder;
use image::{imageops::FilterType, RgbImage};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use tar::Archive;

const FALLBACK_ORT_LINUX_X64_URL: &str =
    "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz";

const PPOCR_DET_URL: &str =
    "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx";
const PPOCR_REC_CJK_URL: &str =
    "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx";
const PPOCR_REC_EN_URL: &str =
    "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv3/en_PP-OCRv3_rec_infer.onnx";

const PPOCR_DICT_CJK_URL: &str =
    "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/ppocr_keys_v1.txt";
const PPOCR_DICT_EN_URL: &str =
    "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/en_dict.txt";

static ORT_ENV: OnceLock<Result<Arc<Environment>, String>> = OnceLock::new();

pub fn ort_runtime_dir() -> PathBuf {
    runtime_dir().join("onnxruntime")
}

pub fn find_onnxruntime_lib() -> Option<PathBuf> {
    let dir = ort_runtime_dir();
    if dir.exists() {
        if let Some(p) = find_so_recursive(&dir) {
            return Some(p);
        }
    }
    // Check common system paths as fallback
    for candidate in [
        "/usr/lib/libonnxruntime.so",
        "/usr/lib64/libonnxruntime.so",
        "/usr/local/lib/libonnxruntime.so",
    ] {
        let p = PathBuf::from(candidate);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn find_so_recursive(dir: &Path) -> Option<PathBuf> {
    let mut fallback = None;
    for entry in fs::read_dir(dir).ok()?.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if let Some(f) = find_so_recursive(&p) {
                return Some(f);
            }
        } else if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
            if name == "libonnxruntime.so" {
                return Some(p);
            }
            if name.starts_with("libonnxruntime.so.") && fallback.is_none() {
                fallback = Some(p);
            }
        }
    }
    fallback
}

#[derive(Deserialize)]
struct GhRelease {
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Deserialize)]
struct GhAsset {
    #[serde(default)]
    name: String,
    #[serde(default)]
    browser_download_url: String,
}

fn resolve_ort_linux_x64_url() -> String {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(10)))
        .build()
        .into();

    if let Ok(mut resp) = agent
        .get("https://api.github.com/repos/microsoft/onnxruntime/releases/latest")
        .header("User-Agent", "clip-auto-translate/0.1.0")
        .call()
    {
        if let Ok(body) = resp.body_mut().read_to_string() {
            if let Ok(rel) = serde_json::from_str::<GhRelease>(&body) {
                for asset in rel.assets {
                    if asset.name.starts_with("onnxruntime-linux-x64-")
                        && !asset.name.contains("gpu")
                        && asset.name.ends_with(".tgz")
                    {
                        return asset.browser_download_url;
                    }
                }
            }
        }
    }
    FALLBACK_ORT_LINUX_X64_URL.to_string()
}

pub fn ensure_onnxruntime_lib(progress: Option<Arc<DownloadProgress>>) -> Result<PathBuf> {
    if let Some(found) = find_onnxruntime_lib() {
        return Ok(found);
    }
    let dir = ort_runtime_dir();
    fs::create_dir_all(&dir)?;
    let url = resolve_ort_linux_x64_url();
    let archive_path = dir.join("onnxruntime.tgz");
    download_file_streaming(&url, &archive_path, progress)?;

    let tgz = File::open(&archive_path)?;
    let dec = GzDecoder::new(tgz);
    let mut archive = Archive::new(dec);
    archive.unpack(&dir)?;
    let _ = fs::remove_file(&archive_path);

    find_onnxruntime_lib()
        .ok_or_else(|| anyhow!("libonnxruntime.so não encontrada após extração em {}", dir.display()))
}

/// Initialize the dynamic ONNX Runtime library once per process and return the shared `Environment`.
pub fn init_ort_dynamic(progress: Option<Arc<DownloadProgress>>) -> Result<Arc<Environment>> {
    let res = ORT_ENV.get_or_init(|| {
        let lib_path = ensure_onnxruntime_lib(progress).map_err(|e| e.to_string())?;
        let env = ort::init_from(&lib_path)
            .map_err(|e| format!("Falha ao carregar {}: {}", lib_path.display(), e))?
            .with_name("clip-auto-translate")
            .build()
            .map_err(|e| format!("Falha ao construir ambiente ONNX Runtime: {}", e))?;
        Ok(Arc::new(env))
    });
    match res {
        Ok(env) => Ok(Arc::clone(env)),
        Err(e) => Err(anyhow!("{}", e)),
    }
}

pub fn det_model_path() -> PathBuf {
    onnx_models_dir().join("ch_PP-OCRv4_det_infer.onnx")
}

pub fn rec_model_path(script: OcrScriptPack) -> PathBuf {
    match script {
        OcrScriptPack::Latin => onnx_models_dir().join("en_PP-OCRv3_rec_infer.onnx"),
        OcrScriptPack::CjkMultilingual => onnx_models_dir().join("ch_PP-OCRv4_rec_infer.onnx"),
    }
}

pub fn dict_file_path(script: OcrScriptPack) -> PathBuf {
    match script {
        OcrScriptPack::Latin => onnx_models_dir().join("en_dict.txt"),
        OcrScriptPack::CjkMultilingual => onnx_models_dir().join("ppocr_keys_v1.txt"),
    }
}

pub fn are_ocr_models_installed(script: OcrScriptPack) -> bool {
    let det_ok = fs::metadata(det_model_path())
        .map(|m| m.is_file() && m.len() > 500_000)
        .unwrap_or(false);
    let rec_ok = fs::metadata(rec_model_path(script))
        .map(|m| m.is_file() && m.len() > 500_000)
        .unwrap_or(false);
    det_ok && rec_ok
}

pub fn ensure_ocr_models(
    script: OcrScriptPack,
    progress: Option<Arc<DownloadProgress>>,
) -> Result<(PathBuf, PathBuf)> {
    let det_p = det_model_path();
    if !fs::metadata(&det_p)
        .map(|m| m.is_file() && m.len() > 500_000)
        .unwrap_or(false)
    {
        download_file_streaming(PPOCR_DET_URL, &det_p, progress.clone())?;
    }

    let rec_p = rec_model_path(script);
    if !fs::metadata(&rec_p)
        .map(|m| m.is_file() && m.len() > 500_000)
        .unwrap_or(false)
    {
        let rec_url = match script {
            OcrScriptPack::Latin => PPOCR_REC_EN_URL,
            OcrScriptPack::CjkMultilingual => PPOCR_REC_CJK_URL,
        };
        download_file_streaming(rec_url, &rec_p, progress)?;
    }

    Ok((det_p, rec_p))
}

fn load_rec_dictionary(session: &Session, script: OcrScriptPack) -> Result<Vec<String>> {
    // RapidOCR ONNX models embed the character list inside model metadata under key "character".
    if let Ok(meta) = session.metadata() {
        if let Some(char_str) = meta.custom("character") {
            let mut dict = vec![String::new()]; // index 0 = CTC blank
            for line in char_str.lines() {
                dict.push(line.to_string());
            }
            dict.push(" ".to_string());
            if dict.len() > 30 {
                return Ok(dict);
            }
        }
    }

    // Fallback: download standard PaddleOCR dictionary file
    let dict_path = dict_file_path(script);
    if !dict_path.exists() {
        let url = match script {
            OcrScriptPack::Latin => PPOCR_DICT_EN_URL,
            OcrScriptPack::CjkMultilingual => PPOCR_DICT_CJK_URL,
        };
        download_file_streaming(url, &dict_path, None)?;
    }
    let raw = fs::read_to_string(&dict_path)
        .with_context(|| format!("Falha ao ler dicionário OCR {}", dict_path.display()))?;
    let mut dict = vec![String::new()]; // CTC blank at 0
    for line in raw.lines() {
        dict.push(line.to_string());
    }
    dict.push(" ".to_string());
    Ok(dict)
}

#[derive(Debug, Clone)]
struct FrameOcrDetection {
    bbox: [u32; 4],
    text: String,
    confidence: f32,
}

#[derive(Debug, Clone)]
struct FrameTextBlock {
    bbox: [u32; 4],
    line_bboxes: Vec<[u32; 4]>,
    text: String,
    confidence: f32,
    estimated_font_px: f32,
    fg_color: Option<RgbaColor>,
    bold_original: bool,
    has_box_bg: bool,
    box_bg_color: Option<RgbaColor>,
    block_label: String,
    frame_pixel_mad: Option<f32>,
}

/// Run PP-OCR ONNX across sampled video frames, returning consolidated `SubtitleEvent`s with `bbox_px`.
/// Sessions are dropped immediately on function return so VRAM/RAM are released completely.
pub fn run_video_ocr(
    video_path: &Path,
    info: &VideoInfo,
    script: OcrScriptPack,
    sample_fps: f32,
    rois: &[RoiBox],
    mut on_progress: Option<&mut dyn FnMut(f32, &str)>,
    cancelled: Option<Arc<AtomicBool>>,
) -> Result<Vec<SubtitleEvent>> {
    if let Some(ref mut cb) = on_progress {
        cb(0.02, "Preparando ONNX Runtime e modelos PP-OCR...");
    }
    let env = init_ort_dynamic(None)?;
    let (det_path, rec_path) = ensure_ocr_models(script, None)?;

    let mut det_session = Session::builder(&env)
        .map_err(|e| anyhow!("{}", e))?
        .with_intra_threads(4)
        .map_err(|e| anyhow!("{}", e))?
        .commit_from_file(&det_path)
        .map_err(|e| anyhow!("Falha ao carregar {}: {}", det_path.display(), e))?;

    let mut rec_session = Session::builder(&env)
        .map_err(|e| anyhow!("{}", e))?
        .with_intra_threads(4)
        .map_err(|e| anyhow!("{}", e))?
        .commit_from_file(&rec_path)
        .map_err(|e| anyhow!("Falha ao carregar {}: {}", rec_path.display(), e))?;

    let dict = load_rec_dictionary(&rec_session, script)?;

    let w = info.width.max(16);
    let h = info.height.max(16);
    // Adaptive sampling for short/rapid-caption clips (CapCut/Reels/Shorts) when default <= 2.1 fps
    let eff_fps = if sample_fps <= 2.1 && info.duration_sec <= 20.0 {
        4.0
    } else if sample_fps <= 2.1 && info.duration_sec <= 45.0 {
        3.0
    } else {
        sample_fps
    }
    .clamp(0.5, 6.0);
    let est_frames = ((info.duration_sec.max(1.0) * eff_fps as f64).ceil() as usize).max(1);
    let frame_bytes = (w as usize) * (h as usize) * 3;

    if let Some(ref mut cb) = on_progress {
        cb(0.08, "Decodificando quadros para detecção OCR...");
    }

    let mut child = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(video_path)
        .args([
            "-vf",
            &format!("fps={:.3}", eff_fps),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("Falha ao iniciar ffmpeg para extração de quadros OCR")?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("stdout do ffmpeg indisponível"))?;

    let mut buf = vec![0u8; frame_bytes];
    let mut frame_idx: usize = 0;
    let mut prev_img: Option<RgbImage> = None;
    let mut timeline_samples: Vec<(u64, Vec<FrameTextBlock>)> = Vec::new();

    loop {
        if cancelled
            .as_ref()
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(false)
        {
            let _ = child.kill();
            let _ = child.wait();
            return Err(anyhow!("OCR cancelado pelo usuário."));
        }
        if stdout.read_exact(&mut buf).is_err() {
            break;
        }
        let ts_ms = ((frame_idx as f64 / eff_fps as f64) * 1000.0).round() as u64;
        if let Some(img) = RgbImage::from_raw(w, h, buf.clone()) {
            let dets =
                detect_and_recognize_frame(&mut det_session, &mut rec_session, &dict, &img, rois)?;
            let mut blocks = cluster_frame_detections(&dets, &img);
            if let Some(ref p_img) = prev_img {
                for blk in &mut blocks {
                    blk.frame_pixel_mad =
                        compute_text_pixel_mad(p_img, &img, &blk.line_bboxes, blk.fg_color);
                }
            }
            timeline_samples.push((ts_ms, blocks));
            prev_img = Some(img);
        }
        frame_idx += 1;
        if let Some(ref mut cb) = on_progress {
            let frac = (0.10 + 0.76 * (frame_idx as f32 / est_frames as f32)).min(0.86);
            cb(frac, &format!("OCR analisando quadro {}/~{}...", frame_idx, est_frames));
        }
    }

    let _ = child.wait();
    // Explicitly drop ONNX sessions to release memory immediately
    drop(det_session);
    drop(rec_session);

    let step_ms = (1000.0 / eff_fps as f64).round() as u64;
    let mut events = consolidate_ocr_timeline(&timeline_samples, step_ms, h);

    // Pass 1.5: Native-FPS frame-exact boundary & incremental reveal snapping
    if !events.is_empty() && info.fps >= 5.0 && info.duration_sec <= 600.0 {
        if let Some(ref mut cb) = on_progress {
            cb(0.88, "Refinando bordas frame-a-frame...");
        }
        let _ = apply_physical_pre_arbitration(&mut events, info.width, info.height);
        let _ = refine_event_boundaries_frame_exact(
            video_path,
            info,
            step_ms,
            &mut events,
            cancelled.as_deref(),
        );
        clamp_overlapping_same_slot_ends(&mut events);
    }

    if let Some(ref mut cb) = on_progress {
        cb(1.0, &format!("OCR concluído: {} legendas detectadas.", events.len()));
    }
    Ok(events)
}

fn detect_and_recognize_frame(
    det_session: &mut Session,
    rec_session: &mut Session,
    dict: &[String],
    img: &RgbImage,
    rois: &[RoiBox],
) -> Result<Vec<FrameOcrDetection>> {
    let orig_w = img.width();
    let orig_h = img.height();

    // DBNet resize: cap long side at 960 and snap both dims to multiples of 32
    let limit = 960.0_f32;
    let max_side = orig_w.max(orig_h) as f32;
    let ratio = if max_side > limit { limit / max_side } else { 1.0 };
    let mut rw = ((orig_w as f32 * ratio) / 32.0).round().max(1.0) as u32 * 32;
    let mut rh = ((orig_h as f32 * ratio) / 32.0).round().max(1.0) as u32 * 32;
    rw = rw.max(32);
    rh = rh.max(32);

    let resized = image::imageops::resize(img, rw, rh, FilterType::Triangle);
    let mean = [0.485_f32, 0.456, 0.406];
    let std_dev = [0.229_f32, 0.224, 0.225];
    let hw = (rw * rh) as usize;
    let mut input_data = vec![0.0_f32; 3 * hw];

    // PaddleOCR uses BGR order for DBNet normalization
    for (idx, px) in resized.pixels().enumerate() {
        let b = (px[2] as f32 / 255.0 - mean[0]) / std_dev[0];
        let g = (px[1] as f32 / 255.0 - mean[1]) / std_dev[1];
        let r = (px[0] as f32 / 255.0 - mean[2]) / std_dev[2];
        input_data[idx] = b;
        input_data[hw + idx] = g;
        input_data[2 * hw + idx] = r;
    }

    let tensor = Tensor::from_array(([1usize, 3, rh as usize, rw as usize], input_data))?;
    let outputs = det_session.run(ort::inputs![tensor])?;
    let (_shape, prob_data) = outputs[0].try_extract_tensor::<f32>()?;

    let min_box_w = ((orig_h as f32) * 0.010).max(8.0) as u32;
    let min_box_h = ((orig_h as f32) * 0.013).max(11.0) as u32;
    let raw_boxes = extract_dbnet_boxes(prob_data, rw as usize, rh as usize, orig_w, orig_h);
    let filtered_boxes: Vec<[u32; 4]> = raw_boxes
        .into_iter()
        .filter(|b| {
            let bw = b[2].saturating_sub(b[0]);
            let bh = b[3].saturating_sub(b[1]);
            bw >= min_box_w && bh >= min_box_h && bbox_passes_rois(*b, orig_w, orig_h, rois)
        })
        .collect();

    let mut results = Vec::new();
    for bbox in filtered_boxes {
        if let Ok((text, conf)) = recognize_crop(rec_session, dict, img, bbox) {
            if !text.trim().is_empty() && conf >= 0.45 {
                results.push(FrameOcrDetection {
                    bbox,
                    text: text.trim().to_string(),
                    confidence: conf,
                });
            }
        }
    }

    // Sort top-to-bottom, left-to-right
    results.sort_by_key(|d| (d.bbox[1] / 16, d.bbox[0]));
    Ok(results)
}

fn extract_dbnet_boxes(
    prob: &[f32],
    w: usize,
    h: usize,
    orig_w: u32,
    orig_h: u32,
) -> Vec<[u32; 4]> {
    let thresh = 0.30_f32;
    let box_thresh = 0.50_f32;
    let mut visited = vec![false; w * h];
    let mut boxes = Vec::new();
    let mut queue = VecDeque::new();

    for y in 0..h {
        for x in 0..w {
            let start_idx = y * w + x;
            if visited[start_idx] || prob[start_idx] < thresh {
                continue;
            }
            visited[start_idx] = true;
            queue.clear();
            queue.push_back((x, y));

            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;
            let mut sum_prob = 0.0_f32;
            let mut count = 0usize;

            while let Some((cx, cy)) = queue.pop_front() {
                let idx = cy * w + cx;
                sum_prob += prob[idx];
                count += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                        let nidx = (ny as usize) * w + (nx as usize);
                        if !visited[nidx] && prob[nidx] >= thresh {
                            visited[nidx] = true;
                            queue.push_back((nx as usize, ny as usize));
                        }
                    }
                }
            }

            let bw = max_x - min_x + 1;
            let bh = max_y - min_y + 1;
            if count < 12 || bw < 6 || bh < 4 {
                continue;
            }
            let mean_score = sum_prob / count as f32;
            if mean_score < box_thresh {
                continue;
            }

            // DBNet unclip expansion (~25% padding vertically & horizontally)
            let pad_x = ((bh as f32) * 0.45).round() as usize;
            let pad_y = ((bh as f32) * 0.35).round() as usize;
            let ux0 = min_x.saturating_sub(pad_x);
            let uy0 = min_y.saturating_sub(pad_y);
            let ux1 = (max_x + pad_x).min(w - 1);
            let uy1 = (max_y + pad_y).min(h - 1);

            let sx = orig_w as f32 / w as f32;
            let sy = orig_h as f32 / h as f32;
            let ox0 = ((ux0 as f32 * sx).floor() as u32).min(orig_w.saturating_sub(1));
            let oy0 = ((uy0 as f32 * sy).floor() as u32).min(orig_h.saturating_sub(1));
            let ox1 = ((ux1 as f32 * sx).ceil() as u32).min(orig_w);
            let oy1 = ((uy1 as f32 * sy).ceil() as u32).min(orig_h);

            if ox1 > ox0 + 8 && oy1 > oy0 + 6 {
                boxes.push([ox0, oy0, ox1, oy1]);
            }
        }
    }

    boxes
}

fn bbox_passes_rois(bbox: [u32; 4], w: u32, h: u32, rois: &[RoiBox]) -> bool {
    let cx = ((bbox[0] + bbox[2]) as f32 * 0.5) / w.max(1) as f32;
    let cy = ((bbox[1] + bbox[3]) as f32 * 0.5) / h.max(1) as f32;

    // Exclude boxes take precedence
    for r in rois.iter().filter(|r| r.kind == RoiKind::Exclude) {
        if r.contains_center(cx, cy) {
            return false;
        }
    }
    // If any Include ROI is defined, the detection center must fall inside at least one
    let includes: Vec<&RoiBox> = rois.iter().filter(|r| r.kind == RoiKind::Include).collect();
    if !includes.is_empty() {
        return includes.iter().any(|r| r.contains_center(cx, cy));
    }
    true
}

fn recognize_crop(
    rec_session: &mut Session,
    dict: &[String],
    img: &RgbImage,
    bbox: [u32; 4],
) -> Result<(String, f32)> {
    let [x0, y0, x1, y1] = bbox;
    let cw = x1.saturating_sub(x0).max(2);
    let ch = y1.saturating_sub(y0).max(2);
    let crop = image::imageops::crop_imm(img, x0, y0, cw, ch).to_image();

    let target_h: u32 = 48;
    let ratio = cw as f32 / ch as f32;
    let target_w = ((target_h as f32 * ratio).ceil() as u32).clamp(32, 1280);
    let resized = image::imageops::resize(&crop, target_w, target_h, FilterType::Triangle);

    let hw = (target_w * target_h) as usize;
    let mut input = vec![0.0_f32; 3 * hw];
    for (idx, px) in resized.pixels().enumerate() {
        // Normalize [0..255] -> [-1.0..1.0] in BGR order
        input[idx] = (px[2] as f32 / 255.0 - 0.5) / 0.5;
        input[hw + idx] = (px[1] as f32 / 255.0 - 0.5) / 0.5;
        input[2 * hw + idx] = (px[0] as f32 / 255.0 - 0.5) / 0.5;
    }

    let tensor = Tensor::from_array(([1usize, 3, target_h as usize, target_w as usize], input))?;
    let outputs = rec_session.run(ort::inputs![tensor])?;
    let (shape, logits) = outputs[0].try_extract_tensor::<f32>()?;
    if shape.len() < 3 {
        return Ok((String::new(), 0.0));
    }
    let seq_len = shape[1] as usize;
    let num_classes = shape[2] as usize;

    let mut text = String::new();
    let mut prev_idx = 0usize;
    let mut conf_sum = 0.0_f32;
    let mut conf_cnt = 0usize;

    for t in 0..seq_len {
        let base = t * num_classes;
        let slice = &logits[base..base + num_classes];
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in slice.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        if best_i != 0 && best_i != prev_idx {
            if let Some(ch) = dict.get(best_i) {
                text.push_str(ch);
                conf_sum += best_v.clamp(0.0, 1.0);
                conf_cnt += 1;
            }
        }
        prev_idx = best_i;
    }

    let avg_conf = if conf_cnt > 0 {
        conf_sum / conf_cnt as f32
    } else {
        0.0
    };
    Ok((text, avg_conf))
}

/// Merge horizontally adjacent detections sitting on the same baseline (e.g. narrow leading `"I"`
/// separated from `"just learned..."` by DBNet).
fn merge_same_line_detections(dets: &[FrameOcrDetection]) -> Vec<FrameOcrDetection> {
    if dets.len() <= 1 {
        return dets.to_vec();
    }
    let mut sorted = dets.to_vec();
    sorted.sort_by_key(|d| (d.bbox[1], d.bbox[0]));

    let mut lines: Vec<FrameOcrDetection> = Vec::with_capacity(sorted.len());
    for det in sorted {
        let mut merged = false;
        let det_h = det.bbox[3].saturating_sub(det.bbox[1]).max(6) as f32;
        for existing in &mut lines {
            let ex_h = existing.bbox[3].saturating_sub(existing.bbox[1]).max(6) as f32;
            let height_ratio = ex_h.max(det_h) / ex_h.min(det_h).max(1.0);
            if height_ratio > 1.45 {
                continue;
            }
            let inter_y0 = existing.bbox[1].max(det.bbox[1]);
            let inter_y1 = existing.bbox[3].min(det.bbox[3]);
            let v_overlap = inter_y1.saturating_sub(inter_y0) as f32;
            if v_overlap < ex_h.min(det_h) * 0.50 {
                continue;
            }
            let avg_h = (ex_h + det_h) * 0.5;
            let (left, right) = if existing.bbox[0] <= det.bbox[0] {
                (existing.bbox, det.bbox)
            } else {
                (det.bbox, existing.bbox)
            };
            let h_gap = right[0].saturating_sub(left[2]) as f32;
            if h_gap <= avg_h * 1.45 {
                let w_ex = existing.text.chars().count().max(1) as f32;
                let w_det = det.text.chars().count().max(1) as f32;
                existing.confidence =
                    (existing.confidence * w_ex + det.confidence * w_det) / (w_ex + w_det);
                if existing.bbox[0] <= det.bbox[0] {
                    existing.text = format!("{} {}", existing.text.trim(), det.text.trim());
                } else {
                    existing.text = format!("{} {}", det.text.trim(), existing.text.trim());
                }
                existing.bbox = [
                    existing.bbox[0].min(det.bbox[0]),
                    existing.bbox[1].min(det.bbox[1]),
                    existing.bbox[2].max(det.bbox[2]),
                    existing.bbox[3].max(det.bbox[3]),
                ];
                merged = true;
                break;
            }
        }
        if !merged {
            lines.push(det);
        }
    }
    lines
}

/// Cluster individual OCR line detections on a single frame into spatially independent text blocks
/// (e.g., separating a centered meme/title box from spoken subtitles at the bottom).
fn cluster_frame_detections(dets: &[FrameOcrDetection], img: &RgbImage) -> Vec<FrameTextBlock> {
    if dets.is_empty() {
        return Vec::new();
    }
    let h = img.height().max(1);

    // Pre-merge horizontally adjacent word boxes on the same baseline
    let mut sorted = merge_same_line_detections(dets);
    sorted.sort_by_key(|d| (d.bbox[1], d.bbox[0]));

    let mut groups: Vec<Vec<FrameOcrDetection>> = Vec::new();
    for det in sorted {
        let mut best_group: Option<usize> = None;
        for (gi, grp) in groups.iter().enumerate() {
            if belongs_to_same_block(grp, &det, img) {
                best_group = Some(gi);
                break;
            }
        }
        if let Some(gi) = best_group {
            groups[gi].push(det);
        } else {
            groups.push(vec![det]);
        }
    }

    groups
        .into_iter()
        .map(|mut grp| {
            grp.sort_by_key(|d| (d.bbox[1] / 12, d.bbox[0]));
            let union_bbox = grp.iter().fold(grp[0].bbox, |acc, d| {
                [
                    acc[0].min(d.bbox[0]),
                    acc[1].min(d.bbox[1]),
                    acc[2].max(d.bbox[2]),
                    acc[3].max(d.bbox[3]),
                ]
            });
            let line_bboxes: Vec<[u32; 4]> = grp.iter().map(|d| d.bbox).collect();
            let mut heights: Vec<f32> = grp
                .iter()
                .map(|d| d.bbox[3].saturating_sub(d.bbox[1]) as f32)
                .collect();
            heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let median_h = heights[heights.len() / 2];
            // Calibrated in visual EM pixels (`cap_height ≈ 0.714 * EM`); `ass.rs` multiplies by
            // `libass_font_scale_factor` so both fast preview and `libass` match original cap height 1:1.
            let estimated_font_px = (median_h * 1.32).clamp(18.0, 240.0);

            let (has_box_bg, box_bg_color) = detect_backdrop_box(img, union_bbox);
            let fg_color = sample_text_fg_color(img, &line_bboxes, union_bbox);
            let bold_original = median_h >= (h as f32 * 0.032) || has_box_bg;
            let cy_norm = ((union_bbox[1] + union_bbox[3]) as f32 * 0.5) / h as f32;
            let block_label = if cy_norm < 0.33 {
                "Topo".to_string()
            } else if cy_norm < 0.67 {
                "Centro".to_string()
            } else {
                "Rodapé".to_string()
            };

            let text = grp
                .iter()
                .map(|d| d.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            let avg_conf = grp.iter().map(|d| d.confidence).sum::<f32>() / grp.len() as f32;

            FrameTextBlock {
                bbox: union_bbox,
                line_bboxes,
                text,
                confidence: avg_conf,
                estimated_font_px,
                fg_color,
                bold_original,
                has_box_bg,
                box_bg_color,
                block_label,
                frame_pixel_mad: None,
            }
        })
        .collect()
}

/// Compute temporal luminance Mean Absolute Difference (0..255) specifically on the letter-stroke
/// pixels inside `line_bboxes` between two consecutive OCR frames.
/// Digital overlay captions stay pixel-locked (`MAD ~ 0..5`) even when the person behind moves,
/// whereas printed shirt/prop text shifts/folds with the subject (`MAD >= 13+`).
pub fn compute_text_pixel_mad(
    prev: &RgbImage,
    curr: &RgbImage,
    line_bboxes: &[[u32; 4]],
    fg_color: Option<RgbaColor>,
) -> Option<f32> {
    let w = prev.width().min(curr.width());
    let h = prev.height().min(curr.height());
    let mut samples: Vec<(f32, f32)> = Vec::new();

    for &[x0, y0, x1, y1] in line_bboxes {
        for y in (y0..y1.min(h)).step_by(2) {
            for x in (x0..x1.min(w)).step_by(2) {
                let c = curr.get_pixel(x, y).0;
                let p = prev.get_pixel(x, y).0;
                let cl = 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32;
                let pl = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                samples.push((cl, (cl - pl).abs()));
            }
        }
    }
    if samples.len() < 16 {
        return None;
    }

    samples.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let k = (samples.len() / 4).max(4);
    let bright_letters = fg_color
        .map(|c| (0.299 * c.r as f32 + 0.587 * c.g as f32 + 0.114 * c.b as f32) >= 128.0)
        .unwrap_or(true);
    let stroke_slice = if bright_letters {
        &samples[samples.len() - k..]
    } else {
        &samples[..k]
    };
    let mean_mad = stroke_slice.iter().map(|(_, d)| *d).sum::<f32>() / stroke_slice.len() as f32;
    Some(mean_mad)
}

/// Classify a single OCR line's text-on-background polarity:
/// `Some(true)` = dark text on bright box (e.g. white shirt error dialog),
/// `Some(false)` = bright text on dark/outlined background (e.g. standard white caption),
/// `None` = ambiguous / low contrast.
fn line_is_dark_on_light(img: &RgbImage, bbox: [u32; 4]) -> Option<bool> {
    let w = img.width();
    let h = img.height();
    let [x0, y0, x1, y1] = bbox;
    if x1 <= x0 + 6 || y1 <= y0 + 6 || w == 0 || h == 0 {
        return None;
    }
    let x1c = x1.saturating_sub(1).min(w - 1);
    let y1c = y1.saturating_sub(1).min(h - 1);
    let mut border_sum = 0.0f32;
    let mut border_cnt = 0u32;
    for x in (x0..=x1c).step_by(2) {
        for y in [y0.min(h - 1), y1c] {
            let p = img.get_pixel(x, y).0;
            border_sum += 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            border_cnt += 1;
        }
    }
    if border_cnt == 0 {
        return None;
    }
    let bg_luma = border_sum / border_cnt as f32;

    let mut interior = Vec::new();
    for y in (y0 + 1..y1c).step_by(2) {
        for x in (x0 + 1..x1c).step_by(2) {
            let p = img.get_pixel(x, y).0;
            interior.push(0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32);
        }
    }
    if interior.len() < 12 {
        return None;
    }
    interior.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p15 = interior[(interior.len() * 15) / 100];
    let p85 = interior[(interior.len() * 85) / 100];

    if bg_luma >= 155.0 && p15 <= 125.0 {
        Some(true) // dark letters on bright white/light box
    } else if p85 >= 180.0 && bg_luma <= 145.0 {
        Some(false) // bright white/yellow letters on darker or dark-outlined background
    } else {
        None
    }
}

fn belongs_to_same_block(grp: &[FrameOcrDetection], cand: &FrameOcrDetection, img: &RgbImage) -> bool {
    let img_w = img.width().max(1);
    let cand_h = cand.bbox[3].saturating_sub(cand.bbox[1]).max(8) as f32;
    let cand_cx = (cand.bbox[0] + cand.bbox[2]) as f32 * 0.5;
    let cand_w = cand.bbox[2].saturating_sub(cand.bbox[0]).max(1) as f32;
    let cand_pol = line_is_dark_on_light(img, cand.bbox);
    let cand_fg_luma = sample_text_fg_color(img, &[cand.bbox], cand.bbox)
        .map(|c| 0.299 * c.r as f32 + 0.587 * c.g as f32 + 0.114 * c.b as f32);

    for existing in grp {
        if let (Some(cp), Some(ep)) = (cand_pol, line_is_dark_on_light(img, existing.bbox)) {
            if cp != ep {
                // Never glue a dark-on-white shirt/dialog print onto a light-on-dark caption!
                continue;
            }
        }
        if let (Some(cl), Some(el)) = (
            cand_fg_luma,
            sample_text_fg_color(img, &[existing.bbox], existing.bbox)
                .map(|c| 0.299 * c.r as f32 + 0.587 * c.g as f32 + 0.114 * c.b as f32),
        ) {
            if (cl - el).abs() >= 70.0 {
                // Opposite letter foreground luminance (e.g. dark shirt text ~85 vs white caption ~250)
                continue;
            }
        }
        let ex_h = existing.bbox[3].saturating_sub(existing.bbox[1]).max(8) as f32;
        let avg_h = (ex_h + cand_h) * 0.5;
        // Vertical gap between the two lines
        let v_gap = if cand.bbox[1] >= existing.bbox[3] {
            (cand.bbox[1] - existing.bbox[3]) as f32
        } else if existing.bbox[1] >= cand.bbox[3] {
            (existing.bbox[1] - cand.bbox[3]) as f32
        } else {
            0.0
        };
        if v_gap > avg_h * 1.45 {
            continue;
        }
        // Horizontal overlap, left-edge alignment, or close center alignment
        let inter_x0 = existing.bbox[0].max(cand.bbox[0]);
        let inter_x1 = existing.bbox[2].min(cand.bbox[2]);
        let overlap_w = inter_x1.saturating_sub(inter_x0) as f32;
        let ex_w = existing.bbox[2].saturating_sub(existing.bbox[0]).max(1) as f32;
        let overlap_ratio = overlap_w / ex_w.min(cand_w);
        let ex_cx = (existing.bbox[0] + existing.bbox[2]) as f32 * 0.5;
        let center_close = (ex_cx - cand_cx).abs() <= img_w as f32 * 0.22;
        let left_aligned = (existing.bbox[0] as f32 - cand.bbox[0] as f32).abs() <= avg_h * 0.85;

        // Font height should be reasonably similar within the same paragraph block.
        // Generous line-spacing (0.90..1.45x height, e.g. tweets/docs) requires tighter height match.
        let height_ratio = ex_h.max(cand_h) / ex_h.min(cand_h).max(1.0);
        if v_gap <= avg_h * 0.90 {
            if (overlap_ratio >= 0.20 || center_close || left_aligned) && height_ratio <= 1.65 {
                return true;
            }
        } else if (left_aligned || center_close || overlap_ratio >= 0.25) && height_ratio <= 1.30 {
            return true;
        }
    }
    false
}

/// Detect whether a text block sits inside a solid/rounded backdrop box (e.g., TikTok/Reels caption box)
/// by comparing the inner perimeter pixels of `bbox` against the outer halo ring.
fn detect_backdrop_box(img: &RgbImage, bbox: [u32; 4]) -> (bool, Option<RgbaColor>) {
    let w = img.width();
    let h = img.height();
    let [x0, y0, x1, y1] = bbox;
    if x1 <= x0 + 8 || y1 <= y0 + 8 {
        return (false, None);
    }

    let mut inner_r = Vec::new();
    let mut inner_g = Vec::new();
    let mut inner_b = Vec::new();
    // Sample 2px inside the top and bottom borders of the bbox
    let top_y = (y0 + 2).min(h - 1);
    let bot_y = y1.saturating_sub(3).min(h - 1);
    for x in (x0 + 2..x1.saturating_sub(2)).step_by(3) {
        for y in [top_y, bot_y] {
            let p = img.get_pixel(x.min(w - 1), y);
            inner_r.push(p[0] as f32);
            inner_g.push(p[1] as f32);
            inner_b.push(p[2] as f32);
        }
    }
    if inner_r.len() < 8 {
        return (false, None);
    }

    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let mr = mean(&inner_r);
    let mg = mean(&inner_g);
    let mb = mean(&inner_b);
    let var = inner_r
        .iter()
        .zip(inner_g.iter())
        .zip(inner_b.iter())
        .map(|((r, g), b)| {
            let dr = r - mr;
            let dg = g - mg;
            let db = b - mb;
            (dr * dr + dg * dg + db * db) / 3.0
        })
        .sum::<f32>()
        / inner_r.len() as f32;
    let std_dev = var.sqrt();

    // Sample outer halo 8px outside the box
    let mut outer_luma = Vec::new();
    let oy_top = y0.saturating_sub(8);
    let oy_bot = (y1 + 8).min(h - 1);
    for x in (x0..x1).step_by(4) {
        for y in [oy_top, oy_bot] {
            let p = img.get_pixel(x.min(w - 1), y);
            outer_luma.push(0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32);
        }
    }
    let inner_luma = 0.299 * mr + 0.587 * mg + 0.114 * mb;
    let outer_mean = if outer_luma.is_empty() {
        inner_luma
    } else {
        mean(&outer_luma)
    };

    if std_dev < 30.0 && (inner_luma - outer_mean).abs() > 26.0 {
        (
            true,
            Some(RgbaColor::new(
                mr.round().clamp(0.0, 255.0) as u8,
                mg.round().clamp(0.0, 255.0) as u8,
                mb.round().clamp(0.0, 255.0) as u8,
                225,
            )),
        )
    } else {
        (false, None)
    }
}

/// Sample the dominant foreground color of the original letters inside `line_bboxes`
/// by comparing the brightest 15% vs darkest 15% interior pixels against the surrounding halo.
pub fn sample_text_fg_color(
    img: &RgbImage,
    line_bboxes: &[[u32; 4]],
    union_bbox: [u32; 4],
) -> Option<RgbaColor> {
    let w = img.width();
    let h = img.height();
    let mut pixels: Vec<(f32, [u8; 3])> = Vec::new();
    for &[x0, y0, x1, y1] in line_bboxes {
        for y in (y0..y1.min(h)).step_by(2) {
            for x in (x0..x1.min(w)).step_by(2) {
                let p = img.get_pixel(x, y).0;
                let luma = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                pixels.push((luma, p));
            }
        }
    }
    if pixels.len() < 16 {
        return None;
    }
    pixels.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let k = (pixels.len() / 7).max(4);
    let avg_rgb = |slice: &[(f32, [u8; 3])]| -> (f32, RgbaColor) {
        let n = slice.len() as f32;
        let r = slice.iter().map(|(_, p)| p[0] as f32).sum::<f32>() / n;
        let g = slice.iter().map(|(_, p)| p[1] as f32).sum::<f32>() / n;
        let b = slice.iter().map(|(_, p)| p[2] as f32).sum::<f32>() / n;
        let l = 0.299 * r + 0.587 * g + 0.114 * b;
        (l, RgbaColor::new(r.round() as u8, g.round() as u8, b.round() as u8, 255))
    };
    let (dark_l, dark_c) = avg_rgb(&pixels[..k]);
    let (bright_l, bright_c) = avg_rgb(&pixels[pixels.len() - k..]);

    // Compare against outer halo luma
    let [ux0, uy0, ux1, uy1] = union_bbox;
    let mut halo_sum = 0.0_f32;
    let mut halo_cnt = 0usize;
    let hy0 = uy0.saturating_sub(6);
    let hy1 = (uy1 + 6).min(h - 1);
    for x in (ux0..ux1.min(w)).step_by(4) {
        for y in [hy0, hy1] {
            let p = img.get_pixel(x, y).0;
            halo_sum += 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            halo_cnt += 1;
        }
    }
    let halo_l = if halo_cnt > 0 {
        halo_sum / halo_cnt as f32
    } else {
        80.0
    };

    if (bright_l - halo_l).abs() >= (dark_l - halo_l).abs() {
        Some(bright_c)
    } else {
        Some(dark_c)
    }
}

fn bbox_iou(a: [u32; 4], b: [u32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    let inter = ix1.saturating_sub(ix0) as f32 * iy1.saturating_sub(iy0) as f32;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = a[2].saturating_sub(a[0]) as f32 * a[3].saturating_sub(a[1]) as f32;
    let area_b = b[2].saturating_sub(b[0]) as f32 * b[3].saturating_sub(b[1]) as f32;
    inter / (area_a + area_b - inter).max(1.0)
}

/// Extract digit signature while normalizing common OCR digit lookalikes adjacent to digits
/// (`l`/`I` -> `1`, `O` -> `0`) so "I9 year olds in 2025" merges with "19 year olds in 2025"
/// while "2005", "2015", "2025", and "2035" stay strictly separate.
fn digits_signature(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::new();
    for (i, &c) in chars.iter().enumerate() {
        let prev_d = i > 0 && chars[i - 1].is_ascii_digit();
        let next_d = i + 1 < chars.len() && chars[i + 1].is_ascii_digit();
        if c.is_ascii_digit() {
            out.push(c);
        } else if (c == 'l' || c == 'I') && (prev_d || next_d) {
            out.push('1');
        } else if (c == 'O' || c == 'o') && (prev_d || next_d) {
            out.push('0');
        }
    }
    out
}

fn normalize_for_prefix(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

/// Compute fuzzy similarity of `shorter` against the best matching prefix of `longer`
/// (tolerating 1-2 OCR typos such as `"Tearned"` vs `"learned"` or missing leading `"I"`).
fn prefix_similarity(shorter: &str, longer: &str) -> f32 {
    let sa: Vec<char> = shorter.chars().collect();
    let sb: Vec<char> = longer.chars().collect();
    if sa.is_empty() || sb.is_empty() {
        return 0.0;
    }
    let slen = sa.len();
    let lo = ((slen as f32 * 0.85).floor() as usize).max(1).min(sb.len());
    let hi = ((slen as f32 * 1.15).ceil() as usize).min(sb.len());
    let mut best = 0.0_f32;
    // Also check offset +2 in `longer` in case a short leading word like `"I "` was missing in `shorter`
    for start in [0usize, 1, 2] {
        if start >= sb.len() {
            break;
        }
        let rem = sb.len() - start;
        let hi_c = hi.min(rem);
        let lo_c = lo.min(hi_c);
        for plen in lo_c..=hi_c {
            let sub: String = sb[start..start + plen].iter().collect();
            let sim = normalized_similarity(shorter, &sub);
            if sim > best {
                best = sim;
            }
        }
    }
    best
}

/// Returns `true` when `longer` is a genuine cumulative/typewriter extension of `shorter`
/// (e.g. `"I just learned"` -> `"I just learned that 1 horse"`), while strictly rejecting
/// in-place substitutions like `"19 year olds in 2005"` -> `"19 year olds in 2015"`.
fn is_cumulative_extension(shorter: &str, longer: &str) -> bool {
    let sn = normalize_for_prefix(shorter);
    let ln = normalize_for_prefix(longer);
    let slen = sn.chars().count();
    let llen = ln.chars().count();
    if slen < 2 || llen < slen + 2 {
        return false;
    }
    let sd = digits_signature(shorter);
    let ld = digits_signature(longer);
    if !ld.starts_with(&sd) {
        return false;
    }
    if prefix_similarity(&sn, &ln) >= 0.76 {
        return true;
    }
    // Also handle when `shorter` captured a 1-char leading word (e.g. `"I just"`) that OCR
    // dropped on later wider crops (`"just learned that..."`)
    if let Some((first_w, rest)) = sn.split_once(' ') {
        if first_w.chars().count() == 1 && rest.chars().count() >= 3 {
            return prefix_similarity(rest, &ln) >= 0.85;
        }
    }
    false
}

/// Compute anchor-aware frame-to-frame bbox displacement (min across top-left, top-right,
/// top-center, and center) so growing left-aligned/centered text stays near 0 px jitter
/// while moving physical scene props still report full motion jitter.
fn anchor_step_jitter(prev: [u32; 4], curr: [u32; 4]) -> f32 {
    let p_tl = (prev[0] as f32, prev[1] as f32);
    let c_tl = (curr[0] as f32, curr[1] as f32);
    let p_tr = (prev[2] as f32, prev[1] as f32);
    let c_tr = (curr[2] as f32, curr[1] as f32);
    let p_cx = (prev[0] + prev[2]) as f32 * 0.5;
    let c_cx = (curr[0] + curr[2]) as f32 * 0.5;
    let p_cy = (prev[1] + prev[3]) as f32 * 0.5;
    let c_cy = (curr[1] + curr[3]) as f32 * 0.5;

    let d_tl = (c_tl.0 - p_tl.0).hypot(c_tl.1 - p_tl.1);
    let d_tr = (c_tr.0 - p_tr.0).hypot(c_tr.1 - p_tr.1);
    let d_tc = (c_cx - p_cx).hypot(c_tl.1 - p_tl.1);
    let d_ctr = (c_cx - p_cx).hypot(c_cy - p_cy);
    d_tl.min(d_tr).min(d_tc).min(d_ctr)
}

fn detect_left_align(line_bboxes: &[[u32; 4]]) -> Option<TextAlign> {
    if line_bboxes.len() < 2 {
        return None;
    }
    let mut heights: Vec<f32> = line_bboxes
        .iter()
        .map(|b| b[3].saturating_sub(b[1]).max(6) as f32)
        .collect();
    heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_h = heights[heights.len() / 2];

    let min_x0 = line_bboxes.iter().map(|b| b[0]).min().unwrap_or(0);
    let max_x0 = line_bboxes.iter().map(|b| b[0]).max().unwrap_or(0);
    let min_w = line_bboxes
        .iter()
        .map(|b| b[2].saturating_sub(b[0]).max(1))
        .min()
        .unwrap_or(1) as f32;
    let max_w = line_bboxes
        .iter()
        .map(|b| b[2].saturating_sub(b[0]).max(1))
        .max()
        .unwrap_or(1) as f32;

    if (max_x0 - min_x0) as f32 <= med_h * 0.50 && max_w / min_w >= 1.30 {
        Some(TextAlign::Left)
    } else {
        None
    }
}

/// Consolidate multi-block frame detections into parallel time-bounded `SubtitleEvent`s.
fn consolidate_ocr_timeline(
    samples: &[(u64, Vec<FrameTextBlock>)],
    step_ms: u64,
    frame_h: u32,
) -> Vec<SubtitleEvent> {
    struct ActiveTrack {
        start_ms: u64,
        last_ms: u64,
        hit_count: usize,
        text: String,
        best_conf: f32,
        bbox: [u32; 4],
        line_bboxes: Vec<[u32; 4]>,
        estimated_font_px: f32,
        fg_color: Option<RgbaColor>,
        bold_original: bool,
        has_box_bg: bool,
        box_bg_color: Option<RgbaColor>,
        block_label: String,
        prev_bbox: [u32; 4],
        jitter_sum: f32,
        jitter_samples: usize,
        mad_samples: Vec<f32>,
        /// `(start_ms, char_count, bbox_px)` snapshots recorded during incremental growth
        reveal_raw: Vec<(u64, usize, [u32; 4])>,
    }

    let mut finished: Vec<ActiveTrack> = Vec::new();
    let mut active: Vec<ActiveTrack> = Vec::new();
    let fh = frame_h.max(1) as f32;

    for (ts_ms, blocks) in samples {
        let mut matched_track = vec![false; active.len()];

        for blk in blocks {
            // Find best matching active track by spatial proximity + text similarity OR cumulative extension
            let blk_cy = (blk.bbox[1] + blk.bbox[3]) as f32 * 0.5;
            let blk_digits = digits_signature(&blk.text);
            let mut best_ti: Option<usize> = None;
            let mut best_score = 0.0_f32;
            let mut best_is_growth = false;

            for (ti, tr) in active.iter().enumerate() {
                if matched_track[ti] || ts_ms.saturating_sub(tr.last_ms) > step_ms * 2 + 250 {
                    continue;
                }
                let tr_cy = (tr.bbox[1] + tr.bbox[3]) as f32 * 0.5;
                let iou = bbox_iou(tr.bbox, blk.bbox);
                let close_y = (tr_cy - blk_cy).abs() < fh * 0.10;
                let same_top = (tr.bbox[1] as f32 - blk.bbox[1] as f32).abs()
                    <= tr.estimated_font_px.max(24.0) * 0.65;
                let same_left = (tr.bbox[0] as f32 - blk.bbox[0] as f32).abs()
                    <= tr.estimated_font_px.max(24.0) * 1.1;
                let height_ratio = tr.estimated_font_px.max(blk.estimated_font_px)
                    / tr.estimated_font_px.min(blk.estimated_font_px).max(1.0);

                // Path A: standard steady-text match (digits must match exactly)
                if digits_signature(&tr.text) == blk_digits && (iou >= 0.22 || close_y) {
                    let sim = normalized_similarity(&tr.text, &blk.text);
                    if sim >= 0.70 {
                        let score = sim + iou * 0.5;
                        if score > best_score {
                            best_score = score;
                            best_ti = Some(ti);
                            best_is_growth = false;
                        }
                        continue;
                    }
                }

                // Path B: cumulative/incremental typewriter growth at the same anchor
                if (same_top && (same_left || iou >= 0.15 || close_y))
                    && height_ratio <= 1.35
                    && is_cumulative_extension(&tr.text, &blk.text)
                {
                    let score = 0.95 + iou * 0.4;
                    if score > best_score {
                        best_score = score;
                        best_ti = Some(ti);
                        best_is_growth = true;
                    }
                }
            }

            if let Some(ti) = best_ti {
                matched_track[ti] = true;
                let tr = &mut active[ti];
                tr.last_ms = *ts_ms;
                tr.hit_count += 1;
                tr.jitter_sum += anchor_step_jitter(tr.prev_bbox, blk.bbox);
                tr.jitter_samples += 1;
                tr.prev_bbox = blk.bbox;
                if best_is_growth {
                    let mut next_text = blk.text.clone();
                    if let Some((first_w, rest)) = tr.text.trim().split_once(' ') {
                        if first_w.chars().count() == 1
                            && rest.len() >= 3
                            && next_text
                                .to_ascii_lowercase()
                                .starts_with(&rest.to_ascii_lowercase())
                        {
                            next_text = format!("{} {}", first_w, next_text);
                        }
                    }
                    tr.text = next_text;
                    tr.best_conf = tr.best_conf.max(blk.confidence);
                    let mut next_lines = blk.line_bboxes.clone();
                    if let (Some(l0), Some(old_l0)) = (next_lines.first_mut(), tr.line_bboxes.first()) {
                        l0[0] = l0[0].min(old_l0[0]);
                    }
                    tr.line_bboxes = next_lines;
                    if blk.fg_color.is_some() {
                        tr.fg_color = blk.fg_color;
                    }
                    tr.reveal_raw
                        .push((*ts_ms, blk.text.chars().count().max(1), blk.bbox));
                } else {
                    if tr.hit_count >= 2 {
                        if let Some(mad) = blk.frame_pixel_mad {
                            tr.mad_samples.push(mad);
                        }
                    }
                    let blk_len = blk.text.chars().count();
                    let tr_len = tr.text.chars().count();
                    if blk.confidence > tr.best_conf || (blk_len > tr_len + 2 && blk.confidence + 0.06 >= tr.best_conf) {
                        tr.best_conf = blk.confidence;
                        tr.text = blk.text.clone();
                        tr.line_bboxes = blk.line_bboxes.clone();
                        if blk.fg_color.is_some() {
                            tr.fg_color = blk.fg_color;
                        }
                    }
                }
                tr.bbox = [
                    tr.bbox[0].min(blk.bbox[0]),
                    tr.bbox[1].min(blk.bbox[1]),
                    tr.bbox[2].max(blk.bbox[2]),
                    tr.bbox[3].max(blk.bbox[3]),
                ];
                tr.estimated_font_px = (tr.estimated_font_px * 0.7) + (blk.estimated_font_px * 0.3);
                tr.bold_original = tr.bold_original || blk.bold_original;
                if blk.has_box_bg && !tr.has_box_bg {
                    tr.has_box_bg = true;
                    tr.box_bg_color = blk.box_bg_color;
                }
            } else {
                active.push(ActiveTrack {
                    start_ms: *ts_ms,
                    last_ms: *ts_ms,
                    hit_count: 1,
                    text: blk.text.clone(),
                    best_conf: blk.confidence,
                    bbox: blk.bbox,
                    line_bboxes: blk.line_bboxes.clone(),
                    estimated_font_px: blk.estimated_font_px,
                    fg_color: blk.fg_color,
                    bold_original: blk.bold_original,
                    has_box_bg: blk.has_box_bg,
                    box_bg_color: blk.box_bg_color,
                    block_label: blk.block_label.clone(),
                    prev_bbox: blk.bbox,
                    jitter_sum: 0.0,
                    jitter_samples: 0,
                    mad_samples: Vec::new(),
                    reveal_raw: vec![(*ts_ms, blk.text.chars().count().max(1), blk.bbox)],
                });
                matched_track.push(true);
            }
        }

        // Flush tracks that were not seen for longer than 1 step
        let mut still_active = Vec::with_capacity(active.len());
        for (ti, tr) in active.into_iter().enumerate() {
            if matched_track.get(ti).copied().unwrap_or(false)
                || ts_ms.saturating_sub(tr.last_ms) <= step_ms + 120
            {
                still_active.push(tr);
            } else {
                finished.push(tr);
            }
        }
        active = still_active;
    }

    finished.extend(active);

    // Post-consolidation pass: merge split incremental chains or sub-line fragments into their full block
    finished.sort_by_key(|t| (t.start_ms, t.bbox[1]));
    let mut merged_any = true;
    while merged_any {
        merged_any = false;
        'outer: for i in 0..finished.len() {
            for j in (i + 1)..finished.len() {
                let (a, b) = (&finished[i], &finished[j]);
                if b.start_ms > a.last_ms + step_ms * 2 + 600 {
                    continue;
                }
                let height_ratio = a.estimated_font_px.max(b.estimated_font_px)
                    / a.estimated_font_px.min(b.estimated_font_px).max(1.0);
                if height_ratio > 1.35 {
                    continue;
                }
                let same_top = (a.bbox[1] as f32 - b.bbox[1] as f32).abs()
                    <= a.estimated_font_px.max(24.0) * 0.70;
                let same_left = (a.bbox[0] as f32 - b.bbox[0] as f32).abs()
                    <= a.estimated_font_px.max(24.0) * 1.25;
                let iou = bbox_iou(a.bbox, b.bbox);

                // Case 1: `b` is a cumulative prefix extension of `a`
                let prefix_merge = (same_top && (same_left || iou >= 0.12))
                    && is_cumulative_extension(&a.text, &b.text);

                let a_inside_b = a.bbox[0] + 12 >= b.bbox[0]
                    && a.bbox[2] <= b.bbox[2] + 12
                    && a.bbox[1] + 12 >= b.bbox[1]
                    && a.bbox[3] <= b.bbox[3] + 12;
                let b_inside_a = b.bbox[0] + 12 >= a.bbox[0]
                    && b.bbox[2] <= a.bbox[2] + 12
                    && b.bbox[1] + 12 >= a.bbox[1]
                    && b.bbox[3] <= a.bbox[3] + 12;

                // Case 2: `a` is an earlier single-line fragment contained inside `b`'s multi-line block
                let a_contained_in_b = !prefix_merge
                    && b.line_bboxes.len() >= 2
                    && a.bbox[1] + 12 >= b.bbox[1]
                    && a.bbox[3] <= b.bbox[3] + 12
                    && (same_left || iou >= 0.15 || a_inside_b)
                    && {
                        let an = normalize_for_prefix(&a.text);
                        let bn = normalize_for_prefix(&b.text);
                        an.chars().count() >= 3
                            && bn.chars().count() > an.chars().count() + 4
                            && (bn.contains(&an) || prefix_similarity(&an, &bn) >= 0.80)
                    };

                // Case 3: `b` is a later single-line fragment contained inside `a`'s multi-line block
                let b_contained_in_a = !prefix_merge
                    && !a_contained_in_b
                    && a.line_bboxes.len() >= 2
                    && b.bbox[1] + 12 >= a.bbox[1]
                    && b.bbox[3] <= a.bbox[3] + 12
                    && (same_left || iou >= 0.15 || b_inside_a)
                    && {
                        let an = normalize_for_prefix(&a.text);
                        let bn = normalize_for_prefix(&b.text);
                        bn.chars().count() >= 3
                            && an.chars().count() > bn.chars().count() + 4
                            && (an.contains(&bn) || prefix_similarity(&bn, &an) >= 0.80)
                    };

                if prefix_merge || a_contained_in_b {
                    let removed = finished.remove(i);
                    let target = &mut finished[j - 1];
                    // If `removed` captured a leading 1-char word (e.g. `"I just"`) that `target`
                    // dropped on wider crops (`"just learned..."`), restore that leading word!
                    if let Some((first_w, rest)) = removed.text.trim().split_once(' ') {
                        if first_w.chars().count() == 1
                            && rest.len() >= 3
                            && target.text.to_ascii_lowercase().starts_with(&rest.to_ascii_lowercase())
                        {
                            target.text = format!("{} {}", first_w, target.text);
                        }
                    }
                    target.start_ms = target.start_ms.min(removed.start_ms);
                    target.last_ms = target.last_ms.max(removed.last_ms);
                    target.hit_count += removed.hit_count;
                    target.bbox = [
                        target.bbox[0].min(removed.bbox[0]),
                        target.bbox[1].min(removed.bbox[1]),
                        target.bbox[2].max(removed.bbox[2]),
                        target.bbox[3].max(removed.bbox[3]),
                    ];
                    if let Some(l0) = target.line_bboxes.first_mut() {
                        l0[0] = l0[0].min(removed.bbox[0]);
                    }
                    target.reveal_raw.extend(removed.reveal_raw);
                    target.reveal_raw.sort_by_key(|r| r.0);
                    merged_any = true;
                    break 'outer;
                } else if b_contained_in_a {
                    let removed = finished.remove(j);
                    let target = &mut finished[i];
                    target.start_ms = target.start_ms.min(removed.start_ms);
                    target.last_ms = target.last_ms.max(removed.last_ms);
                    target.hit_count += removed.hit_count;
                    target.bbox = [
                        target.bbox[0].min(removed.bbox[0]),
                        target.bbox[1].min(removed.bbox[1]),
                        target.bbox[2].max(removed.bbox[2]),
                        target.bbox[3].max(removed.bbox[3]),
                    ];
                    target.reveal_raw.extend(removed.reveal_raw);
                    target.reveal_raw.sort_by_key(|r| r.0);
                    merged_any = true;
                    break 'outer;
                }
            }
        }
    }

    // Filter 1-frame micro-flicker noise (e.g. clothing patches/stickers like "Cay", "EYEOET")
    finished.retain(|t| {
        let trimmed = t.text.trim();
        if t.hit_count == 1 && !trimmed.contains(' ') && trimmed.chars().count() <= 6 && t.best_conf < 0.92 {
            return false;
        }
        true
    });
    finished.sort_by_key(|t| (t.start_ms, t.bbox[1]));

    let mut events = finished
        .into_iter()
        .enumerate()
        .map(|(i, mut c)| {
            let pixel_instability = if c.mad_samples.is_empty() {
                0.0
            } else {
                c.mad_samples
                    .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                c.mad_samples[c.mad_samples.len() / 4]
            };
            let motion_jitter_px = if c.jitter_samples > 0 {
                c.jitter_sum / c.jitter_samples as f32
            } else {
                0.0
            };
            let final_chars = c.text.chars().count().max(1) as f32;
            // Only promote to Progressive reveal when physically stable like a digital overlay;
            // moving shirt/prop prints must NEVER be promoted to `reveal_steps`.
            let reveal_steps: Vec<RevealStep> = if c.reveal_raw.len() >= 2
                && motion_jitter_px <= 5.5
                && pixel_instability < 18.0
            {
                c.reveal_raw.sort_by_key(|r| r.0);
                let mut steps: Vec<RevealStep> = Vec::new();
                for (ts, chars, bx) in &c.reveal_raw {
                    let prog = (*chars as f32 / final_chars).clamp(0.03, 1.0);
                    if let Some(last) = steps.last_mut() {
                        if *ts <= last.start_ms + 30 {
                            last.progress = last.progress.max(prog);
                            last.bbox_px = Some(*bx);
                            continue;
                        }
                        if prog <= last.progress + 0.01 {
                            continue;
                        }
                    }
                    steps.push(RevealStep {
                        start_ms: *ts,
                        progress: prog,
                        bbox_px: Some(*bx),
                    });
                }
                if steps.len() >= 2 {
                    if let Some(last) = steps.last_mut() {
                        last.progress = 1.0;
                    }
                    steps
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            let auto_align = detect_left_align(&c.line_bboxes);
            SubtitleEvent {
                id: i + 1,
                start_ms: c.start_ms,
                end_ms: (c.last_ms + step_ms).max(c.start_ms + 400),
                raw_text: c.text,
                translated_text: String::new(),
                confidence: c.best_conf,
                bbox_px: Some(c.bbox),
                line_bboxes_px: c.line_bboxes,
                estimated_font_px: Some(c.estimated_font_px.round()),
                fg_color: c.fg_color,
                bold_original: Some(c.bold_original),
                has_box_bg: c.has_box_bg,
                box_bg_color: c.box_bg_color,
                block_label: c.block_label,
                enabled: true,
                font_scale: 1.0,
                offset_x_px: 0,
                offset_y_px: 0,
                text_align: auto_align,
                ass_override: String::new(),
                motion_jitter_px,
                pixel_instability,
                filter_reason: None,
                reveal_steps,
                dub_script: String::new(),
                dub_emotion: None,
                dub_enabled: true,
            }
        })
        .collect::<Vec<_>>();
    clamp_overlapping_same_slot_ends(&mut events);
    events
}

/// Prevent consecutive same-slot captions from overlapping at cut boundaries in fast preview,
/// timeline bar, dubbing, and ASS export.
pub fn clamp_overlapping_same_slot_ends(events: &mut [SubtitleEvent]) {
    let n = events.len();
    for i in 0..n {
        if !events[i].enabled {
            continue;
        }
        let a_start = events[i].start_ms;
        let mut a_end = events[i].end_ms;
        let a_box = events[i].bbox_px;
        for j in 0..n {
            if i == j || !events[j].enabled {
                continue;
            }
            let b_start = events[j].start_ms;
            if b_start <= a_start || b_start >= a_end {
                continue;
            }
            let same_slot = match (a_box, events[j].bbox_px) {
                (Some(ba), Some(bb)) => {
                    let h_inter = ba[2].min(bb[2]).saturating_sub(ba[0].max(bb[0])) as f32;
                    let min_w = ba[2]
                        .saturating_sub(ba[0])
                        .min(bb[2].saturating_sub(bb[0]))
                        .max(1) as f32;
                    let v_overlap_or_close = ba[1] <= bb[3] + 20 && bb[1] <= ba[3] + 20;
                    let same_label_stacked = !events[i].block_label.is_empty()
                        && events[i].block_label == events[j].block_label
                        && (h_inter / min_w) >= 0.60
                        && v_overlap_or_close;
                    bbox_iou(ba, bb) >= 0.30 || same_vertical_band(ba, bb) || same_label_stacked
                }
                _ => !events[i].block_label.is_empty() && events[i].block_label == events[j].block_label,
            };
            if same_slot {
                a_end = a_end.min(b_start).max(a_start + 60);
            }
        }
        events[i].end_ms = a_end;
    }
}

/// Returns `true` when two bounding boxes occupy the same horizontal caption band
/// (vertical overlap >= 45% of the shorter box and non-zero horizontal overlap).
fn same_vertical_band(a: [u32; 4], b: [u32; 4]) -> bool {
    let v_overlap = a[3].min(b[3]).saturating_sub(a[1].max(b[1])) as f32;
    let min_h = a[3]
        .saturating_sub(a[1])
        .min(b[3].saturating_sub(b[1]))
        .max(1) as f32;
    let h_overlap = a[2].min(b[2]).saturating_sub(a[0].max(b[0]));
    v_overlap >= min_h * 0.45 && h_overlap > 0
}

/// Pass 1.5: Ultra-fast native-FPS pixel-scan boundary & incremental reveal refinement.
/// Snaps coarse OCR timestamps down to the exact video frame where text appears/disappears
/// and detects exact word-spawn frames for incremental/typewriter text blocks, while strictly
/// clamping against neighboring same-band captions so rapid CapCut/Reels cuts never bleed.
fn refine_event_boundaries_frame_exact(
    video_path: &Path,
    info: &VideoInfo,
    step_ms: u64,
    events: &mut [SubtitleEvent],
    cancelled: Option<&AtomicBool>,
) -> Result<()> {
    let fps = info.fps.clamp(5.0, 120.0);
    let frame_ms = (1000.0 / fps).round().max(8.0) as u64;
    let src_w = info.width.max(16);
    let src_h = info.height.max(16);

    // Downscale to <= 960px long side for blazingly fast decoding while preserving crisp letter edges
    let max_side = src_w.max(src_h) as f32;
    let scale = if max_side > 960.0 { 960.0 / max_side } else { 1.0 };
    let sw = (((src_w as f32 * scale).round() as u32).max(16) / 2) * 2;
    let sh = (((src_h as f32 * scale).round() as u32).max(16) / 2) * 2;
    let sx = sw as f32 / src_w as f32;
    let sy = sh as f32 / src_h as f32;

    // Precompute neighbor same-band clamps BEFORE scanning so BOTH normal & incremental events
    // never bleed into adjacent captions sitting on the exact same vertical band!
    let orig_bounds: Vec<(u64, u64, Option<[u32; 4]>, String, bool)> = events
        .iter()
        .map(|e| {
            (
                e.start_ms,
                e.end_ms,
                e.bbox_px,
                e.block_label.clone(),
                !e.enabled || is_watermark_or_handle(&e.raw_text),
            )
        })
        .collect();

    struct EventScanSpec {
        ev_idx: usize,
        is_incremental: bool,
        min_start_clamp: u64,
        max_end_clamp: u64,
        win_start: u64,
        win_end: u64,
        boxes: Vec<[u32; 4]>,
        fg: RgbaColor,
        samples: Vec<(u64, u32, Option<[u32; 4]>)>,
    }

    let mut specs: Vec<EventScanSpec> = Vec::new();
    for (idx, ev) in events.iter().enumerate() {
        let raw_boxes: Vec<[u32; 4]> = if !ev.line_bboxes_px.is_empty() {
            ev.line_bboxes_px.clone()
        } else if let Some(b) = ev.bbox_px {
            vec![b]
        } else {
            continue;
        };

        let mut min_start_clamp = 0u64;
        let mut max_end_clamp = u64::MAX;
        for (oi, (os, oe, ob, ol, is_wm)) in orig_bounds.iter().enumerate() {
            if oi == idx || *is_wm {
                continue;
            }
            let same_band = match (ev.bbox_px, *ob) {
                (Some(a), Some(b)) => {
                    let h_inter = a[2].min(b[2]).saturating_sub(a[0].max(b[0])) as f32;
                    let min_w = a[2]
                        .saturating_sub(a[0])
                        .min(b[2].saturating_sub(b[0]))
                        .max(1) as f32;
                    let v_close = a[1] <= b[3] + 25 && b[1] <= a[3] + 25;
                    let stacked = !ev.block_label.is_empty()
                        && ev.block_label == *ol
                        && (h_inter / min_w) >= 0.60
                        && v_close;
                    same_vertical_band(a, b) || stacked
                }
                _ => !ev.block_label.is_empty() && ev.block_label == *ol,
            };
            if !same_band {
                continue;
            }
            if *os < ev.start_ms {
                // Previous same-band caption: cannot scan earlier than its last confirmed OCR frame
                let prev_last = oe.saturating_sub(step_ms);
                min_start_clamp = min_start_clamp.max(prev_last.min(ev.start_ms));
            }
            if *os > ev.start_ms {
                max_end_clamp = max_end_clamp.min(*os);
            }
        }

        let is_inc = !ev.reveal_steps.is_empty();
        // Extra left margin on line 0 of incremental events catches narrow leading `"I"` dropped by OCR
        let boxes: Vec<[u32; 4]> = raw_boxes
            .iter()
            .enumerate()
            .map(|(bi, b)| {
                let extra_left = if is_inc && bi == 0 { 28u32 } else { 4u32 };
                let x0 = ((b[0].saturating_sub(extra_left) as f32 * sx).floor() as u32).min(sw - 1);
                let y0 = ((b[1].saturating_sub(6) as f32 * sy).floor() as u32).min(sh - 1);
                let x1 = (((b[2] + 6) as f32 * sx).ceil() as u32).min(sw);
                let y1 = (((b[3] + 8) as f32 * sy).ceil() as u32).min(sh);
                [x0, y0, x1.max(x0 + 2).min(sw), y1.max(y0 + 2).min(sh)]
            })
            .collect();
        let lookback = if is_inc && min_start_clamp == 0 {
            step_ms + 1400
        } else {
            step_ms + 250
        };
        let win_start = if ev.start_ms <= step_ms && min_start_clamp == 0 {
            0
        } else {
            ev.start_ms.saturating_sub(lookback).max(min_start_clamp)
        };
        let win_end = if is_inc {
            (ev.end_ms + step_ms + 250).min(max_end_clamp.saturating_add(frame_ms * 2))
        } else {
            (ev.end_ms + 2500).min(max_end_clamp.saturating_add(frame_ms * 2))
        };
        specs.push(EventScanSpec {
            ev_idx: idx,
            is_incremental: is_inc,
            min_start_clamp,
            max_end_clamp,
            win_start,
            win_end,
            boxes,
            fg: ev.fg_color.unwrap_or(RgbaColor::new(240, 240, 240, 255)),
            samples: Vec::new(),
        });
    }
    if specs.is_empty() {
        return Ok(());
    }

    let mut child = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(video_path)
        .args([
            "-vf",
            &format!("fps={:.6},scale={}:{}", fps, sw, sh),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("Falha ao iniciar decodificador ffmpeg para refinamento frame-exact")?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("stdout ffmpeg indisponível"))?;
    let frame_bytes = (sw as usize) * (sh as usize) * 3;
    let mut buf = vec![0u8; frame_bytes];
    let mut prev_buf = vec![0u8; frame_bytes];
    let mut has_prev_buf = false;
    let mut scene_cuts: Vec<u64> = Vec::new();
    let mut frame_idx = 0usize;

    loop {
        if cancelled
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(false)
        {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(());
        }
        if stdout.read_exact(&mut buf).is_err() {
            break;
        }
        let ts_ms = ((frame_idx as f64 / fps) * 1000.0).round() as u64;
        if has_prev_buf {
            // Fast global scene-cut detector (sample every 8th pixel, ~0.1ms/frame)
            let mut diff_sum = 0u64;
            let mut diff_cnt = 0u64;
            let mut off = 0usize;
            while off + 2 < frame_bytes {
                let d = (buf[off] as i32 - prev_buf[off] as i32).abs()
                    + (buf[off + 1] as i32 - prev_buf[off + 1] as i32).abs()
                    + (buf[off + 2] as i32 - prev_buf[off + 2] as i32).abs();
                diff_sum += d as u64;
                diff_cnt += 3;
                off += 24;
            }
            if diff_cnt > 0 && (diff_sum as f32 / diff_cnt as f32) >= 18.0 {
                scene_cuts.push(ts_ms);
            }
        }
        prev_buf.copy_from_slice(&buf);
        has_prev_buf = true;

        for sp in &mut specs {
            if ts_ms >= sp.win_start && ts_ms <= sp.win_end {
                let (score, active_box) =
                    measure_event_fg_presence(&buf, sw, sh, &sp.boxes, sp.fg);
                sp.samples.push((ts_ms, score, active_box));
            }
        }
        frame_idx += 1;
    }
    let _ = child.wait();
    let has_scene_cut_between = |t0: u64, t1: u64| -> bool {
        scene_cuts.iter().any(|&c| c > t0 && c <= t1)
    };

    for sp in specs {
        if sp.samples.len() < 3 {
            continue;
        }
        let ev = &mut events[sp.ev_idx];

        if sp.is_incremental {
            // Restrict incremental scan strictly inside `[start_floor .. end_ceil]`
            // If a previous same-band caption exists, start after the minimum-score valley between them!
            let start_floor = if sp.min_start_clamp > 0 {
                let valley = sp
                    .samples
                    .iter()
                    .filter(|(t, _, _)| *t >= sp.min_start_clamp && *t <= ev.start_ms)
                    .min_by_key(|(_, s, _)| *s)
                    .map(|(t, _, _)| *t);
                valley.unwrap_or(sp.min_start_clamp)
            } else {
                sp.min_start_clamp
            };

            let end_ceil = if sp.max_end_clamp < u64::MAX {
                let tail_start = ev.end_ms.saturating_sub(step_ms);
                let valley = sp
                    .samples
                    .iter()
                    .filter(|(t, _, _)| *t >= tail_start && *t <= sp.max_end_clamp)
                    .min_by_key(|(_, s, _)| *s)
                    .map(|(t, _, _)| *t);
                valley.unwrap_or(sp.max_end_clamp).min(sp.max_end_clamp)
            } else {
                u64::MAX
            };

            let clamped_samples: Vec<(u64, u32, Option<[u32; 4]>)> = sp
                .samples
                .iter()
                .copied()
                .filter(|(t, _, _)| *t >= start_floor && *t <= end_ceil)
                .collect();
            if clamped_samples.len() < 3 {
                continue;
            }

            let pre_scores: Vec<u32> = clamped_samples
                .iter()
                .filter(|(t, _, _)| *t < ev.start_ms.saturating_sub(150))
                .map(|(_, s, _)| *s)
                .collect();
            let baseline = if pre_scores.is_empty() {
                clamped_samples.first().map(|(_, s, _)| *s).unwrap_or(0).min(20)
            } else {
                let mut ps = pre_scores;
                ps.sort_unstable();
                ps[ps.len() / 10]
            };
            let mut tail_scores: Vec<u32> = clamped_samples
                .iter()
                .filter(|(t, _, _)| {
                    *t >= ev.end_ms.saturating_sub(step_ms * 2) && *t <= end_ceil
                })
                .map(|(_, s, _)| *s)
                .collect();
            if tail_scores.is_empty() {
                tail_scores = clamped_samples.iter().map(|(_, s, _)| *s).collect();
            }
            tail_scores.sort_unstable();
            let final_score = tail_scores[(tail_scores.len() * 85) / 100];
            if final_score <= baseline + 30 {
                continue;
            }
            let span = (final_score - baseline) as f32;
            let first_thresh = baseline + ((span * 0.006).max(8.0) as u32);
            let jump_thresh = ((span * 0.006).max(8.0)) as u32;

            let mut new_steps: Vec<RevealStep> = Vec::new();
            let mut plateau = baseline;
            let n = clamped_samples.len();
            for i in 0..n {
                let (ts, score, abox) = clamped_samples[i];
                let need = if new_steps.is_empty() {
                    first_thresh
                } else {
                    plateau.saturating_add(jump_thresh)
                };
                if score >= need {
                    let confirmed =
                        i + 1 >= n || clamped_samples[i + 1].1 >= need.saturating_sub(4);
                    if !confirmed {
                        continue;
                    }
                    let src_box = abox.map(|b| {
                        [
                            ((b[0] as f32 / sx).floor() as u32).min(src_w.saturating_sub(1)),
                            ((b[1] as f32 / sy).floor() as u32).min(src_h.saturating_sub(1)),
                            ((b[2] as f32 / sx).ceil() as u32).min(src_w),
                            ((b[3] as f32 / sy).ceil() as u32).min(src_h),
                        ]
                    });
                    let prog = ((score.saturating_sub(baseline)) as f32 / span).clamp(0.02, 1.0);
                    if let Some(last) = new_steps.last_mut() {
                        if ts <= last.start_ms + 90 {
                            last.progress = last.progress.max(prog);
                            if let Some(sb) = src_box {
                                last.bbox_px = Some(match last.bbox_px {
                                    Some(pb) => [
                                        pb[0].min(sb[0]),
                                        pb[1].min(sb[1]),
                                        pb[2].max(sb[2]),
                                        pb[3].max(sb[3]),
                                    ],
                                    None => sb,
                                });
                            }
                            plateau = plateau.max(score);
                            continue;
                        }
                    }
                    new_steps.push(RevealStep {
                        start_ms: ts,
                        progress: prog,
                        bbox_px: src_box,
                    });
                    plateau = score;
                }
            }

            if new_steps.len() >= 2 {
                if let Some(last) = new_steps.last_mut() {
                    last.progress = 1.0;
                }
                ev.start_ms = new_steps[0].start_ms.max(start_floor);
                if let Some(first_b) = new_steps[0].bbox_px {
                    if let Some(ref mut eb) = ev.bbox_px {
                        eb[0] = eb[0].min(first_b[0]);
                    }
                    if let Some(l0) = ev.line_bboxes_px.first_mut() {
                        l0[0] = l0[0].min(first_b[0]);
                    }
                }
                let end_thresh = baseline + ((span * 0.16).max(8.0) as u32);
                if let Some((last_ts, _, _)) =
                    clamped_samples.iter().rev().find(|(_, s, _)| *s >= end_thresh)
                {
                    let snapped_end = (*last_ts + frame_ms).min(end_ceil);
                    ev.end_ms = snapped_end.max(ev.start_ms + 120);
                }
                ev.reveal_steps = new_steps;
            }
        } else {
            // Normal non-incremental event: snap start_ms and end_ms to exact presence frames
            let mut interior: Vec<u32> = sp
                .samples
                .iter()
                .filter(|(t, _, _)| {
                    *t >= ev.start_ms && *t <= ev.end_ms.saturating_sub(step_ms / 2)
                })
                .map(|(_, s, _)| *s)
                .collect();
            if interior.is_empty() {
                interior = sp
                    .samples
                    .iter()
                    .filter(|(t, _, _)| *t >= ev.start_ms && *t <= ev.end_ms)
                    .map(|(_, s, _)| *s)
                    .collect();
            }
            if interior.is_empty() {
                continue;
            }
            interior.sort_unstable();
            let ref_score = interior[(interior.len() * 75) / 100];
            if ref_score < 12 {
                continue;
            }
            let thresh = (ref_score as f32 * 0.18).max(8.0) as u32;

            // Walk backward from confirmed start, stopping at scene cut, drop < thresh, or valley/clamp
            if let Some(anchor_i) = sp.samples.iter().position(|(t, _, _)| *t >= ev.start_ms) {
                let mut first_i = anchor_i;
                let mut min_seen = sp.samples[anchor_i].1;
                for i in (0..=anchor_i).rev() {
                    if sp.samples[i].0 < sp.min_start_clamp {
                        break;
                    }
                    if i < anchor_i && has_scene_cut_between(sp.samples[i].0, sp.samples[i + 1].0) {
                        break;
                    }
                    let s = sp.samples[i].1;
                    if s >= thresh {
                        // Stop if we crossed a sharp fade valley (< 45% ref) into an earlier caption
                        if min_seen < (ref_score * 45) / 100 && s > min_seen + (ref_score / 4) {
                            break;
                        }
                        min_seen = min_seen.min(s);
                        first_i = i;
                    } else {
                        break;
                    }
                }
                ev.start_ms = sp.samples[first_i].0;
            }

            // Walk forward from confirmed last OCR frame, stopping at scene cut, drop < thresh, or valley/clamp
            let confirm_tail = ev.end_ms.saturating_sub(step_ms);
            if let Some(anchor_i) = sp.samples.iter().rposition(|(t, _, _)| *t <= confirm_tail) {
                let mut last_i = anchor_i;
                let mut min_seen = sp.samples[anchor_i].1;
                for i in anchor_i..sp.samples.len() {
                    if sp.samples[i].0 >= sp.max_end_clamp {
                        break;
                    }
                    if i > anchor_i && has_scene_cut_between(sp.samples[i - 1].0, sp.samples[i].0) {
                        break;
                    }
                    let s = sp.samples[i].1;
                    if s >= thresh {
                        if min_seen < (ref_score * 45) / 100 && s > min_seen + (ref_score / 4) {
                            break;
                        }
                        min_seen = min_seen.min(s);
                        last_i = i;
                    } else {
                        break;
                    }
                }
                let snapped_end = (sp.samples[last_i].0 + frame_ms).min(sp.max_end_clamp);
                ev.end_ms = snapped_end.max(ev.start_ms + 120);
            }
            ev.end_ms = ev.end_ms.min(sp.max_end_clamp).max(ev.start_ms + 120);
        }
    }

    Ok(())
}

/// Count high-contrast foreground text stroke pixels inside `boxes` on a scaled RGB24 frame,
/// returning `(pixel_count, tight_active_bbox)`.
fn measure_event_fg_presence(
    rgb: &[u8],
    w: u32,
    h: u32,
    boxes: &[[u32; 4]],
    fg: RgbaColor,
) -> (u32, Option<[u32; 4]>) {
    let mut count = 0u32;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;

    for &[x0, y0, x1, y1] in boxes {
        // Estimate outer top/bottom border color & luma to catch fade-in/fade-out strokes down to ~15% opacity
        let mut bg_r_sum = 0.0_f32;
        let mut bg_g_sum = 0.0_f32;
        let mut bg_b_sum = 0.0_f32;
        let mut bg_cnt = 0u32;
        let hy0 = y0.saturating_sub(3);
        let hy1 = (y1 + 3).min(h - 1);
        for x in (x0..x1.min(w)).step_by(4) {
            for y in [hy0, hy1] {
                let idx = ((y * w + x) * 3) as usize;
                bg_r_sum += rgb[idx] as f32;
                bg_g_sum += rgb[idx + 1] as f32;
                bg_b_sum += rgb[idx + 2] as f32;
                bg_cnt += 1;
            }
        }
        let (bg_r, bg_g, bg_b) = if bg_cnt > 0 {
            let n = bg_cnt as f32;
            (bg_r_sum / n, bg_g_sum / n, bg_b_sum / n)
        } else {
            (0.0, 0.0, 0.0)
        };
        let bg_luma = 0.299 * bg_r + 0.587 * bg_g + 0.114 * bg_b;
        let fg_luma = 0.299 * fg.r as f32 + 0.587 * fg.g as f32 + 0.114 * fg.b as f32;
        let high_bg_contrast = (fg_luma - bg_luma).abs() >= 60.0;
        let vr = fg.r as f32 - bg_r;
        let vg = fg.g as f32 - bg_g;
        let vb = fg.b as f32 - bg_b;
        let v_len_sq = (vr * vr + vg * vg + vb * vb).max(1.0);

        for y in y0.max(1)..y1.min(h) {
            for x in x0.max(1)..x1.min(w) {
                let idx = ((y * w + x) * 3) as usize;
                let pr = rgb[idx] as f32;
                let pg = rgb[idx + 1] as f32;
                let pb = rgb[idx + 2] as f32;

                let is_stroke = if high_bg_contrast {
                    // Project `(p - bg)` onto `(fg - bg)` so semi-transparent fade-in/out strokes
                    // along the bg->fg color segment are detected down to ~15% opacity!
                    let proj_t = ((pr - bg_r) * vr + (pg - bg_g) * vg + (pb - bg_b) * vb) / v_len_sq;
                    if (0.15..=1.25).contains(&proj_t) {
                        let er = pr - (bg_r + proj_t * vr);
                        let eg = pg - (bg_g + proj_t * vg);
                        let eb = pb - (bg_b + proj_t * vb);
                        (er * er + eg * eg + eb * eb) <= 58.0 * 58.0
                    } else {
                        false
                    }
                } else {
                    let dr = pr as i32 - fg.r as i32;
                    let dg = pg as i32 - fg.g as i32;
                    let db = pb as i32 - fg.b as i32;
                    if dr * dr + dg * dg + db * db > 78 * 78 {
                        false
                    } else {
                        let luma = 0.299 * pr + 0.587 * pg + 0.114 * pb;
                        let li = ((y * w + (x - 1)) * 3) as usize;
                        let ui = (((y - 1) * w + x) * 3) as usize;
                        let ll = 0.299 * rgb[li] as f32
                            + 0.587 * rgb[li + 1] as f32
                            + 0.114 * rgb[li + 2] as f32;
                        let ul = 0.299 * rgb[ui] as f32
                            + 0.587 * rgb[ui + 1] as f32
                            + 0.114 * rgb[ui + 2] as f32;
                        (luma - ll).abs().max((luma - ul).abs()) >= 20.0
                    }
                };
                if is_stroke {
                    count += 1;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x + 1);
                    max_y = max_y.max(y + 1);
                }
            }
        }
    }

    if count > 0 && max_x > min_x && max_y > min_y {
        (count, Some([min_x, min_y, max_x, max_y]))
    } else {
        (0, None)
    }
}

fn is_watermark_or_handle(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() <= 3
        && (lower.starts_with('@')
            || lower.starts_with("u/")
            || lower.starts_with("r/")
            || lower.contains("tiktok.com")
            || lower.contains("instagram.com")
            || lower.contains("youtube.com")
            || lower.contains("twitch.tv")
            || lower.contains("reddit.com/u/")
            || words.iter().any(|w| w.starts_with('@') && w.len() >= 3))
    {
        return true;
    }
    false
}

/// Deterministic check used to validate LLM `watermark_ui` claims so long spoken sentences
/// or glued OCR captions (e.g. "wowIjustcreatedmyown WebsiteWithHTML") are NEVER rejected as watermarks.
pub fn is_plausible_watermark(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    if is_watermark_or_handle(trimmed) {
        return true;
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    let non_space_chars = trimmed.chars().filter(|c| !c.is_whitespace()).count();
    words.len() <= 2 && non_space_chars <= 16 && !has_glued_ocr_words(trimmed)
}

fn has_glued_ocr_words(text: &str) -> bool {
    for tok in text.split_whitespace() {
        let letters: Vec<char> = tok.chars().filter(|c| c.is_ascii_alphabetic()).collect();
        if letters.len() >= 13 && !tok.contains('-') && !tok.contains('/') {
            return true;
        }
        if letters.len() >= 10 {
            let has_camel = letters
                .windows(2)
                .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
            if has_camel {
                return true;
            }
        }
    }
    false
}

fn is_all_caps_phrase(text: &str) -> bool {
    let alpha: Vec<char> = text.chars().filter(|c| c.is_alphabetic()).collect();
    alpha.len() >= 4 && alpha.iter().all(|c| c.is_uppercase())
}

struct ArbEventSnap {
    id: usize,
    start_ms: u64,
    end_ms: u64,
    block_label: String,
    bbox_px: Option<[u32; 4]>,
    estimated_font_px: Option<f32>,
    raw_text: String,
    pixel_instability: f32,
}

/// Returns `true` when block `idx` belongs to a verified **Repeating Digital Caption Family**:
/// at least one other non-overlapping timestamp updates to DIFFERENT text (or different digits,
/// e.g. `19 year olds in 2005` -> `19 year olds in 2015`) at the exact same pixel anchor and font
/// scale. Physical shirt prints/signs cannot change words in-place across timestamps.
fn is_in_repeating_caption_family(
    idx: usize,
    snap: &[ArbEventSnap],
    video_w: u32,
    video_h: u32,
) -> bool {
    let a = &snap[idx];
    if is_watermark_or_handle(&a.raw_text) || a.block_label.is_empty() {
        return false;
    }
    let Some(ba) = a.bbox_px else {
        return false;
    };
    let a_cx = (ba[0] + ba[2]) as f32 * 0.5;
    let a_cy = (ba[1] + ba[3]) as f32 * 0.5;
    let a_caps = is_all_caps_phrase(&a.raw_text);
    let a_digits = digits_signature(&a.raw_text);

    let mut same_band_siblings = 0usize;
    for (j, b) in snap.iter().enumerate() {
        if j == idx || b.block_label != a.block_label {
            continue;
        }
        // Must be non-overlapping in time (sequential appearance, not simultaneous!)
        if !(a.end_ms <= b.start_ms + 150 || b.end_ms <= a.start_ms + 150) {
            continue;
        }
        // Consistent casing (prevents an ALL-CAPS shirt from pairing with mixed-case titles)
        if is_all_caps_phrase(&b.raw_text) != a_caps {
            continue;
        }
        // Same typography scale (±30%)
        if let (Some(fa), Some(fb)) = (a.estimated_font_px, b.estimated_font_px) {
            if fa.max(fb) / fa.min(fb).max(1.0) > 1.30 {
                continue;
            }
        }
        // Same spatial pixel anchor or vertical caption band
        let Some(bb) = b.bbox_px else {
            continue;
        };
        let b_cx = (bb[0] + bb[2]) as f32 * 0.5;
        let b_cy = (bb[1] + bb[3]) as f32 * 0.5;
        let same_anchor = bbox_iou(ba, bb) >= 0.30
            || same_vertical_band(ba, bb)
            || ((a_cy - b_cy).abs() <= video_h as f32 * 0.05
                && (a_cx - b_cx).abs() <= video_w as f32 * 0.12);
        if !same_anchor {
            continue;
        }
        // Text MUST actually update in-place (blocks flickering static shirts/watermarks!)
        let text_updated = digits_signature(&b.raw_text) != a_digits
            || normalized_similarity(&a.raw_text, &b.raw_text) < 0.85;
        if text_updated {
            same_band_siblings += 1;
            if a.pixel_instability < 14.0 || same_band_siblings >= 2 {
                return true;
            }
        }
    }
    false
}

#[derive(Debug, Clone, Default)]
pub struct PreArbitrationReport {
    /// Blocks genuinely suspicious of being scene props, watermarks, or OCR noise (eligible for AI disable).
    pub filter_suspect_ids: Vec<usize>,
    /// Blocks with glued OCR words (e.g. "wowIjustcreatedmyown") that need spacing cleanup ONLY (NOT filter suspects!).
    pub glued_text_ids: Vec<usize>,
}

impl PreArbitrationReport {
    pub fn needs_ai(&self) -> bool {
        !self.filter_suspect_ids.is_empty() || !self.glued_text_ids.is_empty()
    }
}

/// Layer 1 physical & heuristic pre-arbitration (0 ms, no LLM required).
/// - Auto-disables obvious watermarks/handles and high-motion unboxed physical scene text (never deletes).
/// - Strictly separates genuine `filter_suspect_ids` (overlapping ALL-CAPS shirts, font outliers, isolated regions)
///   from `glued_text_ids` (real spoken captions whose words OCR glued together).
pub fn apply_physical_pre_arbitration(
    events: &mut [SubtitleEvent],
    video_w: u32,
    video_h: u32,
) -> PreArbitrationReport {
    if events.is_empty() {
        return PreArbitrationReport::default();
    }

    let mixed_case_count = events
        .iter()
        .filter(|e| e.raw_text.chars().any(|c| c.is_lowercase()))
        .count();

    let mut fonts: Vec<f32> = events
        .iter()
        .filter_map(|e| e.estimated_font_px)
        .filter(|&f| f > 4.0)
        .collect();
    fonts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_font = if fonts.is_empty() {
        None
    } else {
        Some(fonts[fonts.len() / 2])
    };

    let jitter_thresh = (video_w.max(video_h) as f32 * 0.014).max(7.0);
    let snapshot: Vec<ArbEventSnap> = events
        .iter()
        .map(|e| ArbEventSnap {
            id: e.id,
            start_ms: e.start_ms,
            end_ms: e.end_ms,
            block_label: e.block_label.clone(),
            bbox_px: e.bbox_px,
            estimated_font_px: e.estimated_font_px,
            raw_text: e.raw_text.clone(),
            pixel_instability: e.pixel_instability,
        })
        .collect();
    let total_events = events.len();
    let min_start_all = events.iter().map(|e| e.start_ms).min().unwrap_or(0);
    let max_end_all = events.iter().map(|e| e.end_ms).max().unwrap_or(1);
    let total_span = max_end_all.saturating_sub(min_start_all).max(1);
    let mut filter_suspect_ids: Vec<usize> = Vec::new();
    let mut glued_text_ids: Vec<usize> = Vec::new();

    for (idx, ev) in events.iter_mut().enumerate() {
        if has_glued_ocr_words(&ev.raw_text) {
            glued_text_ids.push(ev.id);
        }

        // Verified repeating digital caption families (e.g. "19 year olds in 2005" -> "2015" -> "2025")
        // are mathematically guaranteed not to be static physical shirt/wall prints — ONLY when physically steady!
        if ev.motion_jitter_px <= 3.5
            && ev.pixel_instability < 18.0
            && is_in_repeating_caption_family(idx, &snapshot, video_w, video_h)
        {
            continue;
        }

        let mut is_filter_suspect = false;

        if is_watermark_or_handle(&ev.raw_text) && ev.raw_text.split_whitespace().count() <= 3 {
            ev.enabled = false;
            ev.filter_reason = Some("Auto: Marca d'água / UI".into());
            is_filter_suspect = true;
        } else if ev.raw_text.split_whitespace().count() <= 3
            && ev.raw_text.chars().count() <= 24
            && ev.bbox_px.map(|eb| {
                snapshot.iter().any(|other| {
                    other.id != ev.id
                        && is_watermark_or_handle(&other.raw_text)
                        && ev.start_ms < other.end_ms
                        && other.start_ms < ev.end_ms
                        && other.bbox_px.map(|ob| {
                            let handle_h = ob[3].saturating_sub(ob[1]).max(16) as f32;
                            let left_close = (eb[0] as f32 - ob[0] as f32).abs() <= 80.0;
                            let directly_above = eb[3] <= ob[1] + 16
                                && ob[1].saturating_sub(eb[3]) as f32 <= handle_h * 2.2;
                            left_close && directly_above
                        }).unwrap_or(false)
                })
            }).unwrap_or(false)
        {
            // Social-post author display name sitting directly above a `@handle` (e.g. Tweet header)
            ev.enabled = false;
            ev.filter_reason = Some("Auto: Autor / Perfil UI".into());
            is_filter_suspect = true;
        } else if !ev.has_box_bg
            && ev.raw_text.split_whitespace().count() == 1
            && ev.raw_text.trim().chars().count() >= 5
            && ev.end_ms.saturating_sub(ev.start_ms) as f64 >= total_span as f64 * 0.65
            && median_font
                .zip(ev.estimated_font_px)
                .map(|(med, f)| f < med * 0.62)
                .unwrap_or(false)
            && ev.bbox_px
                .map(|eb| {
                    snapshot
                        .iter()
                        .filter(|other| {
                            other.id != ev.id
                                && other
                                    .bbox_px
                                    .map(|ob| !same_vertical_band(eb, ob))
                                    .unwrap_or(false)
                        })
                        .count()
                        >= 3
                })
                .unwrap_or(false)
        {
            // Persistent tiny-font single-token channel watermark (e.g. `@NEUROGLOBE` misread as `GNEUROGLOBE`)
            ev.enabled = false;
            ev.filter_reason = Some("Auto: Marca d'água / UI".into());
            is_filter_suspect = true;
        } else if ev.motion_jitter_px > jitter_thresh {
            ev.enabled = false;
            ev.filter_reason = Some("Auto: Texto em movimento".into());
            is_filter_suspect = true;
        } else if (ev.pixel_instability >= 24.0 && ev.motion_jitter_px >= 3.0
            || ev.pixel_instability >= 35.0 && ev.motion_jitter_px >= 1.0)
            && ev.reveal_steps.len() < 2
        {
            ev.enabled = false;
            ev.filter_reason = Some("Auto: Estampa / texto na cena".into());
            is_filter_suspect = true;
        }

        if ev.pixel_instability >= 13.0 {
            is_filter_suspect = true;
        }

        if ev.confidence < 0.78 {
            is_filter_suspect = true;
        }
        if is_all_caps_phrase(&ev.raw_text) && mixed_case_count >= 2 {
            is_filter_suspect = true;
        }
        if !ev.block_label.is_empty()
            && snapshot.iter().any(|other| {
                other.id != ev.id
                    && other.block_label == ev.block_label
                    && ev.start_ms < other.end_ms
                    && other.start_ms < ev.end_ms
            })
        {
            is_filter_suspect = true;
        }
        if total_events >= 3 && !ev.has_box_bg {
            if let (Some(f), Some(med)) = (ev.estimated_font_px, median_font) {
                if f > med * 1.60 || f < med * 0.58 {
                    is_filter_suspect = true;
                }
            }
        }
        if total_events >= 4 && !ev.has_box_bg && !ev.block_label.is_empty() {
            let region_count = snapshot
                .iter()
                .filter(|other| other.block_label == ev.block_label)
                .count();
            if region_count == 1 {
                is_filter_suspect = true;
            }
        }

        if is_filter_suspect {
            filter_suspect_ids.push(ev.id);
        }
    }

    // Propagate confirmed physical scene/shirt prints to sibling fragments of the exact same
    // printed object (e.g. brief still frames of "I DO NOT WANT TO" / "ERROR:" on a shirt).
    let confirmed_prints: Vec<(String, Option<[u32; 4]>)> = events
        .iter()
        .filter(|e| {
            !e.enabled
                && e.filter_reason
                    .as_deref()
                    .is_some_and(|r| r.contains("Estampa") || r.contains("movimento"))
        })
        .map(|e| (e.raw_text.clone(), e.bbox_px))
        .collect();
    if !confirmed_prints.is_empty() {
        for ev in events.iter_mut() {
            if !ev.enabled {
                continue;
            }
            let ev_words: Vec<String> = ev
                .raw_text
                .split_whitespace()
                .map(|w| {
                    w.chars()
                        .filter(|c| c.is_ascii_alphanumeric())
                        .collect::<String>()
                        .to_ascii_uppercase()
                })
                .filter(|w| w.len() >= 3)
                .collect();
            let matches_print = confirmed_prints.iter().any(|(pt, pbox)| {
                let sim = normalized_similarity(&ev.raw_text, pt) >= 0.45;
                let shared_words = if !sim && ev_words.len() >= 2 {
                    let pt_up = pt.to_ascii_uppercase();
                    ev_words.iter().filter(|w| pt_up.contains(w.as_str())).count() >= 2
                } else {
                    false
                };
                if !sim && !shared_words {
                    return false;
                }
                match (ev.bbox_px, *pbox) {
                    (Some(eb), Some(pb)) => {
                        let ecx = (eb[0] + eb[2]) as f32 * 0.5;
                        let ecy = (eb[1] + eb[3]) as f32 * 0.5;
                        let pcx = (pb[0] + pb[2]) as f32 * 0.5;
                        let pcy = (pb[1] + pb[3]) as f32 * 0.5;
                        (ecx - pcx).abs() <= video_w as f32 * 0.25
                            && (ecy - pcy).abs() <= video_h as f32 * 0.15
                    }
                    _ => true,
                }
            });
            if matches_print {
                ev.enabled = false;
                ev.reveal_steps.clear();
                ev.filter_reason = Some("Auto: Estampa / texto na cena".into());
                filter_suspect_ids.push(ev.id);
            }
        }
    }

    filter_suspect_ids.sort_unstable();
    filter_suspect_ids.dedup();
    glued_text_ids.sort_unstable();
    glued_text_ids.dedup();

    PreArbitrationReport {
        filter_suspect_ids,
        glued_text_ids,
    }
}

pub fn normalized_similarity(a: &str, b: &str) -> f32 {
    let sa: Vec<char> = a.to_lowercase().chars().collect();
    let sb: Vec<char> = b.to_lowercase().chars().collect();
    let max_len = sa.len().max(sb.len());
    if max_len == 0 {
        return 1.0;
    }
    let mut prev: Vec<usize> = (0..=sb.len()).collect();
    let mut curr = vec![0usize; sb.len() + 1];
    for (i, ca) in sa.iter().enumerate() {
        curr[0] = i + 1;
        for (j, cb) in sb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    1.0 - (prev[sb.len()] as f32 / max_len as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multi_block_simultaneous_tracking() {
        assert!(normalized_similarity("Hello world", "Hello world!") > 0.85);
        assert!(normalized_similarity("Hello", "Goodbye") < 0.3);

        let title_blk = FrameTextBlock {
            bbox: [120, 520, 600, 600],
            line_bboxes: vec![[120, 520, 600, 558], [260, 562, 460, 600]],
            text: "19 year olds in 2025".into(),
            confidence: 0.96,
            estimated_font_px: 44.0,
            fg_color: Some(RgbaColor::new(255, 255, 255, 255)),
            bold_original: true,
            has_box_bg: true,
            box_bg_color: Some(RgbaColor::new(12, 12, 14, 225)),
            block_label: "Centro".into(),
            frame_pixel_mad: None,
        };
        let speech1 = FrameTextBlock {
            bbox: [80, 960, 640, 1020],
            line_bboxes: vec![[80, 960, 640, 1020]],
            text: "I just built an AI wrapper".into(),
            confidence: 0.93,
            estimated_font_px: 28.0,
            fg_color: Some(RgbaColor::new(255, 255, 255, 255)),
            bold_original: false,
            has_box_bg: false,
            box_bg_color: None,
            block_label: "Rodapé".into(),
            frame_pixel_mad: None,
        };
        let speech2 = FrameTextBlock {
            bbox: [90, 960, 630, 1020],
            line_bboxes: vec![[90, 960, 630, 1020]],
            text: "Should I sell it today?".into(),
            confidence: 0.95,
            estimated_font_px: 28.0,
            fg_color: Some(RgbaColor::new(255, 255, 255, 255)),
            bold_original: false,
            has_box_bg: false,
            box_bg_color: None,
            block_label: "Rodapé".into(),
            frame_pixel_mad: None,
        };

        let samples = vec![
            (500, vec![title_blk.clone(), speech1.clone()]),
            (1000, vec![title_blk.clone(), speech1.clone()]),
            (2000, vec![title_blk.clone(), speech2.clone()]),
            (2500, vec![title_blk.clone(), speech2.clone()]),
        ];
        let evs = consolidate_ocr_timeline(&samples, 500, 1280);
        assert_eq!(evs.len(), 3, "Expected 1 persistent center title + 2 bottom speeches");
        assert_eq!(evs[0].raw_text, "19 year olds in 2025");
        assert_eq!(evs[0].start_ms, 500);
        assert_eq!(evs[0].end_ms, 3000);
        assert!(evs[0].has_box_bg);
        assert_eq!(evs[0].block_label, "Centro");
        assert_eq!(evs[1].raw_text, "I just built an AI wrapper");
        assert_eq!(evs[2].raw_text, "Should I sell it today?");
    }

    #[test]
    fn test_different_years_never_merge() {
        let mk = |year: &str| FrameTextBlock {
            bbox: [108, 438, 371, 568],
            line_bboxes: vec![[108, 438, 371, 498], [180, 502, 298, 568]],
            text: format!("19 year olds in {}", year),
            confidence: 0.96,
            estimated_font_px: 42.0,
            fg_color: Some(RgbaColor::new(255, 255, 255, 255)),
            bold_original: true,
            has_box_bg: true,
            box_bg_color: None,
            block_label: "Centro".into(),
            frame_pixel_mad: None,
        };
        let samples = vec![
            (0, vec![mk("2005")]),
            (500, vec![mk("2005")]),
            (1000, vec![mk("2025")]),
            (1500, vec![mk("2025")]),
        ];
        let evs = consolidate_ocr_timeline(&samples, 500, 854);
        assert_eq!(evs.len(), 2, "2005 and 2025 must remain distinct events");
        assert!(evs[0].raw_text.contains("2005"));
        assert!(evs[1].raw_text.contains("2025"));
        assert_eq!(digits_signature("I9 year olds in 2025"), digits_signature("19 year olds in 2025"));
        assert_ne!(digits_signature("19 year olds in 2025"), digits_signature("19 year olds in 2035"));
    }

    #[test]
    fn test_roi_filtering() {
        let rois = vec![
            RoiBox::normalized(RoiKind::Include, 0.0, 0.7, 1.0, 1.0),
            RoiBox::normalized(RoiKind::Exclude, 0.8, 0.8, 1.0, 1.0),
        ];
        assert!(bbox_passes_rois([200, 600, 800, 680], 1280, 720, &rois));
        // Top watermark excluded by Include ROI
        assert!(!bbox_passes_rois([100, 20, 300, 80], 1280, 720, &rois));
        // Bottom-right corner excluded by Exclude ROI
        assert!(!bbox_passes_rois([1100, 620, 1250, 700], 1280, 720, &rois));
    }

    #[test]
    fn test_physical_pre_arbitration_flags_watermark_jitter_and_overlap() {
        let mk = |id: usize, start: u64, end: u64, text: &str, region: &str, box_bg: bool, jitter: f32| {
            SubtitleEvent {
                id,
                start_ms: start,
                end_ms: end,
                raw_text: text.into(),
                translated_text: String::new(),
                confidence: 0.95,
                bbox_px: Some([100, 400, 380, 460]),
                line_bboxes_px: vec![[100, 400, 380, 460]],
                estimated_font_px: Some(32.0),
                fg_color: None,
                bold_original: None,
                has_box_bg: box_bg,
                box_bg_color: None,
                block_label: region.into(),
                enabled: true,
                font_scale: 1.0,
                offset_x_px: 0,
                offset_y_px: 0,
                text_align: None,
                ass_override: String::new(),
                motion_jitter_px: jitter,
                pixel_instability: 0.0,
                filter_reason: None,
                reveal_steps: Vec::new(),
                dub_script: String::new(),
                dub_emotion: None,
                dub_enabled: true,
            }
        };

        // Clean, static, non-overlapping captions -> 0 suspects (won't wake LLM)
        let mut clean = vec![
            mk(1, 0, 2000, "19 year olds in 2005", "Centro", true, 0.5),
            mk(2, 0, 2000, "wow I just created my own website", "Rodapé", false, 0.8),
        ];
        assert!(!apply_physical_pre_arbitration(&mut clean, 480, 854).needs_ai());

        // Real-world tricky clip: repeating Centro titles (#1/#2) + overlapping ALL-CAPS shirt (#3)
        // + glued non-camel caption (#4 "Ishouldcreatethe next MySpace") + watermark (#0) + moving prop (#5)
        let mut tricky = vec![
            mk(1, 0, 2000, "@creatorhandle", "Topo", false, 0.2),
            mk(2, 0, 3000, "19 year olds in 2005", "Centro", false, 0.3),
            mk(3, 3500, 5400, "Ishouldcreatethe next MySpace", "Rodapé", false, 0.5),
            mk(4, 5500, 7500, "19 year olds in 2015", "Centro", false, 0.4),
            mk(5, 5500, 7500, "I DO NOT WANT TO", "Centro", false, 1.2),
            mk(6, 5500, 7500, "wowIjustcreatedmyown iPhoneapp", "Rodapé", false, 0.6),
            mk(7, 9100, 10500, "Random hoodie logo", "Centro", false, 18.0),
        ];
        // Give shirt #5 its own distinct bbox below the Centro title anchor
        tricky[4].bbox_px = Some([140, 580, 340, 620]);
        tricky[6].bbox_px = Some([20, 200, 120, 240]);
        let report = apply_physical_pre_arbitration(&mut tricky, 480, 854);
        assert!(!tricky[0].enabled, "Watermark must be auto-disabled");
        assert!(tricky[0].filter_reason.as_deref().unwrap().contains("Marca d'água"));
        assert!(!tricky[6].enabled, "High-motion unboxed text must be auto-disabled");
        assert!(tricky[6].filter_reason.as_deref().unwrap().contains("movimento"));
        assert!(!report.filter_suspect_ids.contains(&2), "Repeating title #2 must be protected");
        assert!(!report.filter_suspect_ids.contains(&4), "Repeating title #4 overlapping shirt must be protected");
        assert!(report.filter_suspect_ids.contains(&5), "Overlapping ALL-CAPS shirt #5 must be filter-suspect");
        assert!(!report.filter_suspect_ids.contains(&3), "Glued Rodapé caption #3 must NOT be filter-suspect");
        assert!(!report.filter_suspect_ids.contains(&6), "Glued Rodapé caption #6 must NOT be filter-suspect");
        assert!(report.glued_text_ids.contains(&3), "16-char non-camel glued #3 ('Ishouldcreatethe') must be in glued_text_ids");
        assert!(report.glued_text_ids.contains(&6), "Glued caption #6 must be in glued_text_ids");
        assert!(!is_plausible_watermark("wowIjustcreatedmyown WebsiteWithHTML"));
        assert!(!is_plausible_watermark("Ishouldcreatethe next MySpace"));
        assert!(is_plausible_watermark("@creatorhandle"));
    }

    #[test]
    fn test_compute_text_pixel_mad_separates_digital_overlay_from_moving_shirt() {
        let mut prev = RgbImage::from_pixel(120, 60, image::Rgb([30, 30, 35]));
        let mut curr_digital = RgbImage::from_pixel(120, 60, image::Rgb([70, 65, 60])); // Moving background!
        let mut curr_shirt = RgbImage::from_pixel(120, 60, image::Rgb([30, 30, 35]));

        // Draw crisp white vertical strokes at x = 20, 30, 40, 50 (y = 15..45)
        for &sx in &[20u32, 30, 40, 50] {
            for y in 15..45 {
                for dx in 0..3 {
                    prev.put_pixel(sx + dx, y, image::Rgb([255, 255, 255]));
                    // Digital overlay stays pixel-locked at exact same coords
                    curr_digital.put_pixel(sx + dx, y, image::Rgb([255, 255, 255]));
                    // Shirt text shifts by 4px with body motion
                    curr_shirt.put_pixel(sx + dx + 4, y, image::Rgb([235, 230, 225]));
                }
            }
        }

        let bbox = [[16, 12, 70, 48]];
        let fg = Some(RgbaColor::new(255, 255, 255, 255));
        let mad_digital = compute_text_pixel_mad(&prev, &curr_digital, &bbox, fg).unwrap();
        let mad_shirt = compute_text_pixel_mad(&prev, &curr_shirt, &bbox, fg).unwrap();
        assert!(
            mad_digital < 12.0,
            "Digital overlay letter strokes should stay locked, got MAD={}",
            mad_digital
        );
        assert!(
            mad_shirt > 40.0,
            "Shifted shirt print should produce high letter MAD, got MAD={}",
            mad_shirt
        );
    }

    #[test]
    fn test_same_line_short_word_merge() {
        let dets = vec![
            FrameOcrDetection {
                bbox: [90, 536, 112, 604],
                text: "I".into(),
                confidence: 0.92,
            },
            FrameOcrDetection {
                bbox: [130, 536, 848, 604],
                text: "just learned that".into(),
                confidence: 0.96,
            },
        ];
        let merged = merge_same_line_detections(&dets);
        assert_eq!(merged.len(), 1, "Expected leading 'I' to merge with same-line text");
        assert_eq!(merged[0].text, "I just learned that");
        assert_eq!(merged[0].bbox, [90, 536, 848, 604]);
    }

    #[test]
    fn test_incremental_text_chain_merges_and_detects_left_align() {
        let mk = |text: &str, bbox: [u32; 4], lines: Vec<[u32; 4]>| FrameTextBlock {
            bbox,
            line_bboxes: lines,
            text: text.into(),
            confidence: 0.95,
            estimated_font_px: 88.0,
            fg_color: Some(RgbaColor::new(225, 225, 225, 255)),
            bold_original: true,
            has_box_bg: false,
            box_bg_color: None,
            block_label: "Centro".into(),
            frame_pixel_mad: Some(0.5),
        };
        let samples = vec![
            (2500, vec![mk("I just", [90, 534, 308, 604], vec![[90, 534, 308, 604]])]),
            (3500, vec![mk("I just learned that", [90, 536, 848, 604], vec![[90, 536, 848, 604]])]),
            (5000, vec![mk("I just learned that 1 horse", [90, 536, 1172, 604], vec![[90, 536, 1172, 604]])]),
            (
                8500,
                vec![mk(
                    "I just learned that 1 horse has about 15\nhorsepower",
                    [90, 536, 1752, 735],
                    vec![[90, 536, 1752, 604], [96, 669, 598, 735]],
                )],
            ),
            (
                14000,
                vec![mk(
                    "I just learned that 1 horse has about 15\nhorsepower and I'm so mad I can't think\nstraight",
                    [90, 536, 1816, 868],
                    vec![[90, 536, 1752, 604], [96, 667, 1816, 733], [98, 800, 414, 868]],
                )],
            ),
        ];
        // Use step_ms=3000 in synthetic test to simulate continuous presence across key snapshots
        let evs = consolidate_ocr_timeline(&samples, 3000, 1080);
        assert_eq!(evs.len(), 1, "Incremental typewriter chain must consolidate into 1 event, got: {:?}", evs);
        assert!(evs[0].raw_text.contains("straight"));
        assert!(evs[0].reveal_steps.len() >= 3, "Expected reveal_steps, got {:?}", evs[0].reveal_steps);
        assert!(
            evs[0].motion_jitter_px < 10.0,
            "Anchor-aware jitter for left-aligned growing text must be tiny, got {}",
            evs[0].motion_jitter_px
        );
        assert_eq!(evs[0].text_align, Some(TextAlign::Left), "Multi-line left-aligned tweet should auto-detect TextAlign::Left");
    }

    #[test]
    fn test_persistent_tiny_watermark_and_same_vertical_band() {
        assert!(same_vertical_band([214, 292, 862, 346], [311, 292, 636, 350]));
        assert!(!same_vertical_band([214, 292, 862, 346], [796, 560, 997, 588]));

        let mk_cap = |id: usize, start: u64, end: u64, text: &str, bbox: [u32; 4], font_px: f32| {
            SubtitleEvent {
                id,
                start_ms: start,
                end_ms: end,
                raw_text: text.into(),
                translated_text: String::new(),
                confidence: 0.98,
                bbox_px: Some(bbox),
                line_bboxes_px: vec![bbox],
                estimated_font_px: Some(font_px),
                fg_color: None,
                bold_original: None,
                has_box_bg: false,
                box_bg_color: None,
                block_label: "Topo".into(),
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
        };
        let mut evs = vec![
            mk_cap(1, 0, 1100, "Neuroscience shows", [214, 292, 862, 346], 74.0),
            mk_cap(2, 1150, 1700, "that when you", [311, 292, 636, 350], 77.0),
            mk_cap(3, 1000, 5000, "GNEUROGLOBE", [796, 560, 997, 588], 37.0),
            mk_cap(4, 1750, 2200, "focus on", [401, 290, 584, 344], 71.0),
            mk_cap(5, 2250, 2750, "the good", [391, 288, 560, 346], 77.0),
        ];
        let _ = apply_physical_pre_arbitration(&mut evs, 1080, 1920);
        assert!(!evs[2].enabled, "Persistent tiny-font watermark GNEUROGLOBE must be auto-disabled");
        assert!(evs[0].enabled && evs[1].enabled && evs[3].enabled && evs[4].enabled);
    }

    #[test]
    fn test_belongs_to_same_block_separates_dark_shirt_from_light_caption() {
        let mut img = RgbImage::from_pixel(480, 854, image::Rgb([60, 85, 115]));
        // White shirt error dialog [240..420, 460..500] with dark black text pixels inside
        for y in 460..500 {
            for x in 240..420 {
                let is_stroke = (y >= 472 && y <= 488) && ((x / 4) % 2 == 0);
                let col = if is_stroke { [25, 25, 28] } else { [242, 244, 248] };
                img.put_pixel(x, y, image::Rgb(col));
            }
        }
        // White caption [140..420, 510..550] with dark outline border & bright white strokes
        for y in 510..550 {
            for x in 140..420 {
                let is_border = y <= 513 || y >= 547 || x <= 143 || x >= 417;
                let is_stroke = !is_border && ((x / 4) % 2 == 0);
                let col = if is_border {
                    [15, 15, 18]
                } else if is_stroke {
                    [250, 250, 252]
                } else {
                    [30, 35, 45]
                };
                img.put_pixel(x, y, image::Rgb(col));
            }
        }
        let shirt = FrameOcrDetection {
            bbox: [240, 460, 420, 500],
            text: "I DO NOT WANT TO".into(),
            confidence: 0.90,
        };
        let caption = FrameOcrDetection {
            bbox: [140, 510, 420, 550],
            text: "wow I just created my own iPhone app".into(),
            confidence: 0.97,
        };
        assert!(
            !belongs_to_same_block(&[shirt], &caption, &img),
            "Dark-on-white shirt dialog must NEVER merge with white-on-dark caption below it"
        );
    }

    #[test]
    fn test_boxed_moving_shirt_print_is_flagged_and_same_slot_clamped() {
        let mk = |id: usize, start: u64, end: u64, text: &str, bbox: [u32; 4], box_bg: bool, jitter: f32, mad: f32| {
            SubtitleEvent {
                id,
                start_ms: start,
                end_ms: end,
                raw_text: text.into(),
                translated_text: String::new(),
                confidence: 0.95,
                bbox_px: Some(bbox),
                line_bboxes_px: vec![bbox],
                estimated_font_px: Some(36.0),
                fg_color: None,
                bold_original: None,
                has_box_bg: box_bg,
                box_bg_color: None,
                block_label: "Centro".into(),
                enabled: true,
                font_scale: 1.0,
                offset_x_px: 0,
                offset_y_px: 0,
                text_align: None,
                ass_override: String::new(),
                motion_jitter_px: jitter,
                pixel_instability: mad,
                filter_reason: None,
                reveal_steps: Vec::new(),
                dub_script: String::new(),
                dub_emotion: None,
                dub_enabled: true,
            }
        };

        let mut evs = vec![
            mk(1, 0, 5600, "19 year olds in 2005", [100, 420, 380, 500], true, 0.4, 2.0),
            mk(2, 4770, 9500, "19 year olds in 2015", [100, 420, 380, 500], true, 0.5, 2.5),
            // Moving white-boxed shirt print with real jitter & pixel instability
            mk(3, 5500, 7200, "ERROR: I DO NOT WANT TO", [260, 500, 410, 540], true, 4.5, 28.0),
        ];
        clamp_overlapping_same_slot_ends(&mut evs);
        assert_eq!(
            evs[0].end_ms, 4770,
            "2005 caption must end when 2015 starts so 00:05.50 never double-stacks"
        );
        let _ = apply_physical_pre_arbitration(&mut evs, 480, 854);
        assert!(evs[0].enabled && evs[1].enabled, "Static repeating boxed pills must stay enabled");
        assert!(!evs[2].enabled, "Moving white-boxed shirt print must be auto-disabled");
    }
}
