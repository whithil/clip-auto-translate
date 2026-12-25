use crate::llm::{download_file_streaming, DownloadProgress};
use crate::model::{
    onnx_models_dir, runtime_dir, OcrScriptPack, RgbaColor, RoiBox, RoiKind, SubtitleEvent,
    VideoInfo,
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
    let eff_fps = sample_fps.clamp(0.5, 6.0);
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
            let frac = (0.10 + 0.85 * (frame_idx as f32 / est_frames as f32)).min(0.95);
            cb(frac, &format!("OCR analisando quadro {}/~{}...", frame_idx, est_frames));
        }
    }

    let _ = child.wait();
    // Explicitly drop ONNX sessions to release memory immediately
    drop(det_session);
    drop(rec_session);

    let step_ms = (1000.0 / eff_fps as f64).round() as u64;
    let events = consolidate_ocr_timeline(&timeline_samples, step_ms, h);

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

    let min_box_w = ((orig_w as f32) * 0.08).max(34.0) as u32;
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

/// Cluster individual OCR line detections on a single frame into spatially independent text blocks
/// (e.g., separating a centered meme/title box from spoken subtitles at the bottom).
fn cluster_frame_detections(dets: &[FrameOcrDetection], img: &RgbImage) -> Vec<FrameTextBlock> {
    if dets.is_empty() {
        return Vec::new();
    }
    let w = img.width().max(1);
    let h = img.height().max(1);

    // Sort top-to-bottom, left-to-right
    let mut sorted = dets.to_vec();
    sorted.sort_by_key(|d| (d.bbox[1], d.bbox[0]));

    let mut groups: Vec<Vec<FrameOcrDetection>> = Vec::new();
    for det in sorted {
        let mut best_group: Option<usize> = None;
        for (gi, grp) in groups.iter().enumerate() {
            if belongs_to_same_block(grp, &det, w) {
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
            // Calibrated 1:1 for `libass`: ASS `Fontsize` is full EM box (~1.18x DBNet line box)
            // so visible glyph cap height matches the original video text!
            let estimated_font_px = (median_h * 1.18).clamp(20.0, 96.0);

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

fn belongs_to_same_block(grp: &[FrameOcrDetection], cand: &FrameOcrDetection, img_w: u32) -> bool {
    let cand_h = cand.bbox[3].saturating_sub(cand.bbox[1]).max(8) as f32;
    let cand_cx = (cand.bbox[0] + cand.bbox[2]) as f32 * 0.5;
    let cand_w = cand.bbox[2].saturating_sub(cand.bbox[0]).max(1) as f32;

    for existing in grp {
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
        if v_gap > avg_h * 0.90 {
            continue;
        }
        // Horizontal overlap or close center alignment
        let inter_x0 = existing.bbox[0].max(cand.bbox[0]);
        let inter_x1 = existing.bbox[2].min(cand.bbox[2]);
        let overlap_w = inter_x1.saturating_sub(inter_x0) as f32;
        let ex_w = existing.bbox[2].saturating_sub(existing.bbox[0]).max(1) as f32;
        let overlap_ratio = overlap_w / ex_w.min(cand_w);
        let ex_cx = (existing.bbox[0] + existing.bbox[2]) as f32 * 0.5;
        let center_close = (ex_cx - cand_cx).abs() <= img_w as f32 * 0.22;

        // Font height should be reasonably similar within the same paragraph block
        let height_ratio = ex_h.max(cand_h) / ex_h.min(cand_h).max(1.0);
        if (overlap_ratio >= 0.20 || center_close) && height_ratio <= 1.65 {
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
        prev_center: (f32, f32),
        jitter_sum: f32,
        jitter_samples: usize,
        mad_samples: Vec<f32>,
    }

    let mut finished: Vec<ActiveTrack> = Vec::new();
    let mut active: Vec<ActiveTrack> = Vec::new();
    let fh = frame_h.max(1) as f32;

    for (ts_ms, blocks) in samples {
        let mut matched_track = vec![false; active.len()];

        for blk in blocks {
            // Find best matching active track by spatial proximity + text similarity
            let blk_cy = (blk.bbox[1] + blk.bbox[3]) as f32 * 0.5;
            let blk_digits = digits_signature(&blk.text);
            let mut best_ti: Option<usize> = None;
            let mut best_score = 0.0_f32;

            for (ti, tr) in active.iter().enumerate() {
                if matched_track[ti] || ts_ms.saturating_sub(tr.last_ms) > step_ms * 2 + 250 {
                    continue;
                }
                // Never merge blocks whose numbers/years changed (e.g. "2005" vs "2015" vs "2025")
                if digits_signature(&tr.text) != blk_digits {
                    continue;
                }
                let tr_cy = (tr.bbox[1] + tr.bbox[3]) as f32 * 0.5;
                let iou = bbox_iou(tr.bbox, blk.bbox);
                let close_y = (tr_cy - blk_cy).abs() < fh * 0.10;
                if iou < 0.22 && !close_y {
                    continue;
                }
                let sim = normalized_similarity(&tr.text, &blk.text);
                if sim >= 0.70 {
                    let score = sim + iou * 0.5;
                    if score > best_score {
                        best_score = score;
                        best_ti = Some(ti);
                    }
                }
            }

            if let Some(ti) = best_ti {
                matched_track[ti] = true;
                let tr = &mut active[ti];
                tr.last_ms = *ts_ms;
                tr.hit_count += 1;
                let cx = (blk.bbox[0] + blk.bbox[2]) as f32 * 0.5;
                let cy = (blk.bbox[1] + blk.bbox[3]) as f32 * 0.5;
                tr.jitter_sum += (cx - tr.prev_center.0).hypot(cy - tr.prev_center.1);
                tr.jitter_samples += 1;
                tr.prev_center = (cx, cy);
                if tr.hit_count >= 2 {
                    if let Some(mad) = blk.frame_pixel_mad {
                        tr.mad_samples.push(mad);
                    }
                }
                if blk.confidence > tr.best_conf {
                    tr.best_conf = blk.confidence;
                    tr.text = blk.text.clone();
                    tr.line_bboxes = blk.line_bboxes.clone();
                    if blk.fg_color.is_some() {
                        tr.fg_color = blk.fg_color;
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
                    prev_center: (
                        (blk.bbox[0] + blk.bbox[2]) as f32 * 0.5,
                        (blk.bbox[1] + blk.bbox[3]) as f32 * 0.5,
                    ),
                    jitter_sum: 0.0,
                    jitter_samples: 0,
                    mad_samples: Vec::new(),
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
    // Filter 1-frame micro-flicker noise (e.g. clothing patches/stickers like "Cay", "EYEOET")
    finished.retain(|t| {
        let trimmed = t.text.trim();
        if t.hit_count == 1 && !trimmed.contains(' ') && trimmed.chars().count() <= 6 && t.best_conf < 0.92 {
            return false;
        }
        true
    });
    finished.sort_by_key(|t| (t.start_ms, t.bbox[1]));

    finished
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
                text_align: None,
                ass_override: String::new(),
                motion_jitter_px: if c.jitter_samples > 0 {
                    c.jitter_sum / c.jitter_samples as f32
                } else {
                    0.0
                },
                pixel_instability,
                filter_reason: None,
            }
        })
        .collect()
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
    if a.pixel_instability >= 14.0
        || is_watermark_or_handle(&a.raw_text)
        || a.block_label.is_empty()
    {
        return false;
    }
    let Some(ba) = a.bbox_px else {
        return false;
    };
    let a_cx = (ba[0] + ba[2]) as f32 * 0.5;
    let a_cy = (ba[1] + ba[3]) as f32 * 0.5;
    let a_caps = is_all_caps_phrase(&a.raw_text);
    let a_digits = digits_signature(&a.raw_text);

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
        // Same typography scale (±25%)
        if let (Some(fa), Some(fb)) = (a.estimated_font_px, b.estimated_font_px) {
            if fa.max(fb) / fa.min(fb).max(1.0) > 1.25 {
                continue;
            }
        }
        // Same spatial pixel anchor
        let Some(bb) = b.bbox_px else {
            continue;
        };
        let b_cx = (bb[0] + bb[2]) as f32 * 0.5;
        let b_cy = (bb[1] + bb[3]) as f32 * 0.5;
        let same_anchor = bbox_iou(ba, bb) >= 0.30
            || ((a_cy - b_cy).abs() <= video_h as f32 * 0.05
                && (a_cx - b_cx).abs() <= video_w as f32 * 0.12);
        if !same_anchor {
            continue;
        }
        // Text MUST actually update in-place (blocks flickering static shirts/watermarks!)
        let text_updated = digits_signature(&b.raw_text) != a_digits
            || normalized_similarity(&a.raw_text, &b.raw_text) < 0.85;
        if text_updated {
            return true;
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
    let mut filter_suspect_ids: Vec<usize> = Vec::new();
    let mut glued_text_ids: Vec<usize> = Vec::new();

    for (idx, ev) in events.iter_mut().enumerate() {
        if has_glued_ocr_words(&ev.raw_text) {
            glued_text_ids.push(ev.id);
        }

        // Verified repeating digital caption families (e.g. "19 year olds in 2005" -> "2015" -> "2025")
        // are mathematically guaranteed not to be static physical shirt/wall prints.
        if is_in_repeating_caption_family(idx, &snapshot, video_w, video_h) {
            continue;
        }

        let mut is_filter_suspect = false;

        if is_watermark_or_handle(&ev.raw_text) && ev.raw_text.split_whitespace().count() <= 3 {
            ev.enabled = false;
            ev.filter_reason = Some("Auto: Marca d'água / UI".into());
            is_filter_suspect = true;
        } else if ev.motion_jitter_px > jitter_thresh && !ev.has_box_bg {
            ev.enabled = false;
            ev.filter_reason = Some("Auto: Texto em movimento".into());
            is_filter_suspect = true;
        } else if ev.pixel_instability >= 24.0 && ev.motion_jitter_px >= 3.0 && !ev.has_box_bg {
            ev.enabled = false;
            ev.filter_reason = Some("Auto: Estampa / texto na cena".into());
            is_filter_suspect = true;
        }

        if ev.pixel_instability >= 13.0 && !ev.has_box_bg {
            is_filter_suspect = true;
        }

        if ev.confidence < 0.78 {
            is_filter_suspect = true;
        }
        if is_all_caps_phrase(&ev.raw_text) && mixed_case_count >= 2 && !ev.has_box_bg {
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
}
