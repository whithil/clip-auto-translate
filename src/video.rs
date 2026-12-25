use crate::ass::escape_ffmpeg_filter_path;
use anyhow::{anyhow, Context, Result};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

#[derive(Debug, Clone)]
pub struct DecodedFrame {
    pub width: u32,
    pub height: u32,
    pub timestamp_ms: u64,
    pub is_ass_baked: bool,
    /// Straight RGBA8 pixels (`width * height * 4`).
    pub rgba: Arc<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeRequest {
    pub video_path: PathBuf,
    pub timestamp_ms: u64,
    pub target_w: u32,
    pub target_h: u32,
    /// Optional `.ass` path to render 1:1 via ffmpeg `libass`.
    pub ass_preview_path: Option<PathBuf>,
    /// Monotonic generation token to bust cache when `.ass` content changes.
    pub ass_generation: u64,
}

struct DecoderShared {
    pending: Option<DecodeRequest>,
    latest_frame: Option<DecodedFrame>,
    shutdown: bool,
}

/// Asynchronous video frame decoder using a dedicated background thread with
/// latest-request-wins coalescing and an in-RAM LRU cache so mouse scrubbing
/// never blocks the GPUI render thread.
pub struct AsyncFrameDecoder {
    shared: Arc<(Mutex<DecoderShared>, Condvar)>,
    _worker: Option<thread::JoinHandle<()>>,
}

impl AsyncFrameDecoder {
    pub fn new() -> Self {
        let shared = Arc::new((
            Mutex::new(DecoderShared {
                pending: None,
                latest_frame: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let shared_bg = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("video-frame-decoder".into())
            .spawn(move || decoder_loop(shared_bg))
            .ok();

        Self {
            shared,
            _worker: worker,
        }
    }

    /// Submit a seek/frame request. If a previous request hasn't started yet, it is replaced
    /// immediately (latest-request-wins) so dragging the timeline stays ultra-fluid.
    pub fn request_frame(&self, req: DecodeRequest) {
        let (lock, cv) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.pending = Some(req);
            cv.notify_one();
        }
    }

    /// Poll the latest decoded frame if a new one has arrived since the last poll.
    pub fn take_latest(&self) -> Option<DecodedFrame> {
        let (lock, _) = &*self.shared;
        lock.lock().ok()?.latest_frame.take()
    }
}

impl Default for AsyncFrameDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for AsyncFrameDecoder {
    fn drop(&mut self) {
        let (lock, cv) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.shutdown = true;
            cv.notify_one();
        }
    }
}

#[derive(PartialEq, Eq)]
struct CacheKey {
    video_path: PathBuf,
    /// Quantized to 40ms buckets (~25 fps) for snappy repeat scrubbing.
    bucket_ms: u64,
    target_w: u32,
    target_h: u32,
    ass_gen: u64,
    ass_baked: bool,
}

fn decoder_loop(shared: Arc<(Mutex<DecoderShared>, Condvar)>) {
    const MAX_CACHE: usize = 48;
    let mut cache: VecDeque<(CacheKey, DecodedFrame)> = VecDeque::with_capacity(MAX_CACHE);

    loop {
        let req = {
            let (lock, cv) = &*shared;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            while guard.pending.is_none() && !guard.shutdown {
                guard = match cv.wait(guard) {
                    Ok(g) => g,
                    Err(_) => return,
                };
            }
            if guard.shutdown {
                return;
            }
            guard.pending.take()
        };

        let Some(req) = req else { continue };
        let key = CacheKey {
            video_path: req.video_path.clone(),
            bucket_ms: (req.timestamp_ms / 40) * 40,
            target_w: req.target_w,
            target_h: req.target_h,
            ass_gen: req.ass_generation,
            ass_baked: req.ass_preview_path.is_some(),
        };

        if let Some(pos) = cache.iter().position(|(k, _)| *k == key) {
            let (k, mut frame) = cache.remove(pos).unwrap();
            frame.timestamp_ms = req.timestamp_ms;
            let out_frame = frame.clone();
            cache.push_back((k, frame));
            let (lock, _) = &*shared;
            if let Ok(mut guard) = lock.lock() {
                guard.latest_frame = Some(out_frame);
            }
            continue;
        }

        if let Ok(frame) = decode_single_frame_rgba(
            &req.video_path,
            req.timestamp_ms,
            req.target_w,
            req.target_h,
            req.ass_preview_path.as_deref(),
        ) {
            let out_frame = frame.clone();
            if cache.len() >= MAX_CACHE {
                cache.pop_front();
            }
            cache.push_back((key, frame));

            let (lock, _) = &*shared;
            if let Ok(mut guard) = lock.lock() {
                guard.latest_frame = Some(out_frame);
            }
        }
    }
}

/// Decode a single frame at `timestamp_ms` into straight RGBA8 bytes at `(target_w, target_h)`.
/// When `ass_preview_path` is provided, applies `libass` via ffmpeg's `ass=` filter for 1:1 preview.
pub fn decode_single_frame_rgba(
    video_path: &Path,
    timestamp_ms: u64,
    target_w: u32,
    target_h: u32,
    ass_preview_path: Option<&Path>,
) -> Result<DecodedFrame> {
    let w = target_w.max(16);
    let h = target_h.max(16);
    let ts_sec = timestamp_ms as f64 / 1000.0;

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error"]);

    // When baking ASS subtitles, `-ss` after `-i` or `-copyts` keeps subtitle timestamps aligned!
    let vf = if let Some(ass_path) = ass_preview_path {
        let escaped = escape_ffmpeg_filter_path(ass_path);
        cmd.args(["-ss", &format!("{:.3}", ts_sec), "-copyts", "-i"])
            .arg(video_path);
        format!("ass='{}',scale={}:{}", escaped, w, h)
    } else {
        cmd.args(["-ss", &format!("{:.3}", ts_sec), "-i"])
            .arg(video_path);
        format!("scale={}:{}", w, h)
    };

    let out = cmd
        .args([
            "-frames:v",
            "1",
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("Falha ao decodificar frame via ffmpeg")?;

    let expected = (w as usize) * (h as usize) * 4;
    if !out.status.success() || out.stdout.len() < expected {
        return Err(anyhow!(
            "ffmpeg não retornou frame RGBA completo ({} / {} bytes): {}",
            out.stdout.len(),
            expected,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }

    let mut bytes = out.stdout;
    bytes.truncate(expected);

    Ok(DecodedFrame {
        width: w,
        height: h,
        timestamp_ms,
        is_ass_baked: ass_preview_path.is_some(),
        rgba: Arc::new(bytes),
    })
}

/// Compute aspect-preserving display dimensions inside `(max_w, max_h)` snapped to even numbers.
pub fn fit_preview_size(src_w: u32, src_h: u32, max_w: u32, max_h: u32) -> (u32, u32) {
    let sw = src_w.max(16) as f64;
    let sh = src_h.max(16) as f64;
    let scale = (max_w as f64 / sw).min(max_h as f64 / sh).min(1.0);
    let w = ((sw * scale).round() as u32).max(16);
    let h = ((sh * scale).round() as u32).max(16);
    (w - (w % 2), h - (h % 2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fit_preview_size_even() {
        assert_eq!(fit_preview_size(1920, 1080, 960, 540), (960, 540));
        assert_eq!(fit_preview_size(1080, 1920, 960, 540), (304, 540));
    }
}
