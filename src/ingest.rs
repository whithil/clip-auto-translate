use crate::model::{BrowserCookieChoice, ImpersonateMode, SoftSubTrack, VideoInfo, VideoMetadata};
use anyhow::{anyhow, Context, Result};
use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct HostToolsStatus {
    pub ffmpeg: Option<String>,
    pub ffprobe: Option<String>,
    pub yt_dlp: Option<String>,
    pub has_nvenc: bool,
    pub has_vaapi: bool,
}

impl HostToolsStatus {
    pub fn detect() -> Self {
        let ffmpeg = probe_tool_version("ffmpeg", &["-version"]);
        let ffprobe = probe_tool_version("ffprobe", &["-version"]);
        let yt_dlp = probe_tool_version("yt-dlp", &["--version"]);

        let encoders_out = Command::new("ffmpeg")
            .args(["-hide_banner", "-encoders"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
            .unwrap_or_default();

        Self {
            ffmpeg,
            ffprobe,
            yt_dlp,
            has_nvenc: encoders_out.contains("h264_nvenc"),
            has_vaapi: encoders_out.contains("h264_vaapi"),
        }
    }

    pub fn missing_summary(&self) -> Option<String> {
        let mut missing = Vec::new();
        if self.ffmpeg.is_none() {
            missing.push("ffmpeg");
        }
        if self.ffprobe.is_none() {
            missing.push("ffprobe");
        }
        if self.yt_dlp.is_none() {
            missing.push("yt-dlp");
        }
        if missing.is_empty() {
            None
        } else {
            Some(format!("Ferramentas ausentes no PATH: {}", missing.join(", ")))
        }
    }
}

fn probe_tool_version(bin: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(bin).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    s.lines().next().map(|l| l.trim().to_string())
}

/// Probe local video file using `ffprobe`.
pub fn probe_video(path: &Path) -> Result<VideoInfo> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
        .with_context(|| format!("Falha ao executar ffprobe em {}", path.display()))?;

    if !out.status.success() {
        return Err(anyhow!(
            "ffprobe falhou para {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }

    let v: Value = serde_json::from_slice(&out.stdout).context("JSON inválido do ffprobe")?;
    let streams = v
        .get("streams")
        .and_then(|s| s.as_array())
        .ok_or_else(|| anyhow!("Nenhuma trilha encontrada em {}", path.display()))?;

    let video_stream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|t| t.as_str()) == Some("video"))
        .ok_or_else(|| anyhow!("Nenhuma trilha de vídeo encontrada em {}", path.display()))?;

    let width = video_stream
        .get("width")
        .and_then(|x| x.as_u64())
        .unwrap_or(1280) as u32;
    let height = video_stream
        .get("height")
        .and_then(|x| x.as_u64())
        .unwrap_or(720) as u32;
    let codec_name = video_stream
        .get("codec_name")
        .and_then(|x| x.as_str())
        .unwrap_or("unknown")
        .to_string();

    let fps_str = video_stream
        .get("avg_frame_rate")
        .or_else(|| video_stream.get("r_frame_rate"))
        .and_then(|x| x.as_str())
        .unwrap_or("30/1");
    let fps = parse_fraction(fps_str).unwrap_or(30.0).clamp(1.0, 240.0);

    let duration_sec = v
        .get("format")
        .and_then(|f| f.get("duration"))
        .and_then(|d| d.as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| {
            video_stream
                .get("duration")
                .and_then(|d| d.as_str())
                .and_then(|s| s.parse::<f64>().ok())
        })
        .unwrap_or(0.0);

    let has_audio = streams
        .iter()
        .any(|s| s.get("codec_type").and_then(|t| t.as_str()) == Some("audio"));

    Ok(VideoInfo {
        width,
        height,
        fps,
        duration_sec,
        has_audio,
        codec_name,
    })
}

fn parse_fraction(s: &str) -> Option<f64> {
    if let Some((a, b)) = s.split_once('/') {
        let num: f64 = a.trim().parse().ok()?;
        let den: f64 = b.trim().parse().ok()?;
        if den > 0.0 {
            return Some(num / den);
        }
        return None;
    }
    s.trim().parse::<f64>().ok()
}

/// Build common `yt-dlp` arguments for cookies + impersonate.
pub fn build_ytdlp_auth_args(
    url: &str,
    cookies: BrowserCookieChoice,
    impersonate: ImpersonateMode,
) -> Vec<String> {
    let mut args = Vec::new();
    if impersonate.should_impersonate_chrome(url) {
        args.push("--impersonate".into());
        args.push("chrome".into());
    }
    if let Some(browser) = cookies.yt_dlp_arg() {
        args.push("--cookies-from-browser".into());
        args.push(browser.into());
    }
    args
}

/// Parse metadata JSON from `yt-dlp --dump-json`.
pub fn parse_ytdlp_metadata(json_bytes: &[u8], source_url: &str) -> Result<VideoMetadata> {
    let v: Value = serde_json::from_slice(json_bytes).context("Falha ao parsear JSON do yt-dlp")?;

    let title = v
        .get("title")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let description = v
        .get("description")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .chars()
        .take(2000)
        .collect();
    let uploader = v
        .get("uploader")
        .or_else(|| v.get("channel"))
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let tags = v
        .get("tags")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|t| t.as_str().map(|s| s.to_string()))
                .take(25)
                .collect()
        })
        .unwrap_or_default();
    let duration_sec = v.get("duration").and_then(|x| x.as_f64()).unwrap_or(0.0);

    let mut subs = Vec::new();
    if let Some(map) = v.get("subtitles").and_then(|x| x.as_object()) {
        for (lang, entries) in map {
            let ext = entries
                .as_array()
                .and_then(|a| a.first())
                .and_then(|e| e.get("ext"))
                .and_then(|x| x.as_str())
                .unwrap_or("vtt")
                .to_string();
            subs.push(SoftSubTrack {
                lang: lang.clone(),
                is_auto: false,
                ext,
            });
        }
    }
    if let Some(map) = v.get("automatic_captions").and_then(|x| x.as_object()) {
        for lang in map.keys().take(12) {
            if !subs.iter().any(|s| s.lang == *lang) {
                subs.push(SoftSubTrack {
                    lang: lang.clone(),
                    is_auto: true,
                    ext: "vtt".into(),
                });
            }
        }
    }

    Ok(VideoMetadata {
        source_url: Some(source_url.to_string()),
        title,
        description,
        uploader,
        tags,
        duration_sec,
        available_soft_subs: subs,
    })
}

/// Fetch URL metadata without downloading video (`yt-dlp --dump-json --no-download`).
pub fn fetch_url_metadata(
    url: &str,
    cookies: BrowserCookieChoice,
    impersonate: ImpersonateMode,
) -> Result<VideoMetadata> {
    let mut cmd = Command::new("yt-dlp");
    cmd.args(build_ytdlp_auth_args(url, cookies, impersonate))
        .args(["--no-playlist", "--dump-json", "--no-download", url]);

    let out = cmd
        .output()
        .context("Falha ao executar yt-dlp --dump-json")?;
    if !out.status.success() {
        return Err(anyhow!(
            "yt-dlp falhou ao obter metadados: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    parse_ytdlp_metadata(&out.stdout, url)
}

#[derive(Debug, Clone)]
pub struct DownloadOutcome {
    pub video_path: PathBuf,
    pub metadata: VideoMetadata,
    pub metadata_json_path: PathBuf,
    pub soft_sub_path: Option<PathBuf>,
}

/// Download a web clip using `yt-dlp`, saving `metadata.json` and optionally pulling soft subtitles.
pub fn download_url(
    url: &str,
    cookies: BrowserCookieChoice,
    impersonate: ImpersonateMode,
    download_soft_subs: bool,
    out_dir: &Path,
    extra_args: &[String],
    mut on_progress: Option<&mut dyn FnMut(f32, &str)>,
    cancelled: Option<Arc<AtomicBool>>,
) -> Result<DownloadOutcome> {
    std::fs::create_dir_all(out_dir)?;

    if let Some(ref mut cb) = on_progress {
        cb(0.05, "Obtendo metadados via yt-dlp...");
    }

    let metadata = fetch_url_metadata(url, cookies, impersonate).unwrap_or_else(|_| VideoMetadata {
        source_url: Some(url.to_string()),
        title: "Clipe da Web".into(),
        ..Default::default()
    });
    let metadata_json_path = out_dir.join("metadata.json");
    let _ = std::fs::write(&metadata_json_path, serde_json::to_string_pretty(&metadata)?);

    if cancelled
        .as_ref()
        .map(|c| c.load(Ordering::Relaxed))
        .unwrap_or(false)
    {
        return Err(anyhow!("Download cancelado pelo usuário."));
    }

    let out_template = out_dir.join("clip.%(ext)s");
    let mut cmd = Command::new("yt-dlp");
    cmd.args(build_ytdlp_auth_args(url, cookies, impersonate))
        .args([
            "--no-playlist",
            "--newline",
            "--merge-output-format",
            "mp4",
            "-f",
            "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
            "-o",
            &out_template.to_string_lossy(),
        ]);

    if download_soft_subs {
        // Pull ONLY human-authored subtitles (never `--write-auto-subs`, which produces noisy
        // platform ASR captions that clash with burned-in web text).
        cmd.args([
            "--write-subs",
            "--sub-langs",
            "en.*,en,ja,es,pt.*,all,-live_chat",
            "--convert-subs",
            "srt",
        ]);
    }

    for arg in extra_args {
        if !arg.trim().is_empty() {
            cmd.arg(arg.trim());
        }
    }
    cmd.arg(url)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .context("Falha ao iniciar yt-dlp para download")?;

    if let Some(stdout) = child.stdout.take() {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            if cancelled
                .as_ref()
                .map(|c| c.load(Ordering::Relaxed))
                .unwrap_or(false)
            {
                let _ = child.kill();
                let _ = child.wait();
                return Err(anyhow!("Download cancelado pelo usuário."));
            }
            if let Some(pct) = parse_ytdlp_progress_pct(&line) {
                if let Some(ref mut cb) = on_progress {
                    cb(0.1 + pct * 0.85, &format!("Baixando vídeo... {:.0}%", pct * 100.0));
                }
            }
        }
    }

    let status = child.wait()?;
    if !status.success() {
        let mut err_msg = String::new();
        if let Some(mut stderr) = child.stderr.take() {
            let _ = std::io::Read::read_to_string(&mut stderr, &mut err_msg);
        }
        return Err(anyhow!(
            "yt-dlp encerrou com erro ({:?}): {}",
            status.code(),
            err_msg.lines().last().unwrap_or("verifique a URL e cookies")
        ));
    }

    // Locate downloaded video file
    let video_path = find_downloaded_video(out_dir)
        .ok_or_else(|| anyhow!("Arquivo de vídeo baixado não encontrado em {}", out_dir.display()))?;

    let soft_sub_path = find_downloaded_subtitle(out_dir);

    if let Some(ref mut cb) = on_progress {
        cb(1.0, "Download concluído.");
    }

    Ok(DownloadOutcome {
        video_path,
        metadata,
        metadata_json_path,
        soft_sub_path,
    })
}

fn parse_ytdlp_progress_pct(line: &str) -> Option<f32> {
    if !line.contains("[download]") {
        return None;
    }
    let idx = line.find('%')?;
    let before = &line[..idx];
    let token = before.split_whitespace().last()?;
    let pct: f32 = token.parse().ok()?;
    Some((pct / 100.0).clamp(0.0, 1.0))
}

fn find_downloaded_video(dir: &Path) -> Option<PathBuf> {
    let preferred = ["mp4", "mkv", "webm", "mov", "avi"];
    let entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    for ext in preferred {
        if let Some(found) = entries.iter().find(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case(ext))
                .unwrap_or(false)
        }) {
            return Some(found.clone());
        }
    }
    None
}

fn find_downloaded_subtitle(dir: &Path) -> Option<PathBuf> {
    let exts = ["srt", "ass", "vtt"];
    let entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    for ext in exts {
        if let Some(found) = entries.iter().find(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case(ext))
                .unwrap_or(false)
        }) {
            return Some(found.clone());
        }
    }
    None
}

/// Extract 3..=5 proportional keyframes (e.g. 10%, 30%, 50%, 75%, 90%) as lightweight JPEGs
/// for multimodal LLM context (Pass 1).
pub fn extract_keyframes(
    video_path: &Path,
    duration_sec: f64,
    count: usize,
    out_dir: &Path,
) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(out_dir)?;
    let n = count.clamp(1, 6);
    let dur = duration_sec.max(1.0);

    let fracs: Vec<f64> = match n {
        1 => vec![0.50],
        2 => vec![0.25, 0.75],
        3 => vec![0.15, 0.50, 0.85],
        4 => vec![0.12, 0.38, 0.64, 0.88],
        5 => vec![0.10, 0.30, 0.50, 0.75, 0.90],
        _ => (0..n)
            .map(|i| 0.08 + 0.84 * (i as f64 / (n - 1) as f64))
            .collect(),
    };

    let mut paths = Vec::new();
    for (idx, frac) in fracs.into_iter().enumerate() {
        let ts = (dur * frac).clamp(0.0, (dur - 0.1).max(0.0));
        let dest = out_dir.join(format!("keyframe_{:02}.jpg", idx + 1));
        let status = Command::new("ffmpeg")
            .args([
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                &format!("{:.3}", ts),
                "-i",
            ])
            .arg(video_path)
            .args([
                "-frames:v",
                "1",
                "-vf",
                "scale='min(768,iw)':'min(768,ih)':force_original_aspect_ratio=decrease",
                "-q:v",
                "4",
            ])
            .arg(&dest)
            .status()
            .context("Falha ao extrair keyframe via ffmpeg")?;

        if status.success() && dest.exists() {
            paths.push(dest);
        }
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_ytdlp_progress() {
        assert_eq!(
            parse_ytdlp_progress_pct("[download]  42.5% of   12.34MiB at  2.10MiB/s ETA 00:03"),
            Some(0.425)
        );
        assert_eq!(parse_ytdlp_progress_pct("[info] Downloading 1 format(s)"), None);
    }

    #[test]
    fn test_parse_ytdlp_metadata_json() {
        let raw = br#"{
            "title": "Rust GPUI Demo",
            "description": "Fast desktop UI in Rust",
            "uploader": "DevChannel",
            "tags": ["rust", "gpui"],
            "duration": 42.5,
            "subtitles": { "en": [{ "ext": "vtt" }] }
        }"#;
        let meta = parse_ytdlp_metadata(raw, "https://example.com/v").unwrap();
        assert_eq!(meta.title, "Rust GPUI Demo");
        assert_eq!(meta.uploader, "DevChannel");
        assert_eq!(meta.tags.len(), 2);
        assert_eq!(meta.available_soft_subs.len(), 1);
        assert_eq!(meta.available_soft_subs[0].lang, "en");
    }

    #[test]
    fn test_auth_args_for_reddit_auto() {
        let args = build_ytdlp_auth_args(
            "https://www.reddit.com/r/linux/comments/xyz",
            BrowserCookieChoice::Firefox,
            ImpersonateMode::Auto,
        );
        assert_eq!(
            args,
            vec!["--impersonate", "chrome", "--cookies-from-browser", "firefox"]
        );
    }
}
