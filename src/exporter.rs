use crate::ass::{escape_ffmpeg_filter_path, save_ass_file};
use crate::model::{
    AspectPreset, CleanMethod, ExportAudioTrack, ExportConfig, ExportFormat, FillMode,
    ReframeConfig, StyleConfig, SubtitleEvent, VideoEncoderChoice, VideoInfo,
};
use crate::subtitles::save_srt_file;
use anyhow::{anyhow, Context, Result};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Build the `ffmpeg` video filter graph (either `-vf` or `-filter_complex`) for reframing + optional ASS burn-in.
/// Returns `(is_complex, filter_string)`.
pub fn build_video_filter(
    src_w: u32,
    src_h: u32,
    reframe: &ReframeConfig,
    ass_burn_path: Option<&Path>,
) -> (bool, Option<String>) {
    let (out_w, out_h) = reframe.output_dimensions(src_w, src_h);
    let needs_reframe =
        reframe.aspect != AspectPreset::Original || (reframe.zoom - 1.0).abs() > 0.01;
    let ass_filter = ass_burn_path.map(|p| format!("ass='{}'", escape_ffmpeg_filter_path(p)));

    if !needs_reframe {
        return (false, ass_filter);
    }

    match reframe.fill_mode {
        FillMode::Crop => {
            let zoom = reframe.zoom.clamp(1.0, 3.0);
            let zw = ((out_w as f32 * zoom).round() as u32).max(out_w);
            let zh = ((out_h as f32 * zoom).round() as u32).max(out_h);
            let pan_x_expr = format!(
                "(iw-{})*0.5*(1+{:.3})",
                out_w,
                reframe.pan_x.clamp(-1.0, 1.0)
            );
            let pan_y_expr = format!(
                "(ih-{})*0.5*(1+{:.3})",
                out_h,
                reframe.pan_y.clamp(-1.0, 1.0)
            );
            let mut vf = format!(
                "scale={}:{}:force_original_aspect_ratio=increase,crop={}:{}:{}:{}",
                zw, zh, out_w, out_h, pan_x_expr, pan_y_expr
            );
            if let Some(af) = ass_filter {
                vf.push(',');
                vf.push_str(&af);
            }
            (false, Some(vf))
        }
        FillMode::SolidColor => {
            let col = format!(
                "0x{:02X}{:02X}{:02X}",
                reframe.fill_color.r, reframe.fill_color.g, reframe.fill_color.b
            );
            let mut vf = format!(
                "scale={}:{}:force_original_aspect_ratio=decrease,pad={}:{}:(ow-iw)/2:(oh-ih)/2:color={}",
                out_w, out_h, out_w, out_h, col
            );
            if let Some(af) = ass_filter {
                vf.push(',');
                vf.push_str(&af);
            }
            (false, Some(vf))
        }
        FillMode::BlurFill => {
            let tail = ass_filter.map(|a| format!(",{}", a)).unwrap_or_default();
            let complex = format!(
                "[0:v]split=2[bg][fg];\
                 [bg]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},gblur=sigma=24[bg2];\
                 [fg]scale={w}:{h}:force_original_aspect_ratio=decrease[fg2];\
                 [bg2][fg2]overlay=(W-w)/2:(H-h)/2{tail}[vout]",
                w = out_w,
                h = out_h,
                tail = tail
            );
            (true, Some(complex))
        }
    }
}

/// Export final localized video (or standalone `.ass`/`.srt`) using host `ffmpeg` with real progress tracking.
pub fn export_project(
    input_video: &Path,
    out_path: &Path,
    info: &VideoInfo,
    events: &[SubtitleEvent],
    style: &StyleConfig,
    reframe: &ReframeConfig,
    clean_method: CleanMethod,
    export_cfg: &ExportConfig,
    dubbed_audio: Option<&Path>,
    mut on_progress: Option<&mut dyn FnMut(f32, &str)>,
    cancelled: Option<Arc<AtomicBool>>,
) -> Result<PathBuf> {
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    match export_cfg.format {
        ExportFormat::AssOnly => {
            save_ass_file(out_path, events, info.width, info.height, style, reframe, clean_method)?;
            if let Some(ref mut cb) = on_progress {
                cb(1.0, "Arquivo .ASS exportado.");
            }
            return Ok(out_path.to_path_buf());
        }
        ExportFormat::SrtOnly => {
            save_srt_file(out_path, events)?;
            if let Some(ref mut cb) = on_progress {
                cb(1.0, "Arquivo .SRT exportado.");
            }
            return Ok(out_path.to_path_buf());
        }
        _ => {}
    }

    // Write temporary `.ass` script beside session temp folder
    let ass_temp = std::env::temp_dir()
        .join("clip-auto-translate")
        .join(format!("export_{}.ass", std::process::id()));
    save_ass_file(&ass_temp, events, info.width, info.height, style, reframe, clean_method)?;

    if let Some(ref mut cb) = on_progress {
        cb(0.03, "Iniciando renderização final via ffmpeg...");
    }

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(input_video);

    let is_soft_sub = export_cfg.format == ExportFormat::SoftSubMkv;
    let mut next_input_idx = 1usize;
    let sub_input_idx = if is_soft_sub {
        cmd.arg("-i").arg(&ass_temp);
        let idx = next_input_idx;
        next_input_idx += 1;
        Some(idx)
    } else {
        None
    };

    let use_dub_audio = export_cfg.include_audio
        && export_cfg.audio_track == ExportAudioTrack::DubbedPtBr
        && dubbed_audio.is_some_and(|p| p.is_file());
    let dub_input_idx = if use_dub_audio {
        cmd.arg("-i").arg(dubbed_audio.unwrap());
        let idx = next_input_idx;
        Some(idx)
    } else {
        None
    };

    let want_audio = export_cfg.include_audio
        && export_cfg.audio_track != ExportAudioTrack::Mute
        && (use_dub_audio || info.has_audio);

    let (is_complex, filter_opt) = build_video_filter(
        info.width,
        info.height,
        reframe,
        if is_soft_sub { None } else { Some(&ass_temp) },
    );

    if let Some(ref f) = filter_opt {
        if is_complex {
            cmd.args(["-filter_complex", f, "-map", "[vout]"]);
        } else {
            cmd.args(["-vf", f, "-map", "0:v:0"]);
        }
    } else {
        cmd.args(["-map", "0:v:0"]);
    }

    if want_audio {
        if let Some(didx) = dub_input_idx {
            cmd.args(["-map", &format!("{}:a:0", didx)]);
        } else if info.has_audio {
            cmd.args(["-map", "0:a?"]);
        }
    }
    if let Some(sidx) = sub_input_idx {
        cmd.args(["-map", &format!("{}:0", sidx)]);
    }

    if !want_audio {
        cmd.arg("-an");
    }

    let crf = export_cfg.crf.clamp(12, 34).to_string();
    match export_cfg.format {
        ExportFormat::Mp4H264 | ExportFormat::SoftSubMkv => {
            match export_cfg.encoder {
                VideoEncoderChoice::CpuX264 => {
                    cmd.args(["-c:v", "libx264", "-preset", "medium", "-crf", &crf, "-pix_fmt", "yuv420p"]);
                }
                VideoEncoderChoice::Nvenc => {
                    cmd.args(["-c:v", "h264_nvenc", "-preset", "p5", "-cq", &crf, "-pix_fmt", "yuv420p"]);
                }
                VideoEncoderChoice::Vaapi => {
                    cmd.args(["-c:v", "h264_vaapi", "-qp", &crf]);
                }
            }
            if want_audio {
                cmd.args(["-c:a", "aac", "-b:a", "192k"]);
            }
            if is_soft_sub {
                cmd.args(["-c:s", "ass"]);
            } else {
                cmd.args(["-movflags", "+faststart"]);
            }
        }
        ExportFormat::Mp4H265 => {
            cmd.args(["-c:v", "libx265", "-preset", "medium", "-crf", &crf, "-pix_fmt", "yuv420p"]);
            if want_audio {
                cmd.args(["-c:a", "aac", "-b:a", "192k"]);
            }
            cmd.args(["-movflags", "+faststart"]);
        }
        ExportFormat::WebmVp9 => {
            cmd.args(["-c:v", "libvpx-vp9", "-crf", &crf, "-b:v", "0", "-pix_fmt", "yuv420p"]);
            if want_audio {
                cmd.args(["-c:a", "libopus", "-b:a", "128k"]);
            }
        }
        ExportFormat::AssOnly | ExportFormat::SrtOnly => unreachable!(),
    }

    cmd.args(["-progress", "pipe:1", "-nostats"])
        .arg(out_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .context("Falha ao iniciar ffmpeg para exportação")?;

    let dur_us = (info.duration_sec.max(0.5) * 1_000_000.0) as f64;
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
                let _ = std::fs::remove_file(&ass_temp);
                return Err(anyhow!("Exportação cancelada pelo usuário."));
            }
            if let Some(val) = line.strip_prefix("out_time_us=") {
                if let Ok(us) = val.trim().parse::<f64>() {
                    let frac = (us / dur_us).clamp(0.0, 0.99) as f32;
                    if let Some(ref mut cb) = on_progress {
                        cb(frac, &format!("Exportando vídeo... {:.0}%", frac * 100.0));
                    }
                }
            }
        }
    }

    let status = child.wait()?;
    let _ = std::fs::remove_file(&ass_temp);

    if !status.success() {
        let mut err = String::new();
        if let Some(mut stderr) = child.stderr.take() {
            let _ = std::io::Read::read_to_string(&mut stderr, &mut err);
        }
        return Err(anyhow!(
            "ffmpeg falhou na exportação (código {:?}): {}",
            status.code(),
            err.trim()
        ));
    }

    if let Some(ref mut cb) = on_progress {
        cb(1.0, "Exportação concluída com sucesso!");
    }
    Ok(out_path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_video_filter_blur_fill_and_crop() {
        let mut rf = ReframeConfig::default();
        rf.aspect = AspectPreset::Portrait9x16;
        rf.fill_mode = FillMode::BlurFill;
        let (is_complex, f) = build_video_filter(1280, 720, &rf, Some(Path::new("/tmp/x.ass")));
        assert!(is_complex);
        let s = f.unwrap();
        assert!(s.contains("gblur=sigma=24"));
        assert!(s.contains("ass='/tmp/x.ass'"));

        rf.fill_mode = FillMode::Crop;
        let (is_complex2, f2) = build_video_filter(1280, 720, &rf, None);
        assert!(!is_complex2);
        assert!(f2.unwrap().contains("crop=1080:1920"));
    }
}
