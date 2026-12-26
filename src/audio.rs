use anyhow::{anyhow, Context, Result};
use rodio::{Decoder, DeviceSinkBuilder, MixerDeviceSink, Player};
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

/// Extract an uncompressed stereo 44.1 kHz WAV track from a video file for synced `rodio` playback.
pub fn extract_audio_wav(video_path: &Path, wav_path: &Path) -> Result<()> {
    if let Some(parent) = wav_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let out = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(video_path)
        .args(["-vn", "-ac", "2", "-ar", "44100", "-f", "wav"])
        .arg(wav_path)
        .output()
        .context("Falha ao extrair áudio WAV via ffmpeg")?;

    if !out.status.success() {
        return Err(anyhow!(
            "ffmpeg falhou ao extrair áudio: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}

/// Synchronized audio player for the GPUI video canvas (inspired by LRC-Kara).
pub struct AudioPlayer {
    _stream: Option<MixerDeviceSink>,
    player: Option<Player>,
    audio_path: Option<PathBuf>,
    base_sec: f64,
    started_at: Option<Instant>,
    playing: bool,
}

impl AudioPlayer {
    pub fn new() -> Self {
        let (stream, player) = match DeviceSinkBuilder::open_default_sink() {
            Ok(s) => {
                let p = Player::connect_new(s.mixer());
                (Some(s), Some(p))
            }
            Err(_) => (None, None),
        };
        Self {
            _stream: stream,
            player,
            audio_path: None,
            base_sec: 0.0,
            started_at: None,
            playing: false,
        }
    }

    pub fn load(&mut self, path: PathBuf) {
        self.stop();
        self.audio_path = Some(path);
        self.base_sec = 0.0;
    }

    pub fn clear(&mut self) {
        self.stop();
        self.audio_path = None;
        self.base_sec = 0.0;
    }

    #[allow(dead_code)]
    pub fn has_audio(&self) -> bool {
        self.audio_path.is_some()
    }

    pub fn is_playing(&self) -> bool {
        self.playing
    }

    /// Play a standalone WAV file (e.g. single dubbed block audition) immediately without altering `audio_path`.
    pub fn play_oneshot_wav(&mut self, path: &Path) {
        self.stop();
        let Some(ref player) = self.player else {
            return;
        };
        player.clear();
        if let Ok(file) = File::open(path) {
            if let Ok(dec) = Decoder::try_from(BufReader::new(file)) {
                player.append(dec);
                player.play();
            }
        }
    }

    pub fn play_from(&mut self, sec: f64) {
        let sec = sec.max(0.0);
        self.base_sec = sec;
        self.started_at = Some(Instant::now());
        self.playing = true;

        let Some(ref path) = self.audio_path else {
            // Silent clock fallback when video has no audio track
            return;
        };
        let Some(ref player) = self.player else {
            return;
        };

        player.clear();
        if let Ok(file) = File::open(path) {
            if let Ok(dec) = Decoder::try_from(BufReader::new(file)) {
                player.append(dec);
                if sec > 0.01 {
                    let _ = player.try_seek(Duration::from_secs_f64(sec));
                }
                player.play();
            }
        }
    }

    pub fn pause(&mut self) {
        if self.playing {
            self.base_sec = self.current_sec();
            self.started_at = None;
            self.playing = false;
            if let Some(ref player) = self.player {
                player.pause();
            }
        }
    }

    pub fn stop(&mut self) {
        self.playing = false;
        self.started_at = None;
        if let Some(ref player) = self.player {
            player.clear();
        }
    }

    pub fn seek(&mut self, sec: f64) {
        let sec = sec.max(0.0);
        if self.playing {
            self.play_from(sec);
        } else {
            self.base_sec = sec;
        }
    }

    pub fn current_sec(&self) -> f64 {
        if self.playing {
            if let Some(t0) = self.started_at {
                return self.base_sec + t0.elapsed().as_secs_f64();
            }
        }
        self.base_sec
    }
}

impl Default for AudioPlayer {
    fn default() -> Self {
        Self::new()
    }
}
