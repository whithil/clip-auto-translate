use crate::model::DubEmotionProfile;
use super::tts_engine::TtsPreset;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmotionKind {
    Neutral,
    Angry,
    Excited,
    Happy,
    Sad,
    Fearful,
    Surprised,
    Disgusted,
}

impl EmotionKind {
    pub fn as_key(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::Angry => "angry",
            Self::Excited => "excited",
            Self::Happy => "happy",
            Self::Sad => "sad",
            Self::Fearful => "fearful",
            Self::Surprised => "surprised",
            Self::Disgusted => "disgusted",
        }
    }

    pub fn from_tag(tag: &str) -> Option<Self> {
        let low = tag.trim().to_ascii_lowercase();
        match low.as_str() {
            "neutral" | "calm" => Some(Self::Neutral),
            "angry" | "anger" | "furious" | "mad" | "frustrated" => Some(Self::Angry),
            "excited" | "excitement" | "enthusiastic" | "hyped" => Some(Self::Excited),
            "happy" | "happiness" | "joy" | "joyful" | "cheerful" => Some(Self::Happy),
            "sad" | "sadness" | "melancholy" | "depressed" => Some(Self::Sad),
            "fear" | "fearful" | "scared" | "anxious" | "nervous" => Some(Self::Fearful),
            "surprised" | "surprise" | "shocked" | "amazed" => Some(Self::Surprised),
            "disgusted" | "disgust" => Some(Self::Disgusted),
            _ => None,
        }
    }

    pub fn label_pt(self) -> &'static str {
        match self {
            Self::Neutral => "Neutro",
            Self::Angry => "Raiva",
            Self::Excited => "Empolgado",
            Self::Happy => "Alegre",
            Self::Sad => "Triste",
            Self::Fearful => "Tenso",
            Self::Surprised => "Surpreso",
            Self::Disgusted => "Desgosto",
        }
    }

    /// WCAG-AA accessible `(background_rgb, text_rgb)` pill colors for dark studio theme.
    pub fn badge_colors(self) -> (u32, u32) {
        match self {
            Self::Neutral => (0x242A36, 0xC8D2E0),
            Self::Angry => (0x4A181E, 0xFF9EA6),
            Self::Excited => (0x4A3310, 0xFFD27D),
            Self::Happy => (0x163A28, 0x7CE6A8),
            Self::Sad => (0x182C4A, 0x8CC2FF),
            Self::Fearful => (0x3A2048, 0xDEB3FF),
            Self::Surprised => (0x143B44, 0x7EE7F8),
            Self::Disgusted => (0x363A18, 0xD8E27D),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryKind {
    Whispering,
    Shouting,
    Sarcastic,
}

impl DeliveryKind {
    pub fn as_key(self) -> &'static str {
        match self {
            Self::Whispering => "whispering",
            Self::Shouting => "shouting",
            Self::Sarcastic => "sarcastic",
        }
    }

    pub fn from_tag(tag: &str) -> Option<Self> {
        let low = tag.trim().to_ascii_lowercase();
        match low.as_str() {
            "whispering" | "whisper" | "soft" | "quiet" => Some(Self::Whispering),
            "shouting" | "shout" | "yelling" | "yell" | "screaming" | "loud" => {
                Some(Self::Shouting)
            }
            "sarcastic" | "sarcasm" | "ironic" => Some(Self::Sarcastic),
            _ => None,
        }
    }

    pub fn label_pt(self) -> &'static str {
        match self {
            Self::Whispering => "Sussurro",
            Self::Shouting => "Grito",
            Self::Sarcastic => "Sarcasmo",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonVerbalKind {
    Laugh,
    Chuckle,
    Sigh,
    Gasp,
    Crying,
    Cough,
}

impl NonVerbalKind {
    pub fn as_key(self) -> &'static str {
        match self {
            Self::Laugh => "laugh",
            Self::Chuckle => "chuckle",
            Self::Sigh => "sigh",
            Self::Gasp => "gasp",
            Self::Crying => "crying",
            Self::Cough => "cough",
        }
    }

    pub fn from_tag(tag: &str) -> Option<Self> {
        let low = tag.trim().to_ascii_lowercase();
        match low.as_str() {
            "laugh" | "laughter" | "laughing" | "giggle" => Some(Self::Laugh),
            "chuckle" | "chuckling" => Some(Self::Chuckle),
            "sigh" | "sighing" => Some(Self::Sigh),
            "gasp" | "gasping" => Some(Self::Gasp),
            "cry" | "crying" | "sob" | "sobbing" => Some(Self::Crying),
            "cough" | "coughing" | "throat_clear" => Some(Self::Cough),
            _ => None,
        }
    }

    pub fn label_pt(self) -> &'static str {
        match self {
            Self::Laugh => "Risada",
            Self::Chuckle => "Riso leve",
            Self::Sigh => "Suspiro",
            Self::Gasp => "Arfar",
            Self::Crying => "Choro",
            Self::Cough => "Tosse",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseKind {
    Short,
    Medium,
    Long,
}

impl PauseKind {
    pub fn from_tag(tag: &str) -> Option<Self> {
        let low = tag.trim().to_ascii_lowercase();
        match low.as_str() {
            "pause_short" | "short_pause" => Some(Self::Short),
            "pause" | "pause_medium" | "medium_pause" => Some(Self::Medium),
            "pause_long" | "long_pause" => Some(Self::Long),
            _ => None,
        }
    }
}

/// Human-friendly PT-BR label and WCAG `(bg_hex, fg_hex)` for any emotion/delivery/non-verbal key.
pub fn badge_display(key: &str) -> (&'static str, (u32, u32)) {
    if let Some(e) = EmotionKind::from_tag(key) {
        return (e.label_pt(), e.badge_colors());
    }
    if let Some(d) = DeliveryKind::from_tag(key) {
        let colors = match d {
            DeliveryKind::Whispering => (0x1B2B3C, 0x99D0FF),
            DeliveryKind::Shouting => (0x521C18, 0xFFAC99),
            DeliveryKind::Sarcastic => (0x3A2846, 0xE2BAFF),
        };
        return (d.label_pt(), colors);
    }
    if let Some(nv) = NonVerbalKind::from_tag(key) {
        return (nv.label_pt(), (0x1D362D, 0x8EEAC2));
    }
    ("Expressivo", (0x242A36, 0xC8D2E0))
}

/// Parse Kitten-ASR Enhanced markup (`[Angry]`, `[Whispering]`, `[Laugh]`, `[Pause]`, `((word))`)
/// into a clean, structured `DubEmotionProfile`.
pub fn parse_kitten_markup(raw: &str) -> DubEmotionProfile {
    let mut profile = DubEmotionProfile {
        primary_emotion: String::new(),
        deliveries: Vec::new(),
        non_verbals: Vec::new(),
        emphasized_words: Vec::new(),
        pause_count: 0,
        raw_enriched: raw.trim().to_string(),
    };

    // 1. Extract `[Tag]` bracket annotations
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            if let Some(rel_end) = raw[i + 1..].find(']') {
                let tag = raw[i + 1..i + 1 + rel_end].trim();
                if let Some(em) = EmotionKind::from_tag(tag) {
                    // Prefer the first non-neutral emotion if multiple appear
                    if profile.primary_emotion.is_empty() || profile.primary_emotion == "neutral" {
                        profile.primary_emotion = em.as_key().to_string();
                    }
                } else if let Some(del) = DeliveryKind::from_tag(tag) {
                    let k = del.as_key().to_string();
                    if !profile.deliveries.contains(&k) {
                        profile.deliveries.push(k);
                    }
                } else if let Some(nv) = NonVerbalKind::from_tag(tag) {
                    let k = nv.as_key().to_string();
                    if !profile.non_verbals.contains(&k) {
                        profile.non_verbals.push(k);
                    }
                } else if PauseKind::from_tag(tag).is_some() {
                    profile.pause_count += 1;
                }
                i += rel_end + 2;
                continue;
            }
        }
        i += 1;
    }

    // 2. Extract `((emphasized words))` markers
    let mut cursor = raw;
    while let Some(start) = cursor.find("((") {
        let after = &cursor[start + 2..];
        if let Some(end) = after.find("))") {
            let inner = after[..end].trim();
            if !inner.is_empty() {
                let clean = inner.to_string();
                if !profile.emphasized_words.contains(&clean) {
                    profile.emphasized_words.push(clean);
                }
            }
            cursor = &after[end + 2..];
        } else {
            break;
        }
    }

    if profile.primary_emotion.is_empty() {
        profile.primary_emotion = "neutral".to_string();
    }

    profile
}

/// Model-directed TTS synthesis parameters produced by our Emotion-to-TTS Director.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectedTtsRequest {
    pub text: String,
    /// Optional speed override (ONLY emitted for `TtsPreset::Zonos3Mini`; `None` for Qwen3/Fish S2).
    pub speed: Option<f32>,
    /// Optional loudness in LUFS (ONLY emitted for `TtsPreset::Zonos3Mini`; `None` for Qwen3/Fish S2).
    pub loudness_lufs: Option<f32>,
}

/// Convert a clean PT-BR `dub_text` + optional Kitten-ASR `DubEmotionProfile` into
/// model-native expressive TTS direction for the selected GGUF TTS engine.
///
/// Important: `llama-server /tts` rejects non-default `speed` / `loudness` with HTTP 400
/// on models that do not support them (Qwen3-TTS, Fish S2 Pro). Only `Zonos3Mini` receives them.
pub fn direct_text_for_tts(
    dub_text: &str,
    profile: Option<&DubEmotionProfile>,
    preset: TtsPreset,
    slot_sec: f64,
) -> DirectedTtsRequest {
    let base = dub_text.replace('\n', " ");
    let mut text = base.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return DirectedTtsRequest {
            text,
            speed: None,
            loudness_lufs: None,
        };
    }

    let Some(prof) = profile else {
        return DirectedTtsRequest {
            text,
            speed: None,
            loudness_lufs: None,
        };
    };

    let emotion = EmotionKind::from_tag(&prof.primary_emotion).unwrap_or(EmotionKind::Neutral);
    let has_whisper = prof.deliveries.iter().any(|d| d == "whispering");
    let has_shout = prof.deliveries.iter().any(|d| d == "shouting");
    let has_sarcasm = prof.deliveries.iter().any(|d| d == "sarcastic");

    match preset {
        TtsPreset::FishS2Pro => {
            // Fish Audio S2 Pro natively understands inline square-bracket delivery & emotion tags.
            let mut prefix_tags: Vec<&'static str> = Vec::new();
            if has_whisper {
                prefix_tags.push("[whisper]");
            } else if has_shout {
                prefix_tags.push("[shouting]");
            } else if has_sarcasm {
                prefix_tags.push("[sarcastic]");
            }
            match emotion {
                EmotionKind::Angry => prefix_tags.push("[angry]"),
                EmotionKind::Excited => prefix_tags.push("[excited]"),
                EmotionKind::Happy => prefix_tags.push("[happy]"),
                EmotionKind::Sad => prefix_tags.push("[sad]"),
                EmotionKind::Fearful => prefix_tags.push("[nervous]"),
                EmotionKind::Surprised => prefix_tags.push("[surprised]"),
                EmotionKind::Disgusted => prefix_tags.push("[disgusted]"),
                EmotionKind::Neutral => {}
            }
            for nv in &prof.non_verbals {
                match nv.as_str() {
                    "laugh" => prefix_tags.push("[laughing]"),
                    "chuckle" => prefix_tags.push("[chuckle]"),
                    "sigh" => prefix_tags.push("[sigh]"),
                    "gasp" => prefix_tags.push("[gasp]"),
                    "crying" => prefix_tags.push("[crying]"),
                    _ => {}
                }
            }
            if prof.pause_count > 0 && text.contains(", ") {
                text = text.replacen(", ", ", [pause] ", 1);
            }
            if !prefix_tags.is_empty() {
                text = format!("{} {}", prefix_tags.join(" "), text);
            }
            DirectedTtsRequest {
                text,
                speed: None,
                loudness_lufs: None,
            }
        }
        TtsPreset::Zonos3Mini => {
            // ZONOS3-Mini supports native `speed` (> 0) and `loudness` (< 0 LUFS) + punctuation cues.
            let mut speed = 1.0f32;
            let mut loudness = -20.0f32;
            match emotion {
                EmotionKind::Excited | EmotionKind::Surprised => {
                    speed = 1.08;
                    loudness = -17.5;
                    ensure_ending_punct(&mut text, '!');
                }
                EmotionKind::Angry => {
                    speed = 1.05;
                    loudness = -16.5;
                    ensure_ending_punct(&mut text, '!');
                }
                EmotionKind::Sad => {
                    speed = 0.93;
                    loudness = -22.5;
                }
                EmotionKind::Fearful => {
                    speed = 1.06;
                    loudness = -21.0;
                }
                EmotionKind::Happy => {
                    speed = 1.04;
                    loudness = -18.5;
                }
                EmotionKind::Neutral | EmotionKind::Disgusted => {}
            }
            if has_whisper {
                speed *= 0.94;
                loudness = -27.0;
            } else if has_shout {
                speed *= 1.04;
                loudness = -14.5;
                ensure_ending_punct(&mut text, '!');
            }
            // Gentle pacing hint when slot is tight for PT-BR character count
            if slot_sec > 0.3 {
                let cps = text.chars().count() as f64 / slot_sec;
                if cps > 18.0 {
                    speed = (speed * 1.08).clamp(0.85, 1.22);
                }
            }
            DirectedTtsRequest {
                text,
                speed: Some(speed.clamp(0.82, 1.25)),
                loudness_lufs: Some(loudness.clamp(-30.0, -13.0)),
            }
        }
        TtsPreset::Qwen3Tts17B => {
            // Qwen3-TTS 1.7B Base clones delivery & prosody from `speaker_ref_b64` + punctuation cues.
            // Never inject bracket tags (it would read them literally) and never send speed/loudness.
            if matches!(
                emotion,
                EmotionKind::Excited | EmotionKind::Angry | EmotionKind::Surprised
            ) || has_shout
            {
                ensure_ending_punct(&mut text, '!');
            } else if emotion == EmotionKind::Sad && !text.ends_with(['.', '!', '?', '…']) {
                text.push('…');
            }
            DirectedTtsRequest {
                text,
                speed: None,
                loudness_lufs: None,
            }
        }
    }
}

fn ensure_ending_punct(text: &mut String, punct: char) {
    let trimmed_end = text.trim_end();
    if trimmed_end.ends_with('?') || trimmed_end.ends_with('!') {
        return;
    }
    if trimmed_end.ends_with('.') {
        let new_len = trimmed_end.len() - 1;
        text.truncate(new_len);
    }
    text.push(punct);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_kitten_markup_extracts_emotions_deliveries_and_emphasis() {
        let raw = "[Angry] [Shouting] Why did you ((really)) do that [Pause_medium] [Sigh] seriously?";
        let prof = parse_kitten_markup(raw);
        assert_eq!(prof.primary_emotion, "angry");
        assert_eq!(prof.deliveries, vec!["shouting"]);
        assert_eq!(prof.non_verbals, vec!["sigh"]);
        assert_eq!(prof.emphasized_words, vec!["really"]);
        assert_eq!(prof.pause_count, 1);
        assert!(prof.is_expressive());
    }

    #[test]
    fn test_direct_text_respects_model_constraints() {
        let prof = parse_kitten_markup("[Excited] [Laugh] Wow, that is ((insane))!");

        let fish = direct_text_for_tts("Uau, isso é insano", Some(&prof), TtsPreset::FishS2Pro, 2.0);
        assert!(fish.text.contains("[excited]"));
        assert!(fish.text.contains("[laughing]"));
        assert!(fish.speed.is_none());
        assert!(fish.loudness_lufs.is_none());

        let qwen = direct_text_for_tts("Uau, isso é insano", Some(&prof), TtsPreset::Qwen3Tts17B, 2.0);
        assert!(!qwen.text.contains('['));
        assert!(qwen.text.ends_with('!'));
        assert!(qwen.speed.is_none());
        assert!(qwen.loudness_lufs.is_none());

        let zonos = direct_text_for_tts("Uau, isso é insano", Some(&prof), TtsPreset::Zonos3Mini, 2.0);
        assert!(zonos.speed.is_some());
        assert!(zonos.loudness_lufs.is_some());
    }
}
