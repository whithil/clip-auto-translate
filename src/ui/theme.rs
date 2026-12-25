// Design System tokens for clip-auto-translate
// 4 distinct luminance tiers (L0..L3) + inset inputs + clear semantic grammar
// to eliminate visual monotony and control ambiguity.

/// L0: Deep neutral canvas well so video & subtitles pop clearly.
pub const L0_CANVAS: u32 = 0x0A0B0E;
/// L1: Activity rails & bottom status bar chrome.
pub const L1_CHROME: u32 = 0x12141A;
/// L2: Expandable side drawer panels.
pub const L2_DRAWER: u32 = 0x181B22;
/// L3: Elevated interactive controls & grouped surfaces.
pub const L3_SURFACE: u32 = 0x222733;
pub const L3_SURFACE_HOVER: u32 = 0x2B3242;

/// Inset text/numeric input background (darker than L2 drawer for clear affordance).
pub const INPUT_INSET_BG: u32 = 0x0E1015;
pub const BORDER_DIVIDER: u32 = 0x2B303C;
pub const BORDER_CONTROL: u32 = 0x363E4F;
pub const BORDER_INPUT: u32 = 0x30384A;
pub const BORDER_FOCUS: u32 = 0x4FA3FF;

/// Primary CTA (vibrant, high-contrast — max 1 per panel).
pub const CTA_PRIMARY: u32 = 0x2F81F7;
pub const CTA_PRIMARY_HOVER: u32 = 0x4493F8;
pub const CTA_TEXT: u32 = 0xFFFFFF;

/// Active selection / toggle states.
pub const ACCENT: u32 = 0x4FA3FF;
pub const ACCENT_SOFT: u32 = 0x1C314D;
pub const TRACK_BG: u32 = 0x13161D;

/// Text hierarchy.
pub const TEXT_PRIMARY: u32 = 0xEEF2F8;
pub const TEXT_SECONDARY: u32 = 0xB4BECE;
pub const TEXT_MUTED: u32 = 0x7A8496;

/// Semantic status colors (AA contrast).
pub const HINT_YELLOW: u32 = 0xF5D565;
pub const SUCCESS: u32 = 0x3FB950;
pub const SUCCESS_BG: u32 = 0x162C1E;
pub const WARNING: u32 = 0xD29922;
pub const DANGER: u32 = 0xE5534B;
pub const DANGER_BG: u32 = 0x31191B;

/// Structural metrics.
pub const RAIL_WIDTH: f32 = 56.0;
pub const RAIL_ICON_SIZE: f32 = 48.0;
pub const LEFT_DRAWER_WIDTH: f32 = 340.0;
pub const RIGHT_DRAWER_WIDTH: f32 = 320.0;
pub const STATUS_BAR_HEIGHT: f32 = 26.0;
