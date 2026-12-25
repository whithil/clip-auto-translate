use gpui::{Bounds, Pixels};
use std::sync::{Arc, Mutex};

/// UTF-8-safe native text input state supporting arrow navigation, word jumps (`Ctrl+Arrows`),
/// keyboard selection (`Shift+Arrows`, `Ctrl+A`), clipboard (`Ctrl+C/X/V`), `Home`/`End`,
/// `Backspace`/`Delete`, double-click word select, triple-click select-all, and mouse click-and-drag.
#[derive(Debug, Clone)]
pub struct TextInputState {
    pub text: String,
    /// Caret position in Unicode scalar (`char`) units, always `0..=char_len()`.
    pub cursor: usize,
    /// Selection anchor in `char` units (`Some(a)` with `a != cursor` means active selection).
    pub anchor: Option<usize>,
    /// True while left mouse button is dragging inside the active input field.
    pub dragging: bool,
    /// Exact window-space bounds of the currently focused input box captured via `on_children_prepainted`.
    pub active_bounds: Arc<Mutex<Option<Bounds<Pixels>>>>,
}

impl Default for TextInputState {
    fn default() -> Self {
        Self {
            text: String::new(),
            cursor: 0,
            anchor: None,
            dragging: false,
            active_bounds: Arc::new(Mutex::new(None)),
        }
    }
}

impl TextInputState {
    pub fn set_text(&mut self, s: String) {
        let len = s.chars().count();
        self.text = s;
        self.cursor = len;
        self.anchor = None;
        self.dragging = false;
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
        self.anchor = None;
        self.dragging = false;
    }

    pub fn char_len(&self) -> usize {
        self.text.chars().count()
    }

    pub fn byte_index(&self, char_idx: usize) -> usize {
        if char_idx == 0 {
            return 0;
        }
        self.text
            .char_indices()
            .nth(char_idx)
            .map(|(b, _)| b)
            .unwrap_or(self.text.len())
    }

    pub fn selection_range(&self) -> Option<(usize, usize)> {
        let a = self.anchor?;
        let len = self.char_len();
        let c = self.cursor.min(len);
        let a = a.min(len);
        if a == c {
            None
        } else if a < c {
            Some((a, c))
        } else {
            Some((c, a))
        }
    }

    pub fn selected_text(&self) -> &str {
        if let Some((lo, hi)) = self.selection_range() {
            let b0 = self.byte_index(lo);
            let b1 = self.byte_index(hi);
            &self.text[b0..b1]
        } else {
            ""
        }
    }

    pub fn select_all(&mut self) {
        let len = self.char_len();
        self.anchor = Some(0);
        self.cursor = len;
    }

    pub fn select_word_at(&mut self, idx: usize) {
        let chars: Vec<char> = self.text.chars().collect();
        if chars.is_empty() {
            self.cursor = 0;
            self.anchor = None;
            return;
        }
        let pos = idx.min(chars.len().saturating_sub(1));
        let is_word = |c: char| c.is_alphanumeric() || c == '_' || c == '-';
        let target_word = is_word(chars[pos]);
        let mut lo = pos;
        while lo > 0 && is_word(chars[lo - 1]) == target_word {
            lo -= 1;
        }
        let mut hi = pos + 1;
        while hi < chars.len() && is_word(chars[hi]) == target_word {
            hi += 1;
        }
        self.anchor = Some(lo);
        self.cursor = hi;
    }

    pub fn delete_selection(&mut self) -> bool {
        let Some((lo, hi)) = self.selection_range() else {
            self.anchor = None;
            return false;
        };
        let b0 = self.byte_index(lo);
        let b1 = self.byte_index(hi);
        self.text.replace_range(b0..b1, "");
        self.cursor = lo;
        self.anchor = None;
        true
    }

    pub fn insert_str(&mut self, s: &str) {
        self.delete_selection();
        let pos = self.cursor.min(self.char_len());
        let b = self.byte_index(pos);
        self.text.insert_str(b, s);
        self.cursor = pos + s.chars().count();
        self.anchor = None;
    }

    pub fn backspace(&mut self, ctrl: bool) {
        if self.delete_selection() {
            return;
        }
        let cur = self.cursor.min(self.char_len());
        if cur == 0 {
            return;
        }
        let target = if ctrl {
            self.prev_word_boundary(cur)
        } else {
            cur - 1
        };
        let b0 = self.byte_index(target);
        let b1 = self.byte_index(cur);
        self.text.replace_range(b0..b1, "");
        self.cursor = target;
        self.anchor = None;
    }

    pub fn delete_forward(&mut self) {
        if self.delete_selection() {
            return;
        }
        let len = self.char_len();
        let cur = self.cursor.min(len);
        if cur >= len {
            return;
        }
        let b0 = self.byte_index(cur);
        let b1 = self.byte_index(cur + 1);
        self.text.replace_range(b0..b1, "");
        self.anchor = None;
    }

    pub fn move_left(&mut self, shift: bool, ctrl: bool) {
        if !shift {
            if let Some((lo, _)) = self.selection_range() {
                self.cursor = lo;
                self.anchor = None;
                return;
            }
        }
        let cur = self.cursor.min(self.char_len());
        if shift && self.anchor.is_none() {
            self.anchor = Some(cur);
        }
        self.cursor = if ctrl {
            self.prev_word_boundary(cur)
        } else {
            cur.saturating_sub(1)
        };
        if !shift {
            self.anchor = None;
        }
    }

    pub fn move_right(&mut self, shift: bool, ctrl: bool) {
        let len = self.char_len();
        if !shift {
            if let Some((_, hi)) = self.selection_range() {
                self.cursor = hi;
                self.anchor = None;
                return;
            }
        }
        let cur = self.cursor.min(len);
        if shift && self.anchor.is_none() {
            self.anchor = Some(cur);
        }
        self.cursor = if ctrl {
            self.next_word_boundary(cur)
        } else {
            (cur + 1).min(len)
        };
        if !shift {
            self.anchor = None;
        }
    }

    pub fn move_home(&mut self, shift: bool) {
        let cur = self.cursor.min(self.char_len());
        if shift && self.anchor.is_none() {
            self.anchor = Some(cur);
        }
        self.cursor = 0;
        if !shift {
            self.anchor = None;
        }
    }

    pub fn move_end(&mut self, shift: bool) {
        let len = self.char_len();
        let cur = self.cursor.min(len);
        if shift && self.anchor.is_none() {
            self.anchor = Some(cur);
        }
        self.cursor = len;
        if !shift {
            self.anchor = None;
        }
    }

    /// Estimate character index from window-space mouse `x` using captured input bounds.
    pub fn char_index_for_x(&self, pos_x: Pixels) -> usize {
        let len = self.char_len();
        let Ok(guard) = self.active_bounds.lock() else {
            return len;
        };
        let Some(b) = *guard else {
            return len;
        };
        // `px_2p5` horizontal padding = 10px; `text_xs` (12px) average glyph advance ≈ 6.5px
        let rel_x = (f32::from(pos_x) - f32::from(b.origin.x) - 10.0).max(0.0);
        ((rel_x / 6.5).round() as usize).min(len)
    }

    /// Split text into `(before, selected, after, has_selection)` for inline highlight & caret rendering.
    pub fn visual_parts(&self) -> (String, String, String, bool) {
        let len = self.char_len();
        if let Some((lo, hi)) = self.selection_range() {
            let b0 = self.byte_index(lo);
            let b1 = self.byte_index(hi);
            (
                self.text[..b0].to_string(),
                self.text[b0..b1].to_string(),
                self.text[b1..].to_string(),
                true,
            )
        } else {
            let cur = self.cursor.min(len);
            let b = self.byte_index(cur);
            (
                self.text[..b].to_string(),
                String::new(),
                self.text[b..].to_string(),
                false,
            )
        }
    }

    fn prev_word_boundary(&self, from: usize) -> usize {
        let chars: Vec<char> = self.text.chars().collect();
        let mut i = from.min(chars.len());
        while i > 0 && !chars[i - 1].is_alphanumeric() {
            i -= 1;
        }
        while i > 0 && chars[i - 1].is_alphanumeric() {
            i -= 1;
        }
        i
    }

    fn next_word_boundary(&self, from: usize) -> usize {
        let chars: Vec<char> = self.text.chars().collect();
        let mut i = from.min(chars.len());
        while i < chars.len() && chars[i].is_alphanumeric() {
            i += 1;
        }
        while i < chars.len() && !chars[i].is_alphanumeric() {
            i += 1;
        }
        i
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_text_input_cursor_selection_word_nav_and_utf8() {
        let mut inp = TextInputState::default();
        inp.set_text("Tradução rápida".into());
        assert_eq!(inp.cursor, 15);

        // Word jump left across UTF-8 accents
        inp.move_left(false, true);
        assert_eq!(inp.cursor, 9); // before "rápida"

        // Shift+Right selects "rápida"
        inp.move_end(true);
        assert_eq!(inp.selected_text(), "rápida");

        // Replace selection by typing
        inp.insert_str("perfeita");
        assert_eq!(inp.text, "Tradução perfeita");

        // Home + Shift+Ctrl+Right selects "Tradução "
        inp.move_home(false);
        inp.move_right(true, true);
        assert_eq!(inp.selected_text(), "Tradução ");

        // Select all + Delete clears
        inp.select_all();
        assert_eq!(inp.selected_text(), "Tradução perfeita");
        inp.delete_forward();
        assert_eq!(inp.text, "");
        assert_eq!(inp.cursor, 0);
    }
}
