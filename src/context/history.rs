use crate::model::profiles::SEPARATOR;
#[derive(Clone)]
pub(crate) struct History {
    recent: [u32; 2],
    pub conv: [[f32; 32]; 9],
}
impl Default for History {
    fn default() -> Self {
        Self {
            recent: [SEPARATOR; 2],
            conv: [[0.; 32]; 9],
        }
    }
}
impl History {
    /// A separator terminates history for the next token, not its own lookup.
    pub fn advance(&mut self, id: u32) -> [u32; 3] {
        let [last, older] = self.recent;
        self.recent = if id == SEPARATOR {
            [SEPARATOR; 2]
        } else {
            [id, last]
        };
        [id, last, older]
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_previous_separator_cuts_history() {
        let mut h = History::default();
        h.advance(7);
        h.advance(0);
        assert_eq!(h.advance(SEPARATOR), [SEPARATOR, 0, 7]);
        assert_eq!(h.advance(248046), [248046, SEPARATOR, SEPARATOR]);
        assert_eq!(h.advance(42), [42, 248046, SEPARATOR]);
    }
}
