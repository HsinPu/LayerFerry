//! Internal descriptions, not a user-editable model definition.
use super::profiles::{STOPS, VOCAB};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArchitectureId {
    Qwen4Moe,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    Linear,
    Indexed,
}
use Role::{Indexed, Linear};
const ROLES: [Role; 8] = [
    Linear, Linear, Linear, Indexed, Linear, Linear, Linear, Indexed,
];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ModelConfig<'a> {
    pub architecture: ArchitectureId,
    pub vocab: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub experts: usize,
    pub top_k: usize,
    pub roles: &'a [Role],
    pub stops: &'a [u32],
    // Engine limits, not the checkpoint's positional encoding ceiling.
    pub prompt: usize,
    pub generation: usize,
    pub chunk: usize,
}
impl ModelConfig<'static> {
    pub const fn tiny() -> Self {
        Self {
            architecture: ArchitectureId::Qwen4Moe,
            vocab: VOCAB,
            hidden: 8,
            heads: 16,
            kv_heads: 2,
            experts: 32,
            top_k: 8,
            roles: &ROLES,
            stops: &STOPS,
            prompt: 4096,
            generation: 128,
            chunk: 512,
        }
    }
}
impl ModelConfig<'_> {
    /// Validate before allocating. Return recurrent slots, indexed slots and reserved positions.
    pub fn validate(&self) -> Result<(usize, usize, usize), &'static str> {
        self.vocab
            .checked_mul(self.hidden)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or("embedding size overflow")?;
        let capacity = self
            .prompt
            .checked_add(self.generation)
            .ok_or("position overflow")?;
        if *self != ModelConfig::tiny() {
            return Err("unsupported Tiny model description");
        }
        let indexed = self.roles.iter().filter(|&&r| r == Indexed).count();
        Ok((self.roles.len() - indexed, indexed, capacity))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pinned_description() {
        let c = ModelConfig::tiny();
        assert_eq!(c.validate(), Ok((6, 2, 4224)));
        assert_eq!(
            (c.vocab, c.hidden, c.heads, c.kv_heads, c.experts, c.top_k),
            (248320, 8, 16, 2, 32, 8)
        );
        assert_eq!(
            c.roles
                .iter()
                .enumerate()
                .filter(|(_, role)| **role == Role::Indexed)
                .map(|(i, _)| i)
                .collect::<Vec<_>>(),
            [3, 7]
        );
        assert_eq!(c.stops, [248044, 248046]);
    }
    #[test]
    fn reject_shape_drift() {
        let c = ModelConfig::tiny();
        for bad in [
            ModelConfig {
                vocab: c.vocab - 1,
                ..c
            },
            ModelConfig {
                roles: &ROLES[..7],
                ..c
            },
            ModelConfig {
                roles: &[Role::Indexed; 8],
                ..c
            },
            ModelConfig {
                stops: &[248044, 248044],
                ..c
            },
            ModelConfig { heads: 0, ..c },
            ModelConfig { top_k: 33, ..c },
            ModelConfig {
                hidden: usize::MAX,
                ..c
            },
            ModelConfig {
                prompt: usize::MAX,
                ..c
            },
        ] {
            assert!(bad.validate().is_err());
        }
        let mut roles = ROLES;
        roles.swap(0, 3);
        assert!(ModelConfig { roles: &roles, ..c }.validate().is_err());
    }
}
