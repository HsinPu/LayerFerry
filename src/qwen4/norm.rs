//! Tiny Z01: the tensor role, not its values or length, determines the transform.
use super::Params;
#[cfg(any(test, feature = "cuda"))]
mod probe;
use crate::{Error, Result, cpu};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    Hc,
    PleKey,
    PleQuery,
    PleConv,
    Query,
    Key,
    IndexQuery,
    IndexKey,
    Gdn,
}
impl Role {
    // Suffix in the module's namespace, raw length and independent RMS width.
    fn spec(self) -> (&'static str, usize, usize) {
        match self {
            Self::Hc => ("hc_norm", 32, 8),
            Self::PleKey => ("norm_key", 32, 8),
            Self::PleQuery => ("norm_query", 32, 8),
            Self::PleConv => ("norm_conv", 32, 8),
            Self::Query => ("q_norm", 64, 64),
            Self::Key => ("k_norm", 64, 64),
            Self::IndexQuery => ("indexer.q_layernorm", 128, 128),
            Self::IndexKey => ("indexer.k_layernorm", 128, 128),
            Self::Gdn => ("norm", 32, 32),
        }
    }
}

pub(super) struct Rms {
    role: Role,
    gamma: Vec<f32>,
    #[cfg(any(test, feature = "cuda"))]
    key: String,
    #[cfg(any(test, feature = "cuda"))]
    samples: Option<Box<std::sync::Mutex<probe::Samples>>>,
}
impl Rms {
    pub(super) fn load(p: &mut Params, role: Role) -> Result<Self> {
        let (name, width, _) = role.spec();
        let op = Self::from_raw(role, p.weight(name, &[width as u64])?)?;
        #[cfg(any(test, feature = "cuda"))]
        let op = Self {
            key: format!(
                "{}.{name}",
                p.prefix.strip_prefix("model.language_model.").unwrap()
            ),
            ..op
        };
        Ok(op)
    }
    fn from_raw(role: Role, mut raw: Vec<f32>) -> Result<Self> {
        if raw.len() != role.spec().1 || !raw.iter().all(|x| x.is_finite()) {
            return Err(Error::mismatch("invalid RMSNorm weight"));
        }
        if role != Role::Gdn {
            for w in &mut raw {
                *w += 1.;
            }
        }
        Ok(Self {
            role,
            gamma: raw,
            #[cfg(any(test, feature = "cuda"))]
            key: String::new(),
            #[cfg(any(test, feature = "cuda"))]
            samples: None,
        })
    }
    pub(super) fn apply(&self, x: &mut [f32]) -> Result<()> {
        let (name, _, group) = self.role.spec();
        #[cfg(any(test, feature = "cuda"))]
        let before = self.samples.as_ref().map(|s| (s, x.to_vec()));
        cpu::norm(x, &self.gamma, group).map_err(|mut e| {
            e.reason = match (self.role, e.code) {
                (Role::Gdn, "NONFINITE") => "invalid GDN output norm".into(),
                (Role::IndexKey, "NONFINITE") => "non-finite QSA compressed key".into(),
                _ => format!("{name}: {}", e.reason),
            };
            e
        })?;
        #[cfg(any(test, feature = "cuda"))]
        if let Some((samples, input)) = before {
            let mut samples = samples.lock().unwrap();
            samples.x.push(input);
            samples.y.push(x.to_vec());
        }
        Ok(())
    }
    #[cfg(test)]
    pub(super) fn unit(role: Role) -> Self {
        Self::from_raw(
            role,
            vec![if role == Role::Gdn { 1. } else { 0. }; role.spec().1],
        )
        .unwrap()
    }
}
