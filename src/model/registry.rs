//! Built-in allowlist. Recognizing an entry does not authorize execution.
use super::{
    config::ModelConfig,
    profiles::{CONFIG, GENERATION, PROFILE, WEIGHTS},
};
use crate::{Error, Result};
pub(crate) const SOURCE: [&str; 3] = [CONFIG, GENERATION, WEIGHTS];
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Backend {
    Cpu,
    Cuda,
}
#[derive(Clone, Copy)]
pub(crate) struct Entry {
    profile: &'static str,
    source: &'static [&'static str],
    config: ModelConfig<'static>,
    plannable: bool,
    // The GPU lab does not authorize general CUDA inference.
    backends: &'static [Backend],
}
const TINY: Entry = Entry {
    profile: PROFILE,
    source: &SOURCE,
    config: ModelConfig::tiny(),
    plannable: true,
    backends: &[Backend::Cpu],
};
pub(crate) struct ModelRegistry<'a>(&'a [Entry]);
pub(crate) const REGISTRY: ModelRegistry<'static> = ModelRegistry(&[TINY]);
impl Entry {
    fn plan(&self, files: &[&str]) -> Result<()> {
        if self.source != files {
            return Err(Error::mismatch("profile source mismatch"));
        }
        if !self.plannable {
            return Err(Error::option("profile", "planning unavailable"));
        }
        self.config.validate().map_err(Error::mismatch)?;
        Ok(())
    }
}
impl ModelRegistry<'_> {
    fn lookup(&self, name: &str) -> Result<&Entry> {
        let mut found = self.0.iter().filter(|e| e.profile == name);
        let entry = found
            .next()
            .ok_or_else(|| Error::option("profile", "unregistered profile"))?;
        if found.next().is_some() {
            return Err(Error::option("profile", "ambiguous profile"));
        }
        Ok(entry)
    }
    pub(crate) fn open<T>(
        &self,
        name: &str,
        files: &[&str],
        backend: Backend,
        load: impl FnOnce(ModelConfig<'static>) -> Result<T>,
    ) -> Result<T> {
        let entry = self.lookup(name)?;
        entry.plan(files)?;
        if !entry.backends.contains(&backend) {
            return Err(Error::option(
                "backend",
                if backend == Backend::Cuda {
                    "CUDA inference not enabled"
                } else {
                    "CPU inference not enabled"
                },
            ));
        }
        load(entry.config)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tiny_only_and_no_fallback() {
        let entry = REGISTRY.lookup(PROFILE).unwrap();
        assert_eq!(
            entry.config.architecture,
            super::super::config::ArchitectureId::Qwen4Moe
        );
        assert!(entry.plan(&SOURCE).is_ok());
        let mut calls = 0;
        for (name, files, backend) in [
            ("unknown", SOURCE, Backend::Cpu),
            (PROFILE, [CONFIG, WEIGHTS, GENERATION], Backend::Cpu),
            (PROFILE, SOURCE, Backend::Cuda),
        ] {
            assert!(
                REGISTRY
                    .open(name, &files, backend, |_| {
                        calls += 1;
                        Ok(())
                    })
                    .is_err()
            );
        }
        assert_eq!(calls, 0);
        REGISTRY
            .open(PROFILE, &SOURCE, Backend::Cpu, |_| {
                calls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(calls, 1);
    }
    #[test]
    fn duplicate_or_disabled_is_not_runnable() {
        let duplicate = [TINY, TINY];
        assert!(ModelRegistry(&duplicate).lookup(PROFILE).is_err());
        let only = [Entry {
            plannable: false,
            ..TINY
        }];
        let catalog = ModelRegistry(&only);
        assert!(catalog.lookup(PROFILE).is_ok());
        assert!(
            catalog
                .open(PROFILE, &SOURCE, Backend::Cpu, |_| -> Result<()> {
                    panic!("unexpected I/O")
                })
                .is_err()
        );
    }
}
