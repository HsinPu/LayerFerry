use serde::Serialize;
use std::{fmt, io};

pub type Result<T> = std::result::Result<T, Error>;

/// Preserve the first cause without echoing untrusted paths or input bytes.
#[derive(Debug, Serialize, Clone)]
pub struct Error {
    pub phase: &'static str,
    pub category: &'static str,
    pub code: &'static str,
    pub reason: String,
    pub argument: Option<&'static str>,
    pub native_code: Option<i32>,
    pub retryable: bool,
    pub outer_exit: u8,
}

impl Error {
    pub(crate) fn new(
        phase: &'static str,
        category: &'static str,
        code: &'static str,
        reason: impl Into<String>,
        exit: u8,
    ) -> Self {
        Self {
            phase,
            category,
            code,
            reason: reason.into(),
            argument: None,
            native_code: None,
            retryable: exit == 3,
            outer_exit: exit,
        }
    }
    pub(crate) fn model(code: &'static str, reason: impl Into<String>) -> Self {
        Self::new("verify", "MODEL", code, reason, 1)
    }
    pub(crate) fn mismatch(reason: impl Into<String>) -> Self {
        Self::model("SHARD_MISMATCH", reason)
    }
    pub(crate) fn input(code: &'static str, arg: &'static str, reason: &'static str) -> Self {
        Self {
            argument: Some(arg),
            ..Self::new("preflight", "INPUT", code, reason, 2)
        }
    }
    pub(crate) fn option(arg: &'static str, reason: &'static str) -> Self {
        Self::input("OPTION_CONFLICT", arg, reason)
    }
    pub(crate) fn compute(reason: impl Into<String>) -> Self {
        Self::new("forward", "BACKEND", "KERNEL_FAILED", reason, 1)
    }
    pub(crate) fn nonfinite(reason: impl Into<String>) -> Self {
        Self::new("forward", "NUMERIC", "NONFINITE", reason, 1)
    }
    pub(crate) fn cancelled(phase: &'static str) -> Self {
        Self::new(phase, "CANCELLED", "USER_CANCELLED", "cancelled", 3)
    }
    pub(crate) fn io(mut self, e: io::Error) -> Self {
        self.native_code = e.raw_os_error();
        self
    }
    pub(crate) fn write(e: io::Error) -> Self {
        Self::new(
            "publish",
            "IO",
            "WRITE_FAILED",
            "cannot create, write or seal evidence",
            4,
        )
        .io(e)
    }
    pub(crate) fn inner(&self) -> Option<u8> {
        match (self.phase, self.code, self.category) {
            ("preflight" | "publish", _, _) => None,
            (_, _, "CANCELLED") => Some(130),
            (_, _, "MODEL") => Some(3),
            (_, _, "CAPABILITY") => Some(4),
            (_, _, "BUDGET") => Some(5),
            (_, _, "PLACEMENT" | "STATE") => Some(6),
            (_, _, "IO") => Some(7),
            (_, _, "NUMERIC" | "BACKEND") => Some(8),
            _ => None,
        }
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}: {}", self.category, self.code, self.reason)
    }
}
impl std::error::Error for Error {}
