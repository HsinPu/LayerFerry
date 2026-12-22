//! Thread-local observations of the synchronous storage path. Never built into CLI.
use super::win32::Id;
use std::{
    cell::RefCell,
    path::{Path, PathBuf},
};
#[derive(Default)]
pub(crate) struct Trace {
    pub opens: Vec<PathBuf>,
    pub leases: Vec<(PathBuf, Id)>,
    pub reads: Vec<(Id, u64, usize)>,
}
thread_local! {static ACTIVE: RefCell<Option<Trace>> = const {RefCell::new(None)};}

pub(crate) fn observe<T>(f: impl FnOnce() -> T) -> (T, Trace) {
    assert!(ACTIVE.replace(Some(Trace::default())).is_none());
    let result = f();
    (result, ACTIVE.take().unwrap())
}
pub(crate) fn opened(path: &Path) {
    ACTIVE.with_borrow_mut(|state| {
        if let Some(t) = state {
            t.opens.push(path.to_owned())
        }
    });
}
pub(crate) fn leased(path: &Path, id: Id) {
    ACTIVE.with_borrow_mut(|state| {
        if let Some(t) = state {
            t.leases.push((path.to_owned(), id))
        }
    });
}
pub(crate) fn read(id: Id, offset: u64, n: usize) {
    ACTIVE.with_borrow_mut(|state| {
        if let Some(t) = state {
            t.reads.push((id, offset, n))
        }
    });
}
