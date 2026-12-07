//! [`BinaryDump`] with Python exceptions.

use std::error::Error;
use std::path::PathBuf;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::binary_dump::BinaryDump;

pub(crate) fn dump<B: BinaryDump>(value: &B, path: PathBuf) -> PyResult<()> {
    value.dump_binary(path).map_err(to_py_err)
}

pub(crate) fn load<B: BinaryDump>(path: PathBuf) -> PyResult<B> {
    B::from_binary(path).map_err(to_py_err)
}

/// I/O failures become `OSError` (or a subclass), bad contents `ValueError`.
fn to_py_err(err: Box<dyn Error>) -> PyErr {
    match err.downcast::<std::io::Error>() {
        Ok(io) => (*io).into(),
        Err(other) => PyValueError::new_err(format!("cannot decode binary dump: {other}")),
    }
}
