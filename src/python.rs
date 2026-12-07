//! Python bindings, built with the `python` feature.
//!
//! The extension module is `montagna._montagna`; the Python package
//! `montagna` (in `python/montagna`) re-exports it. The generic library types
//! are type-erased here; see [`layout`] for how the generic parameters are
//! chosen at runtime.

mod binary_dump;
mod cluster_finders;
mod clusters;
mod eta;
mod files;
mod layout;
mod pedestal;

use pyo3::prelude::*;

#[pymodule]
#[pyo3(name = "_montagna")]
fn montagna_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // numpy dtype of a frame header, for `RawFramesGenerator(frames, headers)`.
    m.add("FRAME_HEADER_DTYPE", files::header_dtype(m.py())?)?;

    m.add_class::<pedestal::PyPedestal>()?;
    m.add_class::<cluster_finders::PyClusterFinder>()?;

    m.add_class::<clusters::PyFrameClusters>()?;
    m.add_class::<clusters::PySubClusters>()?;

    m.add_class::<eta::PyEta>()?;
    m.add_class::<eta::PyEtas>()?;
    m.add_class::<eta::PyEtaKind>()?;
    m.add_class::<eta::PyTransform>()?;
    m.add_class::<eta::PyEtaHistogram>()?;
    m.add_class::<eta::PyInterpolator>()?;
    m.add_class::<eta::PyPhotons>()?;
    m.add_function(wrap_pyfunction!(eta::eta2, m)?)?;
    m.add_function(wrap_pyfunction!(eta::full_eta2, m)?)?;

    m.add_class::<files::PyClusterFile>()?;
    m.add_class::<files::PyHdfClusterFile>()?;
    m.add_class::<files::PyLegacyClusterFile>()?;
    m.add_class::<files::PyBlackHoleClusterFile>()?;
    m.add_class::<files::PyMemoryClusterSink>()?;
    m.add_class::<files::PyFrameSource>()?;
    m.add_class::<files::PyFrames>()?;
    m.add_class::<files::PyRawDataFile>()?;
    m.add_class::<files::PyMmapRawDataFile>()?;
    m.add_class::<files::PyRawFramesGenerator>()?;

    Ok(())
}
