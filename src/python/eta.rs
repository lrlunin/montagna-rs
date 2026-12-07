//! Bindings for [`crate::eta`].

use std::path::PathBuf;

use numpy::{IntoPyArray, PyArray1, PyArray3, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::binary_dump::{dump, load};
use super::clusters::PyFrameClusters;
use super::layout::np_scalar;
use crate::eta::{self, EtaHistogram, Etas, HistogramError, Interpolator, Photons};

impl From<HistogramError> for PyErr {
    fn from(err: HistogramError) -> Self {
        PyValueError::new_err(err.to_string())
    }
}

/// Eta value of one 2x2 sub-cluster.
#[pyclass(name = "Eta", module = "montagna", frozen, eq, from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct PyEta {
    inner: eta::Eta,
}

#[pymethods]
impl PyEta {
    #[new]
    fn new(x: f64, y: f64, sum: i32) -> Self {
        Self {
            inner: eta::Eta { x, y, sum },
        }
    }

    #[getter]
    fn x(&self) -> f64 {
        self.inner.x
    }

    #[getter]
    fn y(&self) -> f64 {
        self.inner.y
    }

    /// Energy estimate: the sum of the 2x2 window, as `numpy.int32`.
    #[getter]
    fn sum<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        np_scalar(py, self.inner.sum)
    }

    fn __repr__(&self) -> String {
        let eta::Eta { x, y, sum } = self.inner;
        format!("Eta(x={x}, y={y}, sum={sum})")
    }
}

/// Eta2 of a 2x2 sub-cluster `[top_left, top_right, bottom_left, bottom_right]`,
/// using only the row and the column through the centre pixel.
#[pyfunction]
pub(crate) fn eta2(values: [i32; 4], shift_x: u16, shift_y: u16) -> PyResult<PyEta> {
    if shift_x > 1 || shift_y > 1 {
        return Err(PyValueError::new_err(format!(
            "2x2 shifts are 0 or 1, got ({shift_x}, {shift_y})"
        )));
    }
    Ok(PyEta {
        inner: eta::eta2(values, shift_x, shift_y),
    })
}

/// Full eta2 of a 2x2 sub-cluster `[top_left, top_right, bottom_left, bottom_right]`,
/// using all four pixels.
#[pyfunction]
pub(crate) fn full_eta2(values: [i32; 4]) -> PyEta {
    PyEta {
        inner: eta::full_eta2(values),
    }
}

/// Eta values of a whole frame. Every property returns a fresh copy.
#[pyclass(name = "Etas", module = "montagna", frozen)]
pub(crate) struct PyEtas {
    inner: Etas,
}

impl From<Etas> for PyEtas {
    fn from(inner: Etas) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyEtas {
    #[getter]
    fn xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.xs)
    }

    #[getter]
    fn ys<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.ys)
    }

    #[getter]
    fn sums<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        PyArray1::from_slice(py, &self.inner.sums)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!("Etas(n={})", self.inner.len())
    }
}

/// Which eta function turns a 2x2 sub-cluster into `(x, y)`.
#[pyclass(
    name = "EtaKind",
    module = "montagna",
    frozen,
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum PyEtaKind {
    /// Row and column through the centre pixel.
    Eta2,
    /// All four pixels.
    FullEta2,
}

impl From<PyEtaKind> for eta::EtaKind {
    fn from(kind: PyEtaKind) -> Self {
        match kind {
            PyEtaKind::Eta2 => Self::Eta2,
            PyEtaKind::FullEta2 => Self::FullEta2,
        }
    }
}

impl From<eta::EtaKind> for PyEtaKind {
    fn from(kind: eta::EtaKind) -> Self {
        match kind {
            eta::EtaKind::Eta2 => Self::Eta2,
            eta::EtaKind::FullEta2 => Self::FullEta2,
        }
    }
}

/// How the eta histogram is turned into the two lookup tables.
#[pyclass(
    name = "Transform",
    module = "montagna",
    frozen,
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum PyTransform {
    /// `u_x = F(eta_x | eta_y)`, `u_y = F(eta_y | eta_x)`.
    Conditional,
    /// `u_x = F(eta_x)`, `u_y = F(eta_y | eta_x)`.
    Rosenblatt,
}

impl From<PyTransform> for eta::Transform {
    fn from(transform: PyTransform) -> Self {
        match transform {
            PyTransform::Conditional => Self::Conditional,
            PyTransform::Rosenblatt => Self::Rosenblatt,
        }
    }
}

/// 3D histogram of `(eta_x, eta_y, energy)` from a flat-field measurement.
///
/// Counts are indexed `[ix, iy, ie]`. Bins are half-open `[lo, hi)` except
/// the last one, which also contains its upper edge.
#[pyclass(name = "EtaHistogram", module = "montagna")]
pub(crate) struct PyEtaHistogram {
    inner: EtaHistogram,
}

#[pymethods]
impl PyEtaHistogram {
    /// An empty histogram, or one with existing `counts` of shape
    /// `(len(x_edges) - 1, len(y_edges) - 1, len(energy_edges) - 1)`.
    #[new]
    #[pyo3(signature = (kind, x_edges, y_edges, energy_edges, counts = None))]
    fn new(
        kind: PyEtaKind,
        x_edges: Vec<f64>,
        y_edges: Vec<f64>,
        energy_edges: Vec<f64>,
        counts: Option<PyReadonlyArray3<'_, f64>>,
    ) -> PyResult<Self> {
        let kind = kind.into();
        let inner = match counts {
            None => EtaHistogram::new(kind, x_edges, y_edges, energy_edges)?,
            Some(counts) => EtaHistogram::from_counts(
                kind,
                x_edges,
                y_edges,
                energy_edges,
                counts.as_array().to_owned(),
            )?,
        };
        Ok(Self { inner })
    }

    /// Adds every cluster of one frame, or of every frame in an iterable, to
    /// the histogram. Returns how many clusters fell outside the bins.
    fn fill(&mut self, clusters: &Bound<'_, PyAny>) -> PyResult<usize> {
        if let Ok(frame) = clusters.cast::<PyFrameClusters>() {
            return Ok(frame.get().inner.fill_histogram(&mut self.inner));
        }
        let mut outside = 0;
        for frame in clusters.try_iter()? {
            let frame = frame?;
            let frame = frame.cast::<PyFrameClusters>()?;
            outside += frame.get().inner.fill_histogram(&mut self.inner);
        }
        Ok(outside)
    }

    #[getter]
    fn kind(&self) -> PyEtaKind {
        self.inner.kind().into()
    }

    #[getter]
    fn x_edges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.x_edges().edges())
    }

    #[getter]
    fn y_edges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.y_edges().edges())
    }

    #[getter]
    fn energy_edges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.energy_edges().edges())
    }

    /// A copy of the counts, indexed `[ix, iy, ie]`.
    #[getter]
    fn counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        self.inner.counts().to_owned().into_pyarray(py)
    }

    /// Writes the histogram to a binary file.
    fn dump(&self, path: PathBuf) -> PyResult<()> {
        dump(&self.inner, path)
    }

    /// Reads a histogram written by `dump`.
    #[staticmethod]
    fn load(path: PathBuf) -> PyResult<Self> {
        Ok(Self { inner: load(path)? })
    }

    fn __repr__(&self) -> String {
        let shape: [usize; 3] = self.inner.counts().dim().into();
        format!("EtaHistogram(kind={:?}, bins={shape:?})", self.inner.kind())
    }
}

/// Maps eta values to sub-pixel photon positions.
#[pyclass(name = "Interpolator", module = "montagna", frozen)]
pub(crate) struct PyInterpolator {
    inner: Interpolator,
}

#[pymethods]
impl PyInterpolator {
    /// Builds the lookup tables from a flat-field histogram (which is copied).
    #[new]
    fn new(histogram: PyRef<'_, PyEtaHistogram>, transform: PyTransform) -> Self {
        Self {
            inner: Interpolator::new(histogram.inner.clone(), transform.into()),
        }
    }

    /// A copy of the histogram the tables were built from.
    #[getter]
    fn histogram(&self) -> PyEtaHistogram {
        PyEtaHistogram {
            inner: self.inner.histogram().clone(),
        }
    }

    /// The position `(u_x, u_y)`, each in `[0, 1]`, of one eta value inside
    /// its 2x2 window, or `None` if it is outside the bins.
    fn to_uniform(&self, eta: PyEta) -> Option<(f64, f64)> {
        self.inner.to_uniform(&eta.inner)
    }

    /// The photon position of every cluster of a frame.
    fn interpolate(&self, clusters: &PyFrameClusters) -> PyPhotons {
        clusters.interpolate(&self.inner)
    }

    /// Writes the interpolator to a binary file.
    fn dump(&self, path: PathBuf) -> PyResult<()> {
        dump(&self.inner, path)
    }

    /// Reads an interpolator written by `dump`.
    #[staticmethod]
    fn load(path: PathBuf) -> PyResult<Self> {
        Ok(Self { inner: load(path)? })
    }
}

/// Interpolated photon hits of one frame, in pixel units (pixel `i` spans
/// `[i, i + 1)`). `cluster_indices` says which cluster each photon came from.
/// Every property returns a fresh copy.
#[pyclass(name = "Photons", module = "montagna", frozen)]
pub(crate) struct PyPhotons {
    inner: Photons,
}

impl From<Photons> for PyPhotons {
    fn from(inner: Photons) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPhotons {
    /// The frame index, as `numpy.int32`.
    #[getter]
    fn frame_index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        np_scalar(py, self.inner.frame_index)
    }

    #[getter]
    fn xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.xs)
    }

    #[getter]
    fn ys<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.ys)
    }

    #[getter]
    fn energies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        PyArray1::from_slice(py, &self.inner.energies)
    }

    #[getter]
    fn cluster_indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        PyArray1::from_slice(py, &self.inner.cluster_indices)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Photons(frame_index={}, n={})",
            self.inner.frame_index,
            self.inner.len()
        )
    }
}
