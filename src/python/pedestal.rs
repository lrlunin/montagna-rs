//! Bindings for [`crate::pedestal`], needed to build a cluster finder.

use std::any::Any;
use std::path::PathBuf;

use numpy::{PyArray2, PyArrayDescr, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::binary_dump::{dump, load};
use super::files::{FramesVisitor, PyFrames};
use super::layout::{Pixel, PixelDType, PixelVisitor, np_scalar};
use crate::frame::FrameLike;
use crate::pedestal::{FastPedestal, Pedestal};

/// `FastPedestal<P>` with the pixel type erased.
pub(crate) trait DynPedestal: Send + Sync {
    fn pixel_dtype(&self) -> PixelDType;
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>>;
    fn std<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>>;
    fn shape(&self) -> (usize, usize);
    fn n_samples(&self) -> u32;
    fn update_mean(&mut self);
    fn update_std(&mut self);
    fn dump(&self, path: PathBuf) -> PyResult<()>;
    fn as_any(&self) -> &dyn Any;
}

impl<P: Pixel> DynPedestal for FastPedestal<P> {
    fn pixel_dtype(&self) -> PixelDType {
        P::DTYPE
    }

    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.pedestal_view.mean().to_pyarray(py)
    }

    fn std<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.pedestal_view.std().to_pyarray(py)
    }

    fn shape(&self) -> (usize, usize) {
        self.pedestal_view.mean().dim()
    }

    fn n_samples(&self) -> u32 {
        self.n_samples()
    }

    fn update_mean(&mut self) {
        self.update_mean();
    }

    fn update_std(&mut self) {
        self.update_std();
    }

    fn dump(&self, path: PathBuf) -> PyResult<()> {
        dump(self, path)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Per-pixel running mean and standard deviation of the dark signal.
#[pyclass(name = "Pedestal", module = "montagna")]
pub(crate) struct PyPedestal {
    inner: Box<dyn DynPedestal>,
}

impl PyPedestal {
    pub(crate) fn pixel_dtype(&self) -> PixelDType {
        self.inner.pixel_dtype()
    }

    /// The concrete pedestal, if its pixel type is `P`.
    pub(crate) fn typed<P: Pixel>(&self) -> Option<&FastPedestal<P>> {
        self.inner.as_any().downcast_ref()
    }
}

struct NewPedestal {
    n_rows: usize,
    n_cols: usize,
    n_samples: u32,
}

impl PixelVisitor for NewPedestal {
    type Output = Box<dyn DynPedestal>;

    fn visit<P: Pixel>(self) -> Self::Output {
        Box::new(FastPedestal::<P>::new(
            self.n_rows,
            self.n_cols,
            self.n_samples,
        ))
    }
}

/// `FastPedestal::from_frames` once the frame iterator type is known.
struct PedestalOf<'py> {
    py: Python<'py>,
}

impl<P: Pixel> FramesVisitor<P> for PedestalOf<'_> {
    type Output = PyResult<Box<dyn DynPedestal>>;

    fn visit<F, I>(self, frames: F) -> Self::Output
    where
        F: FnOnce() -> I + Send,
        I: IntoIterator,
        I::Item: FrameLike<Pixel = P> + Send,
    {
        self.py
            .detach(|| {
                // Checked here, on the frames actually read: the library panics
                // on no frames.
                let mut frames = frames().into_iter().peekable();
                frames.peek()?;
                Some(FastPedestal::<P>::from_frames(frames))
            })
            .map(|pedestal| Box::new(pedestal) as Box<dyn DynPedestal>)
            .ok_or_else(|| PyValueError::new_err("no frames given"))
    }
}

/// Runs [`PedestalOf`] once the pixel type is known.
struct FromFrames<'a, 'py> {
    py: Python<'py>,
    frames: &'a PyFrames,
}

impl PixelVisitor for FromFrames<'_, '_> {
    type Output = PyResult<Box<dyn DynPedestal>>;

    fn visit<P: Pixel>(self) -> Self::Output {
        self.frames.visit::<P, _>(PedestalOf { py: self.py })?
    }
}

struct Load(PathBuf);

impl PixelVisitor for Load {
    type Output = PyResult<Box<dyn DynPedestal>>;

    fn visit<P: Pixel>(self) -> Self::Output {
        Ok(Box::new(load::<FastPedestal<P>>(self.0)?))
    }
}

#[pymethods]
impl PyPedestal {
    /// An all-zero pedestal for frames of `shape` = `(n_rows, n_cols)` whose
    /// running average spans `n_samples` frames.
    #[new]
    #[pyo3(signature = (shape, n_samples, dtype = None))]
    fn new(
        shape: (usize, usize),
        n_samples: u32,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let (n_rows, n_cols) = shape;
        if n_rows == 0 || n_cols == 0 || n_samples == 0 {
            return Err(PyValueError::new_err(
                "both sides of shape and n_samples must be positive",
            ));
        }
        let pixel = dtype.map_or(Ok(PixelDType::U16), PixelDType::from_py)?;
        let inner = pixel.visit(NewPedestal {
            n_rows,
            n_cols,
            n_samples,
        });
        Ok(Self { inner })
    }

    /// Mean and standard deviation of the dark frames `frames`, from
    /// `source.frames()`; the pixel dtype and shape are the frames'. The frames
    /// are read in Rust.
    #[staticmethod]
    fn from_frames(py: Python<'_>, frames: PyRef<'_, PyFrames>) -> PyResult<Self> {
        let inner = frames.source().pixel_dtype().visit(FromFrames {
            py,
            frames: &frames,
        })?;
        Ok(Self { inner })
    }

    /// Reads a pedestal written by `dump`; `dtype` must be the one it was
    /// written with.
    #[staticmethod]
    #[pyo3(signature = (path, dtype = None))]
    fn load(path: PathBuf, dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let pixel = dtype.map_or(Ok(PixelDType::U16), PixelDType::from_py)?;
        Ok(Self {
            inner: pixel.visit(Load(path))?,
        })
    }

    /// Writes the pedestal to a binary file.
    fn dump(&self, path: PathBuf) -> PyResult<()> {
        self.inner.dump(path)
    }

    /// A copy of the per-pixel mean, as of the last `update_mean`.
    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.mean(py)
    }

    /// A copy of the per-pixel standard deviation, as of the last `update_std`.
    #[getter]
    fn std<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.std(py)
    }

    /// `(n_rows, n_cols)`.
    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.inner.shape()
    }

    /// Number of samples the running average spans, as `numpy.uint32`.
    #[getter]
    fn n_samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        np_scalar(py, self.inner.n_samples())
    }

    /// Pixel dtype of the frames this pedestal is for.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDescr> {
        self.inner.pixel_dtype().to_py(py)
    }

    /// Recomputes the mean from the running sums.
    fn update_mean(&mut self) {
        self.inner.update_mean();
    }

    /// Recomputes the standard deviation from the running sums.
    fn update_std(&mut self) {
        self.inner.update_std();
    }

    fn __repr__(&self) -> String {
        let (rows, cols) = self.inner.shape();
        format!(
            "Pedestal(shape=({rows}, {cols}), n_samples={}, dtype={})",
            self.inner.n_samples(),
            self.inner.pixel_dtype()
        )
    }
}
