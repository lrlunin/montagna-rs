//! Bindings for [`crate::cluster_finders`].

use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::path::PathBuf;

use numpy::PyArrayDescr;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::binary_dump::{dump, load};
use super::files::{FramesVisitor, PyClusterFile, PyFrames, TypedSink, default_dtype};
use super::layout::{ClusterLayout, ClusterValue, LayoutVisitor, Pixel, PixelDType, PixelVisitor};
use super::pedestal::PyPedestal;
use crate::cluster_finders::cpu::ClusterFinder;
use crate::clusters::{ClusterShape, SupportedClusterShape};
use crate::frame::FrameLike;
use crate::pedestal::FastPedestal;

/// `ClusterFinder<P, T, H, W, N>` with the generic parameters erased.
trait DynClusterFinder: Send + Sync {
    fn pixel_dtype(&self) -> PixelDType;
    fn layout(&self) -> ClusterLayout;
    fn find(&mut self, py: Python<'_>, frames: &PyFrames, sink: &mut PyClusterFile)
    -> PyResult<()>;
    fn frame_shape(&self) -> (usize, usize);
    fn dump(&self, path: PathBuf) -> PyResult<()>;
}

impl<P: Pixel, T: ClusterValue, const H: usize, const W: usize, const N: usize> DynClusterFinder
    for ClusterFinder<P, T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn pixel_dtype(&self) -> PixelDType {
        P::DTYPE
    }

    fn layout(&self) -> ClusterLayout {
        ClusterLayout::of::<T, H, W, N>()
    }

    fn find(
        &mut self,
        py: Python<'_>,
        frames: &PyFrames,
        sink: &mut PyClusterFile,
    ) -> PyResult<()> {
        let source = frames.source();
        // Checked up front: the library panics on a mismatch.
        let expected = ClusterFinder::frame_shape(self);
        if source.len() > 0 && source.frame_shape() != expected {
            return Err(PyValueError::new_err(format!(
                "frames have shape {:?}, the pedestal {expected:?}",
                source.frame_shape()
            )));
        }
        let sink = sink.typed_sink::<T, H, W, N>()?;
        frames.visit::<P, _>(Find {
            py,
            finder: self,
            sink,
        })?
    }

    fn frame_shape(&self) -> (usize, usize) {
        ClusterFinder::frame_shape(self)
    }

    fn dump(&self, path: PathBuf) -> PyResult<()> {
        dump(self, path)
    }
}

/// Runs the library's `find_clusters` once the frame iterator type is known.
struct Find<'a, 'py, P: Pixel, T: ClusterValue, const H: usize, const W: usize, const N: usize>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    py: Python<'py>,
    finder: &'a mut ClusterFinder<P, T, H, W, N>,
    sink: &'a mut TypedSink<T, H, W, N>,
}

impl<P: Pixel, T: ClusterValue, const H: usize, const W: usize, const N: usize> FramesVisitor<P>
    for Find<'_, '_, P, T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    type Output = PyResult<()>;

    fn visit<F, I>(self, frames: F) -> Self::Output
    where
        F: FnOnce() -> I + Send,
        I: IntoIterator,
        I::Item: FrameLike<Pixel = P> + Send,
    {
        let Self { py, finder, sink } = self;
        // The GIL is released for every sink: other Python threads (such as
        // the one Jupyter uses to report that a cell is running) keep going.
        match sink {
            TypedSink::Send(sink) => py.detach(|| finder.find_clusters(frames(), sink))?,
            TypedSink::Memory(sink) => py.detach(|| finder.find_clusters(frames(), sink))?,
            TypedSink::Local(sink) => {
                let sink = SameThread(sink);
                py.detach(move || finder.find_clusters(frames(), sink.into_inner()))?
            }
        }
        Ok(())
    }
}

/// A value that is not `Send`, passed into `Python::detach`.
///
/// `detach` only asks for `Send` because a closure could hand its captures to
/// another thread; it runs the closure on the calling thread itself, without
/// the GIL.
struct SameThread<T>(T);

// SAFETY: only used for a `TypedSink::Local` sink, moved into a
// `Python::detach` closure that runs on the calling thread and only writes to
// the sink on that thread (the library's `find_clusters` writes from the
// thread that calls it; its worker threads never see the sink). No other
// thread can reach the sink meanwhile: it belongs to an `unsendable` Python
// object that is mutably borrowed for the whole call.
unsafe impl<T> Send for SameThread<T> {}

impl<T> SameThread<T> {
    /// Called inside the closure, so the closure captures the whole wrapper
    /// rather than the field.
    fn into_inner(self) -> T {
        self.0
    }
}

/// Builds the finder once the pixel type is known.
struct NewFinder<'a> {
    pedestal: &'a PyPedestal,
    layout: ClusterLayout,
    n_sigma: f64,
    n_threads: usize,
}

impl PixelVisitor for NewFinder<'_> {
    type Output = Box<dyn DynClusterFinder>;

    fn visit<P: Pixel>(self) -> Self::Output {
        let pedestal = self
            .pedestal
            .typed::<P>()
            .expect("the pixel dtype comes from the pedestal");
        self.layout.visit(NewTypedFinder {
            pedestal,
            n_sigma: self.n_sigma,
            n_threads: self.n_threads,
        })
    }
}

/// Builds the finder once the pixel type and the layout are known.
struct NewTypedFinder<'a, P: Pixel> {
    pedestal: &'a FastPedestal<P>,
    n_sigma: f64,
    n_threads: usize,
}

impl<P: Pixel> LayoutVisitor for NewTypedFinder<'_, P> {
    type Output = Box<dyn DynClusterFinder>;

    fn visit<T, const H: usize, const W: usize, const N: usize>(self) -> Self::Output
    where
        T: ClusterValue,
        ClusterShape<H, W, N>: SupportedClusterShape,
    {
        Box::new(ClusterFinder::<P, T, H, W, N>::new(
            self.pedestal.clone(),
            self.n_sigma,
            self.n_threads,
        ))
    }
}

/// Reads a dumped finder once the pixel type and the layout are known.
struct LoadFinder {
    path: PathBuf,
    layout: ClusterLayout,
}

impl PixelVisitor for LoadFinder {
    type Output = PyResult<Box<dyn DynClusterFinder>>;

    fn visit<P: Pixel>(self) -> Self::Output {
        let path = self.path;
        self.layout.visit(LoadTypedFinder::<P>(path, PhantomData))
    }
}

struct LoadTypedFinder<P: Pixel>(PathBuf, PhantomData<P>);

impl<P: Pixel> LayoutVisitor for LoadTypedFinder<P> {
    type Output = PyResult<Box<dyn DynClusterFinder>>;

    fn visit<T, const H: usize, const W: usize, const N: usize>(self) -> Self::Output
    where
        T: ClusterValue,
        ClusterShape<H, W, N>: SupportedClusterShape,
    {
        Ok(Box::new(load::<ClusterFinder<P, T, H, W, N>>(self.0)?))
    }
}

/// Multi-threaded cluster finder.
///
/// A pixel starts a cluster when it is `n_sigma` standard deviations above
/// the pedestal and is the maximum of its cluster; pixels without signal
/// update the pedestal as the frames go by. Each thread keeps its own copy
/// of the pedestal.
#[pyclass(name = "ClusterFinder", module = "montagna")]
pub(crate) struct PyClusterFinder {
    inner: Box<dyn DynClusterFinder>,
}

#[pymethods]
impl PyClusterFinder {
    /// `n_threads` defaults to the number of CPUs; `cluster_shape` is
    /// `(height, width)`. The pixel dtype is the pedestal's, `dtype`
    /// (`numpy.int16` or `numpy.int32`) the one of the cluster values.
    #[new]
    #[pyo3(signature = (pedestal, n_sigma, n_threads = None, cluster_shape = (3, 3), dtype = None))]
    fn new(
        py: Python<'_>,
        pedestal: PyRef<'_, PyPedestal>,
        n_sigma: f64,
        n_threads: Option<usize>,
        cluster_shape: (usize, usize),
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let dtype = default_dtype(py, dtype);
        let layout = ClusterLayout::from_py(&dtype, cluster_shape)?;
        let n_threads = match n_threads {
            Some(0) => return Err(PyValueError::new_err("n_threads must be positive")),
            Some(n) => n,
            None => std::thread::available_parallelism().map_or(1, NonZeroUsize::get),
        };
        let inner = pedestal.pixel_dtype().visit(NewFinder {
            pedestal: &pedestal,
            layout,
            n_sigma,
            n_threads,
        });
        Ok(Self { inner })
    }

    /// Reads a finder written by `dump`, with its pedestals and threads.
    ///
    /// The file does not record the dtypes or the cluster shape: pass the
    /// ones the finder should use.
    #[staticmethod]
    #[pyo3(signature = (path, pixel_dtype = None, cluster_shape = (3, 3), dtype = None))]
    fn load(
        py: Python<'_>,
        path: PathBuf,
        pixel_dtype: Option<&Bound<'_, PyAny>>,
        cluster_shape: (usize, usize),
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let pixel = pixel_dtype.map_or(Ok(PixelDType::U16), PixelDType::from_py)?;
        let layout = ClusterLayout::from_py(&default_dtype(py, dtype), cluster_shape)?;
        let inner = pixel.visit(LoadFinder { path, layout })?;
        Ok(Self { inner })
    }

    /// Writes the finder, including the current state of its pedestals, to a
    /// binary file.
    fn dump(&self, path: PathBuf) -> PyResult<()> {
        self.inner.dump(path)
    }

    /// Finds the clusters in every frame of `frames` and writes them to
    /// `sink`, in the order the frames are done (not necessarily frame order).
    ///
    /// `frames` is `source.frames()` of any `FrameSource` (`RawDataFile`,
    /// `MmapRawDataFile`, `RawFramesGenerator`) with the pedestal's dtype and
    /// shape; `sink` is any `ClusterFile` with the finder's `cluster_shape` and
    /// `dtype`. The frames are read in Rust.
    ///
    /// Releases the GIL while it runs, so other Python threads keep running.
    fn find_clusters(
        &mut self,
        py: Python<'_>,
        frames: PyRef<'_, PyFrames>,
        mut sink: PyRefMut<'_, PyClusterFile>,
    ) -> PyResult<()> {
        self.inner.find(py, &frames, &mut sink)
    }

    /// `(height, width)` of the clusters.
    #[getter]
    fn cluster_shape(&self) -> (usize, usize) {
        self.inner.layout().shape()
    }

    /// `(n_rows, n_cols)` of the frames, the pedestal's shape.
    #[getter]
    fn frame_shape(&self) -> (usize, usize) {
        self.inner.frame_shape()
    }

    /// dtype of the cluster values.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDescr> {
        self.inner.layout().dtype.to_py(py)
    }

    /// Pixel dtype of the frames.
    #[getter]
    fn pixel_dtype<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDescr> {
        self.inner.pixel_dtype().to_py(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "ClusterFinder(pixel_dtype={}, clusters={})",
            self.inner.pixel_dtype(),
            self.inner.layout()
        )
    }
}
