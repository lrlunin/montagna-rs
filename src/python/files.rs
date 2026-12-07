//! Bindings for [`crate::files`]: cluster files to write to and raw data files
//! to read frames from.

use std::any::Any;
use std::path::Path;

use ndarray::{ArrayView2, ArrayView3, Axis};
use numpy::{
    PyArray2, PyArray3, PyArrayDescr, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods,
    ToPyArray,
};
use pyo3::exceptions::{PyIndexError, PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList};
use zerocopy::{FromBytes, IntoBytes};

use super::clusters::{DynFrameClusters, PyFrameClusters};
use super::layout::{ClusterLayout, ClusterValue, LayoutVisitor, Pixel, PixelDType, PixelVisitor};
use crate::clusters::{ClusterShape, FrameClusters, SupportedClusterShape};
use crate::files::{
    BlackHoleClusterFile, ClusterFileError, ClusterWriteError, FrameClusterFile, FrameClustersSink,
    FrameSource, FrameStack, FromRawFile, HDFClusterFile, LegacyClusterFile, MemoryClusterSink,
    MmapRawDataFile, RawDataFile, RawFramesGenerator,
};
use crate::frame::{FrameHeader, FrameLike};

impl From<ClusterFileError> for PyErr {
    fn from(err: ClusterFileError) -> Self {
        match err {
            ClusterFileError::FileCreationError(msg) | ClusterFileError::FileOpenError(msg) => {
                PyOSError::new_err(msg)
            }
        }
    }
}

impl From<ClusterWriteError> for PyErr {
    fn from(err: ClusterWriteError) -> Self {
        match err {
            ClusterWriteError::WriteError(msg) => PyOSError::new_err(msg),
        }
    }
}

// ---------------------------------------------------------------------------
// Cluster sinks
// ---------------------------------------------------------------------------

/// The sink of a `ClusterFile`, so every file type looks the same to a
/// cluster finder.
pub(crate) enum TypedSink<T: ClusterValue, const H: usize, const W: usize, const N: usize>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    /// Can be written to with the GIL released.
    Send(Box<dyn FrameClustersSink<T, H, W, N> + Send>),
    /// Must stay on the calling thread: `rust_hdf5::H5File` is neither `Send`
    /// nor `Sync`.
    Local(Box<dyn FrameClustersSink<T, H, W, N>>),
    /// Kept apart so its clusters can be read back.
    Memory(MemoryClusterSink<T, H, W, N>),
}

impl<T: ClusterValue, const H: usize, const W: usize, const N: usize> FrameClustersSink<T, H, W, N>
    for TypedSink<T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn write_clusters(
        &mut self,
        frame_clusters: &FrameClusters<T, H, W, N>,
    ) -> Result<(), ClusterWriteError> {
        match self {
            Self::Send(sink) => sink.write_clusters(frame_clusters),
            Self::Local(sink) => sink.write_clusters(frame_clusters),
            Self::Memory(sink) => sink.write_clusters(frame_clusters),
        }
    }
}

/// A [`TypedSink`] with the generic parameters erased.
pub(crate) trait DynSink {
    fn layout(&self) -> ClusterLayout;
    fn write(&mut self, clusters: &dyn DynFrameClusters) -> PyResult<()>;
    /// The collected clusters, for a memory sink; `take` empties it.
    fn memory_clusters(&mut self, take: bool) -> Option<Vec<PyFrameClusters>>;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

impl<T: ClusterValue, const H: usize, const W: usize, const N: usize> DynSink
    for TypedSink<T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn layout(&self) -> ClusterLayout {
        ClusterLayout::of::<T, H, W, N>()
    }

    fn write(&mut self, clusters: &dyn DynFrameClusters) -> PyResult<()> {
        clusters.layout().expect(self.layout(), "FrameClusters")?;
        let clusters = clusters
            .as_any()
            .downcast_ref::<FrameClusters<T, H, W, N>>()
            .expect("the layout identifies the concrete type");
        Ok(self.write_clusters(clusters)?)
    }

    fn memory_clusters(&mut self, take: bool) -> Option<Vec<PyFrameClusters>> {
        let Self::Memory(sink) = self else {
            return None;
        };
        let clusters = if take {
            sink.take_clusters()
        } else {
            sink.clusters().to_vec()
        };
        Some(clusters.into_iter().map(PyFrameClusters::new).collect())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Which cluster file a [`CreateFile`] visitor creates.
#[derive(Clone, Copy)]
enum FileKind {
    Hdf,
    Legacy,
    BlackHole,
    Memory,
}

/// Creates a cluster file once the layout is known.
struct CreateFile<'a> {
    kind: FileKind,
    path: &'a str,
}

impl LayoutVisitor for CreateFile<'_> {
    type Output = PyResult<Box<dyn DynSink>>;

    fn visit<T, const H: usize, const W: usize, const N: usize>(self) -> Self::Output
    where
        T: ClusterValue,
        ClusterShape<H, W, N>: SupportedClusterShape,
    {
        let sink = match self.kind {
            FileKind::Hdf => {
                TypedSink::Local(Box::new(HDFClusterFile::<T, H, W, N>::create(self.path)?))
            }
            FileKind::Legacy => TypedSink::Send(Box::new(LegacyClusterFile::<T, H, W, N>::create(
                self.path,
            )?)),
            FileKind::BlackHole => {
                TypedSink::Send(Box::new(BlackHoleClusterFile::<H, W, N>::new()))
            }
            FileKind::Memory => TypedSink::Memory(MemoryClusterSink::new()),
        };
        Ok(Box::new(sink))
    }
}

/// Base class of the cluster files. Use one of the subclasses.
///
/// A cluster file is a context manager: leaving the `with` block closes it.
/// It can only be used from the thread that created it.
#[pyclass(name = "ClusterFile", module = "montagna", subclass, unsendable)]
pub(crate) struct PyClusterFile {
    layout: ClusterLayout,
    /// `None` once closed.
    sink: Option<Box<dyn DynSink>>,
}

impl PyClusterFile {
    fn create(
        kind: FileKind,
        path: &str,
        cluster_shape: (usize, usize),
        dtype: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let layout = ClusterLayout::from_py(dtype, cluster_shape)?;
        let sink = layout.visit(CreateFile { kind, path })?;
        Ok(Self {
            layout,
            sink: Some(sink),
        })
    }

    fn memory_clusters(&mut self, take: bool) -> PyResult<Vec<PyFrameClusters>> {
        Ok(self
            .sink()?
            .memory_clusters(take)
            .expect("only MemoryClusterSink calls this"))
    }

    fn sink(&mut self) -> PyResult<&mut Box<dyn DynSink>> {
        self.sink
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("I/O operation on a closed cluster file"))
    }

    /// The concrete sink, or a `TypeError` if the file has a different layout.
    pub(crate) fn typed_sink<T: ClusterValue, const H: usize, const W: usize, const N: usize>(
        &mut self,
    ) -> PyResult<&mut TypedSink<T, H, W, N>>
    where
        ClusterShape<H, W, N>: SupportedClusterShape,
    {
        self.layout
            .expect(ClusterLayout::of::<T, H, W, N>(), "the cluster file")?;
        Ok(self
            .sink()?
            .as_any_mut()
            .downcast_mut()
            .expect("the layout identifies the concrete type"))
    }
}

#[pymethods]
impl PyClusterFile {
    /// Appends the clusters of one frame.
    fn write_clusters(&mut self, clusters: &PyFrameClusters) -> PyResult<()> {
        self.sink()?.write(&*clusters.inner)
    }

    /// Flushes and closes the file. Closing twice is a no-op.
    fn close(&mut self) {
        self.sink = None;
    }

    #[getter]
    fn closed(&self) -> bool {
        self.sink.is_none()
    }

    /// `(height, width)` of the clusters.
    #[getter]
    fn cluster_shape(&self) -> (usize, usize) {
        self.layout.shape()
    }

    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDescr> {
        self.layout.dtype.to_py(py)
    }

    fn __enter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __exit__(
        &mut self,
        _exc_type: &Bound<'_, PyAny>,
        _exc_value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) {
        self.close();
    }
}

/// HDF5 cluster file: one group per frame with the datasets `ys`, `xs` and
/// `values`. Creating it truncates an existing file.
#[pyclass(name = "HDFClusterFile", module = "montagna", extends = PyClusterFile, unsendable)]
pub(crate) struct PyHdfClusterFile;

#[pymethods]
impl PyHdfClusterFile {
    #[new]
    #[pyo3(signature = (path, cluster_shape = (3, 3), dtype = None))]
    fn new(
        py: Python<'_>,
        path: &str,
        cluster_shape: (usize, usize),
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let dtype = default_dtype(py, dtype);
        let base = PyClusterFile::create(FileKind::Hdf, path, cluster_shape, &dtype)?;
        Ok(PyClassInitializer::from(base).add_subclass(Self))
    }
}

/// Binary cluster file in the legacy format: per frame the frame index
/// (int32), the number of clusters (uint32), then `x, y, values` per cluster.
/// Creating it truncates an existing file.
#[pyclass(name = "LegacyClusterFile", module = "montagna", extends = PyClusterFile, unsendable)]
pub(crate) struct PyLegacyClusterFile;

#[pymethods]
impl PyLegacyClusterFile {
    #[new]
    #[pyo3(signature = (path, cluster_shape = (3, 3), dtype = None))]
    fn new(
        py: Python<'_>,
        path: &str,
        cluster_shape: (usize, usize),
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let dtype = default_dtype(py, dtype);
        let base = PyClusterFile::create(FileKind::Legacy, path, cluster_shape, &dtype)?;
        Ok(PyClassInitializer::from(base).add_subclass(Self))
    }
}

/// A cluster file that throws everything away, e.g. for benchmarks.
#[pyclass(name = "BlackHoleClusterFile", module = "montagna", extends = PyClusterFile, unsendable)]
pub(crate) struct PyBlackHoleClusterFile;

#[pymethods]
impl PyBlackHoleClusterFile {
    #[new]
    #[pyo3(signature = (cluster_shape = (3, 3), dtype = None))]
    fn new(
        py: Python<'_>,
        cluster_shape: (usize, usize),
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let dtype = default_dtype(py, dtype);
        let base = PyClusterFile::create(FileKind::BlackHole, "", cluster_shape, &dtype)?;
        Ok(PyClassInitializer::from(base).add_subclass(Self))
    }
}

/// Keeps the clusters of every frame in memory, in the order they are written.
#[pyclass(name = "MemoryClusterSink", module = "montagna", extends = PyClusterFile, unsendable)]
pub(crate) struct PyMemoryClusterSink;

#[pymethods]
impl PyMemoryClusterSink {
    #[new]
    #[pyo3(signature = (cluster_shape = (3, 3), dtype = None))]
    fn new(
        py: Python<'_>,
        cluster_shape: (usize, usize),
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let dtype = default_dtype(py, dtype);
        let base = PyClusterFile::create(FileKind::Memory, "", cluster_shape, &dtype)?;
        Ok(PyClassInitializer::from(base).add_subclass(Self))
    }

    /// A copy of the clusters written so far, one `FrameClusters` per frame.
    #[getter]
    fn clusters(mut slf: PyRefMut<'_, Self>) -> PyResult<Vec<PyFrameClusters>> {
        slf.as_super().memory_clusters(false)
    }

    /// The clusters written so far, leaving the sink empty.
    fn take_clusters(mut slf: PyRefMut<'_, Self>) -> PyResult<Vec<PyFrameClusters>> {
        slf.as_super().memory_clusters(true)
    }
}

/// `dtype`, or int16 when it is not given.
pub(crate) fn default_dtype<'py>(
    py: Python<'py>,
    dtype: Option<&Bound<'py, PyAny>>,
) -> Bound<'py, PyAny> {
    dtype.map_or_else(
        || super::layout::ClusterDType::I16.to_py(py).into_any(),
        Bound::clone,
    )
}

// ---------------------------------------------------------------------------
// Frame sources
// ---------------------------------------------------------------------------

/// A `FrameSource<P>` with the pixel type erased.
pub(crate) trait DynFrameSource: Send + Sync {
    fn pixel_dtype(&self) -> PixelDType;
    fn len(&self) -> usize;
    fn header(&self, index: usize) -> FrameHeader;
    /// A copy of the pixels of one frame as a 2D array.
    fn data<'py>(&self, py: Python<'py>, index: usize) -> Bound<'py, PyAny>;
    /// Every frame as header bytes followed by pixel bytes: the layout of a
    /// raw data file.
    fn record_bytes(&self) -> Vec<u8>;
    fn as_any(&self) -> &dyn Any;
}

/// Implements [`DynFrameSource`] through the library's `FrameSource` methods.
macro_rules! dyn_frame_source {
    ($($source:ident),*) => {$(
        impl<P: Pixel> DynFrameSource for $source<P> {
            fn pixel_dtype(&self) -> PixelDType {
                P::DTYPE
            }

            fn len(&self) -> usize {
                FrameSource::len(self)
            }

            fn header(&self, index: usize) -> FrameHeader {
                *self.frame(index).as_view().header_view
            }

            fn data<'py>(&self, py: Python<'py>, index: usize) -> Bound<'py, PyAny> {
                self.frame(index).as_view().data_view.to_pyarray(py).into_any()
            }

            fn record_bytes(&self) -> Vec<u8> {
                let mut bytes = Vec::new();
                for frame in self.frames() {
                    let view = frame.as_view();
                    bytes.extend_from_slice(view.header_view.as_bytes());
                    match view.data_view.as_slice() {
                        Some(pixels) => bytes.extend_from_slice(pixels.as_bytes()),
                        None => view
                            .data_view
                            .iter()
                            .for_each(|pixel| bytes.extend_from_slice(pixel.as_bytes())),
                    }
                }
                bytes
            }

            fn as_any(&self) -> &dyn Any {
                self
            }
        }
    )*};
}

dyn_frame_source!(RawDataFile, MmapRawDataFile);

/// One of the library's frame sources, with pixel type `P`.
#[derive(Clone, Copy)]
pub(crate) enum SourceRef<'a, P: Pixel> {
    Raw(&'a RawDataFile<P>),
    Mmap(&'a MmapRawDataFile<P>),
    Generator(&'a NumpyGenerator<P>),
}

/// Something generic over the frame source, run by [`SourceRef::visit`].
pub(crate) trait SourceVisitor<P: Pixel> {
    type Output;
    fn visit<'s, S>(self, source: &'s S) -> Self::Output
    where
        S: FrameSource<P> + Sync,
        S::Frame<'s>: Send;
}

impl<P: Pixel> SourceRef<'_, P> {
    pub(crate) fn visit<V: SourceVisitor<P>>(self, visitor: V) -> V::Output {
        match self {
            Self::Raw(source) => visitor.visit(source),
            Self::Mmap(source) => visitor.visit(source),
            Self::Generator(source) => visitor.visit(source),
        }
    }
}

/// Something generic over an iterator of frames, run by [`PyFrames::visit`]:
/// what the library's `IntoIterator`-taking functions see.
///
/// It gets a function that builds the iterator rather than the iterator, as
/// the iterator a `FrameSource` returns is not known to be `Send`: it is built
/// on the thread that reads it, after the GIL is released.
pub(crate) trait FramesVisitor<P: Pixel> {
    type Output;
    fn visit<F, I>(self, frames: F) -> Self::Output
    where
        F: FnOnce() -> I + Send,
        I: IntoIterator,
        I::Item: FrameLike<Pixel = P> + Send;
}

/// Runs a [`FramesVisitor`] on `source.frames()`.
struct OnFrames<V>(V);

impl<P: Pixel, V: FramesVisitor<P>> SourceVisitor<P> for OnFrames<V> {
    type Output = V::Output;

    fn visit<'s, S>(self, source: &'s S) -> Self::Output
    where
        S: FrameSource<P> + Sync,
        S::Frame<'s>: Send,
    {
        self.0.visit(move || source.frames())
    }
}

/// The frames of a frame source, as `FrameSource.frames()` returns them: the
/// Rust iterator `source.frames()`, built when a function such as
/// `ClusterFinder.find_clusters` reads it. Every read starts from the first
/// frame.
#[pyclass(name = "Frames", module = "montagna", frozen)]
pub(crate) struct PyFrames {
    source: Py<PyFrameSource>,
}

impl PyFrames {
    /// The frame source the frames come from.
    pub(crate) fn source(&self) -> &PyFrameSource {
        self.source.get()
    }

    /// Builds the Rust iterator over the frames, with pixel type `P`, and runs
    /// `visitor` on it; a `TypeError` if the pixel type is not `P`.
    pub(crate) fn visit<P: Pixel, V: FramesVisitor<P>>(&self, visitor: V) -> PyResult<V::Output> {
        Ok(self.source().typed::<P>()?.visit(OnFrames(visitor)))
    }
}

#[pymethods]
impl PyFrames {
    /// The frame source the frames come from.
    #[getter(source)]
    fn py_source(&self, py: Python<'_>) -> Py<PyFrameSource> {
        self.source.clone_ref(py)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!("{}.frames()", self.source.bind(py).repr()?))
    }
}

/// Base class of the frame sources. Use one of the subclasses.
///
/// A frame source is a sequence of frames: `len(source)`, `source[i]` (the
/// pixels as a 2D array) and iteration work as for a list, and
/// `numpy.asarray(source)` gives all frames as one `(n_frames, n_rows, n_cols)`
/// array.
#[pyclass(name = "FrameSource", module = "montagna", subclass, frozen)]
pub(crate) struct PyFrameSource {
    source: Box<dyn DynFrameSource>,
    shape: (usize, usize),
    /// Set for a `MmapRawDataFile`, whose frames numpy can map too.
    mmap_path: Option<String>,
}

// `header_dtype` spells out the layout of `FrameHeader`.
const _: () = assert!(size_of::<FrameHeader>() == 112);

/// numpy dtype of a `FrameHeader`: the same fields, offsets and sizes.
pub(crate) fn header_dtype(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    const FIELDS: [(&str, &str); 13] = [
        ("frame_number", "=u8"),
        ("exp_length", "=u4"),
        ("packet_number", "=u4"),
        ("det_spec1", "=u8"),
        ("timestamp", "=u8"),
        ("mod_id", "=u2"),
        ("row", "=u2"),
        ("column", "=u2"),
        ("det_spec2", "=u2"),
        ("det_spec3", "=u4"),
        ("det_spec4", "=u2"),
        ("det_type", "u1"),
        ("version", "u1"),
    ];
    let fields = PyList::empty(py);
    for field in FIELDS {
        fields.append(field)?;
    }
    fields.append(("packet_mask", "u1", (64,)))?;
    py.import("numpy")?.getattr("dtype")?.call1((fields,))
}

/// Opens a raw data file once the pixel type is known.
struct OpenFile<'a> {
    mmap: bool,
    path: &'a str,
    shape: (usize, usize),
}

impl PixelVisitor for OpenFile<'_> {
    type Output = Box<dyn DynFrameSource>;

    fn visit<P: Pixel>(self) -> Self::Output {
        let (n_rows, n_cols) = self.shape;
        if self.mmap {
            Box::new(MmapRawDataFile::<P>::from_raw_file(
                self.path, n_rows, n_cols,
            ))
        } else {
            Box::new(RawDataFile::<P>::from_raw_file(self.path, n_rows, n_cols))
        }
    }
}

impl PyFrameSource {
    fn open(
        mmap: bool,
        path: &str,
        shape: (usize, usize),
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let pixel = dtype.map_or(Ok(PixelDType::U16), PixelDType::from_py)?;
        check_shape(shape)?;
        // The library panics on a missing file; report it as FileNotFoundError.
        std::fs::metadata(Path::new(path))?;
        let source = pixel.visit(OpenFile { mmap, path, shape });
        Ok(Self {
            source,
            shape,
            mmap_path: mmap.then(|| path.to_owned()),
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.source.len()
    }

    pub(crate) fn pixel_dtype(&self) -> PixelDType {
        self.source.pixel_dtype()
    }

    pub(crate) fn frame_shape(&self) -> (usize, usize) {
        self.shape
    }

    /// The library source, or a `TypeError` if its pixel type is not `P`.
    pub(crate) fn typed<P: Pixel>(&self) -> PyResult<SourceRef<'_, P>> {
        let any = self.source.as_any();
        if let Some(source) = any.downcast_ref::<RawDataFile<P>>() {
            Ok(SourceRef::Raw(source))
        } else if let Some(source) = any.downcast_ref::<MmapRawDataFile<P>>() {
            Ok(SourceRef::Mmap(source))
        } else if let Some(source) = any.downcast_ref::<NumpyGenerator<P>>() {
            Ok(SourceRef::Generator(source))
        } else {
            Err(PyTypeError::new_err(format!(
                "frames have pixel dtype {}, expected {}",
                self.source.pixel_dtype(),
                P::DTYPE
            )))
        }
    }

    fn index(&self, index: isize) -> PyResult<usize> {
        let len = self.source.len();
        let resolved = if index < 0 {
            index.checked_add_unsigned(len)
        } else {
            Some(index)
        };
        resolved
            .and_then(|i| usize::try_from(i).ok())
            .filter(|&i| i < len)
            .ok_or_else(|| PyIndexError::new_err("frame index out of range"))
    }

    /// All frames as a structured array of `(header, data)` records: a
    /// read-only map of the file for a `MmapRawDataFile`, a copy otherwise.
    fn records<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let numpy = py.import("numpy")?;
        let fields = PyList::empty(py);
        fields.append(("header", header_dtype(py)?))?;
        fields.append(("data", self.source.pixel_dtype().to_py(py), self.shape))?;
        let record = numpy.getattr("dtype")?.call1((fields,))?;
        match &self.mmap_path {
            Some(path) => {
                let kwargs = PyDict::new(py);
                kwargs.set_item("dtype", record)?;
                kwargs.set_item("mode", "r")?;
                kwargs.set_item("shape", (self.source.len(),))?;
                numpy.getattr("memmap")?.call((path,), Some(&kwargs))
            }
            None => {
                let bytes = PyByteArray::new(py, &self.source.record_bytes());
                numpy.getattr("frombuffer")?.call1((bytes, record))
            }
        }
    }
}

fn check_shape((n_rows, n_cols): (usize, usize)) -> PyResult<()> {
    if n_rows == 0 || n_cols == 0 {
        return Err(PyValueError::new_err(
            "both sides of shape must be positive",
        ));
    }
    Ok(())
}

#[pymethods]
impl PyFrameSource {
    /// The frames, to pass to `ClusterFinder.find_clusters`; the frames are
    /// read in Rust, not through Python.
    fn frames(slf: &Bound<'_, Self>) -> PyFrames {
        PyFrames {
            source: slf.clone().unbind(),
        }
    }

    /// Pixel dtype of the frames.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDescr> {
        self.source.pixel_dtype().to_py(py)
    }

    /// `(n_rows, n_cols)` of every frame.
    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.shape
    }

    /// The header of frame `index` as a numpy record: `header["frame_number"]`
    /// is a `numpy.uint64`, and so on.
    fn header<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        let header = self.source.header(self.index(index)?);
        let bytes = PyBytes::new(py, header.as_bytes());
        py.import("numpy")?
            .getattr("frombuffer")?
            .call1((bytes, header_dtype(py)?))?
            .get_item(0)
    }

    /// Headers of all frames, as a structured array of shape `(n_frames,)`.
    #[getter]
    fn headers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.records(py)?.get_item("header")
    }

    /// Frame number of every frame, a `numpy.uint64` array.
    #[getter]
    fn frame_numbers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.headers(py)?.get_item("frame_number")
    }

    /// All frames as an `(n_frames, n_rows, n_cols)` array. For a
    /// `MmapRawDataFile` it is a read-only view of the mapped file (no copy);
    /// for the other sources a copy.
    fn as_array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.records(py)?.get_item("data")
    }

    /// `numpy.asarray(source)`: the same as `as_array()`.
    #[pyo3(signature = (dtype = None, copy = None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut array = self.as_array(py)?;
        if let Some(dtype) = dtype {
            array = array.call_method1("astype", (dtype,))?;
        } else if copy == Some(true) {
            array = array.call_method0("copy")?;
        }
        Ok(array)
    }

    fn __len__(&self) -> usize {
        self.source.len()
    }

    /// A copy of the pixels of frame `index`, shape `(n_rows, n_cols)`.
    fn __getitem__<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.source.data(py, self.index(index)?))
    }
}

/// Raw data file read with ordinary file reads; every frame is copied.
#[pyclass(name = "RawDataFile", module = "montagna", extends = PyFrameSource, frozen)]
pub(crate) struct PyRawDataFile;

#[pymethods]
impl PyRawDataFile {
    #[new]
    #[pyo3(signature = (path, shape, dtype = None))]
    fn new(
        path: &str,
        shape: (usize, usize),
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let base = PyFrameSource::open(false, path, shape, dtype)?;
        Ok(PyClassInitializer::from(base).add_subclass(Self))
    }
}

/// Raw data file mapped into memory; frames are read without copies.
#[pyclass(name = "MmapRawDataFile", module = "montagna", extends = PyFrameSource, frozen)]
pub(crate) struct PyMmapRawDataFile;

#[pymethods]
impl PyMmapRawDataFile {
    #[new]
    #[pyo3(signature = (path, shape, dtype = None))]
    fn new(
        path: &str,
        shape: (usize, usize),
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let base = PyFrameSource::open(true, path, shape, dtype)?;
        Ok(PyClassInitializer::from(base).add_subclass(Self))
    }
}

/// numpy arrays read in place as a [`FrameStack`].
///
/// Holds a reference to every array it views, so the memory stays valid for
/// as long as the views do.
pub(crate) struct NumpyFrames<P: Pixel> {
    // Declared first so the views are dropped before the arrays they borrow.
    views: Vec<ArrayView2<'static, P>>,
    _arrays: Vec<Py<PyAny>>,
}

impl<P: Pixel> NumpyFrames<P> {
    /// Views `frames`: a 3D array `(n_frames, n_rows, n_cols)` or a sequence
    /// of 2D arrays of the same shape, all of pixel type `P`. Returns the
    /// frames and their `(n_rows, n_cols)`.
    fn new(frames: &Bound<'_, PyAny>) -> PyResult<(Self, (usize, usize))> {
        if let Ok(array) = frames.cast::<PyArray3<P>>() {
            // SAFETY: `_arrays` keeps the array, and so its memory, alive for
            // as long as the views. Like numpy itself, the views do not stop
            // Python code from writing to the array; doing so while frames are
            // read is documented as not allowed.
            let view: ArrayView3<'static, P> = unsafe { std::mem::transmute(array.as_array()) };
            let (_, n_rows, n_cols) = view.dim();
            let frames = Self {
                views: (0..view.len_of(Axis(0)))
                    .map(|index| view.index_axis_move(Axis(0), index))
                    .collect(),
                _arrays: vec![array.clone().into_any().unbind()],
            };
            return Ok((frames, (n_rows, n_cols)));
        }
        let mut views = Vec::new();
        let mut arrays = Vec::new();
        let mut shape = None;
        for item in frames.try_iter()? {
            let item = item?;
            let array = item.cast::<PyArray2<P>>().map_err(|_| {
                PyTypeError::new_err(format!("every frame must be a 2D numpy.{} array", P::DTYPE))
            })?;
            // SAFETY: as above.
            let view: ArrayView2<'static, P> = unsafe { std::mem::transmute(array.as_array()) };
            if *shape.get_or_insert(view.dim()) != view.dim() {
                return Err(PyValueError::new_err(format!(
                    "all frames must have the same shape, got {:?} and {:?}",
                    shape.unwrap_or_default(),
                    view.dim()
                )));
            }
            views.push(view);
            arrays.push(item.unbind());
        }
        let shape = shape.ok_or_else(|| {
            PyValueError::new_err("no frames given; pass a 3D array for an empty stack")
        })?;
        Ok((
            Self {
                views,
                _arrays: arrays,
            },
            shape,
        ))
    }
}

impl<P: Pixel> FrameStack for NumpyFrames<P> {
    type Pixel = P;

    fn len(&self) -> usize {
        Vec::len(&self.views)
    }

    fn frame_data(&self, index: usize) -> ArrayView2<'_, P> {
        self.views.frame_data(index)
    }

    fn iter(&self) -> impl Iterator<Item = ArrayView2<'_, P>> {
        FrameStack::iter(&self.views)
    }
}

/// A `RawFramesGenerator` over numpy arrays.
type NumpyGenerator<P> = RawFramesGenerator<NumpyFrames<P>>;

dyn_frame_source!(NumpyGenerator);

/// The pixel type of `frames`: of the 3D array, or of its first frame.
fn frames_pixel_dtype(frames: &Bound<'_, PyAny>) -> PyResult<PixelDType> {
    let not_frames = || {
        PyTypeError::new_err(
            "frames must be a 3D numpy array (n_frames, n_rows, n_cols) \
             or a sequence of 2D numpy arrays",
        )
    };
    if let Ok(array) = frames.cast::<PyUntypedArray>() {
        if array.ndim() != 3 {
            return Err(PyValueError::new_err(format!(
                "frames must be 3D (n_frames, n_rows, n_cols), got shape {:?}",
                array.shape()
            )));
        }
        return PixelDType::from_py(&array.dtype());
    }
    let first = frames
        .try_iter()
        .map_err(|_| not_frames())?
        .next()
        .ok_or_else(|| {
            PyValueError::new_err("no frames given; pass a 3D array for an empty stack")
        })??;
    let array = first.cast::<PyUntypedArray>().map_err(|_| not_frames())?;
    PixelDType::from_py(&array.dtype())
}

/// Reads a structured array of `FRAME_HEADER_DTYPE` into headers.
fn extract_headers(headers: &Bound<'_, PyAny>) -> PyResult<Vec<FrameHeader>> {
    let py = headers.py();
    let numpy = py.import("numpy")?;
    let wrong = || {
        PyTypeError::new_err(
            "headers must be a 1D numpy array of dtype montagna.FRAME_HEADER_DTYPE",
        )
    };
    let array = headers.cast::<PyUntypedArray>().map_err(|_| wrong())?;
    if array.ndim() != 1 || !array.dtype().as_any().eq(header_dtype(py)?)? {
        return Err(wrong());
    }
    let bytes = numpy
        .getattr("ascontiguousarray")?
        .call1((array,))?
        .call_method0("tobytes")?;
    let bytes = bytes.cast::<PyBytes>()?.as_bytes();
    let (chunks, _) = bytes.as_chunks::<{ size_of::<FrameHeader>() }>();
    Ok(chunks
        .iter()
        .map(|chunk| FrameHeader::read_from_bytes(chunk).expect("chunk is one header"))
        .collect())
}

/// Wraps numpy frames and headers once the pixel type is known.
struct GeneratorFromNumpy<'a, 'py> {
    frames: &'a Bound<'py, PyAny>,
    headers: Vec<FrameHeader>,
}

impl PixelVisitor for GeneratorFromNumpy<'_, '_> {
    type Output = PyResult<PyFrameSource>;

    fn visit<P: Pixel>(self) -> Self::Output {
        let (frames, shape) = NumpyFrames::<P>::new(self.frames)?;
        let generator = RawFramesGenerator::with_headers(frames, self.headers)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(PyFrameSource {
            source: Box::new(generator),
            shape,
            mmap_path: None,
        })
    }
}

/// Frames already in memory, paired with one header each.
///
/// `frames` is a 3D `numpy.uint16` or `numpy.uint32` array
/// `(n_frames, n_rows, n_cols)`, or a sequence of 2D arrays of one shape and
/// dtype. `headers` is a 1D array of dtype `FRAME_HEADER_DTYPE` with one
/// header per frame. The arrays are read in place, not copied: do not change
/// them while frames are being read.
#[pyclass(name = "RawFramesGenerator", module = "montagna", extends = PyFrameSource, frozen)]
pub(crate) struct PyRawFramesGenerator;

#[pymethods]
impl PyRawFramesGenerator {
    #[new]
    fn new(
        frames: &Bound<'_, PyAny>,
        headers: &Bound<'_, PyAny>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let pixel = frames_pixel_dtype(frames)?;
        let headers = extract_headers(headers)?;
        let base = pixel.visit(GeneratorFromNumpy { frames, headers })?;
        Ok(PyClassInitializer::from(base).add_subclass(Self))
    }
}
