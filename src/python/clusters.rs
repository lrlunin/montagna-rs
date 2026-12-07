//! Bindings for [`crate::clusters`].

use std::any::Any;

use ndarray::Array3;
use numpy::{
    IntoPyArray, PyArray1, PyArrayDescr, PyReadonlyArray1, PyReadonlyArray3, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::eta::{PyEtas, PyPhotons};
use super::layout::{ClusterDType, ClusterLayout, ClusterValue, LayoutVisitor, np_scalar};
use crate::clusters::{ClusterShape, FrameClusters, SubClusters, SupportedClusterShape};
use crate::eta::{EtaHistogram, Etas, Interpolator, Photons};

/// `FrameClusters<T, H, W, N>` with the generic parameters erased.
pub(crate) trait DynFrameClusters: Send + Sync {
    fn layout(&self) -> ClusterLayout;
    fn frame_index(&self) -> i32;
    fn len(&self) -> usize;
    fn ys<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u16>>;
    fn xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u16>>;
    /// `(n, H, W)` array of the cluster values.
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny>;
    fn max_subclusters(&self) -> Box<dyn DynSubClusters>;
    fn eta2(&self) -> Etas;
    fn full_eta2(&self) -> Etas;
    fn fill_histogram(&self, histogram: &mut EtaHistogram) -> usize;
    fn interpolate(&self, interpolator: &Interpolator) -> Photons;
    fn as_any(&self) -> &dyn Any;
}

impl<T: ClusterValue, const H: usize, const W: usize, const N: usize> DynFrameClusters
    for FrameClusters<T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn layout(&self) -> ClusterLayout {
        ClusterLayout::of::<T, H, W, N>()
    }

    fn frame_index(&self) -> i32 {
        self.frame_index
    }

    fn len(&self) -> usize {
        self.clusters_values.len()
    }

    fn ys<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u16>> {
        PyArray1::from_slice(py, &self.clusters_ys)
    }

    fn xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u16>> {
        PyArray1::from_slice(py, &self.clusters_xs)
    }

    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        stack_clusters(&self.clusters_values, H, W)
            .into_pyarray(py)
            .into_any()
    }

    fn max_subclusters(&self) -> Box<dyn DynSubClusters> {
        Box::new(self.max_subclusters::<2, 2, 4>())
    }

    fn eta2(&self) -> Etas {
        self.eta2()
    }

    fn full_eta2(&self) -> Etas {
        self.full_eta2()
    }

    fn fill_histogram(&self, histogram: &mut EtaHistogram) -> usize {
        histogram.fill(self)
    }

    fn interpolate(&self, interpolator: &Interpolator) -> Photons {
        interpolator.interpolate(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// `SubClusters<T, 2, 2, 4>` with the value type erased.
pub(crate) trait DynSubClusters: Send + Sync {
    fn dtype(&self) -> ClusterDType;
    fn frame_index(&self) -> i32;
    fn len(&self) -> usize;
    fn shift_xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u16>>;
    fn shift_ys<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u16>>;
    /// `(n, 2, 2)` array of the sub-cluster values.
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny>;
    fn eta2(&self) -> Etas;
    fn full_eta2(&self) -> Etas;
}

impl<T: ClusterValue> DynSubClusters for SubClusters<T, 2, 2, 4> {
    fn dtype(&self) -> ClusterDType {
        T::DTYPE
    }

    fn frame_index(&self) -> i32 {
        self.frame_index
    }

    fn len(&self) -> usize {
        self.subclusters_values.len()
    }

    fn shift_xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u16>> {
        PyArray1::from_slice(py, &self.shift_xs)
    }

    fn shift_ys<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u16>> {
        PyArray1::from_slice(py, &self.shift_ys)
    }

    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        stack_clusters(&self.subclusters_values, 2, 2)
            .into_pyarray(py)
            .into_any()
    }

    fn eta2(&self) -> Etas {
        self.eta2()
    }

    fn full_eta2(&self) -> Etas {
        self.full_eta2()
    }
}

/// Flat row-major clusters as an `(n, height, width)` array.
fn stack_clusters<T: Copy, const N: usize>(
    clusters: &[[T; N]],
    height: usize,
    width: usize,
) -> Array3<T> {
    Array3::from_shape_vec(
        (clusters.len(), height, width),
        clusters.as_flattened().to_vec(),
    )
    .expect("N == height * width")
}

/// A 1D array of `u16`, from a numpy array or any sequence of ints.
pub(crate) fn extract_u16s(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u16>> {
    match obj.extract::<PyReadonlyArray1<'_, u16>>() {
        Ok(array) => Ok(array.as_array().to_vec()),
        Err(_) => obj.extract(),
    }
}

/// The clusters found in one frame.
///
/// Cluster `i` is centred on pixel `(ys[i], xs[i])`; its values are
/// `values[i]`, an array of shape `cluster_shape` = `(height, width)` with the
/// pedestal already subtracted. Every property returns a fresh copy.
#[pyclass(name = "FrameClusters", module = "montagna", frozen)]
pub(crate) struct PyFrameClusters {
    pub(crate) inner: Box<dyn DynFrameClusters>,
}

impl PyFrameClusters {
    pub(crate) fn new<T: ClusterValue, const H: usize, const W: usize, const N: usize>(
        clusters: FrameClusters<T, H, W, N>,
    ) -> Self
    where
        ClusterShape<H, W, N>: SupportedClusterShape,
    {
        Self {
            inner: Box::new(clusters),
        }
    }
}

/// Builds `FrameClusters` from numpy arrays once the layout is known.
struct FromArrays<'a, 'py> {
    frame_index: i32,
    ys: Vec<u16>,
    xs: Vec<u16>,
    values: &'a Bound<'py, PyAny>,
}

impl LayoutVisitor for FromArrays<'_, '_> {
    type Output = PyResult<PyFrameClusters>;

    fn visit<T, const H: usize, const W: usize, const N: usize>(self) -> Self::Output
    where
        T: ClusterValue,
        ClusterShape<H, W, N>: SupportedClusterShape,
    {
        let values = self.values.extract::<PyReadonlyArray3<'_, T>>()?;
        let clusters_values = values
            .as_array()
            .outer_iter()
            .map(|cluster| {
                let mut out = [T::default(); N];
                // `iter` walks in logical (row-major) order whatever the strides.
                for (dst, &src) in out.iter_mut().zip(cluster.iter()) {
                    *dst = src;
                }
                out
            })
            .collect();
        Ok(PyFrameClusters::new(FrameClusters::<T, H, W, N> {
            frame_index: self.frame_index,
            clusters_ys: self.ys,
            clusters_xs: self.xs,
            clusters_values,
        }))
    }
}

#[pymethods]
impl PyFrameClusters {
    /// Clusters from arrays: `values` has shape `(n, height, width)` and dtype
    /// `numpy.int16` or `numpy.int32`, `ys` and `xs` have length `n`.
    #[new]
    fn py_new(
        frame_index: i32,
        ys: &Bound<'_, PyAny>,
        xs: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let array = values.cast::<PyUntypedArray>()?;
        let &[n, height, width] = array.shape() else {
            return Err(PyValueError::new_err(format!(
                "values must be 3D (n, height, width), got shape {:?}",
                array.shape()
            )));
        };
        let layout = ClusterLayout::new(ClusterDType::from_py(&array.dtype())?, (height, width))?;
        let (ys, xs) = (extract_u16s(ys)?, extract_u16s(xs)?);
        if ys.len() != n || xs.len() != n {
            return Err(PyValueError::new_err(format!(
                "ys, xs and values must have the same length, got {}, {} and {n}",
                ys.len(),
                xs.len()
            )));
        }
        layout.visit(FromArrays {
            frame_index,
            ys,
            xs,
            values,
        })
    }

    /// The frame index, as `numpy.int32`.
    #[getter]
    fn frame_index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        np_scalar(py, self.inner.frame_index())
    }

    /// Row of each cluster centre.
    #[getter]
    fn ys<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u16>> {
        self.inner.ys(py)
    }

    /// Column of each cluster centre.
    #[getter]
    fn xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u16>> {
        self.inner.xs(py)
    }

    /// Cluster values, shape `(n, height, width)`.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.inner.values(py)
    }

    /// `(height, width)` of the clusters.
    #[getter]
    fn cluster_shape(&self) -> (usize, usize) {
        self.inner.layout().shape()
    }

    /// dtype of the cluster values.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDescr> {
        self.inner.layout().dtype.to_py(py)
    }

    /// The brightest 2x2 sub-cluster of every cluster that covers its centre.
    fn max_subclusters(&self) -> PySubClusters {
        PySubClusters {
            inner: self.inner.max_subclusters(),
        }
    }

    /// Eta2 of every cluster, via its brightest 2x2 sub-cluster.
    fn eta2(&self) -> PyEtas {
        self.inner.eta2().into()
    }

    /// Full eta2 of every cluster, via its brightest 2x2 sub-cluster.
    fn full_eta2(&self) -> PyEtas {
        self.inner.full_eta2().into()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "FrameClusters(frame_index={}, n={}, layout={})",
            self.inner.frame_index(),
            self.inner.len(),
            self.inner.layout()
        )
    }
}

impl PyFrameClusters {
    pub(crate) fn interpolate(&self, interpolator: &Interpolator) -> PyPhotons {
        self.inner.interpolate(interpolator).into()
    }
}

/// The brightest 2x2 sub-cluster of each cluster of a frame.
///
/// `shift_xs[i]` and `shift_ys[i]` (0 or 1) give where the window sits
/// relative to the cluster centre. Every property returns a fresh copy.
#[pyclass(name = "SubClusters", module = "montagna", frozen)]
pub(crate) struct PySubClusters {
    inner: Box<dyn DynSubClusters>,
}

#[pymethods]
impl PySubClusters {
    /// The frame index, as `numpy.int32`.
    #[getter]
    fn frame_index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        np_scalar(py, self.inner.frame_index())
    }

    #[getter]
    fn shift_xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u16>> {
        self.inner.shift_xs(py)
    }

    #[getter]
    fn shift_ys<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u16>> {
        self.inner.shift_ys(py)
    }

    /// Sub-cluster values, shape `(n, 2, 2)`.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.inner.values(py)
    }

    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDescr> {
        self.inner.dtype().to_py(py)
    }

    /// Eta2 of every sub-cluster.
    fn eta2(&self) -> PyEtas {
        self.inner.eta2().into()
    }

    /// Full eta2 of every sub-cluster.
    fn full_eta2(&self) -> PyEtas {
        self.inner.full_eta2().into()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "SubClusters(frame_index={}, n={}, dtype={})",
            self.inner.frame_index(),
            self.inner.len(),
            self.inner.dtype()
        )
    }
}
