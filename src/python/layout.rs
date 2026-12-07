//! Runtime choice of the generic parameters.
//!
//! The library is generic over the pixel type `P`, the cluster value type `T`
//! and the cluster shape `H x W`. Python picks them at runtime, so every
//! binding type-erases a concrete instantiation behind a trait object. The
//! supported types and cluster shapes are listed once each, in the
//! `dtype_enum!` and `python_cluster_shapes!` invocations below.

use std::any::Any;
use std::fmt;

use numpy::{Element, PyArrayDescr, PyArrayDescrMethods, dtype};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::clusters::{ClusterShape, ClusterValueType, SupportedClusterShape};
use crate::frame::PixelType;

/// Defines a dtype enum, the trait its Rust types implement, and the visitor
/// that picks the Rust type at runtime:
///
/// - `enum $enum { $variant, .. }` with `from_py` (anything `numpy.dtype`
///   accepts), `to_py`, `Display` (the numpy name) and `visit`;
/// - `trait $trait: $bound` with `const DTYPE`, implemented for each `$ty`;
/// - `trait $visitor { fn visit<X: $trait>(self) }`.
macro_rules! dtype_enum {
    (
        $(#[$doc:meta])*
        $enum:ident, $what:literal,
        trait $trait:ident: $($bound:path)|+,
        visitor $visitor:ident,
        { $($variant:ident => $ty:ty, $name:literal),+ $(,)? }
    ) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(crate) enum $enum {
            $($variant),+
        }

        #[doc = concat!("A ", $what, " type usable from Python.")]
        pub(crate) trait $trait: $($bound +)+ {
            const DTYPE: $enum;
        }

        $(
            impl $trait for $ty {
                const DTYPE: $enum = $enum::$variant;
            }
        )+

        #[doc = concat!("Something generic over the ", $what, " type, run by [`", stringify!($enum), "::visit`].")]
        pub(crate) trait $visitor {
            type Output;
            fn visit<X: $trait>(self) -> Self::Output;
        }

        impl $enum {
            pub(crate) fn visit<V: $visitor>(self, visitor: V) -> V::Output {
                match self {
                    $(Self::$variant => visitor.visit::<$ty>(),)+
                }
            }

            pub(crate) fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
                let descr = to_dtype(obj)?;
                let py = obj.py();
                $(
                    if descr.is_equiv_to(&dtype::<$ty>(py)) {
                        return Ok(Self::$variant);
                    }
                )+
                Err(PyTypeError::new_err(format!(
                    "unsupported {} dtype {descr}, expected {}",
                    $what,
                    one_of(&[$($name),+])
                )))
            }

            pub(crate) fn to_py<'py>(self, py: Python<'py>) -> Bound<'py, PyArrayDescr> {
                match self {
                    $(Self::$variant => dtype::<$ty>(py),)+
                }
            }
        }

        impl fmt::Display for $enum {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(match self {
                    $(Self::$variant => $name,)+
                })
            }
        }
    };
}

dtype_enum! {
    /// Pixel type of the frames.
    PixelDType, "pixel",
    trait Pixel: PixelType | Element,
    visitor PixelVisitor,
    { U16 => u16, "uint16", U32 => u32, "uint32" }
}

dtype_enum! {
    /// Value type of the clusters.
    ClusterDType, "cluster",
    trait ClusterValue: ClusterValueType | Element | Any,
    visitor ClusterValueVisitor,
    { I16 => i16, "int16", I32 => i32, "int32" }
}

/// `"a"`, `"a or b"`, `"a, b or c"`.
fn one_of<T: fmt::Display>(items: &[T]) -> String {
    let items: Vec<String> = items.iter().map(ToString::to_string).collect();
    match items.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} or {last}", rest.join(", ")),
        None => String::new(),
    }
}

/// Defines the cluster shapes usable from Python, as `H x W => N`:
///
/// - `PYTHON_CLUSTER_SHAPES`, their `(height, width)`;
/// - `VisitShape`, which runs a [`LayoutVisitor`] with the `H, W, N` of a
///   runtime `(height, width)`, once the value type is known.
///
/// Each shape must also be supported by the library (`support_cluster_shape!`
/// in `clusters/cluster.rs`); otherwise this does not compile.
macro_rules! python_cluster_shapes {
    ($($h:literal x $w:literal => $n:literal),+ $(,)?) => {
        /// `(height, width)` of every cluster shape usable from Python.
        const PYTHON_CLUSTER_SHAPES: &[(usize, usize)] = &[$(($h, $w)),+];

        /// Runs a [`LayoutVisitor`] once the value type is known, by matching
        /// the shape against every shape usable from Python.
        struct VisitShape<V> {
            visitor: V,
            shape: (usize, usize),
        }

        impl<V: LayoutVisitor> ClusterValueVisitor for VisitShape<V> {
            type Output = V::Output;

            fn visit<T: ClusterValue>(self) -> Self::Output {
                match self.shape {
                    $(($h, $w) => self.visitor.visit::<T, $h, $w, $n>(),)+
                    shape => unreachable!(
                        "unsupported cluster shape {shape:?}; ClusterLayout::new rejects it"
                    ),
                }
            }
        }
    };
}

python_cluster_shapes! {
    3 x 3 => 9,
    3 x 5 => 15,
    5 x 3 => 15,
    5 x 5 => 25,
}

/// Value type and shape of a cluster: the `T, H, W, N` of `FrameClusters`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ClusterLayout {
    pub(crate) dtype: ClusterDType,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

/// Something generic over the cluster layout, run by [`ClusterLayout::visit`].
pub(crate) trait LayoutVisitor {
    type Output;
    fn visit<T, const H: usize, const W: usize, const N: usize>(self) -> Self::Output
    where
        T: ClusterValue,
        ClusterShape<H, W, N>: SupportedClusterShape;
}

impl ClusterLayout {
    /// `shape` is `(height, width)`, the numpy order of a cluster's values.
    pub(crate) fn new(dtype: ClusterDType, shape: (usize, usize)) -> PyResult<Self> {
        let (height, width) = shape;
        if !PYTHON_CLUSTER_SHAPES.contains(&shape) {
            let expected: Vec<String> = PYTHON_CLUSTER_SHAPES
                .iter()
                .map(|shape| format!("{shape:?}"))
                .collect();
            return Err(PyValueError::new_err(format!(
                "unsupported cluster shape {shape:?} (height, width), expected {}",
                one_of(&expected)
            )));
        }
        Ok(Self {
            dtype,
            width,
            height,
        })
    }

    pub(crate) fn from_py(dtype: &Bound<'_, PyAny>, shape: (usize, usize)) -> PyResult<Self> {
        Self::new(ClusterDType::from_py(dtype)?, shape)
    }

    /// `(height, width)`, the numpy order of a cluster's values.
    pub(crate) fn shape(self) -> (usize, usize) {
        (self.height, self.width)
    }

    /// The layout of `FrameClusters<T, H, W, N>`.
    pub(crate) fn of<T: ClusterValue, const H: usize, const W: usize, const N: usize>() -> Self
    where
        ClusterShape<H, W, N>: SupportedClusterShape,
    {
        Self {
            dtype: T::DTYPE,
            width: W,
            height: H,
        }
    }

    /// Runs `visitor` with the `T, H, W, N` of this layout: every supported
    /// value type times every shape of [`PYTHON_CLUSTER_SHAPES`].
    pub(crate) fn visit<V: LayoutVisitor>(self, visitor: V) -> V::Output {
        self.dtype.visit(VisitShape {
            visitor,
            shape: self.shape(),
        })
    }

    /// `TypeError` unless `self` matches `expected`.
    pub(crate) fn expect(self, expected: Self, what: &str) -> PyResult<()> {
        if self == expected {
            Ok(())
        } else {
            Err(PyTypeError::new_err(format!(
                "{what} has clusters of {self}, expected {expected}"
            )))
        }
    }
}

impl fmt::Display for ClusterLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {:?}", self.dtype, self.shape())
    }
}

/// `numpy.dtype(obj)`: accepts strings, scalar types and dtypes.
fn to_dtype<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArrayDescr>> {
    if let Ok(descr) = obj.cast::<PyArrayDescr>() {
        return Ok(descr.clone());
    }
    let descr = obj.py().import("numpy")?.getattr("dtype")?.call1((obj,))?;
    Ok(descr.cast_into::<PyArrayDescr>()?)
}

/// `value` as the matching numpy scalar, e.g. `numpy.int32(value)`.
pub(crate) fn np_scalar<'py, T>(py: Python<'py>, value: T) -> PyResult<Bound<'py, PyAny>>
where
    T: Element + IntoPyObject<'py>,
{
    dtype::<T>(py).typeobj().call1((value,))
}
