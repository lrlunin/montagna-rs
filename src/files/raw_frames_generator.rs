use std::error::Error;
use std::fmt;

use super::traits::FrameSource;
use crate::frame::{FrameHeader, FrameView, PixelType};
use ndarray::{ArrayBase, ArrayView2, Axis, Data, Ix2, Ix3};

/// A sequence of 2D frames that can be read by index, without copies.
///
/// Implemented for 3D arrays `(n_frames, n_rows, n_cols)` (owned, views,
/// shared), for slices and vectors of 2D arrays, and for references to any of
/// these.
pub trait FrameStack {
    type Pixel: PixelType;

    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The pixels of frame `index`.
    ///
    /// # Panics
    ///
    /// If `index >= self.len()`.
    fn frame_data(&self, index: usize) -> ArrayView2<'_, Self::Pixel>;

    /// The pixels of every frame, in order.
    fn iter(&self) -> impl Iterator<Item = ArrayView2<'_, Self::Pixel>> {
        (0..self.len()).map(move |index| self.frame_data(index))
    }
}

impl<P: PixelType, S: Data<Elem = P>> FrameStack for ArrayBase<S, Ix3> {
    type Pixel = P;

    fn len(&self) -> usize {
        self.len_of(Axis(0))
    }

    fn frame_data(&self, index: usize) -> ArrayView2<'_, P> {
        self.index_axis(Axis(0), index)
    }

    fn iter(&self) -> impl Iterator<Item = ArrayView2<'_, P>> {
        self.outer_iter()
    }
}

impl<P: PixelType, S: Data<Elem = P>> FrameStack for [ArrayBase<S, Ix2>] {
    type Pixel = P;

    fn len(&self) -> usize {
        <[_]>::len(self)
    }

    fn frame_data(&self, index: usize) -> ArrayView2<'_, P> {
        self[index].view()
    }

    fn iter(&self) -> impl Iterator<Item = ArrayView2<'_, P>> {
        <[_]>::iter(self).map(|frame| frame.view())
    }
}

impl<P: PixelType, S: Data<Elem = P>> FrameStack for Vec<ArrayBase<S, Ix2>> {
    type Pixel = P;

    fn len(&self) -> usize {
        Vec::len(self)
    }

    fn frame_data(&self, index: usize) -> ArrayView2<'_, P> {
        self.as_slice().frame_data(index)
    }

    fn iter(&self) -> impl Iterator<Item = ArrayView2<'_, P>> {
        FrameStack::iter(self.as_slice())
    }
}

impl<D: FrameStack + ?Sized> FrameStack for &D {
    type Pixel = D::Pixel;

    fn len(&self) -> usize {
        (**self).len()
    }

    fn frame_data(&self, index: usize) -> ArrayView2<'_, D::Pixel> {
        (**self).frame_data(index)
    }

    fn iter(&self) -> impl Iterator<Item = ArrayView2<'_, D::Pixel>> {
        (**self).iter()
    }
}

/// The number of frames and the number of headers given to
/// [`RawFramesGenerator::with_headers`] differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameCountMismatch {
    pub frames: usize,
    pub headers: usize,
}

impl fmt::Display for FrameCountMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "need one header per frame, got {} headers for {} frames",
            self.headers, self.frames
        )
    }
}

impl Error for FrameCountMismatch {}

/// Frames already in memory, paired with one header each.
///
/// Wraps any [`FrameStack`] (a 3D array, a `Vec` of 2D arrays, a view or a
/// reference to one) and serves its frames zipped with the headers, as views:
/// no pixel is copied.
#[derive(Debug, Clone)]
pub struct RawFramesGenerator<D: FrameStack> {
    data: D,
    headers: Vec<FrameHeader>,
}

impl<D: FrameStack> RawFramesGenerator<D> {
    /// Pairs frame `i` of `data` with `headers[i]`.
    ///
    /// # Errors
    ///
    /// If there is not exactly one header per frame.
    pub fn with_headers(data: D, headers: Vec<FrameHeader>) -> Result<Self, FrameCountMismatch> {
        if data.len() != headers.len() {
            return Err(FrameCountMismatch {
                frames: data.len(),
                headers: headers.len(),
            });
        }
        Ok(Self { data, headers })
    }

    /// The wrapped frames.
    pub fn data(&self) -> &D {
        &self.data
    }

    /// The header of every frame.
    pub fn headers(&self) -> &[FrameHeader] {
        &self.headers
    }

    /// The frames and the headers back.
    pub fn into_parts(self) -> (D, Vec<FrameHeader>) {
        (self.data, self.headers)
    }
}

impl<D: FrameStack> FrameSource<D::Pixel> for RawFramesGenerator<D> {
    type Frame<'a>
        = FrameView<'a, D::Pixel>
    where
        Self: 'a;

    fn len(&self) -> usize {
        self.headers.len()
    }

    fn frame(&self, index: usize) -> FrameView<'_, D::Pixel> {
        FrameView {
            header_view: &self.headers[index],
            data_view: self.data.frame_data(index),
        }
    }

    fn frames(&self) -> impl Iterator<Item = FrameView<'_, D::Pixel>> {
        self.headers
            .iter()
            .zip(self.data.iter())
            .map(|(header_view, data_view)| FrameView {
                header_view,
                data_view,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Array3};
    use zerocopy::FromZeros;

    fn stack() -> Array3<u16> {
        Array3::from_shape_fn((3, 2, 4), |(f, r, c)| (f * 100 + r * 10 + c) as u16)
    }

    fn headers(numbers: impl IntoIterator<Item = u64>) -> Vec<FrameHeader> {
        numbers
            .into_iter()
            .map(|frame_number| FrameHeader {
                frame_number,
                ..FrameHeader::new_zeroed()
            })
            .collect()
    }

    #[test]
    fn zips_a_3d_array_with_its_headers_without_copying() {
        let data = stack();
        let frames = RawFramesGenerator::with_headers(data.view(), headers([7, 8, 9])).unwrap();
        assert_eq!(frames.len(), 3);
        for (i, frame) in frames.frames().enumerate() {
            assert_eq!(frame.header_view.frame_number, 7 + i as u64);
            assert_eq!(frame.data_view, data.index_axis(Axis(0), i));
            assert_eq!(
                frame.data_view.as_ptr(),
                data.index_axis(Axis(0), i).as_ptr()
            );
        }
        assert_eq!(frames.frame(2).data_view, data.index_axis(Axis(0), 2));
    }

    #[test]
    fn zips_a_vec_of_2d_arrays() {
        let data: Vec<Array2<u32>> = (0..3).map(|i| Array2::from_elem((2, 4), i)).collect();
        let frames = RawFramesGenerator::with_headers(&data, headers(40..43)).unwrap();
        for (i, frame) in frames.frames().enumerate() {
            assert_eq!(frame.header_view.frame_number, 40 + i as u64);
            assert_eq!(frame.data_view.as_ptr(), data[i].as_ptr());
        }
    }

    #[test]
    fn rejects_a_wrong_number_of_headers() {
        let err = RawFramesGenerator::with_headers(stack(), headers([1, 2])).unwrap_err();
        assert_eq!(
            err,
            FrameCountMismatch {
                frames: 3,
                headers: 2
            }
        );
    }

    #[test]
    fn accepts_no_frames() {
        let data: Vec<Array2<u16>> = Vec::new();
        let frames = RawFramesGenerator::with_headers(data, Vec::new()).unwrap();
        assert!(frames.is_empty());
        assert_eq!(frames.frames().count(), 0);
    }
}
