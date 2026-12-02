use num_traits::{NumCast, PrimInt, Unsigned};

use ndarray::{Array2, ArrayView2, Ix2, SliceArg};
use serde::{Serialize, de::DeserializeOwned};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

pub trait PixelType:
    'static
    + FromBytes
    + Send
    + Sync
    + IntoBytes
    + Immutable
    + KnownLayout
    + Copy
    + Clone
    + Serialize
    + Default
    + PrimInt
    + NumCast
    + Unsigned
    + DeserializeOwned
    + Into<f64>
    + Into<i64>
{
}

impl PixelType for u16 {}
impl PixelType for u32 {}

#[derive(IntoBytes, FromBytes, Immutable, KnownLayout, Debug, Clone, Copy)]
#[repr(C)]
pub struct FrameHeader {
    pub frame_number: u64,
    pub exp_length: u32,
    pub packet_number: u32,
    pub det_spec1: u64,
    pub timestamp: u64,
    pub mod_id: u16,
    pub row: u16,
    pub column: u16,
    pub det_spec2: u16,
    pub det_spec3: u32,
    pub det_spec4: u16,
    pub det_type: u8,
    pub version: u8,
    pub packet_mask: [u8; 64],
}

pub struct FrameOwned<T: PixelType> {
    pub header_owned: FrameHeader,
    pub data_owned: Array2<T>,
}

pub struct FrameView<'a, T: PixelType> {
    pub header_view: &'a FrameHeader,
    pub data_view: ArrayView2<'a, T>,
}

#[derive(FromBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct FrameRecord<T> {
    pub header: FrameHeader,
    pub data: [T],
}

/// Anything that can be read as a frame: `FrameView`, `FrameOwned`, or a reference to either.
pub trait FrameLike {
    type Pixel: PixelType;
    /// Borrow as a view (never copies).
    fn as_view(&self) -> FrameView<'_, Self::Pixel>;
    /// Convert into an owned frame (no-op for `FrameOwned`, copies the visible region otherwise).
    fn into_owned(self) -> FrameOwned<Self::Pixel>;
}

/// A frame whose layout (region, orientation, stride) can change without touching pixel values.
/// A view stays a view and an owned frame stays owned.
pub trait FrameLayout: FrameLike + Sized {
    /// Crop, flip (negative step) or subsample, consuming the frame. Never copies.
    fn slice_move<I: SliceArg<Ix2, OutDim = Ix2>>(self, info: I) -> Self;
    /// A sub-frame without consuming this one: free for views,
    /// copies only the selected region for owned frames.
    fn sliced<I: SliceArg<Ix2, OutDim = Ix2>>(&self, info: I) -> Self;
    /// Transpose. Never copies.
    fn reversed_axes(self) -> Self;
}

impl<T: PixelType> FrameLike for FrameOwned<T> {
    type Pixel = T;
    fn as_view(&self) -> FrameView<'_, T> {
        self.view()
    }
    fn into_owned(self) -> FrameOwned<T> {
        self
    }
}

impl<'a, T: PixelType> FrameLike for FrameView<'a, T> {
    type Pixel = T;
    fn as_view(&self) -> FrameView<'_, T> {
        FrameView {
            header_view: self.header_view,
            data_view: self.data_view.view(),
        }
    }
    fn into_owned(self) -> FrameOwned<T> {
        self.to_owned_frame()
    }
}

impl<F: FrameLike> FrameLike for &F {
    type Pixel = F::Pixel;
    fn as_view(&self) -> FrameView<'_, F::Pixel> {
        (**self).as_view()
    }
    fn into_owned(self) -> FrameOwned<F::Pixel> {
        self.as_view().to_owned_frame()
    }
}

impl<T: PixelType> FrameLayout for FrameOwned<T> {
    fn slice_move<I: SliceArg<Ix2, OutDim = Ix2>>(self, info: I) -> Self {
        // Keeps the same allocation, only the visible window changes.
        FrameOwned {
            header_owned: self.header_owned,
            data_owned: self.data_owned.slice_move(info),
        }
    }
    fn sliced<I: SliceArg<Ix2, OutDim = Ix2>>(&self, info: I) -> Self {
        FrameOwned {
            header_owned: self.header_owned,
            data_owned: self.data_owned.slice(info).to_owned(),
        }
    }
    fn reversed_axes(self) -> Self {
        FrameOwned {
            header_owned: self.header_owned,
            data_owned: self.data_owned.reversed_axes(),
        }
    }
}

impl<'a, T: PixelType> FrameLayout for FrameView<'a, T> {
    fn slice_move<I: SliceArg<Ix2, OutDim = Ix2>>(self, info: I) -> Self {
        FrameView {
            header_view: self.header_view,
            data_view: self.data_view.slice_move(info),
        }
    }
    fn sliced<I: SliceArg<Ix2, OutDim = Ix2>>(&self, info: I) -> Self {
        // ArrayView is Copy: this copies a pointer + strides, not pixels.
        FrameView {
            header_view: self.header_view,
            data_view: self.data_view.slice_move(info),
        }
    }
    fn reversed_axes(self) -> Self {
        FrameView {
            header_view: self.header_view,
            data_view: self.data_view.reversed_axes(),
        }
    }
}
