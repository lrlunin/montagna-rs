use num_traits::{NumCast, PrimInt, Unsigned};

use ndarray::{Array2, ArrayView2};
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
