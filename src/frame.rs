use ndarray::{Array2, ArrayView2};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

pub trait Pixel: FromBytes + Immutable + KnownLayout + Copy {}

impl Pixel for u16 {}
impl Pixel for u32 {}
impl Pixel for u64 {}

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

pub struct FrameOwned<T> {
    pub header_owned: FrameHeader,
    pub data_owned: Array2<T>,
}

pub struct FrameView<'a, T> {
    pub header_view: &'a FrameHeader,
    pub data_view: ArrayView2<'a, T>,
}

#[derive(FromBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct FrameRecord<T> {
    pub header: FrameHeader,
    pub data: [T],
}
