use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

pub struct FrameClusters {
    pub frame_index: i32,
    pub clusters_ys: Vec<usize>,
    pub clusters_xs: Vec<usize>,
    pub clusters_values: Vec<[i16; 9]>,
}

#[derive(IntoBytes, FromBytes, Immutable, KnownLayout, Debug)]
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
