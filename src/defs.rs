use serde::{Deserialize, Serialize};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

pub struct Size<const N: usize>;

pub trait ClusterSize {}

impl ClusterSize for Size<9> {}
impl ClusterSize for Size<25> {}
impl ClusterSize for Size<15> {}

pub struct FrameClusters<const N: usize>
where
    Size<N>: ClusterSize,
{
    pub frame_index: i32,
    pub clusters_ys: Vec<u16>,
    pub clusters_xs: Vec<u16>,
    pub clusters_values: Vec<[i16; N]>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")] // FullSpeed <-> "full_speed"
pub enum ReadoutSpeed {
    FullSpeed,
    HalfSpeed,
    QuarterSpeed,
    #[serde(other)] // any other string -> Unknown
    Unknown,
}
