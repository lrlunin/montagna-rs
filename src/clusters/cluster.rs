use num_traits::{NumCast, PrimInt, Signed};
use rust_hdf5::types::H5Type;
use serde::{Serialize, de::DeserializeOwned};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

pub trait ClusterValueType:
    FromBytes
    + Send
    + Sync
    + IntoBytes
    + Immutable
    + H5Type
    + KnownLayout
    + Copy
    + Clone
    + Serialize
    + Default
    + PrimInt
    + NumCast
    + Signed
    + DeserializeOwned
    + Into<f64>
    + Into<i32>
{
}

impl ClusterValueType for i16 {}
impl ClusterValueType for i32 {}

pub struct ClusterShape<const W: usize, const H: usize, const N: usize>;

pub trait SupportedClusterShape {
    const W: usize;
    const H: usize;
    const N: usize;
}

macro_rules! support_cluster_shape {
    ($w:literal x $h:literal => $n:literal) => {
        impl SupportedClusterShape for ClusterShape<$w, $h, $n> {
            const W: usize = $w;
            const H: usize = $h;
            const N: usize = $n;
        }
        const _: () = assert!($w * $h == $n, "N must equal W * H");
    };
}

support_cluster_shape!(3 x 3 => 9);
support_cluster_shape!(3 x 5 => 15);
support_cluster_shape!(5 x 3 => 15);
support_cluster_shape!(5 x 5 => 25);

#[derive(Default)]
// pub struct FrameClusters<T: ClusterValueType, const W: usize, const H: usize, const N: usize>
pub struct FrameClusters<T: ClusterValueType, const W: usize, const H: usize, const N: usize>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    pub frame_index: i32,
    pub clusters_ys: Vec<u16>,
    pub clusters_xs: Vec<u16>,
    pub clusters_values: Vec<[T; N]>,
}
