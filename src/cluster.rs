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
