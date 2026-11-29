pub struct Size<const N: usize>;

pub trait ClusterSize {
    const CLUSTER_SIDE: usize;
}

impl ClusterSize for Size<9> {
    const CLUSTER_SIDE: usize = 3;
}
impl ClusterSize for Size<25> {
    const CLUSTER_SIDE: usize = 5;
}
impl ClusterSize for Size<15> {
    const CLUSTER_SIDE: usize = 5;
}

#[derive(Default)]
pub struct FrameClusters<const N: usize>
where
    Size<N>: ClusterSize,
{
    pub frame_index: i32,
    pub clusters_ys: Vec<u16>,
    pub clusters_xs: Vec<u16>,
    pub clusters_values: Vec<[i16; N]>,
}
