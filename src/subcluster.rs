use crate::cluster::{ClusterSize, FrameClusters, Size};

pub trait SubClusterSize {
    const SUBCLUSTER_SIDE: usize;
}

impl SubClusterSize for Size<4> {
    const SUBCLUSTER_SIDE: usize = 2;
}
impl SubClusterSize for Size<9> {
    const SUBCLUSTER_SIDE: usize = 3;
}
pub struct SubClusters<const S: usize>
where
    Size<S>: SubClusterSize,
{
    pub frame_index: i32,
    pub shift_xs: Vec<u16>,
    pub shift_ys: Vec<u16>,
    pub subclusters_values: Vec<[i16; S]>,
}

pub fn max_subcluster<const N: usize, const S: usize>(cluster: &[i16; N]) -> ([i16; S], u16, u16)
where
    Size<N>: ClusterSize,
    Size<S>: SubClusterSize,
{
    const {
        assert!(
            <Size<S> as SubClusterSize>::SUBCLUSTER_SIDE <= <Size<N> as ClusterSize>::CLUSTER_SIDE,
            "sub-cluster must fit in the cluster"
        )
    }
    let side = <Size<N> as ClusterSize>::CLUSTER_SIDE;
    let b = <Size<S> as SubClusterSize>::SUBCLUSTER_SIDE;

    let center = side / 2;
    // Top-left corners of the windows that still cover the centre pixel.
    let first = (center + 1).saturating_sub(b);
    let last = center.min(side - b);

    let window_sum = |row0: usize, col0: usize| -> i32 {
        (row0..row0 + b)
            .flat_map(|row| &cluster[row * side + col0..row * side + col0 + b])
            .map(|&v| i32::from(v))
            .sum()
    };

    let mut best = (first, first, window_sum(first, first));
    for row0 in first..=last {
        for col0 in first..=last {
            let sum = window_sum(row0, col0);
            if sum > best.2 {
                best = (row0, col0, sum);
            }
        }
    }
    let (row0, col0, _) = best;

    let values = std::array::from_fn(|i| cluster[(row0 + i / b) * side + col0 + i % b]);
    // `row0 >= center + 1 - b`, so the shift is never negative.
    let shift = |edge: usize| u16::try_from(edge + b - 1 - center).expect("shift fits in u16");
    (values, shift(col0), shift(row0))
}

impl<const N: usize> FrameClusters<N>
where
    Size<N>: ClusterSize,
{
    /// e.g. `frame.max_subclusters::<4>()` for 2x2
    pub fn max_subclusters<const S: usize>(&self) -> SubClusters<S>
    where
        Size<S>: SubClusterSize,
    {
        let count = self.clusters_values.len();
        let mut out = SubClusters {
            frame_index: self.frame_index,
            shift_xs: Vec::with_capacity(count),
            shift_ys: Vec::with_capacity(count),
            subclusters_values: Vec::with_capacity(count),
        };
        for cluster in &self.clusters_values {
            let (values, shift_x, shift_y) = max_subcluster::<N, S>(cluster);
            out.subclusters_values.push(values);
            out.shift_xs.push(shift_x);
            out.shift_ys.push(shift_y);
        }
        out
    }
}
