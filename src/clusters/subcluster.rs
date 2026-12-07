use super::cluster::{ClusterShape, ClusterValueType, FrameClusters, SupportedClusterShape};

pub struct SubClusterShape<const H: usize, const W: usize, const N: usize>;

pub trait SupportedSubClusterShape {
    const H: usize;
    const W: usize;
    const N: usize;
}

macro_rules! support_sub_cluster_shape {
    ($h:literal x $w:literal => $n:literal) => {
        impl SupportedSubClusterShape for SubClusterShape<$h, $w, $n> {
            const H: usize = $h;
            const W: usize = $w;
            const N: usize = $n;
        }
        const _: () = assert!($h * $w == $n, "N must equal H * W");
    };
}

support_sub_cluster_shape!(2 x 2 => 4);

#[derive(Debug, Clone, Default)]
pub struct SubClusters<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
where
    SubClusterShape<H, W, N>: SupportedSubClusterShape,
{
    pub frame_index: i32,
    pub shift_xs: Vec<u16>,
    pub shift_ys: Vec<u16>,
    pub subclusters_values: Vec<[T; N]>,
}

pub fn max_subcluster<
    T: ClusterValueType,
    const HC: usize,
    const WC: usize,
    const NC: usize,
    const HS: usize,
    const WS: usize,
    const NS: usize,
>(
    cluster: &[T; NC],
) -> ([T; NS], u16, u16)
where
    ClusterShape<HC, WC, NC>: SupportedClusterShape,
    SubClusterShape<HS, WS, NS>: SupportedSubClusterShape,
{
    const { assert!(WS < WC && HS < HC, "sub-cluster must fit in the cluster") }
    let side = WC;
    let b = WS;

    let center = side / 2;
    // Top-left corners of the windows that still cover the centre pixel.
    let first = (center + 1).saturating_sub(b);
    let last = center.min(side - b);

    let window_sum = |row0: usize, col0: usize| -> T {
        (row0..row0 + b)
            .flat_map(|row| &cluster[row * side + col0..row * side + col0 + b])
            .fold(T::default(), |acc, &x| acc + x)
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

impl<T: ClusterValueType, const HC: usize, const WC: usize, const NC: usize>
    FrameClusters<T, HC, WC, NC>
where
    ClusterShape<HC, WC, NC>: SupportedClusterShape,
{
    /// e.g. `frame.max_subclusters::<4>()` for 2x2
    pub fn max_subclusters<const HS: usize, const WS: usize, const NS: usize>(
        &self,
    ) -> SubClusters<T, HS, WS, NS>
    where
        SubClusterShape<HS, WS, NS>: SupportedSubClusterShape,
    {
        let count = self.clusters_values.len();
        let mut out = SubClusters {
            frame_index: self.frame_index,
            shift_xs: Vec::with_capacity(count),
            shift_ys: Vec::with_capacity(count),
            subclusters_values: Vec::with_capacity(count),
        };
        for cluster in &self.clusters_values {
            let (values, shift_x, shift_y) = max_subcluster::<T, HC, WC, NC, HS, WS, NS>(cluster);
            out.subclusters_values.push(values);
            out.shift_xs.push(shift_x);
            out.shift_ys.push(shift_y);
        }
        out
    }
}
