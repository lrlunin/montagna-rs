use crate::pedestal::FastPedestal;

macro_rules! cluster_valid_range {
    ($center:expr, $half:expr, $len:expr) => {{
        let (c, h, n) = ($center, $half, $len);
        ::core::cmp::max(0, c - h)..=::core::cmp::min(n - 1, c + h)
    }};
}

// struct Cluster<const length: usize> {
//     value: [u16; length],
// }
pub struct FrameClusters {
    pub frame_index: usize,
    pub clusters_ys: Vec<usize>,
    pub clusters_xs: Vec<usize>,
    pub clusters_values: Vec<[u16; 9]>,
}

pub struct ClusterFinder {
    pedestal: FastPedestal,
    n_sigma: f64,
    cluster_size: usize,
}

impl ClusterFinder {
    pub fn new(pedestal: FastPedestal, n_sigma: f64, cluster_size: usize) -> Self {
        Self { pedestal, n_sigma, cluster_size: 3 }
    }

    pub fn find_clusters(&self, frame: &ndarray::ArrayView2<u16>, frame_index: usize) -> FrameClusters {
        let cluster_half_size = self.cluster_size / 2;
        let mut clusters_ys = Vec::new();
        let mut clusters_xs = Vec::new();
        let mut clusters_values = Vec::new();
        let mean = self.pedestal.mean();
        let std = self.pedestal.std();

        let n_rows = frame.nrows();
        let n_cols = frame.ncols();

        for iy in 0..n_rows {
            for ix in 0..n_cols {
                let frame_value = frame[[iy, ix]];
                let mean_value = mean[[iy, ix]];
                let std_value = std[[iy, ix]];

                let cluster_center_value = frame_value as f64 - mean_value;

                if cluster_center_value < self.n_sigma * std_value {
                    continue;
                }

                let mut cluster_sum_value: f64 = 0.0;
                let mut cluster_max_value: f64 = f64::MIN;

                for cy in cluster_valid_range!(iy, cluster_half_size, n_rows) {
                    for cx in cluster_valid_range!(ix, cluster_half_size, n_cols) {
                        let subpixel_value = frame[[cy, cx]] as f64 - mean[[cy, cx]];
                        cluster_sum_value += subpixel_value;
                        cluster_max_value = f64::max(cluster_max_value, subpixel_value);
                    }
                }

                if cluster_max_value > self.n_sigma * std_value || cluster_sum_value > 3.0 * self.n_sigma * std_value {
                    if cluster_center_value == cluster_max_value {
                        let mut cluster = [0u16; 9];
                        clusters_ys.push(ix);
                        clusters_xs.push(iy);
                        for cy in cluster_valid_range!(iy, cluster_half_size, n_rows) {
                            for cx in cluster_valid_range!(ix, cluster_half_size, n_cols) {
                                let wy = (cy - iy + cluster_half_size) as usize;
                                let wx = (cx - ix + cluster_half_size) as usize;
                                cluster[wy * self.cluster_size + wx] = (frame[[cy, cx]] as f64 - mean[[cy, cx]]).round() as u16;
                            }
                        }
                        clusters_values.push(cluster);
                    }
                }
            }
        }
        FrameClusters { frame_index, clusters_ys, clusters_xs, clusters_values }
    }
}

pub struct ClusterFinderMT {
    cluster_finders: Vec<ClusterFinder>,
}

impl ClusterFinderMT {
    pub fn new(pedestal: FastPedestal, n_sigma: f64, cluster_size: usize, n_threads: usize) -> Self {
        let mut cluster_finders = Vec::new();
        for _ in 0..n_threads {
            cluster_finders.push(ClusterFinder::new(pedestal.clone(), n_sigma, cluster_size));
        }
        Self { cluster_finders }
    }

    pub fn find_clusters(&self, frames: &[ndarray::ArrayView2<u16>]) -> Vec<FrameClusters> {
        use rayon::prelude::*;
        frames
            .par_iter()
            .enumerate()
            .map(|(frame_index, frame)| {
                let thread_index = rayon::current_thread_index().unwrap_or(0);
                self.cluster_finders[thread_index].find_clusters(frame, frame_index)
            })
            .collect()
    }
} 