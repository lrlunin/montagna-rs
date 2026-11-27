use crate::defs::FrameClusters;
use crate::legacy_cluster_file::LegacyClusterFile;
use crate::pedestal::{self, FastPedestal};

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;

macro_rules! cluster_valid_range {
    ($center:expr, $half:expr, $len:expr) => {{
        let (c, h, n) = ($center, $half, $len);
        ::core::cmp::max(0, c - h)..=::core::cmp::min(n - 1, c + h)
    }};
}
pub struct ClusterFinder {
    pedestal: FastPedestal,
    n_sigma: f64,
    cluster_size: usize,
}

impl ClusterFinder {
    pub fn new(pedestal: FastPedestal, n_sigma: f64, cluster_size: usize) -> Self {
        Self {
            pedestal,
            n_sigma,
            cluster_size: 3,
        }
    }

    pub fn find_clusters(
        &mut self,
        frame: &ndarray::ArrayView2<u16>,
        frame_index: usize,
    ) -> FrameClusters {
        let cluster_half_size = self.cluster_size / 2;
        let mut clusters_ys = Vec::new();
        let mut clusters_xs = Vec::new();
        let mut clusters_values = Vec::new();
        self.pedestal.update_mean();
        let (pedestal_view, pedestal_data) = self.pedestal.split();
        let mean = pedestal_view.mean();
        let std = pedestal_view.std();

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

                if cluster_max_value > self.n_sigma * std_value
                    || cluster_sum_value > 3.0 * self.n_sigma * std_value
                {
                    if cluster_center_value == cluster_max_value {
                        let mut cluster = [0i16; 9];
                        clusters_ys.push(ix);
                        clusters_xs.push(iy);
                        for cy in cluster_valid_range!(iy, cluster_half_size, n_rows) {
                            for cx in cluster_valid_range!(ix, cluster_half_size, n_cols) {
                                let wy = (cy - iy + cluster_half_size) as usize;
                                let wx = (cx - ix + cluster_half_size) as usize;
                                cluster[wy * self.cluster_size + wx] =
                                    (frame[[cy, cx]] as f64 - mean[[cy, cx]]).round() as i16;
                            }
                        }
                        clusters_values.push(cluster);
                    }
                } else {
                    pedestal_data.push_value(iy, ix, frame_value);
                }
            }
        }
        FrameClusters {
            frame_index: frame_index as i32,
            clusters_ys,
            clusters_xs,
            clusters_values,
        }
    }
}

pub trait Sink {
    fn write_clusters(&mut self, frame_clusters: FrameClusters) -> Result<(), std::io::Error>;
}

impl Sink for Vec<FrameClusters> {
    fn write_clusters(&mut self, frame_clusters: FrameClusters) -> Result<(), std::io::Error> {
        self.push(frame_clusters);
        Ok(())
    }
}

impl Sink for LegacyClusterFile {
    fn write_clusters(&mut self, frame_clusters: FrameClusters) -> Result<(), std::io::Error> {
        self.write_clusters(&frame_clusters)
    }
}

pub struct ClusterFinderMT {
    cluster_finders: Vec<ClusterFinder>,
}

impl ClusterFinderMT {
    pub fn new(
        pedestal: FastPedestal,
        n_sigma: f64,
        cluster_size: usize,
        n_threads: usize,
    ) -> Self {
        let mut cluster_finders = Vec::new();
        for _ in 0..n_threads {
            cluster_finders.push(ClusterFinder::new(pedestal.clone(), n_sigma, cluster_size));
        }
        Self { cluster_finders }
    }

    pub fn find_clusters(
        &mut self,
        frames: &[ndarray::ArrayView2<u16>],
        sink: &mut impl Sink,
    ) -> Result<(), std::io::Error> {
        let next = AtomicUsize::new(0);

        thread::scope(|s| {
            let (tx, rx) = mpsc::channel::<FrameClusters>();

            for finder in &mut self.cluster_finders {
                let tx = tx.clone();
                let next = &next;
                s.spawn(move || {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= frames.len() {
                            break;
                        }
                        let clusters = finder.find_clusters(&frames[i], i);
                        // Receiver gone => the sink failed; stop early.
                        if tx.send(clusters).is_err() {
                            break;
                        }
                    }
                });
            }
            // Drop the original sender so `rx` ends once all workers finish.
            drop(tx);

            for clusters in rx {
                sink.write_clusters(clusters)?;
            }
            Ok(())
        })
    }
}
