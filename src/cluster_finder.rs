use crate::binary_dump::BinaryDump;
use crate::clusters::{ClusterShape, ClusterValueType, FrameClusters, SupportedClusterShape};
use crate::files::{ClusterWriteError, FrameClustersWritable};
use crate::frame::PixelType;
use crate::pedestal::{FastPedestal, Pedestal};
use num_traits::{NumCast, PrimInt, Signed};
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;

macro_rules! cluster_valid_range {
    ($center:expr, $half:expr, $len:expr) => {{
        let (c, h, n) = ($center, $half, $len);
        ::core::cmp::max(0, c - h)..=::core::cmp::min(n - 1, c + h)
    }};
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct ClusterFinder<
    P: PixelType,
    T: ClusterValueType,
    const W: usize,
    const H: usize,
    const N: usize,
> where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    pedestal: FastPedestal<P>,
    n_sigma: f64,
    #[serde(skip)]
    _phantom: PhantomData<T>,
}

impl<P: PixelType, T: ClusterValueType, const W: usize, const H: usize, const N: usize>
    ClusterFinder<P, T, W, H, N>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    pub fn new(pedestal: FastPedestal<P>, n_sigma: f64) -> Self {
        Self {
            pedestal,
            n_sigma,
            _phantom: PhantomData::<T>,
        }
    }

    pub fn find_clusters(
        &mut self,
        frame: &ndarray::ArrayView2<P>,
        frame_index: usize,
    ) -> FrameClusters<T, W, H, N> {
        let cluster_half_height = W / 2;
        let cluster_half_width = H / 2;

        let mut clusters_ys = Vec::with_capacity(200);
        let mut clusters_xs = Vec::with_capacity(200);
        let mut clusters_values = Vec::with_capacity(200);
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

                let cluster_center_value = Into::<f64>::into(frame_value) - mean_value;

                if cluster_center_value < self.n_sigma * std_value {
                    continue;
                }

                let mut cluster_sum_value: f64 = 0.0;
                let mut cluster_max_value: f64 = f64::MIN;

                for cy in cluster_valid_range!(iy, cluster_half_height as usize, n_rows) {
                    for cx in cluster_valid_range!(ix, cluster_half_width as usize, n_cols) {
                        let subpixel_value = Into::<f64>::into(frame[[cy, cx]]) - mean[[cy, cx]];
                        cluster_sum_value += subpixel_value;
                        cluster_max_value = f64::max(cluster_max_value, subpixel_value);
                    }
                }

                if cluster_max_value > self.n_sigma * std_value
                    || cluster_sum_value > 3.0 * self.n_sigma * std_value
                {
                    if cluster_center_value == cluster_max_value {
                        let mut cluster = [T::default(); N];
                        clusters_ys.push(ix as u16);
                        clusters_xs.push(iy as u16);
                        for cy in cluster_valid_range!(iy, cluster_half_height as usize, n_rows) {
                            for cx in cluster_valid_range!(ix, cluster_half_width as usize, n_cols)
                            {
                                let wy = (cy - iy + cluster_half_width as usize) as usize;
                                let wx = (cx - ix + cluster_half_width as usize) as usize;
                                let v =
                                    (Into::<f64>::into(frame[[cy, cx]]) - mean[[cy, cx]]).round();
                                cluster[wy * W + wx] =
                                    <T as NumCast>::from(v).expect("cluster value fits in T");
                            }
                        }
                        clusters_values.push(cluster);
                    }
                } else {
                    pedestal_data.push_value(iy, ix, frame_value);
                }
            }
        }
        FrameClusters::<T, W, H, N> {
            frame_index: frame_index as i32,
            clusters_ys,
            clusters_xs,
            clusters_values,
        }
    }
}

impl<P: PixelType, T: ClusterValueType, const W: usize, const H: usize, const N: usize> BinaryDump
    for ClusterFinder<P, T, W, H, N>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct ClusterFinderMT<
    P: PixelType,
    T: ClusterValueType,
    const W: usize,
    const H: usize,
    const N: usize,
> where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    cluster_finders: Vec<ClusterFinder<P, T, W, H, N>>,
}

impl<P: PixelType, T: ClusterValueType, const W: usize, const H: usize, const N: usize>
    ClusterFinderMT<P, T, W, H, N>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    pub fn new(
        pedestal: FastPedestal<P>,
        n_sigma: f64,
        cluster_size: usize,
        n_threads: usize,
    ) -> Self {
        let mut cluster_finders = Vec::new();
        for _ in 0..n_threads {
            cluster_finders.push(ClusterFinder::<P, T, W, H, N>::new(
                pedestal.clone(),
                n_sigma,
            ));
        }
        Self { cluster_finders }
    }

    pub fn find_clusters(
        &mut self,
        frames: &[ndarray::ArrayView2<P>],
        frame_cluster_writer: &mut impl FrameClustersWritable<T, W, H, N>,
    ) -> Result<(), ClusterWriteError> {
        let next = AtomicUsize::new(0);

        thread::scope(|s| {
            let (tx, rx) = mpsc::channel::<FrameClusters<T, W, H, N>>();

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
                frame_cluster_writer.write_clusters(&clusters)?;
            }
            Ok(())
        })
    }
}
