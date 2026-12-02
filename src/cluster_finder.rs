use crate::binary_dump::BinaryDump;
use crate::clusters::{ClusterShape, ClusterValueType, FrameClusters, SupportedClusterShape};
use crate::files::{ClusterWriteError, FrameClustersWritable};
use crate::frame::{FrameLike, PixelType};
use crate::pedestal::{FastPedestal, Pedestal};
use crossbeam_channel::{bounded, select, unbounded};
use num_traits::NumCast;
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;

use std::thread;

macro_rules! cluster_valid_range {
    ($center:expr, $half:expr, $len:expr) => {{
        let (c, h, n): (usize, usize, usize) = ($center, $half, $len);
        c.saturating_sub(h)..=::core::cmp::min(n - 1, c + h)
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
        frame: &impl FrameLike<Pixel = P>,
    ) -> FrameClusters<T, W, H, N> {
        let frame = frame.as_view();
        let data = &frame.data_view;
        let frame_index = frame.header_view.frame_number;
        let cluster_half_height = W / 2;
        let cluster_half_width = H / 2;
        let n_sigma = self.n_sigma;

        let mut clusters_ys = Vec::with_capacity(200);
        let mut clusters_xs = Vec::with_capacity(200);
        let mut clusters_values = Vec::with_capacity(200);
        self.pedestal.update_mean();
        let (pedestal_view, pedestal_data) = self.pedestal.split();
        let mean = pedestal_view.mean();
        let std = pedestal_view.std();

        let (n_rows, n_cols) = data.dim();
        assert_eq!(
            (n_rows, n_cols),
            mean.dim(),
            "frame shape does not match pedestal shape"
        );

        for iy in 0..n_rows {
            for ix in 0..n_cols {
                let frame_value = data[[iy, ix]];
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
                        let subpixel_value = Into::<f64>::into(data[[cy, cx]]) - mean[[cy, cx]];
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
                                    (Into::<f64>::into(data[[cy, cx]]) - mean[[cy, cx]]).round();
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
    pub fn new(pedestal: FastPedestal<P>, n_sigma: f64, n_threads: usize) -> Self {
        assert!(n_threads > 0, "ClusterFinderMT needs at least one thread");
        let cluster_finders = (0..n_threads)
            .map(|_| ClusterFinder::<P, T, W, H, N>::new(pedestal.clone(), n_sigma))
            .collect();
        Self { cluster_finders }
    }

    pub fn find_clusters<I>(
        &mut self,
        frames: I,
        frame_cluster_writer: &mut impl FrameClustersWritable<T, W, H, N>,
    ) -> Result<(), ClusterWriteError>
    where
        I: IntoIterator,
        I::Item: FrameLike<Pixel = P> + Send,
    {
        let n_threads = self.cluster_finders.len();

        thread::scope(|s| {
            // Bounded: each idle worker takes the next frame.
            let (frame_tx, frame_rx) = bounded::<I::Item>(2 * n_threads);
            // Unbounded: workers never wait for the writer.
            let (clusters_tx, clusters_rx) = unbounded::<FrameClusters<T, W, H, N>>();

            for finder in &mut self.cluster_finders {
                let frame_rx = frame_rx.clone();
                let clusters_tx = clusters_tx.clone();
                s.spawn(move || {
                    // Ends when `frame_tx` is dropped and the queue is empty.
                    for frame in frame_rx {
                        if clusters_tx.send(finder.find_clusters(&frame)).is_err() {
                            break; // main thread returned early (writer error)
                        }
                    }
                });
            }
            drop(frame_rx);
            drop(clusters_tx);

            let mut frames = frames.into_iter();
            let mut pending = frames.next();
            while let Some(frame) = pending.take() {
                select! {
                    send(frame_tx, frame) -> sent => {
                        if sent.is_err() {
                            break; // every worker exited (a panic); scope re-raises it
                        }
                        pending = frames.next();
                    }
                    recv(clusters_rx) -> clusters => {
                        let Ok(clusters) = clusters else { break };
                        frame_cluster_writer.write_clusters(&clusters)?;
                        pending = Some(frame);
                    }
                }
            }
            drop(frame_tx);

            for clusters in clusters_rx {
                frame_cluster_writer.write_clusters(&clusters)?;
            }
            Ok(())
        })
    }
}
