use crate::binary_dump::BinaryDump;
use crate::clusters::{ClusterShape, ClusterValueType, FrameClusters, SupportedClusterShape};
use crate::files::{ClusterWriteError, FrameClustersSink};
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
struct SingleClusterFinder<
    P: PixelType,
    T: ClusterValueType,
    const H: usize,
    const W: usize,
    const N: usize,
> where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    pedestal: FastPedestal<P>,
    n_sigma: f64,
    #[serde(skip)]
    _phantom: PhantomData<T>,
}

impl<P: PixelType, T: ClusterValueType, const H: usize, const W: usize, const N: usize>
    SingleClusterFinder<P, T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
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
    ) -> FrameClusters<T, H, W, N> {
        let frame = frame.as_view();
        let data = &frame.data_view;
        let frame_index = frame.header_view.frame_number;
        let cluster_half_height = H / 2;
        let cluster_half_width = W / 2;
        let cluster_rms_factor = f64::sqrt(N as f64);

        let mut clusters_ys = Vec::with_capacity(3000);
        let mut clusters_xs = Vec::with_capacity(3000);
        let mut clusters_values = Vec::with_capacity(3000);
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

                for cy in cluster_valid_range!(iy, cluster_half_height, n_rows) {
                    for cx in cluster_valid_range!(ix, cluster_half_width, n_cols) {
                        let subpixel_value = Into::<f64>::into(data[[cy, cx]]) - mean[[cy, cx]];
                        cluster_sum_value += subpixel_value;
                        cluster_max_value = f64::max(cluster_max_value, subpixel_value);
                    }
                }

                if cluster_max_value > self.n_sigma * std_value
                    || cluster_sum_value > self.n_sigma * cluster_rms_factor * std_value
                {
                    if cluster_center_value == cluster_max_value {
                        let mut cluster = [T::default(); N];
                        clusters_ys.push(iy as u16);
                        clusters_xs.push(ix as u16);
                        for cy in cluster_valid_range!(iy, cluster_half_height, n_rows) {
                            for cx in cluster_valid_range!(ix, cluster_half_width, n_cols) {
                                // Position inside the H x W window, stored row-major.
                                let wy = cy + cluster_half_height - iy;
                                let wx = cx + cluster_half_width - ix;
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
        FrameClusters::<T, H, W, N> {
            frame_index: frame_index as i32,
            clusters_ys,
            clusters_xs,
            clusters_values,
        }
    }
}

impl<P: PixelType, T: ClusterValueType, const H: usize, const W: usize, const N: usize> BinaryDump
    for SingleClusterFinder<P, T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct ClusterFinder<
    P: PixelType,
    T: ClusterValueType,
    const H: usize,
    const W: usize,
    const N: usize,
> where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    cluster_finders: Vec<SingleClusterFinder<P, T, H, W, N>>,
}

impl<P: PixelType, T: ClusterValueType, const H: usize, const W: usize, const N: usize>
    ClusterFinder<P, T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    pub fn new(pedestal: FastPedestal<P>, n_sigma: f64, n_threads: usize) -> Self {
        assert!(n_threads > 0, "ClusterFinderMT needs at least one thread");
        let cluster_finders = (0..n_threads)
            .map(|_| SingleClusterFinder::<P, T, H, W, N>::new(pedestal.clone(), n_sigma))
            .collect();
        Self { cluster_finders }
    }

    /// `(n_rows, n_cols)` of the frames this finder expects: the pedestal's shape.
    pub fn frame_shape(&self) -> (usize, usize) {
        self.cluster_finders[0].pedestal.pedestal_view.mean().dim()
    }

    /// Finds the clusters in every frame of `frames` and writes them to
    /// `frame_cluster_writer`, in the order the frames are done (not
    /// necessarily frame order).
    ///
    /// `frames` is anything iterable over frames: `source.frames()` of a
    /// `FrameSource`, a slice or `Vec` of `FrameOwned`/`FrameView`, or an
    /// adapted iterator such as `source.frames().skip(100).take(1000)`.
    pub fn find_clusters<I>(
        &mut self,
        frames: I,
        frame_cluster_writer: &mut impl FrameClustersSink<T, H, W, N>,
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
            let (clusters_tx, clusters_rx) = unbounded::<FrameClusters<T, H, W, N>>();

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
impl<P: PixelType, T: ClusterValueType, const H: usize, const W: usize, const N: usize> BinaryDump
    for ClusterFinder<P, T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{FrameHeader, FrameOwned};
    use ndarray::Array2;
    use zerocopy::FromZeros;

    const SIZE: usize = 20;
    const CENTER: usize = 10;
    const PEAK: i32 = 500;

    fn frame(data: Array2<u16>) -> FrameOwned<u16> {
        FrameOwned {
            header_owned: FrameHeader::new_zeroed(),
            data_owned: data,
        }
    }

    /// Signal above the pedestal at offset `(dy, dx)` from the centre:
    /// distinct for every pixel of a 5x5 window, highest at the centre.
    fn signal(dy: isize, dx: isize) -> i32 {
        if (dy, dx) == (0, 0) {
            PEAK
        } else {
            (10 * (dy + 2) + (dx + 2) + 1) as i32
        }
    }

    /// Every value of the cluster at the centre must sit at its
    /// `(row, col)` offset in the row-major `H x W` window.
    fn check_layout<const H: usize, const W: usize, const N: usize>()
    where
        ClusterShape<H, W, N>: SupportedClusterShape,
    {
        // Mean 101, std 1 everywhere.
        let dark = [100u16, 102].map(|v| frame(Array2::from_elem((SIZE, SIZE), v)));
        let pedestal = FastPedestal::<u16>::from_frames(&dark);

        let mut data = Array2::from_elem((SIZE, SIZE), 101u16);
        for dy in -2..=2isize {
            for dx in -2..=2isize {
                let (y, x) = (CENTER as isize + dy, CENTER as isize + dx);
                data[[y as usize, x as usize]] = (101 + signal(dy, dx)) as u16;
            }
        }

        let mut finder = SingleClusterFinder::<u16, i32, H, W, N>::new(pedestal, 5.0);
        let clusters = finder.find_clusters(&frame(data));
        let index = (0..clusters.clusters_values.len())
            .find(|&i| {
                (clusters.clusters_ys[i], clusters.clusters_xs[i]) == (CENTER as u16, CENTER as u16)
            })
            .expect("a cluster at the centre");

        let values = clusters.clusters_values[index];
        for wy in 0..H {
            for wx in 0..W {
                let (dy, dx) = (
                    wy as isize - (H / 2) as isize,
                    wx as isize - (W / 2) as isize,
                );
                assert_eq!(
                    values[wy * W + wx],
                    signal(dy, dx),
                    "{H}x{W} cluster, row {wy}, col {wx}"
                );
            }
        }
    }

    #[test]
    fn finds_one_cluster_per_frame_from_a_frame_source() {
        use crate::files::{FrameSource, MemoryClusterSink, RawFramesGenerator};
        use ndarray::Array3;
        use zerocopy::FromZeros;

        let dark = [100u16, 102].map(|v| frame(Array2::from_elem((SIZE, SIZE), v)));
        let pedestal = FastPedestal::<u16>::from_frames(&dark);
        let mut data = Array3::from_elem((12, SIZE, SIZE), 101u16);
        for (i, mut frame) in data.outer_iter_mut().enumerate() {
            frame[[i + 2, CENTER]] += 500;
        }
        let headers = (100..112)
            .map(|frame_number| FrameHeader {
                frame_number,
                ..FrameHeader::new_zeroed()
            })
            .collect();
        let frames = RawFramesGenerator::with_headers(data.view(), headers).unwrap();

        let mut sink = MemoryClusterSink::<i32, 3, 3, 9>::new();
        ClusterFinder::<u16, i32, 3, 3, 9>::new(pedestal, 5.0, 4)
            .find_clusters(frames.frames(), &mut sink)
            .unwrap();

        let mut found: Vec<_> = sink
            .clusters()
            .iter()
            .map(|c| (c.frame_index, c.clusters_ys.clone(), c.clusters_xs.clone()))
            .collect();
        found.sort();
        let expected: Vec<_> = (0..12)
            .map(|i| (100 + i, vec![i as u16 + 2], vec![CENTER as u16]))
            .collect();
        assert_eq!(found, expected);
    }

    /// Frame numbers of the frames clustered from `frames`, sorted; each
    /// frame of `twelve_frames` has one cluster at row `i + 2`.
    fn clustered_frame_numbers<F: FrameLike<Pixel = u16> + Send>(
        frames: impl IntoIterator<Item = F>,
    ) -> Vec<i32> {
        use crate::files::MemoryClusterSink;

        let dark = [100u16, 102].map(|v| frame(Array2::from_elem((SIZE, SIZE), v)));
        let pedestal = FastPedestal::<u16>::from_frames(&dark);
        let mut sink = MemoryClusterSink::<i32, 3, 3, 9>::new();
        ClusterFinder::<u16, i32, 3, 3, 9>::new(pedestal, 5.0, 4)
            .find_clusters(frames, &mut sink)
            .unwrap();
        let mut numbers: Vec<i32> = sink
            .clusters()
            .iter()
            .inspect(|c| assert_eq!(c.clusters_ys, [c.frame_index as u16 - 98]))
            .map(|c| c.frame_index)
            .collect();
        numbers.sort();
        numbers
    }

    /// Frames numbered 100..112, frame `i` with a hit at row `i + 2`.
    fn twelve_frames() -> Vec<FrameOwned<u16>> {
        (0..12)
            .map(|i| {
                let mut data = Array2::from_elem((SIZE, SIZE), 101u16);
                data[[i + 2, CENTER]] += 500;
                let mut f = frame(data);
                f.header_owned.frame_number = 100 + i as u64;
                f
            })
            .collect()
    }

    #[test]
    fn finds_clusters_in_owned_frames_and_adapted_iterators() {
        let frames = twelve_frames();
        assert_eq!(
            clustered_frame_numbers(&frames),
            (100..112).collect::<Vec<_>>()
        );
        assert_eq!(
            clustered_frame_numbers(frames.iter().skip(2).step_by(3)),
            [102, 105, 108, 111]
        );
        assert_eq!(
            clustered_frame_numbers(frames[..2].iter().chain(&frames[10..])),
            [100, 101, 110, 111]
        );
        assert_eq!(
            clustered_frame_numbers(frames.into_iter().take(3)),
            [100, 101, 102]
        );
    }

    #[test]
    fn cluster_layout_3x3() {
        check_layout::<3, 3, 9>();
    }

    #[test]
    fn cluster_layout_3x5() {
        check_layout::<3, 5, 15>();
    }

    #[test]
    fn cluster_layout_5x3() {
        check_layout::<5, 3, 15>();
    }

    #[test]
    fn cluster_layout_5x5() {
        check_layout::<5, 5, 25>();
    }
}
