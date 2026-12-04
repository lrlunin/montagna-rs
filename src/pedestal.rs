use crate::binary_dump::BinaryDump;
use crate::frame::{FrameLike, PixelType};
use ndarray::{Array2, ArrayView2, Zip};
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;
pub trait Pedestal {
    fn mean(&self) -> ArrayView2<'_, f64>;
    fn mean_at(&self, row: usize, col: usize) -> f64;
    fn std(&self) -> ArrayView2<'_, f64>;
    fn std_at(&self, row: usize, col: usize) -> f64;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct PedestalMutable<P: PixelType> {
    inv_samples: f64,
    sum: Array2<i64>,
    sum2: Array2<i64>,
    #[serde(skip)]
    _phantom: PhantomData<P>,
}

impl<P: PixelType> PedestalMutable<P> {
    pub fn push_value(&mut self, row: usize, col: usize, value: P) {
        let inv = self.inv_samples;
        self.sum[[row, col]] +=
            Into::<i64>::into(value) - (self.sum[[row, col]] as f64 * inv).round() as i64;
        self.sum2[[row, col]] += Into::<i64>::into(value) * Into::<i64>::into(value)
            - (self.sum2[[row, col]] as f64 * inv).round() as i64;
    }

    fn accumulate(&mut self, frame: &impl FrameLike<Pixel = P>) {
        let view = frame.as_view();
        Zip::from(&mut self.sum)
            .and(&mut self.sum2)
            .and(&view.data_view)
            .for_each(|sum, sum2, &value| {
                let v: i64 = value.into();
                *sum += v;
                *sum2 += v * v;
            });
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PedestalView {
    mean: Array2<f64>,
    std: Array2<f64>,
}

impl Pedestal for PedestalView {
    fn mean(&self) -> ArrayView2<'_, f64> {
        self.mean.view()
    }

    fn mean_at(&self, row: usize, col: usize) -> f64 {
        self.mean[[row, col]]
    }

    fn std(&self) -> ArrayView2<'_, f64> {
        self.std.view()
    }

    fn std_at(&self, row: usize, col: usize) -> f64 {
        self.std[[row, col]]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct FastPedestal<P: PixelType> {
    pedestal_mutable: PedestalMutable<P>,
    /// Cached mean: read far more often than written (e.g. by a cluster finder).
    pub pedestal_view: PedestalView,
}

impl<P: PixelType> FastPedestal<P> {
    pub fn new(rows: usize, cols: usize, n_samples: u32) -> Self {
        assert!(
            rows > 0 && cols > 0 && n_samples > 0,
            "Rows, cols, and samples must be positive"
        );
        Self {
            pedestal_mutable: PedestalMutable::<P> {
                inv_samples: 1.0 / f64::from(n_samples),
                sum: Array2::default((rows, cols)),
                sum2: Array2::default((rows, cols)),
                _phantom: PhantomData::<P>,
            },
            pedestal_view: PedestalView {
                mean: Array2::default((rows, cols)),
                std: Array2::default((rows, cols)),
            },
        }
    }

    pub fn from_frames<F, I>(frames: I) -> Self
    where
        F: FrameLike<Pixel = P>,
        I: IntoIterator<Item = F>,
    {
        let mut frames = frames.into_iter();
        let first_frame = frames.next().expect("No frames provided");
        let (rows, cols) = first_frame.as_view().data_view.dim();

        // unable to know number of frames in advance for the iterator, inv_samples is not used
        // till the update_...() calls
        let mut pedestal = Self::new(rows, cols, 1);
        pedestal.pedestal_mutable.accumulate(&first_frame);
        let mut samples = 1;
        for frame in frames {
            pedestal.pedestal_mutable.accumulate(&frame);
            samples += 1;
        }

        pedestal.pedestal_mutable.inv_samples = 1.0 / (samples as f64);
        pedestal.update_mean();
        pedestal.update_std();
        pedestal
    }

    /// Number of samples the running average spans.
    pub fn n_samples(&self) -> u32 {
        (1.0 / self.pedestal_mutable.inv_samples).round() as u32
    }

    pub fn split(&mut self) -> (&PedestalView, &mut PedestalMutable<P>) {
        (&self.pedestal_view, &mut self.pedestal_mutable)
    }

    pub fn update_mean(&mut self) {
        Zip::from(&mut self.pedestal_view.mean)
            .and(&self.pedestal_mutable.sum)
            .for_each(|mean, &sum| *mean = sum as f64 * self.pedestal_mutable.inv_samples);
    }

    pub fn update_std(&mut self) {
        Zip::from(&mut self.pedestal_view.std)
            .and(&self.pedestal_mutable.sum)
            .and(&self.pedestal_mutable.sum2)
            .for_each(|std, &sum, &sum2| {
                let mean = sum as f64 * self.pedestal_mutable.inv_samples;
                let variance = sum2 as f64 * self.pedestal_mutable.inv_samples - mean * mean;
                *std = variance.sqrt();
            });
    }
}
impl<P: PixelType> BinaryDump for FastPedestal<P> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{FrameHeader, FrameOwned, FrameView};

    use ndarray::{Array2, Array3};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, Normal};
    use zerocopy::FromZeros;

    const ROWS: usize = 400;
    const COLS: usize = 400;
    const SAMPLES: usize = 1000;
    const MEAN: f64 = 5400.0;
    const STD: f64 = 30.0;

    /// Builds a `n_frames x rows x cols` stack of Gaussian frames (seeded, so deterministic).
    fn gaussian_stack(n_frames: usize, rows: usize, cols: usize) -> Array3<u16> {
        let mut rng = StdRng::seed_from_u64(42);
        let normal = Normal::new(MEAN, STD).unwrap();
        Array3::from_shape_simple_fn((n_frames, rows, cols), || {
            normal
                .sample(&mut rng)
                .round()
                .clamp(0.0, f64::from(u16::MAX)) as u16
        })
    }

    fn gaussian_frames() -> Array3<u16> {
        gaussian_stack(SAMPLES, ROWS, COLS)
    }

    /// Wraps each 2D slice of the stack in a `FrameView` sharing one dummy header.
    fn frame_views<'a>(
        header: &'a FrameHeader,
        stack: &'a Array3<u16>,
    ) -> impl Iterator<Item = FrameView<'a, u16>> {
        stack.outer_iter().map(move |data_view| FrameView {
            header_view: header,
            data_view,
        })
    }

    fn owned_frame(data: Array2<u16>) -> FrameOwned<u16> {
        FrameOwned {
            header_owned: FrameHeader::new_zeroed(),
            data_owned: data,
        }
    }

    #[test]
    #[should_panic(expected = "must be positive")]
    fn new_rejects_zero_rows() {
        let _ = FastPedestal::<u16>::new(0, COLS, SAMPLES as u32);
    }

    #[test]
    #[should_panic(expected = "must be positive")]
    fn new_rejects_zero_cols() {
        let _ = FastPedestal::<u16>::new(ROWS, 0, SAMPLES as u32);
    }

    #[test]
    #[should_panic(expected = "must be positive")]
    fn new_rejects_zero_samples() {
        let _ = FastPedestal::<u16>::new(ROWS, COLS, 0);
    }

    #[test]
    fn new_creates_zeroed_pedestal() {
        let pedestal = FastPedestal::<u16>::new(ROWS, COLS, SAMPLES as u32);
        assert_eq!(pedestal.pedestal_view.mean().dim(), (ROWS, COLS));
        assert_eq!(pedestal.pedestal_view.std().dim(), (ROWS, COLS));
        assert!(pedestal.pedestal_view.mean().iter().all(|&m| m == 0.0));
        assert!(pedestal.pedestal_view.std().iter().all(|&s| s == 0.0));
    }

    #[test]
    #[should_panic(expected = "No frames provided")]
    fn from_frames_rejects_empty_input() {
        let _ = FastPedestal::<u16>::from_frames(Vec::<FrameOwned<u16>>::new());
    }

    #[test]
    fn from_frames_takes_shape_from_frames() {
        let frames = vec![owned_frame(Array2::from_elem((3, 7), 10u16))];
        let pedestal = FastPedestal::<u16>::from_frames(frames);
        assert_eq!(pedestal.pedestal_view.mean().dim(), (3, 7));
        assert!(pedestal.pedestal_view.mean().iter().all(|&m| m == 10.0));
        assert!(pedestal.pedestal_view.std().iter().all(|&s| s == 0.0));
    }

    #[test]
    fn from_frames_recovers_gaussian_mean_and_std() {
        let frames = gaussian_frames();
        let header = FrameHeader::new_zeroed();
        let pedestal = FastPedestal::<u16>::from_frames(frame_views(&header, &frames));

        assert_eq!(pedestal.pedestal_view.mean().dim(), (ROWS, COLS));

        // Per pixel: standard error of the mean is STD/sqrt(N) ~ 0.95,
        // of the std is STD/sqrt(2N) ~ 0.67. Allow ~6 sigma over 160k pixels.
        let mean_tol = 6.0 * STD / (SAMPLES as f64).sqrt();
        let std_tol = 6.0 * STD / (2.0 * SAMPLES as f64).sqrt();
        for ((r, c), &m) in pedestal.pedestal_view.mean().indexed_iter() {
            assert!((m - MEAN).abs() < mean_tol, "mean[{r},{c}] = {m}");
        }
        for ((r, c), &s) in pedestal.pedestal_view.std().indexed_iter() {
            assert!((s - STD).abs() < std_tol, "std[{r},{c}] = {s}");
        }

        // Averaged over all pixels the estimates should be very tight.
        let n_pixels = (ROWS * COLS) as f64;
        let avg_mean = pedestal.pedestal_view.mean().sum() / n_pixels;
        let avg_std = pedestal.pedestal_view.std().sum() / n_pixels;
        assert!((avg_mean - MEAN).abs() < 0.1, "average mean = {avg_mean}");
        assert!((avg_std - STD).abs() < 0.1, "average std = {avg_std}");
    }

    #[test]
    fn from_frames_matches_exact_statistics_per_pixel() {
        let frames = gaussian_frames();
        let header = FrameHeader::new_zeroed();
        let pedestal = FastPedestal::<u16>::from_frames(frame_views(&header, &frames));

        // Compare against a straightforward two-pass computation on a few pixels.
        for &(r, c) in &[(0, 0), (123, 321), (ROWS - 1, COLS - 1)] {
            let column: Vec<f64> = frames
                .slice(ndarray::s![.., r, c])
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let n = column.len() as f64;
            let mean = column.iter().sum::<f64>() / n;
            let var = column.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;

            assert!((pedestal.pedestal_view.mean_at(r, c) - mean).abs() < 1e-9);
            assert!((pedestal.pedestal_view.std_at(r, c) - var.sqrt()).abs() < 1e-6);
        }
    }

    #[test]
    fn views_owned_frames_and_refs_give_identical_pedestals() {
        let stack = gaussian_stack(50, 32, 32);
        let header = FrameHeader::new_zeroed();
        let owned: Vec<FrameOwned<u16>> = stack
            .outer_iter()
            .map(|d| owned_frame(d.to_owned()))
            .collect();

        let from_views = FastPedestal::<u16>::from_frames(frame_views(&header, &stack));
        let from_refs = FastPedestal::<u16>::from_frames(&owned);
        let from_owned = FastPedestal::<u16>::from_frames(owned);

        for other in [&from_refs, &from_owned] {
            assert_eq!(from_views.pedestal_view.mean(), other.pedestal_view.mean());
            assert_eq!(from_views.pedestal_view.std(), other.pedestal_view.std());
        }
    }
}
