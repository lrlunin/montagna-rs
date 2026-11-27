use std::error::Error;
use std::fmt;

use ndarray::{Array2, ArrayView2, ArrayView3, Zip};

use crate::pedestal;

/// Common interface of pedestal estimators.
pub trait Pedestal {
    /// Per-pixel mean.
    fn mean(&self) -> ArrayView2<'_, f64>;
    /// Per-pixel population standard deviation.
    fn std(&self) -> Array2<f64>;
    /// Updates a single pixel with a new value.
    fn push_value(&mut self, row: usize, col: usize, value: u16);
}

#[derive(Debug, Clone)]
pub struct PedestalMutable {
    inv_samples: f64,
    sum: Array2<i64>,
    sum2: Array2<i64>,
}

impl PedestalMutable {
    pub fn push_value(&mut self, row: usize, col: usize, value: u16) {
        let inv = self.inv_samples;
        self.sum[[row, col]] += value as i64 - (self.sum[[row, col]] as f64 * inv).round() as i64;
        self.sum2[[row, col]] += i64::from(value) * i64::from(value)
            - (self.sum2[[row, col]] as f64 * inv).round() as i64;
    }
}

#[derive(Debug, Clone)]
pub struct PedestalView {
    mean: Array2<f64>,
    std: Array2<f64>,
}

impl PedestalView {
    pub fn mean(&self) -> ArrayView2<'_, f64> {
        self.mean.view()
    }

    #[inline]
    pub fn mean_at(&self, row: usize, col: usize) -> f64 {
        self.mean[[row, col]]
    }

    pub fn std(&self) -> ArrayView2<'_, f64> {
        self.std.view()
    }

    #[inline]
    pub fn std_at(&self, row: usize, col: usize) -> f64 {
        self.std[[row, col]]
    }
}

#[derive(Debug, Clone)]
pub struct FastPedestal {
    pedestal_mutable: PedestalMutable,
    /// Cached mean: read far more often than written (e.g. by a cluster finder).
    pedestal_view: PedestalView,
}

impl FastPedestal {
    /// Creates an empty pedestal that becomes ready after `n_samples` init frames.
    ///
    /// # Errors
    ///
    pub fn from_frames(pedestal_frames: &[ArrayView2<u16>]) -> Self {
        let samples = pedestal_frames.len();

        let mut pedestal = Self::new(400, 400, samples as u32).unwrap();
        for frame in pedestal_frames {
            Zip::from(&mut pedestal.pedestal_mutable.sum)
                .and(&mut pedestal.pedestal_mutable.sum2)
                .and(frame)
                .for_each(|sum, sum2, &frame| {
                    *sum += frame as i64;
                    *sum2 += i64::from(frame) * i64::from(frame);
                });
        }
        pedestal.update_mean();
        pedestal.update_std();
        pedestal
    }

    pub fn new(rows: usize, cols: usize, n_samples: u32) -> Result<Self, ()> {
        if rows == 0 || cols == 0 || n_samples == 0 {
            return Err(());
        }
        Ok(Self {
            pedestal_mutable: PedestalMutable {
                inv_samples: 1.0 / f64::from(n_samples),
                sum: Array2::default((rows, cols)),
                sum2: Array2::default((rows, cols)),
            },
            pedestal_view: PedestalView {
                mean: Array2::default((rows, cols)),
                std: Array2::default((rows, cols)),
            },
        })
    }

    pub fn split(&mut self) -> (&PedestalView, &mut PedestalMutable) {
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

#[cfg(test)]
mod tests {
    use super::*;

    use ndarray::Array3;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, Normal};

    const ROWS: usize = 400;
    const COLS: usize = 400;
    const SAMPLES: usize = 1000;
    const MEAN: f64 = 5400.0;
    const STD: f64 = 30.0;

    /// Builds a `SAMPLES x ROWS x COLS` stack of Gaussian frames (seeded, so deterministic).
    fn gaussian_frames() -> Array3<u16> {
        let mut rng = StdRng::seed_from_u64(42);
        let normal = Normal::new(MEAN, STD).unwrap();
        Array3::from_shape_simple_fn((SAMPLES, ROWS, COLS), || {
            normal
                .sample(&mut rng)
                .round()
                .clamp(0.0, f64::from(u16::MAX)) as u16
        })
    }

    #[test]
    fn new_rejects_zero_dimensions() {
        assert!(FastPedestal::new(0, COLS, SAMPLES as u32).is_err());
        assert!(FastPedestal::new(ROWS, 0, SAMPLES as u32).is_err());
        assert!(FastPedestal::new(ROWS, COLS, 0).is_err());
    }

    #[test]
    fn new_creates_zeroed_pedestal() {
        let pedestal = FastPedestal::new(ROWS, COLS, SAMPLES as u32).unwrap();
        assert_eq!(pedestal.pedestal_view.mean().dim(), (ROWS, COLS));
        assert_eq!(pedestal.pedestal_view.std().dim(), (ROWS, COLS));
        assert!(pedestal.pedestal_view.mean().iter().all(|&m| m == 0.0));
        assert!(pedestal.pedestal_view.std().iter().all(|&s| s == 0.0));
    }

    #[test]
    fn from_frames_recovers_gaussian_mean_and_std() {
        let frames = gaussian_frames();
        let views: Vec<_> = frames.outer_iter().collect();
        let pedestal = FastPedestal::from_frames(&views);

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
        let views: Vec<_> = frames.outer_iter().collect();
        let pedestal = FastPedestal::from_frames(&views);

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
}
