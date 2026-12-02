//! Eta interpolation: maps the eta values of a cluster to a sub-pixel photon
//! position, using a lookup table learned from a flat-field measurement.
//!
//! Workflow:
//! 1. Fill an [`EtaHistogram`] with flat-field frames.
//! 2. Build an [`Interpolator`] from it.
//! 3. Call [`Interpolator::interpolate`] on every frame of the measurement.
//!
//! The histogram remembers which eta function filled it and the interpolator
//! uses the same one, so the two cannot be mixed up.

use std::fmt;

use crate::binary_dump::BinaryDump;
use crate::clusters::{
    ClusterShape, ClusterValueType, FrameClusters, SubClusterShape, SubClusters,
    SupportedClusterShape, SupportedSubClusterShape,
};
use crate::eta::{Eta, Etas};
use ndarray::{Array2, Array3, ArrayView1, ArrayView3, ArrayViewMut1, Zip};
use serde::{Deserialize, Serialize};

/// Array axis of eta x in the counts and lookup tables.
const X: ndarray::Axis = ndarray::Axis(0);
/// Array axis of eta y in the counts and lookup tables.
const Y: ndarray::Axis = ndarray::Axis(1);

/// Which eta function turns a 2x2 sub-cluster into `(x, y)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EtaKind {
    /// [`crate::eta::eta2`]: row and column through the centre pixel.
    Eta2,
    /// [`crate::eta::full_eta2`]: all four pixels.
    FullEta2,
}

impl EtaKind {
    fn compute<T: ClusterValueType>(self, subclusters: &SubClusters<T, 2, 2, 4>) -> Etas {
        match self {
            Self::Eta2 => subclusters.eta2(),
            Self::FullEta2 => subclusters.full_eta2(),
        }
    }
}

/// How the eta histogram is turned into the two lookup tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Transform {
    /// `u_x = F(eta_x | eta_y)`, `u_y = F(eta_y | eta_x)`.
    /// Matches aare's `Interpolator(etacube, ...)` constructor.
    Conditional,
    /// `u_x = F(eta_x)`, `u_y = F(eta_y | eta_x)`: the Rosenblatt transform,
    /// which maps a joint distribution exactly onto the unit square.
    /// Matches aare's `rosenblatttransform`.
    Rosenblatt,
}

/// Axis of an [`EtaHistogram`], used in error messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    EtaX,
    EtaY,
    Energy,
}

impl fmt::Display for Axis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::EtaX => "eta x",
            Self::EtaY => "eta y",
            Self::Energy => "energy",
        })
    }
}

/// Error returned when building an [`EtaHistogram`] from invalid input.
#[derive(Debug, Clone, PartialEq)]
pub enum HistogramError {
    /// Fewer than two edges, or edges that are not finite and strictly increasing.
    InvalidEdges(Axis),
    /// The counts' shape is not `(x_bins, y_bins, energy_bins)`.
    CountsShape {
        expected: [usize; 3],
        actual: [usize; 3],
    },
}

impl fmt::Display for HistogramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEdges(axis) => write!(
                f,
                "{axis} bin edges must be at least two finite, strictly increasing values"
            ),
            Self::CountsShape { expected, actual } => write!(
                f,
                "expected histogram counts of shape {expected:?}, got {actual:?}"
            ),
        }
    }
}

impl std::error::Error for HistogramError {}

/// Validated bin edges of one histogram axis.
///
/// Bins are half-open `[lo, hi)`, except the last one, which also contains
/// its upper edge (the `numpy.histogram` convention). This keeps an eta of
/// exactly `1.0` inside a histogram whose last edge is `1.0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BinEdges(Vec<f64>);

impl BinEdges {
    fn try_new(edges: Vec<f64>, axis: Axis) -> Result<Self, HistogramError> {
        let valid = edges.len() >= 2
            && edges.iter().all(|e| e.is_finite())
            && edges.windows(2).all(|w| w[0] < w[1]);
        if valid {
            Ok(Self(edges))
        } else {
            Err(HistogramError::InvalidEdges(axis))
        }
    }

    /// The edges, in increasing order.
    #[must_use]
    pub fn edges(&self) -> &[f64] {
        &self.0
    }

    /// Number of bins (one fewer than the number of edges).
    #[must_use]
    pub fn bins(&self) -> usize {
        self.0.len() - 1
    }

    /// Index of the bin containing `value`, or `None` if it is outside the
    /// edges or NaN.
    #[must_use]
    pub fn find(&self, value: f64) -> Option<usize> {
        let (first, last) = (self.0[0], self.0[self.0.len() - 1]);
        if !(first..=last).contains(&value) {
            return None;
        }
        // `value <= last` here, so this caps only `value == last`.
        Some((self.0.partition_point(|&edge| edge <= value) - 1).min(self.bins() - 1))
    }
}

/// 3D histogram of `(eta_x, eta_y, energy)` from a flat-field measurement.
///
/// Counts are indexed `[ix, iy, ie]`, the layout of aare's `etacube`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EtaHistogram {
    kind: EtaKind,
    x: BinEdges,
    y: BinEdges,
    energy: BinEdges,
    counts: Array3<f64>,
}

impl EtaHistogram {
    /// An empty histogram.
    ///
    /// # Errors
    ///
    /// [`HistogramError::InvalidEdges`] if an axis has fewer than two edges or
    /// its edges are not finite and strictly increasing.
    pub fn new(
        kind: EtaKind,
        x_edges: Vec<f64>,
        y_edges: Vec<f64>,
        energy_edges: Vec<f64>,
    ) -> Result<Self, HistogramError> {
        let x = BinEdges::try_new(x_edges, Axis::EtaX)?;
        let y = BinEdges::try_new(y_edges, Axis::EtaY)?;
        let energy = BinEdges::try_new(energy_edges, Axis::Energy)?;
        let counts = Array3::zeros((x.bins(), y.bins(), energy.bins()));
        Ok(Self {
            kind,
            x,
            y,
            energy,
            counts,
        })
    }

    /// A histogram with existing counts, e.g. an etacube made with aare.
    ///
    /// # Errors
    ///
    /// [`HistogramError::InvalidEdges`] as for [`EtaHistogram::new`], and
    /// [`HistogramError::CountsShape`] if `counts` does not match the bins.
    pub fn from_counts(
        kind: EtaKind,
        x_edges: Vec<f64>,
        y_edges: Vec<f64>,
        energy_edges: Vec<f64>,
        counts: Array3<f64>,
    ) -> Result<Self, HistogramError> {
        let mut histogram = Self::new(kind, x_edges, y_edges, energy_edges)?;
        if counts.shape() != histogram.counts.shape() {
            return Err(HistogramError::CountsShape {
                expected: histogram.counts.dim().into(),
                actual: counts.dim().into(),
            });
        }
        histogram.counts = counts;
        Ok(histogram)
    }

    /// Adds every cluster of a flat-field frame to the histogram, using the
    /// brightest 2x2 sub-cluster of each.
    ///
    /// Returns how many clusters fell outside the bins and were not counted.
    pub fn fill<T: ClusterValueType, const W: usize, const H: usize, const N: usize>(
        &mut self,
        frame: &FrameClusters<T, W, H, N>,
    ) -> usize
    where
        ClusterShape<W, H, N>: SupportedClusterShape,
    {
        let etas = self.kind.compute(&frame.max_subclusters::<2, 2, 4>());
        let mut outside = 0;
        for ((&x, &y), &sum) in etas.xs.iter().zip(&etas.ys).zip(&etas.sums) {
            match self.bin(x, y, sum) {
                Some(index) => self.counts[index] += 1.0,
                None => outside += 1,
            }
        }
        outside
    }

    /// The eta function this histogram is filled with.
    #[must_use]
    pub fn kind(&self) -> EtaKind {
        self.kind
    }

    /// Edges of the eta x axis.
    #[must_use]
    pub fn x_edges(&self) -> &BinEdges {
        &self.x
    }

    /// Edges of the eta y axis.
    #[must_use]
    pub fn y_edges(&self) -> &BinEdges {
        &self.y
    }

    /// Edges of the energy axis.
    #[must_use]
    pub fn energy_edges(&self) -> &BinEdges {
        &self.energy
    }

    /// The counts, indexed `[ix, iy, ie]`.
    #[must_use]
    pub fn counts(&self) -> ArrayView3<'_, f64> {
        self.counts.view()
    }

    /// The `[ix, iy, ie]` bin of one eta value, or `None` if it is outside.
    fn bin(&self, x: f64, y: f64, sum: i32) -> Option<[usize; 3]> {
        Some([
            self.x.find(x)?,
            self.y.find(y)?,
            self.energy.find(f64::from(sum))?,
        ])
    }
}

impl BinaryDump for EtaHistogram {}

/// Interpolated photon hits of one frame.
///
/// Positions are in pixel units: pixel `i` spans `[i, i + 1)`, so `2.5` is the
/// centre of pixel 2. Clusters whose eta or energy fell outside the
/// interpolator's bins are left out; `cluster_indices` says which cluster of
/// the frame each photon came from.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Photons {
    pub frame_index: i32,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub energies: Vec<i32>,
    pub cluster_indices: Vec<usize>,
}

impl Photons {
    /// Number of photons.
    #[must_use]
    pub fn len(&self) -> usize {
        self.xs.len()
    }

    /// Whether there are no photons.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.xs.is_empty()
    }
}

/// Maps eta values to sub-pixel photon positions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Interpolator {
    histogram: EtaHistogram,
    /// Lookup table of `(u_x, u_y)`, each in `[0, 1]`, indexed like the
    /// histogram counts. Both in one array so a lookup indexes once.
    table: Array3<(f64, f64)>,
}

impl Interpolator {
    /// Builds the lookup tables from a flat-field histogram.
    ///
    /// Each table is a cumulative sum along its axis, normalised to run from 0
    /// in the first bin to 1 in the last. As in aare, the first bin's counts
    /// are left out of the sum; a row without counts stays at 0.
    #[must_use]
    pub fn new(histogram: EtaHistogram, transform: Transform) -> Self {
        let counts = histogram.counts();

        // u_y = F(eta_y | eta_x): cumulative along y for every (x, energy).
        let mut cdf_y = Array3::zeros(counts.raw_dim());
        Zip::from(counts.lanes(Y))
            .and(cdf_y.lanes_mut(Y))
            .for_each(normalised_cdf);

        let mut cdf_x = Array3::zeros(counts.raw_dim());
        match transform {
            // u_x = F(eta_x | eta_y): cumulative along x for every (y, energy).
            Transform::Conditional => {
                Zip::from(counts.lanes(X))
                    .and(cdf_x.lanes_mut(X))
                    .for_each(normalised_cdf);
            }
            // u_x = F(eta_x): cumulative along x of the marginal over y,
            // the same for every y bin.
            Transform::Rosenblatt => {
                let marginal = counts.sum_axis(Y);
                let mut marginal_cdf = Array2::zeros(marginal.raw_dim());
                Zip::from(marginal.lanes(X))
                    .and(marginal_cdf.lanes_mut(X))
                    .for_each(normalised_cdf);
                cdf_x.assign(&marginal_cdf.insert_axis(Y));
            }
        }

        let table = Zip::from(&cdf_x)
            .and(&cdf_y)
            .map_collect(|&u_x, &u_y| (u_x, u_y));
        Self { histogram, table }
    }

    /// The histogram the tables were built from.
    #[must_use]
    pub fn histogram(&self) -> &EtaHistogram {
        &self.histogram
    }

    /// Looks up the position `(u_x, u_y)`, each in `[0, 1]`, of one eta value
    /// inside its 2x2 window.
    ///
    /// Returns `None` if the eta or the energy is outside the bins. The value
    /// of the bin is used as is, without interpolating between bins, as in aare.
    #[must_use]
    pub fn to_uniform(&self, eta: &Eta) -> Option<(f64, f64)> {
        let index = self.histogram.bin(eta.x, eta.y, eta.sum)?;
        Some(self.table[index])
    }

    /// Interpolates the photon position of every cluster of a frame.
    ///
    /// The window spans the centres of its two pixel columns, so with
    /// `u_x = 0` the photon sits at the centre of the window's left pixel and
    /// with `u_x = 1` at the centre of its right pixel. In numbers:
    /// `x = cluster_x + shift_x - 0.5 + u_x`, and the same for y.
    #[must_use]
    pub fn interpolate<T: ClusterValueType, const W: usize, const H: usize, const N: usize>(
        &self,
        frame: &FrameClusters<T, W, H, N>,
    ) -> Photons
    where
        ClusterShape<W, H, N>: SupportedClusterShape,
        // The brightest 2x2 sub-cluster of each cluster.
    {
        let subclusters = frame.max_subclusters::<2, 2, 4>();
        let etas = self.histogram.kind.compute(&subclusters);

        let mut photons = Photons {
            frame_index: frame.frame_index,
            ..Photons::default()
        };
        for index in 0..etas.len() {
            let eta = Eta {
                x: etas.xs[index],
                y: etas.ys[index],
                sum: etas.sums[index],
            };
            let Some((u_x, u_y)) = self.to_uniform(&eta) else {
                continue;
            };
            let x = f64::from(frame.clusters_xs[index]) + f64::from(subclusters.shift_xs[index]);
            let y = f64::from(frame.clusters_ys[index]) + f64::from(subclusters.shift_ys[index]);
            photons.xs.push(x - 0.5 + u_x);
            photons.ys.push(y - 0.5 + u_y);
            photons.energies.push(eta.sum);
            photons.cluster_indices.push(index);
        }
        photons
    }
}

/// Writes the cumulative sum of `counts`, without the first bin and divided by
/// its last value, into `cdf`.
fn normalised_cdf(counts: ArrayView1<'_, f64>, mut cdf: ArrayViewMut1<'_, f64>) {
    let mut total = 0.0;
    for (i, (value, &count)) in cdf.iter_mut().zip(&counts).enumerate() {
        if i > 0 {
            total += count;
        }
        *value = total;
    }
    if total != 0.0 {
        cdf /= total;
    }
}

impl BinaryDump for Interpolator {}

#[cfg(test)]
mod tests {
    use ndarray::Array3;

    use super::*;

    fn edges(lo: f64, hi: f64, bins: u32) -> Vec<f64> {
        (0..=bins)
            .map(|i| lo + (hi - lo) * f64::from(i) / f64::from(bins))
            .collect()
    }

    #[test]
    fn bin_edges_are_validated() {
        let invalid = [
            vec![],
            vec![0.0],
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, f64::NAN],
        ];
        for e in invalid {
            assert_eq!(
                BinEdges::try_new(e.clone(), Axis::EtaX),
                Err(HistogramError::InvalidEdges(Axis::EtaX)),
                "edges {e:?}"
            );
        }
    }

    #[test]
    fn find_uses_half_open_bins_with_closed_last_bin() {
        let e = BinEdges::try_new(vec![0.0, 0.5, 1.0], Axis::EtaX).expect("valid edges");
        assert_eq!(e.find(0.0), Some(0));
        assert_eq!(e.find(0.49), Some(0));
        assert_eq!(e.find(0.5), Some(1));
        assert_eq!(e.find(1.0), Some(1));
        assert_eq!(e.find(-0.01), None);
        assert_eq!(e.find(1.01), None);
        assert_eq!(e.find(f64::NAN), None);
    }

    #[test]
    fn counts_shape_is_checked() {
        let err = EtaHistogram::from_counts(
            EtaKind::Eta2,
            edges(0.0, 1.0, 2),
            edges(0.0, 1.0, 3),
            edges(0.0, 1.0, 1),
            Array3::zeros((2, 3, 2)),
        );
        assert_eq!(
            err,
            Err(HistogramError::CountsShape {
                expected: [2, 3, 1],
                actual: [2, 3, 2]
            })
        );
    }

    #[test]
    fn flat_histogram_gives_linear_tables() {
        let histogram = EtaHistogram::from_counts(
            EtaKind::Eta2,
            edges(0.0, 1.0, 5),
            edges(0.0, 1.0, 5),
            edges(0.0, 100.0, 1),
            Array3::ones((5, 5, 1)),
        )
        .expect("valid histogram");
        for transform in [Transform::Conditional, Transform::Rosenblatt] {
            let interpolator = Interpolator::new(histogram.clone(), transform);
            let eta = Eta {
                x: 0.5,
                y: 0.9,
                sum: 50,
            };
            assert_eq!(
                interpolator.to_uniform(&eta),
                Some((0.5, 1.0)),
                "{transform:?}"
            );
            assert_eq!(interpolator.to_uniform(&Eta { sum: 200, ..eta }), None);
        }
    }

    #[test]
    fn last_edge_is_inside_the_histogram() {
        let histogram = EtaHistogram::from_counts(
            EtaKind::Eta2,
            edges(0.0, 1.0, 2),
            edges(0.0, 1.0, 2),
            edges(0.0, 100.0, 1),
            Array3::ones((2, 2, 1)),
        )
        .expect("valid histogram");
        let interpolator = Interpolator::new(histogram, Transform::Conditional);
        let at = |x: f64, y: f64, sum: i32| interpolator.to_uniform(&Eta { x, y, sum });
        assert_eq!(at(1.0, 1.0, 100), Some((1.0, 1.0)));
        assert_eq!(at(0.0, 0.0, 0), Some((0.0, 0.0)));
        assert_eq!(at(1.0f64.next_up(), 0.5, 50), None);
        assert_eq!(at(0.5, 0.5, 101), None);
        assert_eq!(at(f64::NAN, 0.5, 50), None);
    }

    #[test]
    fn rosenblatt_x_ignores_eta_y() {
        // All counts of eta_y bin 0 sit in eta_x bin 1, all of bin 1 in eta_x bin 2.
        let mut counts = Array3::zeros((3, 2, 1));
        counts[[1, 0, 0]] = 1.0;
        counts[[2, 1, 0]] = 1.0;
        let histogram = EtaHistogram::from_counts(
            EtaKind::Eta2,
            edges(0.0, 1.0, 3),
            edges(0.0, 1.0, 2),
            edges(0.0, 1.0, 1),
            counts,
        )
        .expect("valid histogram");

        let conditional = Interpolator::new(histogram.clone(), Transform::Conditional);
        let rosenblatt = Interpolator::new(histogram, Transform::Rosenblatt);
        let eta = Eta {
            x: 0.5,
            y: 0.25,
            sum: 0,
        }; // ix 1, iy 0
        assert_eq!(conditional.to_uniform(&eta).map(|u| u.0), Some(1.0));
        assert_eq!(rosenblatt.to_uniform(&eta).map(|u| u.0), Some(0.5));
    }

    /// Fraction of the charge of a photon at `pos` collected by the pixel
    /// `[lo, lo + 1)`, for a logistic charge cloud of width `0.15` pixels.
    fn share(pos: f64, lo: f64) -> f64 {
        let cdf = |t: f64| 1.0 / (1.0 + (-(t - pos) / 0.15).exp());
        cdf(lo + 1.0) - cdf(lo)
    }

    /// 3x3 clusters around pixel (10, 10) for photons on a 200x200 grid inside it.
    fn flat_field() -> (FrameClusters<i16, 3, 3, 9>, Vec<(f64, f64)>) {
        let mut frame = FrameClusters::<i16, 3, 3, 9>::default();
        let mut truth = Vec::new();
        let steps = 200;
        for a in 0..steps {
            for b in 0..steps {
                let px = 10.0 + (f64::from(a) + 0.5) / f64::from(steps);
                let py = 10.0 + (f64::from(b) + 0.5) / f64::from(steps);
                let values = std::array::from_fn(|i| {
                    let col = f64::from(u8::try_from(i % 3).expect("small")) + 9.0;
                    let row = f64::from(u8::try_from(i / 3).expect("small")) + 9.0;
                    let adu = 1000.0 * share(px, col) * share(py, row);
                    #[expect(clippy::cast_possible_truncation, reason = "adu is in 0..=1000")]
                    let adu = adu.round() as i16;
                    adu
                });
                frame.clusters_xs.push(10);
                frame.clusters_ys.push(10);
                frame.clusters_values.push(values);
                truth.push((px, py));
            }
        }
        (frame, truth)
    }

    #[test]
    fn recovers_flat_field_positions() {
        let (frame, truth) = flat_field();
        for kind in [EtaKind::Eta2, EtaKind::FullEta2] {
            for transform in [Transform::Conditional, Transform::Rosenblatt] {
                let mut histogram = EtaHistogram::new(
                    kind,
                    edges(0.0, 1.0, 50),
                    edges(0.0, 1.0, 50),
                    edges(0.0, 2000.0, 1),
                )
                .expect("valid histogram");
                assert_eq!(histogram.fill(&frame), 0, "all clusters inside the bins");

                let photons = Interpolator::new(histogram, transform).interpolate(&frame);
                assert_eq!(photons.len(), truth.len());

                let errors: Vec<f64> = photons
                    .cluster_indices
                    .iter()
                    .enumerate()
                    .map(|(i, &index)| {
                        let (tx, ty) = truth[index];
                        (photons.xs[i] - tx).abs().max((photons.ys[i] - ty).abs())
                    })
                    .collect();
                let worst = errors.iter().copied().fold(0.0, f64::max);
                #[expect(clippy::cast_precision_loss, reason = "40 000 clusters")]
                let mean = errors.iter().sum::<f64>() / errors.len() as f64;
                // The rest of the error is the bin width of the lookup table.
                assert!(
                    worst < 0.1,
                    "{kind:?} {transform:?}: worst error {worst} pixels"
                );
                assert!(
                    mean < 0.03,
                    "{kind:?} {transform:?}: mean error {mean} pixels"
                );
            }
        }
    }

    #[test]
    fn interpolate_skips_clusters_outside_the_bins() {
        let (mut frame, _) = flat_field();
        frame.clusters_values.truncate(2);
        frame.clusters_xs.truncate(2);
        frame.clusters_ys.truncate(2);
        frame.clusters_values[0] = [0, 0, 0, 0, 5000, 0, 0, 0, 0]; // energy too high

        let mut histogram = EtaHistogram::new(
            EtaKind::Eta2,
            edges(0.0, 1.0, 10),
            edges(0.0, 1.0, 10),
            edges(0.0, 2000.0, 1),
        )
        .expect("valid histogram");
        assert_eq!(histogram.fill(&frame), 1);
        let photons = Interpolator::new(histogram, Transform::Rosenblatt).interpolate(&frame);
        assert_eq!(photons.cluster_indices, [1]);
    }
}
