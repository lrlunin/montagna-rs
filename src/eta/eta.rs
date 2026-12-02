use core::num;

use crate::clusters::{
    ClusterShape, ClusterValueType, FrameClusters, SubClusters, SupportedClusterShape,
};

/// Eta value of one sub-cluster.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Eta {
    pub x: f64,
    pub y: f64,
    /// Energy estimate: the sum of the 2x2 window.
    pub sum: i32,
}

/// Eta values of a whole frame, parallel to the vectors in [`SubClusters`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Etas {
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub sums: Vec<i32>,
}

impl Etas {
    #[must_use]
    pub fn len(&self) -> usize {
        self.xs.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.xs.is_empty()
    }
}

impl Extend<Eta> for Etas {
    fn extend<I: IntoIterator<Item = Eta>>(&mut self, iter: I) {
        for eta in iter {
            self.xs.push(eta.x);
            self.ys.push(eta.y);
            self.sums.push(eta.sum);
        }
    }
}

impl FromIterator<Eta> for Etas {
    fn from_iter<I: IntoIterator<Item = Eta>>(iter: I) -> Self {
        let mut etas = Self::default();
        etas.extend(iter);
        etas
    }
}

/// Eta2 of a 2x2 sub-cluster `[top-left, top-right, bottom-left, bottom-right]`:
/// uses only the row and the column that pass through the centre pixel.
#[must_use]
pub fn eta2<T: ClusterValueType>(values: [T; 4], shift_x: u16, shift_y: u16) -> Eta {
    debug_assert!(
        shift_x <= 1 && shift_y <= 1,
        "2x2 shifts are 0 or 1, got ({shift_x}, {shift_y})"
    );
    let v = values;
    // The centre pixel's position inside the window.
    let row = usize::from(shift_y == 0);
    let col = usize::from(shift_x == 0);

    let (left, right) = (v[row * 2], v[row * 2 + 1]);
    let (upper, lower) = (v[col], v[2 + col]);
    Eta {
        x: ratio(right, left + right),
        y: ratio(lower, upper + lower),
        sum: values.iter().map(|&x| Into::<i32>::into(x)).sum(),
    }
}

/// Full eta2 of a 2x2 sub-cluster `[top-left, top-right, bottom-left, bottom-right]`:
/// uses all four pixels.
#[must_use]
pub fn full_eta2<T: ClusterValueType>(values: [T; 4]) -> Eta {
    let [tl, tr, bl, br] = values;
    let sum = tl + tr + bl + br;
    Eta {
        x: ratio(tr + br, sum),
        y: ratio(bl + br, sum),
        sum: Into::<i32>::into(sum),
    }
}

fn ratio<T: ClusterValueType>(numerator: T, denominator: T) -> f64 {
    if denominator == T::default() {
        0.0
    } else {
        Into::<f64>::into(numerator) / Into::<f64>::into(denominator)
    }
}

impl<T> SubClusters<T, 2, 2, 4>
where
    T: ClusterValueType,
{
    /// Eta2 for every 2x2 sub-cluster.
    #[must_use]
    pub fn eta2(&self) -> Etas {
        self.subclusters_values
            .iter()
            .zip(&self.shift_xs)
            .zip(&self.shift_ys)
            .map(|((&values, &shift_x), &shift_y)| eta2(values, shift_x, shift_y))
            .collect()
    }

    /// Full eta2 for every 2x2 sub-cluster.
    #[must_use]
    pub fn full_eta2(&self) -> Etas {
        self.subclusters_values
            .iter()
            .map(|&values| full_eta2(values))
            .collect()
    }
}

impl<T: ClusterValueType, const WC: usize, const HC: usize, const NC: usize>
    FrameClusters<T, WC, HC, NC>
where
    ClusterShape<WC, HC, NC>: SupportedClusterShape,
{
    /// Eta2 for every cluster, via its brightest 2x2 sub-cluster.
    ///
    /// Call [`FrameClusters::max_subclusters`] yourself instead if you also need
    /// the shifts, for example for the interpolation.
    #[must_use]
    pub fn eta2(&self) -> Etas {
        self.max_subclusters::<2, 2, 4>().eta2()
    }

    /// Full eta2 for every cluster, via its brightest 2x2 sub-cluster.
    #[must_use]
    pub fn full_eta2(&self) -> Etas {
        self.max_subclusters::<2, 2, 4>().full_eta2()
    }
}
