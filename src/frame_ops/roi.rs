use super::traits::{ImmutableFrameOp, SplitFrameOp};
use crate::frame::FrameLayout;
use ndarray::{Ix2, SliceInfo, SliceInfoElem, s};

pub struct Roi {
    pub x_start: usize,
    pub x_end: usize,
    pub y_start: usize,
    pub y_end: usize,
}

impl Roi {
    fn slice(&self) -> SliceInfo<[SliceInfoElem; 2], Ix2, Ix2> {
        s![self.y_start..self.y_end, self.x_start..self.x_end]
    }
}

pub struct Crop {
    pub roi: Roi,
}

impl ImmutableFrameOp for Crop {
    /// Views: a narrower view. Owned: the same buffer with a narrower window.
    /// No pixel copy in either case.
    fn apply<F: FrameLayout>(&self, frame: F) -> F {
        frame.slice_move(self.roi.slice())
    }
}

/// Produces one output per ROI, in the order of `rois`.
pub struct CropMultiple {
    pub rois: Vec<Roi>,
}

impl SplitFrameOp for CropMultiple {
    /// Views: N views into the same buffer, no pixel copy.
    /// Owned: an owned buffer has one owner, so each ROI is copied out;
    /// only the ROI pixels are copied, not the full frame.
    fn split<F: FrameLayout>(&self, frame: F) -> Vec<F> {
        self.rois.iter().map(|r| frame.sliced(r.slice())).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{FrameHeader, FrameOwned, FrameView};
    use ndarray::{Array2, array};
    use zerocopy::FromZeros;

    fn crop(data: Array2<u16>, roi: Roi) -> Array2<u16> {
        let header = FrameHeader::new_zeroed();
        let view = FrameView {
            header_view: &header,
            data_view: data.view(),
        };
        Crop { roi }.apply(view).to_owned_frame().data_owned
    }

    #[test]
    fn crop_2x2() {
        let pixels = array![[1, 2, 3], [4, 5, 6], [7, 8, 9]];
        let expected = array![[5, 6], [8, 9]];
        assert_eq!(
            crop(
                pixels,
                Roi {
                    x_start: 1,
                    x_end: 3,
                    y_start: 1,
                    y_end: 3
                }
            ),
            expected
        );
    }

    #[test]
    fn crop_5x7() {
        let pixels = array![
            [1, 2, 3, 4, 5, 6, 7],
            [8, 9, 10, 11, 12, 13, 14],
            [15, 16, 17, 18, 19, 20, 21],
            [22, 23, 24, 25, 26, 27, 28],
            [29, 30, 31, 32, 33, 34, 35]
        ];
        let expected = array![[10, 11], [17, 18], [24, 25]];
        assert_eq!(
            crop(
                pixels,
                Roi {
                    x_start: 2,
                    x_end: 4,
                    y_start: 1,
                    y_end: 4
                }
            ),
            expected
        );
    }

    #[test]
    fn crop_multiple_views_and_owned_agree() {
        let pixels = array![[1u16, 2, 3, 4], [5, 6, 7, 8]];
        let rois = CropMultiple {
            rois: vec![
                Roi {
                    x_start: 0,
                    x_end: 2,
                    y_start: 0,
                    y_end: 2,
                },
                Roi {
                    x_start: 2,
                    x_end: 4,
                    y_start: 1,
                    y_end: 2,
                },
            ],
        };
        let owned = FrameOwned {
            header_owned: FrameHeader::new_zeroed(),
            data_owned: pixels,
        };

        let views = rois.split(owned.view());
        assert_eq!(views[0].data_view, array![[1, 2], [5, 6]]);
        assert_eq!(views[1].data_view, array![[7, 8]]);

        let parts = rois.split(owned);
        assert_eq!(parts[0].data_owned, array![[1, 2], [5, 6]]);
        assert_eq!(parts[1].data_owned, array![[7, 8]]);
    }
}
