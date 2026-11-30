use super::traits::{ImmutableFrameOp, SplitFrameOp};
use crate::frame::{FrameOwned, FrameView, Pixel};
use ndarray::s;
pub struct Roi {
    pub x_start: usize,
    pub x_end: usize,
    pub y_start: usize,
    pub y_end: usize,
}
/// Crop a view to `roi` without copying. The result keeps the input's lifetime.
fn crop_view<'a, T: Pixel>(frame: &FrameView<'a, T>, r: &Roi) -> FrameView<'a, T> {
    FrameView {
        header_view: frame.header_view,
        // ArrayView is Copy: this copies only pointer/shape/strides.
        data_view: frame
            .data_view
            .slice_move(s![r.y_start..r.y_end, r.x_start..r.x_end]),
    }
}

pub struct Crop {
    pub roi: Roi,
}

impl<T: Pixel> ImmutableFrameOp<T> for Crop {
    fn apply_to_view<'a>(&self, frame_view: FrameView<'a, T>) -> FrameView<'a, T> {
        crop_view(&frame_view, &self.roi)
    }

    fn apply_to_owned(&self, mut frame: FrameOwned<T>) -> FrameOwned<T> {
        let r = &self.roi;
        // Adjusts pointer/shape/strides; the buffer is kept as-is.
        frame
            .data_owned
            .slice_collapse(s![r.y_start..r.y_end, r.x_start..r.x_end]);
        frame
    }
}

/// Produces one output per ROI, in the order of `rois`.
pub struct CropMultiple {
    pub rois: Vec<Roi>,
}

impl<T: Pixel> SplitFrameOp<T> for CropMultiple {
    /// N views into the same underlying buffer, no pixel copy.
    fn split_view<'a>(&self, frame: FrameView<'a, T>) -> Vec<FrameView<'a, T>> {
        self.rois.iter().map(|r| crop_view(&frame, r)).collect()
    }

    /// N independent owned frames. An owned buffer has one owner, so each
    /// ROI is copied out; only the ROI pixels are copied, not the full frame.
    fn split_owned(&self, frame: FrameOwned<T>) -> Vec<FrameOwned<T>> {
        let view = frame.view();
        self.rois
            .iter()
            .map(|r| crop_view(&view, r).to_owned_frame())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::FrameHeader;
    use ndarray::{Array2, array};
    use zerocopy::FromZeros;

    fn crop(data: Array2<u16>, roi: Roi) -> Array2<u16> {
        let header = FrameHeader::new_zeroed();
        let view = FrameView {
            header_view: &header,
            data_view: data.view(),
        };
        Crop { roi }.apply_to_view(view).to_owned_frame().data_owned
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
}
