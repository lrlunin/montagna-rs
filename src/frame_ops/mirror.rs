use super::traits::ImmutableFrameOp;
use crate::frame::{FrameOwned, FrameView, Pixel};
use ndarray::{Axis, s};

pub enum MirrorAxis {
    Horizontal,
    Vertical,
}

fn mirror_view<'a, T: Pixel>(frame: &FrameView<'a, T>, axis: &MirrorAxis) -> FrameView<'a, T> {
    let mut data_view = frame.data_view; // copies the view (pointer + shape + strides), not the pixels
    match axis {
        MirrorAxis::Horizontal => data_view.invert_axis(Axis(1)),
        MirrorAxis::Vertical => data_view.invert_axis(Axis(0)),
    }
    FrameView {
        header_view: frame.header_view,
        data_view,
    }
}

pub struct Mirror {
    axis: MirrorAxis,
}

impl Mirror {
    pub fn new(axis: MirrorAxis) -> Self {
        Self { axis }
    }
}

impl<T: Pixel> ImmutableFrameOp<T> for Mirror {
    fn apply_to_view<'a>(&self, frame_view: FrameView<'a, T>) -> FrameView<'a, T> {
        mirror_view(&frame_view, &self.axis)
    }

    fn apply_to_owned(&self, frame: FrameOwned<T>) -> FrameOwned<T> {
        let view = frame.view();
        mirror_view(&view, &self.axis).to_owned_frame()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::FrameHeader;
    use ndarray::{Array2, array};
    use zerocopy::FromZeros;
    fn mirror(data: Array2<u16>, axis: MirrorAxis) -> Array2<u16> {
        let header = FrameHeader::new_zeroed();
        let view = FrameView {
            header_view: &header,
            data_view: data.view(),
        };
        Mirror::new(axis)
            .apply_to_view(view)
            .to_owned_frame()
            .data_owned
    }

    #[test]
    fn mirror_horizontal() {
        let pixels = array![[1, 2, 3], [4, 5, 6]];
        let expected = array![[3, 2, 1], [6, 5, 4]];
        assert_eq!(mirror(pixels, MirrorAxis::Horizontal), expected);
    }

    #[test]
    fn mirror_vertical() {
        let pixels = array![[1, 2, 3], [4, 5, 6]];
        let expected = array![[4, 5, 6], [1, 2, 3]];
        assert_eq!(mirror(pixels, MirrorAxis::Vertical), expected);
    }
}
