use super::traits::ImmutableFrameOp;
use crate::frame::FrameLayout;
use ndarray::s;

pub enum MirrorAxis {
    Horizontal,
    Vertical,
}

pub struct Mirror {
    axis: MirrorAxis,
}

impl Mirror {
    pub fn new(axis: MirrorAxis) -> Self {
        Self { axis }
    }
}

impl ImmutableFrameOp for Mirror {
    /// Flips by negating a stride: no pixel copy, for views and owned frames alike.
    fn apply<F: FrameLayout>(&self, frame: F) -> F {
        match self.axis {
            MirrorAxis::Horizontal => frame.slice_move(s![.., ..;-1]),
            MirrorAxis::Vertical => frame.slice_move(s![..;-1, ..]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{FrameHeader, FrameOwned, FrameView};
    use ndarray::{Array2, array};
    use zerocopy::FromZeros;

    fn mirror(data: Array2<u16>, axis: MirrorAxis) -> Array2<u16> {
        let header = FrameHeader::new_zeroed();
        let view = FrameView {
            header_view: &header,
            data_view: data.view(),
        };
        Mirror::new(axis).apply(view).to_owned_frame().data_owned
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

    #[test]
    fn mirror_owned_keeps_buffer() {
        let frame = FrameOwned {
            header_owned: FrameHeader::new_zeroed(),
            data_owned: array![[1u16, 2, 3], [4, 5, 6]],
        };
        let buffer = frame.data_owned.as_ptr();
        let mirrored = Mirror::new(MirrorAxis::Horizontal).apply(frame);
        assert_eq!(mirrored.data_owned, array![[3, 2, 1], [6, 5, 4]]);
        // Same allocation: the first visible element is the old (0, 2).
        assert_eq!(mirrored.data_owned.as_ptr(), buffer.wrapping_add(2));
    }
}
