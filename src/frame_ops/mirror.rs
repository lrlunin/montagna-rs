use super::traits::ImmutableFrameOp;
use ndarray::s;
use crate::frame::{FrameOwned, FrameView, Pixel};

pub enum MirrorAxis {
    Horizontal,
    Vertical,
}

fn mirror_view<'a, T: Pixel>(frame: &FrameView<'a, T>, axis: &MirrorAxis) -> FrameView<'a, T> {
    FrameView {
        header_view: frame.header_view,
        data_view: match axis {
            MirrorAxis::Horizontal => frame.data_view.slice_move(s![..;-1, ..]),
            MirrorAxis::Vertical => frame.data_view.slice_move(s![.., ..;-1]),
        }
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