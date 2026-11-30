use super::ImmutableFrameOp;
use crate::frame::{FrameOwned, FrameView, Pixel};
use ndarray::s;

pub enum CounterClockWiseRotation {
    Degrees0,
    Degrees90,
    Degrees180,
    Degrees270,
}

fn rotate_view<'a, T: Pixel>(
    frame: &FrameView<'a, T>,
    rotation: &CounterClockWiseRotation,
) -> FrameView<'a, T> {
    FrameView {
        header_view: frame.header_view,
        data_view: match rotation {
            CounterClockWiseRotation::Degrees0 => frame.data_view,
            CounterClockWiseRotation::Degrees90 => {
                frame.data_view.reversed_axes().slice_move(s![..;-1, ..])
            }
            CounterClockWiseRotation::Degrees180 => frame.data_view.slice_move(s![..;-1, ..;-1]),
            CounterClockWiseRotation::Degrees270 => {
                frame.data_view.reversed_axes().slice_move(s![.., ..;-1])
            }
        },
    }
}

/// Rotates the frame counter-clockwise by a multiple of 90 degrees.
pub struct Rotate {
    counter_clockwise_rotation: CounterClockWiseRotation,
}

impl Rotate {
    pub fn new(angle: i64) -> Result<Self, String> {
        Ok(Self {
            counter_clockwise_rotation: match angle.rem_euclid(360) {
                0 => CounterClockWiseRotation::Degrees0,
                90 => CounterClockWiseRotation::Degrees90,
                180 => CounterClockWiseRotation::Degrees180,
                270 => CounterClockWiseRotation::Degrees270,
                _ => {
                    return Err(format!(
                        "Rotation angle must be a multiple of 90 degrees, got {}",
                        angle
                    ));
                }
            },
        })
    }
}

impl<T: Pixel> ImmutableFrameOp<T> for Rotate {
    fn apply_to_view<'a>(&self, frame_view: FrameView<'a, T>) -> FrameView<'a, T> {
        rotate_view(&frame_view, &self.counter_clockwise_rotation)
    }

    fn apply_to_owned(&self, frame: FrameOwned<T>) -> FrameOwned<T> {
        let view = frame.view();
        rotate_view(&view, &self.counter_clockwise_rotation).to_owned_frame()
    }
}
