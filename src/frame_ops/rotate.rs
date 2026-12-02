use super::ImmutableFrameOp;
use crate::frame::FrameLayout;
use ndarray::s;

pub enum CounterClockWiseRotation {
    Degrees0,
    Degrees90,
    Degrees180,
    Degrees270,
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

impl ImmutableFrameOp for Rotate {
    /// Transpose + stride flip: no pixel copy, for views and owned frames alike.
    fn apply<F: FrameLayout>(&self, frame: F) -> F {
        match self.counter_clockwise_rotation {
            CounterClockWiseRotation::Degrees0 => frame,
            CounterClockWiseRotation::Degrees90 => frame.reversed_axes().slice_move(s![..;-1, ..]),
            CounterClockWiseRotation::Degrees180 => frame.slice_move(s![..;-1, ..;-1]),
            CounterClockWiseRotation::Degrees270 => frame.reversed_axes().slice_move(s![.., ..;-1]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{FrameHeader, FrameOwned, FrameView};
    use ndarray::{Array2, array};
    use zerocopy::FromZeros;

    fn rotate(data: Array2<u16>, angle: i64) -> Array2<u16> {
        let header = FrameHeader::new_zeroed();
        let view = FrameView {
            header_view: &header,
            data_view: data.view(),
        };
        Rotate::new(angle)
            .unwrap()
            .apply(view)
            .to_owned_frame()
            .data_owned
    }

    #[test]
    fn rotate_owned_keeps_buffer() {
        let frame = FrameOwned {
            header_owned: FrameHeader::new_zeroed(),
            data_owned: array![[1u16, 2, 3], [4, 5, 6]],
        };
        let start = frame.data_owned.as_ptr();
        let end = start.wrapping_add(5);
        let rotated = Rotate::new(90).unwrap().apply(frame);
        assert_eq!(rotated.data_owned, array![[3, 6], [2, 5], [1, 4]]);
        let first = rotated.data_owned.as_ptr();
        assert!(
            first >= start && first <= end,
            "rotation reallocated the buffer"
        );
    }

    #[test]
    fn rotate_90() {
        let pixels = array![[1, 2, 3], [4, 5, 6]];
        let expected = array![[3, 6], [2, 5], [1, 4]];
        assert_eq!(rotate(pixels, 90), expected);
    }

    #[test]
    fn rotate_180() {
        let pixels = array![[1, 2, 3], [4, 5, 6]];
        let expected = array![[6, 5, 4], [3, 2, 1]];
        assert_eq!(rotate(pixels, 180), expected);
    }

    #[test]
    fn rotate_270() {
        let pixels = array![[1, 2, 3], [4, 5, 6]];
        let expected = array![[4, 1], [5, 2], [6, 3]];
        assert_eq!(rotate(pixels, 270), expected);
    }

    #[test]
    fn rotate_360() {
        let pixels = array![[1, 2, 3], [4, 5, 6]];
        let expected = array![[1, 2, 3], [4, 5, 6]];
        assert_eq!(rotate(pixels, 360), expected);
    }

    #[test]
    fn rotate_negative_90() {
        let pixels = array![[1, 2, 3], [4, 5, 6]];
        let expected = array![[4, 1], [5, 2], [6, 3]];
        assert_eq!(rotate(pixels, -90), expected);
    }

    #[test]
    fn rotate_450() {
        let pixels = array![[1, 2, 3], [4, 5, 6]];
        let expected = array![[3, 6], [2, 5], [1, 4]];
        assert_eq!(rotate(pixels, 450), expected);
    }

    #[test]
    fn rotate_810() {
        let pixels = array![[1, 2, 3], [4, 5, 6]];
        let expected = array![[3, 6], [2, 5], [1, 4]];
        assert_eq!(rotate(pixels, 810), expected);
    }
}
