mod mirror;
mod restrixeling;
mod roi;
mod rotate;
mod traits;

pub use mirror::*;
pub use restrixeling::*;
pub use roi::*;
pub use rotate::*;
pub use traits::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{FrameHeader, FrameView};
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
    fn chain_roi_rotation_mirror() {
        let pixels = array![[1, 2, 3], [4, 5, 6u16]];
        let expected = array![[2, 5], [3, 6u16]];
        let roi = Roi {
            x_start: 1,
            x_end: 3,
            y_start: 0,
            y_end: 2,
        };
        let frame_header = FrameHeader::new_zeroed();
        let cropped = Crop { roi }.apply_to_view(FrameView {
            header_view: &frame_header,
            data_view: pixels.view(),
        });
        let rotated = Rotate::new(90).unwrap().apply_to_view(cropped);
        let mirrored = Mirror::new(MirrorAxis::Vertical).apply_to_view(rotated);
        assert_eq!(mirrored.to_owned_frame().data_owned, expected);
    }
}
