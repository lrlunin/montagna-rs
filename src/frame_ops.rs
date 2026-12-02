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
    use crate::frame::{FrameHeader, FrameLayout, FrameOwned, FrameView};
    use ndarray::array;
    use zerocopy::FromZeros;

    /// Crop -> rotate 90 -> mirror, written once for views and owned frames.
    fn crop_rotate_mirror<F: FrameLayout>(frame: F) -> F {
        let roi = Roi {
            x_start: 1,
            x_end: 3,
            y_start: 0,
            y_end: 2,
        };
        let cropped = Crop { roi }.apply(frame);
        let rotated = Rotate::new(90).unwrap().apply(cropped);
        Mirror::new(MirrorAxis::Vertical).apply(rotated)
    }

    #[test]
    fn chain_roi_rotation_mirror() {
        let pixels = array![[1, 2, 3], [4, 5, 6u16]];
        let expected = array![[2, 5], [3, 6u16]];

        // View in, view out: no pixel copied.
        let frame_header = FrameHeader::new_zeroed();
        let mirrored = crop_rotate_mirror(FrameView {
            header_view: &frame_header,
            data_view: pixels.view(),
        });
        assert_eq!(mirrored.data_view, expected);

        // Owned in, owned out: same buffer, only the layout changes.
        let mirrored = crop_rotate_mirror(FrameOwned {
            header_owned: frame_header,
            data_owned: pixels,
        });
        assert_eq!(mirrored.data_owned, expected);
    }

    #[test]
    fn chain_roi_rotation_mirror_as_pipeline() {
        let pixels = array![[1, 2, 3], [4, 5, 6u16]];
        let expected = array![[2, 5], [3, 6u16]];
        let frame_header = FrameHeader::new_zeroed();
        let frames = (0..3).map(|_| FrameView {
            header_view: &frame_header,
            data_view: pixels.view(),
        });

        let out: Vec<FrameView<u16>> = frames
            .pipe(Crop {
                roi: Roi {
                    x_start: 1,
                    x_end: 3,
                    y_start: 0,
                    y_end: 2,
                },
            })
            .pipe(Rotate::new(90).unwrap())
            .pipe(Mirror::new(MirrorAxis::Vertical))
            .collect();

        assert_eq!(out.len(), 3);
        assert!(out.iter().all(|f| f.data_view == expected));
    }
}
