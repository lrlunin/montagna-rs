use crate::frame::{FrameLayout, FrameLike, FrameOwned, FrameView, PixelType};

impl<T: PixelType> FrameOwned<T> {
    /// Borrow the frame as a view (no copy).
    pub fn view(&self) -> FrameView<'_, T> {
        FrameView {
            header_view: &self.header_owned,
            data_view: self.data_owned.view(),
        }
    }
}

impl<'a, T: PixelType> FrameView<'a, T> {
    /// Copy the visible region into a new owned frame.
    pub fn to_owned_frame(&self) -> FrameOwned<T> {
        FrameOwned {
            header_owned: *self.header_view,
            data_owned: self.data_view.to_owned(),
        }
    }
}

/// Operations that change pixel values. They always produce an owned frame.
pub trait MutableFrameOp<T: PixelType> {
    fn apply<F: FrameLike<Pixel = T>>(&mut self, frame: F) -> FrameOwned<T>;
}

/// Operations that only change the layout (region, orientation, stride),
/// never pixel values.
/// View stays a view, an owned frame stays owned, and neither is copied.
pub trait ImmutableFrameOp {
    fn apply<F: FrameLayout>(&self, frame: F) -> F;
}

/// Operations that turn one frame into N frames.
/// Views give zero-copy sub-views; owned frames copy only each region.
pub trait SplitFrameOp {
    fn split<F: FrameLayout>(&self, frame: F) -> Vec<F>;
}

/// Operations that merge N frames into one output. Only reads its inputs,
/// so views, owned frames and references all work.
pub trait MergeFrameOp<T: PixelType> {
    fn merge<F: FrameLike<Pixel = T>>(&self, frames: &[F]) -> FrameOwned<T>;
}

pub struct PipeImmutableFrameOp<I, Op> {
    iter: I,
    op: Op,
}

impl<I, Op> Iterator for PipeImmutableFrameOp<I, Op>
where
    I: Iterator,
    I::Item: FrameLayout,
    Op: ImmutableFrameOp,
{
    type Item = I::Item;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.op.apply(self.iter.next()?))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

pub struct PipeMutableFrameOp<I, Op> {
    iter: I,
    op: Op,
}

impl<I, Op> Iterator for PipeMutableFrameOp<I, Op>
where
    I: Iterator,
    I::Item: FrameLike,
    Op: MutableFrameOp<<I::Item as FrameLike>::Pixel>,
{
    type Item = FrameOwned<<I::Item as FrameLike>::Pixel>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.op.apply(self.iter.next()?))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

pub struct PipeSplitFrameOp<I, Op> {
    iter: I,
    op: Op,
}

impl<I, Op> Iterator for PipeSplitFrameOp<I, Op>
where
    I: Iterator,
    I::Item: FrameLayout,
    Op: SplitFrameOp,
{
    type Item = Vec<I::Item>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.op.split(self.iter.next()?))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

/// `frames.pipe(crop).pipe_split(rois).flatten().pipe_mut(remap)`
pub trait PipeExt: Iterator + Sized {
    fn pipe<Op: ImmutableFrameOp>(self, op: Op) -> PipeImmutableFrameOp<Self, Op>
    where
        Self::Item: FrameLayout,
    {
        PipeImmutableFrameOp { iter: self, op }
    }

    fn pipe_mut<Op>(self, op: Op) -> PipeMutableFrameOp<Self, Op>
    where
        Self::Item: FrameLike,
        Op: MutableFrameOp<<Self::Item as FrameLike>::Pixel>,
    {
        PipeMutableFrameOp { iter: self, op }
    }

    fn pipe_split<Op: SplitFrameOp>(self, op: Op) -> PipeSplitFrameOp<Self, Op>
    where
        Self::Item: FrameLayout,
    {
        PipeSplitFrameOp { iter: self, op }
    }
}

impl<I: Iterator> PipeExt for I {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::FrameHeader;
    use crate::frame_ops::{Crop, CropMultiple, Mirror, MirrorAxis, Roi, Rotate, StrixelMapping};
    use ndarray::{Array2, Zip, array};
    use zerocopy::FromZeros;

    /// 4x6 frame `n` with pixel (r, c) = 10 * r + c.
    fn frame(n: u64) -> FrameOwned<u16> {
        let mut header = FrameHeader::new_zeroed();
        header.frame_number = n;
        FrameOwned {
            header_owned: header,
            data_owned: Array2::from_shape_fn((4, 6), |(r, c)| (10 * r + c) as u16),
        }
    }

    fn roi(y: std::ops::Range<usize>, x: std::ops::Range<usize>) -> Roi {
        Roi {
            y_start: y.start,
            y_end: y.end,
            x_start: x.start,
            x_end: x.end,
        }
    }

    /// One pipeline, written once, for any frame type.
    fn crop_rotate_mirror<F: FrameLayout>(frames: impl Iterator<Item = F>) -> Vec<F> {
        frames
            .pipe(Crop {
                roi: roi(1..3, 2..5),
            })
            .pipe(Rotate::new(90).unwrap())
            .pipe(Mirror::new(MirrorAxis::Vertical))
            .collect()
    }

    #[test]
    fn same_pipeline_for_views_and_owned_frames() {
        let frames: Vec<_> = (0..3).map(frame).collect();
        let views = crop_rotate_mirror(frames.iter().map(FrameOwned::view));
        let owned = crop_rotate_mirror((0..3).map(frame));

        let want = array![[12u16, 22], [13, 23], [14, 24]];
        for (v, o) in views.iter().zip(&owned) {
            assert_eq!(v.data_view, want);
            assert_eq!(o.data_owned, want);
        }
        assert_eq!(owned[2].header_owned.frame_number, 2);
    }

    #[test]
    fn split_then_remap() {
        let frames: Vec<_> = (0..2).map(frame).collect();
        let rois = CropMultiple {
            rois: vec![roi(0..2, 0..3), roi(2..4, 3..6)],
        };

        let out: Vec<FrameOwned<u16>> = frames
            .iter()
            .map(FrameOwned::view)
            .pipe_split(rois)
            .flatten()
            .pipe_mut(StrixelMapping::<3>::forward())
            .collect();

        assert_eq!(out.len(), 4);
        // 2x3 ROI -> 6x1 strixel column.
        assert_eq!(
            out[1].data_owned,
            array![[23u16], [24], [25], [33], [34], [35]]
        );
        assert_eq!(out[3].header_owned.frame_number, 1);
    }

    struct Sum;
    impl<T: PixelType> MergeFrameOp<T> for Sum {
        fn merge<F: FrameLike<Pixel = T>>(&self, frames: &[F]) -> FrameOwned<T> {
            let mut out = frames[0].as_view().to_owned_frame();
            for f in &frames[1..] {
                Zip::from(&mut out.data_owned)
                    .and(&f.as_view().data_view)
                    .for_each(|acc, &v| *acc = *acc + v);
            }
            out
        }
    }

    #[test]
    fn merge_accepts_views_owned_and_refs() {
        let frames: Vec<_> = (0..3).map(frame).collect();
        let views: Vec<_> = frames.iter().map(FrameOwned::view).collect();
        let refs: Vec<&FrameOwned<u16>> = frames.iter().collect();

        let a = Sum.merge(&frames);
        assert_eq!(a.data_owned[[3, 5]], 3 * 35);
        assert_eq!(a.data_owned, Sum.merge(&views).data_owned);
        assert_eq!(a.data_owned, Sum.merge(&refs).data_owned);
    }
}
