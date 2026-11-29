use crate::frame::{FrameOwned, FrameView, Pixel};
use ndarray::s;

pub struct Roi {
    pub x_start: usize,
    pub x_end: usize,
    pub y_start: usize,
    pub y_end: usize,
}

impl<T: Pixel> FrameOwned<T> {
    /// Borrow the frame as a view (no copy).
    pub fn view(&self) -> FrameView<'_, T> {
        FrameView {
            header_view: &self.header_owned,
            data_view: self.data_owned.view(),
        }
    }
}

impl<'a, T: Pixel> FrameView<'a, T> {
    /// Copy the visible region into a new owned frame.
    pub fn to_owned_frame(&self) -> FrameOwned<T> {
        FrameOwned {
            header_owned: self.header_view.clone(),
            data_owned: self.data_view.to_owned(),
        }
    }
}

/// Operations that change pixel values. They always produce an owned frame.
pub trait MutableFrameOp<T: Pixel> {
    /// Owned input: modify the pixels in place and reuse the buffer.
    fn apply_to_owned(&mut self, frame: FrameOwned<T>) -> FrameOwned<T>;

    /// Borrowed input: borrowed data can't be mutated, so copy the
    /// visible region once, then reuse the owned path.
    fn apply_to_view(&mut self, frame: FrameView<'_, T>) -> FrameOwned<T> {
        self.apply_to_owned(frame.to_owned_frame())
    }
}

/// Operations that only change the view of the owned data.
pub trait ImmutableFrameOp<T: Pixel> {
    /// Borrowed input: returns a narrower view, no copy.
    fn apply_to_view<'a>(&self, frame: FrameView<'a, T>) -> FrameView<'a, T>;

    /// Owned input: narrows the frame in place, no copy.
    fn apply_to_owned(&self, frame: FrameOwned<T>) -> FrameOwned<T>;
}

/// Operations that turn one frame into N outputs.
pub trait SplitFrameOp<T: Pixel> {
    fn split_view<'a>(&self, frame: FrameView<'a, T>) -> Vec<FrameView<'a, T>>;
    fn split_owned(&self, frame: FrameOwned<T>) -> Vec<FrameOwned<T>>;
}

/// A frame an immutable op can be applied to. Owned stays owned, view stays view.
pub trait ApplyImmutable<Op>: Sized {
    fn apply_immutable(self, op: &Op) -> Self;
}

impl<T: Pixel, Op: ImmutableFrameOp<T>> ApplyImmutable<Op> for FrameOwned<T> {
    fn apply_immutable(self, op: &Op) -> Self {
        op.apply_to_owned(self)
    }
}

impl<'a, T: Pixel, Op: ImmutableFrameOp<T>> ApplyImmutable<Op> for FrameView<'a, T> {
    fn apply_immutable(self, op: &Op) -> Self {
        op.apply_to_view(self)
    }
}

/// A frame a mutable op can be applied to. The result is always owned.
pub trait ApplyMutable<Op> {
    type Output;
    fn apply_mutable(self, op: &mut Op) -> Self::Output;
}

impl<T: Pixel, Op: MutableFrameOp<T>> ApplyMutable<Op> for FrameOwned<T> {
    type Output = FrameOwned<T>;
    fn apply_mutable(self, op: &mut Op) -> Self::Output {
        op.apply_to_owned(self)
    }
}

impl<'a, T: Pixel, Op: MutableFrameOp<T>> ApplyMutable<Op> for FrameView<'a, T> {
    type Output = FrameOwned<T>;
    fn apply_mutable(self, op: &mut Op) -> Self::Output {
        op.apply_to_view(self)
    }
}

/// A frame a split op can be applied to. Owned stays owned, view stays view.
pub trait ApplySplit<Op>: Sized {
    fn apply_split(self, op: &Op) -> Vec<Self>;
}

impl<T: Pixel, Op: SplitFrameOp<T>> ApplySplit<Op> for FrameOwned<T> {
    fn apply_split(self, op: &Op) -> Vec<Self> {
        op.split_owned(self)
    }
}

impl<'a, T: Pixel, Op: SplitFrameOp<T>> ApplySplit<Op> for FrameView<'a, T> {
    fn apply_split(self, op: &Op) -> Vec<Self> {
        op.split_view(self)
    }
}

pub struct PipeImmutableFrameOp<I, ImOp> {
    iter: I,
    op: ImOp,
}

impl<I, ImOp> Iterator for PipeImmutableFrameOp<I, ImOp>
where
    I: Iterator,
    I::Item: ApplyImmutable<ImOp>,
{
    type Item = I::Item;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.iter.next()?.apply_immutable(&self.op))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

pub struct PipeMutableFrameOp<I, MutOp> {
    iter: I,
    op: MutOp,
}

impl<I, MutOp> Iterator for PipeMutableFrameOp<I, MutOp>
where
    I: Iterator,
    I::Item: ApplyMutable<MutOp>,
{
    type Item = <I::Item as ApplyMutable<MutOp>>::Output;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.iter.next()?.apply_mutable(&mut self.op))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

/// Yields one `Vec` per input frame (one entry per ROI). Call `.flatten()`
/// on the result if you don't need the grouping.
pub struct PipeSplitFrameOp<I, SplitOp> {
    iter: I,
    op: SplitOp,
}

impl<I, SplitOp> Iterator for PipeSplitFrameOp<I, SplitOp>
where
    I: Iterator,
    I::Item: ApplySplit<SplitOp>,
{
    type Item = Vec<I::Item>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.iter.next()?.apply_split(&self.op))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

/// `frames.pipe(crop).pipe_split(crops).flatten().pipe_mut(normalize)`
pub trait PipeExt: Iterator + Sized {
    fn pipe<Op>(self, op: Op) -> PipeImmutableFrameOp<Self, Op>
    where
        Self::Item: ApplyImmutable<Op>,
    {
        PipeImmutableFrameOp { iter: self, op }
    }

    fn pipe_mut<Op>(self, op: Op) -> PipeMutableFrameOp<Self, Op>
    where
        Self::Item: ApplyMutable<Op>,
    {
        PipeMutableFrameOp { iter: self, op }
    }

    fn pipe_split<Op>(self, op: Op) -> PipeSplitFrameOp<Self, Op>
    where
        Self::Item: ApplySplit<Op>,
    {
        PipeSplitFrameOp { iter: self, op }
    }
}

impl<I: Iterator> PipeExt for I {}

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
