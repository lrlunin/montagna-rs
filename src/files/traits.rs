use crate::clusters::{ClusterShape, ClusterValueType, FrameClusters, SupportedClusterShape};
use crate::frame::{FrameLike, FrameView, PixelType};

pub trait RawFileWritable<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
}

/// Anything that can be looked at as a frame: a view or an owned frame.

pub trait FrameSource<P: PixelType> {
    /// `FrameView<'a, T>` for zero-copy sources, `FrameOwned<T>` for copying ones.
    type Frame<'a>: FrameLike<Pixel = P>
    where
        Self: 'a;

    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn frame(&self, index: usize) -> Self::Frame<'_>;

    fn frames(&self) -> impl Iterator<Item = Self::Frame<'_>> {
        (0..self.len()).map(move |i| self.frame(i))
    }
}

/// Frame sources that read a raw data file: every frame is a [`FrameHeader`]
/// followed by `n_rows * n_cols` pixels.
///
/// [`FrameHeader`]: crate::frame::FrameHeader
pub trait FromRawFile: Sized {
    fn from_raw_file(path: &str, n_rows: usize, n_cols: usize) -> Self;
}

pub trait RawFileReadable<P: PixelType> {
    fn from_raw_file(file_path: &str, n_rows: usize, n_cols: usize) -> Self;
    fn frame(&self, index: usize) -> FrameView<'_, P>;
    fn len(&self) -> usize;
    fn frames(&self) -> impl Iterator<Item = FrameView<'_, P>>;
}

// Cluster file
#[derive(Debug)]
pub enum ClusterFileError {
    FileCreationError(String),
    FileOpenError(String),
}

#[derive(Debug)]
pub enum ClusterWriteError {
    WriteError(String),
}

#[derive(Debug)]
pub enum ClusterReadError {
    ReadError(String),
}

pub trait FrameClusterFile<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn open(path: &str) -> Result<Self, ClusterFileError>
    where
        Self: Sized;
    fn create(path: &str) -> Result<Self, ClusterFileError>
    where
        Self: Sized;
}

/// A trait for writing frame clusters to a file or other storage.
pub trait FrameClustersSink<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn write_clusters(
        &mut self,
        frame_clusters: &FrameClusters<T, H, W, N>,
    ) -> Result<(), ClusterWriteError>;
}

impl<S, T: ClusterValueType, const H: usize, const W: usize, const N: usize>
    FrameClustersSink<T, H, W, N> for Box<S>
where
    S: FrameClustersSink<T, H, W, N> + ?Sized,
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn write_clusters(
        &mut self,
        frame_clusters: &FrameClusters<T, H, W, N>,
    ) -> Result<(), ClusterWriteError> {
        (**self).write_clusters(frame_clusters)
    }
}

// A trait for reading frame clusters from a file or other storage.
pub trait FrameClustersReadable<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn read_clusters(
        &mut self,
        frame_index: usize,
    ) -> Result<FrameClusters<T, H, W, N>, ClusterReadError>;
}
