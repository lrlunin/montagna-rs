use crate::clusters::{ClusterShape, ClusterValueType, FrameClusters, SupportedClusterShape};
use crate::frame::{FrameLike, FrameView, PixelType};

pub trait RawFileWritable<T: ClusterValueType, const W: usize, const H: usize, const N: usize>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
}

/// Anything that can be looked at as a frame: a view or an owned frame.

pub trait FrameSource<P: PixelType> {
    /// `FrameView<'a, T>` for zero-copy sources, `FrameOwned<T>` for copying ones.
    type Frame<'a>: FrameLike<Pixel = P>
    where
        Self: 'a;

    fn from_raw_file(path: &str, n_rows: usize, n_cols: usize) -> Self
    where
        Self: Sized;

    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn frame(&self, index: usize) -> Self::Frame<'_>;

    fn frames(&self) -> impl Iterator<Item = Self::Frame<'_>> {
        (0..self.len()).map(move |i| self.frame(i))
    }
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

pub trait FrameClusterFile<T: ClusterValueType, const W: usize, const H: usize, const N: usize>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    fn open(path: &str) -> Result<Self, ClusterFileError>
    where
        Self: Sized;
    fn create(path: &str) -> Result<Self, ClusterFileError>
    where
        Self: Sized;
}

/// A trait for writing frame clusters to a file or other storage.
pub trait FrameClustersWritable<T: ClusterValueType, const W: usize, const H: usize, const N: usize>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    fn write_clusters(
        &mut self,
        frame_clusters: &FrameClusters<T, W, H, N>,
    ) -> Result<(), ClusterWriteError>;
}

// A trait for reading frame clusters from a file or other storage.
pub trait FrameClustersReadable<T: ClusterValueType, const W: usize, const H: usize, const N: usize>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    fn read_clusters(
        &mut self,
        frame_index: usize,
    ) -> Result<FrameClusters<T, W, H, N>, ClusterReadError>;
}
