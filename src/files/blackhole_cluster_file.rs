use super::traits::{ClusterFileError, ClusterWriteError, FrameClusterFile, FrameClustersSink};
use crate::clusters::{ClusterShape, ClusterValueType, FrameClusters, SupportedClusterShape};
pub struct BlackHoleClusterFile<const H: usize, const W: usize, const N: usize>
where
    ClusterShape<H, W, N>: SupportedClusterShape, {}

impl<const H: usize, const W: usize, const N: usize> BlackHoleClusterFile<H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    pub fn new() -> Self {
        Self {}
    }
}

impl<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
    FrameClusterFile<T, H, W, N> for BlackHoleClusterFile<H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn open(_path: &str) -> Result<Self, ClusterFileError> {
        Ok(Self::new())
    }

    fn create(_path: &str) -> Result<Self, ClusterFileError> {
        Ok(Self::new())
    }
}

impl<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
    FrameClustersSink<T, H, W, N> for BlackHoleClusterFile<H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn write_clusters(
        &mut self,
        _frame_clusters: &FrameClusters<T, H, W, N>,
    ) -> Result<(), ClusterWriteError> {
        Ok(())
    }
}
