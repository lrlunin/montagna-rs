use super::traits::{ClusterFileError, ClusterWriteError, FrameClusterFile, FrameClustersWritable};
use crate::clusters::{ClusterShape, ClusterValueType, FrameClusters, SupportedClusterShape};
pub struct BlackHoleClusterFile<const W: usize, const H: usize, const N: usize>
where
    ClusterShape<W, H, N>: SupportedClusterShape, {}

impl<const W: usize, const H: usize, const N: usize> BlackHoleClusterFile<W, H, N>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    pub fn new() -> Self {
        Self {}
    }
}

impl<T: ClusterValueType, const W: usize, const H: usize, const N: usize>
    FrameClusterFile<T, W, H, N> for BlackHoleClusterFile<W, H, N>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    fn open(_path: &str) -> Result<Self, ClusterFileError> {
        Ok(Self::new())
    }

    fn create(_path: &str) -> Result<Self, ClusterFileError> {
        Ok(Self::new())
    }
}

impl<T: ClusterValueType, const W: usize, const H: usize, const N: usize>
    FrameClustersWritable<T, W, H, N> for BlackHoleClusterFile<W, H, N>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    fn write_clusters(
        &mut self,
        _frame_clusters: &FrameClusters<T, W, H, N>,
    ) -> Result<(), ClusterWriteError> {
        Ok(())
    }
}
