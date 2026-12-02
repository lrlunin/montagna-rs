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

impl<P: ClusterValueType, const W: usize, const H: usize, const N: usize>
    FrameClusterFile<P, W, H, N> for BlackHoleClusterFile<W, H, N>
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

impl<P: ClusterValueType, const W: usize, const H: usize, const N: usize>
    FrameClustersWritable<P, W, H, N> for BlackHoleClusterFile<W, H, N>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    fn write_clusters(
        &mut self,
        _frame_clusters: &FrameClusters<P, W, H, N>,
    ) -> Result<(), ClusterWriteError> {
        Ok(())
    }
}
