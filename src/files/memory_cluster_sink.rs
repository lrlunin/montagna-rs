use super::traits::{ClusterWriteError, FrameClustersSink};
use crate::clusters::{ClusterShape, ClusterValueType, FrameClusters, SupportedClusterShape};

/// Keeps the clusters of every frame in memory, in the order they are written.
#[derive(Debug, Clone, Default)]
pub struct MemoryClusterSink<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    clusters: Vec<FrameClusters<T, H, W, N>>,
}

impl<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
    MemoryClusterSink<T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    pub fn new() -> Self {
        Self {
            clusters: Vec::new(),
        }
    }

    /// The clusters written so far, one entry per frame.
    pub fn clusters(&self) -> &[FrameClusters<T, H, W, N>] {
        &self.clusters
    }

    /// The clusters written so far, leaving the sink empty.
    pub fn take_clusters(&mut self) -> Vec<FrameClusters<T, H, W, N>> {
        std::mem::take(&mut self.clusters)
    }
}

impl<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
    FrameClustersSink<T, H, W, N> for MemoryClusterSink<T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn write_clusters(
        &mut self,
        frame_clusters: &FrameClusters<T, H, W, N>,
    ) -> Result<(), ClusterWriteError> {
        self.clusters.push(frame_clusters.clone());
        Ok(())
    }
}
