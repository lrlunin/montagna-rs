use crate::clusters::FrameClusters;
use crate::clusters::{ClusterShape, ClusterValueType, SupportedClusterShape};

use super::traits::{ClusterFileError, ClusterWriteError, FrameClusterFile, FrameClustersSink};

use std::fs::File;
use std::io::prelude::*;
use std::marker::PhantomData;
use zerocopy::{Immutable, IntoBytes, KnownLayout};

#[derive(IntoBytes, Immutable, KnownLayout)]
#[repr(C, packed)]
struct LegacyCluster<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    x: u16,
    y: u16,
    value: [T; N],
}

pub struct LegacyClusterFile<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    file: File,
    _phantom: PhantomData<T>,
}

impl<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
    FrameClusterFile<T, H, W, N> for LegacyClusterFile<T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn open(path: &str) -> Result<Self, ClusterFileError> {
        let file = File::open(path)?;
        Ok(Self {
            file,
            _phantom: PhantomData::<T>,
        })
    }

    fn create(path: &str) -> Result<Self, ClusterFileError> {
        let file = File::create(path)?;
        Ok(Self {
            file,
            _phantom: PhantomData::<T>,
        })
    }
}

impl<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
    FrameClustersSink<T, H, W, N> for LegacyClusterFile<T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn write_clusters(
        &mut self,
        frame_clusters: &FrameClusters<T, H, W, N>,
    ) -> Result<(), ClusterWriteError> {
        let frame_index = frame_clusters.frame_index;
        self.file.write_all(&frame_index.as_bytes())?;
        let clusters_ys = &frame_clusters.clusters_ys;
        let clusters_xs = &frame_clusters.clusters_xs;
        let clusters_values = &frame_clusters.clusters_values;

        assert!(
            clusters_ys.len() == clusters_xs.len() && clusters_ys.len() == clusters_values.len(),
            "Clusters vectors must have the same length"
        );
        self.file
            .write_all((clusters_values.len() as u32).as_bytes())?;
        for i in 0..clusters_ys.len() {
            let legacy_cluster = LegacyCluster::<T, H, W, N> {
                x: clusters_xs[i],
                y: clusters_ys[i],
                value: clusters_values[i],
            };
            let bytes = legacy_cluster.as_bytes();
            self.file.write_all(&bytes)?;
        }
        Ok(())
    }
}

impl From<std::io::Error> for ClusterFileError {
    fn from(err: std::io::Error) -> Self {
        ClusterFileError::FileOpenError(err.to_string())
    }
}

impl From<std::io::Error> for ClusterWriteError {
    fn from(err: std::io::Error) -> Self {
        ClusterWriteError::WriteError(err.to_string())
    }
}
