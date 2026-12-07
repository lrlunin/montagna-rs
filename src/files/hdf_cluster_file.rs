use super::traits::{ClusterFileError, ClusterWriteError, FrameClusterFile, FrameClustersSink};
use crate::clusters::{ClusterShape, ClusterValueType, FrameClusters, SupportedClusterShape};
use rust_hdf5::{H5File, Hdf5Error};
use std::marker::PhantomData;

impl From<Hdf5Error> for ClusterFileError {
    fn from(err: Hdf5Error) -> Self {
        ClusterFileError::FileOpenError(err.to_string())
    }
}

impl From<Hdf5Error> for ClusterWriteError {
    fn from(err: Hdf5Error) -> Self {
        ClusterWriteError::WriteError(err.to_string())
    }
}

pub struct HDFClusterFile<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    file: H5File,
    _phantom: PhantomData<T>,
}

impl<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
    FrameClusterFile<T, H, W, N> for HDFClusterFile<T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn open(path: &str) -> Result<Self, ClusterFileError> {
        let file = H5File::open(path)?;
        Ok(Self {
            file,
            _phantom: PhantomData::<T>,
        })
    }

    fn create(path: &str) -> Result<Self, ClusterFileError> {
        let file = H5File::create(path)?;
        Ok(Self {
            file,
            _phantom: PhantomData::<T>,
        })
    }
}

impl<T: ClusterValueType, const H: usize, const W: usize, const N: usize>
    FrameClustersSink<T, H, W, N> for HDFClusterFile<T, H, W, N>
where
    ClusterShape<H, W, N>: SupportedClusterShape,
{
    fn write_clusters(
        &mut self,
        frame_clusters: &FrameClusters<T, H, W, N>,
    ) -> Result<(), ClusterWriteError> {
        let frame_index = frame_clusters.frame_index;
        let clusters_ys = &frame_clusters.clusters_ys;
        let clusters_xs = &frame_clusters.clusters_xs;
        let clusters_values = &frame_clusters.clusters_values;
        assert!(
            clusters_ys.len() == clusters_xs.len() && clusters_ys.len() == clusters_values.len(),
            "Clusters vectors must have the same length"
        );
        assert!(N == H * W, "N must be equal to H * W");
        let n = clusters_ys.len();

        // Create a group for the frame index
        let group_name = frame_index.to_string();
        let group = self.file.create_group(&group_name)?;

        // Write datasets for ys, xs, and values
        group
            .new_dataset::<u16>()
            .shape(&[n])
            .create("ys")?
            .write_raw(clusters_ys)?;
        group
            .new_dataset::<u16>()
            .shape(&[n])
            .create("xs")?
            .write_raw(clusters_xs)?;
        group
            .new_dataset::<T>()
            .shape(&[n, H, W])
            .create("values")?
            .write_raw(clusters_values.as_flattened())?;
        Ok(())
    }
}
