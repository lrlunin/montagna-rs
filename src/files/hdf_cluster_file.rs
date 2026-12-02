use super::traits::{ClusterFileError, ClusterWriteError, FrameClusterFile, FrameClustersWritable};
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

pub struct HDFClusterFile<T: ClusterValueType, const W: usize, const H: usize, const N: usize>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    file: H5File,
    _phantom: PhantomData<T>,
}

impl<T: ClusterValueType, const W: usize, const H: usize, const N: usize>
    FrameClusterFile<T, W, H, N> for HDFClusterFile<T, W, H, N>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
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

impl<T: ClusterValueType, const W: usize, const H: usize, const N: usize>
    FrameClustersWritable<T, W, H, N> for HDFClusterFile<T, W, H, N>
where
    ClusterShape<W, H, N>: SupportedClusterShape,
{
    fn write_clusters(
        &mut self,
        frame_clusters: &FrameClusters<T, W, H, N>,
    ) -> Result<(), ClusterWriteError> {
        let frame_index = frame_clusters.frame_index;
        let clusters_ys = &frame_clusters.clusters_ys;
        let clusters_xs = &frame_clusters.clusters_xs;
        let clusters_values = &frame_clusters.clusters_values;
        assert!(
            clusters_ys.len() == clusters_xs.len() && clusters_ys.len() == clusters_values.len(),
            "Clusters vectors must have the same length"
        );
        assert!(N == (W as usize) * (H as usize), "N must be equal to W * H");
        let n = clusters_ys.len();

        // Create a group for the frame index
        let group_name = format!("frame_{:04}", frame_index);
        let group = self.file.create_group(&group_name)?;

        // Write datasets for ys, xs, and values
        group
            .new_dataset::<T>()
            .shape(&[n])
            .create("ys")?
            .write_raw(clusters_ys)?;
        group
            .new_dataset::<T>()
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
