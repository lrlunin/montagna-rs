use crate::clusters::FrameClusters;
use crate::clusters::{ClusterSize, Size};
use rust_hdf5::{H5File, Hdf5Error};
use std::fs::File;
use std::io::prelude::*;
use zerocopy::{Immutable, IntoBytes, KnownLayout};

#[derive(Debug)]
pub enum ClusterFileError {
    FileCreationError(String),
    FileOpenError(String),
}

impl From<Hdf5Error> for ClusterFileError {
    fn from(err: Hdf5Error) -> Self {
        ClusterFileError::FileOpenError(err.to_string())
    }
}

impl From<std::io::Error> for ClusterFileError {
    fn from(err: std::io::Error) -> Self {
        ClusterFileError::FileOpenError(err.to_string())
    }
}
#[derive(Debug)]
pub enum ClusterWriteError {
    WriteError(String),
}

impl From<Hdf5Error> for ClusterWriteError {
    fn from(err: Hdf5Error) -> Self {
        ClusterWriteError::WriteError(err.to_string())
    }
}

impl From<std::io::Error> for ClusterWriteError {
    fn from(err: std::io::Error) -> Self {
        ClusterWriteError::WriteError(err.to_string())
    }
}

pub trait ClusterFile<const N: usize>
where
    Size<N>: ClusterSize,
{
    fn open(path: &str) -> Result<Self, ClusterFileError>
    where
        Self: Sized;
    fn create(path: &str) -> Result<Self, ClusterFileError>
    where
        Self: Sized;
    fn write_clusters(
        &mut self,
        frame_clusters: &FrameClusters<N>,
    ) -> Result<(), ClusterWriteError>;
}

pub struct HDFClusterFile<const W: usize, const H: usize, const N: usize>
where
    Size<N>: ClusterSize,
{
    file: H5File,
}

impl<const W: usize, const H: usize, const N: usize> ClusterFile<N> for HDFClusterFile<W, H, N>
where
    Size<N>: ClusterSize,
{
    fn open(path: &str) -> Result<Self, ClusterFileError> {
        let file = H5File::open(path)?;
        Ok(Self { file })
    }

    fn create(path: &str) -> Result<Self, ClusterFileError> {
        let file = H5File::create(path)?;
        Ok(Self { file })
    }

    fn write_clusters(
        &mut self,
        frame_clusters: &FrameClusters<N>,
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
            .new_dataset::<i16>()
            .shape(&[n, H, W])
            .create("values")?
            .write_raw(clusters_values.as_flattened())?;
        Ok(())
    }
}

#[derive(IntoBytes, Immutable, KnownLayout)]
#[repr(C, packed)]
struct LegacyCluster<const N: usize>
where
    Size<N>: ClusterSize,
{
    x: u16,
    y: u16,
    value: [i16; N],
}

pub struct LegacyClusterFile<const N: usize>
where
    Size<N>: ClusterSize,
{
    file: File,
}

impl<const N: usize> ClusterFile<N> for LegacyClusterFile<N>
where
    Size<N>: ClusterSize,
{
    fn open(path: &str) -> Result<Self, ClusterFileError> {
        let file = File::open(path)?;
        Ok(Self { file })
    }

    fn create(path: &str) -> Result<Self, ClusterFileError> {
        let file = File::create(path)?;
        Ok(Self { file })
    }

    fn write_clusters(
        &mut self,
        frame_clusters: &FrameClusters<N>,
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

        for ((&y, &x), &value) in clusters_ys.iter().zip(clusters_xs).zip(clusters_values) {
            let legacy_cluster = LegacyCluster {
                x: x as u16,
                y: y as u16,
                value,
            };
            self.file.write_all(legacy_cluster.as_bytes())?;
        }
        Ok(())
    }
}

pub trait FrameClustersSink<const N: usize>
where
    Size<N>: ClusterSize,
{
    fn receive(&mut self, frame_clusters: FrameClusters<N>) -> Result<(), ClusterWriteError>;
}

pub struct BlackHoleFrameClustersSink<const N: usize>
where
    Size<N>: ClusterSize, {}

impl BlackHoleFrameClustersSink<9> {
    pub fn new() -> Self {
        Self {}
    }
}

impl<const W: usize, const H: usize, const N: usize> FrameClustersSink<N>
    for HDFClusterFile<W, H, N>
where
    Size<N>: ClusterSize,
{
    fn receive(&mut self, frame_clusters: FrameClusters<N>) -> Result<(), ClusterWriteError> {
        self.write_clusters(&frame_clusters)?;
        Ok(())
    }
}

impl<const N: usize> FrameClustersSink<N> for BlackHoleFrameClustersSink<N>
where
    Size<N>: ClusterSize,
{
    fn receive(&mut self, _frame_clusters: FrameClusters<N>) -> Result<(), ClusterWriteError> {
        Ok(())
    }
}

impl<const N: usize> FrameClustersSink<N> for Vec<FrameClusters<N>>
where
    Size<N>: ClusterSize,
{
    fn receive(&mut self, frame_clusters: FrameClusters<N>) -> Result<(), ClusterWriteError> {
        self.push(frame_clusters);
        Ok(())
    }
}

impl<const N: usize> FrameClustersSink<N> for LegacyClusterFile<N>
where
    Size<N>: ClusterSize,
{
    fn receive(&mut self, frame_clusters: FrameClusters<N>) -> Result<(), ClusterWriteError> {
        self.write_clusters(&frame_clusters)
    }
}
