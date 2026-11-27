use crate::defs::FrameClusters;
use std::fs::File;
use std::io::prelude::*;
use zerocopy::{Immutable, IntoBytes, KnownLayout};

#[derive(IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
struct LegacyCluster {
    x: u16,
    y: u16,
    value: [i16; 9],
}

pub struct LegacyClusterFile {
    file: File,
}

impl LegacyClusterFile {
    // read only
    pub fn open(path: &str) -> std::io::Result<Self> {
        let file = File::open(path)?;
        Ok(Self { file })
    }
    // read and write
    pub fn create(path: &str) -> std::io::Result<Self> {
        let file = File::create(path)?;
        Ok(Self { file })
    }
    pub fn write_clusters(&mut self, frame_clusters: &FrameClusters) -> Result<(), std::io::Error> {
        // write clusters to file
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
