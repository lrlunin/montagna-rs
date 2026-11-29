use montagna::cluster::FrameClusters;
use montagna::cluster_file::{ClusterFile, LegacyClusterFile};
fn main() {
    let mut legacy_cluster_file = LegacyClusterFile::<9>::create("legacy_clusters.clust")
        .expect("Failed to open legacy cluster file");
    for frame_index in 0..10 {
        legacy_cluster_file
            .write_clusters(&FrameClusters {
                frame_index,
                clusters_ys: vec![1, 2, 3],
                clusters_xs: vec![4, 5, 6],
                clusters_values: vec![[120; 9], [420; 9], [530; 9]],
            })
            .expect("Failed to write clusters");
    }
}
