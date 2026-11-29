use std::time::Instant;

use montagna::cluster_file;
use montagna::cluster_file::ClusterFile;
use montagna::cluster_finder;
use montagna::pedestal;
use montagna::raw_data_file;

fn main() {
    println!("Hello, world!");
    let raw_data_file = raw_data_file::RawDataFile::<u16>::from_raw_file(
        "/home/lrlunin/montagna-rs/pedestal_file.raw",
        400,
        400,
    );
    let data_file = raw_data_file::RawDataFile::<u16>::from_raw_file(
        "/home/lrlunin/montagna-rs/test_file.raw",
        400,
        400,
    );

    let start = Instant::now();
    let fast_pedestal = pedestal::FastPedestal::from_frames(
        raw_data_file
            .frames()
            .map(|f| f.data_view)
            .collect::<Vec<_>>()
            .as_slice(),
    );
    let elapsed = start.elapsed();
    // println!("Pedestal mean: {:?}", fast_pedestal.mean()[[0, 0]]);
    // println!("Pedestal std: {:?}", fast_pedestal.std()[[0, 0]]);
    println!("Pedestal calculation took: {:.2?}", elapsed);

    let mut cluster_finder = cluster_finder::ClusterFinder::<9>::new(fast_pedestal.clone(), 5.0);
    let start: Instant = Instant::now();
    for frame_view in data_file.frames() {
        let clusters = cluster_finder.find_clusters(
            &frame_view.data_view,
            frame_view.header_view.frame_number as usize,
        );
    }
    let elapsed = start.elapsed();
    println!("Cluster finding took: {:.2?}", elapsed);

    let mut cluster_finder_mt =
        cluster_finder::ClusterFinderMT::<9>::new(fast_pedestal, 5.0, 3, 16);
    let mut black_hole_sink = cluster_file::BlackHoleFrameClustersSink::<9>::new();
    let mut legacy_cluster_file =
        cluster_file::LegacyClusterFile::<9>::create("legacy_clusters.clust")
            .expect("Failed to open legacy cluster file");
    let mut cluster_file = cluster_file::HDFClusterFile::<3, 3, 9>::create("clusters.h5")
        .expect("Failed to open cluster file");
    let mut vec_sink = Vec::<montagna::cluster::FrameClusters<9>>::new();
    vec_sink.reserve(50_000);
    let start: Instant = Instant::now();
    let result = cluster_finder_mt.find_clusters(
        &data_file
            .frames()
            .map(|f| f.data_view)
            .collect::<Vec<_>>()
            .as_slice(),
        &mut black_hole_sink,
        // &mut legacy_cluster_file,
    );
    let elapsed = start.elapsed();
    println!("Cluster finding (MT) took: {:.2?}", elapsed);
    println!("Cluster finding (MT) result: {:?}", result);
    for frame_clusters in vec_sink.iter().take(1) {
        println!("Frame index: {}", frame_clusters.frame_index);
        println!("Clusters ys: {:?}", frame_clusters.clusters_ys);
        println!("Clusters xs: {:?}", frame_clusters.clusters_xs);
        println!("Clusters values: {:?}", frame_clusters.clusters_values);
    }
}
