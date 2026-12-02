use std::time::Instant;

use montagna::binary_dump::BinaryDump;
use montagna::cluster_finder;
use montagna::files::{
    BlackHoleClusterFile, FrameClusterFile, HDFClusterFile, MmapRawDataFile, RawFileReadable,
};
use montagna::pedestal::{self, Pedestal};
fn main() {
    println!("Hello, world!");
    let raw_data_file = MmapRawDataFile::<u16>::from_raw_file(
        "/home/lrlunin/montagna-rs/pedestal_file.raw",
        400,
        400,
    );
    let data_file =
        MmapRawDataFile::<u16>::from_raw_file("/home/lrlunin/montagna-rs/test_file.raw", 400, 400);

    let start = Instant::now();
    let fast_pedestal = pedestal::FastPedestal::<u16>::from_frames(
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
    fast_pedestal.dump_binary("pedestal.bin").unwrap();
    let loaded_fast_pedestal = pedestal::FastPedestal::<u16>::from_binary("pedestal.bin").unwrap();
    println!(
        "Loaded pedestal mean: {:?}",
        loaded_fast_pedestal.pedestal_view.mean_at(0, 0)
    );

    let mut cluster_finder =
        cluster_finder::ClusterFinder::<u16, i32, 3, 3, 9>::new(fast_pedestal.clone(), 5.0);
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
        cluster_finder::ClusterFinderMT::<u16, i32, 3, 3, 9>::new(fast_pedestal, 5.0, 3, 16);
    let mut black_hole_sink = BlackHoleClusterFile::<3, 3, 9>::new();
    let mut cluster_file =
        HDFClusterFile::<i32, 3, 3, 9>::create("clusters.h5").expect("Failed to open cluster file");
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
}
