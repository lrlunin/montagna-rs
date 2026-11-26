mod raw_data_file;
mod pedestal;
mod cluster_finder;

fn main() {
    println!("Hello, world!");
    assert_eq!(std::mem::size_of::<raw_data_file::FrameHeader>(), 112);
    let raw_data_file = raw_data_file::RawDataFile::<u16>::from_raw_file("/home/lrlunin/montagna-rs/test_file.raw", 400, 400);

    for frame_view in raw_data_file.frames() {
        println!("Frame: {:?}", frame_view.frame_view);
    }

    let fast_pedestal = pedestal::FastPedestal::from_frames(raw_data_file.frames().map(|f| f.frame_view).collect::<Vec<_>>().as_slice());
    println!("Pedestal mean: {:?}", fast_pedestal.mean());
    println!("Pedestal std: {:?}", fast_pedestal.std());

    let cluster_finder = cluster_finder::ClusterFinder::new(fast_pedestal.clone(), 3.0, 3);
    for frame_view in raw_data_file.frames() {
        let clusters = cluster_finder.find_clusters(&frame_view.frame_view, frame_view.header_ref.frame_number as usize);
        println!("Frame {}: clusters at positions {:?} with values {:?}", clusters.frame_index, clusters.clusters_ys.iter().zip(clusters.clusters_xs.iter()).collect::<Vec<_>>(), clusters.clusters_values);
    }

    let cluster_finder_mt = cluster_finder::ClusterFinderMT::new(fast_pedestal, 3.0, 3, 16);
    let clusters_mt = cluster_finder_mt.find_clusters(&raw_data_file.frames().map(|f| f.frame_view).collect::<Vec<_>>());
    for clusters in clusters_mt {
        println!("Frame {}: clusters at positions {:?} with values {:?}", clusters.frame_index, clusters.clusters_ys.iter().zip(clusters.clusters_xs.iter()).collect::<Vec<_>>(), clusters.clusters_values);
    }
}