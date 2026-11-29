use montagna::frame::FrameHeader;
use rand;
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};
use std::fs::File;
use std::io::Write;
use zerocopy::IntoBytes;

fn main() {
    let mut rng = StdRng::seed_from_u64(42);
    let normal = Normal::new(5600.0, 30.0).unwrap();
    let mut pedestal_file =
        File::create("pedestal_file.raw").expect("Failed to open pedestal file");
    for i in 0..1500 {
        let frame_header = FrameHeader {
            frame_number: i,
            exp_length: 2000,
            packet_number: 0,
            det_spec1: 0,
            timestamp: 0,
            mod_id: 0,
            row: 0,
            column: 0,
            det_spec2: 0,
            det_spec3: 0,
            det_spec4: 0,
            det_type: 0,
            version: 0,
            packet_mask: [0; 64],
        };
        pedestal_file
            .write_all(frame_header.as_bytes())
            .expect("Failed to write frame header");
        let frame_data: [u16; 400 * 400] = std::array::from_fn(|_| normal.sample(&mut rng) as u16);
        pedestal_file
            .write_all(&frame_data.as_bytes())
            .expect("Failed to write frame data");
    }
    let mut data_file = File::create("test_file.raw").expect("Failed to open test data file");
    let mut cluster_data_info =
        File::create("generated_clusters.json").expect("failed to open cluster data info file");
    for i in 0..50_000 {
        let frame_header = FrameHeader {
            frame_number: i,
            exp_length: 2000,
            packet_number: 0,
            det_spec1: 0,
            timestamp: 0,
            mod_id: 0,
            row: 0,
            column: 0,
            det_spec2: 0,
            det_spec3: 0,
            det_spec4: 0,
            det_type: 0,
            version: 0,
            packet_mask: [0; 64],
        };
        data_file
            .write_all(frame_header.as_bytes())
            .expect("Failed to write frame header");
        let mut frame_data: [u16; 400 * 400] =
            std::array::from_fn(|_| normal.sample(&mut rng) as u16);

        for _ in 0..100 {
            let x = rand::random::<u64>() % 400;
            let y = rand::random::<u64>() % 400;
            let value = 5600 + 300 + (rand::random::<u64>() % 100) as u16;
            frame_data[(y * 400 + x) as usize] = value;
            let cluster_info = serde_json::json!({
                "frame_number": i,
                "x": x,
                "y": y,
                "value": value,
            });
            cluster_data_info
                .write_all(cluster_info.to_string().as_bytes())
                .expect("Failed to write cluster info");
            cluster_data_info
                .write_all(b"\n")
                .expect("Failed to write newline");
        }

        data_file
            .write_all(&frame_data.as_bytes())
            .expect("Failed to write frame data");
    }
}
