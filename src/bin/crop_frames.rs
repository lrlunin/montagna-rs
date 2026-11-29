use montagna::frame::FrameView;
use montagna::frame_op::{Crop, CropMultiple, PipeExt, Roi};
use montagna::raw_data_file::RawDataFile;
fn main() {
    let raw_file = RawDataFile::<u16>::from_raw_file("test_file.raw", 400, 400);
    let roi = Roi {
        x_start: 100,
        x_end: 150,
        y_start: 100,
        y_end: 300,
    };
    let crop = Crop { roi };
    let cropped_frames: Vec<FrameView<u16>> = raw_file.frames().take(10).pipe(crop).collect();
    for frame in cropped_frames {
        println!("Cropped data shape: {:?}", frame.data_view.dim());
    }

    let roi1 = Roi {
        x_start: 10,
        x_end: 60,
        y_start: 30,
        y_end: 60,
    };
    let roi2 = Roi {
        x_start: 200,
        x_end: 250,
        y_start: 200,
        y_end: 400,
    };
    let crop_multiple = CropMultiple {
        rois: vec![roi1, roi2],
    };

    for rois in raw_file.frames().take(10).pipe_split(crop_multiple) {
        println!("Cropped data shape 1: {:?}", rois[0].data_view.dim());
        println!("Cropped data shape 2: {:?}", rois[1].data_view.dim());
    }
}
