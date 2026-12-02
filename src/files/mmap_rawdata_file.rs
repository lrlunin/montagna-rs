use super::traits::RawFileReadable;
use crate::frame::{FrameRecord, FrameView, PixelType};
use memmap2::Mmap;
use ndarray::ArrayView2;
use zerocopy::FromBytes;

use crate::frame::FrameHeader;
use std::fs::File;
use std::marker::PhantomData;

pub struct MmapRawDataFile<T: PixelType> {
    mmap: Mmap,
    n_rows: usize,
    n_cols: usize,
    record_size: usize,
    length: usize,
    _pixel: PhantomData<T>,
}

impl<T: PixelType> RawFileReadable<T> for MmapRawDataFile<T> {
    fn from_raw_file(file_path: &str, n_rows: usize, n_cols: usize) -> Self {
        let file = File::open(file_path).unwrap();
        let mmap = unsafe { Mmap::map(&file).unwrap() };
        let num_data_elements = n_rows * n_cols;
        let record_size =
            std::mem::size_of::<FrameHeader>() + num_data_elements * std::mem::size_of::<T>();
        let length = mmap.len() / record_size;
        Self {
            mmap,
            n_rows,
            n_cols,
            record_size,
            length,
            _pixel: PhantomData::<T>,
        }
    }
    fn frame(&self, index: usize) -> FrameView<'_, T> {
        let offset = index * self.record_size;
        let bytes = &self.mmap[offset..offset + self.record_size];
        let num_data_elements = self.n_rows * self.n_cols;
        let frame_record =
            FrameRecord::<T>::ref_from_bytes_with_elems(bytes, num_data_elements).unwrap();
        FrameView {
            header_view: &frame_record.header,
            data_view: ArrayView2::<T>::from_shape((self.n_cols, self.n_rows), &frame_record.data)
                .unwrap(),
        }
    }
    fn len(&self) -> usize {
        self.length
    }
    fn frames(&self) -> impl Iterator<Item = FrameView<'_, T>> {
        (0..self.length).map(move |i| self.frame(i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const HEADER_SIZE: usize = std::mem::size_of::<FrameHeader>();

    /// Writes `n_frames` frames whose pixel `i` in frame `f` holds `f * 100 + i`,
    /// then checks every frame reads back with the right header and data.
    fn round_trip<T>(to_le: impl Fn(u64) -> Vec<u8>, from_u64: impl Fn(u64) -> T)
    where
        T: PixelType + PartialEq + std::fmt::Debug,
    {
        let (n_rows, n_cols, n_frames) = (4usize, 4usize, 3u64);
        let path = std::env::temp_dir().join(format!(
            "montagna_rs_{}_{}.raw",
            std::any::type_name::<T>(),
            std::process::id()
        ));
        {
            let mut file = File::create(&path).unwrap();
            for f in 0..n_frames {
                let mut header = vec![0u8; HEADER_SIZE];
                header[..8].copy_from_slice(&f.to_le_bytes());
                file.write_all(&header).unwrap();
                for i in 0..(n_rows * n_cols) as u64 {
                    file.write_all(&to_le(f * 100 + i)).unwrap();
                }
            }
        }

        let raw = MmapRawDataFile::<T>::from_raw_file(path.to_str().unwrap(), n_rows, n_cols);
        for f in 0..n_frames {
            let frame = raw.frame(f as usize);
            assert_eq!(frame.header_view.frame_number, f);
            let got: Vec<T> = frame.data_view.iter().copied().collect();
            let want: Vec<T> = (0..(n_rows * n_cols) as u64)
                .map(|i| from_u64(f * 100 + i))
                .collect();
            assert_eq!(got, want);
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn reads_u16() {
        round_trip::<u16>(|v| (v as u16).to_le_bytes().to_vec(), |v| v as u16);
    }

    #[test]
    fn reads_u32() {
        round_trip::<u32>(|v| (v as u32).to_le_bytes().to_vec(), |v| v as u32);
    }
}
