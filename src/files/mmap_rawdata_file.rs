use super::traits::{FrameSource, FromRawFile};
use crate::frame::{FrameRecord, FrameView, PixelType};
use memmap2::Mmap;
use ndarray::ArrayView2;
use zerocopy::FromBytes;

use crate::frame::FrameHeader;
use std::fs::File;
use std::marker::PhantomData;

pub struct MmapRawDataFile<P: PixelType> {
    mmap: Mmap,
    n_rows: usize,
    n_cols: usize,
    record_size: usize,
    length: usize,
    _pixel: PhantomData<P>,
}

impl<P: PixelType> FromRawFile for MmapRawDataFile<P> {
    fn from_raw_file(path: &str, n_rows: usize, n_cols: usize) -> Self {
        let file = File::open(path).expect("error");
        let mmap = unsafe { Mmap::map(&file).expect("error") };
        let record_size = size_of::<FrameHeader>() + n_rows * n_cols * size_of::<P>();
        Self {
            length: mmap.len() / record_size,
            mmap,
            n_rows,
            n_cols,
            record_size,
            _pixel: PhantomData,
        }
    }
}

impl<P: PixelType> FrameSource<P> for MmapRawDataFile<P> {
    type Frame<'a>
        = FrameView<'a, P>
    where
        Self: 'a;

    fn len(&self) -> usize {
        self.length
    }

    fn frame(&self, index: usize) -> FrameView<'_, P> {
        let start = index * self.record_size;
        let bytes = self
            .mmap
            .get(start..start + self.record_size)
            .expect("error");
        let rec = FrameRecord::<P>::ref_from_bytes_with_elems(bytes, self.n_rows * self.n_cols)
            .expect("error");
        let data = ArrayView2::from_shape((self.n_rows, self.n_cols), &rec.data).expect("error");
        FrameView {
            header_view: &rec.header,
            data_view: data,
        }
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
