use super::traits::{FrameSource, FromRawFile};
use crate::frame::{FrameOwned, PixelType};
use ndarray::Array2;

use crate::frame::FrameHeader;
use std::fs::File;
use std::marker::PhantomData;

pub struct RawDataFile<T: PixelType> {
    file: File,
    n_rows: usize,
    n_cols: usize,
    record_size: usize,
    length: usize,
    _pixel: PhantomData<T>,
}
use std::os::unix::fs::FileExt;
use zerocopy::{FromZeros, IntoBytes};

impl<P: PixelType> FromRawFile for RawDataFile<P> {
    fn from_raw_file(path: &str, n_rows: usize, n_cols: usize) -> Self {
        let file = File::open(path).unwrap();
        let record_size = size_of::<FrameHeader>() + n_rows * n_cols * size_of::<P>();
        let length = file.metadata().unwrap().len() as usize / record_size;
        Self {
            file,
            n_rows,
            n_cols,
            record_size,
            length,
            _pixel: PhantomData,
        }
    }
}

impl<P: PixelType> FrameSource<P> for RawDataFile<P> {
    type Frame<'a>
        = FrameOwned<P>
    where
        Self: 'a;

    fn len(&self) -> usize {
        self.length
    }

    fn frame(&self, index: usize) -> FrameOwned<P> {
        assert!(index < self.length, "Index out of bounds");
        let offset = (index * self.record_size) as u64;

        let mut header = FrameHeader::new_zeroed();
        self.file
            .read_exact_at(header.as_mut_bytes(), offset)
            .expect("error");

        let mut data = vec![P::default(); self.n_rows * self.n_cols];
        self.file
            .read_exact_at(
                data.as_mut_bytes(),
                offset + size_of::<FrameHeader>() as u64,
            )
            .expect("error");

        let data_owned = Array2::from_shape_vec((self.n_rows, self.n_cols), data).expect("error");
        FrameOwned {
            header_owned: header,
            data_owned,
        }
    }
}
