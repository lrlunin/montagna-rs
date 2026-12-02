use std::fs::File;


pub struct RawDataFile<T: PixelType> {
    file: File,
    n_rows: usize,
    n_cols: usize,
    record_size: usize,
    length: usize,
    _pixel: PhantomData<T>,
}