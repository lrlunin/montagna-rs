pub mod binary_dump;

pub mod cluster_finders;
pub mod clusters;
pub mod eta;
pub mod files;
pub mod frame;
pub mod frame_ops;
pub mod json_master_file;
pub mod pedestal;

#[cfg(feature = "python")]
#[pyo3::pymodule]
mod montagna {
    use pyo3::prelude::*;

    #[pyfunction]
    fn dummy_function(a: i32, b: i32) -> PyResult<i32> {
        Ok(a + b)
    }
}
