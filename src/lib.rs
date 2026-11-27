pub mod cluster_finder;
pub mod defs;
pub mod legacy_cluster_file;
pub mod pedestal;
pub mod raw_data_file;

#[cfg(feature = "python")]
#[pyo3::pymodule]
mod montagna {
    use pyo3::prelude::*;

    #[pyfunction]
    fn dummy_function(a: i32, b: i32) -> PyResult<i32> {
        Ok(a + b)
    }
}
