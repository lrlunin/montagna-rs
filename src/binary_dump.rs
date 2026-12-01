use serde::{Serialize, de::DeserializeOwned};
use std::error::Error;
use std::path::Path;

pub trait BinaryDump: Serialize + DeserializeOwned {
    fn dump_binary(&self, file_name: impl AsRef<Path>) -> Result<(), Box<dyn Error>> {
        let bytes = postcard::to_stdvec(self)?;
        std::fs::write(file_name, bytes)?;
        Ok(())
    }

    fn from_binary(file_name: impl AsRef<Path>) -> Result<Self, Box<dyn Error>> {
        let bytes = std::fs::read(file_name)?;
        Ok(postcard::from_bytes(&bytes)?)
    }
}
