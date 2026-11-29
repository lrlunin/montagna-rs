use serde::{Deserialize, Deserializer, Serialize};
use std::time::Duration;

#[derive(Debug, Deserialize, Serialize)]
pub struct Roi {
    pub xmin: i32,
    pub xmax: i32,
    pub ymin: i32,
    pub ymax: i32,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct XY {
    pub x: u32,
    pub y: u32,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ScanParameters {
    pub enable: u8,
    #[serde(rename = "dacInd")]
    pub dac_ind: i32,
    #[serde(rename = "start offset")]
    pub start_offset: i64,
    #[serde(rename = "stop offset")]
    pub stop_offset: i64,
    #[serde(rename = "step size")]
    pub step_size: i64,
    #[serde(rename = "dac settle time ns")]
    pub dac_settle_time_ns: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")] // FullSpeed <-> "full_speed"
pub enum ReadoutSpeed {
    FullSpeed,
    HalfSpeed,
    QuarterSpeed,
    #[serde(other)] // any other string -> Unknown
    Unknown,
}

fn de_duration<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
    let s = String::deserialize(d)?;
    parse_duration(&s).map_err(serde::de::Error::custom)
}

pub fn parse_duration(s: &str) -> Result<Duration, String> {
    let s = s.trim();

    // Split "880us" into "880" and "us" at the first char that isn't a digit or '.'
    let split = s
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .ok_or_else(|| format!("missing unit in {s:?}"))?;
    let (num, unit) = s.split_at(split);

    let nanos_per_unit: u64 = match unit.trim() {
        "ns" => 1,
        "us" => 1_000,
        "ms" => 1_000_000,
        "s" => 1_000_000_000,
        other => return Err(format!("unknown unit {other:?} in {s:?}")),
    };

    // Whole numbers stay exact; decimals like "1.5ms" go through f64
    if let Ok(n) = num.parse::<u64>() {
        let nanos = n
            .checked_mul(nanos_per_unit)
            .ok_or_else(|| format!("{s:?} is too large"))?;
        Ok(Duration::from_nanos(nanos))
    } else {
        let x: f64 = num.parse().map_err(|_| format!("bad number in {s:?}"))?;
        Ok(Duration::from_nanos(
            (x * nanos_per_unit as f64).round() as u64
        ))
    }
}

#[derive(Debug, Deserialize, Serialize)]
pub struct JSONMasterFile {
    #[serde(rename = "Version")]
    pub version: f64,
    #[serde(rename = "Timestamp")]
    pub timestamp: String,
    #[serde(rename = "Detector Type")]
    pub detector_type: String,
    #[serde(rename = "Timing Mode")]
    pub timing_mode: String,
    #[serde(rename = "Geometry")]
    pub geometry: XY,
    #[serde(rename = "Image Size")]
    pub image_size: u64,
    #[serde(rename = "Pixels")]
    pub pixels: XY,
    #[serde(rename = "Max Frames Per File")]
    pub max_frames_per_file: u64,
    #[serde(rename = "Frame Discard Policy")]
    pub frame_discard_policy: String,
    #[serde(rename = "Frame Padding")]
    pub frame_padding: u8,
    #[serde(rename = "Scan Parameters")]
    pub scan_parameters: ScanParameters,
    #[serde(rename = "Total Frames")]
    pub total_frames: u64,
    #[serde(rename = "Receiver Rois", default)]
    pub receiver_rois: Vec<Roi>,
    #[serde(rename = "Exposure Time", deserialize_with = "de_duration")]
    pub exposure_time: Duration, // "10us"
    #[serde(rename = "Acquisition Period", deserialize_with = "de_duration")]
    pub acquisition_period: Duration, // "880us"
    #[serde(rename = "Number of UDP Interfaces")]
    pub number_of_udp_interfaces: u32,
    #[serde(rename = "Number of Rows")]
    pub number_of_rows: u32,
    #[serde(rename = "Readout Speed")]
    pub readout_speed: ReadoutSpeed, // "full_speed"
    #[serde(rename = "Frames in File")]
    pub frames_in_file: u64,
    #[serde(rename = "Additional JSON Header", default)]
    pub additional_json_header: serde_json::Map<String, serde_json::Value>,
}
