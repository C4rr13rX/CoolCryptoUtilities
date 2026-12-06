//! Create project canbus_guard in Rust for 2025 Colorado frame anomaly detection

#[derive(Debug, Clone, PartialEq)]
pub struct TelemetryFrame {
    pub sequence: u64,
    pub value: f64,
    pub valid: bool,
}

pub fn process_frame(sequence: u64, value: f64) -> TelemetryFrame {
    TelemetryFrame {
        sequence,
        value,
        valid: value.is_finite(),
    }
}
