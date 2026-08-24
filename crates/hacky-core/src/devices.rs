//! Enumerating and opening audio endpoints.
//!
//! The rest of the crate talks about [`Endpoint::Input`] and [`Endpoint::Output`] rather
//! than WASAPI's `Direction`, so callers never need the `wasapi` types and the values
//! serialize cleanly for a UI.

use serde::{Deserialize, Serialize};
use wasapi::{Device, DeviceEnumerator, Direction, initialize_mta};
use windows::Win32::Foundation::RPC_E_CHANGED_MODE;

use crate::error::{Error, Result};

/// Initialize COM for the calling thread, tolerating a thread that already has it.
///
/// COM is per-thread, so every thread that touches WASAPI has to do this: the capture
/// threads, and whatever thread enumerates devices for a UI. Calling it twice is normal
/// and is not an error, and a thread that already joined a single-threaded apartment can
/// still use these interfaces, so that case is accepted rather than rejected.
pub fn ensure_com_initialized() -> Result<()> {
    let hr = initialize_mta();
    if hr.is_ok() || hr == RPC_E_CHANGED_MODE {
        return Ok(());
    }
    Err(Error::Device(format!("failed to initialize COM: {hr:?}")))
}

/// Which side of the sound card a track comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Endpoint {
    /// A microphone or other recording device.
    Input,
    /// A playback device, captured through loopback. The audio is tapped digitally on
    /// its way to the output device, so it arrives clean and never passes through a
    /// microphone.
    Output,
}

impl Endpoint {
    fn direction(self) -> Direction {
        match self {
            Endpoint::Input => Direction::Capture,
            Endpoint::Output => Direction::Render,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DeviceInfo {
    pub name: String,
    pub id: String,
    pub is_default: bool,
}

/// List the active endpoints on one side.
pub fn list(endpoint: Endpoint) -> Result<Vec<DeviceInfo>> {
    ensure_com_initialized()?;
    let enumerator = DeviceEnumerator::new().map_err(|e| Error::Device(e.to_string()))?;
    let direction = endpoint.direction();

    let default_id = enumerator
        .get_default_device(&direction)
        .ok()
        .and_then(|device| device.get_id().ok());

    let collection = enumerator
        .get_device_collection(&direction)
        .map_err(|e| Error::Device(e.to_string()))?;
    let count = collection
        .get_nbr_devices()
        .map_err(|e| Error::Device(e.to_string()))?;

    let mut devices = Vec::with_capacity(count as usize);
    for index in 0..count {
        let device = collection
            .get_device_at_index(index)
            .map_err(|e| Error::Device(e.to_string()))?;
        let (Ok(name), Ok(id)) = (device.get_friendlyname(), device.get_id()) else {
            // An endpoint that will not identify itself is not one we can open either.
            continue;
        };
        let is_default = default_id.as_deref() == Some(id.as_str());
        devices.push(DeviceInfo {
            name,
            id,
            is_default,
        });
    }

    Ok(devices)
}

/// Open an endpoint by name, falling back to the system default when `name` is `None`.
///
/// Matching is case-insensitive and partial, because full endpoint names are long and
/// carry driver noise a user should not have to type.
pub fn open(endpoint: Endpoint, name: Option<&str>) -> Result<Device> {
    ensure_com_initialized()?;
    let enumerator = DeviceEnumerator::new().map_err(|e| Error::Device(e.to_string()))?;
    let direction = endpoint.direction();

    let Some(wanted) = name else {
        return enumerator
            .get_default_device(&direction)
            .map_err(|e| Error::Device(e.to_string()));
    };

    let collection = enumerator
        .get_device_collection(&direction)
        .map_err(|e| Error::Device(e.to_string()))?;
    let count = collection
        .get_nbr_devices()
        .map_err(|e| Error::Device(e.to_string()))?;
    let wanted_lower = wanted.to_lowercase();

    for index in 0..count {
        let device = collection
            .get_device_at_index(index)
            .map_err(|e| Error::Device(e.to_string()))?;
        if let Ok(friendly) = device.get_friendlyname()
            && friendly.to_lowercase().contains(&wanted_lower)
        {
            return Ok(device);
        }
    }

    Err(Error::DeviceNotFound(wanted.to_string()))
}
