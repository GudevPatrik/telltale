//! telltale-edge: the latency-critical parts of TELLTALE, in Rust.
//!
//! The Python engine is fine on a laptop. On a phone, a Raspberry Pi or an
//! edge box next to the glasses, we want the hot path (clock sync, the A/V
//! jitter buffer and cheap prosody features) to run without a Python runtime.
//! The same algorithms as `telltale.capture.sync` and
//! `telltale.perception.voice`, kept numerically compatible.

pub mod baseline;
pub mod clock;
pub mod prosody;
pub mod window;

pub use baseline::RobustBaseline;
pub use clock::ClockSync;
pub use prosody::{prosody_features, ProsodyFeatures};
pub use window::{Packet, PacketKind, Window, WindowAligner};
