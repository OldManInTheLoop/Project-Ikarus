//! Ikarus · Modell-Lader.
//!
//! Aufgabe (Board LOADER-001): den GGUF-Dateisatz von Qwen4-35B-A3B und den Sprachfix
//! lesen, vollständig prüfen und die Gewichte bitgleich auf die B70 bringen.
//! Stand: Kopfprüfung und Katalog. Upload folgt, sobald die GPU-Laufzeit entschieden ist.

pub mod catalog;
pub mod dataset;
pub mod ggml;
pub mod gguf;
pub mod hash;
pub mod langfix;
pub mod model;
pub mod mtp_head;
pub mod offload;
pub mod nano;
pub mod nemochonk;
pub mod ple;
pub mod upload;
pub mod uring;

pub use dataset::{Dataset, Located};
pub use ggml::GgmlType;
pub use gguf::{Error, GgufFile, Result, TensorInfo, Value};
