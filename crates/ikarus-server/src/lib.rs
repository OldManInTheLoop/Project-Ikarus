pub mod api;
pub mod backend;
pub mod http;
/// Read-only Hardware-, SysRAM- und Energie-Telemetrie für den Monitor.
pub mod hw;
/// Mehrsprachigkeit (DE / EN / IT / FR) für CLI, HTTP-Fehler und Monitor.
pub mod i18n;
pub mod template;
pub mod tokenizer;
pub mod trace;
mod incremental;
pub mod nano;
mod monitor;
mod loop_guard;
pub mod vision;
