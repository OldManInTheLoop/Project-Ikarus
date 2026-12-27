//! Experten von Flash Next und Mistral 5 Nano auf der CPU, für die, die nicht im VRAM liegen. Die Engine benutzt sie über `engine/workers.rs`.
//!
//! Vorbild für den Ablauf ist Basalt (`kernels/cpu/pool.hpp`): Jeder Experte wird zeilenweise auf alle Worker verteilt, der
//! Aufrufer kann währenddessen anderes tun. Anders als XeStrata rechnet der Kern mit FP32 statt int8, in derselben
//! Reihenfolge wie der Kartenkernel (`ikarus-prefill/kernels/esimd_experts.cpp`, `ikarus-decode/kernels/nano.cl`), damit es möglichst egal ist, wo ein Experte liegt.
pub mod kernel;
pub mod nano;
pub mod pool;
