# Changelog

All notable changes to this project will be documented in this file. Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.3] - 2026-12-07

### Added

- `ResonatorBank` and `Resonator` implement `Clone`: a clone carries the full state and continues identically.

### Changed

- `ResonatorBank` fuses multiply-add only on targets that have the instruction (aarch64, or x86 built with `fma`). Elsewhere `f32::mul_add` lowers to a per-lane `fmaf` call, which defeated autovectorization: a default x86_64 build (no `target-cpu` flag, as a downstream crate gets) ran the hot loop 13x (AMD Zen 3) to 16x (Intel Core Ultra) slower. Results on those targets change in the last bits, as they did for WASM in 0.1.1.
- Phasor rotation constants are derived in `f64` and rounded once to `f32`, for `ResonatorBank` and `Resonator`. This reduces rounding error and sensitivity to the platform math library, where `f32` `cos` / `sin` differ in the last bit; cross-platform bit identity is not guaranteed. Outputs shift relative to 0.1.1, mostly in phase and growing with signal length: over 10 s of 44.1 kHz audio through 543 bins, complex values moved by up to 6e-4 (6e-5 after 1 s) and magnitudes by under 1e-6. No runtime cost.

## [0.1.2] - 2026-06-20

### Security

- Python: bump `pyo3` and `numpy` (rust-numpy) from 0.28 to 0.29, resolving RUSTSEC-2026-0176 (out-of-bounds read in `PyList` / `PyTuple` iterators) and RUSTSEC-2026-0177 (missing `Sync` bound on `PyCFunction::new_closure`). The bindings never call the affected APIs, so the shipped wheel was not exploitable; this clears `cargo audit`. No public API changes.

## [0.1.1] - 2026-04-24

### Changed

- WASM: ~13-15x speedup in `ResonatorBank::process_sample` / `process_samples` at 88-880 bins, by recovering autovectorization that was defeated by `f32::mul_add` lowering to per-lane `fmaf` calls on wasm32+simd128. Diagnosis by @pengowray (#1).

## [Python 0.1.1] - 2026-04-22

### Changed

- Linux and Windows x86_64 wheels now target `x86-64-v3` (Haswell, 2013+) to enable AVX2 + FMA auto-vectorization in the resonator hot loop. On Linux, this is typically a 20-50x speedup over the `0.1.0` wheel. Users on pre-Haswell CPUs should install from sdist with custom `RUSTFLAGS`.

## [0.1.0] - 2026-04-21

### Added

- `ResonatorBank` and `Resonator` types implementing the Resonate algorithm for low-latency spectral analysis.
- Streaming (`process_samples`) and one-shot (`resonate`) processing modes.
- `heuristic_alpha` / `heuristic_alphas`, `alpha_from_tau` / `tau_from_alpha`, `midi_to_hz` helpers.
- Python bindings via PyO3.
- WebAssembly bindings via wasm-bindgen.
