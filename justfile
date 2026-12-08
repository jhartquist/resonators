fixtures:
    uv run scripts/generate_fixtures.py

# Rust
test:
    cargo test --workspace

fmt-check:
    cargo fmt --all --check

clippy:
    cargo clippy --workspace --all-targets -- -D warnings

bench:
    cargo bench --bench bank

# Python vs noFFT throughput comparison
bench-vs-nofft:
    uv run scripts/benchmark.py

# Python bindings (requires uv + Rust toolchain)
py-setup:
    cd crates/resonators-py && uv venv --allow-existing && uv pip install maturin pytest numpy

py-build: py-setup
    cd crates/resonators-py && uv run maturin develop --release --uv

py-test: py-build
    cd crates/resonators-py && uv run pytest

# wasm-pack names the npm package after the crate, and since 0.15 leaves the
# license files out of `files` on a clean build, so both are set afterwards.
# WASM bindings (requires wasm-pack and npm)
wasm-build:
    cd crates/resonators-wasm && wasm-pack build --target web --release --out-name resonators
    cd crates/resonators-wasm/pkg && npm pkg set name=resonators
    cd crates/resonators-wasm/pkg && npm pkg set --json files='[ \
        "resonators_bg.wasm", "resonators.js", "resonators.d.ts", \
        "LICENSE-APACHE", "LICENSE-MIT"]'

# In-browser perf benchmark page (open http://localhost:8000)
wasm-bench: wasm-build
    rm -rf examples/web-bench/pkg
    cp -R crates/resonators-wasm/pkg examples/web-bench/pkg
    cd examples/web-bench && python3 -m http.server 8000

# Live mic spectrogram demo (open http://localhost:8000)
wasm-spectrogram: wasm-build
    rm -rf examples/web-spectrogram/pkg
    cp -R crates/resonators-wasm/pkg examples/web-spectrogram/pkg
    cd examples/web-spectrogram && python3 -m http.server 8000

# Everything
ci: fmt-check clippy test py-test wasm-build
