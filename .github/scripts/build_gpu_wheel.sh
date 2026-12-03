#!/bin/bash
# Builds the kanok-gpu wheel into dist/. Runs in a manylinux_2_28 container, in the
# repository's root.
set -euo pipefail
/opt/python/cp312-cp312/bin/python -m venv /tmp/build
source /tmp/build/bin/activate
python -m pip install -q "maturin>=1.9,<2" nvidia-cuda-runtime==13.5.37 nvidia-cuda-crt==13.5.37 \
  nvidia-curand libclang==18.1.1
curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain 1.89
source "$HOME/.cargo/env"
source crates/gpu/env.sh
maturin build --release --locked --compatibility manylinux_2_28 -i python \
  -m crates/gpu-python/Cargo.toml --out dist --target-dir /tmp/target
chmod -R a+rwX dist
