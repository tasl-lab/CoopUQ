#!/bin/bash
# Install ns-3 + 5G-LENA (nr) + the Sionna RT channel model for the CoopUQ co-simulator, without root.
#
#   bash cosim/install_ns3.sh [DEPS_DIR]          (default: ../ns3-cosim-deps next to the repository)
#
# Result:
#   $DEPS_DIR/sionna-env/      Python 3.12 venv with sionna-rt 1.2.0, pybind11, cppyy, cmake, ninja
#                              (ns-3 embeds this interpreter to call Sionna RT)
#   $DEPS_DIR/ns-3.49/         ns-3.49 with contrib/nr (5G-LENA v5.3) and the CoopUQ scenario in scratch/
#   $DEPS_DIR/env.sh           source it before running the co-simulator (sets NS3_DIR, DRJIT_LIBLLVM_PATH, ...)
#
# Versions (checked 2026-12): 5G-LENA v5.3 requires ns-3.49 (nr README, "supported versions" table). The Sionna
# RT channel model (ns3::SionnaRtChannelModel / ns3::SionnaRtSpectrumPropagationLossModel) is part of the ns-3
# spectrum module since ns-3.48 and is only compiled when the Python packages cppyy, sionna.rt and pybind11 are
# importable by the interpreter given to ./ns3 configure. ns-3 docs test it with sionna-rt 1.2.0 / Python 3.12.
# Without an NVIDIA GPU, Dr.Jit runs Sionna RT on the CPU through LLVM (DRJIT_LIBLLVM_PATH).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEPS=$(realpath -m "${1:-$REPO/../ns3-cosim-deps}")
NS3_VERSION=${NS3_VERSION:-ns-3.49}
NR_VERSION=${NR_VERSION:-v5.3}
JOBS=${JOBS:-$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))}
mkdir -p "$DEPS"
cd "$DEPS"

command -v uv >/dev/null || { echo "uv is required (https://docs.astral.sh/uv/)"; exit 1; }

# 1. Python 3.12 environment that ns-3 embeds (Sionna RT + build tools)
if [ ! -x sionna-env/bin/python ]; then
    uv venv --python 3.12 sionna-env
fi
VIRTUAL_ENV="$DEPS/sionna-env" uv pip install "sionna-rt==1.2.0" "pybind11==2.13.6" cppyy cmake ninja
PY="$DEPS/sionna-env/bin/python"

# 2. LLVM for Dr.Jit's CPU backend (only needed without a CUDA GPU)
LLVM_SO=${DRJIT_LIBLLVM_PATH:-$(ldconfig -p | awk '/libLLVM(-[0-9]+)?\.so/{print $NF; exit}')}
[ -n "$LLVM_SO" ] || echo "WARNING: no libLLVM found; Sionna RT needs a CUDA GPU or libLLVM (apt install llvm)"

# 3. ns-3 + nr
[ -d "$NS3_VERSION" ] || git clone --depth 1 --branch "$NS3_VERSION" https://gitlab.com/nsnam/ns-3-dev.git "$NS3_VERSION"
[ -d "$NS3_VERSION/contrib/nr" ] || git clone --depth 1 --branch "$NR_VERSION" https://gitlab.com/cttc-lena/nr.git "$NS3_VERSION/contrib/nr"

# 4. the CoopUQ scenario lives in the repository; link it into scratch/ so that ./ns3 builds it
ln -sf "$REPO/cosim/ns3/coopuq-nr-cosim.cc" "$NS3_VERSION/scratch/coopuq-nr-cosim.cc"

cat > env.sh <<EOF
# source this file before running the co-simulator
export NS3_DIR="$DEPS/$NS3_VERSION"
export COOPUQ_SIONNA_PY="$PY"
export DRJIT_LIBLLVM_PATH="$LLVM_SO"
export PATH="$DEPS/sionna-env/bin:\$PATH"
EOF
source env.sh

cd "$NS3_VERSION"
# --enable-python-bindings is needed even though we do not use the bindings: only then does ns-3's CMake
# look for the Python development headers that pybind11::embed (used by the Sionna RT model) compiles against.
"$PY" ./ns3 configure -G Ninja --build-profile=release --disable-werror \
    --enable-modules "nr;flow-monitor" --enable-examples --enable-python-bindings \
    --filter-module-examples-and-tests=spectrum 2>&1 | tee configure.log
grep -q "Sionna-RT support enabled" configure.log || { echo "ERROR: Sionna RT support was not enabled, see configure.log"; exit 1; }
"$PY" ./ns3 build -j "$JOBS" coopuq-nr-cosim
echo "done. source $DEPS/env.sh"
