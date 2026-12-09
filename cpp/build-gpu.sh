#!/usr/bin/env bash
# Multi-target build: SPIR-V (Intel GPU/CPU) + NVIDIA sm_120 (RTX 50 series). Output: cpp/build/tensorphys-cuda
#
# Needs (WSL/Linux, no root):
#   ~/dpcpp-nightly   unpacked sycl_linux.tar.gz from a github.com/intel/llvm nightly release (it bundles the CUDA adapter)
#   ~/cuda-tools      unpacked wheels nvidia-cuda-nvcc + nvidia-nvvm (provide ptxas and libdevice), layout nvidia/cu13/
# Run with:  LD_LIBRARY_PATH=~/dpcpp-nightly/lib ONEAPI_DEVICE_SELECTOR=cuda:gpu cpp/build/tensorphys-cuda weights.json
set -euo pipefail
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$HOME/dpcpp-nightly/lib" PATH="$HOME/dpcpp-nightly/bin:$HOME/cuda-tools/nvidia/cu13/bin:$PATH"
mkdir -p build
clang++ -fsycl -O3 -std=c++17 -fsycl-targets=spir64,nvptx64-nvidia-cuda \
  --cuda-path="$HOME/cuda-tools/nvidia/cu13" \
  -Xsycl-target-backend=nvptx64-nvidia-cuda --cuda-gpu-arch=sm_120 \
  tensorphys.cpp -o build/tensorphys-cuda
