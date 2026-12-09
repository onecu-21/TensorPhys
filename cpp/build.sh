#!/usr/bin/env bash
# Build with Intel oneAPI DPC++ (Linux x86_64). Output: cpp/build/tensorphys
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v icpx >/dev/null; then
  set +u; source /opt/intel/oneapi/setvars.sh >/dev/null; set -u
fi
mkdir -p build
icpx -fsycl -O3 -std=c++17 -static-intel tensorphys.cpp -o build/tensorphys
