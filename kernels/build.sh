#!/usr/bin/env bash
# Build the XOR, RDP, and RS CUDA extensions in place. utils.load_extension
# prefers these builds over the prebuilt binaries in sm90/.
#
#   ./build.sh                     build for TORCH_CUDA_ARCH_LIST (default 9.0)
#   ./build.sh --update-prebuilt   also copy the builds over sm90/<name>.so
set -euo pipefail

cd "$(dirname "$0")"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"

rm -rf build/
rm -f ./*_kernel.cpython-*.so

python3 setup.py build_ext --inplace

if [[ "${1:-}" == "--update-prebuilt" ]]; then
    for name in xor_kernel rdp_kernel rs_kernel; do
        cp ./"${name}".cpython-*.so "sm90/${name}.so"
    done
    echo "Updated prebuilt binaries in sm90/"
fi
