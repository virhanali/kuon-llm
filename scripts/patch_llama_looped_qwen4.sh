#!/usr/bin/env bash
# Patch llama.cpp with the looped-Qwen4 recurrent-depth runtime (QWEN4_LOOP_PASSES).
#
# Both patches are required and must be applied in this order:
#   1. qwen4-loop-upstream.patch  - loop schedule over layers 20-23
#   2. qwen4-loop-mtp-fix.patch   - drops the MTP block from the layer count so the
#                                   loop guard (n_layer() == 40) accepts the GGUF
#
# Verified against llama.cpp tag b12977. Usage:
#   ./scripts/patch_llama_looped_qwen4.sh /path/to/llama.cpp
set -euo pipefail

LLAMA_DIR="${1:-}"
if [[ -z "$LLAMA_DIR" || ! -f "$LLAMA_DIR/src/models/qwen4exp.cpp" ]]; then
  echo "usage: $0 /path/to/llama.cpp" >&2
  exit 1
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCHES="$HERE/../patches"

for p in qwen4-loop-upstream.patch qwen4-loop-mtp-fix.patch; do
  echo ":: applying $p"
  git -C "$LLAMA_DIR" apply --check "$PATCHES/$p"
  git -C "$LLAMA_DIR" apply "$PATCHES/$p"
done

echo ":: verifying"
grep -q "configure_qwen4_loop" "$LLAMA_DIR/src/llama-model.cpp"
grep -q "n_layer_nextn = 0" "$LLAMA_DIR/src/models/qwen4exp.cpp"
echo "OK - both patches applied. Build with:"
echo "   cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release"
echo "   cmake --build build --target llama-server -j"
echo "Run with: QWEN4_LOOP_PASSES=3 ./build/bin/llama-server -m <model.gguf> ..."
