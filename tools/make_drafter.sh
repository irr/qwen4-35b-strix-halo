#!/usr/bin/env bash
# Turn the RadixArk DFlash2 checkpoint (safetensors) into the Q4_K_M GGUF gufo loads.
#
#   tools/make_drafter.sh ~/models/Qwen4-35B-A3B-Dflash2 ~/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ~/models/qwen4
#
# 1. gufo's converter (added by the patches, tools/models/qwen4_35b_a3b/convert_dflash2.py) writes a BF16 GGUF and copies the
#    tokenizer from the target model's GGUF.
# 2. llama.cpp's llama-quantize makes it Q4_K_M (240 MB). LLAMA_CPP points at a llama.cpp checkout; without it the pinned
#    version is fetched into ./llama.cpp and only llama-quantize is built (CPU only, a few minutes).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRAFT_DIR="$(realpath "${1:?usage: make_drafter.sh <RadixArk drafter folder> <target model GGUF> <output folder>}")"
TARGET="$(realpath "${2:?target model GGUF (the first file if split)}")"
OUT="$(realpath -m "${3:?output folder}")"
GUFO_DIR="$(realpath -m "${GUFO_DIR:-${HERE}/gufo}")"
LLAMA_CPP="$(realpath -m "${LLAMA_CPP:-${HERE}/llama.cpp}")"
CONVERT="${GUFO_DIR}/tools/models/qwen4_35b_a3b/convert_dflash2.py"

[[ -f "${CONVERT}" ]] || { echo "no ${CONVERT}; run ./build.sh first (it applies the patches)" >&2; exit 1; }
if [[ ! -x "${LLAMA_CPP}/build/bin/llama-quantize" ]]; then
    if [[ ! -d "${LLAMA_CPP}/.git" ]]; then
        # the version this recipe's drafter was made with; it reproduces the same file byte for byte
        git init --quiet "${LLAMA_CPP}"
        git -C "${LLAMA_CPP}" fetch --quiet --depth 1 https://github.com/ggml-org/llama.cpp.git 4066b9d406ec1dd4f82809cd735f515adca607ce
        git -C "${LLAMA_CPP}" checkout --quiet FETCH_HEAD
    fi
    cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" -DGGML_NATIVE=ON -DLLAMA_CURL=OFF >/dev/null
    cmake --build "${LLAMA_CPP}/build" --target llama-quantize -j "$(nproc)"
fi
mkdir -p "${OUT}"
PYTHONPATH="${LLAMA_CPP}/gguf-py" python3 "${CONVERT}" "${DRAFT_DIR}" "${TARGET}" "${OUT}/Qwen4-35B-A3B-DFlash2-BF16.gguf"
"${LLAMA_CPP}/build/bin/llama-quantize" "${OUT}/Qwen4-35B-A3B-DFlash2-BF16.gguf" "${OUT}/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf" Q4_K_M
rm -f "${OUT}/Qwen4-35B-A3B-DFlash2-BF16.gguf"
ls -lh "${OUT}/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
