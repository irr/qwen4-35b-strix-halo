#!/usr/bin/env bash
# Serve Qwen4-35B-A3B on an AMD Strix Halo APU (Ryzen AI Max+ 395 / Radeon 8060S, gfx1151) with the gufo build from build.sh.
# Stop it with Ctrl-C (or `docker stop qwen4-strix-halo`).
#
#   MODEL=~/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf DRAFT=~/models/qwen4/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf ./run.sh
#   MODEL=... DRAFT=... PORT=8083 BIND=0.0.0.0 SESSIONS=2 ./run.sh      # any gufo flag can follow, e.g. ./run.sh --think on
#
# MODEL     the model GGUF: the I4R128 file made by tools/gguf_to_i4r128, or an unconverted GGUF (the first file if split)
# DRAFT     the DFlash2 drafter GGUF (required for SPEC=dflash2)
# SPEC      how tokens are drafted: dflash2 (default), mtp (needs MTP) or off
# MTP       the MTP draft GGUF, for SPEC=mtp
# MMPROJ    optional vision projector GGUF (mmproj-BF16.gguf); gufo also auto-loads one next to MODEL
# PORT      port (default 8000); BIND address (default 127.0.0.1; there is no API key)
# SESSIONS  requests served at once (default 4); more queue
# LEN       context per request (default 262144; native limit 1048576, e.g. LEN=1048576 SESSIONS=1)
# DF_BASE / DF_ROW  how wide DFlash2 verifies (default 0.95 / 0.50, tuned for UD-Q4_K_XL-I4R128; 0.85 / 0.45 for Q4_K_M-I4R128;
#           1.0 / 1.0 is gufo's own setting)
# GUFO_DIR  where build.sh put gufo (default ./gufo)
# NAME      container name (default qwen4-strix-halo)
# DETACH    1 runs the container in the background and restarts it with Docker (default 0)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="$(realpath "${MODEL:?set MODEL to the model GGUF}")"
SPEC="${SPEC:-dflash2}"
PORT="${PORT:-8000}"
BIND="${BIND:-127.0.0.1}"
SESSIONS="${SESSIONS:-4}"
LEN="${LEN:-262144}"
DF_BASE="${DF_BASE:-0.95}"
DF_ROW="${DF_ROW:-0.50}"
GUFO_DIR="$(realpath -m "${GUFO_DIR:-${HERE}/gufo}")"
NAME="${NAME:-qwen4-strix-halo}"
NIX_IMAGE="nixos/nix@sha256:746280551ddc1c72177d1a597c05eacac86dfaa18d5d649bf86411278bcd5470"
NIX_VOLUME="${NIX_VOLUME:-gufo-nix-store}"
BUILD=build/strix-halo

[[ -x "${GUFO_DIR}/${BUILD}/gufo" ]] || { echo "no gufo binary in ${GUFO_DIR}/${BUILD}; run ./build.sh first" >&2; exit 1; }
[[ -f "${MODEL}" ]] || { echo "MODEL: no such file ${MODEL}" >&2; exit 1; }
mounts=(-v "$(dirname "${MODEL}"):/models/model:ro")
args=(--model "/models/model/$(basename "${MODEL}")")
case "${SPEC}" in
    dflash2)
        DRAFT="$(realpath "${DRAFT:?set DRAFT to the DFlash2 GGUF, or use SPEC=off}")"
        mounts+=(-v "$(dirname "${DRAFT}"):/models/draft:ro")
        args+=(--speculative dflash2 --dflash-model "/models/draft/$(basename "${DRAFT}")") ;;
    mtp)
        MTP="$(realpath "${MTP:?set MTP to the MTP draft GGUF}")"
        mounts+=(-v "$(dirname "${MTP}"):/models/mtp:ro")
        args+=(--speculative mtp --mtp-model "/models/mtp/$(basename "${MTP}")") ;;
    off) args+=(--speculative off) ;;
    *) echo "SPEC: dflash2, mtp or off" >&2; exit 1 ;;
esac
if [[ -n "${MMPROJ:-}" ]]; then
    MMPROJ="$(realpath "${MMPROJ}")"
    [[ -f "${MMPROJ}" ]] || { echo "MMPROJ: no such file ${MMPROJ}" >&2; exit 1; }
    mounts+=(-v "$(dirname "${MMPROJ}"):/models/mmproj:ro")
    args+=(--mmproj "/models/mmproj/$(basename "${MMPROJ}")")
fi

mode=(--rm)
if [[ "${DETACH:-0}" == "1" ]]; then
    docker rm -f "${NAME}" >/dev/null 2>&1 || true
    mode=(-d --restart unless-stopped)
fi

kfd_gid="$(stat -c '%g' /dev/kfd)"
groups=(--group-add "${kfd_gid}")
if [[ -e /dev/dri/renderD128 ]]; then
    dri_gid="$(stat -c '%g' /dev/dri/renderD128)"
    [[ "${dri_gid}" == "${kfd_gid}" ]] || groups+=(--group-add "${dri_gid}")
fi

exec docker run "${mode[@]}" --name "${NAME}" --network host \
    --device /dev/kfd --device /dev/dri "${groups[@]}" \
    --ipc=host --ulimit memlock=-1:-1 \
    -v "${NIX_VOLUME}:/nix:ro" \
    -v "${GUFO_DIR}:/work:ro" \
    "${mounts[@]}" \
    -e GUFO_DFLASH2_BASE_SCALE="${DF_BASE}" -e GUFO_DFLASH2_ROW_SCALE="${DF_ROW}" \
    "${NIX_IMAGE}" \
    sh -euc '. /work/'"${BUILD}"'/rocr_env.sh; export LD_LIBRARY_PATH="${GUFO_ROCR_LIB}"; exec /work/'"${BUILD}"'/gufo "$@"' -- \
    serve llm "${args[@]}" \
    --host "${BIND}" --port "${PORT}" \
    --sessions "${SESSIONS}" --context "${LEN}" \
    "$@"
