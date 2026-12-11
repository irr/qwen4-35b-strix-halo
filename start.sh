#!/usr/bin/env bash
# One-command, idempotent setup + launch of Qwen4-35B-A3B on Strix Halo.
# Serves the no-double-quant Q8_0 -> I4R128 recipe by default, or Unsloth UD-Q4_K_XL -> I4R128 with -q4.
#
#   ./start.sh                 # set up anything missing, start attached, wait for /ready, smoke-test
#   ./start.sh -q4             # same, using the UD-Q4_K_XL source/model instead of Q8_0
#   ./start.sh --think off     # extra args are forwarded through run.sh to `gufo serve llm`
#   DETACH=1 ./start.sh        # start detached and return after the smoke test
#   FORCE_BUILD=1 ./start.sh   # re-run ./build.sh even when the gufo binary already exists
#   NO_TEST=1 ./start.sh       # start/wait but skip the haiku smoke test
#
# Binding 0.0.0.0 exposes an unauthenticated API; use only on a trusted network.
#
# All model artifacts live under ./models (Q8_0 and -q4 caches can coexist):
#   Q8_0/Qwen4-35B-A3B-Q8_0-0000{1,2}-of-00002.gguf   downloaded source (~60 GB)
#   Qwen4-35B-A3B-Q8_0-I4R128.gguf                     converted model (~42.5 GB)
#   UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf  downloaded source with -q4 (~36 GB)
#   Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf               converted model with -q4 (~31.5 GB)
#   Qwen4-35B-A3B-Dflash2/                             RadixArk drafter checkpoint
#   Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf                  converted drafter (~240 MB)
#   mmproj-BF16.gguf                                   vision projector (~903 MB)
#
# Environment:
#   MODELS           model directory (default ./models)
#   MODEL / DRAFT / MMPROJ  override individual artifact paths (-q4 overrides MODEL)
#   FORCE_BUILD      1 reruns build.sh (default 0)
#   PORT / BIND      listen address (default 8000 / 0.0.0.0)
#   NAME             container name (default qwen4-strix-halo)
#   DETACH           0 stays attached after the smoke test; 1 returns immediately (default 0)
#   STARTUP_TIMEOUT  seconds to wait for /ready (default 900)
#   NO_TEST          1 skips the smoke test (default 0)
#   DF_BASE / DF_ROW DFlash2 verify width (default 0.95 / 0.50)
#   HF_REV           pinned Unsloth revision
#
# Re-running is safe: finished artifacts and a running server are reused.
# Downloads run through `uvx --from huggingface_hub hf`, so only `uv` is required on the host.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}"

MODELS="${MODELS:-${HERE}/models}"
HF_REV="${HF_REV:-85a51187d937d87d799be9a10fa30732ee31432c}"

# -q4 selects the UD-Q4_K_XL source; strip it so it is not forwarded to gufo.
Q4=0
ARGS=()
for arg in "$@"; do
    case "${arg}" in
        -q4 | --q4) Q4=1 ;;
        *) ARGS+=("${arg}") ;;
    esac
done
set -- ${ARGS[@]+"${ARGS[@]}"}

# Q8_* name the selected source shards (Q4 mode points them at UD-Q4_K_XL).
Q8_DIR="${MODELS}/Q8_0"
Q8_FIRST="${Q8_DIR}/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
Q8_LAST="${Q8_DIR}/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
SRC_INCLUDE='Q8_0/*'
SRC_LABEL='Q8_0'
SRC_SIZE_GB=60
OUT_SIZE_GB=42.5
FREE_WARN_GB=120
FREE_NEED_GB=105

if (( Q4 )); then
    Q8_DIR="${MODELS}/UD-Q4_K_XL"
    Q8_FIRST="${Q8_DIR}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    Q8_LAST="${Q8_DIR}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
    MODEL="${MODELS}/Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf"
    SRC_INCLUDE='UD-Q4_K_XL/*'
    SRC_LABEL='UD-Q4_K_XL'
    SRC_SIZE_GB=36
    OUT_SIZE_GB=31.5
    FREE_WARN_GB=80
    FREE_NEED_GB=70
else
    MODEL="${MODEL:-${MODELS}/Qwen4-35B-A3B-Q8_0-I4R128.gguf}"
fi

DRAFTER_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFTER_SRC="${MODELS}/Qwen4-35B-A3B-Dflash2"
DRAFT="${DRAFT:-${MODELS}/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf}"
MMPROJ="${MMPROJ:-${MODELS}/mmproj-BF16.gguf}"

GUFO_DIR="${GUFO_DIR:-${HERE}/gufo}"
GUFO_BIN="${GUFO_DIR}/build/strix-halo/gufo"
CONVERTER="${HERE}/tools/gguf_to_i4r128"
CONVERTER_SRC="${HERE}/tools/gguf_to_i4r128.cpp"
LLAMA_CPP="${LLAMA_CPP:-${HERE}/llama.cpp}"

PORT="${PORT:-8000}"
BIND="${BIND:-0.0.0.0}"
NAME="${NAME:-qwen4-strix-halo}"
DETACH="${DETACH:-0}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-900}"
NO_TEST="${NO_TEST:-0}"
DF_BASE="${DF_BASE:-0.95}"
DF_ROW="${DF_ROW:-0.50}"

export PORT BIND NAME DETACH DF_BASE DF_ROW GUFO_DIR LLAMA_CPP

log()  { printf '[start] %s\n' "$*"; }
warn() { printf '[start] warning: %s\n' "$*" >&2; }
die()  { printf '[start] error: %s\n' "$*" >&2; exit 1; }

need() {
    command -v "$1" >/dev/null 2>&1 || die "missing required command: $1"
}

rel() { printf '%s' "${1#"${HERE}"/}"; }

hf_download() {
    uvx --from huggingface_hub hf download "$@"
}

# ---------------------------------------------------------------- preflight

need docker
need curl
(( STARTUP_TIMEOUT > 0 )) || die "STARTUP_TIMEOUT must be positive"

need_hf=0
if [[ ! -s "${MODEL}" ]] && { [[ ! -s "${Q8_FIRST}" ]] || [[ ! -s "${Q8_LAST}" ]]; }; then
    need_hf=1
fi
[[ -s "${DRAFT}" ]] || need_hf=1
[[ -s "${MMPROJ}" ]] || need_hf=1

if (( need_hf )); then
    need uvx
fi

if [[ ! -s "${MODEL}" ]]; then
    need g++
fi
if [[ ! -s "${DRAFT}" ]]; then
    need python3
    need cmake
    need git
fi

mkdir -p "${MODELS}" "${Q8_DIR}"

if [[ ! -s "${MODEL}" || ! -s "${DRAFT}" || ! -s "${MMPROJ}" ]]; then
    avail_kb="$(df -Pk "${MODELS}" | awk 'NR==2 {print $4}')"
    min_free_kb=$(( FREE_WARN_GB * 1024 * 1024 ))
    if [[ -n "${avail_kb}" ]] && (( avail_kb < min_free_kb )); then
        warn "less than ${FREE_WARN_GB} GiB free on $(rel "${MODELS}"); the ${SRC_LABEL} download + conversion needs roughly ${FREE_NEED_GB} GiB"
    fi
fi

# ---------------------------------------------------------------- 1. build

if [[ ! -x "${GUFO_BIN}" || "${FORCE_BUILD:-0}" == "1" ]]; then
    log "building patched gufo (first run pulls ~4.5 GB of toolchain and takes ~5 min)"
    "${HERE}/build.sh"
else
    log "gufo binary present: $(rel "${GUFO_BIN}")"
fi
[[ -x "${GUFO_BIN}" ]] || die "build finished but ${GUFO_BIN} is missing"
[[ -f "${GUFO_DIR}/tools/models/qwen4_35b_a3b/convert_dflash2.py" ]] \
    || die "gufo patches are not applied; run ./build.sh"

# ---------------------------------------------------------------- 2. source

if [[ ! -s "${MODEL}" ]]; then
    if [[ ! -s "${Q8_FIRST}" || ! -s "${Q8_LAST}" ]]; then
        log "downloading Unsloth ${SRC_LABEL} GGUF (~${SRC_SIZE_GB} GB) into $(rel "${Q8_DIR}")"
        hf_download unsloth/Qwen4-35B-A3B-GGUF --revision "${HF_REV}" \
            --include "${SRC_INCLUDE}" --local-dir "${MODELS}"
    else
        log "${SRC_LABEL} shards present"
    fi
    [[ -s "${Q8_FIRST}" && -s "${Q8_LAST}" ]] \
        || die "${SRC_LABEL} download incomplete: ${Q8_FIRST} and ${Q8_LAST} are required"
else
    log "converted model present: $(rel "${MODEL}")"
    # make_drafter.sh copies the tokenizer from the first source shard.
    if [[ ! -s "${DRAFT}" && ! -s "${Q8_FIRST}" ]]; then
        log "downloading the first ${SRC_LABEL} shard (tokenizer source for the drafter)"
        hf_download unsloth/Qwen4-35B-A3B-GGUF --revision "${HF_REV}" \
            --include "${SRC_LABEL}/$(basename "${Q8_FIRST}")" --local-dir "${MODELS}"
    fi
fi

# ---------------------------------------------------------------- 3. I4R128

if [[ ! -s "${MODEL}" ]]; then
    if [[ ! -x "${CONVERTER}" || "${CONVERTER_SRC}" -nt "${CONVERTER}" ]]; then
        log "building tools/gguf_to_i4r128"
        g++ -O3 -march=native -std=c++20 -pthread "${CONVERTER_SRC}" -o "${CONVERTER}"
    fi

    partial="${MODEL}.partial"
    log "converting ${SRC_LABEL} routed experts to I4R128 (~1 min, ~${OUT_SIZE_GB} GB output)"
    rm -f "${partial}"
    "${CONVERTER}" "${partial}" "${Q8_FIRST}" "${Q8_LAST}"
    mv -f "${partial}" "${MODEL}"
    log "wrote $(rel "${MODEL}")"
fi

# ---------------------------------------------------------------- 4. drafter

if [[ ! -s "${DRAFT}" ]]; then
    [[ -s "${Q8_FIRST}" ]] || die "first ${SRC_LABEL} shard missing: ${Q8_FIRST}"
    log "downloading RadixArk DFlash2 checkpoint into $(rel "${DRAFTER_SRC}")"
    hf_download "${DRAFTER_REPO}" --local-dir "${DRAFTER_SRC}"

    stage="${MODELS}/.drafter-tmp"
    rm -rf "${stage}"
    log "converting drafter to Q4_K_M (first run builds llama-quantize)"
    "${HERE}/tools/make_drafter.sh" "${DRAFTER_SRC}" "${Q8_FIRST}" "${stage}"

    produced="${stage}/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
    [[ -s "${produced}" ]] || die "make_drafter.sh did not produce ${produced}"
    mv -f "${produced}" "${DRAFT}"
    rm -rf "${stage}"
    log "wrote $(rel "${DRAFT}")"
else
    log "drafter present: $(rel "${DRAFT}")"
fi

# ---------------------------------------------------------------- 5. vision

if [[ ! -s "${MMPROJ}" ]]; then
    log "downloading vision projector mmproj-BF16.gguf (~903 MB)"
    hf_download unsloth/Qwen4-35B-A3B-GGUF --revision "${HF_REV}" \
        --include 'mmproj-BF16.gguf' --local-dir "${MODELS}"
fi
[[ -s "${MMPROJ}" ]] || die "vision projector download failed: ${MMPROJ}"
log "vision projector present: $(rel "${MMPROJ}")"

# ---------------------------------------------------------------- 6. serve

PROBE_HOST="${BIND}"
case "${BIND}" in
    0.0.0.0 | :: | "[::]") PROBE_HOST=127.0.0.1 ;;
esac
READY_URL="http://${PROBE_HOST}:${PORT}/ready"

is_ready() { curl -sf --max-time 2 "${READY_URL}" >/dev/null 2>&1; }
container_running() { docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${NAME}"; }
container_state() { docker inspect -f '{{.State.Running}}' "${NAME}" 2>/dev/null || true; }
container_serves_model() {
    docker inspect -f '{{join .Config.Cmd " "}}' "${NAME}" 2>/dev/null \
        | grep -Fq -- "$(basename "${MODEL}")"
}
dump_logs() {
    if [[ -n "$(container_state)" ]]; then
        docker logs --tail 50 "${NAME}" 2>&1 || true
    else
        warn "container ${NAME} is already gone; re-run with DETACH=1 to keep its logs"
    fi
}

case "${BIND}" in
    0.0.0.0 | :: | "[::]")
        warn "binding ${BIND}: the API has no authentication; use only on a trusted network"
        ;;
esac

started=0
server_pid=""
stop_server() {
    if [[ -n "${server_pid}" ]]; then
        kill "${server_pid}" 2>/dev/null || true
        wait "${server_pid}" 2>/dev/null || true
    fi
}
on_signal() { stop_server; exit 130; }
trap on_signal INT TERM
trap stop_server EXIT

# A container left over from the other recipe must not be mistaken for this one.
reuse=0
if container_running && ! container_serves_model; then
    log "container ${NAME} is serving a different model; recreating it for $(basename "${MODEL}")"
    docker rm -f "${NAME}" >/dev/null 2>&1 || true
fi

if is_ready && container_running; then
    log "server already ready on ${PROBE_HOST}:${PORT}"
    reuse=1
elif container_running; then
    log "container ${NAME} already running; waiting for ${READY_URL}"
    reuse=1
elif is_ready; then
    die "port ${PORT} is already served by a process outside container ${NAME}; stop it or set PORT"
fi

if (( ! reuse )); then
    log "starting gufo on ${BIND}:${PORT} (DETACH=${DETACH})"
    docker rm -f "${NAME}" >/dev/null 2>&1 || true
    if [[ "${DETACH}" == "1" ]]; then
        MODEL="${MODEL}" DRAFT="${DRAFT}" MMPROJ="${MMPROJ}" "${HERE}/run.sh" "$@"
    else
        MODEL="${MODEL}" DRAFT="${DRAFT}" MMPROJ="${MMPROJ}" "${HERE}/run.sh" "$@" &
        server_pid=$!
    fi
    started=1
fi

if ! is_ready; then
    log "waiting up to ${STARTUP_TIMEOUT}s for ${READY_URL}"
    deadline=$((SECONDS + STARTUP_TIMEOUT))
    while ! is_ready; do
        if (( SECONDS >= deadline )); then
            dump_logs
            die "server did not become ready within ${STARTUP_TIMEOUT}s"
        fi
        if (( started )); then
            if [[ -n "${server_pid}" ]]; then
                # run.sh execs docker run; while that process is alive the container may not exist yet.
                if ! kill -0 "${server_pid}" 2>/dev/null; then
                    dump_logs
                    die "gufo process exited before becoming ready"
                fi
            else
                state="$(container_state)"
                if [[ -n "${state}" && "${state}" != "true" ]]; then
                    dump_logs
                    die "gufo container exited before becoming ready"
                fi
            fi
        fi
        sleep 2
    done
fi
log "server ready at http://${PROBE_HOST}:${PORT}"

# ---------------------------------------------------------------- 7. test

if [[ "${NO_TEST}" == "1" ]]; then
    log "NO_TEST=1: skipping smoke test"
else
    log "running smoke test"
    test_url="http://${PROBE_HOST}:${PORT}/v1/chat/completions"
    payload='{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Write a haiku about GPUs."}],"chat_template_kwargs":{"enable_thinking":false}}'
    if ! response="$(curl -sS --fail-with-body --max-time 300 "${test_url}" \
        -H 'Content-Type: application/json' -d "${payload}")"; then
        printf '%s\n' "${response:-}" >&2
        die "smoke test request failed"
    fi
    if command -v python3 >/dev/null 2>&1 && printf '%s' "${response}" | python3 -m json.tool >/dev/null 2>&1; then
        printf '%s' "${response}" | python3 -m json.tool
    else
        printf '%s\n' "${response}"
    fi
    log "OK"
fi

if [[ -n "${server_pid}" ]]; then
    log "server attached on ${PROBE_HOST}:${PORT}; press Ctrl-C to stop"
    wait "${server_pid}" || true
fi
