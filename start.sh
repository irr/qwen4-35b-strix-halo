#!/usr/bin/env bash
# One-command, idempotent setup + launch of Qwen4-35B-A3B on Strix Halo.
# Serves ukisai's Swift-Qwen4-35B-A3B derivative (Q8_0 -> I4R128) by default, the original model from
# Unsloth's Q8_0 source with --base, from Unsloth's UD-Q4_K_XL source with --base-q4, or OS-Software's
# Swift-Qwen4-35B-A3B-Uncensored-Heretic from its UD-Q4_K_XL source with --uncensored.
#
#   ./start.sh [--swift | --base | --base-q4 | --uncensored] [gufo options]
#   ./start.sh --help                                          # flags and environment variables (usage below)
#
# All model artifacts live under ./models (the four recipe caches can coexist):
#   swift/Q8_0/Swift-Qwen4-35B-A3B-Q8_0-0000{1,2}-of-00002.gguf  downloaded source (~60 GB)
#   swift/Swift-Qwen4-35B-A3B-Q8_0-I4R128.gguf                   converted model (~42.5 GB)
#   swift/mmproj-BF16.gguf                                       vision projector (~903 MB)
#   Q8_0/Qwen4-35B-A3B-Q8_0-0000{1,2}-of-00002.gguf              downloaded source with --base (~60 GB)
#   Qwen4-35B-A3B-Q8_0-I4R128.gguf                               converted model with --base (~42.5 GB)
#   UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf  downloaded source with --base-q4 (~36 GB)
#   Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf                         converted model with --base-q4 (~31.5 GB)
#   swift-uncensored/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-0000{1,2}-of-00002.gguf
#                                                                downloaded source with --uncensored (~36 GB)
#   swift-uncensored/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-I4R128.gguf
#                                                                converted model with --uncensored (~31.5 GB)
#   swift-uncensored/mmproj-Qwen4-35B-A3B-BF16.gguf              vision projector with --uncensored (~903 MB)
#   Qwen4-35B-A3B-Dflash2/                                       RadixArk drafter checkpoint
#   Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf                            converted drafter (~240 MB)
#   mmproj-BF16.gguf                                             vision projector with --base and --base-q4 (~903 MB)
#
# Re-running is safe: finished artifacts and a running server for the selected model and context are reused.
# Downloads run through `uvx --from huggingface_hub hf`, so only `uv` is required on the host.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}"

MODELS="${MODELS:-${HERE}/models}"
HF_REV="${HF_REV:-85a51187d937d87d799be9a10fa30732ee31432c}"
SWIFT_REV="${SWIFT_REV:-660ec6cb76afef682697c24d03c331ee2d9c0d05}"
UNCENSORED_REV="${UNCENSORED_REV:-6e756eda6afacf513878395e435ba72364288f1d}"

# ./start.sh --help: the flags and environment variables this script reads. gufo's own options are not
# listed here; anything this script does not consume is forwarded to `gufo serve llm`.
usage() {
    cat <<'EOF'
Usage: ./start.sh [--swift | --base | --base-q4 | --uncensored] [gufo options]

Sets up whatever is missing, starts gufo, waits for /ready and runs a haiku smoke test.
Re-running is safe: finished artifacts and a running server for the selected model and context are reused.

Flags (consumed by start.sh):
  --swift        ukisai's Swift-Qwen4-35B-A3B, Q8_0 -> I4R128 (~60 GB download, ~42.5 GB model), served
                 as Swift-Qwen4-35B-A3B. This is the default.
  --base         the original Qwen4-35B-A3B from Unsloth's Q8_0 source, -> I4R128 (~60 GB download,
                 ~42.5 GB model), served as Qwen4-35B-A3B
  --base-q4      the original Qwen4-35B-A3B from Unsloth's UD-Q4_K_XL source, -> I4R128 (~36 GB
                 download, ~31.5 GB model), served as Qwen4-35B-A3B
  --uncensored   OS-Software's Swift-Qwen4-35B-A3B-Uncensored-Heretic from its UD-Q4_K_XL source,
                 -> I4R128 (~36 GB download, ~31.5 GB model), served as
                 Swift-Qwen4-35B-A3B-Uncensored-Heretic
  --1M           1048576-token context per session, the model's native limit. This is the default.
  --256k         262144-token context per session
  -h, --help     print this help and exit
  Use at most one recipe flag, and at most one of --1M and --256k. Any other option is forwarded
  through run.sh to `gufo serve llm`, e.g. --think off.

Environment:
  MODELS            model directory (default ./models)
  MODEL             a model GGUF of your own. Without a recipe flag it is served as-is, named as the file names
                    itself; with a recipe flag the flag's model is used instead
  DRAFT             the DFlash2 drafter GGUF (default models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf)
  MMPROJ            the vision projector GGUF (default mmproj-BF16.gguf of the selected recipe;
                    mmproj-Qwen4-35B-A3B-BF16.gguf with --uncensored)
  FORCE_BUILD       1 re-runs build.sh even when the gufo binary exists (default 0)
  PORT              listen port (default 8000)
  BIND              listen address (default 0.0.0.0; the API has no authentication, so only bind 0.0.0.0
                    on a trusted network)
  NAME              container name (default qwen4-strix-halo)
  DETACH            1 starts detached and returns after the smoke test; 0 stays attached (default 0)
  STARTUP_TIMEOUT   seconds to wait for /ready (default 900)
  NO_TEST           1 skips the smoke test (default 0)
  DF_BASE / DF_ROW  DFlash2 verify width (default 0.95 / 0.50)
  HF_REV            pinned Unsloth revision (--base and --base-q4)
  SWIFT_REV         pinned ukisai Swift-Qwen4-35B-A3B-GGUF revision (default and --swift)
  UNCENSORED_REV    pinned OS-Software Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF revision (--uncensored)
  GUFO_DIR          gufo checkout holding the build.sh result (default ./gufo)
  LLAMA_CPP         llama.cpp checkout used to build llama-quantize for the drafter (default ./llama.cpp)

  SESSIONS, LEN, SPEC and MTP are read by run.sh only; see the top of run.sh. LEN reaches it unchanged
  unless --1M or --256k is given, and defaults to 1048576 when unset.
EOF
    exit 0
}
# --swift, --base, --base-q4 and --uncensored select the recipe; strip them and the context flags so they
# are not forwarded to gufo.
SWIFT=0
BASE=0
BASE_Q4=0
UNCENSORED=0
OLD_Q4=0
ONE_M=0
CTX_256K=0
ARGS=()
for arg in "$@"; do
    case "${arg}" in
        --swift) SWIFT=1 ;;
        --base) BASE=1 ;;
        --base-q4) BASE_Q4=1 ;;
        --uncensored) UNCENSORED=1 ;;
        --1M) ONE_M=1 ;;
        --256k) CTX_256K=1 ;;
        -q4 | --q4) OLD_Q4=1 ;;
        -h | --help) usage ;;
        *) ARGS+=("${arg}") ;;
    esac
done
set -- ${ARGS[@]+"${ARGS[@]}"}

# --1M is the default: the model's native context limit. --256k lowers the context to 262144. run.sh
# reads it as LEN: a flag wins over a LEN of your own, which wins over the default.
if (( CTX_256K )); then
    export LEN=262144
elif (( ONE_M )) || [[ -z "${LEN:-}" ]]; then
    export LEN=1048576
fi

# SRC_* describe the downloaded source and Q8_* name its shards. The values are the default (Swift) recipe;
# --base and --base-q4 point them at their own.
SRC_REPO='ukisai/Swift-Qwen4-35B-A3B-GGUF'
SRC_REV="${SWIFT_REV}"
DL_DIR="${MODELS}/swift"   # hf download --local-dir for this recipe
Q8_DIR="${DL_DIR}/Q8_0"
Q8_FIRST="${Q8_DIR}/Swift-Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
Q8_LAST="${Q8_DIR}/Swift-Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
SRC_DIR='Q8_0'       # directory of the source inside SRC_REPO
SRC_INCLUDE="${SRC_DIR}/*"
SRC_LABEL='Swift Q8_0'
SRC_SIZE_GB=60
OUT_SIZE_GB=42.5
FREE_WARN_GB=120
FREE_NEED_GB=105
MMPROJ_SRC='mmproj-BF16.gguf'
# The model ID gufo exposes; without --served-model-name it names the model after the GGUF's general.name.
SERVED_NAME='Swift-Qwen4-35B-A3B'
# 1 when the selected recipe names the model and therefore the model ID; 0 when MODEL names a file of the
# caller's own, which keeps the name stored in the file.
RECIPE_MODEL=1
SWIFT_MODEL="${DL_DIR}/Swift-Qwen4-35B-A3B-Q8_0-I4R128.gguf"

if (( BASE )); then
    SRC_REPO='unsloth/Qwen4-35B-A3B-GGUF'
    SRC_REV="${HF_REV}"
    DL_DIR="${MODELS}"
    Q8_DIR="${DL_DIR}/Q8_0"
    Q8_FIRST="${Q8_DIR}/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
    Q8_LAST="${Q8_DIR}/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
    SRC_LABEL='Q8_0'
    MODEL="${DL_DIR}/Qwen4-35B-A3B-Q8_0-I4R128.gguf"
    SERVED_NAME='Qwen4-35B-A3B'
elif (( BASE_Q4 )); then
    SRC_REPO='unsloth/Qwen4-35B-A3B-GGUF'
    SRC_REV="${HF_REV}"
    DL_DIR="${MODELS}"
    Q8_DIR="${DL_DIR}/UD-Q4_K_XL"
    Q8_FIRST="${Q8_DIR}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    Q8_LAST="${Q8_DIR}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
    SRC_DIR='UD-Q4_K_XL'
    SRC_INCLUDE='UD-Q4_K_XL/*'
    SRC_LABEL='UD-Q4_K_XL'
    SRC_SIZE_GB=36
    OUT_SIZE_GB=31.5
    FREE_WARN_GB=80
    FREE_NEED_GB=70
    MODEL="${DL_DIR}/Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf"
    SERVED_NAME='Qwen4-35B-A3B'
elif (( UNCENSORED )); then
    SRC_REPO='OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF'
    SRC_REV="${UNCENSORED_REV}"
    DL_DIR="${MODELS}/swift-uncensored"
    Q8_DIR="${DL_DIR}"
    Q8_FIRST="${Q8_DIR}/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-00001-of-00002.gguf"
    Q8_LAST="${Q8_DIR}/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-00002-of-00002.gguf"
    SRC_DIR=''
    SRC_INCLUDE='Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-*'
    SRC_LABEL='Swift Heretic UD-Q4_K_XL'
    SRC_SIZE_GB=36
    OUT_SIZE_GB=31.5
    FREE_WARN_GB=80
    FREE_NEED_GB=70
    MODEL="${DL_DIR}/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-I4R128.gguf"
    SERVED_NAME='Swift-Qwen4-35B-A3B-Uncensored-Heretic'
    MMPROJ_SRC='mmproj-Qwen4-35B-A3B-BF16.gguf'
elif (( SWIFT )); then
    MODEL="${SWIFT_MODEL}"
else
    # No recipe flag: a MODEL from the environment is served as it is; otherwise the default recipe's model.
    if [[ -n "${MODEL:-}" && "${MODEL}" != "${SWIFT_MODEL}" ]]; then
        RECIPE_MODEL=0
    else
        MODEL="${SWIFT_MODEL}"
    fi
fi

DRAFTER_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFTER_SRC="${MODELS}/Qwen4-35B-A3B-Dflash2"
DRAFT="${DRAFT:-${MODELS}/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf}"
MMPROJ="${MMPROJ:-${DL_DIR}/${MMPROJ_SRC}}"

GUFO_DIR="${GUFO_DIR:-${HERE}/gufo}"
GUFO_BIN="${GUFO_DIR}/build/strix-halo/gufo"
CONVERTER="${HERE}/tools/gguf_to_i4r128"
CONVERTER_SRC="${HERE}/tools/gguf_to_i4r128.cpp"
LLAMA_CPP="${LLAMA_CPP:-${HERE}/llama.cpp}"

PORT="${PORT:-8000}"
BIND="${BIND:-192.168.1.191}"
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

# Path of a source file inside SRC_REPO; SRC_DIR is empty for repositories that keep files at the root.
src_member() {
    if [[ -n "${SRC_DIR}" ]]; then printf '%s/%s' "${SRC_DIR}" "$1"
    else printf '%s' "$1"; fi
}

hf_download() {
    uvx --from huggingface_hub hf download "$@"
}

# ---------------------------------------------------------------- preflight

# -q4 was renamed.
if (( OLD_Q4 )); then
    die "-q4 is now --base-q4, the original model from Unsloth's UD-Q4_K_XL source"
fi
# Each recipe flag names its own model, so at most one of them can apply.
if (( SWIFT + BASE + BASE_Q4 + UNCENSORED > 1 )); then
    die "use at most one of --swift, --base, --base-q4 and --uncensored"
fi
# --1M and --256k name different contexts, so at most one of them can apply.
if (( ONE_M && CTX_256K )); then
    die "use at most one of --1M and --256k"
fi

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
        log "downloading ${SRC_LABEL} GGUF (~${SRC_SIZE_GB} GB) from ${SRC_REPO} into $(rel "${Q8_DIR}")"
        hf_download "${SRC_REPO}" --revision "${SRC_REV}" \
            --include "${SRC_INCLUDE}" --local-dir "${DL_DIR}"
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
        hf_download "${SRC_REPO}" --revision "${SRC_REV}" \
            --include "$(src_member "$(basename "${Q8_FIRST}")")" --local-dir "${DL_DIR}"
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
    log "downloading vision projector ${MMPROJ_SRC} (~903 MB) from ${SRC_REPO} into $(rel "${DL_DIR}")"
    hf_download "${SRC_REPO}" --revision "${SRC_REV}" \
        --include "${MMPROJ_SRC}" --local-dir "${DL_DIR}"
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
    # run.sh passes `--model /models/model/<file>`; match that whole argument, since a bare file name would
    # also match inside Swift-Qwen4-35B-A3B-Q8_0-I4R128.gguf when Qwen4-35B-A3B-Q8_0-I4R128.gguf is selected.
    docker inspect -f '{{join .Config.Cmd " "}}' "${NAME}" 2>/dev/null \
        | grep -Fq -- "--model /models/model/$(basename "${MODEL}") "
}
container_serves_context() {
    # run.sh passes `--sessions N --context LEN`; --context is the last argument when no gufo option
    # follows, so the number must end at a space or the end of the line.
    docker inspect -f '{{join .Config.Cmd " "}}' "${NAME}" 2>/dev/null \
        | grep -Eq -- "--sessions [0-9]+ --context ${LEN}( |\$)"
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

# A container left over from another recipe, or started with another context, must not be mistaken
# for this one.
reuse=0
if container_running && { ! container_serves_model || ! container_serves_context; }; then
    log "container ${NAME} is serving a different model or context; recreating it for $(basename "${MODEL}") at ${LEN} tokens"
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
    # run.sh appends "$@" to `gufo serve llm`. A recipe names its model, because the Swift files are stored
    # under the generic name "Src". The name goes last, so that a name given on the command line stays the
    # primary one. A MODEL of the caller's own keeps the name stored in its file.
    served_args=()
    if (( RECIPE_MODEL )); then
        served_args=(--served-model-name "${SERVED_NAME}")
    fi
    if [[ "${DETACH}" == "1" ]]; then
        MODEL="${MODEL}" DRAFT="${DRAFT}" MMPROJ="${MMPROJ}" "${HERE}/run.sh" "$@" \
            ${served_args[@]+"${served_args[@]}"}
    else
        MODEL="${MODEL}" DRAFT="${DRAFT}" MMPROJ="${MMPROJ}" "${HERE}/run.sh" "$@" \
            ${served_args[@]+"${served_args[@]}"} &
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
    # A recipe's model is asked for by its name, which also checks the name gufo was given. The server is
    # asked for the ID of a MODEL of the caller's own, since that name comes from the file.
    test_model="${SERVED_NAME}"
    if (( ! RECIPE_MODEL )); then
        listed="$(curl -sf --max-time 10 "http://${PROBE_HOST}:${PORT}/v1/models" 2>/dev/null \
            | grep -o '"id": *"[^"]*"' | head -n 1 | sed 's/^"id": *"\(.*\)"$/\1/' || true)"
        if [[ -n "${listed}" ]]; then
            test_model="${listed}"
        fi
    fi
    payload='{"model":"'"${test_model}"'","messages":[{"role":"user","content":"Write a haiku about GPUs."}],"chat_template_kwargs":{"enable_thinking":false}}'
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
