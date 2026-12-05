#!/usr/bin/env bash
# Build gufo for Strix Halo (gfx1151) with this repository's patches.
#
#   ./build.sh                 # clone gufo at the pinned commit into ./gufo, apply the patches, build
#   JOBS=16 ./build.sh         # fewer compile jobs (default: all cores)
#
# The build runs inside the nixos/nix container with gufo's own pinned toolchain (ROCm, Clang, patched ROCr),
# fetched from cache.nixos.org and gufo.cachix.org into the Docker volume NIX_VOLUME. Nothing is installed on the host.
# The first build downloads about 4.5 GB of toolchain into that volume; later builds reuse it.
#
# GUFO_DIR    where gufo is cloned (default ./gufo)
# JOBS        parallel compile jobs (default nproc)
# NIX_VOLUME  Docker volume holding the Nix store (default gufo-nix-store)
# CCACHE      compiler cache folder (default ~/.cache/gufo-ccache)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GUFO_REPO="https://github.com/gufo-org/gufo.git"
GUFO_COMMIT="c4724bfc40c97997331723f97366e17adf609d8f"   # gufo main, 4 Dec 2026
NIX_IMAGE="nixos/nix@sha256:746280551ddc1c72177d1a597c05eacac86dfaa18d5d649bf86411278bcd5470"
GUFO_DIR="$(realpath -m "${GUFO_DIR:-${HERE}/gufo}")"
JOBS="${JOBS:-$(nproc)}"
NIX_VOLUME="${NIX_VOLUME:-gufo-nix-store}"
CCACHE="${CCACHE:-${HOME}/.cache/gufo-ccache}"
PATCH="${HERE}/patches/gufo-strix-halo.diff"
BUILD=build/strix-halo

if [[ ! -d "${GUFO_DIR}/.git" ]]; then
    git clone --quiet "${GUFO_REPO}" "${GUFO_DIR}"
fi
cd "${GUFO_DIR}"
# The patches become one local commit on top of the pinned one, so the build records a revision.
PATCH_SHA="$(sha256sum "${PATCH}" | cut -c1-12)"
if [[ "$(git log -1 --format=%s 2>/dev/null)" != "strix-halo patches ${PATCH_SHA}" ]] \
   || [[ "$(git rev-parse HEAD~1 2>/dev/null)" != "${GUFO_COMMIT}" ]]; then
    [[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "${GUFO_DIR} has local changes; use a clean clone" >&2; exit 1; }
    git fetch --quiet origin "${GUFO_COMMIT}" 2>/dev/null || true
    git checkout --quiet --detach "${GUFO_COMMIT}"
    git apply --index "${PATCH}"
    git -c user.name=strix-halo -c user.email=strix-halo@localhost commit --quiet -m "strix-halo patches ${PATCH_SHA}"
fi
echo "gufo ${GUFO_COMMIT:0:8} + patches -> ${GUFO_DIR}/${BUILD}"
mkdir -p "${CCACHE}"

docker run --rm --name gufo-strix-halo-build \
  -v "${NIX_VOLUME}:/nix" \
  -v "${GUFO_DIR}:/work" \
  -v "${CCACHE}:/tmp/gufo-ccache" \
  -e CCACHE_DIR=/tmp/gufo-ccache \
  -w /work \
  "${NIX_IMAGE}" \
  sh -euc "
    mkdir -p /etc/nix
    cat > /etc/nix/nix.conf <<'NIXCONF'
experimental-features = nix-command flakes
substituters = https://cache.nixos.org https://gufo.cachix.org
trusted-public-keys = cache.nixos.org-1:6NCHdD59X431o0gWypbMrAURkbJ16ZPMQFGspcDShjY= gufo.cachix.org-1:rfZe3n4lHINgyoACKzs5EthIZmBNvEyCCtufUpth0PE=
accept-flake-config = true
sandbox = false
max-jobs = auto
NIXCONF
    git config --global --add safe.directory /work
    # gufo needs its patched ROCr at run time; run.sh reads this path from rocr_env.sh
    ROCR_PATH=\$(nix eval --raw .#packages.x86_64-linux.default.rocmRuntime.outPath)
    nix develop .#packages.x86_64-linux.default --command bash -euo pipefail -c '
      export TMPDIR=/tmp/gufo-build-tmp
      mkdir -p \"\$TMPDIR\"
      eval \"\$preConfigure\"
      HIP_CC=\$(printf \"%s\n\" \$cmakeFlags | grep \"^-DCMAKE_HIP_COMPILER=\" | head -n1 | cut -d= -f2-)
      XRT_ARG=\$(printf \"%s\n\" \$cmakeFlags | grep \"^-DXRT_DIR=\" | head -n1)
      cmake -S /work -B /work/${BUILD} -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=OFF \
        -DENGINE_ENABLE_HIP=ON \
        -DGUFO_EXTENSIONS=qwen4_35b_a3b \
        -DGUFO_RELEASE_VERSION=strix-halo \
        -DGUFO_REVISION=\$(git rev-parse --short HEAD) \
        -DCMAKE_HIP_COMPILER=\"\$HIP_CC\" \
        \"\$XRT_ARG\" \
        -DGUFO_CCACHE_PROGRAM=\"\$(which ccache || true)\"
      cmake --build /work/${BUILD} --target gufo -j ${JOBS}
    '
    echo \"export GUFO_ROCR_LIB=\$ROCR_PATH/lib\" > /work/${BUILD}/rocr_env.sh
    # the container runs as root; give the build back to the user who ran build.sh
    chown -R $(id -u):$(id -g) /work/build /tmp/gufo-ccache
  "
ls -lh "${GUFO_DIR}/${BUILD}/gufo"
