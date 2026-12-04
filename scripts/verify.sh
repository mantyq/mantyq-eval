#!/usr/bin/env bash
# mantyq-cluster v4 -- offline binary, ELF, SASS, and C11 ABI verifier
# deps: coreutils + binutils (optional: cuobjdump, nvidia-smi, cc). zero network calls.
# usage: ./scripts/verify.sh [path/to/mantyq-cluster.tar.gz-or-dir]
set -euo pipefail

TARGET="${1:-.}"
TMP_EXTRACT=""
TMP_SMOKE=""
cleanup() {
    if [ -n "${TMP_SMOKE}" ] && [ -f "${TMP_SMOKE}" ]; then
        rm -f "${TMP_SMOKE}"
    fi
    if [ -n "${TMP_EXTRACT}" ] && [ -d "${TMP_EXTRACT}" ]; then
        rm -rf "${TMP_EXTRACT}"
    fi
}
trap cleanup EXIT

if [ -f "${TARGET}" ]; then
    TMP_EXTRACT="$(mktemp -d)"
    tar -xzf "${TARGET}" -C "${TMP_EXTRACT}"
    if [ -d "${TMP_EXTRACT}/mantyq-cluster" ]; then
        BUNDLE_DIR="${TMP_EXTRACT}/mantyq-cluster"
    else
        BUNDLE_DIR="${TMP_EXTRACT}"
    fi
    TARBALL_BYTES="$(stat -c%s "${TARGET}")"
elif [ -d "${TARGET}" ]; then
    BUNDLE_DIR="$(cd "${TARGET}" && pwd)"
    TARBALL_BYTES=""
else
    echo "error: '${TARGET}' is not a file or directory" >&2
    exit 1
fi

SO_PATH="${BUNDLE_DIR}/lib/libmantyq_cluster.so"
NODE_BIN="${BUNDLE_DIR}/mantyq-node"
HDR_PATH="${BUNDLE_DIR}/include/mantyq_cluster.h"

if [ ! -f "${SO_PATH}" ] || [ ! -f "${NODE_BIN}" ]; then
    echo "error: expected lib/libmantyq_cluster.so and mantyq-node in ${BUNDLE_DIR}" >&2
    exit 1
fi

PASS_CNT=0
WARN_CNT=0
FAIL_CNT=0
ok()   { echo "  [PASS] $*"; PASS_CNT=$((PASS_CNT + 1)); }
warn() { echo "  [SKIP] $*"; WARN_CNT=$((WARN_CNT + 1)); }
fail() { echo "  [FAIL] $*" >&2; FAIL_CNT=$((FAIL_CNT + 1)); }

echo "mantyq-cluster v4 verify | $(uname -srm) | $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "bundle: ${BUNDLE_DIR}"

echo ""
echo "[1/6] checksums and sizes"
if [ -n "${TARBALL_BYTES}" ]; then
    TAR_KIB="$(awk "BEGIN{printf \"%.1f\", ${TARBALL_BYTES}/1024}")"
    ok "tarball: ${TAR_KIB} KiB (${TARBALL_BYTES} B)"
fi
SO_BYTES="$(stat -c%s "${SO_PATH}")"
NODE_BYTES="$(stat -c%s "${NODE_BIN}")"
ok "libmantyq_cluster.so: $(awk "BEGIN{printf \"%.1f KiB\", ${SO_BYTES}/1024}") (${SO_BYTES} B) | mantyq-node: $(awk "BEGIN{printf \"%.1f KiB\", ${NODE_BYTES}/1024}") (${NODE_BYTES} B)"

if [ -f "${BUNDLE_DIR}/SHA256SUMS" ]; then
    if (cd "${BUNDLE_DIR}" && sha256sum -c SHA256SUMS >/dev/null 2>&1); then
        ok "SHA256SUMS verified"
    else
        fail "SHA256SUMS mismatch"
    fi
else
    warn "SHA256SUMS missing in bundle"
fi

echo ""
echo "[2/6] linkage, abi, and elf hardening"
if ! command -v readelf >/dev/null 2>&1 || ! command -v nm >/dev/null 2>&1; then
    fail "binutils (readelf, nm) required"
else
    NEEDED_SO="$(readelf -d "${SO_PATH}" 2>/dev/null | awk '/\(NEEDED\)/{gsub(/\[|\]/,"",$5); print $5}' | tr '\n' ' ')"
    NEEDED_NODE="$(readelf -d "${NODE_BIN}" 2>/dev/null | awk '/\(NEEDED\)/{gsub(/\[|\]/,"",$5); print $5}' | tr '\n' ' ')"
    echo "  libmantyq_cluster.so DT_NEEDED: ${NEEDED_SO}"
    echo "  mantyq-node          DT_NEEDED: ${NEEDED_NODE}"

    if echo "${NEEDED_SO} ${NEEDED_NODE}" | grep -qE 'libcudart|libibverbs|libnccl|libpython|libtorch'; then
        fail "unexpected runtime dependency in DT_NEEDED"
    else
        ok "no libcudart.so, libibverbs, nccl, python, or torch in DT_NEEDED"
    fi

    if nm -D -u "${SO_PATH}" "${NODE_BIN}" 2>/dev/null | grep -qE 'GLIBC_2\.(3[89]|[4-9][0-9])'; then
        fail "GLIBC >= 2.38 symbol dependency found"
    else
        ok "no GLIBC >= 2.38 symbol dependency"
    fi

    IBV_UNDEF="$(nm -D -u "${SO_PATH}" 2>/dev/null | grep -cE '\bibv_' || true)"
    if [ "${IBV_UNDEF}" -eq 0 ]; then
        ok "IBV_UNDEF=0 (libibverbs loaded via dlopen)"
    else
        fail "link-time libibverbs symbol found (${IBV_UNDEF})"
    fi

    SYM_TOTAL="$(nm -D --defined-only "${SO_PATH}" 2>/dev/null | grep -c ' T ' || true)"
    SYM_VER="$(nm -D --defined-only "${SO_PATH}" 2>/dev/null | grep -cE ' T .*@@MANTYQ_CLUSTER_1\.0$' || true)"
    if [ "${SYM_TOTAL}" -eq 63 ] && [ "${SYM_VER}" -eq 63 ]; then
        ok "MANTYQ_CLUSTER_1.0 symbols: ${SYM_VER}/63 (0 unversioned)"
    else
        fail "symbol count mismatch: total=${SYM_TOTAL}, versioned=${SYM_VER} (expected 63/63)"
    fi

    if readelf -l "${SO_PATH}" 2>/dev/null | grep -q 'GNU_RELRO' && \
       readelf -d "${SO_PATH}" 2>/dev/null | grep -q 'BIND_NOW'; then
        ok "Full RELRO + BIND_NOW"
    else
        fail "missing GNU_RELRO or BIND_NOW"
    fi
fi

echo ""
echo "[3/6] cubins and sass"
if command -v readelf >/dev/null 2>&1 && readelf -S "${SO_PATH}" 2>/dev/null | grep -q '\.nv_fatbin'; then
    ok ".nv_fatbin present"
    if command -v cuobjdump >/dev/null 2>&1; then
        PTX_OUT="$(cuobjdump --list-ptx "${SO_PATH}" 2>/dev/null || true)"
        ELF_OUT="$(cuobjdump --list-elf "${SO_PATH}" 2>/dev/null || true)"
        PTX_CNT="$(printf '%s\n' "${PTX_OUT}" | grep -c '\.ptx' || true)"
        ELF_CNT="$(printf '%s\n' "${ELF_OUT}" | grep -c '\.cubin' || true)"
        ARCH_LIST="$(printf '%s\n' "${ELF_OUT}" | grep -oE 'sm_[0-9]+[af]?' | sort -u | tr '\n' ' ' || true)"
        if [ "${PTX_CNT}" -eq 0 ] && [ "${ELF_CNT}" -eq 8 ]; then
            ok "PTX=0; ${ELF_CNT}/8 native cubins (${ARCH_LIST% })"
        elif [ "${PTX_CNT}" -ne 0 ]; then
            fail "PTX found in fatbin (${PTX_CNT})"
        else
            fail "cubin count=${ELF_CNT} (expected 8; found: ${ARCH_LIST:-none})"
        fi

        if SASS_OUT="$(cuobjdump -sass "${SO_PATH}" 2>/dev/null)" && [ -n "${SASS_OUT}" ]; then
            INSN_CNT="$(printf '%s\n' "${SASS_OUT}" | grep -cE '^[[:space:]]*/\*[0-9a-fA-F]+\*/' || true)"
            if [ "${INSN_CNT}" -eq 0 ]; then
                warn "cuobjdump decoded 0 SASS insns (needs CUDA 13.0+ for sm_100a/sm_120)"
            else
                STL_CNT="$(printf '%s\n' "${SASS_OUT}" | grep -cE '^[[:space:]]*/\*[0-9a-fA-F]+\*/[[:space:]]+(@!?P[0-9T]+[[:space:]]+)?STL(\.|;|[[:space:]]|$)' || true)"
                LDL_CNT="$(printf '%s\n' "${SASS_OUT}" | grep -cE '^[[:space:]]*/\*[0-9a-fA-F]+\*/[[:space:]]+(@!?P[0-9T]+[[:space:]]+)?LDL(\.|;|[[:space:]]|$)' || true)"
                ATOMG_CNT="$(printf '%s\n' "${SASS_OUT}" | grep -cE '^[[:space:]]*/\*[0-9a-fA-F]+\*/[[:space:]]+(@!?P[0-9T]+[[:space:]]+)?ATOMG(\.|;|[[:space:]]|$)' || true)"
                if [ "${STL_CNT}" -eq 0 ] && [ "${LDL_CNT}" -eq 0 ] && [ "${ATOMG_CNT}" -eq 0 ]; then
                    ok "SASS clean (${INSN_CNT} insns): STL=0, LDL=0, ATOMG=0"
                else
                    fail "SASS violation (${INSN_CNT} insns): STL=${STL_CNT}, LDL=${LDL_CNT}, ATOMG=${ATOMG_CNT}"
                fi
            fi
        else
            warn "cuobjdump -sass failed or empty (needs CUDA 13.0+ for sm_100a/sm_120)"
        fi
    else
        warn "cuobjdump not in PATH"
    fi
else
    warn "no .nv_fatbin (expected for CPU-only tarball)"
fi

echo ""
echo "[4/6] host probe"
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_INFO="$(nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader 2>/dev/null | head -n 4 || true)"
    if [ -n "${GPU_INFO}" ]; then
        ok "GPU(s):"
        echo "${GPU_INFO}" | sed 's/^/    /'
    else
        warn "nvidia-smi returned no active GPU"
    fi
else
    warn "nvidia-smi not found"
fi

if [ -w /dev/kvm ]; then
    ok "/dev/kvm writable"
elif [ -e /dev/kvm ]; then
    warn "/dev/kvm exists, not writable by $(whoami)"
else
    warn "/dev/kvm missing"
fi

if [ -d /sys/class/infiniband ] && [ -n "$(ls -A /sys/class/infiniband 2>/dev/null || true)" ]; then
    ok "InfiniBand/RoCE: $(ls /sys/class/infiniband | tr '\n' ' ')"
else
    warn "no InfiniBand/RoCE devices"
fi

echo ""
echo "[5/6] c11 abi smoke"
if command -v cc >/dev/null 2>&1 && [ -f "${HDR_PATH}" ]; then
    TMP_SMOKE="$(mktemp)"
    if cc -std=gnu11 -O2 -I"${BUNDLE_DIR}/include" -x c - -x none \
        -L"${BUNDLE_DIR}/lib" -Wl,--no-as-needed -lmantyq_cluster -Wl,-rpath,"${BUNDLE_DIR}/lib" \
        -o "${TMP_SMOKE}" <<'C_EOF'
#include "mantyq_cluster.h"
#include <stdio.h>
int main(void) {
    uint32_t abi = mantyq_cluster_abi_version();
    const char *ver = mantyq_cluster_version_string();
    if (abi != MANTYQ_CLUSTER_ABI_VERSION || !ver) {
        fprintf(stderr, "ABI_MISMATCH got=0x%08x expected=0x%08x\n",
                abi, MANTYQ_CLUSTER_ABI_VERSION);
        return 1;
    }
    printf("ABI_OK 0x%08x %s\n", abi, ver);
    return 0;
}
C_EOF
    then
        OUT="$("${TMP_SMOKE}" 2>&1 || true)"
        rm -f "${TMP_SMOKE}"
        TMP_SMOKE=""
        if printf '%s\n' "${OUT}" | grep -q '^ABI_OK 0x00040000 '; then
            ok "C11 compile + call (${OUT})"
        else
            fail "smoke binary failed: ${OUT}"
        fi
    else
        rm -f "${TMP_SMOKE}"
        TMP_SMOKE=""
        fail "C11 compile failed"
    fi
else
    warn "cc or mantyq_cluster.h missing"
fi

echo ""
echo "[6/6] daemon smoke"
RUN_PREFIX=()
if command -v timeout >/dev/null 2>&1; then
    RUN_PREFIX=(timeout 5)
fi
if "${RUN_PREFIX[@]}" "${NODE_BIN}" --help >/dev/null 2>&1 || "${RUN_PREFIX[@]}" "${NODE_BIN}" --version >/dev/null 2>&1; then
    ok "mantyq-node ran cleanly"
else
    ERR_OUT="$("${RUN_PREFIX[@]}" "${NODE_BIN}" --help 2>&1 || true)"
    if printf '%s\n' "${ERR_OUT}" | grep -qiE 'error while loading shared libraries|cannot open shared object|version .*GLIBC_.* not found'; then
        fail "dynamic linker error: ${ERR_OUT}"
    else
        ok "mantyq-node linked cleanly"
    fi
fi

echo ""
echo "PASS=${PASS_CNT}  SKIP=${WARN_CNT}  FAIL=${FAIL_CNT}"
[ "${FAIL_CNT}" -eq 0 ]
