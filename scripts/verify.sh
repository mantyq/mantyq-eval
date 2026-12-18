#!/usr/bin/env bash
# mantyq (commit dd0ca6b) -- offline eval binary, ELF, ABI, CUDA SASS / ROCm HIP, and host verifier
# deps: coreutils + binutils (optional: cuobjdump, llvm-objdump, clang-offload-bundler, nvidia-smi, rocm-smi).
# no root, no Python, no network calls.
# usage:
#   ./scripts/verify.sh libmantyq_eval.so
#   ./scripts/verify.sh libmantyq_eval_rocm.so
#   ./scripts/verify.sh mantyq_eval.tar.gz
#   ./scripts/verify.sh --probe
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PASS_CNT=0
SKIP_CNT=0
FAIL_CNT=0
ok()   { echo "  [PASS] $*"; PASS_CNT=$((PASS_CNT + 1)); }
skip() { echo "  [SKIP] $*"; SKIP_CNT=$((SKIP_CNT + 1)); }
fail() { echo "  [FAIL] $*" >&2; FAIL_CNT=$((FAIL_CNT + 1)); }

usage() {
    cat <<'EOF'
usage:
  ./scripts/verify.sh <path/to/libmantyq_eval.so|libmantyq_eval_rocm.so|tarball>
  ./scripts/verify.sh --probe
EOF
}

find_tool() {
    local name="${1}"
    shift
    if command -v "${name}" >/dev/null 2>&1; then
        command -v "${name}"
        return 0
    fi
    local cand
    for cand in "$@"; do
        if [ -x "${cand}" ]; then
            printf '%s\n' "${cand}"
            return 0
        fi
    done
    return 1
}

run_host_probe() {
    local cpu_model="unknown"
    if [ -r /proc/cpuinfo ]; then
        cpu_model="$(awk -F': ' '/^model name/{print $2; exit}' /proc/cpuinfo || true)"
    fi
    if [ -z "${cpu_model}" ] && command -v lscpu >/dev/null 2>&1; then
        cpu_model="$(lscpu 2>/dev/null | awk -F':[[:space:]]+' '/Model name/{print $2; exit}' || true)"
    fi
    echo "  cpu:    ${cpu_model:-unknown}"
    echo "  kernel: $(uname -srm)"

    if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then
        ok "/dev/kvm readable and writable"
    elif [ -e /dev/kvm ]; then
        skip "/dev/kvm present but not r/w for $(id -un)"
    else
        skip "/dev/kvm not present on this host"
    fi

    if command -v nvidia-smi >/dev/null 2>&1; then
        local nv_info
        nv_info="$(nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader 2>/dev/null | head -n 8 || true)"
        if [ -n "${nv_info}" ]; then
            ok "NVIDIA GPU(s) visible:"
            printf '%s\n' "${nv_info}" | sed 's/^/    /'
        else
            skip "nvidia-smi installed but no active GPU reported"
        fi
    else
        skip "nvidia-smi not in PATH"
    fi

    if command -v rocm-smi >/dev/null 2>&1; then
        local amd_info
        amd_info="$(rocm-smi --showproductname 2>/dev/null | grep -iE 'Card series|Card model|GPU\[' | head -n 8 || true)"
        if [ -n "${amd_info}" ]; then
            ok "AMD ROCm GPU(s) visible:"
            printf '%s\n' "${amd_info}" | sed 's/^/    /'
        else
            skip "rocm-smi installed but no active GPU reported"
        fi
    else
        skip "rocm-smi not in PATH"
    fi
}

if [ $# -lt 1 ]; then
    usage >&2
    exit 1
fi

case "${1}" in
    -h|--help)
        usage
        exit 0
        ;;
    --probe)
        echo "mantyq host probe (commit dd0ca6b) | $(uname -srm) | $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo ""
        echo "[host capability probe]"
        run_host_probe
        echo ""
        echo "PASS=${PASS_CNT}  SKIP=${SKIP_CNT}  FAIL=${FAIL_CNT}"
        exit 0
        ;;
esac

TARGET="${1}"
TMP_EXTRACT=""
cleanup() {
    if [ -n "${TMP_EXTRACT}" ] && [ -d "${TMP_EXTRACT}" ]; then
        rm -rf "${TMP_EXTRACT}"
    fi
}
trap cleanup EXIT

if [ ! -e "${TARGET}" ]; then
    echo "error: '${TARGET}' does not exist" >&2
    exit 1
fi

SO_PATH=""
SEARCH_SUM_DIRS=()
TARGET_DIR="$(cd "$(dirname "${TARGET}")" && pwd)"
SEARCH_SUM_DIRS+=("${TARGET_DIR}" "${REPO_DIR}")

if [ -f "${TARGET}" ]; then
    case "${TARGET}" in
        *.tar.gz|*.tgz|*.tar.xz|*.tar)
            TMP_EXTRACT="$(mktemp -d)"
            tar -xf "${TARGET}" -C "${TMP_EXTRACT}"
            SO_PATH="$(find "${TMP_EXTRACT}" -type f -name 'libmantyq*.so*' | head -n 1 || true)"
            SEARCH_SUM_DIRS=("${TMP_EXTRACT}" "${TARGET_DIR}" "${REPO_DIR}")
            if [ -z "${SO_PATH}" ]; then
                echo "error: no libmantyq*.so found inside tarball '${TARGET}'" >&2
                exit 1
            fi
            ;;
        *)
            SO_PATH="$(cd "$(dirname "${TARGET}")" && pwd)/$(basename "${TARGET}")"
            ;;
    esac
elif [ -d "${TARGET}" ]; then
    SO_PATH="$(find "${TARGET}" -maxdepth 3 -type f -name 'libmantyq*.so*' | head -n 1 || true)"
    SEARCH_SUM_DIRS=("$(cd "${TARGET}" && pwd)" "${REPO_DIR}")
    if [ -z "${SO_PATH}" ]; then
        echo "error: no libmantyq*.so found under directory '${TARGET}'" >&2
        exit 1
    fi
else
    echo "error: '${TARGET}' is not a regular file or directory" >&2
    exit 1
fi

echo "mantyq eval verify (commit dd0ca6b) | $(uname -srm) | $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "target: ${SO_PATH}"

echo ""
echo "[1/5] file, size, and sha-256"
SO_BYTES="$(stat -c%s "${SO_PATH}")"
SO_KIB="$(awk "BEGIN{printf \"%.1f\", ${SO_BYTES}/1024}")"
SO_SHA="$(sha256sum "${SO_PATH}" | awk '{print $1}')"
SO_BASE="$(basename "${SO_PATH}")"
TARGET_BASE="$(basename "${TARGET}")"
ok "${SO_BASE}: ${SO_KIB} KiB (${SO_BYTES} B)"
echo "  sha256: ${SO_SHA}"

SUM_CHECKED=0
for d in "${SEARCH_SUM_DIRS[@]}"; do
    if [ -f "${d}/SHA256SUMS" ]; then
        MATCH_LINE="$(awk -v a="${TARGET_BASE}" -v b="${SO_BASE}" \
            '$0 !~ /^[[:space:]]*#/ && NF >= 2 { f=$2; sub(/^.*\//, "", f); if (f == a || f == b) { print $1 "  " f; exit } }' \
            "${d}/SHA256SUMS" || true)"
        if [ -n "${MATCH_LINE}" ]; then
            EXP_SHA="$(printf '%s\n' "${MATCH_LINE}" | awk '{print $1}')"
            EXP_NAME="$(printf '%s\n' "${MATCH_LINE}" | awk '{print $2}')"
            GOT_SHA="${SO_SHA}"
            if [ "${EXP_NAME}" = "${TARGET_BASE}" ] && [ -f "${TARGET}" ]; then
                GOT_SHA="$(sha256sum "${TARGET}" | awk '{print $1}')"
            fi
            if [ "${GOT_SHA}" = "${EXP_SHA}" ]; then
                ok "SHA256SUMS match (${EXP_NAME} in ${d}/SHA256SUMS)"
            else
                fail "SHA256SUMS mismatch for ${EXP_NAME}: expected ${EXP_SHA}, got ${GOT_SHA}"
            fi
            SUM_CHECKED=1
            break
        fi
    fi
done
if [ "${SUM_CHECKED}" -eq 0 ]; then
    skip "no ${SO_BASE} digest entry in SHA256SUMS (per-eval binary digests ship alongside the eval binary)"
fi

echo ""
echo "[2/5] exported abi symbols (nm -D --defined-only)"
# Matches core/mantyq_exports.map verbatim (14 MANTYQ_1.0 symbols)
EXPECTED_SYMS="$(printf '%s\n' \
    mantyq_destroy \
    mantyq_flip_weight_bank \
    mantyq_forward_logits \
    mantyq_generate_batch \
    mantyq_generate_batch_logprobs \
    mantyq_generate_grpo \
    mantyq_get_stats \
    mantyq_init \
    mantyq_prefill_prefix \
    mantyq_run_sandbox \
    mantyq_sandbox_close \
    mantyq_sandbox_exec \
    mantyq_sandbox_open \
    mantyq_stage_weights_async | sort)"

if ! command -v nm >/dev/null 2>&1; then
    fail "nm (binutils) is required to audit exported symbols"
else
    RAW_T_SYMS="$(nm -D --defined-only "${SO_PATH}" 2>/dev/null | awk '$2 == "T" {print $3}' | sort || true)"
    STRIPPED_T_SYMS="$(printf '%s\n' "${RAW_T_SYMS}" | sed 's/@@.*$//' | awk 'NF' | sort)"
    LEAKED_DATA_SYMS="$(nm -D --defined-only "${SO_PATH}" 2>/dev/null | awk '$2 ~ /^[DBRWV]$/ && $3 !~ /^(__bss_start|_edata|_end|_init|_fini)$/ {print $2 " " $3}' || true)"

    if [ -z "${STRIPPED_T_SYMS}" ]; then
        fail "no exported T symbols found in ${SO_BASE}"
    else
        EXTRA_T="$(comm -13 <(printf '%s\n' "${EXPECTED_SYMS}") <(printf '%s\n' "${STRIPPED_T_SYMS}"))"
        MISSING_T="$(comm -23 <(printf '%s\n' "${EXPECTED_SYMS}") <(printf '%s\n' "${STRIPPED_T_SYMS}"))"
        UNVER_T="$(printf '%s\n' "${RAW_T_SYMS}" | grep -v '@@MANTYQ_1\.0$' || true)"

        if [ -n "${EXTRA_T}" ]; then
            fail "unexpected internal T symbol(s) exported: $(printf '%s' "${EXTRA_T}" | tr '\n' ' ')"
        fi
        if [ -n "${MISSING_T}" ]; then
            fail "missing public ABI symbol(s): $(printf '%s' "${MISSING_T}" | tr '\n' ' ')"
        fi
        if [ -n "${LEAKED_DATA_SYMS}" ]; then
            fail "unexpected global data/weak symbol(s) exported: $(printf '%s' "${LEAKED_DATA_SYMS}" | tr '\n' ' ')"
        fi
        if [ -z "${EXTRA_T}" ] && [ -z "${MISSING_T}" ] && [ -z "${LEAKED_DATA_SYMS}" ]; then
            if [ -z "${UNVER_T}" ]; then
                ok "exact 14/14 public mantyq_*@@MANTYQ_1.0 ABI symbols (0 internal leaks)"
            else
                fail "public symbols missing @@MANTYQ_1.0 version tag: $(printf '%s' "${UNVER_T}" | tr '\n' ' ')"
            fi
        fi
    fi
fi

echo ""
echo "[3/5] elf linkage (readelf -d / ldd)"
NEEDED_LIST=""
if command -v readelf >/dev/null 2>&1; then
    NEEDED_LIST="$(readelf -d "${SO_PATH}" 2>/dev/null | awk '/\(NEEDED\)/{gsub(/\[|\]/,"",$5); print $5}' | tr '\n' ' ' || true)"
    echo "  DT_NEEDED: ${NEEDED_LIST:-none}"
elif command -v ldd >/dev/null 2>&1; then
    NEEDED_LIST="$(ldd "${SO_PATH}" 2>/dev/null | awk '{print $1}' | tr '\n' ' ' || true)"
    echo "  ldd: ${NEEDED_LIST:-none}"
else
    fail "readelf or ldd required to inspect ELF dependencies"
fi

if [ -n "${NEEDED_LIST}" ]; then
    if printf '%s\n' "${NEEDED_LIST}" | grep -qiE 'lib(python|torch|nccl|ibverbs|ibv)'; then
        fail "forbidden runtime dependency found in DT_NEEDED: ${NEEDED_LIST}"
    else
        ok "zero libpython, libtorch, libnccl, or libibverbs in DT_NEEDED"
    fi
fi

if command -v readelf >/dev/null 2>&1; then
    if readelf -l "${SO_PATH}" 2>/dev/null | grep -q 'GNU_RELRO'; then
        ok "GNU_RELRO present"
    else
        skip "GNU_RELRO not present"
    fi
fi

echo ""
echo "[4/5] gpu binary audit (cuda ptx=0 sass / rocm zero embedded bitcode)"
HAS_NV_FATBIN=0
HAS_HIP_FATBIN=0
ELF_SECTIONS=""
if command -v readelf >/dev/null 2>&1; then
    ELF_SECTIONS="$(readelf -SW "${SO_PATH}" 2>/dev/null || readelf -S "${SO_PATH}" 2>/dev/null || true)"
    if printf '%s\n' "${ELF_SECTIONS}" | grep -qE '[[:space:]]\.nv_fatbin([[:space:]]|$)'; then
        HAS_NV_FATBIN=1
    fi
    if printf '%s\n' "${ELF_SECTIONS}" | grep -qE '[[:space:]]\.hip_fatbin([[:space:]]|$)'; then
        HAS_HIP_FATBIN=1
    fi
fi
if [ "${HAS_HIP_FATBIN}" -eq 0 ] && printf '%s\n' "${NEEDED_LIST}" | grep -qiE 'lib(amdhip64|hipblaslt)'; then
    HAS_HIP_FATBIN=1
fi

# Always verify zero embedded LLVM bitcode / LTO sections via readelf -S
if [ -n "${ELF_SECTIONS}" ]; then
    BITCODE_SECS="$(printf '%s\n' "${ELF_SECTIONS}" | grep -oE '\.(llvmbc|llvmcmd|llvm\.lto|gnu\.lto_[^[:space:]]*)' | sort -u | tr '\n' ' ' || true)"
    if [ -n "${BITCODE_SECS}" ]; then
        fail "embedded LLVM bitcode / LTO section(s) found via readelf -S: ${BITCODE_SECS% }"
    elif [ "${HAS_HIP_FATBIN}" -eq 1 ]; then
        ok "ROCm readelf -S: .hip_fatbin present, 0 embedded bitcode sections (.llvmbc/.llvm.lto)"
    fi
fi

# CUDA SASS & PTX=0 audit (cuobjdump)
if [ "${HAS_NV_FATBIN}" -eq 1 ]; then
    if command -v cuobjdump >/dev/null 2>&1; then
        PTX_LIST="$(cuobjdump --list-ptx "${SO_PATH}" 2>/dev/null || true)"
        PTX_DUMP="$(cuobjdump --dump-ptx "${SO_PATH}" 2>/dev/null || true)"
        PTX_FILES="$(printf '%s\n' "${PTX_LIST}" | grep -c '\.ptx' || true)"
        PTX_LINES="$(printf '%s\n' "${PTX_DUMP}" | grep -cE '^[[:space:]]*(\.version|\.target|\.visible|\.entry)\b' || true)"

        if [ "${PTX_FILES}" -eq 0 ] && [ "${PTX_LINES}" -eq 0 ]; then
            ok "CUDA PTX=0 (0 PTX files, 0 PTX directives)"
        else
            fail "embedded CUDA PTX detected (files=${PTX_FILES}, directives=${PTX_LINES})"
        fi

        ELF_LIST="$(cuobjdump --list-elf "${SO_PATH}" 2>/dev/null || true)"
        ELF_CUBINS="$(printf '%s\n' "${ELF_LIST}" | grep -E '\.cubin' || true)"
        if [ -n "${ELF_CUBINS}" ]; then
            ELF_ARCHS="$(printf '%s\n' "${ELF_CUBINS}" | grep -oE 'sm_[0-9]+[af]?' | sort -u | tr '\n' ' ' || true)"
            CUBIN_CNT="$(printf '%s\n' "${ELF_CUBINS}" | wc -l | tr -d ' ')"
            ok "CUDA native ELF SASS cubins: ${CUBIN_CNT} (${ELF_ARCHS% })"
            printf '%s\n' "${ELF_CUBINS}" | sed 's/^/    /'
        else
            fail ".nv_fatbin present but 0 native ELF cubins listed"
        fi
    else
        skip ".nv_fatbin present; cuobjdump not in PATH (run on a CUDA host to verify PTX=0 and SASS)"
    fi
fi

# ROCm HIP zero-bitcode & code-object audit (readelf -S / llvm-objdump / clang-offload-bundler)
if [ "${HAS_HIP_FATBIN}" -eq 1 ]; then
    LLVM_OBJDUMP="$(find_tool llvm-objdump /opt/rocm/llvm/bin/llvm-objdump /usr/bin/llvm-objdump || true)"
    if [ -n "${LLVM_OBJDUMP}" ]; then
        OBJ_SECS="$("${LLVM_OBJDUMP}" -h "${SO_PATH}" 2>/dev/null || true)"
        OBJ_BC="$(printf '%s\n' "${OBJ_SECS}" | grep -oE '\.(llvmbc|llvmcmd|llvm\.lto|gnu\.lto_[^[:space:]]*)' | sort -u | tr '\n' ' ' || true)"
        if [ -n "${OBJ_BC}" ]; then
            fail "embedded LLVM bitcode / LTO section(s) found via llvm-objdump: ${OBJ_BC% }"
        else
            ok "ROCm llvm-objdump -h: 0 embedded LLVM bitcode sections"
        fi
    else
        skip "llvm-objdump not in PATH (readelf -S section audit already ran)"
    fi

    OFFLOAD_BUNDLER="$(find_tool clang-offload-bundler /opt/rocm/llvm/bin/clang-offload-bundler || true)"
    if [ -n "${OFFLOAD_BUNDLER}" ] && command -v objcopy >/dev/null 2>&1; then
        TMP_HIP_DIR="$(mktemp -d)"
        if objcopy --dump-section ".hip_fatbin=${TMP_HIP_DIR}/hip.fatbin" "${SO_PATH}" /dev/null 2>/dev/null && [ -s "${TMP_HIP_DIR}/hip.fatbin" ]; then
            HIP_TARGETS="$("${OFFLOAD_BUNDLER}" -type=o -input="${TMP_HIP_DIR}/hip.fatbin" -list 2>/dev/null || true)"
            if [ -n "${HIP_TARGETS}" ]; then
                if printf '%s\n' "${HIP_TARGETS}" | grep -qiE '(^|-)bc($|-)|bitcode'; then
                    fail "embedded ROCm bitcode target found in .hip_fatbin: $(printf '%s' "${HIP_TARGETS}" | tr '\n' ' ')"
                else
                    HIP_GFX="$(printf '%s\n' "${HIP_TARGETS}" | grep -oE 'gfx[0-9a-z]+' | sort -u | tr '\n' ' ' || true)"
                    ok "ROCm native HSACO targets (${HIP_GFX:-verified}), 0 bitcode targets"
                    printf '%s\n' "${HIP_TARGETS}" | sed 's/^/    /'
                fi
            else
                skip "clang-offload-bundler returned no target list for extracted .hip_fatbin"
            fi
        else
            skip "could not extract .hip_fatbin via objcopy for clang-offload-bundler inspection"
        fi
        rm -rf "${TMP_HIP_DIR}"
    fi
fi

if [ "${HAS_NV_FATBIN}" -eq 0 ] && [ "${HAS_HIP_FATBIN}" -eq 0 ]; then
    skip "no CUDA .nv_fatbin or ROCm .hip_fatbin section present in ${SO_BASE}"
fi

echo ""
echo "[5/5] host capability probe"
run_host_probe

echo ""
echo "PASS=${PASS_CNT}  SKIP=${SKIP_CNT}  FAIL=${FAIL_CNT}"
[ "${FAIL_CNT}" -eq 0 ]
