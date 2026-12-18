# verify

`scripts/verify.sh` audits an air-gapped `libmantyq_eval.so` (CUDA) or `libmantyq_eval_rocm.so` (ROCm HIP), or a tarball containing one, completely offline. No root, no Python, no network calls.

```sh
sha256sum -c --ignore-missing SHA256SUMS
chmod +x scripts/verify.sh
./scripts/verify.sh libmantyq_eval.so          # CUDA SASS-only shared object audit
./scripts/verify.sh libmantyq_eval_rocm.so     # ROCm HIP zero-bitcode shared object audit
./scripts/verify.sh mantyq_eval.tar.gz         # tarball containing eval .so
./scripts/verify.sh --probe                    # host capability probe only
```

Note -> `verify.sh` checks packaging, checksums, exported `14/14` `MANTYQ_1.0` ABI symbols, ELF linkage, CUDA `PTX=0`/SASS cubins, ROCm zero embedded bitcode, and host readiness. Live Blackwell `sm_120` (`66ccb79`) and `/dev/kvm` Linux 6.12 microVM (`dd0ca6b`) receipts live under [`receipts/`](../receipts/).

## checks

1. **file, size & SHA-256** -> confirms the file exists, prints exact byte size and SHA-256 digest, and checks against `SHA256SUMS` if a matching filename entry is present.
2. **exported dynamic ABI symbols (`nm -D --defined-only`)** -> asserts that every defined global `T` symbol matches the exact `14`-symbol `MANTYQ_1.0` public surface from [`include/mantyq.h`](../include/mantyq.h) (`core/mantyq_exports.map` in `commit dd0ca6b`):
   - `mantyq_init@@MANTYQ_1.0`
   - `mantyq_destroy@@MANTYQ_1.0`
   - `mantyq_stage_weights_async@@MANTYQ_1.0`
   - `mantyq_flip_weight_bank@@MANTYQ_1.0`
   - `mantyq_generate_batch@@MANTYQ_1.0`
   - `mantyq_generate_batch_logprobs@@MANTYQ_1.0`
   - `mantyq_prefill_prefix@@MANTYQ_1.0`
   - `mantyq_generate_grpo@@MANTYQ_1.0`
   - `mantyq_forward_logits@@MANTYQ_1.0`
   - `mantyq_get_stats@@MANTYQ_1.0`
   - `mantyq_run_sandbox@@MANTYQ_1.0`
   - `mantyq_sandbox_open@@MANTYQ_1.0`
   - `mantyq_sandbox_exec@@MANTYQ_1.0`
   - `mantyq_sandbox_close@@MANTYQ_1.0`
   Fails immediately if any expected symbol is missing or if any internal symbol leaks into the dynamic symbol table.
3. **ELF linkage (`readelf -d` / `ldd`)** -> prints `DT_NEEDED` dependencies and asserts zero `libpython`, `libtorch`, `libnccl`, or `libibverbs` libraries.
4. **GPU binary audit — CUDA `PTX=0`/SASS & ROCm zero embedded bitcode**:
   - **CUDA (`make release-eval`, `.nv_fatbin`):** when `cuobjdump` is present on the host, runs `cuobjdump --list-ptx` and `cuobjdump --dump-ptx` asserting `PTX=0` (pure SASS `-gencode arch=compute_120,code=sm_120`), and `cuobjdump --list-elf` listing native `.cubin` architectures; skips cleanly on non-CUDA hosts.
   - **ROCm (`make release-eval-rocm`, `.hip_fatbin`):** compiled with `-fno-gpu-rdc -fvisibility=hidden` and stripped; inspects `readelf -S` and `llvm-objdump -h` (plus `clang-offload-bundler -list` when present) to assert zero embedded LLVM bitcode / LTO sections (`.llvmbc`, `.llvmcmd`, `.llvm.lto`, `.gnu.lto_*`).
5. **host capability probe** -> reports CPU model, kernel version, `/dev/kvm` read/write availability, and `nvidia-smi` / `rocm-smi` GPU visibility without failing on CPU-only hosts.

## reference audit output (`make release-eval CUDA_ARCH=sm_120`, commit `66ccb79`)

Live Blackwell `sm_120` audit from `commit 66ccb79` (8 public symbols prior to `dd0ca6b`'s GRPO / logprobs / standalone sandbox additions):

```text
cuobjdump --list-ptx build/libmantyq_eval.so | wc -l
  -> 0 (No PTX file found to extract)

cuobjdump --list-elf build/libmantyq_eval.so
  -> libmantyq_eval.1.sm_120.cubin
  -> libmantyq_eval.2.sm_120.cubin

nm -D --defined-only build/libmantyq_eval.so | grep ' T '
  mantyq_destroy@@MANTYQ_1.0
  mantyq_flip_weight_bank@@MANTYQ_1.0
  mantyq_forward_logits@@MANTYQ_1.0
  mantyq_generate_batch@@MANTYQ_1.0
  mantyq_get_stats@@MANTYQ_1.0
  mantyq_init@@MANTYQ_1.0
  mantyq_run_sandbox@@MANTYQ_1.0
  mantyq_stage_weights_async@@MANTYQ_1.0
```

## offline NDA eval-window guard

`make release-eval` and `make release-eval-rocm` embed two compile-time constants (`MANTYQ_EVAL_ID` and `MANTYQ_EVAL_EXPIRY_EPOCH`) checked inside `mantyq_init()` against `clock_gettime(CLOCK_REALTIME)` with zero phone-home. This is strictly an offline NDA eval-window guard (not tamper-proof DRM):

- **active window** (e.g. `MANTYQ_EVAL_EXPIRY_EPOCH=1893456000`): initializes normally and returns `MANTYQ_OK (0)`.
- **past eval window** (e.g. `MANTYQ_EVAL_EXPIRY_EPOCH=1`): refuses initialization before GPU allocation, prints `mantyq_init: eval build expired (...)`, sets `*out_eng = NULL`, and returns `MANTYQ_ERR_EXPIRED (-9)`.

Eval binary requests -> `srijaan@proton.me`
