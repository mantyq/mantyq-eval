# mantyq-eval

Offline verifier, public C11 header (`include/mantyq.h`), and hardware receipts for `mantyq` (`commit 66ccb79`: `2,990` raw LOC `core/` + `1,364` code LOC `tcb/`).

Source code stays private. Eval ships as an air-gapped SASS-only binary (`libmantyq_eval.so`, `PTX=0`, `-fvisibility=hidden`, exact `8` public `mantyq_*` symbols, offline NDA eval-window guard via `CLOCK_REALTIME` with zero phone-home — not tamper-proof DRM).

## files

- [`include/mantyq.h`](include/mantyq.h) -> public C11 ABI header (`8` `mantyq_*` functions, `MANTYQ_ERR_EXPIRED = -9`)
- [`scripts/verify.sh`](scripts/verify.sh) -> offline ELF, ABI symbol, `PTX=0`/SASS, and host probe (no root, no Python, no network)
- [`docs/verify.md`](docs/verify.md) -> how to run `verify.sh`, expected outputs, and offline NDA eval-window guard semantics
- [`docs/architecture.md`](docs/architecture.md) -> `core/` and `tcb/` internals, full benchmark tables, caveats, and ROCm roadmap
- [`receipts/`](receipts/) -> 7 verified JSON/txt hardware receipts from `commit 66ccb79`
- [`SHA256SUMS`](SHA256SUMS) -> checksums for public header and receipts (per-build `libmantyq_eval.so` digests ship with each eval binary)

## run

```sh
sha256sum -c --ignore-missing SHA256SUMS
./scripts/verify.sh libmantyq_eval.so
```

## trainer bridge (`ctypes`)

Minimal PyTorch/FSDP weight-sync bridge matching [`include/mantyq.h`](include/mantyq.h) verbatim:

```python
import ctypes as C, torch

class MantyqWeightSlice(C.Structure):
    _fields_ = [("name", C.c_char_p), ("host_or_dev_ptr", C.c_void_p),
                ("nbytes", C.c_size_t), ("dtype", C.c_int32),
                ("is_device_ptr", C.c_int32)]  # 0=BF16 1=FP16 2=FP32; 1=CUDA

lib = C.CDLL("./libmantyq_eval.so")
lib.mantyq_stage_weights_async.argtypes = [
    C.c_void_p, C.c_char_p, C.POINTER(MantyqWeightSlice), C.c_size_t]
lib.mantyq_stage_weights_async.restype = C.c_int
lib.mantyq_flip_weight_bank.argtypes = [C.c_void_p, C.POINTER(C.c_double)]
lib.mantyq_flip_weight_bank.restype = C.c_int
DT = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}

# in-process: t.data_ptr(); cross-process: dev_ptr from cudaIpcMemHandle_t
slices = (MantyqWeightSlice * len(sd))(*(MantyqWeightSlice(
    k.encode(), t.data_ptr(), t.numel() * t.element_size(), DT[t.dtype], 1)
    for k, t in sd.items()))
assert lib.mantyq_stage_weights_async(eng, None, slices, len(slices)) == 0
flip_ms = C.c_double()
assert lib.mantyq_flip_weight_bank(eng, C.byref(flip_ms)) == 0
```

## numbers

Baseline commit `66ccb79`. Two separate test hosts — not co-located on the same machine yet.

**Security TCB (`tcb/`, `1,364` code LOC / `1,625` raw LOC)** — Linux `/dev/kvm` + out-of-process `AF_UNIX SOCK_SEQPACKET` + `seccomp-bpf` + static AVX2 4K page restore on Intel Core i5-8265U:
- dirty-page reset -> `12.00 us` p50, `34.79 us` p99 (`200` iters; KVM exec `10.68`/`16.92 us`, cold start `12.650 ms`; NS fallback reset `13.77`/`19.19 us`, cold start `2.337 ms`) — measures flat bare-metal x86-64 guest payloads (compiled C / algorithmic / WASM verifiers), not a booted Linux guest kernel running `pytest`/`gcc`/`rustc` over multi-file git repos
- hostile KVM + NS suite -> `6/6` pass (`failures=0`: infinite loop killed `50.080 ms` vs `50 ms` limit, `757`-page RAM spray bit-identical restore `0.630 ms`, `3/3` OOB PIO `0x500` blocked `-7`, MMIO/PIO/`0x501` clean reset `-8/-8/-7`, `openat` killed with `SIGSYS (31)` + clean respawn, `0/128` B state leak)
- `libFuzzer` + ASan/UBSan -> `47,398,956` runs in `61 s` (`777,032 exec/s`, `486 MiB` peak RSS, `0` crashes)

**GPU Core (`core/`, `2,990` raw LOC)** — NVIDIA RTX PRO 6000 Blackwell (`sm_120`, `97,887 MiB` VRAM, CUDA `13.0` / `nvcc 13.0.88`, measured raw GDDR7 D2D `1,458.4 GB/s`) vs `vLLM 0.35.0` (`FLASHINFER` XQA, FP16, `gpu_memory_utilization=0.90`, prefix cache on) on `Qwen/Qwen2.5-Coder-7B-Instruct` & `14B-Instruct`:
- parity -> `0.9999894-0.9999967` (7B, `max_abs=0.0191`) and `0.9999915-0.9999993` (14B, `max_abs=0.0257`) logit cosine vs HF FP16, `4/4` bit-exact greedy (`438/438` 7B, `467/467` 14B, `first_diff=-1`), `4/4` C11 compile+test
- dual-bank swap stall -> `0.69 us` (7B) / `0.76 us` (14B) full-model GPU D2D (`31.43 ms` @ `484.67 GB/s`, `339/339` slices; `63.32 ms` @ `466.53 GB/s`, `579/579` slices), `1.77 us` (7B) / `2.49 us` (14B) PCIe H2D (`1,114.0 ms` @ `13.67 GB/s`; `2,172.3 ms` @ `13.60 GB/s`), `0` graph recaptures, `0` torn reads (vs vLLM `5,867.2 ms` / `11,949.6 ms` stop-the-world disk `reload_weights()`) — targets asynchronous / streaming RLVR (eliminating the batch-drain bubble while long CoT stragglers finish; in standard synchronous GRPO with 20-60 s rollouts, a ~200 ms NCCL broadcast is minor)
- cold start / CPU RSS -> `2,884.8 ms` vs `21,869.3 ms` (7B, `7.58x`), `3,954.5 ms` vs `43,841.2 ms` (14B, `11.09x`); `1,250.3 MiB` vs `10,167.9 MiB` (7B, `8.13x` lower) and `1,256.5 MiB` vs `11,988.4 MiB` (14B, `9.54x` lower)
- GPU VRAM (tradeoff) -> `33,940 MiB` (7B dual-bank `30.46 GB` + fixed KV) / `63,762 MiB` (14B dual-bank `59.08 GB` + fixed KV) vs vLLM `86,006 MiB` / `85,890 MiB` (`1x` weights + `0.90` KV pool)
- decode `tok/s` (`T=128`) -> 7B beats vLLM at `B=1` (`95.35` vs `92.97`, `+2.6%`), `B=4` (`376.97` vs `376.35`, `+0.2%`), `B=32` (`2,856.85` vs `2,825.87`, `+1.1%`), `98.8%` at `B=8` (`750.13` vs `759.26`), `98.3%` at `B=16` (`1,482.66` vs `1,508.04`); 14B beats vLLM at `B=1` (`50.36` vs `47.36`, `+6.3%`), `98.5-98.6%` at `B=4..16` (`189.70`/`376.62`/`743.07` vs `192.63`/`382.06`/`754.25`); RLVR `B=16 T=512` E2E `97.0%` on 7B (`1,438.07` vs `1,482.13 tok/s`) and `96.7%` on 14B (`717.04` vs `741.82 tok/s`)
- eval binary -> `libmantyq_eval.so` (`sm_120` SASS-only, `PTX=0`, `-fvisibility=hidden`, exact `8` public `mantyq_*@@MANTYQ_1.0` symbols, `strip --strip-unneeded`, offline NDA eval-window guard `MANTYQ_ERR_EXPIRED = -9`, zero phone-home)

## not tested yet / next RLVR milestone

1. **Pre-booted Linux microVM snapshot restore** over the same AVX2 4K dirty-page loop for full POSIX multi-file repo grading (`pytest`, `gcc`, `rustc`) — current `10.68 us` exec / `12.00 us` reset receipts cover flat bare-metal x86-64 guest payloads only.
2. **Long-context & streaming RLVR primitives:** `T=2048/4096` shared-prefix GRPO KV (`G=8..64` rollouts sharing one prompt prefill, cutting KV VRAM to offset dual-bank overhead), paged KV + continuous iteration-level batching for heavy-tailed CoT lengths, and temperature/top-p sampling with exact FP32 per-token logprobs.
3. **Co-located bare-metal & AMD MI300X (`gfx942`) proof:** unified HIP/`hipBLASLt` + Wave64 port for single-card 192 GB MI300X dual-bank 32B (`~131 GB` HBM3, zero TP) co-located with EPYC `/dev/kvm` on one bare-metal host (cloud Blackwell container lacked `/dev/kvm`; H100 `sm_90` live run pending).
4. **Multi-GPU & quantized ingress:** multi-GPU NCCL/RCCL weight sync, FP8 (`e4m3fn`/`e4m3fnuz`), and sparse MoE (currently single-GPU dense FP16 Qwen2.5).

Eval binary requests -> `srijaan@proton.me`
