# mantyq-eval

Offline verifier, public C11 header (`include/mantyq.h`), and hardware receipts for `mantyq` (`commit dd0ca6b`: `3,754` raw LOC unified CUDA/HIP `core/` + `1,777` code LOC / `2,047` raw LOC `/dev/kvm` `tcb/`).

Source code stays private. Eval ships as air-gapped native binaries (`libmantyq_eval.so` for CUDA `PTX=0` SASS-only and `libmantyq_eval_rocm.so` for ROCm `gfx942`/`gfx950` `-fno-gpu-rdc` zero-bitcode, `-fvisibility=hidden`, exact `14` public `mantyq_*` symbols in `dd0ca6b`, offline NDA eval-window guard via `CLOCK_REALTIME` with zero phone-home — not tamper-proof DRM).

## files

- [`include/mantyq.h`](include/mantyq.h) -> public C11 ABI header (`207` LOC, `14` `mantyq_*` functions, `MANTYQ_ERR_EXPIRED = -9`)
- [`outer/verl_sandbox_reward.py`](outer/verl_sandbox_reward.py) -> zero-dep Python `ctypes` `MantyqCodeVerifier` + `compute_score()` bridge over [`include/mantyq.h`](include/mantyq.h) for `veRL` / `vime` / `slime`
- [`scripts/verify.sh`](scripts/verify.sh) -> offline ELF, ABI symbol (`14/14` `MANTYQ_1.0`), `DT_NEEDED`, CUDA `PTX=0`/SASS, ROCm zero-bitcode, and host probe (no root, no Python, no network)
- [`docs/verify.md`](docs/verify.md) -> how to run `verify.sh`, expected outputs, and offline NDA eval-window guard semantics
- [`docs/architecture.md`](docs/architecture.md) -> `core/` and `tcb/` internals, full benchmark tables, honest caveats, and MI300X roadmap
- [`receipts/`](receipts/) -> 8 verified JSON/txt hardware receipts (4 Blackwell `sm_120` `66ccb79` GPU receipts + 4 `/dev/kvm` `dd0ca6b` microVM/TCB/fuzz receipts)
- [`SHA256SUMS`](SHA256SUMS) -> checksums for public header, reward bridge, and all 8 receipts (per-build eval `.so` digests ship with each eval binary)

## run

```sh
sha256sum -c --ignore-missing SHA256SUMS
./scripts/verify.sh libmantyq_eval.so
./scripts/verify.sh libmantyq_eval_rocm.so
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

## RLVR reward bridge ([`outer/verl_sandbox_reward.py`](outer/verl_sandbox_reward.py))

Zero-dep Python `ctypes` drop-in for `veRL`, `vime`, and `slime` backed by the `/dev/kvm` Linux 6.12 microVM pool:

```python
from outer.verl_sandbox_reward import MantyqCodeVerifier, compute_score

with MantyqCodeVerifier(pool_size=2) as verifier:
    py_score = compute_score("mbpp_python", model_out_py, pytest_code, {"verifier": verifier})
    c_score = compute_score(
        "humaneval_c11", model_out_c,
        {"test_code": c_test, "files": {"sol.h": c_hdr}},
        {"verifier": verifier, "language": "c", "timeout_ms": 5000},
    )
```

## numbers

Three explicit silicon boundaries — never blended:

**1. Live `/dev/kvm` silicon (`commit dd0ca6b`, `tcb/` `1,777` code LOC / `2,047` raw LOC)** — Intel Core i5-8265U, Linux `6.19.10-300.fc44.x86_64` (`receipts/local_microvm_bench.json`, `local_tcb_bench.json`, `local_tcb_hostile.json`, `local_fuzz_stats.txt`):
- Linux 6.12 microVM snapshot (`pytest 8.3.4`, 30 runs) -> `39.67 ms` wall p50 (`37.35 ms` exec + `2.33 ms` AVX2 reset, `2,667` dirty pages) vs `docker run --rm --network=none` `550.65 ms` (**`13.88x` faster**)
- Linux 6.12 microVM snapshot (`gcc 14.2.0 -O2` C11, 30 runs) -> `63.18 ms` wall p50 (`60.82 ms` exec + `1.90 ms` AVX2 reset, `2,115` dirty pages) vs Docker `359.19 ms` (**`5.69x` faster**; note: Alpine microVM `gcc` compiles in RAM tmpfs against `musl`, whereas unisolated Fedora host `gcc` at `69.3 ms` compiles against disk/`glibc`)
- combined 60-run AVX2 dirty-page wipe -> `1.95 ms` p50 / `2.93 ms` p99 (`2,391` mean dirty pages, `2,299.65 ms` cold start, `366.96 MiB` peak VMM RSS), `0 / 60` heap + FS state bleed (`builtins` heap + `/work`)
- `verl_sandbox_reward.py --self-test` -> `9/9` live `/dev/kvm` pass (`250.1 ms` on `250 ms` infinite-loop timeout, 128-proc fork+mem bomb contained & wiped in `22.5 ms`, `/work`+`/etc/hosts` tamper wiped in `0.238 ms`)
- flat bare-metal x86-64 guest reset -> `13.47 us` p50 / `27.28 us` p99 (`200` iters; KVM exec `11.33`/`22.52 us`, cold start `11.685 ms`; NS fallback reset `9.04`/`17.19 us`, cold start `2.666 ms`)
- hostile KVM + NS suite -> `6/6` pass (`failures=0`: infinite loop killed `50.087 ms` / wall `50.192 ms` vs `50 ms` limit, `757`-page RAM spray bit-identical restore `0.435 ms`, `3/3` OOB PIO `0x500` blocked, MMIO/PIO/`0x501` clean reset `-8/-8/-7`, `openat` killed with `SIGSYS (31)` + clean respawn, `0/128` B state leak)
- `libFuzzer` + ASan/UBSan -> `25,994,291` runs in `31 s` (`838,525 exec/s`, `487 MiB` peak RSS, `0` crashes)

**2. Live GPU silicon (`commit 66ccb79`)** — NVIDIA RTX PRO 6000 Blackwell (`sm_120`, `97,887 MiB` VRAM, CUDA `13.0` / `nvcc 13.0.88`, measured raw GDDR7 D2D `1,458.4 GB/s`) vs `vLLM 0.35.0` (`FLASHINFER` XQA, FP16, `gpu_memory_utilization=0.90`, prefix cache on) on `Qwen/Qwen2.5-Coder-7B-Instruct` & `14B-Instruct` (separate machine from KVM host):
- parity -> `0.9999894-0.9999967` (7B, `max_abs=0.0191`) and `0.9999915-0.9999993` (14B, `max_abs=0.0257`) logit cosine vs HF FP16, `4/4` bit-exact greedy (`438/438` 7B, `467/467` 14B, `first_diff=-1`), `4/4` C11 compile+test
- dual-bank swap stall -> `0.69 us` (7B) / `0.76 us` (14B) full-model GPU D2D (`31.43 ms` @ `484.67 GB/s`, `339/339` slices; `63.32 ms` @ `466.53 GB/s`, `579/579` slices), `1.77 us` (7B) / `2.49 us` (14B) PCIe H2D (`1,114.0 ms` @ `13.67 GB/s`; `2,172.3 ms` @ `13.60 GB/s`), `0` graph recaptures, `0` torn reads (vs vLLM `5,867.2 ms` / `11,949.6 ms` stop-the-world disk `reload_weights()`) — targets asynchronous / streaming RLVR (eliminating the batch-drain bubble while long CoT stragglers finish; in standard synchronous GRPO with 20-60 s rollouts, a ~200 ms NCCL broadcast is minor)
- cold start / CPU RSS -> `2,884.8 ms` vs `21,869.3 ms` (7B, `7.58x`), `3,954.5 ms` vs `43,841.2 ms` (14B, `11.09x`); `1,250.3 MiB` vs `10,167.9 MiB` (7B, `8.13x` lower) and `1,256.5 MiB` vs `11,988.4 MiB` (14B, `9.54x` lower)
- GPU VRAM (tradeoff) -> `33,940 MiB` (7B dual-bank `30.46 GB` + fixed KV) / `63,762 MiB` (14B dual-bank `59.08 GB` + fixed KV) vs vLLM `86,006 MiB` / `85,890 MiB` (`1x` weights + `0.90` KV pool)
- decode `tok/s` (`T=128`) -> 7B beats vLLM at `B=1` (`95.35` vs `92.97`, `+2.6%`), `B=4` (`376.97` vs `376.35`, `+0.2%`), `B=32` (`2,856.85` vs `2,825.87`, `+1.1%`), `98.8%` at `B=8` (`750.13` vs `759.26`), `98.3%` at `B=16` (`1,482.66` vs `1,508.04`); 14B beats vLLM at `B=1` (`50.36` vs `47.36`, `+6.3%`), `98.5-98.6%` at `B=4..16` (`189.70`/`376.62`/`743.07` vs `192.63`/`382.06`/`754.25`); RLVR `B=16 T=512` E2E `97.0%` on 7B (`1,438.07` vs `1,482.13 tok/s`) and `96.7%` on 14B (`717.04` vs `741.82 tok/s`)
- eval binary (`66ccb79` Blackwell `sm_120` audit) -> `libmantyq_eval.so` (`sm_120` SASS-only, `PTX=0`, `-fvisibility=hidden`, public `mantyq_*@@MANTYQ_1.0` ABI only, `strip --strip-unneeded`, offline NDA eval-window guard `MANTYQ_ERR_EXPIRED = -9`, zero phone-home)

**3. Locally verified, pending MI300X silicon (`commit dd0ca6b`, `core/` `3,754` raw LOC, `make test-core-local`)**:
- strict `g++ -Wall -Wextra -Werror` dual-backend syntax/typecheck across CUDA Wave32, ROCm CDNA3 `gfx942` Wave64/FNUZ, and ROCm CDNA4 `gfx950` Wave64/OCP FP8 (single `core/engine.cu` via `core/gpu_compat.h`)
- Wave32/Wave64 reductions (`64..512` + subwarp16)
- shared-prefix GRPO KV parity (`mantyq_prefill_prefix` / `mantyq_generate_grpo`): `T=2048+128, G=16` (`max_abs_err=1.243e-08`) and `T=4096+128, G=16` (`7.840e-09`)
- deterministic zero-scratch binary-search `top_p` + exact FP32 per-token logprobs on `V=152,064` (`+-316` logits, `max_lp_err=2.532e-06` vs FP64 `F.log_softmax`)
- FP8 (`e4m3fn` 128x128 & `e4m3fnuz` per-tensor) bank layout metadata (`15.23 GB` FP16 / `8.71 GB` FP8 on 7B) + `make release-eval-rocm` (`gfx942`/`gfx950`, `-fno-gpu-rdc`, stripped)

## next (not yet measured on live silicon)

1. **Live single-card 192 GB AMD Instinct MI300X (`gfx942`) 32B dual-bank + co-located EPYC `/dev/kvm`** on one bare-metal host (`~131 GB` HBM3 + `~61 GB` KV, zero TP; cloud Blackwell container lacked `/dev/kvm`).
2. **Paged KV + continuous iteration-level batching** for heavy-tailed CoT lengths.
3. **FP8 GEMMs** (consuming the verified `e4m3fn` / `e4m3fnuz` bank layout metadata).
4. **Multi-GPU NCCL/RCCL weight sync & sparse MoE.**

Eval binary requests -> `srijaan@proton.me`
