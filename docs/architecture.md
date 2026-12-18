# architecture

`mantyq` (`commit dd0ca6b`) is a clean-room C11, unified CUDA/HIP, and `/dev/kvm` runtime for closed-loop RLVR coding pipelines. Total runtime footprint is `3,754` raw LOC in `core/` (one `core/engine.cu` + `core/gpu_compat.h` + `core/loader.c`; `+ 207` LOC in [`include/mantyq.h`](../include/mantyq.h)) and `1,777` code LOC (`2,047` raw LOC) in `tcb/`. Zero Python, PyTorch, or Docker inside the runtime; zero hot-path `malloc`/`cudaMalloc`/`hipMalloc`.

```text
pcie h2d (13.6 gb/s) / gpu d2d (484.7 gb/s) -> [bank 1] (inactive)
                                                   |
decode (cuda/hip graph, uint4 gqa) -> [atomic flip: 0.69-2.49 us] -> [bank 1 live]
                                                   |
                                       AF_UNIX SOCK_SEQPACKET
                                                   |
tcb/ worker (1,777 code loc) -> /dev/kvm (linux 6.12 microvm: 39.67 ms pytest / 63.18 ms gcc, 1.95 ms avx2 wipe | flat guest: 13.47 us p50)
```

## `core/` — unified CUDA/HIP dual-bank decode, shared-prefix GRPO, & exact FP32 logprobs (`3,754` raw LOC)

- **Dual-bank fused weight slabs (verified live on Blackwell `sm_120`, `commit 66ccb79`):** Allocates two contiguous FP16 weight banks in VRAM (`bank[0]`, `bank[1]`), packing `[W_q; W_k; W_v]`, `[b_q; b_k; b_v]`, and `[W_gate; W_up]` contiguously per layer to cut `7 -> 4` `cuBLASLt`/`hipBLASLt` GEMMs/layer while preserving per-tensor sub-offsets for incremental or PyTorch GPU-to-GPU D2D slice updates. Supports untied `lm_head.weight` (`tie_word_embeddings=false`) and multi-shard HuggingFace `.safetensors` (`model.safetensors.index.json`).
- **Exact Qwen2.5 numerical invariants:** Uses `CUBLAS_COMPUTE_32F` + `CUBLASLT_EPILOGUE_BIAS` so Qwen2.5's `+-316` Q/K/V bias addition runs in FP32 inside the GEMM epilogue prior to FP16 output, preventing BF16/FP16 cancellation drift. Precomputes an FP64->FP32 RoPE table once at init and stores KV in transposed `[L, B, nKV, max_seq, D]` layout for contiguous 256-byte bursts.
- **Batched prefill, zero-spill decode & overlapped ingress:** Packs active prompts into ragged batched prefill rows and vectorized 128-bit (`uint4`) causal attention; decode uses zero-spill fused residual+RMSNorm, `uint4` `exp2f` online-softmax GQA decode attention (`47-64` regs, `0` stack spills), and pre-captured CUDA graphs with baked bank index (`exec[0]`/`exec[1]`, `0` recaptures, `0` Copy-Engine lock contention). Streams weights asynchronously via double-buffered pinned PCIe H2D (`13.60-13.67 GB/s`, in-place GPU BF16->FP16, `madvise(MADV_DONTNEED)` keeping host RSS at `~1.25 GiB`) or GPU D2D (`466.53-484.67 GB/s`), flipping atomically at a decode step boundary in `0.69-0.76 us` (D2D) / `1.77-2.49 us` (PCIe) to eliminate the async/streaming RLVR batch-drain bubble.
- **Unified CUDA/HIP, shared-prefix GRPO, deterministic `top_p` + FP32 logprobs, & FP8 metadata (`commit dd0ca6b`, locally verified, pending MI300X silicon):**
  - Unified `core/gpu_compat.h` compiling one `core/engine.cu` across `Wave32` CUDA (`nvcc`/`cuBLASLt`) and `Wave64` ROCm (`hipcc`/`hipBLASLt` for CDNA3 `gfx942` & CDNA4 `gfx950`), with `make release-eval-rocm` (`-fno-gpu-rdc`, `-fvisibility=hidden`, stripped).
  - `mantyq_prefill_prefix` / `mantyq_generate_grpo`: shared-prefix KV (`[L, 1, nKV, T, D]` for `T=2048/4096`, `G=1..64` rollouts sharing one prompt prefill with private suffix KV to offset dual-bank weight VRAM).
  - `mantyq_generate_batch_logprobs` / `mantyq_generate_grpo`: deterministic stateless counter PRNG + zero-scratch binary-search `top_p` + exact FP32 per-token logprobs (`(logits[tok] * inv_temp) - logsumexp(logits * inv_temp)`, matching `F.log_softmax(logits / T)`).
  - Backward-compatible FP8 (`MANTYQ_DTYPE_FP8_E4M3FN` 128x128 & `MANTYQ_DTYPE_FP8_E4M3FNUZ` per-tensor) bank layout metadata (`15.23 GB` FP16 / `8.71 GB` FP8 on 7B).

## `tcb/` — `/dev/kvm` Linux 6.12 microVM snapshot & flat-guest worker (`1,777` code / `2,047` raw LOC)

Five minimal files (`vmm_kvm.c` 1,030, `vmm_client.c` 256, `vmm_ns.c` 249, `ipc.h` 141, `page_ops.S` 101 code LOC; `make check-tcb`: PASS `<= 2,500` code / `<= 3,000` raw), compiled with `-std=c11 -O3 -Wall -Wextra -Werror -Wconversion -Wshadow -fstack-protector-strong -D_FORTIFY_SOURCE=2`:

- **Process isolation:** Launched via `socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC)` + `posix_spawn` passing only FD `3` (never raw `fork()` inheriting GPU/mmap state). Worker drops privileges and installs a strict `seccomp-bpf` allowlist (`SECCOMP_RET_KILL_PROCESS` default) after Phase 1 VM snapshot init and permanent closure of `/dev/kvm` and guest image FDs.
- **Mode 1 — Linux 6.12 microVM snapshot (`pytest 8.3.4` + `gcc 14.2.0`):** Direct 64-bit Linux kernel boot (zero PCI/ACPI/virtio, flat MMIO ring at `0x30000000`, PIO `0x501`/`0x502`) with a pre-warmed Python/`pytest` zygote frozen before `PIO 0x501`. Static x86_64 GAS AVX2 `mantyq_restore_page_4k` (with `MADV_DONTNEED` overflow guard) wipes `/work`+`/etc` and the live Python interpreter heap (`builtins`, `sys.modules`) bit-for-bit back to the snapshot in `1.95 ms` p50 / `2.93 ms` p99 (`0/60` state bleed). Exposed to `veRL`, `vime`, and `slime` via `outer/verl_sandbox_reward.py` (`compute_score()`).
- **Mode 2 — Flat bare-metal x86-64 guest & NS fallback:** `13.47 us` p50 / `27.28 us` p99 reset (`11.33 us` exec p50, `11.685 ms` cold start, `200` iters) for flat compiled C/algorithmic payloads, plus `mantyq-ns` (Linux namespaces + `seccomp-bpf` + `rlimit` + `SIGKILL` watchdog over the same `SOCK_SEQPACKET` protocol) for hosts without `/dev/kvm`.

## verified receipts

### 1. Live GPU silicon (`commit 66ccb79`) — NVIDIA RTX PRO 6000 Blackwell (`sm_120`, `97,887 MiB` VRAM, CUDA `13.0`) vs `vLLM 0.35.0` (`FLASHINFER` XQA, FP16)

| Metric | 7B Mantyq | 7B vLLM `0.35.0` | 14B Mantyq | 14B vLLM `0.35.0` |
| :--- | :---: | :---: | :---: | :---: |
| Logit cosine vs HF FP16 | `0.9999894-0.9999967` | N/A (`4/4` HF match) | `0.9999915-0.9999993` | N/A (`4/4` HF match) |
| Greedy match / C11 pass | `4/4` (`438/438`) / `4/4` | `4/4` / `4/4` | `4/4` (`467/467`) / `4/4` | `4/4` / `4/4` |
| Cold start (proc -> 1st tok) | `2,884.8 ms` (`7.58x`) | `21,869.3 ms` | `3,954.5 ms` (`11.09x`) | `43,841.2 ms` |
| PCIe H2D staging (overlapped) | `1,114.0 ms` (`13.67 GB/s`) | `5,867.2 ms` *(disk)* | `2,172.3 ms` (`13.60 GB/s`) | `11,949.6 ms` *(disk)* |
| GPU D2D staging (overlapped) | `31.43 ms` (`484.67 GB/s`) | *(NCCL/IPC req)* | `63.32 ms` (`466.53 GB/s`) | *(NCCL/IPC req)* |
| Foreground flip stall | `0.69 us` D2D / `1.77 us` PCIe | `5,867.2 ms` *(disk)* | `0.76 us` D2D / `2.49 us` PCIe | `11,949.6 ms` *(disk)* |
| Peak CPU RSS | `1,250.3 MiB` (`8.13x` lower) | `10,167.9 MiB` | `1,256.5 MiB` (`9.54x` lower) | `11,988.4 MiB` |
| Peak GPU VRAM *(tradeoff)* | `33,940 MiB` *(2x + KV)* | `86,006 MiB` *(0.90 pool)* | `63,762 MiB` *(2x + KV)* | `85,890 MiB` *(0.90 pool)* |
| Decode `B=1` (`T=128`) | `95.35 tok/s` (`+2.6%`) | `92.97 tok/s` | `50.36 tok/s` (`+6.3%`) | `47.36 tok/s` |
| Decode `B=4` (`T=128`) | `376.97 tok/s` (`+0.2%`) | `376.35 tok/s` | `189.70 tok/s` (`98.5%`) | `192.63 tok/s` |
| Decode `B=8` (`T=128`) | `750.13 tok/s` (`98.8%`) | `759.26 tok/s` | `376.62 tok/s` (`98.6%`) | `382.06 tok/s` |
| Decode `B=16` (`T=128`) | `1,482.66 tok/s` (`98.3%`) | `1,508.04 tok/s` | `743.07 tok/s` (`98.5%`) | `754.25 tok/s` |
| Decode `B=32` (`T=128`) | `2,856.85 tok/s` (`+1.1%`) | `2,825.87 tok/s` | N/A | N/A |
| RLVR `B=16 T=512` (dec / E2E) | `1,458.76` / `1,438.07` | `1,487.41` / `1,482.13` | `727.35` / `717.04` | `744.19` / `741.82` |

Raw receipts: [`g4_coder7b_parity.json`](../receipts/g4_coder7b_parity.json), [`g4_coder7b_vs_vllm.json`](../receipts/g4_coder7b_vs_vllm.json), [`g4_coder14b_parity.json`](../receipts/g4_coder14b_parity.json), [`g4_coder14b_vs_vllm.json`](../receipts/g4_coder14b_vs_vllm.json).

### 2. Live `/dev/kvm` silicon (`commit dd0ca6b`) — Intel Core i5-8265U, Linux `6.19.10-300.fc44.x86_64`

#### Linux 6.12 microVM snapshot vs Docker ([`local_microvm_bench.json`](../receipts/local_microvm_bench.json))

| Metric | Mantyq KVM microVM (`dd0ca6b`) | `docker run --rm --network=none` | Delta / Host tmpdir |
| :--- | :---: | :---: | :---: |
| Isolation boundary | Hardware VM (separate Linux 6.12 kernel) | Shared host kernel (`ns + cgroups`) | Host tmpdir: none |
| `pytest 8.3.4` wall p50 (30 runs) | `39.67 ms` (`37.35 ms` exec + `2.33 ms` reset, `2,667` dirty pages) | `550.65 ms` (p99 `687.97 ms`) | **`13.88x` faster** *(host py: `31.28 ms`, no pytest)* |
| `gcc 14.2.0 -O2` C11 wall p50 (30 runs) | `63.18 ms` (`60.82 ms` exec + `1.90 ms` reset, `2,115` dirty pages) | `359.19 ms` (p99 `465.42 ms`) | **`5.69x` faster** *(host disk/glibc: `69.3 ms`\*)* |
| Combined 60-run AVX2 dirty-page reset | `1.95 ms` p50 / `2.93 ms` p99 (`2,391` mean dirty pages) | N/A | Cold start `2,299.65 ms`, peak RSS `366.96 MiB` |
| Heap + FS state bleed (60 runs) | `0 / 60` (`builtins` heap + `/work`) | `0` (ephemeral) | `60/60` checks passed |
| `verl_sandbox_reward.py --self-test` | `9/9` live `/dev/kvm` pass | N/A | `250.1 ms` on `250 ms` inf-loop timeout; 128-proc fork+mem bomb wiped `22.5 ms`; `/work`+`/etc/hosts` tamper wiped `0.238 ms` |

#### Security TCB, flat-guest KVM, hostile suite, & fuzz soak (`commit dd0ca6b`)

- `make check-tcb`: `1,777` code LOC / `2,047` raw LOC (`vmm_kvm.c` 1,030, `vmm_client.c` 256, `vmm_ns.c` 249, `ipc.h` 141, `page_ops.S` 101; `PASS`).
- Hostile suite ([`local_tcb_hostile.json`](../receipts/local_tcb_hostile.json)): `6/6` KVM hostile + NS fallback pass (`failures=0`), infinite loop killed `50.087 ms` (wall `50.192 ms`, `50 ms` timeout), `757`-page RAM spray bit-identical restore `0.435 ms` (`0xb1c84d1132e04a3f`), `3/3` OOB PIO `0x500` blocked, MMIO/PIO/`0x501` clean reset (`-8/-8/-7`), `openat` killed with `SIGSYS (31)` + clean respawn, `0/128` B state leak.
- Flat-guest microbenchmark ([`local_tcb_bench.json`](../receipts/local_tcb_bench.json)): KVM reset `13.47 us` p50 / `27.28 us` p99 (`200` iters, exec `11.33`/`22.52 us`, cold start `11.685 ms`); NS fallback reset `9.04 us` p50 / `17.19 us` p99 (`30` iters, exec `1,720.44`/`2,224.95 us`, cold start `2.666 ms`).
- Fuzzing ([`local_fuzz_stats.txt`](../receipts/local_fuzz_stats.txt)): `25,994,291` runs in `31 s` (`838,525 exec/s`, `487 MiB` peak RSS, `0` crashes) under `libFuzzer` + ASan/UBSan.

### 3. Locally verified, pending MI300X silicon (`commit dd0ca6b`, `make test-core-local`)

- Strict `g++ -Wall -Wextra -Werror` dual-backend syntax/typecheck: CUDA (`Wave32`), ROCm CDNA3 `gfx942` (`Wave64`, FNUZ), ROCm CDNA4 `gfx950` (`Wave64`, OCP FP8).
- Wave32/Wave64 reductions (`64..512` + subwarp16).
- Shared-prefix GRPO KV parity: `T=2048+128, G=16` (`max_abs_err=1.243e-08`) and `T=4096+128, G=16` (`max_abs_err=7.840e-09`).
- Deterministic binary-search `top_p` + exact FP32 logprobs on `V=152,064` (`+-316` logits, `max_lp_err=2.532e-06` vs FP64 `F.log_softmax`).
- FP8 (`e4m3fn` 128x128 & `e4m3fnuz` per-tensor) bank layout metadata (`15.23 GB` FP16 / `8.71 GB` FP8 on 7B, `scales=1,605,632 B`).

## honest caveats & roadmap

- **VRAM & sync-vs-async tradeoff:** Mantyq commits `2x` weight banks in VRAM (`30.46 GB` 7B, `59.08 GB` 14B) plus KV cache to guarantee `0.69-2.49 us` atomic flips with `0` graph recaptures. vLLM's `~86 GiB` footprint reflects `--gpu-memory-utilization 0.90` PagedAttention KV pre-reservation, not minimum model memory. In standard synchronous GRPO with 20-60 s rollouts, a ~200 ms NCCL broadcast is minor; dual-bank pays for itself in continuous no-drain async RLVR (eliminating the batch-drain bubble while long CoT stragglers finish) and on high-HBM cards (192 GB MI300X / 288 GB MI355X).
- **Weight reload scope:** vLLM's `5.87 s` / `11.95 s` numbers measure stop-the-world disk `reload_weights()`. Production RL frameworks push weights via NCCL/IPC in hundreds of ms (still requiring a batch-drain + stop-the-world barrier vs Mantyq's `0.69-0.76 us` overlapped D2D flip).
- **MicroVM `gcc` caveat:** Alpine Linux 6.12 microVM `gcc` (`63.18 ms`) compiles in RAM tmpfs against `musl`, whereas unisolated Fedora host `gcc` (`69.3 ms`) compiles against disk/`glibc`. The apples-to-apples isolation comparison is against Alpine `docker run --rm --network=none` (`359.19 ms`, `5.69x` slower for `gcc`; `550.65 ms`, `13.88x` slower for `pytest`).
- **Separate hosts:** The cloud Blackwell `sm_120` container did not expose `/dev/kvm`, so live GPU (`66ccb79`) and `/dev/kvm` (`dd0ca6b`) suites ran on separate machines.
- **Shipped vs next:** Shipped & verified in `dd0ca6b`: live `/dev/kvm` Linux 6.12 microVM `pytest`/`gcc` grading + `outer/verl_sandbox_reward.py`, plus locally verified unified HIP/Wave64, shared-prefix GRPO KV (`T=2048/4096`), deterministic binary-search `top_p` + exact FP32 logprobs, and FP8 bank layout metadata. Next:
  1. Live single-card 192 GB AMD Instinct MI300X (`gfx942`) dual-bank `Qwen2.5-Coder-32B-Instruct` FP16 (`~131 GB` HBM3 + `~61 GB` KV, zero TP) + co-located EPYC `/dev/kvm` on one bare-metal host.
  2. Paged KV + continuous iteration-level batching for heavy-tailed CoT lengths.
  3. FP8 GEMMs (`e4m3fn` / `e4m3fnuz`).
  4. Multi-GPU NCCL/RCCL weight sync & sparse MoE.

Eval binary requests -> `srijaan@proton.me`
