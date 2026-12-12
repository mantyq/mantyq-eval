# architecture

`mantyq` (`commit 66ccb79`) is a clean-room C11, CUDA, and `/dev/kvm` runtime for closed-loop RLVR coding pipelines. Total runtime footprint is `2,990` raw LOC in `core/` (`+ 129` LOC in [`include/mantyq.h`](../include/mantyq.h)) and `1,364` code LOC (`1,625` raw LOC) in `tcb/`. Zero Python, PyTorch, or Docker inside the runtime; zero hot-path `malloc`/`cudaMalloc`.

```text
pcie h2d (13.6 gb/s) / gpu d2d (484.7 gb/s) -> [bank 1] (inactive)
                                                   |
decode (cuda graph, uint4 gqa) -> [atomic flip: 0.69-2.49 us] -> [bank 1 live]
                                                   |
                                       AF_UNIX SOCK_SEQPACKET
                                                   |
tcb/ worker (1,364 code loc) -> /dev/kvm + avx2 4k restore (12.00 us p50)
```

## `core/` — dual-bank CUDA inference (`2,990` raw LOC)

- **Dual-bank fused weight slabs:** Allocates two contiguous FP16 weight banks in VRAM (`bank[0]`, `bank[1]`), packing `[W_q; W_k; W_v]`, `[b_q; b_k; b_v]`, and `[W_gate; W_up]` contiguously per layer to cut `7 -> 4` `cuBLASLt` GEMMs/layer while preserving per-tensor sub-offsets for incremental or PyTorch GPU-to-GPU D2D slice updates. Supports untied `lm_head.weight` (`tie_word_embeddings=false`) and multi-shard HuggingFace `.safetensors` (`model.safetensors.index.json`).
- **Exact Qwen2.5 numerical invariants:** Uses `CUBLAS_COMPUTE_32F` + `CUBLASLT_EPILOGUE_BIAS` so Qwen2.5's `+-316` Q/K/V bias addition runs in FP32 inside the GEMM epilogue prior to FP16 output, preventing BF16/FP16 cancellation drift. Precomputes an FP64->FP32 RoPE table once at init (eliminating per-step FP64 `sincos()` stalls) and stores KV in transposed `[L, B, nKV, max_seq, D]` layout for contiguous 256-byte bursts.
- **Batched prefill & zero-spill decode:** Packs active prompts into ragged batched prefill rows for single-shot Tensor Core GEMMs and vectorized 128-bit (`uint4`) causal prefill attention. Decode uses zero-spill fused residual+RMSNorm, `uint4` `exp2f` online-softmax GQA decode attention (`47-64` regs, `0` stack spills), cold-GDDR7 slice-stepping `cuBLASLt` autotuning (`64 MiB` workspace), and pre-captured CUDA graphs with baked bank index (`exec[0]`/`exec[1]`, `0` recaptures, `0` Copy-Engine lock contention on live flips).
- **Overlapped weight ingress (zero-drain async RLVR):** Double-buffered pinned PCIe H2D staging (`13.60-13.67 GB/s`, in-place GPU BF16->FP16 conversion, `madvise(MADV_DONTNEED)` keeping host RSS near `1.25 GiB`) or direct in-VRAM PyTorch GPU-to-GPU D2D staging (`466.53-484.67 GB/s`) runs on a dedicated copy stream while active decode executes, flipping atomically at a decode step boundary in `0.69-0.76 us` (D2D) / `1.77-2.49 us` (PCIe). Built specifically for asynchronous / streaming RLVR: eliminates the stop-the-world batch-drain bubble where fast trajectories idle while long CoT stragglers finish before an NCCL weight swap.

## `tcb/` — process-isolated security TCB (`1,364` code / `1,625` raw LOC)

Five minimal files (`ipc.h` 117, `page_ops.S` 101, `vmm_kvm.c` 691, `vmm_ns.c` 249, `vmm_client.c` 206 code LOC; `make check-tcb`: PASS `<= 2,500` code / `<= 3,000` raw), compiled with `-std=c11 -O3 -Wall -Wextra -Werror -Wconversion -Wshadow -fstack-protector-strong -D_FORTIFY_SOURCE=2`:

- **Process isolation:** Launched via `socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC)` + `posix_spawn` passing only FD `3` (never raw `fork()` inheriting CUDA/mmap state). Worker drops privileges and installs a strict `seccomp-bpf` allowlist (`SECCOMP_RET_KILL_PROCESS` default) after Phase 1 VM snapshot init and permanent closure of `/dev/kvm` and guest image FDs.
- **Dirty-page reset & guest payload scope:** Enforces overflow-proof guest memory bounds on every PIO exit, aborts on any exit other than PIO `OUT 0x500` (done) / `0x501` (fault), kills runaway code via race-free `vcpu_run->immediate_exit` + `tgkill(SIGUSR1)` watchdog, and resets dirty 4K pages via `KVM_GET_DIRTY_LOG` + `__builtin_ctzll` + static x86_64 GAS AVX2 `mantyq_restore_page_4k`. Current `10.68 us` exec / `12.00 us` reset receipts measure **flat bare-metal x86-64 guest payloads** (compiled C / algorithmic / WASM verifiers), not a booted Linux guest kernel running `pytest`, `gcc`, or `rustc` over multi-file git repos; pre-booted Linux microVM snapshot restore over the same AVX2 4K dirty-page loop is the next `tcb/` milestone for full POSIX repo grading.
- **Fallback & respawn:** Ships `mantyq-ns` (Linux namespaces + `seccomp-bpf` + `rlimit` + `SIGKILL` watchdog over the same `SOCK_SEQPACKET` protocol) for hosts without `/dev/kvm`. Client detects worker death/`SIGSYS`, returns `MANTYQ_SANDBOX_VIOLATION`, and respawns cleanly.

## verified receipts (`commit 66ccb79`)

### GPU host — NVIDIA RTX PRO 6000 Blackwell (`sm_120`, `97,887 MiB` VRAM, CUDA `13.0`) vs `vLLM 0.35.0` (`FLASHINFER` XQA, FP16)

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

### TCB host — Linux `/dev/kvm`, Intel Core i5-8265U (4C/8T)

- `make check-tcb`: `1,364` code LOC / `1,625` raw LOC (`PASS`).
- Hostile suite ([`local_tcb_hostile.json`](../receipts/local_tcb_hostile.json)): `6/6` KVM hostile + NS fallback pass (`failures=0`), infinite loop killed `50.080 ms` (`50 ms` timeout), `757`-page RAM spray bit-identical restore `0.630 ms` (`0xb1c84d1132e04a3f`), `3/3` OOB PIO `0x500` blocked (`-7`), MMIO/PIO/`0x501` clean reset (`-8/-8/-7`), `openat` killed with `SIGSYS (31)` + clean respawn, `0/128` B state leak.
- Microbenchmark ([`local_tcb_bench.json`](../receipts/local_tcb_bench.json)): KVM reset `12.00 us` p50 / `34.79 us` p99 (`200` iters, exec `10.68`/`16.92 us`, cold start `12.650 ms`); NS fallback reset `13.77 us` p50 / `19.19 us` p99 (`30` iters, cold start `2.337 ms`).
- Fuzzing ([`local_fuzz_stats.txt`](../receipts/local_fuzz_stats.txt)): `47,398,956` runs in `61 s` (`777,032 exec/s`, `486 MiB` peak RSS, `0` crashes) under `libFuzzer` + ASan/UBSan.

## caveats & roadmap

- **VRAM & sync-vs-async tradeoff:** Mantyq commits `2x` weight banks in VRAM (`30.46 GB` 7B, `59.08 GB` 14B) plus a fixed KV cache to guarantee `0.69-2.49 us` atomic flips with `0` graph recaptures. vLLM's `~86 GiB` footprint reflects `--gpu-memory-utilization 0.90` PagedAttention KV pre-reservation, not minimum model memory. In standard synchronous GRPO with 20-60 s rollouts, a ~200 ms NCCL broadcast is minor; dual-bank pays for itself in continuous no-drain async RLVR (eliminating the batch-drain bubble while long CoT stragglers finish) and on high-HBM cards (192 GB MI300X / 288 GB MI355X).
- **Weight reload scope:** vLLM's `5.87 s` / `11.95 s` numbers measure stop-the-world disk `reload_weights()`. Production RL frameworks push weights via NCCL/IPC in hundreds of ms (still requiring a batch-drain + stop-the-world barrier vs Mantyq's `0.69-0.76 us` overlapped D2D flip).
- **KVM guest scope:** The `10.68 us` exec / `12.00 us` reset receipts measure flat bare-metal x86-64 guest payloads (compiled C / algorithmic / WASM verifiers), not a booted Linux guest kernel running `pytest`, `gcc`, or `rustc` over multi-file git repos. Pre-booted Linux microVM snapshot restore over the same AVX2 4K dirty-page loop is the next `tcb/` milestone for full POSIX repo grading.
- **Separate hosts:** The cloud Blackwell `sm_120` container did not expose `/dev/kvm`, so GPU and KVM suites ran on separate machines.
- **Next closed-loop RLVR milestone:**
  1. `T=2048/4096` shared-prefix GRPO KV (`G=8..64` rollouts sharing one prompt prefill, cutting KV VRAM to offset dual-bank overhead).
  2. Paged KV + continuous iteration-level batching for heavy-tailed CoT lengths.
  3. Temperature/top-p sampling with exact FP32 per-token logprobs.
  4. Unified HIP/`hipBLASLt` + native Wave64 port (`gfx942`/`gfx950`) for single-card 192 GB AMD Instinct MI300X running dual-bank `Qwen2.5-Coder-32B-Instruct` FP16 (`~131 GB` HBM3 + `~61 GB` KV, zero TP) + co-located EPYC `/dev/kvm` on one bare-metal host.
  5. Pre-booted Linux microVM snapshot restore in `tcb/`, FP8 (`e4m3fn` / `e4m3fnuz`), sparse MoE, and multi-GPU NCCL/RCCL weight ingress.

Eval binary requests -> `srijaan@proton.me`
