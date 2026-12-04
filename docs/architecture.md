# architecture

`mantyq-cluster` v4 replaces the usual Ray + vLLM/SGLang + NCCL + Docker/Firecracker RLVR rollout glue with one C11/CUDA shared library (`libmantyq_cluster.so`) and daemon (`mantyq-node`).

No Python, PyTorch, Ray, NCCL, or container daemon in the runtime. Compiled with `-std=gnu11 -Wall -Wextra -Werror` (`+35,492` v4 LOC across `51` files; `96,607` LOC total in private repo, `37,700` in `core/`).

```text
  C11 ABI: MANTYQ_CLUSTER_1.0 (63) | MANTYQ_2.4 (47) | MANTYQ_EVAL_1.0 (42)
  mantyq-node: unix-socket /healthz & /metrics (10 gauges) + Ed25519 gate
                                   |
        GPUDirect RDMA (dlopen libibverbs + DMA-BUF) & P2P relay tree
        64B CRC32C manifests | k-ary tree | dual-bank atomic flip
                     |                              |
          engine a (gpu)                  engine b (/dev/kvm)
          - FP8 (e4m3/e5m2), NVFP4        - custom Linux 6.x microVM VMM
          - sparse MoE + grouped GEMM     - 64-worker CoW memfd pool
          - sm_80/90a/100a/120 cubins     - DIRTY_LOG_RING_ACQ_REL + AVX2
          - continuous KV compactor       - VirtIO-MMIO blk / console
          - dual-bank graph swap          - seccomp-bpf + <=10ms watchdog
```

## parts

- **Engine A** -> native cubins per arch (`sm_80`, `sm_90a`, `sm_100a`, `sm_120`; `0` `tcgen05` on `sm_120`). `8` cubins, `92` funcs, `65,232` SASS insns, `PTX=0`, `STL=0`, `LDL=0`, `ATOMG=0`. No `cudaDeviceSynchronize()` or `atomicAdd` on the decode hot path.
- **weight sync & relay** -> loads `libibverbs.so.1` via `dlopen`, probes `DMA_BUF_FD` (`cuMemGetHandleForAddressRange` / `ibv_reg_dmabuf_mr`) and `CU_MEM_HANDLE_TYPE_FABRIC`. Streams policy chunks over a CRC32C-checked k-ary tree into the inactive weight bank, then flips at a step boundary inside pre-captured CUDA graphs (`0` recaptures).
- **KV compactor & ring** -> compacts fragmented rollout KV slots continuously; lock-free pinned-host ring hands trajectories to Engine B without stalling decode.
- **Engine B** -> in-process `/dev/kvm` microVM pool using `KVM_CAP_DIRTY_LOG_RING_ACQ_REL` + `MADV_NOHUGEPAGE`.
  - `<=512` dirty pages -> AVX2 `VMOVNTDQ` restore + all 5 KVM PV GFNs restored per reset (including wallclock GPA `0x4B564D00`).
  - `>512` dirty pages -> `MADV_DONTNEED` fallback + TLB shootdown.
  - seccomp-bpf vCPU jail, no host NICs, `<=10 ms` `TIMER_ABSTIME` watchdog.
  - guest `rootfs.ext4` includes `bash`/coreutils, Python `3.14` stdlib/`unittest`, `gcc`, `cargo`/`rustc`, `go`+`gocache`, `node`, `git`. `pytest` is only copied if present on the build host and is **not** in the current image.
- **control plane** -> Unix-socket HTTP (`/healthz`, `/metrics`), hardened against NUL-byte framing (`400`, `<0.12 ms`) and Slowloris (`408`/`503`). Exports `10` Prometheus gauges (`8` required + `active_slots`, `active_workers`). Offline Ed25519 key gate (`0` phone-home).

## full test log summary (commit `8692ec9`)

### leg a — RTX PRO 6000 96 GB (`sm_120`, CUDA `13.0.88`, no `/dev/kvm`)

- **tarball** -> `576.5 KiB` (`590,321 B`), 2x bit-identical, `SHA-256: e17f212d49a7902d9c65dc1ad9148a0c3d3b9c49719281db197a85ab15f99e90`
- **kernels (M1)** -> `QMMA.SF`/`OMMA.SF` `cos_qref = 1.000000` (`max_rel_err = 0.000001` FP8 `e4m3`, `0.000000` NVFP4; determinism `max_abs_diff = 0.0`). Quantization floor vs FP32 on random weights: `0.999315-0.999351` (`e4m3`), `0.997322-0.997401` (`e5m2`), `0.991404-0.991642` (NVFP4). `vmm=1`, `fabric=1`.
- **weight swap (M2)** -> `512` steps, `43` swaps, `0` recaptures, `0` torn reads, `p50 = 2.37 us`, `p99 = 2.78 us`, `dmabuf_supported=1`.
- **KV compactor (M3)** -> `14/14` graphs pass.
- **E2E (`test_cluster_e2e`)** -> `0.39 s` for `1,024` rollouts, `occ = 95.26%`, `0` leaks, `0` stalls, `crc_caught = 137`, `reparents = 4`, relay `p50 = 0.15 us`, `VmHWM = 141.42 MiB`.
- **`compute-sanitizer` (4 GPU binaries)** ->
  - `memcheck` -> `4/4` pass, `0` errors, clean exit.
  - `racecheck` -> `4/4` `0` hazards (`0` errors, `0` warnings). `2/4` exited cleanly (`test_fp8_nvfp4_moe_cuda`, `test_kv_compactor_cuda`). `test_rdma_swap_cuda` and `test_cluster_e2e` exited non-zero because instrumentation slowdown and `126,035 MiB` shadow RAM tripped internal `p99 <= 50 us` (`MANTYQ_SANITIZER` unset) and `host_overhead <= 512 MiB` self-asserts (`leaks = 0`).
- **strict GPU E2E** -> `112/112` pass, `0` failed, `0` skipped.

### leg b — Fedora 44 (Linux `6.19.10`, i5-8265U 4C/8T, 24 GiB RAM, no GPU)

- **tarball** -> `140.9 KiB` (`144,297 B`), 2x bit-identical, `SHA-256: 019725ad4f52f003d764426a428e2021f1fb145d3ee5eb78ae65a9e68889c1be`
- **steady resets (`<=512` dirty pages, 64 workers)** ->
  - `test_kvm_microvm` -> `108.09-112.12 us` p50, `161.90-240.18 us` p99 (`10` CRC32C cycles clean)
  - `test_cluster_e2e` (`3x` full-RAM post-reset debug check + `1x` clean, `1,024` resets/run) -> `114.37-174.06 us` p50, `199.03-264.86 us` p99 (`107.92-204.68` / `187.24-289.11 us` on secondary sweep), `0` RAM bleeds
  - `T4-04` (`120x` reset) -> `92.82 us` p50, `176.42 us` p99
  - `128x STEP_PROBE` -> `132.54 us` p50, `208.04 us` p99, `0` bleeds
- **heavy compiler resets (`>512` dirty pages)** -> `gcc`/`cargo` across 64 workers on 4C/8T laptop: `35.5-42.0 ms` p99, `0` bleeds (`512 MiB` `KVM_EXIT_DIRTY_RING_FULL` overflow `clean=1`).
- **KV compactor** -> Zipfian 1,024-trajectory: `bucket_occ = 95.17%`, `steady_occ = 100.00%`, `0` leaks, `VmHWM = 13.71 MiB`. Closed-loop E2E: `95.36%-95.91%` occupancy (`95.66%-95.82%` secondary sweep), `53.90-55.26 MiB` host RSS overhead.
- **relay churn (`test_rdma_relay`, SHM + TCP loopback)** -> `50/50` pass with `3/8` node kills, `10%` chunk corruption, `2` hot-spares, concurrent kill/join churn (`0` stalls, `0` torn, `0` non-mono, `max_trainer_ms = 1358 < 2000`, `max_abs_diff = 0.0`). Up to `2,885,381` concurrent MoE bank reads/run with `0` mismatches.
- **strict KVM E2E & license tamper** -> `132/132` pass (`T4-05` multi-language `64/64` pass; `141/141` union with Leg A's `112/112`, `103` shared). `4/4` Ed25519 tamper vectors (`V1=0`, `V2=-11`, `V3=-11`, `V4=-14`).

## not tested yet

- **Live `sm_90a` and `sm_100a` execution** -> Hopper (`WGMMA`+TMA) and datacenter Blackwell (`tcgen05`+TMEM) cubins are compiled and SASS-audited only (`PTX=0`, `STL=0`, `LDL=0`, `ATOMG=0`).
- **Physical InfiniBand/RoCE & NVLink fabric** -> verbs, DMA-BUF, and fabric handles are probed live on `sm_120`; multi-node tests ran over SHM and TCP loopback.
- **GPU + `/dev/kvm` on one host** -> Leg A had no `/dev/kvm`; Leg B had no GPU. `141/141` is the disjoint union.
- **Third-party baselines** -> no Ray, vLLM, SGLang, or Firecracker numbers are claimed here.
