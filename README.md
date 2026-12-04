# mantyq-eval

Offline verifier, hardware test numbers, and architecture notes for `mantyq-cluster` v4 (`MANTYQ_CLUSTER_1.0`, 63 C11 symbols).

Source code stays private. Evals ship binary-only (`libmantyq_cluster.so`, `mantyq-node`, `mantyq_cluster.h`) behind an offline Ed25519 key with zero phone-home.

## files

- [`scripts/verify.sh`](scripts/verify.sh) -> offline ELF, ABI, SASS, and host probe (no root, no Python, no network)
- [`docs/verify.md`](docs/verify.md) -> how to run `verify.sh` and read the output
- [`docs/architecture.md`](docs/architecture.md) -> engine internals, full test numbers, and caveats
- [`SHA256SUMS`](SHA256SUMS) -> checksums for the CPU and CUDA tarballs

## run

```bash
sha256sum -c --ignore-missing SHA256SUMS
./scripts/verify.sh mantyq-cluster.tar.gz        # or mantyq-cluster-cuda.tar.gz
```

## numbers

Baseline commit `8692ec9`. Two separate test hosts — not measured on the same machine yet.

**Engine B (`/dev/kvm` pool)** — Fedora 44, Linux `6.19.10`, i5-8265U (4C/8T), 64 workers:
- `<=512` dirty pages (AVX2 `VMOVNTDQ` + 5 PV GFNs) -> `92.8-174.1 us` p50, `161.9-264.9 us` p99 (`107.9-204.7` / `187.2-289.1 us` on secondary sweep)
- `>512` dirty pages (heavy `gcc`/`cargo`, `MADV_DONTNEED`) -> `35.5-42.0 ms` p99
- RAM bleeds -> `0` (`512 MiB` ring overflow clean)
- KV occupancy -> `95.36%-95.91%` (`53.9-55.3 MiB` RSS overhead)
- tests -> `132/132` KVM E2E pass, `50/50` `test_rdma_relay` churn pass
- package -> `140.9 KiB` tarball (`242.2 KiB` `.so`, links `libc` + `libm` only)

**Engine A (CUDA / PTX)** — RTX PRO 6000 96 GB (`sm_120`), CUDA `13.0.88`:
- dual-bank CUDA-graph weight swap -> `2.37 us` p50, `2.78 us` p99 (`0` recaptures, `0` torn reads, `dmabuf=1`)
- FP8 / NVFP4 `QMMA.SF`/`OMMA.SF` -> `cos_qref = 1.000000` (`max_abs_diff = 0.0`); vs FP32 random weights: `0.9993` (`e4m3`), `0.9973-0.9974` (`e5m2`), `0.9914-0.9916` (NVFP4)
- cubins -> `8/8` native ELF (`sm_80`, `sm_90a`, `sm_100a`, `sm_120`), `PTX=0`, `STL=0`, `LDL=0`, `ATOMG=0`
- `compute-sanitizer` -> `4/4` `memcheck` clean (`0` errors); `4/4` `racecheck` `0` hazards (2/4 exited non-zero because sanitizer slowdown and shadow RAM tripped internal `p99<=50us` and `VmHWM<=512 MiB` asserts)
- tests -> `112/112` GPU E2E pass (`141/141` union with KVM, `103` shared)
- package -> `576.5 KiB` tarball (`2,262.5 KiB` `.so`, static `libcudart`, `dlopen` `libibverbs`, no NCCL/Python/PyTorch)

## not tested yet

1. Live `sm_90a` (H100/H200) and `sm_100a` (B100/B200) runs — cubins are compiled and SASS-checked only.
2. Physical InfiniBand/RoCE NICs and multi-GPU NVLink — relay/sharding ran over POSIX SHM and TCP loopback.
3. GPU + `/dev/kvm` on the same box at the same time.

## eval

- `14` days, offline Ed25519 hard expiry
- `1-2` non-prod staging hosts, no prod traffic
- `$20k` (`$10k` upfront, `$10k` only if we clear your p99 and zero-bleed gate)
- binary only, no source, no IP transfer, up to `5` hrs async support
- full `$20k` credits toward an annual license (`$120k-$240k/yr`) if converted within `30` days

Tarball requests -> `srijaanmandal@gmail.com`
