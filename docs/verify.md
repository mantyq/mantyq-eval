# verify

`scripts/verify.sh` audits a `mantyq-cluster` release tarball offline. No root, no Python, no network calls.

```bash
sha256sum -c --ignore-missing SHA256SUMS
chmod +x scripts/verify.sh
./scripts/verify.sh mantyq-cluster.tar.gz        # CPU/KVM (140.9 KiB / 144,297 B)
./scripts/verify.sh mantyq-cluster-cuda.tar.gz   # CUDA multi-arch (576.5 KiB / 590,321 B)
```

Note -> this checks packaging, ELF linkage, SASS, and C11 ABI only. It does not run latency benchmarks (`test_kvm_microvm`, `test_rdma_swap_cuda`, `test_cluster_e2e` ship with the staging eval).

## checks

1. **checksums & sizes** -> verifies internal `SHA256SUMS` plus exact tarball, `libmantyq_cluster.so`, and `mantyq-node` byte sizes.
2. **linkage & hardening** -> `readelf` + `nm` check:
   - `0` `libcudart.so` (`libcudart_static.a` linked statically on CUDA)
   - `0` link-time `libibverbs` (`IBV_UNDEF=0`, loaded via `dlopen`)
   - `0` NCCL, Python, PyTorch
   - no `GLIBC >= 2.38` symbol requirement
   - Full RELRO + `BIND_NOW`
   - `63/63` defined `T` symbols tagged `@@MANTYQ_CLUSTER_1.0` (`0` unversioned leaks)
   - expected `DT_NEEDED` -> CPU `.so` (`242.2 KiB` / `248,032 B`): `libm.so.6`, `libc.so.6` · CUDA `.so` (`2,262.5 KiB` / `2,316,816 B`): `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` · `mantyq-node`: `libmantyq_cluster.so`, `libc.so.6` (adds unused `libm.so.6` on CPU)
3. **cubins & SASS** -> if `.nv_fatbin` is present and `cuobjdump` is installed:
   - `8/8` native ELF cubins (`sm_80`, `sm_90a`, `sm_100a`, `sm_120`), `PTX=0`
   - `STL=0`, `LDL=0`, `ATOMG=0` across decoded SASS lines (needs CUDA 13.0+ `cuobjdump` for `sm_100a`/`sm_120`; older toolkits skip instead of faking pass)
4. **host probe** -> prints `nvidia-smi`, `/dev/kvm` r/w status, and `/sys/class/infiniband`.
5. **C11 ABI smoke** -> compiles a small C11 binary with `-Wl,--no-as-needed -lmantyq_cluster` and calls `mantyq_cluster_abi_version()` (`0x00040000`) and `mantyq_cluster_version_string()` (`4.0.0-cluster`).
6. **daemon smoke** -> runs `mantyq-node` with a 5s timeout to confirm dynamic loader resolves cleanly.

## reference digests

```text
019725ad4f52f003d764426a428e2021f1fb145d3ee5eb78ae65a9e68889c1be  mantyq-cluster.tar.gz
e17f212d49a7902d9c65dc1ad9148a0c3d3b9c49719281db197a85ab15f99e90  mantyq-cluster-cuda.tar.gz
```

Both built 2x back-to-back bit-identically with `make package-cluster` from commit `8692ec9`.

## eval terms

14-day staging eval, `1-2` non-prod hosts, offline Ed25519 hard expiry, binary only, no IP transfer, up to `5` hrs async support.

`$20k` (`$10k` upfront, `$10k` on clearing agreed p99 + zero-bleed gate). `100%` credits toward an annual license (`$120k-$240k/yr`) if converted within 30 days. Single-host option available on request.

Contact -> `srijaanmandal@gmail.com`
