# Consumer-GPU WAN Ring Benchmarks (DeepSeek V4 Flash)

This fork extends Apache-2.0 [PluralisResearch/lampas](https://github.com/PluralisResearch/lampas) with:

1. **Pinned-RAM FP4 routed-expert offloading + VRAM LRU cache + double-buffered async PCIe staging** (`--consumer`, `--expert-offload` / `PLURALIS_EXPERT_OFFLOAD=1`, `--expert-cache-gb` / `PLURALIS_EXPERT_CACHE_GB=<float>`), verified **bit-exact** (`max_abs = 0.0`) on RTX 5070 12 GB and run **live over the public internet** on `DeepSeek-V4-Flash-0731` (552B).
2. **Custom 2-bit (`Q2_S64`, 2.25 bpw) `sm_120a` CUDA MoE kernel prototype** ([bench_5070_2bit_moe.py](bench_5070_2bit_moe.py)), cutting routed-expert VRAM by **47.1%** and running **1.85x to 1.93x faster** than Lampas's FP4 `fused_experts.cu` on RTX 5070.
3. **Sogni AI Architecture RFC:** [docs/sogni-consumer-moe-rfc.md](docs/sogni-consumer-moe-rfc.md).

## Quick Summary of Measured Numbers

| Experiment | Hardware | Evidence Tier | Result |
| :--- | :--- | :--- | :--- |
| FP4 `fused_experts.cu` (6-tok, 24u) | Local RTX 5070 12 GB (`sm_120a`) | Measured (cold-L2) | `0.614 ms/layer` (`522 GB/s`) |
| **`Q2_S64` 2-bit `sm_120a` (6-tok, 24u)** | Local RTX 5070 12 GB (`sm_120a`) | Measured (cold-L2) | **`0.332 ms/layer` (`512 GB/s`, 1.85x faster)** |
| **`Q2_S64` 2-bit `sm_120a` (6-tok, 36u)** | Local RTX 5070 12 GB (`sm_120a`) | Measured (cold-L2) | **`0.457 ms/layer` (`558 GB/s`, 1.93x faster)** |
| FP4 RAM offload parity (`pytest --run-gpu`) | Local RTX 5070 12 GB | Measured (CUDA parity) | `max_abs = 0.0`, `max_rel = 0.0` (+ 508 unit tests) |
| **Live 3-node WAN ring (`43e7`)** | 2x RTX 5070 Ti + 1x RTX 5070 (`$0.92/hr`, 3 US ASNs) | **Measured live (`V4-Flash-0731`)** | **4.51 to 4.89 tok/s** decode, 3.0 to 3.5 s TTFT (short/code/math) |
| 7x RTX 5070 Ti 16 GB (`Q2_S64`, 5 ms metro) | 100% VRAM (`15.37 / 16 GiB`) | Analytical (from cold-L2) | **57.2 tok/s** (`E[C] = 3.8`) |
| 8x RTX 5070 Ti 16 GB (`Q2_S64`, 5 ms metro) | 100% VRAM (`13.48 / 16 GiB`) | Analytical (from cold-L2) | **53.0 tok/s** (`E[C] = 3.8`) |

## Reproducing Local RTX 5070 Benchmarks

```bash
# 1. FP4 VRAM vs pinned-RAM offload microbenchmark
.venv-bench/bin/python bench_5070_offload.py

# 2. 2-bit Q2_S64 vs FP4 cold-L2 kernel benchmark + FP32 parity
.venv-bench/bin/python bench_5070_2bit_moe.py

# 3. Bit-exact FP4 offload GPU parity test
.venv-bench/bin/python -m pytest --run-gpu -o addopts="" -s node/engine/tests/gpu/test_v4_expert_offload_parity.py
```

Raw live 3-node WAN benchmark output is saved in [live_43e7_benchmark.json](live_43e7_benchmark.json).
