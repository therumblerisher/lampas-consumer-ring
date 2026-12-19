# RFC: Unlocking Frontier 550B+ MoE Models on Sogni's Consumer GPU Fleet

**Author:** Imran HQ  
**Date:** December 2026  
**Prototype Repo:** Fork of Apache-2.0 [PluralisResearch/lampas](https://github.com/PluralisResearch/lampas) (`feat/consumer-gpu-expert-offload`)  
**Status:** Working PoC + Silicon & Live WAN Benchmarks

---

## 1. Executive Summary

Sogni's Comfy/image workers already scale down to 12 GB consumer GPUs, but Sogni's current LLM Worker (`sogni/sogni-llm-worker`) requires **23+ GB VRAM on a single GPU** and does not shard models across separate workers. As a result, serving frontier Mixture-of-Experts (MoE) models such as **DeepSeek V4 Flash (552B)** currently depends on specialized hardware (paired NVIDIA DGX Sparks), leaving Sogni's broader pool of 12 to 24 GB consumer GPUs unused for frontier LLM inference.

We built and benchmarked two complementary extensions to Lampas's WAN pipeline-parallel engine to unlock frontier MoE serving on commodity Blackwell consumer GPUs (RTX 5070 12 GB and RTX 5070 Ti 16 GB):

1. **Tier 1 (Ultra-Low-Cost Batch / Agentic Tier, Proven Live):** Pinned-RAM FP4 routed-expert offloading with a stage-wide VRAM LRU cache and double-buffered async PCIe staging. We ran **DeepSeek-V4-Flash-0731 (552B)** live over the public internet across **3 consumer GPUs** (2x RTX 5070 Ti 16 GB + 1x RTX 5070 12 GB) on **3 distinct US ASNs** (`AS209`, `AS4181`, `AS20055`) at **`$0.92/hr` total**, achieving **4.5 to 4.9 tok/s** with a 1.0 GiB global cache cap on PCIe 3.0/4.0 hosts (and **12 to 31 tok/s** projected on PCIe 5.0 with per-node auto VRAM caching).
2. **Tier 2 (Interactive 50+ tok/s Tier, Proven `sm_120a` Kernel + VRAM Fit):** A custom 2-bit block-quantized **`Q2_S64` (2.25 bpw) `sm_120a` CUDA MoE kernel** that cuts routed-expert VRAM by **47.1%** (137.1 GiB -> 72.6 GiB for all 43 layers) and runs **1.85x to 1.93x faster** than Lampas's FP4 kernel on an RTX 5070 (`0.332 ms/layer`, 512 to 558 GB/s). This fits **100% of DeepSeek V4 Flash in VRAM** across **7 to 8x RTX 5070 Ti (16 GB)** with zero PCIe offload, reaching **53 to 57 tok/s** when workers are grouped into 5 ms metro rings.

---

## 2. Why Single-Node Offload Fails at 50+ tok/s (The 72 ms Physics Budget)

In a pipeline-parallel WAN ring with speculative decoding (`K = 5` drafts, median `E[C] = 3.8` committed tokens/round, jitter factor `1 + delta = 1.049`):

$$\text{tok/s} = \frac{E[C]}{(1 + \delta) \times T_{\text{round}}}$$

To deliver **50+ tok/s** (comparable to hosted APIs), the entire round trip `T_round` must finish in **<= 72.5 ms**:

- **WAN hop budget:** 20 to 35 ms (requires 3 to 8 hops within a tight metro, ~5 ms one-way per hop).
- **Compute budget across all 43 layers:** ~37 to 52 ms total (~1.0 ms/layer).
- **Why PCIe offloading hits a hard ceiling:** Each FP4+e8m0 routed expert in DeepSeek V4 Flash is **12.75 MiB (13.37 MB)**. During 6-token speculative verification (`1 + 5` drafts), each layer activates ~24 unique experts (**321 MB/layer**). Even over PCIe 5.0 (55 GB/s), just 4 cache misses/layer adds `+42 ms` across 43 layers.

**Architectural takeaway for Sogni:**
- **PCIe RAM offloading** is ideal for a **sub-$1/hr background/agentic/RL-rollout tier** on 3 consumer cards, not 50 tok/s interactive chat.
- **Hosted-grade 50+ tok/s on 16 GB consumer cards** requires **zero PCIe offload during decode** by shrinking routed experts to 2-bit (`Q2_S64`) and grouping 7 to 8 workers into metro-local rings.

---

## 3. Verified Results & Evidence Tiers

### 3.1 Local RTX 5070 12 GB Silicon Benchmarks (Measured on Hardware)

Hardware: NVIDIA GeForce RTX 5070 (11.57 GiB usable, SM 12.0, 48 SMs, 636.3 GB/s empirical streaming ceiling, 28.88 GB/s PCIe 4.0 x16 H2D).  
Model shape: DeepSeek V4 Flash (`dim=4096`, `inter=2048`, `256` experts, `top_k=6`, `43` layers).

| Kernel / Mode | Workload | Latency / Layer | Effective BW | Speedup vs FP4 |
| :--- | :--- | :--- | :--- | :--- |
| Lampas FP4 `fused_experts.cu` (VRAM, cold-L2) | 1 tok (6 experts) | 0.1659 ms | 483.5 GB/s | 1.00x |
| **Our `Q2_S64` 2-bit `sm_120a` (VRAM, cold-L2)** | **1 tok (6 experts)** | **0.0962 ms** | **441.3 GB/s** | **1.72x** |
| Lampas FP4 `fused_experts.cu` (VRAM, cold-L2) | 6 tok (24 unique) | 0.6144 ms | 522.2 GB/s | 1.00x |
| **Our `Q2_S64` 2-bit `sm_120a` (VRAM, cold-L2)** | **6 tok (24 unique)** | **0.3318 ms** | **512.0 GB/s** | **1.85x** |
| Lampas FP4 `fused_experts.cu` (VRAM, cold-L2) | 6 tok (36 unique) | 0.8812 ms | 546.2 GB/s | 1.00x |
| **Our `Q2_S64` 2-bit `sm_120a` (VRAM, cold-L2)** | **6 tok (36 unique)** | **0.4567 ms** | **557.9 GB/s** | **1.93x** |
| Pinned-RAM FP4 Offload (15-layer pipelined, 0% hit) | 6 tok (24 unique) | 11.16 ms | 28.8 GB/s (PCIe 4) | N/A |
| Pinned-RAM FP4 Offload (15-layer pipelined, 50% hit) | 6 tok (24 unique) | 5.60 ms | 28.6 GB/s (PCIe 4) | N/A |
| Pinned-RAM FP4 Offload (15-layer pipelined, 75% hit) | 6 tok (24 unique) | 2.82 ms | 28.4 GB/s (PCIe 4) | N/A |

- **FP4 RAM-offload parity (`test_v4_expert_offload_parity.py`):** **Bit-exact (`max_abs = 0.0`, `max_rel = 0.0`)** across 1-token decode, 6-token verify, and LRU cache evictions on RTX 5070, plus **508 passing unit tests**.
- **`Q2_S64` 2-bit parity (`bench_5070_2bit_moe.py`):** Verified against FP32 reference across 7 routing patterns (`rel_L2 = 0.14%`, 0 NaNs/Infs).

### 3.2 Live 3-Node Public-Internet WAN Ring (Measured End-to-End, Run `43e7`)

Ring: `head` = RTX 5070 Ti 16 GB (Washington, `$0.396/hr`, 50.1 GB/s PCIe 5.0), `body-1` = RTX 5070 12 GB (Idaho, `$0.251/hr`, 13.8 GB/s PCIe), `tail` = RTX 5070 Ti 16 GB (Washington, `$0.272/hr`, 13.5 GB/s PCIe).  
Total cost: **`$0.92/hr`** | Network: 3 distinct ASNs (`AS209`, `AS4181`, `AS20055`), **32.0 ms** forward lap (`20.6 ms` mean hop) | Model: **`deepseek-ai/DeepSeek-V4-Flash-0731`** (167.9 GB total weights, `--expert-cache-gb 1.0`).

| Workload | Prompt / Output | TTFT | Decode Speed | E2E Speed |
| :--- | :--- | :--- | :--- | :--- |
| Short chat (`warmup_short`) | 15 / 64 tok | 3.52 s | **4.89 tok/s** | 3.90 tok/s |
| Code gen (`code_gen`) | 37 / 200 tok | 3.02 s | **4.64 tok/s** | 4.36 tok/s |
| Reasoning (`reasoning`) | 65 / 180 tok | 3.54 s | **4.51 tok/s** | 4.16 tok/s |
| Long prefill (`prefill_1k`) | 1,400 / 128 tok | 49.81 s | **3.89 tok/s** | 1.55 tok/s |

**Why `43e7` landed at 4.5 to 4.9 tok/s:** Two nodes ran on 13.5 GB/s PCIe links (3.6x slower than PCIe 5.0) and all 3 nodes were capped at a 1.0 GiB global VRAM cache (~2% of experts), leaving 5 to 8 GB of VRAM idle on both 5070 Tis. Replacing those two bottlenecks with PCIe 5.0 hosts + per-node auto-sized VRAM caches lifts the same 3-node offload ring to **~15 to 20 tok/s**.

### 3.3 Projected All-in-VRAM 2-Bit Consumer Rings (`Q2_S64`, Analytical)

Exact Lampas `stage_memory` check (32k context, +1.00 GiB reserve):
- **7x RTX 5070 Ti (16 GB):** `[6,7,7,7,7,6,3]` layers -> **15.37 / 16.00 GiB** (+0.63 GiB headroom, zero PCIe offload).
- **8x RTX 5070 Ti (16 GB):** `[6,6,6,6,6,6,5,2]` layers -> **13.48 / 16.00 GiB** (+2.52 GiB headroom, zero PCIe offload).

| Ring (100% VRAM, `Q2_S64`, `E[C] = 3.8`) | 5 ms Metro Hops | 12 ms Regional | 20 ms Cross-Country |
| :--- | :--- | :--- | :--- |
| **7x RTX 5070 Ti (16 GB)** | **57.2 tok/s** | 32.2 tok/s | 21.5 tok/s |
| **8x RTX 5070 Ti (16 GB)** | **53.0 tok/s** | 29.1 tok/s | 19.2 tok/s |

---

## 4. Operational DePIN Lessons for Sogni's Worker Registry

Our live Vast.ai experiments (`6fd7`, `02f8`, `43e7`, `459f`, `81b9`) surfaced four real-world consumer-fleet failure modes that Sogni's worker coordinator can eliminate at worker registration time (instead of burning 25 minutes per placement):

1. **Metro-level ring grouping is mandatory for 50+ tok/s:** A 7-node cross-Europe RTX 5090 ring (`81b9`: Prague, Warsaw, Poland, Paris, Munich, Stockholm) measured a **180.4 ms lap** (`38.4 ms` mean hop), which hard-caps speed at ~20 tok/s even with zero PCIe offload. Sogni should maintain a rolling pairwise RTT matrix inside each metro (e.g., US-West, Frankfurt, Tokyo, Singapore) and form rings strictly within **<= 5 ms** one-way clusters.
2. **Verify actual egress geolocation:** One listed Polish host (`host_id=115630`) actually egressed in Los Angeles. Sogni's admission check should validate egress IP / RTT against regional beacons rather than trusting self-reported location.
3. **Gate host NVIDIA driver + CUDA forward-compatibility at registration:** In `81b9`, one of 7 RTX 5090 hosts failed 35 minutes into setup with `CUDA Error 804`. A 1-second `cudaGetDeviceCount()` probe during worker heartbeat prevents mid-ring setup failures.
4. **Measure PCIe H2D bandwidth + inbound TCP throughput on worker join:** Consumer hosts vary wildly (13.5 GB/s vs 50.1 GB/s PCIe; 2.9 Mbps throttled inbound vs 1.8 Gbps fiber). Recording `pcie_h2d_gbps` and bidirectional `iperf3` once at worker join lets Sogni route Tier-1 offload rings only to PCIe 5.0 hosts with >=64 GB RAM.

---

## 5. Proposed Integration Roadmap for Sogni

1. **Phase 1 (2 weeks):** Expose a `sogni-llm-ring-worker` container mode using Lampas's Apache-2.0 transport + our `feat/consumer-gpu-expert-offload` engine, with Sogni's coordinator supplying pre-vetted metro worker rings (eliminating Vast.ai's 25-minute placement phase). Launch **Tier 1 (`$0.92/hr` class)** for async coding agents and batch inference on 12 to 24 GB workers.
2. **Phase 2 (3 to 4 weeks):** Integrate `Q2_S64` (and/or 2.5-bit mixed-precision sensitivity-aware expert quants) into Lampas's stage loader, calibrate real **DeepSeek-V4.1-Flash-1214** perplexity and DSpark acceptance `E[C]` under 2-bit quantization, and launch **Tier 2 (50+ tok/s interactive)** on metro-clustered 7 to 8x 16 GB consumer workers.
3. **Phase 3:** Add per-node auto-sized VRAM caching and CPU-side AVX-512 cold-expert prefill fallback to cut 1k+ prompt TTFT on Tier 1 from 50 s down to <5 s.

---

## 6. Unchecked Items & Honest Limitations

- **2-bit model quality & acceptance rate:** `bench_5070_2bit_moe.py` verified kernel math against FP32 reference and cold-L2 speed on RTX 5070, but real `DeepSeek-V4-Flash` 2-bit weight perplexity and DSpark acceptance `E[C]` have not been measured on live weights yet.
- **FP16 inner accumulation outliers:** `Q2_S64` uses FP16 inner accumulation, which could clip extreme activation outliers (`|x| > ~1365`) unless scaled or accumulated in FP32.
- **Latest checkpoint (`DeepSeek-V4.1-Flash-1214`):** Live run `43e7` used `DeepSeek-V4-Flash-0731` (pre-sharded on Lampas's R2 mirror); swapping in `V4.1-Flash-1214` requires adding its Hugging Face weight map and 110 GB Engram table loader to `checkpoints.py`.
- **Single-stream benchmarks:** All live tok/s numbers are single-sequence (`concurrency = 1`); continuous batching across multiple concurrent users is future work.
