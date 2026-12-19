"""Stage 1 microbenchmark: sm_120 fused_experts kernel + pinned-RAM offloading on RTX 5070.

Measures exact DeepSeek V4 Flash MoE layer timings (dim=4096, inter=2048, 256 routed experts, top-6, FP4+e8m0):
  1. Pure VRAM fused_experts kernel time (1 token vs 6-token speculative verify).
  2. Pinned-RAM -> VRAM PCIe DMA bandwidth and end-to-end stage latency across cache-hit rates (0%, 25%, 50%).
  3. Overlapped (pipelined) prefetch + compute across 15 layers (one stage of a 3-node DeepSeek V4 Flash ring).
"""

from __future__ import annotations

import time
from functools import partial
from pathlib import Path

import torch
from torch.utils import cpp_extension

REPO = Path(__file__).resolve().parent

# why: DeepSeek-V4-Flash exact config from DeepSeek-V4-Flash-0731/inference/config.json
HIDDEN = 4096
INTER = 2048
N_EXPERTS = 256
TOP_K = 6
N_LAYERS = 43
LAYERS_PER_STAGE_3NODE = 15  # units: layers, ceil(43 / 3)

# units: byte sizes per expert in Pluralis FusedBank layout
W13_SHAPE = (2 * INTER, HIDDEN // 2)  # units: [4096, 2048] uint8 = 8,388,608 B
W13_SCALE_SHAPE = (2 * INTER * HIDDEN // 32,)  # units: [524,288] uint8 = 524,288 B
W2_SHAPE = (HIDDEN, INTER // 2)  # units: [4096, 1024] uint8 = 4,194,304 B
W2_SCALE_SHAPE = (HIDDEN * INTER // 32,)  # units: [262,144] uint8 = 262,144 B
EXPERT_BYTES = (
    W13_SHAPE[0] * W13_SHAPE[1] + W13_SCALE_SHAPE[0] + W2_SHAPE[0] * W2_SHAPE[1] + W2_SCALE_SHAPE[0]
)  # units: 13,369,344 bytes (~12.75 MiB / 13.37 MB)


def load_fused_experts_ext():
    cu_path = REPO / "node" / "engine" / "src" / "pluralis" / "engine" / "kernels" / "fused_experts.cu"
    raw_lines = cu_path.read_text().splitlines()
    kernel_lines = []
    for line in raw_lines:
        if line.startswith("void run(torch::Tensor"):
            break
        if any(h in line for h in ("<ATen/", "<c10/", "<torch/")):
            continue
        kernel_lines.append(line)

    kernel_src = (
        "#include <cstdlib>\n"
        "#define TORCH_CHECK(cond, ...) do { if (!(cond)) { std::abort(); } } while (0)\n"
        "#define C10_CUDA_CHECK(x) (x)\n"
        + "\n".join(kernel_lines)
        + r"""
extern "C" void launch_fused_experts_raw(
    const uint8_t* act, const void* act_scale, bool act_scale_fp32,
    const int32_t* ids, const float* weights,
    int rows, int picks, int experts, int hidden, int inter,
    const uint8_t* w13, const uint8_t* w13_scale,
    const uint8_t* w2, const uint8_t* w2_scale,
    void* products, uint8_t* down_act, uint8_t* down_scale,
    void* slot_out, void* out, bool out_bf16,
    int32_t* block_counters, int32_t* tile_counters,
    float swiglu_limit, bool weight_in_fc1, bool bf16_chain, float amax_floor,
    int grid, bool pdl, void* stream_ptr) {
  using namespace fused_experts;
  Params p = {};
  p.act = act;
  p.act_scale = act_scale;
  p.act_scale_fp32 = act_scale_fp32;
  p.ids = ids;
  p.weights = weights;
  p.rows = rows;
  p.picks = picks;
  p.experts = experts;
  p.hidden = hidden;
  p.inter = inter;
  p.w13 = w13;
  p.w13_scale = w13_scale;
  p.w2 = w2;
  p.w2_scale = w2_scale;
  p.products = reinterpret_cast<__nv_bfloat16*>(products);
  p.down_act = down_act;
  p.down_scale = down_scale;
  p.slot_out = reinterpret_cast<__nv_bfloat16*>(slot_out);
  p.out = out;
  p.block_counters = block_counters;
  p.tile_counters = tile_counters;
  p.swiglu_limit = swiglu_limit;
  p.weight_in_fc1 = weight_in_fc1;
  p.bf16_chain = bf16_chain;
  p.amax_floor = amax_floor;
  p.out_bf16 = out_bf16;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  launch_gemm<false>(p, p.hidden, grid, pdl, stream);
  launch_gemm<true>(p, p.inter, grid, pdl, stream);
}
"""
    )
    wrapper_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

extern "C" void launch_fused_experts_raw(
    const uint8_t* act, const void* act_scale, bool act_scale_fp32,
    const int32_t* ids, const float* weights,
    int rows, int picks, int experts, int hidden, int inter,
    const uint8_t* w13, const uint8_t* w13_scale,
    const uint8_t* w2, const uint8_t* w2_scale,
    void* products, uint8_t* down_act, uint8_t* down_scale,
    void* slot_out, void* out, bool out_bf16,
    int32_t* block_counters, int32_t* tile_counters,
    float swiglu_limit, bool weight_in_fc1, bool bf16_chain, float amax_floor,
    int grid, bool pdl, void* stream_ptr);

void run(torch::Tensor act, torch::Tensor act_scale, torch::Tensor ids, torch::Tensor weights,
         torch::Tensor w13, torch::Tensor w13_scale, torch::Tensor w2, torch::Tensor w2_scale,
         torch::Tensor products, torch::Tensor down_act, torch::Tensor down_scale,
         torch::Tensor slot_out, torch::Tensor out, torch::Tensor block_counters,
         torch::Tensor tile_counters, double swiglu_limit, bool weight_in_fc1,
         bool bf16_chain, double amax_floor, int64_t grid, bool pdl) {
  const c10::cuda::CUDAGuard guard(act.device());
  void* stream = reinterpret_cast<void*>(static_cast<cudaStream_t>(at::cuda::getCurrentCUDAStream()));
  launch_fused_experts_raw(
      act.data_ptr<uint8_t>(), act_scale.data_ptr(), act_scale.scalar_type() == torch::kFloat32,
      ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
      static_cast<int>(ids.size(0)), static_cast<int>(ids.size(1)), static_cast<int>(w13.size(0)),
      static_cast<int>(act.size(1)), static_cast<int>(w13.size(1) / 2),
      w13.data_ptr<uint8_t>(), w13_scale.data_ptr<uint8_t>(),
      w2.data_ptr<uint8_t>(), w2_scale.data_ptr<uint8_t>(),
      products.data_ptr(), down_act.data_ptr<uint8_t>(), down_scale.data_ptr<uint8_t>(),
      slot_out.data_ptr(), out.data_ptr(), out.scalar_type() == torch::kBFloat16,
      block_counters.data_ptr<int32_t>(), tile_counters.data_ptr<int32_t>(),
      static_cast<float>(swiglu_limit), weight_in_fc1, bf16_chain, static_cast<float>(amax_floor),
      static_cast<int>(grid), pdl, stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run, "Pluralis fused_experts sm_120a");
}
"""
    build_dir = REPO / ".bench_build"
    build_dir.mkdir(exist_ok=True)
    cu_file = build_dir / "fused_experts_kernel.cu"
    cpp_file = build_dir / "fused_experts_wrap.cpp"
    cu_file.write_text(kernel_src)
    cpp_file.write_text(wrapper_src)

    t0 = time.perf_counter()
    ext = cpp_extension.load(
        name="pluralis_fused_experts_sm120_sep",
        sources=[str(cpp_file), str(cu_file)],
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_120a,code=sm_120a",
            "-allow-unsupported-compiler",
            "-std=c++17",
        ],
        verbose=False,
    )
    dt = time.perf_counter() - t0
    print(f"[OK] Compiled Pluralis fused_experts.cu for sm_120a in {dt:.2f}s")
    return ext


def make_gpu_bank(n_slots: int, device: torch.device):
    return {
        "w13": torch.randint(0, 256, (n_slots, *W13_SHAPE), dtype=torch.uint8, device=device),
        "w13_scale": torch.full((n_slots, *W13_SCALE_SHAPE), 127, dtype=torch.uint8, device=device),
        "w2": torch.randint(0, 256, (n_slots, *W2_SHAPE), dtype=torch.uint8, device=device),
        "w2_scale": torch.full((n_slots, *W2_SCALE_SHAPE), 127, dtype=torch.uint8, device=device),
        "block_counters": torch.zeros(n_slots * INTER // 128, dtype=torch.int32, device=device),
        "tile_counters": torch.zeros(HIDDEN // 16, dtype=torch.int32, device=device),
    }


def make_pinned_host_bank(n_experts: int):
    # why: pinned host tensors mirror FusedBank for async H2D DMA copies per expert
    return {
        "w13": torch.randint(0, 256, (n_experts, *W13_SHAPE), dtype=torch.uint8).pin_memory(),
        "w13_scale": torch.full((n_experts, *W13_SCALE_SHAPE), 127, dtype=torch.uint8).pin_memory(),
        "w2": torch.randint(0, 256, (n_experts, *W2_SHAPE), dtype=torch.uint8).pin_memory(),
        "w2_scale": torch.full((n_experts, *W2_SCALE_SHAPE), 127, dtype=torch.uint8).pin_memory(),
    }


def make_workspace(rows: int, device: torch.device):
    slots = rows * TOP_K
    codes = slots * INTER // 128
    return {
        "products": torch.empty(slots, INTER, dtype=torch.bfloat16, device=device),
        "down_act": torch.empty(slots, INTER, dtype=torch.uint8, device=device),
        "down_scale": torch.empty(codes + 3, dtype=torch.uint8, device=device)[:codes],
        "slot_out": torch.empty(slots, HIDDEN, dtype=torch.bfloat16, device=device),
        "out": torch.empty(rows, HIDDEN, dtype=torch.float32, device=device),
    }


def run_kernel(ext, act, act_scale, ids, weights, bank, ws, sm_count):  # noqa: PLR0913, PLR0917  # why: matches fused_experts.cu flat tensor launch signature
    ext.run(
        act,
        act_scale,
        ids,
        weights,
        bank["w13"],
        bank["w13_scale"],
        bank["w2"],
        bank["w2_scale"],
        ws["products"],
        ws["down_act"],
        ws["down_scale"],
        ws["slot_out"],
        ws["out"],
        bank["block_counters"],
        bank["tile_counters"],
        10.0,  # why: swiglu_limit for DeepSeek V4 Flash
        True,  # why: weight_in_fc1 for V4
        False,  # why: bf16_chain disabled for V4
        1e-4,  # why: amax_floor
        sm_count,
        True,  # why: enable PDL on sm_120a
    )


def make_routing(rows: int, n_unique: int, device: torch.device):
    """Build deterministic [rows, TOP_K] expert IDs touching exactly `n_unique` distinct experts in 0..n_unique-1."""
    assert TOP_K <= n_unique <= rows * TOP_K
    ids = torch.zeros((rows, TOP_K), dtype=torch.int32)
    cur = 0
    for r in range(rows):
        row_ids = []
        for _ in range(TOP_K):
            eid = cur % n_unique
            while eid in row_ids:
                eid = (eid + 1) % n_unique
            row_ids.append(eid)
            cur += 1
        ids[r] = torch.tensor(row_ids, dtype=torch.int32)
    return ids.to(device)


def bench_cuda_fn(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2], sum(times) / len(times)


def copy_experts(host_b, dev_b, count: int) -> None:
    if count <= 0:
        return
    dev_b["w13"][:count].copy_(host_b["w13"][:count], non_blocking=True)
    dev_b["w13_scale"][:count].copy_(host_b["w13_scale"][:count], non_blocking=True)
    dev_b["w2"][:count].copy_(host_b["w2"][:count], non_blocking=True)
    dev_b["w2_scale"][:count].copy_(host_b["w2_scale"][:count], non_blocking=True)


def run_pipelined_stage(  # noqa: PLR0913, PLR0917  # why: benchmark helper binds per-workload GPU buffers directly
    ext,
    host_bank,
    stage_banks,
    copy_stream,
    compute_stream,
    act,
    act_scale,
    ids,
    weights,
    ws,
    sm_count: int,
    misses: int,
) -> None:
    with torch.cuda.stream(copy_stream):
        copy_experts(host_bank, stage_banks[0], misses)
    for layer_idx in range(LAYERS_PER_STAGE_3NODE):
        cur = layer_idx % 2
        nxt = (layer_idx + 1) % 2
        ev = torch.cuda.Event()
        ev.record(copy_stream)
        compute_stream.wait_event(ev)
        if layer_idx + 1 < LAYERS_PER_STAGE_3NODE:
            with torch.cuda.stream(copy_stream):
                copy_experts(host_bank, stage_banks[nxt], misses)
        run_kernel(ext, act, act_scale, ids, weights, stage_banks[cur], ws, sm_count)
    compute_stream.wait_stream(copy_stream)


def bench_pcie_h2d(device: torch.device) -> None:
    test_bytes = 256 * 1024 * 1024
    h_buf = torch.empty(test_bytes, dtype=torch.uint8).pin_memory()
    d_buf = torch.empty(test_bytes, dtype=torch.uint8, device=device)
    med_ms, _ = bench_cuda_fn(partial(d_buf.copy_, h_buf, non_blocking=True), warmup=5, iters=20)
    pcie_gbps = (test_bytes / 1e9) / (med_ms / 1e3)
    print(f"Measured PCIe H2D pinned bandwidth (256 MiB): {pcie_gbps:.2f} GB/s ({med_ms:.2f} ms)\n")
    del h_buf, d_buf
    torch.cuda.empty_cache()


def bench_pure_vram(ext, device: torch.device, sm_count: int) -> None:
    # why: staging bank of 36 experts (~459 MiB) covers the largest 6-token verify routing
    gpu_bank = make_gpu_bank(36, device)
    print("=== 1. Pure VRAM Pluralis fused_experts (sm_120a) ===")
    for label, rows, n_uniq in [
        ("1 token  (decode, 6 experts)", 1, 6),
        ("6 tokens (verify, 18 unique)", 6, 18),
        ("6 tokens (verify, 24 unique)", 6, 24),
        ("6 tokens (verify, 36 unique)", 6, 36),
    ]:
        act = torch.randint(0, 127, (rows, HIDDEN), dtype=torch.uint8, device=device)
        act_scale = torch.full((rows, HIDDEN // 128), 127, dtype=torch.uint8, device=device)
        ids = make_routing(rows, n_uniq, device)
        weights = torch.full((rows, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device=device)
        ws = make_workspace(rows, device)
        med_ms, _mean_ms = bench_cuda_fn(
            partial(run_kernel, ext, act, act_scale, ids, weights, gpu_bank, ws, sm_count)
        )
        bw_gbps = (n_uniq * EXPERT_BYTES / 1e9) / (med_ms / 1e3)
        print(f"  {label:32s}: {med_ms:6.3f} ms/layer  (eff VRAM BW: {bw_gbps:6.1f} GB/s)")


def bench_offload(ext, device: torch.device, sm_count: int) -> dict[float, tuple[int, float, float, float]]:
    # why: 64 experts (~816 MiB) in pinned RAM + 2x36-slot double-buffered VRAM staging banks (~918 MiB)
    host_bank = make_pinned_host_bank(64)
    stage_banks = [make_gpu_bank(36, device), make_gpu_bank(36, device)]
    copy_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.current_stream(device=device)

    print("\n=== 2. Pinned-RAM Offload + Pluralis fused_experts (6-token verify, 24 unique experts) ===")
    rows, n_uniq = 6, 24
    act = torch.randint(0, 127, (rows, HIDDEN), dtype=torch.uint8, device=device)
    act_scale = torch.full((rows, HIDDEN // 128), 127, dtype=torch.uint8, device=device)
    ids = make_routing(rows, n_uniq, device)
    weights = torch.full((rows, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device=device)
    ws = make_workspace(rows, device)

    offload_results: dict[float, tuple[int, float, float, float]] = {}
    for hit_rate in (0.0, 0.25, 0.50, 0.75):
        misses = round(n_uniq * (1.0 - hit_rate))

        def step_seq(m: int = misses) -> None:
            copy_experts(host_bank, stage_banks[0], m)
            run_kernel(ext, act, act_scale, ids, weights, stage_banks[0], ws, sm_count)

        seq_ms, _ = bench_cuda_fn(step_seq, warmup=5, iters=30)
        pipe_fn = partial(
            run_pipelined_stage,
            ext,
            host_bank,
            stage_banks,
            copy_stream,
            compute_stream,
            act,
            act_scale,
            ids,
            weights,
            ws,
            sm_count,
            misses,
        )
        pipe15_ms, _ = bench_cuda_fn(pipe_fn, warmup=3, iters=15)
        per_layer_pipe = pipe15_ms / LAYERS_PER_STAGE_3NODE
        offload_results[hit_rate] = (misses, seq_ms, pipe15_ms, per_layer_pipe)
        print(
            f"  VRAM cache hit {int(hit_rate * 100):2d}% "
            f"({misses:2d} misses = {misses * EXPERT_BYTES / 1e6:5.1f} MB/layer): "
            f"seq {seq_ms:5.2f} ms/layer | 15-layer pipelined {pipe15_ms:6.1f} ms ({per_layer_pipe:5.2f} ms/layer)"
        )

    print("\n=== 3. Pinned-RAM Offload (1-token decode, 6 experts) ===")
    act1 = torch.randint(0, 127, (1, HIDDEN), dtype=torch.uint8, device=device)
    act_scale1 = torch.full((1, HIDDEN // 128), 127, dtype=torch.uint8, device=device)
    ids1 = make_routing(1, 6, device)
    weights1 = torch.full((1, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device=device)
    ws1 = make_workspace(1, device)
    for hit_rate in (0.0, 0.50):
        misses = round(6 * (1.0 - hit_rate))
        pipe1_fn = partial(
            run_pipelined_stage,
            ext,
            host_bank,
            stage_banks,
            copy_stream,
            compute_stream,
            act1,
            act_scale1,
            ids1,
            weights1,
            ws1,
            sm_count,
            misses,
        )
        pipe15_ms, _ = bench_cuda_fn(pipe1_fn, warmup=3, iters=15)
        print(
            f"  VRAM cache hit {int(hit_rate * 100):2d}% ({misses:2d} misses): "
            f"15-layer pipelined {pipe15_ms:6.1f} ms ({pipe15_ms / 15:5.2f} ms/layer)"
        )
    return offload_results


def print_ring_projection(offload_results: dict[float, tuple[int, float, float, float]]) -> None:
    # why: analytical 3-node WAN ring projection from Pluralis blog Section 1: tok/s = E[C] / ((1 + delta) * T_round)
    print("\n=== 4. Projected 3-Node RTX 5070 WAN Ring (DeepSeek V4 Flash, 43 layers) ===")
    wan_ms = 36.0  # units: ms, 3 hops x 12 ms
    non_moe_stage = 4.0  # units: ms, conservative attention + shared expert + norms per 15-layer stage
    delta = 0.049
    e_c = 3.8
    for hit_rate, (_misses, _seq_ms, pipe15_ms, _) in offload_results.items():
        stage_ms = pipe15_ms + non_moe_stage
        t_round_ms = 3 * stage_ms + wan_ms
        tok_s = e_c / ((1.0 + delta) * (t_round_ms / 1000.0))
        print(
            f"  Hit {int(hit_rate * 100):2d}% -> stage {stage_ms:5.1f} ms | "
            f"T_round {t_round_ms:6.1f} ms | Projected: {tok_s:5.1f} tok/s"
        )


def main() -> None:
    assert torch.cuda.is_available(), "CUDA not available"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    sm_count = props.multi_processor_count
    print(
        f"GPU: {props.name} | VRAM: {props.total_memory / 1024**3:.2f} GiB | "
        f"SM: {props.major}.{props.minor} ({sm_count} SMs)"
    )
    print(f"V4 Flash expert size (FP4 + e8m0): {EXPERT_BYTES / 1024**2:.2f} MiB ({EXPERT_BYTES / 1e6:.2f} MB)")
    layer_gib = N_EXPERTS * EXPERT_BYTES / 1024**3
    stage_gib = LAYERS_PER_STAGE_3NODE * N_EXPERTS * EXPERT_BYTES / 1024**3
    print(f"All 256 experts / layer: {layer_gib:.2f} GiB | 15-layer stage: {stage_gib:.2f} GiB\n")

    ext = load_fused_experts_ext()
    bench_pcie_h2d(device)
    bench_pure_vram(ext, device, sm_count)
    offload_results = bench_offload(ext, device, sm_count)
    print_ring_projection(offload_results)


if __name__ == "__main__":
    main()
