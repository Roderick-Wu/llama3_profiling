#!/usr/bin/env python3
"""
benchmark_int8.py — Compare int8 approaches for a single Linear layer

Benchmarks:
  1. bf16 baseline (nn.Linear)
  2. bitsandbytes W8A16 (LLM.int8 style)
  3. Our W8A8 torch fallback (for numerical correctness check)
  4. Our W8A8 custom DP4A CUDA kernel (the fast path)

Run:
    cd /home/roder/llama3_profiling
    source venv/bin/activate
    TORCH_CUDA_ARCH_LIST=8.6 python3 kernels/benchmark_int8.py
"""

import os
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"

import sys
import time
import torch
import torch.nn as nn

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

DEVICE = "cuda"
DTYPE  = torch.bfloat16

# Typical Llama-3.2-1B linear layer sizes (hidden=2048, intermediate=8192)
CONFIGS = [
    ("attn_proj",   2048, 2048),   # q/k/v/o projections
    ("ffn_gate",    2048, 8192),   # gate / up projections
    ("ffn_down",    8192, 2048),   # down projection
]
BATCH_SIZES = [1, 8, 32]
WARMUP = 20
ITERS  = 100


# ── Helpers ──────────────────────────────────────────────────────────────────

def cuda_time_ms(fn, warmup=WARMUP, iters=ITERS):
    """Measure CUDA wall-clock time in ms (average over iters)."""
    with torch.no_grad():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        start.record()
        for _ in range(iters):
            fn()
        end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def check_accuracy(ref_out, test_out, label):
    """Report max absolute and relative error."""
    ref_f = ref_out.float()
    test_f = test_out.float()
    abs_err = (ref_f - test_f).abs().max().item()
    rel_err = (abs_err / (ref_f.abs().max().item() + 1e-8))
    status = "✓" if abs_err < 0.1 else "✗"
    print(f"    [{status}] {label}: max_abs={abs_err:.4f}, max_rel={rel_err:.4f}")
    return abs_err


# ── Benchmark function ───────────────────────────────────────────────────────

def benchmark_linear(in_f, out_f, batch, label=""):
    print(f"\n  Config: {label} [{batch}×{in_f}] → [{batch}×{out_f}]")
    x = torch.randn(batch, in_f, device=DEVICE, dtype=DTYPE)

    # 1. bf16 baseline
    linear_bf16 = nn.Linear(in_f, out_f, bias=False).to(DEVICE).bfloat16()
    t_bf16 = cuda_time_ms(lambda: linear_bf16(x))
    ref_out = linear_bf16(x)
    print(f"    bf16 baseline:        {t_bf16:.3f} ms")

    results = {"bf16": t_bf16}

    # 2. W8A16 simulation (dequant then bf16 matmul — what bnb does)
    W_float = linear_bf16.weight.detach().float()
    scale_w = W_float.abs().max(dim=1).values / 127.0
    W_int8 = (W_float / scale_w.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
    W_dequant = (W_int8.float() * scale_w.unsqueeze(1)).bfloat16()

    def w8a16_fn():
        return torch.nn.functional.linear(x, W_dequant)
    t_w8a16 = cuda_time_ms(w8a16_fn)
    w8a16_out = w8a16_fn()
    check_accuracy(ref_out, w8a16_out, "W8A16 dequant+matmul")
    print(f"    W8A16 (dequant+matmul): {t_w8a16:.3f} ms  ({t_bf16/t_w8a16:.2f}x)")
    results["w8a16"] = t_w8a16

    # 3. W8A8 torch fallback
    try:
        from kernels.int8_linear import Int8LinearTorch
        m_torch = Int8LinearTorch.from_float(linear_bf16.cpu()).to(DEVICE)
        t_w8a8_torch = cuda_time_ms(lambda: m_torch(x))
        w8a8_torch_out = m_torch(x)
        check_accuracy(ref_out, w8a8_torch_out, "W8A8 torch fallback")
        print(f"    W8A8 torch fallback:  {t_w8a8_torch:.3f} ms  ({t_bf16/t_w8a8_torch:.2f}x)")
        results["w8a8_torch"] = t_w8a8_torch
    except Exception as e:
        print(f"    W8A8 torch fallback:  ERROR — {e}")

    # 4. W8A8 custom CUDA kernel
    try:
        from kernels.int8_linear import Int8Linear
        m_cuda = Int8Linear.from_float(linear_bf16.cpu()).to(DEVICE)
        # Pre-warm to trigger JIT compile
        _ = m_cuda(x)
        torch.cuda.synchronize()
        t_w8a8_cuda = cuda_time_ms(lambda: m_cuda(x))
        w8a8_cuda_out = m_cuda(x)
        check_accuracy(ref_out, w8a8_cuda_out, "W8A8 CUDA kernel")
        print(f"    W8A8 CUDA kernel:     {t_w8a8_cuda:.3f} ms  ({t_bf16/t_w8a8_cuda:.2f}x) ← TARGET")
        results["w8a8_cuda"] = t_w8a8_cuda
    except Exception as e:
        print(f"    W8A8 CUDA kernel:     ERROR — {e}")

    return results


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Compute: SM {torch.cuda.get_device_capability(0)}")
    print(f"PyTorch: {torch.__version__}")
    print()
    print("Benchmarking individual Linear layers...")
    print("(speedup shown relative to bf16)")

    all_results = {}
    for name, in_f, out_f in CONFIGS:
        for batch in BATCH_SIZES:
            key = f"{name}_b{batch}"
            all_results[key] = benchmark_linear(in_f, out_f, batch, name)

    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY — Average latency (ms) across all configs")
    print("=" * 70)
    for key, r in all_results.items():
        parts = [f"{k}: {v:.3f}ms" for k, v in r.items()]
        print(f"  {key:<25} " + "  ".join(parts))


if __name__ == "__main__":
    main()
