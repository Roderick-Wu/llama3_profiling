#!/usr/bin/env python3
"""
Llama-3.2-1B Profiling: Baseline and Quantized Variants

Profiles model.forward() with PyTorch profiler for:
  - bf16 baseline
  - int8 (bitsandbytes LLM.int8())
  - int4 (bitsandbytes NF4)
  - fp8  (optimum-quanto float8)
  - fp4  (optimum-quanto float4 / int4)

Outputs:
  - Chrome trace JSONs for each variant
  - Summary table with latency/throughput/memory stats
  - Key table for kernel-level comparison

Hardware: RTX 3050 6GB Laptop (SM 8.6, Ampere)
"""

import os
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"  # RTX 3050 - avoid compiling for all archs
import gc
import json
import time
import argparse
from pathlib import Path
from contextlib import contextmanager

import torch
import torch.cuda
from torch.profiler import profile, record_function, ProfilerActivity

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from kernels.bf16_model import load_custom_bf16_model
import sys
sys.path.insert(0, str(Path(__file__).parent))

MODEL_PATH = "/home/roder/models/Llama-3.2-1B"
OUTPUT_DIR = Path("/home/roder/llama3_profiling/profiler_output")
SEQ_LEN = 128  # input sequence length for profiling
WARMUP_ITERS = 3
PROFILE_ITERS = 5



def clear_gpu():
    """Aggressively free GPU memory."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


@contextmanager
def gpu_memory_tracker(label: str):
    """Context manager to track peak GPU memory for a block."""
    clear_gpu()
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated() / 1024**2
    yield
    mem_after = torch.cuda.memory_allocated() / 1024**2
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"  [{label}] Mem before: {mem_before:.1f} MB, after: {mem_after:.1f} MB, peak: {peak:.1f} MB")


def get_sample_input(tokenizer, device, seq_len=SEQ_LEN):
    """Create a sample input tensor."""
    text = "The quick brown fox jumps over the lazy dog. " * 20
    inputs = tokenizer(text, return_tensors="pt", max_length=seq_len,
                       truncation=True, padding="max_length")
    return {k: v.to(device) for k, v in inputs.items()}


def measure_latency(model, inputs, warmup=WARMUP_ITERS, iters=PROFILE_ITERS):
    """Measure forward pass latency using CUDA events."""
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(**inputs)
    torch.cuda.synchronize()

    # Timed runs
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    with torch.no_grad():
        for i in range(iters):
            start_events[i].record()
            _ = model(**inputs)
            end_events[i].record()
    torch.cuda.synchronize()

    times_ms = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    avg_ms = sum(times_ms) / len(times_ms)
    return avg_ms, times_ms


def profile_forward(model, inputs, label: str, output_dir: Path):
    """Run PyTorch profiler on model.forward() and export chrome trace."""
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / f"trace_{label}.json"

    # Warmup
    with torch.no_grad():
        for _ in range(WARMUP_ITERS):
            _ = model(**inputs)
    torch.cuda.synchronize()

    # Profile
    # NOTE: profile_memory=True and with_flops=True are intentionally disabled.
    # They instrument every CUDA allocation via memory hooks, which corrupts the
    # CUDA context when combined with SDPA (scaled dot product attention) in
    # newer versions of transformers. GPU memory is tracked separately via
    # gpu_memory_tracker() / torch.cuda.max_memory_allocated().
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=True,
    ) as prof:
        with record_function(f"forward_{label}"):
            with torch.no_grad():
                for _ in range(PROFILE_ITERS):
                    _ = model(**inputs)
    torch.cuda.synchronize()

    # Export chrome trace
    prof.export_chrome_trace(str(trace_path))
    print(f"  Trace saved: {trace_path}")

    # Print key averages
    key_avg = prof.key_averages().table(
        sort_by="cuda_time_total", row_limit=20
    )
    print(f"\n  Top CUDA kernels for [{label}]:")
    print(key_avg)

    # Save key averages to text
    with open(output_dir / f"key_averages_{label}.txt", "w") as f:
        f.write(f"Key Averages for {label}\n")
        f.write("=" * 80 + "\n")
        f.write(prof.key_averages().table(sort_by="cuda_time_total", row_limit=50))

    return prof


# ── Model Loaders ────────────────────────────────────────────────────────

def load_bf16_def_model():
    """Load model in bf16 (baseline)."""
    print("\n" + "=" * 60)
    print("Loading bf16 baseline (HuggingFace default) model...")
    print("=" * 60)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    return model


def load_bf16_custom_model():
    """Load bf16 model with all ops replaced by custom CUDA kernels."""
    return load_custom_bf16_model(MODEL_PATH)


def load_int8_model():
    """Load model quantized to int8 via bitsandbytes LLM.int8()."""
    print("\n" + "=" * 60)
    print("Loading INT8 (bitsandbytes LLM.int8()) model...")
    print("=" * 60)
    quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=quantization_config,
        device_map="cuda",
    )
    model.eval()
    return model


def load_int4_model():
    """Load model quantized to int4 via bitsandbytes NF4."""
    print("\n" + "=" * 60)
    print("Loading INT4 (bitsandbytes NF4) model...")
    print("=" * 60)
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=quantization_config,
        device_map="cuda",
    )
    model.eval()
    return model


def _disable_marlin_optimization():
    """Monkey-patch quanto to skip Marlin kernel optimization.
    This avoids JIT CUDA compilation which can take 10+ minutes.
    The non-optimized path uses generic PyTorch ops instead."""
    import optimum.quanto.tensor.weights.qbytes as qbytes_mod
    import optimum.quanto.tensor.weights.qbits as qbits_mod

    # For FP8: patch WeightQBytesTensor.create to never use Marlin
    original_qbytes_create = qbytes_mod.WeightQBytesTensor.create
    @staticmethod
    def patched_qbytes_create(qtype, axis, size, stride, data, scale, activation_qtype=None, requires_grad=False, **kwargs):
        from optimum.quanto.tensor.weights.qbytes import WeightQBytesTensor
        return WeightQBytesTensor(qtype, axis, size, stride, data, scale, activation_qtype, requires_grad)
    qbytes_mod.WeightQBytesTensor.create = patched_qbytes_create

    # For INT4: patch WeightQBitsTensor.create to never use Marlin
    original_qbits_create = qbits_mod.WeightQBitsTensor.create
    @staticmethod
    def patched_qbits_create(qtype, axis, group_size, size, stride, data, scale, shift, requires_grad=False, **kwargs):
        from optimum.quanto.tensor.weights.qbits import WeightQBitsTensor
        return WeightQBitsTensor(qtype, axis, group_size, size, stride, data, scale, shift, requires_grad)
    qbits_mod.WeightQBitsTensor.create = patched_qbits_create

    return original_qbytes_create, original_qbits_create


def load_fp8_model():
    """Load model and quantize to fp8 via optimum-quanto."""
    print("\n" + "=" * 60)
    print("Loading FP8 (optimum-quanto) model...")
    print("=" * 60)
    from optimum.quanto import quantize, freeze, qfloat8

    _disable_marlin_optimization()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    print("  Quantizing weights to float8 (no Marlin)...")
    quantize(model, weights=qfloat8)
    print("  Freezing...")
    freeze(model)
    return model


def load_fp4_model():
    """Load model and quantize to fp4 via optimum-quanto (int4 as proxy).

    Note: True fp4 is not a standard format. We use quanto's qint4
    which stores weights in 4-bit integer format — the closest available
    sub-byte quantization. For future CUDA kernel work, we can implement
    custom fp4 (e4m0, e3m1, etc.) formats.
    """
    print("\n" + "=" * 60)
    print("Loading FP4 (optimum-quanto qint4) model...")
    print("=" * 60)
    from optimum.quanto import quantize, freeze, qint4

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    print("  Quantizing weights to int4 (quanto, no Marlin)...")
    _disable_marlin_optimization()
    quantize(model, weights=qint4)
    print("  Freezing...")
    from optimum.quanto import freeze
    freeze(model)
    return model


def load_w8a8_model():
    """Load bf16 model and replace all Linear layers with custom W8A8 DP4A kernel.

    Unlike bitsandbytes LLM.int8() (W8A16), this uses W8A8:
      - Weights pre-quantized per-channel offline
      - Activations quantized per-token on the fly
      - GEMM runs fully in int8 using DP4A (4x throughput vs fp32)
      - No CPU-GPU sync stalls
    """
    print("\n" + "=" * 60)
    print("Loading W8A8 (custom DP4A CUDA kernel) model...")
    print("=" * 60)

    from kernels.int8_linear import replace_linears_with_int8, count_int8_params

    # Load on CPU first so from_float quantization runs before GPU transfer
    print("  Loading bf16 weights to CPU...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    model.eval()

    # Replace all Linear layers with Int8Linear (custom DP4A kernel)
    print("  Replacing Linear layers with Int8Linear (W8A8)...")
    replace_linears_with_int8(model, use_custom_kernel=True, skip_modules=("lm_head",))
    stats = count_int8_params(model)
    print(f"  Int8 coverage: {stats['int8_params']:,} / {stats['total_params']:,} params ({stats['pct']:.1f}%)")

    # Move to GPU
    print("  Moving to CUDA...")
    model = model.cuda()
    model.eval()
    return model


# ── Main ─────────────────────────────────────────────────────────────────

VARIANTS = {
    # ── Baselines ────────────────────────────────────────────────────────
    "def":   load_bf16_def_model,      # HuggingFace bf16, no modifications
    # ── Custom CUDA kernels ──────────────────────────────────────────────
    "bf16":  load_bf16_custom_model,   # same weights, hand-written CUDA kernels
    # ── Quantized (bitsandbytes / quanto) ───────────────────────────────
    #"int8": load_int8_model,
    #"int4": load_int4_model,
    #"fp8":  load_fp8_model,
    #"fp4":  load_fp4_model,
    #"w8a8": load_w8a8_model,
}


def run_variant(name: str, loader, tokenizer, output_dir: Path, seq_len: int = SEQ_LEN):
    """Load, profile, and measure a single model variant."""
    results = {"name": name}

    clear_gpu()

    # Load model
    with gpu_memory_tracker(f"{name}_load"):
        model = loader()

    model_mem = torch.cuda.memory_allocated() / 1024**2
    results["model_memory_mb"] = round(model_mem, 1)
    print(f"Model memory: {model_mem:.1f} MB")

    # Prepare input
    device = next(model.parameters()).device
    inputs = get_sample_input(tokenizer, device, seq_len=seq_len)

    # Measure latency
    print(f"Measuring latency ({WARMUP_ITERS} warmup, {PROFILE_ITERS} iters)...")
    avg_ms, all_times = measure_latency(model, inputs)
    results["avg_latency_ms"] = round(avg_ms, 2)
    results["all_latencies_ms"] = [round(t, 2) for t in all_times]
    results["tokens_per_sec"] = round(seq_len / (avg_ms / 1000), 1)
    print(f"Avg latency: {avg_ms:.2f} ms ({results['tokens_per_sec']:.1f} tok/s)")

    # Profile
    print(f"Running PyTorch profiler...")
    with gpu_memory_tracker(f"{name}_profile"):
        prof = profile_forward(model, inputs, name, output_dir)

    results["peak_memory_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)

    del model
    clear_gpu()

    return results


def print_summary_table(all_results):
    """Print a comparison table."""
    print("\n" + "=" * 80)
    print("PROFILING SUMMARY")
    print("=" * 80)
    print(f"{'Variant':<10} {'Model MB':>10} {'Peak MB':>10} {'Latency ms':>12} {'Tok/s':>10}")
    print("-" * 52)
    for r in all_results:
        print(f"{r['name']:<10} {r['model_memory_mb']:>10.1f} {r['peak_memory_mb']:>10.1f} "
              f"{r['avg_latency_ms']:>12.2f} {r['tokens_per_sec']:>10.1f}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Profile Llama-3.2-1B variants",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Variant keys:
  def   — HuggingFace bf16 baseline (no modifications)
  bf16  — Custom hand-written CUDA kernels (bf16 weights)
  int8  — bitsandbytes LLM.int8() W8A16 quantization
  w8a8  — Custom DP4A W8A8 int8 GEMM kernel
"""
    )
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS.keys()),
                        choices=list(VARIANTS.keys()),
                        help="Which variants to profile")
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN,
                        help="Input sequence length")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR),
                        help="Output directory for traces")
    args = parser.parse_args()

    seq_len = args.seq_len
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model path: {MODEL_PATH}")
    print(f"Sequence length: {seq_len}")
    print(f"Output dir: {output_dir}")
    print(f"Variants: {args.variants}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"PyTorch: {torch.__version__}")

    # Load tokenizer once
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    all_results = []
    for variant_name in args.variants:
        print(f"Profiling: {variant_name}")
        result = run_variant(variant_name, VARIANTS[variant_name],
                                tokenizer, output_dir, seq_len=seq_len)
        all_results.append(result)

    # Summary
    valid_results = [r for r in all_results if "error" not in r]
    if valid_results:
        print_summary_table(valid_results)

    # Save results JSON
    results_path = output_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
