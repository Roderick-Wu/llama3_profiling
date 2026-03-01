"""
int8_linear.py — Drop-in nn.Linear replacement using custom DP4A GEMM

Replaces bitsandbytes W8A16 with W8A8:
  - Weights pre-quantized offline (per-channel int8 + float32 scale)
  - Activations quantized on the fly (per-token int8 + float32 scale)
  - GEMM runs entirely in int8 using DP4A, output rescaled to bf16
  - Zero CPU-GPU synchronization

Usage:
    from kernels.int8_linear import replace_linears_with_int8
    model = AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.bfloat16)
    replace_linears_with_int8(model)
    model = model.cuda()
"""

import os
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load

# ── Build the CUDA extension ─────────────────────────────────────────────────
_KERNELS_DIR = Path(__file__).parent
_BUILD_DIR = _KERNELS_DIR / "build"
_BUILD_DIR.mkdir(exist_ok=True)

def _load_ext():
    """JIT-compile and load the int8 GEMM extension."""
    return load(
        name="int8_gemm_ext",
        sources=[str(_KERNELS_DIR / "int8_gemm_ext.cpp"),
                 str(_KERNELS_DIR / "int8_gemm.cu")],
        extra_cuda_cflags=[
            "-O3",
            "-arch=sm_86",          # RTX 3050 / Ampere
            "--use_fast_math",
            "-DCUDA_ARCH=860",
        ],
        build_directory=str(_BUILD_DIR),
        verbose=True,
    )

_ext = None

def get_ext():
    global _ext
    if _ext is None:
        _ext = _load_ext()
    return _ext


class Int8Linear(nn.Module):
    """
    Drop-in replacement for nn.Linear using W8A8 int8 GEMM.

    Weight quantization (per-channel, offline):
        W_int8[n, k] = round(W[n, k] / scale_w[n])
        scale_w[n]   = max(abs(W[n, :])) / 127

    Activation quantization (per-token, online):
        X_int8[m, k] = round(X[m, k] / scale_x[m])
        scale_x[m]   = max(abs(X[m, :])) / 127

    Output:
        Y[m, n] = (X_int8 @ W_int8.T) * outer(scale_x, scale_w) + bias
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # W_int8: [out_features, in_features] — each row is one output channel
        self.register_buffer("weight_int8", torch.zeros(out_features, in_features, dtype=torch.int8))
        # scale_w: [out_features] — one scale per output channel
        self.register_buffer("scale_w", torch.ones(out_features, dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.bfloat16))
        else:
            self.bias = None

    @staticmethod
    def from_float(linear: nn.Linear) -> "Int8Linear":
        """Quantize a float nn.Linear to Int8Linear (offline, on CPU)."""
        assert isinstance(linear, nn.Linear)
        int8_linear = Int8Linear(
            linear.in_features,
            linear.out_features,
            bias=(linear.bias is not None),
        )

        # Per-channel weight quantization
        W = linear.weight.detach().float()           # [out, in]
        scale_w = W.abs().max(dim=1).values / 127.0  # [out]
        scale_w = scale_w.clamp(min=1e-8)
        W_int8 = (W / scale_w.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)

        int8_linear.weight_int8 = W_int8
        int8_linear.scale_w = scale_w

        if linear.bias is not None:
            int8_linear.bias = linear.bias.detach().bfloat16()

        return int8_linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [..., in_features] in bfloat16

        Steps:
          1. Flatten to [M, K]
          2. Quantize activations per-token → x_int8 [M, K], scale_x [M]
          3. int8 GEMM: y_int32 = x_int8 @ W_int8.T  (DP4A)
          4. Rescale: y_bf16 = y_int32 * outer(scale_x, scale_w)
          5. Add bias, reshape
        """
        orig_shape = x.shape
        M = x.numel() // self.in_features
        K = self.in_features
        N = self.out_features

        x_2d = x.reshape(M, K).contiguous().bfloat16()

        ext = get_ext()

        # Allocate outputs
        x_int8 = torch.empty(M, K, dtype=torch.int8, device=x.device)
        scale_x = torch.empty(M, dtype=torch.float32, device=x.device)
        y = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)

        # Launch CUDA kernels
        ext.quantize_and_gemm(
            x_2d, self.weight_int8, y,
            x_int8, scale_x, self.scale_w,
            M, N, K
        )

        if self.bias is not None:
            y = y + self.bias

        return y.reshape(*orig_shape[:-1], N)


class Int8LinearTorch(nn.Module):
    """
    Pure PyTorch W8A8 int8 implementation for reference/debugging.
    Useful for verifying numerical correctness before using the CUDA kernel.
    NOT fast — materializes everything in float32.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_int8", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scale_w", torch.ones(out_features, dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.bfloat16))
        else:
            self.bias = None

    @staticmethod
    def from_float(linear: nn.Linear) -> "Int8LinearTorch":
        m = Int8LinearTorch(linear.in_features, linear.out_features, linear.bias is not None)
        W = linear.weight.detach().float()
        scale_w = W.abs().max(dim=1).values / 127.0
        scale_w = scale_w.clamp(min=1e-8)
        m.weight_int8 = (W / scale_w.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
        m.scale_w = scale_w
        if linear.bias is not None:
            m.bias = linear.bias.detach().bfloat16()
        return m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        M = x.numel() // self.in_features
        x_2d = x.reshape(M, self.in_features).float()

        # Per-token quantize activations
        scale_x = x_2d.abs().max(dim=1).values / 127.0  # [M]
        scale_x = scale_x.clamp(min=1e-8)
        x_int8 = (x_2d / scale_x.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)

        # int8 matmul (torch promotes to int32 internally)
        y_int32 = torch.mm(x_int8.to(torch.float32), self.weight_int8.to(torch.float32).T)

        # Rescale
        scales = scale_x.unsqueeze(1) * self.scale_w.unsqueeze(0)  # [M, N]
        y_bf16 = (y_int32 * scales).bfloat16()

        if self.bias is not None:
            y_bf16 = y_bf16 + self.bias

        return y_bf16.reshape(*orig_shape[:-1], self.out_features)


def replace_linears_with_int8(
    model: nn.Module,
    use_custom_kernel: bool = True,
    skip_modules: tuple = ("lm_head",),
) -> nn.Module:
    """
    Replace all nn.Linear layers in the model with Int8Linear (or Int8LinearTorch).

    Args:
        model: The model to convert (should be on CPU for quantization).
        use_custom_kernel: If True, use the custom DP4A CUDA kernel.
                           If False, use the pure PyTorch fallback (for debugging).
        skip_modules: Module names to leave in bf16 (e.g. lm_head for output logits).
    """
    LinearClass = Int8Linear if use_custom_kernel else Int8LinearTorch

    for name, module in model.named_children():
        if name in skip_modules:
            continue

        if isinstance(module, nn.Linear):
            int8_mod = LinearClass.from_float(module)
            setattr(model, name, int8_mod)
            print(f"  Replaced {name}: Linear({module.in_features}, {module.out_features})")
        else:
            replace_linears_with_int8(module, use_custom_kernel, skip_modules)

    return model


def count_int8_params(model: nn.Module) -> dict:
    """Count quantized vs total parameters."""
    total = 0
    int8 = 0
    for m in model.modules():
        if isinstance(m, (Int8Linear, Int8LinearTorch)):
            int8 += m.weight_int8.numel()
            total += m.weight_int8.numel()
        elif isinstance(m, nn.Linear):
            total += m.weight.numel()
    return {"total_params": total, "int8_params": int8, "pct": 100 * int8 / max(total, 1)}
