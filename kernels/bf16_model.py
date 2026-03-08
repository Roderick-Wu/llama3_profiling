"""
bf16_model.py — Custom Llama-3.2-1B bf16 model using hand-written CUDA kernels

Replaces every HuggingFace/PyTorch op in the Llama forward pass with a
call to our custom CUDA kernels:
  - bf16_gemm   → all Linear layers (q/k/v/o proj, gate/up/down MLP, lm_head)
  - rms_norm    → all RMSNorm layers
  - rope        → rotary position embedding on Q, K
  - gqa_score   → QK^T / sqrt(d) + causal mask
  - softmax_rows→ softmax over attention scores
  - gqa_context → probs @ V
  - silu_mul    → SwiGLU activation in MLP

Usage:
    from kernels.bf16_model import load_custom_bf16_model
    model = load_custom_bf16_model()

"""

import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load
from transformers import AutoModelForCausalLM

_KERNELS_DIR = Path(__file__).parent
_BUILD_DIR   = _KERNELS_DIR / "build_bf16"
_BUILD_DIR.mkdir(exist_ok=True)

_ext = None

def _load_ext():
    return load(
        name="bf16_ext",
        sources=[
            str(_KERNELS_DIR / "bf16_ext.cpp"),
            str(_KERNELS_DIR / "bf16_gemm.cu"),
            str(_KERNELS_DIR / "rms_norm.cu"),
            str(_KERNELS_DIR / "rope.cu"),
            str(_KERNELS_DIR / "attention.cu"),
            str(_KERNELS_DIR / "silu_mul.cu"),
        ],
        extra_cuda_cflags=[
            "-O3",
            "-arch=sm_86",
            "--use_fast_math",
        ],
        build_directory=str(_BUILD_DIR),
        verbose=True,
    )

def get_ext():
    global _ext
    if _ext is None:
        _ext = _load_ext()
    return _ext


def build_rope_tables(
    seq_len: int,
    head_dim: int,
    rope_theta: float = 500000.0,
    # Llama-3 long-context scaling params
    factor: float        = 32.0,
    low_freq_factor: float  = 1.0,
    high_freq_factor: float = 4.0,
    orig_max_pos: int    = 8192,
    device: torch.device = torch.device("cuda"),
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build the cos/sin tables for RoPE.
    Returns:
        cos_table: [seq_len, head_dim//2]  float32  on device
        sin_table: [seq_len, head_dim//2]  float32  on device

    Implements the Llama-3 scaled RoPE:
      For each head dimension pair i:
        base_theta_i = rope_theta ^ (-2i / head_dim)
        wavelen_i    = 2 * pi / base_theta_i
        Then scale based on wavelen vs low/high_freq thresholds.
    """
    half = head_dim // 2
    i    = torch.arange(half, dtype=torch.float32)

    # Base inverse frequencies (standard RoPE)
    inv_freq = 1.0 / (rope_theta ** (2 * i / head_dim))  # [half]

    # Llama-3 scaling
    low_wavelen  = orig_max_pos / low_freq_factor
    high_wavelen = orig_max_pos / high_freq_factor

    wavelen = 2.0 * math.pi / inv_freq  # [half]

    # Dimensions where wavelen > low_wavelen  → scaled down by factor
    # Dimensions where wavelen < high_wavelen → unchanged
    # Else → smooth interpolation
    smooth = (orig_max_pos / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smooth = smooth.clamp(0.0, 1.0)

    scaled_inv_freq = torch.where(
        wavelen > low_wavelen,
        inv_freq / factor,
        torch.where(
            wavelen < high_wavelen,
            inv_freq,
            (1 - smooth) * inv_freq / factor + smooth * inv_freq,
        ),
    )

    positions = torch.arange(seq_len, dtype=torch.float32)          # [S]
    # Outer product: [S, half]
    angles = torch.outer(positions, scaled_inv_freq)

    cos_table = angles.cos().to(device)
    sin_table = angles.sin().to(device)
    return cos_table, sin_table



class CustomLinear(nn.Module):
    """
    Drop-in replacement for nn.Linear using our custom bf16 GEMM kernel.
    Weights stay in bf16 exactly as in the HF model — no quantization.
    """
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        # weight: [out_features, in_features]  bf16  (row-major)
        self.register_buffer("weight", weight.bfloat16().contiguous())
        #self.register_buffer("weight", weight.bfloat16().t().contiguous()) # trying this one for more intuitive kernel
        if bias is not None:
            self.register_buffer("bias", bias.bfloat16())
        else:
            self.bias = None
        self.out_features, self.in_features = weight.shape
        #self.in_features, self.out_features = weight.shape # same as above

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        M = x.numel() // self.in_features
        N = self.out_features
        K = self.in_features

        x_2d = x.reshape(M, K).contiguous().bfloat16()
        out   = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)

        get_ext().bf16_gemm(x_2d, self.weight, out, M, N, K)

        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape[:-1], N)

    @staticmethod
    def from_linear(linear: nn.Linear) -> "CustomLinear":
        return CustomLinear(linear.weight.data, linear.bias.data if linear.bias is not None else None)


class CustomRMSNorm(nn.Module):
    """RMSNorm using our custom kernel."""
    def __init__(self, weight: torch.Tensor, eps: float = 1e-5):
        super().__init__()
        self.register_buffer("weight", weight.bfloat16().contiguous())
        self.H   = weight.shape[0]
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        M = x.numel() // self.H
        x_2d  = x.reshape(M, self.H).contiguous().bfloat16()
        out   = torch.empty_like(x_2d)
        get_ext().rms_norm(x_2d, self.weight, out, M, self.H, self.eps)
        return out.reshape(orig_shape)


class CustomAttention(nn.Module):
    """
    Grouped-Query Attention with custom CUDA kernels.

    Uses:
      - CustomLinear  for q/k/v/o projections
      - ext.rope      for rotary position embedding
      - ext.gqa_score for QK^T / sqrt(d) + causal mask
      - ext.softmax_rows for softmax
      - ext.gqa_context  for probs @ V
    """
    def __init__(
        self,
        q_proj: nn.Linear, k_proj: nn.Linear,
        v_proj: nn.Linear, o_proj: nn.Linear,
        num_heads: int, num_kv_heads: int, head_dim: int,
        rope_tables: tuple[torch.Tensor, torch.Tensor],   # (cos, sin) precomputed
    ):
        super().__init__()
        self.q_proj = CustomLinear.from_linear(q_proj)
        self.k_proj = CustomLinear.from_linear(k_proj)
        self.v_proj = CustomLinear.from_linear(v_proj)
        self.o_proj = CustomLinear.from_linear(o_proj)

        self.H    = num_heads
        self.Hkv  = num_kv_heads
        self.D    = head_dim
        self.cos_table, self.sin_table = rope_tables  # [max_seq, D//2]

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        hidden: [B, S, hidden_size]  bf16
        returns: [B, S, hidden_size] bf16
        """
        B, S, _ = hidden.shape
        H, Hkv, D = self.H, self.Hkv, self.D

        # Linear projections → [B, S, H*D] or [B, S, Hkv*D]
        q = self.q_proj(hidden).reshape(B, S, H,   D)
        k = self.k_proj(hidden).reshape(B, S, Hkv, D)
        v = self.v_proj(hidden).reshape(B, S, Hkv, D)

        # RoPE (in-place on q and k)
        cos = self.cos_table[:S].contiguous()
        sin = self.sin_table[:S].contiguous()

        q = q.contiguous()
        k = k.contiguous()
        get_ext().rope(q, cos, sin, B, S, H,   D)
        get_ext().rope(k, cos, sin, B, S, Hkv, D)

        # Rearrange to [B, H, S, D] for attention kernels
        q = q.permute(0, 2, 1, 3).contiguous()  # [B, H,   S, D]
        k = k.permute(0, 2, 1, 3).contiguous()  # [B, Hkv, S, D]
        v = v.permute(0, 2, 1, 3).contiguous()  # [B, Hkv, S, D]

        # Attention scores [B, H, S, S]  float32
        scores = torch.empty(B, H, S, S, dtype=torch.float32, device=hidden.device)
        get_ext().gqa_score(q, k, scores, B, H, Hkv, S, D)

        # Softmax (in-place)
        get_ext().softmax_rows(scores, B, H, S)

        # Context: probs @ V → [B, H, S, D]  bf16
        context = torch.empty(B, H, S, D, dtype=torch.bfloat16, device=hidden.device)
        get_ext().gqa_context(scores, v, context, B, H, Hkv, S, D)

        # Reassemble: [B, H, S, D] → [B, S, H*D]
        context = context.permute(0, 2, 1, 3).contiguous().reshape(B, S, H * D)

        return self.o_proj(context)


class CustomMLP(nn.Module):
    """
    Llama MLP block:
      out = down_proj(silu(gate_proj(x)) * up_proj(x))
    """
    def __init__(self, gate_proj: nn.Linear, up_proj: nn.Linear, down_proj: nn.Linear):
        super().__init__()
        self.gate_proj = CustomLinear.from_linear(gate_proj)
        self.up_proj   = CustomLinear.from_linear(up_proj)
        self.down_proj = CustomLinear.from_linear(down_proj)
        self.intermediate_size = gate_proj.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        N_total = x.numel() // x.shape[-1] * self.intermediate_size

        gate = self.gate_proj(x)
        up   = self.up_proj(x)

        # silu(gate) * up  — both [*, intermediate_size] bf16
        gate_flat = gate.contiguous().reshape(-1)
        up_flat   = up.contiguous().reshape(-1)
        out_flat  = torch.empty_like(gate_flat)
        get_ext().silu_mul(gate_flat, up_flat, out_flat, gate_flat.numel())

        out = out_flat.reshape_as(gate)
        return self.down_proj(out)


class CustomDecoderLayer(nn.Module):
    """One Llama transformer decoder block with custom kernels."""
    def __init__(self, hf_layer, rope_tables, eps):
        super().__init__()
        cfg = hf_layer.self_attn

        self.input_layernorm      = CustomRMSNorm(hf_layer.input_layernorm.weight.data,      eps)
        self.post_attention_layernorm = CustomRMSNorm(hf_layer.post_attention_layernorm.weight.data, eps)

        self.self_attn = CustomAttention(
            q_proj     = cfg.q_proj,
            k_proj     = cfg.k_proj,
            v_proj     = cfg.v_proj,
            o_proj     = cfg.o_proj,
            num_heads    = cfg.config.num_attention_heads,
            num_kv_heads = cfg.config.num_key_value_heads,
            head_dim     = cfg.config.head_dim,
            rope_tables  = rope_tables,
        )

        self.mlp = CustomMLP(
            gate_proj = hf_layer.mlp.gate_proj,
            up_proj   = hf_layer.mlp.up_proj,
            down_proj = hf_layer.mlp.down_proj,
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # Pre-norm + attention + residual
        residual = hidden
        hidden   = self.input_layernorm(hidden)
        hidden   = self.self_attn(hidden)
        hidden   = hidden + residual

        # Pre-norm + MLP + residual
        residual = hidden
        hidden   = self.post_attention_layernorm(hidden)
        hidden   = self.mlp(hidden)
        hidden   = hidden + residual

        return hidden


class CustomLlamaModel(nn.Module):
    """
    Full Llama-3.2-1B forward pass using custom CUDA kernels.
    Weights are copied from a HuggingFace checkpoint — no training support.
    """
    def __init__(self, hf_model: nn.Module):
        super().__init__()
        cfg = hf_model.config

        self.embed_tokens = hf_model.model.embed_tokens   # keep HF embedding

        # Pre-build shared RoPE tables (max_seq_len × head_dim/2)
        max_seq = 2048  # enough for profiling; increase for longer contexts
        rope_scaling = cfg.rope_scaling or {}
        rope_tables = build_rope_tables(
            seq_len    = max_seq,
            head_dim   = cfg.head_dim,
            rope_theta = getattr(cfg, "rope_theta", 500000.0),
            factor          = rope_scaling.get("factor",           32.0),
            low_freq_factor = rope_scaling.get("low_freq_factor",   1.0),
            high_freq_factor= rope_scaling.get("high_freq_factor",  4.0),
            orig_max_pos    = rope_scaling.get("original_max_position_embeddings", 8192),
        )

        eps = cfg.rms_norm_eps
        self.layers = nn.ModuleList([
            CustomDecoderLayer(hf_layer, rope_tables, eps)
            for hf_layer in hf_model.model.layers
        ])

        self.norm    = CustomRMSNorm(hf_model.model.norm.weight.data, eps)
        self.lm_head = CustomLinear.from_linear(hf_model.lm_head)

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        input_ids: [B, S]  int64
        returns:   [B, S, vocab_size]  bf16  (raw logits)
        """
        hidden = self.embed_tokens(input_ids).bfloat16()

        for layer in self.layers:
            hidden = layer(hidden)

        hidden = self.norm(hidden)
        logits = self.lm_head(hidden)
        return logits


def load_custom_bf16_model(model_path: str) -> CustomLlamaModel:
    """
    Load Llama-3.2-1B weights from HuggingFace checkpoint,
    then wrap every op with a custom CUDA kernel.
    """
    print("\n" + "=" * 60)
    print("Loading Custom bf16 (hand-written CUDA kernels) model...")
    print("=" * 60)

    # JIT-compile kernels (first call takes ~30s)
    print("Compiling custom CUDA kernels (JIT)...")
    get_ext()
    print("Kernels compiled.")

    # Load HF weights to CPU
    print("Loading weights from HF checkpoint...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    hf_model.eval()

    # Build custom model and move to GPU
    print("Wrapping layers with custom CUDA kernels...")
    model = CustomLlamaModel(hf_model)
    del hf_model

    print("Moving to CUDA...")
    model = model.cuda()
    model.eval()
    return model
