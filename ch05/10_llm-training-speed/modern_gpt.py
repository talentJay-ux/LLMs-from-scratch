"""A parameter-matched decoder with optional Liger kernels for CUDA training."""

import math

import torch
from torch import nn
from torch.nn import functional as F

MODERN_CONFIG = {
    "architecture": "modern",
    "vocab_size": 50304,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_kv_heads": 4,
    "n_layers": 12,
    "hidden_dim": 2432,
    "rope_base": 10000,
}


# Two independent blocks on each end. Reuse the middle four twice.
LOOP_CONFIG = {**MODERN_CONFIG, "architecture": "loop", "n_layers": 8, "loop_layers": 4, "loops": 2}


def layer_order(cfg):
    layers = tuple(range(cfg["n_layers"]))
    if cfg["architecture"] != "loop":
        return layers
    core, loops = cfg["loop_layers"], cfg["loops"]
    if not 0 < core <= len(layers) or loops < 2:
        raise ValueError("Invalid loop depth or repetition count")
    first = (len(layers) - core) // 2
    end = first + core
    return layers[:first] + layers[first:end] * loops + layers[end:]


def rms_norm(width, fused):
    if fused:
        from liger_kernel.transformers import LigerRMSNorm

        return LigerRMSNorm(width, eps=1e-5, in_place=False)
    return nn.RMSNorm(width, eps=1e-5)


def rotate(x, cos, sin):
    """RoPE in split-half layout, with FP32 rotations even under BF16 autocast."""
    left, right = x.float().chunk(2, dim=-1)
    out = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
    return out.to(x.dtype)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg, fused):
        super().__init__()
        self.fused = fused
        width = cfg["emb_dim"]
        self.head_dim = width // cfg["n_heads"]
        self.heads = (cfg["n_heads"], cfg["n_kv_heads"], cfg["n_kv_heads"])
        self.qkv = nn.Linear(width, sum(self.heads) * self.head_dim, bias=False)
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x, cos, sin):
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, -1, self.head_dim)
        q, k, v = qkv.split(self.heads, dim=2)
        if self.fused:
            from liger_kernel.ops.rope import LigerStridedRopeFunction

            q, k = LigerStridedRopeFunction.apply(q, k, cos, sin, self.head_dim, 1)
        else:
            q = rotate(q, cos[:, None], sin[:, None])
            k = rotate(k, cos[:, None], sin[:, None])
        context = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=True, enable_gqa=True,
        )
        return self.proj(context.transpose(1, 2).reshape(batch, length, width))


class ModernBlock(nn.Module):
    def __init__(self, cfg, fused):
        super().__init__()
        self.fused = fused
        width, hidden = cfg["emb_dim"], cfg["hidden_dim"]
        self.norm1 = rms_norm(width, fused)
        self.att = GroupedQueryAttention(cfg, fused)
        self.norm2 = rms_norm(width, fused)
        self.gate_up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x, cos, sin):
        x = x + self.att(self.norm1(x), cos, sin)
        pair = self.gate_up(self.norm2(x))
        if self.fused:
            from liger_kernel.ops.swiglu import LigerFusedGateUpSiLUMulFunction

            # The packed kernel expects a 2D matrix in both forward and backward.
            hidden = LigerFusedGateUpSiLUMulFunction.apply(pair.flatten(0, 1)).view(*x.shape[:2], -1)
        else:
            gate, up = pair.chunk(2, dim=-1)
            hidden = F.silu(gate) * up
        return x + self.down(hidden)


class ModernGPT(nn.Module):
    def __init__(self, cfg, fused=False, fused_output=False):
        super().__init__()
        width, heads, kv = cfg["emb_dim"], cfg["n_heads"], cfg["n_kv_heads"]
        if min(width, heads, kv) <= 0 or width % (2 * heads) or heads % kv:
            raise ValueError("RoPE needs even head width and GQA needs an integer query/KV head ratio")
        if fused_output and not fused:
            raise ValueError("--fused-output requires --fused")
        if fused:
            if not torch.cuda.is_available():
                raise RuntimeError("--fused requires CUDA")
            try:
                from liger_kernel.ops.rope import LigerStridedRopeFunction  # noqa: F401
                from liger_kernel.ops.swiglu import LigerFusedGateUpSiLUMulFunction  # noqa: F401
            except ImportError as exc:
                raise RuntimeError("Install liger-kernel==0.8.7 for --fused") from exc
        self.fused = fused
        self.fused_output = fused_output
        self.order = layer_order(cfg)
        head_dim = width // heads
        inv_freq = cfg["rope_base"] ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        angles = torch.outer(torch.arange(cfg["context_length"]).float(), inv_freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.tok_emb = nn.Embedding(cfg["vocab_size"], width)
        self.blocks = nn.ModuleList(ModernBlock(cfg, fused) for _ in range(cfg["n_layers"]))
        self.final_norm = rms_norm(width, fused)
        self.out_head = nn.Linear(width, cfg["vocab_size"], bias=False)

        # Scale both residual projections by the total number of residual branches.
        for name, p in self.named_parameters():
            if p.ndim == 2:
                residual = name.endswith(("att.proj.weight", "down.weight"))
                std = 0.02 / math.sqrt(2 * len(self.order)) if residual else 0.02
                nn.init.normal_(p, std=std)

    def forward(self, ids, targets=None):
        length = ids.size(1)
        if length > len(self.cos):
            raise ValueError("Input exceeds the configured context length")
        x = self.tok_emb(ids)
        for index in self.order:
            x = self.blocks[index](x, self.cos[:length], self.sin[:length])
        x = self.final_norm(x)
        if targets is None:
            return self.out_head(x)
        return self.training_loss(x, targets)

    def training_loss(self, x, targets):
        """Only compute the loss. Evaluation and sampling still use real logits."""
        if not self.fused:
            return F.cross_entropy(self.out_head(x).flatten(0, 1), targets.flatten())

        from liger_kernel.transformers.functional import liger_cross_entropy, liger_fused_linear_cross_entropy

        if self.fused_output:
            # At 8192 tokens, width 768 and vocab 50304 this projects 2048 rows
            # at a time, avoiding the full [8192, 50304] tensor during training.
            return liger_fused_linear_cross_entropy(
                x.flatten(0, 1), self.out_head.weight, targets.flatten(),
                accum_dtype=torch.float32, chunk_mem_const=16,
            )
        # This kernel reuses the complete logits buffer for gradients.
        return liger_cross_entropy(
            self.out_head(x).flatten(0, 1), targets.flatten(), loss_dtype=torch.float32, in_place=True,
        )
