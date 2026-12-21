"""Pure-neural hierarchical Ukrainian word-stress model (~7.1M params, ~2-4 ms CPU).

Architecture:
  - Part 1A (CharWordEncoder): Multi-scale residual depthwise-separable Conv (k=3,5,7)
    over word characters + attentive pooling -> word_char_vec (d=128).
  - In-model Hashed N-gram Memory (HashNgramEmbedder): Zero-FLOP lookup tables for exact
    lowercased word hash (32k x 64) + char 3..5-gram hashes (32k x 64) with dropout during
    training so OOV words generalize via char-CNN and homographs rely on sentence context.
  - Part 1B (ContextTransformer): 4-layer Pre-LN Bidirectional RoPE Transformer (d=256, h=8,
    ff=768) across words + punctuation in the sentence.
  - Part 2 (MorphAuxHead, TRAIN-TIME ONLY): 7 UD morphology heads (pos, case, num, gen,
    anim, aspect, vform) discarded at inference (0 ms latency cost).
  - Part 3 (StressHead): FiLM context injection back into word characters + local conv ->
    non-autoregressive per-vowel primary stress logits + NO_STRESS slot + secondary stress.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .taxonomy import MORPH_IGNORE_INDEX, MORPH_KEYS, MORPH_SPECS
from .vocab import (
    DEFAULT_NGRAM_BUCKETS,
    DEFAULT_WORD_BUCKETS,
    MAX_WORD_CHARS,
    VOCAB_SIZE,
)


@dataclass
class StressorConfig:
    vocab_size: int = VOCAB_SIZE
    max_word_chars: int = MAX_WORD_CHARS
    # Part 1A: char encoder
    d_char: int = 96
    char_conv_layers: int = 3
    d_word_char: int = 128
    # In-model hash memory (0 matmul FLOPs, absorbs lexical exceptions)
    word_buckets: int = DEFAULT_WORD_BUCKETS
    ngram_buckets: int = DEFAULT_NGRAM_BUCKETS
    d_hash: int = 64
    word_hash_dropout: float = 0.25
    homograph_hash_dropout: float = 0.85
    ngram_dropout: float = 0.15
    # Part 1B: sentence context transformer
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 768
    dropout: float = 0.1
    max_seq_words: int = 256
    # Part 3: stress head
    stress_conv_layers: int = 1
    # Architecture family. "v3" (default) = the v3/v4/v5 graph, unchanged. "v6" = RMSNorm + Differential attention
    # with QK-Norm, output gate and multi-scale RoPE, masked depthwise word-conv, SwiGLU FFN, mid+top StressHead.
    arch_version: str = "v3"
    # v6 only (ignored by v3)
    rope_base_local: float = 100.0
    rope_base_global: float = 10000.0
    local_conv_kernel: int = 5
    # v15 looped transformer: repeat the transformer stack n_loops times with learned loop_embed & gated input
    # re-injection (n_loops=1 default -> bit-identical to v6, zero extra parameters).
    n_loops: int = 1
    # v7_proto: per-sense context prototype head in the StressHead (0 = off -> v3..v7 graph and weights unchanged).
    # proto_buckets x d_proto embedding of hashed (word, char position) slots scored against the contextual word
    # vector; contributes nothing for isolated words (lexicon replay) or word_hash_ids == 0.
    proto_buckets: int = 0
    d_proto: int = 64
    # v8_gated: embedded 2-stage Detect -> Resolve homograph head (False = off -> v3..v7 / v7_proto graph and weights
    # unchanged). ambig_head scores "is this token a homograph"; HomographResolver (own small DiffRoPE stack over
    # [h_word, h_mid] + homograph-only (word, char) prototypes) adds a zero-initialised per-char delta to the primary
    # vowel logits, gated by sigmoid(ambig_logit) (or by a train-time oracle gate). v6 arch only.
    gated_resolver: bool = False
    resolver_layers: int = 2
    resolver_dim: int = 256
    resolver_heads: int = 4
    resolver_ff: int = 512
    resolver_proto_buckets: int = 131072
    resolver_proto_dim: int = 32
    resolver_gate_hidden: int = 128

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "StressorConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class MultiScaleDWConvBlock(nn.Module):
    """Residual multi-scale depthwise-separable conv block (k=3, 5, 7) along word characters."""

    def __init__(self, dim: int, dropout: float = 0.1, kernels: tuple[int, ...] = (3, 5, 7)):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.branches = nn.ModuleList(
            [nn.Conv1d(dim, dim, kernel_size=k, padding=k // 2, groups=dim) for k in kernels]
        )
        self.pw1 = nn.Linear(dim * len(kernels), dim * 2)
        self.pw2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: [N, C, D], mask: [N, C] bool."""
        h = self.norm(x)
        h_t = h.transpose(1, 2)  # [N, D, C]
        m = mask.unsqueeze(1).to(h_t.dtype)
        h_t = h_t * m
        cat = torch.cat([b(h_t) for b in self.branches], dim=1).transpose(1, 2)  # [N, C, K*D]
        a, g = self.pw1(cat).chunk(2, dim=-1)
        out = self.pw2(self.drop(a * F.silu(g)))
        out = out * mask.unsqueeze(-1).to(out.dtype)
        return x + self.drop(out)


class CharWordEncoder(nn.Module):
    """Encodes characters of every word in parallel -> char features [N, C, d_char] & word vec [N, d_word_char]."""

    def __init__(self, cfg: StressorConfig):
        super().__init__()
        self.max_chars = cfg.max_word_chars
        self.char_emb = nn.Embedding(cfg.vocab_size, cfg.d_char, padding_idx=0)
        self.pos_start_emb = nn.Embedding(cfg.max_word_chars + 1, 16)
        self.pos_end_emb = nn.Embedding(cfg.max_word_chars + 1, 16)
        self.flag_proj = nn.Linear(3, 16)
        self.in_proj = nn.Linear(cfg.d_char + 48, cfg.d_char)
        self.blocks = nn.ModuleList(
            [MultiScaleDWConvBlock(cfg.d_char, cfg.dropout, (3, 5, 7)) for _ in range(cfg.char_conv_layers)]
        )
        self.pool_norm = nn.LayerNorm(cfg.d_char)
        self.pool_attn = nn.Linear(cfg.d_char, 1)
        self.pool_proj = nn.Linear(cfg.d_char * 2, cfg.d_word_char)

    def forward(
        self,
        char_ids: torch.Tensor,     # [N, C]
        char_mask: torch.Tensor,    # [N, C] bool
        vowel_mask: torch.Tensor,   # [N, C] bool
        upper_mask: torch.Tensor,   # [N, C] bool
        uk_word_mask: torch.Tensor, # [N] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, C = char_ids.shape
        device = char_ids.device

        pos_s = torch.arange(C, device=device, dtype=torch.long).clamp_max(self.max_chars)
        pos_s = pos_s.unsqueeze(0).expand(N, C)
        lengths = char_mask.long().sum(dim=1, keepdim=True).clamp_min(1)  # [N, 1]
        pos_e = (lengths - 1 - pos_s).clamp(min=0, max=self.max_chars)

        c_emb = self.char_emb(char_ids)
        flags = torch.stack(
            [
                vowel_mask.to(c_emb.dtype),
                upper_mask.to(c_emb.dtype),
                uk_word_mask.unsqueeze(1).expand(N, C).to(c_emb.dtype),
            ],
            dim=-1,
        )
        x = torch.cat(
            [c_emb, self.pos_start_emb(pos_s), self.pos_end_emb(pos_e), self.flag_proj(flags)],
            dim=-1,
        )
        x = self.in_proj(x) * char_mask.unsqueeze(-1).to(c_emb.dtype)

        for blk in self.blocks:
            x = blk(x, char_mask)

        # Attentive + mean pooling (ONNX-friendly)
        h = self.pool_norm(x)
        scores = self.pool_attn(h).squeeze(-1)  # [N, C]
        scores = scores.masked_fill(~char_mask, -1e4)
        attn = F.softmax(scores, dim=-1) * char_mask.to(h.dtype)
        attn_vec = torch.bmm(attn.unsqueeze(1), h).squeeze(1)  # [N, D]
        mean_vec = (h * char_mask.unsqueeze(-1).to(h.dtype)).sum(dim=1) / lengths.to(h.dtype)
        word_vec = self.pool_proj(torch.cat([attn_vec, mean_vec], dim=-1))
        return x, word_vec


class HashNgramEmbedder(nn.Module):
    """In-model hashed exact-word + char 3..5-gram lookup tables (0 matmul FLOPs, ONNX-safe)."""

    def __init__(self, cfg: StressorConfig):
        super().__init__()
        self.word_emb = nn.Embedding(cfg.word_buckets, cfg.d_hash, padding_idx=0)
        self.ngram_emb = nn.Embedding(cfg.ngram_buckets, cfg.d_hash, padding_idx=0)
        self.word_hash_dropout = cfg.word_hash_dropout
        self.homograph_hash_dropout = cfg.homograph_hash_dropout
        self.ngram_dropout = cfg.ngram_dropout
        nn.init.normal_(self.word_emb.weight, std=0.02)
        nn.init.normal_(self.ngram_emb.weight, std=0.02)
        with torch.no_grad():
            self.word_emb.weight[0].zero_()
            self.ngram_emb.weight[0].zero_()

    def forward(
        self,
        word_hash_ids: torch.Tensor,                  # [B, W]
        ngram_ids: torch.Tensor,                      # [B, W, G]
        is_homograph_mask: torch.Tensor | None = None, # [B, W] bool (train-time only)
        clean: bool = False,                           # True: no dropout even in train mode (v8 ambig_head input)
    ) -> torch.Tensor:
        w_vec = self.word_emb(word_hash_ids)  # [B, W, d_hash]
        if self.training and not clean and (self.word_hash_dropout > 0.0 or self.homograph_hash_dropout > 0.0):
            if is_homograph_mask is not None and self.homograph_hash_dropout != self.word_hash_dropout:
                drop_p = torch.where(
                    is_homograph_mask,
                    torch.full_like(word_hash_ids, self.homograph_hash_dropout, dtype=torch.float32),
                    torch.full_like(word_hash_ids, self.word_hash_dropout, dtype=torch.float32),
                )
                keep = torch.rand(word_hash_ids.shape, device=word_hash_ids.device) >= drop_p
                scale = (1.0 - drop_p).clamp_min(1e-3)
                w_vec = w_vec * (keep.to(w_vec.dtype) / scale.to(w_vec.dtype)).unsqueeze(-1)
            elif self.word_hash_dropout > 0.0:
                keep = (torch.rand(word_hash_ids.shape, device=word_hash_ids.device) >= self.word_hash_dropout).unsqueeze(-1)
                w_vec = w_vec * keep.to(w_vec.dtype) / (1.0 - self.word_hash_dropout)

        ng_mask = (ngram_ids != 0)  # [B, W, G]
        if self.training and not clean and self.ngram_dropout > 0.0:
            ng_keep = torch.rand(ngram_ids.shape, device=ngram_ids.device) >= self.ngram_dropout
            ng_mask = ng_mask & ng_keep
        ng_vec = self.ngram_emb(ngram_ids)  # [B, W, G, d_hash]
        ng_m = ng_mask.unsqueeze(-1).to(ng_vec.dtype)
        denom = ng_m.sum(dim=2).clamp_min(1.0)
        ng_mean = (ng_vec * ng_m).sum(dim=2) / denom  # [B, W, d_hash]

        return torch.cat([w_vec, ng_mean], dim=-1)  # [B, W, 2 * d_hash]


def _build_rope_cache(max_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [L, half]
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, L, Dh], cos/sin: [L, Dh//2]."""
    x1, x2 = x.chunk(2, dim=-1)
    c = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class RoPETransformerLayer(nn.Module):
    """Pre-LN Bidirectional Transformer block with RoPE and explicit ONNX-safe attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.ff_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,          # [B, W, D]
        cos: torch.Tensor,        # [W, Dh//2]
        sin: torch.Tensor,        # [W, Dh//2]
        attn_bias: torch.Tensor,  # [B, 1, W, W] additive mask (0 or -1e4)
    ) -> torch.Tensor:
        B, W, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, W, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, W, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, W, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
        probs = F.softmax(scores, dim=-1)
        probs = self.attn_drop(probs)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, W, D)
        x = x + self.resid_drop(self.out_proj(ctx))

        h2 = self.norm2(x)
        x = x + self.resid_drop(self.ff2(self.ff_drop(F.gelu(self.ff1(h2)))))
        return x


# ============================================================================ v6 building blocks
class RMSNorm(nn.Module):
    """ONNX-safe RMSNorm: x * rsqrt(mean(x^2) + eps) * weight (Pow / ReduceMean / Sqrt / Reciprocal / Mul), fp32 math."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def _build_multiscale_rope_cache(max_len: int, rot_dim: int, n_heads: int, base_local: float,
                                 base_global: float) -> tuple[torch.Tensor, torch.Tensor]:
    """[n_heads, max_len, rot_dim // 2] cos/sin: heads 0..H/2-1 use the local base, the rest the global base."""
    cs, ss = [], []
    for h in range(n_heads):
        c, s_ = _build_rope_cache(max_len, rot_dim, base_local if h < n_heads // 2 else base_global)
        cs.append(c)
        ss.append(s_)
    return torch.stack(cs, dim=0), torch.stack(ss, dim=0)


def _apply_rope_heads(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, 2, L, S], cos/sin: [H, L, S//2] (per-head RoPE base)."""
    x1, x2 = x.chunk(2, dim=-1)
    H, L, half = cos.shape
    c = cos.view(1, H, 1, L, half).to(x.dtype)
    s = sin.view(1, H, 1, L, half).to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class DiffRoPETransformerLayer(nn.Module):
    """v6 Pre-RMSNorm block: Differential attention (QK-Norm, per-head multi-scale RoPE, sub-head RMSNorm, sigmoid
    output gate) -> masked depthwise word-conv (k=5) -> SwiGLU FFN. Explicit ONNX-safe ops only.

    Each head (head_dim = d_model / n_heads) is split into two query/key sub-heads of head_dim/2 with a full-width
    value, so the QKV projection keeps the standard MHA parameter count. Differential Transformer
    (Ye et al. 2024): ctx = (softmax(q1 k1^T) - lam * softmax(q2 k2^T)) v,
    lam = exp(lq1 . lk1) - exp(lq2 . lk2) + lam_init, lam_init = 0.8 - 0.6 exp(-0.3 layer_idx)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, layer_idx: int, conv_kernel: int = 5):
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) % 4 == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.sub_dim = self.head_dim // 2
        self.scale = 1.0 / math.sqrt(self.sub_dim)
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)

        self.attn_norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_norm = RMSNorm(self.sub_dim)
        self.k_norm = RMSNorm(self.sub_dim)
        self.lambda_q1 = nn.Parameter(torch.randn(self.sub_dim) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(self.sub_dim) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(self.sub_dim) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(self.sub_dim) * 0.1)
        self.subln_norm = RMSNorm(self.head_dim)
        self.attn_gate = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        # Conformer-style masked depthwise conv over neighbouring words (lightweight: no pointwise matmul),
        # zero-initialised per-channel residual scale -> the block starts as an identity on this branch.
        self.conv_norm = RMSNorm(d_model)
        self.conv_dw = nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=d_model)
        self.conv_alpha = nn.Parameter(torch.zeros(d_model))

        self.ffn_norm = RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.ff_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,          # [B, W, D]
        cos: torch.Tensor,        # [H, W, sub_dim//2]
        sin: torch.Tensor,        # [H, W, sub_dim//2]
        attn_bias: torch.Tensor,  # [B, 1, W, W] additive mask (0 or -1e4)
        conv_mask: torch.Tensor,  # [B, W, 1] float (1 = real word)
        isolated_words: bool = False,
    ) -> torch.Tensor:
        B, W, D = x.shape
        H, S = self.n_heads, self.sub_dim

        # --- Differential attention
        h = self.attn_norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, W, H, 2, S).permute(0, 2, 3, 1, 4)          # [B, H, 2, W, S]
        k = k.view(B, W, H, 2, S).permute(0, 2, 3, 1, 4)
        v = v.view(B, W, H, self.head_dim).transpose(1, 2)         # [B, H, W, Dh]
        q = _apply_rope_heads(self.q_norm(q), cos, sin)
        k = _apply_rope_heads(self.k_norm(k), cos, sin)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias.unsqueeze(2)   # [B, H, 2, W, W]
        probs = self.attn_drop(F.softmax(scores, dim=-1))
        lam = (torch.exp((self.lambda_q1 * self.lambda_k1).sum()) - torch.exp((self.lambda_q2 * self.lambda_k2).sum())
               + self.lambda_init).to(probs.dtype)
        attn = probs[:, :, 0] - lam * probs[:, :, 1]               # [B, H, W, W]
        ctx = torch.matmul(attn, v)                                # [B, H, W, Dh]
        ctx = self.subln_norm(ctx) * (1.0 - self.lambda_init)
        ctx = ctx.transpose(1, 2).reshape(B, W, D)
        ctx = ctx * torch.sigmoid(self.attn_gate(h))
        x = x + self.resid_drop(self.out_proj(ctx))

        # --- Masked depthwise word-conv (padding never leaks; isolated words only see their own centre tap)
        hc = self.conv_norm(x) * conv_mask
        if isolated_words:
            hc = self.conv_dw(hc.reshape(B * W, D, 1)).reshape(B, W, D)
        else:
            hc = self.conv_dw(hc.transpose(1, 2)).transpose(1, 2)
        hc = F.silu(hc) * conv_mask
        x = x + self.resid_drop(hc * self.conv_alpha)

        # --- SwiGLU FFN
        a, g = self.w_gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
        x = x + self.resid_drop(self.w_down(self.ff_drop(a * F.silu(g))))
        return x


class MorphAuxHead(nn.Module):
    """Part 2: Train-time-only UD morphology auxiliary heads (0 ms at inference)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.heads = nn.ModuleDict({k: nn.Linear(d_model, len(MORPH_SPECS[k])) for k in MORPH_KEYS})

    def forward(self, h_word: torch.Tensor) -> dict[str, torch.Tensor]:
        return {k: head(h_word) for k, head in self.heads.items()}


class StressHead(nn.Module):
    """Part 3: FiLM context injection back into chars -> primary vowel logits + NO_STRESS + secondary."""

    def __init__(self, cfg: StressorConfig):
        super().__init__()
        self.film = nn.Linear(cfg.d_model, cfg.d_char * 2)
        self.char_norm = nn.LayerNorm(cfg.d_char)
        self.blocks = nn.ModuleList(
            [MultiScaleDWConvBlock(cfg.d_char, cfg.dropout, (3, 5)) for _ in range(cfg.stress_conv_layers)]
        )
        self.out_norm = nn.LayerNorm(cfg.d_char)
        self.primary_proj = nn.Linear(cfg.d_char, 1)
        self.secondary_proj = nn.Linear(cfg.d_char, 1)
        self.no_stress_proj = nn.Linear(cfg.d_model, 1)
        self.multi_scale = cfg.arch_version == "v6"
        if self.multi_scale:
            # v6: per-channel gate between top-layer semantics (h_word) and mid-layer syntax (h_mid)
            self.fuse_gate = nn.Linear(cfg.d_model * 2, cfg.d_model)
            self.mid_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.proto_buckets = int(cfg.proto_buckets)
        if self.proto_buckets > 0:
            # v7_proto: modules are created only when enabled, so proto_buckets=0 keeps the parameter set and the
            # RNG stream of model construction identical to v3..v7
            self.d_proto = int(cfg.d_proto)
            self.proto_emb = nn.Embedding(self.proto_buckets, self.d_proto)
            nn.init.normal_(self.proto_emb.weight, std=0.02)
            self.proto_proj = nn.Linear(cfg.d_model, self.d_proto, bias=False)
            self.proto_log_scale = nn.Parameter(torch.tensor(math.log(2.0)))

    def proto_slots(self, word_hash_ids: torch.Tensor, C: int) -> torch.Tensor:
        """[B, W, C] int64 slot = (hash * 31 + c) mod proto_buckets, written with Mul/Add/Div/Sub only (no Mod /
        Bitwise ops in the ONNX graph). raw >= 0, so trunc == floor; "trunc" exports to a plain integer Div ("floor"
        makes the TorchScript exporter emit a Mod-based sign correction, which the WASM build must not see)."""
        c_idx = torch.arange(C, device=word_hash_ids.device, dtype=torch.int64)
        raw = word_hash_ids.unsqueeze(-1).to(torch.int64) * 31 + c_idx                     # [B, W, C]
        return raw - torch.div(raw, self.proto_buckets, rounding_mode="trunc") * self.proto_buckets

    def proto_scores(self, h_word: torch.Tensor, word_hash_ids: torch.Tensor, C: int) -> torch.Tensor:
        """[B, W, C] prototype logits: cos-like score between the projected contextual word vector and a soft-L2
        normalised prototype of the (word hash, char position) slot. Zero where word_hash_ids == 0."""
        slot = self.proto_slots(word_hash_ids, C)
        has_hash = (word_hash_ids > 0).unsqueeze(-1)                                        # [B, W, 1]
        q = F.normalize(self.proto_proj(h_word), dim=-1)                                    # [B, W, d_proto]
        p = self.proto_emb(slot)                                                            # [B, W, C, d_proto]
        p_soft = p / torch.sqrt((p * p).sum(dim=-1, keepdim=True) + 1.0)   # unseen ~0, trained -> norm ~1
        scale = self.proto_log_scale.clamp(-2.0, 2.5).exp().to(p_soft.dtype)
        return (q.unsqueeze(2).to(p_soft.dtype) * p_soft).sum(dim=-1) * has_hash.to(p_soft.dtype) * scale

    def forward(
        self,
        char_feats: torch.Tensor,   # [B, W, C, d_char]
        h_word: torch.Tensor,       # [B, W, d_model]
        char_mask: torch.Tensor,    # [B, W, C] bool
        vowel_mask: torch.Tensor,   # [B, W, C] bool
        h_mid: torch.Tensor | None = None,  # [B, W, d_model] (v6 only)
        word_hash_ids: torch.Tensor | None = None,  # [B, W] (v7_proto only)
        isolated_words: bool = False,
        extra_v_logits: torch.Tensor | None = None,  # [B, W, C] (v8_gated: gated resolver delta, added pre-mask)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, W, C, Dc = char_feats.shape
        if self.multi_scale:
            assert h_mid is not None, "v6 StressHead needs h_mid"
            g = torch.sigmoid(self.fuse_gate(torch.cat([h_word, h_mid], dim=-1)))
            h_word = g * h_word + (1.0 - g) * self.mid_proj(h_mid)
        gamma, beta = self.film(h_word).chunk(2, dim=-1)  # [B, W, Dc]
        x = self.char_norm(char_feats) * (1.0 + gamma.unsqueeze(2)) + beta.unsqueeze(2)
        x_flat = x.reshape(B * W, C, Dc)
        m_flat = char_mask.reshape(B * W, C)
        for blk in self.blocks:
            x_flat = blk(x_flat, m_flat)
        x = self.out_norm(x_flat).view(B, W, C, Dc)

        v_logits = self.primary_proj(x).squeeze(-1)  # [B, W, C]
        if self.proto_buckets > 0 and word_hash_ids is not None and not isolated_words:
            # contextual sentences only: prototypes must learn sense centroids, not a context-free shortcut
            v_logits = v_logits + self.proto_scores(h_word, word_hash_ids, C).to(v_logits.dtype)
        if extra_v_logits is not None:
            v_logits = v_logits + extra_v_logits.to(v_logits.dtype)
        v_logits = v_logits.masked_fill(~vowel_mask, -1e4)
        no_stress = self.no_stress_proj(h_word)      # [B, W, 1]
        stress_logits = torch.cat([v_logits, no_stress], dim=-1)  # [B, W, C + 1]

        sec_logits = self.secondary_proj(x).squeeze(-1)  # [B, W, C]
        return stress_logits, sec_logits


class HomographResolver(nn.Module):
    """v8_gated Stage 2: dedicated homograph disambiguator -> per-char primary-logit delta [B, W, C].

    in_proj([h_word, h_mid]) -> resolver_layers x DiffRoPE (own multi-scale RoPE cache) -> out_norm = h_res;
    delta_char = FiLM(h_res) over the char features -> delta_primary_proj (zero-initialised: delta == 0 at step 0);
    plus a homograph-only (word hash, char pos) prototype score (resolver_proto_buckets x resolver_proto_dim,
    N(0, 0.005) init, soft-L2 -> ~0 for unseen slots; slot index via Mul/Add/Div(trunc)/Sub, no Mod/Bitwise)."""

    def __init__(self, cfg: StressorConfig):
        super().__init__()
        c = cfg
        self.max_seq_words = c.max_seq_words
        self.n_heads = c.resolver_heads
        self.rot_dim = (c.resolver_dim // c.resolver_heads) // 2
        self.rope_base_local = c.rope_base_local
        self.rope_base_global = c.rope_base_global
        self.in_proj = nn.Linear(c.d_model * 2, c.resolver_dim)
        self.in_norm = nn.LayerNorm(c.resolver_dim)
        self.layers = nn.ModuleList(
            [DiffRoPETransformerLayer(c.resolver_dim, c.resolver_heads, c.resolver_ff, c.dropout, i, c.local_conv_kernel)
             for i in range(c.resolver_layers)]
        )
        self.out_norm = nn.LayerNorm(c.resolver_dim)
        # char-level contextual delta head (zero-initialised output projection)
        self.delta_film = nn.Linear(c.resolver_dim, c.d_char * 2)
        self.delta_char_norm = nn.LayerNorm(c.d_char)
        self.delta_primary_proj = nn.Linear(c.d_char, 1)
        nn.init.zeros_(self.delta_primary_proj.weight)
        nn.init.zeros_(self.delta_primary_proj.bias)
        # homograph-only context prototypes
        self.proto_buckets = int(c.resolver_proto_buckets)
        self.d_proto = int(c.resolver_proto_dim)
        self.proto_emb = nn.Embedding(self.proto_buckets, self.d_proto)
        nn.init.normal_(self.proto_emb.weight, std=0.005)
        self.proto_proj = nn.Linear(c.resolver_dim, self.d_proto, bias=False)
        self.proto_log_scale = nn.Parameter(torch.tensor(math.log(2.0)))
        cos, sin = self._build_rope(c.max_seq_words)
        self.register_buffer("resolver_rope_cos", cos, persistent=False)
        self.register_buffer("resolver_rope_sin", sin, persistent=False)

    def _build_rope(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        return _build_multiscale_rope_cache(seq_len, self.rot_dim, self.n_heads, self.rope_base_local,
                                            self.rope_base_global)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self.resolver_rope_cos.shape[1]:
            return self.resolver_rope_cos[:, :seq_len], self.resolver_rope_sin[:, :seq_len]
        cos, sin = self._build_rope(seq_len)
        return cos.to(device), sin.to(device)

    def proto_slots(self, word_hash_ids: torch.Tensor, C: int) -> torch.Tensor:
        """[B, W, C] int64 slot = (hash * 31 + c) mod proto_buckets via Mul/Add/Div(trunc)/Sub (raw >= 0)."""
        c_idx = torch.arange(C, device=word_hash_ids.device, dtype=torch.int64)
        raw = word_hash_ids.unsqueeze(-1).to(torch.int64) * 31 + c_idx
        return raw - torch.div(raw, self.proto_buckets, rounding_mode="trunc") * self.proto_buckets

    def proto_scores(self, h_res: torch.Tensor, word_hash_ids: torch.Tensor, C: int) -> torch.Tensor:
        slot = self.proto_slots(word_hash_ids, C)
        has_hash = (word_hash_ids > 0).unsqueeze(-1)
        q = F.normalize(self.proto_proj(h_res), dim=-1)
        p = self.proto_emb(slot)
        p_soft = p / torch.sqrt((p * p).sum(dim=-1, keepdim=True) + 1.0)
        scale = self.proto_log_scale.clamp(-2.0, 2.5).exp().to(p_soft.dtype)
        return (q.unsqueeze(2).to(p_soft.dtype) * p_soft).sum(dim=-1) * has_hash.to(p_soft.dtype) * scale

    def forward(
        self,
        h_word: torch.Tensor,         # [B, W, d_model]
        h_mid: torch.Tensor,          # [B, W, d_model]
        char_feats: torch.Tensor,     # [B, W, C, d_char]
        word_mask: torch.Tensor,      # [B, W] bool
        attn_bias: torch.Tensor,      # [B, 1, W, W]
        word_hash_ids: torch.Tensor,  # [B, W] prototype key
    ) -> torch.Tensor:
        B, W, C, _ = char_feats.shape
        x = self.in_norm(self.in_proj(torch.cat([h_word, h_mid], dim=-1)))
        conv_mask = word_mask.unsqueeze(-1).to(x.dtype)
        x = x * conv_mask
        cos, sin = self._get_rope(W, x.device)
        for layer in self.layers:
            x = layer(x, cos, sin, attn_bias, conv_mask, isolated_words=False)
        h_res = self.out_norm(x)
        dg, db = self.delta_film(h_res).chunk(2, dim=-1)
        rx = F.gelu(self.delta_char_norm(char_feats) * (1.0 + dg.unsqueeze(2)) + db.unsqueeze(2))
        delta_char = self.delta_primary_proj(rx).squeeze(-1)                       # [B, W, C]
        return delta_char + self.proto_scores(h_res, word_hash_ids, C).to(delta_char.dtype)


class UkrainianStressor(nn.Module):
    """Complete pure-neural non-autoregressive Ukrainian word-stress model."""

    def __init__(self, cfg: StressorConfig | None = None):
        super().__init__()
        self.cfg = cfg or StressorConfig()
        c = self.cfg

        self.char_encoder = CharWordEncoder(c)
        self.hash_embedder = HashNgramEmbedder(c)
        self.word_fuse = nn.Sequential(
            nn.Linear(c.d_word_char + 2 * c.d_hash, c.d_model),
            nn.LayerNorm(c.d_model),
            nn.GELU(),
            nn.Dropout(c.dropout),
        )
        if c.arch_version not in ("v3", "v6"):
            raise ValueError(f"unknown arch_version {c.arch_version!r} (expected 'v3' or 'v6')")
        self.is_v6 = c.arch_version == "v6"
        if self.is_v6:
            self.transformer = nn.ModuleList(
                [DiffRoPETransformerLayer(c.d_model, c.n_heads, c.d_ff, c.dropout, i, c.local_conv_kernel)
                 for i in range(c.n_layers)]
            )
            self.mid_layer_idx = c.n_layers // 2 - 1
            self.mid_word_norm = nn.LayerNorm(c.d_model)
        else:
            self.transformer = nn.ModuleList(
                [RoPETransformerLayer(c.d_model, c.n_heads, c.d_ff, c.dropout) for _ in range(c.n_layers)]
            )
        self.n_loops = max(1, int(getattr(c, "n_loops", 1)))
        if self.n_loops > 1:
            self.loop_embed = nn.Parameter(torch.zeros(self.n_loops, 1, 1, c.d_model))
            self.loop_in_gate = nn.Linear(c.d_model * 2, c.d_model)
            nn.init.zeros_(self.loop_in_gate.weight)
            nn.init.constant_(self.loop_in_gate.bias, -2.0)
        self.final_word_norm = nn.LayerNorm(c.d_model)
        self.morph_head = MorphAuxHead(c.d_model)
        self.stress_head = StressHead(c)

        cos, sin = self._build_rope(c.max_seq_words)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.gated_resolver = bool(c.gated_resolver)
        if self.gated_resolver:
            # v8_gated: created last and only when enabled, so the base parameter set and its init RNG stream are
            # identical to v6/v7 (gated_resolver=False changes nothing)
            if not self.is_v6:
                raise ValueError("gated_resolver needs arch_version='v6' (uses h_mid)")
            ambig_in = c.d_word_char + 2 * c.d_hash + c.d_model
            self.ambig_head = nn.Sequential(
                nn.LayerNorm(ambig_in),
                nn.Linear(ambig_in, c.resolver_gate_hidden),
                nn.GELU(),
                nn.Dropout(c.dropout),
                nn.Linear(c.resolver_gate_hidden, 1),
            )
            nn.init.constant_(self.ambig_head[-1].bias, -2.0)
            self.homograph_resolver = HomographResolver(c)

    def _build_rope(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        if c.arch_version == "v6":
            return _build_multiscale_rope_cache(seq_len, (c.d_model // c.n_heads) // 2, c.n_heads,
                                                c.rope_base_local, c.rope_base_global)
        return _build_rope_cache(seq_len, c.d_model // c.n_heads)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_v6:
            if seq_len <= self.rope_cos.shape[1]:
                return self.rope_cos[:, :seq_len], self.rope_sin[:, :seq_len]
        elif seq_len <= self.rope_cos.shape[0]:
            return self.rope_cos[:seq_len], self.rope_sin[:seq_len]
        cos, sin = self._build_rope(seq_len)
        return cos.to(device), sin.to(device)

    def forward(
        self,
        char_ids: torch.Tensor,        # [B, W, C]
        char_mask: torch.Tensor,       # [B, W, C] bool
        vowel_mask: torch.Tensor,      # [B, W, C] bool
        upper_mask: torch.Tensor,      # [B, W, C] bool
        word_mask: torch.Tensor,       # [B, W] bool
        uk_word_mask: torch.Tensor,    # [B, W] bool
        word_hash_ids: torch.Tensor,                  # [B, W]
        ngram_ids: torch.Tensor,                      # [B, W, G]
        isolated_words: bool = False,
        return_morph: bool = False,
        is_homograph_mask: torch.Tensor | None = None, # [B, W] bool (train-time only)
        return_ctx: bool = False,
        word_input_mask: torch.Tensor | None = None,   # [B, W] bool (train-time only, v4 Stage 1)
        mask_vector: torch.Tensor | None = None,       # [d_model] (train-time only, owned by the caller)
        proto_word_hash_ids: torch.Tensor | None = None,  # [B, W] (train-time only: word_hash_ids with light dropout)
        resolver_gate_override: torch.Tensor | None = None,  # [B, W] (v8_gated, train-time only: oracle gate)
        return_loop1_logits: bool = False,  # v16: deep supervision auxiliary stress logits from Loop 1 (h_mid)
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """return_ctx adds out["word_ctx"] [B, W, d_model] (contextual word vectors after Part 1B) and, for v6,
        out["word_ctx_mid"] [B, W, d_model] (layer n_layers//2, mid_word_norm-ed).
        word_input_mask/mask_vector replace the fused word inputs of the masked words with the caller's
        learned [MASK] vector (masked distillation). With the defaults nothing changes: the inference
        and ONNX graph are identical and no parameter is added to the model.
        proto_word_hash_ids (v7_proto, train only) replaces word_hash_ids as the prototype-slot key; inference and
        ONNX export leave it None and the head reads word_hash_ids (same 8 inputs).
        v8_gated (cfg.gated_resolver, contextual batches only): out["ambig_logit"] [B, W]; the resolver delta is
        added to the primary vowel logits times sigmoid(ambig_logit), or times resolver_gate_override when given
        (train-time oracle gate; inference / ONNX leave it None). proto_word_hash_ids also keys its prototypes."""
        B, W, C = char_ids.shape
        N = B * W

        char_feats_flat, word_char_vec_flat = self.char_encoder(
            char_ids.reshape(N, C),
            char_mask.reshape(N, C),
            vowel_mask.reshape(N, C),
            upper_mask.reshape(N, C),
            uk_word_mask.reshape(N),
        )
        char_feats = char_feats_flat.view(B, W, C, self.cfg.d_char)
        word_char_vec = word_char_vec_flat.view(B, W, self.cfg.d_word_char)

        hash_vec = self.hash_embedder(word_hash_ids, ngram_ids, is_homograph_mask=is_homograph_mask)
        h = self.word_fuse(torch.cat([word_char_vec, hash_vec], dim=-1))
        if word_input_mask is not None and mask_vector is not None:
            h = torch.where(word_input_mask.unsqueeze(-1), mask_vector.to(h.dtype).view(1, 1, -1).expand_as(h), h)
        h = h * word_mask.unsqueeze(-1).to(h.dtype)

        # Build additive attention bias [B, 1, W, W] using Range+Equal (ONNX-universal, avoids EyeLike(bool))
        idx = torch.arange(W, device=h.device)
        eye = (idx.unsqueeze(0) == idx.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
        if isolated_words:
            attn_bias = torch.where(eye, torch.zeros(1, device=h.device, dtype=h.dtype), torch.full((1,), -1e4, device=h.device, dtype=h.dtype))
            attn_bias = attn_bias.expand(B, 1, W, W)
        else:
            key_ok = word_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, W]
            # Keep diagonal unmasked so padded rows never produce NaN softmax
            allow = key_ok | eye
            attn_bias = torch.where(allow, torch.zeros(1, device=h.device, dtype=h.dtype), torch.full((1,), -1e4, device=h.device, dtype=h.dtype))

        cos, sin = self._get_rope(W, h.device)
        h_mid = None
        if self.is_v6:
            conv_mask = word_mask.unsqueeze(-1).to(h.dtype)
            if self.n_loops == 1:
                for i, layer in enumerate(self.transformer):
                    h = layer(h, cos, sin, attn_bias, conv_mask, isolated_words=isolated_words)
                    if i == self.mid_layer_idx:
                        h_mid = self.mid_word_norm(h)
            else:
                h0 = h
                for lp in range(self.n_loops):
                    if lp > 0:
                        g_in = torch.sigmoid(self.loop_in_gate(torch.cat([h, h0], dim=-1)))
                        h = (h + g_in * h0) * conv_mask
                    h = (h + self.loop_embed[lp].to(h.dtype)) * conv_mask
                    for layer in self.transformer:
                        h = layer(h, cos, sin, attn_bias, conv_mask, isolated_words=isolated_words)
                    if lp == 0:
                        h_mid = self.mid_word_norm(h)
        else:
            for layer in self.transformer:
                h = layer(h, cos, sin, attn_bias)
        h_word = self.final_word_norm(h)

        extra_v_logits = None
        ambig_logit = None
        if self.gated_resolver and not isolated_words:
            assert h_mid is not None
            # ambig_head reads an undropped hash vector while training: the homograph hash dropout (0.92 vs 0.25,
            # label-dependent rescale) would otherwise leak the label to the detector. In eval hash_vec is clean.
            hv = (self.hash_embedder(word_hash_ids, ngram_ids, clean=True) if self.hash_embedder.training
                  else hash_vec)
            ambig_logit = self.ambig_head(torch.cat([word_char_vec, hv.to(word_char_vec.dtype),
                                                     h_mid.to(word_char_vec.dtype)], dim=-1)).squeeze(-1)
            res_delta = self.homograph_resolver(
                h_word, h_mid, char_feats, word_mask, attn_bias,
                proto_word_hash_ids if proto_word_hash_ids is not None else word_hash_ids,
            )
            if resolver_gate_override is not None:
                eff_gate = resolver_gate_override.to(res_delta.dtype).unsqueeze(-1)
            else:
                eff_gate = torch.sigmoid(ambig_logit).unsqueeze(-1).to(res_delta.dtype)
            extra_v_logits = eff_gate * res_delta

        stress_logits, secondary_logits = self.stress_head(
            char_feats, h_word, char_mask, vowel_mask, h_mid=h_mid,
            word_hash_ids=(proto_word_hash_ids if proto_word_hash_ids is not None else word_hash_ids),
            isolated_words=isolated_words,
            extra_v_logits=extra_v_logits,
        )
        out: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            "stress_logits": stress_logits,
            "secondary_logits": secondary_logits,
        }
        if ambig_logit is not None:
            out["ambig_logit"] = ambig_logit
        if return_morph:
            out["morph_logits"] = self.morph_head(h_word)
        if return_ctx:
            out["word_ctx"] = h_word
            if h_mid is not None:
                out["word_ctx_mid"] = h_mid
        if return_loop1_logits and self.n_loops > 1 and h_mid is not None:
            loop1_logits, _ = self.stress_head(
                char_feats, h_mid, char_mask, vowel_mask, h_mid=h_mid,
                word_hash_ids=(proto_word_hash_ids if proto_word_hash_ids is not None else word_hash_ids),
                isolated_words=isolated_words,
                extra_v_logits=None,
            )
            out["loop1_stress_logits"] = loop1_logits
        return out

    def count_parameters(self) -> dict[str, int]:
        def _n(m: nn.Module) -> int:
            return sum(p.numel() for p in m.parameters())

        part1_char = _n(self.char_encoder)
        part1_hash = _n(self.hash_embedder)
        part1_ctx = _n(self.word_fuse) + _n(self.transformer) + _n(self.final_word_norm)
        if self.is_v6:
            part1_ctx += _n(self.mid_word_norm)
        part2_morph = _n(self.morph_head)
        part3_stress = _n(self.stress_head)
        total = _n(self)
        proto_lookup = self.stress_head.proto_emb.weight.numel() if self.stress_head.proto_buckets > 0 else 0
        v8_ambig = _n(self.ambig_head) if self.gated_resolver else 0
        v8_res = _n(self.homograph_resolver) if self.gated_resolver else 0
        v8_lookup = self.homograph_resolver.proto_emb.weight.numel() if self.gated_resolver else 0
        out = {
            "part1_char": part1_char,
            "part1_hash_lookup": part1_hash,
            "part1_context_transformer": part1_ctx,
            "part2_morph_train_only": part2_morph,
            "part3_stress_head": part3_stress,
            "inference_compute_params": (part1_char + part1_ctx + part3_stress - proto_lookup
                                         + v8_ambig + v8_res - v8_lookup),
            "inference_total_params": total - part2_morph,
            "total_params": total,
        }
        if proto_lookup:
            out["part3_proto_lookup"] = proto_lookup   # included in part3_stress_head; a lookup, not compute
        if self.gated_resolver:
            out["v8_ambig_head"] = v8_ambig
            out["v8_homograph_resolver"] = v8_res       # includes v8_resolver_proto_lookup
            out["v8_resolver_proto_lookup"] = v8_lookup
        return out


def marginal_nll_loss(
    stress_logits: torch.Tensor,    # [B, W, C + 1]
    target_alt_mask: torch.Tensor,  # [B, W, C + 1] bool (True on every valid normative idx)
    word_weights: torch.Tensor,     # [B, W] float (>= 0; 0 for masked/pad/non-word)
) -> torch.Tensor:
    """Exact marginal NLL (-logsumexp over normative stress_alts), AMP-safe in fp32."""
    logits = stress_logits.float()
    weights = word_weights.float()
    active = (weights > 0.0) & target_alt_mask.any(dim=-1)
    if not active.any():
        return logits.sum() * 0.0

    # Ensure inactive positions have at least one True target so logsumexp never sees all -inf
    safe_mask = target_alt_mask.clone()
    safe_mask[..., -1] = safe_mask[..., -1] | (~active)

    log_z = torch.logsumexp(logits, dim=-1)
    target_logits = logits.masked_fill(~safe_mask, -1e9)
    log_num = torch.logsumexp(target_logits, dim=-1)
    nll = (log_z - log_num).clamp_min(0.0)
    nll = torch.where(active, nll, torch.zeros_like(nll))
    denom = weights.masked_fill(~active, 0.0).sum().clamp_min(1.0)
    return (nll * weights).sum() / denom


def compute_stressor_losses(
    outputs: dict,
    batch: dict[str, torch.Tensor],
    morph_weight: float = 0.3,
    secondary_weight: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Compute primary marginal_nll + optional secondary BCE + train-only morphology CE."""
    stress_loss = marginal_nll_loss(
        outputs["stress_logits"],
        batch["target_alt_mask"],
        batch["word_weights"],
    )

    # Optional secondary stress BCE over vowels of supervised multi-syllable words
    sec_logits = outputs["secondary_logits"].float()
    sec_targets = batch["secondary_targets"].float()
    sec_mask = batch["vowel_mask"] & (batch["word_weights"] > 0.0).unsqueeze(-1)
    if sec_mask.any() and secondary_weight > 0.0:
        sec_bce = F.binary_cross_entropy_with_logits(sec_logits, sec_targets, reduction="none")
        sec_loss = (sec_bce * sec_mask.float()).sum() / sec_mask.float().sum().clamp_min(1.0)
    else:
        sec_loss = stress_loss.new_zeros(())

    morph_loss = stress_loss.new_zeros(())
    if "morph_logits" in outputs and "morph_targets" in batch and morph_weight > 0.0:
        m_losses = []
        morph_targets = batch["morph_targets"]  # [B, W, 7]
        for idx, k in enumerate(MORPH_KEYS):
            t = morph_targets[..., idx].reshape(-1)
            if (t != MORPH_IGNORE_INDEX).any():
                l = outputs["morph_logits"][k].float().reshape(-1, len(MORPH_SPECS[k]))
                m_losses.append(F.cross_entropy(l, t, ignore_index=MORPH_IGNORE_INDEX))
        if m_losses:
            morph_loss = torch.stack(m_losses).mean()

    total = stress_loss + secondary_weight * sec_loss + morph_weight * morph_loss
    return {
        "loss": total,
        "stress_loss": stress_loss,
        "secondary_loss": sec_loss,
        "morph_loss": morph_loss,
    }


# v4 briefs call the model `StressorModel`; same class, same weights.
StressorModel = UkrainianStressor
