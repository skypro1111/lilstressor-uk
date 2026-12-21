"""stressor v4 train-time helpers (V4_PIPELINE_BRIEF Part B). NOTHING here is exported to ONNX.

- offset-based subword -> word pooling (teacher hidden states -> one vector per stressor word token)
- teacher feature extraction (mean of the last 4 layer-normed hidden layers) for Stage 1
- Stage 1: random 15 % word masking, the learned [MASK] vector + projector MLP (DistillHead), distill loss
- Stage 2: StressTeacher = HF encoder + word pooling + tiny char-vowel head -> per-vowel logits [B, W, C+1]
- soft-label (de)serialisation and the Stage 3 KL / semantic-anchor losses
"""
from __future__ import annotations

import json
import math
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocab import MAX_WORD_CHARS, VOCAB_SIZE, TokenSpan

NEG = -1e4  # the stressor masks non-vowel columns with -1e4


# ----------------------------------------------------------------------------- subword -> word pooling
def word_subword_groups(offsets: Sequence[tuple[int, int]], word_spans: Sequence[tuple[int, int] | None]) -> list[list[int]]:
    """For each word span (char start, end) the indices of the subword tokens whose char span overlaps it.

    offsets: tokenizer offset_mapping for one sequence (special tokens have (0, 0) and are skipped; an
    empty-width token never overlaps). word_spans: None for positions that need no teacher vector.
    SentencePiece offsets may include a leading space/punctuation glued to the piece; overlap (not
    containment) keeps such pieces attached to their word, while a piece that covers two words (rare,
    e.g. "м'я" + "со" splits) is shared by both.
    """
    groups: list[list[int]] = []
    for span in word_spans:
        if span is None:
            groups.append([])
            continue
        ws, we = span
        g = [t for t, (s, e) in enumerate(offsets) if e > s and s < we and e > ws]
        groups.append(g)
    return groups


def pool_words(hidden: torch.Tensor, groups: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """hidden [T, D] -> (vectors [W, D], valid [W] bool): mean of each word's subword vectors."""
    W, D = len(groups), hidden.shape[-1]
    out = hidden.new_zeros((W, D))
    valid = torch.zeros(W, dtype=torch.bool, device=hidden.device)
    for i, g in enumerate(groups):
        if g:
            out[i] = hidden[g].mean(dim=0)
            valid[i] = True
    return out, valid


def pool_words_batched(hidden: torch.Tensor, groups_b: list[list[list[int]]], W: int) -> tuple[torch.Tensor, torch.Tensor]:
    """hidden [B, T, D] -> ([B, W, D], valid [B, W]) with a single scatter (fast on GPU)."""
    B, T, D = hidden.shape
    dev = hidden.device
    bi, wi, ti = [], [], []
    for b, groups in enumerate(groups_b):
        for w, g in enumerate(groups[:W]):
            for t in g:
                bi.append(b)
                wi.append(w)
                ti.append(t)
    out = hidden.new_zeros((B, W, D))
    cnt = hidden.new_zeros((B, W, 1))
    if bi:
        bi_t = torch.tensor(bi, device=dev)
        wi_t = torch.tensor(wi, device=dev)
        ti_t = torch.tensor(ti, device=dev)
        flat = (bi_t * W + wi_t)
        out.view(B * W, D).index_add_(0, flat, hidden[bi_t, ti_t])
        cnt.view(B * W, 1).index_add_(0, flat, torch.ones((len(bi), 1), device=dev, dtype=hidden.dtype))
    valid = cnt.squeeze(-1) > 0
    return out / cnt.clamp_min(1.0), valid


def token_word_spans(tokens: Sequence[TokenSpan]) -> list[tuple[int, int] | None]:
    """Teacher targets only for Ukrainian word tokens (uk_word_mask == True)."""
    return [(t.start, t.end) if t.is_uk_word else None for t in tokens]


def last_k_layer_mean(hidden_states: Sequence[torch.Tensor], k: int = 4) -> torch.Tensor:
    """Mean of the last k hidden layers, each layer-normed (no affine) first: [B, T, D] in float32."""
    hs = [F.layer_norm(h.float(), h.shape[-1:]) for h in hidden_states[-k:]]
    return torch.stack(hs, dim=0).mean(dim=0)


class TeacherEncoder:
    """Frozen HF encoder producing per-word targets aligned to stressor tokens (Stage 1)."""

    def __init__(self, name: str, device: torch.device | str = "cpu", dtype: torch.dtype = torch.bfloat16,
                 max_length: int = 256, last_k: int = 4):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, use_fast=True)
        self.model = AutoModel.from_pretrained(name, torch_dtype=dtype).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_length = max_length
        self.last_k = last_k
        self.dim = int(self.model.config.hidden_size)

    @torch.inference_mode()
    def word_targets(self, texts: list[str], token_lists: list[list[TokenSpan]], W: int) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.tok(texts, return_offsets_mapping=True, padding=True, truncation=True,
                       max_length=self.max_length, return_tensors="pt")
        offsets = enc.pop("offset_mapping").tolist()
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
            out = self.model(**enc, output_hidden_states=True)
        hid = last_k_layer_mean(out.hidden_states, self.last_k)
        groups = [word_subword_groups(off, token_word_spans(tl)) for off, tl in zip(offsets, token_lists)]
        return pool_words_batched(hid, groups, W)


# ----------------------------------------------------------------------------- Stage 1
def choose_word_mask(uk_word_mask: torch.Tensor, p: float = 0.15, generator: torch.Generator | None = None) -> torch.Tensor:
    """Bernoulli(p) over Ukrainian word tokens only (punctuation / Latin / digits never masked);
    every sentence with >= 2 Ukrainian words gets at least one masked word."""
    r = torch.rand(uk_word_mask.shape, generator=generator, device=uk_word_mask.device)
    m = (r < p) & uk_word_mask
    need = (m.sum(dim=1) == 0) & (uk_word_mask.sum(dim=1) >= 2)
    if need.any():
        score = r.masked_fill(~uk_word_mask, 2.0)
        pick = score.argmin(dim=1)
        rows = torch.nonzero(need).squeeze(1)
        m[rows, pick[rows]] = True
    return m


class DistillHead(nn.Module):
    """Train-only Stage 1 parts: the learned [MASK] input vector and the projector d_model -> 2*d -> d_teacher."""

    def __init__(self, d_model: int, d_teacher: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or 2 * d_model
        self.mask_vector = nn.Parameter(torch.randn(d_model) * 0.02)
        self.proj = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, d_teacher))

    def forward(self, word_ctx: torch.Tensor) -> torch.Tensor:
        return self.proj(word_ctx)


def distill_loss(pred: torch.Tensor, target: torch.Tensor, active: torch.Tensor, masked: torch.Tensor,
                 masked_weight: float = 2.0) -> dict[str, torch.Tensor]:
    """0.5 * (1 - cos) + 0.5 * MSE(LN(pred), LN(target)) per word, weight 2.0 on masked words, 1.0 elsewhere,
    averaged over active words (uk_word_mask & teacher vector valid). float32."""
    pred = pred.float()
    target = target.float()
    cos = F.cosine_similarity(pred, target, dim=-1)                                   # [B, W]
    mse = (F.layer_norm(pred, pred.shape[-1:]) - F.layer_norm(target, target.shape[-1:])).pow(2).mean(-1)
    per = 0.5 * (1.0 - cos) + 0.5 * mse
    w = active.float() * torch.where(masked, torch.full_like(per, masked_weight), torch.ones_like(per))
    denom = w.sum().clamp_min(1.0)
    loss = (per * w).sum() / denom
    am = (active & masked).float()
    return {
        "loss": loss,
        "cos_masked": (cos * am).sum() / am.sum().clamp_min(1.0),
        "cos_all": (cos * active.float()).sum() / active.float().sum().clamp_min(1.0),
    }


# ----------------------------------------------------------------------------- Stage 2 teacher
class VowelStressHead(nn.Module):
    """Word-pooled teacher state [B, W, H] + tiny char-vowel positional encoder -> logits [B, W, C+1]
    (C vowel columns, non-vowels -1e4, last column NO_STRESS) — the same layout as the stressor."""

    def __init__(self, d_teacher: int, d: int = 256, vocab_size: int = VOCAB_SIZE, max_chars: int = MAX_WORD_CHARS):
        super().__init__()
        self.word_proj = nn.Sequential(nn.Linear(d_teacher, d), nn.GELU(), nn.LayerNorm(d))
        self.char_emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.pos_emb = nn.Embedding(max_chars + 1, d)
        self.rpos_emb = nn.Embedding(max_chars + 1, d)
        self.conv = nn.Conv1d(d, d, kernel_size=5, padding=2)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)
        self.no_stress = nn.Linear(d, 1)
        self.max_chars = max_chars

    def forward(self, word_vec: torch.Tensor, char_ids: torch.Tensor, char_mask: torch.Tensor,
                vowel_mask: torch.Tensor) -> torch.Tensor:
        B, W, C = char_ids.shape
        wv = self.word_proj(word_vec.float())                                  # [B, W, d]
        pos = torch.arange(C, device=char_ids.device).clamp_max(self.max_chars)
        lens = char_mask.long().sum(-1, keepdim=True).clamp_min(1)            # [B, W, 1]
        rpos = (lens - 1 - pos.view(1, 1, C)).clamp(0, self.max_chars)
        x = self.char_emb(char_ids) + self.pos_emb(pos).view(1, 1, C, -1) + self.rpos_emb(rpos) + wv.unsqueeze(2)
        x = x * char_mask.unsqueeze(-1).to(x.dtype)
        xf = x.view(B * W, C, -1).transpose(1, 2)
        xf = xf + F.gelu(self.conv(xf))
        x = self.norm(xf.transpose(1, 2)).view(B, W, C, -1)
        v = self.out(x).squeeze(-1).masked_fill(~vowel_mask, NEG)
        return torch.cat([v, self.no_stress(wv)], dim=-1)


class StressTeacher(nn.Module):
    """Fine-tunable HF encoder (e.g. FacebookAI/xlm-roberta-large) + VowelStressHead (Stage 2)."""

    def __init__(self, encoder: nn.Module, d_teacher: int, head_dim: int = 256):
        super().__init__()
        self.encoder = encoder
        self.head = VowelStressHead(d_teacher, head_dim)

    def forward(self, enc: dict, groups_b: list[list[list[int]]], char_ids, char_mask, vowel_mask) -> torch.Tensor:
        out = self.encoder(**enc)
        hid = out.last_hidden_state
        W = char_ids.shape[1]
        wv, _ = pool_words_batched(hid.float(), groups_b, W)
        return self.head(wv, char_ids, char_mask, vowel_mask)


# ----------------------------------------------------------------------------- soft labels
def soft_from_logits(logits_row: torch.Tensor, vowel_cols: Sequence[int], topk: int = 3) -> tuple[list[int], list[float], float]:
    """One word: softmax over its vowel columns only -> (top cols, probs renormalised over them, entropy nats)."""
    cols = list(vowel_cols)
    p = torch.softmax(logits_row[cols].float(), dim=-1)
    ent = float(-(p * p.clamp_min(1e-12).log()).sum())
    k = min(topk, len(cols))
    top = torch.topk(p, k)
    keep = top.values / top.values.sum()
    return [cols[i] for i in top.indices.tolist()], [round(float(x), 5) for x in keep.tolist()], ent


def soft_row(text: str, items: Iterable[dict]) -> str:
    """Serialise one mined sentence: items {"start","end","surface","cols","probs"} -> JSONL line."""
    return json.dumps({"text": text, "soft": list(items)}, ensure_ascii=False)


def parse_soft_row(line: str) -> dict:
    r = json.loads(line)
    for it in r["soft"]:
        assert len(it["cols"]) == len(it["probs"]) and abs(sum(it["probs"]) - 1.0) < 1e-3, it
    return r


def soft_targets_for_tokens(row: dict, tokens: Sequence[TokenSpan], C: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher distribution [W, C+1] + mask [W] for the tokens that carry a soft label (exact span match)."""
    W = len(tokens)
    P = torch.zeros((W, C + 1))
    m = torch.zeros(W, dtype=torch.bool)
    by_span = {(it["start"], it["end"]): it for it in row["soft"]}
    for i, t in enumerate(tokens):
        it = by_span.get((t.start, t.end))
        if it is None:
            continue
        for c, p in zip(it["cols"], it["probs"]):
            if 0 <= c < C:
                P[i, c] = p
        if P[i].sum() > 0:
            P[i] /= P[i].sum()
            m[i] = True
    return P, m


def soft_weights_for_tokens(row: dict, tokens: Sequence[TokenSpan]) -> torch.Tensor:
    """Optional per-token weight [W] from row['soft'][i].get('weight', 1.0)."""
    W = len(tokens)
    wt = torch.ones(W, dtype=torch.float32)
    by_span = {(it["start"], it["end"]): it for it in row["soft"]}
    for i, t in enumerate(tokens):
        it = by_span.get((t.start, t.end))
        if it is not None and "weight" in it:
            wt[i] = float(it["weight"])
    return wt


def kl_soft_loss(stress_logits: torch.Tensor, soft_probs: torch.Tensor, soft_mask: torch.Tensor,
                 vowel_mask: torch.Tensor, temp: float = 2.0,
                 soft_weights: torch.Tensor | None = None,
                 focal_gamma: float = 0.0) -> torch.Tensor:
    """KL(teacher || student) at temperature T over each labelled word's VALID (vowel) columns only,
    float32, scaled by T^2; masked (no teacher label) words contribute nothing.
    When focal_gamma > 0, upweights spans proportional to (1 + detached_kl)^focal_gamma."""
    B, W, C1 = stress_logits.shape
    C = C1 - 1
    logits = stress_logits[..., :C].float()
    valid = vowel_mask[..., :C]
    s = (logits / temp).masked_fill(~valid, -1e9)
    s = s.masked_fill(~valid.any(-1, keepdim=True), 0.0)   # rows without vowels: finite, never used
    logq = torch.log_softmax(s, dim=-1)
    p = soft_probs[..., :C].float()
    if temp != 1.0:
        p = torch.where(p > 0, p.clamp_min(1e-12).pow(1.0 / temp), torch.zeros_like(p))
        p = p / p.sum(-1, keepdim=True).clamp_min(1e-12)
    use = soft_mask & valid.any(-1) & (p.sum(-1) > 0)
    if not use.any():
        return stress_logits.sum() * 0.0
    term = torch.where(p > 0, p * (p.clamp_min(1e-12).log() - logq.clamp_min(-1e4)), torch.zeros_like(p))
    kl = term.sum(-1)
    w = use.float() if soft_weights is None else (use.float() * soft_weights.float().clamp_min(0.0))
    if focal_gamma > 0.0:
        w = w * (1.0 + kl.detach().clamp(min=0.0, max=3.0)).pow(focal_gamma)
    return (kl * w).sum() / w.sum().clamp_min(1e-6) * (temp ** 2)


def semantic_anchor_loss(ctx: torch.Tensor, anchor_ctx: torch.Tensor, uk_word_mask: torch.Tensor) -> torch.Tensor:
    """Mean (1 - cos) between the fine-tuned and the frozen Stage 1 contextual word vectors."""
    cos = F.cosine_similarity(ctx.float(), anchor_ctx.float(), dim=-1)
    m = uk_word_mask.float()
    return ((1.0 - cos) * m).sum() / m.sum().clamp_min(1.0)


def cosine_lr(step: int, total: int, warmup: int, lr: float, min_lr: float) -> float:
    if step < warmup:
        return lr * (step + 1) / max(warmup, 1)
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
