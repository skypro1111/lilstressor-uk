#!/usr/bin/env python3
"""High-throughput GPU trainer for pure-neural UkrainianStressor (~7.28M params).

Optimized for maximum CUDA utilization (85-95%+ on RTX 4090 / L4 / A100):
  - Pre-tokenized binary CSR cache (`--fast-cache`) -> zero Python JSON/hashing in hot loop.
  - Noisy length-bucketed batching (`LengthBucketBatchSampler`) -> 2.5-3x fewer padding FLOPs.
  - Async CUDA stream prefetcher (`CudaPrefetcher`) -> overlaps H2D copies with GPU compute.
  - `torch.compile(..., dynamic=True)` (`--compile`), TF32, bf16 AMP, and fused AdamW.
  - Isolated-word Lexicon Replay (`--lexicon-prob`) + EMA (`--ema 0.999`) + `--resume auto`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lilstressor.data import (  # noqa: E402
    LexiconReplayDataset,
    StressorSentenceDataset,
    align_row_to_tokens,
    collate_stressor_batch,
    load_jsonl,
)
from lilstressor.evaluation import evaluate_rows  # noqa: E402
from lilstressor.fast_data import (  # noqa: E402
    CudaPrefetcher,
    FastLexiconDataset,
    FastSentenceDataset,
    LengthBucketBatchSampler,
    SENSE_MIN_COUNT_DEFAULT,
    build_or_load_lexicon_cache,
    build_or_load_sentence_cache,
    sense_balance_tag,
)
from lilstressor.model import (  # noqa: E402
    StressorConfig,
    UkrainianStressor,
    compute_stressor_losses,
    marginal_nll_loss,
)
from lilstressor.taxonomy import DEFAULT_KIND_WEIGHTS, KIND_TO_ID  # noqa: E402
from lilstressor.v4_distill import kl_soft_loss, semantic_anchor_loss, soft_targets_for_tokens, soft_weights_for_tokens  # noqa: E402
from lilstressor.vocab import CHAR_TO_ID, tokenize_text  # noqa: E402

SENT_END_CHAR_IDS = tuple(CHAR_TO_ID[c] for c in (".", "!", "?") if c in CHAR_TO_ID)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train UkrainianStressor (high-utilization GPU trainer)")
    p.add_argument("--train", required=True, help="Path to train.jsonl or train.jsonl.zst")
    p.add_argument("--val", required=True, help="Path to val.jsonl or val.jsonl.zst")
    p.add_argument("--gold", default="", help="Optional path to gold_homographs.jsonl")
    p.add_argument("--lexicon", default="", help="Optional path to lexicon_train.jsonl(.zst)")
    p.add_argument("--heldout", default="", help="Optional path to heldout_lemmas.json")
    p.add_argument("--out", required=True, help="Output run directory")
    # High-throughput GPU options
    p.add_argument("--fast-cache", action="store_true", help="Use binary CSR cache + length-bucketed batching")
    p.add_argument("--cache-dir", default="data/stressor/cache", help="Directory for persisted CSR .npz caches")
    p.add_argument("--cache-workers", type=int, default=8, help="Parallel CPU workers to build CSR cache")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) on CUDA")
    p.add_argument("--prefetch-factor", type=int, default=6)
    # Training hyperparameters
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lexicon-batch-size", type=int, default=256)
    p.add_argument("--lexicon-words-per-sample", type=int, default=48)
    p.add_argument("--lexicon-prob", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=3.0e-3)
    p.add_argument("--min-lr", type=float, default=2.0e-5)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--morph-weight", type=float, default=0.30)
    p.add_argument("--secondary-weight", type=float, default=0.10)
    p.add_argument("--ema", type=float, default=0.999)
    # Model architecture overrides
    p.add_argument("--arch-version", default="v3", choices=("v3", "v6"),
                   help="v3 = the v3/v4/v5 graph (default); v6 = DiffAttn+QK-Norm+LocalConv+SwiGLU+multi-scale head")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=768)
    p.add_argument("--n-loops", type=int, default=1)
    p.add_argument("--loop1-aux-weight", type=float, default=0.0,
                   help="v16 Deep Supervision weight on Loop-1 stress logits (fixes short-sentence over-smoothing)")
    p.add_argument("--short-crop-prob", type=float, default=0.0,
                   help="v16 probability per single-sentence row to crop attention to a 3-7 word local window around a homograph")
    p.add_argument("--d-char", type=int, default=96)
    p.add_argument("--d-hash", type=int, default=64)
    p.add_argument("--word-buckets", type=int, default=32768)
    p.add_argument("--ngram-buckets", type=int, default=32768)
    p.add_argument("--word-hash-dropout", type=float, default=0.25)
    p.add_argument("--homograph-hash-dropout", type=float, default=0.85)
    p.add_argument("--ghe-aug-prob", type=float, default=0.50, help="Prob of ґ->г orthographic aug on words containing ґ")
    p.add_argument("--dropout", type=float, default=0.10)
    # Runtime
    p.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    p.add_argument("--amp", default="auto", help="auto|bf16|fp16|none")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--val-limit", type=int, default=3000)
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--lexicon-limit", type=int, default=None)
    p.add_argument("--resume", default="auto", help="auto|<path>|none")
    p.add_argument("--seed", type=int, default=42)
    # stressor v4 Stage 3 (all off by default -> identical v3 behaviour)
    p.add_argument("--init-from", default="", help="Stage 1 encoder_v4_stage1.pt (or any stressor ckpt): weights "
                   "loaded strict=False into model + EMA at step 0; ignored when resuming from last.pt")
    p.add_argument("--teacher-soft-data", default="", help="teacher_homograph_soft_v4.jsonl(.zst) from Stage 2 mine-soft")
    p.add_argument("--kl-weight", type=float, default=0.3)
    p.add_argument("--kl-temp", type=float, default=2.0)
    p.add_argument("--kl-focal-gamma", type=float, default=0.0,
                   help="> 0: upweight soft-label spans proportional to (1 + detached_kl)^gamma")
    p.add_argument("--soft-mix-ratio", type=float, default=0.15, help="fraction of steps that use a soft-label batch")
    p.add_argument("--soft-batch-size", type=int, default=256)
    p.add_argument("--semantic-anchor-weight", type=float, default=-1.0,
                   help="cosine anchor to the frozen --init-from contextual vectors; -1 = auto (0.05 with --init-from, else off)")
    p.add_argument("--anchor-prob", type=float, default=0.25, help="fraction of sentence steps with the anchor loss")
    p.add_argument("--lex-homograph-weight", type=float, default=-1.0,
                   help="override DEFAULT_KIND_WEIGHTS['lex_homograph'] when > 0")
    p.add_argument("--gram-homograph-weight", type=float, default=-1.0,
                   help="override DEFAULT_KIND_WEIGHTS['gram_homograph'] when > 0")
    # stressor v6 per-sense homograph weighting (off by default -> identical v3/v4/v5 behaviour; needs --fast-cache)
    p.add_argument("--sense-balance-power", type=float, default=0.0,
                   help="> 0: multiply each lex/gram homograph token weight by ((total/n_senses)/n_sense)**power "
                        "(clamped, normalised per form); recommended 0.65 for v6")
    p.add_argument("--sense-weight-min", type=float, default=0.40)
    p.add_argument("--sense-weight-max", type=float, default=3.50)
    p.add_argument("--sense-norm", default="mean", choices=("mean", "geo", "none"),
                   help="per-form normalisation of the sense multipliers (mean over senses = 1 by default)")
    p.add_argument("--sense-min-count", type=int, default=SENSE_MIN_COUNT_DEFAULT,
                   help="a sense needs >= this many train tokens to count as distinct (noise guard)")
    # stressor v7: UNLP-style Macro-F1 over gold_homographs targets in the best.pt score (off by default -> v3..v6
    # composite score unchanged, resumed best_score values stay comparable)
    p.add_argument("--gold-macro-f1-weight", type=float, default=0.0,
                   help="> 0: best.pt score = (1-w) * composite + w * gold Macro-F1 (needs --gold)")
    # stressor v7_proto: per-sense context prototype head (off by default -> v3..v7 graph, weights and RNG unchanged)
    p.add_argument("--proto-buckets", type=int, default=0,
                   help="> 0: StressHead prototype table of this many (word hash, char pos) slots (65536 for v7_proto)")
    p.add_argument("--d-proto", type=int, default=64)
    p.add_argument("--proto-hash-dropout", type=float, default=0.10,
                   help="fraction of word hashes zeroed for the prototype head only (sentence + soft batches); the "
                        "static word_hash embedding keeps --word-hash-dropout / --homograph-hash-dropout")
    # stressor v8_gated: embedded 2-stage Detect -> Resolve homograph head (all off by default -> v3..v7_proto
    # graph, weights, optimizer groups and RNG streams unchanged)
    p.add_argument("--gated-resolver", action="store_true",
                   help="add ambig_head + HomographResolver (v6 arch only); --proto-hash-dropout also keys its prototypes")
    p.add_argument("--resolver-layers", type=int, default=2)
    p.add_argument("--resolver-dim", type=int, default=256)
    p.add_argument("--resolver-heads", type=int, default=4)
    p.add_argument("--resolver-ff", type=int, default=512)
    p.add_argument("--resolver-proto-buckets", type=int, default=131072)
    p.add_argument("--resolver-proto-dim", type=int, default=32)
    p.add_argument("--resolver-gate-hidden", type=int, default=128)
    p.add_argument("--freeze-base", action="store_true",
                   help="v8 Phase 2A: only ambig_head.* / homograph_resolver.* train; the base stays in eval() mode")
    p.add_argument("--base-lr-mult", type=float, default=1.0,
                   help="< 1 (without --freeze-base): base params get lr * this in their own AdamW groups")
    p.add_argument("--proto-weight-decay", type=float, default=0.05,
                   help="AdamW weight decay of homograph_resolver.proto_emb.weight (gated runs only)")
    p.add_argument("--resolver-gate-mode", default="learned", choices=("learned", "oracle"),
                   help="oracle: gate = is_homograph_mask on sentence + soft batches; learned: sigmoid(ambig_logit)")
    p.add_argument("--ambig-loss-weight", type=float, default=0.0,
                   help="> 0: BCE(ambig_logit, is_homograph) over Ukrainian words of sentence batches")
    p.add_argument("--ambig-pos-weight", type=float, default=4.0)
    return p.parse_args()


ARCH_KEYS = ("vocab_size", "max_word_chars", "d_char", "char_conv_layers", "d_word_char", "word_buckets",
             "ngram_buckets", "d_hash", "d_model", "n_layers", "n_heads", "d_ff", "max_seq_words", "stress_conv_layers",
             "arch_version")
ARCH_DEFAULTS = {"arch_version": "v3"}   # keys that pre-v6 checkpoints do not store
RESOLVER_PREFIXES = ("ambig_head.", "homograph_resolver.")   # v8_gated modules (everything else = "base")


def load_init_from(path: str, cfg: StressorConfig, models: list) -> dict:
    """Load Stage 1 (or any stressor) weights strict=False into every model of `models`.
    The architecture must match the run's StressorConfig exactly (fails loudly otherwise); keys missing in
    the checkpoint keep their fresh initialisation (reported)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    src_cfg = ck.get("config", {})
    bad = {}
    for k in ARCH_KEYS:
        v = src_cfg.get(k, ARCH_DEFAULTS.get(k))
        if (k in src_cfg or k in ARCH_DEFAULTS) and v != getattr(cfg, k):
            bad[k] = (v, getattr(cfg, k))
    if bad:
        raise SystemExit(f"--init-from {path}: architecture mismatch (ckpt, run): {bad}")
    state = ck.get("ema") or ck.get("ema_model") or ck.get("model")
    info = {}
    for m in models:
        missing, unexpected = m.load_state_dict(state, strict=False)
        info = {"missing": list(missing), "unexpected": list(unexpected)}
        allowed = (("stress_head.proto_",) if cfg.proto_buckets > 0 else ()) + \
                  (RESOLVER_PREFIXES if cfg.gated_resolver else ())
        if allowed:
            # v7_proto / v8_gated: a source without those heads (v6 Stage 1, v7_polish) may lack ONLY the fresh
            # head parameters
            other = [k for k in missing if not k.startswith(allowed)]
            if other or unexpected:
                raise SystemExit(f"--init-from {path} into a proto/gated model: missing keys outside {allowed}: "
                                 f"{other} / unexpected keys {list(unexpected)}")
    print(f"init-from {path} ({ck.get('stage', 'stressor')} step {ck.get('step')}): "
          f"missing={info['missing']} unexpected={info['unexpected']}", flush=True)
    return info


class SoftLabelDataset(Dataset):
    """Multi-worker DataLoader-backed dataset for Stage 2 teacher soft labels (zero main-thread CPU stall)."""

    def __init__(self, path: str, cfg: StressorConfig):
        from lilstressor.data import collate_stressor_batch, encode_tokens_for_inference, load_jsonl
        self.rows = [r for r in load_jsonl(path) if r.get("soft")]
        self.lengths = np.asarray(
            [min(cfg.max_seq_words, max(1, r["text"].count(" ") + 2)) for r in self.rows],
            dtype=np.int32,
        )
        self.cfg = cfg
        self._enc = encode_tokens_for_inference
        self._collate = collate_stressor_batch

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> int:
        return idx

    def collate_indices(self, indices: list[int]) -> dict:
        rows = [self.rows[i] for i in indices]
        toks = [tokenize_text(r["text"])[: self.cfg.max_seq_words] for r in rows]
        feats = [self._enc(t, self.cfg.max_word_chars, self.cfg.word_buckets, self.cfg.ngram_buckets) for t in toks]
        b = self._collate(feats, include_targets=False)
        B, W, C = b["char_ids"].shape
        probs = torch.zeros((B, W, C + 1))
        mask = torch.zeros((B, W), dtype=torch.bool)
        weights = torch.ones((B, W), dtype=torch.float32)
        for i, (r, tl) in enumerate(zip(rows, toks)):
            P, m = soft_targets_for_tokens(r, tl, C)
            probs[i, : len(tl)] = P
            mask[i, : len(tl)] = m
            weights[i, : len(tl)] = soft_weights_for_tokens(r, tl)
        b["soft_probs"] = probs
        b["soft_mask"] = mask
        b["soft_weights"] = weights
        b["is_homograph_mask"] = mask
        return b


def pick_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_amp_dtype(amp_spec: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or amp_spec == "none":
        return None
    if amp_spec == "bf16":
        return torch.bfloat16
    if amp_spec == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def cosine_lr(step: int, total_steps: int, warmup: int, lr: float, min_lr: float) -> float:
    if step < warmup:
        return lr * (step + 1) / max(warmup, 1)
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_optimizer(model: UkrainianStressor, lr: float, wd: float, use_cuda: bool,
                    base_lr_mult: float = 1.0, proto_weight_decay: float | None = None) -> torch.optim.AdamW:
    """Two groups (decay / no_decay) as before. v8_gated extras (only when asked): proto_weight_decay puts
    homograph_resolver.proto_emb.weight in its own group with that decay; base_lr_mult < 1 splits the base params
    (not ambig_head / homograph_resolver) into groups with "lr_mult" (the step loop sets lr = lr_now * lr_mult)."""
    split_base = base_lr_mult != 1.0
    groups: dict[tuple, list] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if proto_weight_decay is not None and name == "homograph_resolver.proto_emb.weight":
            key = ("proto", 1.0)
        else:
            nd = p.ndim < 2 or "norm" in name or "emb" in name or name.endswith(".bias")
            mult = base_lr_mult if (split_base and not name.startswith(RESOLVER_PREFIXES)) else 1.0
            key = ("no_decay" if nd else "decay", mult)
        groups.setdefault(key, []).append(p)
    kwargs = {"lr": lr, "betas": (0.9, 0.98), "eps": 1e-8}
    if use_cuda:
        kwargs["fused"] = True
    if not split_base and proto_weight_decay is None:   # the pre-v8 optimizer, unchanged
        return torch.optim.AdamW(
            [{"params": groups.get(("decay", 1.0), []), "weight_decay": wd},
             {"params": groups.get(("no_decay", 1.0), []), "weight_decay": 0.0}],
            **kwargs,
        )
    pgs = []
    for (kind, mult), params in groups.items():
        decay = {"decay": wd, "no_decay": 0.0, "proto": float(proto_weight_decay or 0.0)}[kind]
        pgs.append({"params": params, "weight_decay": decay, "lr_mult": mult, "group": f"{kind}x{mult:g}"})
    return torch.optim.AdamW(pgs, **kwargs)


def freeze_base(model: UkrainianStressor) -> int:
    """v8 Phase 2A: requires_grad=False on every non-resolver parameter. Returns the number of frozen tensors."""
    n = 0
    for name, p in model.named_parameters():
        if not name.startswith(RESOLVER_PREFIXES):
            p.requires_grad_(False)
            n += 1
    return n


def set_train_mode(model: UkrainianStressor, frozen_base: bool) -> None:
    """model.train(); with a frozen base its submodules go back to eval() (no dropout / hash dropout noise)."""
    model.train()
    if frozen_base:
        for name, child in model.named_children():
            if name + "." not in RESOLVER_PREFIXES:
                child.eval()


def apply_short_clause_crop(batch: dict, prob: float, rng: random.Random) -> dict:
    """v16: on single-sentence rows (8..22 words, no internal .!?), randomly crop attention to a tight
    3-7 word local window around a labeled homograph so deep/looped models nail 2-5 word phrases too."""
    if prob <= 0.0 or not SENT_END_CHAR_IDS:
        return batch
    wmask = batch["word_mask"]
    B, W = wmask.shape
    if W < 8:
        return batch
    hmask = homograph_mask_of(batch) & (batch["word_weights"] > 0) & wmask
    if not bool(hmask.any()):
        return batch

    # Compute row lengths and internal sentence-end flags on CPU-cheap tensors
    lens = wmask.sum(dim=1).tolist()
    c0 = batch["char_ids"][:, :, 0]
    is_sent_end = torch.zeros_like(wmask, dtype=torch.bool)
    for cid in SENT_END_CHAR_IDS:
        is_sent_end |= (c0 == cid)
    is_sent_end &= (~batch["uk_word_mask"]) & wmask

    crops: list[tuple[int, int, int]] = []
    for b in range(B):
        L = int(lens[b])
        if L < 8 or L > 22 or rng.random() >= prob:
            continue
        if bool(is_sent_end[b, : max(0, L - 1)].any()):
            continue  # Never crop multi-sentence / cross-sent / lookahead rows!
        hp = hmask[b, :L].nonzero(as_tuple=False).flatten()
        if hp.numel() == 0:
            continue
        p = int(hp[rng.randrange(int(hp.numel()))].item())
        left = rng.randint(1, 3)
        right = rng.randint(1, 4)
        lo = max(0, p - left)
        hi = min(L, p + right + 1)
        if hi - lo < 3:
            lo = max(0, min(lo, L - 3))
            hi = min(L, lo + 3)
        if hi - lo < L:
            crops.append((b, lo, hi))

    if not crops:
        return batch
    out = dict(batch)
    wm = wmask.clone()
    uk = batch["uk_word_mask"].clone()
    ww = batch["word_weights"].clone()
    for b, lo, hi in crops:
        if lo > 0:
            wm[b, :lo] = False
            uk[b, :lo] = False
            ww[b, :lo] = 0.0
        if hi < W:
            wm[b, hi:] = False
            uk[b, hi:] = False
            ww[b, hi:] = 0.0
    out["word_mask"] = wm
    out["uk_word_mask"] = uk
    out["word_weights"] = ww
    return out


def homograph_mask_of(batch: dict) -> torch.Tensor:
    """[B, W] bool homograph tokens: the batch's is_homograph_mask (fast cache / soft batches) or, for the plain
    collate path, kind_ids in {lex_homograph, gram_homograph}; all False when neither exists (lexicon batches)."""
    m = batch.get("is_homograph_mask")
    if m is not None:
        return m.bool()
    k = batch.get("kind_ids")
    if k is not None:
        return (k == KIND_TO_ID["lex_homograph"]) | (k == KIND_TO_ID["gram_homograph"])
    return torch.zeros_like(batch["word_mask"], dtype=torch.bool)


@torch.inference_mode()
def gated_diagnostics(model: UkrainianStressor, rows: list[dict] | None, device: torch.device,
                      batch_size: int = 128) -> dict:
    """v8_gated eval stats: resolver prototype table health + homograph detector recall / false-positive rate on
    `rows` (kind lex/gram_homograph = positive; any other labelled Ukrainian word = negative; threshold 0.5)."""
    res = model.homograph_resolver
    norms = res.proto_emb.weight.detach().float().norm(dim=-1)
    out = {
        "proto_scale": round(float(res.proto_log_scale.detach().clamp(-2.0, 2.5).exp()), 4),
        "proto_active_pct": round(float((norms > 0.5).float().mean()) * 100.0, 3),
        "proto_norm_p50": round(float(torch.quantile(norms.cpu(), 0.5)), 5),
        "proto_norm_p95": round(float(torch.quantile(norms.cpu(), 0.95)), 5),
    }
    if not rows:
        return out
    was_training = model.training
    model.eval()
    cfg = model.cfg
    homo_ids = (KIND_TO_ID["lex_homograph"], KIND_TO_ID["gram_homograph"])
    tp = n_pos = fp = n_neg = 0
    for start in range(0, len(rows), batch_size):
        feats = [align_row_to_tokens(r, max_word_chars=cfg.max_word_chars, max_seq_words=cfg.max_seq_words,
                                     word_buckets=cfg.word_buckets, ngram_buckets=cfg.ngram_buckets)
                 for r in rows[start: start + batch_size]]
        b = collate_stressor_batch(feats, include_targets=True)
        o = model(**{k: b[k].to(device) for k in ("char_ids", "char_mask", "vowel_mask", "upper_mask", "word_mask",
                                                    "uk_word_mask", "word_hash_ids", "ngram_ids")})
        pred = (o["ambig_logit"].float().cpu() > 0.0)
        kind = b["kind_ids"]
        valid = b["uk_word_mask"] & b["word_mask"] & (kind >= 0)
        pos = valid & ((kind == homo_ids[0]) | (kind == homo_ids[1]))
        neg = valid & ~pos
        tp += int((pred & pos).sum())
        n_pos += int(pos.sum())
        fp += int((pred & neg).sum())
        n_neg += int(neg.sum())
    if was_training:
        model.train()
    out.update({"ambig_rec": round(tp / max(n_pos, 1), 5), "ambig_fpr": round(fp / max(n_neg, 1), 5),
                "ambig_n_pos": n_pos, "ambig_n_neg": n_neg})
    return out


def update_ema(ema_params: list[torch.Tensor], raw_params: list[torch.Tensor], decay: float) -> None:
    with torch.no_grad():
        torch._foreach_lerp_(ema_params, raw_params, 1.0 - decay)


def composite_score(val_m: dict, gold_m: dict | None, macro_f1_weight: float = 0.0) -> float:
    overall = val_m.get("overall_multisyllabic", {}).get("acc", 0.0)
    lex_h = (gold_m or val_m).get("kind:lex_homograph", {}).get("acc", overall)
    gram_h = (gold_m or val_m).get("kind:gram_homograph", {}).get("acc", overall)
    oov = val_m.get("heldout_oov", val_m.get("kind:oov", {})).get("acc", overall)
    score = 0.35 * overall + 0.30 * lex_h + 0.20 * gram_h + 0.15 * oov
    if macro_f1_weight > 0.0 and gold_m and "gold_macro_f1" in gold_m:
        score = (1.0 - macro_f1_weight) * score + macro_f1_weight * gold_m["gold_macro_f1"]["f1"]
    return score


def infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    amp_dtype = pick_amp_dtype(args.amp, device)
    use_cuda = device.type == "cuda"

    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    if args.gold_macro_f1_weight > 0 and not args.gold:
        raise SystemExit("--gold-macro-f1-weight needs --gold")
    if args.sense_balance_power > 0 and not args.fast_cache:
        raise SystemExit("--sense-balance-power needs --fast-cache (the weights are applied while building the CSR cache)")
    if not args.gated_resolver and (args.freeze_base or args.resolver_gate_mode != "learned"
                                    or args.ambig_loss_weight > 0 or args.base_lr_mult != 1.0):
        raise SystemExit("--freeze-base / --resolver-gate-mode oracle / --ambig-loss-weight / --base-lr-mult need "
                         "--gated-resolver")
    cfg = StressorConfig(
        arch_version=args.arch_version,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        d_char=args.d_char,
        d_hash=args.d_hash,
        word_buckets=args.word_buckets,
        ngram_buckets=args.ngram_buckets,
        word_hash_dropout=args.word_hash_dropout,
        homograph_hash_dropout=args.homograph_hash_dropout,
        dropout=args.dropout,
        n_loops=args.n_loops,
        proto_buckets=args.proto_buckets,
        d_proto=args.d_proto,
        gated_resolver=args.gated_resolver,
        resolver_layers=args.resolver_layers,
        resolver_dim=args.resolver_dim,
        resolver_heads=args.resolver_heads,
        resolver_ff=args.resolver_ff,
        resolver_proto_buckets=args.resolver_proto_buckets,
        resolver_proto_dim=args.resolver_proto_dim,
        resolver_gate_hidden=args.resolver_gate_hidden,
    )
    raw_model = UkrainianStressor(cfg).to(device)
    if args.freeze_base:
        print(f"freeze-base: {freeze_base(raw_model)} base tensors frozen (only {RESOLVER_PREFIXES} train)", flush=True)
    ema_model = copy.deepcopy(raw_model).eval() if args.ema > 0 else None
    if cfg.gated_resolver:
        opt = build_optimizer(raw_model, args.lr, args.weight_decay, use_cuda=use_cuda,
                              base_lr_mult=(1.0 if args.freeze_base else args.base_lr_mult),
                              proto_weight_decay=args.proto_weight_decay)
        print("optimizer groups: " + ", ".join(f"{g['group']}(n={len(g['params'])}, wd={g['weight_decay']})"
                                               for g in opt.param_groups), flush=True)
    else:
        opt = build_optimizer(raw_model, args.lr, args.weight_decay, use_cuda=use_cuda)

    pcounts = raw_model.count_parameters()
    gpu_info = torch.cuda.get_device_name(device) if use_cuda else str(device)
    print(
        f"Device: {gpu_info} | AMP: {amp_dtype} | compile={args.compile and use_cuda} "
        f"| fast_cache={args.fast_cache} | batch={args.batch_size} | Params: {pcounts['total_params']:,}",
        flush=True,
    )
    json.dump({"config": cfg.to_dict(), "args": vars(args), "params": pcounts}, open(out_dir / "config.json", "w"), indent=2)

    # Load datasets
    t0 = time.time()
    val_rows = load_jsonl(args.val, limit=args.val_limit)
    gold_rows = load_jsonl(args.gold) if args.gold else None
    heldout_surfaces = None
    if args.heldout and Path(args.heldout).exists():
        ho = json.load(open(args.heldout, encoding="utf-8"))
        heldout_surfaces = {s.lower().replace("’", "'").replace("ʼ", "'") for s in ho.get("surfaces", [])}

    dl_extra = {"prefetch_factor": args.prefetch_factor, "persistent_workers": True} if args.num_workers > 0 else {}
    lex_loader = None

    kind_weights = dict(DEFAULT_KIND_WEIGHTS)
    if args.lex_homograph_weight > 0:
        kind_weights["lex_homograph"] = args.lex_homograph_weight
    if args.gram_homograph_weight > 0:
        kind_weights["gram_homograph"] = args.gram_homograph_weight
    kw_tag = ""
    if kind_weights != DEFAULT_KIND_WEIGHTS:
        kw_tag = f"_lx{kind_weights['lex_homograph']:g}_gr{kind_weights['gram_homograph']:g}"

    if args.fast_cache:
        cdir = Path(args.cache_dir) if args.cache_dir else None
        train_tag = Path(args.train).name.split(".")[0]
        sb_tag = sense_balance_tag(args.sense_balance_power, args.sense_weight_min, args.sense_weight_max,
                                   args.sense_norm, args.sense_min_count)
        sent_cache_p = (cdir / f"{train_tag}_b{cfg.word_buckets}_n{cfg.ngram_buckets}{kw_tag}{sb_tag}.npz") if (cdir and args.train_limit is None) else None
        sent_arrays = build_or_load_sentence_cache(
            args.train,
            cache_path=sent_cache_p,
            kind_weights=kind_weights,
            word_buckets=cfg.word_buckets,
            ngram_buckets=cfg.ngram_buckets,
            num_workers=args.cache_workers,
            limit=args.train_limit,
            sense_balance_power=args.sense_balance_power,
            sense_weight_min=args.sense_weight_min,
            sense_weight_max=args.sense_weight_max,
            sense_norm=args.sense_norm,
            sense_min_count=args.sense_min_count,
        )
        train_ds = FastSentenceDataset(
            sent_arrays,
            ghe_aug_prob=args.ghe_aug_prob,
            word_buckets=cfg.word_buckets,
            ngram_buckets=cfg.ngram_buckets,
            short_crop_prob=args.short_crop_prob,
        )
        batch_sampler = LengthBucketBatchSampler(sent_arrays["sent_lens"], batch_size=args.batch_size, noise_std=3.0, seed=args.seed)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=use_cuda,
            collate_fn=train_ds.collate_indices,
            **dl_extra,
        )
        if args.lexicon and args.lexicon_prob > 0:
            lex_tag = Path(args.lexicon).name.split(".")[0]
            lex_cache_p = (cdir / f"{lex_tag}_b{cfg.word_buckets}_n{cfg.ngram_buckets}.npz") if (cdir and args.lexicon_limit is None) else None
            lex_arrays = build_or_load_lexicon_cache(
                args.lexicon,
                cache_path=lex_cache_p,
                word_buckets=cfg.word_buckets,
                ngram_buckets=cfg.ngram_buckets,
                num_workers=args.cache_workers,
                limit=args.lexicon_limit,
            )
            lex_ds = FastLexiconDataset(
                lex_arrays,
                words_per_sample=args.lexicon_words_per_sample,
                ghe_aug_prob=args.ghe_aug_prob,
                word_buckets=cfg.word_buckets,
                ngram_buckets=cfg.ngram_buckets,
            )
            lex_nw = min(4, args.num_workers)
            lex_extra = {"prefetch_factor": args.prefetch_factor, "persistent_workers": True} if lex_nw > 0 else {}
            lex_loader = DataLoader(
                lex_ds,
                batch_size=args.lexicon_batch_size,
                shuffle=True,
                num_workers=lex_nw,
                pin_memory=use_cuda,
                collate_fn=lex_ds.collate_batch,
                drop_last=True,
                **lex_extra,
            )
    else:
        train_ds = StressorSentenceDataset(
            args.train,
            kind_weights=kind_weights,
            word_buckets=cfg.word_buckets,
            ngram_buckets=cfg.ngram_buckets,
            limit=args.train_limit,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=use_cuda,
            collate_fn=collate_stressor_batch,
            drop_last=True,
            **dl_extra,
        )
        if args.lexicon and args.lexicon_prob > 0:
            lex_ds = LexiconReplayDataset(
                args.lexicon,
                words_per_sample=args.lexicon_words_per_sample,
                word_buckets=cfg.word_buckets,
                ngram_buckets=cfg.ngram_buckets,
                limit=args.lexicon_limit,
            )
            lex_nw = min(2, args.num_workers)
            lex_extra = {"prefetch_factor": args.prefetch_factor, "persistent_workers": True} if lex_nw > 0 else {}
            lex_loader = DataLoader(
                lex_ds,
                batch_size=args.lexicon_batch_size,
                shuffle=True,
                num_workers=lex_nw,
                pin_memory=use_cuda,
                collate_fn=collate_stressor_batch,
                drop_last=True,
                **lex_extra,
            )

    print(
        f"Data ready: train={len(train_ds):,} val={len(val_rows):,} gold={len(gold_rows) if gold_rows else 0:,} "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )

    # Resume handling (before torch.compile so state_dict keys stay clean!)
    start_step = 0
    best_score = -1.0
    resume_path: Path | None = None
    if args.resume == "auto":
        cand = out_dir / "last.pt"
        if cand.exists():
            resume_path = cand
    elif args.resume != "none":
        resume_path = Path(args.resume)

    anchor_w = args.semantic_anchor_weight if args.semantic_anchor_weight >= 0 else (0.05 if args.init_from else 0.0)
    anchor_model = None
    if args.init_from:
        # step-0 initialisation only: a resumed last.pt (below) overrides it
        load_init_from(args.init_from, cfg, [raw_model] + ([ema_model] if ema_model is not None else []))
        if anchor_w > 0:
            anchor_model = copy.deepcopy(raw_model).eval()
            for p_ in anchor_model.parameters():
                p_.requires_grad_(False)
    elif anchor_w > 0:
        raise SystemExit("--semantic-anchor-weight > 0 needs --init-from (the frozen Stage 1 encoder)")
    soft_loader = None
    if args.teacher_soft_data:
        soft_ds = SoftLabelDataset(args.teacher_soft_data, cfg)
        soft_nw = min(6, max(2, args.num_workers)) if args.num_workers > 0 else 0
        soft_extra = {"prefetch_factor": args.prefetch_factor, "persistent_workers": True} if soft_nw > 0 else {}
        if len(soft_ds) >= args.soft_batch_size:
            soft_sampler = LengthBucketBatchSampler(
                soft_ds.lengths, batch_size=args.soft_batch_size, noise_std=3.0, seed=args.seed + 7
            )
            soft_loader = DataLoader(
                soft_ds,
                batch_sampler=soft_sampler,
                num_workers=soft_nw,
                pin_memory=use_cuda,
                collate_fn=soft_ds.collate_indices,
                **soft_extra,
            )
        else:
            soft_loader = DataLoader(
                soft_ds,
                batch_size=max(1, min(args.soft_batch_size, len(soft_ds))),
                shuffle=True,
                num_workers=soft_nw,
                pin_memory=use_cuda,
                collate_fn=soft_ds.collate_indices,
                **soft_extra,
            )
        print(f"Teacher soft labels: {len(soft_ds):,} sentences | kl_weight={args.kl_weight} T={args.kl_temp} "
              f"mix={args.soft_mix_ratio} | workers={soft_nw} bucketed={len(soft_ds) >= args.soft_batch_size}", flush=True)
    if anchor_model is not None:
        print(f"Semantic anchor: weight={anchor_w} on {args.anchor_prob:.0%} of sentence steps", flush=True)

    if resume_path and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        if ema_model is not None and "ema_model" in ckpt:
            ema_model.load_state_dict(ckpt["ema_model"])
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        best_score = float(ckpt.get("best_score", -1.0))
        print(f"Resumed from {resume_path} at step {start_step} (best_score={best_score:.5f})", flush=True)

    if args.compile and use_cuda:
        torch._dynamo.config.cache_size_limit = 64
        train_model = torch.compile(raw_model, dynamic=True)
    else:
        train_model = raw_model
    ema_params = list(ema_model.parameters()) if ema_model is not None else []
    raw_params = list(raw_model.parameters()) if ema_model is not None else []

    sent_prefetch = CudaPrefetcher(infinite_loader(train_loader), device)
    lex_prefetch = CudaPrefetcher(infinite_loader(lex_loader), device) if lex_loader is not None else None
    soft_prefetch = CudaPrefetcher(infinite_loader(soft_loader), device) if soft_loader is not None else None

    rng = random.Random(args.seed + start_step)
    v4_rng = random.Random(args.seed + 1000 + start_step)   # separate stream: v3 runs draw exactly as before
    train_model.train()
    metrics_fp = open(out_dir / "metrics.jsonl", "a", encoding="utf-8")

    acc_loss = torch.zeros((), device=device)
    acc_stress = torch.zeros((), device=device)
    acc_morph = torch.zeros((), device=device)
    acc_kl = torch.zeros((), device=device)
    acc_anchor = torch.zeros((), device=device)
    acc_ambig = torch.zeros((), device=device)
    acc_words = torch.zeros((), device=device, dtype=torch.int64)
    acc_n = 0
    n_nograd = 0
    t_log = time.time()
    ambig_pos_w = torch.tensor(args.ambig_pos_weight, device=device) if cfg.gated_resolver else None

    for step in range(start_step + 1, args.steps + 1):
        lr_now = cosine_lr(step - 1, args.steps, args.warmup, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_now * pg.get("lr_mult", 1.0)
        if args.freeze_base:
            set_train_mode(raw_model, frozen_base=True)   # re-applied every step (evaluate_rows may call .train())

        is_soft = soft_prefetch is not None and v4_rng.random() < args.soft_mix_ratio
        if is_soft:
            is_lex = False
            dev_batch = soft_prefetch.next()
        else:
            is_lex = lex_prefetch is not None and rng.random() < args.lexicon_prob
            dev_batch = lex_prefetch.next() if is_lex else sent_prefetch.next()
            if not is_lex and not args.fast_cache and args.short_crop_prob > 0.0:
                dev_batch = apply_short_clause_crop(dev_batch, args.short_crop_prob, rng)
        use_anchor = anchor_model is not None and not is_lex and not is_soft and v4_rng.random() < args.anchor_prob

        proto_ids = None
        if (cfg.proto_buckets > 0 or cfg.gated_resolver) and not bool(dev_batch["isolated_words"]):
            # v7_proto: the prototype key is the un-dropped word hash (the batch ids are never zeroed: the static
            # hash embedding drops its vectors inside HashNgramEmbedder) with its own light dropout. Drawn only for
            # proto runs, so v3..v7 runs keep their RNG streams.
            proto_ids = dev_batch["word_hash_ids"].clone()
            if args.proto_hash_dropout > 0:
                keep = torch.rand(proto_ids.shape, device=proto_ids.device) >= args.proto_hash_dropout
                proto_ids = proto_ids * keep.to(proto_ids.dtype)

        gate_override = None
        homo_mask = None
        if cfg.gated_resolver and not bool(dev_batch["isolated_words"]):
            homo_mask = homograph_mask_of(dev_batch)
            if args.resolver_gate_mode == "oracle":
                # sentence: every lex/gram homograph token; soft: the teacher-labelled tokens. Gate 0 elsewhere, so
                # unambiguous words send exactly zero gradient into homograph_resolver (incl. its prototypes)
                gate_override = homo_mask.float()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            out = train_model(
                char_ids=dev_batch["char_ids"],
                char_mask=dev_batch["char_mask"],
                vowel_mask=dev_batch["vowel_mask"],
                upper_mask=dev_batch["upper_mask"],
                word_mask=dev_batch["word_mask"],
                uk_word_mask=dev_batch["uk_word_mask"],
                word_hash_ids=dev_batch["word_hash_ids"],
                ngram_ids=dev_batch["ngram_ids"],
                isolated_words=bool(dev_batch["isolated_words"]),
                return_morph=(not is_lex and not is_soft and args.morph_weight > 0.0),
                is_homograph_mask=dev_batch.get("is_homograph_mask"),
                return_ctx=use_anchor,
                proto_word_hash_ids=proto_ids,
                resolver_gate_override=gate_override,
                return_loop1_logits=(args.loop1_aux_weight > 0.0 and cfg.n_loops > 1),
            )
            if is_soft:
                kl = kl_soft_loss(out["stress_logits"], dev_batch["soft_probs"], dev_batch["soft_mask"],
                                  dev_batch["vowel_mask"], temp=args.kl_temp,
                                  soft_weights=dev_batch.get("soft_weights"),
                                  focal_gamma=args.kl_focal_gamma)
                total_loss = args.kl_weight * kl
                if "loop1_stress_logits" in out and args.loop1_aux_weight > 0.0:
                    kl1 = kl_soft_loss(out["loop1_stress_logits"], dev_batch["soft_probs"], dev_batch["soft_mask"],
                                       dev_batch["vowel_mask"], temp=args.kl_temp,
                                       soft_weights=dev_batch.get("soft_weights"),
                                       focal_gamma=args.kl_focal_gamma)
                    total_loss = total_loss + (args.loop1_aux_weight * args.kl_weight) * kl1
                zero = kl.new_zeros(())
                losses = {"loss": total_loss, "stress_loss": zero, "morph_loss": zero, "kl_loss": kl}
            else:
                losses = compute_stressor_losses(
                    out,
                    dev_batch,
                    morph_weight=(0.0 if is_lex else args.morph_weight),
                    secondary_weight=args.secondary_weight,
                )
                if "loop1_stress_logits" in out and args.loop1_aux_weight > 0.0:
                    l1_nll = marginal_nll_loss(
                        out["loop1_stress_logits"], dev_batch["target_alt_mask"], dev_batch["word_weights"]
                    )
                    losses["loss"] = losses["loss"] + args.loop1_aux_weight * l1_nll
            if use_anchor:
                with torch.no_grad():
                    a_ctx = anchor_model(
                        char_ids=dev_batch["char_ids"], char_mask=dev_batch["char_mask"],
                        vowel_mask=dev_batch["vowel_mask"], upper_mask=dev_batch["upper_mask"],
                        word_mask=dev_batch["word_mask"], uk_word_mask=dev_batch["uk_word_mask"],
                        word_hash_ids=dev_batch["word_hash_ids"], ngram_ids=dev_batch["ngram_ids"],
                        return_ctx=True,
                    )["word_ctx"]
                anc = semantic_anchor_loss(out["word_ctx"], a_ctx, dev_batch["uk_word_mask"])
                losses["anchor_loss"] = anc
                losses["loss"] = losses["loss"] + anchor_w * anc
            if (args.ambig_loss_weight > 0 and homo_mask is not None and not is_soft and "ambig_logit" in out):
                # sentence batches only: a soft batch marks only its teacher-labelled tokens, not every homograph
                uk = dev_batch["uk_word_mask"] & dev_batch["word_mask"]
                if bool(uk.any()):
                    bce = F.binary_cross_entropy_with_logits(out["ambig_logit"][uk].float(), homo_mask[uk].float(),
                                                             pos_weight=ambig_pos_w)
                    losses["ambig_loss"] = bce
                    losses["loss"] = losses["loss"] + args.ambig_loss_weight * bce

        if not losses["loss"].requires_grad:
            # --freeze-base: e.g. a lexicon (isolated) batch never touches the trainable resolver -> nothing to step
            n_nograd += 1
        elif scaler.is_enabled():
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            opt.step()

        if ema_model is not None:
            ema_decay = min(args.ema, (1.0 + step) / (10.0 + step))
            update_ema(ema_params, raw_params, ema_decay)

        acc_loss.add_(losses["loss"].detach().float())
        acc_stress.add_(losses["stress_loss"].detach().float())
        acc_morph.add_(losses["morph_loss"].detach().float())
        if "kl_loss" in losses:
            acc_kl.add_(losses["kl_loss"].detach().float())
        if "anchor_loss" in losses:
            acc_anchor.add_(losses["anchor_loss"].detach().float())
        if "ambig_loss" in losses:
            acc_ambig.add_(losses["ambig_loss"].detach().float())
        acc_words.add_(dev_batch["word_mask"].sum().detach())
        acc_n += 1

        if step % args.log_every == 0 or step == 1:
            dt = max(time.time() - t_log, 1e-6)
            sps = acc_n / dt
            wps = float(acc_words.item()) / dt
            vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if use_cuda else 0.0
            rec = {
                "step": step,
                "lr": round(lr_now, 7),
                "loss": round(float(acc_loss.item()) / acc_n, 5),
                "stress_loss": round(float(acc_stress.item()) / acc_n, 5),
                "morph_loss": round(float(acc_morph.item()) / acc_n, 5),
                "steps_per_sec": round(sps, 2),
                "words_per_sec": int(wps),
                "vram_gb": round(vram_gb, 2),
            }
            if soft_prefetch is not None or anchor_model is not None:
                rec["kl_loss_sum"] = round(float(acc_kl.item()), 5)
                rec["anchor_loss_sum"] = round(float(acc_anchor.item()), 5)
            if cfg.gated_resolver:
                rec["ambig_loss_sum"] = round(float(acc_ambig.item()), 5)
                rec["no_grad_steps_total"] = n_nograd
            metrics_fp.write(json.dumps(rec) + "\n")
            metrics_fp.flush()
            print(
                f"step {step:6d}/{args.steps} | loss={rec['loss']:.4f} "
                f"(stress={rec['stress_loss']:.4f} morph={rec['morph_loss']:.4f}) "
                f"| lr={lr_now:.2e} | {sps:.1f} step/s | {wps/1000:.1f}k w/s | vram={vram_gb:.1f}G",
                flush=True,
            )
            acc_loss.zero_()
            acc_stress.zero_()
            acc_morph.zero_()
            acc_kl.zero_()
            acc_anchor.zero_()
            acc_ambig.zero_()
            acc_words.zero_()
            acc_n = 0
            t_log = time.time()

        if step % args.eval_every == 0 or step == args.steps:
            eval_net = ema_model if ema_model is not None else raw_model
            t_ev = time.time()
            val_m = evaluate_rows(eval_net, val_rows, device=device, batch_size=args.batch_size, heldout_surfaces=heldout_surfaces)
            gold_m = (
                evaluate_rows(eval_net, gold_rows, device=device, batch_size=args.batch_size, heldout_surfaces=heldout_surfaces)
                if gold_rows
                else None
            )
            score = composite_score(val_m, gold_m, args.gold_macro_f1_weight)
            gdiag = None
            if cfg.gated_resolver:
                # detector stats on gold_homographs (val when no --gold)
                gdiag = gated_diagnostics(eval_net, gold_rows or val_rows, device, batch_size=args.batch_size)
                gdiag["ambig_src"] = "gold" if gold_rows else "val"
            ev_payload = {
                "step": step,
                "composite_score": round(score, 5),
                **({"proto_scale": round(float(eval_net.stress_head.proto_log_scale.detach().clamp(-2.0, 2.5).exp()), 4)}
                   if cfg.proto_buckets > 0 else {}),
                **({"gated": gdiag} if gdiag is not None else {}),
                "eval_sec": round(time.time() - t_ev, 2),
                "val": val_m,
                "gold": gold_m,
            }
            json.dump(ev_payload, open(out_dir / f"eval_{step:07d}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

            ov = val_m.get("overall_multisyllabic", {}).get("acc", 0.0)
            oov = val_m.get("heldout_oov", {}).get("acc", 0.0)
            g_all = gold_m.get("gold_targets_all", {}).get("acc", 0.0) if gold_m else 0.0
            g_un = gold_m.get("gold_targets_unanimous", {}).get("acc", 0.0) if gold_m else 0.0
            g_lex = (gold_m or val_m).get("kind:lex_homograph", {}).get("acc", 0.0)
            g_gram = (gold_m or val_m).get("kind:gram_homograph", {}).get("acc", 0.0)
            g_mf1 = (gold_m or {}).get("gold_macro_f1", {}).get("f1", 0.0)
            print(
                f"  [EVAL {step}] overall={ov*100:.2f}% | lex_h={g_lex*100:.2f}% | gram_h={g_gram*100:.2f}% "
                f"| gold={g_all*100:.2f}% (unanim={g_un*100:.2f}%) | gold_mF1={g_mf1*100:.2f}% | oov={oov*100:.2f}% "
                f"| score={score:.5f} ({ev_payload['eval_sec']}s)",
                flush=True,
            )
            if gdiag is not None:
                print(f"  [GATED {step}] ambig_rec={gdiag.get('ambig_rec', float('nan'))*100:.2f}% "
                      f"ambig_fpr={gdiag.get('ambig_fpr', float('nan'))*100:.2f}% ({gdiag['ambig_src']}) "
                      f"| proto_scale={gdiag['proto_scale']} active={gdiag['proto_active_pct']}% "
                      f"norm p50={gdiag['proto_norm_p50']} p95={gdiag['proto_norm_p95']}", flush=True)

            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "step": step,
                        "best_score": best_score,
                        "config": cfg.to_dict(),
                        "model": eval_net.state_dict(),
                    },
                    out_dir / "best.pt",
                )
                print(f"  -> New best.pt saved (score={best_score:.5f})", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            ckpt_obj = {
                "step": step,
                "best_score": best_score,
                "config": cfg.to_dict(),
                "model": raw_model.state_dict(),
                "optimizer": opt.state_dict(),
            }
            if ema_model is not None:
                ckpt_obj["ema_model"] = ema_model.state_dict()
            tmp = out_dir / "last.pt.tmp"
            torch.save(ckpt_obj, tmp)
            tmp.replace(out_dir / "last.pt")

    metrics_fp.close()
    print(f"Training complete! Best score: {best_score:.5f} | Checkpoint: {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
