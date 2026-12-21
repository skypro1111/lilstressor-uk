"""High-throughput binary CSR dataset cache, noisy length-bucketed batching, and CUDA prefetcher.

Eliminates CPU tokenization/hashing bottlenecks so a 7.1M-param non-autoregressive model
saturates modern GPUs (85-95%+ utilization at batch_size=512 in bf16 + torch.compile).

Memory footprint for 608k Ukrainian sentences (~7.3M words): ~520 MB flat NumPy arrays.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import random
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .data import align_row_to_tokens, open_jsonl_text
from .taxonomy import DEFAULT_KIND_WEIGHTS, KIND_TO_ID, MORPH_IGNORE_INDEX, MORPH_KEYS
from .vocab import (
    CHAR_TO_ID,
    DEFAULT_NGRAM_BUCKETS,
    DEFAULT_WORD_BUCKETS,
    MAX_NGRAMS_PER_WORD,
    MAX_WORD_CHARS,
    VOWELS,
    canonical_lower,
    encode_char,
    hash_ngram_ids,
    hash_word_id,
    tokenize_text,
)

# Encode morph ignore (-100) as int8(-1) on disk/RAM for compact 1-byte storage
_MORPH_PAD_I8 = -1
_ALT_UNUSED_I8 = -2  # -1 is reserved for NO_STRESS
_ID_TO_CHAR = {v: k for k, v in CHAR_TO_ID.items()}
_GHE_UP_LO = CHAR_TO_ID["ґ"]
_GHE_LO = CHAR_TO_ID["г"]
_GHE_UP_HI = CHAR_TO_ID["Ґ"]
_GHE_HI = CHAR_TO_ID["Г"]
_HOMO_KIND_IDS = {KIND_TO_ID["gram_homograph"], KIND_TO_ID["lex_homograph"]}
_SENT_END_CHAR_IDS = tuple(CHAR_TO_ID[c] for c in (".", "!", "?") if c in CHAR_TO_ID)


def _apply_ghe_aug_word(cids_row: np.ndarray, cl: int, word_buckets: int, ngram_buckets: int) -> tuple[np.ndarray, int, list[int]]:
    """Replace ґ->г / Ґ->Г in char_ids and recompute exact word & n-gram hashes."""
    new_cids = cids_row.copy()
    new_cids[new_cids == _GHE_UP_LO] = _GHE_LO
    new_cids[new_cids == _GHE_UP_HI] = _GHE_HI
    surf = "".join(_ID_TO_CHAR.get(int(cid), "") for cid in new_cids[:cl])
    wh = hash_word_id(surf, word_buckets)
    ngs = hash_ngram_ids(surf, ngram_buckets)[:MAX_NGRAMS_PER_WORD]
    return new_cids, wh, ngs


def _encode_sentence_chunk(args: tuple) -> dict[str, np.ndarray]:
    lines, kind_weights, max_word_chars, max_seq_words, word_buckets, ngram_buckets = args[:6]
    collect_homo = len(args) > 6 and bool(args[6])
    homo_pos: list[int] = []      # chunk-local word index of supervised homograph tokens (sense balancing only)
    homo_form: list[str] = []
    homo_sense: list[int] = []
    tokens_seen = 0
    sent_lens = []
    word_uk = []
    word_is_homo = []
    word_hash = []
    word_weight = []
    alt0, alt1, alt2 = [], [], []
    morph_rows = []
    char_lens = []
    char_ids = []
    char_flags = []
    ng_lens = []
    ng_ids = []

    for line in lines:
        row = json.loads(line)
        it = align_row_to_tokens(
            row,
            kind_weights=kind_weights,
            max_word_chars=max_word_chars,
            max_seq_words=max_seq_words,
            word_buckets=word_buckets,
            ngram_buckets=ngram_buckets,
        )
        W = it["W"]
        if W == 0:
            continue
        sent_lens.append(W)
        toks = None
        for w in range(W):
            word_uk.append(1 if it["uk_mask"][w] else 0)
            word_is_homo.append(1 if it["kind_ids"][w] in _HOMO_KIND_IDS else 0)
            word_hash.append(it["word_hashes"][w])
            word_weight.append(it["weights"][w])

            alts = it["target_alts"][w]
            if collect_homo and it["kind_ids"][w] in _HOMO_KIND_IDS and it["weights"][w] > 0 and alts:
                if toks is None:
                    toks = tokenize_text(row["text"])[:max_seq_words]
                homo_pos.append(tokens_seen + w)
                homo_form.append(canonical_lower(toks[w].surface))
                homo_sense.append(int(alts[0]))
            a0 = alts[0] if len(alts) > 0 else _ALT_UNUSED_I8
            a1 = alts[1] if len(alts) > 1 else _ALT_UNUSED_I8
            a2 = alts[2] if len(alts) > 2 else _ALT_UNUSED_I8
            alt0.append(a0)
            alt1.append(a1)
            alt2.append(a2)

            m = it["morph_targets"][w]
            morph_rows.append([_MORPH_PAD_I8 if v == MORPH_IGNORE_INDEX else v for v in m])

            cids = it["char_ids"][w]
            cl = len(cids)
            char_lens.append(cl)
            char_ids.extend(cids)
            vset = set(it["vowel_pos_list"][w])
            uset = set(it["upper_pos_list"][w])
            sset = set(it["sec_targets"][w])
            for ci in range(cl):
                fl = (1 if ci in vset else 0) | (2 if ci in uset else 0) | (4 if ci in sset else 0)
                char_flags.append(fl)

            ngs = it["ngram_list"][w][:MAX_NGRAMS_PER_WORD]
            ng_lens.append(len(ngs))
            ng_ids.extend(ngs)
        tokens_seen += W

    out = {
        "sent_lens": np.asarray(sent_lens, dtype=np.int16),
        "word_uk": np.asarray(word_uk, dtype=np.uint8),
        "word_is_homo": np.asarray(word_is_homo, dtype=np.uint8),
        "word_hash": np.asarray(word_hash, dtype=np.int32),
        "word_weight": np.asarray(word_weight, dtype=np.float16),
        "alt0": np.asarray(alt0, dtype=np.int8),
        "alt1": np.asarray(alt1, dtype=np.int8),
        "alt2": np.asarray(alt2, dtype=np.int8),
        "morph": np.asarray(morph_rows, dtype=np.int8).reshape(-1, len(MORPH_KEYS)),
        "char_lens": np.asarray(char_lens, dtype=np.uint8),
        "char_ids": np.asarray(char_ids, dtype=np.uint16),
        "char_flags": np.asarray(char_flags, dtype=np.uint8),
        "ng_lens": np.asarray(ng_lens, dtype=np.uint8),
        "ng_ids": np.asarray(ng_ids, dtype=np.uint16),
    }
    if collect_homo:
        out["_homo"] = (homo_pos, homo_form, homo_sense)
    return out


# ----------------------------------------------------------------------------- v6 per-sense homograph weighting
SENSE_MIN_COUNT_DEFAULT = 5


def compute_sense_multipliers(
    counts: dict[int, int],
    power: float,
    w_min: float = 0.40,
    w_max: float = 3.50,
    norm: str = "mean",
    min_count: int = 1,
) -> dict[int, float]:
    """Per-sense loss multipliers for ONE homograph form. counts: {primary stress idx: n tokens in train}.

    Senses with < min_count tokens are not counted as distinct (they keep 1.0). With >= 2 distinct senses:
        m_s = ((total / n_senses) / n_s) ** power, clamped to [w_min, w_max], then normalised
        norm="mean": mean over senses = 1 | "geo": geometric mean = 1 | "none": no normalisation,
    and clamped to [w_min, w_max] once more so the bounds always hold. Otherwise every sense keeps 1.0."""
    out = {s: 1.0 for s in counts}
    senses = {s: n for s, n in counts.items() if n >= max(1, min_count)}
    if power <= 0.0 or len(senses) < 2:
        return out
    total = float(sum(senses.values()))
    avg = total / len(senses)
    m = {s: min(w_max, max(w_min, (avg / n) ** power)) for s, n in senses.items()}
    if norm == "mean":
        z = sum(m.values()) / len(m)
    elif norm == "geo":
        z = float(np.exp(np.mean(np.log(list(m.values())))))
    elif norm == "none":
        z = 1.0
    else:
        raise ValueError(f"unknown sense norm {norm!r}")
    for s_, v in m.items():
        out[s_] = min(w_max, max(w_min, v / z))
    return out


def sense_balance_tag(power: float, w_min: float, w_max: float, norm: str, min_count: int) -> str:
    """Cache-filename tag ('' when off). Non-default bounds / norm / min-count are part of the tag."""
    if power <= 0.0:
        return ""
    tag = f"_sb{power:g}"
    if (w_min, w_max) != (0.40, 3.50):
        tag += f"_w{w_min:g}-{w_max:g}"
    if norm != "mean":
        tag += f"_{norm}"
    if min_count != SENSE_MIN_COUNT_DEFAULT:
        tag += f"_mc{min_count}"
    return tag



def apply_sense_balance(
    merged: dict[str, np.ndarray],
    homo: tuple[list[int], list[str], list[int]],
    power: float,
    w_min: float,
    w_max: float,
    norm: str = "mean",
    min_count: int = SENSE_MIN_COUNT_DEFAULT,
) -> list[dict]:
    """Pass 1 counts (form, primary stress idx) over supervised homograph tokens, pass 2 multiplies their
    word_weight in place. Returns the per-form table (most reweighted forms first)."""
    pos, forms, senses = homo
    counts: dict[str, dict[int, int]] = {}
    for f, s_ in zip(forms, senses):
        d = counts.setdefault(f, {})
        d[s_] = d.get(s_, 0) + 1
    mult = {f: compute_sense_multipliers(c, power, w_min, w_max, norm, min_count) for f, c in counts.items()}
    if pos:
        idx = np.asarray(pos, dtype=np.int64)
        fac = np.asarray([mult[f][s_] for f, s_ in zip(forms, senses)], dtype=np.float32)
        ww = merged["word_weight"].astype(np.float32)
        ww[idx] *= fac
        assert np.isfinite(ww).all() and (ww[idx] > 0).all()
        merged["word_weight"] = ww.astype(np.float16)
    table = []
    for f, c in counts.items():
        m = mult[f]
        if all(abs(v - 1.0) < 1e-9 for v in m.values()):
            continue
        spread = max(m.values()) / min(m.values())
        table.append({"form": f, "spread": round(spread, 3), "total": sum(c.values()),
                      "senses": {str(s_): [c[s_], round(m[s_], 3)] for s_ in sorted(c, key=lambda k: -c[k])}})
    table.sort(key=lambda r: (-r["total"] * (r["spread"] > 1.0), -r["spread"]))
    return table


def log_sense_table(table: list[dict], top_n: int = 15, header: str = "") -> None:
    n_forms = len(table)
    print(f"Sense balancing{header}: {n_forms:,} multi-sense homograph forms reweighted; top {min(top_n, n_forms)} "
          f"by token count (sense idx: count -> multiplier):", flush=True)
    for r in table[:top_n]:
        cells = "  ".join(f"{s_}:{n}->{m:.2f}" for s_, (n, m) in r["senses"].items())
        print(f"  {r['form']:<16} n={r['total']:<7} {cells}", flush=True)


def build_or_load_sentence_cache(
    jsonl_path: str | Path,
    cache_path: str | Path | None = None,
    kind_weights: dict[str, float] = DEFAULT_KIND_WEIGHTS,
    max_word_chars: int = MAX_WORD_CHARS,
    max_seq_words: int = 256,
    word_buckets: int = DEFAULT_WORD_BUCKETS,
    ngram_buckets: int = DEFAULT_NGRAM_BUCKETS,
    num_workers: int = 8,
    limit: int | None = None,
    sense_balance_power: float = 0.0,
    sense_weight_min: float = 0.40,
    sense_weight_max: float = 3.50,
    sense_norm: str = "mean",
    sense_min_count: int = SENSE_MIN_COUNT_DEFAULT,
) -> dict[str, np.ndarray]:
    """Build (parallel CPU) or load flat CSR NumPy arrays for `train.jsonl(.zst)`.

    sense_balance_power > 0 (v6, off by default) multiplies the word_weight of every supervised lex/gram homograph
    token by its per-sense multiplier (compute_sense_multipliers); the table is stored in the cache as
    `sense_table_json` and logged on build and on load. The caller must give such caches their own filename
    (sense_balance_tag)."""
    sb = sense_balance_power > 0.0
    if cache_path is not None and Path(cache_path).exists():
        t0 = time.time()
        z = np.load(cache_path)
        arrays = {k: z[k] for k in z.files}
        print(f"Loaded sentence cache {cache_path} ({len(arrays['sent_lens']):,} sents) in {time.time()-t0:.2f}s", flush=True)
        if sb:
            if "sense_table_json" not in arrays:
                raise SystemExit(f"{cache_path} has no sense_table_json but sense balancing was requested")
            log_sense_table(json.loads(str(arrays.pop("sense_table_json"))), header=" (from cache)")
        else:
            arrays.pop("sense_table_json", None)
        return arrays

    t0 = time.time()
    chunks = []
    cur = []
    chunk_size = 4096
    n_read = 0
    for line in open_jsonl_text(jsonl_path):
        cur.append(line)
        n_read += 1
        if len(cur) >= chunk_size:
            chunks.append((cur, kind_weights, max_word_chars, max_seq_words, word_buckets, ngram_buckets, sb))
            cur = []
        if limit is not None and n_read >= limit:
            break
    if cur:
        chunks.append((cur, kind_weights, max_word_chars, max_seq_words, word_buckets, ngram_buckets, sb))

    if num_workers > 1 and len(chunks) > 1:
        with mp.Pool(min(num_workers, len(chunks))) as pool:
            parts = pool.map(_encode_sentence_chunk, chunks)
    else:
        parts = [_encode_sentence_chunk(c) for c in chunks]

    homo = None
    if sb:
        homo = ([], [], [])
        off = 0
        for p in parts:
            hp, hf, hs = p.pop("_homo")
            homo[0].extend(off + i for i in hp)
            homo[1].extend(hf)
            homo[2].extend(hs)
            off += len(p["word_weight"])
    keys = list(parts[0].keys())
    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
    sense_table = None
    if sb:
        sense_table = apply_sense_balance(merged, homo, sense_balance_power, sense_weight_min, sense_weight_max,
                                          sense_norm, sense_min_count)
        log_sense_table(sense_table, header=f" (power={sense_balance_power:g}, [{sense_weight_min:g}, "
                                            f"{sense_weight_max:g}], norm={sense_norm}, min_count={sense_min_count})")

    # Precompute CSR offsets once
    sent_offsets = np.zeros(len(merged["sent_lens"]) + 1, dtype=np.int32)
    np.cumsum(merged["sent_lens"], out=sent_offsets[1:])
    char_offsets = np.zeros(len(merged["char_lens"]) + 1, dtype=np.int32)
    np.cumsum(merged["char_lens"], out=char_offsets[1:])
    ng_offsets = np.zeros(len(merged["ng_lens"]) + 1, dtype=np.int32)
    np.cumsum(merged["ng_lens"], out=ng_offsets[1:])

    merged["sent_offsets"] = sent_offsets
    merged["char_offsets"] = char_offsets
    merged["ng_offsets"] = ng_offsets

    mb = sum(a.nbytes for a in merged.values()) / (1024 * 1024)
    print(f"Built sentence CSR cache: {len(merged['sent_lens']):,} sents, {len(merged['word_uk']):,} words ({mb:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        extra = {"sense_table_json": np.asarray(json.dumps(sense_table, ensure_ascii=False))} if sb else {}
        np.savez(cache_path, **merged, **extra)
        print(f"Saved sentence cache to {cache_path}", flush=True)
    return merged


def _encode_lexicon_chunk(args: tuple) -> dict[str, np.ndarray]:
    lines, max_word_chars, word_buckets, ngram_buckets = args
    word_hash = []
    alt0, alt1, alt2 = [], [], []
    char_lens, char_ids, char_flags = [], [], []
    ng_lens, ng_ids = [], []

    for line in lines:
        r = json.loads(line)
        surf = r["surface"][:max_word_chars]
        alts = [a for a in r["stress_alts"] if a < len(surf)]
        if not alts:
            continue
        sec = set(a for a in r.get("secondary_indices", []) if a < len(surf))

        word_hash.append(hash_word_id(surf, word_buckets))
        alt0.append(alts[0])
        alt1.append(alts[1] if len(alts) > 1 else _ALT_UNUSED_I8)
        alt2.append(alts[2] if len(alts) > 2 else _ALT_UNUSED_I8)

        cids = [encode_char(ch) for ch in surf]
        char_lens.append(len(cids))
        char_ids.extend(cids)
        for ci, ch in enumerate(surf):
            fl = (1 if ch in VOWELS else 0) | (2 if ch.isupper() else 0) | (4 if ci in sec else 0)
            char_flags.append(fl)

        ngs = hash_ngram_ids(surf, ngram_buckets)[:MAX_NGRAMS_PER_WORD]
        ng_lens.append(len(ngs))
        ng_ids.extend(ngs)

    return {
        "word_hash": np.asarray(word_hash, dtype=np.int32),
        "alt0": np.asarray(alt0, dtype=np.int8),
        "alt1": np.asarray(alt1, dtype=np.int8),
        "alt2": np.asarray(alt2, dtype=np.int8),
        "char_lens": np.asarray(char_lens, dtype=np.uint8),
        "char_ids": np.asarray(char_ids, dtype=np.uint16),
        "char_flags": np.asarray(char_flags, dtype=np.uint8),
        "ng_lens": np.asarray(ng_lens, dtype=np.uint8),
        "ng_ids": np.asarray(ng_ids, dtype=np.uint16),
    }


def build_or_load_lexicon_cache(
    jsonl_path: str | Path,
    cache_path: str | Path | None = None,
    max_word_chars: int = MAX_WORD_CHARS,
    word_buckets: int = DEFAULT_WORD_BUCKETS,
    ngram_buckets: int = DEFAULT_NGRAM_BUCKETS,
    num_workers: int = 8,
    limit: int | None = None,
) -> dict[str, np.ndarray]:
    """Build (parallel CPU) or load flat CSR NumPy arrays for `lexicon_train.jsonl(.zst)`."""
    if cache_path is not None and Path(cache_path).exists():
        t0 = time.time()
        z = np.load(cache_path)
        arrays = {k: z[k] for k in z.files}
        print(f"Loaded lexicon cache {cache_path} ({len(arrays['word_hash']):,} forms) in {time.time()-t0:.2f}s", flush=True)
        return arrays

    t0 = time.time()
    chunks = []
    cur = []
    chunk_size = 50000
    n_read = 0
    for line in open_jsonl_text(jsonl_path):
        cur.append(line)
        n_read += 1
        if len(cur) >= chunk_size:
            chunks.append((cur, max_word_chars, word_buckets, ngram_buckets))
            cur = []
        if limit is not None and n_read >= limit:
            break
    if cur:
        chunks.append((cur, max_word_chars, word_buckets, ngram_buckets))

    if num_workers > 1 and len(chunks) > 1:
        with mp.Pool(min(num_workers, len(chunks))) as pool:
            parts = pool.map(_encode_lexicon_chunk, chunks)
    else:
        parts = [_encode_lexicon_chunk(c) for c in chunks]

    keys = list(parts[0].keys())
    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}

    char_offsets = np.zeros(len(merged["char_lens"]) + 1, dtype=np.int32)
    np.cumsum(merged["char_lens"], out=char_offsets[1:])
    ng_offsets = np.zeros(len(merged["ng_lens"]) + 1, dtype=np.int32)
    np.cumsum(merged["ng_lens"], out=ng_offsets[1:])
    merged["char_offsets"] = char_offsets
    merged["ng_offsets"] = ng_offsets

    mb = sum(a.nbytes for a in merged.values()) / (1024 * 1024)
    print(f"Built lexicon CSR cache: {len(merged['word_hash']):,} forms ({mb:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **merged)
        print(f"Saved lexicon cache to {cache_path}", flush=True)
    return merged


class FastSentenceDataset(Dataset):
    """Zero-JSON, CSR-backed sentence dataset. Returns raw index; collate does fast C-level slicing."""

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        ghe_aug_prob: float = 0.0,
        word_buckets: int = DEFAULT_WORD_BUCKETS,
        ngram_buckets: int = DEFAULT_NGRAM_BUCKETS,
        short_crop_prob: float = 0.0,
    ):
        self.a = arrays
        self.n = len(arrays["sent_lens"])
        self.ghe_aug_prob = ghe_aug_prob
        self.word_buckets = word_buckets
        self.ngram_buckets = ngram_buckets
        self.short_crop_prob = short_crop_prob

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> int:
        return idx

    def collate_indices(self, indices: list[int]) -> dict[str, torch.Tensor | bool]:
        a = self.a
        B = len(indices)
        sent_offs = a["sent_offsets"]
        sent_lens = a["sent_lens"]
        char_offs = a["char_offsets"]
        char_lens = a["char_lens"]
        ng_offs = a["ng_offsets"]
        ng_lens = a["ng_lens"]

        W = max(int(sent_lens[i]) for i in indices)
        C = 1
        G = 1
        for i in indices:
            ws, we = int(sent_offs[i]), int(sent_offs[i + 1])
            if we > ws:
                c_max = int(char_lens[ws:we].max())
                g_max = int(ng_lens[ws:we].max())
                if c_max > C:
                    C = c_max
                if g_max > G:
                    G = g_max

        char_ids = np.zeros((B, W, C), dtype=np.int64)
        char_mask = np.zeros((B, W, C), dtype=np.bool_)
        vowel_mask = np.zeros((B, W, C), dtype=np.bool_)
        upper_mask = np.zeros((B, W, C), dtype=np.bool_)
        secondary_targets = np.zeros((B, W, C), dtype=np.float32)

        word_mask = np.zeros((B, W), dtype=np.bool_)
        uk_word_mask = np.zeros((B, W), dtype=np.bool_)
        is_homograph_mask = np.zeros((B, W), dtype=np.bool_)
        word_hash_ids = np.zeros((B, W), dtype=np.int64)
        ngram_ids = np.zeros((B, W, G), dtype=np.int64)
        target_alt_mask = np.zeros((B, W, C + 1), dtype=np.bool_)
        word_weights = np.zeros((B, W), dtype=np.float32)
        morph_targets = np.full((B, W, len(MORPH_KEYS)), MORPH_IGNORE_INDEX, dtype=np.int64)

        all_cids = a["char_ids"]
        all_cfl = a["char_flags"]
        all_ng = a["ng_ids"]
        all_uk = a["word_uk"]
        all_homo = a.get("word_is_homo")
        all_wh = a["word_hash"]
        all_wt = a["word_weight"]
        all_a0, all_a1, all_a2 = a["alt0"], a["alt1"], a["alt2"]
        all_m = a["morph"]
        do_ghe = self.ghe_aug_prob > 0.0

        for b, si in enumerate(indices):
            ws, we = int(sent_offs[si]), int(sent_offs[si + 1])
            wl = we - ws
            if wl == 0:
                continue
            word_mask[b, :wl] = True
            uk_word_mask[b, :wl] = all_uk[ws:we].astype(np.bool_)
            if all_homo is not None:
                is_homograph_mask[b, :wl] = all_homo[ws:we].astype(np.bool_)
            word_hash_ids[b, :wl] = all_wh[ws:we]
            word_weights[b, :wl] = all_wt[ws:we]

            m_slice = all_m[ws:we].astype(np.int64)
            m_slice[m_slice == _MORPH_PAD_I8] = MORPH_IGNORE_INDEX
            morph_targets[b, :wl] = m_slice

            for w_rel in range(wl):
                wi = ws + w_rel
                cs, ce = int(char_offs[wi]), int(char_offs[wi + 1])
                cl = ce - cs
                aug_done = False
                if cl > 0:
                    c_slice = all_cids[cs:ce]
                    if do_ghe and ((c_slice == _GHE_UP_LO).any() or (c_slice == _GHE_UP_HI).any()) and random.random() < self.ghe_aug_prob:
                        new_c, new_wh, new_ngs = _apply_ghe_aug_word(c_slice, cl, self.word_buckets, self.ngram_buckets)
                        char_ids[b, w_rel, :cl] = new_c
                        word_hash_ids[b, w_rel] = new_wh
                        nl = min(len(new_ngs), G)
                        if nl > 0:
                            ngram_ids[b, w_rel, :nl] = new_ngs[:nl]
                        aug_done = True
                    else:
                        char_ids[b, w_rel, :cl] = c_slice
                    char_mask[b, w_rel, :cl] = True
                    fl = all_cfl[cs:ce]
                    vowel_mask[b, w_rel, :cl] = (fl & 1) != 0
                    upper_mask[b, w_rel, :cl] = (fl & 2) != 0
                    secondary_targets[b, w_rel, :cl] = ((fl & 4) != 0).astype(np.float32)

                if not aug_done:
                    ns, ne = int(ng_offs[wi]), int(ng_offs[wi + 1])
                    nl = ne - ns
                    if nl > 0:
                        ngram_ids[b, w_rel, :nl] = all_ng[ns:ne]

                for av in (int(all_a0[wi]), int(all_a1[wi]), int(all_a2[wi])):
                    if av == _ALT_UNUSED_I8:
                        continue
                    col = C if av == -1 else av
                    if 0 <= col <= C:
                        target_alt_mask[b, w_rel, col] = True

        if self.short_crop_prob > 0.0 and W >= 8 and _SENT_END_CHAR_IDS:
            for b in range(B):
                L = int(word_mask[b].sum())
                if L < 8 or L > 22 or random.random() >= self.short_crop_prob:
                    continue
                c0 = char_ids[b, : max(0, L - 1), 0]
                non_uk = ~uk_word_mask[b, : max(0, L - 1)]
                if any(bool(((c0 == cid) & non_uk).any()) for cid in _SENT_END_CHAR_IDS):
                    continue
                hp = np.flatnonzero(is_homograph_mask[b, :L] & (word_weights[b, :L] > 0.0))
                if hp.size == 0:
                    continue
                p = int(hp[random.randrange(int(hp.size))])
                lo = max(0, p - random.randint(1, 3))
                hi = min(L, p + random.randint(1, 4) + 1)
                if hi - lo < 3:
                    lo = max(0, min(lo, L - 3))
                    hi = min(L, lo + 3)
                if hi - lo < L:
                    if lo > 0:
                        word_mask[b, :lo] = False
                        uk_word_mask[b, :lo] = False
                        word_weights[b, :lo] = 0.0
                    if hi < W:
                        word_mask[b, hi:] = False
                        uk_word_mask[b, hi:] = False
                        word_weights[b, hi:] = 0.0

        return {
            "char_ids": torch.from_numpy(char_ids),
            "char_mask": torch.from_numpy(char_mask),
            "vowel_mask": torch.from_numpy(vowel_mask),
            "upper_mask": torch.from_numpy(upper_mask),
            "word_mask": torch.from_numpy(word_mask),
            "uk_word_mask": torch.from_numpy(uk_word_mask),
            "is_homograph_mask": torch.from_numpy(is_homograph_mask),
            "word_hash_ids": torch.from_numpy(word_hash_ids),
            "ngram_ids": torch.from_numpy(ngram_ids),
            "target_alt_mask": torch.from_numpy(target_alt_mask),
            "word_weights": torch.from_numpy(word_weights),
            "secondary_targets": torch.from_numpy(secondary_targets),
            "morph_targets": torch.from_numpy(morph_targets),
            "isolated_words": False,
        }


class FastLexiconDataset(Dataset):
    """Zero-JSON CSR-backed isolated-word dictionary replay dataset."""

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        words_per_sample: int = 48,
        ghe_aug_prob: float = 0.0,
        word_buckets: int = DEFAULT_WORD_BUCKETS,
        ngram_buckets: int = DEFAULT_NGRAM_BUCKETS,
    ):
        self.a = arrays
        self.n = len(arrays["word_hash"])
        self.words_per_sample = words_per_sample
        self.ghe_aug_prob = ghe_aug_prob
        self.word_buckets = word_buckets
        self.ngram_buckets = ngram_buckets

    def __len__(self) -> int:
        return max(1, self.n // self.words_per_sample)

    def __getitem__(self, idx: int) -> int:
        return idx

    def collate_batch(self, batch_items: list[int]) -> dict[str, torch.Tensor | bool]:
        a = self.a
        B = len(batch_items)
        W = self.words_per_sample
        rng = np.random.default_rng()
        w_idxs = rng.integers(0, self.n, size=(B, W))

        char_offs = a["char_offsets"]
        char_lens = a["char_lens"]
        ng_offs = a["ng_offsets"]
        ng_lens = a["ng_lens"]

        C = int(char_lens[w_idxs].max())
        G = max(1, int(ng_lens[w_idxs].max()))

        char_ids = np.zeros((B, W, C), dtype=np.int64)
        char_mask = np.zeros((B, W, C), dtype=np.bool_)
        vowel_mask = np.zeros((B, W, C), dtype=np.bool_)
        upper_mask = np.zeros((B, W, C), dtype=np.bool_)
        secondary_targets = np.zeros((B, W, C), dtype=np.float32)

        word_mask = np.ones((B, W), dtype=np.bool_)
        uk_word_mask = np.ones((B, W), dtype=np.bool_)
        is_homograph_mask = np.zeros((B, W), dtype=np.bool_)
        word_hash_ids = a["word_hash"][w_idxs].astype(np.int64)
        ngram_ids = np.zeros((B, W, G), dtype=np.int64)
        target_alt_mask = np.zeros((B, W, C + 1), dtype=np.bool_)
        word_weights = np.ones((B, W), dtype=np.float32)
        morph_targets = np.full((B, W, len(MORPH_KEYS)), MORPH_IGNORE_INDEX, dtype=np.int64)

        all_cids = a["char_ids"]
        all_cfl = a["char_flags"]
        all_ng = a["ng_ids"]
        all_a0, all_a1, all_a2 = a["alt0"], a["alt1"], a["alt2"]
        do_ghe = self.ghe_aug_prob > 0.0

        for b in range(B):
            for w_rel in range(W):
                wi = int(w_idxs[b, w_rel])
                cs, ce = int(char_offs[wi]), int(char_offs[wi + 1])
                cl = ce - cs
                aug_done = False
                if cl > 0:
                    c_slice = all_cids[cs:ce]
                    if do_ghe and ((c_slice == _GHE_UP_LO).any() or (c_slice == _GHE_UP_HI).any()) and random.random() < self.ghe_aug_prob:
                        new_c, new_wh, new_ngs = _apply_ghe_aug_word(c_slice, cl, self.word_buckets, self.ngram_buckets)
                        char_ids[b, w_rel, :cl] = new_c
                        word_hash_ids[b, w_rel] = new_wh
                        nl = min(len(new_ngs), G)
                        if nl > 0:
                            ngram_ids[b, w_rel, :nl] = new_ngs[:nl]
                        aug_done = True
                    else:
                        char_ids[b, w_rel, :cl] = c_slice
                    char_mask[b, w_rel, :cl] = True
                    fl = all_cfl[cs:ce]
                    vowel_mask[b, w_rel, :cl] = (fl & 1) != 0
                    upper_mask[b, w_rel, :cl] = (fl & 2) != 0
                    secondary_targets[b, w_rel, :cl] = ((fl & 4) != 0).astype(np.float32)
                if not aug_done:
                    ns, ne = int(ng_offs[wi]), int(ng_offs[wi + 1])
                    nl = ne - ns
                    if nl > 0:
                        ngram_ids[b, w_rel, :nl] = all_ng[ns:ne]
                for av in (int(all_a0[wi]), int(all_a1[wi]), int(all_a2[wi])):
                    if av == _ALT_UNUSED_I8:
                        continue
                    if 0 <= av < C:
                        target_alt_mask[b, w_rel, av] = True

        return {
            "char_ids": torch.from_numpy(char_ids),
            "char_mask": torch.from_numpy(char_mask),
            "vowel_mask": torch.from_numpy(vowel_mask),
            "upper_mask": torch.from_numpy(upper_mask),
            "word_mask": torch.from_numpy(word_mask),
            "uk_word_mask": torch.from_numpy(uk_word_mask),
            "is_homograph_mask": torch.from_numpy(is_homograph_mask),
            "word_hash_ids": torch.from_numpy(word_hash_ids),
            "ngram_ids": torch.from_numpy(ngram_ids),
            "target_alt_mask": torch.from_numpy(target_alt_mask),
            "word_weights": torch.from_numpy(word_weights),
            "secondary_targets": torch.from_numpy(secondary_targets),
            "morph_targets": torch.from_numpy(morph_targets),
            "isolated_words": True,
        }


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Noisy length-bucketed batch sampler: cuts padding FLOPs by 2.5-3x while keeping full randomness."""

    def __init__(self, lengths: np.ndarray, batch_size: int, noise_std: float = 3.0, seed: int = 42):
        self.lengths = lengths.astype(np.float32)
        self.batch_size = batch_size
        self.noise_std = noise_std
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.lengths) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        noisy = self.lengths + rng.normal(0.0, self.noise_std, size=len(self.lengths))
        order = np.argsort(noisy, kind="mergesort")
        n_batches = len(order) // self.batch_size
        order = order[: n_batches * self.batch_size].reshape(n_batches, self.batch_size)
        perm = rng.permutation(n_batches)
        for bi in perm:
            yield order[bi].tolist()


class CudaPrefetcher:
    """Overlaps async H2D copy on a dedicated CUDA stream with GPU compute."""

    def __init__(self, batch_iter: Iterator[dict], device: torch.device):
        self.iter = batch_iter
        self.device = device
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.next_batch: dict | None = None
        self._preload()

    def _preload(self) -> None:
        raw = next(self.iter)
        if self.stream is None:
            self.next_batch = {
                k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                for k, v in raw.items()
            }
            return
        with torch.cuda.stream(self.stream):
            self.next_batch = {
                k: (v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in raw.items()
            }

    def next(self) -> dict:
        if self.stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
        batch = self.next_batch
        assert batch is not None
        if self.stream is not None:
            for v in batch.values():
                if isinstance(v, torch.Tensor):
                    v.record_stream(torch.cuda.current_stream(self.device))
        self._preload()
        return batch
