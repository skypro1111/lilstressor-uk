"""Streaming/indexed dataset loader for Phase 1 JSONL and .jsonl.zst files + Lexicon Replay.

Handles:
  - Direct reading of plain `.jsonl` OR compressed `.jsonl.zst` (no disk decompression needed!).
  - Exact alignment of Phase 1 word spans (including hyphenated compounds like «все-таки» split
    cleanly onto zero-dictionary inference tokens `[все, -, таки]`).
  - LexiconReplayDataset packing isolated dictionary wordforms with `isolated_words=True`.
"""
from __future__ import annotations

import io
import json
import random
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import Dataset

from .taxonomy import DEFAULT_KIND_WEIGHTS, KIND_TO_ID, MORPH_IGNORE_INDEX, MORPH_KEYS, encode_morph
from .vocab import (
    DEFAULT_NGRAM_BUCKETS,
    DEFAULT_WORD_BUCKETS,
    MAX_NGRAMS_PER_WORD,
    MAX_WORD_CHARS,
    TokenSpan,
    encode_char,
    hash_ngram_ids,
    hash_word_id,
    tokenize_text,
)


def open_jsonl_text(path: str | Path) -> Iterator[str]:
    """Yield lines from `.jsonl` or `.jsonl.zst` transparently."""
    p = Path(path)
    if p.suffix == ".zst":
        import zstandard as zstd

        with open(p, "rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8")
                for line in text_stream:
                    if line.strip():
                        yield line
    else:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield line


def load_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    rows = []
    for line in open_jsonl_text(path):
        rows.append(json.loads(line))
        if limit is not None and len(rows) >= limit:
            break
    return rows


def encode_tokens_for_inference(
    tokens: list[TokenSpan],
    max_word_chars: int = MAX_WORD_CHARS,
    word_buckets: int = DEFAULT_WORD_BUCKETS,
    ngram_buckets: int = DEFAULT_NGRAM_BUCKETS,
) -> dict:
    """Featurize a tokenized sentence with ZERO external tools."""
    W = len(tokens)
    char_ids = []
    char_lens = []
    vowel_pos_list = []
    upper_pos_list = []
    uk_mask = []
    word_hashes = []
    ngram_list = []

    for tok in tokens:
        surf = tok.surface[:max_word_chars]
        c_ids = [encode_char(ch) for ch in surf]
        char_ids.append(c_ids)
        char_lens.append(len(c_ids))
        vowel_pos_list.append([i for i in tok.vowel_indices if i < max_word_chars] if tok.is_uk_word else [])
        upper_pos_list.append([i for i, ch in enumerate(surf) if ch.isupper()])
        uk_mask.append(tok.is_uk_word)
        if tok.is_uk_word:
            word_hashes.append(hash_word_id(tok.surface, word_buckets))
            ngram_list.append(hash_ngram_ids(tok.surface, ngram_buckets))
        else:
            word_hashes.append(0)
            ngram_list.append([])

    return {
        "W": W,
        "char_ids": char_ids,
        "char_lens": char_lens,
        "vowel_pos_list": vowel_pos_list,
        "upper_pos_list": upper_pos_list,
        "uk_mask": uk_mask,
        "word_hashes": word_hashes,
        "ngram_list": ngram_list,
    }


def align_row_to_tokens(
    row: dict,
    kind_weights: dict[str, float] = DEFAULT_KIND_WEIGHTS,
    max_word_chars: int = MAX_WORD_CHARS,
    max_seq_words: int = 256,
    word_buckets: int = DEFAULT_WORD_BUCKETS,
    ngram_buckets: int = DEFAULT_NGRAM_BUCKETS,
) -> dict:
    """Align a Phase 1 sentence JSONL row onto zero-dict `tokenize_text(text)` spans."""
    text = row["text"]
    tokens = tokenize_text(text)[:max_seq_words]
    feats = encode_tokens_for_inference(tokens, max_word_chars, word_buckets, ngram_buckets)

    # Index Phase 1 words by exact (start, end) and also keep enclosing spans for hyphenated words
    p1_exact: dict[tuple[int, int], dict] = {}
    p1_hyphen: list[dict] = []
    for w in row.get("words", []):
        p1_exact[(w["start"], w["end"])] = w
        if "-" in w["surface"]:
            p1_hyphen.append(w)

    target_alts: list[list[int]] = []   # per token: list of char indices or -1 for NO_STRESS; [] = masked/ignored
    weights: list[float] = []
    sec_targets: list[list[int]] = []
    morph_targets: list[list[int]] = []
    kind_ids: list[int] = []

    empty_m = [MORPH_IGNORE_INDEX] * len(MORPH_KEYS)

    for tok in tokens:
        if not tok.is_uk_word:
            target_alts.append([])
            weights.append(0.0)
            sec_targets.append([])
            morph_targets.append(empty_m)
            kind_ids.append(-1)
            continue

        w = p1_exact.get((tok.start, tok.end))
        if w is not None:
            lsrc = w.get("label_source", "masked")
            kind = w.get("kind", "unambig")
            kind_ids.append(KIND_TO_ID.get(kind, -1))
            morph_targets.append(encode_morph(w.get("morph")))
            if lsrc == "masked" or w.get("stress_idx") is None:
                target_alts.append([])
                weights.append(0.0)
                sec_targets.append([])
            else:
                alts = [a for a in w.get("stress_alts", [w["stress_idx"]]) if a == -1 or a < max_word_chars]
                if not alts:
                    target_alts.append([])
                    weights.append(0.0)
                else:
                    target_alts.append(alts)
                    weights.append(float(kind_weights.get(kind, 1.0)))
                sec_targets.append([i for i in w.get("secondary_indices", []) if i < max_word_chars])
        else:
            # Check if token is a sub-part of a hyphenated Phase 1 word (e.g. «все-таки»)
            parent = None
            for hw in p1_hyphen:
                if hw["start"] <= tok.start and tok.end <= hw["end"]:
                    parent = hw
                    break
            if parent is None or parent.get("label_source") == "masked" or parent.get("stress_idx") is None:
                target_alts.append([])
                weights.append(0.0)
                sec_targets.append([])
                morph_targets.append(empty_m)
                kind_ids.append(-1)
            else:
                kind = parent.get("kind", "unambig")
                kind_ids.append(KIND_TO_ID.get(kind, -1))
                morph_targets.append(encode_morph(parent.get("morph")))
                rel_offset = tok.start - parent["start"]
                tok_len = tok.end - tok.start
                parent_alts = parent.get("stress_alts", [parent["stress_idx"]])
                local_alts = []
                for pa in parent_alts:
                    if pa >= 0 and rel_offset <= pa < rel_offset + tok_len:
                        la = pa - rel_offset
                        if la < max_word_chars:
                            local_alts.append(la)
                # If none of the parent's stresses fall inside this hyphen-part, this part is NO_STRESS (-1)
                if not local_alts:
                    local_alts = [-1]
                target_alts.append(local_alts)
                weights.append(float(kind_weights.get(kind, 1.0)))
                local_sec = [
                    ps - rel_offset
                    for ps in parent.get("secondary_indices", [])
                    if rel_offset <= ps < rel_offset + tok_len and (ps - rel_offset) < max_word_chars
                ]
                sec_targets.append(local_sec)

    feats["target_alts"] = target_alts
    feats["weights"] = weights
    feats["sec_targets"] = sec_targets
    feats["morph_targets"] = morph_targets
    feats["kind_ids"] = kind_ids
    feats["isolated_words"] = False
    return feats


class StressorSentenceDataset(Dataset):
    """In-memory indexed dataset of Phase 1 sentence rows (compact raw dicts, featurized on the fly)."""

    def __init__(
        self,
        path: str | Path,
        kind_weights: dict[str, float] = DEFAULT_KIND_WEIGHTS,
        max_word_chars: int = MAX_WORD_CHARS,
        max_seq_words: int = 256,
        word_buckets: int = DEFAULT_WORD_BUCKETS,
        ngram_buckets: int = DEFAULT_NGRAM_BUCKETS,
        limit: int | None = None,
        rows: list[dict] | None = None,
    ):
        self.rows = rows if rows is not None else load_jsonl(path, limit=limit)
        self.kind_weights = kind_weights
        self.max_word_chars = max_word_chars
        self.max_seq_words = max_seq_words
        self.word_buckets = word_buckets
        self.ngram_buckets = ngram_buckets

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return align_row_to_tokens(
            self.rows[idx],
            kind_weights=self.kind_weights,
            max_word_chars=self.max_word_chars,
            max_seq_words=self.max_seq_words,
            word_buckets=self.word_buckets,
            ngram_buckets=self.ngram_buckets,
        )


class LexiconReplayDataset(Dataset):
    """Packs isolated dictionary wordforms from `lexicon_train.jsonl(.zst)` into pseudo-sentences.

    Each item returns `words_per_sample` independent dictionary forms with `isolated_words=True`
    so the model memorizes all 2.75M Ukrainian exceptions into its hash + char encoder without
    contaminating sentence-level Transformer context!
    """

    def __init__(
        self,
        path: str | Path,
        words_per_sample: int = 48,
        max_word_chars: int = MAX_WORD_CHARS,
        word_buckets: int = DEFAULT_WORD_BUCKETS,
        ngram_buckets: int = DEFAULT_NGRAM_BUCKETS,
        limit: int | None = None,
    ):
        # Compact storage: tuple(surface, stress_alts_tuple, sec_tuple, kind_id)
        entries = []
        for line in open_jsonl_text(path):
            r = json.loads(line)
            s = r["surface"]
            alts = tuple(a for a in r["stress_alts"] if a < max_word_chars)
            if not alts:
                continue
            sec = tuple(a for a in r.get("secondary_indices", []) if a < max_word_chars)
            kid = KIND_TO_ID.get(r.get("kind", "unambig"), 2)
            entries.append((s, alts, sec, kid))
            if limit is not None and len(entries) >= limit:
                break
        self.entries = entries
        self.words_per_sample = words_per_sample
        self.max_word_chars = max_word_chars
        self.word_buckets = word_buckets
        self.ngram_buckets = ngram_buckets

    def __len__(self) -> int:
        return max(1, len(self.entries) // self.words_per_sample)

    def __getitem__(self, idx: int) -> dict:
        n = len(self.entries)
        rng = random.Random()
        chosen = [self.entries[rng.randrange(n)] for _ in range(self.words_per_sample)]

        tokens = []
        target_alts = []
        weights = []
        sec_targets = []
        morph_targets = []
        kind_ids = []
        empty_m = [MORPH_IGNORE_INDEX] * len(MORPH_KEYS)

        for surf, alts, sec, kid in chosen:
            # 10% title-case augmentation so capitalized sentence-initial rare words are learned too
            if rng.random() < 0.10:
                surf_use = surf[:1].upper() + surf[1:]
            else:
                surf_use = surf
            vi = [i for i, ch in enumerate(surf_use) if ch in "аеєиіїоуюяАЕЄИІЇОУЮЯ"]
            tokens.append(TokenSpan(start=0, end=len(surf_use), surface=surf_use, is_uk_word=True, vowel_indices=vi))
            target_alts.append(list(alts))
            weights.append(1.0)
            sec_targets.append(list(sec))
            morph_targets.append(empty_m)
            kind_ids.append(kid)

        feats = encode_tokens_for_inference(tokens, self.max_word_chars, self.word_buckets, self.ngram_buckets)
        feats["target_alts"] = target_alts
        feats["weights"] = weights
        feats["sec_targets"] = sec_targets
        feats["morph_targets"] = morph_targets
        feats["kind_ids"] = kind_ids
        feats["isolated_words"] = True
        return feats


def collate_stressor_batch(items: list[dict], include_targets: bool = True) -> dict[str, torch.Tensor | bool]:
    """Pad a list of featurized sentences into rectangular PyTorch tensors."""
    B = len(items)
    W = max(max((it["W"] for it in items), default=1), 1)
    C = max(max((l for it in items for l in it["char_lens"]), default=1), 1)
    G = max(max((len(ng) for it in items for ng in it["ngram_list"]), default=1), 1)
    G = min(G, MAX_NGRAMS_PER_WORD)

    char_ids = torch.zeros((B, W, C), dtype=torch.long)
    char_mask = torch.zeros((B, W, C), dtype=torch.bool)
    vowel_mask = torch.zeros((B, W, C), dtype=torch.bool)
    upper_mask = torch.zeros((B, W, C), dtype=torch.bool)
    word_mask = torch.zeros((B, W), dtype=torch.bool)
    uk_word_mask = torch.zeros((B, W), dtype=torch.bool)
    word_hash_ids = torch.zeros((B, W), dtype=torch.long)
    ngram_ids = torch.zeros((B, W, G), dtype=torch.long)

    for b, it in enumerate(items):
        for w in range(it["W"]):
            word_mask[b, w] = True
            uk_word_mask[b, w] = it["uk_mask"][w]
            word_hash_ids[b, w] = it["word_hashes"][w]
            cids = it["char_ids"][w]
            cl = len(cids)
            if cl > 0:
                char_ids[b, w, :cl] = torch.tensor(cids, dtype=torch.long)
                char_mask[b, w, :cl] = True
            for vp in it["vowel_pos_list"][w]:
                if vp < C:
                    vowel_mask[b, w, vp] = True
            for up in it["upper_pos_list"][w]:
                if up < C:
                    upper_mask[b, w, up] = True
            ngs = it["ngram_list"][w][:G]
            if ngs:
                ngram_ids[b, w, : len(ngs)] = torch.tensor(ngs, dtype=torch.long)

    batch: dict[str, torch.Tensor | bool] = {
        "char_ids": char_ids,
        "char_mask": char_mask,
        "vowel_mask": vowel_mask,
        "upper_mask": upper_mask,
        "word_mask": word_mask,
        "uk_word_mask": uk_word_mask,
        "word_hash_ids": word_hash_ids,
        "ngram_ids": ngram_ids,
        "isolated_words": bool(items[0].get("isolated_words", False)) if items else False,
    }

    if include_targets:
        target_alt_mask = torch.zeros((B, W, C + 1), dtype=torch.bool)
        word_weights = torch.zeros((B, W), dtype=torch.float32)
        secondary_targets = torch.zeros((B, W, C), dtype=torch.float32)
        morph_targets = torch.full((B, W, len(MORPH_KEYS)), MORPH_IGNORE_INDEX, dtype=torch.long)
        kind_ids = torch.full((B, W), -1, dtype=torch.long)

        for b, it in enumerate(items):
            for w in range(it["W"]):
                alts = it["target_alts"][w]
                wt = it["weights"][w]
                if alts and wt > 0.0:
                    for a in alts:
                        col = C if a == -1 else a
                        if 0 <= col <= C:
                            target_alt_mask[b, w, col] = True
                    word_weights[b, w] = wt
                for sp in it["sec_targets"][w]:
                    if 0 <= sp < C:
                        secondary_targets[b, w, sp] = 1.0
                morph_targets[b, w] = torch.tensor(it["morph_targets"][w], dtype=torch.long)
                kind_ids[b, w] = it["kind_ids"][w]

        batch["target_alt_mask"] = target_alt_mask
        batch["word_weights"] = word_weights
        batch["secondary_targets"] = secondary_targets
        batch["morph_targets"] = morph_targets
        batch["kind_ids"] = kind_ids

    return batch
