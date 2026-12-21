"""Zero-PyTorch ONNX Runtime inference for lilstressor-uk (pure NumPy + onnxruntime)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .vocab import (
    ACUTE,
    MAX_NGRAMS_PER_WORD,
    MAX_WORD_CHARS,
    TokenSpan,
    encode_char,
    hash_ngram_ids,
    hash_word_id,
    insert_stress_marks,
    strip_stress_marks,
    tokenize_text,
)

DEFAULT_REPO_ID = "skypro1111/lilstressor-uk"


@dataclass
class WordStressDetail:
    start: int
    end: int
    surface: str
    stress_idx: int | None
    confidence: float
    top2: list[tuple[int, float]]


def chunk_tokens(tokens: list[TokenSpan], max_words: int = 180) -> list[list[TokenSpan]]:
    """Split long token sequences at sentence boundaries without dropping a single token."""
    if len(tokens) <= max_words:
        return [tokens] if tokens else []
    chunks: list[list[TokenSpan]] = []
    start = 0
    n = len(tokens)
    while start < n:
        end = min(start + max_words, n)
        if end < n:
            split_at = -1
            for j in range(end - 1, max(start + max_words // 2, start), -1):
                if tokens[j].surface in (".", "!", "?", ";"):
                    split_at = j + 1
                    break
            if split_at > start:
                end = split_at
        chunks.append(tokens[start:end])
        start = end
    return chunks


def encode_batch_numpy(
    tok_lists: list[list[TokenSpan]],
    max_word_chars: int = MAX_WORD_CHARS,
    word_buckets: int = 65536,
    ngram_buckets: int = 65536,
) -> dict[str, np.ndarray]:
    """Pure-NumPy zero-PyTorch feature encoding & padding identical to PyTorch training."""
    B = len(tok_lists)
    W = max((len(tl) for tl in tok_lists), default=1)
    C = 1
    G = 1

    encoded: list[list[tuple[list[int], list[bool], list[bool], bool, int, list[int]]]] = []
    for tl in tok_lists:
        row = []
        for tok in tl:
            surf = tok.surface[:max_word_chars]
            cids = [encode_char(ch) for ch in surf]
            vset = set(tok.vowel_indices)
            vmask = [i in vset for i in range(len(surf))]
            umask = [ch.isupper() for ch in surf]
            wh = hash_word_id(tok.surface, word_buckets) if tok.is_uk_word else 0
            ngs = hash_ngram_ids(tok.surface, ngram_buckets)[:MAX_NGRAMS_PER_WORD] if tok.is_uk_word else []
            if len(cids) > C:
                C = len(cids)
            if len(ngs) > G:
                G = len(ngs)
            row.append((cids, vmask, umask, tok.is_uk_word, wh, ngs))
        encoded.append(row)

    char_ids = np.zeros((B, W, C), dtype=np.int64)
    char_mask = np.zeros((B, W, C), dtype=np.bool_)
    vowel_mask = np.zeros((B, W, C), dtype=np.bool_)
    upper_mask = np.zeros((B, W, C), dtype=np.bool_)
    word_mask = np.zeros((B, W), dtype=np.bool_)
    uk_word_mask = np.zeros((B, W), dtype=np.bool_)
    word_hash_ids = np.zeros((B, W), dtype=np.int64)
    ngram_ids = np.zeros((B, W, G), dtype=np.int64)

    for b, row in enumerate(encoded):
        for w, (cids, vmask, umask, is_uk, wh, ngs) in enumerate(row):
            word_mask[b, w] = True
            uk_word_mask[b, w] = is_uk
            word_hash_ids[b, w] = wh
            cl = len(cids)
            if cl > 0:
                char_ids[b, w, :cl] = cids
                char_mask[b, w, :cl] = True
                vowel_mask[b, w, :cl] = vmask
                upper_mask[b, w, :cl] = umask
            if ngs:
                ngram_ids[b, w, : len(ngs)] = ngs

    return {
        "char_ids": char_ids,
        "char_mask": char_mask,
        "vowel_mask": vowel_mask,
        "upper_mask": upper_mask,
        "word_mask": word_mask,
        "uk_word_mask": uk_word_mask,
        "word_hash_ids": word_hash_ids,
        "ngram_ids": ngram_ids,
    }


def decode_chunk_logits(
    tokens: list[TokenSpan],
    logits_np: np.ndarray,
    include_monosyllables: bool = False,
) -> tuple[list[int], list[WordStressDetail]]:
    """Convert per-token logits [W, C+1] into plain-text vowel offsets + per-word details."""
    C = logits_np.shape[1] - 1
    stress_positions: list[int] = []
    details: list[WordStressDetail] = []

    for wi, tok in enumerate(tokens):
        if not tok.is_uk_word or not tok.vowel_indices:
            continue
        vi = [v for v in tok.vowel_indices if v < C]
        if not vi:
            continue

        row = logits_np[wi]
        allow_no_stress = tok.hyphen_adjacent or (len(vi) == 1)
        cand_cols = list(vi) + ([C] if allow_no_stress else [])
        cand_vals = np.array([row[c] for c in cand_cols], dtype=np.float64)
        cand_vals -= cand_vals.max()
        probs = np.exp(cand_vals)
        probs /= probs.sum()

        order = np.argsort(-probs)
        best_col = cand_cols[int(order[0])]
        best_prob = float(probs[int(order[0])])
        top2 = [
            (-1 if cand_cols[int(idx)] == C else cand_cols[int(idx)], float(probs[int(idx)]))
            for idx in order[:2]
        ]

        pred_idx = -1 if best_col == C else best_col
        should_mark = pred_idx >= 0 and (len(vi) >= 2 or tok.hyphen_adjacent or include_monosyllables)
        if should_mark:
            stress_positions.append(tok.start + pred_idx)

        details.append(
            WordStressDetail(
                start=tok.start,
                end=tok.end,
                surface=tok.surface,
                stress_idx=pred_idx if should_mark else None,
                confidence=best_prob,
                top2=top2,
            )
        )

    return stress_positions, details


class OnnxStressor:
    """Zero-PyTorch CPU/ONNX Runtime inference for lilstressor-uk (~8.6 ms/sentence on 1 thread)."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        word_buckets: int = 65536,
        ngram_buckets: int = 65536,
        max_word_chars: int = MAX_WORD_CHARS,
        max_seq_words: int = 256,
        threads: int = 1,
        providers: list[str] | None = None,
    ):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=providers or ["CPUExecutionProvider"],
        )
        self.word_buckets = int(word_buckets)
        self.ngram_buckets = int(ngram_buckets)
        self.max_word_chars = int(max_word_chars)
        self.max_seq_words = int(max_seq_words)

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str | Path = DEFAULT_REPO_ID,
        *,
        filename: str = "model.onnx",
        threads: int = 1,
        providers: list[str] | None = None,
        revision: str | None = None,
    ) -> "OnnxStressor":
        """Load from a local directory/file or download from Hugging Face Hub."""
        p = Path(repo_or_dir)
        cfg: dict = {}
        if p.is_file():
            onnx_path = p
            cfg_p = p.parent / "config.json"
            if cfg_p.exists():
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        elif p.is_dir():
            onnx_path = p / filename
            cfg_p = p / "config.json"
            if cfg_p.exists():
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        else:
            from huggingface_hub import hf_hub_download

            onnx_path = Path(hf_hub_download(str(repo_or_dir), filename=filename, revision=revision))
            try:
                cfg_p = Path(hf_hub_download(str(repo_or_dir), filename="config.json", revision=revision))
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            except Exception:
                cfg = {}

        return cls(
            onnx_path,
            word_buckets=cfg.get("word_buckets", 65536),
            ngram_buckets=cfg.get("ngram_buckets", 65536),
            max_word_chars=cfg.get("max_word_chars", MAX_WORD_CHARS),
            max_seq_words=cfg.get("max_seq_words", 256),
            threads=threads,
            providers=providers,
        )

    def predict_word_logits(self, tokens: list[TokenSpan]) -> np.ndarray:
        if not tokens:
            return np.zeros((0, 2), dtype=np.float32)
        feeds = encode_batch_numpy(
            [tokens],
            max_word_chars=self.max_word_chars,
            word_buckets=self.word_buckets,
            ngram_buckets=self.ngram_buckets,
        )
        (stress_logits,) = self.sess.run(["stress_logits"], feeds)
        return stress_logits[0]

    def stress_text(
        self,
        text: str,
        *,
        mark: str = ACUTE,
        before_vowel: bool = False,
        strip_existing: bool = True,
        include_monosyllables: bool = False,
        return_details: bool = False,
    ) -> str | tuple[str, list[WordStressDetail]]:
        clean = strip_stress_marks(text) if strip_existing else text
        tokens = tokenize_text(clean)
        if not tokens:
            return (clean, []) if return_details else clean
        chunks = chunk_tokens(tokens, max_words=min(180, self.max_seq_words))
        all_pos: list[int] = []
        all_details: list[WordStressDetail] = []
        for ch in chunks:
            logits = self.predict_word_logits(ch)
            pos, det = decode_chunk_logits(ch, logits, include_monosyllables=include_monosyllables)
            all_pos.extend(pos)
            all_details.extend(det)
        stressed = insert_stress_marks(clean, all_pos, mark=mark, before_vowel=before_vowel)
        return (stressed, all_details) if return_details else stressed

    def stress(self, text: str, **kwargs) -> str:
        """Shorthand alias for `stress_text(text)`."""
        return self.stress_text(text, **kwargs)  # type: ignore[return-value]

    def analyze(self, text: str, **kwargs) -> dict:
        """Return `{'text': stressed, 'words': [...]}` with per-word probabilities & top-2 alternatives."""
        stressed, details = self.stress_text(text, return_details=True, **kwargs)
        return {
            "text": stressed,
            "words": [
                {
                    "start": d.start,
                    "end": d.end,
                    "surface": d.surface,
                    "stress_idx": d.stress_idx,
                    "confidence": round(d.confidence, 4),
                    "top2": [(idx, round(p, 4)) for idx, p in d.top2],
                }
                for d in details
            ],
        }

    def stress_batch(
        self,
        texts: list[str],
        *,
        mark: str = ACUTE,
        before_vowel: bool = False,
        strip_existing: bool = True,
        include_monosyllables: bool = False,
    ) -> list[str]:
        if not texts:
            return []
        cleans = [strip_stress_marks(t) if strip_existing else t for t in texts]
        tok_lists = [tokenize_text(c) for c in cleans]
        max_w = min(180, self.max_seq_words)
        if any(len(tl) == 0 or len(tl) > max_w for tl in tok_lists):
            return [
                self.stress_text(
                    c, mark=mark, before_vowel=before_vowel, strip_existing=False, include_monosyllables=include_monosyllables
                )  # type: ignore[misc]
                for c in cleans
            ]
        feeds = encode_batch_numpy(
            tok_lists,
            max_word_chars=self.max_word_chars,
            word_buckets=self.word_buckets,
            ngram_buckets=self.ngram_buckets,
        )
        (logits,) = self.sess.run(["stress_logits"], feeds)
        out: list[str] = []
        for b, (c, tl) in enumerate(zip(cleans, tok_lists)):
            pos, _ = decode_chunk_logits(tl, logits[b, : len(tl)], include_monosyllables=include_monosyllables)
            out.append(insert_stress_marks(c, pos, mark=mark, before_vowel=before_vowel))
        return out
