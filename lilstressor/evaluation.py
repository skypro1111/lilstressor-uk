"""Comprehensive evaluation metrics for UkrainianStressor (overall, per-kind, gold, OOV, round-trip)."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch

from .data import collate_stressor_batch, encode_tokens_for_inference
from .infer import _decode_chunk_logits
from .model import UkrainianStressor
from .vocab import ACUTE, insert_stress_marks, strip_stress_marks, tokenize_text


def macro_f1_heteronyms(table: dict[str, dict[int, list[int]]]) -> tuple[float, int]:
    """UNLP 2025 Macro-F1 (benchmark/accuracy.py DatasetAccuracy.compute_averages) over a table
    form -> gold stress idx -> [predicted idx, ...]. Forms with < 2 gold variants are skipped.
    Returns (mean over forms of the mean per-variant F1, number of forms scored)."""
    per_form = []
    for variants in table.values():
        if len(variants) < 2:
            continue
        f1s = []
        for gold, preds in variants.items():
            tp = sum(p == gold for p in preds)
            fn = len(preds) - tp
            fp = sum(p == gold for other, op in variants.items() if other != gold for p in op)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        per_form.append(sum(f1s) / len(f1s))
    return (sum(per_form) / len(per_form) if per_form else 0.0), len(per_form)


@torch.inference_mode()
def evaluate_rows(
    model: UkrainianStressor,
    rows: list[dict],
    device: str | torch.device = "cpu",
    batch_size: int = 128,
    heldout_surfaces: set[str] | None = None,
    max_error_samples: int = 30,
) -> dict[str, Any]:
    """Evaluate model end-to-end on Phase 1 rows (val, test, or gold_homographs).

    Scores every multi-syllabic non-masked word in `row["words"]`:
      - `correct_alts`: predicted vowel index is in `w["stress_alts"]` (handles double_norm fairly!)
      - `correct_exact`: predicted vowel index equals `w["stress_idx"]`
      - Tracks separate accuracy for:
        * overall_multisyllabic
        * per kind (`unambig`, `double_norm`, `gram_homograph`, `lex_homograph`, `oov`)
        * gold_targets_all / gold_targets_unanimous / gold_targets_adjudicated
        * heldout_oov (when `heldout_surfaces` provided)
        * sentence_em (all scored multi-syllabic words in the sentence correct)
        * roundtrip_ok_pct
    """
    dev = torch.device(device)
    was_training = model.training
    model.eval()
    cfg = model.cfg

    # Pre-tokenize all rows
    tok_lists = [tokenize_text(r["text"])[: cfg.max_seq_words] for r in rows]

    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [correct, total]
    sent_ok = 0
    sent_total = 0
    rt_ok = 0
    errors: list[dict] = []
    het_table: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))

    def add_stat(key: str, ok: bool) -> None:
        totals[key][1] += 1
        if ok:
            totals[key][0] += 1

    for start in range(0, len(rows), batch_size):
        chunk_rows = rows[start : start + batch_size]
        chunk_toks = tok_lists[start : start + batch_size]
        feats = [
            encode_tokens_for_inference(
                tl,
                max_word_chars=cfg.max_word_chars,
                word_buckets=cfg.word_buckets,
                ngram_buckets=cfg.ngram_buckets,
            )
            for tl in chunk_toks
        ]
        batch = collate_stressor_batch(feats, include_targets=False)
        dev_batch = {
            k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }
        logits = model(
            char_ids=dev_batch["char_ids"],
            char_mask=dev_batch["char_mask"],
            vowel_mask=dev_batch["vowel_mask"],
            upper_mask=dev_batch["upper_mask"],
            word_mask=dev_batch["word_mask"],
            uk_word_mask=dev_batch["uk_word_mask"],
            word_hash_ids=dev_batch["word_hash_ids"],
            ngram_ids=dev_batch["ngram_ids"],
            isolated_words=False,
            return_morph=False,
        )["stress_logits"].float().cpu().numpy()

        for b, (r, tl) in enumerate(zip(chunk_rows, chunk_toks)):
            text = r["text"]
            pos_list, _ = _decode_chunk_logits(tl, logits[b, : len(tl)], include_monosyllables=False)
            rendered = insert_stress_marks(text, pos_list, mark=ACUTE)
            if strip_stress_marks(rendered) == text:
                rt_ok += 1

            pos_set = set(pos_list)
            row_all_ok = True
            row_has_scored = False

            for w in r.get("words", []):
                if w.get("label_source") == "masked" or w.get("stress_idx") is None:
                    continue
                if len(w.get("vowel_indices", [])) < 2:
                    continue

                ws, we = w["start"], w["end"]
                # Predicted vowel char positions falling inside this Phase 1 word span
                pred_rel = sorted(p - ws for p in pos_set if ws <= p < we)
                alts = w.get("stress_alts") or [w["stress_idx"]]
                ok = len(pred_rel) == 1 and pred_rel[0] in alts
                exact_ok = len(pred_rel) == 1 and pred_rel[0] == w["stress_idx"]

                row_has_scored = True
                if not ok:
                    row_all_ok = False

                kind = w.get("kind", "unambig")
                add_stat("overall_multisyllabic", ok)
                add_stat("overall_exact_primary", exact_ok)
                add_stat(f"kind:{kind}", ok)
                add_stat(f"source:{r.get('source', 'unknown')}", ok)

                if w.get("gold_target"):
                    form = w["surface"].lower().replace("’", "'").replace("ʼ", "'")
                    het_table[form][int(w["stress_idx"])].append(pred_rel[0] if len(pred_rel) == 1 else -1)
                    add_stat("gold_targets_all", ok)
                    if w.get("gold_adjudicated"):
                        add_stat("gold_targets_adjudicated", ok)
                    else:
                        add_stat("gold_targets_unanimous", ok)
                    add_stat(f"gold_kind:{kind}", ok)

                if heldout_surfaces is not None and w["surface"].lower().replace("’", "'").replace("ʼ", "'") in heldout_surfaces:
                    add_stat("heldout_oov", ok)

                if not ok and len(errors) < max_error_samples and kind in ("lex_homograph", "gram_homograph", "oov"):
                    errors.append(
                        {
                            "id": r.get("id"),
                            "surface": w["surface"],
                            "kind": kind,
                            "pred_rel": pred_rel,
                            "target_alts": alts,
                            "text": text[:160],
                        }
                    )

            if row_has_scored:
                sent_total += 1
                if row_all_ok:
                    sent_ok += 1

    if was_training:
        model.train()

    metrics: dict[str, Any] = {
        "rows": len(rows),
        "roundtrip_pct": round(100.0 * rt_ok / max(len(rows), 1), 4),
        "sentence_em": round(sent_ok / max(sent_total, 1), 5),
        "sentence_em_n": sent_total,
    }
    for k, (c, n) in sorted(totals.items()):
        metrics[k] = {"acc": round(c / max(n, 1), 5), "ok": c, "n": n}
    if het_table:
        f1, n_forms = macro_f1_heteronyms(het_table)
        metrics["gold_macro_f1"] = {"f1": round(f1, 5), "forms": n_forms}
    metrics["error_samples"] = errors
    return metrics
