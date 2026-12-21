#!/usr/bin/env python3
"""Evaluate UkrainianStressor (PyTorch/ONNX) on the official ACL UNLP 2025
`lang-uk/ukrainian-tts-preprocessing` Ukrainian Lexical Stress Benchmark (1,026 sentences).

STRICT EVALUATION-ONLY BENCHMARK — never included in any training split.
Also supports `--check-leakage <train.jsonl.zst>` to verify zero overlap with training data.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stressor.benchmarks.unlp2025.benchmark.accuracy import DatasetAccuracy  # noqa: E402
from stressor.benchmarks.unlp2025.benchmark.sentence_stress_evaluator import (  # noqa: E402
    evaluate_stress_sentence_level,
)
from lilstressor.infer import OnnxStressor, Stressor  # noqa: E402
from lilstressor.vocab import UK_LETTERS  # noqa: E402

BENCH_CSV = ROOT / "stressor" / "benchmarks" / "unlp2025" / "data" / "lexical_stress_dataset.csv"


def norm_key(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch in UK_LETTERS)


def load_benchmark() -> list[tuple[str, str]]:
    rows = []
    with open(BENCH_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((r["StressedSentence"], r["Source"]))
    return rows


def check_train_leakage(rows: list[tuple[str, str]], train_path: Path) -> set[int]:
    import zstandard

    bench_norms = {norm_key(s.replace("+", "")): i for i, (s, _) in enumerate(rows)}
    leaked: set[int] = set()
    opener = open(train_path, "rb") if str(train_path).endswith(".zst") else open(train_path, encoding="utf-8")
    if str(train_path).endswith(".zst"):
        with opener as fin:
            with zstandard.ZstdDecompressor().stream_reader(fin) as reader:
                for line in io.TextIOWrapper(reader, encoding="utf-8"):
                    t = json.loads(line)["text"]
                    nk = norm_key(t)
                    if nk in bench_norms:
                        leaked.add(bench_norms[nk])
    else:
        with opener as fin:
            for line in fin:
                t = json.loads(line)["text"]
                nk = norm_key(t)
                if nk in bench_norms:
                    leaked.add(bench_norms[nk])
    return leaked


def run_eval(rows: list[tuple[str, str]], stressify_fn, label: str, skip_indices: set[int] | None = None) -> dict:
    t0 = time.perf_counter()
    overall = DatasetAccuracy()
    overall_n = 0
    by_src: dict[str, DatasetAccuracy] = {}
    by_src_n: Counter = Counter()
    err_examples = []

    for idx, (ref, src) in enumerate(rows):
        if skip_indices and idx in skip_indices:
            continue
        plain = ref.replace("+", "")
        pred = stressify_fn(plain)
        sa = evaluate_stress_sentence_level(ref, pred, raise_on_mismatch=False, ignore_mismatch=True)
        if sa is None:
            continue
        overall.update_with_sentence(sa)
        overall_n += 1
        by_src.setdefault(src, DatasetAccuracy()).update_with_sentence(sa)
        by_src_n[src] += 1
        if not sa.is_sentence_correct() and len(err_examples) < 15:
            err_examples.append((src, ref, pred))

    dt = time.perf_counter() - t0
    res = {k: float(v) for k, v in overall.compute_averages(overall_n).items()}
    print(f"\n=== UNLP 2025 Benchmark: {label} ({overall_n} sents, {dt:.2f}s) ===")
    print(f"  Sentence Accuracy          : {res['sentence_accuracy']*100:6.2f}%")
    print(f"  Word Accuracy              : {res['word_accuracy']*100:6.2f}%")
    print(f"  Unambiguous Words Accuracy : {res['unambiguous_accuracy']*100:6.2f}%")
    print(f"  Heteronym Accuracy         : {res['heteronym_accuracy']*100:6.2f}%")
    print(f"  Macro-Avg F1 (Heteronyms)  : {res['macro_average_f1_across_heteronyms']*100:6.2f}%")
    by_src_out = {}
    for src, acc in sorted(by_src.items()):
        d = {k: float(v) for k, v in acc.compute_averages(by_src_n[src]).items()}
        by_src_out[src] = d
        print(
            f"    [{src:6s} n={by_src_n[src]:3d}] sent={d['sentence_accuracy']*100:5.2f}% "
            f"word={d['word_accuracy']*100:5.2f}% het={d['heteronym_accuracy']*100:5.2f}% "
            f"unamb={d['unambiguous_accuracy']*100:5.2f}%"
        )
    return {
        "label": label,
        "n_sentences": overall_n,
        "metrics": res,
        "by_source": by_src_out,
        "sample_errors": err_examples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[], help="PyTorch checkpoint(s) to evaluate")
    ap.add_argument("--onnx", default="", help="Optional ONNX path (requires --ckpt for config)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--baseline-uws", action="store_true", help="Also score ukrainian_word_stress baseline")
    ap.add_argument("--check-leakage", default="", help="Optional train.jsonl(.zst) path to check overlap")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    rows = load_benchmark()
    print(f"Loaded UNLP 2025 Lexical Stress Benchmark: {len(rows)} sentences ({dict(Counter(s for _, s in rows))})")

    leaked: set[int] = set()
    if args.check_leakage:
        leaked = check_train_leakage(rows, Path(args.check_leakage))
        print(f"Train overlap check ({args.check_leakage}): {len(leaked)} / {len(rows)} sentences overlap")

    results = []
    if args.baseline_uws:
        from ukrainian_word_stress import OnAmbiguity, Stressifier

        uws = Stressifier(stress_symbol="+", on_ambiguity=OnAmbiguity.First)
        results.append(run_eval(rows, uws, "ukrainian_word_stress (Stanza+Dict)"))

    for ckpt in args.ckpt:
        s = Stressor.from_checkpoint(ckpt, device=args.device)
        fn = lambda txt, _s=s: _s.stress_text(txt, mark="+")
        results.append(run_eval(rows, fn, f"PyTorch: {ckpt}"))
        if leaked:
            results.append(run_eval(rows, fn, f"PyTorch (0-overlap): {ckpt}", skip_indices=leaked))

    if args.onnx:
        assert args.ckpt, "--onnx requires --ckpt for model config"
        import torch

        ck = torch.load(args.ckpt[0], map_location="cpu", weights_only=False)
        from lilstressor.model import StressorConfig

        cfg = StressorConfig(**ck["config"])
        os_m = OnnxStressor(args.onnx, cfg=cfg, intra_op_threads=4)
        fn = lambda txt, _s=os_m: _s.stress_text(txt, mark="+")
        results.append(run_eval(rows, fn, f"ONNX: {args.onnx}"))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(results, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"\nSaved report -> {args.out}")


if __name__ == "__main__":
    main()
