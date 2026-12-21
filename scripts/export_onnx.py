#!/usr/bin/env python3
"""Export inference-only UkrainianStressor to ONNX, verify parity, and benchmark CPU latency."""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lilstressor.data import collate_stressor_batch, encode_tokens_for_inference  # noqa: E402
from lilstressor.infer import OnnxStressor, Stressor  # noqa: E402
from lilstressor.model import StressorConfig, UkrainianStressor  # noqa: E402
from lilstressor.vocab import tokenize_text  # noqa: E402


class StressorOnnxWrapper(nn.Module):
    """Inference-only wrapper (excludes train-time morph_head completely!)."""

    def __init__(self, model: UkrainianStressor):
        super().__init__()
        self.model = model

    def forward(
        self,
        char_ids: torch.Tensor,
        char_mask: torch.Tensor,
        vowel_mask: torch.Tensor,
        upper_mask: torch.Tensor,
        word_mask: torch.Tensor,
        uk_word_mask: torch.Tensor,
        word_hash_ids: torch.Tensor,
        ngram_ids: torch.Tensor,
    ) -> torch.Tensor:
        out = self.model(
            char_ids=char_ids,
            char_mask=char_mask,
            vowel_mask=vowel_mask,
            upper_mask=upper_mask,
            word_mask=word_mask,
            uk_word_mask=uk_word_mask,
            word_hash_ids=word_hash_ids,
            ngram_ids=ngram_ids,
            isolated_words=False,
            return_morph=False,
        )
        return out["stress_logits"]


def export_onnx(model: UkrainianStressor, out_path: Path, opset: int = 17) -> None:
    model_cpu = model.to("cpu").eval()
    wrapper = StressorOnnxWrapper(model_cpu).eval()

    # Dummy multi-sentence batch with dynamic dims > 1 so no axis is frozen as 1
    sample_texts = [
        "Старий замок височів на скелі біля вікна.",
        "Носили наші перші стрільці складані шапки з дашком і жовтим обрамуванням.",
    ]
    feats = [encode_tokens_for_inference(tokenize_text(t)) for t in sample_texts]
    batch = collate_stressor_batch(feats, include_targets=False)

    inputs = (
        batch["char_ids"],
        batch["char_mask"],
        batch["vowel_mask"],
        batch["upper_mask"],
        batch["word_mask"],
        batch["uk_word_mask"],
        batch["word_hash_ids"],
        batch["ngram_ids"],
    )
    input_names = [
        "char_ids",
        "char_mask",
        "vowel_mask",
        "upper_mask",
        "word_mask",
        "uk_word_mask",
        "word_hash_ids",
        "ngram_ids",
    ]
    dynamic_axes = {
        "char_ids": {0: "batch", 1: "words", 2: "chars"},
        "char_mask": {0: "batch", 1: "words", 2: "chars"},
        "vowel_mask": {0: "batch", 1: "words", 2: "chars"},
        "upper_mask": {0: "batch", 1: "words", 2: "chars"},
        "word_mask": {0: "batch", 1: "words"},
        "uk_word_mask": {0: "batch", 1: "words"},
        "word_hash_ids": {0: "batch", 1: "words"},
        "ngram_ids": {0: "batch", 1: "words", 2: "ngrams"},
        "stress_logits": {0: "batch", 1: "words", 2: "chars_plus_one"},
    }

    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            inputs,
            str(out_path),
            input_names=input_names,
            output_names=["stress_logits"],
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Export UkrainianStressor ONNX + verify parity + benchmark latency")
    ap.add_argument("--ckpt", default="", help="Optional checkpoint; random weights if omitted")
    ap.add_argument("--out", default="", help="Optional ONNX output path (uses tempdir if omitted)")
    ap.add_argument("--bench-iters", type=int, default=200)
    args = ap.parse_args()

    torch.manual_seed(0)
    if args.ckpt:
        stressor = Stressor.from_checkpoint(args.ckpt, device="cpu")
        model = stressor.model
    else:
        model = UkrainianStressor(StressorConfig()).eval()
        stressor = Stressor(model, device="cpu")

    tmp_ctx = tempfile.TemporaryDirectory() if not args.out else None
    onnx_path = Path(args.out) if args.out else Path(tmp_ctx.name) / "stressor.onnx"  # type: ignore[union-attr]
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Exporting inference-only ONNX to {onnx_path} ...")
    export_onnx(model, onnx_path)
    print(f"ONNX size: {onnx_path.stat().st_size / (1024*1024):.2f} MB")

    # Verify parity across 3 distinct dynamic shapes (B=1 short, B=1 long, B=4 mixed)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test_batches = [
        ["Привіт, світе!"],
        ["Старий замок височів над річкою, а біля вікна стояли дві медсестри та читали нові книжки про транспортний зв'язок."],
        [
            "Уряд видав указ.",
            "Це була справжня мука, але біла мука закінчилася.",
            "Він все-таки встиг на потяг.",
            "Два місяці минуло, хоча минулі місяці були теплими, а високі гори виднілися на обрії.",
        ],
    ]

    max_diff_all = 0.0
    for bi, texts in enumerate(test_batches):
        feats = [encode_tokens_for_inference(tokenize_text(t)) for t in texts]
        batch = collate_stressor_batch(feats, include_targets=False)
        with torch.inference_mode():
            pt_out = model(
                char_ids=batch["char_ids"],
                char_mask=batch["char_mask"],
                vowel_mask=batch["vowel_mask"],
                upper_mask=batch["upper_mask"],
                word_mask=batch["word_mask"],
                uk_word_mask=batch["uk_word_mask"],
                word_hash_ids=batch["word_hash_ids"],
                ngram_ids=batch["ngram_ids"],
                isolated_words=False,
                return_morph=False,
            )["stress_logits"].numpy()
        feeds = {
            k: batch[k].numpy().astype(np.bool_ if k.endswith("_mask") else np.int64)
            for k in ("char_ids", "char_mask", "vowel_mask", "upper_mask", "word_mask", "uk_word_mask", "word_hash_ids", "ngram_ids")
        }
        (ort_out,) = sess.run(["stress_logits"], feeds)
        diff = float(np.max(np.abs(pt_out - ort_out)))
        max_diff_all = max(max_diff_all, diff)
        print(f"  Parity batch {bi} shape={pt_out.shape}: max_abs_diff = {diff:.2e}")
        assert diff <= 1e-4, f"ONNX parity mismatch: {diff}"

    # Verify OnnxStressor end-to-end string equality with PyTorch Stressor
    ort_stressor = OnnxStressor(onnx_path, cfg=model.cfg, intra_op_threads=1)
    for t in test_batches[2]:
        assert ort_stressor.stress_text(t) == stressor.stress_text(t), f"String mismatch on: {t}"
    print(f"ONNX PARITY PASSED (max_abs_diff={max_diff_all:.2e}) & end-to-end string match 100%!")

    # CPU Latency benchmark (single sentence, ~20 words, realistic TTS sentence)
    bench_sentences = [
        "Старий замок височів на скелі біля вікна, де наші перші стрільці носили складані шапки.",
        "Уряд ухвалив рішення щодо громадського транспорту, хоча при цьому залишається чимало складних питань.",
        "Минуло два місяці від нашої зустрічі, і за цей час з'явилися нові книжки та свіжі думки.",
    ]

    for threads in (1, 4):
        torch.set_num_threads(threads)
        # warmup
        for _ in range(15):
            stressor.stress_text(bench_sentences[0])
        times = []
        for i in range(args.bench_iters):
            t0 = time.perf_counter()
            stressor.stress_text(bench_sentences[i % len(bench_sentences)])
            times.append((time.perf_counter() - t0) * 1000.0)
        p50, p95 = np.percentile(times, [50, 95])
        print(f"  PyTorch CPU ({threads}T) single-sentence: p50 = {p50:.2f} ms | p95 = {p95:.2f} ms")

    for threads in (1, 4):
        ort_s = OnnxStressor(onnx_path, cfg=model.cfg, intra_op_threads=threads)
        for _ in range(15):
            ort_s.stress_text(bench_sentences[0])
        times = []
        for i in range(args.bench_iters):
            t0 = time.perf_counter()
            ort_s.stress_text(bench_sentences[i % len(bench_sentences)])
            times.append((time.perf_counter() - t0) * 1000.0)
        p50, p95 = np.percentile(times, [50, 95])
        print(f"  ONNX RT CPU ({threads}T) single-sentence: p50 = {p50:.2f} ms | p95 = {p95:.2f} ms")

    if tmp_ctx is not None:
        tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
