"""Unit tests for lilstressor-uk (tokenizer, pure-NumPy ONNX encoding, round-trip preservation)."""
from __future__ import annotations

import numpy as np

from lilstressor.onnx_infer import chunk_tokens, encode_batch_numpy
from lilstressor.vocab import ACUTE, insert_stress_marks, strip_stress_marks, tokenize_text


def test_tokenizer_lossless_roundtrip():
    text = "Договір найму №42: 100% — «Старий замок», п'ятниця, все-таки! Hello."
    toks = tokenize_text(text)
    assert any(t.surface == "замок" and t.is_uk_word for t in toks)
    assert any(t.surface == "п'ятниця" and t.is_uk_word for t in toks)
    assert any(t.surface == "Hello" and not t.is_uk_word for t in toks)
    # Reinsert a mark and strip back verbatim
    stressed = insert_stress_marks(text, [1, 9], mark=ACUTE)
    assert strip_stress_marks(stressed) == text


def test_encode_batch_numpy_shapes_and_types():
    texts = ["Договір найму.", "На волі запрягли плуг, а на велику катаюсь щодня."]
    tok_lists = [tokenize_text(t) for t in texts]
    batch = encode_batch_numpy(tok_lists, word_buckets=65536, ngram_buckets=65536)
    assert batch["char_ids"].dtype == np.int64
    assert batch["vowel_mask"].dtype == np.bool_
    assert batch["char_ids"].shape[0] == 2
    assert batch["word_mask"][0].sum() == len(tok_lists[0])
    assert batch["word_mask"][1].sum() == len(tok_lists[1])


def test_chunk_tokens_splits_cleanly():
    long_text = " ".join(["Старий замок стояв на високій горі."] * 40)
    toks = tokenize_text(long_text)
    chunks = chunk_tokens(toks, max_words=60)
    assert len(chunks) > 1
    assert sum(len(c) for c in chunks) == len(toks)
