# lilstressor-uk

🌐 [Українська](README.md) · **English**

**Pure-neural Ukrainian word stress model** — 22.6M parameters, **zero dictionaries**, **zero morphological analyzers**, **zero `<unk>` tokens**, reaching **80.94% Official Macro-F1** (**87.44% PR#3**, **92.91% heteronym accuracy**) on the **UNLP 2025 Ukrainian Word Stress** benchmark in strict single-stress TTS mode. Runs in **8.6 ms/sentence on 1 CPU thread** (5.2 ms on 4 threads) via ONNX Runtime, or **100% locally in the browser** via WebAssembly SIMD.

- **Live Browser Demo (100% client-side WASM):** [stressor.skravchenko.dev](https://stressor.skravchenko.dev/) · [Hugging Face Space](https://huggingface.co/spaces/skypro1111/lilstressor-uk)
- **Pretrained Weights (ONNX FP32 + PyTorch):** [huggingface.co/skypro1111/lilstressor-uk](https://huggingface.co/skypro1111/lilstressor-uk) (`Apache-2.0`)
- **Open Benchmark (`UK-StressBench v1`):** [github.com/skypro1111/uk-stressbench](https://github.com/skypro1111/uk-stressbench) · [HF Dataset](https://huggingface.co/datasets/skypro1111/uk-stressbench)
- **Open Training Dataset:** [huggingface.co/datasets/skypro1111/uk-stress-dataset](https://huggingface.co/datasets/skypro1111/uk-stress-dataset) (`CC-BY-SA-4.0`)
- **Code License:** `MIT`
- **Sibling Projects:** [lilnormalizer-uk](https://github.com/skypro1111/lilnormalizer-uk) · [lilnormalizer-uk-rs](https://github.com/skypro1111/lilnormalizer-uk-rs) · [liltts](https://github.com/skypro1111/liltts)

---

## Why This Exists

Ukrainian word stress is mobile and lexical: changing a single stressed vowel changes meaning or grammatical case (*за'мок* "castle" vs *замо'к* "lock", *му'ка* "torment" vs *мука'* "flour", *на'йму* "rent/lease" vs *найму'* "I will hire", *ві'кна* nom. pl. vs *вікна'* gen. sg.).

Existing solutions usually hit one of two walls:
1. **Dictionary + rule / morphological-tagger hybrids:** require external lexicons and morphological pipelines, struggle with out-of-vocabulary words, surnames, neologisms, typos (`ґ/г`), and cross-sentence discourse context, or emit multiple stress marks on ambiguous words (unusable directly in TTS).
2. **Large multilingual Transformers (560M–12B params):** accurate on homographs, but too slow and heavy for real-time CPU TTS pipelines, edge devices, or browser execution.

`lilstressor-uk` is a single non-autoregressive 22.6M-parameter neural network trained directly on raw UTF-8 text:
- **Zero external preprocessing:** deterministic UTF-8 character tokenizer + FNV-1a word/n-gram hashing preserves 100% of punctuation, capitalization, whitespace, and non-Ukrainian spans losslessly.
- **Strict single-stress TTS output:** always predicts one clean stressed vowel per multisyllabic Ukrainian word (never inflates benchmarks with multi-stress hacks).
- **25× smaller than XLM-RoBERTa-Large (560M)** while capturing **95.4% of its UNLP Official Macro-F1** and running in **~8.6 ms on 1 CPU thread** (no PyTorch required).

---

## Quickstart

### Installation

```bash
# Lightweight CPU inference via ONNX Runtime (NO PyTorch required)
pip install "git+https://github.com/skypro1111/lilstressor-uk.git#egg=lilstressor-uk[onnx]"

# PyTorch inference (CPU / CUDA / MPS)
pip install "git+https://github.com/skypro1111/lilstressor-uk.git#egg=lilstressor-uk[pytorch]"

# Full development / training / export environment
git clone https://github.com/skypro1111/lilstressor-uk.git
cd lilstressor-uk
pip install -e ".[all]"
```

### Pure-ONNX Inference (Recommended for CPU / Production)

```python
from lilstressor import OnnxStressor

stressor = OnnxStressor.from_pretrained("skypro1111/lilstressor-uk", threads=1)

text = "Вони підійшли до високих стін старого замку, а ключ від замку загубився."
print(stressor.stress(text))
# -> Вони́ підійшли́ до висо́ких стін старо́го за́мку, а ключ від замку́ загуби́вся.

# Custom stress marker (e.g. '+' after or before the vowel)
print(stressor.stress("Договір найму.", mark="+"))
# -> Догові+р на+йму.

# Batched inference
out = stressor.stress_batch([
    "На волі запрягли плуг.",
    "На велику катаюсь щодня.",
    "Роботу потрібне джерело енергії.",
])

# Per-word confidence & top-2 stress alternatives (useful for homograph inspection)
info = stressor.analyze("Стіни старого замку.")
for w in info["words"]:
    print(w["surface"], w["stress_idx"], w["confidence"], w["top2"])
```

### PyTorch Inference (CPU / CUDA / MPS)

```python
from lilstressor import Stressor

stressor = Stressor.from_pretrained("skypro1111/lilstressor-uk", device="auto")
print(stressor.stress("Це була справжня мука, але біла мука закінчилася."))
```

### CLI

```bash
# Single sentence (defaults to ONNX Runtime, 1 thread)
lilstress "Вони підійшли до високих стін старого замку."

# Custom marker & multi-threading
lilstress --mark "+" --threads 4 "Договір найму підписали вранці."

# JSON output with per-word probabilities and top-2 alternatives
lilstress --analyze "На велику катаюсь щодня."

# Stream from stdin
cat sentences.txt | lilstress > stressed.txt
```

---

## Benchmarks

All results below are evaluated in **strict single-stress TTS mode** (one stressed vowel per multisyllabic word, zero benchmark leakage).

### 1. UNLP 2025 Ukrainian Word Stress Benchmark

| Model | Params | Mode | Official Macro-F1 | PR#3 Macro-F1 (Doublet-Aware) | Perfect Heteronyms | Heteronym Acc | Word Acc | Unambiguous Acc | Sentence Acc |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`lilstressor-uk` (v17)** | **22.6M** | Pure neural (single-stress) | **80.94%** | **87.44%** | **124 / 158** | **92.91%** | **97.10%** | **99.46%** | **77.68%** |
| `lilstressor-uk` v14 (prev) | 22.6M | Pure neural (single-stress) | 79.56% | 85.99% | 123 / 158 | 92.69% | 97.24% | 99.48% | 78.07% |
| `lilstressor-uk` v12 (prev prod) | 22.6M | Pure neural (single-stress) | 73.15% | 79.61% | 109 / 158 | 90.51% | 97.10% | 99.55% | 76.41% |
| *XLM-R Large teacher (ref)* | *560M* | *Distillation teacher* | *84.85%* | *90.90%* | *133 / 158* | *94.44%* | *97.27%* | *99.24%* | *79.24%* |
| *Lapa 12B teacher (ref)* | *12B* | *Distillation teacher* | *82.79%* | *88.95%* | *127 / 158* | *94.11%* | *97.57%* | *99.25%* | *80.70%* |

> **Note on UNLP 2025 Official vs PR#3 Macro-F1:** The original UNLP 2025 evaluator penalizes single-stress models whenever a reference word carries two optional stress marks (normative doublets). PR#3 evaluates the same predictions while accepting any single valid stress on doublets. `lilstressor-uk` clears **80.94%** even under the stricter unmodified Official metric.

### 2. `UK-StressBench v1` (2,921 items, 7,371 targets, 7 orthogonal suites)

Full multi-axis benchmark without UNLP doublet artifacts: [github.com/skypro1111/uk-stressbench](https://github.com/skypro1111/uk-stressbench).

| Model | Composite | Head mF1 *(Pair)* | Longtail mF1 *(Pair)* | Short | Discourse Pair *(Tgt)* | Unambig *(Word / Sent EM)* | OOV / Names | Robustness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`lilstressor-uk` (v17, 22.6M)** | **89.67%** | **97.31%** *(95.7%)* | **95.57%** *(92.2%)* | **98.45%** | **52.73%** *(76.1%)* | **99.40%** *(**99.41%** / **94.11%**)* | **92.73%** | **98.73%** |
| *Lapa 12B teacher (ref)* | *93.69%* | *97.88% (96.4%)* | *97.08% (95.3%)* | *99.38%* | *78.79% (89.1%)* | *99.51% (99.03% / 90.11%)* | *90.45%* | *98.31%* |
| *XLM-R Large teacher (ref)* | *93.59%* | *99.16% (99.0%)* | *97.40% (95.7%)* | *99.07%* | *74.55% (87.0%)* | *99.48% (99.05% / 90.53%)* | *92.27%* | *96.20%* |

### 3. Generalization, OOV & Cross-Sentence Benchmarks

| Benchmark | Split / Scope | Metric | `lilstressor-uk` (v17) |
|---|---|---|---:|
| **Multi-domain test (`test_v3p`)** | 9,997 sentences (96.5k words) | Word Acc / Sentence EM | **98.93% / 90.60%** |
| **Multi-domain test (`test_v3p`)** | Lexical / Grammatical homographs | Accuracy | **93.51% / 95.48%** |
| **Held-out OOV lemmas (`test_v3p`)** | 3,257 unseen-lemma tokens | OOV Accuracy | **91.28%** |
| **Gold homographs (`gold_v3p`)** | 3,000 sentences (193 forms) | Target Acc / Macro-F1 | **93.79% / 85.27%** |
| **Cross-sentence backward** | 80 minimal pairs (anaphora, 2-sent bridge, dialogue) | Target Acc / Strict Pair Acc | **84.0% / 67.5%** |
| **Cross-sentence lookahead** | 22 minimal pairs (cataphora, 2-sent bridge) | Target Acc / Strict Pair Acc | **86.4% / 72.7%** |

### 4. CPU & Browser Inference Speed

Measured on Apple Silicon (20-word realistic Ukrainian TTS sentences, FP32 ONNX `90.9 MB`, exact PyTorch parity `max_abs_diff = 1.81e-5`, 0 differing outputs):

| Runtime | Threads | p50 Latency | p95 Latency | Notes |
|---|---:|---:|---:|---|
| **ONNX Runtime CPU** | 1 | **8.61 ms** | **9.34 ms** | Zero PyTorch (`pip install lilstressor-uk[onnx]`) |
| **ONNX Runtime CPU** | 4 | **5.16 ms** | **7.57 ms** | ~190 sentences/sec |
| **Browser WASM SIMD** | 4 | **~10.4 ms** | — | Live at [stressor.skravchenko.dev](https://stressor.skravchenko.dev/) |
| PyTorch CPU | 1 | 25.23 ms | 28.56 ms | Reference PyTorch eager mode |

---

## Architecture

`lilstressor-uk` is a single-pass non-autoregressive word-and-character neural network (`22.6M` total / `22.59M` inference-only params):

1. **Zero-Dict Tokenizer (`lilstressor/vocab.py`):** Deterministic UTF-8 splitter with 256 byte-fallback IDs (zero `<unk>`), preserving exact character offsets for 100% lossless mark insertion.
2. **Word Representations:**
   - **CharWordEncoder:** 3-layer residual character CNN (`d_char = 128`) + attention pooling -> captures suffixes, inflectional endings, and OOV morphology.
   - **HashNgramEmbedder:** FNV-1a word hash (`65,536 × 64`) + char 3–5-gram hash (`65,536 × 64`) with heavy homograph hash dropout (`0.82`) during training so homographs must rely on context rather than static memorization.
3. **Contextual Backbone (`8 layers`, `d_model = 384`, `n_heads = 6`, `d_ff = 768`):**
   - **Differential Attention** with **QK-Norm** and **Multi-Scale RoPE** (local + global frequency bases for both immediate syntactic modifiers and cross-sentence discourse),
   - **Depthwise Local Convolution** (`kernel = 5`) + **SwiGLU** FFN.
4. **Multi-Scale FiLM Stress Head:**
   - Fuses final-layer and mid-layer contextual states via a learned gate, modulates character representations with FiLM (`gamma, beta`), refines via 2 character conv blocks, and predicts logits over `[0..C-1]` vowels + `NO_STRESS` (for unstressed clitics and hyphenated compounds).
5. **Training Recipe:**
   - **Stage 1:** Contextual hidden-state distillation from raw pretrained `xlm-roberta-large` (preserving general Ukrainian lexical & world knowledge).
   - **Stage 2:** Joint training on 1.21M leak-free sentences (balanced across 3,610 multi-sense homograph forms + contrastive minimal pairs + cross-sentence/lookahead discourse + short-clause cropping + `ґ->г` augmentation), 2.75M isolated lexicon replay forms, semantic anchor regularization, and soft-label KL distillation from a 560M XLM-R + 12B Lapa teacher ensemble.

---

## Known Limitations

- **Short 1–2 word fragments without syntactic cues:** Genuine homographs in isolation (e.g., standalone *"замку"*) cannot be disambiguated without context; the model falls back to its learned sense prior.
- **Rare proper names & regional toponyms:** OOV accuracy is 91.3%, but uncommon surnames or niche foreign names can still receive a non-standard stress.
- **Very long documents:** Sequences longer than 180 tokens are split cleanly at sentence boundaries, so discourse cues more than ~180 tokens away will not cross chunk boundaries.
- **FP32 file size (~90.9 MB):** INT8/quantized Rust/WASM builds are planned as a follow-up optimization now that the quality target (>80% UNLP Official Macro-F1) is achieved.

---

## Acknowledgments

Special thanks to the **[Lapa LLM](https://huggingface.co/lapa-llm)** team for building and open-sourcing **[`lapa-v0.1.2-instruct`](https://huggingface.co/lapa-llm/lapa-v0.1.2-instruct)** — their 12B Ukrainian language model served as a core teacher in our distillation ensemble and played a key role in achieving strong homograph disambiguation and cross-sentence discourse understanding in `lilstressor-uk`.

---

## Citation & License

- **Code:** MIT License ([LICENSE](LICENSE))
- **Model Weights:** Apache-2.0 (`skypro1111/lilstressor-uk`)

```bibtex
@misc{kravchenko2026lilstressor,
  author = {Kravchenko, Serhii},
  title  = {lilstressor-uk: Pure-Neural Ukrainian Word Stress Model},
  year   = {2026},
  url    = {https://github.com/skypro1111/lilstressor-uk}
}
```
