# lilstressor-uk (`v22_pure` Dense 8L — Production Default)

🌐 [Українська](README.md) · **English**

**Pure-neural production Ukrainian lexical stress model** — `22.61M` parameters (`22.59M` inference graph), **zero dictionaries**, **zero morphological analyzers**, **zero `<unk>` tokens**.

Release **`v22_pure`** (100% drop-in ONNX compatible with `v17` and `v21`) achieves **`96.37%` UK-StressBench v1.0.2**, **`82.42%` strict cross-sentence Discourse Pair (`+29.09 pp` over `v17`!)**, **`99.77%` OOV/toponyms/neologisms (439/440)**, and **`81.36%` UNLP 2025 Official Macro-F1 (`87.46%` PR#3)** in strict single-stress TTS mode. Runs in **`12.4 ms/sentence` (4-thread Xeon CPU)** via ONNX Runtime or **100% client-side in the browser** via WebAssembly SIMD.

> **Which model should I choose?**
> - **`skypro1111/lilstressor-uk`** *(this repo — default production model)*: classic `Dense 8L` architecture, fastest on 4-thread CPU (`12.4 ms`), 100% drop-in compatible with `pip install lilstressor-uk`, Rust, and WASM, top on **UK-StressBench (`96.37%`)** and **Discourse Pair (`82.42%`)**.
> - **[`skypro1111/lilstressor-uk-discdepth`](https://github.com/skypro1111/lilstressor-uk-discdepth)** *(research / deep `12L` architecture, `23.28M`)*: `SentenceTopicBus` + weight-tied recurrent depth `[L2..L5] × 2`, best on **UNLP 2025 (`83.00%` / `89.21%` PR#3 — outperforming even the `767M` 2-teacher ensemble!)**, `Longtail` (`97.81%`), and `Short` (`99.69%`).

- **Live Browser Demo (switch between `Dense 8L` & `DiscDepth`):** [Hugging Face Space](https://huggingface.co/spaces/skypro1111/lilstressor-uk) · [stressor.skravchenko.dev](https://stressor.skravchenko.dev/)
- **Model Weights (ONNX FP32 + PyTorch):** [huggingface.co/skypro1111/lilstressor-uk](https://huggingface.co/skypro1111/lilstressor-uk) (`Apache-2.0`)
- **Research Architecture (`Discourse-Depth 12L`):** [github.com/skypro1111/lilstressor-uk-discdepth](https://github.com/skypro1111/lilstressor-uk-discdepth) · [HF](https://huggingface.co/skypro1111/lilstressor-uk-discdepth)
- **Active Teachers (`v22`):** [`modern-liberta-large-uk-stressor`](https://huggingface.co/skypro1111/modern-liberta-large-uk-stressor) (`410.1M`, `98.88%` UKSB) · [`roberta-wechsel-large-uk-stressor`](https://huggingface.co/skypro1111/roberta-wechsel-large-uk-stressor) (`356.7M`, `98.44%` UKSB)
- **Open Benchmark (`UK-StressBench v1.0.2`):** [github.com/skypro1111/uk-stressbench](https://github.com/skypro1111/uk-stressbench) · [HF Dataset](https://huggingface.co/datasets/skypro1111/uk-stressbench)
- **Open Training Dataset:** [huggingface.co/datasets/skypro1111/uk-stress-dataset](https://huggingface.co/datasets/skypro1111/uk-stress-dataset) (`CC-BY-SA-4.0`)
- **Archived Teachers (`v16`, deprecated):** [`xlmr-large-uk-stressor`](https://huggingface.co/skypro1111/xlmr-large-uk-stressor) · [`lapa-12b-uk-stressor-lora`](https://huggingface.co/skypro1111/lapa-12b-uk-stressor-lora)

---

## Quick Start

```bash
# Lightweight CPU inference via ONNX Runtime (NO PyTorch)
pip install "git+https://github.com/skypro1111/lilstressor-uk.git#egg=lilstressor-uk[onnx]"

# PyTorch inference (CPU / CUDA / MPS)
pip install "git+https://github.com/skypro1111/lilstressor-uk.git#egg=lilstressor-uk[pytorch]"
```

```python
from lilstressor import OnnxStressor

stressor = OnnxStressor.from_pretrained("skypro1111/lilstressor-uk", threads=1)
print(stressor.stress("Вони підійшли до високих стін старого замку, а ключ від замку загубився."))
```

---

## Full Ecosystem Benchmarks (`skypro1111`)

All metrics below are measured in **strict single-stress TTS mode** (`0` multi-stress violations, `0` benchmark leakage).

### 1. `UK-StressBench v1.0.2` (2,921 sentences, 7 orthogonal suites) + `XRay-Dev20`

| Model / Repository | Role | Params | **Composite** | Head mF1 | Long mF1 | Short | **Disc Pair** | Unamb | **OOV** | Rob | XRay-20 | ONNX CPU 1T/4T *(Xeon)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **[`lilstressor-uk`](https://huggingface.co/skypro1111/lilstressor-uk) (Dense 8L `v22_pure`)** ★ | **Prod default** | `22.61M` | **`96.37%`** | `99.47%` | `97.29%` | `99.38%` | **`82.42%`** | `99.86%` | **`99.77%`** | `99.58%` | **`99.37%`** | `24.5 / 12.4 ms` |
| **[`lilstressor-uk-discdepth`](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`12L` / `ee0.05`)** | Research `v22_pure` | `23.28M` | **`96.36%`** | `99.47%` | **`97.81%`** | **`99.69%`** | `81.21%` | **`99.90%`** | **`99.77%`** | `99.58%` | **`99.37%`** | `30.2 / 16.8 ms` |
| **[`lilstressor-uk-discdepth`](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`8L_fast`)** | Research `v22_pure` | `23.28M` | `96.18%` | `99.47%` | **`97.81%`** | **`99.69%`** | `80.00%` | **`99.90%`** | **`99.77%`** | `99.58%` | `99.30%` | **`23.4 / 13.9 ms`** |
| **[`modern-liberta-large-uk-stressor`](https://huggingface.co/skypro1111/modern-liberta-large-uk-stressor) (`v22`)** | Teacher 1 | `410.1M` | **`98.88%`** | **`100.00%`** | `99.27%` | **`100.00%`** | **`94.55%`** | `99.96%` | `99.32%` | `99.16%` | — | GPU (`bf16`) |
| **[`roberta-wechsel-large-uk-stressor`](https://huggingface.co/skypro1111/roberta-wechsel-large-uk-stressor) (`v22`)** | Teacher 2 | `356.7M` | `98.44%` | `99.65%` | **`99.58%`** | `99.38%` | `92.73%` | `99.94%` | `98.86%` | **`100.00%`** | — | GPU (`bf16`) |
| *`v22` 2-Teacher Ensemble (`0.65` + `0.35`)* | *Distillation* | *`766.8M`* | ***`99.00%`*** | ***`100.00%`*** | *`99.27%`* | ***`100.00%`*** | ***`95.15%`*** | ***`99.98%`*** | *`99.55%`* | *`99.16%`* | ***`99.58%`*** | *GPU (`bf16`)* |
| *`lilstressor-uk v21` (prev release)* | *Legacy `v21`* | *`22.61M`* | *`94.93%`* | *`99.12%`* | *`98.44%`* | *`98.45%`* | *`73.94%`* | *`99.88%`* | *`97.95%`* | *`100.00%`* | *`99.09%`* | *`25.0 / 13.9 ms`* |
| *`lilstressor-uk v17` (baseline prod)* | *Legacy `v17`* | *`22.61M`* | *`90.15%`* | *`97.31%`* | *`95.57%`* | *`98.45%`* | *`53.33%`* | *`99.57%`* | *`95.23%`* | *`99.16%`* | *`97.55%`* | — |
| *[`xlmr-large-uk-stressor`](https://huggingface.co/skypro1111/xlmr-large-uk-stressor) (v1.0)* | *Archived `v16`* | *`560M`* | *`93.59%`* | *`99.16%`* | *`97.40%`* | *`99.07%`* | *`74.55%`* | *`99.48%`* | *`92.27%`* | *`96.20%`* | — | *GPU (`bf16`)* |
| *[`lapa-12b-uk-stressor-lora`](https://huggingface.co/skypro1111/lapa-12b-uk-stressor-lora) (v1.0)* | *Archived `v16`* | *`12B`* | *`93.69%`* | *`97.88%`* | *`97.08%`* | *`99.38%`* | *`78.79%`* | *`99.51%`* | *`90.45%`* | *`98.31%`* | — | *GPU (NF4)* |

### 2. `UNLP 2025` Ukrainian Word Stress Benchmark (1,026 sentences)

| Model | Params | **Official Macro-F1** | **PR#3 Macro-F1** | Heteronym Acc | Unambiguous Acc |
|---|---:|---:|---:|---:|---:|
| **[`lilstressor-uk`](https://huggingface.co/skypro1111/lilstressor-uk) (Dense 8L `v22_pure`)** ★ | `22.61M` | **`81.36%`** | **`87.46%`** | `93.13%` | **`99.55%`** |
| **[`lilstressor-uk-discdepth`](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`12L` / `ee0.05` / `8L_fast`)** | `23.28M` | **`83.00%`** | **`89.21%`** | **`93.57%`** | `99.46%` *(8L: `99.48%`)* |
| **[`modern-liberta-large-uk-stressor`](https://huggingface.co/skypro1111/modern-liberta-large-uk-stressor) (`v22`)** | `410.1M` | `82.41%` | — | `94.00%` | `99.61%` |
| **[`roberta-wechsel-large-uk-stressor`](https://huggingface.co/skypro1111/roberta-wechsel-large-uk-stressor) (`v22`)** | `356.7M` | `82.71%` | — | `94.00%` | `99.48%` |
| *`v22` 2-Teacher Ensemble (`0.65` + `0.35`)* | *`766.8M`* | *`82.72%`* | — | *`94.00%`* | *`99.61%`* |
| *`lilstressor-uk v21` (prev release)* | *`22.61M`* | *`78.63%`* | *`84.88%`* | *`92.37%`* | *`99.55%`* |
| *`lilstressor-uk v17` (baseline prod)* | *`22.61M`* | *`80.94%`* | *`87.44%`* | *`92.91%`* | *`99.46%`* |
| *[`xlmr-large-uk-stressor`](https://huggingface.co/skypro1111/xlmr-large-uk-stressor) (Archived `v16`)* | *`560M`* | *`84.85%`* | *`90.90%`* | *`94.44%`* | *`99.24%`* |
| *[`lapa-12b-uk-stressor-lora`](https://huggingface.co/skypro1111/lapa-12b-uk-stressor-lora) (Archived `v16`)* | *`12B`* | *`82.79%`* | *`88.95%`* | *`94.11%`* | *`99.25%`* |

---

## Acknowledgments & License

Thanks to **[Goader](https://huggingface.co/Goader)** (`Goader/modern-liberta-large`), **[Benjamin Minixhofer](https://huggingface.co/benjamin)** (`benjamin/roberta-large-wechsel-ukrainian`), and **[Lapa LLM](https://huggingface.co/lapa-llm)** (`lapa-v0.1.2-instruct`, v16 generation).

- **Code:** `MIT` ([LICENSE](LICENSE)) · **Model Weights:** `Apache-2.0` (`skypro1111/lilstressor-uk`)

```bibtex
@misc{kravchenko2026lilstressor,
  author = {Kravchenko, Serhii},
  title  = {lilstressor-uk: Pure-Neural Ukrainian Word Stress Model},
  year   = {2026},
  url    = {https://github.com/skypro1111/lilstressor-uk}
}
```
