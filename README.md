# lilstressor-uk (`v22_pure` Dense 8L — основна продакшн-модель)

🌐 **Українська** · [English](README.en.md)

**Повністю нейронна продакшн-модель для розстановки наголосів в українській мові** — `22.61M` параметрів (`22.59M` в інференс-графі), **без жодних словників**, **без морфологічних аналізаторів**, **без `<unk>` токенів**.

Реліз **`v22_pure`** (100% drop-in ONNX сумісність із попередніми версіями `v17` і `v21`) досягає **`96.37%` UK-StressBench v1.0.2**, **`82.42%` на строгих міжреченнєвих парах (`+29.09 pp` до `v17`!)**, **`99.77%` на OOV/топонімах/неологізмах (439/440)** та **`81.36%` UNLP 2025 Official Macro-F1 (`87.46%` PR#3)** у суворому однонаголосному TTS-режимі. Працює за **`12.4 мс/речення` (4 потоки Xeon CPU)** через ONNX Runtime або **100% локально у браузері** на WebAssembly SIMD.

> **Яку модель обрати?**
> - **`skypro1111/lilstressor-uk`** *(цей репозиторій — основна продакшн-модель за замовчуванням)*: класична `Dense 8L` архітектура, найшвидша на 4T CPU (`12.4 ms`), 100% сумісна з `pip install lilstressor-uk`, Rust і WASM, топ по **UK-StressBench (`96.37%`)** і **Discourse Pair (`82.42%`)**.
> - **[`skypro1111/lilstressor-uk-discdepth`](https://github.com/skypro1111/lilstressor-uk-discdepth)** *(дослідницька / глибока архітектура `12L`, `23.28M`)*: `SentenceTopicBus` + weight-tied рекурентна глибина `[L2..L5] × 2`, максимум на **UNLP 2025 (`83.00%` / `89.21%` PR#3 — обганяє навіть `767M` ансамбль учителів!)**, `Longtail` (`97.81%`) та `Short` (`99.69%`).

- **Живе демо у браузері (з перемикачем `Dense 8L` ↔ `DiscDepth`):** [Hugging Face Space](https://huggingface.co/spaces/skypro1111/lilstressor-uk) · [stressor.skravchenko.dev](https://stressor.skravchenko.dev/)
- **Ваги моделі (ONNX FP32 + PyTorch):** [huggingface.co/skypro1111/lilstressor-uk](https://huggingface.co/skypro1111/lilstressor-uk) (`Apache-2.0`)
- **Research-архітектура (`Discourse-Depth 12L`):** [github.com/skypro1111/lilstressor-uk-discdepth](https://github.com/skypro1111/lilstressor-uk-discdepth) · [HF](https://huggingface.co/skypro1111/lilstressor-uk-discdepth)
- **Актуальні вчителі (`v22`):** [`modern-liberta-large-uk-stressor`](https://huggingface.co/skypro1111/modern-liberta-large-uk-stressor) (`410.1M`, `98.88%` UKSB) · [`roberta-wechsel-large-uk-stressor`](https://huggingface.co/skypro1111/roberta-wechsel-large-uk-stressor) (`356.7M`, `98.44%` UKSB)
- **Відкритий бенчмарк (`UK-StressBench v1.0.2`):** [github.com/skypro1111/uk-stressbench](https://github.com/skypro1111/uk-stressbench) · [HF Dataset](https://huggingface.co/datasets/skypro1111/uk-stressbench)
- **Відкритий тренувальний датасет:** [huggingface.co/datasets/skypro1111/uk-stress-dataset](https://huggingface.co/datasets/skypro1111/uk-stress-dataset) (`CC-BY-SA-4.0`)
- **Архівні вчителі (`v16`, deprecated):** [`xlmr-large-uk-stressor`](https://huggingface.co/skypro1111/xlmr-large-uk-stressor) · [`lapa-12b-uk-stressor-lora`](https://huggingface.co/skypro1111/lapa-12b-uk-stressor-lora)
- **Пов'язані проєкти:** [lilnormalizer-uk](https://github.com/skypro1111/lilnormalizer-uk) · [lilnormalizer-uk-rs](https://github.com/skypro1111/lilnormalizer-uk-rs) · [liltts](https://github.com/skypro1111/liltts)

---

## Швидкий старт

### Встановлення

```bash
# Легкий CPU-інференс через ONNX Runtime (БЕЗ PyTorch)
pip install "git+https://github.com/skypro1111/lilstressor-uk.git#egg=lilstressor-uk[onnx]"

# PyTorch-інференс (CPU / CUDA / MPS)
pip install "git+https://github.com/skypro1111/lilstressor-uk.git#egg=lilstressor-uk[pytorch]"

# Повне середовище для розробки, навчання та експорту
git clone https://github.com/skypro1111/lilstressor-uk.git
cd lilstressor-uk
pip install -e ".[all]"
```

### Інференс на ONNX Runtime (рекомендовано для CPU / продакшену)

```python
from lilstressor import OnnxStressor

stressor = OnnxStressor.from_pretrained("skypro1111/lilstressor-uk", threads=1)

text = "Вони підійшли до високих стін старого замку, а ключ від замку загубився."
print(stressor.stress(text))
# -> Вони́ підійшли́ до висо́ких стін старо́го за́мку, а ключ від замку́ загуби́вся.

# Власний символ наголосу (наприклад '+' після або перед голосною)
print(stressor.stress("Договір найму.", mark="+"))

# Пакетний інференс та JSON-аналіз із топ-2 альтернативами
info = stressor.analyze("Стіни старого замку.")
for w in info["words"]:
    print(w["surface"], w["stress_idx"], w["confidence"], w["top2"])
```

### Інференс на PyTorch (CPU / CUDA / MPS) та CLI

```python
from lilstressor import Stressor

stressor = Stressor.from_pretrained("skypro1111/lilstressor-uk", device="auto")
print(stressor.stress("Це була справжня мука, але біла мука закінчилася."))
```

```bash
lilstress "Вони підійшли до високих стін старого замку."
lilstress --mark "+" --threads 4 "Договір найму підписали вранці."
lilstress --analyze "На велику катаюсь щодня."
cat sentences.txt | lilstress > stressed.txt
```

---

## Повні бенчмарки екосистеми (`skypro1111`)

Усі метрики пораховані у **суворому однонаголосному TTS-режимі** (`0` multi-stress порушень, `0` перекриття з тестами).

### 1. `UK-StressBench v1.0.2` (2 921 речення, 7 ортогональних сьютів) + `XRay-Dev20`

| Модель / Репозиторій | Роль | Парам. | **Composite** | Head mF1 | Long mF1 | Short | **Disc Pair** | Unamb | **OOV** | Rob | XRay-20 | ONNX CPU 1T/4T *(Xeon)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **[`lilstressor-uk`](https://huggingface.co/skypro1111/lilstressor-uk) (Dense 8L `v22_pure`)** ★ | **Прод дефолт** | `22.61M` | **`96.37%`** | `99.47%` | `97.29%` | `99.38%` | **`82.42%`** | `99.86%` | **`99.77%`** | `99.58%` | **`99.37%`** | `24.5 / 12.4 ms` |
| **[`lilstressor-uk-discdepth`](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`12L` / `ee0.05`)** | Research `v22_pure` | `23.28M` | **`96.36%`** | `99.47%` | **`97.81%`** | **`99.69%`** | `81.21%` | **`99.90%`** | **`99.77%`** | `99.58%` | **`99.37%`** | `30.2 / 16.8 ms` |
| **[`lilstressor-uk-discdepth`](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`8L_fast`)** | Research `v22_pure` | `23.28M` | `96.18%` | `99.47%` | **`97.81%`** | **`99.69%`** | `80.00%` | **`99.90%`** | **`99.77%`** | `99.58%` | `99.30%` | **`23.4 / 13.9 ms`** |
| **[`modern-liberta-large-uk-stressor`](https://huggingface.co/skypro1111/modern-liberta-large-uk-stressor) (`v22`)** | Вчитель 1 | `410.1M` | **`98.88%`** | **`100.00%`** | `99.27%` | **`100.00%`** | **`94.55%`** | `99.96%` | `99.32%` | `99.16%` | — | GPU (`bf16`) |
| **[`roberta-wechsel-large-uk-stressor`](https://huggingface.co/skypro1111/roberta-wechsel-large-uk-stressor) (`v22`)** | Вчитель 2 | `356.7M` | `98.44%` | `99.65%` | **`99.58%`** | `99.38%` | `92.73%` | `99.94%` | `98.86%` | **`100.00%`** | — | GPU (`bf16`) |
| *Ансамбль учителів `v22` (`0.65` + `0.35`)* | *Дистиляція* | *`766.8M`* | ***`99.00%`*** | ***`100.00%`*** | *`99.27%`* | ***`100.00%`*** | ***`95.15%`*** | ***`99.98%`*** | *`99.55%`* | *`99.16%`* | ***`99.58%`*** | *GPU (`bf16`)* |
| *`lilstressor-uk v21` (попередній реліз)* | *Legacy `v21`* | *`22.61M`* | *`94.93%`* | *`99.12%`* | *`98.44%`* | *`98.45%`* | *`73.94%`* | *`99.88%`* | *`97.95%`* | *`100.00%`* | *`99.09%`* | *`25.0 / 13.9 ms`* |
| *`lilstressor-uk v17` (базовий прод)* | *Legacy `v17`* | *`22.61M`* | *`90.15%`* | *`97.31%`* | *`95.57%`* | *`98.45%`* | *`53.33%`* | *`99.57%`* | *`95.23%`* | *`99.16%`* | *`97.55%`* | — |
| *[`xlmr-large-uk-stressor`](https://huggingface.co/skypro1111/xlmr-large-uk-stressor) (v1.0)* | *Archived `v16`* | *`560M`* | *`93.59%`* | *`99.16%`* | *`97.40%`* | *`99.07%`* | *`74.55%`* | *`99.48%`* | *`92.27%`* | *`96.20%`* | — | *GPU (`bf16`)* |
| *[`lapa-12b-uk-stressor-lora`](https://huggingface.co/skypro1111/lapa-12b-uk-stressor-lora) (v1.0)* | *Archived `v16`* | *`12B`* | *`93.69%`* | *`97.88%`* | *`97.08%`* | *`99.38%`* | *`78.79%`* | *`99.51%`* | *`90.45%`* | *`98.31%`* | — | *GPU (NF4)* |

### 2. `UNLP 2025` Ukrainian Word Stress Benchmark (1 026 речень)

| Модель | Парам. | **Official Macro-F1** | **PR#3 Macro-F1** | Heteronym Acc | Unambiguous Acc |
|---|---:|---:|---:|---:|---:|
| **[`lilstressor-uk`](https://huggingface.co/skypro1111/lilstressor-uk) (Dense 8L `v22_pure`)** ★ | `22.61M` | **`81.36%`** | **`87.46%`** | `93.13%` | **`99.55%`** |
| **[`lilstressor-uk-discdepth`](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`12L` / `ee0.05` / `8L_fast`)** | `23.28M` | **`83.00%`** | **`89.21%`** | **`93.57%`** | `99.46%` *(8L: `99.48%`)* |
| **[`modern-liberta-large-uk-stressor`](https://huggingface.co/skypro1111/modern-liberta-large-uk-stressor) (`v22`)** | `410.1M` | `82.41%` | — | `94.00%` | `99.61%` |
| **[`roberta-wechsel-large-uk-stressor`](https://huggingface.co/skypro1111/roberta-wechsel-large-uk-stressor) (`v22`)** | `356.7M` | `82.71%` | — | `94.00%` | `99.48%` |
| *Ансамбль учителів `v22` (`0.65` + `0.35`)* | *`766.8M`* | *`82.72%`* | — | *`94.00%`* | *`99.61%`* |
| *`lilstressor-uk v21` (попередній реліз)* | *`22.61M`* | *`78.63%`* | *`84.88%`* | *`92.37%`* | *`99.55%`* |
| *`lilstressor-uk v17` (базовий прод)* | *`22.61M`* | *`80.94%`* | *`87.44%`* | *`92.91%`* | *`99.46%`* |
| *[`xlmr-large-uk-stressor`](https://huggingface.co/skypro1111/xlmr-large-uk-stressor) (Archived `v16`)* | *`560M`* | *`84.85%`* | *`90.90%`* | *`94.44%`* | *`99.24%`* |
| *[`lapa-12b-uk-stressor-lora`](https://huggingface.co/skypro1111/lapa-12b-uk-stressor-lora) (Archived `v16`)* | *`12B`* | *`82.79%`* | *`88.95%`* | *`94.11%`* | *`99.25%`* |

> **Примітка про UNLP Official vs PR#3 Macro-F1:** Оригінальний скрипт оцінки UNLP 2025 штрафує однонаголосні моделі на нормативних дублетах із двома допустимими наголосами. Метрика PR#3 зараховує будь-який один валідний нормативний наголос.

---

## Архітектура та навчання (`v22_pure`)

`lilstressor-uk` — однопрохідна неавторегресійна символьно-слівна нейромережа (`22.61M` параметрів / `22.59M` інференс-граф):
1. **Безсловниковий UTF-8 токенізатор (`lilstressor/vocab.py`):** 256 байтових fallback-токенів (нуль `<unk>`) і 100% збереження офсетів, пунктуації й регістру.
2. **CharWordEncoder + HashNgramEmbedder:** 3-шарова мультимасштабна символьна CNN (`k=3,5,7`) + FNV-1a хеш-таблиці слів та 3–5-грам (`65 536 × 64`).
3. **Контекстний енкодер (`8 шарів`, `d_model=384`, `n_heads=6`, `d_ff=768`):** Differential Attention із QK-Norm, Multi-Scale RoPE, depthwise `LocalConv(k=5)` і `SwiGLU`.
4. **Рецепт навчання `v22_pure`:**
   - **Етап 1 (`v22_world_stage1`, 120k кроків):** дистиляція прихованих станів із нового вчителя [`Modern-LiBERTa-Large v22`](https://huggingface.co/skypro1111/modern-liberta-large-uk-stressor) (`98.88%` UKSB) по Wikipedia UK + FineWeb-2 `ukr_Cyrl` + художній літературі + немаркованих текстах нових доменів `v22`.
   - **Етап 2 (`v22_clean` + `soft_v22`):** `1,347,914` очищених речень (`14,031` форма омографів, `42,014` міжреченнєвих пар, 112 OOV/сленг/топонімічних доменів, 0 витоку), `2,756,491` форм словникового реплею та `451,753` soft-label послідовності від ансамблю `Modern-LiBERTa v22` (`0.65`) + `RoBERTa-WECHSEL v22` (`0.35`, **`99.00%` UKSB**).

---

## Подяки

Дякуємо авторам відкритих українських моделей-бекбонів, що стали основою наших вчителів: **[Goader](https://huggingface.co/Goader)** ([`Goader/modern-liberta-large`](https://huggingface.co/Goader/modern-liberta-large)), **[Benjamin Minixhofer](https://huggingface.co/benjamin)** ([`benjamin/roberta-large-wechsel-ukrainian`](https://huggingface.co/benjamin/roberta-large-wechsel-ukrainian)), а також команді **[Lapa LLM](https://huggingface.co/lapa-llm)** ([`lapa-v0.1.2-instruct`](https://huggingface.co/lapa-llm/lapa-v0.1.2-instruct) — вчитель першого покоління `v16`).

---

## Цитування та ліцензія

- **Код:** `MIT` ([LICENSE](LICENSE)) · **Ваги моделі:** `Apache-2.0` (`skypro1111/lilstressor-uk`)

```bibtex
@misc{kravchenko2026lilstressor,
  author = {Kravchenko, Serhii},
  title  = {lilstressor-uk: Pure-Neural Ukrainian Word Stress Model},
  year   = {2026},
  url    = {https://github.com/skypro1111/lilstressor-uk}
}
```
