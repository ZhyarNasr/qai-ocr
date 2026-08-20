# QAI OCR

Document OCR for **English · Arabic · Kurdish (Sorani & Kurmanji)**, built on
[PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6).

```
Input (PDF or image)
  -> pre-process   split into page images
  -> process       VLM reads each page (layout + text)
  -> normalize     Unicode / Arabic / Kurdish text rules
  -> output        structured JSON + Markdown
```

---

## How the model is actually split

PaddleOCR-VL is **two models**, and knowing this explains the whole design:

| | What it does | Cost |
|---|---|---|
| PP-DocLayoutV3 | Finds blocks, their types, and reading order | Small, CPU-friendly |
| PaddleOCR-VL-1.6-0.9B | Reads each block | Heavy |

(Both are fetched automatically from Hugging Face on first run.)

The `paddleocr` pipeline orchestrates both, and lets the **heavy half** run
elsewhere. So all three engines are the same pipeline with recognition pointed
at a different runtime:

| `OCR_ENGINE` | Layout | Recognition | Use |
|---|---|---|---|
| `llamacpp` | local CPU | local `llama-server`, quantized GGUF | **This laptop** |
| `remote` | local CPU | vLLM on the GPU box | Fast production runs |
| `paddle` | local | in-process | GPU box, or CPU comparison |
| `llamacpp_direct` | **none** | local `llama-server` | Fallback if `paddleocr` won't install — text only, no bboxes |

This is why bounding boxes and reading order are available on a laptop with no
GPU: the cheap half runs locally regardless of where the expensive half lives.

---

## Setup

**Prerequisites:** Python 3.11, Windows.

```powershell
# 1. Virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 2. Dependencies
pip install -r requirements.txt

# 3. The OCR pipeline (layout detection + orchestration)
pip install paddlepaddle==3.3.1
pip install -U "paddleocr[doc-parser]>=3.6.0"

# 4. Model runtime + weights (~1.7 GB)
winget install --id ggml.llamacpp
.\scripts\download_models.ps1
# Open a NEW terminal afterwards so llama-server.exe is on PATH.

# 5. Config
copy .env.example .env

# 6. A multilingual test document to smoke-test with
python scripts/make_sample_doc.py
```

> **Port note:** the server runs on **8081**, not llama.cpp's usual 8080, which
> is already held by a Java service on this machine. `LLAMACPP_SERVER_URL` in
> `.env` and `-Port` in `serve_llamacpp.ps1` must always agree.

> `pypdfium2` is used for PDF rendering rather than `pdf2image`, so **no Poppler
> install is needed** — the renderer ships inside the wheel.

### Run it

```powershell
# Terminal 1 — the model server (leave this running)
.\scripts\serve_llamacpp.ps1

# Terminal 2 — the app
streamlit run app/Home.py
```

Then open **http://localhost:8501**. Streamlit opens the browser tab itself in
a normal terminal.

> **First run only:** Streamlit shows an interactive "enter your email"
> onboarding prompt the very first time it's ever launched on this machine. In
> a normal terminal just press Enter to skip it. If it hangs in a non-interactive
> shell (e.g. a script or CI), add `--server.headless true`.

Keep the server (Terminal 1) running between documents — restarting it costs
~2 minutes of model load on the first page after startup.

Or headless:

```powershell
python scripts/run_pipeline.py data/input/report.pdf --pages 2 -v
```

---

## Measured baseline

Real numbers from this laptop (i7-7600U, 2 cores, no GPU) on the generated
sample page, not estimates:

| | Cold | Warm |
|---|---|---|
| `llamacpp` (layout-aware, 9 block requests) | **158 s/page** | **~36 s/page** |
| `llamacpp_direct` (whole page, one request) | **222 s/page** | — |

Layout-aware is both faster *and* more accurate, because each block is a
smaller, easier crop. The warm figure is a repeat run against an already-running
`llama-server`; the first request after startup pays model load and cache
warm-up, so keep the server up between documents.

**Accuracy after normalization** (`scripts/score_sample.py`):

| Language | CER | WER |
|---|---|---|
| English | **0.0 %** | 0.0 % |
| Arabic | **1.4 %** | 9.1 % |
| Kurdish — Kurmanji | **7.2 %** | 38.1 % |
| Kurdish — **Sorani** | **22.2 %** | 86.7 % |

**Verdict: English and Arabic are production-ready. Sorani is not.** At 22 %
CER it is over the 15 % gate, so Kurdish finetuning is justified — see Phase 4.

The failure is specific rather than general: the model reads Arabic script
competently but substitutes lookalikes for the Kurdish-only letters —
`ە`→`ه`/`ہ`, `ۆ`→`ؤ`, `ڕ`→`ر`, `ڵ`→`ل`, `ێ`→`ی`. Word shapes are largely
right. That is the signature of a model that knows the script but not this
language's extensions, which is what targeted finetuning fixes well.

**Second, separate problem — layout, not recognition.** PP-DocLayoutV3 merges
Kurdish lines into neighbouring blocks: on the sample it folded the Sorani
heading `ڕاپۆرتی ساڵانە` into the Arabic paragraph above it, and merged the two
Sorani paragraphs into one. Text is not lost, but block boundaries and reading
order are wrong for exactly the language we care about. Finetuning the VLM will
not fix this — it is the *other* model. Worth checking against real documents
before deciding whether it matters for your use.

At ~36 s/page warm, a 20-page eval set costs about 12 minutes per full run —
workable for testing, still unusable for bulk. That is what the `remote` engine
is for.

---

## The app

Keep `llama-server` running in its own terminal — restarting it costs ~2 minutes
of model load on the first page.

| Page | Purpose |
|---|---|
| **Home** | Upload PDFs/images, run, preview blocks, download JSON + Markdown |
| **Review & Correct** | Fix OCR output and save it as ground truth in `data/eval/` |
| **Accuracy Report** | CER/WER per language + character confusion table |

Correcting output is much faster than transcribing from scratch, and the same
corrections feed both the accuracy report and the finetuning dataset.

---

## Output schema

```jsonc
{
  "document": {
    "source_file": "report.pdf", "source_type": "pdf", "page_count": 12,
    "engine": "llamacpp", "model": "PaddleOCR-VL-1.6",
    "duration_seconds": 412.7, "languages_detected": ["ar", "ckb", "en"],
    "normalization_applied": { "unify_sorani": true }
  },
  "pages": [{
    "page_number": 1, "width": 1654, "height": 2339, "dpi": 200,
    "markdown": "# سەرەتا\n\n...",
    "blocks": [{
      "id": "p1_b0", "type": "title", "reading_order": 0,
      "bbox": [120, 88, 1520, 160],
      "text": "سەرەتا", "language": "ckb", "confidence": 0.97,
      "table": null
    }],
    "full_text": "..."
  }]
}
```

`type` is one of `title paragraph table figure formula header footer list
caption other`. `language` is `en ar ckb kmr mixed unknown`.

---

## Normalization — where Kurdish accuracy is won

Pure Python, no GPU, fully testable on the laptop. Every rule is independently
toggleable so the eval harness can attribute CER changes to a specific rule.

The highest-impact rule is **Sorani letter unification**. A model whose Arabic
training data dwarfs its Kurdish data emits Arabic letterforms where Kurdish
uses distinct codepoints — visually near-identical, but pure CER loss:

| Emitted | Should be | |
|---|---|---|
| `ك` U+0643 | `ک` U+06A9 | Arabic kaf → Kurdish keheh |
| `ي` U+064A | `ی` U+06CC | Arabic yeh → Farsi yeh |
| `ة` U+0629 | `ه` U+0647 | teh marbuta → heh |

Kurdish-exclusive letters (`ڕ ڵ ۆ ێ ە ژ گ چ پ ڤ`) are **never** rewritten.
In particular `ە` (U+06D5, the Sorani short *e*) must never collapse into `ه` —
that would destroy the words it appears in. There is a test for exactly this.

### What each rule is actually worth

Measured, not assumed — `python scripts/ablate_rules.py`:

| Rule | Sorani CER | Arabic |
|---|---|---|
| `unify_sorani` | **−13.7 pts** (37.6 → 23.9) | 0.00 |
| `sorani_final_heh` | **−3.4 pts** (27.4 → 23.9) | 0.00 (gated) |
| `strip_diacritics` / `strip_tatweel` | 0.00 on this sample | 0.00 |

Normalization alone takes Sorani from **37.6 % → 22.2 % CER** with no GPU. Run
the ablation against your own gold set before trusting these on real documents.

### Kurdish-gated rules

`sorani_final_heh` (word-final `ه` → `ە`) and the Urdu-lookalike folds are
**unsafe on Arabic** — Arabic words legitimately end in `ه`. They run only for
blocks whose script is Kurdish, and the ablation asserts a 0.00 delta on Arabic
to prove the gate does not leak.

**The circular dependency:** that gate keys on the Kurdish-exclusive letters,
which are precisely the ones OCR misreads. A badly-read Kurdish page therefore
looks like Arabic and never receives the rules that would repair it. This is
real — the first pipeline run reported `languages: en, ar, kmr` with no `ckb`
at all. Set `FORCE_LANGUAGE=ckb` (or `--lang ckb`, or the sidebar's *Document
script*) for documents you know are Kurdish.

`FORCE_LANGUAGE` is **scoped to a script family**, deliberately. A blanket
override corrupts mixed pages — when first implemented as one, declaring `ckb`
rewrote the Arabic `دقة`→`دقە` and `العربية`→`العربیە`. So declaring `ckb` only
reclassifies *Arabic-script* blocks and leaves English/Kurmanji alone:

| Declared | Detected | Result |
|---|---|---|
| `ckb` | `ar` | `ckb` — the case this exists for |
| `ckb` | `en` | `en` — untouched |
| `kmr` | `en` | `kmr` |
| `kmr` | `ar` | `ar` — untouched |

The cost is that genuine Arabic on a `ckb`-declared page is treated as Kurdish.
Use `auto` for documents that genuinely mix Arabic and Kurdish.

**RTL rule:** text is always stored in **logical order**. `python-bidi` is used
only for display. Storing visual-order text is the most common way Arabic OCR
output gets silently corrupted.

---

## Accuracy workflow

1. Put representative files in `data/input/`.
2. **Review & Correct** → build ~20–30 gold pages across all languages.
3. **Accuracy Report** → CER/WER per language.

The Sorani CER decides what happens next:

| Sorani CER | Action |
|---|---|
| < 5 % | Baseline is good — ship it, skip finetuning |
| 5–15 % | Tune normalization rules and DPI first — free |
| > 15 % | Finetuning justified → Phase 4 |

The character confusion table tells you *which* glyphs fail. Errors on a few
glyphs mean a normalization rule fixes it; errors across the alphabet mean the
model genuinely does not know the script.

---

## Phase 4 — Kurdish finetuning (GPU box)

**Measured Sorani CER is 22.2 %, above the 15 % gate — so this is justified.**
Confirm against your own real documents first; the 22.2 % comes from one
synthetic page.

```bash
python scripts/probe_gpu.py          # run ON the GPU box first
python scripts/build_sft_dataset.py --languages ckb kmr --out data/sft
```

Then, following PaddlePaddle's
[official SFT recipe](https://github.com/PaddlePaddle/ERNIE/blob/release/v1.5/docs/paddleocr_vl_sft.md)
(whose worked example is adding a new language, Bengali):

```bash
git clone https://github.com/PaddlePaddle/ERNIE && cd ERNIE
pip install -r requirements/gpu/requirements.txt && pip install -e .

CUDA_VISIBLE_DEVICES=0 erniekit train \
  examples/configs/PaddleOCR-VL/sft/run_ocr_vl_sft_16k.yaml \
  model_name_or_path=PaddlePaddle/PaddleOCR-VL \
  train_dataset_path=./ocr_vl_sft_kurdish_train.jsonl
```

**Be aware:** the reference run is full-parameter SFT on an **A800-80GB**. On
8–12 GB, expect to reduce `packing_size`, raise `gradient_accumulation_steps`,
and freeze the vision encoder — and to possibly rent an A100 anyway.
`probe_gpu.py` says which case you are in.

Hand-labelling will not produce enough data. Adding a script normally needs
20–50k line images, so plan on **synthetic generation** (render Kurdish corpus
text across many fonts with scan-like augmentation). Keep the gold set strictly
held out from training, and re-run the Accuracy Report afterwards to confirm
English and Arabic did **not** regress.

---

## Tests

```powershell
python -m pytest tests/ -q
```

109 tests covering normalization (each rule in isolation, plus proof the
Kurdish gate cannot reach Arabic), script detection, PDF/image ingest including
multi-page TIFF, schema round-tripping with Unicode, end-to-end pipeline wiring
via a stub engine, and Streamlit page rendering.

Useful scripts:

```powershell
python scripts/make_sample_doc.py     # generate a 4-script test document
python scripts/smoke_test.py          # one page through the model, timed
python scripts/score_sample.py --json data/output/sample_multilingual.json
python scripts/ablate_rules.py        # what each normalization rule is worth
python scripts/probe_gpu.py           # run ON the GPU box before Phase 4
```

---

## Layout

```
src/qai_ocr/
  config.py         settings from .env
  ingest.py         PDF/image -> page images
  engines/          base, paddle_pipeline, llamacpp_direct
  normalize.py      Unicode / Arabic / Kurdish rules
  script_detect.py  per-block language tagging
  schema.py         pydantic models = the JSON contract
  pipeline.py       orchestration
  metrics.py        CER / WER / confusions
app/                Streamlit UI
scripts/            serve, download, run, probe_gpu, build_sft_dataset
```
