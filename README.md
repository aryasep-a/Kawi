# Kawi

A from-scratch, bilingual (Indonesian–English) language model — Kawi-100M pretraining in progress.

Status snapshot (2026-12-14; latest recorded session-4 report): **8,406 / 10,000 steps (84.06%)**,
approximately **4.41B / 5.24B training tokens**. The latest reported checkpoint has validation
loss **2.3231** (best so far). These are dated report metrics, not live telemetry; the checkpoint
repository is private. Session 4 ended at its time budget after the weekly Kaggle GPU quota was
exhausted, not because of a training error. The remaining 1,594 steps are estimated at ~9.3 GPU
hours; the next session is planned after the quota reset on 2026-12-20. Corpus F1 is released on Hugging Face
([KawiLM/kawi-corpus](https://huggingface.co/datasets/KawiLM/kawi-corpus), 11,671,849,461 train
tokens across 12 parts). The 20M recipe ablations and F3 recipe gates are complete: tech 25%,
FIM 0.5, sequence length 1024, no data annealing. See
[docs/experiments/f2-ablation.md](docs/experiments/f2-ablation.md) and
[docs/release-runbook.md](docs/release-runbook.md). SFT dataset converter v3 is implemented;
dataset assembly, preprocessing, fine-tuning, and release evaluation are not yet reported as
complete.

Want to try it quickly? You need Python 3.10+ and torch (see Usage):

```bash
pip install -e '.[dev,hub]'
python -m pytest -q
```

## What is this

Kawi is a pipeline for training a Llama-style language model (decoder-only with
RMSNorm, RoPE, SwiGLU, GQA) entirely from scratch. Autograd, the architecture, the
BPE tokenizer, the data pipeline, pretraining, SFT, evaluation, and export — I wrote
all of it in this repo. The model is bilingual Indonesian-English. I use no pretrained
weights, no third-party model APIs, and no distillation from other models.

## Status

A quick list of what exists and what doesn't yet.

Working:

- BPE tokenizer, released 11.67B-token corpus, and data pipeline (cleaning, FIM, decontamination, sharding).
- Llama-style 100M architecture and locked pretraining recipe.
- 100M pretraining run underway; latest recorded snapshot: step 8,406 / 10,000 (84.06%).
- Evaluation tooling: bits-per-byte, execution-based code evaluation, multiple choice, golden set, and release gate.
- SFT v3 converter for six human-written/curated sources; final preprocessing remains a separate `prep-sft` gate.

Not yet:

- Completed 100M pretraining and final base evaluation.
- Public Kawi-100M Base release.
- SFT dataset finalization, fine-tuning, Instruct evaluation, and release.

## Release plan

The story of this repo ends at **v1.5**; the next era (300/500M, new corpus, new recipe)
moves to a separate repository (`Kawi2`).

- **v0.5.0** — Kawi-100M **Base** (pretraining, in progress)
- **v1.0.0** — 100M **Base + Instruct (SFT)** with the current eval gates, as measured
- **v1.5.0** — a second recipe that attempts a satisfying pass (with measured seed
  noise as the significance bar; if it does not pass, v1.0 stays the honest final of
  the 100M era)
- After that: new era in `Kawi2`.

## Usage

Start with installation, then try the main CLI commands:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[dev,hub]'
```

Once installed, these CLI commands are ready to use:

```bash
kawi tokenizer  # train the BPE tokenizer from the corpus
kawi prepare    # clean + tokenize the corpus into binary shards
kawi prep-sft   # clean instruction data (dedup + golden-set contamination check)
kawi train      # pretraining / SFT from a YAML config
kawi eval       # bits-per-byte (total & per data source) + golden set
kawi eval-mc    # multiple choice (MMLU English CS/ML subjects & local tasks): acc & acc_norm
kawi eval-code  # HumanEval / MBPP / local tasks: run unit tests, pass@k
kawi gate       # compare candidate eval results against the previous release
kawi export     # export a checkpoint to Hugging Face (Llama) format
kawi generate   # try the model from the terminal
```

Example of generating text from a checkpoint:

```bash
kawi generate --ckpt artifacts/run/best.pt --tokenizer artifacts/tokenizer \
              --prompt "def add(a, b):" --suffix "    return c"
```

To run the tests:

```bash
python -m pytest -q
```

## ONNX export (Kawi Live pipeline)

`scripts/export_onnx.py` converts any Kawi checkpoint into a browser-ready ONNX bundle:

```
pip install -e ".[dev]"   # pulls onnx + onnxruntime
python scripts/export_onnx.py --ckpt artifacts/tiny/run/best.pt --out artifacts/tiny/onnx
```

Pipeline: `ckpt.pt` → `model.safetensors` (HF layout) → `model.onnx` (opset 17,
dynamic batch/seq, KV-cache `past_key_values`/`present` I/O following the HF ONNX
naming convention) → `model_int8.onnx` (dynamic int8 weight quantization).
The CLI prints a JSON manifest with all artifact paths and the checkpoint step.

Status: the **export pipeline is complete and CI-tested**. Tests
(`tests/test_export_onnx.py`) export a randomly-initialized 2-layer/dim-64 model and
assert torch vs onnxruntime logits match (atol 1e-3) for prefill and multi-step
KV-cache decoding, plus an int8-quantized end-to-end run — no real checkpoint needed.

**The Kawi Live web demo is already live** at https://aryaseptian.my.id — it runs the
public kawi-20m-ckpt-a0 weights (fp16 npz) as numpy inference on the server, no AI API
involved; user corrections are stored for future SFT via the site's learn endpoint.
Note for the browser (onnxruntime-web WASM) path: dynamic int8 emits
`MatMulInteger`, which some WASM builds cannot load — if that happens, re-quantize as
static QDQ int8 with a calibration set (the approach used in aksara-vision).

## Structure

The main directory tree of the repo, so you know where to start reading:

```
src/kawi/         main library: model, tokenizer, data, train, eval, export
configs/          YAML configs for pretraining and SFT
data/             data artifacts (raw, processed, eval results)
eval/             evaluation results; eval tasks live in src/kawi/eval/
kaggle/           kernels for prepare and pretraining on Kaggle
scripts/          helper scripts
docs/             documentation for architecture, evaluation, roadmap, and brand
tests/            pytest tests
```

## License

Code: MIT. Model weights (once released): Apache-2.0.
