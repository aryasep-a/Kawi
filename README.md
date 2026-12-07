# Kawi

A from-scratch, bilingual (Indonesian–English) language model — in pretraining.

Status (2026-12-06): corpus **F1 released** on Hugging Face (11,729,405,914 tokens, 12 shards,
verifiable per-source gates — [KawiLM/kawi-corpus](https://huggingface.co/datasets/KawiLM/kawi-corpus)).
**F2 data-mix ablations** at 20M params are **complete** (a0 baseline, a1 id 10%, a2 id 25%,
a3 tech 25% — best val loss 2.8965), and the F3 recipe gates are measured: **FIM 0.5 kept**
(a5, no L2R regression), **data annealing rejected** (a6, final val 3.0227 vs a0 2.9755),
context-length gate rejected 2048 (a4) — 100M stays at seq 1024. Results are documented in
[docs/experiments/f2-ablation.md](docs/experiments/f2-ablation.md). Next: F3 recipe, then
pretraining **kawi-100m** (runbook rilis: [docs/release-runbook.md](docs/release-runbook.md)).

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

- BPE tokenizer and data pipeline (cleaning, FIM, decontamination, sharding).
- Model architecture, pretraining and SFT, export to Hugging Face Llama format.
- Bits-per-byte evaluation, execution-based code evaluation, multiple choice, release gate.

Not yet:

- The 100M base model (current checkpoints are 20M-param ablation runs; the
  a0 checkpoint is public at [KawiLM/kawi-20m-ckpt-a0](https://huggingface.co/KawiLM/kawi-20m-ckpt-a0)
  with a model card — stripped optimizer state, 82 MB; a1-a3 stay private until F3 locks
  the recipe).
- SFT fine-tuning and release; eval gates pass before any release.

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
