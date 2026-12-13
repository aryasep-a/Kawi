# Automation setup

All heavy computation runs on Kaggle (free). GitHub Actions only ships kernels,
and Hugging Face stores data, checkpoints, and releases. Follow the steps below
in order; if something gets stuck, check the most common snag first: the
Hugging Face token and the not-yet-accepted Terms of Use.

## 1. Accounts & tokens

1. Hugging Face: create a **write** token at https://huggingface.co/settings/tokens.
   Then open https://huggingface.co/datasets/bigcode/starcoderdata, log in, and **accept the Terms of
   Use**. Do this before the first session, because the tokenizer sample and the `code-*`/`git-*`
   parts read StarCoderData (a gated dataset).
2. Kaggle: verify your phone number (required for GPU & internet), then create an API token at
   https://www.kaggle.com/settings (the `kaggle.json` file).

## 2. GitHub secrets (Settings > Secrets and variables > Actions)

| Name | Content |
|---|---|
| `HF_TOKEN` | Hugging Face write token (used by the `release` workflow) |
| `KAGGLE_USERNAME` | from `kaggle.json` |
| `KAGGLE_API_TOKEN` | from `kaggle.json` |

Optional variables (if you want to rename the HF repos): `KAWI_DATA_REPO`, `KAWI_CKPT_REPO`,
`KAWI_SFT_CKPT_REPO`, `KAWI_CONFIG`.

## 3. Kaggle Secrets

The kernels need `HF_TOKEN` inside Kaggle. After the `kawi-prepare` and `kawi-pretrain` kernels
are first created by the workflow:

1. Open the kernel on Kaggle, Edit, Add-ons > Secrets menu.
2. Add `HF_TOKEN`, check it for that kernel, Save Version.

The first session may fail because the secret is not yet attached; re-run the workflow after this step.

## 4. Run order and current state

The corpus and tokenizer preparation phase is complete. The 12 corpus parts and
11,671,849,461 training tokens are documented in [data-card.md](data-card.md);
do not rerun `prepare-data` unless a deliberate corpus rebuild is planned.

Kawi-100M pretraining is in progress. The latest recorded session-4 report (2026-12-14) is
8,406 / 10,000 steps (84.06%), approximately 4.41B / 5.24B tokens, with validation loss 2.3231
(best so far). Session 4 ended at the time budget after the weekly Kaggle GPU quota was exhausted,
not because of an error. Remaining work: 1,594 steps (~9.3 GPU hours), planned after quota reset
on 2026-12-20. This is a dated report, not live checkpoint status. Check `KawiLM/kawi-100m-ckpt`
before dispatching or changing any training job.

When `summary.json` confirms step 10,000 and final `eval.json` has been reviewed,
run Actions > `release` > version `0.5.0`, stage `base`. The public release target
is `KawiLM/kawi-100m`.

## 5. SFT (Instruct stage)

The SFT v3 converter is implemented in `scripts/convert_sft_v3.py`. It supports
Dolly 15K, OpenAssistant 1, filtered StackExchange, Indonesian TyDiQA, human-only
IDK-MRC subsets, and SQuAD v1.1. The no-distillation rule excludes IDK-MRC
model-generated questions. Converted records carry source/license provenance.

After base pretraining and release gates are handled, assemble and inspect the SFT
data. Run converters and record actual pair counts per source:

```bash
python scripts/convert_sft_v3.py --source all
```

Combine only approved converted source files into the intended training input, then
run `kawi prep-sft` for deduplication and golden-set contamination filtering. Record
per-source counts, removals, final language mix, format quality, and license metadata.
The target of approximately 10,000 pairs is a target, not a confirmed retained count.

Then train and evaluate:

```bash
kawi train --config configs/kawi-100m-sft.yaml
kawi eval --ckpt artifacts/kawi-100m-sft/best.pt --golden data/eval/golden.jsonl \
           --out artifacts/kawi-100m-sft/eval.json
kawi eval-code --ckpt artifacts/kawi-100m-sft/best.pt --tasks humaneval,mbpp \
           --out artifacts/kawi-100m-sft/eval.json
```

Use the full-precision pretraining `ckpt.pt` as `init_from`, not inference `best.pt`.
Review the SFT config's context length and release gate against the final base checkpoint
before training. Upload verified `best.pt` + `eval.json` to the configured private
Instruct checkpoint repository, then run `release` with stage `instruct`.

## 6. Kawi-20M ablation

Once the data is ready, you can run a small experiment: set the `KAWI_CONFIG` variable to
`configs/kawi-20m.yaml` and `KAWI_CKPT_REPO` to a separate checkpoint repo (e.g.
`aryasep-a/Kawi-20m-ablasi-ckpt`), then run `pretrain`. Remember to restore the
variables afterwards.

## 7. Effective minimum versions

The code uses `torch.amp.GradScaler(device_type)` and `is_bf16_supported(including_emulation=)`
with automatic fallbacks for torch 2.1-2.2; the comfortable version is torch >= 2.3. The
`torch>=2.1` floor in pyproject is not tested in CI (torch on Kaggle is not pinned).
