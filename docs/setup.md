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

## 4. Run order

Data is stored in the private HF dataset `KawiLM/kawi-corpus` (created automatically).

1. Actions > `prepare-data` > part `py-p00`. The first session also trains the tokenizer from the mixed
   sample (code/English/Indonesian). Wait for it to finish on Kaggle (check the kernel log).
2. Continue one at a time: `code-p00` -> `git-p00` -> `tech-p00` -> `en-p00` -> `id-p00`, then
   the rest (`tech-p01`, `py-p01`, `code-p01`, `en-p01`, `id-p01`, `id-p02`).
   **Do not run two parts concurrently**: all parts use the same Kaggle kernel
   (`kawi-prepare`), so a second push would overwrite the first session.
3. Actions > `pretrain` > Run workflow (after that it runs automatically Monday & Thursday). The kernel refuses
   to start if any source in `train.mix` has no shards yet.
4. Once `summary.json` in `KawiLM/kawi-100m-ckpt` shows step 10000:
   Actions > `release` > version `0.3.0`, stage `base`. The public release goes to `KawiLM/kawi-100m`.

At the end of every pretraining session, `eval.json` contains bpb per source, HumanEval/MBPP pass@1, and
engineering-field MMLU accuracy (`knowledge`). If you want to compute MMLU manually:

```bash
kawi eval-mc --ckpt artifacts/kawi-100m/best.pt --tokenizer artifacts/tokenizer \
              --tasks mmlu-eng --out artifacts/kawi-100m/eval.json
```

## 5. SFT (instruct stage)

For now SFT runs manually in a Kaggle GPU notebook:

```bash
kawi prep-sft data/raw/instruksi.jsonl --out-dir data/processed/sft
kawi train --config configs/kawi-100m-sft.yaml   # init_from = the pretraining ckpt.pt (not best.pt;
           # ckpt.pt is saved in full fp32, while best.pt is half-precision fp16 for inference)
kawi eval --ckpt artifacts/kawi-100m-sft/best.pt --golden data/eval/golden.jsonl \
           --out artifacts/kawi-100m-sft/eval.json
kawi eval-code --ckpt artifacts/kawi-100m-sft/best.pt --tasks humaneval,mbpp \
           --out artifacts/kawi-100m-sft/eval.json
```

Note the comment on the `kawi train` line above: use `ckpt.pt`, not `best.pt`. The SFT
data format is described in [data/README.md](../data/README.md). Upload `best.pt` + `eval.json`
to `KawiLM/kawi-100m-instruct-v2-ckpt`, then run `release` with stage `instruct`.

## 6. Kawi-20M ablation

Once the data is ready, you can run a small experiment: set the `KAWI_CONFIG` variable to
`configs/kawi-20m.yaml` and `KAWI_CKPT_REPO` to a separate checkpoint repo (e.g.
`aryasep-a/Kawi-20m-ablasi-ckpt`), then run `pretrain`. Remember to restore the
variables afterwards.

## 7. Effective minimum versions

The code uses `torch.amp.GradScaler(device_type)` and `is_bf16_supported(including_emulation=)`
with automatic fallbacks for torch 2.1-2.2; the comfortable version is torch >= 2.3. The
`torch>=2.1` floor in pyproject is not tested in CI (torch on Kaggle is not pinned).
