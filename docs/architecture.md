# Architecture & compute budget

## Why Llama-style

I wrote Kawi from scratch in PyTorch (`src/kawi/model/model.py`, ~200 lines), but the
module names and conventions deliberately mirror `LlamaForCausalLM`. The reason is simple:

- **RMSNorm** pre-norm, **SwiGLU** MLP, **RoPE** (`rotate_half` convention), no bias.
- **GQA** (12 query heads, 4 KV heads): 3x smaller KV cache, lighter inference.
- **Tied** embedding with `lm_head`: saves 24.6 million parameters on a 32k vocab.
- Normal init 0.02; residual projections (`o_proj`, `down_proj`) scaled by `1/sqrt(2L)`.

By following the same conventions, Kawi's weights plug straight into the existing
ecosystem (transformers, llama.cpp, Ollama, vLLM) with no special code.
`tests/test_pipeline.py` verifies that the exported logits match the original model
(tolerance 1e-4) and that the chat template is identical.

## Tokenizer

Byte-level BPE (GPT-2 pre-tokenizer), 32,000 tokens, trained from 120 thousand mixed documents (tokenizer_sample 2x 60k)
(~45% code from the `py`/`code`/`git` parts, ~10% technical Q&A, ~17% English, ~28% Indonesian). Code-mode normalization
does not touch indentation, so BPE learns tokens for blocks of spaces/tabs. Special tokens have fixed IDs
and exist from the start of pretraining so later phases never need to change the vocab:

| ID | Token | Purpose |
|---|---|---|
| 0 | `<\|pad\|>` | padding |
| 1 | `<\|bos\|>` | document start |
| 2 | `<\|eos\|>` | document end (pretraining) |
| 3-5 | `<\|system\|>` `<\|user\|>` `<\|assistant\|>` | chat roles |
| 6 | `<\|end\|>` | end of chat turn (instruct stop token) |
| 7-9 | `<\|fim_prefix\|>` `<\|fim_middle\|>` `<\|fim_suffix\|>` | fill-in-the-middle |
| 10 | `<\|repo_name\|>` | repo name metadata |
| 11 | `<\|file_sep\|>` | path/file separator (cross-file context) |
| 12-13 | `<\|think\|>` `<\|/think\|>` | reasoning blocks (`reasoning` field in SFT) |
| 14-15 | `<\|tool_call\|>` `<\|tool_result\|>` | tool interaction (agent phase) |
| 16-23 | `<\|reserved_0\|>` ... `<\|reserved_7\|>` | reserved |

Special-token strings appearing in raw data are removed (`strip_special`), so the data
cannot inject control tokens.

### FIM format

Code documents are converted to FIM with probability `fim_rate` (default 0.5), cut at two random
character-level points:

- PSM: `<|fim_prefix|>start<|fim_suffix|>end<|fim_middle|>middle<|eos|>`
- SPM: `<|fim_prefix|><|fim_suffix|>end<|fim_middle|>start middle<|eos|>`

At inference: `kawi generate --prompt "start" --suffix "end"`.

## Data mix

`TokenLoader` samples shards per source according to the `train.mix` weights in the config
(`py` 0.18, `code` 0.20, `git` 0.07, `tech` 0.25, `en` 0.15, `id` 0.15). Source names come from the prefix
of the part name (`py-p00` -> `py`). Source details in [data/README.md](../data/README.md).

## Kawi-100M compute budget

| Item | Value |
|---|---|
| Parameters | 100,092,672 |
| Context | 1024 tokens |
| Target tokens | 10,000 steps x 524,288 tokens = 5.24 billion (~52 tokens/parameter) |
| Training FLOP (~6·N·D) | ~3.1 x 10^18 (excluding attention; context is 1024) |
| Batch | 8 sequences x 1024 x 32 accumulation x 2 GPUs |
| Sessions | Up to 650 minutes per Kaggle session; scheduled sessions are automated |

The active config is `configs/kawi-100m.yaml`: `micro_batch: 8`, `grad_accum: 32`,
`max_seq_len: 1024`, and `max_steps: 10000`. The effective token budget is 524,288
tokens per optimizer step across 2 GPUs.

**Progress snapshot (2026-12-14, session 4):** latest recorded report shows step 8,406 / 10,000
(84.06%), approximately 4.41B / 5.24B tokens processed. Reported validation loss is 2.3231
(best so far). Session 4 stopped at its time budget after the weekly Kaggle GPU quota was
exhausted, not because of an error. Remaining work is 1,594 steps (~9.3 GPU hours), planned
after the quota reset on 2026-12-20. This is a dated report, not a live checkpoint query.
Use the private checkpoint repository's `log.jsonl`, `summary.json`, and `eval.json` for
authoritative current state and final per-source/benchmark metrics.

## Kawi-20M (ablation)

`configs/kawi-20m.yaml`: dim 384, 6 layers, 6 heads (2 KV), context 1024, 21.73 million parameters,
3,000 steps x 262,144 tokens (~0.8 billion). I use this small model to test one recipe change per
session — if the result is bad, the loss is cheap.

## Evaluation

Details in [evaluation.md](evaluation.md): bpb per source, execution-based HumanEval/MBPP pass@k,
the SE golden set, and the release gate (`kawi gate`) which also rejects
a release if pass@1 drops.
