# Kawi roadmap

Every phase has an **exit gate**. The next phase only starts after the previous phase's
gate passes and its results are recorded (logs, `eval.json`, model card). The technical
reason for each decision is in [PLAN.md](PLAN.md).

## F0. Foundations (done)

- [x] NumPy autograd from scratch (`kawi.scratch`): Tensor, backprop, cross-entropy, RMSNorm
- [x] Mini transformer + manual Adam; gradients verified identical to PyTorch
- [x] Llama-style transformer in PyTorch (`kawi.model`), HF/GGUF export tested
- [x] BPE tokenizer with 24 special tokens (chat, FIM, cross-file, reasoning, tools)
- [x] Code data pipeline: quality filtering, repo metadata, FIM, decontamination
- [x] Execution eval (`kawi eval-code`: HumanEval, MBPP, pass@k) + release gate
- [x] Cross-field knowledge eval (`kawi eval-mc`: engineering-field MMLU)
- [x] Technical Q&A sources across 12 fields (36 Stack Exchange sites + Stack Overflow)
- [x] Engineering golden set of 48 prompts (10 capabilities, 12 fields)
- [x] Kaggle + GitHub Actions + Hugging Face automation; end-to-end CI smoke test

Gate: CI green, all tests pass, NumPy autograd identical to PyTorch. **Passed** — the external
audit by four parties is complete and its main findings are fixed. A follow-up independent audit
(December 2026) found two training/export bugs — final eval skipped at `max_steps`, and a fragile
EOS id in the HF export — both fixed in `train.py` / `export.py`; per-source & per-language
tokenizer fertility is now recorded in `meta_<part>.json`.

## F1. Data & tokenizer (active phase)

- [x] Accept the StarCoderData Terms of Use on Hugging Face (accepted December 2026; gated access verified)
- [x] Run `prepare-data` per part, one at a time: `py-p00` (trains the tokenizer) ->
      `code-p00` -> `git-p00` -> `tech-p00` -> `en-p00` -> `id-p00` -> the rest (`tech-p01` etc.)
      (semua 12 part katalog selesai; total 11,67 miliar token train — lihat `docs/data-card.md`)
- [x] Record tokenizer fertility (tokens per byte) per source and per programming language
      (Python gabungan 0,2983 tok/byte — lolos gate ≤ 0,35; per part ada di `shards/meta_*.json`)
- [x] Record filter statistics (how many files are dropped, and why) and the decontaminated document count
      (12.030.272 dokumen lolos dekontaminasi dari ±12,99 juta input; rincian per part di `docs/data-card.md`)
- [x] Full data card in the `KawiLM/kawi-corpus` repo (juga di `docs/data-card.md`)

Gate: total token train harus menutup kebutuhan pretraining target (≥ 6 miliar total untuk
fase 20M–100M; cap per sumber `git` 600 juta adalah batas katalog, bukan kekurangan data —
lihat catatan gate di `docs/data-card.md`); Python code fertility
<= 0.35 tokens/byte; no special tokens inside the data. **Status: terverifikasi 2026-12-05
(11,67 miliar token; fertility 0,2983; 0 special token pada spot-check 250 juta token).**

F1 risk (resolved): the StarCoderData Terms of Use were accepted on Hugging Face in December 2026;
gated read access is verified. The remaining cost is session time: each part is one Kaggle CPU session.

## F2. Kawi-20M ablation

- [x] 20M baseline with the default mix (a0: val loss 2.9755)
- [ ] FIM 0 vs 0.5 (left-to-right bpb on `py` must not get worse)
- [x] Indonesian share 10% / 15% / 25% (a1 2.9623 best, a2 3.0746; keep id 15% for 100M)
- [~] `tech` share 10% / 15% / 25% (a3 running)
- [ ] Final 10% annealing with educational data vs without

Gate: the final recipe is chosen based on bpb per source, recorded in `docs/experiments/`.

## F3. Kawi-100M base

Gates (all measured at 20M before locking the recipe):

- [x] FIM gate (a5-fim0): PASSED — FIM 0.5 kept for 100m (no L2R regression; FIM-0 val 2.9884 vs a0 2.9755)
- [x] Annealing gate (a6-anneal): FAILED — final val 3.0227 vs a0 2.9755; annealing data-mix rejected for 100m
- [x] Seq-length gate (a4-seq2048): FAILED — 2048 rejected. bpb overall 1.1530 vs a0 1.1283; id/en/code/tech semua memburuk (git −0.007 ≈ noise); tok_s 84.5k vs 90k (−6%). Run pertama v22 OOM (micro_batch 16 × 2048); re-run 0b6cdf8 micro_batch 8 × grad_accum 16, token/step tetap 524.288. **Keputusan: kawi-100m seq 1024; 4096 gugur.**
- [x] Measure `tok_s`: 20M ≈ 84.5k–90k tok/s di 2× T4 → kawi-100m (5.2B) ≈ 48–72 jam ≈ 2–3 minggu @ 30 j/minggu

Decision rule (RESOLVED 2026-12-07): 100M uses **1024** — the seq gate rejected 2048
(a4: all sources worse, tok_s −6%); 4096 is ruled out.

- [ ] Pretraining 10,000 steps (~5.2 billion tokens), 2 Kaggle sessions per week
- [ ] Measure `tok_s` in the first session, recompute the weekly estimate
- [ ] Eval every session: bpb per source, HumanEval & MBPP pass@1, engineering MMLU
- [ ] Release `KawiLM/kawi-100m` (safetensors + GGUF + model card)

Gate (honest target for 100M / 5B tokens): bpb falls steadily on all sources; HumanEval
pass@1 >= 2%; MBPP pass@1 >= 3%; FIM produces parseable code. Engineering MMLU is recorded
as a baseline (at 100M it is expected to be near random, 0.25).

F3 risk: T4 throughput for 100M has never been measured (20M measured ~90k tok/s on 2x T4). `tok_s` must be measured in the first 100M Kaggle session before
the weekly pretraining estimate is considered final.

## F4. Kawi-100M-Instruct (SFT)

- [ ] Assemble SFT data without distillation: CommitPackFT, MBPP train, APPS, CodeContests
- [ ] Write 300-1000 Indonesian examples myself covering the 10 capabilities (coding, debugging,
      building, evaluating, auditing, testing, designing, optimizing, analyzing, maintaining),
      some with the `reasoning` field
- [ ] Build HumanEval-ID (manual translation of 164 docstrings)
- [ ] SFT + golden eval + code eval

Gate: `indonesian_rate` >= 0.8; `format_rate` up from base; HumanEval/MBPP not down
more than 1 point from base.

## F5. Learning from execution

- [ ] Expert-iteration loop: sample -> run tests -> keep the passing ones -> re-SFT
- [ ] Output-prediction data from executing corpus functions (CRUXEval-style)
- [ ] CRUXEval and MultiPL-E evals

Gate: every loop raises pass@1 on benchmarks not used in training; stop
when the gain is < 0.5 points for two consecutive rounds.

## F6. Scale: Kawi2 (300/500M — repo baru)

**Keputusan 2026-12-07 (Arya):** era 100M selesai di repo ini dengan v1.5 (v0.5.0 Base,
v1.0.0 Base+Instruct dengan pola gate sekarang, v1.5.0 racikan baru yang cari lolos
memuaskan). Era berikutnya pindah ke **repo baru `Kawi2`** — corpus baru, racikan baru,
token budget baru, semuanya dari awal; versi restart di repo baru.

- [ ] Apply to TPU Research Cloud with the F3-F5 results as a portfolio
- [ ] Kawi2-300M (pertimbangkan 300M dulu; 500M ≈ 3 minggu GPU @30j/minggu), 4-8k context,
      repo-level pretraining (`<|repo_name|>`, `<|file_sep|>`)
- [ ] Non-code field share raised according to the ablation results
- [ ] CrossCodeEval (cross-file) and SWE-bench Lite evals

Gate: Kawi2 beats 100M on all benchmarks with the same recipe.

## F7. Depth in 12 fields

- [ ] Per-field verifiers: SQLite (databases), shell sandbox (Linux), `docker build`/lint (DevOps),
      Icarus Verilog (hardware), test apps (security)
- [ ] Learn-from-verification loops for each field
- [ ] Kawi-EngBench-ID: 12 fields x at least 20 verified Indonesian questions
- [ ] Kawi-1B if compute allows

Gate: EngBench-ID scores rise in every field without lowering HumanEval/MBPP.

## F8. Kawi Agent (layer on top of the core model)

Details in [agent.md](agent.md).

- [ ] `<|tool_call|>` / `<|tool_result|>` format in the chat template, sandbox harness
- [ ] Human-written trajectories for the format, then rejection sampling in the sandbox
- [ ] Tiered environments: one file -> small repo -> sysadmin/DevOps -> real repo (SWE-Gym)
- [ ] Kawi-AgentBench, SWE-bench Lite, Terminal-Bench evals

Gate: agent success rate rises and the core model metrics do not drop compared to Kawi Instruct.
