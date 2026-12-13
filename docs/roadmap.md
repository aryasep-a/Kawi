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

## F2. Kawi-20M ablation (complete)

- [x] Baseline a0 (val loss 2.9755)
- [x] Indonesian-mix experiments a1/a2; final 100M share remains 15%
- [x] Technical-Q&A mix a3: tech 25% selected (best reported validation loss 2.8965)
- [x] FIM gate a5: FIM 0.5 retained; no left-to-right regression recorded
- [x] Annealing gate a6: rejected (final val loss 3.0227 vs a0 2.9755)
- [x] Sequence-length gate a4: 2048 rejected; 100M remains at 1024

Gate: recipe decisions are measured and recorded in `docs/experiments/f2-ablation.md`.

## F3. Kawi-100M base

Gates (all measured at 20M before locking the recipe):

- [x] FIM gate (a5-fim0): PASSED — FIM 0.5 kept for 100m (no L2R regression; FIM-0 val 2.9884 vs a0 2.9755)
- [x] Annealing gate (a6-anneal): FAILED — final val 3.0227 vs a0 2.9755; annealing data-mix rejected for 100m
- [x] Seq-length gate (a4-seq2048): FAILED — 2048 rejected. bpb overall 1.1530 vs a0 1.1283; id/en/code/tech semua memburuk (git −0.007 ≈ noise); tok_s 84.5k vs 90k (−6%). Run pertama v22 OOM (micro_batch 16 × 2048); re-run 0b6cdf8 micro_batch 8 × grad_accum 16, token/step tetap 524.288. **Keputusan: kawi-100m seq 1024; 4096 gugur.**
- [x] Measure `tok_s` pada eksperimen 20M: ≈84.5k–90k tok/s di 2× T4. Angka 48–72 jam untuk 100M adalah estimasi ekstrapolasi awal, bukan throughput 100M yang sudah terukur; gunakan log 100M untuk estimasi aktual.

Decision rule (RESOLVED 2026-12-07): 100M uses **1024** — the seq gate rejected 2048
(a4: all sources worse, tok_s −6%); 4096 is ruled out.

- [x] Lock the 100M recipe: tech 25%, FIM 0.5, sequence length 1024, no annealing
- [~] Pretraining 10,000 steps (~5.24B tokens): latest recorded session-4 report (2026-12-14) is step 8,406 (84.06%), approximately 4.41B tokens processed; 1,594 steps remain
- [ ] Verify final checkpoint artifacts (`summary.json`, `eval.json`, complete `log.jsonl`) and run final evaluation after step 10,000
- [ ] Release `KawiLM/kawi-100m` (Safetensors + GGUF + model card) after release gates pass

**Latest recorded checkpoint snapshot (2026-12-14, session 4):** step 8,406/10,000; validation loss 2.3231 (best so far); 4.41B/5.24B tokens processed. Session 4 stopped at the time budget after the weekly Kaggle GPU quota was exhausted, not due to an error. Remaining work: 1,594 steps (~9.3 GPU hours), planned after quota reset on 2026-12-20. This is a dated report, not a live read of the private checkpoint repository. Per-source results and benchmark scores must be taken from the corresponding checkpoint `eval.json` before making release claims.

Gate (honest target for 100M / 5B tokens): bpb falls steadily on all sources; HumanEval
pass@1 >= 2%; MBPP pass@1 >= 3%; FIM produces parseable code. Engineering MMLU is recorded
as a baseline (at 100M it is expected to be near random, 0.25).

F3 operational note: the 100M run is underway. Keep actual throughput, session duration, resume events, and remaining-time estimates sourced from the checkpoint `log.jsonl`; do not reuse the 20M throughput estimate as if it were a measured 100M result.

## F4. Kawi-100M-Instruct (SFT preparation)

- [x] Implement SFT converter v3 for six human-written/curated sources: Dolly 15K, OpenAssistant 1, StackExchange filtered, TyDiQA Indonesian, IDK-MRC human/human_filt only, and SQuAD v1.1
- [x] Preserve source, subset (where applicable), and license provenance in converted records
- [x] Enforce no-distillation policy; IDK-MRC model-generated question subset is excluded
- [ ] Run converters and record actual pair counts per source
- [ ] Run `kawi prep-sft` for deduplication and golden-set contamination filtering
- [ ] Verify final retained dataset size, language mix, format quality, and licenses
- [ ] SFT + golden evaluation + code evaluation
- [ ] Build HumanEval-ID (manual translation of 164 docstrings)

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
