"""Buat README (model card) Hugging Face untuk rilis Kawi dari config + hasil eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

CARD = """---
license: {license}
language: [code, en, id]
library_name: transformers
pipeline_tag: text-generation
tags: [code, software-engineering, computer-engineering, indonesian, kawi, from-scratch, fill-in-the-middle, llama-architecture]
datasets: [bigcode/starcoderdata, jon-tow/starcoderdata-python-edu, HuggingFaceTB/smollm-corpus,
           common-pile/stackexchange_filtered, HuggingFaceFW/fineweb-2, wikimedia/wikipedia]
---

# Kawi {stage_title} v{version}

Model AI untuk **software engineering, programming, dan computer engineering**, {params_m}M parameter,
**dilatih dari nol**:
arsitektur, tokenizer, dan bobot dibuat sendiri, tidak diturunkan dari model atau API AI lain.
{capability}

| | |
|---|---|
| Arsitektur | decoder-only gaya Llama (RMSNorm, RoPE, SwiGLU, GQA) |
| Layer / dim / head (KV) | {n_layers} / {dim} / {n_heads} ({n_kv_heads}) |
| Konteks | {max_seq_len} token |
| Tokenizer | BPE byte-level {vocab_size} token, dilatih pada campuran kode/Inggris/Indonesia; token FIM & antarfile |
| Step dilatih | {step} |

## Evaluasi

| Metrik | Nilai |
|---|---|
{eval_rows}

`bpb` (bits-per-byte) dihitung pada split validasi korpus sendiri (total dan per sumber); makin
kecil makin baik. `pass@1` = persentase soal HumanEval/MBPP yang lolos unit test (greedy).
`acc_norm` = akurasi pilihan ganda MMLU bidang teknik (tebakan acak = 0,25).

## Cara pakai

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{repo}")
model = AutoModelForCausalLM.from_pretrained("{repo}")
{usage}
```

## Data

| Sumber | Porsi | Lisensi |
|---|---|---|
| [starcoderdata-python-edu](https://huggingface.co/datasets/jon-tow/starcoderdata-python-edu) (skor >= 3) | 18% | CC-BY-4.0 |
| [StarCoderData](https://huggingface.co/datasets/bigcode/starcoderdata): 12 bahasa | 20% | Terms of Use The Stack |
| StarCoderData: commit, issue, notebook | 7% | Terms of Use The Stack |
| [Stack Exchange situs teknik + Stack Overflow (Common Pile)](https://huggingface.co/datasets/common-pile/stackexchange_filtered) | 15% | CC BY-SA |
| [FineWeb-Edu (SmolLM-Corpus)](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | 25% | ODC-By 1.0 |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) `ind_Latn` + [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) `20231101.id` | 15% | ODC-By 1.0 / CC BY-SA 4.0 |

50% dokumen kode dilatih dengan format fill-in-the-middle. Data latih didekontaminasi terhadap
HumanEval, MBPP, dan MMLU bidang teknik (13-gram). Shard tersimpan di `{data_repo}`.

## Keterbatasan

Model kecil yang dilatih dengan komputasi gratis: sering salah fakta, bisa mengulang, dan
{limits}. Jangan dipakai untuk keputusan penting.

Kode: https://github.com/aryasep-a/Kawi
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--stage", choices=["base", "instruct"], required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--data-repo", default="KawiLM/kawi-corpus")
    p.add_argument("--repo", default=None,
                   help="repo HF model tujuan; default dari stage (KawiLM/kawi-100m[-instruct])")
    p.add_argument("--license", default="apache-2.0")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    ev = json.loads(Path(a.eval).read_text())
    m = yaml.safe_load(Path(a.config).read_text())["model"]
    rows = []
    for k in ("loss", "ppl", "bpb", "tokens"):
        if k in ev:
            rows.append(f"| val {k} | {ev[k]} |")
    for bench, r in (ev.get("code") or {}).items():
        if "pass@1" in r:
            rows.append(f"| {bench} pass@1 | {r['pass@1']} |")
    for bench, r in (ev.get("knowledge") or {}).items():
        rows.append(f"| {bench} acc_norm | {r.get('acc_norm')} |")
    for src, r in (ev.get("by_source") or {}).items():
        rows.append(f"| bpb {src} | {r.get('bpb')} |")
    for k, v in (ev.get("golden") or {}).items():
        if k != "per_category" and v is not None:
            rows.append(f"| golden {k} | {v} |")
    base = a.stage == "base"
    # AUD-019: repo model tidak lagi hardcoded — bisa dioverride via --repo
    repo = a.repo or ("KawiLM/kawi-100m" if base else "KawiLM/kawi-100m-instruct")
    usage = (
        'ids = tok("def fibonacci(n):\\n    \\"\\"\\"Bilangan Fibonacci ke-n.\\"\\"\\"\\n", return_tensors="pt")\n'
        "print(tok.decode(model.generate(**ids, max_new_tokens=64)[0]))"
        if base
        else 'msgs = [{"role": "user", "content": "Tulis fungsi Python untuk membalik string."}]\n'
        "ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors=\"pt\")\n"
        "print(tok.decode(model.generate(ids, max_new_tokens=128, do_sample=True)[0]))"
    )
    card = CARD.format(
        license=a.license,
        stage=a.stage,
        stage_title="100M (base)" if base else "100M Instruct",
        version=a.version,
        capability=(
            "Dilatih pada kode 13 bahasa pemrograman, teks teknik, Inggris, dan Indonesia. "
            "Ini model **base** — belum di-instruction-tune, hanya melanjutkan teks/kode."
            if base
            else "Memahami instruksi bahasa Indonesia dan Inggris, serta kode di 13 bahasa pemrograman."
        ),
        params_m=round(ev.get("meta", {}).get("params", 0) / 1e6, 1),
        step=ev.get("meta", {}).get("step", "?"),
        vocab_size=m.get("vocab_size") if m.get("vocab_size") != "auto" else 32000,
        eval_rows="\n".join(rows) or "| - | - |",
        repo=repo,
        usage=usage,
        data_repo=a.data_repo,
        limits="hanya melanjutkan kode/teks (belum mengikuti instruksi)" if base
        else "kemampuan instruksi dan penalarannya terbatas; selalu jalankan test sebelum memakai kodenya",
        **{k: m[k] for k in ("n_layers", "dim", "n_heads", "n_kv_heads", "max_seq_len")},
    )
    Path(a.out).write_text(card)
    print(f"model card ditulis ke {a.out}")


if __name__ == "__main__":
    main()
