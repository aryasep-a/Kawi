"""Konversi SFT v3 — ekspansi ke ~10.000 pasangan (keputusan arya 13 Des 2026).

Sumber (SEMUA human-written/curated — aturan keras no-distillation, lisensi
diverifikasi dari card asli 13 Des):
1. databricks/databricks-dolly-15k  CC BY-SA 3.0   (3.000 + 423 tambahan)
2. OpenAssistant/oasst1             Apache-2.0     (2.500 + 423 tambahan)
3. common-pile/stackexchange_filtered CC BY-SA 4.0 (2.000 + 422 tambahan,
   konversi DETERMINISTIK atas corpus sendiri)
4. QA extractive (konversi deterministik: pertanyaan + jawaban span asli):
   - google-research-datasets/tydiqa (primary_task, subset indonesian) Apache-2.0
   - SEACrowd/idk_mrc CC BY-SA 4.0 — WAJIB subset HUMAN saja ("human"/"human_filt");
     subset model_gen (question generation model) TIDAK BOLEH masuk
   - rajpurkar/squad v1.1 CC BY-SA 4.0 (EN)

Output: data/raw/sft-v3-<sumber>.jsonl (format {"messages": [...]}, sama dengan
prep-sft). Semua pasangan menyimpan provenance: source, subset, license.
Target per sumber dikontrol --limit; seleksi kualitas final tetap lewat prep-sft
(dedup + kontaminasi golden otomatis).

Jalankan: ~/venv/bin/python scripts/convert_sft_v3.py --source dolly --limit 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw"


def _token():
    import os

    tok = os.environ.get("HF_TOKEN")
    if not tok:
        gt = Path.home() / ".gh_tokens"
        if gt.exists():
            for line in gt.read_text().splitlines():
                if line.startswith("HF_TOKEN="):
                    tok = line.split("=", 1)[1]
    if not tok:
        raise SystemExit("HF_TOKEN tidak ada (~/.gh_tokens atau env)")
    return tok


def _parquet_iter(repo, config=None, split="train"):
    """Stream baris parquet pertama yang ada untuk (repo, config, split)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    api = HfApi(token=_token())
    files = api.list_repo_files(repo, repo_type="dataset")
    sel = [f for f in files if f.endswith(".parquet") and split in f]
    if config:
        sel = [f for f in sel if config in f] or sel
    if not sel:
        raise SystemExit(f"tidak ada parquet di {repo} (config={config})")
    f = sorted(sel)[0]
    local = Path(api.hf_hub_download(repo, f, repo_type="dataset"))
    pf = pq.ParquetFile(local)
    cols = pf.schema.names
    for batch in pf.iter_batches(batch_size=1000):
        rows = [dict(zip(cols, r, strict=False)) for r in zip(*[c.to_pylist() for c in batch.columns], strict=False)]
        yield from rows


def _emit(path, pairs, limit):
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for m in pairs:
            if limit and n >= limit:
                break
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
            n += 1
    print(f"[ok] {path.name}: {n} pasangan", flush=True)
    return n


# ---------------- konverter per sumber ----------------


def conv_dolly(limit):
    """dolly-15k: instruction/context/response — human-written (karyawan Databricks)."""
    import json as _json

    from huggingface_hub import hf_hub_download

    local = Path(
        hf_hub_download(
            "databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset", token=_token()
        )
    )

    def gen():
        with local.open(encoding="utf-8") as fh:
            for line in fh:
                r = _json.loads(line)
                q, a = (r.get("instruction") or "").strip(), (r.get("response") or "").strip()
                if not q or not a:
                    continue
                ctx = (r.get("context") or "").strip()
                user = f"{q}\n\nKonteks:\n{ctx}" if ctx else q
                yield {
                    "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": a}],
                    "source": "dolly-15k",
                    "license": "CC BY-SA 3.0",
                }

    return _emit(OUT / "sft-v3-dolly.jsonl", gen(), limit)


def conv_oasst1(limit):
    """oasst1: trees -> percakapan multi-turn; human-written; filter ketat."""
    import gzip

    from huggingface_hub import hf_hub_download

    fname = "2023-04-12_oasst_ready.messages.jsonl.gz"
    local = Path(hf_hub_download("OpenAssistant/oasst1", fname, repo_type="dataset", token=_token()))
    msgs, kids = {}, {}
    with gzip.open(local, "rt", encoding="utf-8") as fh:
        for line in fh:
            m = json.loads(line)
            if m.get("deleted") or m.get("synthetic") or m.get("review_result") is False:
                continue
            if m.get("lang") not in ("id", "en") or not (m.get("text") or "").strip():
                continue
            msgs[m["message_id"]] = m
            if m.get("parent_id"):
                kids.setdefault(m["parent_id"], []).append(m["message_id"])
    import random

    rng = random.Random(7)
    roots = [mid for mid, m in msgs.items() if not m.get("parent_id")]
    rng.shuffle(roots)

    def gen():
        for root in roots:
            chain, cur = [msgs[root]], root  # root (promptor/user) WAJIB ikut — kalau tidak,
            while cur in kids:  # percakapan mulai dari assistant dan ditolak _valid
                cur = rng.choice(kids[cur])
                chain.append(msgs[cur])
            if len(chain) < 2:
                continue
            messages = []
            for m in chain:
                role = "user" if m["role"] == "prompter" else "assistant"
                if messages and messages[-1]["role"] == role:
                    break  # role ganda = strukturnya jelek, buang rantai
                messages.append({"role": role, "content": m["text"].strip()})
            if len(messages) >= 2 and messages[-1]["role"] == "assistant":
                yield {"messages": messages, "source": "oasst1", "license": "Apache-2.0"}

    return _emit(OUT / "sft-v3-oasst1.jsonl", gen(), limit)


def conv_stackexchange(limit):
    """SE filtered (common-pile/stackexchange_filtered) -> pasangan Q&A.
    Format repo: stackexchange-dolma-NNNN.json.gz, JSONL Dolma per baris
    {id, text, ...}. Konversi deterministik atas corpus sendiri (CC BY-SA)."""
    import gzip
    import json as _json

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=_token())
    files = sorted(
        f
        for f in api.list_repo_files("common-pile/stackexchange_filtered", repo_type="dataset")
        if f.endswith(".json.gz")
    )
    if not files:
        raise SystemExit("stackexchange_filtered: tidak ada file json.gz")

    def gen():
        for fname in files:
            local = Path(
                hf_hub_download("common-pile/stackexchange_filtered", fname, repo_type="dataset", token=_token())
            )
            with gzip.open(local, "rt", encoding="utf-8") as fh:
                for line in fh:
                    r = _json.loads(line)
                    text = (r.get("text") or "").strip()
                    if len(text) < 120:
                        continue
                    parts = text.split("\n\n", 1)
                    if len(parts) < 2 or len(parts[1]) < 60:
                        continue
                    q, a = parts[0].strip()[:2000], parts[1].strip()[:4000]
                    yield {
                        "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                        "source": "stackexchange",
                        "license": "CC BY-SA 4.0",
                    }

    return _emit(OUT / "sft-v3-stackexchange.jsonl", gen(), limit)


def _extractive_qa(rows, source, license_str, min_c=80, max_c=4000):
    def gen():
        for r in rows:
            ctx, q = (r.get("context") or "").strip(), (r.get("question") or "").strip()
            ans = r.get("answers")
            text = ""
            if isinstance(ans, dict) and ans.get("text"):
                text = (ans["text"][0] or "").strip()
            elif isinstance(ans, str):
                text = ans.strip()
            if not ctx or not q or not text:
                continue
            if not (min_c <= len(ctx) <= max_c):
                continue
            yield {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Baca teks berikut lalu jawab pertanyaannya.\n\n{ctx}\n\nPertanyaan: {q}",
                    },
                    {"role": "assistant", "content": text},
                ],
                "source": source,
                "license": license_str,
            }

    return gen


def conv_tydiqa(limit):
    """TyDi QA primary_task subset indonesian — Apache-2.0, QA crowdsourced.
    Parquet 12 shard; kolom diakses by INDEX karena banyak kolom bernama
    'element'. Jawaban = passage_answer_candidates[annotations.passage_answer_candidate_index]."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    token = _token()
    rows = []
    n_shards = 12
    for s in range(n_shards):
        fname = f"primary_task/train-{s:05d}-of-{n_shards:05d}.parquet"
        local = Path(hf_hub_download("google-research-datasets/tydiqa", fname, repo_type="dataset", token=token))
        pf = pq.ParquetFile(local)
        for b in pf.iter_batches(batch_size=4096):
            cols = [c.to_pylist() for c in b.columns]
            names = b.schema.names  # pf.schema.names salah (nama nested), pakai batch schema
            langs = cols[names.index("language")]
            qcol = cols[names.index("question_text")]
            pacs = cols[names.index("passage_answer_candidates")]
            anns = cols[names.index("annotations")]
            docs = cols[names.index("document_plaintext")]
            for i, lang in enumerate(langs):
                if lang != "indonesian":
                    continue
                ctx = (docs[i] or "").strip()
                q = (qcol[i] or "").strip()
                ann = anns[i] or {}
                pa_idx = (ann.get("passage_answer_candidate_index") or [None])[0]
                pac = pacs[i] or {}
                starts = pac.get("plaintext_start_byte") or []
                ends = pac.get("plaintext_end_byte") or []
                if pa_idx is None or pa_idx < 0 or pa_idx >= len(starts):
                    continue
                sa, ea = starts[pa_idx], ends[pa_idx]
                if sa is None or ea is None or ea <= sa or not ctx or not q:
                    continue
                # byte offset dari HF adalah byte (UTF-8); slice byte lalu decode
                ans_bytes = ctx.encode("utf-8")[sa:ea]
                text = ans_bytes.decode("utf-8", errors="ignore").strip()
                if not text:
                    continue
                rows.append({"context": ctx, "question": q, "answers": {"text": [text]}})
    gen = _extractive_qa(rows, "tydiqa-id", "Apache-2.0")
    return _emit(OUT / "sft-v3-tydiqa-id.jsonl", gen(), limit)


def conv_idk_mrc(limit):
    """IDK-MRC — HANYA subset human/human_filt (pertanyaan human-written).
    subset model_gen (QG model) DILARANG masuk (aturan keras no-distillation).
    Sumber: repo resmi GitHub rifkiaputri/IDK-MRC, direktori dataset/idk_mrc/
    (subset human). Direktori dataset/baseline/ (human_filt/model_gen) TIDAK
    diunduh sama sekali."""
    import json as _json

    local_dir = Path(__file__).resolve().parent.parent / "data" / "raw" / "idk-mrc"
    rows = []
    for name in ("train.json", "valid.json"):
        p = local_dir / name
        if not p.exists():
            raise SystemExit(
                f"IDK-MRC: {name} tidak ada di data/raw/idk-mrc — unduh HANYA "
                "dataset/idk_mrc/ dari github.com/rifkiaputri/IDK-MRC (subset human). "
                "DILARANG memakai dataset/baseline/model_gen."
            )
        data = _json.loads(p.read_text())
        for art in data:
            for qa in art.get("qas", []):
                answers = qa.get("answers") or []
                rows.append(
                    {
                        "context": art.get("context", ""),
                        "question": qa.get("question", ""),
                        "answers": {"text": [a.get("text", "") for a in answers]},
                    }
                )
    gen = _extractive_qa(rows, "idk-mrc-human", "CC BY-SA 4.0")
    return _emit(OUT / "sft-v3-idk-mrc.jsonl", gen(), limit)


def conv_squad(limit):
    """SQuAD v1.1 (EN) — CC BY-SA 4.0, QA crowdsourced."""
    rows = []
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=_token())
    files = sorted(
        f
        for f in api.list_repo_files("rajpurkar/squad", repo_type="dataset")
        if f.endswith(".parquet") and "plain_text/train" in f
    )
    local = Path(hf_hub_download("rajpurkar/squad", files[0], repo_type="dataset", token=_token()))
    pf = pq.ParquetFile(local)
    # schema squad parquet: ['id','title','context','question','item','item'] —
    # ada dua kolom 'item' (answers struct + title), jadi akses by index, bukan nama
    for b in pf.iter_batches(batch_size=1000):
        names = pf.schema.names
        for r in zip(*[c.to_pylist() for c in b.columns], strict=False):
            d = dict(zip(names, r, strict=False))
            answers = d[names[-2]]  # kolom 'item' pertama = answers struct
            rows.append(
                {
                    "context": d.get("context"),
                    "question": d.get("question"),
                    "answers": {"text": list(answers.get("text") or [])},
                }
            )
    gen = _extractive_qa(rows, "squad-v11", "CC BY-SA 4.0")
    return _emit(OUT / "sft-v3-squad.jsonl", gen(), limit)


CONVERTERS = {
    "dolly": conv_dolly,
    "oasst1": conv_oasst1,
    "stackexchange": conv_stackexchange,
    "tydiqa-id": conv_tydiqa,
    "idk-mrc": conv_idk_mrc,
    "squad": conv_squad,
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=sorted(CONVERTERS) + ["all"], required=True)
    ap.add_argument("--limit", type=int, default=None, help="batas pasangan per sumber")
    a = ap.parse_args()
    targets = sorted(CONVERTERS) if a.source == "all" else [a.source]
    total = 0
    for s in targets:
        total += CONVERTERS[s](a.limit)
    print(f"TOTAL: {total} pasangan -> {OUT} (lanjut: kawi prep-sft utk dedup+kontaminasi)")


if __name__ == "__main__":
    main()
