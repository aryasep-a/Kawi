"""Assemble SFT v1.0 sesuai komposisi terkunci (13 Des).

Cap per sumber -> dedup (dalam sumber) -> cap terukur -> gabung ->
dedup hash global -> kontaminasi golden -> shuffle -> split val.

Komposisi target (outer, train+val):
  dolly 3.000 | oasst1 2.500 | stackexchange 2.000
  QA: tydiqa-id (semua yang lolos, ~1.2k) | idk-mrc-human 1.000 | squad 791
  human-only 1.231 (data/processed/sft-v2) TIDAK digabung di sini —
  dipakai terpisah di tahap anneal (3-4 epoch) sesuai runbook.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from kawi.data import clean_records, dedup_records, find_contamination
from kawi.io import read_jsonl, write_json, write_jsonl

CAPS = {
    "dolly": 3000,
    "oasst1": 2500,
    "stackexchange": 2000,
    "tydiqa-id": None,  # semua yang lolos filter
    "idk-mrc-human": 1000,
    "squad": 791,
}
FILES = {
    "dolly": "data/raw/sft-v3-dolly.jsonl",
    "oasst1": "data/raw/sft-v3-oasst1.jsonl",
    "stackexchange": "data/raw/sft-v3-stackexchange.jsonl",
    "tydiqa-id": "data/raw/sft-v3-tydiqa-id.jsonl",
    "idk-mrc-human": "data/raw/sft-v3-idk-mrc.jsonl",
    "squad": "data/raw/sft-v3-squad.jsonl",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="data/eval/golden.jsonl")
    ap.add_argument("--out-dir", default="data/processed/sft-v1")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    stats: dict = {"per_source": {}}
    rows = []
    for src, path in FILES.items():
        print(f"[{src}] baca raw...", flush=True)
        raw = list(read_jsonl(path))
        cap = CAPS[src]
        if cap is not None and len(raw) > cap * 2:
            raw = random.Random(a.seed).sample(raw, cap * 2)  # oversample 2x utk buffer filter
        print(f"[{src}] clean ({len(raw)} raw, cap={cap})...", flush=True)
        cleaned = list(clean_records(raw, stats=stats))
        print(f"[{src}] clean -> {len(cleaned)}", flush=True)
        deduped = dedup_records(cleaned)
        print(f"[{src}] dedup -> {len(deduped)}", flush=True)
        if cap is not None and len(deduped) > cap:
            deduped = random.Random(a.seed).sample(deduped, cap)
        stats["per_source"][src] = {"raw": len(raw), "clean": len(cleaned), "kept": len(deduped)}
        rows.extend(deduped)
        del cleaned, deduped, raw
        import gc

        gc.collect()
        print(f"[{src}] selesai, total sementara {len(rows)}", flush=True)

    # dedup hash global (persis saja — murah)
    seen, rows2 = set(), []
    for r in rows:
        key = hashlib.sha1(json.dumps(r["messages"], sort_keys=True).encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            rows2.append(r)
    stats["duplikat_global_dibuang"] = len(rows) - len(rows2)
    rows = rows2

    hits = find_contamination(rows, list(read_jsonl(a.golden)))
    bad = {i for i, _, _ in hits}
    rows = [r for i, r in enumerate(rows) if i not in bad]
    stats["kontaminasi_dibuang"] = len(bad)

    random.Random(a.seed).shuffle(rows)
    n_val = max(1, int(len(rows) * a.val_ratio))
    out = Path(a.out_dir)
    stats["train"] = write_jsonl(out / "train.jsonl", rows[n_val:])
    stats["validation"] = write_jsonl(out / "validation.jsonl", rows[:n_val])
    stats["total"] = len(rows)
    stats["komposisi_final"] = dict(Counter(r.get("source") for r in rows))
    write_json(out / "stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
