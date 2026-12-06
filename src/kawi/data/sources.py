"""Katalog sumber korpus pretraining Kawi.

Setiap *bagian* (part) diproses dalam satu sesi Kaggle CPU dan menghasilkan shard
`train_<part>_NNNN.bin`. Awalan part sebelum "-" adalah nama sumber yang dipakai `train.mix`
di config (py, code, git, tech, en, id).

Semua dataset di bawah dibaca langsung dari Hugging Face secara streaming. Lisensi & syarat:
- bigcode/starcoderdata: gated, wajib klik "agree" pada Terms of Use The Stack (sekali saja).
- jon-tow/starcoderdata-python-edu: CC-BY-4.0 (turunan starcoderdata, diberi skor edukatif).
- HuggingFaceTB/smollm-corpus (fineweb-edu-dedup): ODC-By 1.0.
- HuggingFaceFW/fineweb-2 (ind_Latn): ODC-By 1.0.  wikimedia/wikipedia (20231101.id): CC BY-SA 4.0.
- common-pile/stackexchange_filtered: CC BY-SA (atribusi + share-alike; URL tiap dokumen ada di
  metadata). Dipakai hanya situs teknik (lihat TECH_SITES).
"""

from __future__ import annotations

import itertools
import random
import re
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field

SCD = "bigcode/starcoderdata"
PY_EDU = "jon-tow/starcoderdata-python-edu"
FW_EDU = "HuggingFaceTB/smollm-corpus"
FW2 = "HuggingFaceFW/fineweb-2"
WIKI = "wikimedia/wikipedia"
SE = "common-pile/stackexchange_filtered"

# Situs Stack Exchange yang mencakup 12 bidang Kawi (software, CS, database, jaringan, server/Linux,
# DevOps/cloud, keamanan, ML, hardware/elektronika, arsitektur sistem). Situs meta tidak dipakai.
TECH_SITES = frozenset(
    [f"{s}.stackexchange.com" for s in (
        "ai", "arduino", "codereview", "computergraphics", "crypto", "cs", "cseducators",
        "cstheory", "datascience", "dba", "devops", "dsp", "electronics", "emacs", "engineering", "gamedev",
        "hardwarerecs", "iot", "networkengineering", "opensource", "quantumcomputing", "raspberrypi",
        "retrocomputing", "reverseengineering", "robotics", "security", "softwareengineering", "softwarerecs",
        "sqa", "stats", "unix", "vi", "webmasters",
    )] + ["askubuntu.com", "serverfault.com", "superuser.com"]
)

# 12 bahasa selain Python, dipilih karena dominan di industri & dokumentasi Indonesia
CODE_LANGS = ["javascript", "typescript", "java", "c", "cpp", "c-sharp", "go", "rust", "php", "kotlin",
              "shell", "sql"]


@dataclass
class Source:
    repo: str
    files: list[str]
    min_score: int | None = None  # filter `int_score` (python-edu)
    sites: frozenset[str] | None = None  # filter `metadata.site` (Stack Exchange)
    config_name: str | None = None  # config dataset HF (wajib utk repo multi-config, mis. FineWeb-2)
    reader: str = "datasets"  # datasets | jsonl (file .json.gz dibaca langsung, skema bebas)


@dataclass
class Part:
    kind: str  # text | code | mixed
    sources: list[Source]
    max_tokens: int = 0  # batas token train per bagian (0 = habiskan sumber)
    langid: bool = False  # filter bahasa Indonesia (hanya untuk Wikipedia/web campuran)
    fim_rate: float = 0.0
    meta_rate: float = 0.0
    notes: str = ""
    extra: dict = field(default_factory=dict)


def _scd(lang: str, i: int) -> Source:
    return Source(SCD, [f"{lang}/train-{i:05d}-of-*.parquet"])


PARTS: dict[str, Part] = {
    # --- Indonesia (mix 15%) ---
    "id-p00": Part("text", [Source(WIKI, ["20231101.id/*.parquet"], config_name="20231101.id"),
                            Source(FW2, ["data/ind_Latn/test/*.parquet"], config_name="ind_Latn")],
                   langid=True, notes="Wikipedia id + FineWeb-2 ind_Latn test"),
    "id-p01": Part("text", [Source(FW2, ["data/ind_Latn/train/000_00000.parquet"], config_name="ind_Latn")],
                   max_tokens=1_000_000_000),
    "id-p02": Part("text", [Source(FW2, ["data/ind_Latn/train/000_00001.parquet"], config_name="ind_Latn")],
                   max_tokens=1_000_000_000),
    # --- Inggris edukatif (mix 25%) ---
    "en-p00": Part("text", [Source(FW_EDU, [f"fineweb-edu-dedup/train-{i:05d}-of-00234.parquet" for i in (0, 1)],
                            config_name="fineweb-edu-dedup")], max_tokens=1_000_000_000),
    "en-p01": Part("text", [Source(FW_EDU, [f"fineweb-edu-dedup/train-{i:05d}-of-00234.parquet" for i in (2, 3)],
                            config_name="fineweb-edu-dedup")], max_tokens=1_000_000_000),
    # --- Python edukatif (mix 18%) ---
    "py-p00": Part("code", [Source(PY_EDU, [f"data/train-{i:05d}-of-00125.parquet" for i in range(0, 40)], 3)],
                   max_tokens=1_200_000_000, fim_rate=0.5, meta_rate=0.5),
    "py-p01": Part("code", [Source(PY_EDU, [f"data/train-{i:05d}-of-00125.parquet" for i in range(40, 80)], 3)],
                   max_tokens=1_200_000_000, fim_rate=0.5, meta_rate=0.5),
    # --- 12 bahasa lain (mix 20%) ---
    "code-p00": Part("code", [_scd(lang, 0) for lang in CODE_LANGS], max_tokens=1_200_000_000, fim_rate=0.5,
                     meta_rate=0.5),
    "code-p01": Part("code", [_scd(lang, 1) for lang in CODE_LANGS], max_tokens=1_200_000_000, fim_rate=0.5,
                     meta_rate=0.5),
    # --- Varian FIM-0 (ablation a5, gate E1): sumber SAMA dengan py-p00/code-p00 tapi tanpa FIM.
    # Nama sumber beda ("pynf"/"codenf") supaya mix pretrain bisa memilih varian ini dan
    # shard-nya bisa di-upload berdampingan di kawi-corpus tanpa menimpa varian 0.5.
    "pynf-p00": Part("code", [Source(PY_EDU, [f"data/train-{i:05d}-of-00125.parquet" for i in range(0, 40)], 3)],
                     max_tokens=1_200_000_000, fim_rate=0.0, meta_rate=0.5),
    "codenf-p00": Part("code", [_scd(lang, 0) for lang in CODE_LANGS], max_tokens=1_200_000_000,
                       fim_rate=0.0, meta_rate=0.5),
    # --- commit, issue, notebook (mix 7%): bahan belajar review, debugging, dan penjelasan ---
    "git-p00": Part("code", [_scd("git-commits-cleaned", 0), _scd("github-issues-filtered-structured", 0),
                             _scd("jupyter-scripts-dedup-filtered", 0)], max_tokens=600_000_000),
    # --- tanya-jawab teknik (mix 15%): server, Linux, database, jaringan, keamanan, elektronika, ML ---
    # File diurutkan per situs (alfabetis): 0-10 & 42-43 berisi situs teknik selain Stack Overflow,
    # 11-41 berisi Stack Overflow. Pemetaan file -> situs diperiksa 2026-12-02.
    "tech-p00": Part("mixed", [Source(SE, [f"stackexchange-dolma-{i:04d}.json.gz"
                                           for i in (*range(0, 5), *range(7, 11), 42, 43)],
                                      sites=TECH_SITES, reader="jsonl")],
                     max_tokens=1_000_000_000, notes="situs teknik Stack Exchange"),
    "tech-p01": Part("mixed", [Source(SE, [f"stackexchange-dolma-{i:04d}.json.gz" for i in range(11, 21)],
                                      sites=frozenset(["stackoverflow.com"]), reader="jsonl")],
                     max_tokens=1_000_000_000, notes="Stack Overflow (bahasa Inggris)"),
}


# starcoderdata menyisipkan metadata di awal file, mis. "<gh_stars>1-10\n" atau "<reponame>a/b<filename>x.py"
_SCD_META = re.compile(r"^(?:<(?:reponame|filename|gh_stars)>[^<\n]*)+\n?")


def _record(r: dict) -> dict | None:
    text = r.get("content") or r.get("text")
    if text:
        text = _SCD_META.sub("", text)
    if not text:
        return None
    return {"text": text, "repo": r.get("max_stars_repo_name"), "path": r.get("max_stars_repo_path")}


def _iter_jsonl(repo: str, files: list[str]) -> Iterator[dict]:
    """Baca file .json/.json.gz dari repo dataset HF baris per baris (tanpa inferensi skema)."""
    import gzip
    import json

    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    for f in files:
        for path in sorted(fs.glob(f"datasets/{repo}/{f}")):
            with fs.open(path, "rb") as raw:
                fh = gzip.open(raw, "rt", encoding="utf-8") if path.endswith(".gz") else raw
                for line in fh:
                    if line.strip():
                        yield json.loads(line)


def keep(r: dict, src: Source) -> bool:
    if src.min_score is not None and (r.get("int_score") or 0) < src.min_score:
        return False
    if src.sites is not None and ((r.get("metadata") or {}).get("site") not in src.sites):
        return False
    return True


def stream_source(src: Source) -> Iterator[dict]:
    if src.reader == "jsonl":
        rows = _iter_jsonl(src.repo, src.files)
    else:
        from datasets import load_dataset

        # data_files SELALU dikirim: config_name hanya pilih builder; tanpa
        # data_files, load_dataset me-stream SELURUH split config (mis. 152 GB
        # untuk fineweb-2 ind_Latn train) dan mengabaikan src.files sepenuhnya.
        # Verifikasi: load_dataset_builder resolve tepat src.files baik glob
        # maupun eksplisit, dengan atau tanpa config_name (6 Des 2026).
        rows = load_dataset(
            src.repo,
            name=src.config_name,
            data_files=src.files,
            split="train",
            streaming=True,
        )
    for r in rows:
        if not keep(r, src):
            continue
        rec = _record(r)
        if rec:
            yield rec


def interleave(iters: list[Iterator], weights: list[float] | None = None, seed: int = 0) -> Iterator:
    """Ambil dokumen dari beberapa sumber bergantian (acak berbobot) sampai semua habis."""
    rng = random.Random(seed)
    live = list(range(len(iters)))
    w = list(weights or [1.0] * len(iters))
    while live:
        i = rng.choices(live, weights=[w[j] for j in live])[0]
        try:
            yield next(iters[i])
        except StopIteration:
            live.remove(i)


def stream_part(name: str) -> Iterator[dict]:
    part = PARTS[name]
    return interleave([stream_source(s) for s in part.sources], seed=zlib.crc32(name.encode()))


def tokenizer_sample(n_docs: int = 500_000, max_chars: int = 10_000, seed: int = 0) -> Iterator[str]:
    """Sampel untuk melatih tokenizer: ~45% kode, ~10% tanya-jawab teknik, ~17% Inggris, ~28% Indonesia.

    Porsi Indonesia sengaja di atas porsinya di pretraining (15%) supaya kata Indonesia tetap
    mendapat token utuh dan tidak terpecah jadi banyak potongan.
    """
    from kawi.data.clean import normalize_text

    groups = {
        "code": ([PARTS["py-p00"].sources[0], *PARTS["code-p00"].sources, PARTS["git-p00"].sources[0]], 0.45),
        "tech": (PARTS["tech-p00"].sources, 0.10),
        "en": (PARTS["en-p00"].sources, 0.17),
        "id": (PARTS["id-p00"].sources, 0.28),
    }
    iters, weights = [], []
    for srcs, share in groups.values():
        for s in srcs:
            iters.append(stream_source(s))
            weights.append(share / len(srcs))
    for d in itertools.islice(interleave(iters, weights, seed), n_docs):
        yield normalize_text(d["text"][:max_chars], code=True)
