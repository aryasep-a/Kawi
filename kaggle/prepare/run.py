# Kernel Kaggle (CPU): siapkan tokenizer + shard pretraining Kawi, lalu unggah ke HF Datasets.
# Satu sesi = satu bagian (PART) dari katalog `src/kawi/data/sources.py`:
#   id-p00..p02  Indonesia      en-p00..p01  Inggris edukatif     py-p00..p01  Python edukatif
#   code-p00..p01  12 bahasa lain     git-p00  commit + issue + notebook
#   tech-p00  situs teknik Stack Exchange     tech-p01  Stack Overflow
# Sesi pertama (bagian apa pun) juga melatih tokenizer bila belum ada di DATA_REPO.
# Konstanta di bawah ditimpa oleh workflow `prepare-data.yml` lewat sed.
PART = "py-p00"  # KAWI_PART
DATA_REPO = "KawiLM/kawi-corpus"  # KAWI_DATA_REPO
VOCAB_SIZE = 32000
TOKENIZER_DOCS = 120_000
STAGE = "prepare"  # KAWI_STAGE: prepare | tokenizer

REF = "main"  # KAWI_REF

import os
import re
from pathlib import Path
import subprocess
import sys

# Kaggle + Python 3.13: backend Xet di huggingface_hub sering gagal dengan
# "[Errno 9] Bad file descriptor" saat streaming parquet. Pakai HTTP biasa.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
# Stall HTTP streaming (read timed out) jangan mematikan sesi; retry bawaan
# bekerja kalau timeout eksplisit dan tidak terlalu kecil.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")

TMP = "/kaggle/tmp" if os.path.isdir("/kaggle/tmp") else "/tmp"


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


# --- setup: clone repo Kawi, install, ambil HF_TOKEN dari Kaggle Secrets ---
if re.fullmatch(r"[0-9a-f]{40}", REF):  # REF berupa commit SHA: clone default, lalu checkout SHA
    sh(f"git clone --depth 1 https://github.com/aryasep-a/Kawi.git {TMP}/Kawi")
    sh(f"git -C {TMP}/Kawi fetch --depth 1 origin {REF} && git -C {TMP}/Kawi checkout --detach FETCH_HEAD")
else:
    sh(f"git clone --depth 1 --branch {REF} https://github.com/aryasep-a/Kawi.git {TMP}/Kawi")
sh(f"{sys.executable} -m pip install -q -e '{TMP}/Kawi[hub]'")
sys.path.insert(0, f"{TMP}/Kawi/src")
os.chdir(f"{TMP}/Kawi")
if not os.environ.get("HF_TOKEN"):
    token_file = Path("/kaggle/input/kawi-creds/hf_token.txt")
    if not token_file.exists():
        # Kaggle mengubah layout mount: dataset kini di
        # /kaggle/input/datasets/<owner>/<slug>/<file> (terverifikasi 6 Des).
        import glob as _glob

        candidates = _glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)
        token_file = Path(candidates[0]) if candidates else token_file
    if token_file.exists():
        os.environ["HF_TOKEN"] = token_file.read_text().strip()
    else:  # fallback: secret Kaggle yang di-attach manual
        from kaggle_secrets import UserSecretsClient

        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

import json  # noqa: E402
import shutil  # noqa: E402

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from huggingface_hub.errors import EntryNotFoundError, HTTPError  # noqa: E402

from kawi.data.code import Decontaminator  # noqa: E402
from kawi.data.shards import build_shards  # noqa: E402
from kawi.data.sources import PARTS, stream_part, tokenizer_sample  # noqa: E402
from kawi.eval.code import load_tasks  # noqa: E402
from kawi.eval.mc import load_mc  # noqa: E402
from kawi.tokenizer import KawiTokenizer, train_tokenizer  # noqa: E402

part = PARTS[PART]
assert re.fullmatch(r"[\w.-]+/[\w.-]+", DATA_REPO), (
    f"DATA_REPO tidak valid: {DATA_REPO!r} (format owner/name) — cek sed workflow")
api = HfApi()
api.create_repo(DATA_REPO, repo_type="dataset", private=True, exist_ok=True)
tok_dir = f"{TMP}/tokenizer"


def download_tokenizer(tmp: str) -> bool:
    """Coba unduh tokenizer dari DATA_REPO. True bila kedua file berhasil didapat."""
    for f in ("tokenizer.json", "tokenizer_meta.json"):
        hf_hub_download(DATA_REPO, f"tokenizer/{f}", repo_type="dataset", local_dir=tmp)
    return (Path(tmp, "tokenizer", "tokenizer.json").exists()
            and Path(tmp, "tokenizer", "tokenizer_meta.json").exists())


tok_ready = False
try:
    tok_ready = download_tokenizer(TMP)
except (OSError, EntryNotFoundError, HTTPError) as e:
    # Spesifik: jaringan/repo tidak ada (RepositoryNotFoundError turunan OSError)
    # atau file tokenizer belum ada (EntryNotFoundError). Try luas dulu
    # menyembunyikan bug di sesi Kaggle.
    print(f"unduhan tokenizer gagal ({type(e).__name__}: {e}); akan melatih tokenizer baru")

if tok_ready:
    print("tokenizer sudah ada di HF, dipakai ulang")
    if STAGE == "tokenizer":
        print("STAGE=tokenizer selesai: tokenizer sudah tersedia di DATA_REPO. "
              "Sesi berikutnya langsung masuk sharding.")
        sys.exit(0)
else:
    print(f"melatih tokenizer dari {TOKENIZER_DOCS:,} dokumen campuran (kode/Inggris/Indonesia) ...")
    train_tokenizer(tokenizer_sample(TOKENIZER_DOCS, max_chars=6000), VOCAB_SIZE, tok_dir)
    api.upload_folder(folder_path=tok_dir, path_in_repo="tokenizer", repo_id=DATA_REPO, repo_type="dataset")
    if STAGE == "tokenizer":
        print("STAGE=tokenizer selesai: tokenizer terunggah. Sesi berikutnya langsung masuk sharding.")
        sys.exit(0)

# Dekontaminasi: soal + solusi + test HumanEval/MBPP dan soal MMLU bidang teknik
# tidak boleh ikut data latih.
decontam = None
if PART.split("-")[0] in ("py", "code", "git", "tech", "en"):
    bench = []
    for name in ("humaneval", "mbpp"):
        for t in load_tasks(name):
            bench += [t["prompt"], t["check"]]
    bench += [q["question"] + " " + " ".join(q["choices"]) for q in load_mc("mmlu-eng")]
    decontam = Decontaminator(bench, n=13)
    print(f"dekontaminasi: {len(decontam):,} n-gram benchmark")

out = f"{TMP}/shards"
shutil.rmtree(out, ignore_errors=True)


def _progress(docs: int, tokens: int, elapsed_s: float) -> None:
    """Logging progres tiap batch supaya sesi Kaggle bisa didiagnosis dari luar."""
    rate = tokens / max(elapsed_s, 1.0)
    print(f"[{PART}] docs={docs:,} train_tokens={tokens:,} "
          f"elapsed={elapsed_s / 60:.1f}m speed={rate:,.0f} tok/s", flush=True)


meta = build_shards(stream_part(PART), KawiTokenizer(tok_dir), out, part=PART, kind=part.kind,
                    shard_tokens=250_000_000, batch_docs=1024, min_chars=50 if part.kind == "code" else 200,
                    require_indonesian=part.langid, fim_rate=part.fim_rate, meta_rate=part.meta_rate,
                    max_tokens=part.max_tokens, decontam=decontam,
                    progress=_progress, stop_after_s=10 * 3600)
print(json.dumps(meta, indent=2))
api.upload_folder(folder_path=out, path_in_repo="shards", repo_id=DATA_REPO, repo_type="dataset",
                  commit_message=f"shard {PART}: {meta['train']['tokens']:,} token train")
os.makedirs("/kaggle/working", exist_ok=True)
with open(f"/kaggle/working/meta_{PART}.json", "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)
sh("du -sh " + out)
