# Kernel Kaggle (GPU 2x T4): lanjutkan pretraining Kawi dari checkpoint terakhir.
# Alur: unduh tokenizer + shard (HF Datasets) -> unduh checkpoint (HF model privat) ->
#       torchrun train --resume (berhenti rapi sebelum 12 jam) -> eval bpb per sumber +
#       HumanEval/MBPP (eksekusi unit test) -> unggah checkpoint.
# Checkpoint juga diunggah tiap jam di latar belakang supaya tidak hilang kalau sesi putus.
# Konstanta ditimpa workflow `pretrain.yml` lewat sed.
REF = "main"  # KAWI_REF
CONFIG = "configs/kawi-100m.yaml"  # KAWI_CONFIG
DATA_REPO = "KawiLM/kawi-corpus"  # KAWI_DATA_REPO
CKPT_REPO = "KawiLM/kawi-100m-ckpt"  # KAWI_CKPT_REPO (default; ablation di-derive di bawah)
UPLOAD_EVERY_MIN = 60

import os
import re
from pathlib import Path
import subprocess
import sys

TMP = "/kaggle/tmp" if os.path.isdir("/kaggle/tmp") else "/tmp"

# Pitfall: repo ckpt bersama membuat run berikutnya resume ckpt run sebelumnya dan
# no-op ("pretraining sudah selesai di step N; tidak ada yang dijalankan" — terjadi
# pada a1, 6 Des 2026). Setiap ablation punya repo ckpt sendiri, derive dari nama
# config (mis. configs/ablation/kawi-20m-a1-id10.yaml -> KawiLM/kawi-20m-ckpt-a1).
_m_ckpt = re.match(r"kawi-\d+m-(a\d+)", Path(CONFIG).stem)
if _m_ckpt:
    CKPT_REPO = f"KawiLM/kawi-20m-ckpt-{_m_ckpt.group(1)}"
    print("CKPT_REPO (ablation):", CKPT_REPO, flush=True)


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def sh_rc(cmd: str) -> int:
    """Jalankan perintah tanpa check=True; kembalikan return code.

    Dipakai untuk torchrun: kalau training gagal (mis. NaN), checkpoint yang sudah ada
    tetap harus diunggah, jadi error tidak boleh melempar CalledProcessError di sini.
    """
    print("+", cmd, flush=True)
    return subprocess.run(cmd, shell=True).returncode


# --- setup: clone repo Kawi, install, ambil HF_TOKEN dari Kaggle Secrets ---
if re.fullmatch(r"[0-9a-f]{40}", REF):  # REF berupa commit SHA: clone default, lalu checkout SHA
    sh(f"git clone --depth 1 https://github.com/aryasep-a/kawi.git {TMP}/Kawi")
    sh(f"git -C {TMP}/Kawi fetch --depth 1 origin {REF} && git -C {TMP}/Kawi checkout --detach FETCH_HEAD")
else:
    sh(f"git clone --depth 1 --branch {REF} https://github.com/aryasep-a/kawi.git {TMP}/Kawi")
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

        try:
            os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as exc:  # HTTP 400 kalau secret tidak ter-attach ke kernel ini
            raise SystemExit(
                "HF_TOKEN tidak tersedia: attach dataset kawi-creds ke kernel "
                "(kernel-metadata.json dataset_sources) ATAU tambah secret "
                "HF_TOKEN via Add-ons > Secrets dan centang attach ke kernel ini."
            ) from exc

import json  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import yaml  # noqa: E402
from huggingface_hub import HfApi, snapshot_download  # noqa: E402

api = HfApi()


def load_summary(path, required=("step",), numeric=("step",)):
    """Baca summary.json dengan aman; kembalikan dict, atau None bila hilang/rusak.

    Berkas rusak atau field wajib (mis. 'step') hilang/tipe salah tidak boleh memicu
    KeyError/JSONDecodeError: cukup dianggap tidak ada, pesannya menyebut path dan field.
    """
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        print(f"summary {path} tidak terbaca ({e}); dianggap tidak ada", flush=True)
        return None
    if not isinstance(data, dict):
        print(f"summary {path} rusak: bukan objek JSON; dianggap tidak ada", flush=True)
        return None
    missing = [k for k in required if k not in data]
    missing += [k for k in numeric if k in data and not isinstance(data[k], (int, float))]
    if missing:
        print(f"summary {path} rusak: field {missing} hilang / bukan angka; dianggap tidak ada", flush=True)
        return None
    return data

api.create_repo(CKPT_REPO, private=True, exist_ok=True)
data = Path(TMP) / "data"
cfg = yaml.safe_load(open(CONFIG))
# AUD-019: filter unduhan shard di-derive dari mix config, bukan hardcoded "shards/*" —
# ablation yang hanya butuh sebagian sumber tidak mengunduh seluruh korpus.
mix = cfg["train"].get("mix") or {}
patterns = ["tokenizer/*", "eval/golden.jsonl"]
if mix:
    # nama shard: train_<sumber>-pNN_NNNN.bin -> glob per sumber mencakup train+val semua part
    patterns += [f"shards/*{s}-*" for s, w in mix.items() if w > 0]
else:
    patterns.append("shards/*")
snapshot_download(DATA_REPO, repo_type="dataset", local_dir=data,
                  allow_patterns=patterns)

out = Path(cfg["train"]["out_dir"])
out.mkdir(parents=True, exist_ok=True)
files = {f for f in api.list_repo_files(CKPT_REPO)}
for f in ("ckpt.pt", "best.pt", "log.jsonl", "summary.json"):
    if f in files:
        api.hf_hub_download(CKPT_REPO, f, local_dir=out)
prev = load_summary(out / "summary.json")
if prev is not None and prev["step"] >= cfg["train"]["max_steps"]:
    print(f"pretraining sudah selesai di step {prev['step']}; tidak ada yang dijalankan")
    sys.exit(0)

from kawi.data.shards import source_of  # noqa: E402

have = {source_of(f, "train") for f in (data / "shards").glob("train_*.bin")}
missing = [k for k, w in (cfg["train"].get("mix") or {}).items() if w > 0 and k not in have]
if missing:
    raise SystemExit(f"shard untuk sumber {missing} belum ada di {DATA_REPO}: jalankan workflow prepare-data dulu")
cfg["train"]["data_dir"] = str(data / "shards")
cfg["train"]["tokenizer"] = str(data / "tokenizer")
run_cfg = Path(TMP) / "run.yaml"
run_cfg.write_text(yaml.safe_dump(cfg))


def upload(paths, msg):
    ops = [p for p in paths if (out / p).exists()]
    if ops:
        api.upload_folder(folder_path=out, repo_id=CKPT_REPO, allow_patterns=ops, commit_message=msg)


stop = threading.Event()


def uploader():
    last = 0.0
    while not stop.wait(UPLOAD_EVERY_MIN * 60):
        ck = out / "ckpt.pt"
        if ck.exists() and ck.stat().st_mtime > last:
            last = ck.stat().st_mtime
            try:
                upload(["ckpt.pt", "best.pt", "log.jsonl"], "checkpoint berkala")
                print("checkpoint berkala terunggah", flush=True)
            except Exception as e:  # jangan hentikan training karena jaringan
                print("gagal unggah berkala:", e, flush=True)


threading.Thread(target=uploader, daemon=True).start()
n_gpu = max(torch.cuda.device_count(), 1)
sh("nvidia-smi || true")
t0 = time.time()
# --resume hanya valid bila checkpoint sudah ada; sesi pertama (mis. smoke-run
# config baru tanpa ckpt di HF) butuh --allow-fresh agar tidak langsung gagal.
flags = "--resume" if (out / "ckpt.pt").exists() else "--allow-fresh"
rc = sh_rc(f"torchrun --standalone --nproc_per_node={n_gpu} -m kawi.cli train --config {run_cfg} {flags}")
stop.set()
summary_path = out / "summary.json"
summary = load_summary(summary_path, required=("step", "stop", "val_loss"), numeric=("step",))
if summary is None:
    summary = {"step": None, "stop": "unknown", "val_loss": None}
print("mengunggah checkpoint sebelum eval ...", flush=True)
upload(["ckpt.pt", "best.pt", "log.jsonl", "summary.json"],
       f"sesi selesai: step {summary['step']} ({summary['stop']}), val {summary['val_loss']}")
if rc != 0:
    # torchrun gagal (mis. NaN): checkpoint yang ada sudah diunggah di atas tanpa menimpa
    # berkas yang baik (upload hanya mengirim berkas yang benar-benar ada di out/).
    print(f"torchrun keluar dengan kode {rc}; checkpoint sudah diunggah", flush=True)
    sys.exit(rc)
# Eval bersifat best-effort: jangan sampai hasil training hilang karena eval gagal/timeout.
if (out / "best.pt").exists():
    sh(f"timeout 40m kawi eval --ckpt {out}/best.pt --tokenizer {data}/tokenizer --data-dir {data}/shards "
       f"--max-tokens 2000000 --out {out}/eval.json || true")
    # pass@1 greedy; model base dievaluasi sebagai autocomplete (prompt = signature + docstring)
    # Temuan audit (TINGGI): kode hasil model = untrusted. Ia dijalankan tanpa isolasi
    # jaringan/filesystem penuh, jadi kredensial di lingkungannya wajib dihilangkan:
    # HF_TOKEN dihapus dari env proses eval-code (env -u). Sisa risiko: file
    # /kaggle/input/**/hf_token.txt tetap terbaca oleh proses — mitigasi penuh
    # (jalankan eval-code di kernel terpisah tanpa kawi-creds) ada di
    # docs/release-runbook.md §Catatan keamanan eval-code.
    sh("env -u HF_TOKEN timeout 40m kawi eval-code --ckpt "
       f"{out}/best.pt --tokenizer {data}/tokenizer --tasks humaneval,mbpp "
       f"--out {out}/eval.json || true")
    sh(f"timeout 40m kawi eval-mc --ckpt {out}/best.pt --tokenizer {data}/tokenizer --tasks mmlu-eng "
       f"--out {out}/eval.json || true")
    golden = data / "eval" / "golden.jsonl"
    if golden.exists():  # gate SFT (mis. indonesian_rate) hanya terisi lewat --golden
        sh(f"timeout 40m kawi eval --ckpt {out}/best.pt --tokenizer {data}/tokenizer --data-dir {data}/shards "
           f"--golden {golden} --out {out}/eval.json || true")
upload(["eval.json"], f"sesi selesai: eval step {summary['step']}")
Path("/kaggle/working").mkdir(exist_ok=True)
for f in ("summary.json", "eval.json", "log.jsonl"):
    if (out / f).exists():
        (Path("/kaggle/working") / f).write_text((out / f).read_text())
print(f"selesai dalam {(time.time() - t0) / 60:.1f} menit")
