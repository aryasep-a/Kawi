# Kernel Kaggle (GPU 2x T4): SFT Kawi-100M v1.0 END-TO-END.
# Alur: clone repo -> unduh tokenizer/golden/base best.pt -> konversi sumber raw
#       (dolly/oasst1/squad/tydiqa/IDK-MRC human/stackexchange) -> assemble
#       (dedup + kontaminasi golden) -> tahap A (data luar, 2 epoch) ->
#       tahap B anneal (human-only, 3 epoch) -> sampel generation -> upload HF.
# Semua otomatis: user cukup Run workflow GitHub "sft".
REF = "main"  # KAWI_REF
CONFIG_A = "configs/kawi-100m-sft-v1.yaml"  # KAWI_CONFIG_A
CONFIG_B = "configs/kawi-100m-sft-v1-anneal.yaml"  # KAWI_CONFIG_B
CKPT_REPO = "KawiLM/kawi-100m-sft-ckpt"  # KAWI_SFT_CKPT_REPO
BASE_MODEL = "KawiLM/kawi-100m"  # sumber best.pt base
CORPUS_REPO = "KawiLM/kawi-corpus"  # tokenizer/* + eval/golden.jsonl
HUMAN_REPO = "KawiLM/kawi-sft-human"  # human-only 1.231 (tahap B)
EPOCHS_A = 2  # KAWI_EPOCHS_A
EPOCHS_B = 3  # KAWI_EPOCHS_B
UPLOAD_EVERY_MIN = 60

import os
import math
import re
import subprocess
import sys
from pathlib import Path

TMP = "/kaggle/tmp" if os.path.isdir("/kaggle/tmp") else "/tmp"


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


# --- setup: clone repo Kawi, install, ambil HF_TOKEN dari Kaggle Secrets ---
# (pola sama dengan kaggle/pretrain/run.py — kredensial via dataset kawi-creds)
if re.fullmatch(r"[0-9a-f]{40}", REF):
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
        import glob as _glob

        candidates = _glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)
        token_file = Path(candidates[0]) if candidates else token_file
    if token_file.exists():
        os.environ["HF_TOKEN"] = token_file.read_text().strip()
    else:
        from kaggle_secrets import UserSecretsClient

        try:
            os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as exc:
            raise SystemExit(
                "HF_TOKEN tidak tersedia: attach dataset kawi-creds ke kernel "
                "ATAU tambah secret HF_TOKEN via Add-ons > Secrets."
            ) from exc

import json  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402
import yaml  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download, snapshot_download  # noqa: E402

api = HfApi()
OUT_ROOT = Path(TMP) / "sft"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


# --- 1. unduh tokenizer + golden set (dari kawi-corpus), base best.pt, human-only ---
data = OUT_ROOT / "assets"
snapshot_download(CORPUS_REPO, repo_type="dataset", local_dir=data, allow_patterns=["tokenizer/*", "eval/golden.jsonl"])
snapshot_download(HUMAN_REPO, repo_type="dataset", local_dir=data / "human")
hf_hub_download(BASE_MODEL, "best.pt", repo_type="model", local_dir=data / "base")
print("aset siap:", sorted(p.name for p in data.rglob("*") if p.is_file()), flush=True)

# --- 2. IDK-MRC subset HUMAN (sumber resmi GitHub; baseline/model_gen TIDAK diunduh) ---
sh("mkdir -p data/raw/idk-mrc")
sh(
    "curl -fsSL -o data/raw/idk-mrc/train.json https://raw.githubusercontent.com/rifkiaputri/IDK-MRC/master/dataset/idk_mrc/train.json"
)
sh(
    "curl -fsSL -o data/raw/idk-mrc/valid.json https://raw.githubusercontent.com/rifkiaputri/IDK-MRC/master/dataset/idk_mrc/valid.json"
)

# --- 3. konversi semua sumber (converter v3; limit = 2x cap utk buffer assemble) ---
CAPS = {"dolly": 3000, "oasst1": 2500, "stackexchange": 2000, "idk-mrc": 2000, "squad": 1600, "tydiqa-id": 0}
for src, cap in CAPS.items():
    cmd = f"{sys.executable} scripts/convert_sft_v3.py --source {src}"
    if cap:
        cmd += f" --limit {cap}"
    sh(cmd)

# --- 4. assemble: cap terukur + dedup + kontaminasi golden + split ---
sh(f"{sys.executable} scripts/assemble_sft_v1.py --out-dir data/processed/sft-v1 --golden data/eval/golden.jsonl")
stats = json.loads(Path("data/processed/sft-v1/stats.json").read_text())
print("assemble stats:", json.dumps(stats, ensure_ascii=False), flush=True)


def steps_for(n_pairs: int, epochs: int, mb: int, ga: int) -> int:
    return max(1, math.ceil(epochs * n_pairs / (mb * ga * max(torch.cuda.device_count(), 1))))


def run_stage(cfg_path: str, out_key: str) -> dict:
    cfg = yaml.safe_load(open(cfg_path))
    if out_key == "b":
        # FIX SFT-01: config B path-nya placeholder; pakai dataset human yang memang diunduh.
        cfg["train"]["sft_path"] = str(data / "human" / "train.jsonl")
    sft_path = Path(cfg["train"]["sft_path"])
    n_pairs = sum(1 for _ in open(sft_path))
    mb, ga = cfg["train"]["micro_batch"], cfg["train"]["grad_accum"]
    epochs = EPOCHS_A if out_key == "a" else EPOCHS_B
    cfg["train"]["max_steps"] = steps_for(n_pairs, epochs, mb, ga)
    cfg["train"]["sft_path"] = str(sft_path)
    cfg["train"]["tokenizer"] = str(data / "tokenizer")
    prev_out = OUT_ROOT / "artifacts" / ("kawi-100m-sft-a" if out_key == "b" else "kawi-100m-sft-a")
    if out_key == "a":
        cfg["train"]["init_from"] = str(data / "base" / "best.pt")
    else:
        cfg["train"]["init_from"] = str(prev_out / "best.pt")
    cfg["train"]["out_dir"] = str(OUT_ROOT / "artifacts" / f"kawi-100m-sft-{out_key}")
    run_cfg = OUT_ROOT / f"run-{out_key}.yaml"
    run_cfg.write_text(yaml.safe_dump(cfg))
    print(f"tahap {out_key}: {n_pairs} pasangan x {epochs} epoch -> {cfg['train']['max_steps']} step", flush=True)
    n_gpu = max(torch.cuda.device_count(), 1)
    sh("nvidia-smi || true")
    t0 = time.time()
    sh(f"torchrun --standalone --nproc_per_node={n_gpu} -m kawi.cli train --config {run_cfg} --allow-fresh")
    summary = OUT_ROOT / cfg["train"]["out_dir"] / "summary.json"
    s = json.loads(summary.read_text()) if summary.exists() else {}
    print(f"tahap {out_key} selesai dalam {round((time.time() - t0) / 60, 1)} mnt: {s}", flush=True)
    return s


# --- 5. tahap A (data luar) lalu tahap B (anneal human-only) ---
sum_a = run_stage(CONFIG_A, "a")
sum_b = run_stage(CONFIG_B, "b")
if sum_b.get("stop") == "nan":
    raise SystemExit("tahap B NaN — tidak diunggah sebagai kandidat.")

# --- 6. sampel generation (bukti kualitas; bukan gate kuantitatif) ---
final_out = Path(yaml.safe_load(open(CONFIG_B))["train"]["out_dir"])
final_out = OUT_ROOT / final_out
best = final_out / "best.pt"
tok = data / "tokenizer"
prompts = [
    "Jakarta adalah",
    "The capital of Indonesia is",
    "def quicksort(arr):",
]
sample_lines = []
for p in prompts:
    sh(
        f"PYTHONPATH=src {sys.executable} -m kawi.cli generate --ckpt {best} --tokenizer {tok} "
        f'--max-new-tokens 80 --prompt "{p}" > {OUT_ROOT}/sample.txt || true'
    )
    sample_lines.append(f"PROMPT: {p}\n" + (OUT_ROOT / "sample.txt").read_text())
(OUT_ROOT / "samples.txt").write_text("\n\n".join(sample_lines))
print((OUT_ROOT / "samples.txt").read_text(), flush=True)

# --- 7. upload hasil ke HF (repo ckpt privat) ---
api.create_repo(CKPT_REPO, repo_type="model", private=True, exist_ok=True)
api.upload_folder(
    folder_path=str(final_out),
    repo_id=CKPT_REPO,
    commit_message="SFT v1.0: tahap A+B selesai",
    allow_patterns=["ckpt.pt", "best.pt", "log.jsonl", "summary.json"],
)
api.upload_file(
    path_or_fileobj=str(OUT_ROOT / "samples.txt"), path_in_repo="samples.txt", repo_id=CKPT_REPO, repo_type="model"
)
api.upload_file(
    path_or_fileobj="data/processed/sft-v1/stats.json",
    path_in_repo="sft-v1-stats.json",
    repo_id=CKPT_REPO,
    repo_type="model",
)
print("UPLOAD SELESAI ->", CKPT_REPO, flush=True)
