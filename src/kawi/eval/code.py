"""Evaluasi kemampuan kode berbasis eksekusi: HumanEval, MBPP, atau tugas lokal (.jsonl).

Kode hasil model dijalankan bersama unit test di subprocess Python terpisah dengan batas waktu,
memori, dan ukuran file. Skor = pass@k dengan estimator tak bias dari Chen dkk., 2021
("Evaluating Large Language Models Trained on Code", arXiv:2107.03374).

PERINGATAN: ini bukan sandbox keamanan penuh. Jalankan hanya di lingkungan sekali pakai
(runner CI, kernel Kaggle), jangan di laptop berisi data penting.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# Guard platform: `_LAUNCHER` butuh modul `resource` (Unix-only). Di Windows semua
# task akan gagal di launcher dan dulunya tercatat reason "runtime" — terbaca
# seperti model gagal total dengan pass@1=0. Deteksi di sini supaya gagal CEPAT
# dengan alasan eksplisit "platform".
_HAS_RESOURCE = importlib.util.find_spec("resource") is not None
_PLATFORM_MSG = "eval-code butuh Linux: modul 'resource' tidak tersedia di platform ini"

HUMANEVAL_STOPS = ("\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\nassert")
MBPP_STOPS = ("\nassert", '\n"""', "\nif __name__", "\nprint(", "\n# ")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Peluang minimal satu dari k sampel benar, jika c dari n sampel lolos."""
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def truncate(text: str, stops: tuple[str, ...]) -> str:
    cut = len(text)
    for s in stops:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


# Launcher untuk proses anak: set rlimit lalu exec program target.
# Dipisah dari `preexec_fn` karena preexec_fn tidak aman dipanggil dari
# proses multi-thread (ThreadPoolExecutor di evaluate_code) dan bisa deadlock.
_LAUNCHER = (
    "import os, resource, sys\n"
    "timeout = int(float(sys.argv[1])) + 1\n"
    "resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))\n"
    "resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout))\n"
    "resource.setrlimit(resource.RLIMIT_FSIZE, (10 << 20, 10 << 20))\n"
    "os.setsid()\n"
    "os.execv(sys.executable, [sys.executable, '-I', '-B', sys.argv[2]])\n"
)


def _classify(returncode: int, stderr: str) -> str:
    """Klasifikasikan kegagalan program anak: timeout/memory/assertion/runtime.

    OOM di bawah RLIMIT_AS muncul sebagai MemoryError di traceback (exit 1) atau
    SIGKILL (-9) bila allocator mati sebelum Python bisa menaikkan MemoryError.
    """
    if "MemoryError" in stderr:
        return "memory"
    if returncode == -9:
        return "memory"
    if returncode < 0:
        return "runtime"
    if "AssertionError" in stderr:
        return "assertion"
    return "runtime"


def run_program(code: str, timeout: float = 5.0) -> dict:
    """Jalankan program di direktori sementara. Lolos jika exit code 0 dalam batas waktu.

    Limit memori/CPU/ukuran file diset oleh `_LAUNCHER` di proses anak (thread-safe),
    bukan lewat `preexec_fn` yang tidak boleh dipakai dari thread.

    Hasil memuat `reason`: ok | timeout | memory | assertion | runtime | platform.
    `reason="platform"` berarti lingkungan tidak mendukung eksekusi (Windows), BUKAN
    kegagalan model — pass@1 tidak boleh dibaca sebagai skor model dalam kasus itu.
    Catatan jujur: OOM proses anak TIDAK memunculkan MemoryError di proses induk
    (dulu ada `except MemoryError` di sini yang tidak pernah terpicu — kode mati,
    kini dihapus); kegagalan memori hanya terlihat lewat returncode/stderr anak.
    """
    if not _HAS_RESOURCE:
        return {"passed": False, "error": _PLATFORM_MSG, "reason": "platform"}
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "prog.py"
        f.write_text(code, encoding="utf-8")
        env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "HOME": d}
        try:
            r = subprocess.run(
                [sys.executable, "-I", "-B", "-c", _LAUNCHER, str(timeout), str(f)],
                cwd=d, env=env, capture_output=True, timeout=timeout,
            )
            stderr = r.stderr.decode(errors="replace")[-300:]
            reason = "ok" if r.returncode == 0 else _classify(r.returncode, stderr)
            return {"passed": r.returncode == 0, "error": stderr, "reason": reason}
        except subprocess.TimeoutExpired:
            return {"passed": False, "error": "timeout", "reason": "timeout"}


def load_tasks(name: str, limit: int | None = None) -> list[dict]:
    """Format internal: {task_id, prompt, check, stops}. Program = prompt + jawaban + check."""
    if name.endswith(".jsonl"):
        from kawi.io import read_jsonl

        tasks = [{"stops": tuple(r.get("stops", HUMANEVAL_STOPS)), **r} for r in read_jsonl(name)]
    elif name == "humaneval":
        from datasets import load_dataset

        ds = load_dataset("openai/openai_humaneval", split="test")
        tasks = [{"task_id": r["task_id"], "prompt": r["prompt"],
                  "check": f"\n{r['test']}\ncheck({r['entry_point']})\n", "stops": HUMANEVAL_STOPS} for r in ds]
    elif name == "mbpp":
        from datasets import load_dataset

        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        tasks = []
        for r in ds:
            prompt = f'"""\n{r["prompt"]}\n{r["test_list"][0]}\n"""\n'
            check = "\n" + "\n".join([*r["test_imports"], *r["test_list"]]) + "\n"
            tasks.append({"task_id": f"mbpp/{r['task_id']}", "prompt": prompt, "check": check, "stops": MBPP_STOPS})
    else:
        raise ValueError(f"tugas tidak dikenal: {name} (pakai humaneval, mbpp, atau file .jsonl)")
    return tasks[:limit] if limit else tasks


def make_completer(model, tokenizer, max_new_tokens: int = 384, device: str = "cpu", seed: int = 0,
                   repetition_penalty: float = 1.0):
    """Fungsi (prompt, temperature, stops=()) -> lanjutan teks. Dipakai apa adanya untuk model base.

    `repetition_penalty` diteruskan ke generate(); 1.0 = tanpa penalti, yang benar untuk
    evaluasi greedy (pass@1) supaya skor deterministik dan tidak bias terhadap penalti.
    Bila `stops` diberikan, generate dihentikan lebih awal begitu salah satu stop sequence
    muncul di teks (dicek tiap beberapa token) — tidak boros sampai max_new_tokens.
    """
    import torch

    from kawi.tokenizer import BOS, END, EOS

    g = torch.Generator(device=device).manual_seed(seed)

    def _complete(prompt: str, temperature: float = 0.0, stops: tuple[str, ...] = ()) -> str:
        ids = [BOS, *tokenizer.encode(prompt)]
        budget = model.cfg.max_seq_len - len(ids)
        if budget <= 0:
            return ""
        stops = tuple(stops)

        def _stop_text(out) -> bool:
            text = tokenizer.decode(out[0, len(ids):].tolist())
            return any(s in text for s in stops)

        out = model.generate(torch.tensor([ids], device=device), max_new_tokens=min(max_new_tokens, budget),
                             temperature=temperature, stop_ids=(EOS, END), generator=g,
                             repetition_penalty=repetition_penalty,
                             stop_fn=_stop_text if stops else None)
        return tokenizer.decode(out[0, len(ids):].tolist())

    return _complete


def evaluate_code(
    tasks: list[dict],
    complete: Callable[[str, float], str],
    n_samples: int = 1,
    temperature: float = 0.0,
    ks: tuple[int, ...] = (1,),
    timeout: float = 5.0,
    workers: int = 4,
) -> dict:
    programs, owners = [], []
    completions: dict[str, list[str]] = {}
    # Jika completer mendukung `stops` (mis. dari make_completer), teruskan stop
    # sequence per-task supaya generate berhenti lebih awal (hemat 421 soal x 384 token).
    accepts_stops = "stops" in inspect.signature(complete).parameters
    for t in tasks:
        for _ in range(n_samples):
            c = (complete(t["prompt"], temperature, stops=tuple(t["stops"])) if accepts_stops
                 else complete(t["prompt"], temperature))
            c = truncate(c, tuple(t["stops"]))
            completions.setdefault(t["task_id"], []).append(c)
            programs.append(t["prompt"] + c + "\n" + t["check"])
            owners.append(t["task_id"])
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda p: run_program(p, timeout), programs))
    if any(r["reason"] == "platform" for r in results):
        # Gagal cepat: jangan biarkan semua task tercatat gagal lalu pass@1=0
        # terbaca sebagai kegagalan model.
        raise RuntimeError(_PLATFORM_MSG + " (task gagal karena platform, bukan model)")
    per_task: dict[str, list[bool]] = {}
    for tid, r in zip(owners, results, strict=True):
        per_task.setdefault(tid, []).append(r["passed"])
    summary: dict = {"n_tasks": len(tasks), "n_samples": n_samples, "temperature": temperature}
    for k in ks:
        if k <= n_samples:
            vals = [pass_at_k(len(v), sum(v), k) for v in per_task.values()]
            summary[f"pass@{k}"] = round(float(np.mean(vals)) if vals else 0.0, 4)
    summary["details"] = [
        {
            "task_id": tid,
            "passed": per_task[tid],
            "completion": completions[tid][0],
            "reasons": [results[i]["reason"] for i, o in enumerate(owners) if o == tid],
        }
        for tid in per_task
    ]
    return summary


def merge_into(path: str | Path, key: str, value: dict) -> dict:
    """Tambahkan hasil eval kode ke file eval JSON yang sudah ada (bpb dsb.)."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    data.setdefault("code", {})[key] = value
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data
