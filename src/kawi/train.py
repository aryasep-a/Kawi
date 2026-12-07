"""Loop pretraining & SFT Kawi.

Dirancang untuk sesi Kaggle 2x T4 (fp16, DDP via torchrun) yang dibatasi 12 jam:
- `max_minutes` menghentikan training dengan rapi lalu menyimpan checkpoint;
- `--resume` melanjutkan dari `out_dir/ckpt.pt` (step, optimizer, scaler, RNG).
Juga jalan di CPU untuk uji cepat (config tiny).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from kawi.model import Kawi, KawiConfig


@dataclass
class TrainConfig:
    mode: str = "pretrain"  # pretrain | sft
    data_dir: str = "data/processed/pretrain"
    sft_path: str = ""  # jsonl {messages:[...]} untuk mode sft
    tokenizer: str = "artifacts/tokenizer"
    out_dir: str = "artifacts/run"
    init_from: str = ""  # checkpoint awal (mis. hasil pretrain) untuk sft
    micro_batch: int = 16
    grad_accum: int = 16
    max_steps: int = 10000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_tokens: int = 2_000_000
    save_every: int = 250
    log_every: int = 10
    max_minutes: float = 0.0  # 0 = tanpa batas
    allow_fresh: bool = False  # izinkan --resume mulai dari nol bila ckpt.pt tidak ada
    dtype: str = "auto"  # auto | float32 | float16 | bfloat16
    compile: bool = False
    seed: int = 1337
    # Fase annealing data (E2/F3): pada `anneal_frac` proporsi langkah TERAKHIR,
    # loader train dialihkan ke `anneal_mix` (data edukatif/desain) sambil LR tetap
    # turun lewat jadwal cosine. Val loader TIDAK berubah agar angka antar-run
    # tetap sebanding. 0.0 = tanpa fase annealing (perilaku lama).
    anneal_frac: float = 0.0
    anneal_mix: dict = field(default_factory=dict)
    # Mix val loader terpisah (review eksternal #1): ablation antar-run memakai mix
    # train berbeda, dan val_loader lama ikut mix run — aggregate val_loss jadi tidak
    # apple-to-apple. Isi `val_mix` dengan mix baseline (a0) di config ablation supaya
    # semua run menghitung val_loss pada komposisi sama. Kosong = pakai mix train (lama).
    val_mix: dict = field(default_factory=dict)
    # Porsi contoh SFT yang dipegang untuk validasi (0 = tanpa split val, perilaku lama).
    # Contoh setiap stride ke-i masuk val (deterministik urutan file), sisanya train.
    sft_val_frac: float = 0.05
    # campuran sumber data pretraining, mis. {"code": 0.5, "en": 0.3, "id": 0.2}; kosong = sebanding token
    mix: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in ("pretrain", "sft"):
            raise ValueError(f"mode tidak dikenal: {self.mode}")
        if self.micro_batch < 1 or self.grad_accum < 1:
            raise ValueError(f"micro_batch dan grad_accum harus >= 1 (dapat {self.micro_batch}, {self.grad_accum})")
        if self.max_steps < 1:
            raise ValueError(f"max_steps harus >= 1 (dapat {self.max_steps})")
        if self.lr <= 0:
            raise ValueError(f"lr harus > 0 (dapat {self.lr})")
        if not 0 <= self.min_lr <= self.lr:
            raise ValueError(f"min_lr ({self.min_lr}) harus di antara 0 dan lr ({self.lr})")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps harus >= 0 (dapat {self.warmup_steps})")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay harus >= 0 (dapat {self.weight_decay})")
        if self.grad_clip <= 0:
            raise ValueError(f"grad_clip harus > 0 (dapat {self.grad_clip})")
        if self.eval_every < 1 or self.save_every < 1 or self.log_every < 1:
            raise ValueError("eval_every, save_every, dan log_every harus >= 1")
        if self.eval_tokens < 1:
            raise ValueError(f"eval_tokens harus >= 1 (dapat {self.eval_tokens})")
        if not 0 <= self.anneal_frac <= 0.5:
            raise ValueError(f"anneal_frac harus di antara 0 dan 0.5 (dapat {self.anneal_frac})")
        if self.anneal_frac > 0 and (not self.anneal_mix or not self.mode == "pretrain"):
            raise ValueError("anneal_frac > 0 hanya berlaku di mode pretrain dan butuh anneal_mix")
        if self.max_minutes < 0:
            raise ValueError(f"max_minutes harus >= 0 (dapat {self.max_minutes})")
        if not 0 <= self.sft_val_frac < 1:
            raise ValueError(f"sft_val_frac harus di antara 0 (inklusif) dan 1 (eksklusif); dapat {self.sft_val_frac}")
        if self.dtype not in ("auto", "float32", "float16", "bfloat16"):
            raise ValueError(f"dtype tidak dikenal: {self.dtype}")
        if self.mode == "sft" and not self.sft_path:
            raise ValueError("mode sft butuh sft_path (jsonl {messages:[...]})")


def load_config(path: str | Path) -> tuple[KawiConfig, TrainConfig]:
    import yaml

    raw = yaml.safe_load(Path(path).read_text())
    model = dict(raw.get("model", {}))
    train = dict(raw.get("train", {}))
    if model.get("vocab_size") == "auto":
        model.pop("vocab_size")
        meta = Path(train.get("data_dir", TrainConfig.data_dir)) / "meta.json"
        tok_meta = Path(train.get("tokenizer", TrainConfig.tokenizer)) / "tokenizer_meta.json"
        # Tanpa guard ini vocab_size senyap jatuh ke default (32000) dan model
        # dilatih dengan ukuran yang salah. Gagal keras dengan kedua path dicantumkan.
        found: dict[str, int] = {}
        for p in (meta, tok_meta):
            if p.exists():
                found[str(p)] = int(json.loads(p.read_text())["vocab_size"])
        if not found:
            if meta.parent.exists() or tok_meta.parent.exists():
                raise SystemExit(
                    f"vocab_size: auto tetapi tidak ada meta di {meta} maupun {tok_meta}. "
                    "Jalankan kawi prepare/tokenizer ulang agar meta dibuat, atau set "
                    "model.vocab_size secara eksplisit di config."
                )
            print(
                f"PERINGATAN: vocab_size auto tetapi {meta} dan {tok_meta} tidak ada; "
                f"fallback ke default {KawiConfig().vocab_size}.",
                file=sys.stderr,
            )
            model["vocab_size"] = KawiConfig().vocab_size
        elif len(set(found.values())) > 1:
            raise SystemExit(
                f"vocab_size berbeda antar meta: {found}. Selaraskan tokenizer dengan shard "
                "(latih ulang tokenizer atau bangun ulang shard) atau set model.vocab_size eksplisit."
            )
        else:
            model["vocab_size"] = next(iter(found.values()))
    return KawiConfig.from_dict(model), TrainConfig(**train)


def lr_at(step: int, tc: TrainConfig) -> float:
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    if step >= tc.max_steps:
        return tc.min_lr
    r = (step - tc.warmup_steps) / max(1, tc.max_steps - tc.warmup_steps)
    return tc.min_lr + 0.5 * (1 + math.cos(math.pi * r)) * (tc.lr - tc.min_lr)


def tokenizer_hash(tokenizer: str | Path) -> str | None:
    """Hash deterministik tokenizer (json + meta). None bila tokenizer belum ada."""
    p = Path(tokenizer)
    files = sorted(f for f in (p / "tokenizer.json", p / "tokenizer_meta.json") if f.exists())
    if not files:
        return None
    h = hashlib.sha256()
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def config_hash(mcfg: KawiConfig) -> str:
    return hashlib.sha256(json.dumps(mcfg.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


def check_resume_compatible(ck: dict, mcfg: KawiConfig, tokenizer: str | Path) -> None:
    """Tolak resume bila tokenizer atau konfigurasi model berubah sejak checkpoint dibuat."""
    extra = ck.get("extra") or {}
    old_tok, old_cfg = extra.get("tokenizer_hash"), extra.get("model_config_hash")
    if old_tok is None and old_cfg is None:
        return  # checkpoint lama tanpa fingerprint, biarkan (kompatibilitas)
    new_tok, new_cfg = tokenizer_hash(tokenizer), config_hash(mcfg)
    if old_tok is not None and new_tok != old_tok:
        raise ValueError(f"tokenizer berubah sejak checkpoint (hash {old_tok} -> {new_tok}); resume ditolak")
    if old_cfg is not None and new_cfg != old_cfg:
        raise ValueError(f"config model berubah sejak checkpoint (hash {old_cfg} -> {new_cfg}); resume ditolak")


def _bf16_supported() -> bool:
    """torch.cuda.is_bf16_supported dengan bentuk aman lintas versi."""
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # torch lama tanpa parameter including_emulation
        return torch.cuda.is_bf16_supported()


def _make_scaler(dev_type: str, enabled: bool):
    """torch.amp.GradScaler(dev_type, ...) dengan fallback untuk torch < 2.3."""
    try:
        return torch.amp.GradScaler(dev_type, enabled=enabled)
    except (TypeError, AttributeError):
        mod = torch.cuda.amp if dev_type == "cuda" else torch.cpu.amp
        return mod.GradScaler(enabled=enabled)


def _dtype(name: str, device: str) -> torch.dtype:
    if name == "auto":
        if device != "cuda":
            return torch.float32
        return torch.bfloat16 if _bf16_supported() else torch.float16
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


class SFTLoader:
    """Batch SFT: contoh di-pad ke panjang terpanjang dalam batch, label -100 di luar jawaban.

    AUD-002: `val_frac > 0` memegang `val_frac` contoh (setiap stride ke-i, deterministik
    urutan file) untuk validasi — loader dengan `val_split=True` hanya berisi contoh val,
    loader biasa hanya contoh train, sehingga SFT tidak mengevaluasi pada data latih.
    """

    def __init__(
        self, path: str, tokenizer, seq_len: int, seed: int = 0, val_frac: float = 0.0, val_split: bool = False
    ) -> None:
        from kawi.data.clean import to_messages
        from kawi.io import read_jsonl

        all_items = []
        for r in read_jsonl(path):
            ids, labels = tokenizer.encode_chat(to_messages(r))
            ids, labels = ids[: seq_len + 1], labels[: seq_len + 1]
            if any(t != -100 for t in labels[1:]):
                all_items.append((ids, labels))
        if val_frac > 0:
            stride = max(1, round(1 / val_frac))
            val_i = set(range(stride - 1, len(all_items), stride))
            keep = val_i if val_split else set(range(len(all_items))) - val_i
            all_items = [it for i, it in enumerate(all_items) if i in keep]
        self.items = all_items
        if not self.items:
            raise ValueError(f"tidak ada contoh SFT valid di {path}")
        self.rng = np.random.default_rng(seed)

    def _pad(self, items: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
        L = max(len(ids) for ids, _ in items) - 1
        x = np.zeros((len(items), L), dtype=np.int64)
        y = np.full((len(items), L), -100, dtype=np.int64)
        for b, (ids, labels) in enumerate(items):
            n = len(ids) - 1
            x[b, :n] = ids[:-1]
            y[b, :n] = labels[1:]
        return x, y

    def batch(self, batch_size: int):
        idx = self.rng.integers(0, len(self.items), size=batch_size)
        return self._pad([self.items[i] for i in idx])

    def sequential(self, batch_size: int, max_tokens: int | None = None):
        """Iterasi berurutan deterministik untuk evaluasi (anggaran dalam token)."""
        used = 0
        for i in range(0, len(self.items), batch_size):
            chunk = self.items[i : i + batch_size]
            if max_tokens is not None and used >= max_tokens:
                return
            yield self._pad(chunk)
            used += sum(len(ids) - 1 for ids, _ in chunk)


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scaler,
    step: int,
    mcfg: KawiConfig,
    tcfg: TrainConfig,
    extra=None,
    half_weights: bool = False,
):
    """Simpan checkpoint secara atomik (tmp + os.replace).

    `half_weights=True` menyimpan bobot model dalam fp16 (hemat ~50% disk) — dipakai untuk
    `best.pt` yang hanya dibaca untuk eval/SFT, bukan resume. Resume memakai `ckpt.pt`
    yang tetap fp32. State model/optimizer/scaler dipulihkan penuh; aliran data SETELAH
    resume tidak bit-per-bit identik dengan run tanpa putus (posisi sampling TokenLoader
    & RNG state tidak tersimpan di ckpt) — resume tetap sah secara statistik.

    Fingerprint tokenizer & config model disertakan untuk penjagaan resume.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    if half_weights:
        sd = {k: v.half() if v.is_floating_point() else v for k, v in sd.items()}
    extra = dict(extra or {})
    extra.setdefault("tokenizer_hash", tokenizer_hash(tcfg.tokenizer))
    extra.setdefault("model_config_hash", config_hash(mcfg))
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": sd,
            "optimizer": optimizer.state_dict() if optimizer else None,
            "scaler": scaler.state_dict() if scaler else None,
            "step": step,
            "model_config": mcfg.to_dict(),
            "train_config": tcfg.__dict__,
            "extra": extra or {},
        },
        tmp,
    )
    os.replace(tmp, path)


def load_model(path: str | Path, device: str = "cpu") -> tuple[Kawi, dict]:
    # weights_only=True: checkpoint hanya berisi tensor + tipe primitif bawaan,
    # tidak perlu unpickling sembarang objek (mitigasi pickle deserialization).
    ck = torch.load(path, map_location=device, weights_only=True)
    model = Kawi(KawiConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["model"])
    # best.pt disimpan fp16; eval di CPU memakai fp32 (bobot kembali penuh presisi)
    model = model.float().to(device)
    return model, ck


@torch.no_grad()
def evaluate(model, loader, batch_size: int, max_tokens: int, device: str, ctx) -> float:
    """Rata-rata loss per target valid.

    SFT memakai label -100 di luar jawaban (model melewatinya via ignore_index);
    bobot agregasi mengikuti jumlah target valid per batch, bukan seluruh posisi —
    kalau tidak, batch dengan jawaban pendek/padding banyak terboboti berlebihan
    dan val_loss (pemilihan best.pt) bias. Pretrain tidak punya -100 sehingga
    jumlah target valid = x.size (perilaku lama tetap).
    """
    model.eval()
    total, n = 0.0, 0
    for x, y in loader.sequential(batch_size, max_tokens):
        y_t = torch.from_numpy(y).to(device)
        with ctx:
            _, loss = model(torch.from_numpy(x).to(device), y_t)
        valid = int((y_t != -100).sum().item()) or int(y_t.numel())
        total += loss.item() * valid
        n += valid
    model.train()
    return total / max(n, 1)


def train(mcfg: KawiConfig, tc: TrainConfig, resume: bool = False) -> dict:
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
        device = f"cuda:{local}" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda"):
            torch.cuda.set_device(device)
    else:
        rank, world = 0, 1
        device = "cuda" if torch.cuda.is_available() else "cpu"
    master = rank == 0
    dev_type = "cuda" if device.startswith("cuda") else "cpu"
    torch.manual_seed(tc.seed + rank)
    dtype = _dtype(tc.dtype, dev_type)
    ctx = torch.autocast(dev_type, dtype=dtype) if dtype != torch.float32 else nullcontext()
    scaler = _make_scaler(dev_type, dtype == torch.float16)

    out = Path(tc.out_dir)
    ckpt_path = out / "ckpt.pt"
    model = Kawi(mcfg).to(device)
    step = 0
    optimizer = model.configure_optimizer(tc.lr, tc.weight_decay, device_type=dev_type)
    best_val = float("inf")
    last_val = float("inf")
    if resume and not ckpt_path.exists():
        # Tanpa guard ini, --resume dengan path salah mulai dari nol diam-diam
        # dan menimpa riwayat training. Gagal keras supaya terlihat.
        if tc.allow_fresh:
            if master:
                print(f"CATATAN --allow-fresh: {ckpt_path} tidak ada, sengaja mulai dari nol")
        else:
            raise SystemExit(
                f"--resume: checkpoint tidak ditemukan di {ckpt_path}. Jalankan tanpa --resume, "
                "arahkan --out-dir ke folder yang memuat ckpt.pt, atau tambahkan --allow-fresh "
                "untuk sengaja memulai dari nol."
            )
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        check_resume_compatible(ck, mcfg, tc.tokenizer)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        step = ck["step"]
        best_val = ck.get("extra", {}).get("best_val", best_val)
        if master:
            print(f"lanjut dari step {step}")
    elif tc.init_from:
        ck = torch.load(tc.init_from, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        if master:
            print(f"inisialisasi dari {tc.init_from}")

    raw_model = model
    if tc.compile and dev_type == "cuda":
        model = torch.compile(model)
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = DDP(model, device_ids=[int(os.environ.get("LOCAL_RANK", 0))] if dev_type == "cuda" else None)

    anneal_start = -1
    anneal_loader = None
    if tc.mode == "pretrain":
        from kawi.data.shards import TokenLoader

        mix = tc.mix or None
        val_mix = tc.val_mix or mix
        train_loader = TokenLoader(tc.data_dir, "train", mcfg.max_seq_len, seed=tc.seed + rank + step, mix=mix)
        val_loader = TokenLoader(tc.data_dir, "val", mcfg.max_seq_len, seed=0, mix=val_mix)
        anneal_start = int(round(tc.max_steps * (1.0 - tc.anneal_frac))) if tc.anneal_frac > 0 else -1
        anneal_loader = (
            TokenLoader(tc.data_dir, "train", mcfg.max_seq_len, seed=tc.seed + rank + 1, mix=tc.anneal_mix)
            if anneal_start >= 0
            else None
        )
        if master:
            print("campuran data:", {k: round(v, 3) for k, v in train_loader.weights.items()})
            if anneal_loader is not None:
                print(
                    f"annealing: mulai step {anneal_start} ({tc.anneal_frac:.0%} akhir), campuran:",
                    {k: round(v, 3) for k, v in anneal_loader.weights.items()},
                )
    elif tc.mode == "sft":
        from kawi.tokenizer import KawiTokenizer

        tok = KawiTokenizer(tc.tokenizer)
        train_loader = SFTLoader(
            tc.sft_path, tok, mcfg.max_seq_len, seed=tc.seed + rank + step, val_frac=tc.sft_val_frac
        )
        val_loader = None
        if tc.sft_val_frac > 0:
            vl = SFTLoader(tc.sft_path, tok, mcfg.max_seq_len, seed=0, val_frac=tc.sft_val_frac, val_split=True)
            if vl.items:
                val_loader = vl
    else:
        raise ValueError(f"mode tidak dikenal: {tc.mode}")

    tokens_per_step = tc.micro_batch * mcfg.max_seq_len * tc.grad_accum * world
    if master:
        out.mkdir(parents=True, exist_ok=True)
        print(f"parameter: {raw_model.num_params() / 1e6:.2f}M | token/step: {tokens_per_step:,} | dtype: {dtype}")
    log = open(out / "log.jsonl", "a") if master else None
    if master and resume and tc.allow_fresh and not ckpt_path.exists():
        log.write(json.dumps({"note": f"allow-fresh: {ckpt_path} tidak ada, mulai dari nol"}) + "\n")
        log.flush()
    t0 = time.time()
    t_last = t0
    last_val = None
    stop_reason = "max_steps"

    def _save():
        if master:
            save_checkpoint(ckpt_path, raw_model, optimizer, scaler, step, mcfg, tc, {"best_val": best_val})

    while step < tc.max_steps:
        lr = lr_at(step, tc)
        for g in optimizer.param_groups:
            g["lr"] = lr
        loader_now = train_loader
        if anneal_loader is not None and step >= anneal_start:
            loader_now = anneal_loader
        loss_acc = 0.0
        for micro in range(tc.grad_accum):
            x, y = loader_now.batch(tc.micro_batch)
            x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
            sync = (not ddp) or micro == tc.grad_accum - 1
            with nullcontext() if sync else model.no_sync():
                with ctx:
                    _, loss = model(x, y)
                loss = loss / tc.grad_accum
                scaler.scale(loss).backward()
            loss_acc += loss.item()
        scaler.unscale_(optimizer)
        gnorm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), tc.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if master and step % tc.log_every == 0:
            now = time.time()
            tps = tokens_per_step * tc.log_every / max(now - t_last, 1e-9)
            t_last = now
            rec = {
                "step": step,
                "loss": round(loss_acc, 4),
                "lr": lr,
                "gnorm": round(float(gnorm), 3),
                "tok_s": int(tps),
            }
            print(json.dumps(rec))
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if val_loader is not None and master and step % tc.eval_every == 0:
            last_val = evaluate(raw_model, val_loader, tc.micro_batch, tc.eval_tokens, device, ctx)
            rec = {"step": step, "val_loss": round(last_val, 4)}
            print(json.dumps(rec))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if last_val < best_val:
                best_val = last_val
                save_checkpoint(
                    out / "best.pt", raw_model, None, None, step, mcfg, tc, {"val_loss": last_val}, half_weights=True
                )
        if ddp and val_loader is not None and step % tc.eval_every == 0:
            # barrier WAJIB dijalankan semua rank — bukan hanya master. Kalau hanya
            # rank 0 yang manggil, rank lain lanjut ke all-reduce/exit dan rank 0
            # nunggu peer yang sudah pergi ("Connection closed by peer").
            dist.barrier()
        if step % tc.save_every == 0:
            _save()
        # keputusan berhenti harus sama di semua rank, kalau tidak DDP akan macet di all-reduce
        flag = 0
        if tc.max_minutes and (time.time() - t0) / 60 >= tc.max_minutes:
            flag = 1
        if not math.isfinite(loss_acc):
            flag = 2
        if ddp:
            t = torch.tensor([flag], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            flag = int(t.item())
        if flag:
            stop_reason = "nan" if flag == 2 else "time_budget"
            break

    # Eval final sebelum _save() supaya ckpt.pt selalu memuat best_val termutakhir,
    # juga ketika berhenti di luar jadwal (batas waktu / NaN) — urutan eval sebelum
    # save pada step yang sama dijaga, perilaku eval_every == save_every tak berubah.
    # Eval final TIDAK TERGANTUNG alasan berhenti (max_steps maupun time_budget):
    # tanpa ini, training yang selesai normal di max_steps tidak pernah di-eval
    # dan best.pt bisa stale. Hanya NaN yang dilewati — ckpt tetap tidak ditimpa
    # pada kejadian NaN (lihat guard di bawah).
    if val_loader is not None and master and stop_reason != "nan":
        last_val = evaluate(raw_model, val_loader, tc.micro_batch, tc.eval_tokens, device, ctx)
        rec = {"step": step, "val_loss": round(last_val, 4)}
        print(json.dumps(rec))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if math.isfinite(last_val) and last_val < best_val:
            best_val = last_val
            save_checkpoint(
                out / "best.pt", raw_model, None, None, step, mcfg, tc, {"val_loss": last_val}, half_weights=True
            )
    if ddp and stop_reason != "nan":
        # sinkronkan semua rank setelah eval final rank 0, sebelum _save() & exit.
        # Dijalankan semua rank (di luar blok master) — lihat catatan barrier di loop.
        dist.barrier()
    # Checkpoint NaN tidak boleh menimpa ckpt.pt/best.pt (atau terunggah ke HF):
    # langsung berhenti tanpa menyimpan agar checkpoint terakhir yang sehat tetap utuh.
    if stop_reason != "nan":
        _save()
        # SFT (review eksternal #7): jangan timpa best.pt dengan bobot AKHIR — itu
        # menghapus checkpoint val-loss terbaik dan membuat nama "best" menyesatkan.
        # Bobot akhir disimpan sebagai last.pt; best.pt hanya ditulis bila eval final
        # memang memecahkan rekor.
        if tc.mode == "sft" and master:
            # Temuan audit: sft_val_frac=0 atau split val kosong → last_val tetap None;
            # math.isfinite(None) = TypeError. Tanpa val, best.pt = bobot akhir (satu-satunya).
            if last_val is not None and math.isfinite(last_val) and last_val < best_val:
                save_checkpoint(out / "best.pt", raw_model, None, None, step, mcfg, tc, {}, half_weights=True)
            elif not (out / "best.pt").exists():
                save_checkpoint(out / "best.pt", raw_model, None, None, step, mcfg, tc, {}, half_weights=True)
            save_checkpoint(out / "last.pt", raw_model, None, None, step, mcfg, tc, {}, half_weights=True)
    if log:
        log.close()
    if ddp:
        dist.destroy_process_group()
    summary = {
        "step": step,
        "stop": stop_reason,
        "val_loss": last_val,
        "best_val": best_val,
        "minutes": round((time.time() - t0) / 60, 2),
        "params": raw_model.num_params(),
    }
    if not math.isfinite(summary["best_val"]):
        summary["best_val"] = None
    if master:
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
