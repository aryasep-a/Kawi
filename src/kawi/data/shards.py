"""Tokenisasi korpus ke shard biner uint16 + pemuat batch berbasis memmap.

Format: `<split>_<nnnn>.bin` berisi token uint16 berurutan (dokumen dipisah BOS/EOS),
plus `meta.json` berisi jumlah token, byte teks, dan vocab_size.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from .clean import normalize_text, scrub_pii
from .langid import is_indonesian


def _as_doc(x) -> dict:
    return {"text": x} if isinstance(x, str) else dict(x)


def iter_clean_docs(
    texts: Iterable,
    min_chars: int = 200,
    require_indonesian: bool = True,
    dedup: bool = True,
    stats: dict | None = None,
    kind: str = "text",
    decontam=None,
):
    """Normalisasi, filter, dedup exact (hash), dekontaminasi benchmark.

    Input: string atau dict {"text", "repo"?, "path"?}. Output: dict dengan kunci yang sama.
    `kind="text"`: buang PII + filter bahasa (opsional). `kind="code"`: indentasi dipertahankan,
    filter kualitas kode (lihat `kawi.data.code.code_quality`), tanpa filter bahasa.
    `kind="mixed"`: prosa + potongan kode (mis. tanya-jawab Stack Exchange): indentasi
    dipertahankan dan PII dibuang, tanpa filter kualitas kode atau bahasa.
    """
    from kawi.tokenizer import strip_special

    from .code import code_quality

    if kind not in ("text", "code", "mixed"):
        raise ValueError(f"kind tidak dikenal: {kind}")
    seen: set[bytes] = set()
    st = stats if stats is not None else {}
    for k in ("in", "short", "lang", "dup", "out"):
        st.setdefault(k, 0)
    for raw in texts:
        st["in"] += 1
        d = _as_doc(raw)
        t = strip_special(d.get("text") or "")
        if kind == "code":
            t = normalize_text(t, code=True)
        elif kind == "mixed":
            t = scrub_pii(normalize_text(t, code=True))
        else:
            t = scrub_pii(normalize_text(t))
        if len(t) < min_chars:
            st["short"] += 1
            continue
        if kind == "code":
            reason = code_quality(t)
            if reason:
                st[reason] = st.get(reason, 0) + 1
                continue
        elif kind == "text" and require_indonesian and not is_indonesian(t):
            st["lang"] += 1
            continue
        if dedup:
            h = hashlib.blake2b(t.lower().encode(), digest_size=12).digest()
            if h in seen:
                st["dup"] += 1
                continue
            seen.add(h)
        if decontam is not None and decontam.is_contaminated(t):
            st["kontaminasi"] = st.get("kontaminasi", 0) + 1
            continue
        st["out"] += 1
        d["text"] = t
        yield d


class ShardWriter:
    def __init__(self, out_dir: str | Path, split: str, shard_tokens: int = 100_000_000, prefix: str = "") -> None:
        self.dir = Path(out_dir)
        self.prefix = prefix
        self.dir.mkdir(parents=True, exist_ok=True)
        self.split, self.shard_tokens = split, shard_tokens
        self.buf: list[np.ndarray] = []
        self.buf_len = 0
        self.doc_bytes: list[int] = []
        self.n_shards = 0
        self.tokens = 0
        self.bytes = 0
        self.docs = 0

    def add(self, ids: list[int], n_bytes: int) -> None:
        self.buf.append(np.asarray(ids, dtype=np.uint16))
        self.buf_len += len(ids)
        self.doc_bytes.append(n_bytes)
        self.tokens += len(ids)
        self.bytes += n_bytes
        self.docs += 1
        if self.buf_len >= self.shard_tokens:
            self.flush()

    def truncate(self, max_tokens: int) -> int:
        """Buang dokumen paling akhir di buffer hingga tokens <= max_tokens (AUD-014).

        Batasan (temuan audit): token yang sudah di-flush ke shard TIDAK bisa
        dipulihkan. Klaim lama bahwa "overshoot selalu berada di buffer" tidak
        selalu benar — batch terakhir bisa memicu flush sebelum pemeriksaan
        budget, sehingga batas bisa terlampaui maksimum sebesar ukuran satu
        batch. Pemangkasan di sini hanya berlaku untuk sisa buffer; jika masih
        melebihi budget setelah ini, pemanggil mencatatnya di stats.
        """
        dropped = 0
        while self.buf and self.tokens > max_tokens:
            arr = self.buf.pop()
            self.buf_len -= len(arr)
            self.tokens -= len(arr)
            self.bytes -= self.doc_bytes.pop()
            self.docs -= 1
            dropped += 1
        return dropped

    def flush(self) -> None:
        if not self.buf_len:
            return
        arr = np.concatenate(self.buf)
        arr.tofile(self.dir / f"{self.split}_{self.prefix}{self.n_shards:04d}.bin")
        self.n_shards += 1
        self.buf, self.buf_len = [], 0

    def summary(self) -> dict:
        return {"tokens": self.tokens, "bytes": self.bytes, "docs": self.docs, "shards": self.n_shards}


def build_shards(
    texts: Iterable,
    tokenizer,
    out_dir: str | Path,
    val_every: int = 200,
    shard_tokens: int = 100_000_000,
    batch_docs: int = 256,
    part: str = "",
    kind: str = "text",
    fim_rate: float = 0.0,
    meta_rate: float = 0.0,
    max_tokens: int = 0,
    seed: int = 0,
    progress: Callable[[int, int, float], None] | None = None,
    stop_after_s: float = 0.0,
    **clean_kwargs,
) -> dict:
    """Tulis shard train/val. Setiap dokumen ke-`val_every` masuk val (deterministik).

    `part` (mis. "code-p00") dipakai saat korpus diproses bertahap di beberapa sesi: nama shard
    jadi `train_code-p00_0000.bin` dan meta disimpan ke `meta_code-p00.json`. Awalan sebelum
    tanda "-" (di sini "code") adalah nama sumber yang dipakai `TokenLoader(mix=...)`.

    Khusus kode: `fim_rate` = peluang dokumen diubah ke format FIM, `meta_rate` = peluang nama
    repo/path file ikut ditulis. `max_tokens` (>0) menghentikan bagian ini setelah token train
    mencapai batas, supaya satu sesi Kaggle tidak kehabisan waktu.
    """
    from .code import fim_split, metadata_header, segments_to_ids

    if val_every <= 0:
        raise ValueError(f"val_every harus bilangan bulat positif (dapat {val_every})")
    prefix = f"{part}_" if part else ""
    if tokenizer.vocab_size > 65535:
        raise ValueError("vocab_size > 65535 tidak muat di uint16")
    rng = np.random.default_rng(seed)
    stats: dict = {}
    # fertility per "bahasa"/jenis dokumen (kunci = doc["lang"] jika ada, else `kind`);
    # fertility per sumber terlihat dari meta_<part>.json masing-masing part.
    fert: dict[str, dict] = {}
    t0 = time.monotonic()
    writers = {s: ShardWriter(out_dir, s, shard_tokens, prefix) for s in ("train", "val")}
    batch: list[dict] = []
    i = 0
    n_fim = 0

    def _segments(d: dict, is_val: bool) -> list[tuple[str, int | None]]:
        """Segment dokumen. Dokumen val tidak diberi FIM maupun metadata repo supaya
        distribusi data valid tetap bersih (FIM hanya untuk melatih, bukan mengukur)."""
        nonlocal n_fim
        segs: list[tuple[str, int | None]] = []
        if is_val:
            return [(d["text"], None)]
        if kind == "code" and meta_rate and rng.random() < meta_rate:
            segs += metadata_header(d.get("repo"), d.get("path"))
        if kind == "code" and fim_rate and rng.random() < fim_rate:
            segs += fim_split(d["text"], rng)
            n_fim += 1
        else:
            segs.append((d["text"], None))
        return segs

    def _flush_batch():
        nonlocal i
        # split diputuskan SEBELUM transformasi FIM/metadata
        splits = ["val" if (i + k) % val_every == val_every - 1 else "train" for k in range(len(batch))]
        segs_all = [_segments(d, s == "val") for d, s in zip(batch, splits, strict=True)]
        flat = [t for segs in segs_all for t, _ in segs]
        encoded = iter(tokenizer.encode_batch(flat))
        for d, s, segs in zip(batch, splits, segs_all, strict=True):
            ids = segments_to_ids(segs, lambda texts: [next(encoded) for _ in texts])
            n_bytes = len(d["text"].encode("utf-8"))
            writers[s].add([1, *ids, 2], n_bytes)
            key = str(d.get("lang") or kind)
            f = fert.setdefault(key, {"docs": 0, "tokens": 0, "bytes": 0})
            f["docs"] += 1
            f["tokens"] += len(ids) + 2  # +BOS/EOS
            f["bytes"] += n_bytes
        i += len(batch)
        batch.clear()

    for doc in iter_clean_docs(texts, stats=stats, kind=kind, **clean_kwargs):
        batch.append(doc)
        last_doc = doc
        if len(batch) >= batch_docs:
            _flush_batch()
            if progress:
                progress(i, writers["train"].tokens, time.monotonic() - t0)
            if max_tokens and writers["train"].tokens >= max_tokens:
                stats["berhenti"] = "max_tokens"
                break
            if stop_after_s > 0 and time.monotonic() - t0 >= stop_after_s:
                # Batas waktu sesi: berhenti rapi, writer di-flush, meta tetap
                # ditulis dengan penanda "time_guard" agar shard parsial bisa
                # diunggah dan sesi berikutnya melanjutkan.
                stats["berhenti"] = "time_guard"
                break
    _flush_batch()
    if max_tokens and writers["train"].tokens > max_tokens:
        # Enforce budget: batch terakhir boleh melewati batas, pangkas dokumen terakhir
        stats["dokumen_dibuang"] = writers["train"].truncate(max_tokens)
        if writers["train"].tokens > max_tokens:
            # Sisa overshoot sudah ter-flush ke shard dan tidak bisa dipangkas (batas
            # terlampaui ≤ satu batch) — catat supaya tidak tersembunyi.
            stats["budget_overshoot"] = writers["train"].tokens - max_tokens
    for w in writers.values():
        w.flush()
    fallback = False
    if writers["val"].docs == 0 and writers["train"].docs > 0:
        # Korpus terlalu kecil untuk split periodik: dokumen terakhir dipakai sebagai val
        # supaya evaluasi tetap bisa jalan (TokenLoader(val) tidak gagal karena shard kosong).
        # Temuan audit: dokumen itu TIDAK boleh tetap di train (duplikasi → val terlalu
        # optimistis). Di korpus kecil ia pasti masih di buffer (belum di-flush karena
        # buf_len < shard_tokens), jadi buang dari buffer train sebelum ditulis ke val.
        if writers["train"].buf:
            last = writers["train"].buf.pop()
            writers["train"].buf_len -= len(last)
            writers["train"].tokens -= len(last)
            writers["train"].bytes -= writers["train"].doc_bytes.pop()
            writers["train"].docs -= 1
        else:  # sudah ter-flush (kasus tidak diharapkan): catat, jangan di-dup secara diam-diam
            stats["val_fallback_dup"] = True
        ids = tokenizer.encode_batch([last_doc["text"]])[0]
        writers["val"].add([1, *ids, 2], len(last_doc["text"].encode("utf-8")))
        writers["val"].flush()
        fallback = True
    meta = {
        "vocab_size": tokenizer.vocab_size,
        "dtype": "uint16",
        "kind": kind,
        "fim_rate": fim_rate,
        "fim_docs": n_fim,
        "filter": stats,
        "fertility": {
            key: {
                **f,
                "tokens_per_byte": round(f["tokens"] / f["bytes"], 4) if f["bytes"] else None,
            }
            for key, f in fert.items()
        },
        "train": writers["train"].summary(),
        "val": writers["val"].summary(),
    }
    if fallback:
        meta["val"]["fallback"] = True
    name = f"meta_{part}.json" if part else "meta.json"
    (Path(out_dir) / name).write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def source_of(path: str | Path, split: str) -> str:
    """`train_code-p00_0000.bin` -> "code"; shard tanpa awalan sumber -> ""."""
    rest = Path(path).stem[len(split) + 1 :]
    m = re.match(r"([a-z0-9]+)-", rest)
    return m.group(1) if m else ""


class TokenLoader:
    """Ambil potongan acak sepanjang seq_len+1 dari shard (memmap, hemat RAM).

    `mix` (opsional), mis. {"code": 0.5, "en": 0.3, "id": 0.2}: peluang sebuah sampel diambil
    dari tiap sumber, terlepas dari berapa banyak token yang tersedia. Tanpa `mix`, peluang
    sebanding jumlah token. Shard dari sumber yang tidak ada di `mix` diabaikan.
    """

    def __init__(self, data_dir: str | Path, split: str, seq_len: int, seed: int = 0,
                 mix: dict[str, float] | None = None) -> None:
        files = sorted(Path(data_dir).glob(f"{split}_*.bin"))
        if not files:
            raise FileNotFoundError(
                f"tidak ada shard {split}_*.bin di {data_dir} — periksa val_every/--val-every "
                f"(korpus kecil mungkin tidak menghasilkan dokumen val) dan jalankan prepare dulu"
            )
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        self.maps, srcs = [], []
        for f in files:
            src = source_of(f, split)
            if mix and src not in mix:
                continue
            m = np.memmap(f, dtype=np.uint16, mode="r")
            if len(m) > seq_len + 1:
                self.maps.append(m)
                srcs.append(src)
        if not self.maps:
            raise ValueError(f"shard {split} kosong / lebih pendek dari seq_len={seq_len} (mix={mix})")
        self.sizes = np.array([len(m) - seq_len - 1 for m in self.maps], dtype=np.float64)
        self.sources = sorted(set(srcs))
        self.source_idx = {s: [i for i, x in enumerate(srcs) if x == s] for s in self.sources}
        if mix:
            missing = [k for k, w in mix.items() if w > 0 and k not in self.source_idx]
            if missing:
                raise ValueError(f"sumber {missing} ada di mix tapi tidak punya shard {split}")
            total = sum(mix[s] for s in self.sources)
            bad = [s for s in self.sources if not (np.isfinite(mix[s]) and mix[s] > 0)]
            if bad:
                raise ValueError(
                    f"bobot mix untuk sumber {sorted(set(bad) | set(self.sources))} tidak valid: "
                    f"total bobot harus > 0 dan finit (mix={mix})"
                )
            self.weights = {s: mix[s] / total for s in self.sources}
        else:
            tot = self.sizes.sum()
            self.weights = {s: float(self.sizes[self.source_idx[s]].sum() / tot) for s in self.sources}
        # peluang per shard = bobot sumber x porsi shard di dalam sumbernya
        self.p = np.zeros(len(self.maps))
        for s, idx in self.source_idx.items():
            sz = self.sizes[idx]
            self.p[idx] = self.weights[s] * sz / sz.sum()
        self.p /= self.p.sum()

    @property
    def total_tokens(self) -> int:
        return int(sum(len(m) for m in self.maps))

    def batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        shard_idx = self.rng.choice(len(self.maps), size=batch_size, p=self.p)
        x = np.empty((batch_size, self.seq_len), dtype=np.int64)
        y = np.empty_like(x)
        for b, s in enumerate(shard_idx):
            start = int(self.rng.integers(0, self.sizes[s] + 1))
            chunk = np.asarray(self.maps[s][start : start + self.seq_len + 1], dtype=np.int64)
            x[b], y[b] = chunk[:-1], chunk[1:]
        return x, y

    def sequential(self, batch_size: int, max_tokens: int | None = None, source: str | None = None):
        """Iterasi berurutan tanpa overlap untuk evaluasi deterministik.

        Anggaran `max_tokens` dibagi ke tiap sumber sesuai bobot, supaya val loss mencerminkan
        campuran data (bukan hanya shard pertama secara alfabet). `source` membatasi ke satu sumber.
        """
        sources = [source] if source else self.sources
        xs, ys = [], []
        for src in sources:
            share = 1.0 if source else self.weights[src]
            budget = int(max_tokens * share) if max_tokens else None
            used = 0
            for mi in self.source_idx[src]:
                m = self.maps[mi]
                for start in range(0, len(m) - self.seq_len, self.seq_len):
                    if budget is not None and used >= budget:
                        break
                    chunk = np.asarray(m[start : start + self.seq_len + 1], dtype=np.int64)
                    xs.append(chunk[:-1])
                    ys.append(chunk[1:])
                    used += self.seq_len
                    if len(xs) == batch_size:
                        yield np.stack(xs), np.stack(ys)
                        xs, ys = [], []
                if budget is not None and used >= budget:
                    break
        if xs:
            yield np.stack(xs), np.stack(ys)
