"""Pembersihan data instruksi menjadi format chat (messages)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator

from kawi.tokenizer import strip_special

from .langid import is_indonesian

_WS = re.compile(r"[ \t]+")
_MANY_NL = re.compile(r"\n{3,}")

# Pola PII sederhana. Jangan anggap ini lengkap: tetap kurasi manual.
#
# Trade-off NIK: pola 16 digit di kode sumber sering BUKAN NIK (konstanta, hash,
# id). NIK asli punya struktur PPKKDDMMYYXXXX: kode provinsi 11-94, tanggal lahir
# 1-31 (perempuan: +40). Kami scrub hanya bila strukturnya masuk akal ATAU ada kata
# "NIK"/"KTP" di dekatnya. Konsekuensi: NIK asli dengan kode provinsi/tanggal aneh
# bisa lolos tanpa konteks — tetap butuh kurasi manual.
_NIK_RE = re.compile(r"\b\d{16}\b")
_NIK_CONTEXT_RE = re.compile(r"\b(?:NIK|KTP)\b", re.IGNORECASE)


def _looks_like_nik(match: re.Match) -> str:
    """Repl callable untuk NIK: validasi struktur atau konteks kata NIK/KTP."""
    d = match.group(0)
    prov, dd, mm = int(d[:2]), int(d[6:8]), int(d[8:10])
    day_valid = (1 <= dd <= 31) or (41 <= dd <= 71 and 1 <= dd - 40 <= 31)
    structured = 11 <= prov <= 94 and day_valid and 1 <= mm <= 12
    start = max(0, match.start() - 40)
    contextual = bool(_NIK_CONTEXT_RE.search(match.string[start:match.end() + 20]))
    return d if not (structured or contextual) else "[NIK]"


PII_PATTERNS = [
    (_NIK_RE, _looks_like_nik),
    (re.compile(r"(?<!\d)(?:\+62|62|0)8\d{8,11}\b"), "[TELEPON]"),
    # Email: jangan sentuh gaya git/ssh/scp — `git@github.com:org/repo.git`,
    # `ssh://user@host/path`, `user@host:/dir` adalah alamat repositori/host, bukan
    # email. Detektor: diikuti `:` atau `/` lalu non-spasi langsung setelah domain.
    (re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}\b(?![:/]\S)"), "[EMAIL]"),
]


def normalize_text(text: str, code: bool = False) -> str:
    """Normalisasi Unicode + spasi.

    `code=True` mempertahankan indentasi dan spasi di dalam baris (penting untuk Python, YAML,
    Makefile); hanya spasi di akhir baris dan baris kosong berlebih yang dibuang.
    """
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    if code:
        text = "\n".join(line.rstrip() for line in text.split("\n"))
        return re.sub(r"\n{4,}", "\n\n\n", text).strip("\n")
    text = "\n".join(_WS.sub(" ", line).strip() for line in text.split("\n"))
    return _MANY_NL.sub("\n\n", text).strip()


def scrub_pii(text: str) -> str:
    for pattern, repl in PII_PATTERNS:
        text = pattern.sub(repl, text)  # repl boleh str atau callable (mis. _looks_like_nik)
    return text


def to_messages(record: dict, system: str | None = None) -> list[dict]:
    """Ubah berbagai skema umum ke daftar messages {role, content}.

    Skema yang didukung:
    - {"messages": [...]} (sudah format chat)
    - {"instruction", "input"?, "output"} (gaya Alpaca)
    - {"prompt", "response"} atau {"prompt", "completion"}
    """
    if "messages" in record:
        msgs = [dict(m) for m in record["messages"]]
    elif "instruction" in record:
        user = record["instruction"]
        if record.get("input"):
            user = f"{user}\n\n{record['input']}"
        msgs = [{"role": "user", "content": user},
                {"role": "assistant", "content": record["output"]}]
    elif "prompt" in record:
        answer = record.get("response", record.get("completion"))
        if answer is None:
            raise ValueError("record dengan 'prompt' butuh 'response' atau 'completion'")
        msgs = [{"role": "user", "content": record["prompt"]},
                {"role": "assistant", "content": answer}]
    else:
        raise ValueError(f"skema record tidak dikenali: kunci {sorted(record)}")

    for m in msgs:
        if m.get("role") not in {"system", "user", "assistant"}:
            raise ValueError(f"role tidak valid: {m.get('role')!r}")
        # jawaban sering berisi blok kode: indentasi harus tetap utuh
        m["content"] = strip_special(normalize_text(str(m.get("content") or ""), code=True))
        if m.get("reasoning"):
            m["reasoning"] = strip_special(normalize_text(str(m["reasoning"]), code=True))

    if system and msgs and msgs[0]["role"] != "system":
        msgs.insert(0, {"role": "system", "content": system})
    return msgs


def _valid(msgs: list[dict], min_chars: int, max_chars: int, require_id: bool) -> str | None:
    """Kembalikan alasan penolakan, atau None jika valid."""
    roles = [m["role"] for m in msgs if m["role"] != "system"]
    if not roles or roles[0] != "user" or roles[-1] != "assistant":
        return "urutan_role"
    if any(not m["content"] for m in msgs):
        return "konten_kosong"
    answer = msgs[-1]["content"]
    if len(answer) < min_chars:
        return "terlalu_pendek"
    if sum(len(m["content"]) for m in msgs) > max_chars:
        return "terlalu_panjang"
    if require_id and not is_indonesian(answer):
        return "bukan_indonesia"
    return None


def clean_records(
    records: Iterable[dict],
    *,
    system: str | None = None,
    min_chars: int = 2,
    max_chars: int = 8000,
    require_indonesian: bool = False,
    stats: dict | None = None,
) -> Iterator[dict]:
    """Normalisasi, scrub PII, dan buang contoh rusak. `stats` diisi alasan penolakan."""
    stats = stats if stats is not None else {}
    for rec in records:
        try:
            msgs = to_messages(rec, system=system)
        except (ValueError, KeyError, TypeError):
            stats["skema_rusak"] = stats.get("skema_rusak", 0) + 1
            continue
        for m in msgs:
            m["content"] = scrub_pii(m["content"])
            if m.get("reasoning"):
                m["reasoning"] = scrub_pii(m["reasoning"])
        reason = _valid(msgs, min_chars, max_chars, require_indonesian)
        if reason:
            stats[reason] = stats.get(reason, 0) + 1
            continue
        stats["lolos"] = stats.get("lolos", 0) + 1
        out = {"messages": msgs}
        for key in ("source", "license", "id"):
            if key in rec:
                out[key] = rec[key]
        yield out
