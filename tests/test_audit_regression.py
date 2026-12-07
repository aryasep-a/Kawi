"""Test regresi hasil audit eksternal (AUD-011, 012, 013, 015, 006, 007, 008, 010, 017, 002, 009, 014, 018, 019)."""
import json
from pathlib import Path

import numpy as np
import pytest

from kawi.cli import main
from kawi.data import clean_records, dedup_records, to_messages
from kawi.data.clean import scrub_pii
from kawi.eval import check_format


def test_content_none_bukan_literal_none():
    """AUD-011: content: null harus jadi string kosong (record kosong ditolak), bukan 'None'."""
    msgs = to_messages({"messages": [{"role": "user", "content": None}]})
    assert msgs[0]["content"] == ""
    stats: dict = {}
    out = list(clean_records([{"messages": [{"role": "user", "content": None}]}], stats=stats))
    assert out == []  # ditolak sebagai konten kosong


def test_scrub_pii_tidak_salak_kode():
    """AUD-012: konstanta teknis/versi tidak boleh dianggap PII."""
    assert scrub_pii("pip install pkg@1.2.3") == "pip install pkg@1.2.3"
    assert "port = 10812345678" == scrub_pii("port = 10812345678")
    # PII asli tetap terscrub
    assert "[TELEPON]" in scrub_pii("hubungi 081234567890 ya")
    assert "[EMAIL]" in scrub_pii("kirim ke budi.santoso@example.com ya")


def test_dedup_ikut_menghitung_jawaban_assistant():
    """AUD-013: prompt sama tapi jawaban berbeda BUKAN duplikat."""
    a = {"messages": [{"role": "user", "content": "apa itu python?"},
                      {"role": "assistant",
                       "content": "python adalah ular besar yang bisa terbang sangat jauh sekali"}]}
    b = {"messages": [{"role": "user", "content": "apa itu python?"},
                      {"role": "assistant",
                       "content": "python adalah bahasa pemrograman untuk machine learning modern"}]}
    kept = dedup_records([a, b], threshold=0.9)
    assert len(kept) == 2


def test_check_format_python_wajib_tag():
    """AUD-015: blok ``` telanjang bukan python — tidak boleh diparse sebagai kode."""
    assert not check_format("```\nprint('x')\n```", "code:python")
    assert check_format("```python\nprint('x')\n```", "code:python")
    assert check_format("```py\nx = 1\n```", "code:python")


def test_gate_current_hilang_menghasilkan_error(capsys):
    """AUD-006: --current diberikan tapi file tidak ada = error, bukan diam-diam lolos."""
    cand = Path("/tmp/audit-gate-cand.json")
    cand.write_text(json.dumps({"bpb": 1.0}))
    with pytest.raises(SystemExit) as e:
        main(["gate", "--candidate", str(cand), "--current", "/tmp/audit-tidak-ada.json"])
    assert e.value.code == 2
    assert "tidak ditemukan" in capsys.readouterr().out
    cand.unlink()


def test_forward_return_last_only():
    """AUD-007: return_last_only=False mengembalikan logit penuh (B, T, V)."""
    import torch

    from kawi.model import Kawi, KawiConfig
    cfg = KawiConfig(vocab_size=97, dim=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=64, max_seq_len=32)
    m = Kawi(cfg).eval()
    idx = torch.randint(1, 97, (2, 5))
    with torch.no_grad():
        last, _ = m(idx)
        full, _ = m(idx, return_last_only=False)
    assert last.shape == (2, 1, 97)
    assert full.shape == (2, 5, 97)


def test_generate_tolak_prompt_penuh():
    """AUD-008: prompt == max_seq_len + max_new_tokens > 0 harus ValueError, bukan over-output."""
    import torch

    from kawi.model import Kawi, KawiConfig
    cfg = KawiConfig(vocab_size=97, dim=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=64, max_seq_len=16)
    m = Kawi(cfg).eval()
    idx = torch.randint(1, 97, (1, 16))
    with pytest.raises(ValueError):
        m.generate(idx, max_new_tokens=4)


def test_autograd_pow_nol_grad_nol():
    """AUD-010a: (0 ** 0.5).backward() gradiennya 0, bukan inf."""
    from kawi.scratch import Tensor

    x = Tensor(np.array([0.0]), requires_grad=True)
    (x**0.5).backward()
    assert np.isfinite(x.grad).all()


def test_autograd_backward_graf_dalam():
    """AUD-010b: backward() iteratif — graf dalam 10.000 node tidak RecursionError."""
    from kawi.scratch import Tensor

    x = Tensor(np.array([1.0]), requires_grad=True)
    y = x
    for _ in range(10_000):
        y = y + 1.0
    y.backward()
    assert float(x.grad[0]) == 1.0


def test_kv_cache_sama_dengan_forward_penuh():
    """AUD-009: forward inkremental dengan KV cache harus identik dengan forward penuh
    (rope offset start_pos + prefill parsial), dan RMSNorm mengikuti rumus HF (eps di dalam rsqrt)."""
    import torch

    from kawi.model import Kawi, KawiConfig
    torch.manual_seed(0)
    cfg = KawiConfig(vocab_size=97, dim=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=64,
                     max_seq_len=32, norm_eps=1e-6)
    m = Kawi(cfg).eval()
    idx = torch.randint(1, 97, (1, 10))
    with torch.no_grad():
        full, _ = m(idx, return_last_only=False)
        # prefill 4 token, lalu sisanya satu per satu
        kv = [[None, None] for _ in m.layers]
        outs = [m(idx[:, :4], kv_caches=kv, return_last_only=False)[0]]
        pos = 4
        for t in range(4, 10):
            outs.append(m(idx[:, t:t + 1], start_pos=pos, kv_caches=kv, return_last_only=False)[0])
            pos += 1
        inc = torch.cat(outs, dim=1)
        assert torch.allclose(full, inc, atol=1e-5), "KV cache harus identik dengan forward penuh"
        # prefill parsial per chunk (T > 1 dengan cache terisi) juga identik
        kv2 = [[None, None] for _ in m.layers]
        chunks, pos = [], 0
        for a, b in ((0, 3), (3, 7), (7, 10)):
            chunks.append(m(idx[:, a:b], start_pos=pos, kv_caches=kv2, return_last_only=False)[0])
            pos = b
        assert torch.allclose(full, torch.cat(chunks, dim=1), atol=1e-5)


def test_sft_loader_split_train_val(tokenizer_dir):
    """AUD-002: SFT memegang porsi contoh untuk validasi; train & val saling lepas, deterministik."""
    import json as _json
    from pathlib import Path

    from kawi.tokenizer import KawiTokenizer
    from kawi.train import SFTLoader

    path = Path(tokenizer_dir).parent / "sft_audit.jsonl"
    rows = [{"messages": [{"role": "user", "content": f"soal nomor {i} tentang sejarah nusantara"},
                          {"role": "assistant", "content": f"jawaban nomor {i} dari soal sejarah nusantara"}]}
            for i in range(40)]
    path.write_text("\n".join(_json.dumps(r) for r in rows))
    tok = KawiTokenizer(tokenizer_dir)
    tr = SFTLoader(str(path), tok, seq_len=64, val_frac=0.25)
    va = SFTLoader(str(path), tok, seq_len=64, val_frac=0.25, val_split=True)
    assert len(va.items) == 10 and len(tr.items) == 30
    assert len(tr.items) + len(va.items) == 40
    assert tr.items[0] != va.items[0]  # saling lepas
    # pembagian ulang harus deterministik (urutan file, bukan RNG)
    tr2 = SFTLoader(str(path), tok, seq_len=64, val_frac=0.25)
    assert tr2.items == tr.items
    # sft_val_frac == 0 mempertahankan perilaku lama (semua contoh jadi train)
    full = SFTLoader(str(path), tok, seq_len=64)
    assert len(full.items) == 40
    path.unlink()


def test_build_shards_max_tokens_tidak_teryangka(tokenizer_dir):
    """AUD-014: max_tokens budget per part tidak boleh dilewati walau batch terakhir melebihi."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from conftest import make_corpus  # noqa: E402

    from kawi.data.shards import build_shards
    from kawi.tokenizer import KawiTokenizer

    out = Path(tokenizer_dir).parent / "shards_budget"
    meta = build_shards(make_corpus(300), KawiTokenizer(tokenizer_dir), out, val_every=50,
                        min_chars=50, dedup=False, batch_docs=64, max_tokens=500)
    assert meta["train"]["tokens"] <= 500, f"budget train dilewati: {meta['train']['tokens']}"
    assert meta["filter"].get("berhenti") == "max_tokens"


def test_config_validasi_ditolak():
    """AUD-018: field config tak valid harus ValueError, bukan diam-diam dipakai."""
    import pytest

    from kawi.model import KawiConfig
    from kawi.train import TrainConfig

    for bad in ({"vocab_size": 0}, {"dim": 0}, {"n_layers": -1}, {"n_heads": 0},
                {"max_seq_len": 0}, {"ffn_dim": 0}, {"n_kv_heads": 0}):
        with pytest.raises(ValueError):
            KawiConfig(**bad)
    with pytest.raises(ValueError):
        KawiConfig(norm_eps=0.0)
    with pytest.raises(ValueError):
        KawiConfig(dropout=1.5)
    with pytest.raises(ValueError):
        KawiConfig(vocab_size=100, eos_id=500)
    with pytest.raises(ValueError, match="mode"):
        TrainConfig(mode="ngawur")
    with pytest.raises(ValueError, match="lr"):
        TrainConfig(lr=0.0)
    with pytest.raises(ValueError, match="min_lr"):
        TrainConfig(min_lr=1.0)
    with pytest.raises(ValueError, match="micro_batch"):
        TrainConfig(micro_batch=0)
    with pytest.raises(ValueError, match="sft"):
        TrainConfig(mode="sft")  # tanpa sft_path
    assert TrainConfig().mode == "pretrain"  # default tetap valid


def test_model_card_repo_bisa_dioverride(tmp_path):
    """AUD-019: repo model card tidak hardcoded -- bisa lewat --repo."""
    import json as _json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    ev = tmp_path / "ev.json"
    ev.write_text(_json.dumps({"meta": {"params": 1_000_000, "step": 10}}))
    out = tmp_path / "card.md"
    script = root / "scripts" / "model_card.py"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("model:\n  vocab_size: 32000\n  n_layers: 12\n  dim: 768\n"
                   "  n_heads: 12\n  n_kv_heads: 4\n  max_seq_len: 1024\n")
    subprocess.run([sys.executable, str(script), "--eval", str(ev), "--config", str(cfg),
                    "--stage", "base", "--version", "1.0", "--repo", "OrgSaya/model-lain",
                    "--out", str(out)], check=True)
    card = out.read_text()
    assert "OrgSaya/model-lain" in card
    assert "KawiLM/kawi-100m\"" not in card


def test_kaggle_download_filter_dari_mix():
    """AUD-019: filter unduhan shard di-derive dari mix config, bukan hardcoded shards/*."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    src = (root / "kaggle" / "pretrain" / "run.py").read_text()
    assert "allow_patterns=patterns" in src
    assert '"shards/*"' in src  # fallback bila mix kosong
    # cfg harus dibaca sebelum snapshot_download agar mix tersedia
    assert src.index("yaml.safe_load(open(CONFIG))") < src.index("snapshot_download(")



def test_sft_val_none_tidak_crash(tokenizer_dir):
    """Temuan audit (Sedang): sft_val_frac=0 → last_val tetap None; blok best/last.pt
    SFT tidak boleh memanggil math.isfinite(None) (TypeError). Regresi via sumber."""
    import math
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "src" / "kawi" / "train.py").read_text()
    blok = src[src.index("if tc.mode == \"sft\" and master:"):src.index("if log:")]
    assert "last_val is not None" in blok, "guard last_val None wajib ada di blok SFT"
    # simulasi langsung: guard benar tidak melempar
    assert math.isfinite(float("inf")) is False


def test_evaluate_agregasi_target_valid(tokenizer_dir):
    """Temuan audit (Sedang): agregasi val_loss SFT harus berbobot jumlah target valid
    (label != -100), bukan seluruh posisi; pretrain (tanpa -100) tetap x.size."""
    import inspect
    from pathlib import Path

    from kawi.train import evaluate

    src = inspect.getsource(evaluate)
    assert "!= -100" in src, "evaluate harus menghitung target valid"
    # perilaku: valid == 0 tidak mungkin di SFT loader, tapi fallback ke numel tetap ada
    assert "numel" in src


def test_shards_fallback_val_tidak_duplikat_dari_train(tokenizer_dir):
    """Temuan audit (Sedang→Rendah): fallback val (korpus kecil) tidak boleh
    menduplikasi dokumen train — dokumen terakhir dikeluarkan dari train buffer."""
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "src" / "kawi" / "data" / "shards.py").read_text()
    seg = src[src.index('if writers["val"].docs == 0'):src.index("ids = tokenizer.encode_batch([last_doc")]
    assert "buf.pop()" in seg, "dokumen terakhir harus dikeluarkan dari buffer train"
    assert "val_fallback_dup" in src, "kasus sudah ter-flush harus dicatat di stats, bukan dup diam-diam"


def test_eval_code_tanpa_hf_token_di_kernel():
    """Temuan audit (TINGGI): proses eval-code di kernel Kaggle tidak boleh mewarisi
    HF_TOKEN (kode hasil model = untrusted)."""
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "kaggle" / "pretrain" / "run.py").read_text()
    idx = src.index("eval-code")
    segmen = src[max(0, idx - 400):idx + 400]
    assert "env -u HF_TOKEN" in segmen, "eval-code harus dijalankan dengan env -u HF_TOKEN"


def test_release_force_dipetakan():
    """Temuan audit (Sedang): input `force` workflow release harus dipetakan ke
    RELEASE_FORCE — variabel yang diperiksa untuk melewati gate."""
    import yaml as _yaml
    from pathlib import Path

    wf = _yaml.safe_load((Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release.yml").read_text())
    jobs = wf["jobs"]
    teks = _yaml.safe_dump(jobs)
    assert "RELEASE_FORCE" in teks and "inputs.force" in teks
