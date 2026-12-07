"""Self-test harness eval kode: kegagalan harness harus terdeteksi sebagai kegagalan
harness, bukan terbaca sebagai kegagalan model (pass@1=0 tanpa penjelasan).
"""

import pathlib
import tempfile

import pytest
import torch

from kawi.eval.code import HUMANEVAL_STOPS, evaluate_code, make_completer, run_program


def _tiny_model():
    from kawi.model import Kawi, KawiConfig

    cfg = KawiConfig(vocab_size=97, dim=32, n_layers=1, n_heads=4, n_kv_heads=2,
                     ffn_dim=64, max_seq_len=64)
    return Kawi(cfg).eval()

# Task sintetis: jawaban PASTI benar, jadi pass@1 harus 1.0. Kalau tidak, harness
# (bukan model) yang rusak.
SYNTH_TASK = {
    "task_id": "synth/add",
    "prompt": "def add(a, b):\n    ",
    "check": "\nassert add(2, 3) == 5\nassert add(-1, 1) == 0\n",
    "stops": HUMANEVAL_STOPS,
}


def test_run_program_passes_correct_code():
    r = run_program("x = 2 + 3\nassert x == 5\n")
    assert r["passed"] is True and r["reason"] == "ok"


def test_run_program_classifies_failures():
    bad = run_program("assert 2 + 3 == 6\n")
    assert bad["passed"] is False and bad["reason"] == "assertion"
    loop = run_program("while True:\n    pass\n", timeout=2.0)
    assert loop["passed"] is False and loop["reason"] == "timeout"


def test_run_program_platform_guard(monkeypatch):
    """Tanpa modul `resource` (Windows), gagal cepat dengan reason 'platform' —
    bukan reason 'runtime' yang terbaca seperti model gagal total."""
    import kawi.eval.code as code_mod

    monkeypatch.setattr(code_mod, "_HAS_RESOURCE", False)
    r = code_mod.run_program("print('hi')\n")
    assert r["passed"] is False
    assert r["reason"] == "platform"
    assert "Linux" in r["error"]


def test_evaluate_code_rejects_platform(monkeypatch):
    import kawi.eval.code as code_mod

    monkeypatch.setattr(code_mod, "_HAS_RESOURCE", False)
    with pytest.raises(RuntimeError, match="Linux"):
        evaluate_code([SYNTH_TASK], lambda p, t: "return a + b")


def test_evaluate_code_harness_self_test():
    """Completer trivial yang PASTI benar harus dapat pass@1=1.0. Ini mendeteksi
    kerusakan harness (truncate, assemble program, run_program) sebagai kegagalan
    test, bukan sebagai skor 0 yang kelihatan seperti model gagal."""

    def complete(prompt, temperature):
        return "return a + b"

    summary = evaluate_code([SYNTH_TASK], complete)
    assert summary["pass@1"] == 1.0
    assert summary["details"][0]["passed"] == [True]


def test_evaluate_code_truncates_at_stop():
    """Stop sequence di completion harus terpotong sebelum dirakit jadi program."""
    seen = []

    def complete(prompt, temperature, stops=()):
        seen.append(stops)
        return "return a + b\n\ndef bogus():\n    pass"

    summary = evaluate_code([SYNTH_TASK], complete)
    assert summary["pass@1"] == 1.0
    # stops per-task diteruskan ke completer (untuk early-stop di generator)
    assert seen == [SYNTH_TASK["stops"]]


def test_generate_stop_fn_early_stop():
    """`stop_fn` di Kawi.generate menghentikan generate di tengah jalan."""
    import torch

    from kawi.model import Kawi

    model = _tiny_model()
    prompt = torch.tensor([[1, 2, 3]])
    full = model.generate(prompt, max_new_tokens=30, temperature=0.0, stop_ids=())
    stopped = model.generate(prompt, max_new_tokens=30, temperature=0.0, stop_ids=(),
                             stop_fn=lambda out: out.shape[1] - prompt.shape[1] >= 5, stop_every=1)
    assert stopped.shape[1] == prompt.shape[1] + 5
    assert full.shape[1] > stopped.shape[1]


class _FakeModel:
    """Meniru Kawi.generate: mengeluarkan token satu per satu dan menghormati stop_fn."""

    def __init__(self, token_ids):
        import types

        self.cfg = types.SimpleNamespace(max_seq_len=256)
        self.token_ids = token_ids
        self.n_generated = 0

    def generate(self, idx, max_new_tokens, temperature, stop_ids, generator,
                 repetition_penalty, stop_fn=None, stop_every=8):
        self.n_generated = 0
        for i in range(max_new_tokens):
            nxt = self.token_ids[i % len(self.token_ids)]
            idx = torch.cat([idx, torch.tensor([[nxt]])], dim=1)
            self.n_generated += 1
            if stop_fn is not None and (i + 1) % stop_every == 0 and stop_fn(idx):
                break
        return idx


def test_make_completer_early_stop():
    """make_completer meneruskan stop_fn dan berhenti begitu stop sequence muncul
    di teks — bukan sampai max_new_tokens habis."""
    import torch

    from kawi.tokenizer import KawiTokenizer, train_tokenizer

    with tempfile.TemporaryDirectory() as d:
        tok_dir = pathlib.Path(d) / "tok"
        train_tokenizer(["def done():\n    pass\n"] * 30, vocab_size=200, out_dir=tok_dir)
        tok = KawiTokenizer(tok_dir)

        prefix_ids = tok.encode("\ndef done")  # token yang membentuk stop sequence
        rest_ids = tok.encode("p " * 400)  # sisa panjang: tanpa early-stop habis 300 token
        fake = _FakeModel(prefix_ids + rest_ids)

        comp = make_completer(fake, tok, max_new_tokens=300, device="cpu", seed=0)
        out = comp("p", stops=("\ndef ",))
        # berhenti begitu "\ndef " terbentuk di teks — jauh sebelum 300 token habis
        assert "\ndef " in out
        assert fake.n_generated < 40, f"early-stop tidak bekerja: {fake.n_generated} token dibuat"
