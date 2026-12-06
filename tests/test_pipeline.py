"""Uji ujung-ke-ujung: train -> resume -> eval -> export -> muat dengan transformers."""

import json

import pytest
import torch

from kawi.cli import main
from kawi.train import TrainConfig, load_model, train


def _cfgs(shard_dir, tokenizer_dir, out, **kw):
    from kawi.model import KawiConfig

    meta = json.loads((shard_dir / "meta.json").read_text())
    m = KawiConfig(vocab_size=meta["vocab_size"], dim=48, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128,
                    max_seq_len=64)
    t = TrainConfig(data_dir=str(shard_dir), tokenizer=str(tokenizer_dir), out_dir=str(out), micro_batch=8,
                    grad_accum=2, max_steps=40, lr=3e-3, min_lr=3e-4, warmup_steps=5, eval_every=20,
                    eval_tokens=5000, save_every=20, log_every=10, **kw)
    return m, t


def test_pretrain_resume_eval_export(tmp_path, shard_dir, tokenizer_dir):
    m, t = _cfgs(shard_dir, tokenizer_dir, tmp_path / "run")
    t.max_steps = 20
    s1 = train(m, t)
    assert s1["step"] == 20
    t.max_steps = 40
    s2 = train(m, t, resume=True)
    assert s2["step"] == 40 and s2["val_loss"] < 4.0  # jauh di bawah ln(400) ~ 6.0
    log = [json.loads(line) for line in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log if "loss" in r][-1] == 40

    ck = str(tmp_path / "run" / "best.pt")
    out = tmp_path / "eval.json"
    assert main(["eval", "--ckpt", ck, "--tokenizer", str(tokenizer_dir), "--data-dir", str(shard_dir),
                 "--max-tokens", "3000", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert 0 < res["bpb"] < 3

    # gate: kandidat lebih baik dari rilis lama -> lolos; lebih buruk -> ditolak
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"bpb": res["bpb"] + 0.1}))
    assert main(["gate", "--candidate", str(out), "--current", str(old)]) == 0
    old.write_text(json.dumps({"bpb": res["bpb"] - 0.1}))
    assert main(["gate", "--candidate", str(out), "--current", str(old)]) == 1

    hf = tmp_path / "hf"
    assert main(["export", "--ckpt", ck, "--tokenizer", str(tokenizer_dir), "--out", str(hf),
                 "--dtype", "float32"]) == 0
    transformers = pytest.importorskip("transformers")
    hf_model = transformers.AutoModelForCausalLM.from_pretrained(hf).eval()
    ours, _ = load_model(ck)
    ours.eval()
    x = torch.randint(3, m.vocab_size, (2, 24))
    with torch.no_grad():
        a, _ = ours(x, x)
        b = hf_model(x).logits
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()
    tok = transformers.AutoTokenizer.from_pretrained(hf)
    msgs = [{"role": "user", "content": "Apa kabar?"},
            {"role": "assistant", "content": "Baik.", "reasoning": "Sapa balik."},
            {"role": "user", "content": "def f(x):\n    return x"}]
    from kawi.tokenizer import KawiTokenizer

    ids_ours, _ = KawiTokenizer(tokenizer_dir).encode_chat(msgs, add_generation_prompt=True)
    ids_hf = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    if isinstance(ids_hf, dict) or hasattr(ids_hf, "input_ids"):
        ids_hf = ids_hf["input_ids"]
    assert list(ids_hf) == ids_ours


def test_sft_from_pretrained(tmp_path, shard_dir, tokenizer_dir):
    m, t = _cfgs(shard_dir, tokenizer_dir, tmp_path / "pre")
    t.max_steps = 10
    train(m, t)
    data = tmp_path / "sft.jsonl"
    rows = [{"messages": [{"role": "user", "content": f"Apa yang dibaca anak {i}?"},
                          {"role": "assistant", "content": "Anak-anak membaca buku sejarah."}]} for i in range(20)]
    data.write_text("\n".join(json.dumps(r) for r in rows))
    m2, t2 = _cfgs(shard_dir, tokenizer_dir, tmp_path / "sft", mode="sft", sft_path=str(data),
                   init_from=str(tmp_path / "pre" / "ckpt.pt"))
    t2.max_steps = 30
    s = train(m2, t2)
    assert s["step"] == 30
    log = [json.loads(line) for line in (tmp_path / "sft" / "log.jsonl").read_text().splitlines()]
    # SFT kini juga menghasilkan catatan val_loss (AUD-002); bandingkan loss training saja
    tr = [r for r in log if "loss" in r]
    assert tr[-1]["loss"] < tr[0]["loss"]
    assert any("val_loss" in r for r in log), "SFT harus mengevaluasi pada split val"
    out = tmp_path / "golden.json"
    golden = tmp_path / "g.jsonl"
    golden.write_text(json.dumps({"id": "g1", "category": "qa", "prompt": "Apa yang dibaca anak?"}) + "\n")
    assert main(["eval", "--ckpt", str(tmp_path / "sft" / "best.pt"), "--tokenizer", str(tokenizer_dir),
                 "--golden", str(golden), "--max-new-tokens", "20", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["golden"]["n"] == 1
