"""Test regresi SFT (FIX SFT-07): path Stage B, substitusi workflow, guard secrets."""

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SFT_RUN = (REPO / "kaggle/sft/run.py").read_text()
SFT_WORKFLOW = (REPO / ".github/workflows/sft.yml").read_text()
CONFIG_B = yaml.safe_load((REPO / "configs/kawi-100m-sft-v1-anneal.yaml").read_text())
CONFIG_A = yaml.safe_load((REPO / "configs/kawi-100m-sft-v1.yaml").read_text())


def test_stage_b_sft_path_ditimpa_ke_dataset_human() -> None:
    # FIX SFT-01: kernel wajib menimpa sft_path Stage B ke dataset human yang diunduh,
    # sebelum run_stage membuka file untuk menghitung baris.
    assert 'if out_key == "b":' in SFT_RUN
    pat = (
        r'if out_key == "b":\s*\n(?:\s*#[^\n]*\n)?'
        r'\s*cfg\["train"\]\["sft_path"\] = str\(data / "human" / "train.jsonl"\)'
    )
    assert re.search(pat, SFT_RUN)
    assert '"human"' in SFT_RUN and 'HUMAN_REPO' in SFT_RUN


def test_config_placeholder_dokumentasi_jelas() -> None:
    # path placeholder di config B harus ditandai sebagai placeholder, bukan disamarkan.
    assert "placeholder" in (REPO / "configs/kawi-100m-sft-v1-anneal.yaml").read_text()


def test_workflow_sed_substitusi_match() -> None:
    # FIX SFT-05: substitusi wajib match. Nilai CONFIG/DATA_REPO mengandung "/" —
    # delimiter sed wajib bukan "/" (dulu error "unknown option to `s'").
    for line in SFT_WORKFLOW.splitlines():
        if line.lstrip().startswith("sed -i") and ("KAWI_REF" in line or "KAWI_CONFIG" in line):
            assert ".*KAWI_REF\\\\" not in line and ".*KAWI_CONFIG" not in line
            assert re.match(r'.*sed -i "s[@#]\^(REF|CONFIG_[AB]) = \.\*[@#]', line)
    # dan substitusi wajib dipanggil untuk ketiganya
    assert SFT_WORKFLOW.count('sed -i "s@^REF = .*@') == 1
    assert SFT_WORKFLOW.count('sed -i "s@^CONFIG_A = .*@') == 1
    assert SFT_WORKFLOW.count('sed -i "s@^CONFIG_B = .*@') == 1


def test_workflow_pin_ke_github_sha() -> None:
    # kernel harus clone commit pemicu, bukan main (reproducibility).
    assert '${GITHUB_SHA}' in SFT_WORKFLOW


def test_workflow_steps_dikondisikan_guard_secrets() -> None:
    # FIX SFT-06: setelah guard ok=false, tidak ada step berlanjut tanpa kondisi.
    tail = SFT_WORKFLOW.split("Cek secrets")[1]
    body = tail.split("steps:")[0]
    step_blocks = re.split(r"\n      - ", body)
    assert len(step_blocks) >= 4  # checkout, pip, creds, push, poll
    for blk in step_blocks[1:]:
        assert "steps.check.outputs.ok == 'true'" in blk, f"step tanpa guard: {blk[:60]}"


def test_workflow_poll_status_dan_fail_on_error() -> None:
    # FIX SFT-02: workflow wajib menunggu status Kaggle dan gagal kalau ERROR.
    assert "Poll status kernel" in SFT_WORKFLOW
    assert "exit 1" in SFT_WORKFLOW
    # FIX SFT-03: pre-push status tidak lagi polos `|| true` tanpa deteksi permission
    assert "kernels.get" in SFT_WORKFLOW


def test_workflow_substitusi_hanya_sed_sederhana() -> None:
    # sanity: tidak ada `#` delimiter dengan escape mati di baris substitusi run.py
    assert 's#^REF' not in SFT_WORKFLOW
