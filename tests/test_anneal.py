"""Test fase annealing (E2/F3): config validation + pergantian loader di langkah akhir."""

import pytest

from kawi.train import TrainConfig


class TestAnnealConfig:
    def test_default_tanpa_annealing(self):
        tc = TrainConfig()
        assert tc.anneal_frac == 0.0
        assert tc.anneal_mix == {}

    def test_frac_valid(self):
        tc = TrainConfig(mode="pretrain", anneal_frac=0.1, anneal_mix={"py": 0.5, "en": 0.5})
        assert tc.anneal_frac == 0.1

    def test_frac_diatas_batas(self):
        with pytest.raises(ValueError, match="anneal_frac"):
            TrainConfig(mode="pretrain", anneal_frac=0.6, anneal_mix={"py": 1.0})

    def test_frac_negatif(self):
        with pytest.raises(ValueError, match="anneal_frac"):
            TrainConfig(mode="pretrain", anneal_frac=-0.1, anneal_mix={"py": 1.0})

    def test_frac_tanpa_mix(self):
        with pytest.raises(ValueError, match="anneal_mix"):
            TrainConfig(mode="pretrain", anneal_frac=0.1, anneal_mix={})

    def test_frac_di_mode_sft(self):
        with pytest.raises(ValueError, match="pretrain"):
            TrainConfig(mode="sft", anneal_frac=0.1, anneal_mix={"py": 1.0})
