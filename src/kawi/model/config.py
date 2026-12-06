"""Konfigurasi arsitektur Kawi.

Arsitektur decoder-only gaya Llama (RMSNorm, RoPE, SwiGLU, GQA) supaya bobot
bisa diekspor ke format `LlamaForCausalLM` Hugging Face lalu dikonversi ke GGUF
tanpa kode khusus.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class KawiConfig:
    vocab_size: int = 32000
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    ffn_dim: int = 2048
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True
    bos_id: int = 1
    eos_id: int = 2
    pad_id: int = 0

    def __post_init__(self) -> None:
        for name in ("vocab_size", "dim", "n_layers", "n_heads", "n_kv_heads", "ffn_dim", "max_seq_len"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} harus >= 1 (dapat {getattr(self, name)})")
        if self.norm_eps <= 0:
            raise ValueError(f"norm_eps harus > 0 (dapat {self.norm_eps})")
        if not 0 <= self.dropout <= 1:
            raise ValueError(f"dropout harus di antara 0 dan 1 (dapat {self.dropout})")
        for name in ("bos_id", "eos_id", "pad_id"):
            if not 0 <= getattr(self, name) < self.vocab_size:
                raise ValueError(f"{name} ({getattr(self, name)}) harus di dalam [0, vocab_size={self.vocab_size})")
        if self.dim % self.n_heads:
            raise ValueError(f"dim ({self.dim}) harus habis dibagi n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads:
            raise ValueError(f"n_heads ({self.n_heads}) harus habis dibagi n_kv_heads ({self.n_kv_heads})")
        if self.head_dim % 2:
            raise ValueError("head_dim harus genap untuk RoPE")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    def num_params(self) -> int:
        """Jumlah parameter (embedding dihitung sekali jika di-tie)."""
        kv = self.n_kv_heads * self.head_dim
        attn = self.dim * self.dim * 2 + self.dim * kv * 2
        mlp = 3 * self.dim * self.ffn_dim
        per_layer = attn + mlp + 2 * self.dim
        emb = self.vocab_size * self.dim
        head = 0 if self.tie_embeddings else emb
        return emb + head + self.n_layers * per_layer + self.dim

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> KawiConfig:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"field model tidak dikenal: {sorted(unknown)}")
        return cls(**d)
