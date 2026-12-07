"""Implementasi model Kawi (PyTorch murni, tanpa bobot pihak lain).

Nama modul sengaja disamakan dengan `LlamaForCausalLM` (q_proj, k_proj, ...)
agar ekspor ke Hugging Face cukup dengan mengganti prefix.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import KawiConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_cache(head_dim: int, seq_len: int, theta: float, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)  # konvensi rotate_half seperti HF Llama
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D); cos/sin: (T, D)
    return (x * cos + _rotate_half(x) * sin).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: KawiConfig) -> None:
        super().__init__()
        self.n_heads, self.n_kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.hd, cfg.dim, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if kv_cache is not None:
            if kv_cache[0] is not None:
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
            kv_cache[0], kv_cache[1] = k, v
        rep = self.n_heads // self.n_kv
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        # causal hanya perlu saat query > 1 dan tidak ada cache sebelumnya
        is_causal = T > 1 and k.shape[2] == T
        if T > 1 and not is_causal:
            # prefill sebagian dengan cache: buat mask eksplisit
            S = k.shape[2]
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=is_causal, dropout_p=self.dropout if self.training else 0.0
            )
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, cfg: KawiConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_dim, cfg.dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: KawiConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, kv_cache=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv_cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class Kawi(nn.Module):
    def __init__(self, cfg: KawiConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        cos, sin = rope_cache(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        # skala residual ala GPT-2: proyeksi keluaran diperkecil sesuai kedalaman
        std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=std)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None, start_pos: int = 0,
        kv_caches=None, return_last_only: bool = True,
    ):
        """`targets` memakai -100 untuk posisi yang diabaikan (mis. prompt saat SFT)."""
        B, T = idx.shape
        if start_pos + T > self.cfg.max_seq_len:
            raise ValueError(f"panjang {start_pos + T} melebihi max_seq_len {self.cfg.max_seq_len}")
        cos = self.rope_cos[start_pos : start_pos + T].to(idx.device)
        sin = self.rope_sin[start_pos : start_pos + T].to(idx.device)
        x = self.embed_tokens(idx)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, None if kv_caches is None else kv_caches[i])
        x = self.norm(x)
        if targets is None:
            if return_last_only:
                return self.lm_head(x[:, -1:, :]), None
            return self.lm_head(x), None
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    def configure_optimizer(self, lr: float, weight_decay: float, betas=(0.9, 0.95), device_type: str = "cpu"):
        decay, no_decay = [], []
        seen = set()
        for _, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=device_type == "cuda")

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = 0.95,
        repetition_penalty: float = 1.1,
        stop_ids: tuple[int, ...] = (),
        generator: torch.Generator | None = None,
        stop_fn: Callable[[torch.Tensor], bool] | None = None,
        stop_every: int = 8,
    ) -> torch.Tensor:
        """Sampling dengan KV cache. `idx`: (1, T).

        `stop_fn(out)` dipanggil tiap `stop_every` token baru; True = berhenti di situ
        (dipakai untuk stop sequence berbasis teks tanpa menyampai max_new_tokens).
        """
        if idx.dim() != 2 or idx.shape[0] != 1:
            raise ValueError(f"idx harus (1, T), dapat {tuple(idx.shape)}")
        if idx.shape[1] >= self.cfg.max_seq_len and max_new_tokens > 0:
            raise ValueError(
                f"prompt {idx.shape[1]} token sudah mencapai konteks {self.cfg.max_seq_len}; potong dulu prompt-nya"
            )
        self.eval()
        dev = next(self.parameters()).device
        idx = idx.to(dev)
        kv = [[None, None] for _ in self.layers]
        logits, _ = self(idx, kv_caches=kv)
        pos = idx.shape[1]
        step = 0
        out = idx
        for _ in range(max_new_tokens):
            lg = logits[:, -1, :].float()
            if repetition_penalty != 1.0:
                prev = out[0].unique()
                sel = lg[0, prev]
                lg[0, prev] = torch.where(sel > 0, sel / repetition_penalty, sel * repetition_penalty)
            if temperature <= 0:
                nxt = lg.argmax(-1, keepdim=True)
            else:
                lg = lg / temperature
                if top_k:
                    v, _ = torch.topk(lg, min(top_k, lg.size(-1)))
                    lg[lg < v[:, [-1]]] = -float("inf")
                if top_p and top_p < 1.0:
                    s, si = torch.sort(lg, descending=True)
                    cp = torch.softmax(s, -1).cumsum(-1)
                    rm = cp - torch.softmax(s, -1) > top_p
                    s[rm] = -float("inf")
                    lg = torch.full_like(lg, -float("inf")).scatter(-1, si, s)
                nxt = torch.multinomial(torch.softmax(lg, -1), 1, generator=generator)
            out = torch.cat([out, nxt], dim=1)
            step += 1
            if int(nxt) in stop_ids or pos + 1 >= self.cfg.max_seq_len:
                break
            if stop_fn is not None and step % stop_every == 0 and stop_fn(out):
                break
            logits, _ = self(nxt, start_pos=pos, kv_caches=kv)
            pos += 1
        return out
