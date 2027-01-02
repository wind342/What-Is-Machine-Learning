"""A dependency-light modernization of the OpenAI grok Transformer.

The architecture follows ``openai/grok`` commit
3d64b1d8c1d595dd8ebdb7771998823f1b14c7b3: separate projections per attention
head, post-norm residual blocks, a four-times-width ReLU feed-forward block,
sinusoidal position encodings, and an untied output projection.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.d_key = d_model // n_heads
        # Concatenating the original repository's per-head projections produces
        # these same d_model by d_model matrices. The fused representation keeps
        # the function class and initialization distribution while avoiding many
        # tiny GPU kernels on a six-token sequence.
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        del mask  # causal masking is applied by the fused PyTorch primitive
        batch, sequence, width = x.shape

        def project(layer: nn.Linear) -> Tensor:
            return (
                layer(x)
                .view(batch, sequence, self.n_heads, self.d_key)
                .transpose(1, 2)
            )

        attended = F.scaled_dot_product_attention(
            project(self.wq),
            project(self.wk),
            project(self.wv),
            dropout_p=0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, sequence, width)
        return self.wo(attended)


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.attention_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=False),
            nn.ReLU(),
            nn.Linear(4 * d_model, d_model, bias=False),
        )
        self.dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        x = self.attention_norm(x + self.attention(x, mask))
        return self.ffn_norm(x + self.dropout(self.ffn(x)))


class GrokTransformer(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.0,
        max_context_len: int = 50,
    ) -> None:
        super().__init__()
        self.config = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "dropout": dropout,
            "max_context_len": max_context_len,
        }
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.register_buffer(
            "position_encoding",
            self._position_encoding(max_context_len, d_model),
        )
        self.register_buffer(
            "causal_mask", torch.ones(max_context_len, max_context_len).tril()
        )
        self.blocks = nn.ModuleList(
            DecoderBlock(d_model, n_heads, dropout) for _ in range(n_layers)
        )
        self.output = nn.Linear(d_model, vocab_size, bias=False)

    @staticmethod
    def _position_encoding(context_len: int, d_model: int) -> Tensor:
        rows = []
        for pos in range(context_len):
            row = [
                math.sin(pos / (10000 ** (i / d_model)))
                if i % 2 == 0
                else math.cos(pos / (10000 ** ((i - 1) / d_model)))
                for i in range(d_model)
            ]
            rows.append(row)
        return torch.tensor(rows, dtype=torch.float32)

    def forward(self, token_ids: Tensor) -> Tensor:
        context_len = token_ids.shape[-1]
        x = self.embedding(token_ids) + self.position_encoding[:context_len]
        mask = self.causal_mask[:context_len, :context_len]
        for block in self.blocks:
            x = block(x, mask)
        return self.output(x)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

