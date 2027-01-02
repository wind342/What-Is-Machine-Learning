from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class FixedSeparator(nn.Module):
    def __init__(self, width: int, generator: torch.Generator) -> None:
        super().__init__()
        sign = torch.randint(0, 2, (width,), generator=generator).float().mul_(2).sub_(1)
        bias = torch.randn(width, generator=generator)
        self.register_buffer("sign", sign)
        self.register_buffer("bias", bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return state + 1.25 * torch.tanh(self.sign * state + self.bias)


class DenseMap(nn.Module):
    def __init__(
        self,
        in_width: int,
        out_width: int,
        generator: torch.Generator,
        *,
        zero_output: bool,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_width, in_width, generator=generator) / math.sqrt(in_width)
        )
        if zero_output:
            self.weight.data.zero_()

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return F.linear(state, self.weight)


class CausalPairedPH(nn.Module):
    def __init__(self, width: int, generator: torch.Generator) -> None:
        super().__init__()
        self.p = DenseMap(width * 2, width, generator, zero_output=False)
        self.f = nn.Sequential(FixedSeparator(width, generator), FixedSeparator(width, generator))
        self.h = DenseMap(width, width, generator, zero_output=True)

    def forward(self, current: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        routed = self.p(torch.cat((current, source), dim=-1))
        return current + self.h(self.f(routed))


class TiedSubwordMultiscalePH(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 4096,
        width: int = 96,
        levels: int = 12,
        seed: int = 101,
    ) -> None:
        super().__init__()
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.width = width
        self.levels = levels
        self.embedding = nn.Embedding(vocab_size, width)
        with torch.no_grad():
            self.embedding.weight.copy_(
                torch.randn(vocab_size, width, generator=generator) / math.sqrt(width)
            )
        self.cells = nn.ModuleList(CausalPairedPH(width, generator) for _ in range(levels))
        self.output_bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, token_ids: torch.Tensor, *, max_distance: int | None = None) -> torch.Tensor:
        state = self.embedding(token_ids)
        for level, cell in enumerate(self.cells):
            distance = 1 << level
            if max_distance is not None and distance > max_distance:
                break
            if distance >= state.shape[1]:
                break
            source = F.pad(state[:, :-distance], (0, 0, distance, 0))
            updated = cell(state, source)
            valid = torch.arange(state.shape[1], device=state.device) >= distance
            state = torch.where(valid[None, :, None], updated, state)
        return F.linear(state, self.embedding.weight, self.output_bias)


def trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
