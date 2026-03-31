from __future__ import annotations

import torch
from torch import nn


def normalized_adjacency(adjacency: torch.Tensor) -> torch.Tensor:
    degree = adjacency.sum(dim=-1)
    inv_sqrt_degree = degree.clamp(min=1e-12).pow(-0.5)
    diagonal = torch.diag(inv_sqrt_degree)
    return diagonal @ adjacency @ diagonal


class GraphConvolution(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=bias)

    def forward(self, features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        support = self.linear(features)
        if adjacency.dim() == 2:
            return torch.einsum("ij,bjf->bif", adjacency, support)
        if adjacency.dim() == 3:
            return torch.einsum("bij,bjf->bif", adjacency, support)
        raise ValueError("Adjacency tensor must have shape [N, N] or [B, N, N].")

