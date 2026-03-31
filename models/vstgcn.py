from __future__ import annotations

import torch
from torch import nn

from models.gcn import GraphConvolution, normalized_adjacency


class ExternalFeatureMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class VSTGCN(nn.Module):
    def __init__(
        self,
        dynamic_input_dim: int,
        static_input_dim: int,
        external_input_dim: int,
        hidden_dim: int = 64,
        gcn_layers: int = 2,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        dropout: float = 0.1,
        external_hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        spatial_input_dim = dynamic_input_dim + static_input_dim

        layer_dims = [spatial_input_dim] + [hidden_dim] * gcn_layers
        self.gcn_layers = nn.ModuleList(
            GraphConvolution(input_dim, output_dim)
            for input_dim, output_dim in zip(layer_dims[:-1], layer_dims[1:])
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=transformer_heads,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.external_mlp = ExternalFeatureMLP(external_input_dim, external_hidden_dim, hidden_dim)
        self.spatial_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        dynamic_inputs: torch.Tensor,
        static_inputs: torch.Tensor,
        adjacency: torch.Tensor,
        external_inputs: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, sequence_length, num_nodes, _ = dynamic_inputs.shape
        normalized_graph = normalized_adjacency(adjacency)

        static_context = static_inputs.unsqueeze(0).unsqueeze(0).expand(batch_size, sequence_length, num_nodes, -1)
        spatial_inputs = torch.cat([dynamic_inputs, static_context], dim=-1)
        spatial_inputs = spatial_inputs.reshape(batch_size * sequence_length, num_nodes, -1)

        spatial_embeddings = spatial_inputs
        for layer in self.gcn_layers:
            spatial_embeddings = layer(spatial_embeddings, normalized_graph)
            spatial_embeddings = self.activation(spatial_embeddings)
            spatial_embeddings = self.dropout(spatial_embeddings)

        spatial_embeddings = self.spatial_norm(spatial_embeddings)
        spatial_embeddings = spatial_embeddings.view(batch_size, sequence_length, num_nodes, -1)
        temporal_inputs = spatial_embeddings.permute(0, 2, 1, 3).reshape(batch_size * num_nodes, sequence_length, -1)
        temporal_outputs = self.temporal_encoder(temporal_inputs)
        temporal_context = temporal_outputs[:, -1, :].reshape(batch_size, num_nodes, -1)

        external_context = self.external_mlp(external_inputs[:, -1, :, :])
        fused = torch.cat([temporal_context, external_context], dim=-1)
        logits = self.fusion(fused).squeeze(-1)
        return logits

