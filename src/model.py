"""The nanoTabPFN model from the lesson, unchanged."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class TransformerLayer(nn.Module):
    '''Attention between features (within a row), attention between
    datapoints (within a column), then an MLP.'''

    def __init__(self, emb, heads):
        super().__init__()
        self.attn_features = nn.MultiheadAttention(
            emb, heads, batch_first=True)
        self.attn_datapoints = nn.MultiheadAttention(
            emb, heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(emb, 4 * emb), nn.GELU(), nn.Linear(4 * emb, emb))
        self.norm1 = nn.LayerNorm(emb)
        self.norm2 = nn.LayerNorm(emb)
        self.norm3 = nn.LayerNorm(emb)

    def forward(self, h, n_train):
        B, R, C, E = h.shape  # (batch, rows, columns, embedding)
        # self-attention over the features of each row:
        # fold the row dimension into the batch dimension
        h = h.reshape(B * R, C, E)
        h = self.norm1(h + self.attn_features(h, h, h)[0])
        h = h.reshape(B, R, C, E)
        # attention over the rows of each column:
        # fold the column dimension into the batch dimension;
        # all rows attend to the labeled rows only
        h = h.transpose(1, 2).reshape(B * C, R, E)
        labeled = h[:, :n_train]
        h = self.norm2(h + self.attn_datapoints(h, labeled, labeled)[0])
        h = h.reshape(B, C, R, E).transpose(1, 2)
        return self.norm3(h + self.mlp(h))


class NanoTabPFN(nn.Module):
    def __init__(self, emb, layers, heads=4, num_classes=2):
        super().__init__()
        self.x_encoder = nn.Linear(1, emb)  # embeds each feature cell
        self.y_encoder = nn.Linear(1, emb)  # embeds each label cell
        self.layers = nn.ModuleList(
            [TransformerLayer(emb, heads) for _ in range(layers)])
        self.decoder = nn.Sequential(
            nn.Linear(emb, 4 * emb), nn.GELU(),
            nn.Linear(4 * emb, num_classes))

    def forward(self, x_train, y_train, x_test):
        # x_train: (B, n_train, features), y_train: (B, n_train),
        # x_test: (B, n_test, features)
        n_train = x_train.shape[1]
        # standardize each feature using the labeled rows
        mean = x_train.mean(1, keepdim=True)
        std = x_train.std(1, keepdim=True)
        x = torch.cat([x_train, x_test], dim=1)  # (B, rows, features)
        x = (x - mean) / (std + 1e-8)
        # classes 0 / 1 enter as -1 / +1; unknown test labels as 0
        y = F.pad(2 * y_train - 1, (0, x_test.shape[1]))
        # embed every cell (one number) as a vector of length emb
        x_emb = self.x_encoder(x.unsqueeze(-1))  # (B, rows, features, emb)
        # the label column: (B, rows, 1, emb)
        y_emb = self.y_encoder(y.unsqueeze(-1)).unsqueeze(2)
        h = torch.cat([x_emb, y_emb], dim=2)  # the label: one more column
        for layer in self.layers:
            h = layer(h, n_train)  # (B, rows, features + 1, emb)
        # class logits from the label cell of every test row
        return self.decoder(h[:, n_train:, -1])


def load_model(checkpoint_path):
    """Load a saved checkpoint and return ``(metadata, model)`` in eval mode."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = NanoTabPFN(
        emb=checkpoint["emb"], layers=checkpoint["layers"], heads=checkpoint["heads"]
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return checkpoint, model
