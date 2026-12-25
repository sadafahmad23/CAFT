"""
CAFT: per-modality encoders, quality-gated fusion, sinusoidal positions,
Transformer encoder, two-class softmax head.

Gate (the model contribution):  for round t and modality m in {EEG, performance, facial}
    h_{m,t} = LayerNorm(GELU(W_m x_{m,t} + b_m))                      per-modality token
    a_t     = softmax( U [h_{e,t}; h_{p,t}; h_{f,t}; q_t] + c )        a_t in simplex^3
    z_t     = sum_m a_{t,m} h_{m,t}                                    fused token
q_t holds recording-quality indicators (headset signal quality mean/std, facial frame
count). fusion="concat" replaces the gate by z_t = W [h_e; h_p; h_f] (the ablation).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class AttnLayer(nn.TransformerEncoderLayer):
    """Post-norm encoder layer that keeps its post-softmax attention weights."""
    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        a, w = self.self_attn(src, src, src, need_weights=True, average_attn_weights=False)
        self.last_attn = w.detach()
        src = self.norm1(src + self.dropout1(a))
        ff = self.linear2(self.dropout(self.activation(self.linear1(src))))
        return self.norm2(src + self.dropout2(ff))


def sinusoidal(T: int, d: int) -> torch.Tensor:
    pe = torch.zeros(T, d)
    pos = torch.arange(T).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class CAFT(nn.Module):
    def __init__(self, dims: dict[str, int], q_dim: int = 3, d_model=64, n_heads=4, n_layers=2,
                 dropout=0.1, fusion="gated", max_len=64):
        super().__init__()
        self.names = list(dims)
        self.fusion = fusion
        self.enc = nn.ModuleDict({m: nn.Sequential(nn.Linear(d, d_model), nn.GELU(), nn.LayerNorm(d_model))
                                  for m, d in dims.items()})
        M = len(dims)
        if fusion == "gated":
            self.gate = nn.Linear(M * d_model + q_dim, M)
        else:
            self.mix = nn.Linear(M * d_model, d_model)
        self.register_buffer("pe", sinusoidal(max_len, d_model))
        self.layers = nn.ModuleList([AttnLayer(d_model, n_heads, 2 * d_model, dropout,
                                               activation="gelu", batch_first=True)
                                     for _ in range(n_layers)])
        self.head = nn.Linear(d_model, 2)

    def forward(self, x: dict[str, torch.Tensor], q: torch.Tensor) -> torch.Tensor:
        h = [self.enc[m](x[m]) for m in self.names]                      # M x (B,T,d)
        if self.fusion == "gated":
            a = torch.softmax(self.gate(torch.cat(h + [q], dim=-1)), dim=-1)   # (B,T,M)
            self.last_gate = a.detach()
            z = sum(a[..., i:i + 1] * h[i] for i in range(len(h)))
        else:
            z = self.mix(torch.cat(h, dim=-1))
        z = z + self.pe[:, :z.shape[1]]
        for layer in self.layers:
            z = layer(z)
        return self.head(z[:, -1])

    def final_attention(self) -> torch.Tensor:
        """Round relevance: last layer, head-averaged, row of the final position. (B, T)."""
        return self.layers[-1].last_attn.mean(1)[:, -1, :]
