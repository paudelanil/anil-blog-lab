"""
attention.py  —  the shared foundation (YOUR code).

MultiHeadAttention handles all three attention flavors with one module:
  self-attention        : attn(x)                    -> x_kv defaults to x
  masked self-attention : attn(x, mask=causal_mask(T))
  cross-attention       : attn(x_q=text, x_kv=memory)   (Q from text, K/V from image)
"""
import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):

    def __init__(self, dim, num_heads):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.to_q = nn.Linear(dim, dim)          # query source
        self.to_kv = nn.Linear(dim, dim * 2)     # key + value source (same tensor)
        self.out = nn.Linear(dim, dim)

    def forward(self, x_q, x_kv=None, mask=None):
        if x_kv is None:                         # default FIRST, before reading shapes
            x_kv = x_q

        B, Tq, D = x_q.shape
        B, Tn, D = x_kv.shape

        q = self.to_q(x_q)
        k, v = torch.split(self.to_kv(x_kv), self.dim, -1)

        # [B, T, D] -> [B, H, T, head_dim]   (Tq for queries, Tn for keys/values)
        q = q.reshape(B, Tq, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, Tn, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, Tn, self.num_heads, self.head_dim).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) * self.scale     # [B, H, Tq, Tn]
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))
        attn = torch.softmax(scores, dim=-1)

        out = attn @ v                                    # [B, H, Tq, head_dim]
        out = out.transpose(1, 2).reshape(B, Tq, self.dim)   # output length = QUERY length
        return self.out(out), attn


def causal_mask(T, device=None):
    """[T, T] bool, True in the strict upper triangle => position i can't see j > i."""
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)
