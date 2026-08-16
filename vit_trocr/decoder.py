"""
decoder.py  —  text decoder (REFERENCE — your decoder_block.py was a stub, archived).

Swap in your own implementation when ready; this is here so the repo runs end to end.
A decoder block = masked self-attn (text) + cross-attn (image) + MLP, all pre-norm.
"""
import torch
import torch.nn as nn

from attention import MultiHeadAttention, causal_mask
from encoder import MLP


class DecoderBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim); self.self_attn  = MultiHeadAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim); self.cross_attn = MultiHeadAttention(dim, num_heads)
        self.norm3 = nn.LayerNorm(dim); self.mlp = MLP(dim=dim, mlp_ratio=mlp_ratio)

    def forward(self, x, memory, causal):
        x = x + self.self_attn(self.norm1(x), mask=causal)[0]   # look at text-so-far
        x = x + self.cross_attn(self.norm2(x), x_kv=memory)[0]  # look at the image (Q=text, KV=memory)
        x = x + self.mlp(self.norm3(x))
        return x


class TextDecoder(nn.Module):
    def __init__(self, vocab_size, dim=768, depth=6, num_heads=12, mlp_ratio=4, max_len=128):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, dim)          # id -> vector (lookup)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, dim))
        self.blocks = nn.ModuleList(
            DecoderBlock(dim, num_heads, mlp_ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size)                 # vector -> score per token
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, tgt_tokens, memory):
        B, T = tgt_tokens.shape
        x = self.token_embed(tgt_tokens) + self.pos_embed[:, :T]  # [B,T,D]
        cm = causal_mask(T, tgt_tokens.device)
        for blk in self.blocks:
            x = blk(x, memory, cm)
        x = self.norm(x)
        return self.lm_head(x)                                    # [B,T,vocab]
