"""
encoder.py  —  ViT (YOUR code, with 2 small fixes flagged below).

FIX 1 (MLP): second linear was nn.Linear(4*dim, dim) — hardcoded 4. Now uses
             mlp_ratio*dim so mlp_ratio is actually respected.
FIX 2 (VisionTransformer): the final LayerNorm was applied BEFORE the blocks.
             A pre-norm ViT needs it AFTER the blocks, before reading CLS. Moved.
Also: EncoderBlock now uses the unified MultiHeadAttention (self-attention mode),
      so the whole repo shares ONE attention module (see attention.py).
"""
import torch
import torch.nn as nn

from attention import MultiHeadAttention


class MLP(nn.Module):
    def __init__(self, dim=768, mlp_ratio=4):
        super().__init__()
        self.linear1 = nn.Linear(dim, mlp_ratio * dim)
        self.gelu = nn.GELU()
        self.linear2 = nn.Linear(mlp_ratio * dim, dim)   # FIX 1: mlp_ratio*dim, not 4*dim

    def forward(self, x):
        return self.linear2(self.gelu(self.linear1(x)))


class EncoderBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim=dim, mlp_ratio=mlp_ratio)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))[0]      # [0] = output; drop the attn weights
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch=16, in_ch=3, dim=768):
        super().__init__()
        self.num_patches = (img_size // patch) ** 2
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)

    def forward(self, x):            # [B,3,H,W]
        x = self.proj(x)             # [B,D,H/P,W/P]
        x = x.flatten(2)             # [B,D,N]
        x = x.transpose(1, 2)        # [B,N,D]
        return x


class VisionTransformer(nn.Module):
    """Your original ViT classifier — reads out the CLS token to class logits."""
    def __init__(self, img_size=224, patch=16, in_ch=3, dim=768,
                 depth=12, num_heads=12, mlp_ratio=4, num_classes=1000):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch, in_ch, dim)
        n = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.blocks = nn.ModuleList(
            EncoderBlock(dim, num_heads, mlp_ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)             # FIX 2: final norm AFTER the blocks
        return self.head(x[:, 0])    # read out CLS


class ViTEncoder(nn.Module):
    """Same ViT, but NO classification head — returns the full patch sequence
    ('memory') for the TrOCR decoder to cross-attend to."""
    def __init__(self, img_size=224, patch=16, in_ch=3, dim=768,
                 depth=12, num_heads=12, mlp_ratio=4):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch, in_ch, dim)
        n = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.blocks = nn.ModuleList(
            EncoderBlock(dim, num_heads, mlp_ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, images):
        B = images.shape[0]
        x = self.patch_embed(images)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.norm(x)          # [B, N+1, D]  <-- memory
