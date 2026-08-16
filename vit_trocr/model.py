"""
model.py  —  TrOCR top-level (REFERENCE capstone; replace with your own, diff against this).

forward   = training (teacher forcing): images + shifted text ids -> next-token logits
generate  = inference (autoregressive): images -> token ids
"""
import torch
import torch.nn as nn

from encoder import ViTEncoder
from decoder import TextDecoder


class TrOCR(nn.Module):
    def __init__(self, vocab_size, dim=192, enc_depth=4, dec_depth=4, heads=6,
                 img_size=64, patch=16, max_len=32):
        super().__init__()
        self.encoder = ViTEncoder(img_size=img_size, patch=patch, dim=dim,
                                  depth=enc_depth, num_heads=heads)
        self.decoder = TextDecoder(vocab_size, dim=dim, depth=dec_depth,
                                   num_heads=heads, max_len=max_len)
        # If enc dim != dec dim, project memory: self.enc_to_dec = nn.Linear(enc, dec)

    def forward(self, images, decoder_input_ids):
        memory = self.encoder(images)                     # [B,N,D] — runs once
        return self.decoder(decoder_input_ids, memory)    # [B,T,V]

    @torch.no_grad()
    def generate(self, images, bos_id, eos_id, max_len=16):
        self.eval()
        memory = self.encoder(images)
        B = images.size(0)
        ids = torch.full((B, 1), bos_id, dtype=torch.long, device=images.device)
        done = torch.zeros(B, dtype=torch.bool, device=images.device)
        for _ in range(max_len):
            logits = self.decoder(ids, memory)
            nxt = logits[:, -1].argmax(-1, keepdim=True)  # greedy
            ids = torch.cat([ids, nxt], dim=1)
            done |= (nxt.squeeze(1) == eos_id)
            if done.all():
                break
        return ids
