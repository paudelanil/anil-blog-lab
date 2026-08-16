"""
train.py  —  overfit sanity check for the from-scratch TrOCR.

Train on a tiny toy set; if loss -> ~0 and generate() reproduces the strings,
the whole pipeline is wired correctly. Run from inside this folder:
    python train.py
"""
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import TrOCR
from tokenizer import CharTokenizer


class ToyOCR(Dataset):
    """One FIXED random image per word (stand-in for a real line image).
    Swap this for real (image, text) pairs when you move to Devanagari."""
    def __init__(self, words, tok, img_size=64, seed=0):
        self.words, self.tok = words, tok
        g = torch.Generator().manual_seed(seed)
        self.images = torch.randn(len(words), 3, img_size, img_size, generator=g)

    def __len__(self):
        return len(self.words)

    def __getitem__(self, i):
        return self.images[i], self.tok.encode(self.words[i])


def make_collate(tok):
    def collate(batch):
        imgs, id_lists = zip(*batch)
        imgs = torch.stack(imgs)
        dec_in = [[tok.BOS] + ids for ids in id_lists]     # feed:    [BOS] a b c
        labels = [ids + [tok.EOS] for ids in id_lists]     # predict:  a b c [EOS]
        T = max(len(s) for s in dec_in)
        pad = lambda seqs: torch.tensor(
            [s + [tok.PAD] * (T - len(s)) for s in seqs], dtype=torch.long)
        return imgs, pad(dec_in), pad(labels)
    return collate


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    WORDS = ["cat", "dog", "sun", "tree", "book", "fish", "star", "moon",
             "bird", "leaf", "rain", "gold", "blue", "frog", "lake", "ship"]
    tok = CharTokenizer(WORDS)
    ds = ToyOCR(WORDS, tok, img_size=64)
    dl = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=make_collate(tok))

    model = TrOCR(vocab_size=len(tok), dim=192, enc_depth=4, dec_depth=4,
                  heads=6, img_size=64, max_len=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    for epoch in range(1, 201):
        model.train()
        for imgs, dec_in, labels in dl:
            imgs, dec_in, labels = imgs.to(device), dec_in.to(device), labels.to(device)
            logits = model(imgs, dec_in)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   labels.reshape(-1), ignore_index=tok.PAD)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if epoch % 20 == 0:
            print(f"epoch {epoch:4d}   loss {loss.item():.4f}")

    imgs, _, _ = next(iter(DataLoader(ds, batch_size=len(ds), collate_fn=make_collate(tok))))
    out = model.generate(imgs.to(device), tok.BOS, tok.EOS, max_len=16)
    preds = [tok.decode(row.tolist()) for row in out]
    correct = sum(p == w for p, w in zip(preds, WORDS))
    print("\ntruth:", WORDS)
    print("preds:", preds)
    print(f"exact matches: {correct}/{len(WORDS)}   (expect near-perfect if the loop is correct)")


if __name__ == "__main__":
    main()
