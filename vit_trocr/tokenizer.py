"""
tokenizer.py  —  char-level tokenizer with PAD / BOS / EOS specials.
For Devanagari later: decide grapheme-cluster vs Unicode code-point granularity.
"""


class CharTokenizer:
    def __init__(self, corpus):
        chars = sorted(set("".join(corpus)))
        self.PAD, self.BOS, self.EOS = 0, 1, 2
        self.itos = ["<pad>", "<bos>", "<eos>"] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == self.EOS:
                break
            if i in (self.PAD, self.BOS):
                continue
            out.append(self.itos[i])
        return "".join(out)
