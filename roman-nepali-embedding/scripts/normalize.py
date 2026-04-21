"""Rule-based Romanization normalizer for Roman Nepali.

The point of this module is to answer a specific question: how much of the
spelling-variant gap can a 20-line set of substitution rules close?

Rules are deliberately conservative. We only touch conventions that are
phonemically unambiguous:

    xa   -> chha      ("hunxa" -> "hunchha")
    x    -> chh       ("xora"  -> "chhora")
    v    -> bh        ("vayo"  -> "bhayo")
    f    -> ph        ("fohor" -> "phohor")
    aa+  -> a         ("raamro"-> "ramro")
    ii+  -> i         ("timii" -> "timi")
    ee+  -> i         ("timee" -> "timi")
    oo+  -> u         ("koora" -> "kura")
    mm+  -> m         ("mann"  -> "man")
    nn+  -> n         ("unna"  -> "una")
    rr+  -> r         ("rammro"/"gharra" -> "ramro"/"ghara")

We intentionally do NOT normalize aspirate vs unaspirated consonants (th/t,
kh/k, dh/d, gh/g) because those distinctions ARE contrastive in Nepali -
'thahaa' (know) vs 'taahaa' are different ideas, even if casual spelling
blurs them. A normalizer that collapses them would be lossy for real text.

Usage:
    python scripts/normalize.py                  # print before/after table
    from scripts.normalize import normalize      # programmatic use
"""

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "variants.json"


def normalize(s: str) -> str:
    s = s.lower().strip()
    # consonant conventions (order matters: xa -> chha before x -> chh)
    s = re.sub(r"xa", "chha", s)
    s = re.sub(r"x", "chh", s)
    s = s.replace("v", "bh")
    s = s.replace("f", "ph")
    # collapse repeated vowels
    s = re.sub(r"a{2,}", "a", s)
    s = re.sub(r"i{2,}", "i", s)
    s = re.sub(r"e{2,}", "i", s)
    s = re.sub(r"o{2,}", "u", s)
    # collapse geminate sonorants / nasals (does not touch 'chh')
    s = re.sub(r"m{2,}", "m", s)
    s = re.sub(r"n{2,}", "n", s)
    s = re.sub(r"r{2,}", "r", s)
    return s


def preview():
    data = json.loads(DATA_PATH.read_text())
    print(f"{'category':24s}  {'original':12s}  {'normalized':12s}")
    print("-" * 54)
    for g in data["groups"]:
        for v in g["variants"]:
            n = normalize(v)
            marker = "  <-- changed" if n != v else ""
            print(f"{g['category']:24s}  {v:12s}  {n:12s}{marker}")
        print()


if __name__ == "__main__":
    preview()
