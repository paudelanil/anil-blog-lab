"""Embed every Roman Nepali variant + Devanagari form with each model.

Usage:
    python scripts/embed.py                    # default model set, raw variants
    python scripts/embed.py --models labse e5s # specific subset
    python scripts/embed.py --force            # re-embed even if cached
    python scripts/embed.py --normalize        # apply normalize.py rules first,
                                               #   output files suffixed '_norm'

Outputs one .npz per model in results/embeddings/ containing:
    embeddings : (N, D) float32, L2-normalized
    texts      : (N,) str      the raw string that was embedded
    group_ids  : (N,) str      which variant group the text belongs to ("g01"..)
    categories : (N,) str      ambiguity category
    kinds      : (N,) str      "roman" or "devanagari"
"""

import argparse
import json
# import os
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# local import (scripts/ isn't a package)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize import normalize as rn_normalize  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "variants.json"
EMB_DIR = ROOT / "results" / "embeddings"


# short alias -> (HF name, prefix-for-all-inputs)
MODELS = {
    "labse":      ("sentence-transformers/LaBSE", ""),
    "e5s":        ("intfloat/multilingual-e5-small", "query: "),
    "e5b":        ("intfloat/multilingual-e5-base",  "query: "),
    "minilm":     ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ""),
    "bge-m3":     ("BAAI/bge-m3", ""),
}
DEFAULT_MODELS = ["labse", "e5s", "e5b", "minilm"]


def load_items(apply_normalize: bool = False):
    data = json.loads(DATA_PATH.read_text())
    items = []
    for g in data["groups"]:
        for v in g["variants"]:
            text = rn_normalize(v) if apply_normalize else v
            items.append({"text": text, "group_id": g["id"], "category": g["category"], "kind": "roman"})
        # devanagari ground truth is untouched by the normalizer
        items.append({"text": g["devanagari"], "group_id": g["id"], "category": g["category"], "kind": "devanagari"})
    return items


def embed_one(alias: str, items, force: bool, suffix: str = ""):
    hf_name, prefix = MODELS[alias]
    out = EMB_DIR / f"{alias}{suffix}.npz"
    if out.exists() and not force:
        print(f"[skip] {alias}{suffix} (cached at {out.relative_to(ROOT)})")
        return

    print(f"[load] {alias} ({hf_name})")
    model = SentenceTransformer(hf_name)

    texts = [it["text"] for it in items]
    inputs = [prefix + t for t in texts] if prefix else texts

    print(f"[embed] {len(inputs)} strings")
    emb = model.encode(inputs, normalize_embeddings=True, show_progress_bar=False, batch_size=32)
    emb = np.asarray(emb, dtype=np.float32)

    np.savez_compressed(
        out,
        embeddings=emb,
        texts=np.array(texts, dtype=object),
        group_ids=np.array([it["group_id"] for it in items], dtype=object),
        categories=np.array([it["category"] for it in items], dtype=object),
        kinds=np.array([it["kind"] for it in items], dtype=object),
    )
    print(f"[save] {out.relative_to(ROOT)}  shape={emb.shape}  dim={emb.shape[1]}")

    del model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                    help=f"model aliases. available: {list(MODELS.keys())}")
    ap.add_argument("--force", action="store_true", help="re-embed even if cached")
    ap.add_argument("--normalize", action="store_true",
                    help="apply Roman Nepali normalizer before embedding; "
                         "outputs are suffixed '_norm'")
    args = ap.parse_args()

    EMB_DIR.mkdir(parents=True, exist_ok=True)
    items = load_items(apply_normalize=args.normalize)
    suffix = "_norm" if args.normalize else ""
    print(f"[data] {len(items)} strings ({sum(1 for i in items if i['kind']=='roman')} roman, "
          f"{sum(1 for i in items if i['kind']=='devanagari')} devanagari)"
          + (" [normalized]" if args.normalize else ""))

    for alias in args.models:
        if alias not in MODELS:
            print(f"[err] unknown model '{alias}'. available: {list(MODELS.keys())}", file=sys.stderr)
            sys.exit(1)
        embed_one(alias, items, args.force, suffix=suffix)


if __name__ == "__main__":
    main()
