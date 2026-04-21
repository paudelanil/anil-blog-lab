"""Compute embedding-model metrics on the Roman Nepali variant dataset.

For each cached model file in results/embeddings/, we compute:

  cohesion         mean cosine similarity between Roman variants in the same group
  separation       mean cosine similarity between Roman variants in *different* groups
  discrimination   cohesion - separation  (bigger gap = better)
  devanagari       mean cosine similarity between a Roman variant and its Devanagari form
  retrieval_P      for each Roman variant query, fraction of top-(k-1) neighbours that
                   belong to the same group (k = group size)

We also break cohesion and retrieval_P down by ambiguity category.

Usage:
    python scripts/evaluate.py              # all cached models
    python scripts/evaluate.py --models labse e5s

Outputs:
    results/metrics.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
EMB_DIR = ROOT / "results" / "embeddings"
OUT = ROOT / "results" / "metrics.json"


def load_model(alias: str):
    z = np.load(EMB_DIR / f"{alias}.npz", allow_pickle=True)
    return {
        "embeddings": z["embeddings"].astype(np.float32),
        "texts": list(z["texts"]),
        "group_ids": list(z["group_ids"]),
        "categories": list(z["categories"]),
        "kinds": list(z["kinds"]),
    }


def cosine_matrix(X):
    # embeddings are already L2-normalized in embed.py
    return X @ X.T


def compute(alias: str):
    d = load_model(alias)
    E = d["embeddings"]
    S = cosine_matrix(E)
    N = len(d["texts"])

    roman_idx = [i for i in range(N) if d["kinds"][i] == "roman"]
    devan_idx = [i for i in range(N) if d["kinds"][i] == "devanagari"]

    # group_id -> indices (roman only, and devanagari)
    roman_by_group = defaultdict(list)
    devan_by_group = {}
    for i in roman_idx:
        roman_by_group[d["group_ids"][i]].append(i)
    for i in devan_idx:
        devan_by_group[d["group_ids"][i]] = i

    # cohesion per group
    cohesion_per_group = {}
    for gid, idxs in roman_by_group.items():
        if len(idxs) < 2:
            continue
        block = S[np.ix_(idxs, idxs)]
        iu = np.triu_indices(len(idxs), k=1)
        cohesion_per_group[gid] = float(block[iu].mean())

    # separation: mean cosine of every roman-roman pair in *different* groups
    roman_arr = np.array(roman_idx)
    group_arr = np.array([d["group_ids"][i] for i in roman_idx])
    S_roman = S[np.ix_(roman_arr, roman_arr)]
    same = group_arr[:, None] == group_arr[None, :]
    diff = ~same
    # exclude self-pairs implicitly by diff mask (self is in same)
    separation = float(S_roman[diff].mean())

    # devanagari alignment: each roman variant vs its group's devanagari
    dev_aligns = []
    for i in roman_idx:
        gid = d["group_ids"][i]
        if gid in devan_by_group:
            dev_aligns.append(float(S[i, devan_by_group[gid]]))
    devanagari_alignment = float(np.mean(dev_aligns))

    # retrieval precision: for each roman query, rank all *other* roman tokens by similarity.
    # ground-truth neighbours = (group_size - 1). measure precision@(group_size-1).
    retrieval_per_item = []
    for q_pos, i in enumerate(roman_idx):
        gid = d["group_ids"][i]
        group_size = len(roman_by_group[gid])
        if group_size < 2:
            continue
        k = group_size - 1  # number of true positives
        # similarities to all OTHER roman variants
        sims = S_roman[q_pos].copy()
        sims[q_pos] = -np.inf
        top_k = np.argsort(-sims)[:k]
        top_k_groups = group_arr[top_k]
        hits = int((top_k_groups == gid).sum())
        retrieval_per_item.append({
            "text": d["texts"][i],
            "group_id": gid,
            "category": d["categories"][i],
            "precision": hits / k,
        })

    # aggregates
    cohesion = float(np.mean(list(cohesion_per_group.values())))
    retrieval_P = float(np.mean([r["precision"] for r in retrieval_per_item]))

    # per-category breakdown
    category_of = {}
    for gid, idxs in roman_by_group.items():
        category_of[gid] = d["categories"][idxs[0]]

    by_cat_cohesion = defaultdict(list)
    for gid, c in cohesion_per_group.items():
        by_cat_cohesion[category_of[gid]].append(c)
    by_cat_cohesion = {k: float(np.mean(v)) for k, v in by_cat_cohesion.items()}

    by_cat_retrieval = defaultdict(list)
    for r in retrieval_per_item:
        by_cat_retrieval[r["category"]].append(r["precision"])
    by_cat_retrieval = {k: float(np.mean(v)) for k, v in by_cat_retrieval.items()}

    return {
        "cohesion": cohesion,
        "separation": separation,
        "discrimination": cohesion - separation,
        "devanagari_alignment": devanagari_alignment,
        "retrieval_P": retrieval_P,
        "cohesion_by_category": by_cat_cohesion,
        "retrieval_P_by_category": by_cat_retrieval,
        "cohesion_per_group": cohesion_per_group,
        "retrieval_per_item": retrieval_per_item,
        "embedding_dim": int(E.shape[1]),
        "n_roman": len(roman_idx),
        "n_devanagari": len(devan_idx),
    }


def print_report(alias: str, m: dict):
    print(f"\n=== {alias}  (dim={m['embedding_dim']}) ===")
    print(f"  cohesion              {m['cohesion']:.3f}")
    print(f"  separation            {m['separation']:.3f}")
    print(f"  discrimination (gap)  {m['discrimination']:.3f}")
    print(f"  devanagari alignment  {m['devanagari_alignment']:.3f}")
    print(f"  retrieval P           {m['retrieval_P']:.3f}")
    print("  by category (cohesion / retrieval_P):")
    for cat in sorted(m["cohesion_by_category"]):
        print(f"    {cat:24s}  {m['cohesion_by_category'][cat]:.3f}  /  "
              f"{m['retrieval_P_by_category'].get(cat, float('nan')):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None,
                    help="model aliases (defaults to all cached)")
    args = ap.parse_args()

    if args.models is None:
        aliases = sorted(p.stem for p in EMB_DIR.glob("*.npz"))
    else:
        aliases = args.models
    if not aliases:
        raise SystemExit("no cached embeddings; run scripts/embed.py first")

    out = {}
    for a in aliases:
        out[a] = compute(a)
        print_report(a, out[a])

    OUT.write_text(json.dumps(out, indent=2))
    print(f"\n[save] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
