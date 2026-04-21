"""Render charts for the blog post.

  fig_discrimination.png         cohesion vs separation per (raw) model
  fig_category_heatmap.png       models x categories, cell = retrieval P
  fig_cluster_map.png            2D t-SNE of Roman variants for the best raw model,
                                 each variant rendered as readable text
  fig_similarity_distribution.png  within-group vs between-group cosine KDE per model
                                   (explains why a wide gap does not imply good retrieval)
  fig_normalization_effect.png   retrieval P before / after the rule-based normalizer

Usage:
    python scripts/visualize.py
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.manifold import TSNE

# Use a font that covers both Latin and Devanagari so nothing renders as a box.
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = [
    "Kohinoor Devanagari", "Devanagari Sangam MN", "ITF Devanagari", "DejaVu Sans",
]
mpl.rcParams["axes.unicode_minus"] = False


ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "results" / "metrics.json"
EMB_DIR = ROOT / "results" / "embeddings"
DATA_PATH = ROOT / "data" / "variants.json"
FIG_DIR = ROOT / "results" / "figures"


CATEGORY_LABEL = {
    "chha_x_ch": "छ  (chha / xa / ch)",
    "v_bh": "भ  (v / bh)",
    "vowel_length": "vowel length (a / aa)",
    "aspirate": "aspirate (th / t, kh / k)",
    "schwa_trailing_a": "schwa (ghar / ghara)",
}
CATEGORY_ORDER = ["chha_x_ch", "v_bh", "aspirate", "vowel_length", "schwa_trailing_a"]

MODEL_LABEL = {
    "labse":  "LaBSE",
    "e5s":    "multilingual-e5-small",
    "e5b":    "multilingual-e5-base",
    "minilm": "paraphrase-MiniLM-L12",
    "bge-m3": "BGE-M3",
}


def load_metrics():
    return json.loads(METRICS_PATH.read_text())


def raw_aliases(metrics):
    return sorted([a for a in metrics if not a.endswith("_norm")])


def norm_pair(alias):
    """Given a raw alias, return its normalized counterpart name."""
    return alias + "_norm"


# ---------------------------------------------------------------------------
# Figure 1 — cohesion vs separation per raw model
# ---------------------------------------------------------------------------
def fig_discrimination(metrics):
    aliases = sorted(raw_aliases(metrics), key=lambda a: metrics[a]["discrimination"])
    labels = [MODEL_LABEL.get(a, a) for a in aliases]
    cohesion = [metrics[a]["cohesion"] for a in aliases]
    separation = [metrics[a]["separation"] for a in aliases]
    gap = [c - s for c, s in zip(cohesion, separation)]

    fig, ax = plt.subplots(figsize=(8.5, 0.7 * len(aliases) + 2))
    y = np.arange(len(aliases))

    for i, (s, c) in enumerate(zip(separation, cohesion)):
        ax.plot([s, c], [i, i], color="#2c7fb8", linewidth=6, solid_capstyle="round", alpha=0.9, zorder=2)
    ax.scatter(separation, y, s=70, color="#d0d0d0", edgecolor="#555", zorder=3,
               label="mean separation (variants of OTHER words)")
    ax.scatter(cohesion,  y, s=90, color="#2c7fb8", edgecolor="#1a3d6b", zorder=3,
               label="mean cohesion (variants of SAME word)")

    for i, g in enumerate(gap):
        ax.annotate(f"gap = {g:+.2f}", xy=(max(cohesion[i], separation[i]) + 0.015, i),
                    va="center", fontsize=9, color="#1a3d6b")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("cosine similarity")
    ax.set_xlim(-0.05, 1.05)
    ax.axvline(0, color="#888", linewidth=0.5, linestyle="--")
    ax.set_title("Do embedding models pull Roman Nepali spelling variants together?",
                 fontsize=13, pad=14, loc="left")
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.12), ncol=2, frameon=False, fontsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    out = FIG_DIR / "fig_discrimination.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"[save] {out.relative_to(ROOT)}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 — per-category heatmap for raw models
# ---------------------------------------------------------------------------
def fig_category_heatmap(metrics):
    aliases = sorted(raw_aliases(metrics), key=lambda a: -metrics[a]["discrimination"])
    cats = CATEGORY_ORDER
    M = np.array([[metrics[a]["retrieval_P_by_category"].get(c, np.nan) for c in cats] for a in aliases])

    fig, ax = plt.subplots(figsize=(9, 0.55 * len(aliases) + 2.5))
    cmap = LinearSegmentedColormap.from_list("rp", ["#fff5eb", "#fdae6b", "#2c7fb8"])
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels([CATEGORY_LABEL[c] for c in cats], rotation=20, ha="right")
    ax.set_yticks(np.arange(len(aliases)))
    ax.set_yticklabels([MODEL_LABEL.get(a, a) for a in aliases])

    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            color = "white" if v > 0.55 else "#1a3d6b"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=color, fontsize=10)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("retrieval precision (same-group neighbours in top-k)")
    ax.set_title("Where each model breaks: retrieval precision by ambiguity category",
                 fontsize=12, pad=14, loc="left")
    fig.tight_layout()
    out = FIG_DIR / "fig_category_heatmap.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"[save] {out.relative_to(ROOT)}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 — cluster map: t-SNE of the best model, every variant rendered as text
# ---------------------------------------------------------------------------
def fig_cluster_map(metrics):
    """Global t-SNE positions groups; within a group we arrange variant labels
    on a ring around the group centroid so every spelling is readable.
    The ring layout is decorative — global inter-group positions are the
    meaningful axes. Label positions within a group are not distances."""
    best = max(raw_aliases(metrics), key=lambda a: metrics[a]["retrieval_P"])
    z = np.load(EMB_DIR / f"{best}.npz", allow_pickle=True)
    E = z["embeddings"].astype(np.float32)
    kinds = list(z["kinds"])
    group_ids = list(z["group_ids"])
    texts = list(z["texts"])

    roman_mask = np.array([k == "roman" for k in kinds])
    E_r = E[roman_mask]
    g_r = np.array(group_ids)[roman_mask]
    t_r = np.array(texts)[roman_mask]

    tsne = TSNE(n_components=2, perplexity=6, random_state=0, init="pca",
                learning_rate="auto", metric="cosine")
    X = tsne.fit_transform(E_r)

    data = json.loads(DATA_PATH.read_text())
    devnag  = {g["id"]: g["devanagari"] for g in data["groups"]}
    meaning = {g["id"]: g["meaning"] for g in data["groups"]}

    unique_groups = sorted(set(g_r))
    palette = plt.get_cmap("tab20", len(unique_groups))
    color_of = {gid: palette(i) for i, gid in enumerate(unique_groups)}

    # Size the decorative "ring" around each centroid based on global extent.
    extent = float(max(np.ptp(X[:, 0]), np.ptp(X[:, 1])))
    ring_r = extent * 0.045

    fig, ax = plt.subplots(figsize=(16, 11))
    for gid in unique_groups:
        mask = g_r == gid
        pts = X[mask]
        variants = list(t_r[mask])
        color = color_of[gid]
        cx, cy = pts.mean(axis=0)

        n = len(variants)
        # evenly-spaced angles, offset so labels don't all land on the horizontal axis
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False) + (np.pi / n)
        for ang, txt in zip(angles, variants):
            vx = cx + ring_r * np.cos(ang)
            vy = cy + ring_r * np.sin(ang)
            ax.plot([cx, vx], [cy, vy], color=color, linewidth=0.8, alpha=0.45, zorder=1)
            ax.text(vx, vy, txt, fontsize=9, color=color, weight="bold",
                    ha="center", va="center", zorder=3,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                              alpha=0.92, edgecolor=color, linewidth=0.8))

        # devanagari anchor in the centre, small so it does not swallow petals
        ax.text(cx, cy, devnag[gid], fontsize=13, color="#111",
                ha="center", va="center", weight="bold", zorder=4,
                bbox=dict(boxstyle="circle,pad=0.3", facecolor="#fff7e6",
                          edgecolor="#d98e04", linewidth=1.1))
        # English gloss, tucked below the devanagari
        ax.text(cx, cy - ring_r * 0.32, f"“{meaning[gid]}”",
                fontsize=7.5, color="#555", style="italic",
                ha="center", va="top", zorder=4)

    ax.set_title(
        f"Where every Roman spelling lands — {MODEL_LABEL.get(best, best)}   "
        f"(t-SNE of embeddings; variants arranged in a ring around their group centroid)",
        fontsize=12, loc="left", pad=12,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    out = FIG_DIR / "fig_cluster_map.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"[save] {out.relative_to(ROOT)}  (model: {best})")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 — similarity distributions (the "wide gap paradox" explainer)
# ---------------------------------------------------------------------------
def _pair_cosines(emb_path):
    """Return (within_group_cosines, between_group_cosines) arrays."""
    z = np.load(emb_path, allow_pickle=True)
    E = z["embeddings"].astype(np.float32)
    kinds = list(z["kinds"])
    group_ids = np.array(list(z["group_ids"]))
    roman = np.array([k == "roman" for k in kinds])
    Er = E[roman]
    gr = group_ids[roman]
    S = Er @ Er.T
    same = gr[:, None] == gr[None, :]
    iu = np.triu_indices(len(gr), k=1)
    within = S[iu][same[iu]]
    between = S[iu][~same[iu]]
    return within, between


def fig_similarity_distribution(metrics):
    aliases = sorted(raw_aliases(metrics), key=lambda a: -metrics[a]["retrieval_P"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.flatten()
    bins = np.linspace(0.0, 1.0, 40)

    for ax, a in zip(axes, aliases):
        within, between = _pair_cosines(EMB_DIR / f"{a}.npz")
        ax.hist(between, bins=bins, density=True, alpha=0.55, color="#bdbdbd",
                label=f"between-group (n={len(between)})", edgecolor="white")
        ax.hist(within, bins=bins, density=True, alpha=0.85, color="#2c7fb8",
                label=f"within-group (n={len(within)})", edgecolor="white")
        ax.axvline(within.mean(), color="#1a3d6b", linestyle="--", linewidth=1)
        ax.axvline(between.mean(), color="#555",   linestyle="--", linewidth=1)
        ax.set_title(
            f"{MODEL_LABEL.get(a, a)}\n"
            f"gap = {within.mean() - between.mean():+.2f}   "
            f"retrieval P = {metrics[a]['retrieval_P']:.2f}",
            fontsize=11, loc="left"
        )
        ax.set_xlim(0.0, 1.05)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax.grid(linestyle=":", alpha=0.4)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    for ax in axes[-2:]:
        ax.set_xlabel("cosine similarity")
    for ax in axes[::2]:
        ax.set_ylabel("density")

    fig.suptitle("Cosine-similarity distributions: the 'wide gap' paradox",
                 fontsize=14, x=0.12, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = FIG_DIR / "fig_similarity_distribution.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"[save] {out.relative_to(ROOT)}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5 — retrieval P before vs after normalization
# ---------------------------------------------------------------------------
def fig_normalization_effect(metrics):
    aliases = raw_aliases(metrics)
    # Order by raw retrieval P ascending so the biggest jumps are visible
    aliases = sorted(aliases, key=lambda a: metrics[a]["retrieval_P"])
    labels = [MODEL_LABEL.get(a, a) for a in aliases]
    raw_P = [metrics[a]["retrieval_P"] for a in aliases]
    norm_P = [metrics[norm_pair(a)]["retrieval_P"] if norm_pair(a) in metrics else np.nan
              for a in aliases]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    y = np.arange(len(aliases))
    h = 0.36

    ax.barh(y + h/2, raw_P,  height=h, color="#d0a37a", edgecolor="white",
            label="raw text")
    ax.barh(y - h/2, norm_P, height=h, color="#2c7fb8", edgecolor="white",
            label="after 20-line normalizer")

    for i, (r, n) in enumerate(zip(raw_P, norm_P)):
        ax.text(r + 0.01, i + h/2, f"{r:.2f}", va="center", fontsize=9, color="#663300")
        ax.text(n + 0.01, i - h/2, f"{n:.2f}", va="center", fontsize=9, color="#1a3d6b", weight="bold")
        delta = n - r
        ax.annotate(f"+{delta:.2f}", xy=(max(r, n) + 0.10, i),
                    va="center", fontsize=10, color="#1f7a36", weight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.0, 1.15)
    ax.set_xlabel("retrieval precision  (same-group neighbours in top-k)")
    ax.set_title("A 20-line normalizer closes most of the gap",
                 fontsize=13, loc="left", pad=12)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    out = FIG_DIR / "fig_normalization_effect.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"[save] {out.relative_to(ROOT)}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics()
    fig_discrimination(metrics)
    fig_category_heatmap(metrics)
    fig_cluster_map(metrics)
    fig_similarity_distribution(metrics)
    fig_normalization_effect(metrics)


if __name__ == "__main__":
    main()
