"""Generate ACL-style statistics figures for the ViHoRec paper.

Run:  python make_figures.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

import config as C
import plot_style as ps

IMG_DIR = C.PAPER_IMG_DIR
BENCH_DIR = C.OUT_RELEASE / "benchmark"

# Train-history buckets of the short-history analysis (short_history_eval.py).
BUCKETS = [(2, 2, "2"), (3, 4, "3--4"), (5, 10, "5--10"), (11, 10**9, "11+")]
N_BOOT = 10_000


def _load():
    inter = pd.read_csv(C.OUT_RELEASE / "interactions.csv")
    hotels = pd.read_csv(C.OUT_RELEASE / "hotels.csv")
    return inter, hotels


def fig_hotels_per_location(hotels: pd.DataFrame) -> None:
    counts = hotels["location"].value_counts().head(12).sort_values()
    fig, ax = plt.subplots(figsize=(ps.COL_WIDTH, 2.6))
    ax.barh(counts.index, counts.values, color=ps.VIH_BLUE, height=0.72, edgecolor="none")
    ax.set_xlabel("Hotels")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.35)
    for i, v in enumerate(counts.values):
        ax.text(v + 0.4, i, str(int(v)), va="center", fontsize=7)
    ps.save_fig(fig, IMG_DIR / "NumberHotel.png")
    plt.close(fig)


def fig_rating_distribution(inter: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(ps.COL_WIDTH, 2.4))
    ax.hist(inter["rating"], bins=[i * 0.5 for i in range(2, 21)],
            color=ps.VIH_BLUE, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Rating")
    ax.set_ylabel("Reviews")
    ax.grid(axis="y", alpha=0.35)
    ps.save_fig(fig, IMG_DIR / "phanphoiHotel.png")
    plt.close(fig)


def fig_ratings_per_hotel(inter: pd.DataFrame) -> None:
    per_hotel = inter.groupby("hotel_id").size()
    fig, ax = plt.subplots(figsize=(ps.COL_WIDTH, 2.4))
    ax.hist(per_hotel, bins=35, color=ps.VIH_BLUE, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Reviews per hotel")
    ax.set_ylabel("Hotels")
    ax.grid(axis="y", alpha=0.35)
    ps.save_fig(fig, IMG_DIR / "HotelRating.png")
    plt.close(fig)


def fig_ratings_per_user(inter: pd.DataFrame) -> None:
    per_user = inter.groupby("user_id").size()
    cap = 30
    clipped = per_user.clip(upper=cap)
    fig, ax = plt.subplots(figsize=(ps.COL_WIDTH, 2.4))
    ax.hist(clipped, bins=range(1, cap + 2), color=ps.VIH_BLUE, edgecolor="white",
            linewidth=0.4, align="left", rwidth=0.92)
    ax.set_xlabel(f"Reviews per user (cap {cap})")
    ax.set_ylabel("Users")
    ax.set_yscale("log")
    ax.set_xlim(0, cap + 1)
    ax.grid(axis="y", alpha=0.35)
    ps.save_fig(fig, IMG_DIR / "CusRating.png")
    plt.close(fig)


def fig_review_counts(inter: pd.DataFrame) -> None:
    """Two-panel figure: reviews per hotel (a) and per reviewer key (b)."""
    per_hotel = inter.groupby("hotel_id").size()
    per_user = inter.groupby("user_id").size()
    cap = 30
    clipped = per_user.clip(upper=cap)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(ps.COL_WIDTH, 2.0))
    ax_a.hist(per_hotel, bins=35, color=ps.VIH_BLUE, edgecolor="white", linewidth=0.4)
    ax_a.set_xlabel("Reviews per hotel")
    ax_a.set_ylabel("Hotels")
    ax_a.set_xticks([0, 100, 200, 300])
    ax_a.grid(axis="y", alpha=0.35)
    ax_a.set_title("(a)", loc="left", fontsize=8, pad=3)

    ax_b.hist(clipped, bins=range(1, cap + 2), color=ps.VIH_BLUE, edgecolor="white",
              linewidth=0.4, align="left", rwidth=0.92)
    ax_b.set_xlabel("Reviews per key")
    ax_b.set_ylabel("Reviewer keys")
    ax_b.set_yscale("log")
    ax_b.set_xlim(0, cap + 1)
    ax_b.set_xticks([1, 10, 20, 30])
    ax_b.set_xticklabels(["1", "10", "20", f"{cap}+"])
    ax_b.grid(axis="y", alpha=0.35)
    ax_b.set_title("(b)", loc="left", fontsize=8, pad=3)

    fig.tight_layout(w_pad=1.0)
    ps.save_fig(fig, IMG_DIR / "ReviewCounts.png")
    plt.close(fig)


def _bucket_label(n: int) -> str:
    for lo, hi, label in BUCKETS:
        if lo <= n <= hi:
            return label
    return BUCKETS[-1][2]


def _bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator,
                       n_boot: int = N_BOOT) -> tuple[float, float, float]:
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fig_history_buckets_ci(with_ci: bool = False) -> None:
    """Recall@10 by train-history bucket (bucket means, Table 11).

    Reads the released per-key metrics (release/benchmark/per_user_metrics.csv)
    and the training fold, so it reproduces the figure without retraining any
    model. ``with_ci=True`` adds per-bucket percentile bootstrap 95% error
    bars; the manuscript figure shows means only and points to Table 12 for
    the paired intervals.
    """
    per_user = pd.read_csv(BENCH_DIR / "per_user_metrics.csv")
    train = pd.read_csv(BENCH_DIR / "train.csv")
    train_count = train.groupby("userID").size()
    per_user["bucket"] = per_user["userID"].map(train_count).map(_bucket_label)

    models = [
        ("UserKNN-cosine", "UserKNN", {"color": ps.VIH_BLUE, "marker": "o", "linestyle": "-"}),
        ("Content-TFIDF", "Content-TFIDF", {"color": ps.VIH_GRAY, "marker": "s", "linestyle": "--"}),
        ("Hybrid-fixed (lam=0.7)", r"Hybrid-fixed ($\lambda$=0.7)",
         {"color": "#5B8C5A", "marker": "^", "linestyle": "-."}),
        ("AdaptiveHybrid", "Adaptive Hybrid", {"color": ps.VIH_ACCENT, "marker": "D", "linestyle": "-"}),
    ]
    labels = [b[2] for b in BUCKETS]
    x = np.arange(len(labels), dtype=float)
    offsets = np.linspace(-0.12, 0.12, len(models)) if with_ci else np.zeros(len(models))
    rng = np.random.default_rng(C.RANDOM_SEED)

    fig, ax = plt.subplots(figsize=(ps.COL_WIDTH, 2.5))
    for (col, name, sty), dx in zip(models, offsets):
        means, lo, hi = [], [], []
        for label in labels:
            vals = per_user.loc[per_user["bucket"] == label, f"{col}_R@10"].to_numpy(float)
            m, l, h = _bootstrap_mean_ci(vals, rng)
            means.append(m)
            lo.append(m - l)
            hi.append(h - m)
        if with_ci:
            ax.errorbar(x + dx, means, yerr=[lo, hi], label=name, capsize=2.0,
                        elinewidth=0.8, capthick=0.8, alpha=0.95, **sty)
        else:
            ax.plot(x, means, label=name, **sty)
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("--", "\u2013") for l in labels])
    ax.set_xlabel("Train interactions per reviewer key")
    ax.set_ylabel("Recall@10")
    ax.grid(axis="y", alpha=0.35)
    if with_ci:
        ax.set_ylim(0, 0.24)
        ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.24), columnspacing=1.2, handlelength=2.2)
    else:
        ax.set_ylim(0, 0.22)
        ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    ps.save_fig(fig, IMG_DIR / "AdaptiveColdStart.png")
    plt.close(fig)


def fig_pipeline() -> None:
    steps = [
        "Crawl\n(Booking, Traveloka, Ivivu)",
        "Entity\nresolution",
        "Quality\ncontrol",
        "Anonymize\n(HMAC)",
        "Release +\nbenchmark",
    ]
    fig, ax = plt.subplots(figsize=(ps.PAGE_WIDTH, 1.35))
    ax.set_xlim(0, len(steps))
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, text in enumerate(steps):
        box = FancyBboxPatch((i + 0.05, 0.22), 0.86, 0.56,
                             boxstyle="round,pad=0.02,rounding_size=0.04",
                             linewidth=0.9, edgecolor=ps.VIH_BLUE, facecolor=ps.VIH_LIGHT)
        ax.add_patch(box)
        ax.text(i + 0.48, 0.50, text, ha="center", va="center", fontsize=7)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((i + 0.92, 0.50), (i + 1.03, 0.50),
                         arrowstyle="-|>", mutation_scale=10, color=ps.VIH_GRAY,
                         linewidth=1.0))
    ps.save_fig(fig, IMG_DIR / "collect_preprocess.png")
    plt.close(fig)


def run() -> None:
    ps.apply_acl_style()
    inter, hotels = _load()
    fig_hotels_per_location(hotels)
    fig_rating_distribution(inter)
    fig_ratings_per_hotel(inter)
    fig_ratings_per_user(inter)
    fig_review_counts(inter)
    fig_history_buckets_ci()
    fig_pipeline()
    print("Figures written to", IMG_DIR)


if __name__ == "__main__":
    run()
