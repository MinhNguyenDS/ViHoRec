"""Per-bucket paired tests for Adaptive Hybrid.

For each train-history bucket (2, 3-4, 5-10, 11+):

* the per-key Recall@10 difference (model minus UserKNN);
* a paired percentile bootstrap 95% CI of that difference (keys resampled
  within the bucket, 10,000 draws, seed 42);
* a two-sided Wilcoxon signed-rank test on the paired per-key values, ties
  dropped, as in the global test;
* the exact two-sided sign test. Per-key Recall@10 is 0 or 1, so every
  non-zero difference is +1 or -1; with ties dropped the Wilcoxon statistic
  is then a function of the sign counts, and the exact binomial form is the
  small-sample version of the same test;
* Holm-adjusted p-values across the four buckets, within each comparison
  family.

Primary family: Adaptive Hybrid vs UserKNN. Context family: SASRec vs UserKNN
(train-only protocol). Nothing is tuned here; all scores come from the frozen
per-key files.

Run:  python bucket_tests.py
Outputs: release/benchmark/bucket_tests.{csv,md}, reports/bucket_tests.json
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats

import config as C

OUT = C.OUT_RELEASE / "benchmark"
BUCKETS = (("2", 2, 2), ("3-4", 3, 4), ("5-10", 5, 10), ("11+", 11, 10**9))
N_BOOT, SEED = 10_000, 42
FAMILIES = {
    "AdaptiveHybrid vs UserKNN": ("AdaptiveHybrid_R@10", "UserKNN-cosine_R@10"),
    "SASRec vs UserKNN": ("SASRec_R@10", "UserKNN-cosine_R@10"),
}


def holm(pvals: list[float | None]) -> list[float | None]:
    idx = [i for i, p in enumerate(pvals) if p is not None]
    m = len(idx)
    order = sorted(idx, key=lambda i: pvals[i])
    adj = [None] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def paired_boot(diff: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a - b
    nz = diff[diff != 0]
    n_pos, n_neg = int((nz > 0).sum()), int((nz < 0).sum())
    if len(nz) > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        p_w = float(w.pvalue)
        p_s = float(stats.binomtest(n_pos, n_pos + n_neg, 0.5).pvalue)
    else:
        p_w = p_s = None
    lo, hi = paired_boot(diff)
    return {
        "n_keys": int(len(diff)), "mean_model": round(float(a.mean()), 4),
        "mean_ref": round(float(b.mean()), 4), "diff": round(float(diff.mean()), 4),
        "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
        "n_model_only_hits": n_pos, "n_ref_only_hits": n_neg,
        "p_wilcoxon": None if p_w is None else round(p_w, 4),
        "p_sign_exact": None if p_s is None else round(p_s, 4),
    }


def run() -> pd.DataFrame:
    pu = pd.read_csv(OUT / "per_user_metrics.csv")
    rs = pd.read_csv(OUT / "recommenders_sota_per_user.csv")
    df = pu.merge(rs, on="userID")
    hist = pd.read_csv(OUT / "train.csv").groupby("userID").size().rename("n_train")
    df = df.merge(hist, left_on="userID", right_index=True)

    rows = []
    for fam, (mcol, rcol) in FAMILIES.items():
        fam_rows = []
        for label, lo, hi in BUCKETS:
            sel = df[(df.n_train >= lo) & (df.n_train <= hi)]
            fam_rows.append({"comparison": fam, "bucket": label,
                             **compare(sel[mcol].to_numpy(float), sel[rcol].to_numpy(float))})
        for r, adj in zip(fam_rows, holm([r["p_wilcoxon"] for r in fam_rows])):
            r["p_wilcoxon_holm"] = None if adj is None else round(adj, 4)
        for r, adj in zip(fam_rows, holm([r["p_sign_exact"] for r in fam_rows])):
            r["p_sign_exact_holm"] = None if adj is None else round(adj, 4)
        rows += fam_rows
        glob = compare(df[mcol].to_numpy(float), df[rcol].to_numpy(float))
        rows.append({"comparison": fam, "bucket": "all", **glob,
                     "p_wilcoxon_holm": None, "p_sign_exact_holm": None})

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bucket_tests.csv", index=False)
    (C.OUT_REPORTS / "bucket_tests.json").write_text(
        json.dumps({"n_boot": N_BOOT, "seed": SEED, "rows": rows}, indent=2), encoding="utf-8")
    lines = [
        "# Per-bucket paired tests",
        "",
        "Difference = model minus UserKNN in per-key Recall@10. 95% CI: paired "
        "percentile bootstrap within the bucket. p: two-sided Wilcoxon (ties "
        "dropped) and exact sign test; Holm across the four buckets.",
        "",
        "| Comparison | Bucket | Keys | Model | UserKNN | Diff | 95% CI | +/- | p (W) | p Holm (W) | p (sign) | p Holm (sign) |",
        "|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    f = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"
    for r in rows:
        lines.append(
            f"| {r['comparison']} | {r['bucket']} | {r['n_keys']} | {r['mean_model']:.4f} | "
            f"{r['mean_ref']:.4f} | {r['diff']:+.4f} | [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | "
            f"{r['n_model_only_hits']}/{r['n_ref_only_hits']} | {f(r['p_wilcoxon'])} | "
            f"{f(r['p_wilcoxon_holm'])} | {f(r['p_sign_exact'])} | {f(r['p_sign_exact_holm'])} |")
    (OUT / "bucket_tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    run()
