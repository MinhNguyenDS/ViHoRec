"""Repeated runs of the headline sequential models.

SASRec and SSEPT are retrained with five seeds on the public freeze and on the
strict reviewer-key pool (``strict_identity_benchmark.py``). Every run uses the
same protocol as the reported row: train.csv only, epoch chosen on val.csv,
test scored once, full catalogue, training items masked. Seed 42 is the
reported single run, so its row must reproduce the published number.

Run:  python seed_repeats.py
Outputs: release/benchmark/seed_repeats.{csv,md}, reports/seed_repeats.json
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config as C
import eval_stats as es
import run_baselines as rb
import run_recommenders_sota as rrs

SEEDS = (42, 43, 44, 45, 46)
POOLS = {"freeze": C.OUT_RELEASE / "benchmark",
         "strict": C.OUT_RELEASE / "benchmark" / "strict_identity"}


def _load(pool_dir):
    tr = pd.read_csv(pool_dir / "train.csv")
    va = pd.read_csv(pool_dir / "val.csv")
    te = pd.read_csv(pool_dir / "test.csv")
    n_users = len(pd.read_csv(pool_dir / "user_map.csv"))
    n_items = len(pd.read_csv(pool_dir / "item_map.csv"))
    return tr, va, te, n_users, n_items


def run() -> pd.DataFrame:
    rows = []
    for pool, pdir in POOLS.items():
        if not (pdir / "train.csv").exists():
            print(f"skip {pool}: run strict_identity_benchmark.py first")
            continue
        tr, va, te, n_users, n_items = _load(pdir)
        mat = rb.build_matrix(tr, n_users, n_items)
        val_items = dict(zip(va.userID, va.itemID))
        test_items = dict(zip(te.userID, te.itemID))
        seqs = rrs._user_sequences(tr, n_users)
        knn_rec = es.user_metric_vectors(rb.score_userknn(mat), mat, test_items)[0]
        for kind, name in (("sasrec", "SASRec"), ("ssept", "SSEPT")):
            for seed in SEEDS:
                scores, meta = rrs.train_sasrec_family(
                    kind, seqs, n_users, n_items, mat, val_items, smoke=False, seed=seed)
                rec, ndcg, mrr, _ = es.user_metric_vectors(scores, mat, test_items)
                vs = es.wilcoxon_paired(rec, knn_rec)
                rows.append({"pool": pool, "model": name, "seed": seed,
                             "Recall@10": round(float(rec.mean()), 4),
                             "NDCG@10": round(float(ndcg.mean()), 4),
                             "MRR": round(float(mrr.mean()), 4),
                             "best_epoch": meta["best_epoch"],
                             "val_Recall@10": round(meta["val_Recall@10"], 4),
                             "p_vs_UserKNN": vs["p"],
                             "UserKNN_Recall@10": round(float(knn_rec.mean()), 4)})
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    out = C.OUT_RELEASE / "benchmark"
    df.to_csv(out / "seed_repeats.csv", index=False)
    agg = (df.groupby(["pool", "model"])
             .agg(R10_mean=("Recall@10", "mean"), R10_sd=("Recall@10", "std"),
                  R10_min=("Recall@10", "min"), R10_max=("Recall@10", "max"),
                  N10_mean=("NDCG@10", "mean"), N10_sd=("NDCG@10", "std"),
                  p_max=("p_vs_UserKNN", "max"), UserKNN=("UserKNN_Recall@10", "first"),
                  runs=("seed", "count"))
             .round(4).reset_index())
    (C.OUT_REPORTS / "seed_repeats.json").write_text(json.dumps(
        {"seeds": list(SEEDS), "runs": rows, "summary": agg.to_dict("records")},
        indent=2), encoding="utf-8")
    lines = ["# Seed repeats for SASRec and SSEPT", "",
             f"Seeds {list(SEEDS)}; sample standard deviation over runs. "
             "p_max is the largest per-seed Wilcoxon p vs UserKNN.", "",
             "| Pool | Model | Runs | R@10 mean ± sd | Range | N@10 mean ± sd | UserKNN R@10 | max p |",
             "|---|---|---:|---|---|---|---:|---:|"]
    for r in agg.to_dict("records"):
        lines.append(f"| {r['pool']} | {r['model']} | {r['runs']} | {r['R10_mean']:.4f} ± {r['R10_sd']:.4f} | "
                     f"[{r['R10_min']:.4f}, {r['R10_max']:.4f}] | {r['N10_mean']:.4f} ± {r['N10_sd']:.4f} | "
                     f"{r['UserKNN']:.4f} | {r['p_max']} |")
    (out / "seed_repeats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return df


if __name__ == "__main__":
    run()
