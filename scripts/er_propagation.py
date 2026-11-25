"""How far do the resolver's known errors move the benchmark?

Against the two-human adjudicated gold, the city- and type-aware
resolver has zero false merges and one missed duplicate (false split):

    P0362  H0065 "Khách sạn TTC - Ngọc Lan Đà Lạt"
           H0092 "Khách sạn TTC – Đà Lạt"

Annotator A and the earlier panel also marked P0122 as a duplicate; the
adjudicator ruled it two different resorts:

    P0122  H0527 "Khu nghỉ dưỡng Hải Dương Intourco Vũng Tàu"
           H0539 "Khu nghỉ dưỡng Intourco  Vũng Tàu"

The default run merges the confirmed miss only; ``--sensitivity`` merges both
pairs, an upper bound on the effect. This script merges each pair into one hotel id, rebuilds the three-way split
with the canonical rule, and rescores the closed-form baselines and SASRec.
Because the merge relabels hotels but never adds or removes reviewer keys, the
evaluated keys are the same 798 as the freeze, and a paired per-key test
between the original and the corrected benchmark is valid.

Run:  python er_propagation.py [--sensitivity]
Outputs: reports/er_propagation[_sensitivity].json,
         release/benchmark/er_propagation[_sensitivity].md
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import config as C
import ease_baseline as ease
import eval_stats as es
import make_benchmark_split as mbs
import run_baselines as rb

FREEZE = C.OUT_RELEASE / "benchmark"
MERGES_CONFIRMED = {"H0092": "H0065"}  # keep the lower id
MERGES_SENSITIVITY = {"H0539": "H0527", "H0092": "H0065"}


def score_bank(train, val, test, n_users, n_items, with_sasrec=True):
    mat = rb.build_matrix(train, n_users, n_items)
    val_items = dict(zip(val.userID, val.itemID))
    test_items = dict(zip(test.userID, test.itemID))
    lam = ease.select_ease_lambda(mat, val_items)
    bank = {
        "MostPop": rb.score_mostpop(mat, n_users),
        "ItemKNN-cosine": rb.score_itemknn(mat),
        "UserKNN-cosine": rb.score_userknn(mat),
        "EASE": ease.score_ease(mat, lam),
    }
    if with_sasrec:
        import run_recommenders_sota as rrs

        seqs = rrs._user_sequences(train, n_users)
        bank["SASRec"], _ = rrs.train_sasrec_family(
            "sasrec", seqs, n_users, n_items, mat, val_items, smoke=False)
    out = {}
    for name, s in bank.items():
        rec, ndcg, mrr, users = es.user_metric_vectors(s, mat, test_items)
        out[name] = (rec, ndcg, mrr, users)
    bpr = [es.user_metric_vectors(rb.train_bpr(train, n_users, n_items, seed=s), mat, test_items)
           for s in rb.BPR_SEEDS]
    out["BPR-MF"] = tuple(np.mean([b[i] for b in bpr], axis=0) for i in range(3)) + (bpr[0][3],)
    return out, {"ease_lambda": lam}


def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return a.reset_index(drop=True).equals(b.reset_index(drop=True))


def run(MERGES: dict, tag: str) -> dict:
    inter = pd.read_csv(C.OUT_RELEASE / "interactions.csv")
    affected = inter[inter.hotel_id.isin(list(MERGES) + list(MERGES.values()))]
    merged = inter.assign(hotel_id=inter.hotel_id.replace(MERGES))
    exact_dups = int(merged.duplicated(["user_id", "hotel_id", "date", "rating"]).sum())
    merged = merged.drop_duplicates(["user_id", "hotel_id", "date", "rating"])

    base = mbs.temporal_split(inter)
    corr = mbs.temporal_split(merged)
    _, tr0, va0, te0, um0, im0 = base
    _, tr1, va1, te1, um1, im1 = corr
    assert um0 == um1, "reviewer keys changed; the paired comparison would be invalid"

    # Which evaluated keys see a different sequence after the merge?
    inv0 = {v: k for k, v in im0.items()}
    inv1 = {v: k for k, v in im1.items()}
    seq0 = pd.concat([tr0, va0, te0]).assign(h=lambda d: d.itemID.map(inv0).replace(MERGES))
    seq1 = pd.concat([tr1, va1, te1]).assign(h=lambda d: d.itemID.map(inv1))
    s0 = seq0.sort_values(["userID", "timestamp", "itemID"]).groupby("userID").h.apply(tuple)
    s1 = seq1.sort_values(["userID", "timestamp", "itemID"]).groupby("userID").h.apply(tuple)
    keys_touching = int(seq0.groupby("userID").h.apply(
        lambda h: bool(set(h) & set(MERGES.values()))).sum())
    order_changed = int((s0 != s1).sum())
    t0 = te0.assign(h=te0.itemID.map(inv0).replace(MERGES)).set_index("userID").h
    t1 = te1.assign(h=te1.itemID.map(inv1)).set_index("userID").h
    test_changed = int((t0 != t1).sum())

    identical = im0 == im1 and _same(tr0, tr1) and _same(va0, va1) and _same(te0, te1)
    if identical:
        # Same train/val/test/catalogue: every model, seeded ones included, gets
        # byte-identical inputs, so no score can change. Nothing to retrain.
        res0, meta0 = {}, {"ease_lambda": None}
        res1, meta1 = res0, meta0
    else:
        res0, meta0 = score_bank(tr0, va0, te0, len(um0), len(im0))
        res1, meta1 = score_bank(tr1, va1, te1, len(um1), len(im1))
    rows = []
    for name in res0:
        r0, n0 = res0[name][0], res0[name][1]
        r1, n1 = res1[name][0], res1[name][1]
        vs = es.wilcoxon_paired(r1, r0)
        rows.append({
            "Method": name,
            "R@10_freeze": round(float(r0.mean()), 4), "R@10_corrected": round(float(r1.mean()), 4),
            "delta_R@10": round(float(r1.mean() - r0.mean()), 4),
            "N@10_freeze": round(float(n0.mean()), 4), "N@10_corrected": round(float(n1.mean()), 4),
            "keys_changed": int((r0 != r1).sum()),
            "p_paired": vs["p"], "n_nonzero": vs["n_nonzero"],
        })
    report = {
        "merges": MERGES,
        "interactions_on_affected_hotels": int(len(affected)),
        "exact_duplicates_created_and_dropped": exact_dups,
        "catalogue": {"freeze": len(im0), "corrected": len(im1)},
        "evaluated_keys": len(um0),
        "keys_with_an_affected_hotel": keys_touching,
        "keys_whose_ordered_sequence_changed": order_changed,
        "keys_whose_test_hotel_changed": test_changed,
        "benchmark_identical": identical,
        "ease_lambda": {"freeze": meta0["ease_lambda"], "corrected": meta1["ease_lambda"]},
        "results": rows,
        "note": "p_paired is the two-sided Wilcoxon (ties dropped) on per-key Recall@10, "
                "corrected vs freeze; None when fewer than 10 keys change.",
    }
    (C.OUT_REPORTS / f"er_propagation{tag}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    title = ("Sensitivity: merging both pairs annotator A marked as duplicates" if tag
             else "Propagation of the confirmed resolver miss")
    lines = [f"# {title}", "",
             f"Merged: {MERGES}; {len(affected)} interactions on affected hotels. "
             f"Catalogue {len(im0)} -> {len(im1)}; "
             f"{len(um0)} evaluated keys (unchanged); {keys_touching} keys touch an affected hotel; "
             f"{test_changed} test hotels change id.", ""]
    if identical:
        lines += ["The rebuilt train/validation/test files and catalogue are identical to the "
                  "freeze: every affected interaction belongs to a key with fewer than four "
                  "interactions, so no model input and no reported number changes.", ""]
    if rows:
        lines += ["| Method | R@10 freeze | R@10 corrected | Δ | Keys changed | p (paired) |",
                  "|---|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {r['Method']} | {r['R@10_freeze']:.4f} | {r['R@10_corrected']:.4f} | "
                     f"{r['delta_R@10']:+.4f} | {r['keys_changed']} | "
                     f"{'—' if r['p_paired'] is None else r['p_paired']} |")
    (FREEZE / f"er_propagation{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2, ensure_ascii=False))
    print(pd.DataFrame(rows).to_string(index=False))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensitivity", action="store_true",
                    help="merge both pairs annotator A marked (P0122 and P0362)")
    if ap.parse_args().sensitivity:
        run(MERGES_SENSITIVITY, "_sensitivity")
    else:
        run(MERGES_CONFIRMED, "")
