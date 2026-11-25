"""Benchmark under a stricter reviewer-key definition.

The public freeze keeps every display-name key with at least four
interactions (798 keys). Reviewer keys are HMACs of display names, so a key can
merge several travellers. This script rebuilds the benchmark on the strictest
pool reported in ``user_identity_audit.py``:

    * the display name has at least two whitespace-separated tokens, and
    * the key has no same-day multi-city event (a provable collision),

then applies the *same* split rule as ``make_benchmark_split.py`` (min-k = 4,
last = test, second-last = validation, same-day ties by hotel id) and scores
the models with the same masking and metrics as the freeze.

Two readings are reported:

``retrained``  models fit on the strict pool alone (its own train matrix and
               catalogue). This is the benchmark under the stricter definition.
``subset``     the freeze models, evaluated only on the strict keys. The filter
               drops whole keys, so every strict key is also a freeze key with
               an identical history and holdout; only the evaluated population
               changes. Comparing the two separates "who is evaluated" from
               "what the models were trained on".

The filter is a sensitivity analysis. Common names that never produce a
same-day multi-city event remain unverifiable, so the strict pool does not
recover persons.

Inputs: release/interactions.csv, release/hotels.csv, and the private
name -> key map (reports/_private_mapping.csv) used only to count tokens.
Outputs: release/benchmark/strict_identity/ (split files + results) and
reports/strict_identity.json. The list of kept keys is opaque HMACs only.

Run:  python strict_identity_benchmark.py
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

import config as C
import ease_baseline as ease
import eval_stats as es
import make_benchmark_split as mbs
import run_baselines as rb
from textnorm import is_placeholder_name

FREEZE = C.OUT_RELEASE / "benchmark"
OUT = FREEZE / "strict_identity"
EXPECTED = {"n_interactions": 10_155, "n_keys": 5_763, "eligible": 481}


def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"\s+", str(name).strip()) if t]


def strict_keys(inter: pd.DataFrame, hotels: pd.DataFrame) -> tuple[set, dict]:
    """Keys whose display name has >= 2 tokens and no same-day multi-city event."""
    mapping = pd.read_csv(C.OUT_REPORTS / "_private_mapping.csv")
    name_of = dict(zip(mapping.user_id, mapping.CustomerName.astype(str)))
    city = dict(zip(hotels.hotel_id, hotels.location))
    df = inter.assign(city=inter.hotel_id.map(city))
    day_cities = df.groupby(["user_id", "date"])["city"].nunique()
    colliding = {u for (u, _), n in day_cities.items() if n > 1}
    keys = set(df.user_id.unique())
    multi = {u for u in keys
             if not is_placeholder_name(name_of.get(u, ""))
             and len(_tokens(name_of.get(u, ""))) >= 2}
    stats = {
        "keys_total": len(keys),
        "keys_with_same_day_multi_city": len(colliding),
        "keys_two_or_more_tokens": len(multi),
    }
    return multi - colliding, stats


def _ease_val(mat, val_items):
    lam = ease.select_ease_lambda(mat, val_items)
    return lam, ease.score_ease(mat, lam)


def score_closed_form(tr, n_users, n_items, val_items):
    mat = rb.build_matrix(tr, n_users, n_items)
    lam, ease_scores = _ease_val(mat, val_items)
    bank = {
        "MostPop": rb.score_mostpop(mat, n_users),
        "ItemKNN-cosine": rb.score_itemknn(mat),
        "UserKNN-cosine": rb.score_userknn(mat),
        f"EASE (lam={lam:g})": ease_scores,
    }
    bpr = [rb.train_bpr(tr, n_users, n_items, seed=s) for s in rb.BPR_SEEDS]
    return mat, bank, bpr


def score_sequential(tr, n_users, n_items, mat, val_items):
    import run_recommenders_sota as rrs

    seqs = rrs._user_sequences(tr, n_users)
    out, meta = {}, {}
    for kind, name in (("sasrec", "SASRec"), ("ssept", "SSEPT")):
        scores, info = rrs.train_sasrec_family(
            kind, seqs, n_users, n_items, mat, val_items, smoke=False)
        out[name], meta[name] = scores, info
    return out, meta


def summarize(per_user: dict, ref: str = "UserKNN-cosine") -> list[dict]:
    rows = []
    ref_rec = per_user[ref][0]
    for name, (rec, ndcg, mrr) in per_user.items():
        r_ci, n_ci = es.bootstrap_ci(rec), es.bootstrap_ci(ndcg)
        vs = es.wilcoxon_paired(rec, ref_rec) if name != ref else {"p": None, "mean_diff": 0.0,
                                                                   "n_nonzero": 0}
        rows.append({
            "Method": name, "n_keys": int(len(rec)),
            "Recall@10": r_ci["mean"], "Recall@10_ci_lo": r_ci["ci_lo"],
            "Recall@10_ci_hi": r_ci["ci_hi"],
            "NDCG@10": n_ci["mean"], "NDCG@10_ci_lo": n_ci["ci_lo"],
            "NDCG@10_ci_hi": n_ci["ci_hi"],
            "MRR": round(float(np.mean(mrr)), 4) if mrr is not None else None,
            "p_vs_UserKNN_R@10": vs["p"], "sig_vs_UserKNN": es.stars(vs["p"]),
            "wilcoxon_n_nonzero": vs["n_nonzero"], "mean_diff_vs_UserKNN": vs["mean_diff"],
        })
    return rows


def _pool_stats(df, train, val, test, user_map, item_map) -> dict:
    hist = df.groupby("userID").size()
    th = train.groupby("userID").size()
    return {
        "eligible_keys": len(user_map), "items": len(item_map),
        "interactions": int(len(df)), "n_train": int(len(train)),
        "n_val": int(len(val)), "n_test": int(len(test)),
        "history_mean": round(float(hist.mean()), 2),
        "history_median": float(hist.median()),
        "train_history_mean": round(float(th.mean()), 2),
        "train_history_median": float(th.median()),
        "train_history_min": int(th.min()), "train_history_max": int(th.max()),
        "keys_with_train_history_2": int((th == 2).sum()),
        "sparsity_pct": round(100 * (1 - len(df) / (len(user_map) * len(item_map))), 2),
    }


def run() -> dict:
    inter = pd.read_csv(C.OUT_RELEASE / "interactions.csv")
    hotels = pd.read_csv(C.OUT_RELEASE / "hotels.csv")
    keep, filt = strict_keys(inter, hotels)
    pool = inter[inter.user_id.isin(keep)].copy()
    counts = pool.groupby("user_id").size()
    corpus = {
        "n_interactions": int(len(pool)), "n_keys": int(len(counts)),
        "mean_history": round(float(counts.mean()), 2),
        "eligible": int((counts >= mbs.MIN_INTERACTIONS).sum()),
    }
    for k, v in EXPECTED.items():
        if corpus[k] != v:
            print(f"WARNING: {k}={corpus[k]} differs from the audit value {v}")

    df, train, val, test, user_map, item_map = mbs.temporal_split(pool)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fold in (("train", train), ("val", val), ("test", test)):
        fold[mbs.COLS].to_csv(OUT / f"{name}.csv", index=False)
    pd.Series(user_map).rename_axis("user_id").reset_index(name="userID").to_csv(
        OUT / "user_map.csv", index=False)
    pd.Series(item_map).rename_axis("hotel_id").reset_index(name="itemID").to_csv(
        OUT / "item_map.csv", index=False)
    strict_stats = _pool_stats(df, train, val, test, user_map, item_map)

    # Freeze statistics for the side-by-side table.
    f_df, f_tr, f_va, f_te, f_um, f_im = mbs.temporal_split(inter)
    freeze_stats = _pool_stats(f_df, f_tr, f_va, f_te, f_um, f_im)

    # ---------------- retrained on the strict pool ----------------
    n_users, n_items = len(user_map), len(item_map)
    val_items = dict(zip(val.userID, val.itemID))
    test_items = dict(zip(test.userID, test.itemID))
    mat, bank, bpr = score_closed_form(train, n_users, n_items, val_items)
    seq, seq_meta = score_sequential(train, n_users, n_items, mat, val_items)
    bank.update(seq)
    per_user = {}
    for name, scores in bank.items():
        rec, ndcg, mrr, _ = es.user_metric_vectors(scores, mat, test_items)
        per_user[name] = (rec, ndcg, mrr)
    vecs = [es.user_metric_vectors(s, mat, test_items) for s in bpr]
    per_user["BPR-MF"] = tuple(np.mean([v[i] for v in vecs], axis=0) for i in range(3))
    retrained = summarize(per_user)

    # ---------------- freeze models on the strict keys ----------------
    fmap = pd.read_csv(FREEZE / "user_map.csv")
    strict_freeze_ids = set(fmap[fmap.user_id.isin(user_map)].userID)
    pu = pd.read_csv(FREEZE / "per_user_metrics.csv")
    rs = pd.read_csv(FREEZE / "recommenders_sota_per_user.csv")
    both = pu.merge(rs, on="userID")
    mask = both.userID.isin(strict_freeze_ids).to_numpy()
    sub = {}
    for name in ("MostPop", "ItemKNN-cosine", "UserKNN-cosine", "BPR-MF",
                 "EASE (lam=1000)", "AdaptiveHybrid", "SASRec", "SSEPT"):
        if f"{name}_R@10" in both.columns:
            sub[name] = (both[f"{name}_R@10"].to_numpy()[mask],
                         both[f"{name}_N@10"].to_numpy()[mask], None)
    subset = summarize(sub)
    # Same models on the complementary 317 keys, for context.
    rest = {n: (both[f"{n}_R@10"].to_numpy()[~mask], both[f"{n}_N@10"].to_numpy()[~mask], None)
            for n in sub}
    complement = summarize(rest)

    # Paired check that the shared keys really share histories and holdouts.
    f_test = f_te.merge(fmap, on="userID", suffixes=("", "_m"))
    s_test = test.assign(user_id=test.userID.map({v: k for k, v in user_map.items()}))
    same = f_test.merge(s_test, on="user_id", suffixes=("_f", "_s"))
    identical_holdout = bool(
        (same.hotel_id_f == same.hotel_id_s).all() and len(same) == len(user_map))

    report = {
        "definition": ">= 2 whitespace tokens in the display name, no same-day "
                      "multi-city event; then the canonical min-k=4 temporal "
                      "leave-one-out split",
        "filter_counts": filt, "strict_corpus": corpus,
        "freeze": freeze_stats, "strict": strict_stats,
        "strict_keys_are_freeze_keys_with_same_holdout": identical_holdout,
        "retrained": retrained, "freeze_models_on_strict_keys": subset,
        "freeze_models_on_other_keys": complement,
        "sequential_meta": seq_meta, "seed": C.RANDOM_SEED,
    }
    (C.OUT_REPORTS / "strict_identity.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "split_config.json").write_text(json.dumps(
        {"protocol": "temporal leave-one-out, three-way; strict reviewer-key pool",
         "definition": report["definition"], **strict_stats,
         "seed": C.RANDOM_SEED}, indent=2), encoding="utf-8")
    pd.DataFrame(retrained).to_csv(OUT / "results_retrained.csv", index=False)
    pd.DataFrame(subset).to_csv(OUT / "results_freeze_models_on_strict_keys.csv", index=False)
    _markdown(report)
    print(json.dumps({k: report[k] for k in ("filter_counts", "strict_corpus", "freeze",
                                              "strict", "strict_keys_are_freeze_keys_with_same_holdout")},
                     indent=2))
    for title, rows in (("retrained", retrained), ("freeze models on strict keys", subset),
                        ("freeze models on other keys", complement)):
        print(f"\n== {title}")
        print(pd.DataFrame(rows)[["Method", "n_keys", "Recall@10", "Recall@10_ci_lo",
                                  "Recall@10_ci_hi", "NDCG@10", "p_vs_UserKNN_R@10"]].to_string(index=False))
    return report


def _markdown(rep: dict) -> None:
    f, s = rep["freeze"], rep["strict"]
    lines = [
        "# Strict reviewer-key benchmark",
        "",
        f"Definition: {rep['definition']}.",
        "",
        "| Pool | Eligible keys | Hotels | Interactions | Mean / median history | Train-length-2 keys |",
        "|---|---:|---:|---:|---|---:|",
        f"| Public freeze | {f['eligible_keys']} | {f['items']} | {f['interactions']:,} | "
        f"{f['history_mean']} / {f['history_median']:g} | {f['keys_with_train_history_2']} |",
        f"| Strict pool | {s['eligible_keys']} | {s['items']} | {s['interactions']:,} | "
        f"{s['history_mean']} / {s['history_median']:g} | {s['keys_with_train_history_2']} |",
        "",
    ]
    for title, rows in (("Retrained on the strict pool", rep["retrained"]),
                        ("Freeze models, strict keys only", rep["freeze_models_on_strict_keys"])):
        lines += [f"## {title}", "", "| Method | Keys | R@10 | 95% CI | N@10 | p vs UserKNN |",
                  "|---|---:|---:|---|---:|---|"]
        for r in rows:
            p = r["p_vs_UserKNN_R@10"]
            lines.append(
                f"| {r['Method']} | {r['n_keys']} | {r['Recall@10']:.4f} | "
                f"[{r['Recall@10_ci_lo']:.4f}, {r['Recall@10_ci_hi']:.4f}] | {r['NDCG@10']:.4f} | "
                f"{'—' if p is None else f'{p:.4f}{r['sig_vs_UserKNN']}'} |")
        lines.append("")
    (OUT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run()
