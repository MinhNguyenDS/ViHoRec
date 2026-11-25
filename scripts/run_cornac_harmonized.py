"""TIGER / LETTER / RPG under the single train-only protocol.

Why this script exists
----------------------
``run_cornac_sota.py`` scored the three generative models with Cornac
``NextItemEvaluation``. That differs from the protocol used by every other row
of the benchmark in two ways:

1. **Test-time history.** Test sessions were the full sequence, so the
   validation interaction sat in the test prefix (Cornac leave-last-out).
2. **Candidate set.** Cornac ``ranking_eval`` ranks every known item and does
   not mask items the reviewer key already has in training, and TIGER / LETTER
   beam scoring only gives a real score to the ``n_beams`` decoded items.

The closed-form baselines, SASRec, SSEPT and GRU4Rec use train-only history,
the full 535-hotel catalogue, and mask training items. This script keeps
training identical to ``run_cornac_sota.py`` (same splits, same configs, seed
42, checkpoint chosen on ``val.csv``) and then scores ``test.csv`` once per
configuration from the *same* fitted model:

    legacy      Cornac ranking_eval, LLOO prefix (train + val), library-default
                scoring, no seen-item mask        -> reproduces the old rows
    lloo_exact  exact full-catalogue scores, prefix train + val,
                train and val items masked        -> isolates the scorer change
    train_only  exact full-catalogue scores, prefix = train only,
                train items masked                -> THE comparable protocol

Only ``train_only`` enters the comparable table. The other two document how
far the published numbers depended on the protocol.

Run (conda env ViHoRec; one process per model is fine)::

    python -u run_cornac_harmonized.py --models rpg --threads 4
    python -u run_cornac_harmonized.py --models tiger --threads 6
    python -u run_cornac_harmonized.py --models letter --threads 6
    python -u run_cornac_harmonized.py --combine
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd

import config as C
import eval_stats as es
import run_baselines as rb
import run_cornac_sota as rcs

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

OUT = C.OUT_RELEASE / "benchmark"
PART_DIR = C.OUT_REPORTS / "cornac_harmonized"
NAME_MAP = {"tiger": "TIGER", "letter": "LETTER", "rpg": "RPG"}
CONFIGS = ("legacy", "lloo_exact", "train_only")


def _full_scores(model, user_idx, history_mapped, inv_iid, n_items, scoring):
    """Model scores mapped onto the 535-item benchmark catalogue.

    Items the model cannot score (never seen by its tokenizer) get ``-inf`` but
    remain in the candidate set, so a target the model cannot produce is a miss
    rather than being dropped from evaluation.
    """
    orig = getattr(model, "scoring", None)
    if scoring is not None and orig is not None:
        model.scoring = scoring
    try:
        raw = np.asarray(model.score(user_idx, history_items=list(history_mapped)),
                         dtype=np.float64)
    finally:
        if orig is not None:
            model.scoring = orig
    full = np.full(n_items, -np.inf, dtype=np.float64)
    for idx, val in enumerate(raw):
        iid = inv_iid.get(idx)
        if iid is not None and 0 <= iid < n_items:
            full[iid] = val
    return full


def harmonized_scores(model, eval_method, tr, va, te, n_users, n_items, with_val):
    """Score matrix (n_users x n_items) with exact scoring and the given prefix."""
    uid_map = eval_method.global_uid_map
    iid_map = eval_method.global_iid_map
    inv_iid = {int(idx): int(raw) for raw, idx in iid_map.items()}
    val_by = dict(zip(va.userID, va.itemID))
    scores = np.full((n_users, n_items), -np.inf, dtype=np.float64)
    for uid, grp in tr.groupby("userID", sort=True):
        ordered = grp.sort_values(["timestamp", "itemID"], kind="mergesort")
        hist = [int(i) for i in ordered.itemID]
        if with_val and uid in val_by:
            hist.append(int(val_by[uid]))
        mapped = [iid_map[str(i)] for i in hist if str(i) in iid_map]
        uidx = uid_map.get(str(int(uid)))
        if uidx is None or not mapped:
            continue
        scores[int(uid)] = _full_scores(model, uidx, mapped, inv_iid, n_items, "exact")
    return scores


def _summary(rec, ndcg, mrr, ref_rec):
    r_ci, n_ci = es.bootstrap_ci(rec), es.bootstrap_ci(ndcg)
    vs = es.wilcoxon_paired(rec, ref_rec)
    return {
        "Recall@10": r_ci["mean"], "Recall@10_ci_lo": r_ci["ci_lo"],
        "Recall@10_ci_hi": r_ci["ci_hi"],
        "NDCG@10": n_ci["mean"], "NDCG@10_ci_lo": n_ci["ci_lo"],
        "NDCG@10_ci_hi": n_ci["ci_hi"],
        "MRR": round(float(np.mean(mrr)), 4) if mrr is not None else None,
        "p_vs_UserKNN_R@10": vs["p"], "sig_vs_UserKNN": es.stars(vs["p"]),
        "wilcoxon_n_nonzero": vs["n_nonzero"], "mean_diff_vs_UserKNN": vs["mean_diff"],
    }


def run_model(key: str, threads: int, smoke: bool) -> None:
    import torch

    torch.set_num_threads(threads)
    name = NAME_MAP[key]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va, n_users, n_items = rb.load("val")
    _, te, _, _ = rb.load("test")
    mat = rb.build_matrix(tr, n_users, n_items)
    test_items = dict(zip(te.userID, te.itemID))
    ref = pd.read_csv(OUT / "per_user_metrics.csv")
    ref_users = ref["userID"].to_numpy(dtype=int)
    ref_rec = ref["UserKNN-cosine_R@10"].to_numpy(dtype=np.float64)

    texts, n_meta = rcs.item_texts(n_items)
    features = rcs.encode_items(texts, device)
    item_ids = [str(i) for i in range(n_items)]
    cf_emb = rcs.cf_item_embeddings(n_users, n_items)
    eval_method, cornac, n_seq = rcs.build_eval_method(features, item_ids, verbose=True)
    factory = rcs.instantiate_models(
        [key], device, features.shape[1], cf_emb, item_ids, smoke,
        getattr(eval_method, "total_items", n_items),
    )[name]

    model = factory()
    t0 = time.time()
    exp = cornac.Experiment(eval_method=eval_method, models=[model],
                            metrics=rcs._metrics(), user_based=True, verbose=True)
    exp.run()
    wall = time.time() - t0
    legacy = exp.result[0]
    legacy_row = rcs._metric_row(legacy)
    leg_r10 = rcs._user_r10(legacy, eval_method.global_uid_map, n_users)[ref_users]
    leg_n10 = rcs._user_n10(legacy, eval_method.global_uid_map, n_users)[ref_users]
    ok = np.isfinite(leg_r10)

    results = {"legacy": {**_summary(leg_r10[ok], leg_n10[ok], None, ref_rec[ok]),
                          "MRR": legacy_row.get("MRR"),
                          "n_users_scored": int(ok.sum()),
                          "Train (s)": legacy_row.get("Train (s)")}}
    per_user = {"userID": ref_users,
                f"{name}_legacy_R@10": leg_r10, f"{name}_legacy_N@10": leg_n10}

    for cfg, with_val in (("lloo_exact", True), ("train_only", False)):
        t1 = time.time()
        scores = harmonized_scores(model, eval_method, tr, va, te, n_users, n_items, with_val)
        seen = mat.copy()
        if with_val:
            seen[va.userID.to_numpy(), va.itemID.to_numpy()] = 1.0
        rec, ndcg, mrr, users = es.per_user_r10_ndcg_mrr(scores, seen, test_items)
        users = np.asarray(users)
        assert np.array_equal(users, ref_users), "user order differs from per_user_metrics.csv"
        results[cfg] = {**_summary(rec, ndcg, mrr, ref_rec), "n_users_scored": int(len(rec)),
                        "score_seconds": round(time.time() - t1, 1)}
        per_user[f"{name}_{cfg}_R@10"] = rec
        per_user[f"{name}_{cfg}_N@10"] = ndcg
        print(f"{name} [{cfg}] R@10={results[cfg]['Recall@10']} "
              f"N@10={results[cfg]['NDCG@10']} p={results[cfg]['p_vs_UserKNN_R@10']}",
              flush=True)

    PART_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": name, "seed": rcs.SEED, "device": device, "threads": threads,
        "smoke": smoke, "wall_seconds": round(wall, 1), "n_seq_users": n_seq,
        "content_metadata_items": n_meta,
        "cornac": getattr(cornac, "__version__", "unknown"),
        "training": "identical to run_cornac_sota.py; checkpoint selected on val.csv",
        "configs": {
            "legacy": "Cornac ranking_eval; prefix train+val; library scoring; no seen-item mask",
            "lloo_exact": "exact full-catalogue scores; prefix train+val; train+val masked",
            "train_only": "exact full-catalogue scores; prefix train only; train masked (comparable)",
        },
        "results": results,
    }
    suffix = "_smoke" if smoke else ""
    (PART_DIR / f"{key}{suffix}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(per_user).to_csv(PART_DIR / f"{key}{suffix}_per_user.csv", index=False)
    print(json.dumps(results, indent=2), flush=True)


def combine() -> None:
    rows, users = [], None
    for key, name in NAME_MAP.items():
        path = PART_DIR / f"{key}.json"
        if not path.exists():
            print(f"missing {path}; skipped")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for cfg in CONFIGS:
            r = payload["results"][cfg]
            rows.append({"Method": name, "config": cfg, **r})
        pu = pd.read_csv(PART_DIR / f"{key}_per_user.csv")
        users = pu if users is None else users.merge(pu, on="userID")
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cornac_harmonized_results.csv", index=False)
    users.to_csv(OUT / "cornac_harmonized_per_user.csv", index=False)
    lines = [
        "# TIGER / LETTER / RPG under the train-only protocol",
        "",
        "Training is identical to `run_cornac_sota.py` (seed 42, checkpoint on val).",
        "Only `train_only` is comparable with the closed-form, SASRec, SSEPT and GRU4Rec rows.",
        "",
        "| Method | Config | R@10 | 95% CI | N@10 | MRR | p vs UserKNN |",
        "|---|---|---:|---|---:|---:|---|",
    ]
    for r in rows:
        p = r.get("p_vs_UserKNN_R@10")
        p_s = "—" if p is None else f"{p:.4f}{r.get('sig_vs_UserKNN') or ''}"
        mrr = r.get("MRR")
        lines.append(
            f"| {r['Method']} | {r['config']} | {r['Recall@10']:.4f} | "
            f"[{r['Recall@10_ci_lo']:.4f}, {r['Recall@10_ci_hi']:.4f}] | "
            f"{r['NDCG@10']:.4f} | {'—' if mrr is None else f'{mrr:.4f}'} | {p_s} |")
    (OUT / "cornac_harmonized.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--combine", action="store_true")
    args = ap.parse_args()
    if args.combine:
        combine()
        return
    for key in [m.strip().lower() for m in args.models.split(",") if m.strip()]:
        try:
            run_model(key, args.threads, args.smoke)
        except Exception:
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
