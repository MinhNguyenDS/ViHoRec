"""Two-human agreement and error intervals for entity resolution.

Design
------
The sheet has 426 candidate pairs in four strata (26 algorithm merges, 100
top-similar, 150 hard negatives, 150 random negatives). It is small enough to
label exhaustively, so both humans label **every** pair, blind to the model
votes, the matcher decisions and the stratum:

* annotator A (first author) already labelled 130 pairs blind
  (``er_pairs_human_verification.csv`` + ``er_pairs_negative_audited.csv``);
  ``packet`` gives A the remaining 296 pairs;
* annotator B (independent, not an author of the resolver) labels all 426.

``score`` then reports Cohen's kappa with a bootstrap CI, raw / positive /
negative agreement and PABAK (kappa is depressed when positives are rare),
agreement per stratum, the human-consensus gold (disagreements go to an
adjudication file), and the matcher table with exact Clopper-Pearson 95%
intervals for precision, sample recall, false-merge rate and false-split rate.

Before annotator B returns labels, ``score`` still writes the matcher table on
the current gold (panel plus annotator A's earlier labels) and says so.

Usage:
    python er_human_agreement.py packet
    python er_human_agreement.py score
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

import config as C
from er_evaluate import _clean_labels, resolve_gold

ANN = C.OUT_ANNOTATION
PKT = ANN / "packets"
SHOW = ["pair_id", "name_a", "city_a", "platforms_a", "name_b", "city_b", "platforms_b"]
ROUND1_A = ("er_pairs_human_verification.csv", "er_pairs_negative_audited.csv")
PACKET_A = "er_pairs_round2_humanA.csv"
PACKET_B = "er_pairs_round2_humanB.csv"
N_BOOT, SEED = 10_000, C.RANDOM_SEED
MATCHERS = {"merge_nameonly": "Name-only canonical key",
            "merge_resolved": "City- and type-aware resolver (released)"}


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return round(float(lo), 4), round(float(hi), 4)


def _round1_labels_a() -> pd.Series:
    parts = []
    for name in ROUND1_A:
        p = PKT / name
        if p.exists():
            df = pd.read_csv(p, encoding="utf-8-sig")
            parts.append(df.set_index("pair_id")["label"])
    s = pd.concat(parts) if parts else pd.Series(dtype=float)
    return _clean_labels(s[~s.index.duplicated()])


def _packet_labels(name: str) -> pd.Series:
    p = PKT / name
    if not p.exists():
        return pd.Series(dtype="Int64")
    # Annotators may save from Excel/Sheets as tab- or comma-separated.
    df = pd.read_csv(p, encoding="utf-8-sig", sep=None, engine="python", dtype=str)
    return _clean_labels(df.set_index("pair_id")["label"])


def cmd_packet() -> dict:
    master = pd.read_csv(ANN / "er_pairs_to_annotate.csv")
    done_a = _round1_labels_a().dropna()
    todo_a = master[~master.pair_id.isin(done_a.index)]
    for name, rows, seed in ((PACKET_A, todo_a, SEED + 101), (PACKET_B, master, SEED + 202)):
        path = PKT / name
        if path.exists() and _packet_labels(name).notna().any():
            print(f"{path} already has labels; not overwritten")
            continue
        pkt = rows[SHOW].sample(frac=1.0, random_state=seed).reset_index(drop=True)
        pkt["label"] = ""
        pkt["notes"] = ""
        pkt.to_csv(path, index=False, encoding="utf-8-sig")
    (PKT / "HUONG-DAN-ROUND2.md").write_text(_instructions(), encoding="utf-8")
    info = {"annotator_A_round1_labels": int(len(done_a)),
            "annotator_A_packet_rows": int(len(todo_a)),
            "annotator_B_packet_rows": int(len(master))}
    print(json.dumps(info, indent=2))
    return info


def _kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    n = len(a)
    both1, both0 = int(((a == 1) & (b == 1)).sum()), int(((a == 0) & (b == 0)).sum())
    k = _kappa(a, b)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        v = _kappa(a[idx], b[idx])
        if np.isfinite(v):
            boots.append(v)
    lo, hi = (np.quantile(boots, [0.025, 0.975]) if boots else (np.nan, np.nan))
    po = (both1 + both0) / n
    return {
        "n": n, "both_same_hotel": both1, "both_different": both0,
        "disagreements": n - both1 - both0,
        "percent_agreement": round(po, 4),
        "positive_agreement": round(2 * both1 / (a.sum() + b.sum()), 4) if a.sum() + b.sum() else None,
        "negative_agreement": round(2 * both0 / ((1 - a).sum() + (1 - b).sum()), 4),
        "cohens_kappa": round(k, 4), "kappa_ci_lo": round(float(lo), 4),
        "kappa_ci_hi": round(float(hi), 4), "pabak": round(2 * po - 1, 4),
    }


def matcher_table(key: pd.DataFrame, gold: pd.Series) -> list[dict]:
    df = key.set_index("pair_id").join(gold.rename("gold"), how="inner").dropna(subset=["gold"])
    rows = []
    for col, label in MATCHERS.items():
        pred = df[col].astype(bool)
        g = df["gold"].astype(int) == 1
        tp, fp, fn = int((pred & g).sum()), int((pred & ~g).sum()), int((~pred & g).sum())
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        rows.append({
            "matcher": label, "labelled_pairs": int(len(df)), "true_duplicates": int(g.sum()),
            "merges": tp + fp, "TP": tp, "false_merges": fp, "false_splits": fn,
            "precision": None if prec is None else round(prec, 4),
            "precision_ci": clopper_pearson(tp, tp + fp),
            "false_merge_rate": None if prec is None else round(1 - prec, 4),
            "false_merge_rate_ci": clopper_pearson(fp, tp + fp),
            "sample_recall": None if rec is None else round(rec, 4),
            "sample_recall_ci": clopper_pearson(tp, tp + fn),
            "false_split_rate": None if rec is None else round(1 - rec, 4),
            "false_split_rate_ci": clopper_pearson(fn, tp + fn),
        })
    return rows


def cmd_score() -> dict:
    master = pd.read_csv(ANN / "er_pairs_to_annotate.csv")
    key = pd.read_csv(ANN / "er_pairs_key.csv")
    strata = key.set_index("pair_id")["stratum"]
    a = pd.concat([_round1_labels_a().dropna(), _packet_labels(PACKET_A).dropna()])
    a = a[~a.index.duplicated()]
    b = _packet_labels(PACKET_B).dropna()
    current_gold = resolve_gold(master).set_axis(master.pair_id)

    report: dict = {"annotator_A_labels": int(len(a)), "annotator_B_labels": int(len(b))}
    both = a.index.intersection(b.index)
    if len(both) >= 30:
        av, bv = a.loc[both].astype(int).to_numpy(), b.loc[both].astype(int).to_numpy()
        report["human_agreement"] = agreement(av, bv)
        report["human_agreement_by_stratum"] = {
            s: agreement(a.loc[idx].astype(int).to_numpy(), b.loc[idx].astype(int).to_numpy())
            for s, idx in ((s, both[strata.loc[both].to_numpy() == s]) for s in strata.unique())
            if len(idx)
        }
        consensus = a.loc[both][a.loc[both] == b.loc[both]]
        dis = master.set_index("pair_id").loc[both[a.loc[both].to_numpy() != b.loc[both].to_numpy()], SHOW[1:]]
        dis = dis.assign(label_A=a, label_B=b, adjudicated="", adjudicator_note="")
        adj_path = PKT / "er_pairs_round2_adjudication.csv"
        if adj_path.exists():  # keep decisions already entered; never overwrite them
            prev = pd.read_csv(adj_path, encoding="utf-8-sig", dtype=str).set_index("pair_id")
            for col in ("adjudicated", "adjudicator_note"):
                if col in prev:
                    dis[col] = prev[col].reindex(dis.index).fillna("")
        dis.to_csv(adj_path, encoding="utf-8-sig")
        adj = pd.read_csv(adj_path, encoding="utf-8-sig").set_index("pair_id")["adjudicated"]
        gold = pd.concat([consensus, _clean_labels(adj).dropna()])
        report["human_vs_round1_gold"] = {
            "compared": int(len(gold)),
            "agree": int((gold == current_gold.loc[gold.index]).sum()),
        }
        # Raw three-model panel: majority of the available votes (>= 2 yes).
        votes = pd.concat([_clean_labels(master.set_index("pair_id")[c])
                           for c in ("annotator_1", "annotator_2", "annotator_3")], axis=1)
        panel = (votes.sum(axis=1) >= 2).astype(int).loc[gold.index]
        miss = gold.index[panel.to_numpy() != gold.astype(int).to_numpy()]
        report["human_vs_panel_majority"] = {
            "compared": int(len(gold)),
            "agree": int(len(gold) - len(miss)),
            "panel_false_merges": [p for p in miss if panel[p] == 1],
            "panel_false_splits": [p for p in miss if panel[p] == 0],
        }
        report["gold_source"] = "two-human consensus + adjudication"
        report["pending_adjudication"] = int(len(dis) - _clean_labels(adj).notna().sum())
    else:
        gold = current_gold
        report["gold_source"] = ("Earlier gold (three-model panel; 130 rows overridden by "
                                 "annotator A). Annotator B labels not yet returned.")
    report["matchers"] = matcher_table(key, gold)
    (C.OUT_REPORTS / "er_human_agreement.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _markdown(report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def _markdown(rep: dict) -> None:
    ci = lambda t: "—" if t[0] is None else f"[{t[0]:.3f}, {t[1]:.3f}]"
    lines = ["# Entity resolution: human agreement and error intervals", "",
             f"Gold: {rep['gold_source']}", ""]
    if "human_agreement" in rep:
        h = rep["human_agreement"]
        lines += [f"Two humans, {h['n']} pairs: agreement {h['percent_agreement']:.3f}, "
                  f"Cohen's κ {h['cohens_kappa']:.3f} [{h['kappa_ci_lo']:.3f}, {h['kappa_ci_hi']:.3f}], "
                  f"PABAK {h['pabak']:.3f}, positive agreement {h['positive_agreement']}.", ""]
    lines += ["| Matcher | Merges | False merges | Precision (95% CI) | True dups | False splits | "
              "Sample recall (95% CI) | False-merge rate CI | False-split rate CI |",
              "|---|---:|---:|---|---:|---:|---|---|---|"]
    for r in rep["matchers"]:
        lines.append(
            f"| {r['matcher']} | {r['merges']} | {r['false_merges']} | {r['precision']} {ci(r['precision_ci'])} | "
            f"{r['true_duplicates']} | {r['false_splits']} | {r['sample_recall']} {ci(r['sample_recall_ci'])} | "
            f"{ci(r['false_merge_rate_ci'])} | {ci(r['false_split_rate_ci'])} |")
    (C.OUT_REPORTS / "er_human_agreement.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _instructions() -> str:
    return """# Hướng dẫn gán nhãn — so khớp khách sạn (entity resolution)

Mỗi dòng là một cặp tin đăng khách sạn. Điền cột `label`:

- `1` = hai tin đăng là **cùng một khách sạn vật lý**;
- `0` = hai khách sạn khác nhau, hoặc không đủ căn cứ để khẳng định là một.

Quy tắc (giống Phụ lục A của bài báo):

1. Trả lời `1` khi tên chỉ khác nhau ở dấu tiếng Việt / phiên âm ("Phú Quốc" / "Phu Quoc"),
   tiền tố/hậu tố loại hình ("Khách sạn X", "X Hotel", "Khu nghỉ dưỡng X", "X Resort"),
   thứ tự từ, dấu câu, hoặc cách viết của nhà vận hành cho cùng một cơ sở.
2. Trả lời `0` khi thành phố khác nhau (kể cả cùng thương hiệu); khi hạng/thương hiệu con khác
   ("Mường Thanh Grand" và "Mường Thanh Luxury"); khi số chi nhánh khác ("La Cactus Hotel" và
   "La Cactus Hotel 2"); khi loại hình thực sự khác ("Raon Hotel" và "Raon Villa").
3. Thành phố để trống là "không biết", không phải "trùng".
4. Còn phân vân thì trả lời `0`, và ghi lý do ở cột `notes`.
5. Được phép tra cứu công khai (Google Maps, trang khách sạn) để xác minh; ghi nguồn vào `notes`.

Yêu cầu độc lập:

- Làm một mình, không trao đổi với người gán nhãn khác cho đến khi nộp file.
- File không chứa nhãn của mô hình, quyết định của thuật toán hay tầng lấy mẫu; đừng tìm các thông tin đó.
- Không cần cân bằng số lượng `1` và `0`.

Người A: `er_pairs_round2_humanA.csv` (296 cặp chưa có nhãn người).
Người B: `er_pairs_round2_humanB.csv` (toàn bộ 426 cặp).
Sau khi nộp, điều phối viên chạy `python er_human_agreement.py score`.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["packet", "score"])
    args = ap.parse_args()
    cmd_packet() if args.cmd == "packet" else cmd_score()


if __name__ == "__main__":
    main()
