"""Copy the public release into a local clone of the Hugging Face dataset repo.

The GitHub repository holds code; the Hugging Face repository holds the
processed data and result files. This script makes the Hugging Face side a
deterministic copy of ``release/`` so the two never drift:

* ``benchmark/`` artifacts (split files, protocol, per-key results, and
  ``strict_identity/``) are copied verbatim;
* ``data/benchmark_strict/`` is written as Parquet + CSV twins with the same
  split names as the other Viewer subsets (train / validation / test);
* ``data/content`` is checked against ``release/content.csv``.

It never touches private files (``reports/_private_mapping.csv``,
``reports/interactions_clean.csv``) and refuses to copy anything whose name
suggests a name map.

Run:  python sync_hf_release.py --hf-dir "<path to the HF clone>"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import config as C

BENCH = C.OUT_RELEASE / "benchmark"
COPY_FILES = [
    "PROTOCOL.md", "split_config.json", "train.csv", "val.csv", "test.csv",
    "user_map.csv", "item_map.csv",
    "baseline_results.csv", "baseline_results.md", "baseline_results_std.csv",
    "baseline_ci.csv", "baseline_ci.md", "pairwise_tests.csv", "per_user_metrics.csv",
    "neural_results.csv", "neural_ci.csv", "neural_per_user.csv",
    "recommenders_sota.md", "recommenders_sota_ci.csv", "recommenders_sota_per_user.csv",
    "recommenders_sota_results.csv",
    "cornac_sota.md", "cornac_sota_ci.csv", "cornac_sota_per_user.csv", "cornac_sota_results.csv",
    "cornac_harmonized.md", "cornac_harmonized_results.csv", "cornac_harmonized_per_user.csv",
    "bucket_tests.csv", "bucket_tests.md", "seed_repeats.csv", "seed_repeats.md",
    "er_propagation.md", "er_propagation_sensitivity.md",
    "adaptive_hybrid_results.csv", "adaptive_hybrid_results.md",
    "hybrid_lambda_sweep.csv", "hybrid_sensitivity.csv",
]
COPY_DIRS = ["relevance_ge_7", "strict_identity"]
FORBIDDEN = ("private", "mapping", "interactions_clean", "salt")


def _safe(path: Path) -> None:
    low = path.name.lower()
    if any(tok in low for tok in FORBIDDEN):
        raise SystemExit(f"refusing to publish {path}")


def _normalized(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def copy_text(src: Path, dst: Path) -> bool:
    """Copy with LF line endings; skip when only line endings would change."""
    data = _normalized(src)
    if dst.exists() and _normalized(dst) == data:
        return False
    dst.write_bytes(data)
    return True


def write_split(src_dir: Path, dst: Path) -> dict:
    dst.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for src_name, split in (("train", "train"), ("val", "validation"), ("test", "test")):
        df = pd.read_csv(src_dir / f"{src_name}.csv")
        try:
            df.to_parquet(dst / f"{split}-00000-of-00001.parquet", index=False)
        except ImportError:
            print("pyarrow missing: Parquet twin not written; run with an env that has pyarrow")
        df.to_csv(dst / f"{split}-00000-of-00001.csv", index=False, lineterminator="\n")
        sizes[split] = len(df)
    return sizes


def run(hf_dir: Path) -> None:
    if not (hf_dir / "README.md").exists():
        raise SystemExit(f"{hf_dir} does not look like the HF dataset clone")
    out = hf_dir / "benchmark"
    out.mkdir(exist_ok=True)
    copied, missing = [], []
    for name in COPY_FILES:
        src = BENCH / name
        _safe(src)
        if src.exists():
            if copy_text(src, out / name):
                copied.append(name)
        else:
            missing.append(name)
    for d in COPY_DIRS:
        if (BENCH / d).is_dir():
            (out / d).mkdir(exist_ok=True)
            for f in (BENCH / d).iterdir():
                _safe(f)
                if f.is_file() and copy_text(f, out / d / f.name):
                    copied.append(f"{d}/{f.name}")
    sizes = write_split(BENCH / "strict_identity", hf_dir / "data" / "benchmark_strict")

    pub = pd.read_csv(C.OUT_RELEASE / "content.csv")
    hf_content = pd.read_csv(hf_dir / "data" / "content" / "train-00000-of-00001.csv")
    same = pub.equals(hf_content)
    print(f"changed: {copied}")
    print(f"missing (not produced yet): {missing}")
    print(f"benchmark_strict sizes: {sizes}")
    print(f"release/content.csv identical to HF data/content: {same}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-dir", required=True, type=Path)
    run(ap.parse_args().hf_dir)
