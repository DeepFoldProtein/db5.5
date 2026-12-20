"""Download and unpack precomputed DB5.5 target bundles from Hugging Face (vv137/db5.5)."""

from __future__ import annotations

import argparse
import csv
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

DEFAULT_DATASET_REPO = "vv137/db5.5"


def load_targets_table(
    repo_id: str = DEFAULT_DATASET_REPO,
    local_csv: Path | None = None,
) -> list[dict[str, str]]:
    """Load DB5.5 target metadata (257 complexes)."""
    if local_csv is not None and local_csv.is_file():
        csv_path = local_csv
    else:
        csv_path = Path(hf_hub_download(repo_id=repo_id, filename="targets.csv", repo_type="dataset"))
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def fetch_target(
    case: str,
    dest_dir: str | Path = "db55_targets",
    *,
    repo_id: str = DEFAULT_DATASET_REPO,
    force: bool = False,
) -> Path:
    """Download and extract a single DB5.5 target bundle from Hugging Face.

    Returns the extracted directory ``<dest_dir>/<CASE>/`` containing:
      - ``input.df3.json`` (DeepFold3 JSON input with template release-date cutoff)
      - ``unpaired_*.a3m`` / ``paired_*.a3m`` (precomputed MSAs)
      - ``templates/`` (cutoff template JSONs + materialized ``.cif.gz`` structures)
      - ``gt.pdb`` (ground-truth bound complex crystal structure)
      - ``target.fasta`` (query chain sequences)
    """
    case = case.strip().upper()
    dest_root = Path(dest_dir)
    case_dir = dest_root / case
    marker = case_dir / "input.df3.json"
    if marker.is_file() and not force:
        return case_dir

    dest_root.mkdir(parents=True, exist_ok=True)
    tar_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"targets/{case}.tar.gz",
        repo_type="dataset",
    )
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(path=dest_root, filter="data")

    if not marker.is_file():
        raise RuntimeError(f"Expected {marker} after extracting {tar_path}")
    return case_dir


def fetch_predictions(
    case: str,
    dest_dir: str | Path = "db55_predictions",
    *,
    repo_id: str = DEFAULT_DATASET_REPO,
    force: bool = False,
) -> Path:
    """Download and extract precomputed DeepFold3 Stage-3 predictions (25 samples) for a DB5.5 case.

    Returns ``<dest_dir>/<CASE>/`` containing:
      - ``ranking_scores.csv`` (25 samples across seeds 42, 66, 101, 2024, 8888)
      - ``seed-<S>_sample-<K>/model.cif`` and ``confidences.json``
    """
    case = case.strip().upper()
    dest_root = Path(dest_dir)
    case_dir = dest_root / case
    marker = case_dir / "ranking_scores.csv"
    if marker.is_file() and not force:
        return case_dir

    dest_root.mkdir(parents=True, exist_ok=True)
    tar_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"predictions/cases/{case}.tar.gz",
        repo_type="dataset",
    )
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(path=dest_root, filter="data")

    if not marker.is_file():
        raise RuntimeError(f"Expected {marker} after extracting {tar_path}")
    return case_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch DB5.5 target bundle(s) and/or precomputed predictions from Hugging Face.")
    parser.add_argument("cases", nargs="+", help="DB5.5 case IDs (e.g. 1M27 1AHW 1AY7)")
    parser.add_argument("--dest", default="db55_targets", type=Path, help="Output directory for target bundles")
    parser.add_argument("--pred-dest", default="db55_predictions", type=Path, help="Output directory for precomputed predictions")
    parser.add_argument("--predictions", action="store_true", help="Download precomputed predictions instead of target bundles")
    parser.add_argument("--with-predictions", action="store_true", help="Download both target bundles and precomputed predictions")
    parser.add_argument("--repo", default=DEFAULT_DATASET_REPO, help="Hugging Face dataset repo ID")
    parser.add_argument("--force", action="store_true", help="Re-extract even if already present")
    args = parser.parse_args()

    for case in args.cases:
        if args.predictions:
            out = fetch_predictions(case, args.pred_dest, repo_id=args.repo, force=args.force)
            print(f"[db5.5] predictions ready: {out}")
        else:
            out = fetch_target(case, args.dest, repo_id=args.repo, force=args.force)
            print(f"[db5.5] target ready: {out}")
            if args.with_predictions:
                pout = fetch_predictions(case, args.pred_dest, repo_id=args.repo, force=args.force)
                print(f"[db5.5] predictions ready: {pout}")


if __name__ == "__main__":
    main()
