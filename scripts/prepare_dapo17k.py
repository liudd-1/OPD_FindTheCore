#!/usr/bin/env python3
"""Download / convert DAPO-Math-17K into the parquet layout expected by OPD_FindTheCore."""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", default=None, help="Defaults to $OPD_DATA_ROOT or ~/data")
    ap.add_argument("--repo-id", default="BytedTsinghua-SIA/DAPO-Math-17k")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-ratio", type=float, default=0.02)
    args = ap.parse_args()

    import os

    root = Path(args.output_root or os.environ.get("OPD_DATA_ROOT", str(Path.home() / "data")))
    out_dir = root / "dapo-math-17k"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(args.repo_id, split="train")
    ds = ds.shuffle(seed=args.seed)
    n_val = max(1, int(len(ds) * args.val_ratio))
    val = ds.select(range(n_val))
    train = ds.select(range(n_val, len(ds)))

    train_path = out_dir / "train.parquet"
    val_path = out_dir / "test.parquet"
    train.to_parquet(train_path)
    val.to_parquet(val_path)
    print(f"wrote {train_path} ({len(train)} rows)")
    print(f"wrote {val_path} ({len(val)} rows)")


if __name__ == "__main__":
    main()
