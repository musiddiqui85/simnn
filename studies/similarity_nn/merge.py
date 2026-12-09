"""Merge packed parts of one dataset into one packed folder, rows sorted by item_id
so the nested training subsets of train.py are deterministic.

    python -m studies.similarity_nn.merge --parts outputs/similarity_nn/train_p1 outputs/similarity_nn/train_p2 --out outputs/similarity_nn/train
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FILES = ("plant", "forcing", "tdel", "profile")


def merge(parts: list[Path], out: Path) -> None:
    metas = [pd.read_csv(p / "meta.csv") for p in parts]
    sources = {(p / "profile_source.txt").read_text().strip() for p in parts if (p / "profile_source.txt").exists()}
    if len(sources) > 1:
        raise ValueError(f"parts were packed with different profiles: {sources}")
    keys = pd.concat([m.assign(_part=i, _row=np.arange(len(m))) for i, m in enumerate(metas)], ignore_index=True)
    if keys.item_id.duplicated().any():
        raise ValueError("duplicate item_id across parts")
    keys = keys.sort_values("item_id").reset_index(drop=True)
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        arrays = [np.load(p / f"{name}.npy", mmap_mode="r") for p in parts]
        shape = (len(keys),) + arrays[0].shape[1:]
        dest = np.lib.format.open_memmap(out / f"{name}.npy", "w+", arrays[0].dtype, shape)
        for i, (part, row) in enumerate(zip(keys._part, keys._row)):
            dest[i] = arrays[part][row]
        dest.flush()
    keys.drop(columns=["_part", "_row"]).to_csv(out / "meta.csv", index=False)
    if sources:
        (out / "profile_source.txt").write_text(sources.pop(), encoding="utf-8")
    print(f"merged {len(keys)} rows -> {out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    merge(args.parts, args.out)


if __name__ == "__main__":
    main()


def nested_slice(train: Path, out: Path, k: int, seed: int = 12345) -> None:
    """Rows perm[:k] of a packed training set, in permutation order (train.py --order identity reads them
    as the same nested subsets the full set gives with --order perm, for every n <= k with n >= 40)."""
    perm = np.random.default_rng(seed).permutation(len(pd.read_csv(train / "meta.csv")))[:k]
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        np.save(out / f"{name}.npy", np.ascontiguousarray(np.load(train / f"{name}.npy", mmap_mode="r")[perm]))
    pd.read_csv(train / "meta.csv").iloc[perm].to_csv(out / "meta.csv", index=False)
    src = train / "profile_source.txt"
    if src.exists():
        (out / "profile_source.txt").write_text(src.read_text())
    print(f"nested slice of {k} rows -> {out}")
