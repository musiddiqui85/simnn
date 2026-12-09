"""Extra seeds of the learning curve on a server (CPU processes, or one GPU), WP6.

Runs train.py for every (rung, N, seed) in the grid that is not finished yet, with at most
``--cores`` CPU threads in use: ``--procs`` processes of ``--cores // --procs`` threads each. With
``--gpu`` the runs go one at a time on the GPU of the given Python (e.g. a CUDA venv). Training data is
the nested slice (merge.nested_slice), read with --order identity, so every N gives the same subset as
the full set does on the GPU box.

    python -m studies.similarity_nn.seeds --data <data> --out <runs> --cores 48 --procs 12
    python -m studies.similarity_nn.seeds --gpu --data ... --out ...
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time


def jobs(kinds, sizes, seeds):
    return [(k, n, s) for s in seeds for n in sizes for k in kinds]


def run_one(job, args, threads: int) -> str:
    kind, n, seed = job
    aug = kind == "NDaug"
    name = f"{'ND' if aug else kind}{'aug' if aug else ''}_n{n}_s{seed}"
    out = Path(args.out)
    if (out / name / "summary.json").exists():
        return f"{name}: done already"
    cmd = [sys.executable, "-m", "studies.similarity_nn.train", "--kind", "ND" if aug else kind, "--n", str(n),
           "--seed", str(seed), "--data", args.data, "--train-set", args.train_set, "--order", args.order,
           "--tests", args.tests, "--out", args.out, "--steps", str(args.steps)]
    if aug:
        cmd.append("--aug")
    cmd += args.extra.split()
    env = dict(os.environ)
    if not args.gpu:
        cmd += ["--threads", str(threads)]
        env.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)})
    log = out / "logs"
    log.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log / f"{name}.log", "w") as fh:
        code = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    return f"{name}: exit {code} after {(time.time() - t0) / 60:.0f} min"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-set", default="train_nested1024")
    ap.add_argument("--tests", default="test_in,test_climate,test_load")
    ap.add_argument("--kinds", default="ND,NS")
    ap.add_argument("--sizes", default="64,256,1024")
    ap.add_argument("--seeds", default="1,2,3,4")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--cores", type=int, default=48)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--order", default="identity", choices=("identity", "perm"),
                    help="identity for the nested slice, perm for the full (merged, item_id-sorted) training set")
    ap.add_argument("--extra", default="", help="extra train.py arguments, e.g. '--schedule plateau'")
    args = ap.parse_args(argv)
    grid = jobs(args.kinds.split(","), [int(x) for x in args.sizes.split(",")], [int(x) for x in args.seeds.split(",")])
    procs = 1 if args.gpu else args.procs
    threads = max(1, args.cores // procs)
    print(f"{len(grid)} runs, {procs} at a time, {threads} threads each" + (" (GPU)" if args.gpu else ""), flush=True)
    with ThreadPoolExecutor(procs) as pool:
        for line in pool.map(lambda j: run_one(j, args, threads), grid):
            print(line, flush=True)


if __name__ == "__main__":
    main()
