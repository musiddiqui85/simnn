"""Evaluate finished runs (train.py folders with model.pt) on extra packed test sets.

    python -m studies.similarity_nn.evaluate --runs outputs/similarity_nn/runs_conv --data outputs/similarity_nn --sets test_group

Writes eval_<set>.csv into each run folder and extra.json with the summaries (summary.json is left alone).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from studies.similarity_nn.models import Surrogate
from studies.similarity_nn.train import Packed, evaluate, summarize


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    args = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets = {name: Packed(args.data / name) for name in args.sets}
    for run in sorted(p.parent for p in args.runs.glob("*/summary.json")):
        info = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        extra_path = run / "extra.json"
        extra = json.loads(extra_path.read_text(encoding="utf-8")) if extra_path.exists() else {}
        todo = [s for s in args.sets if s not in extra]
        if not todo:
            continue
        model = Surrogate(info["kind"], hidden=int(info.get("hidden", 128))).to(device)
        model.load_state_dict(torch.load(run / "model.pt", map_location=device))
        for name in todo:
            frame = evaluate(model, sets[name], device)
            frame.to_csv(run / f"eval_{name}.csv", index=False)
            extra[name] = summarize(frame)
        extra_path.write_text(json.dumps(extra, indent=1), encoding="utf-8")
        print(run.name, json.dumps({k: round(v["rmse_tdel_k"], 2) for k, v in extra.items()}), flush=True)


if __name__ == "__main__":
    main()
