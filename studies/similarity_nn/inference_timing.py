"""Inference time per plant-year and trainable-parameter count of every network.

Times a full plant-year prediction (8760 h: encoder, recurrent core and decoder) with the trained models
on CPU and GPU (if available), at several batch sizes, after warm-up; reports the median of repeated runs
as seconds per plant-year (batch time divided by batch size). Parameter counts come from the model definition
(N-D+aug has N-D's architecture).

    python -m studies.similarity_nn.inference_timing --data outputs/similarity_nn --runs outputs/similarity_nn/runs_conv --out timing_out

Writes timing.csv and parameters.csv to --out. timing.csv also gives the spread of the repeats (min, quartiles,
max) and the peak GPU memory.

Screening workload: with --scan K (e.g. 10000), N-S evaluates K plant-years read from packed arrays
(test_in plants, cycled), timed from array reads through host-to-device transfer, forward pass, annual solar
fraction reduction, and the coverage distance d_NN / tau_90 of the N = 16,384 network: KD-tree on the
standardized log10 groups of its n_fit fit plants, tau_90 from its n_val validation plants (coverage.py;
no test plant enters it). The tree and tau_90 are built once beforehand and timed separately. On the GPU the
groups and the exact nearest-neighbor distances to the fit plants are computed there as well (brute force,
float64). --train-meta gives the meta.csv files of the pool (train_p1 and train_p2, or the merged train).

    python -m studies.similarity_nn.inference_timing --data outputs/similarity_nn --runs outputs/similarity_nn/runs_conv --out timing_out \
        --scan 10000 --train-meta outputs/similarity_nn/train_p1/meta.csv outputs/similarity_nn/train_p2/meta.csv

GPU timings as reported in the paper: add --devices cuda. On a 4-GB GPU, run the scan in its own process with
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.

Writes scan.csv (one row per repeat and device) and scan_summary.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

RUNGS = {"ND": "ND", "NDaug": "ND", "NPi": "NPi", "NS": "NS", "NSphys": "NSphys"}   # rung -> model kind
TIMED = ("ND", "NS")         # same core, so these two bracket every rung
N_RUN = 16384
BATCHES = (1, 16, 128)
REPEATS = 5


def parameters() -> pd.DataFrame:
    from studies.similarity_nn.models import Surrogate, count_parameters
    rows = []
    for rung, kind in RUNGS.items():
        m = Surrogate(kind)
        core = sum(p.numel() for p in m.core.parameters() if p.requires_grad)
        rows.append({"rung": rung, "kind": kind, "trainable_parameters": count_parameters(m),
                     "core_parameters": core, "encoder_parameters": count_parameters(m) - core})
    return pd.DataFrame(rows)


def timing(data: Path, runs: list[Path], only: list[str] | None = None) -> pd.DataFrame:
    import torch
    from studies.similarity_nn.models import Surrogate
    from studies.similarity_nn.train import Packed
    d = Packed(data / "test_in" / "packed" if (data / "test_in" / "packed").exists() else data / "test_in")
    devices = [x for x in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) if not only or x in only]
    rows = []
    for rung in TIMED:
        run = next(r / f"{rung}_n{N_RUN}_s0" for r in runs if (r / f"{rung}_n{N_RUN}_s0" / "model.pt").exists())
        info = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        for dev in devices:
            device = torch.device(dev)
            model = Surrogate(info["kind"], hidden=int(info.get("hidden", 128))).to(device)
            model.load_state_dict(torch.load(run / "model.pt", map_location=device))
            model.eval()
            for b in BATCHES:
                plant, forcing, _t, _p = d.batch(np.arange(b), device)
                if dev == "cuda":
                    torch.cuda.reset_peak_memory_stats()     # peak of this rung and batch only
                times = []
                with torch.no_grad():
                    for k in range(REPEATS + 2):                     # two warm-up passes
                        if dev == "cuda":
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        model(plant, forcing)
                        if dev == "cuda":
                            torch.cuda.synchronize()
                        if k >= 2:
                            times.append(time.perf_counter() - t0)
                med = float(np.median(times))
                q1, q3 = np.quantile(times, [0.25, 0.75])
                rows.append({"rung": rung, "device": dev, "batch": b, "seconds_per_batch": med,
                             "seconds_per_plant_year": med / b, "repeats": REPEATS,
                             "batch_seconds_min": float(min(times)), "batch_seconds_q1": float(q1),
                             "batch_seconds_q3": float(q3), "batch_seconds_max": float(max(times)),
                             "peak_gpu_mb": (torch.cuda.max_memory_allocated() / 2 ** 20) if dev == "cuda" else None,
                             "device_name": torch.cuda.get_device_name(0) if dev == "cuda" else platform.processor()
                             or platform.machine(), "cpu_threads": torch.get_num_threads()})
                print(rows[-1], flush=True)
    return pd.DataFrame(rows)


GROUPS = ["g_Phi_sys", "g_Psi_sys", "g_B_L", "g_kappa_s", "g_HT", "g_R_ch", "g_kappa_z_10", "g_Pi_p_ch",
          "g_Pi_p_L", "g_f_L_T"]   # group_outside.GROUPS (the encoder's groups, as stored in meta.csv)
SCAN_BATCH = 128
SCAN_REPEATS = 3


def scan(data: Path, runs: list[Path], train_meta: list[Path], count: int,
         only: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """End-to-end screening of `count` plant-years with N-S (see the module docstring)."""
    import torch
    from studies.similarity_nn import coverage
    from studies.similarity_nn.models import P, Surrogate, encode
    from studies.similarity_nn.train import Packed
    t0 = time.perf_counter()
    # coverage reference of the N-plant network: its fit plants and tau_90 from its validation plants (coverage.py)
    pool = pd.concat([pd.read_csv(m) for m in train_meta], ignore_index=True).sort_values("item_id")
    tree, tau, scale, n_fit, n_val = coverage.reference(np.log10(pool[GROUPS].to_numpy()), N_RUN)
    root = data / "test_in" / "packed" if (data / "test_in" / "packed").exists() else data / "test_in"
    meta_in = pd.read_csv(root / "meta.csv")
    setup_s = time.perf_counter() - t0
    run = next(r / f"NS_n{N_RUN}_s0" for r in runs if (r / f"NS_n{N_RUN}_s0" / "model.pt").exists())
    info = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    devices = [x for x in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) if not only or x in only]
    rows = []
    for dev in devices:
        device = torch.device(dev)
        if dev == "cuda":
            torch.cuda.empty_cache()
            # exact nearest-neighbor distance on the GPU by brute force against the standardized fit plants
            # (the KD-tree's points), float64 as on the CPU
            fit_pts = torch.as_tensor(np.asarray(tree.data), dtype=torch.float64, device=device)
            scale_t = torch.as_tensor(scale, dtype=torch.float64, device=device)
        model = Surrogate(info["kind"], hidden=int(info.get("hidden", 128))).to(device)
        model.load_state_dict(torch.load(run / "model.pt", map_location=device))
        model.eval()
        n_src = len(meta_in)
        for rep in range(SCAN_REPEATS + 1):            # repeat 0 warms up (page cache, kernels)
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            d = Packed(root)                             # fresh memory maps each repeat
            parts = {"read_s": 0.0, "transfer_s": 0.0, "forward_s": 0.0, "fs_s": 0.0, "distance_s": 0.0}
            t_all = time.perf_counter()
            cover = []
            with torch.no_grad():
                for start in range(0, count, SCAN_BATCH):
                    idx = np.arange(start, min(start + SCAN_BATCH, count)) % n_src
                    t = time.perf_counter()
                    arrays = (np.asarray(d.plant[idx], dtype=np.float32), np.asarray(d.forcing[idx], dtype=np.float32))
                    parts["read_s"] += time.perf_counter() - t
                    t = time.perf_counter()
                    plant = torch.as_tensor(arrays[0], device=device)
                    forcing = torch.as_tensor(arrays[1], device=device)
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    parts["transfer_s"] += time.perf_counter() - t
                    t = time.perf_counter()
                    t_del, _profile = model(plant, forcing)
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    parts["forward_s"] += time.perf_counter() - t
                    t = time.perf_counter()
                    g, t_m = forcing[..., 3], forcing[..., 2]
                    t_target = plant[:, P["target_temp_c"]][:, None]
                    demand = (g * (t_target - t_m).clamp_min(0)).sum(1)
                    _fs = ((g * (t_del - t_m)).sum(1) / demand).cpu().numpy()
                    parts["fs_s"] += time.perf_counter() - t
                    t = time.perf_counter()
                    if dev == "cuda":   # groups and nearest-neighbor distance on the GPU
                        groups = encode(plant.double(), forcing.double())[0]
                        dist = torch.cdist(torch.log10(groups) / scale_t, fit_pts).min(dim=1).values
                        cover.append((dist / tau).cpu().numpy())
                    else:   # groups on the CPU from the host arrays, KD-tree query
                        groups = encode(torch.as_tensor(arrays[0], dtype=torch.float64),
                                        torch.as_tensor(arrays[1], dtype=torch.float64))[0].numpy()
                        cover.append(tree.query(np.log10(groups) / scale)[0] / tau)
                    parts["distance_s"] += time.perf_counter() - t
            total = time.perf_counter() - t_all
            if rep == 0:
                continue
            rows.append({"device": dev, "repeat": rep, "plant_years": count, "batch": SCAN_BATCH,
                         "total_s": total, **parts, "seconds_per_plant_year": total / count,
                         "covered_share": float(np.mean(np.concatenate(cover) <= 1.0)),
                         "peak_gpu_mb": (torch.cuda.max_memory_allocated() / 2 ** 20) if dev == "cuda" else None,
                         "setup_s_tree_and_tau": setup_s, "pool_size": len(pool), "n_fit": n_fit, "n_val": n_val, "tau90": tau,
                         "device_name": torch.cuda.get_device_name(0) if dev == "cuda" else platform.processor()
                         or platform.machine(), "cpu_threads": torch.get_num_threads()})
            print(rows[-1], flush=True)
    frame = pd.DataFrame(rows)
    summary = frame.groupby("device").agg(total_s_median=("total_s", "median"), total_s_min=("total_s", "min"),
                                          total_s_max=("total_s", "max"), read_s=("read_s", "median"),
                                          transfer_s=("transfer_s", "median"), forward_s=("forward_s", "median"),
                                          fs_s=("fs_s", "median"), distance_s=("distance_s", "median"),
                                          peak_gpu_mb=("peak_gpu_mb", "max"),
                                          covered_share=("covered_share", "first"), tau90=("tau90", "first"),
                                          n_fit=("n_fit", "first"), n_val=("n_val", "first")).reset_index()
    return frame, summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scan", type=int, default=0, help="also time an end-to-end scan of this many plant-years")
    ap.add_argument("--devices", nargs="*", default=None, help="limit to these devices (cpu, cuda)")
    ap.add_argument("--train-meta", type=Path, nargs="*", default=[], help="meta.csv files of the N = 16,384 pool")
    ap.add_argument("--scan-only", action="store_true", help="skip the per-batch timing")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    p = parameters()
    p.to_csv(args.out / "parameters.csv", index=False)
    print(p.to_string(index=False), flush=True)
    if not args.scan_only:
        t = timing(args.data, args.runs, args.devices)
        t.to_csv(args.out / "timing.csv", index=False)
        print(t.to_string(index=False))
    if args.scan:
        frame, summary = scan(args.data, args.runs, args.train_meta, args.scan, args.devices)
        frame.to_csv(args.out / "scan.csv", index=False)
        summary.to_csv(args.out / "scan_summary.csv", index=False)
        print(summary.to_string(index=False))
    print("cpu:", os.cpu_count(), platform.platform())


if __name__ == "__main__":
    main()
