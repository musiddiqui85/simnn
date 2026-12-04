"""Train and evaluate one rung of the ladder at one training size and seed.

Needs only torch, numpy, pandas and the packed dataset arrays.

    python -m studies.similarity_nn.train --kind NS --n 256 --seed 0 --data outputs/similarity_nn --out runs

Training subsets are nested: the first n of one fixed permutation of the training set (seed 12345),
10 % of them (at least 4) held for early stopping. Every rung gets the same step budget, batch, optimizer
and schedule. Test sets: test_in, test_climate, test_load and test_scale, the last built from test_in
by the matched-plant transformation (extensive inputs times alpha, alpha log-uniform 0.02-80 with the
envelope's own scale excluded), whose targets are unchanged by similarity of the model.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from studies.similarity_nn.models import KINDS, P, Surrogate, count_parameters, scale_plants

PROFILE_WEIGHT = 0.5
PROFILE_STRIDE = 3   # packed profiles are every 3 h (pack.py); predictions are compared there
SUBSET_SEED = 12345


class Packed:
    def __init__(self, root: Path):
        self.root = Path(root)
        if not (self.root / "plant.npy").exists() and (self.root / "packed" / "plant.npy").exists():
            self.root = self.root / "packed"          # outputs/similarity_nn/<set>/packed layout
        self.plant = np.load(self.root / "plant.npy", mmap_mode="r")
        self.forcing = np.load(self.root / "forcing.npy", mmap_mode="r")
        self.tdel = np.load(self.root / "tdel.npy", mmap_mode="r")
        self.profile = np.load(self.root / "profile.npy", mmap_mode="r")
        self.meta = pd.read_csv(self.root / "meta.csv")

    def __len__(self) -> int:
        return len(self.plant)

    def batch(self, idx: np.ndarray, device) -> tuple[torch.Tensor, ...]:
        plant = torch.as_tensor(np.asarray(self.plant[idx]), dtype=torch.float32, device=device)
        forcing = torch.as_tensor(np.asarray(self.forcing[idx]), dtype=torch.float32, device=device)
        tdel = torch.as_tensor(np.asarray(self.tdel[idx]), dtype=torch.float32, device=device)
        profile = torch.as_tensor(np.asarray(self.profile[idx], dtype=np.float32), device=device)
        return plant, forcing, tdel, profile


@torch.no_grad()
def evaluate(model, data: Packed, device, *, log_alpha: np.ndarray | None = None, batch: int = 16) -> dict:
    model.eval()
    rows = []
    for start in range(0, len(data), batch):
        idx = np.arange(start, min(start + batch, len(data)))
        plant, forcing, tdel, profile = data.batch(idx, device)
        if log_alpha is not None:
            plant = scale_plants(plant, torch.as_tensor(log_alpha[idx], dtype=torch.float32, device=device))
        pred_t, pred_p = model(plant, forcing)
        g = forcing[..., 3]
        t_m = forcing[..., 2]
        t_target = plant[:, P["target_temp_c"]][:, None]
        finite = torch.isfinite(tdel)
        w = g * finite
        err = torch.where(finite, pred_t - tdel, torch.zeros_like(tdel))
        rmse_t = torch.sqrt((w * err ** 2).sum(1) / w.sum(1))
        demand = (g * (t_target - t_m).clamp_min(0)).sum(1)
        fs_true = (w * torch.where(finite, tdel - t_m, torch.zeros_like(tdel))).sum(1) / demand
        fs_pred = (w * torch.where(finite, pred_t - t_m, torch.zeros_like(tdel))).sum(1) / demand
        rmse_p = torch.sqrt(((pred_p[:, ::PROFILE_STRIDE] - profile) ** 2).mean(dim=(1, 2)))
        dt_l = (t_target[:, 0] - t_m.mean(1))
        for j in range(len(idx)):
            rows.append({"i": int(idx[j]), "rmse_tdel_k": float(rmse_t[j]), "rmse_tdel_norm": float(rmse_t[j] / dt_l[j]),
                         "fs_true": float(fs_true[j]), "fs_pred": float(fs_pred[j]),
                         "fs_err_pp": float(100 * (fs_pred[j] - fs_true[j])), "rmse_profile_k": float(rmse_p[j])})
    model.train()
    return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame) -> dict:
    return {
        "rmse_tdel_k": float(np.sqrt(np.mean(frame.rmse_tdel_k ** 2))),
        "rmse_tdel_k_median": float(frame.rmse_tdel_k.median()),
        "rmse_tdel_norm": float(np.sqrt(np.mean(frame.rmse_tdel_norm ** 2))),
        "fs_rmse_pp": float(np.sqrt(np.mean(frame.fs_err_pp ** 2))),
        "fs_mae_pp": float(frame.fs_err_pp.abs().mean()),
        "rmse_profile_k": float(np.sqrt(np.mean(frame.rmse_profile_k ** 2))),
    }


def scale_alphas(n: int, seed: int) -> np.ndarray:
    """log alpha for test_scale: log-uniform over 0.02-80, outside 0.5-2 so plants leave the envelope."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        a = rng.uniform(math.log(0.02), math.log(80.0))
        if abs(a) > math.log(2.0):
            out.append(a)
    return np.asarray(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=KINDS)
    ap.add_argument("--aug", action="store_true", help="N-D+aug: similarity-transformed copies")
    ap.add_argument("--aug-min", type=float, default=0.1, help="N-D+aug: smallest alpha (log-uniform)")
    ap.add_argument("--aug-max", type=float, default=10.0, help="N-D+aug: largest alpha (log-uniform)")
    ap.add_argument("--tag", default="", help="suffix of the run name, e.g. h64 (keeps variants apart)")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--train-set", default="train")
    ap.add_argument("--tests", default="test_in,test_climate,test_load")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=732)
    ap.add_argument("--order", default="perm", choices=("perm", "identity"),
                    help="identity: the training set is already a nested slice stored in permutation order "
                         "(nested_slice), so its first n rows are the subset the full set would give")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads per process (0: torch default)")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--max-test", type=int, default=0, help="limit test runs (smoke tests)")
    ap.add_argument("--schedule", default="onecycle", choices=("onecycle", "plateau"),
                    help="plateau: train to convergence (warm-up, constant lr halved when validation stalls, "
                         "stop on long stagnation or a small lr; --steps is then only a cap)")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--lr-patience", type=int, default=1500, help="plateau: steps without improvement before halving")
    ap.add_argument("--stop-patience", type=int, default=5000, help="plateau: steps without improvement before stopping")
    ap.add_argument("--min-lr-factor", type=float, default=1 / 64, help="plateau: stop when lr falls below this x lr")
    ap.add_argument("--ckpt-every", type=int, default=500, help="steps between resumable checkpoints (ckpt.pt)")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="start from this run folder's best weights (model.pt), e.g. to continue a capped run")
    args = ap.parse_args(argv)

    name = f"{args.kind}{'aug' if args.aug else ''}_n{args.n}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    aug_lo, aug_hi = math.log(args.aug_min), math.log(args.aug_max)
    out = args.out / name
    if (out / "summary.json").exists():
        print(f"{name}: done already")
        return
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    train = Packed(args.data / args.train_set)
    perm = (np.arange(len(train)) if args.order == "identity"
            else np.random.default_rng(SUBSET_SEED).permutation(len(train)))
    subset = perm[: args.n]
    n_val = max(4, args.n // 10)
    rng = np.random.default_rng(args.seed)
    val_idx = subset[:n_val] if args.n >= 40 else perm[args.n: args.n + n_val]   # tiny n: validate outside
    fit_idx = subset[n_val:] if args.n >= 40 else subset

    model = Surrogate(args.kind, hidden=args.hidden).to(device)
    std_idx = fit_idx[: min(len(fit_idx), 256)]
    plant, forcing, _t, _p = train.batch(std_idx, device)
    if args.aug:   # standardize over the augmented distribution
        plant = scale_plants(plant, torch.empty(len(plant), device=device).uniform_(aug_lo, aug_hi))
    model.fit_standardizers(plant, forcing)
    groups = model.param_groups(args.lr)
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=1e-4)
    base_lr = [g["lr"] for g in groups]
    sched = (torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=base_lr, total_steps=args.steps, pct_start=0.1)
             if args.schedule == "onecycle" else None)
    lr_factor, last_drop, stop_reason = 1.0, 0, "max_steps"

    val = None
    best, best_step, history = float("inf"), 0, []
    start_step = 1
    if args.init_from is not None:
        model.load_state_dict(torch.load(args.init_from / "model.pt", map_location=device))
        print(f"{name}: initialised from {args.init_from}", flush=True)
    ckpt_path = out / "ckpt.pt"
    if ckpt_path.exists():   # resume an interrupted run exactly where its last checkpoint left it
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if sched is not None and ck.get("sched") is not None:
            sched.load_state_dict(ck["sched"])
        best, best_step, history = ck["best"], ck["best_step"], ck["history"]
        lr_factor, last_drop = ck["lr_factor"], ck["last_drop"]
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        if torch.cuda.is_available() and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        start_step = ck["step"] + 1
        print(f"{name}: resumed at step {start_step} (best {best_step})", flush=True)
    t0 = time.perf_counter()
    for step in range(start_step, args.steps + 1):
        idx = rng.choice(fit_idx, size=min(args.batch, len(fit_idx)), replace=len(fit_idx) < args.batch)
        plant, forcing, tdel, profile = train.batch(idx, device)
        if args.aug:
            plant = scale_plants(plant, torch.empty(len(plant), device=device).uniform_(aug_lo, aug_hi))
        # Truncated backpropagation through the year in chunks of args.chunk hours (GPU memory).
        opt.zero_grad(set_to_none=True)
        w_all = (forcing[..., 3] * torch.isfinite(tdel)).sum().clamp_min(1e-9)
        h, loss = None, 0.0
        for start in range(0, forcing.shape[1], args.chunk):
            prepared = model.prepare(plant, forcing)
            stop = start + args.chunk
            pred_t, pred_p, h = model.run(prepared, plant, forcing, start, stop, h)
            tt = tdel[:, start:stop]
            w = forcing[:, start:stop, 3] * torch.isfinite(tt)
            err = torch.where(torch.isfinite(tt), pred_t - tt, torch.zeros_like(tt))
            frac = (min(stop, forcing.shape[1]) - start) / forcing.shape[1]
            assert start % PROFILE_STRIDE == 0 and args.chunk % PROFILE_STRIDE == 0
            target_p = profile[:, start // PROFILE_STRIDE: (start + pred_p.shape[1] + PROFILE_STRIDE - 1) // PROFILE_STRIDE]
            part = (w * err ** 2).sum() / w_all + PROFILE_WEIGHT * ((pred_p[:, ::PROFILE_STRIDE] - target_p) ** 2).mean() * frac
            part.backward()
            loss += float(part.detach())
            h = h.detach()
        reg = model.regularization()
        if reg is not None:
            reg.backward()
            loss += float(reg.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if sched is None:   # plateau: linear warm-up, then the current factor
            for g, lr0 in zip(opt.param_groups, base_lr):
                g["lr"] = lr0 * lr_factor * min(1.0, step / max(1, args.warmup))
        opt.step()
        if sched is not None:
            sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            if val is None:
                val = _Subset(train, val_idx)
            frame = evaluate(model, val, device)
            score = summarize(frame)
            metric = score["rmse_tdel_k"] ** 2 + PROFILE_WEIGHT * score["rmse_profile_k"] ** 2
            history.append({"step": step, "loss": float(loss), **score, "seconds": time.perf_counter() - t0})
            print(f"{name} step {step} loss {float(loss):.3f} val tdel {score['rmse_tdel_k']:.3f} K "
                  f"prof {score['rmse_profile_k']:.3f} K fs {score['fs_rmse_pp']:.2f} pp "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
            if metric < best:
                best, best_step = metric, step
                torch.save(model.state_dict(), out / "model.pt")
            if step % args.ckpt_every == 0:
                tmp = out / "ckpt.pt.tmp"
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict() if sched is not None else None, "step": step,
                            "best": best, "best_step": best_step, "history": history, "lr_factor": lr_factor,
                            "last_drop": last_drop, "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}, tmp)
                tmp.replace(ckpt_path)
            if sched is None and step > args.warmup:
                if step - max(best_step, last_drop) >= args.lr_patience:
                    lr_factor *= 0.5
                    last_drop = step
                    print(f"{name} step {step}: lr x{lr_factor:g}", flush=True)
                if step - best_step >= args.stop_patience:
                    stop_reason = "stagnation"
                    break
                if lr_factor < args.min_lr_factor:
                    stop_reason = "min_lr"
                    break
    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    results = {"name": name, "kind": args.kind, "aug": args.aug, "n": args.n, "seed": args.seed, "hidden": args.hidden,
               "tag": args.tag, "aug_alpha": [args.aug_min, args.aug_max] if args.aug else None,
               "n_val": int(len(val_idx)), "n_fit": int(len(fit_idx)),
               "steps": args.steps, "train_set": args.train_set, "schedule": args.schedule,
               "stopped_step": history[-1]["step"] if history else 0, "stop_reason": stop_reason,
               "best_step": best_step, "params": count_parameters(model), "train_seconds": time.perf_counter() - t0,
               "device": str(device), "torch": torch.__version__}
    tests = [t for t in args.tests.split(",") if t]
    for test in tests:
        data = Packed(args.data / test)
        if args.max_test:
            data = _Subset(data, np.arange(min(args.max_test, len(data))))
        frame = evaluate(model, data, device)
        frame.to_csv(out / f"eval_{test}.csv", index=False)
        results[test] = summarize(frame)
        if test == tests[0]:   # matched plants built from the in-distribution test set
            alphas = scale_alphas(len(data), 99)
            frame = evaluate(model, data, device, log_alpha=alphas)
            frame["log_alpha"] = alphas[frame.i.to_numpy()]
            frame.to_csv(out / "eval_test_scale.csv", index=False)
            results["test_scale"] = summarize(frame)
    (out / "summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results), flush=True)


class _Subset:
    def __init__(self, data: Packed, idx: np.ndarray):
        self.data, self.idx = data, np.asarray(idx)

    def __len__(self) -> int:
        return len(self.idx)

    def batch(self, idx: np.ndarray, device):
        return self.data.batch(self.idx[np.asarray(idx)], device)


if __name__ == "__main__":
    main()
