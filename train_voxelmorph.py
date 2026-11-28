"""Unsupervised VoxelMorph on ACDC ED/ES pairs (protocol anchor, control C3).

Pairs: the train patients' (ED, ES) in both directions (fixed, moving), random flips and
in-plane 90-degree rotations. Loss: MSE (or NCC) + lambda * ||grad u||^2. No masks used.
Model selection (lambda, epoch) on val mean Dice only.

python train_voxelmorph.py --cache <cache> --out <dir> --lam 0.01 --epochs 150
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate, mean_metric  # noqa: E402
from sa.common import Timings, log, resolve_device, seed_everything  # noqa: E402
from sa.data import Cache  # noqa: E402
from sa.losses import vxm_loss  # noqa: E402
from sa.methods import VoxelMorphPredictor, sync  # noqa: E402
from sa.voxelmorph import VoxelMorph  # noqa: E402


def augment(rng, *vols):
    """Same random flip(s) + rot90 (in the H,W plane) for all (Z,H,W) volumes."""
    k = rng.randint(4)
    fh, fw = rng.rand() < 0.5, rng.rand() < 0.5
    out = []
    for v in vols:
        if fh:
            v = v[:, ::-1]
        if fw:
            v = v[:, :, ::-1]
        out.append(np.ascontiguousarray(np.rot90(v, k, axes=(1, 2))))
    return out


def train(cache, train_pids, val_pids, lam, epochs, out_dir, device="cuda", amp=True, lr=1e-4,
          val_every=10, sim="mse", seed=0, max_steps=None, timings=None, progress=True):
    seed_everything(seed)
    rng = np.random.RandomState(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings = timings or Timings()
    vols = {p: cache.load(p) for p in train_pids}
    pairs = [(p, "ED", "ES") for p in train_pids] + [(p, "ES", "ED") for p in train_pids]
    model = VoxelMorph().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    use_amp = amp and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pred = VoxelMorphPredictor(model, device, amp)
    tag = f"lam{lam:g}"
    ckpt = out_dir / f"voxelmorph_{tag}_best.pt"
    hist_path = out_dir / f"voxelmorph_{tag}_history.csv"
    history, best = [], {"val_dice": -1.0, "epoch": 0}
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(pairs))
        losses = []
        bar = tqdm(order, desc=f"vxm {tag} ep{ep}/{epochs}", leave=False, disable=not progress)
        for i in bar:
            p, fk, mk = pairs[i]
            fixed, moving = augment(rng, vols[p][f"{fk.lower()}_img"], vols[p][f"{mk.lower()}_img"])
            f = torch.from_numpy(fixed)[None, None].to(device)
            m = torch.from_numpy(moving)[None, None].to(device)
            sync(device)
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                u = model(f, m)
            loss, ls, lg = vxm_loss(f, m, u.float(), lam, sim)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sync(device)
            timings.add("vxm_step", time.perf_counter() - t0)
            losses.append(float(loss))
            step += 1
            if max_steps and step >= max_steps:
                break
        rec = {"epoch": ep, "step": step, "loss": float(np.mean(losses)), "val_dice": np.nan}
        last = ep == epochs or (max_steps and step >= max_steps)
        if ep % val_every == 0 or last:
            t0 = time.perf_counter()
            rows = evaluate(cache, val_pids, pred, "val", with_hd=False, progress=False, device=device)
            timings.add("vxm_val_eval", time.perf_counter() - t0, len(val_pids))  # per patient
            rec["val_dice"] = mean_metric(rows)
            if rec["val_dice"] > best["val_dice"]:
                best = {"val_dice": rec["val_dice"], "epoch": ep}
                torch.save(model.state_dict(), ckpt)
            log(f"vxm {tag} epoch {ep}: loss {rec['loss']:.5f} val mean Dice {100 * rec['val_dice']:.2f}")
        history.append(rec)
        with open(hist_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rec))
            w.writeheader()
            w.writerows(history)
        if last:
            break
    return {"lam": lam, "best_val_dice": best["val_dice"], "best_epoch": best["epoch"],
            "ckpt": str(ckpt), "history": str(hist_path), "steps": step}


def load(ckpt, device):
    m = VoxelMorph().to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m.eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--sim", default="mse", choices=["mse", "ncc"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-amp", action="store_true")
    a = ap.parse_args(argv)
    cache = Cache(a.cache)
    s = cache.splits
    r = train(cache, s["train"], s["val"], a.lam, a.epochs, a.out, resolve_device(a.device),
              not a.no_amp, val_every=a.val_every, sim=a.sim)
    print(r)


if __name__ == "__main__":
    main()
