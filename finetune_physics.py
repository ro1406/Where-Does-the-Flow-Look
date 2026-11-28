"""SEA-RAFT fine-tune with optional physics-inspired terms (variants A / B), resumable. Adds to finetune_searaft.py, which is unchanged.

variant "none" is the pilot recipe (photometric 0.85 Charbonnier + 0.15 SSIM, edge-aware smoothness 0.05, AdamW 2e-5, batch
from the 4D cine of the TRAIN patients, half ED/ES pairs, both orders, flips + rot90, gamma^(n-1-i) iteration weights);
tests/test_cv.py checks that its loss equals sa.losses.sequence_loss. Variants add lam * L_A or lam * L_B (sa/phys_losses.py).

  python finetune_physics.py --cache <cache> --out <dir> --variant B --lam 1 --ckpt <name> --scale 3
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import copy
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate, mean_metric  # noqa: E402
from finetune_searaft import PairSampler, plot_curve  # noqa: E402
from sa.common import Timings, log, resolve_device, seed_everything  # noqa: E402
from sa.data import Cache  # noqa: E402
from sa.methods import SeaRaft, sync  # noqa: E402
from sa.phys_losses import frac_with_region, sequence_loss_phys, shift_grid  # noqa: E402
from sa.searaft import DEFAULT_CKPT, build_model, forward_flows, freeze_bn, resize  # noqa: E402
from sa.searaft_ext import SeaRaftExt, center, stack_slices  # noqa: E402
from sa.trainloop import mem_gb  # noqa: E402

LAMBDA_A0 = [0.01, 0.1, 1.0]
LAMBDA_B0 = [0.1, 1.0, 10.0]
RATIO_RANGE = (0.01, 1.0)


class PairSampler25(PairSampler):
    """PairSampler with 2.5D inputs: (3,H,W) stacks of slices z-1, z, z+1 (edges replicated) for both images. The random
    draws are the same as in PairSampler, so gray3 and 2.5D runs with one seed see the same pairs, slices and flips."""

    def sample(self):
        r = self.rng
        p = self.pids[r.randint(len(self.pids))]
        cine = self.cines[p]
        T, Z = cine.shape[:2]
        ed, es = self.meta[p]["ED"] - 1, self.meta[p]["ES"] - 1
        if r.rand() < self.p_edes:
            t1, t2 = ed, es
        else:
            t1, t2 = r.choice(T, 2, replace=False)
        if r.rand() < 0.5:
            t1, t2 = t2, t1
        nonempty = np.where(np.asarray(cine[t1].reshape(Z, -1).max(1)) > 0.05)[0]
        z = int(r.choice(nonempty)) if len(nonempty) else int(r.randint(Z))
        zz = [max(z - 1, 0), z, min(z + 1, Z - 1)]
        a = np.asarray(cine[t1][zz], np.float32)
        b = np.asarray(cine[t2][zz], np.float32)
        if self.inc_mode == "mask" and t1 in self.masks.get(p, {}):
            reg = (self.masks[p][t1][z] == 2).astype(np.float32)[None]
        else:
            reg = np.zeros_like(a[:1])
        k, fh, fw = r.randint(4), r.rand() < 0.5, r.rand() < 0.5
        out = []
        for v in (a, b, reg):
            if fh:
                v = v[:, ::-1]
            if fw:
                v = v[:, :, ::-1]
            out.append(np.ascontiguousarray(np.rot90(v, k, axes=(1, 2))))
        return out

    def batch(self, n):
        s = [self.sample() for _ in range(n)]
        return [torch.from_numpy(np.stack([x[i] for x in s])) for i in range(3)]


def train(cache, train_pids, val_pids, out_dir, name, ckpt_name=DEFAULT_CKPT, scale=3, steps=3000, batch_size=4,
          lr=2e-5, eval_every=250, device="cuda", amp=True, lambda_smooth=0.05, w_charb=0.85, w_ssim=0.15, gamma=0.85,
          variant="none", lam=0.0, seed=0, timings=None, eval_batch_size=8, progress=True, resume=True,
          input_mode="gray3", accum=1, iters=None):
    """Fine-tune and keep the checkpoint with the best val mean Dice (step 0 = zero-shot included, as in the pilot).
    Files in out_dir: <name>_best.pt (kept), <name>_last.pt (resume state, removed by the caller), <name>_curve.csv/.png."""
    assert variant in ("none", "A", "B")
    seed_everything(seed)
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings = timings or Timings()
    best_ckpt, last_ckpt = out_dir / f"{name}_best.pt", out_dir / f"{name}_last.pt"
    model = build_model(ckpt_name, device=device)
    if batch_size % accum:
        raise ValueError(f"batch_size {batch_size} not divisible by accum {accum}")
    micro = batch_size // accum
    sampler = (PairSampler25 if input_mode == "2.5d" else PairSampler)(cache, train_pids, seed,
                                                                      inc_mode="mask" if variant == "A" else "off")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    use_amp = amp and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pred = SeaRaftExt(model, scale, iters, input_mode, device, amp, eval_batch_size, name=name)
    tkey = f"ft_step_{variant}"

    def val():
        model.eval()
        t0 = time.perf_counter()
        rows = evaluate(cache, val_pids, pred, "val", with_hd=False, progress=False, device=device)
        timings.add("ft_val_eval", time.perf_counter() - t0, len(val_pids))  # per patient
        return mean_metric(rows)

    st = {"step": 0, "hist": [], "best": None, "train_s": 0.0, "wall_s": 0.0, "eval_s": 0.0, "run": [], "frac": []}
    if resume and last_ckpt.exists() and best_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        st = ck["state"]
        sampler.rng = np.random.RandomState(seed * 100003 + st["step"])
        log(f"[{name}] RESUMED at step {st['step']}/{steps} (best val {100 * st['best']['val_dice']:.2f} @ {st['best']['step']})")
    t_session, wall0 = time.perf_counter(), st["wall_s"]
    if st["best"] is None:
        t1 = time.perf_counter()
        v0 = val()
        st["eval_s"] += time.perf_counter() - t1
        st["best"] = {"val_dice": v0, "step": 0, "train_s": 0.0, "wall_s": 0.0}
        torch.save(copy.deepcopy(model.state_dict()), best_ckpt)
        st["hist"].append({"step": 0, "loss": np.nan, "photo": np.nan, "smooth": np.nan, "term": np.nan, "frac": np.nan,
                           "val_dice": v0, "train_s": 0.0, "wall_s": 0.0})
        log(f"[{name}] step 0 (zero-shot) val mean Dice {100 * v0:.2f}")
    from tqdm import tqdm
    bar = tqdm(total=steps, initial=st["step"], desc=name, leave=False, disable=not progress)
    while st["step"] < steps:
        step = st["step"] + 1
        model.train()
        freeze_bn(model)
        sync(device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        agg, fr = np.zeros(4), []
        for _ in range(accum):  # accum > 1 = same effective batch in several micro-batches (6 GB GPUs)
            x1, x2, reg = (t.to(device) for t in sampler.batch(micro))
            x1s, x2s = resize(x1, scale), resize(x2, scale)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                flows = forward_flows(model, x1s, x2s)
            loss, parts = sequence_loss_phys(flows, center(x1s), center(x2s), scale, gamma, w_charb, w_ssim,
                                             lambda_smooth, variant=variant, lam=lam, region=reg)
            scaler.scale(loss / accum).backward()
            agg += np.array([loss.item(), parts["photo"], parts["smooth"], parts["term"]]) / accum
            fr.append(frac_with_region(reg))
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sync(device)
        dt = time.perf_counter() - t0
        st["step"], st["train_s"] = step, st["train_s"] + dt
        if step > 1:
            timings.add(tkey, dt)
        st["run"].append(list(agg))
        st["frac"].append(float(np.mean(fr)))
        bar.update(1)
        if step % eval_every == 0 or step == steps:
            m = np.mean(st["run"], 0)
            frac = float(np.mean(st["frac"]))
            st["run"], st["frac"] = [], []
            t1 = time.perf_counter()
            v = val()
            st["eval_s"] += time.perf_counter() - t1
            st["wall_s"] = wall0 + (time.perf_counter() - t_session)
            st["hist"].append({"step": step, "loss": m[0], "photo": m[1], "smooth": m[2], "term": m[3], "frac": frac,
                               "val_dice": v, "train_s": st["train_s"], "wall_s": st["wall_s"]})
            if v > st["best"]["val_dice"]:
                st["best"] = {"val_dice": v, "step": step, "train_s": st["train_s"], "wall_s": st["wall_s"]}
                torch.save(copy.deepcopy(model.state_dict()), best_ckpt)
            log(f"[{name}] step {step}/{steps}: loss {m[0]:.4f} photo {m[1]:.4f} term {m[3]:.4f} (pairs with region {100 * frac:.0f}%) "
                f"val mean Dice {100 * v:.2f} (best {100 * st['best']['val_dice']:.2f} @ {st['best']['step']})")
            bar.set_postfix(val=f"{100 * v:.2f}")
            _write_curve(out_dir / f"{name}_curve.csv", st["hist"])
            tmp = last_ckpt.with_suffix(".pt.tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "state": st}, tmp)
            tmp.replace(last_ckpt)
    bar.close()
    st["wall_s"] = wall0 + (time.perf_counter() - t_session)
    _write_curve(out_dir / f"{name}_curve.csv", st["hist"])
    try:
        plot_curve(st["hist"], out_dir / f"{name}_curve.png")
    except Exception as e:  # noqa: BLE001 - a plotting problem must not lose a finished training
        log(f"[{name}] curve plot failed: {type(e).__name__}: {e}")
    fr = [h["frac"] for h in st["hist"] if np.isfinite(h["frac"])]
    return {"name": name, "variant": variant, "lam": lam, "best_val_dice": st["best"]["val_dice"], "best_step": st["best"]["step"],
            "steps": steps, "ckpt": str(best_ckpt), "ckpt_base": ckpt_name, "scale": scale, "batch_size": batch_size,
            "lr": lr, "lambda_smooth": lambda_smooth, "input_mode": input_mode, "accum": accum, "frac_pairs_with_region": float(np.mean(fr)) if fr else float("nan"),
            "train_s": st["train_s"], "wall_s": st["wall_s"], "eval_s_total": st["eval_s"],
            "time_to_best_wall_s": st["best"]["wall_s"], "time_to_best_train_s": st["best"]["train_s"],
            "peak_mem_train_gb": mem_gb(device), "curve": str(out_dir / f"{name}_curve.csv")}


def _write_curve(path, hist):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)


def load(ckpt_path, base_name, device):
    m = build_model(base_name, device=device)
    m.load_state_dict(torch.load(ckpt_path, map_location=device))
    return m.eval()


# ----------------------------------------------------------------------------- lambda calibration

@torch.no_grad()
def calibrate(cache, train_pids, ckpt_name, scale, device, amp, n_batches=16, batch_size=4, seed=0, lambda_smooth=0.05,
              w_charb=0.85, w_ssim=0.15, gamma=0.85, grids=None):
    """Ratio lam * L_term / L_photometric (iteration-weighted sums, both with the pilot's gamma weights) on a few TRAIN
    batches at the START of fine-tuning (zero-shot weights). Per value of each starting grid. For variant A only batches
    that contain at least one pair with a myocardium mask contribute (the rest have L_A = 0 by construction); the fraction
    of such pairs is reported."""
    grids = grids or {"A": LAMBDA_A0, "B": LAMBDA_B0}
    model = build_model(ckpt_name, device=device).eval()
    use_amp = amp and str(device).startswith("cuda")
    out = {}
    for variant in ("A", "B"):
        sampler = PairSampler(cache, train_pids, seed, inc_mode="mask" if variant == "A" else "off")
        ph, tm, fr = [], [], []
        for _ in range(n_batches):
            x1, x2, reg = (t.to(device) for t in sampler.batch(batch_size))
            x1s, x2s = resize(x1, scale), resize(x2, scale)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                flows = forward_flows(model, x1s, x2s)
            _, p = sequence_loss_phys(flows, x1s, x2s, scale, gamma, w_charb, w_ssim, lambda_smooth, variant=variant,
                                      lam=1.0, region=reg, track=True)
            fr.append(frac_with_region(reg))
            if variant == "A" and fr[-1] == 0:
                continue
            ph.append(p["wphoto"])
            tm.append(p["wterm"])
        mp, mt = float(np.mean(ph)) if ph else float("nan"), float(np.mean(tm)) if tm else float("nan")
        per_unit = mt / mp if mp else float("nan")  # ratio for lam = 1
        ratios = {f"{g:g}": g * per_unit for g in grids[variant]}
        mid = grids[variant][len(grids[variant]) // 2]
        new_grid, k = shift_grid(grids[variant], mid * per_unit, *RATIO_RANGE)
        out[variant] = {"L_photo_weighted": mp, "L_term_weighted_lam1": mt, "ratio_per_unit_lambda": per_unit,
                        "start_grid": grids[variant], "ratios_start_grid": ratios, "decades_shifted": k, "frozen_grid": new_grid,
                        "ratios_frozen_grid": {f"{g:g}": g * per_unit for g in new_grid}, "frac_pairs_with_region": float(np.mean(fr)),
                        "n_batches_used": len(ph)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--name", default=None)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--scale", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--variant", default="none", choices=["none", "A", "B"])
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-amp", action="store_true")
    a = ap.parse_args(argv)
    cache = Cache(a.cache)
    s = cache.splits
    name = a.name or (f"searaft_{a.variant}_{a.lam:g}" if a.variant != "none" else "searaft_ft")
    print(train(cache, s["train"], s["val"], a.out, name, a.ckpt, a.scale, a.steps, a.batch_size,
                eval_every=a.eval_every, device=resolve_device(a.device), amp=not a.no_amp, variant=a.variant, lam=a.lam))


if __name__ == "__main__":
    main()
