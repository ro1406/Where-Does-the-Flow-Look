"""Shared training harness for the three new baselines (CorrMLP, FSDiffReg, FlowReg).

  * step-based loop; validation mean Dice every `eval_every` steps (default ~5% of training);
  * keeps the best checkpoint (val only) and records TIME TO BEST and TOTAL time:
        train_s = sum of the optimisation steps only; wall_s = everything incl. validation passes;
  * measured per-unit timings go into `Timings` (first `discard` steps dropped: cudnn autotune / warm-up);
  * resumable: `<name>_last.pt` (models, optimisers, history, clocks) is rewritten at every evaluation and
    picked up on restart, so an interrupted 8 h job loses at most ~5% of its steps;
  * writes `<name>_curve.csv` and `<name>_curve.png`.
"""
import csv
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .common import log, seed_everything
from .methods import sync


def mem_gb(device):
    if str(device).startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 2 ** 30
    return float("nan")


def run_training(name, out_dir, total_steps, eval_every, step_fn, eval_fn, models, optimizers, device,
                 timings, seed=0, steps_per_epoch=None, discard=1, stream=None, resume=True,
                 progress=True, best_key="model", sel_label=""):
    """models / optimizers: dict name -> object with state_dict(); best checkpoint stores models[best_key].

    step_fn(i)-> dict of floats (must include 'loss'); i is 1-based. eval_fn() -> float val mean Dice.
    Returns the stats dict (also written to <out_dir>/<name>_stats.json by the caller)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last, best_ckpt = out_dir / f"{name}_last.pt", out_dir / f"{name}_best.pt"
    curve_csv = out_dir / f"{name}_curve.csv"
    st = {"step": 0, "history": [], "best": {"val_dice": -1.0, "step": 0, "train_s": 0.0, "wall_s": 0.0},
          "train_s": 0.0, "wall_s": 0.0, "eval_s": 0.0, "acc": {}}
    if resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        for k, m in models.items():
            m.load_state_dict(ck["models"][k])
        for k, o in optimizers.items():
            o.load_state_dict(ck["optimizers"][k])
        st = ck["state"]
        log(f"[{name}] RESUMED from step {st['step']}/{total_steps} (best val {100 * st['best']['val_dice']:.2f} "
            f"@ {st['best']['step']}, wall {st['wall_s'] / 60:.1f} min so far)")
    seed_everything(seed + st["step"])
    if stream is not None:
        stream.reseed(seed * 100003 + st["step"])
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t_session = time.perf_counter()
    wall0 = st["wall_s"]
    bar = tqdm(total=total_steps, initial=st["step"], desc=name, leave=False, disable=not progress)
    while st["step"] < total_steps:
        i = st["step"] + 1
        sync(device)
        t0 = time.perf_counter()
        losses = step_fn(i)
        sync(device)
        dt = time.perf_counter() - t0
        st["step"] = i
        st["train_s"] += dt
        if i > discard:
            timings.add(f"{name}_step" if not losses.get("phase", 1.0) == 0.0 else f"{name}_warm_step", dt)
        for k, v in losses.items():
            a = st["acc"].setdefault(k, [0.0, 0])
            a[0] += float(v)
            a[1] += 1
        bar.update(1)
        bar.set_postfix(loss=f"{losses['loss']:.4f}", best=f"{100 * max(st['best']['val_dice'], 0):.2f}")
        if i % eval_every == 0 or i == total_steps:
            t1 = time.perf_counter()
            val = float(eval_fn())
            sync(device)
            ev = time.perf_counter() - t1
            st["eval_s"] += ev
            st["wall_s"] = wall0 + (time.perf_counter() - t_session)
            rec = {"step": i, "epoch": (i / steps_per_epoch) if steps_per_epoch else float("nan"),
                   "val_dice": val, "train_s": st["train_s"], "wall_s": st["wall_s"], "eval_s": ev,
                   "peak_mem_gb": mem_gb(device)}
            for k, (s, n) in st["acc"].items():
                rec[f"train_{k}"] = s / max(n, 1)
            st["acc"] = {}
            if val > st["best"]["val_dice"]:
                st["best"] = {"val_dice": val, "step": i, "train_s": st["train_s"], "wall_s": st["wall_s"]}
                torch.save(models[best_key].state_dict(), best_ckpt)
            st["history"].append(rec)
            log(f"[{name}] step {i}/{total_steps}: train loss {rec.get('train_loss', float('nan')):.5f} "
                f"val mean Dice {100 * val:.2f} (best {100 * st['best']['val_dice']:.2f} @ {st['best']['step']}) "
                f"| train {st['train_s'] / 60:.1f} min, wall {st['wall_s'] / 60:.1f} min {sel_label}")
            _write_curve(curve_csv, st["history"])
            tmp = last.with_suffix(".pt.tmp")
            torch.save({"models": {k: m.state_dict() for k, m in models.items()},
                        "optimizers": {k: o.state_dict() for k, o in optimizers.items()}, "state": st}, tmp)
            tmp.replace(last)
    bar.close()
    st["wall_s"] = wall0 + (time.perf_counter() - t_session)
    plot_curve(curve_csv, out_dir / f"{name}_curve.png", name)
    return {"name": name, "steps": total_steps, "steps_per_epoch": steps_per_epoch,
            "epochs": (total_steps / steps_per_epoch) if steps_per_epoch else None,
            "best_val_dice": st["best"]["val_dice"], "best_step": st["best"]["step"],
            "time_to_best_wall_s": st["best"]["wall_s"], "time_to_best_train_s": st["best"]["train_s"],
            "train_s": st["train_s"], "wall_s": st["wall_s"], "eval_s_total": st["eval_s"],
            "peak_mem_train_gb": mem_gb(device), "ckpt": str(best_ckpt), "curve": str(curve_csv)}


def _write_curve(path, history):
    keys = []
    for r in history:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(history)


def plot_curve(csv_path, png_path, title):
    """Two panels (no dual axis): training loss, validation mean Dice with the best step marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    if not rows:
        return
    step = np.array([float(r["step"]) for r in rows])
    loss = np.array([float(r.get("train_loss", "nan")) for r in rows])
    val = 100 * np.array([float(r["val_dice"]) for r in rows])
    ink, mute, grid = "#1f2933", "#6b7785", "#e4e7eb"
    series = "#2a6fdb"
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for a in ax:
        a.grid(color=grid, linewidth=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(mute)
        a.tick_params(colors=mute, labelsize=8)
        a.set_xlabel("training step", color=mute, fontsize=8)
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax[0].plot(step, loss, color=series, linewidth=1.6, marker="o", markersize=3)
    ax[0].set_title("train loss (mean since last evaluation)", color=ink, fontsize=9, loc="left")
    ax[1].plot(step, val, color=series, linewidth=1.6, marker="o", markersize=3)
    b = int(np.nanargmax(val))
    ax[1].scatter([step[b]], [val[b]], s=36, color=series, edgecolor="white", linewidth=1.5, zorder=3)
    ax[1].annotate(f"best {val[b]:.2f} @ {int(step[b])}", (step[b], val[b]), textcoords="offset points",
                   xytext=(6, -12), fontsize=8, color=ink)
    ax[1].set_title("validation mean Dice (%)", color=ink, fontsize=9, loc="left")
    fig.suptitle(title, color=ink, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(png_path, dpi=130)
    plt.close(fig)
