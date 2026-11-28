"""summary.md / timings.csv for the new-baselines run (CorrMLP, FSDiffReg, FlowReg + pilot results)."""
import csv
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from . import GROUPS
from .report import mean, ms

ORDER = ["identity", "farneback", "voxelmorph", "searaft_zs", "searaft_ft", "corrmlp", "fsdiffreg",
         "flowreg_1step", "flowreg_2steps", "flowreg_10steps"]
NEW_METHODS = ["corrmlp", "fsdiffreg", "flowreg_1step", "flowreg_2steps", "flowreg_10steps"]
# Reference only (FlowReg paper, arXiv 2603.01073 Table 1, ACDC ES->ED mean Dice %, their protocol)
PUBLISHED = {"voxelmorph": 74.88, "corrmlp": 83.88, "fsdiffreg": 81.06,
             "flowreg_1step": 82.94, "flowreg_2steps": 84.27, "flowreg_10steps": 84.68}
PUBLISHED_NOTE = ("Published = FlowReg paper (arXiv 2603.01073) Table 1, ACDC ES->ED, their own retraining/protocol. "
                  "VoxelMorph 74.88, CorrMLP 83.88, FSDiffReg 81.06 and FlowReg-10 84.68 were given in the brief; the "
                  "FlowReg 1-/2-step values (82.94 / 84.27) were read from the arXiv v2 HTML and are not independently verified.")
# schedules that scale with the number of training patients when the training set grows from 90 to ~108 (5-fold CV)
SCALES_WITH_N = {"voxelmorph": True, "searaft_ft": False, "corrmlp": False, "fsdiffreg": True, "flowreg": True}
TS = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\] (.*)$")


def _ts(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def hms(s):
    if s is None or not np.isfinite(s):
        return "n/a"
    s = int(round(s))
    h, r = divmod(s, 3600)
    m, sec = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{sec:02d}s"


# ----------------------------------------------------------------------------- pilot (existing five methods)

def parse_pilot_log(log_text, sel, n_train=90):
    """Training time of the pilot's VoxelMorph (selected lambda) and SEA-RAFT fine-tune from run_log.txt."""
    lines = [(m.group(1), m.group(2)) for m in (TS.match(l) for l in log_text.splitlines()) if m]
    out = {}
    start = {}
    for t, msg in lines:
        mm = re.match(r"--- stage (\w+): start", msg)
        if mm and mm.group(1) not in start:
            start[mm.group(1)] = _ts(t)
    # --- VoxelMorph
    try:
        groups, order = {}, []
        for t, msg in lines:
            mm = re.match(r"vxm (lam[\d.eE+-]+) epoch (\d+):", msg)
            if mm:
                if mm.group(1) not in groups:
                    groups[mm.group(1)] = []
                    order.append(mm.group(1))
                groups[mm.group(1)].append((int(mm.group(2)), _ts(t)))
        tag = f"lam{sel['voxelmorph']['lam']:g}"
        i = order.index(tag)
        t0 = start["voxelmorph"] if i == 0 else groups[order[i - 1]][-1][1]
        eps = groups[tag]
        best = [t for e, t in eps if e == sel["voxelmorph"]["epoch"]][0]
        n_ep = eps[-1][0]
        out["voxelmorph"] = {"train_wall_s": (eps[-1][1] - t0).total_seconds(),
                             "time_to_best_s": (best - t0).total_seconds(), "steps": n_ep * 2 * n_train,
                             "epochs": n_ep, "note": f"selected lam={sel['voxelmorph']['lam']:g}, best epoch "
                             f"{sel['voxelmorph']['epoch']}; batch 1, AMP; both directions (2 x {n_train} pairs/epoch)"}
    except Exception as e:  # noqa: BLE001
        out["voxelmorph"] = {"error": f"{type(e).__name__}: {e}"}
    # --- SEA-RAFT fine-tune
    try:
        st = [(int(m.group(1)), _ts(t)) for t, msg in lines for m in [re.match(r"finetune step (\d+):", msg)] if m]
        best = [t for s, t in st if s == sel["searaft_ft"]["best_step"]][0]
        out["searaft_ft"] = {"train_wall_s": (st[-1][1] - start["searaft_ft"]).total_seconds(),
                             "time_to_best_s": (best - start["searaft_ft"]).total_seconds(),
                             "steps": st[-1][0], "epochs": None,
                             "note": f"batch {sel['searaft_ft'].get('batch_size')}, AMP; best step "
                                     f"{sel['searaft_ft']['best_step']}; uses train 4D cine pairs, not only ED/ES"}
    except Exception as e:  # noqa: BLE001
        out["searaft_ft"] = {"error": f"{type(e).__name__}: {e}"}
    return out


def load_pilot(pilot_out):
    """-> dict(test_rows, val_rows, state, gpu, training{...}) or None if the pilot output is not there."""
    from evaluate import read_rows
    from .common import read_json
    p = Path(pilot_out) if pilot_out else None
    if p is None or not (p / "results_test.csv").exists():
        return None
    state = read_json(p / "state.json") if (p / "state.json").exists() else {}
    env = (p / "env.txt").read_text(encoding="utf-8") if (p / "env.txt").exists() else ""
    gpu = next((l.split(":", 1)[1].strip() for l in env.splitlines() if l.startswith("gpu0")), "n/a")
    log_p = p / "run_log.txt"
    sel = state.get("selections", {})
    n_train = 90
    if (p / "splits.json").exists():
        n_train = len(read_json(p / "splits.json")["train"])
    training = parse_pilot_log(log_p.read_text(encoding="utf-8"), sel, n_train) if log_p.exists() and sel else {}
    return {"test_rows": read_rows(p / "results_test.csv"),
            "val_rows": read_rows(p / "results_val.csv") if (p / "results_val.csv").exists() else [],
            "state": state, "gpu": gpu, "training": training, "env": env, "n_train": n_train}


# ----------------------------------------------------------------------------- tables

def by_method(rows):
    out = {}
    for r in rows:
        out.setdefault(r["method"], []).append(r)
    return out


def combined_table(test_rows):
    bm = by_method(test_rows)
    head = ("| Method | Mean Dice ± SD | Foreground Dice | RV | Myo | LV | HD95 RV / Myo / LV (mm) | % det J ≤ 0 (2D) | "
            "STD det J (2D) | % det J ≤ 0 (3D) | STD det J (3D) | Inference s / volume | *Published mean Dice (reference only)* |")
    L = [head, "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in ORDER:
        rs = bm.get(m, [])
        if not rs:
            continue
        hd = " / ".join(f"{mean(rs, k, 1.0):.1f}" for k in ("hd95_RV", "hd95_Myo", "hd95_LV"))
        pub = f"*{PUBLISHED[m]:.2f}*" if m in PUBLISHED else ""
        L.append(f"| {m} | {ms(rs, 'dice_mean')} | {ms(rs, 'dice_fg')} | {mean(rs, 'dice_RV'):.2f} | "
                 f"{mean(rs, 'dice_Myo'):.2f} | {mean(rs, 'dice_LV'):.2f} | {hd} | {mean(rs, 'pct_nonpos_jac_2d', 1.0):.3f} | "
                 f"{mean(rs, 'std_jac_2d', 1.0):.3f} | {mean(rs, 'pct_nonpos_jac_3d', 1.0):.3f} | "
                 f"{mean(rs, 'std_jac_3d', 1.0):.3f} | {float(np.median([r['runtime_s'] for r in rs])):.3f} | {pub} |")
    return "\n".join(L)


def infer_time(rows, m):
    rs = by_method(rows).get(m, [])
    return float(np.median([r["runtime_s"] for r in rs])) if rs else float("nan")


def timing_rows(train_stats, pilot, new_rows, gpu_new):
    """One dict per trained method (pilot's two trained methods from its log; new ones from this run)."""
    rows = []
    if pilot:
        for m in ("voxelmorph", "searaft_ft"):
            t = pilot["training"].get(m, {})
            rows.append({"method": m, "source": "pilot run_log.txt", "train_wall_s": t.get("train_wall_s", float("nan")),
                         "train_only_s": float("nan"), "time_to_best_s": t.get("time_to_best_s", float("nan")),
                         "steps": t.get("steps"), "epochs": t.get("epochs"), "peak_mem_gb": float("nan"),
                         "infer_s_per_vol": infer_time(pilot["test_rows"], m), "gpu": pilot["gpu"],
                         "note": t.get("note", t.get("error", ""))})
    for m, label in (("corrmlp", "corrmlp"), ("fsdiffreg", "fsdiffreg"), ("flowreg", "flowreg")):
        s = train_stats.get(m)
        if not s:
            continue
        inf = {"flowreg": " / ".join(f"{infer_time(new_rows, k):.3f}" for k in ("flowreg_1step", "flowreg_2steps", "flowreg_10steps"))}
        rows.append({"method": label, "source": "this run", "train_wall_s": s["wall_s"], "train_only_s": s["train_s"],
                     "time_to_best_s": s["time_to_best_wall_s"], "steps": s["steps"], "epochs": s.get("epochs"),
                     "peak_mem_gb": s.get("peak_mem_gb", float("nan")),
                     "infer_s_per_vol": inf.get(m, infer_time(new_rows, m)), "gpu": gpu_new,
                     "note": s.get("note", "")})
    return rows


def write_timings_csv(path, rows):
    keys = ["method", "source", "train_wall_s", "train_only_s", "time_to_best_s", "steps", "epochs", "peak_mem_gb",
            "infer_s_per_vol", "gpu", "note"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items() if k in keys})


def timing_table(rows, smoke):
    L = ["| Method | Train total (wall, incl. val passes) | Train steps only | Time to best checkpoint | Iterations (steps) | Epochs | "
         "Peak GPU mem (GB) | Inference s / volume | GPU | Source / note |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        peak = (f"{r['peak_mem_gb']:.2f}" if np.isfinite(r["peak_mem_gb"]) else
                "n/a (CPU run)" if r["gpu"] == "CPU" else "n/a (not logged)")
        ep = "n/a" if r["epochs"] is None else f"{r['epochs']:.0f}"
        inf = r["infer_s_per_vol"] if isinstance(r["infer_s_per_vol"], str) else f"{r['infer_s_per_vol']:.3f}"
        L.append(f"| {r['method']} | {hms(r['train_wall_s'])} | {hms(r['train_only_s'])} | {hms(r['time_to_best_s'])} | "
                 f"{r['steps'] if r['steps'] is not None else 'n/a'} | {ep} | {peak} | {inf} | {r['gpu']} | "
                 f"{r['source']}{'; ' + r['note'] if r['note'] else ''} |")
    if smoke:
        L.append("\n*SMOKE RUN: new-method rows are 8-step toy trainings; use the projected full-run numbers below.*")
    return "\n".join(L)


# ----------------------------------------------------------------------------- 5-fold CV projection

def cv_projection(trows, pilot, new_rows, n_args, score_s, full_override=None, n_fold_test=30, ratio=1.2):
    """Estimate (from measured single-run times) the cost of 5-fold CV over all 150 patients.

    Per fold: train on ~108 patients (+12 val), test on 30. Epoch-defined schedules (VoxelMorph, FSDiffReg,
    FlowReg) are scaled by `ratio` = 108/90 = 1.2; fixed-step schedules (SEA-RAFT fine-tune, CorrMLP 1000
    steps/epoch) are not. Inference + HD95 scoring for the 30 test patients is added per method."""
    full_override = full_override or {}
    T = {r["method"]: full_override.get(r["method"], r["train_wall_s"]) for r in trows}
    inf = {m: infer_time(pilot["test_rows"], m) for m in ("voxelmorph", "searaft_ft")} if pilot else {}
    for m in ("corrmlp", "fsdiffreg", "flowreg_1step", "flowreg_2steps", "flowreg_10steps"):
        inf[m] = infer_time(new_rows, m)
    classical = 0.0
    if pilot:
        st = pilot["state"].get("stages", {})
        classical = sum(st.get(s, {}).get("elapsed_s", 0.0) for s in ("identity", "farneback", "searaft_zs"))
    lines, per = [], {}
    for m, t in T.items():
        if not np.isfinite(t):
            continue
        scale = ratio if SCALES_WITH_N.get(m, False) else 1.0
        per[m] = t * scale
    infer_total = n_fold_test * (sum(v for v in inf.values() if np.isfinite(v)) + score_s * len(inf))
    a = sum(per.values()) + infer_total + classical
    ft_t = per.get("searaft_ft", float("nan"))
    b = a + (6 * ft_t if np.isfinite(ft_t) else float("nan"))
    L = ["| Scenario | Per fold | 5 folds |", "|---|---|---|",
         f"| (a) all methods, one configuration each | {hms(a)} | {hms(5 * a)} ({5 * a / 86400:.1f} days) |",
         f"| (b) = (a) + 3-value λ sweep for SEA-RAFT's two loss variants (6 extra fine-tunes per fold) | {hms(b)} | "
         f"{hms(5 * b)} ({5 * b / 86400:.1f} days) |"]
    comp = ["Per-fold components in (a):"] + [f"- {m}: {hms(v)}{' (x1.2 for the larger training set)' if SCALES_WITH_N.get(m) else ''}" for m, v in per.items()]
    comp.append(f"- inference + scoring of {n_fold_test} test patients for all {len(inf)} trained-model settings: {hms(infer_total)}")
    comp.append(f"- classical / zero-shot selection stages (identity, Farnebäck, SEA-RAFT zero-shot) from the pilot: {hms(classical)}")
    sens = []
    cm = next((r for r in trows if r["method"] == "corrmlp"), None)
    if cm and cm["steps"]:
        per_step = full_override.get("corrmlp", cm["train_wall_s"]) / max(
            n_args.get("corrmlp_total_steps", cm["steps"]), 1)
        alt_steps = 100 * 108  # 100 passes over ~108 patients (FlowReg-paper style budget)
        alt = a - per["corrmlp"] + per_step * alt_steps
        sens.append(f"Sensitivity: if CorrMLP used a 100-pass budget (FlowReg-paper style, ~{alt_steps} steps) instead of the "
                    f"official 100 x 1000 steps, scenario (a) would be {hms(alt)} per fold ({hms(5 * alt)} for 5 folds).")
    note = ("*Estimate from measured single-run times (pilot VoxelMorph / SEA-RAFT numbers come from its log on its "
            "own GPU; new-method numbers from this run's GPU, so the sum mixes GPUs when those differ). Folds can run "
            "in parallel only if several GPUs are free; nothing here assumes that.*")
    return "\n".join(L + [""] + comp + [""] + sens + ["", note])


# ----------------------------------------------------------------------------- deviations / surprises

def deviations(cfg, spe, train_stats):
    fr = train_stats.get("flowreg", {})
    return f"""**Preprocessing / data (all three methods)** - we use OUR cache for every method, as required:
- Grid 1.5 x 1.5 x 3.15 mm, 128 x 128 x 32 (the repos' own ACDC loaders differ: they take pre-resampled files and centre-crop; FSDiffReg/FlowReg normalise each volume by `(x-min)/std`, rescale to [0,1] and (FSDiffReg) map to [-1,1]). Ours: per-volume 1st-99th percentile clip to [0,1]; FSDiffReg gets `2x-1` as its official 'centered' convention requires, CorrMLP/FlowReg get [0,1] as in their code.
- Augmentation: ours (random H/W flips + in-plane rot90, identical for both images of a pair, as the VoxelMorph pilot). Official: CorrMLP none; FSDiffReg flip / flip / transpose; FlowReg flip / flip / rot90 (FlowReg paper: "flips and 90-degree rotations, following FSDiffReg").
- Training pairs: ES -> ED only (fixed = ED, moving = ES), i.e. the evaluation direction, like the official one-direction-per-model training. The pilot's VoxelMorph trained on both directions (2 x 90 pairs per epoch) and SEA-RAFT fine-tuning also used the 4D cine frames of the train patients; the new methods see only the 90 ED/ES pairs.
- No masks in any loss (all three official methods are unsupervised): no deviation.

**Training schedule** (official defaults; step = one optimiser update):
- CorrMLP: official repo = {cfg['corrmlp_epochs']} epochs x {cfg['corrmlp_steps_per_epoch']} steps, batch 1, Adam 1e-4, NCC(9) + 1.0 x grad-L2 = **{cfg['corrmlp_total_steps']} steps**. The FlowReg paper retrained CorrMLP with "100 epochs" of its own loader (one epoch = one pass over the 90 pairs, i.e. 9 000 steps, early stopping patience 10), so the published CorrMLP/FlowReg numbers used a ~11x smaller budget. Use `--corrmlp-steps-per-epoch 90` to reproduce that budget.
- FSDiffReg: {cfg['fsdiffreg_epochs']} epochs x {spe.get('fsdiffreg', '?')} pairs (batch 1) = **{cfg['fsdiffreg_total_steps']} steps**, Adam 2e-4 (betas 0.5/0.999), 2000-step linear schedule, loss weights 20/20/1 (official json).
- FlowReg: {cfg['flowreg_epochs']} epochs x {spe.get('flowreg', '?')} steps = **{cfg['flowreg_total_steps']} steps**, batch {cfg['flowreg_batch_size']}, warmup {cfg['flowreg_warmup_steps']} steps (= 2 epochs), Adam 1e-4, EMA 0.99, grad-clip 1.0. The paper says batch size 1; `flowreg/train.yaml` says 4 (we follow the paper; override with `--flowreg-batch-size 4`).
- **No early stopping** in any of the three (CorrMLP-official has none; FlowReg paper/repo uses patience 10 on per-epoch val). Instead validation Dice is measured every {cfg['n_evals']}th of training and the best checkpoint is kept; total training time is therefore the full schedule and "time to best" is reported separately.
- Precision: fp32 (official); the pilot's VoxelMorph / SEA-RAFT used AMP fp16, which flatters their timings.
- Gradient checkpointing stays on (official `use_checkpoint=True` for CorrMLP and FlowReg): slower than without, but it is the official memory/speed trade-off. Batch size 1 everywhere fits 8 GB in principle; the smoke run prints the measured peak.

**Inference**
- CorrMLP: one forward pass; no padding needed (32 x 128 x 128 is divisible by the 3 pooling stages, 8; the multi-window MLPs pad internally).
- FSDiffReg: official inference = ONE network evaluation at t = 0 with the clean fixed image in the 'noisy' slot (no sampling loop); the 2000-step diffusion schedule is used only in training.
- FlowReg: the authors' own `Sampler` (unmodified, imported from `flowreg/test.py`) with the settings of their example script / paper default: SDE eta = 5, initial guess, Heun corrector, NCC(win 7) + grad-L2 guidance with weight 0.05, noise seed 0 per volume. The paper does not state the sampler setting of the 1- and 2-step rows of its Table 1; we use the same setting for N = 1, 2, 10 (each N is a separate run of the sampler, output of the last step). Checkpoint chosen on val mean Dice of the {fr.get('select_steps', 10)}-step setting.
  Note: the repo's in-training validation `sample()` differs from its test `Sampler` (no x5 noise scale, no guidance, no initial guess); we select with the test sampler so selection matches what is reported.

**Code changes to the vendored repos (in memory only; third_party/ is byte-identical to upstream)**
- FSDiffReg hard-codes `cuda:0` in `Dense3DSpatialTransformer` (6 places) and `crossCorrelation3D` (1): replaced by the run device (`sa/vendor.py`).
- FlowReg `utils/losses.py` and `flowreg/test.py`: only the imports of the dataset/metrics packages are stubbed (MONAI, SimpleITK not needed).
- CorrMLP: no change.
"""


def surprises(new_rows, all_rows, pilot_state, smoke=False):
    bm = by_method(all_rows)
    m = {k: mean(v, "dice_mean") for k, v in bm.items()}
    out = ["The brief's FlowReg link (`github.com/IAMLAB-TMU/FlowReg`) is a different, 2021 TensorFlow optical-flow method (Mocanu et al.); "
           "the repo linked from the arXiv 2603.01073 abstract is `github.com/mathpluscode/FlowReg` and is what was vendored.",
           "FSDiffReg's official repository ships no LICENSE file; CorrMLP is GPL-3.0 (copyleft if this project is ever distributed); FlowReg is MIT.",
           "FlowReg's paper and `train.yaml` disagree on batch size (1 vs 4); the repo's training loss also computes l_fm_mse / l_fm_ncc but does not optimise them."]
    if smoke:  # toy trainings: result-based flags would only be noise
        return out + ["(result-based flags such as 'below identity' or 'far from published' are skipped in SMOKE mode)"]
    for k in NEW_METHODS:
        if k in m and "identity" in m and m[k] <= m["identity"] + 1.0:
            out.append(f"{k} barely beats / does not beat identity ({m[k]:.2f} vs {m['identity']:.2f}): check direction and training.")
        if k in m and k in PUBLISHED and abs(m[k] - PUBLISHED[k]) > 3:
            out.append(f"{k}: our test Dice {m[k]:.2f} differs from the published {PUBLISHED[k]:.2f} by more than 3 points "
                       "(protocols differ; our VoxelMorph was +5.7 above its published number).")
    f = [m.get(f"flowreg_{n}") for n in ("1step", "2steps", "10steps")]
    if all(x is not None and np.isfinite(x) for x in f) and not (f[0] <= f[1] <= f[2] + 0.2):
        out.append(f"FlowReg refinement is not monotone in steps (1/2/10: {f[0]:.2f} / {f[1]:.2f} / {f[2]:.2f}); the paper reports a monotone gain.")
    for k, rs in bm.items():
        j = mean(rs, "pct_nonpos_jac_3d", 1.0)
        if k in NEW_METHODS and np.isfinite(j) and j > 1.0:
            out.append(f"{k}: {j:.2f}% of voxels have det J <= 0 (3D) - heavy folding.")
    ref = pilot_state.get("controls", {}).get("C3 protocol anchor", {})
    if ref.get("status") == "FAIL":
        out.append("The pilot's own control C3 (our VoxelMorph in [70, 80]) FAILED on the high side (80.55); this run does not re-judge it, but "
                   "all comparisons are to our protocol, not to the published numbers.")
    return out


# ----------------------------------------------------------------------------- summary

def write_summary(path, ctx):
    new = ctx["new_test_rows"]
    allr = ctx["all_test_rows"]
    smoke = ctx["smoke"]
    tr = ctx["timing_rows"]
    sel = "\n".join(f"- **{k}**: best step {v['best_step']} of {v['steps']} (val mean Dice {100 * v['val_dice']:.2f} at the "
                    f"selection setting), batch {v['batch_size']}, lr {v['lr']}" for k, v in ctx["selections"].items())
    md = f"""# Baselines timing run: CorrMLP, FSDiffReg, FlowReg on ACDC ES→ED{' (SMOKE RUN: numbers are NOT meaningful)' if smoke else ''}

Same cache, same splits, same warping / metric code (`evaluate.py`) for every method. Pilot rows (identity, Farnebäck, VoxelMorph,
SEA-RAFT zero-shot / fine-tuned) are read from the pilot's `results_test.csv` and were not rerun.

## Test results, all methods (Dice in %; {len(by_method(allr).get('identity', []))} test patients for the pilot rows, {len(by_method(new).get('corrmlp', []))} for the new rows)
{combined_table(allr)}

{PUBLISHED_NOTE}
Folding: 2D columns = in-plane 2D Jacobian per slice (same footing for every method); 3D columns = full 3D Jacobian (3D methods only).
Inference time = median seconds per test volume incl. host↔device copies (FlowReg: one row per number of refinement steps; the pilot methods ran with AMP).

## Timing, all trained methods
{timing_table(tr, smoke)}

## 5-fold cross-validation cost projection (ESTIMATE from measured single-run times)
{ctx['cv_md']}

## Deviations from the official repos, and what is not identical to the published setting
{ctx['deviations']}

## Anything surprising
{chr(10).join('- ' + s for s in ctx['surprises'])}

## W3 myocardium-proxy check (unsupervised, intensity only, train/val only)
{ctx['w3_md']}

Example overlays: `fig_w3_proxy.png`; full grid incl. per slice position and per disease group: `w3_proxy_grid.csv`.

## Selected on the validation set
{sel}

## Environment and vendored commits
```
{ctx['env']}
```
Vendored: {', '.join(f'{k} {v[:9]}' for k, v in ctx['commits'].items())}

## Files
results_val.csv, results_test.csv (pilot + new, one row per patient x method), results_test_new_only.csv, timings.csv,
<method>_curve.csv/.png (training curves), flows/ (ED→ES float16, all test patients: new methods; the five pilot methods only if the optional export_old_flows stage was run),
fig_w3_proxy.png, w3_proxy_grid.csv, config.json, env.txt, run_log.txt, state.json, RUN_ON_REMOTE.md
"""
    Path(path).write_text(md, encoding="utf-8")
    return md
