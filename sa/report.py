"""summary.md, figures, decision."""
from pathlib import Path

import numpy as np

from . import GROUPS, SEARAFT_DIR

METHODS = ["identity", "farneback", "voxelmorph", "searaft_zs", "searaft_ft"]
PUBLISHED = {  # FlowReg arXiv 2603.01073 Table 1, ACDC ES->ED, mean Dice (%). REFERENCE ONLY.
    "VoxelMorph (published)": 74.88, "CorrMLP (published)": 83.88, "FlowReg (published)": 84.68}

DECISION_TABLE = """| Outcome | Condition | Meaning |
|---|---|---|
| **STOP** | Any control C1-C4 fails | Fix the bug before reading results |
| **GO** | `searaft_ft` test mean Dice >= our VoxelMorph test mean Dice - 1.0 | Proceed to the full project |
| **RECONSIDER** | Otherwise | Consider the backup idea |"""


def _vals(rows, key, scale=1.0):
    v = np.array([r.get(key, np.nan) for r in rows], dtype=float) * scale
    return v[np.isfinite(v)]


def ms(rows, key, scale=100.0, nd=2):
    v = _vals(rows, key, scale)
    if len(v) == 0:
        return "n/a"
    return f"{v.mean():.{nd}f} ± {v.std():.{nd}f}"


def mean(rows, key, scale=100.0):
    v = _vals(rows, key, scale)
    return float(v.mean()) if len(v) else float("nan")


def by_method(rows):
    out = {}
    for r in rows:
        out.setdefault(r["method"], []).append(r)
    return out


def decide(controls, test_rows):
    bm = by_method(test_rows)
    failed = [k for k, c in controls.items() if c.get("status") == "FAIL"]
    ft = mean(bm.get("searaft_ft", []), "dice_mean")
    vx = mean(bm.get("voxelmorph", []), "dice_mean")
    if failed:
        return "STOP", f"STOP: control(s) {', '.join(failed)} failed. Fix before reading results."
    if not (np.isfinite(ft) and np.isfinite(vx)):
        return "INCOMPLETE", "INCOMPLETE: test results missing for searaft_ft or voxelmorph."
    if ft >= vx - 1.0:
        return "GO", f"GO: searaft_ft {ft:.2f} >= voxelmorph {vx:.2f} - 1.0"
    return "RECONSIDER", f"RECONSIDER: searaft_ft {ft:.2f} < voxelmorph {vx:.2f} - 1.0"


def headline_table(test_rows):
    bm = by_method(test_rows)
    lines = ["| Method | Mean Dice | Foreground Dice | RV | Myo | LV | HD95 RV / Myo / LV (mm) | "
             "% det J <= 0 (2D) | STD det J (2D) | % det J <= 0 (3D) | STD det J (3D) | Runtime / vol (s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
        rs = bm.get(m, [])
        if not rs:
            continue
        hd = " / ".join(f"{mean(rs, k, 1.0):.1f}" for k in ("hd95_RV", "hd95_Myo", "hd95_LV"))
        lines.append(f"| {m} | {ms(rs, 'dice_mean')} | {ms(rs, 'dice_fg')} | {mean(rs, 'dice_RV'):.2f} | "
                     f"{mean(rs, 'dice_Myo'):.2f} | {mean(rs, 'dice_LV'):.2f} | {hd} | "
                     f"{mean(rs, 'pct_nonpos_jac_2d', 1.0):.3f} | {mean(rs, 'std_jac_2d', 1.0):.3f} | "
                     f"{mean(rs, 'pct_nonpos_jac_3d', 1.0):.3f} | {mean(rs, 'std_jac_3d', 1.0):.3f} | "
                     f"{mean(rs, 'runtime_s', 1.0):.3f} |")
    for k, v in PUBLISHED.items():
        lines.append(f"| *{k}* | *{v:.2f}* (reference only) | | | | | | | | | | |")
    return "\n".join(lines)


def short_table(test_rows):
    bm = by_method(test_rows)
    return "\n".join(f"{m}: {mean(bm[m], 'dice_mean'):.2f}" for m in METHODS if m in bm)


def breakdown_tables(test_rows):
    bm = by_method(test_rows)
    g = ["| Method | " + " | ".join(GROUPS) + " |", "|---" * (len(GROUPS) + 1) + "|"]
    p = ["| Method | base | mid | apex |", "|---|---|---|---|"]
    for m in METHODS:
        rs = bm.get(m, [])
        if not rs:
            continue
        g.append(f"| {m} | " + " | ".join(
            f"{mean([r for r in rs if r['group'] == gr], 'dice_mean'):.2f}" for gr in GROUPS) + " |")
        p.append(f"| {m} | " + " | ".join(f"{mean(rs, 'dice_mean_' + pos):.2f}" for pos in ("base", "mid", "apex")) + " |")
    return "\n".join(g), "\n".join(p)


def surprises(test_rows, val_sel):
    bm = by_method(test_rows)
    out = []
    m = {k: mean(v, "dice_mean") for k, v in bm.items()}
    if "searaft_zs" in m and "farneback" in m and m["searaft_zs"] < m["farneback"]:
        out.append(f"SEA-RAFT zero-shot ({m['searaft_zs']:.2f}) is below Farneback ({m['farneback']:.2f}).")
    if "searaft_ft" in m and "searaft_zs" in m and m["searaft_ft"] < m["searaft_zs"]:
        out.append("Fine-tuning did not improve test mean Dice over zero-shot.")
    for k, rs in bm.items():
        f = mean(rs, "pct_nonpos_jac_2d", 1.0)
        if f > 1.0:
            out.append(f"{k}: {f:.2f}% of pixels have det J <= 0 (in-plane) - heavy folding.")
        a, b = mean(rs, "dice_mean_apex"), mean(rs, "dice_mean_mid")
        if k != "identity" and np.isfinite(a) and np.isfinite(b) and b - a > 10:
            out.append(f"{k}: apex Dice ({a:.1f}) is >10 points below mid ({b:.1f}); "
                       "consistent with through-plane motion that 2D methods cannot model." if k != "voxelmorph"
                       else f"{k}: apex Dice ({a:.1f}) >10 points below mid ({b:.1f}).")
    if "identity" in m and "voxelmorph" in m and m["voxelmorph"] - m["identity"] < 3:
        out.append("VoxelMorph barely beats identity: check training.")
    return out or ["Nothing flagged automatically."]


def write_summary(path, ctx):
    t = ctx["test_rows"]
    g, p = breakdown_tables(t)
    ctrl = ["| Control | Status | Detail |", "|---|---|---|"]
    for k, c in ctx["controls"].items():
        ctrl.append(f"| {k} | **{c['status']}** | {c['detail']} |")
    sel = "\n".join(f"- **{k}**: {v}" for k, v in ctx["selections"].items())
    md = f"""# SEA-RAFT on ACDC: pilot summary{' (SMOKE RUN: numbers are NOT meaningful)' if ctx['smoke'] else ''}

## Decision
**{ctx['decision'][1]}**

Pre-registered rule:

{DECISION_TABLE}

## Controls
{chr(10).join(ctrl)}

## Test set results ({len(by_method(t).get('identity', []))} patients, mean ± SD over patients, Dice in %)
{headline_table(t)}

Published numbers are from the FlowReg paper (arXiv 2603.01073, Table 1) and are **reference only**;
only our own VoxelMorph rerun anchors protocol comparability (C3).

{ctx['folding_note']}

## Breakdown by disease group (test mean Dice, %)
{g}

## Breakdown by slice position (test mean Dice, %; thirds of the slices containing the ED heart mask)
{p}

## Hyperparameters selected on the validation set
{sel}

## Data
- Counts: {ctx['counts']}
- Grid: 1.5 x 1.5 x 3.15 mm, 128 x 128 x 32, center crop/pad around the **image center** (FlowReg says only "center-cropped").
- Intensity: per-volume 1st-99th percentile clip to [0, 1].
- Direction: flow predicted with image1 = ED, image2 = ES; the ES mask is warped into the ED frame
  with warped_ES(x) = ES(x + u(x)) (one-hot -> trilinear grid_sample -> argmax, same code for every method).
- 2D methods run slice by slice (dz = 0): through-plane motion is not modelled.

## Anything surprising
{chr(10).join('- ' + s for s in surprises(t, ctx['selections']))}

## Environment
```
{ctx['env']}
```
Checkpoints: {ctx.get('ckpt_info', '')}

## Files
results_val.csv, results_test.csv, splits.json, config.json, env.txt, run_log.txt, finetune_curve.csv/.png,
fig_examples.png, fig_dice_by_group.png, fig_dice_by_position.png, flows/ (5 test patients, .npz)
"""
    Path(path).write_text(md, encoding="utf-8")
    return md


# ----------------------------------------------------------------------------- figures

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_breakdowns(test_rows, out_dir):
    plt = _plt()
    bm = by_method(test_rows)
    ms_ = [m for m in METHODS if m in bm]
    for name, cats, key in (("fig_dice_by_group.png", GROUPS, None),
                            ("fig_dice_by_position.png", ["base", "mid", "apex"], "pos")):
        fig, ax = plt.subplots(figsize=(9, 4))
        w = 0.8 / max(len(ms_), 1)
        for i, m in enumerate(ms_):
            if key is None:
                vals = [mean([r for r in bm[m] if r["group"] == c], "dice_mean") for c in cats]
            else:
                vals = [mean(bm[m], f"dice_mean_{c}") for c in cats]
            ax.bar(np.arange(len(cats)) + i * w, vals, w, label=m)
        ax.set_xticks(np.arange(len(cats)) + w * (len(ms_) - 1) / 2)
        ax.set_xticklabels(cats)
        ax.set_ylabel("test mean Dice (%)")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8, ncol=len(ms_), loc="upper center", bbox_to_anchor=(0.5, -0.1))
        fig.tight_layout()
        fig.savefig(Path(out_dir) / name, dpi=130)
        plt.close(fig)


def fig_examples(flow_dir, out_path, methods=("searaft_zs", "searaft_ft"), n_patients=3):
    import sys
    plt = _plt()
    from .warp import jacobian_det_2d, warp_image_np
    sys.path.insert(0, str(SEARAFT_DIR / "core"))
    from utils.flow_viz import flow_to_image  # vendored SEA-RAFT colour wheel

    flow_dir = Path(flow_dir)
    pids = sorted({f.name.split("_")[0] for f in flow_dir.glob("*_searaft_zs.npz")})[:n_patients]
    rows = [(p, m) for p in pids for m in methods if (flow_dir / f"{p}_{m}.npz").exists()]
    if not rows:
        return
    cols = ["ED", "ES", "warped ES", "ED mask (red) vs warped ES mask (cyan)", "flow", "det J"]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.6 * len(cols), 2.6 * len(rows)), squeeze=False)
    for i, (p, m) in enumerate(rows):
        d = np.load(flow_dir / f"{p}_{m}.npz")
        ed_gt = d["ed_gt"]
        areas = (ed_gt > 0).reshape(ed_gt.shape[0], -1).sum(1)
        z = int(np.argmax(areas))
        fl = d["flow"]
        warped = warp_image_np(d["es_img"], fl)
        det = jacobian_det_2d(fl[:2, z])
        ims = [d["ed_img"][z], d["es_img"][z], warped[z]]
        for j in range(3):
            axes[i, j].imshow(ims[j], cmap="gray", vmin=0, vmax=1)
        axes[i, 3].imshow(d["ed_img"][z], cmap="gray", vmin=0, vmax=1)
        axes[i, 3].contour(ed_gt[z], levels=[0.5, 1.5, 2.5], colors="red", linewidths=0.7)
        axes[i, 3].contour(d["warped_es_gt"][z], levels=[0.5, 1.5, 2.5], colors="cyan", linewidths=0.7)
        axes[i, 4].imshow(flow_to_image(np.transpose(fl[:2, z], (1, 2, 0))))
        im = axes[i, 5].imshow(det, cmap="RdBu_r", vmin=0, vmax=2)
        fig.colorbar(im, ax=axes[i, 5], fraction=0.046)
        axes[i, 0].set_ylabel(f"{p}\n{m}\nz={z}", fontsize=8)
        for j, c in enumerate(cols):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(c, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
