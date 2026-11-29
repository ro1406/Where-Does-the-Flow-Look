"""Builds every figure of the explanation study FROM THE SAVED ARRAYS ONLY (<xai>/maps/*.npz, patients.csv, *.csv): no model, no data cache, no GPU.
Restyle by editing STYLE / the panel functions and rerun:

    python render_xai_figures.py --xai <OUT>/xai            # writes <OUT>/xai/figures/<name>.png (300 dpi) and .pdf

Figures: fig_xai_main, fig_xai_finetune, fig_xai_sanity, fig_xai_iterations, fig_xai_uncertainty, fig_xai_jacobian, fig_xai_slices, fig_xai_all_patients.
Panels whose data are missing (e.g. a smoke run with one patient) are skipped or drawn as 'n/a'; nothing is invented.
"""
import argparse
import csv
import json
import string
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
from matplotlib.colors import Normalize, TwoSlopeNorm  # noqa: E402

STYLE = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
         "font.family": "DejaVu Sans", "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150}
# Okabe-Ito colour-blind-safe colours, one per model, identical in every figure
COL = {"zs": "#CC79A7", "ft": "#0072B2", "Bstar": "#D55E00", "corrmlp": "#009E73", "flowreg1": "#E69F00"}
NAME = {"zs": "SEA-RAFT zero-shot", "ft": "SEA-RAFT ft", "Bstar": "SEA-RAFT ft + B*", "corrmlp": "CorrMLP", "flowreg1": "FlowReg-1"}
SHORT = {"zs": "zero-shot", "ft": "fine-tuned", "Bstar": "ft + B*", "corrmlp": "CorrMLP", "flowreg1": "FlowReg-1"}
DIV, SEQ = "RdBu_r", "magma"
PRIMARY = "sector3"
CROP_HALF = 40  # crop of 80 x 80 pixels (120 mm) around the LV centroid in every image panel


# ----------------------------------------------------------------------------- data access
class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.maps = self.root / "maps"
        with open(self.root / "patients.csv", newline="", encoding="utf-8") as f:
            self.patients = list(csv.DictReader(f))
        self.role = {p["role"]: p["patient"] for p in self.patients}
        self.fig_dir = self.root / "figures"
        self.fig_dir.mkdir(exist_ok=True)

    def get(self, pid, model, view, target="na"):
        p = self.maps / f"{pid}_{model}_{view}_{target}.npz"
        if not p.exists():
            return None, None
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"]))
            if "unavailable" in meta:
                return None, meta
            return {k: z[k] for k in z.files if k != "meta_json"}, meta

    def rows(self, name):
        p = self.root / name
        if not p.exists():
            return []
        with open(p, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))


def fnum(x, default=np.nan):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


# ----------------------------------------------------------------------------- drawing helpers
def box_of(meta_ctx, half=CROP_HALF, H=128, W=128):
    cx, cy = meta_ctx["lv_c"]
    x0 = int(np.clip(round(cx - half), 0, W - 2 * half))
    y0 = int(np.clip(round(cy - half), 0, H - 2 * half))
    return (y0, y0 + 2 * half, x0, x0 + 2 * half)


def crop(a, box):
    y0, y1, x0, x1 = box
    return np.asarray(a)[..., y0:y1, x0:x1]


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def letter(ax, i, outside=False):
    """Panel letter: inside the image panels (white box, top-left), above the axes for line plots (outside=True)."""
    t = string.ascii_lowercase[i % 26]
    if outside:
        ax.text(-0.02, 1.02, t, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="right")
    else:
        ax.text(0.04, 0.96, t, transform=ax.transAxes, fontweight="bold", fontsize=8, va="top", ha="left",
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.0), zorder=10)


def outline(ax, mask, box, color="k", lw=0.9):
    m = crop(mask.astype(float), box)
    if m.max() > 0:
        ax.contour(m, levels=[0.5], colors=color, linewidths=lw)


def grey(ax, img, box):
    ax.imshow(crop(img, box), cmap="gray", vmin=0, vmax=1, interpolation="nearest")


def overlay(ax, base, m, box, lim, cmap=DIV, alpha=0.5, norm=None):
    grey(ax, base, box)
    norm = norm or Normalize(-lim, lim)
    return ax.imshow(crop(m, box), cmap=cmap, norm=norm, alpha=alpha, interpolation="nearest")


def sym_lim(*arrays):
    v = np.concatenate([np.abs(np.asarray(a)).ravel() for a in arrays if a is not None]) if any(a is not None for a in arrays) else np.array([1.0])
    lim = float(np.percentile(v, 99))
    return lim if lim > 0 else 1.0


def na(ax, text="n/a"):
    bare(ax)
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, fontsize=7, color="0.4")


def cbar(fig, im, axes, label, **kw):
    cb = fig.colorbar(im, ax=axes, shrink=kw.pop("shrink", 0.8), pad=0.02, fraction=kw.pop("fraction", 0.05), aspect=kw.pop("aspect", 14), **kw)
    cb.set_label(label, fontsize=7)
    cb.ax.tick_params(labelsize=6, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    return cb


def rowlabel(ax, text):
    ax.set_ylabel(text, rotation=90, fontsize=8, labelpad=3)


def collabel(ax, text):
    ax.set_title(text, fontsize=7, pad=3)


def save(st, fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(st.fig_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return name


def ctx_of(st, pid):
    c, m = st.get(pid, "data", "ctx")
    return c, m


def marker_legend(ax):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mfc="none", mec="w", ms=4, label="query (ED)"),
         Line2D([], [], marker="x", ls="", color="c", ms=4, label="predicted match"),
         Line2D([], [], marker="+", ls="", color="y", ms=5, label="correlation peak")]
    ax.legend(handles=h, loc="lower left", fontsize=5, frameon=True, framealpha=0.6, borderpad=0.2, handletextpad=0.2, labelspacing=0.2)


def draw_corr(ax, st, pid, model, target, ctx, cm, box, legend=False):
    a, m = st.get(pid, model, "x3corr", target)
    if a is None:
        return None
    y0, y1, x0, x1 = box
    grey(ax, ctx["es"], box)
    s = a["softmax128"]
    im = ax.imshow(crop(s / max(s.max(), 1e-12), box), cmap=SEQ, vmin=0, vmax=1, alpha=0.65, interpolation="bilinear")
    ax.contour(crop(ctx["mask_" + target].astype(float), box), levels=[0.5], colors="w", linewidths=0.6)
    qx, qy = m["query"]
    ax.plot(qx - x0, qy - y0, "o", mfc="none", mec="w", ms=4, mew=0.8)
    ax.plot(m["match"][0] - x0, m["match"][1] - y0, "x", color="c", ms=4, mew=0.9)
    px, py = m["peak"]
    if 0 <= px - x0 < x1 - x0 and 0 <= py - y0 < y1 - y0:
        ax.plot(px - x0, py - y0, "+", color="y", ms=5, mew=0.9)
    if legend:
        marker_legend(ax)
    ax.set_xlim(-0.5, x1 - x0 - 0.5)
    ax.set_ylim(y1 - y0 - 0.5, -0.5)
    return im


# ----------------------------------------------------------------------------- figure: main layout
def fig_main(st, name, pids, roles=None):
    pids = [p for p in pids if st.get(p, "data", "ctx")[0] is not None]
    if not pids:
        return None
    n = len(pids)
    fig, axs = plt.subplots(n, 6, figsize=(7.4, 1.32 * n + 0.35), layout="constrained", squeeze=False)
    cols = ["ED + sector", "IG ED (B*)", "IG ES (B*)", "Occl. (B*)", "Occl. (CorrMLP)", "Corr. (B*)"]
    k = 0
    for i, pid in enumerate(pids):
        ctx, cm = ctx_of(st, pid)
        box = box_of(cm)
        ax = axs[i]
        for a in ax:
            bare(a)
        grey(ax[0], ctx["ed"], box)
        ax[0].imshow(np.ma.masked_where(~crop(ctx["mask_" + PRIMARY], box), np.ones_like(crop(ctx["ed"], box))), cmap="autumn", alpha=0.35, vmin=0, vmax=1)
        outline(ax[0], ctx["mask_" + PRIMARY], box)
        ig, _ = st.get(pid, "Bstar", "x1ig", PRIMARY)
        if ig is not None:
            lim = sym_lim(ig["ig_ed"], ig["ig_es"])
            im1 = overlay(ax[1], ctx["ed"], ig["ig_ed"], box, lim)
            overlay(ax[2], ctx["es"], ig["ig_es"], box, lim)
            for a, base in ((ax[1], "ed"), (ax[2], "ed")):
                outline(a, ctx["mask_" + PRIMARY], box)
            cbar(fig, im1, [ax[1], ax[2]], "IG (px)")
        else:
            na(ax[1]); na(ax[2])
        occ = [st.get(pid, m, "x2occ", PRIMARY)[0] for m in ("Bstar", "corrmlp")]
        lim = sym_lim(*[o["occ"] for o in occ if o is not None])
        ims = []
        for j, o in enumerate(occ):
            if o is None:
                na(ax[3 + j])
            else:
                ims.append(overlay(ax[3 + j], ctx["ed"], o["occ"], box, lim))
                outline(ax[3 + j], ctx["mask_" + PRIMARY], box)
        if ims:
            cbar(fig, ims[0], [ax[3], ax[4]], "Δt (px)")
        im = draw_corr(ax[5], st, pid, "Bstar", PRIMARY, ctx, cm, box, legend=(i == 0))
        if im is None:
            na(ax[5])
        else:
            cbar(fig, im, [ax[5]], "softmax / max")
        rowlabel(ax[0], f"{(roles or {}).get(pid, pid)}\n{pid}")
        for j in range(6):
            letter(ax[j], k)
            k += 1
            if i == 0:
                collabel(ax[j], cols[j])
    return save(st, fig, name)


# ----------------------------------------------------------------------------- figure: fine-tuning effect
def fig_finetune(st):
    pid = st.role.get("NOR") or (st.patients[0]["patient"] if st.patients else None)
    if pid is None or st.get(pid, "data", "ctx")[0] is None:
        return None
    ctx, cm = ctx_of(st, pid)
    box = box_of(cm)
    models = ["zs", "ft", "Bstar"]
    fig, axs = plt.subplots(3, 4, figsize=(6.2, 4.6), layout="constrained", squeeze=False)
    for a in axs.ravel():
        bare(a)
    ig = {m: st.get(pid, m, "x1ig", PRIMARY)[0] for m in models}
    occ = {m: st.get(pid, m, "x2occ", PRIMARY)[0] for m in models}
    lim_ig = sym_lim(*[ig[m]["ig_ed"] for m in models if ig[m] is not None])
    lim_oc = sym_lim(*[occ[m]["occ"] for m in models if occ[m] is not None])
    last = {}
    k = 0
    for i, m in enumerate(models):
        ax = axs[i]
        if ig[m] is not None:
            last["ig"] = overlay(ax[0], ctx["ed"], ig[m]["ig_ed"], box, lim_ig)
            outline(ax[0], ctx["mask_" + PRIMARY], box)
        else:
            na(ax[0])
        if occ[m] is not None:
            last["oc"] = overlay(ax[1], ctx["ed"], occ[m]["occ"], box, lim_oc)
            outline(ax[1], ctx["mask_" + PRIMARY], box)
        else:
            na(ax[1])
        im = draw_corr(ax[2], st, pid, m, PRIMARY, ctx, cm, box, legend=(i == 0))
        if im is None:
            na(ax[2])
        else:
            last["co"] = im
        it, mi = st.get(pid, m, "x4iter", PRIMARY)
        if it is None:
            na(ax[3])
        else:  # query point path over the iterations on the ES slice
            grey(ax[3], ctx["es"], box)
            pos = it["query_pos_iter"] - np.array([box[2], box[0]])
            ax[3].plot(pos[:, 0], pos[:, 1], "-", color="w", lw=0.6)
            sc = ax[3].scatter(pos[:, 0], pos[:, 1], c=np.arange(len(pos)), cmap="viridis", s=14, edgecolors="k", linewidths=0.3, zorder=3)
            qx, qy = mi["query"]
            ax[3].plot(qx - box[2], qy - box[0], "o", mfc="none", mec="y", ms=5, mew=0.7)
            ax[3].set_xlim(-0.5, box[3] - box[2] - 0.5)
            ax[3].set_ylim(box[1] - box[0] - 0.5, -0.5)
            ax[3].text(0.03, 0.03, f"t {it['t_iter'][0]:.2f}→{it['t_iter'][-1]:.2f} px", transform=ax[3].transAxes, color="w", fontsize=6, va="bottom", bbox=dict(fc="k", ec="none", alpha=0.6, pad=1.0))
            last["it"] = sc
        rowlabel(ax[0], SHORT[m])
        for j in range(4):
            letter(ax[j], k)
            k += 1
    for j, t in enumerate(["IG ED", "Occlusion", "Correlation", "Query path"]):
        collabel(axs[0, j], t)
    if "ig" in last:
        cbar(fig, last["ig"], list(axs[:, 0]), "IG (px)")
    if "oc" in last:
        cbar(fig, last["oc"], list(axs[:, 1]), "Δt (px)")
    if "co" in last:
        cbar(fig, last["co"], list(axs[:, 2]), "softmax / max")
    if "it" in last:
        cb = cbar(fig, last["it"], list(axs[:, 3]), "iteration (0 = initial head)")
        cb.set_ticks([0, 1, 2, 3, 4])
    return save(st, fig, "fig_xai_finetune")


# ----------------------------------------------------------------------------- figure: sanity
def fig_sanity(st):
    pids = [(r, st.role[r]) for r in ("NOR", "MINF") if r in st.role]
    pids = [(r, p) for r, p in pids if st.get(p, "Bstar_rand", "x1ig", PRIMARY)[0] is not None and st.get(p, "Bstar", "x1ig", PRIMARY)[0] is not None]
    if not pids:
        return None
    fig, axs = plt.subplots(len(pids), 4, figsize=(6.6, 1.5 * len(pids) + 0.4), layout="constrained", squeeze=False)
    cap = ["Model-randomisation sanity check (Adebayo et al. 2018): IG of the primary target (lateral free wall) for the trained SEA-RAFT ft + B* model and for the same "
           "architecture re-initialised with the module's default init (seed 0). Each panel is scaled symmetrically to its own 99th percentile of |IG|.",
           "Rank correlation of |IG| (trained vs randomised) and SSIM of the |IG| maps (scaled by their 99th percentile):"]
    k = 0
    for i, (role, pid) in enumerate(pids):
        ctx, cm = ctx_of(st, pid)
        box = box_of(cm)
        tr, _ = st.get(pid, "Bstar", "x1ig", PRIMARY)
        rd, rm = st.get(pid, "Bstar_rand", "x1ig", PRIMARY)
        for j, (a, base, key, lab) in enumerate(((tr, "ed", "ig_ed", "trained, ED"), (rd, "ed", "ig_ed", "random, ED"), (tr, "es", "ig_es", "trained, ES"), (rd, "es", "ig_es", "random, ES"))):
            ax = axs[i, j]
            bare(ax)
            im = overlay(ax, ctx[base], a[key], box, sym_lim(a[key]))
            outline(ax, ctx["mask_" + PRIMARY], box)
            letter(ax, k)
            k += 1
            cbar(fig, im, [ax], "IG (px)", fraction=0.06)
            if i == 0:
                collabel(ax, lab)
        rowlabel(axs[i, 0], f"{role}\n{pid}")
        cap.append(f"  {role} {pid}: Spearman |IG| ED {rm['spearman_abs_ed']:.3f}, ES {rm['spearman_abs_es']:.3f}, ED+ES {rm['spearman_abs_both']:.3f}; "
                   f"SSIM ED {rm['ssim_ed']:.3f}, ES {rm['ssim_es']:.3f}, ED+ES {rm['ssim_both']:.3f}.")
    (st.fig_dir / "fig_xai_sanity_caption.txt").write_text("\n".join(cap) + "\n", encoding="utf-8")
    return save(st, fig, "fig_xai_sanity")


# ----------------------------------------------------------------------------- figure: iterations
def fig_iterations(st):
    rows = [r for r in st.rows("iterations.csv") if r["target"] == PRIMARY]
    if not rows:
        return None
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.4), layout="constrained")
    nor = st.role.get("NOR")
    for ax, key, lab in ((axs[0], "t_px", "t, lateral free wall (px, inward +)"), (axs[1], "dice_mean", "mean Dice (full volume)")):
        for m in ("zs", "ft", "Bstar"):
            rs = [r for r in rows if r["model"] == m]
            if not rs:
                continue
            its = sorted({int(r["iteration"]) for r in rs})
            M = np.array([[fnum(r[key]) for r in rs if int(r["iteration"]) == i] for i in its])  # (n_it, n_patients)
            mu, sd = np.nanmean(M, 1), np.nanstd(M, 1)
            ax.plot(its, mu, "-o", color=COL[m], ms=3, lw=1.2, label=SHORT[m])
            if M.shape[1] > 1:
                ax.fill_between(its, mu - sd, mu + sd, color=COL[m], alpha=0.18, lw=0)
            if nor:
                v = [fnum(r[key]) for i in its for r in rs if r["patient"] == nor and int(r["iteration"]) == i]
                if len(v) == len(its):
                    ax.plot(its, v, "-", color=COL[m], lw=0.5, alpha=0.9, ls="--")
        ax.set_xlabel("refinement iteration (0 = initial-flow head)")
        ax.set_ylabel(lab)
        ax.set_xticks(range(0, 5))
        ax.spines[["top", "right"]].set_visible(False)
    axs[1].legend(frameon=False, loc="lower right")
    n = len({r["patient"] for r in rows})
    axs[0].text(0.02, 0.98, f"mean ± SD over {n} patient(s); dashed = NOR patient", transform=axs[0].transAxes, va="top", fontsize=6, color="0.3")
    for i, a in enumerate(axs):
        letter(a, i, outside=True)
    return save(st, fig, "fig_xai_iterations")


# ----------------------------------------------------------------------------- figure: uncertainty
def fig_uncertainty(st):
    roles = [(r, st.role[r]) for r in ("NOR", "MINF") if r in st.role] or [(p["role"], p["patient"]) for p in st.patients[:2]]
    roles = [(r, p) for r, p in roles if st.get(p, "Bstar", "x5unc")[0] is not None]
    if not roles:
        return None
    fig, axs = plt.subplots(len(roles), 5, figsize=(7.0, 1.4 * len(roles) + 0.4), layout="constrained", squeeze=False)
    k = 0
    for i, (role, pid) in enumerate(roles):
        ctx, cm = ctx_of(st, pid)
        box = box_of(cm)
        for a in axs[i]:
            bare(a)
        grey(axs[i, 0], ctx["ed"], box)
        grey(axs[i, 1], ctx["es"], box)
        u = {m: st.get(pid, m, "x5unc")[0] for m in ("zs", "Bstar")}
        um = {m: st.get(pid, m, "x5unc")[1] for m in ("zs", "Bstar")}
        vmax = float(np.percentile(np.concatenate([crop(u[m]["unc"], box).ravel() for m in u if u[m] is not None]), 99))
        ims = []
        for j, m in enumerate(("zs", "Bstar")):
            if u[m] is None:
                na(axs[i, 2 + j])
                continue
            ims.append(axs[i, 2 + j].imshow(crop(u[m]["unc"], box), cmap=SEQ, vmin=0, vmax=vmax, interpolation="nearest"))
            axs[i, 2 + j].contour(crop(u[m]["heart_band"].astype(float), box), levels=[0.5], colors="w", linewidths=0.4)
            axs[i, 2 + j].text(0.03, 0.03, f"ρ {um[m]['spearman_volume']:.2f}", transform=axs[i, 2 + j].transAxes, color="w", fontsize=6, va="bottom")
        if ims:
            cbar(fig, ims[0], [axs[i, 2], axs[i, 3]], "E|dev| (px)")
        if u["Bstar"] is not None:
            r = u["Bstar"]["residual"]
            im = axs[i, 4].imshow(crop(r, box), cmap="gray_r", vmin=0, vmax=float(np.percentile(r, 99)), interpolation="nearest")
            cbar(fig, im, [axs[i, 4]], "|ED − warped ES|")
        for j in range(5):
            outline(axs[i, j], ctx["mask_" + PRIMARY], box, lw=0.7)
            letter(axs[i, j], k)
            k += 1
        rowlabel(axs[i, 0], f"{role}\n{pid}")
        if i == 0:
            for j, t in enumerate(["ED", "ES", "Uncert. (zero-shot)", "Uncert. (B*)", "Residual (B*)"]):
                collabel(axs[i, j], t)
    return save(st, fig, "fig_xai_uncertainty")


# ----------------------------------------------------------------------------- figure: jacobian
def fig_jacobian(st):
    items = [(r, st.role[r]) for r in ("NOR", "MINF", "failure") if r in st.role]
    items = [(r, p) for r, p in items if st.get(p, "data", "ctx")[0] is not None]
    if not items:
        return None
    models = ["ft", "Bstar", "corrmlp"]
    fig, axs = plt.subplots(len(items), 3, figsize=(4.8, 1.45 * len(items) + 0.4), layout="constrained", squeeze=False)
    norm = TwoSlopeNorm(vmin=0.4, vcenter=1.0, vmax=1.6)
    k = 0
    for i, (role, pid) in enumerate(items):
        ctx, cm = ctx_of(st, pid)
        box = box_of(cm)
        im = None
        for j, m in enumerate(models):
            ax = axs[i, j]
            bare(ax)
            a, mt = st.get(pid, m, "x6jac")
            if a is None:
                na(ax)
            else:
                d = crop(a["det"], box)
                im = ax.imshow(np.clip(d, 0.4, 1.6), cmap=DIV, norm=norm, interpolation="nearest")
                fold = np.ma.masked_where(d > 0, np.ones_like(d))
                ax.imshow(fold, cmap="gray", vmin=0, vmax=1, interpolation="nearest")  # folded (det F <= 0): black
                ax.contour(crop(ctx["mask_myo"].astype(float), box), levels=[0.5], colors="0.35", linewidths=0.4)
                ax.text(0.03, 0.03, f"{mt['pct_folded_slice']:.2f}% folded", transform=ax.transAxes, fontsize=6, va="bottom")
            letter(ax, k)
            k += 1
            if i == 0:
                collabel(ax, SHORT[m])
        if im is not None:
            cbar(fig, im, list(axs[i]), "det F")
        rowlabel(axs[i, 0], f"{role}\n{pid}")
    return save(st, fig, "fig_xai_jacobian")


# ----------------------------------------------------------------------------- figure: slice influence
def fig_slices(st):
    rows = [r for r in st.rows("slice_influence.csv") if r["target"] == PRIMARY]
    if not rows:
        return None
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.4), layout="constrained")
    maxd = int(max(fnum(r["dist"]) for r in rows))
    for m in ("corrmlp", "flowreg1", "Bstar"):
        rs = [r for r in rows if r["model"] == m]
        if not rs:
            continue
        pats = sorted({r["patient"] for r in rs})
        prof = np.full((len(pats), maxd + 1), np.nan)
        for pi, p in enumerate(pats):
            for d in range(maxd + 1):
                v = [fnum(r["abs_delta_t"]) for r in rs if r["patient"] == p and int(float(r["dist"])) == d]
                if v:
                    prof[pi, d] = np.mean(v)
        mu = np.nanmean(prof, 0)
        x = np.arange(maxd + 1)
        if m == "Bstar":
            # panel a: raw change in px, panel b: rescaled by its own distance-0 value like the 3D models
            for ai, ax in enumerate(axs):
                y = mu if ai == 0 else mu / max(mu[0], 1e-12)
                ax.plot(x, y, "-", color="0.25", lw=1.4, label="SEA-RAFT (2D: zero beyond its own slice)")
            continue
        for ai, ax in enumerate(axs):
            y = mu if ai == 0 else mu / max(mu[0], 1e-12)
            ax.plot(x, y, "-o", color=COL[m], ms=2.5, lw=1.2, label=NAME[m])
            if prof.shape[0] > 1:
                lo, hi = (np.nanmin(prof, 0), np.nanmax(prof, 0)) if ai == 0 else (np.nanmin(prof, 0) / max(mu[0], 1e-12), np.nanmax(prof, 0) / max(mu[0], 1e-12))
                ax.fill_between(x, lo, hi, color=COL[m], alpha=0.15, lw=0)
    axs[0].set_ylabel("|change of t| on the explained slice (px)")
    axs[1].set_ylabel("relative to the change at distance 0")
    for i, ax in enumerate(axs):
        ax.set_xlabel("distance |z′ − z| (slices, 3.15 mm each)")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
        letter(ax, i, outside=True)
    axs[0].legend(frameon=False)
    n = len({r["patient"] for r in rows})
    axs[1].text(0.98, 0.98, f"mean over {n} patient(s); band = min–max", transform=axs[1].transAxes, ha="right", va="top", fontsize=6, color="0.3")
    return save(st, fig, "fig_xai_slices")


# ----------------------------------------------------------------------------- driver
def render_all(root, verbose=True):
    plt.rcParams.update(STYLE)
    st = Store(root)
    pids = [p["patient"] for p in st.patients]
    order = [st.role[r] for r in ("NOR", "MINF", "failure") if r in st.role] or pids[:1]
    roles = {p["patient"]: p["role"] for p in st.patients}
    jobs = [("fig_xai_main", lambda: fig_main(st, "fig_xai_main", order, roles)), ("fig_xai_finetune", lambda: fig_finetune(st)),
            ("fig_xai_sanity", lambda: fig_sanity(st)), ("fig_xai_iterations", lambda: fig_iterations(st)),
            ("fig_xai_uncertainty", lambda: fig_uncertainty(st)), ("fig_xai_jacobian", lambda: fig_jacobian(st)),
            ("fig_xai_slices", lambda: fig_slices(st)),
            ("fig_xai_all_patients", lambda: fig_main(st, "fig_xai_all_patients", pids, roles))]
    done, errors = [], []
    for name, fn in jobs:
        try:
            r = fn()
            (done if r else errors).append(name if r else f"{name}: no data")
            if verbose:
                print(f"[render] {name}: {'written' if r else 'skipped (no data)'}", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            errors.append(f"{name}: {type(e).__name__}: {e}")
            traceback.print_exc()
    if errors:
        print("[render] problems: " + "; ".join(errors), flush=True)
        if any("no data" not in e for e in errors):
            raise RuntimeError("figure problems: " + "; ".join(errors))
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xai", type=Path, required=True, help="the <OUT>/xai (or xai_smoke) folder with maps/ and patients.csv")
    a = ap.parse_args(argv)
    x = a.xai
    if x.parts and x.parts[0] == "~" and (Path.cwd() / "~").is_dir():  # literal '~' folder convention of the Windows machine (see xai.py)
        x = Path.cwd() / x
    done = render_all(x.expanduser())
    print("figures:", ", ".join(done))


if __name__ == "__main__":
    main()
