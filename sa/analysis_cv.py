"""CPU analysis of the CV runs (`--queue analysis --runs A B ...`, also the last step of the `main` queue). Reads rows / flows / curves
of one or more run folders (so the FlowReg folder of the other machine can be added later), works with whatever is present, marks what is
missing, and follows PREREGISTRATION.md. Outputs go to <out>/analysis/.
"""
import csv
import json
import time
import traceback
from pathlib import Path

import numpy as np

from . import GROUPS, ROOT
from . import stats as S
from .common import fmt_secs, log, read_json
from .curves import read_curve

TABLE1 = ["identity", "farneback", "voxelmorph", "corrmlp", "flowreg_1step", "flowreg_2steps", "flowreg_10steps", "searaft_zs",
          "searaft_ft", "searaft_Astar", "searaft_Bstar"]
DISPLAY = {"identity": "Identity", "farneback": "Farnebäck", "voxelmorph": "VoxelMorph", "corrmlp": "CorrMLP", "flowreg_1step": "FlowReg-1",
           "flowreg_2steps": "FlowReg-2", "flowreg_10steps": "FlowReg-10", "searaft_zs": "SEA-RAFT zero-shot", "searaft_ft": "SEA-RAFT ft",
           "searaft_Astar": "SEA-RAFT ft + A*", "searaft_Bstar": "SEA-RAFT ft + B*", "fsdiffreg": "FSDiffReg"}
CURVE_METHODS = ["searaft_ft", "searaft_Astar", "searaft_Bstar", "voxelmorph", "corrmlp", "flowreg_1step", "flowreg_2steps", "farneback"]
COLORS = {"searaft_ft": "#0072B2", "searaft_Astar": "#E69F00", "searaft_Bstar": "#D55E00", "voxelmorph": "#56B4E9", "corrmlp": "#009E73",
          "flowreg_1step": "#CC79A7", "flowreg_2steps": "#6A3D9A", "farneback": "#8C8C8C", "flowreg_10steps": "#6A3D9A", "searaft_zs": "#B8A100",
          "identity": "#444444", "fsdiffreg": "#7F7F7F"}
PRIMARY = "searaft_Bstar"  # curves / EF are always computed WITHOUT test-time optimisation
SR3 = ("searaft_ft", "searaft_Astar", "searaft_Bstar")
TTO = "_tto"
PRIM_METRICS = (("dice_mean", "mean Dice (pts)", 100.0), ("pct_nonpos_jac_2d", "% det J ≤ 0 (2D)", 1.0))
POS = ("base", "mid", "apex")
INK, MUTE, GRID = "#1f2933", "#6b7785", "#e4e7eb"


def name(m):
    if m.endswith(TTO) and m[:-len(TTO)] in DISPLAY:
        return DISPLAY[m[:-len(TTO)]] + " + TTO"
    return DISPLAY.get(m, m)


def md(header, rows):
    L = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    L += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(L)


def f2(x, d=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def pm(a, d=2, scale=1.0):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return "n/a" if not len(a) else f"{scale * a.mean():.{d}f} ± {scale * a.std(ddof=1 if len(a) > 1 else 0):.{d}f}"


class Analysis:
    def __init__(self, runs, cache, out, single_split_dir=None, smoke=False, folds_file=None):
        self.runs = [Path(r) for r in runs]
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.cache = cache
        self.single = Path(single_split_dir) if single_split_dir else None
        self.notes, self.failed, self.md = [], [], []
        ff = Path(folds_file) if folds_file else ROOT / "folds.json"
        self.folds = read_json(ff) if ff.exists() else None
        self.load()

    # ------------------------------------------------------------------ loading
    def load(self):
        from evaluate import read_rows
        self.rows = {"test": {}, "val": {}}
        dup = 0
        for run in self.runs:
            for split in ("test", "val"):
                for p in sorted(run.glob(f"fold*/rows/{split}_*.csv")):
                    for r in read_rows(p):
                        key = (r["method"], r["patient"])
                        if key in self.rows[split]:
                            dup += 1
                            continue
                        r["fold"] = int(r["fold"]) if np.isfinite(r.get("fold", np.nan)) else int(p.parts[-3].replace("fold", ""))
                        self.rows[split][key] = r
        if dup:
            self.notes.append(f"{dup} duplicate (method, patient) test/val rows across run folders were ignored (first run folder wins).")
        self.methods = sorted({m for m, _ in self.rows["test"]})
        self.timing = []
        for run in self.runs:
            p = run / "timings.csv"
            if p.exists():
                self.timing += list(csv.DictReader(open(p, newline="", encoding="utf-8")))
        self.state = {}
        for run in self.runs:
            if (run / "state.json").exists():
                st = read_json(run / "state.json")
                for k, fd in st.get("folds", {}).items():
                    self.state.setdefault(k, {}).update(fd)
        self.fold_ids = sorted({r["fold"] for r in self.rows["test"].values()})
        log(f"analysis: {len(self.methods)} methods, folds {self.fold_ids}, {len(self.rows['test'])} test rows")

    def table_methods(self):
        """Table-1 methods that have test rows; the TTO variant of ft / A* / B* (if evaluated) follows its plain row."""
        out = []
        for m in TABLE1:
            if m in self.methods:
                out.append(m)
            if m in SR3 and m + TTO in self.methods:
                out.append(m + TTO)
        return out

    @property
    def primary(self):
        """Primary SEA-RAFT method: B* with the recipe's TTO when it was evaluated, else plain B*."""
        return PRIMARY + TTO if PRIMARY + TTO in self.methods else PRIMARY

    def patients(self, m):
        return sorted(p for (mm, p) in self.rows["test"] if mm == m)

    def vals(self, m, key, split="test"):
        return {p: r[key] for (mm, p), r in self.rows[split].items() if mm == m}

    def arr(self, m, key, split="test"):
        d = self.vals(m, key, split)
        return np.array([d[p] for p in sorted(d)], float)

    def paired(self, m1, m2, key):
        a, b = self.vals(m1, key), self.vals(m2, key)
        ps = sorted(set(a) & set(b))
        fold = [self.rows["test"][(m1, p)]["fold"] for p in ps]
        return np.array([a[p] for p in ps], float), np.array([b[p] for p in ps], float), np.array(fold), ps

    def fold_means(self, m, key):
        d = {}
        for (mm, p), r in self.rows["test"].items():
            if mm == m and np.isfinite(r.get(key, np.nan)):
                d.setdefault(r["fold"], []).append(r[key])
        return np.array([np.mean(v) for _, v in sorted(d.items())])

    def expected_patients(self):
        return len(self.folds["groups"]) if self.folds else None

    def missing(self, methods):
        """(method, fold) pairs without a complete set of test rows."""
        out = []
        for m in methods:
            for k in range(self.folds["n_folds"] if self.folds else 5):
                n_exp = len(self.folds["folds"][k]["test"]) if self.folds else None
                n = sum(1 for (mm, p), r in self.rows["test"].items() if mm == m and r["fold"] == k)
                if n_exp is None and n == 0 or n_exp is not None and n < n_exp:
                    out.append((m, k, n, n_exp))
        return out

    def section(self, title, fn):
        t0 = time.time()
        try:
            res = fn()
            log(f"analysis section '{title}' done in {fmt_secs(time.time() - t0)}")
            return res
        except Exception as e:  # noqa: BLE001 - the analysis must produce whatever it can
            tb = traceback.format_exc()
            log(f"analysis section '{title}' FAILED: {type(e).__name__}: {e}\n{tb}")
            self.failed.append(f"{title}: {type(e).__name__}: {e}")
            self.md.append(f"## {title}\n\n**FAILED**: `{type(e).__name__}: {e}`\n")
            return None

    # ------------------------------------------------------------------ sections
    def train_time(self, m):
        """mean training wall time over folds (seconds) from timings.csv; star methods use the selected lambda run."""
        if m.endswith(TTO):
            m = m[:-len(TTO)]  # TTO is test-time only: same training run
        key = {"flowreg_1step": "flowreg", "flowreg_2steps": "flowreg", "flowreg_10steps": "flowreg"}.get(m, m)
        ts = []
        for r in self.timing:
            meth = r["method"]
            if m in ("searaft_Astar", "searaft_Bstar"):
                sel = self.state.get(str(r["fold"]), {}).get("selections", {}).get("lambda_selection", {}).get(m[7])
                if sel and meth == sel["source"]:
                    ts.append(float(r["wall_s"]))
            elif meth == key and r.get("wall_s") not in ("", "None", None):
                ts.append(float(r["wall_s"]))
        return float(np.mean(ts)) if ts else None

    def metrics_row(self, m, ef=None):
        a = lambda k: self.arr(m, k)  # noqa: E731
        hd = np.nanmean(np.stack([a("hd95_RV"), a("hd95_Myo"), a("hd95_LV")]), 0) if len(a("dice_mean")) else np.array([np.nan])
        fm = self.fold_means(m, "dice_mean")
        n3 = np.isfinite(a("pct_nonpos_jac_3d")).any()
        tt = self.train_time(m)
        return [name(m), len(a("dice_mean")), pm(a("dice_mean"), 2, 100), pm(fm, 2, 100), f2(100 * np.nanmean(a("dice_fg"))),
                f2(100 * np.nanmean(a("dice_RV"))), f2(100 * np.nanmean(a("dice_Myo"))), f2(100 * np.nanmean(a("dice_LV"))), f2(np.nanmean(hd)),
                f2(np.nanmean(a("pct_nonpos_jac_2d")), 3), f2(np.nanmean(a("pct_nonpos_jac_3d")), 3) if n3 else "n/a (2D)",
                f2(np.nanmean(a("std_jac_2d")), 3), (f2(ef[m]["mae"], 2) if ef and m in ef else "n/a"),
                f2(np.nanmedian(a("runtime_s")), 3), fmt_secs(tt) if tt else ("none" if m in ("identity", "farneback", "searaft_zs") else "n/a")]

    def table1(self):
        ef = getattr(self, "ef", None)
        ms = self.table_methods()
        hdr = ["Method", "n", "Mean Dice ± SD (pooled)", "Mean ± SD of fold means", "Foreground Dice", "RV", "Myo", "LV", "HD95 (mm, mean of 3)",
               "% det J ≤ 0 (2D)", "% det J ≤ 0 (3D)", "STD det J (2D)", "LVEF abs. error (pts)", "Inference s / volume", "Training time / fold"]
        rows = [self.metrics_row(m, ef) for m in ms]
        self._csv("table1_main.csv", hdr, rows)
        miss = self.missing(ms)
        txt = ["## Table 1: main comparison (5-fold CV, each patient tested once; Dice in %)\n", md(hdr, rows), ""]
        if any(m.endswith(TTO) for m in ms):
            txt.append("Rows with `+ TTO` are the selected SEA-RAFT models evaluated WITH the recipe's test-time optimisation on the test ED→ES pairs; the plain rows are the same "
                       "models without it (training-time validation, lambda selection and volume curves never use TTO). Their inference time includes the optimisation.\n")
        txt.append("Mean ± SD pooled over patients; the second column is the mean ± SD of the 5 fold means. HD95 = mean of RV/Myo/LV. "
                   "Inference time = median seconds per test volume incl. host-device copies (SEA-RAFT: AMP; recipe TTO, if enabled, included). "
                   "Training time = mean wall time per fold incl. validation passes (SEA-RAFT A*/B*: the selected lambda's run).")
        if miss:
            txt.append(f"\n**Missing method × fold (incomplete test rows):** " + ", ".join(f"{name(m)} fold {k} ({n}/{e})" for m, k, n, e in miss))
        self.md.append("\n".join(txt) + "\n")

    def table1b(self):
        d = self.single or (ROOT / "searaft_out" / "baselines_timing")
        p = Path(d) / "results_test.csv"
        if not p.exists():
            self.md.append(f"## Table 1b: single split (90/10/50)\n\nNot available: {p} not found (pass --single-split-dir).\n")
            return
        from evaluate import read_rows
        rows = read_rows(p)
        order = ["identity", "farneback", "voxelmorph", "searaft_zs", "searaft_ft", "corrmlp", "fsdiffreg", "flowreg_1step", "flowreg_2steps", "flowreg_10steps"]
        out = []
        for m in order:
            rs = [r for r in rows if r["method"] == m]
            if not rs:
                continue
            a = lambda k: np.array([r[k] for r in rs], float)  # noqa: E731
            hd = np.nanmean(np.stack([a("hd95_RV"), a("hd95_Myo"), a("hd95_LV")]), 0)
            out.append([name(m), len(rs), pm(a("dice_mean"), 2, 100), f2(100 * np.nanmean(a("dice_fg"))), f2(100 * np.nanmean(a("dice_RV"))),
                        f2(100 * np.nanmean(a("dice_Myo"))), f2(100 * np.nanmean(a("dice_LV"))), f2(np.nanmean(hd)),
                        f2(np.nanmean(a("pct_nonpos_jac_2d")), 3), f2(np.nanmean(a("std_jac_2d")), 3), f2(np.nanmedian(a("runtime_s")), 3)])
        hdr = ["Method", "n", "Mean Dice ± SD", "Foreground", "RV", "Myo", "LV", "HD95", "% det J ≤ 0 (2D)", "STD det J (2D)", "s / volume"]
        self._csv("table1b_single_split.csv", hdr, out)
        self.md.append("## Table 1b: single split (90/10/50, `baselines_timing`, includes FSDiffReg; reference only)\n\n" + md(hdr, out) + "\n")

    def stats_primary(self):
        has_tto = any(m + TTO in self.methods for m in SR3)
        self._stats_family(TTO if has_tto and PRIMARY + TTO in self.methods else "")
        if has_tto and PRIMARY + TTO in self.methods:
            self._stats_family("")

    def _stats_family(self, sfx):
        """Pre-registered family. sfx = '_tto': SEA-RAFT ft / A* / B* with TTO; '' : without TTO (plain rows)."""
        prim = PRIMARY + sfx
        label_variant = "with test-time optimisation (recipe)" if sfx else ("without test-time optimisation" if any(m + TTO in self.methods for m in SR3) else "")
        others = [m for m in TABLE1 if m in self.methods and m not in SR3] + [m + sfx for m in ("searaft_Astar", "searaft_ft") if m + sfx in self.methods]
        comps = []
        if prim in self.methods:
            comps += [(prim, m) for m in others]
        ft = "searaft_ft" + sfx
        if ft in self.methods:
            comps += [(ft, m + sfx) for m in ("searaft_Astar", "searaft_Bstar") if m + sfx in self.methods and (m + sfx, ft) not in comps]
        comps = list(dict.fromkeys(comps))
        title = "## Pre-registered paired comparisons" + (f" ({label_variant})" if label_variant else "")
        if not comps:
            self.md.append(f"{title}\n\nNo comparisons available (SEA-RAFT B* missing).\n")
            return
        out_rows = []
        for key, label, scale in PRIM_METRICS:
            res = []
            for m1, m2 in comps:
                a, b, f, ps = self.paired(m1, m2, key)
                res.append((m1, m2, S.paired_comparison(a, b, f)))
            adj = S.holm([r[2]["p"] for r in res])
            for (m1, m2, r), ph in zip(res, adj):
                pf = ", ".join(f"{scale * v:+.2f}" for _, v in sorted(r.get("per_fold_diff", {}).items()))
                out_rows.append([f"{name(m1)} − {name(m2)}", label, r["n"], f"{scale * r['mean_diff']:+.3f}", f"[{scale * r['ci_lo']:+.3f}, {scale * r['ci_hi']:+.3f}]",
                                 f"{r['p']:.2g}", f"{ph:.2g}", f"{r['rank_biserial']:+.2f}", pf])
        hdr = ["Comparison (A − B)", "Metric", "n pairs", "Mean diff", "95% bootstrap CI", "p (Wilcoxon)", "p (Holm)", "rank-biserial r", "per-fold mean diff"]
        self._csv("stats_primary" + (sfx if sfx else ("_no_tto" if label_variant else "")) + ".csv", hdr, out_rows)
        self.md.append(title + "\n\nPaired Wilcoxon signed-rank over patients (two-sided), Holm correction within each metric family, "
                       "matched-pairs rank-biserial r, patient-level bootstrap CI (10,000 resamples) of the mean paired difference, plus the per-fold mean "
                       "differences (one value per fold present). Dice differences in points; folding differences in percentage points of pixels.\n\n"
                       + md(hdr, out_rows) + "\n")

    def tto_effect(self):
        """Dice / folding of ft, A*, B* with and without test-time optimisation (paired over the same test patients)."""
        rows = []
        for m in SR3:
            if m + TTO not in self.methods or m not in self.methods:
                continue
            for key, label, scale, d in (("dice_mean", "mean Dice (%)", 100.0, 2), ("pct_nonpos_jac_2d", "% det J ≤ 0 (2D)", 1.0, 3)):
                a, b, f, ps = self.paired(m + TTO, m, key)
                r = S.paired_comparison(a, b, f)
                rows.append([name(m), label, r["n"], f"{scale * r['mean_b']:.{d}f}", f"{scale * r['mean_a']:.{d}f}", f"{scale * r['mean_diff']:+.{d}f}",
                             f"[{scale * r['ci_lo']:+.{d}f}, {scale * r['ci_hi']:+.{d}f}]", f"{r['p']:.2g}", f"{r['rank_biserial']:+.2f}"])
        if not rows:
            return
        hdr = ["Model", "Metric", "n", "without TTO", "with TTO", "mean diff (TTO − plain)", "95% CI", "p (Wilcoxon)", "rank-biserial r"]
        self._csv("tto_effect.csv", hdr, rows)
        self.md.append("## Effect of test-time optimisation on the selected models (test, paired by patient)\n\n" + md(hdr, rows) + "\n")

    def table2(self):
        ft = ["searaft_ft"] + sorted([m for m in self.methods if m.startswith("searaft_A_") or m.startswith("searaft_B_")],
                                      key=lambda m: (m[7], float(m.split("_")[2])))
        ft = [m for m in ft if m in self.methods]
        hdr = ["Configuration", "n", "Mean Dice ± SD", "Mean ± SD of fold means", "% det J ≤ 0 (2D)", "STD det J (2D)", "HD95 (mm)"]
        rows = []
        for m in ft:
            a = lambda k: self.arr(m, k)  # noqa: E731
            hd = np.nanmean(np.stack([a("hd95_RV"), a("hd95_Myo"), a("hd95_LV")]), 0)
            label = "ft (photometric + smoothness)" if m == "searaft_ft" else f"ft + {m[7]} (λ = {m.split('_')[2]})"
            rows.append([label, len(a("dice_mean")), pm(a("dice_mean"), 2, 100), pm(self.fold_means(m, "dice_mean"), 2, 100),
                         f2(np.nanmean(a("pct_nonpos_jac_2d")), 3), f2(np.nanmean(a("std_jac_2d")), 3), f2(np.nanmean(hd))])
        self._csv("table2_ablation.csv", hdr, rows)
        self.md.append("## Table 2: ablation (every lambda of A and B on test; selection of A*/B* was on val only)\n\n" + md(hdr, rows) + "\n")
        self.pareto(ft)

    def pareto(self, ft):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for a_ in (ax,):
            a_.grid(color=GRID, linewidth=0.8)
            a_.set_axisbelow(True)
            for s in ("top", "right"):
                a_.spines[s].set_visible(False)
            a_.tick_params(colors=MUTE, labelsize=8)

        def pt(m, color, marker, label=None, big=False):
            d, fo = self.fold_means(m, "dice_mean"), self.fold_means(m, "pct_nonpos_jac_2d")
            if not len(d):
                return
            ax.errorbar(fo.mean(), 100 * d.mean(), xerr=fo.std(ddof=1) if len(fo) > 1 else 0, yerr=100 * d.std(ddof=1) if len(d) > 1 else 0, fmt=marker,
                        color=color, ecolor=color, elinewidth=0.9, capsize=2, markersize=8 if big else 6, markeredgecolor="white", markeredgewidth=1.2, alpha=0.95)
            ax.annotate(label or name(m), (fo.mean(), 100 * d.mean()), textcoords="offset points", xytext=(5, 4), fontsize=7, color=INK)
        for m in ("identity", "farneback", "voxelmorph", "corrmlp", "flowreg_1step", "flowreg_2steps", "flowreg_10steps", "searaft_zs"):
            if m in self.methods and m != "identity":
                pt(m, "#8C8C8C", "s")
        for m in ft:
            col = COLORS["searaft_ft"] if m == "searaft_ft" else ("#E69F00" if m.startswith("searaft_A_") else "#D55E00")
            lab = "ft" if m == "searaft_ft" else f"{m[7]} λ={m.split('_')[2]}"
            pt(m, col, "o", lab, big=True)
        ax.set_xscale("symlog", linthresh=0.05)
        ax.set_xlabel("% det J ≤ 0 (2D), fold mean ± SD (symlog)", color=MUTE, fontsize=8)
        ax.set_ylabel("mean Dice (%), fold mean ± SD", color=MUTE, fontsize=8)
        ax.set_title("Dice vs folding: SEA-RAFT variants (colour) and baselines (grey squares)", color=INK, fontsize=9, loc="left")
        fig.tight_layout()
        fig.savefig(self.out / "fig_pareto.png", dpi=150)
        plt.close(fig)

    def table3(self):
        ms = self.table_methods()
        hdr = ["Method"] + [f"{g} Dice" for g in GROUPS] + [f"{g} fold" for g in GROUPS]
        rows = []
        for m in ms:
            gv = {g: [r for (mm, p), r in self.rows["test"].items() if mm == m and r["group"] == g] for g in GROUPS}
            rows.append([name(m)] + [f2(100 * np.nanmean([r["dice_mean"] for r in gv[g]])) if gv[g] else "n/a" for g in GROUPS] +
                        [f2(np.nanmean([r["pct_nonpos_jac_2d"] for r in gv[g]]), 3) if gv[g] else "n/a" for g in GROUPS])
        hdr2 = ["Method"] + [f"{p} Dice" for p in POS] + [f"{p} fold" for p in POS]
        rows2 = []
        for m in ms:
            a = lambda k: self.arr(m, k)  # noqa: E731
            rows2.append([name(m)] + [f2(100 * np.nanmean(a(f"dice_mean_{p}"))) for p in POS] + [f2(np.nanmean(a(f"pct_nonpos_jac_2d_{p}")), 3) for p in POS])
        self._csv("table3_by_group.csv", hdr, rows)
        self._csv("table3_by_position.csv", hdr2, rows2)
        self.md.append("## Table 3: breakdowns\n\n### By disease group (mean Dice % / % det J ≤ 0 2D)\n\n" + md(hdr, rows) +
                       "\n\n### By slice position (base / mid / apex thirds of the slices containing the ED heart mask)\n\n" + md(hdr2, rows2) + "\n")

    # ------------------------------------------------------------------ EF and volume curves
    def expert(self, pid):
        d = self.cache.load(pid)
        ed, es = (d["ed_gt"] == 3).sum(), (d["es_gt"] == 3).sum()
        v = 1.5 * 1.5 * 3.15 / 1000.0
        return {"EDV": ed * v, "ESV": es * v, "EF": 100.0 * (ed - es) / ed if ed else np.nan, "ED": d["ED"] - 1, "ES": d["ES"] - 1, "group": d["Group"]}

    def load_curves(self):
        cur = {}
        for run in self.runs:
            for p in run.glob("fold*/curves/*.csv"):
                m = p.stem
                for r in read_curve(p):
                    cur.setdefault(m, {}).setdefault(r["patient"], []).append(r)
        return cur

    def ef_section(self):
        if self.cache is None:
            raise RuntimeError("--cache is required for EF / strain / qualitative sections")
        self.curves = cur = self.load_curves()
        self.expert_cache = {}
        self.ef = {}
        hdr = ["Method", "n", "EF MAE (pts)", "EF bias ± LoA (pts)", "Pearson r", "ES-volume MAE (mL)", "EF from curve max/min: MAE (pts)", "|min-frame − ES frame| (frames)"]
        rows = []
        for m in [x for x in CURVE_METHODS if x in cur]:
            ex, pr, pc, esv_e, esv_p, fr = [], [], [], [], [], []
            for pid, rs in cur[m].items():
                e = self.expert_cache.setdefault(pid, self.expert(pid))
                rs = sorted(rs, key=lambda r: r["t"])
                ts = {r["t"]: r["LV_ml"] for r in rs}
                if e["ES"] not in ts:
                    continue
                esv = ts[e["ES"]]
                ex.append(e["EF"])
                pr.append(100.0 * (e["EDV"] - esv) / e["EDV"])
                vols = np.array([r["LV_ml"] for r in rs])
                pc.append(100.0 * (vols.max() - vols.min()) / vols.max() if vols.max() > 0 else np.nan)
                esv_e.append(e["ESV"])
                esv_p.append(esv)
                fr.append(abs(rs[int(np.argmin(vols))]["t"] - e["ES"]))
            ex, pr, pc = np.array(ex), np.array(pr), np.array(pc)
            ba = S.bland_altman(pr, ex)
            r_, _ = S.pearson(pr, ex)
            self.ef[m] = {"mae": float(np.nanmean(np.abs(pr - ex))) if len(ex) else np.nan, "ba": ba, "r": r_, "pred": pr, "expert": ex, "n": len(ex)}
            rows.append([name(m), len(ex), f2(self.ef[m]["mae"]), f"{ba['bias']:+.2f} ± [{ba['loa_lo']:+.1f}, {ba['loa_hi']:+.1f}]", f2(r_, 3),
                         f2(np.nanmean(np.abs(np.array(esv_p) - np.array(esv_e)))), f2(np.nanmean(np.abs(pc - ex))), f2(np.mean(fr), 1)])
        if not rows:
            self.md.append("## EF and volume curves\n\nNo volume curves found (`fold*/curves/*.csv`).\n")
            return
        self._csv("ef_summary.csv", hdr, rows)
        self.md.append("## Clinical validation 1: LVEF from whole-cycle volume curves\n\nEDV = expert ED LV volume; ESV = the curve value at the ES frame; "
                       "expert EF from the expert ED/ES masks. Frame t is registered to ED (fixed = frame t, moving = ED) and the expert ED masks are pulled onto it. "
                       "Note: the learned baselines were trained on ED/ES pairs only, so intermediate frames are outside their training distribution; SEA-RAFT saw all cine frames.\n\n"
                       + md(hdr, rows) + "\n")
        self.fig_curves(cur)
        self.fig_bland_altman()

    def fig_curves(self, cur):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ms = [m for m in CURVE_METHODS if m in cur]
        pids = []
        for g in GROUPS:
            c = [p for p in sorted(cur[ms[0]]) if self.expert_cache.setdefault(p, self.expert(p))["group"] == g and all(p in cur[m] for m in ms)]
            if c:
                pids.append(c[0])
        extra = [p for p in sorted(cur[ms[0]]) if p not in pids and all(p in cur[m] for m in ms)]
        pids = (pids + extra)[:6]
        if not pids:
            return
        fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharey=False)
        for ax, pid in zip(axs.ravel(), pids):
            e = self.expert_cache[pid]
            for m in ms:
                rs = sorted(cur[m][pid], key=lambda r: r["t"])
                ax.plot([r["t"] for r in rs], [r["LV_ml"] for r in rs], color=COLORS.get(m, "#888"), linewidth=1.5, label=name(m))
            ax.scatter([e["ED"], e["ES"]], [e["EDV"], e["ESV"]], marker="D", s=40, color="black", zorder=5, label="expert ED/ES")
            ax.set_title(f"{pid} ({e['group']})", fontsize=9, color=INK, loc="left")
            ax.set_xlabel("cine frame", fontsize=8, color=MUTE)
            ax.set_ylabel("LV volume (mL)", fontsize=8, color=MUTE)
            ax.grid(color=GRID)
            ax.tick_params(labelsize=8, colors=MUTE)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        for ax in axs.ravel()[len(pids):]:
            ax.axis("off")
        h, l = axs.ravel()[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(self.out / "fig_volume_curves.png", dpi=150)
        plt.close(fig)

    def fig_bland_altman(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        m = PRIMARY if PRIMARY in self.ef else next(iter(self.ef))
        e = self.ef[m]
        ex, pr = e["expert"], e["pred"]
        fig, ax = plt.subplots(figsize=(5.6, 4.4))
        mean, diff = (ex + pr) / 2, pr - ex
        ax.scatter(mean, diff, s=16, color=COLORS.get(m, "#0072B2"), alpha=0.8, edgecolor="white", linewidth=0.5)
        ba = e["ba"]
        for y, ls in ((ba["bias"], "-"), (ba["loa_lo"], "--"), (ba["loa_hi"], "--")):
            ax.axhline(y, color=INK, linestyle=ls, linewidth=1)
        ax.set_xlabel("mean of expert and predicted LVEF (%)", fontsize=8, color=MUTE)
        ax.set_ylabel("predicted − expert LVEF (pts)", fontsize=8, color=MUTE)
        ax.set_title(f"Bland-Altman, {name(m)}: bias {ba['bias']:+.2f}, LoA [{ba['loa_lo']:+.1f}, {ba['loa_hi']:+.1f}]", fontsize=9, color=INK, loc="left")
        ax.grid(color=GRID)
        ax.tick_params(labelsize=8, colors=MUTE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(self.out / "fig_bland_altman.png", dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------ strain
    def flow_path(self, pid, m):
        for run in self.runs:
            for p in run.glob(f"fold*/flows/{pid}_{m}.npz"):
                return p
        return None

    def strain_section(self):
        from .strain import patient_strain
        if self.cache is None:
            raise RuntimeError("--cache is required")
        ms = [m for m in self.table_methods() if m != "identity"]
        recs = []
        for m in ms:
            for pid in self.patients(m):
                p = self.flow_path(pid, m)
                if p is None:
                    continue
                flow = np.load(p)["flow"].astype(np.float64)
                d = self.cache.load(pid)
                s = patient_strain(flow, d["ed_gt"])
                ex = self.expert_cache.setdefault(pid, self.expert(pid)) if hasattr(self, "expert_cache") else self.expert(pid)
                recs.append({"method": m, "patient": pid, "group": d["Group"], "fold": self.rows["test"][(m, pid)]["fold"], **s, "expert_EF": ex["EF"]})
        if not recs:
            self.md.append("## Strain\n\nNo flows found.\n")
            return
        self.strain = recs
        cols = list(recs[0])
        with open(self.out / "strain_per_patient.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(recs)
        L = ["## Clinical validation 2: strain (ED -> ES, 2D in-plane Green-Lagrange; GCS circumferential, GRS radial; per-patient values in `strain_per_patient.csv`)\n"]
        flags = []
        # all-methods summary: primary test MINF vs NOR on GCS
        hdr = ["Method", "n NOR/MINF", "GCS NOR (median %)", "GCS MINF (median %)", "Δ median (MINF − NOR, pts)", "95% CI", "Mann-Whitney p", "Cliff's δ", "GRS NOR (median %)", "GRS MINF (median %)"]
        rows = []
        for m in ms:
            g = lambda grp, k: np.array([r[k] for r in recs if r["method"] == m and r["group"] == grp], float)  # noqa: E731
            if len(g("NOR", "GCS")) < 2 or len(g("MINF", "GCS")) < 2:
                continue
            mw = S.mann_whitney(g("MINF", "GCS"), g("NOR", "GCS"))
            rows.append([("**" + name(m) + " (primary)**") if m == self.primary else name(m), f"{mw['n_y']}/{mw['n_x']}", f"{100 * mw['median_y']:.2f}", f"{100 * mw['median_x']:.2f}",
                         f"{100 * mw['median_diff']:+.2f}", f"[{100 * mw['ci_lo']:+.2f}, {100 * mw['ci_hi']:+.2f}]", f"{mw['p']:.3g}", f"{mw['cliffs_delta']:+.2f}",
                         f"{100 * np.nanmedian(g('NOR', 'GRS')):.2f}", f"{100 * np.nanmedian(g('MINF', 'GRS')):.2f}"])
            if np.nanmedian(g("NOR", "GCS")) >= 0 or np.nanmedian(g("NOR", "GRS")) <= 0:
                flags.append(f"{name(m)}: median GCS(NOR) = {100 * np.nanmedian(g('NOR', 'GCS')):.2f}%, GRS(NOR) = {100 * np.nanmedian(g('NOR', 'GRS')):.2f}%")
        L.append("### Primary test (pre-registered): GCS, MINF vs NOR, all methods (the primary method is `" + name(self.primary) + "`)\n\n" + md(hdr, rows) + "\n")
        self._csv("strain_primary_all_methods.csv", hdr, rows)
        if flags:
            L.append("> **WARNING: SIGN SANITY CHECK FAILED** (expected GCS < 0 and GRS > 0 in NOR): " + "; ".join(flags) +
                     ". Check the flow direction convention and the radial/circumferential definition before reading any strain result.\n")
        else:
            L.append("> Sign sanity check passed for every method shown: median GCS < 0 and GRS > 0 in NOR.\n")
        # primary method detail
        pm_ = self.primary if any(r["method"] == self.primary for r in recs) else recs[0]["method"]
        sub = [r for r in recs if r["method"] == pm_]
        for k, label in (("GCS", "global circumferential strain (GCS)"), ("GRS", "global radial strain (GRS)"), ("GCS_mid", "mid-ventricular GCS"), ("GRS_mid", "mid-ventricular GRS")):
            grp = {g_: np.array([r[k] for r in sub if r["group"] == g_], float) for g_ in GROUPS}
            grp = {g_: v[np.isfinite(v)] for g_, v in grp.items()}
            H, p = S.kruskal({g_: v for g_, v in grp.items() if len(v)})
            L.append(f"### {name(pm_)}: {label} by group (median [IQR], %)\n")
            L.append(md(["Group", "n", "median", "IQR"], [[g_, len(v), f2(100 * np.median(v)) if len(v) else "n/a",
                                                         (f"[{100 * np.percentile(v, 25):.2f}, {100 * np.percentile(v, 75):.2f}]" if len(v) else "n/a")] for g_, v in grp.items()]))
            L.append(f"\nKruskal-Wallis H = {f2(H)}, p = {p:.3g}." if np.isfinite(p) else "\nKruskal-Wallis not available.")
            dn = S.dunn({g_: v for g_, v in grp.items() if len(v)})
            if dn and k in ("GCS", "GRS"):
                L.append("\nDunn post-hoc (Holm-adjusted):\n\n" + md(["Pair", "z", "p", "p (Holm)"], [[f"{r['a']} vs {r['b']}", f"{r['z']:+.2f}", f"{r['p']:.3g}", f"{r['p_holm']:.3g}"] for r in dn]))
            L.append("")
        rho, p = S.spearman([r["GCS"] for r in sub], [r["expert_EF"] for r in sub])
        L.append(f"Spearman correlation of GCS with expert LVEF ({name(pm_)}): ρ = {f2(rho, 3)}, p = {p:.3g} (n = {len(sub)}).\n")
        self.md.append("\n".join(L))
        self.fig_strain_boxplots(sub, pm_)
        self.fig_strain_maps(pm_)

    def fig_strain_boxplots(self, sub, m):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
        for ax, k, lab in zip(axs, ("GCS", "GRS"), ("global circumferential strain at ES (%)", "global radial strain at ES (%)")):
            data = [100 * np.array([r[k] for r in sub if r["group"] == g and np.isfinite(r[k])], float) for g in GROUPS]
            bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color=INK, linewidth=1.4), showfliers=False)
            ax.set_xticks(range(1, len(GROUPS) + 1))  # 'labels=' was renamed 'tick_labels' and later removed: set them explicitly
            ax.set_xticklabels(GROUPS)
            for b in bp["boxes"]:
                b.set(facecolor="#cfe3f5", edgecolor=MUTE)
            rng = np.random.RandomState(0)
            for i, d in enumerate(data):
                ax.scatter(i + 1 + 0.12 * rng.randn(len(d)), d, s=9, color=COLORS["searaft_ft"], alpha=0.7, zorder=3)
            ax.axhline(0, color=MUTE, linewidth=0.8)
            ax.set_ylabel(lab, fontsize=8, color=MUTE)
            ax.grid(color=GRID, axis="y")
            ax.tick_params(labelsize=8, colors=MUTE)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        fig.suptitle(f"{name(m)}: strain by disease group (out-of-fold, all folds)", fontsize=9, color=INK, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(self.out / "fig_strain_boxplots.png", dpi=150)
        plt.close(fig)

    def pick_slice(self, ed_gt):
        from .metrics import slice_positions
        mids = slice_positions(ed_gt)["mid"]
        return int(mids[len(mids) // 2]) if len(mids) else int(np.argmax((ed_gt == 2).reshape(ed_gt.shape[0], -1).sum(1)))

    def fig_strain_maps(self, m):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from .strain import strain_maps
        recs = [r for r in self.strain if r["method"] == m]
        picks = []
        for g in ("NOR", "MINF"):
            c = sorted([r for r in recs if r["group"] == g and np.isfinite(r["GCS"])], key=lambda r: r["GCS"])
            if c:
                picks.append(c[len(c) // 2])  # the median-GCS patient of the group (not cherry-picked)
        if not picks:
            return
        fig, axs = plt.subplots(1, len(picks), figsize=(4.6 * len(picks), 4.2), squeeze=False)
        for ax, r in zip(axs[0], picks):
            d = self.cache.load(r["patient"])
            z = self.pick_slice(d["ed_gt"])
            flow = np.load(self.flow_path(r["patient"], m))["flow"].astype(np.float64)[:, z]
            ecc, _ = strain_maps(flow, d["ed_gt"][z] == 3, d["ed_gt"][z] == 2)
            ys, xs = np.nonzero(d["ed_gt"][z] > 0)
            y0, y1, x0, x1 = max(ys.min() - 6, 0), ys.max() + 7, max(xs.min() - 6, 0), xs.max() + 7
            ax.imshow(d["ed_img"][z][y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1)
            im = ax.imshow(100 * ecc[y0:y1, x0:x1], cmap="RdBu", vmin=-30, vmax=30, alpha=0.9)
            ax.set_title(f"{r['patient']} ({r['group']}), slice {z}\nmedian-GCS patient of the group, GCS {100 * r['GCS']:.1f}%", fontsize=8, color=INK, loc="left")
            ax.axis("off")
        fig.colorbar(im, ax=axs.ravel().tolist(), shrink=0.8, label="E_cc at ES (%)")
        fig.savefig(self.out / "fig_strain_maps.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------ qualitative
    def fig_qualitative(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from .warp import jacobian_det_2d, warp_mask_np
        ms = [m for m in ("searaft_ft", "searaft_Bstar", "corrmlp", "flowreg_10steps") if m in self.methods]
        base = PRIMARY if PRIMARY in self.methods else (ms[0] if ms else None)
        if base is None:
            return
        ok = [p for p in self.patients(base) if all(self.flow_path(p, m) is not None for m in ms)]
        if not ok:
            return
        order = sorted(ok, key=lambda p: self.rows["test"][(base, p)]["dice_mean"])
        picks = [order[int(q * (len(order) - 1))] for q in (0.25, 0.5, 0.75)]
        picks = list(dict.fromkeys(picks))
        fig, axs = plt.subplots(len(picks), 2 + 2 * len(ms), figsize=(2.2 * (2 + 2 * len(ms)), 2.3 * len(picks)), squeeze=False)
        for i, pid in enumerate(picks):
            d = self.cache.load(pid)
            z = self.pick_slice(d["ed_gt"])
            ys, xs = np.nonzero(d["ed_gt"][z] > 0)
            c0, c1 = int(ys.mean()), int(xs.mean())
            y0, y1, x0, x1 = max(c0 - 36, 0), min(c0 + 36, 128), max(c1 - 36, 0), min(c1 + 36, 128)
            sl = (slice(y0, y1), slice(x0, x1))

            def show(ax, img, masks=(), title=""):
                ax.imshow(img[sl], cmap="gray", vmin=0, vmax=1)
                for mk, col in masks:
                    for lab in (1, 2, 3):
                        if (mk[sl] == lab).any():
                            ax.contour((mk[sl] == lab).astype(float), levels=[0.5], colors=[col], linewidths=0.8)
                ax.set_title(title, fontsize=7, color=INK, loc="left")
                ax.axis("off")
            show(axs[i, 0], d["ed_img"][z], [(d["ed_gt"][z], "#00e676")], f"{pid} ED + expert mask")
            show(axs[i, 1], d["es_img"][z], [(d["es_gt"][z], "#ffd600")], "ES + expert mask")
            for j, m in enumerate(ms):
                flow = np.load(self.flow_path(pid, m))["flow"].astype(np.float32)
                warped = warp_mask_np(d["es_gt"], flow)
                dice = self.rows["test"][(m, pid)]["dice_mean"]
                show(axs[i, 2 + 2 * j], d["ed_img"][z], [(d["ed_gt"][z], "#00e676"), (warped[z], "#ff5252")], f"{name(m)}: warped ES (red) vs expert ED (green), Dice {100 * dice:.1f}")
                det = jacobian_det_2d(np.transpose(flow[:2], (1, 0, 2, 3)))[z]
                a = axs[i, 3 + 2 * j]
                a.imshow(det[sl], cmap="RdBu_r", vmin=0.4, vmax=1.6)
                fold = (det <= 0)[sl]
                a.imshow(np.ma.masked_where(~fold, fold), cmap="autumn", vmin=0, vmax=1, alpha=1.0)
                a.set_title(f"det J ({np.mean(det <= 0) * 100:.2f}% ≤ 0, folds in yellow)", fontsize=7, color=INK, loc="left")
                a.axis("off")
        fig.suptitle("Qualitative: test patients at the 25th / 50th / 75th percentile of B* Dice (fixed rule, not cherry-picked)", fontsize=9, color=INK, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(self.out / "fig_qualitative.png", dpi=140)
        plt.close(fig)

    # ------------------------------------------------------------------ driver
    def _csv(self, fname, hdr, rows):
        with open(self.out / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            w.writerows(rows)

    def run(self):
        t0 = time.time()
        if not self.rows["test"]:
            raise RuntimeError(f"no test rows found under {[str(r) for r in self.runs]} (fold*/rows/test_*.csv)")
        self.section("EF and volume curves", self.ef_section) if self.cache is not None else self.notes.append("no --cache: EF / strain / qualitative skipped")
        self.md_ef = self.md.pop() if self.md and self.md[-1].startswith("## Clinical validation 1") else None
        self.section("Table 1", self.table1)
        self.section("Table 1b", self.table1b)
        self.section("Primary comparisons", self.stats_primary)
        self.section("TTO effect", self.tto_effect)
        self.section("Table 2", self.table2)
        self.section("Table 3", self.table3)
        if self.md_ef:
            self.md.append(self.md_ef)
        if self.cache is not None:
            self.section("Strain", self.strain_section)
            self.section("Qualitative figure", self.fig_qualitative)
        self.write_summary(time.time() - t0)

    def write_summary(self, secs):
        tab1 = self.table_methods()
        miss = self.missing(tab1 + [m for m in self.methods if m.startswith("searaft_A_") or m.startswith("searaft_B_")]) if self.folds else []
        absent = [m for m in TABLE1 if m not in self.methods]
        sel = []
        for k, fd in sorted(self.state.items(), key=lambda x: int(x[0])):
            ls = fd.get("selections", {}).get("lambda_selection")
            if ls:
                sel.append(f"fold {k}: " + ", ".join(f"{v}* λ = {p['lambda']:g} ({p['rule']})" for v, p in ls.items()))
        L = ["# Analysis summary (5-fold CV)\n",
             f"Run folders: {', '.join(str(r) for r in self.runs)}. Folds present: {self.fold_ids}. Generated by `run_cv.py --queue analysis` in {fmt_secs(secs)}. "
             "The rules are in `PREREGISTRATION.md` of the run folder; nothing in this analysis was chosen after seeing test results.\n",
             "## Missing jobs / data\n"]
        L += ([f"- Methods with no test rows at all: {', '.join(name(m) for m in absent)}"] if absent else [])
        L += ([f"- Incomplete method × fold (test rows present / expected): " + ", ".join(f"{m} f{k} ({n}/{e})" for m, k, n, e in miss[:40]) + (" ..." if len(miss) > 40 else "")]
              if miss else [])
        L += ([f"- Failed analysis sections: " + "; ".join(self.failed)] if self.failed else [])
        L += self.notes or []
        if not (absent or miss or self.failed or self.notes):
            L.append("- none")
        L.append("")
        if sel:
            L += ["## Lambda selections (val only, per fold)\n"] + [f"- {s}" for s in sel] + [""]
        L += self.md
        L += ["## Deviations and notes\n",
              "- Folding by slice position and per-position Dice come from the same scoring code as every other number (`evaluate.score`); flows in `flows/` are float16 copies.",
              "- Volume curves: the baselines were trained on ED/ES pairs only; intermediate frames are outside their training distribution. FlowReg uses 1 and 2 sampler steps only for curves.",
              "- SEA-RAFT A* is weakly supervised (expert training masks of ED/ES pairs); B* is unsupervised.",
              "- Strain is computed from the ED→ES flow on the ED grid with in-plane 2D gradients; the through-plane component (3D methods) is ignored for comparability with the 2D methods.",
              "- Wilcoxon with many tied zero differences drops them (zero_method='wilcox'); p-values for folding metrics are approximate for that reason."]
        (self.out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        log(f"wrote {self.out / 'summary.md'}")


def run_analysis(a):
    from .folds import CVCache
    runs = a.runs or [a.out]
    cache = CVCache(a.cache, getattr(a, "cine_extra", None)) if a.cache is not None else None
    out = Path(a.out) / "analysis"
    A = Analysis(runs, cache, out, a.single_split_dir, a.smoke, getattr(a, "folds_file", None))
    A.run()
    return A
