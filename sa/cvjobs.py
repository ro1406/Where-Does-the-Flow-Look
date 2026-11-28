"""Jobs of the CV queues `main` and `flowreg` (see run_cv.py). One job = one (method, fold) unit of work:
train/select on the fold's train+val ONLY, evaluate val and test (test once), save flows (float16) and volume curves.

Layout of <out>:  PREREGISTRATION.md, config.json, env.txt, run_log.txt, state.json, searaft_recipe.json, timings.csv,
  fold<k>/{models,rows,flows,curves,train_curves,job_<name>/}, results_val.csv, results_test.csv
"""
import csv
import hashlib
import json
import math
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from . import GROUPS, ROOT
from . import recipe as RC
from .common import Timings, env_info, fmt_secs, log, read_json, set_log_file, write_json
from .curves import volume_curve, write_curve
from .folds import FOLDS_FILE, CVCache, assert_no_test, fold_splits, folds_hash, load_or_create_folds, prepare_cine_extra
from .jobq import Job, JobQueue, Notifier, gpu_label

SMOKE_SPLIT = (2, 1, 2)
SMOKE_STEPS, SMOKE_WARM, SMOKE_EVALS = 8, 2, 2
SMOKE_FT_STEPS, SMOKE_FT_EVAL, SMOKE_FRAMES = 6, 3, 4
LAMBDA_FILE = ROOT / "lambda_grids.json"
FARNEBACK_GRID = [{"winsize": w, "poly_n": p} for w in (9, 15, 21) for p in (5, 7)]
FLOWREG_STEPS = (1, 2, 10)
FLOWREG_CURVE_STEPS = (1, 2)
FT_LR, FT_BS, FT_LAMBDA_SMOOTH = 2e-5, 4, 0.05
LAMBDA_TOL = 0.005  # 0.5 Dice points (Dice stored as a fraction)

PRIMARY_TEXT = """## Primary comparisons (each on mean Dice and on 2D folding %, over the 150 out-of-fold patients)
1. `searaft_B*` versus every other method of Table 1 (identity, Farnebäck, VoxelMorph, CorrMLP, FlowReg-1/2/10, SEA-RAFT zero-shot, ft, A*).
2. `searaft_ft` versus `searaft_A*` and versus `searaft_B*`.
Test: paired two-sided Wilcoxon signed-rank over patients; Holm correction within each metric family (the set of comparisons above for that
metric); effect size = matched-pairs rank-biserial r; 95% CI = patient-level bootstrap (10,000 resamples, seed 0) of the mean paired
difference; the 5 per-fold mean differences are reported next to it.

## Primary strain test
Global circumferential strain at ES (GCS) of `searaft_B*`, MINF versus NOR, two-sided Mann-Whitney U on the 30 + 30 out-of-fold patients,
Cliff's delta, bootstrap 95% CI of the difference of medians (10,000 resamples). GCS: ED->ES flow on the ED grid, F = I + grad u (2D, in-plane),
Green-Lagrange E = (F^T F - I)/2, circumferential direction = perpendicular to the radius from the slice's LV-blood-pool centroid (expert ED LV mask),
averaged over the expert ED myocardium per slice, then over slices. Secondary: Kruskal-Wallis over the 5 groups + Dunn (Holm), the same for GRS,
Spearman correlation of GCS with expert LVEF. Sanity: GCS < 0 and GRS > 0 in NOR (flagged loudly if violated)."""


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


class CVRun:
    def __init__(self, a, queue):
        self.a, self.queue = a, queue
        self.out = Path(a.out).expanduser()
        self.out.mkdir(parents=True, exist_ok=True)
        set_log_file(self.out / "run_log.txt")
        from .common import resolve_device
        self.device = resolve_device(a.device)
        self.label = gpu_label(self.device, a.label)
        self.notify = Notifier(a.ntfy_topic, self.label, queue + ("-smoke" if a.smoke else ""))
        self.cache = CVCache(a.cache, a.cine_extra)
        self.smoke = a.smoke
        self.lambda_file = Path(a.lambda_file or LAMBDA_FILE).expanduser()
        self.folds_file = Path(a.folds_file or FOLDS_FILE).expanduser()
        self.F = load_or_create_folds(self.cache, self.folds_file, expect_total=(a.expect_total or None), seed=0)
        self.fhash = folds_hash(self.F)
        self.fold_ids = [0] if a.smoke else (a.folds if a.folds else list(range(self.F["n_folds"])))
        self.T = Timings()
        self.q = JobQueue(self.out, self.notify, est_fn=self.estimate, on_oom=self.on_oom)
        st = self.q.state
        st.setdefault("folds", {})
        st.setdefault("oom", {"accum": 1, "eval_bs": a.eval_batch_size})
        self.T = Timings.from_dict(st.get("timings", {}))
        self.pre_T = Timings()  # timings from earlier runs (smoke file, --timings-from) used for the first ETA
        for p in ([a.smoke_timings] if a.smoke_timings and not a.smoke else []) + list(a.timings_from or []):
            p = Path(p).expanduser()
            if p.exists():
                d = read_json(p)
                self.pre_T.data.update(Timings.from_dict(d.get("timings", d) if isinstance(d, dict) else {}).data)
        self.recipe_path = self.out / RC.RECIPE_NAME
        RC.write_default(self.recipe_path)
        self.n_frames = self.mean_frames()

    # ------------------------------------------------------------------ small helpers
    def mean_frames(self):
        try:
            m = self.cache.meta
            t = [m[p]["n_frames"] for p in self.F["groups"] if p in m and "n_frames" in m[p]]
            return float(np.mean(t)) if t else 28.0
        except Exception:  # noqa: BLE001
            return 28.0

    def fdir(self, k):
        d = self.out / f"fold{k}"
        for s in ("models", "rows", "flows", "curves", "train_curves"):
            (d / s).mkdir(parents=True, exist_ok=True)
        return d

    def splits(self, k):
        return fold_splits(self.F, k, self.smoke, SMOKE_SPLIT)

    def full_sizes(self):
        f = self.F["folds"][0]
        return len(f["train"]), len(f["val"]), len(f["test"])

    @property
    def eval_bs(self):
        return self.q.state["oom"]["eval_bs"]

    @property
    def accum(self):
        return self.q.state["oom"]["accum"]

    def on_oom(self, e):
        o = self.q.state["oom"]
        if o["accum"] >= 4 and o["eval_bs"] <= 1:
            return False
        o["accum"], o["eval_bs"] = min(o["accum"] * 2, 4), max(1, o["eval_bs"] // 2)
        self.q.save()
        msg = f"CUDA OOM -> fallback: SEA-RAFT micro-batch {FT_BS // o['accum']} x accum {o['accum']}, inference batch {o['eval_bs']}"
        log("!!! " + msg)
        self.notify(msg, "OOM fallback")
        return True

    def commit_timings(self):
        self.q.state["timings"] = self.T.to_dict()
        self.q.save()

    def merged_T(self):
        m = Timings()
        m.data.update(self.pre_T.data)
        m.data.update({k: v for k, v in self.T.data.items() if v[1] > 0})
        return m

    # ------------------------------------------------------------------ evaluation
    def _eval(self, k, split, pred, cfg="", with_hd=True, flows=False):
        from evaluate import evaluate, write_rows
        s = self.splits(k)
        pids = s[split]
        rows = evaluate(self.cache, pids, pred, split, cfg, self.T, with_hd, device=self.device,
                        save_flows=(self.fdir(k) / "flows") if flows else None, save_flow_pids=set(pids), flow_only=True)
        for r in rows:
            r["selected"], r["fold"] = "yes", k
        write_rows(self.fdir(k) / "rows" / f"{split}_{pred.name}.csv", rows)
        return rows

    def rebuild_results(self):
        from evaluate import read_rows, write_rows
        for split in ("val", "test"):
            rows = []
            for p in sorted(self.out.glob(f"fold*/rows/{split}_*.csv")):
                rows += read_rows(p)
            if rows:
                write_rows(self.out / f"results_{split}.csv", rows)

    def curves_for(self, k, pred, name=None):
        s = self.splits(k)
        rows = []
        for pid in s["test"]:
            r = volume_curve(self.cache, pid, pred, SMOKE_FRAMES if self.smoke else None, self.device, self.T, name or pred.name)
            rows += r
        for r in rows:
            r["method"], r["fold"] = name or pred.name, k
        write_curve(self.fdir(k) / "curves" / f"{name or pred.name}.csv", rows)

    def mean_dice(self, rows):
        from evaluate import mean_metric
        return mean_metric(rows)

    def finish(self, k, name, val_rows, test_rows, extra=None):
        """Record val/test headline numbers of one method in the state; return the headline text."""
        v, t = self.mean_dice(val_rows), self.mean_dice(test_rows) if test_rows else float("nan")
        fo = float(np.nanmean([r["pct_nonpos_jac_2d"] for r in test_rows])) if test_rows else float("nan")
        d = self.q.state["folds"].setdefault(str(k), {}).setdefault("results", {})
        d[name] = {"val_dice": v, "test_dice": t, "test_fold2d": fo, **(extra or {})}
        self.commit_timings()
        return f"{name}: val {100 * v:.2f} / test {100 * t:.2f}, folding {fo:.3f}%"

    def stats_record(self, k, name, r, test_rows=None):
        gpu = torch.cuda.get_device_name(0) if self.device.startswith("cuda") else "CPU"
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if self.device.startswith("cuda") else float("nan")
        d = self.q.state["folds"].setdefault(str(k), {}).setdefault("train_stats", {})
        d[name] = {"fold": k, "method": name, "steps": r.get("steps"), "epochs": r.get("epochs"), "best_step": r.get("best_step"),
                   "train_s": r.get("train_s"), "wall_s": r.get("wall_s"), "time_to_best_wall_s": r.get("time_to_best_wall_s"),
                   "peak_mem_gb": max([x for x in (r.get("peak_mem_train_gb"), peak) if x == x and x is not None] or [float("nan")]),
                   "gpu": gpu, "label": self.label, "batch_size": r.get("batch_size"), "accum": r.get("accum", 1),
                   "n_train": len(self.splits(k)["train"])}
        self.write_timings_csv()

    def write_timings_csv(self):
        rows = []
        for k, fd in sorted(self.q.state["folds"].items(), key=lambda x: int(x[0])):
            rows += list(fd.get("train_stats", {}).values())
        if not rows:
            return
        cols = ["fold", "method", "n_train", "steps", "epochs", "best_step", "train_s", "wall_s", "time_to_best_wall_s", "peak_mem_gb",
                "batch_size", "accum", "gpu", "label"]
        tmp = self.out / "timings.csv.tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        tmp.replace(self.out / "timings.csv")

    def reset_peak(self):
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------------ jobs: classical
    def job_identity(self, k):
        from .methods import Identity
        v = self._eval(k, "val", Identity(), "-")
        t = self._eval(k, "test", Identity(), "-", flows=True)
        return self.finish(k, "identity", v, t)

    def job_farneback(self, k):
        from evaluate import mean_metric
        from .methods import Farneback
        s = self.splits(k)
        assert_no_test(s, s["val"], "farneback selection")
        scores = {}
        for g in FARNEBACK_GRID:
            name = f"win{g['winsize']}_polyn{g['poly_n']}"
            from evaluate import evaluate
            scores[name] = mean_metric(evaluate(self.cache, s["val"], Farneback(**g), "val", name, self.T, False, progress=False))
        best = max(scores, key=scores.get)
        g = [g for g in FARNEBACK_GRID if f"win{g['winsize']}_polyn{g['poly_n']}" == best][0]
        pred = Farneback(**g)
        v, t = self._eval(k, "val", pred, best), self._eval(k, "test", pred, best, flows=True)
        self.q.state["folds"].setdefault(str(k), {}).setdefault("selections", {})["farneback"] = {"config": best, "params": g, "grid": scores}
        self.curves_for(k, pred)
        return self.finish(k, "farneback", v, t, {"config": best})

    def job_searaft_zs(self, k):
        from evaluate import evaluate, mean_metric
        from .methods import SeaRaft
        from .searaft import build_model
        s = self.splits(k)
        assert_no_test(s, s["val"], "searaft_zs selection")
        scores = {}
        for ck in self.a.ckpts:
            model = build_model(ck, device=self.device)
            for sc in self.a.scales:
                pred = SeaRaft(model, sc, None, self.device, self.a.amp, self.eval_bs, name="searaft_zs")
                scores[f"{ck}|s{sc}"] = mean_metric(evaluate(self.cache, s["val"], pred, "val", f"{ck}|s{sc}", self.T, False,
                                                             progress=False, device=self.device))
            del model
        best = max(scores, key=scores.get)
        ck, sc = best.split("|s")
        model = build_model(ck, device=self.device)
        pred = SeaRaft(model, int(sc), None, self.device, self.a.amp, self.eval_bs, name="searaft_zs")
        v, t = self._eval(k, "val", pred, best), self._eval(k, "test", pred, best, flows=True)
        self.q.state["folds"].setdefault(str(k), {}).setdefault("selections", {})["searaft_zs"] = {
            "ckpt": ck, "scale": int(sc), "config": best, "val_dice": scores[best], "grid": scores}
        return self.finish(k, "searaft_zs", v, t, {"config": best})

    # ------------------------------------------------------------------ jobs: SEA-RAFT fine-tunes
    def zs_sel(self, k):
        return self.q.state["folds"][str(k)]["selections"]["searaft_zs"]

    def sr_predictor(self, k, name, ckpt, rcp, tto=None):
        """SEA-RAFT predictor with the recipe's input mode / iterations. NO test-time optimisation unless `tto` is passed: it is used
        only by job_tto_eval (test ED->ES pairs of the selected models), never for validation, lambda selection or volume curves."""
        from .searaft_ext import SeaRaftExt, load_model
        zs = self.zs_sel(k)
        model = load_model(zs["ckpt"], ckpt, self.device)
        return SeaRaftExt(model, zs["scale"], rcp.get("iters"), rcp["input_mode"], self.device, self.a.amp, self.eval_bs, name=name,
                          tto=tto, lam=self.tto_lambda(), micro_bs=max(1, FT_BS // self.accum), timings=self.T)

    def tto_lambda(self):
        """Variant-B weight inside TTO: the middle value of the frozen B grid (as in the improve queue)."""
        try:
            g = self.lambda_grids()["B"]
            return float(g[len(g) // 2])
        except Exception:  # noqa: BLE001
            return 1.0

    def job_searaft_ft(self, k, variant="none", lam=0.0):
        """variant none = `searaft_ft` (loss from the recipe), A / B = lambda-sweep runs (recipe input mode / iters / TTO)."""
        import finetune_physics as ftp
        s = self.splits(k)
        fd = self.fdir(k)
        name = "searaft_ft" if variant == "none" else f"searaft_{variant}_{lam:g}"
        rcp = RC.snapshot(self.recipe_path, fd / f"job_{name}")  # read WHEN THE JOB STARTS, copied into the job folder
        if variant == "none":
            variant, lam = rcp["loss"]["variant"], float(rcp["loss"]["lam"])
        assert_no_test(s, s["train"] + s["val"], name)
        zs = self.zs_sel(k)
        steps = SMOKE_FT_STEPS if self.smoke else self.a.ft_steps
        every = SMOKE_FT_EVAL if self.smoke else self.a.ft_eval_every
        self.reset_peak()
        r = ftp.train(self.cache, s["train"], s["val"], fd / "models", name, zs["ckpt"], zs["scale"], steps, FT_BS, FT_LR, every,
                      self.device, self.a.amp, FT_LAMBDA_SMOOTH, variant=variant, lam=lam, seed=self.a.seed, timings=self.T,
                      eval_batch_size=self.eval_bs, input_mode=rcp["input_mode"], accum=self.accum, iters=rcp.get("iters"))
        (fd / "models" / f"{name}_last.pt").unlink(missing_ok=True)
        for ext in ("csv", "png"):
            f = fd / "models" / f"{name}_curve.{ext}"
            if f.exists():
                shutil.copy(f, fd / "train_curves" / f.name)
        pred = self.sr_predictor(k, name, r["ckpt"], rcp)
        v = self._eval(k, "val", pred, f"{zs['config']}|step{r['best_step']}")
        t = self._eval(k, "test", pred, f"{zs['config']}|step{r['best_step']}", flows=True)
        r["epochs"] = None
        self.stats_record(k, name, r)
        sel = self.q.state["folds"][str(k)].setdefault("selections", {})
        sel[name] = {"ckpt": r["ckpt"], "val_dice": self.mean_dice(v), "best_step": r["best_step"], "variant": variant, "lam": lam,
                     "recipe": rcp, "frac_pairs_with_region": r["frac_pairs_with_region"]}
        if name == "searaft_ft":
            self.curves_for(k, pred)
        return self.finish(k, name, v, t, {"best_step": r["best_step"]})

    def job_select_lambda(self, k):
        """Pre-registered rule per variant on VAL: largest lambda whose val mean Dice is within 0.5 points of the same fold's
        searaft_ft; if none, the lambda with the highest val Dice. Copies that run's rows/flows to searaft_{A,B}star and
        computes the volume curves of the selected runs."""
        from evaluate import read_rows, write_rows
        fd = self.fdir(k)
        sel = self.q.state["folds"][str(k)]["selections"]
        ft_v = sel["searaft_ft"]["val_dice"]
        grids = self.lambda_grids()
        picked = {}
        for var in ("A", "B"):
            cands = [(lam, sel[f"searaft_{var}_{lam:g}"]["val_dice"]) for lam in grids[var] if f"searaft_{var}_{lam:g}" in sel]
            if not cands:
                continue
            ok = [c for c in cands if c[1] >= ft_v - LAMBDA_TOL]
            lam = max(ok)[0] if ok else max(cands, key=lambda c: c[1])[0]
            src, dst = f"searaft_{var}_{lam:g}", f"searaft_{var}star"
            picked[var] = {"lambda": lam, "source": src, "rule": "largest within 0.5 pt of ft" if ok else "highest val Dice (none within 0.5 pt)",
                           "val_dice": sel[src]["val_dice"], "ft_val_dice": ft_v, "all": {f"{c[0]:g}": c[1] for c in cands}}
            for split in ("val", "test"):
                rows = read_rows(fd / "rows" / f"{split}_{src}.csv")
                for r in rows:
                    r["method"] = dst
                write_rows(fd / "rows" / f"{split}_{dst}.csv", rows)
            for f in (fd / "flows").glob(f"*_{src}.npz"):
                shutil.copy(f, fd / "flows" / f.name.replace(f"_{src}.npz", f"_{dst}.npz"))
            rcp = sel[src]["recipe"]
            pred = self.sr_predictor(k, dst, sel[src]["ckpt"], rcp)
            self.curves_for(k, pred, dst)
        sel["lambda_selection"] = picked
        self.commit_timings()
        return "; ".join(f"{v}*: lambda {p['lambda']:g} ({p['rule']})" for v, p in picked.items())

    def job_tto_eval(self, k):
        """Test-time optimisation (recipe `tto`) applied ONLY to the selected models searaft_ft, A*, B* on the test patients' ED->ES pairs.
        Writes test rows + flows as <model>_tto; the non-TTO rows stay as they are, so Dice is reported with and without TTO.
        Never used for validation, lambda selection or volume curves. The recipe is read when this job starts."""
        from evaluate import read_rows
        fd = self.fdir(k)
        rcp_now = RC.snapshot(self.recipe_path, fd / "job_tto_eval")
        tto = dict(rcp_now["tto"])
        forced = False
        if not tto.get("enabled"):
            if not self.smoke:
                return "TTO disabled in searaft_recipe.json: nothing to do"
            tto, forced = {"enabled": True, "steps": 30, "lr": 5e-5}, True  # smoke only: exercise + time the code path
        steps = min(int(tto["steps"]), 3) if self.smoke else int(tto["steps"])
        spec = {"enabled": True, "steps": steps, "lr": float(tto["lr"])}
        sel = self.q.state["folds"][str(k)]["selections"]
        out = []
        for base, key in (("searaft_ft", None), ("searaft_Astar", "A"), ("searaft_Bstar", "B")):
            src = base if key is None else sel["lambda_selection"][key]["source"]
            rcp_src = sel[src]["recipe"]  # input mode / iterations the checkpoint was trained with
            pred = self.sr_predictor(k, f"{base}_tto", sel[src]["ckpt"], rcp_src, tto=spec)
            rows = self._eval(k, "test", pred, f"TTO {steps} steps lr {spec['lr']:g}", flows=True)
            plain = read_rows(fd / "rows" / f"test_{base}.csv")
            d_t, d_p = self.mean_dice(rows), self.mean_dice(plain)
            f_t = float(np.nanmean([r["pct_nonpos_jac_2d"] for r in rows]))
            f_p = float(np.nanmean([r["pct_nonpos_jac_2d"] for r in plain]))
            self.q.state["folds"][str(k)].setdefault("results", {})[f"{base}_tto"] = {
                "test_dice": d_t, "test_dice_without_tto": d_p, "test_fold2d": f_t, "test_fold2d_without_tto": f_p, "tto": spec}
            out.append(f"{base}: {100 * d_p:.2f} -> {100 * d_t:.2f} with TTO (folding {f_p:.3f} -> {f_t:.3f}%)")
        self.commit_timings()
        return ("[SMOKE: TTO forced on, recipe has it disabled] " if forced else "") + "; ".join(out)

    def lambda_grids(self):
        if self.lambda_file.exists():
            return read_json(self.lambda_file)
        raise RuntimeError(f"{self.lambda_file} missing: run the smoke test (it calibrates and freezes the lambda grids) first")

    # ------------------------------------------------------------------ jobs: trained baselines
    def job_voxelmorph(self, k):
        import train_voxelmorph as tv
        from .methods import VoxelMorphPredictor
        s, fd = self.splits(k), self.fdir(k)
        assert_no_test(s, s["train"] + s["val"], "voxelmorph")
        epochs, every = (2, 1) if self.smoke else (self.a.vxm_epochs, 10)
        self.reset_peak()
        t_wall, step0 = time.perf_counter(), self.T.data.get("vxm_step", (0.0, 0))[0]
        res = [tv.train(self.cache, s["train"], s["val"], lam, epochs, fd / "models", self.device, self.a.amp, 1e-4, every, "mse",
                        self.a.seed, timings=self.T) for lam in self.a.vxm_lambdas]
        wall = time.perf_counter() - t_wall
        train_s = self.T.data.get("vxm_step", (0.0, 0))[0] - step0
        best = max(res, key=lambda r: r["best_val_dice"])
        for r in res:
            h = Path(r["history"])
            if h.exists():
                shutil.copy(h, fd / "train_curves" / h.name)
            if r is not best:
                Path(r["ckpt"]).unlink(missing_ok=True)
        pred = VoxelMorphPredictor(tv.load(best["ckpt"], self.device), self.device, self.a.amp)
        cfg = f"lam{best['lam']:g}_ep{best['best_epoch']}"
        v, t = self._eval(k, "val", pred, cfg), self._eval(k, "test", pred, cfg, flows=True)
        self.curves_for(k, pred)
        stats = {"steps": sum(r["steps"] for r in res), "epochs": epochs, "best_step": best["best_epoch"], "batch_size": 1,
                 "train_s": train_s, "wall_s": wall, "peak_mem_train_gb": float("nan")}
        self.stats_record(k, "voxelmorph", stats)
        self.q.state["folds"][str(k)].setdefault("selections", {})["voxelmorph"] = {
            "lam": best["lam"], "epoch": best["best_epoch"], "per_lambda": {f"{r['lam']:g}": r["best_val_dice"] for r in res}}
        return self.finish(k, "voxelmorph", v, t, {"config": cfg})

    def corrmlp_budget(self, k):
        """100 passes over the fold's training pairs (one 'epoch' = one pass), as in baselines_timing."""
        return self.a.corrmlp_epochs, len(self.splits(k)["train"])

    def job_corrmlp(self, k):
        import train_corrmlp as tc
        from .baselines import CorrMLPPredictor
        s, fd = self.splits(k), self.fdir(k)
        assert_no_test(s, s["train"] + s["val"], "corrmlp")
        ep, spe = self.corrmlp_budget(k)
        self.reset_peak()
        r = tc.train(self.cache, s["train"], s["val"], fd / "models", self.device, self.a.seed, self.T, epochs=ep, steps_per_epoch=spe,
                     n_evals=SMOKE_EVALS if self.smoke else self.a.n_evals, max_steps=SMOKE_STEPS if self.smoke else None)
        (fd / "models" / "corrmlp_last.pt").unlink(missing_ok=True)
        self._copy_curves(fd, "corrmlp")
        pred = CorrMLPPredictor(tc.load(r["ckpt"], self.device), self.device)
        cfg = f"step{r['best_step']}"
        v, t = self._eval(k, "val", pred, cfg), self._eval(k, "test", pred, cfg, flows=True)
        self.curves_for(k, pred)
        self.stats_record(k, "corrmlp", r)
        return self.finish(k, "corrmlp", v, t, {"best_step": r["best_step"]})

    def job_flowreg(self, k):
        import train_flowreg as tr
        from .baselines import FlowRegPredictor
        s, fd = self.splits(k), self.fdir(k)
        assert_no_test(s, s["train"] + s["val"], "flowreg")
        self.reset_peak()
        r = tr.train(self.cache, s["train"], s["val"], fd / "models", self.device, self.a.seed, self.T, epochs=self.a.flowreg_epochs,
                     warmup_epochs=self.a.flowreg_warmup_epochs, batch_size=1, n_evals=SMOKE_EVALS if self.smoke else self.a.n_evals,
                     select_steps=10, max_steps=SMOKE_STEPS if self.smoke else None, warmup_steps=SMOKE_WARM if self.smoke else None)
        (fd / "models" / "flowreg_last.pt").unlink(missing_ok=True)
        self._copy_curves(fd, "flowreg")
        model = tr.load(r["ckpt"], self.device)
        heads, v_all, t_all = [], [], []
        for n in FLOWREG_STEPS:
            pred = FlowRegPredictor(model, n, self.device, seed=self.a.seed)
            cfg = f"{n}steps|step{r['best_step']}"
            v, t = self._eval(k, "val", pred, cfg), self._eval(k, "test", pred, cfg, flows=True)
            if n in FLOWREG_CURVE_STEPS:  # 10 steps is too slow for every cine frame
                self.curves_for(k, pred)
            heads.append(self.finish(k, pred.name, v, t, {"best_step": r["best_step"]}))
        self.stats_record(k, "flowreg", r)
        return " | ".join(heads)

    def _copy_curves(self, fd, name):
        for ext in ("csv", "png"):
            f = fd / "models" / f"{name}_curve.{ext}"
            if f.exists():
                shutil.copy(f, fd / "train_curves" / f.name)

    # ------------------------------------------------------------------ queue definition
    def jobs(self):
        J = []

        def add(key, kind, fn, deps=(), **meta):
            J.append(Job(key, kind, fn, tuple(deps), meta))

        K = self.fold_ids
        if self.queue == "main":
            for k in K:
                add(f"corrmlp:f{k}", "corrmlp", lambda k=k: self.job_corrmlp(k), fold=k)
            grids = self.lambda_grids()
            for k in K:
                add(f"identity:f{k}", "identity", lambda k=k: self.job_identity(k), fold=k)
                add(f"farneback:f{k}", "farneback", lambda k=k: self.job_farneback(k), fold=k)
                add(f"searaft_zs:f{k}", "searaft_zs", lambda k=k: self.job_searaft_zs(k), fold=k)
                zs = [f"searaft_zs:f{k}"]
                add(f"searaft_ft:f{k}", "searaft_ft", lambda k=k: self.job_searaft_ft(k), zs, fold=k, variant="none")
                names = ["searaft_ft"]
                for var in ("A", "B"):
                    for lam in grids[var]:
                        add(f"searaft_{var}_{lam:g}:f{k}", f"searaft_{var}", lambda k=k, var=var, lam=lam: self.job_searaft_ft(k, var, lam),
                            zs, fold=k, variant=var)
                add(f"select_lambda:f{k}", "select_lambda", lambda k=k: self.job_select_lambda(k),
                    [f"searaft_ft:f{k}"] + [f"searaft_{v}_{lam:g}:f{k}" for v in ("A", "B") for lam in grids[v]], fold=k)
                add(f"tto_eval:f{k}", "tto_eval", lambda k=k: self.job_tto_eval(k), [f"select_lambda:f{k}"], fold=k)
                add(f"voxelmorph:f{k}", "voxelmorph", lambda k=k: self.job_voxelmorph(k), fold=k)
        elif self.queue == "flowreg":
            for k in K:
                add(f"flowreg:f{k}", "flowreg", lambda k=k: self.job_flowreg(k), fold=k)
        else:
            raise ValueError(self.queue)
        return J

    # ------------------------------------------------------------------ ETA (measured per-unit timings only)
    def estimate(self, job):
        T = self.merged_T()
        ntr, nv, nt = self.full_sizes()
        nfold_tr = ntr
        pu = lambda k: T.per_unit(k)  # noqa: E731

        def vol(prefix):
            ks = [k for k in T.data if k.startswith(prefix) and T.data[k][1] > 0]
            return float(np.mean([T.per_unit(k) for k in ks])) if ks else None

        hd = pu("score_hd") or 0.0
        nfr = self.n_frames
        def cur(name):
            """volume-curve time for nt test patients: measured per-frame time, else the method's per-volume inference time."""
            t = pu(f"curve_frame:{name}")
            if t is None:
                t = vol(f"volume:{name}:") or (vol("volume:searaft_ft:") if name.startswith("searaft") else None) or 0.0
            return t * nt * nfr
        kind = job.kind

        def need(*xs):
            return None if any(x is None for x in xs) else True

        if kind == "identity":
            return (nv + nt) * ((vol("volume:identity:") or 0.0) + hd)
        if kind == "farneback":
            v = vol("volume:farneback:")
            return None if v is None else nv * len(FARNEBACK_GRID) * v + (nv + nt) * (v + hd) + cur("farneback")
        if kind == "searaft_zs":
            v = vol("volume:searaft_zs:")
            return None if v is None else nv * len(self.a.ckpts) * len(self.a.scales) * v + (nv + nt) * (v + hd)
        if kind in ("searaft_ft", "searaft_A", "searaft_B"):
            var = job.meta.get("variant", "none")
            s = pu(f"ft_step_{var}") or pu("ft_step_none") or pu("ft_step")
            ev = pu("ft_val_eval")
            if not need(s, ev):
                return None
            steps, every = self.a.ft_steps, self.a.ft_eval_every
            v = vol("volume:searaft_ft:") or vol("volume:searaft_") or ev
            extra = cur("searaft_ft") if kind == "searaft_ft" else 0.0
            return steps * s + (steps // every + 1) * nv * ev + (nv + nt) * (v + hd) + extra
        if kind == "select_lambda":
            c = cur("searaft_Astar") or cur("searaft_ft")
            return 2 * c
        if kind == "tto_eval":
            return self.tto_eval_cost(T, steps=None)
        if kind == "voxelmorph":
            s, ev, v = pu("vxm_step"), pu("vxm_val_eval"), vol("volume:voxelmorph:")
            if not need(s, ev, v):
                return None
            ep = self.a.vxm_epochs
            return (len(self.a.vxm_lambdas) * (ep * 2 * nfold_tr * s + math.ceil(ep / 10) * nv * ev) + (nv + nt) * (v + hd) + cur("voxelmorph"))
        if kind == "corrmlp":
            s, ev, v = pu("corrmlp_step"), pu("corrmlp_val_eval"), vol("volume:corrmlp:")
            if not need(s, ev, v):
                return None
            steps = self.a.corrmlp_epochs * nfold_tr
            return steps * s + self.a.n_evals * nv * ev + (nv + nt) * (v + hd) + cur("corrmlp")
        if kind == "flowreg":
            sw, s, ev = pu("flowreg_warm_step"), pu("flowreg_step"), pu("flowreg_val_eval")
            vs = [vol(f"volume:flowreg_{n}step{'' if n == 1 else 's'}:") for n in FLOWREG_STEPS]
            if not need(sw, s, ev, *vs):
                return None
            spe = nfold_tr
            steps, warm = self.a.flowreg_epochs * spe, self.a.flowreg_warmup_epochs * spe
            return (warm * sw + (steps - warm) * s + self.a.n_evals * nv * ev + (nv + nt) * (sum(vs) + 3 * hd) +
                    cur("flowreg_1step") + cur("flowreg_2steps"))
        return None

    def tto_eval_cost(self, T=None, steps=None):
        """Seconds of the TTO test evaluation of ft, A*, B* for one fold (0 if the recipe has TTO disabled and steps is None).
        steps=N forces the hypothetical cost of N-step TTO (used to tell what enabling it would add)."""
        T = T or self.merged_T()
        if steps is None:
            try:
                rc = RC.load(self.recipe_path)
            except Exception:  # noqa: BLE001
                return 0.0
            if not rc["tto"].get("enabled"):
                return 0.0
            steps = int(rc["tto"]["steps"])
        s, pr = T.per_unit("tto_step"), T.per_unit("tto_predict")
        if s is None or pr is None:
            return None
        nt = self.full_sizes()[2]
        return 3 * nt * (steps * s + pr + (T.per_unit("score_hd") or 0.0))

    # ------------------------------------------------------------------ setup / run
    def setup(self):
        a = self.a
        env = env_info(self.device)
        (self.out / "env.txt").write_text(env + f"\nfolds.json hash: {self.fhash}\nmachine label: {self.label}\n", encoding="utf-8")
        need = set()
        for k in self.fold_ids:
            s = self.splits(k)
            need |= set(s["train"]) | set(s["val"]) | set(s["test"])
        n = prepare_cine_extra(self.cache, sorted(need), a.data_root)
        if n:
            log(f"prepared 4D cine for {n} patients into {self.cache.extra_cine}")
        if self.queue == "main":
            self.ensure_lambda_grids()
        if self.folds_file.exists():
            shutil.copy(self.folds_file, self.out / "folds.json")
        write_json(self.out / "config.json", {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                                              "queue": self.queue, "folds": self.fold_ids, "folds_hash": self.fhash,
                                              "sizes": self.full_sizes(), "recipe_default": RC.DEFAULT_RECIPE})
        self.write_prereg()

    def prepare_only(self):
        """`--queue prepare`: folds.json + the 4D cine of ALL 150 patients (cine_extra), nothing else. Run once; copy the cache and
        folds.json to the other machine afterwards."""
        n = prepare_cine_extra(self.cache, sorted(self.F["groups"]), self.a.data_root)
        missing = [p for p in self.F["groups"] if not self.cache.has_cine(p)]
        msg = (f"prepare: folds.json hash {self.fhash} ({self.folds_file}); 4D cine built for {n} patients into {self.cache.extra_cine}; "
               f"{len(self.F['groups']) - len(missing)}/{len(self.F['groups'])} patients have a cine")
        log(msg)
        self.notify(msg, "prepare done")
        if missing:
            raise RuntimeError(f"cine still missing for {missing[:5]}")
        return msg

    def ensure_lambda_grids(self):
        """Calibrate the lambda grids on a few TRAIN batches of fold 0 at the start of fine-tuning (zero-shot weights) and freeze
        them in lambda_grids.json (code folder, shipped to every machine). Never overwritten once it exists."""
        import finetune_physics as ftp
        from .searaft import DEFAULT_CKPT
        s0 = self.splits(0)
        cal = ftp.calibrate(self.cache, s0["train"], DEFAULT_CKPT, self.a.cal_scale, self.device, self.a.amp,
                            n_batches=4 if self.smoke else 16, grids={"A": ftp.LAMBDA_A0, "B": ftp.LAMBDA_B0})
        for v in ("A", "B"):
            c = cal[v]
            log(f"CALIBRATION variant {v}: lam*L_term/L_photo at the start of fine-tuning (per start-grid value) "
                f"{ {k: round(x, 5) for k, x in c['ratios_start_grid'].items()} }; grid shifted by "
                f"{c['decades_shifted']} decade(s) so that the middle value's ratio lies in [0.01, 1]; frozen grid {c['frozen_grid']} (pairs with region {100 * c['frac_pairs_with_region']:.0f}%)")
        if self.lambda_file.exists():
            old = read_json(self.lambda_file)
            log(f"{self.lambda_file.name} already exists and stays FROZEN (A {old['A']}, B {old['B']}); this calibration would give "
                f"A {cal['A']['frozen_grid']}, B {cal['B']['frozen_grid']}")
            return
        write_json(self.lambda_file, {"A": cal["A"]["frozen_grid"], "B": cal["B"]["frozen_grid"], "calibration": cal, "created": now_iso(),
                                 "machine": self.label, "base_ckpt": DEFAULT_CKPT, "scale": self.a.cal_scale, "smoke": self.smoke})
        log(f"froze lambda grids in {self.lambda_file}: A {cal['A']['frozen_grid']}, B {cal['B']['frozen_grid']}")

    def write_prereg(self):
        path = self.out / "PREREGISTRATION.md"
        grids = read_json(self.lambda_file) if self.lambda_file.exists() else None
        a = self.a
        body = [f"# Pre-registration (written before any job of this run)\n",
                "## Data and folds",
                f"- 5-fold CV over all 150 ACDC patients (100 `training/` + 50 `testing/`), stratified by disease group; folds.json hash `{self.fhash}`.",
                f"- Per fold: test 30 (6 per group), val 10 (2 per group), train 110. Seed 0. Same cache, preprocessing and `evaluate.py` for every method.",
                "- No leakage: everything a model sees in training or selection comes from the fold's train/val patients; test patients are used for the "
                "single test evaluation per method only. Each fold's test set is evaluated once per method. No pretrained checkpoint trained on ACDC is used.",
                "## Methods and budgets",
                f"- identity; Farnebäck (grid of {len(FARNEBACK_GRID)} settings, picked on val); VoxelMorph (lambda {a.vxm_lambdas}, {a.vxm_epochs} epochs, picked on val); "
                f"SEA-RAFT zero-shot (checkpoint x scale picked on val); SEA-RAFT fine-tune ({a.ft_steps} steps, batch {FT_BS}, AdamW {FT_LR}, "
                "photometric + smoothness 0.05; best step on val); variants A/B; CorrMLP (official model/loss); FlowReg (official two-phase training; 1/2/10 sampler steps).",
                f"- CorrMLP and FlowReg: {a.corrmlp_epochs} passes over the fold's training pairs (110 pairs -> {a.corrmlp_epochs * 110} steps; FlowReg warm-up "
                f"{a.flowreg_warmup_epochs} passes), batch 1, as in `baselines_timing`. FSDiffReg is not run in CV.",
                "- SEA-RAFT recipe (input mode, inference iterations, test-time optimisation, loss of `searaft_ft`) is read from `searaft_recipe.json` when each "
                "SEA-RAFT job starts and copied to the job folder.",
                "- Test-time optimisation (if the recipe enables it) is applied ONLY when the selected models `searaft_ft`, `searaft_A*`, `searaft_B*` are evaluated on the "
                "test patients' ED->ES pairs (rows `<model>_tto`). It is never used in training-time validation, lambda selection or volume curves. Dice is reported "
                "with and without TTO for these three models; when TTO rows exist, the primary comparison family is computed with the TTO variants and repeated without TTO.",
                "## Selection rules (validation only)",
                "- Every hyper-parameter / checkpoint choice is made on the fold's 10 val patients.",
                "- Lambda selection per fold and variant: the LARGEST lambda whose val mean Dice is within 0.5 points of the same fold's `searaft_ft` val mean Dice; "
                "if none qualifies, the lambda with the highest val mean Dice. The picks are `searaft_A*` and `searaft_B*`. All lambdas are still evaluated on test "
                "for the ablation table and the Pareto plot.",
                f"- Frozen lambda grids (variant A: soft incompressibility on the expert myocardium mask of image1, weakly supervised; variant B: relu(0.1 - det J) everywhere, "
                f"unsupervised): " + (f"A = {grids['A']}, B = {grids['B']} (calibrated {grids['created']} on {grids['machine']}; start grids A [0.01, 0.1, 1], B [0.1, 1, 10], "
                                      "shifted by powers of ten until lam*L_term/L_photometric of the middle value lies in [0.01, 1])." if grids else "not applicable to this queue."),
                PRIMARY_TEXT,
                f"\nTimestamp of this file: {now_iso()}  (machine {self.label}, queue {self.queue}{', SMOKE' if self.smoke else ''})"]
        text = "\n".join(body)
        digest = hashlib.sha256(text.split("\nTimestamp of this file")[0].encode()).hexdigest()
        st = self.q.state
        if path.exists() and st.get("prereg_hash") and st["prereg_hash"] != digest:
            raise RuntimeError(f"{path} exists and the registered rules changed (e.g. folds, budgets or lambda grids). The analysis must follow the "
                               "pre-registration: use a new --out folder, or delete the file deliberately if no job has produced a result yet.")
        if not path.exists():
            path.write_text(text, encoding="utf-8")
        st["prereg_hash"] = digest
        self.q.save()

    def run(self):
        a = self.a
        self.setup()
        jobs = self.jobs()
        log(f"=== {self.queue} {'SMOKE' if self.smoke else 'FULL'} on {self.label}; folds {self.fold_ids}; {len(jobs)} jobs; folds hash {self.fhash}")
        eta, unk = self.q.eta(jobs)
        self.notify(f"START {'SMOKE' if self.smoke else 'FULL'}: {len(jobs)} jobs, folds {self.fold_ids}, device {self.device}"
                    + (f", ETA from earlier timings ~{fmt_secs(eta)}" + (f" (+{unk} jobs w/o data)" if unk else "") if eta else ""), "START")
        try:
            res = self.q.run(jobs)
        except BaseException as e:  # noqa: BLE001
            self.notify(f"ERROR (queue aborted) {type(e).__name__}: {str(e)[:300]}", "ERROR")
            raise
        self.rebuild_results()
        if a.smoke:
            self.smoke_report(jobs)
        bad = {k: v for k, v in res.items() if v != "done"}
        return res, bad

    def smoke_report(self, jobs):
        T = self.T
        lines = [f"MEASURED PER-UNIT TIMINGS (smoke run on {self.label}, {self.queue} queue):"]
        for k, v in sorted(T.to_dict().items()):
            lines.append(f"  {k:<58s} {v['per_unit_s']:9.3f} s/unit (n={v['count']})")
        lines.append(f"ESTIMATED FULL `{self.queue}` QUEUE (5 folds, 110/10/30 patients, from the measured timings above; mean {self.n_frames:.1f} cine frames):")
        by_kind, tot, miss = {}, 0.0, []
        for j in self.full_jobs():
            e = self.estimate(j)
            if e is None:
                miss.append(j.key)
                continue
            by_kind[j.kind] = by_kind.get(j.kind, 0.0) + e
            tot += e
        for kd, e in by_kind.items():
            lines.append(f"  {kd:<18s} ~{fmt_secs(e)} (all folds)")
        lines.append(f"  TOTAL ~{fmt_secs(tot)}" + (f"   (no timing data for: {sorted(set(m.split(':')[0] for m in miss))})" if miss else ""))
        if self.queue == "main":
            h = self.tto_eval_cost(T, steps=30)
            rc_on = RC.load(self.recipe_path)["tto"].get("enabled")
            if h is not None:
                lines.append(f"  test-time optimisation of the 3 selected models on the test pairs: recipe has TTO {'ENABLED' if rc_on else 'disabled'}; "
                             f"30-step TTO costs ~{fmt_secs(h)} per fold, ~{fmt_secs(5 * h)} for 5 folds "
                             f"({'included in the total above' if rc_on else 'NOT included in the total above'})")
        o = self.q.state["oom"]
        lines.append(f"  memory settings in use: accum {o['accum']}, inference batch {o['eval_bs']}")
        peaks = {k: v["peak_mem_gb"] for fd in self.q.state["folds"].values() for k, v in fd.get("train_stats", {}).items()}
        peaks = {k: v for k, v in peaks.items() if v is not None and v == v}
        if peaks:
            lines.append("  peak GPU memory: " + ", ".join(f"{k} {v:.2f} GB" for k, v in peaks.items()))
        txt = "\n".join(lines)
        log("\n" + txt)
        (self.out / "smoke_timings.txt").write_text(txt + "\n", encoding="utf-8")
        write_json(self.out / "smoke_timings.json", {"timings": T.to_dict()})
        if self.a.smoke_timings:
            sm = Path(self.a.smoke_timings)
            sm.parent.mkdir(parents=True, exist_ok=True)
            write_json(sm, {"timings": T.to_dict()})
        self.notify(f"SMOKE DONE. Full {self.queue} queue ETA ~{fmt_secs(tot)}\n" + "\n".join(f"{k}: {fmt_secs(v)}" for k, v in by_kind.items()), "SMOKE DONE")

    def full_jobs(self):
        """The job list of the FULL queue (all 5 folds), used for the smoke-time ETA."""
        keep = self.fold_ids
        self.fold_ids = list(range(self.F["n_folds"]))
        try:
            return self.jobs()
        finally:
            self.fold_ids = keep
