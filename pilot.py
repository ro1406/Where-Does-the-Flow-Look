"""SEA-RAFT x ACDC pilot orchestrator.

Stages (in order, resumable from cached outputs in --out/state.json):
  prepare -> unit_tests -> identity -> farneback -> searaft_zs -> voxelmorph -> searaft_ft
  -> evaluate_test -> report

NEW (baselines timing run): stages corrmlp, fsdiffreg, flowreg, w3_proxy, baselines_report (alias `--stages new`)
plug the official CorrMLP / FSDiffReg / FlowReg into the same cache, splits, warping and metrics; they never
touch the five pilot methods, whose results are read from --pilot-out. Optional extra stage export_old_flows
(inference only) writes ED->ES flows of the pilot methods for all test patients. See RUN_ON_REMOTE_BASELINES.md.

Smoke test (2 train / 1 val / 2 test patients, a few training steps, prints measured timings and
an ETA for the full pilot computed from them):
  python pilot.py --data-root <ACDC> --cache <cache> --out <out_smoke> --smoke
  python pilot.py --synthetic --cache <cache_syn> --out <out_syn> --smoke     # no ACDC needed
Full pilot:
  python pilot.py --data-root <ACDC> --cache <cache> --out <out_full>
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sa.common import (DEFAULT_NTFY_TOPIC, Timings, env_info, fmt_secs, log, ntfy,  # noqa: E402
                       read_json, resolve_device, seed_everything, set_log_file, write_json)

STAGES = ["prepare", "unit_tests", "identity", "farneback", "searaft_zs", "voxelmorph",
          "searaft_ft", "evaluate_test", "report"]
NEW_STAGES = ["corrmlp", "fsdiffreg", "flowreg", "w3_proxy", "baselines_report"]
EXTRA_STAGES = ["export_old_flows"]  # optional, never part of an alias
ALL_STAGES = STAGES + NEW_STAGES + EXTRA_STAGES
FLOWREG_STEPS = (1, 2, 10)
SMOKE_TRAIN_STEPS, SMOKE_WARMUP_STEPS, SMOKE_EVALS = 8, 2, 2
FULL_SPLIT = (90, 10, 50)
SMOKE_SPLIT = (2, 1, 2)
N_SAVE_FLOWS = 5
# Pre-registered thresholds (do not change after seeing results)
C1_MAX_IDENTITY_DICE = 0.95
C3_RANGE = (70.0, 80.0)
GO_MARGIN = 1.0
FARNEBACK_GRID = [{"winsize": w, "poly_n": p} for w in (9, 15, 21) for p in (5, 7)]

DECISION_TEXT = """PRE-REGISTERED DECISION (fixed before any result is seen)
| Outcome    | Condition                                                          | Meaning                             |
|------------|--------------------------------------------------------------------|-------------------------------------|
| STOP       | Any control C1-C4 fails                                            | Fix the bug before reading results  |
| GO         | searaft_ft test mean Dice >= our VoxelMorph test mean Dice - 1.0   | Proceed to the full project         |
| RECONSIDER | Otherwise                                                          | Consider the backup idea            |
Controls: C1 identity val mean Dice finite and < 0.95 | C2 SEA-RAFT ED->ES beats reversed on val |
C3 our VoxelMorph test mean Dice in [70, 80] (published 74.88) | C4 no test patient in train/val/4D data"""


class ControlFailed(RuntimeError):
    pass


def parse_args(argv=None):
    from sa.searaft import ALT_CKPT, DEFAULT_CKPT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, help="ACDC root containing training/ and testing/")
    ap.add_argument("--synthetic", action="store_true", help="generate + use the synthetic dataset")
    ap.add_argument("--cache", type=Path, required=True, help="preprocessed data cache directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stages", default="all",
                    help="'all' = the original pilot stages, 'new' = " + ",".join(NEW_STAGES) +
                         ", or a comma-separated subset of: " + ",".join(ALL_STAGES))
    ap.add_argument("--force", action="store_true", help="re-run the selected stages even if done")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=8, help="SEA-RAFT fine-tuning batch (slice pairs)")
    ap.add_argument("--eval-batch-size", type=int, default=16, help="slices per SEA-RAFT inference batch")
    ap.add_argument("--amp", dest="amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--ntfy-topic", default=DEFAULT_NTFY_TOPIC)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpts", nargs="+", default=[DEFAULT_CKPT, ALT_CKPT])
    ap.add_argument("--scales", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--ft-steps", type=int, default=3000)
    ap.add_argument("--ft-eval-every", type=int, default=250)
    ap.add_argument("--ft-lr", type=float, default=2e-5)
    ap.add_argument("--ft-lambda-smooth", type=float, default=0.05)
    ap.add_argument("--ft-w-charb", type=float, default=0.85)
    ap.add_argument("--ft-w-ssim", type=float, default=0.15)
    ap.add_argument("--vxm-epochs", type=int, default=150)
    ap.add_argument("--vxm-val-every", type=int, default=10)
    ap.add_argument("--vxm-lambdas", nargs="+", type=float, default=[0.01, 0.04])
    ap.add_argument("--vxm-sim", default="mse", choices=["mse", "ncc"])
    ap.add_argument("--vxm-lr", type=float, default=1e-4)
    # --- new baselines (official defaults; see train_*.py docstrings)
    ap.add_argument("--pilot-out", type=Path, default=None,
                    help="output folder of the finished pilot (results_test.csv, state.json, run_log.txt, models/)")
    ap.add_argument("--corrmlp-epochs", type=int, default=100)
    ap.add_argument("--corrmlp-steps-per-epoch", type=int, default=1000,
                    help="official 1000; 90 = one pass over the train pairs (the FlowReg paper's budget)")
    ap.add_argument("--fsdiffreg-epochs", type=int, default=700)
    ap.add_argument("--flowreg-epochs", type=int, default=100)
    ap.add_argument("--flowreg-warmup-epochs", type=int, default=2)
    ap.add_argument("--flowreg-batch-size", type=int, default=1, help="paper: 1; flowreg/train.yaml: 4")
    ap.add_argument("--flowreg-select-steps", type=int, default=10, help="sampler steps used for val checkpoint selection")
    ap.add_argument("--n-evals", type=int, default=20, help="validation passes per training run (~every 5%%)")
    ap.add_argument("--cpu-threads", type=int, default=1, help="torch threads when running on CPU (smoke tests only)")
    ap.add_argument("--smoke-timings", type=Path, default=None,
                    help="timings from a smoke run used for ETAs (default: <cache>/smoke_timings.json)")
    a = ap.parse_args(argv)
    a.stages = STAGES if a.stages == "all" else (NEW_STAGES if a.stages == "new" else
                                                [s.strip() for s in a.stages.split(",")])
    if "prepare" in a.stages and not a.synthetic and a.data_root is None:
        ap.error("--data-root is required for the prepare stage (or use --synthetic / --stages new on an existing cache)")
    bad = [s for s in a.stages if s not in ALL_STAGES]
    if bad:
        ap.error(f"unknown stages {bad}")
    if a.smoke_timings is None:
        a.smoke_timings = a.cache / "smoke_timings.json"
    return a


class Pilot:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        set_log_file(self.out / "run_log.txt")
        self.device = resolve_device(a.device)
        self.state_path = self.out / "state.json"
        self.state = read_json(self.state_path) if self.state_path.exists() else {}
        self.state.setdefault("stages", {})
        self.state.setdefault("selections", {})
        self.state.setdefault("controls", {})
        self.timings = Timings.from_dict(self.state.get("timings", {}))
        self.smoke_timings = Timings.from_dict(read_json(a.smoke_timings)) \
            if (not a.smoke and Path(a.smoke_timings).exists()) else None
        self.topic = a.ntfy_topic
        self.tag = "SMOKE" if a.smoke else "FULL"
        if a.smoke:
            self.ft_steps, self.ft_eval_every = 6, 3
            self.vxm_epochs, self.vxm_val_every = 2, 1
        else:
            self.ft_steps, self.ft_eval_every = a.ft_steps, a.ft_eval_every
            self.vxm_epochs, self.vxm_val_every = a.vxm_epochs, a.vxm_val_every
        self.n_evals = SMOKE_EVALS if a.smoke else a.n_evals
        if self.device == "cpu" and a.cpu_threads > 1:
            torch.set_num_threads(a.cpu_threads)
        from sa.data import Cache
        self.cache = Cache(a.cache)

    # ------------------------------------------------------------------ helpers
    def save(self):
        self.state["timings"] = self.timings.to_dict()
        write_json(self.state_path, self.state)

    @property
    def splits(self):
        from sa.data import subset_splits
        s = self.cache.splits
        return subset_splits(s, *SMOKE_SPLIT) if self.a.smoke else s

    def rows_path(self, name):
        return self.out / "rows" / f"{name}.csv"

    def save_rows(self, name, rows):
        from evaluate import write_rows
        write_rows(self.rows_path(name), rows)
        self.rebuild_results()

    def rebuild_results(self):
        """results_val.csv / results_test.csv. With --pilot-out the pilot's rows (read, never rerun) come first."""
        from evaluate import read_rows, write_rows
        from sa.report_new import NEW_METHODS
        val, test, new_test = [], [], []
        for st in ALL_STAGES:
            p = self.rows_path(f"val_{st}")
            if p.exists():
                val += read_rows(p)
        if self.rows_path("test").exists():
            test = read_rows(self.rows_path("test"))
        for m in NEW_METHODS:
            p = self.rows_path(f"test_{m}")
            if p.exists():
                new_test += read_rows(p)
        pilot = self.pilot_data() if new_test else None
        if pilot:
            write_rows(self.out / "results_val.csv", pilot["val_rows"] + val)
            write_rows(self.out / "results_test.csv", pilot["test_rows"] + test + new_test)
            write_rows(self.out / "results_test_new_only.csv", new_test)
            return pilot["val_rows"] + val, pilot["test_rows"] + test + new_test
        write_rows(self.out / "results_val.csv", val)
        if test or new_test:
            write_rows(self.out / "results_test.csv", test + new_test)
        return val, test + new_test

    def control(self, key, ok, detail, fatal=True):
        status = "PASS" if ok else "FAIL"
        if ok is None:
            status = "N/A"
        self.state["controls"][key] = {"status": status, "detail": detail}
        self.save()
        log(f"CONTROL {key}: {status} - {detail}")
        if status == "FAIL":
            if self.a.smoke:
                log(f"!!! {key} failed in SMOKE mode (tiny data): continuing so every code path runs, "
                    "but look at this before the full run.")
            elif not fatal:
                log(f"!!! WARNING {key} failed (non-fatal, run continues): {detail}")
                ntfy(self.topic, f"[{self.tag}] WARNING {key}: {detail}", "control warning")
            else:
                raise ControlFailed(f"{key} failed: {detail}")

    def config_dict(self):
        a = self.a
        return {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
                "device": self.device, "mode": self.tag,
                "effective": {"ft_steps": self.ft_steps, "ft_eval_every": self.ft_eval_every,
                              "vxm_epochs": self.vxm_epochs, "vxm_val_every": self.vxm_val_every,
                              "split_sizes": SMOKE_SPLIT if a.smoke else FULL_SPLIT},
                "preregistered": {"decision_table": DECISION_TEXT,
                                  "C1_max_identity_val_dice": C1_MAX_IDENTITY_DICE,
                                  "C3_voxelmorph_test_range": C3_RANGE, "GO_margin_points": GO_MARGIN},
                "grids": {"farneback": FARNEBACK_GRID, "searaft_ckpts": a.ckpts, "searaft_scales": a.scales,
                          "vxm_lambdas": a.vxm_lambdas},
                "protocol": {"grid": "1.5x1.5x3.15 mm, 128x128x32", "crop": "center crop/pad, image center",
                             "intensity": "per-volume 1-99 percentile clip to [0,1]",
                             "direction": "flow image1=ED image2=ES; warped_ES(x)=ES(x+u(x))"}}

    # ------------------------------------------------------------------ ETA
    def merged_timings(self):
        m = Timings()
        if self.smoke_timings is not None:
            m.data.update(self.smoke_timings.data)
        m.data.update({k: v for k, v in self.timings.data.items() if v[1] > 0})
        return m

    def estimates(self, T, full=True):
        """Seconds per stage for a FULL run (or the current run if full=False), from per-unit timings."""
        ntr, nv, nte = FULL_SPLIT if full else (SMOKE_SPLIT if self.a.smoke else FULL_SPLIT)
        a = self.a
        steps = a.ft_steps if full else self.ft_steps
        eve = a.ft_eval_every if full else self.ft_eval_every
        ep = a.vxm_epochs if full else self.vxm_epochs
        vev = a.vxm_val_every if full else self.vxm_val_every
        pu = lambda k, d=0.0: T.per_unit(k, d) or d  # noqa: E731

        def vol(prefix):
            ks = [k for k in T.data if k.startswith(prefix)]
            return float(np.mean([T.per_unit(k) for k in ks])) if ks else 0.0

        hd = pu("score_hd")
        zs_cfgs = [f"{c}|s{s}" for c in a.ckpts for s in a.scales]
        zs_total = sum(pu(f"volume:searaft_zs:{c}", vol("volume:searaft_zs:")) for c in zs_cfgs)
        sel_vol = lambda m: vol(f"volume:{m}:")  # noqa: E731
        est = {
            "prepare": pu("prepare_patient") * (ntr + nv + nte),
            "unit_tests": pu("unit_tests"),
            "identity": nv * (sel_vol("identity") + hd),
            "farneback": nv * len(FARNEBACK_GRID) * (sel_vol("farneback") + hd),
            "searaft_zs": nv * (zs_total + len(zs_cfgs) * hd + sel_vol("searaft_zs_reversed") + hd),
            "voxelmorph": len(a.vxm_lambdas) * (ep * 2 * ntr * pu("vxm_step")
                                                + math.ceil(ep / vev) * nv * pu("vxm_val_eval"))
            + nv * (sel_vol("voxelmorph") + hd),
            "searaft_ft": steps * pu("ft_step") + (steps // eve + 2) * nv * pu("ft_val_eval") + nv * hd,
            "evaluate_test": nte * (sum(sel_vol(m) for m in ("identity", "farneback", "voxelmorph",
                                                              "searaft_ft")) + sel_vol("searaft_zs") + 5 * hd),
            "report": pu("report", 15.0),
        }
        S = self.sched(full)
        nev = S["n_evals"]
        for key in ("corrmlp", "fsdiffreg"):
            est[key] = (S[key] * pu(f"{key}_step") + nev * nv * pu(f"{key}_val_eval") +
                        (nv + nte) * (vol(f"volume:{key}:") + hd) + nv * pu("score_nohd"))
        fr_inf = sum(vol(f"volume:flowreg_{n}step{'' if n == 1 else 's'}:") for n in FLOWREG_STEPS)
        est["flowreg"] = (S["flowreg_warm"] * pu("flowreg_warm_step") + (S["flowreg"] - S["flowreg_warm"]) * pu("flowreg_step")
                          + nev * nv * pu("flowreg_val_eval") + (nv + nte) * (fr_inf + len(FLOWREG_STEPS) * hd))
        est["w3_proxy"] = (ntr + nv) * pu("w3_proxy_patient")
        est["baselines_report"] = pu("baselines_report", 20.0)
        est["export_old_flows"] = nte * (sum(sel_vol(m) for m in ("identity", "farneback", "voxelmorph", "searaft_ft"))
                                         + sel_vol("searaft_zs"))
        return est

    def eta_after(self, stage):
        est = self.estimates(self.merged_timings(), full=not self.a.smoke)
        rest = ALL_STAGES[ALL_STAGES.index(stage) + 1:]
        rest = [s for s in rest if s in self.a.stages and not self.state["stages"].get(s, {}).get("done")]
        return sum(est[s] for s in rest)

    # ------------------------------------------------------------------ main loop
    def run(self):
        print(DECISION_TEXT, flush=True)
        seed_everything(self.a.seed)
        cfg = self.config_dict()
        write_json(self.out / "config.json", cfg)
        env = env_info(self.device)
        (self.out / "env.txt").write_text(env + "\n", encoding="utf-8")
        log(f"=== pilot {self.tag} start; out={self.out}; device={self.device}\n{env}")
        if set(self.a.stages) & set(NEW_STAGES):
            S = self.sched(False)
            start = (f"[{self.tag}] START device={self.device} stages={','.join(self.a.stages)} steps: corrmlp "
                     f"{S['corrmlp']}, fsdiffreg {S['fsdiffreg']}, flowreg {S['flowreg']} (bs {self.a.flowreg_batch_size}), "
                     f"evals {S['n_evals']}")
        else:
            start = (f"[{self.tag}] START device={self.device} stages={','.join(self.a.stages)} "
                     f"ft_steps={self.ft_steps} vxm_epochs={self.vxm_epochs} lambdas={self.a.vxm_lambdas} "
                     f"scales={self.a.scales} bs={self.a.batch_size} amp={self.a.amp}")
        ntfy(self.topic, start, "pilot START")
        if set(self.a.stages) & set(NEW_STAGES) and "prepare" not in self.a.stages and not self.cache.exists():
            raise RuntimeError(f"cache {self.a.cache} is not prepared: pass the pilot's --cache (or add the prepare stage)")
        t_run = time.time()
        try:
            for st in ALL_STAGES:
                if st not in self.a.stages:
                    continue
                if self.state["stages"].get(st, {}).get("done") and not self.a.force:
                    log(f"--- stage {st}: already done (cached), skipping")
                    continue
                log(f"--- stage {st}: start")
                t0 = time.time()
                headline = getattr(self, f"stage_{st}")()
                dt = time.time() - t0
                self.state["stages"][st] = {"done": True, "elapsed_s": dt, "headline": headline}
                self.save()
                eta = self.eta_after(st)
                msg = (f"[{self.tag}] stage {st} done in {fmt_secs(dt)}: {headline}. "
                       f"Elapsed {fmt_secs(time.time() - t_run)}, ETA remaining ~{fmt_secs(eta)}")
                log(msg)
                ntfy(self.topic, msg, f"stage {st}")
            if self.a.smoke:
                self.smoke_report()
            msg = self.end_message()
            log(msg)
            ntfy(self.topic, msg, "pilot END")
            return 0
        except ControlFailed as e:
            self.state["decision"] = ["STOP", f"STOP: {e}"]
            self.save()
            try:
                self.write_summary()
            except Exception as e2:  # summary is best effort here
                log(f"(could not write partial summary: {e2})")
            msg = f"[{self.tag}] STOP: {e}. Fix before reading results."
            log(msg)
            ntfy(self.topic, msg, "pilot STOP")
            return 2
        except BaseException as e:
            ntfy(self.topic, f"[{self.tag}] ERROR {type(e).__name__}: {str(e)[:500]}", "pilot ERROR")
            log(f"ERROR {type(e).__name__}: {e}")
            raise

    def end_message(self):
        test_rows = self.rebuild_results()[1]
        if set(self.a.stages) & set(NEW_STAGES):
            from sa.report import mean
            from sa.report_new import ORDER, by_method
            bm = by_method(test_rows)
            lines = [f"{m}: {mean(bm[m], 'dice_mean'):.2f}" for m in ORDER if m in bm]
            return f"[{self.tag}] END. Test mean Dice (%), pilot + new:\n" + "\n".join(lines)
        dec = self.state.get("decision", ["?", "report stage not run"])
        from sa.report import short_table
        return f"[{self.tag}] END. {dec[1]}\n{short_table(test_rows)}"

    # ------------------------------------------------------------------ stages
    def stage_prepare(self):
        import prepare_data
        from sa.data import check_no_leakage
        a = self.a
        if a.synthetic:
            root = Path(a.cache) / "synthetic_raw"
            if not (root / "training").exists():
                import make_synthetic
                make_synthetic.make(root, 15, 4, a.seed)
            expect, vpg = "", 1
        else:
            root, expect, vpg = a.data_root, "90,10,50", 2
        rep = prepare_data.run(root, a.cache, a.seed, vpg, expect,
                               smoke_counts=SMOKE_SPLIT if a.smoke else None)
        if rep["n_processed"]:
            self.timings.add("prepare_patient", rep["seconds"], rep["n_processed"])
        shutil.copy(self.cache.root / "splits.json", self.out / "splits.json")
        full = self.cache.splits
        cine = [p.name.replace("_4d.npy", "") for p in self.cache.cine_dir.glob("*_4d.npy")]
        probs = check_no_leakage(full, cine) + check_no_leakage(self.splits, None)
        self.control("C4 no test leakage", not probs,
                     "; ".join(probs) or f"test ({len(full['test'])}) disjoint from train/val; "
                                         f"4D cine set ({len(cine)} patients) contains no test patient")
        s = self.splits
        missing = [p for k in ("train", "val", "test") for p in s[k] if not self.cache.vol_path(p).exists()]
        if missing:
            raise RuntimeError(f"cache missing volumes for {missing[:5]}")
        return (f"full split {rep['counts']} (by group {rep['by_group']['val']} val); using "
                f"{len(s['train'])}/{len(s['val'])}/{len(s['test'])}")

    def stage_unit_tests(self):
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "pytest", str(ROOT / "tests"), "-q", "-p", "no:cacheprovider"],
                           cwd=str(ROOT), capture_output=True, text=True)
        self.timings.add("unit_tests", time.time() - t0)
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-15:])
        log("pytest output (tail):\n" + tail)
        (self.out / "unit_tests.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(f"unit tests failed (see {self.out / 'unit_tests.txt'})")
        return tail.splitlines()[-1] if tail else "ok"

    def _eval(self, pids, pred, split, config, with_hd=True, **kw):
        from evaluate import evaluate
        return evaluate(self.cache, pids, pred, split, config, self.timings, with_hd, device=self.device, **kw)

    def _mark(self, rows, selected):
        for r in rows:
            r["selected"] = "yes" if selected else ""
        return rows

    def stage_identity(self):
        from evaluate import mean_metric
        from sa.methods import Identity
        rows = self._mark(self._eval(self.splits["val"], Identity(), "val", "-"), True)
        self.save_rows("val_identity", rows)
        v = mean_metric(rows)
        self.control("C1 identity sanity", bool(np.isfinite(v) and v < C1_MAX_IDENTITY_DICE),
                     f"identity val mean Dice = {100 * v:.2f} (must be finite and < {100 * C1_MAX_IDENTITY_DICE:.0f})")
        return f"identity val mean Dice {100 * v:.2f}"

    def stage_farneback(self):
        from evaluate import mean_metric
        from sa.methods import Farneback
        all_rows, scores = [], {}
        for g in FARNEBACK_GRID:
            name = f"win{g['winsize']}_polyn{g['poly_n']}"
            rows = self._eval(self.splits["val"], Farneback(**g), "val", name)
            scores[name] = mean_metric(rows)
            all_rows.append((name, g, rows))
            log(f"farneback {name}: val mean Dice {100 * scores[name]:.2f}")
        best = max(scores, key=scores.get)
        out = []
        for name, g, rows in all_rows:
            out += self._mark(rows, name == best)
        self.save_rows("val_farneback", out)
        bg = [g for n, g, _ in all_rows if n == best][0]
        self.state["selections"]["farneback"] = {"params": bg, "config": best,
                                                 "val_dice": scores[best], "grid": scores}
        return f"best {best} val mean Dice {100 * scores[best]:.2f}"

    def stage_searaft_zs(self):
        from evaluate import mean_metric
        from sa.methods import SeaRaft
        from sa.searaft import build_model
        all_rows, scores = [], {}
        for ck in self.a.ckpts:
            model = build_model(ck, device=self.device)
            for s in self.a.scales:
                name = f"{ck}|s{s}"
                pred = SeaRaft(model, s, None, self.device, self.a.amp, self.a.eval_batch_size, name="searaft_zs")
                rows = self._eval(self.splits["val"], pred, "val", name)
                scores[name] = mean_metric(rows)
                all_rows.append((name, rows))
                log(f"searaft_zs {name}: val mean Dice {100 * scores[name]:.2f}")
            del model
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
        best = max(scores, key=scores.get)
        ck, s = best.split("|s")
        s = int(s)
        out = []
        for name, rows in all_rows:
            out += self._mark(rows, name == best)
        # C2 direction control with the selected configuration
        model = build_model(ck, device=self.device)
        rev = SeaRaft(model, s, None, self.device, self.a.amp, self.a.eval_batch_size, reverse=True,
                      name="searaft_zs_reversed")
        rrows = self._mark(self._eval(self.splits["val"], rev, "val", best), False)
        out += rrows
        self.save_rows("val_searaft_zs", out)
        vr = mean_metric(rrows)
        self.state["selections"]["searaft_zs"] = {"ckpt": ck, "scale": s, "config": best,
                                                  "val_dice": scores[best], "grid": scores,
                                                  "reversed_val_dice": vr}
        self.control("C2 direction check", scores[best] > vr,
                     f"val mean Dice ED->ES {100 * scores[best]:.2f} vs reversed {100 * vr:.2f} ({best})")
        return f"best {best} val mean Dice {100 * scores[best]:.2f} (reversed {100 * vr:.2f})"

    def stage_voxelmorph(self):
        import train_voxelmorph as tv
        from evaluate import mean_metric
        from sa.methods import VoxelMorphPredictor
        res = []
        for lam in self.a.vxm_lambdas:
            r = tv.train(self.cache, self.splits["train"], self.splits["val"], lam, self.vxm_epochs,
                         self.out / "models", self.device, self.a.amp, self.a.vxm_lr, self.vxm_val_every,
                         self.a.vxm_sim, self.a.seed, timings=self.timings)
            res.append(r)
            self.save()
        best = max(res, key=lambda r: r["best_val_dice"])
        model = tv.load(best["ckpt"], self.device)
        cfg = f"lam{best['lam']:g}_ep{best['best_epoch']}"
        rows = self._mark(self._eval(self.splits["val"], VoxelMorphPredictor(model, self.device, self.a.amp),
                                     "val", cfg), True)
        self.save_rows("val_voxelmorph", rows)
        self.state["selections"]["voxelmorph"] = {
            "lam": best["lam"], "epoch": best["best_epoch"], "ckpt": best["ckpt"], "sim": self.a.vxm_sim,
            "val_dice": mean_metric(rows), "per_lambda": {f"{r['lam']:g}": r["best_val_dice"] for r in res}}
        for r in res:
            h = Path(r["history"])
            if h.exists():
                shutil.copy(h, self.out / h.name)
        return f"best {cfg} val mean Dice {100 * mean_metric(rows):.2f}"

    def stage_searaft_ft(self):
        import finetune_searaft as ft
        from evaluate import mean_metric
        from sa.methods import SeaRaft
        zs = self.state["selections"]["searaft_zs"]
        a = self.a
        r = ft.train(self.cache, self.splits["train"], self.splits["val"], self.out / "models", zs["ckpt"],
                     zs["scale"], self.ft_steps, a.batch_size, a.ft_lr, self.ft_eval_every, self.device,
                     a.amp, a.ft_lambda_smooth, a.ft_w_charb, a.ft_w_ssim, seed=a.seed, timings=self.timings,
                     eval_batch_size=a.eval_batch_size)
        for f in ("finetune_curve.csv", "finetune_curve.png"):
            shutil.copy(self.out / "models" / f, self.out / f)
        model = ft.load_finetuned(r["ckpt"], zs["ckpt"], self.device)
        cfg = f"{zs['ckpt']}|s{zs['scale']}|step{r['best_step']}"
        pred = SeaRaft(model, zs["scale"], None, self.device, a.amp, a.eval_batch_size, name="searaft_ft")
        rows = self._mark(self._eval(self.splits["val"], pred, "val", cfg), True)
        self.save_rows("val_searaft_ft", rows)
        self.state["selections"]["searaft_ft"] = {"base_ckpt": zs["ckpt"], "scale": zs["scale"],
                                                  "best_step": r["best_step"], "ckpt": r["ckpt"],
                                                  "val_dice": mean_metric(rows), "steps": self.ft_steps,
                                                  "lr": a.ft_lr, "batch_size": a.batch_size,
                                                  "lambda_smooth": a.ft_lambda_smooth, "lambda_inc": 0.0}
        return f"best step {r['best_step']} val mean Dice {100 * mean_metric(rows):.2f}"

    # ------------------------------------------------------------------ NEW baselines (CorrMLP, FSDiffReg, FlowReg)
    def pilot_data(self):
        if not hasattr(self, "_pilot"):
            from sa.report_new import load_pilot
            self._pilot = load_pilot(self.a.pilot_out) if self.a.pilot_out else None
            if self.a.pilot_out and self._pilot is None:
                log(f"WARNING: --pilot-out {self.a.pilot_out} has no results_test.csv; the combined table will lack the "
                    "pilot methods")
        return self._pilot

    def gpu_name(self):
        return torch.cuda.get_device_name(0) if self.device.startswith("cuda") else "CPU"

    def sched(self, full):
        """Training lengths. full=True: the configured full-run schedule; full=False: what THIS run does (smoke: tiny)."""
        a = self.a
        ntr = FULL_SPLIT[0]
        if not full and self.cache.exists():
            ntr = len(self.splits["train"])
        elif not full:  # cache not prepared yet (START message): nominal size
            ntr = SMOKE_SPLIT[0] if a.smoke else FULL_SPLIT[0]
        spe_fr = -(-ntr // a.flowreg_batch_size)
        spe = {"corrmlp": a.corrmlp_steps_per_epoch, "fsdiffreg": ntr, "flowreg": spe_fr}
        if a.smoke and not full:
            n = SMOKE_TRAIN_STEPS
            return {"corrmlp": n, "fsdiffreg": n, "flowreg": n, "flowreg_warm": SMOKE_WARMUP_STEPS,
                    "n_evals": SMOKE_EVALS, "spe": spe}
        return {"corrmlp": a.corrmlp_epochs * a.corrmlp_steps_per_epoch, "fsdiffreg": a.fsdiffreg_epochs * ntr,
                "flowreg": a.flowreg_epochs * spe_fr, "flowreg_warm": a.flowreg_warmup_epochs * spe_fr,
                "n_evals": a.n_evals, "spe": spe}

    def _identity_val(self):
        from evaluate import mean_metric
        from sa.methods import Identity
        if "identity_val_dice" not in self.state:
            self.state["identity_val_dice"] = mean_metric(
                self._eval(self.splits["val"], Identity(), "val", "-", with_hd=False))
            self.save()
        return self.state["identity_val_dice"]

    def _finish_new(self, key, r, preds):
        """Val rows -> sanity control -> TEST ONCE (+ all test flows as float16) -> stats/selections."""
        from evaluate import mean_metric
        from sa.data import check_no_leakage
        s, a = self.splits, self.a
        val_rows = []
        for pred, cfg in preds:
            val_rows += self._mark(self._eval(s["val"], pred, "val", cfg), True)
        self.save_rows(f"val_{key}", val_rows)
        head = preds[-1][0].name
        v = mean_metric([x for x in val_rows if x["method"] == head])
        idv = self._identity_val()
        self.control(f"C5 {key} beats identity on val", v > idv,
                     f"{head} val mean Dice {100 * v:.2f} vs identity {100 * idv:.2f}", fatal=False)
        probs = check_no_leakage(self.cache.splits, [p.name.replace("_4d.npy", "") for p in self.cache.cine_dir.glob("*_4d.npy")])
        self.control("C4 no test leakage", not probs, "; ".join(probs) or "re-checked before test evaluation (new stages)")
        test = s["test"]
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        tests = {}
        for pred, cfg in preds:
            if self.rows_path(f"test_{pred.name}").exists() and not a.force:
                raise RuntimeError(f"test rows for {pred.name} already exist: the test set is evaluated ONCE per final config")
            rs = self._mark(self._eval(test, pred, "test", cfg, save_flows=self.out / "flows",
                                       save_flow_pids=set(test), flow_only=True), True)
            self.save_rows(f"test_{pred.name}", rs)
            tests[pred.name] = 100 * mean_metric(rs)
            log(f"TEST {pred.name}: mean Dice {tests[pred.name]:.2f}")
        r["peak_mem_infer_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30 if self.device.startswith("cuda") else float("nan")
        pk = [x for x in (r.get("peak_mem_train_gb"), r["peak_mem_infer_gb"]) if x is not None and np.isfinite(x)]
        r["peak_mem_gb"] = max(pk) if pk else float("nan")
        r["gpu"] = self.gpu_name()
        self.state.setdefault("train_stats", {})[key] = r
        self.state["selections"][key] = {"best_step": r["best_step"], "val_dice": r["best_val_dice"], "steps": r["steps"],
                                         "epochs": r.get("epochs"), "batch_size": r.get("batch_size"), "lr": r.get("lr"),
                                         "ckpt": r["ckpt"], "val_dice_final_config": v}
        self.save()
        for f in (f"{key}_curve.csv", f"{key}_curve.png"):
            if (self.out / "models" / f).exists():
                shutil.copy(self.out / "models" / f, self.out / f)
        t = " / ".join(f"{n} {d:.2f}" for n, d in tests.items())
        return f"best step {r['best_step']}/{r['steps']} val {100 * v:.2f}; test {t}; train {fmt_secs(r['wall_s'])}"

    def stage_corrmlp(self):
        import train_corrmlp as tc
        from sa.baselines import CorrMLPPredictor
        a, s, S = self.a, self.splits, self.sched(False)
        r = tc.train(self.cache, s["train"], s["val"], self.out / "models", self.device, a.seed, self.timings,
                     epochs=a.corrmlp_epochs, steps_per_epoch=a.corrmlp_steps_per_epoch, n_evals=S["n_evals"],
                     max_steps=S["corrmlp"] if a.smoke else None)
        model = tc.load(r["ckpt"], self.device)
        return self._finish_new("corrmlp", r, [(CorrMLPPredictor(model, self.device), f"step{r['best_step']}")])

    def stage_fsdiffreg(self):
        import train_fsdiffreg as tf
        from sa.baselines import FSDiffRegPredictor
        a, s, S = self.a, self.splits, self.sched(False)
        r = tf.train(self.cache, s["train"], s["val"], self.out / "models", self.device, a.seed, self.timings,
                     epochs=a.fsdiffreg_epochs, n_evals=S["n_evals"], max_steps=S["fsdiffreg"] if a.smoke else None)
        net = tf.load(r["ckpt"], self.device)
        r["note"] = "inference = 1 network evaluation (t=0), no sampling loop; 2000-step schedule is training only"
        return self._finish_new("fsdiffreg", r, [(FSDiffRegPredictor(net, self.device), f"step{r['best_step']}")])

    def stage_flowreg(self):
        import train_flowreg as tr
        from sa.baselines import FlowRegPredictor
        a, s, S = self.a, self.splits, self.sched(False)
        r = tr.train(self.cache, s["train"], s["val"], self.out / "models", self.device, a.seed, self.timings,
                     epochs=a.flowreg_epochs, warmup_epochs=a.flowreg_warmup_epochs, batch_size=a.flowreg_batch_size,
                     n_evals=S["n_evals"], select_steps=a.flowreg_select_steps,
                     max_steps=S["flowreg"] if a.smoke else None, warmup_steps=S["flowreg_warm"] if a.smoke else None)
        model = tr.load(r["ckpt"], self.device)
        r["note"] = "one network, no pretrained model; warmup then reflow; inference = N Heun steps + guidance"
        preds = [(FlowRegPredictor(model, n, self.device, seed=a.seed), f"{n}steps|step{r['best_step']}") for n in FLOWREG_STEPS]
        return self._finish_new("flowreg", r, preds)

    def stage_w3_proxy(self):
        from sa import w3
        s = self.splits
        res = w3.run(self.cache, s["train"], s["val"], self.out, self.timings)
        w3.figure(self.cache, res, self.out / "fig_w3_proxy.png")
        md = w3.markdown(res)
        (self.out / "w3_proxy.md").write_text(md, encoding="utf-8")
        best = list(res["best"]) if res.get("best") is not None else None
        self.state["w3"] = {"usable": res["usable"], "best": best, "reason": res["reason"], "markdown": md}
        v = res.get("val", {})
        return (f"{'USABLE' if res['usable'] else 'NOT usable'}: best d={best[0] if best else '?'}px "
                f"off={best[1] if best else '?'}; val precision {v.get('precision', float('nan')):.3f}, "
                f"blood share {v.get('blood_share', float('nan')):.3f}")

    def stage_export_old_flows(self):
        """OPTIONAL, inference only: ED->ES float16 flows of the five pilot methods for every test patient, from the
        pilot's saved selections/checkpoints. Nothing is retrained or re-scored for the tables; each patient's Dice is
        compared with the pilot's results_test.csv as an integrity check."""
        p = self.pilot_data()
        if p is None or not self.a.pilot_out:
            raise RuntimeError("export_old_flows needs --pilot-out pointing at the finished pilot output folder")
        preds = self.predictors(sel=p["state"]["selections"], models_dir=Path(self.a.pilot_out) / "models")
        test = self.splits["test"]
        ref = {(r["method"], r["patient"]): r["dice_mean"] for r in p["test_rows"]}
        worst = 0.0
        for pred, cfg in preds:
            rs = self._eval(test, pred, "test", cfg, with_hd=False, save_flows=self.out / "flows",
                            save_flow_pids=set(test), flow_only=True)
            d = [abs(r["dice_mean"] - ref[(pred.name, r["patient"])]) for r in rs if (pred.name, r["patient"]) in ref]
            worst = max([worst] + d)
            log(f"export_old_flows {pred.name}: {len(rs)} flows; max |dDice| vs pilot results "
                f"{max(d) if d else float('nan'):.4f}")
        return f"{len(preds)} pilot methods x {len(test)} patients exported; max |Dice difference| vs pilot {worst:.4f}"

    def stage_baselines_report(self):
        from sa import report_new as RN
        from sa.vendor import commits
        t0 = time.time()
        val, test = self.rebuild_results()
        pilot = self.pilot_data()
        new_rows = [r for r in test if r["method"] in RN.NEW_METHODS]
        stats = self.state.get("train_stats", {})
        trows = RN.timing_rows(stats, pilot, new_rows, self.gpu_name())
        RN.write_timings_csv(self.out / "timings.csv", trows)
        S = self.sched(True)
        score_s = self.merged_timings().per_unit("score_hd", 1.0) or 1.0
        cv = RN.cv_projection(trows, pilot, new_rows, {"corrmlp_total_steps": S["corrmlp"]}, score_s,
                              self.est_full_train() if self.a.smoke else None)
        a = self.a
        cfg = {"corrmlp_epochs": a.corrmlp_epochs, "corrmlp_steps_per_epoch": a.corrmlp_steps_per_epoch,
               "corrmlp_total_steps": S["corrmlp"], "fsdiffreg_epochs": a.fsdiffreg_epochs,
               "fsdiffreg_total_steps": S["fsdiffreg"], "flowreg_epochs": a.flowreg_epochs,
               "flowreg_total_steps": S["flowreg"], "flowreg_batch_size": a.flowreg_batch_size,
               "flowreg_warmup_steps": S["flowreg_warm"], "n_evals": a.n_evals}
        sel = {k: v for k, v in self.state["selections"].items() if k in ("corrmlp", "fsdiffreg", "flowreg")}
        ctx = {"new_test_rows": new_rows, "all_test_rows": test, "smoke": a.smoke, "timing_rows": trows, "cv_md": cv,
               "deviations": RN.deviations(cfg, S["spe"], stats),
               "surprises": RN.surprises(new_rows, test, pilot["state"] if pilot else {}, a.smoke),
               "w3_md": self.state.get("w3", {}).get("markdown", "W3 stage not run."), "selections": sel,
               "env": (self.out / "env.txt").read_text(encoding="utf-8"), "commits": commits()}
        RN.write_summary(self.out / "summary.md", ctx)
        guide = ROOT / "RUN_ON_REMOTE_BASELINES.md"
        if guide.exists():
            shutil.copy(guide, self.out / "RUN_ON_REMOTE.md")
        self.timings.add("baselines_report", time.time() - t0)
        log("\n" + (self.out / "summary.md").read_text(encoding="utf-8"))
        return "summary.md, timings.csv written"

    def predictors(self, sel=None, models_dir=None):
        import finetune_searaft as ft
        import train_voxelmorph as tv
        from sa.methods import Farneback, Identity, SeaRaft, VoxelMorphPredictor
        from sa.searaft import build_model
        sel, a, dev = (sel if sel is not None else self.state["selections"]), self.a, self.device
        zs, fts = sel["searaft_zs"], sel["searaft_ft"]
        if models_dir is not None:  # pilot ran with a literal "~" in --out: resolve checkpoints by file name
            def _ck(p):
                return str(Path(models_dir) / Path(str(p).replace("\\", "/")).name)
            sel = {k: dict(v) for k, v in sel.items()}
            sel["voxelmorph"]["ckpt"], sel["searaft_ft"]["ckpt"] = _ck(sel["voxelmorph"]["ckpt"]), _ck(sel["searaft_ft"]["ckpt"])
            zs, fts = sel["searaft_zs"], sel["searaft_ft"]
        return [
            (Identity(), "-"),
            (Farneback(**sel["farneback"]["params"]), sel["farneback"]["config"]),
            (VoxelMorphPredictor(tv.load(sel["voxelmorph"]["ckpt"], dev), dev, a.amp),
             f"lam{sel['voxelmorph']['lam']:g}_ep{sel['voxelmorph']['epoch']}"),
            (SeaRaft(build_model(zs["ckpt"], device=dev), zs["scale"], None, dev, a.amp, a.eval_batch_size,
                     name="searaft_zs"), zs["config"]),
            (SeaRaft(ft.load_finetuned(fts["ckpt"], fts["base_ckpt"], dev), fts["scale"], None, dev, a.amp,
                     a.eval_batch_size, name="searaft_ft"), f"{zs['config']}|step{fts['best_step']}"),
        ]

    def stage_evaluate_test(self):
        from evaluate import mean_metric, write_rows
        from sa.data import check_no_leakage
        if self.rows_path("test").exists() and not self.a.force:
            raise RuntimeError("test rows already exist: the test set is evaluated ONCE per final config")
        probs = check_no_leakage(self.cache.splits, [p.name.replace("_4d.npy", "") for p in
                                                     self.cache.cine_dir.glob("*_4d.npy")])
        self.control("C4 no test leakage", not probs, "; ".join(probs) or "re-checked before test evaluation")
        test = self.splits["test"]
        save_ids = set(test[:N_SAVE_FLOWS])
        rows = []
        for pred, cfg in self.predictors():
            rs = self._eval(test, pred, "test", cfg, save_flows=self.out / "flows", save_flow_pids=save_ids)
            rows += self._mark(rs, True)
            log(f"TEST {pred.name}: mean Dice {100 * mean_metric(rs):.2f}")
            del pred
        write_rows(self.rows_path("test"), rows)
        self.rebuild_results()
        vx = 100 * mean_metric([r for r in rows if r["method"] == "voxelmorph"])
        if self.a.smoke:
            self.control("C3 protocol anchor", None, f"not evaluated in smoke mode (VoxelMorph test {vx:.2f})")
        else:
            self.control("C3 protocol anchor", C3_RANGE[0] <= vx <= C3_RANGE[1],
                         f"our VoxelMorph test mean Dice {vx:.2f}, required [{C3_RANGE[0]:.0f}, {C3_RANGE[1]:.0f}] "
                         "(published 74.88)")
        ft_ = 100 * mean_metric([r for r in rows if r["method"] == "searaft_ft"])
        return f"test mean Dice: searaft_ft {ft_:.2f}, voxelmorph {vx:.2f}"

    def write_summary(self):
        from evaluate import FOLDING_NOTE
        from sa.report import write_summary
        val, test = self.rebuild_results()
        sel = self.state["selections"]
        prep = read_json(self.cache.root / "prepare_report.json") if (self.cache.root / "prepare_report.json").exists() else {}
        ck = sel.get("searaft_zs", {}).get("ckpt", "?")
        ctx = {"test_rows": test, "controls": self.state["controls"], "selections": sel,
               "decision": self.state.get("decision", ["?", "?"]), "smoke": self.a.smoke,
               "counts": f"{prep.get('counts')} (by group: {prep.get('by_group')}); this run used "
                         f"{ {k: len(v) for k, v in self.splits.items() if k != 'seed'} }",
               "folding_note": FOLDING_NOTE, "env": (self.out / "env.txt").read_text(),
               "ckpt_info": f"SEA-RAFT selected checkpoint {ck} (HF MemorySlices/{ck}); vendored commit in env"}
        return write_summary(self.out / "summary.md", ctx)

    def stage_report(self):
        from sa.report import decide, fig_breakdowns, fig_examples
        t0 = time.time()
        _, test = self.rebuild_results()
        dec = decide(self.state["controls"], test)
        if self.a.smoke:
            dec = (dec[0], dec[1] + "  [SMOKE RUN: not a real decision]")
        self.state["decision"] = list(dec)
        self.save()
        self.write_summary()
        fig_breakdowns(test, self.out)
        fig_examples(self.out / "flows", self.out / "fig_examples.png")
        self.timings.add("report", time.time() - t0)
        log("\n" + (self.out / "summary.md").read_text())
        return dec[1]

    # ------------------------------------------------------------------ smoke
    def est_full_train(self, T=None):
        """Projected FULL-run training wall time (s) per new method from measured per-unit timings (smoke)."""
        T = T or self.merged_timings()
        S, nv = self.sched(True), FULL_SPLIT[1]
        pu = lambda k: T.per_unit(k, 0.0) or 0.0  # noqa: E731
        full = {"corrmlp": S["corrmlp"] * pu("corrmlp_step") + S["n_evals"] * nv * pu("corrmlp_val_eval"),
                "fsdiffreg": S["fsdiffreg"] * pu("fsdiffreg_step") + S["n_evals"] * nv * pu("fsdiffreg_val_eval"),
                "flowreg": S["flowreg_warm"] * pu("flowreg_warm_step") + (S["flowreg"] - S["flowreg_warm"]) * pu("flowreg_step")
                + S["n_evals"] * nv * pu("flowreg_val_eval")}
        self.state["est_full_train"] = full
        self.save()
        return full

    def new_smoke_lines(self, T, est):
        S = self.sched(True)
        pu = lambda k: T.per_unit(k, 0.0) or 0.0  # noqa: E731
        lines = ["NEW BASELINES (measured per-unit timings -> full run):"]
        for key in ("corrmlp", "fsdiffreg"):
            lines.append(f"  {key}: {pu(key + '_step'):.3f} s/step x {S[key]} steps + {S['n_evals']} val passes x "
                         f"{FULL_SPLIT[1]} patients x {pu(key + '_val_eval'):.2f} s")
        lines.append(f"  flowreg: warmup {pu('flowreg_warm_step'):.3f} s/step x {S['flowreg_warm']} + reflow "
                     f"{pu('flowreg_step'):.3f} s/step x {S['flowreg'] - S['flowreg_warm']} + {S['n_evals']} val passes x "
                     f"{FULL_SPLIT[1]} x {pu('flowreg_val_eval'):.2f} s ({self.a.flowreg_select_steps}-step sampler)")
        for n in FLOWREG_STEPS:
            k = [k for k in T.data if k.startswith(f"volume:flowreg_{n}step")]
            if k:
                lines.append(f"  flowreg inference, {n} step(s): {T.per_unit(k[0]):.3f} s/volume")
        for key in ("corrmlp", "fsdiffreg"):
            k = [k for k in T.data if k.startswith(f"volume:{key}:")]
            if k:
                lines.append(f"  {key} inference: {T.per_unit(k[0]):.3f} s/volume")
        lines.append(f"  w3_proxy: {pu('w3_proxy_patient'):.2f} s/patient (CPU)")
        if self.device.startswith("cuda"):
            lines.append(f"  peak GPU memory (smoke, incl. test inference): " + ", ".join(
                f"{k} {v.get('peak_mem_gb', float('nan')):.2f} GB" for k, v in self.state.get("train_stats", {}).items()))
        nv = FULL_SPLIT[1]
        full = self.est_full_train(T)
        lines.append("  projected full training wall time: " + ", ".join(f"{k} {fmt_secs(v)}" for k, v in full.items()))
        alt = 100 * 90 * pu("corrmlp_step") + S["n_evals"] * nv * pu("corrmlp_val_eval")
        lines.append(f"  (alternative budget) CorrMLP with 100 passes over 90 pairs (9 000 steps, --corrmlp-steps-per-epoch 90): ~{fmt_secs(alt)}")
        return lines

    def smoke_report(self):
        T = self.timings
        est = self.estimates(T, full=True)
        lines = ["MEASURED PER-UNIT TIMINGS (smoke run):"]
        for k, v in sorted(T.to_dict().items()):
            lines.append(f"  {k:<60s} {v['per_unit_s']:8.3f} s/unit  (n={v['count']})")
        if set(self.a.stages) & set(NEW_STAGES):
            lines.append(f"ESTIMATED FULL RUN of the stages in this run (90/10/50, device={self.device}; new-stage "
                         "schedules as configured, see NEW BASELINES below):")
        else:
            lines.append(f"ESTIMATED FULL PILOT (90/10/50, ft_steps={self.a.ft_steps}, vxm_epochs={self.a.vxm_epochs} "
                         f"x {len(self.a.vxm_lambdas)} lambdas, bs={self.a.batch_size}, device={self.device}):")
        shown = [s for s in ALL_STAGES if s in self.a.stages and s != "export_old_flows"] or STAGES
        for s in shown:
            lines.append(f"  {s:<18s} ~{fmt_secs(est[s])}")
        lines.append(f"  TOTAL (stages in this run) ~{fmt_secs(sum(est[s] for s in shown))}")
        lines.append("  (searaft_ft step time is measured at the smoke-selected scale; if the full run "
                     "selects a different scale the fine-tune time scales roughly with scale^2.)")
        if set(self.a.stages) & set(NEW_STAGES):
            lines += self.new_smoke_lines(T, est)
        txt = "\n".join(lines)
        log("\n" + txt)
        (self.out / "smoke_timings.txt").write_text(txt + "\n", encoding="utf-8")
        old = read_json(self.a.smoke_timings) if Path(self.a.smoke_timings).exists() else {}
        old.update(T.to_dict())  # keep the old pilot stages' smoke timings that live in the same file
        write_json(Path(self.a.smoke_timings), old)
        write_json(self.out / "smoke_timings.json", T.to_dict())
        run_stages = [s for s in ALL_STAGES if s in self.a.stages and s != "export_old_flows"]
        short = "\n".join(f"{s}: {fmt_secs(est[s])}" for s in run_stages)
        total = sum(est[s] for s in run_stages)
        extra = (f"corrmlp_step {T.per_unit('corrmlp_step', 0):.3f}s, fsdiffreg_step {T.per_unit('fsdiffreg_step', 0):.3f}s, "
                 f"flowreg_step {T.per_unit('flowreg_step', 0):.3f}s" if set(self.a.stages) & set(NEW_STAGES) else
                 f"ft_step {T.per_unit('ft_step', 0):.3f}s, vxm_step {T.per_unit('vxm_step', 0):.3f}s")
        ntfy(self.topic, f"[SMOKE] DONE. Full-run ETA ~{fmt_secs(total)}\n{short}\n{extra}", "SMOKE DONE")


def main(argv=None):
    a = parse_args(argv)
    return Pilot(a).run()


if __name__ == "__main__":
    sys.exit(main())
