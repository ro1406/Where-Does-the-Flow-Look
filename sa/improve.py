"""`--queue improve`: SEA-RAFT improvement pilot (laptop, RTX 2060 6 GB). Single 90/10/50 split of the pilot.

Experiments (all selected on VAL; test is evaluated only for the reference searaft_ft and the final picks):
  (a) inference iterations {default, 2x, 4x, 8x} on the pilot's fine-tuned checkpoint (no training)
  (b) 2.5D input: ft_2.5d, ft_2.5d_B (+ variant B), and ft_gray3_B (pilot recipe + B) to separate the two effects
  (c) unsupervised test-time optimisation {10, 30} steps per volume pair on the pilot ft checkpoint and on the best (b)
  (d) final picks (only configurations with <= 30 TTO steps are eligible) -> improve_summary.md, suggested searaft_recipe.json
"""
import csv
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np

from . import ROOT
from .common import Timings, env_info, fmt_secs, log, read_json, set_log_file, write_json
from .jobq import Job, JobQueue, Notifier, gpu_label
from .recipe import DEFAULT_RECIPE, merged

SMOKE_SPLIT = (2, 1, 2)
SMOKE_FT_STEPS, SMOKE_FT_EVAL, SMOKE_TTO_STEPS = 6, 3, 3
FT_STEPS, FT_EVAL_EVERY, FT_LR, FT_BS, FT_LAMBDA_SMOOTH = 3000, 250, 2e-5, 4, 0.05
ITER_MULTS = (2, 4, 8)
TTO_STEPS_30, TTO_LRS = 30, ("1e-5", "5e-5")
MAX_TTO_STEPS = 30  # no TTO configuration with more steps is run or eligible as a final pick
TOL_DICE, TOL_FOLD_DICE = 0.003, 0.005  # 0.3 and 0.5 Dice points
LAMBDA_FILE = ROOT / "lambda_grids.json"


def f_lr(s):
    return float(s)


class Improve:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out).expanduser()
        self.out.mkdir(parents=True, exist_ok=True)
        set_log_file(self.out / "run_log.txt")
        from .common import resolve_device
        self.device = resolve_device(a.device)
        self.label = gpu_label(self.device, a.label)
        self.notify = Notifier(a.ntfy_topic, self.label, "improve" + ("-smoke" if a.smoke else ""))
        self.pilot_out = Path(a.pilot_out).expanduser()
        self.baselines_dir = Path(a.baselines_dir).expanduser()
        self.pilot_state = read_json(self.pilot_out / "state.json")
        zs, ft = self.pilot_state["selections"]["searaft_zs"], self.pilot_state["selections"]["searaft_ft"]
        self.base, self.scale = zs["ckpt"], int(zs["scale"])
        self.pilot_ckpt = self.pilot_out / "models" / "searaft_ft_best.pt"
        if not self.pilot_ckpt.exists():
            raise FileNotFoundError(f"pilot fine-tuned checkpoint not found: {self.pilot_ckpt}")
        full = read_json(Path(a.splits).expanduser())
        self.full_splits = full
        self.splits = ({k: full[k][:n] for k, n in zip(("train", "val", "test"), SMOKE_SPLIT)} if a.smoke else
                       {k: full[k] for k in ("train", "val", "test")})
        from .data import Cache
        self.cache = Cache(Path(a.cache).expanduser())
        self.ensure_cache()
        self.state_path = self.out / "state.json"
        self.q = JobQueue(self.out, self.notify, est_fn=self.estimate, on_oom=self.on_oom)
        st = self.q.state
        st.setdefault("configs", {})
        st.setdefault("oom", {"accum": 1, "eval_bs": a.eval_batch_size, "micro_tto": FT_BS})
        self.T = Timings.from_dict(st.get("timings", {}))
        self.smoke_T = None
        if not a.smoke and Path(a.smoke_timings).expanduser().exists():
            self.smoke_T = Timings.from_dict(read_json(Path(a.smoke_timings).expanduser()))
        self.lam, self.lam_src = self.pick_lambda()
        self.steps = SMOKE_FT_STEPS if a.smoke else a.ft_steps
        self.eval_every = SMOKE_FT_EVAL if a.smoke else a.ft_eval_every
        self.models = self.out / "models"
        self.models.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ setup helpers
    def ensure_cache(self):
        """Use the given cache; build it from --data-root if missing. The pilot's splits are used as given (no new draw)."""
        from .data import Cache  # noqa: F401
        need = set(self.full_splits["train"]) | set(self.full_splits["val"]) | set(self.full_splits["test"])
        if self.a.smoke:
            need = set().union(*self.splits.values())
        missing = [p for p in need if not self.cache.vol_path(p).exists()]
        if not missing and self.cache.exists():
            return
        if not self.a.data_root:
            raise FileNotFoundError(f"cache {self.cache.root} lacks {len(missing)} patients and --data-root was not given. Either copy "
                                    "the cache of the RTX 5000 machine and pass it as --cache, or pass --data-root to build it.")
        import prepare_data
        log(f"cache incomplete ({len(missing)} patients missing): building it from {self.a.data_root} with the GIVEN splits")
        rep = prepare_data.run(Path(self.a.data_root).expanduser(), self.cache.root, 0, 2, "90,10,50",
                               smoke_counts=SMOKE_SPLIT if self.a.smoke else None)
        drawn = read_json(self.cache.root / "splits.json")
        if any(drawn[k] != self.full_splits[k] for k in ("train", "val", "test")):
            raise RuntimeError("the split drawn by prepare_data.py differs from the given splits.json: the 4D cine would be "
                               "prepared for the wrong patients. Use the cache of the pilot machine instead.")
        log(f"cache built: {rep['counts']}")

    def pick_lambda(self):
        self.lambda_file = Path(getattr(self.a, "lambda_file", None) or LAMBDA_FILE).expanduser()
        if self.lambda_file.exists():
            g = read_json(self.lambda_file)["B"]
            return float(g[len(g) // 2]), f"middle of the calibrated grid B {g} ({self.lambda_file.name})"
        return 1.0, "lambda_grids.json not built yet: default lambda = 1 (ratio printed at the start of training)"

    def eff_tto(self, steps):
        return min(steps, SMOKE_TTO_STEPS) if self.a.smoke else steps

    @property
    def eval_bs(self):
        return self.q.state["oom"]["eval_bs"]

    @property
    def accum(self):
        return self.q.state["oom"]["accum"]

    def on_oom(self, e):
        o = self.q.state["oom"]
        if o["accum"] >= 4 and o["eval_bs"] <= 1 and o["micro_tto"] <= 1:
            return False
        o["accum"] = min(o["accum"] * 2, 4)
        o["micro_tto"] = max(1, FT_BS // o["accum"])
        o["eval_bs"] = max(1, o["eval_bs"] // 2)
        self.q.save()
        msg = (f"CUDA OOM -> fallback: micro-batch {FT_BS // o['accum']} x {o['accum']}-step gradient accumulation "
               f"(effective batch {FT_BS}), inference batch {o['eval_bs']}, TTO micro-batch {o['micro_tto']}")
        log("!!! " + msg)
        self.notify(msg, "OOM fallback")
        return True

    # ------------------------------------------------------------------ evaluation helpers
    def rows_path(self, split, name):
        return self.out / "rows" / f"{split}_{name}.csv"

    def predictor(self, name, p):
        from .searaft_ext import SeaRaftExt, load_model
        model = load_model(p["base"], p.get("ckpt"), self.device)
        tto = None
        if p.get("tto"):
            tto = {"enabled": True, "steps": self.eff_tto(int(p["tto"]["steps"])), "lr": float(p["tto"]["lr"])}
        return SeaRaftExt(model, p["scale"], p.get("iters"), p["mode"], self.device, self.a.amp, self.eval_bs, name=name,
                          tto=tto, lam=self.lam, micro_bs=self.q.state["oom"]["micro_tto"], timings=self.T)

    def _eval(self, split, name, p, cfg="", save_flows=False):
        from evaluate import evaluate, write_rows
        pred = self.predictor(name, p)
        pids = self.splits[split]
        rows = evaluate(self.cache, pids, pred, split, cfg or name, self.T, True, device=self.device,
                        save_flows=(self.out / "flows") if save_flows else None, save_flow_pids=set(pids),
                        flow_only=True)
        for r in rows:
            r["selected"] = "yes"
        write_rows(self.rows_path(split, name), rows)
        self.rebuild_results()
        return rows

    def rebuild_results(self):
        from evaluate import read_rows, write_rows
        for split in ("val", "test"):
            rows = []
            for p in sorted((self.out / "rows").glob(f"{split}_*.csv")):
                rows += read_rows(p)
            if rows:
                write_rows(self.out / f"results_{split}.csv", rows)

    @staticmethod
    def summarise(rows):
        arr = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
        hd = np.nanmean(np.stack([arr("hd95_RV"), arr("hd95_Myo"), arr("hd95_LV")]), 0)
        return {"dice": float(np.nanmean(arr("dice_mean"))), "fold2d": float(np.nanmean(arr("pct_nonpos_jac_2d"))),
                "std_jac": float(np.nanmean(arr("std_jac_2d"))), "hd95": float(np.nanmean(hd)),
                "s_per_vol": float(np.median(arr("runtime_s"))), "n": len(rows)}

    def record(self, name, kind, p, rows, extra=None):
        s = self.summarise(rows)
        self.q.state["configs"][name] = {"kind": kind, "params": p, "val": s, **(extra or {})}
        self.q.state["timings"] = self.T.to_dict()
        self.q.save()
        return f"val Dice {100 * s['dice']:.2f}, folding {s['fold2d']:.3f}%, {s['s_per_vol']:.2f} s/vol"

    # ------------------------------------------------------------------ jobs
    def ref_params(self):
        return {"base": self.base, "ckpt": str(self.pilot_ckpt), "scale": self.scale, "mode": "gray3", "iters": None}

    def job_ref(self):
        p = self.ref_params()
        return self.record("searaft_ft", "reference", p, self._eval("val", "searaft_ft", p))

    def job_iters(self, mult):
        default = int(read_json_iters(self.base))
        n = default * mult
        p = dict(self.ref_params(), iters=n)
        name = f"ft_iters{n}"
        return self.record(name, "iters", p, self._eval("val", name, p), {"iters_mult": mult})

    def job_ft(self, name, mode, variant, lam):
        import finetune_physics as ftp
        from .data import Cache  # noqa: F401
        from .searaft_ext import SeaRaftExt  # noqa: F401
        s = self.splits
        from .folds import assert_no_test
        assert_no_test({"train": s["train"], "val": s["val"], "test": s["test"]}, s["train"] + s["val"], name)
        if variant == "B" and not self.lambda_file.exists():
            r = ftp.calibrate(self.cache, s["train"], self.base, self.scale, self.device, self.a.amp, n_batches=4 if self.a.smoke else 16,
                              grids={"A": ftp.LAMBDA_A0, "B": [self.lam / 10, self.lam, self.lam * 10]})
            log(f"[{name}] ratio lam*L_B/L_photometric at the start of training, lambda={self.lam:g}: "
                f"{self.lam * r['B']['ratio_per_unit_lambda']:.4f} (target range 0.01-1)")
            self.q.state.setdefault("ratio_B", {})[f"{self.lam:g}"] = self.lam * r["B"]["ratio_per_unit_lambda"]
        r = ftp.train(self.cache, s["train"], s["val"], self.models, name, self.base, self.scale, self.steps, FT_BS, FT_LR,
                      self.eval_every, self.device, self.a.amp, FT_LAMBDA_SMOOTH, variant=variant, lam=lam, seed=self.a.seed,
                      timings=self.T, eval_batch_size=self.eval_bs, input_mode=mode, accum=self.accum)
        (self.models / f"{name}_last.pt").unlink(missing_ok=True)
        for ext in ("csv", "png"):
            f = self.models / f"{name}_curve.{ext}"
            if f.exists():
                shutil.copy(f, self.out / f.name)
        p = {"base": self.base, "ckpt": r["ckpt"], "scale": self.scale, "mode": mode, "iters": None}
        head = self.record(name, "ft", p, self._eval("val", name, p), {
            "variant": variant, "lam": lam, "train": {k: r[k] for k in ("best_step", "steps", "train_s", "wall_s", "peak_mem_train_gb",
                                                                        "time_to_best_wall_s", "batch_size", "accum")}})
        return f"{head}; best step {r['best_step']}/{r['steps']}, train {fmt_secs(r['wall_s'])}, peak {fmt_gb(r['peak_mem_train_gb'])}"

    def best_b(self):
        cands = [(n, c) for n, c in self.q.state["configs"].items() if n in ("ft_2.5d", "ft_2.5d_B", "ft_gray3_B")]
        if not cands:
            raise RuntimeError("no (b) fine-tune finished: nothing to run TTO on")
        n, c = max(cands, key=lambda x: x[1]["val"]["dice"])
        return n, c["params"]

    def job_tto(self, ck, steps, lr):
        if ck == "pilot_ft":
            base_name, p0 = "searaft_ft", self.ref_params()
        else:
            base_name, p0 = self.best_b()
        cf = self.q.state["configs"]
        if lr == "best":
            n1, n2 = (f"tto_{base_name}_30_lr{x}" for x in TTO_LRS)
            if n1 not in cf or n2 not in cf:
                raise RuntimeError("the 30-step learning-rate comparison has not finished")
            key = lambda n: (cf[n]["val"]["dice"], -cf[n]["val"]["fold2d"])  # noqa: E731
            lr = TTO_LRS[0] if key(n1) >= key(n2) else TTO_LRS[1]
            log(f"TTO lr for {base_name}: {lr} (val Dice {100 * cf[n1]['val']['dice']:.2f} vs {100 * cf[n2]['val']['dice']:.2f})")
        name = f"tto_{base_name}_{steps}_lr{lr}"
        p = dict(p0, tto={"steps": steps, "lr": f_lr(lr)})
        return self.record(name, "tto", p, self._eval("val", name, p), {"tto_base": base_name, "tto_steps": steps, "tto_lr": lr})

    # ------------------------------------------------------------------ final picks
    def picks(self):
        # only configurations with <= 30 TTO steps are eligible (anything else, e.g. from an older state file, is ignored)
        cf = {n: c for n, c in self.q.state["configs"].items() if c.get("tto_steps", 0) <= MAX_TTO_STEPS}
        if not cf:
            raise RuntimeError("no configuration finished")
        best = max(c["val"]["dice"] for c in cf.values())
        near = {n: c for n, c in cf.items() if c["val"]["dice"] >= best - TOL_DICE}
        pick1 = min(near, key=lambda n: (near[n]["val"]["fold2d"], -near[n]["val"]["dice"]))
        within = {n: c for n, c in cf.items() if c["val"]["dice"] >= best - TOL_FOLD_DICE}
        pick2 = min(within, key=lambda n: (within[n]["val"]["fold2d"], -within[n]["val"]["dice"]))
        return pick1, pick2, best

    def job_final(self):
        from evaluate import write_rows
        from .report_improve import write_improve_summary
        pick1, pick2, best = self.picks()
        cf = self.q.state["configs"]
        names = ["searaft_ft"] + [n for n in dict.fromkeys([pick1, pick2]) if n != "searaft_ft"]
        from .data import check_no_leakage
        probs = check_no_leakage({"train": self.full_splits["train"], "val": self.full_splits["val"], "test": self.full_splits["test"]},
                                 [p.name.replace("_4d.npy", "") for p in self.cache.cine_dir.glob("*_4d.npy")])
        if probs:
            raise RuntimeError("; ".join(probs))
        tests = {}
        for n in names:
            if self.rows_path("test", n).exists():
                from evaluate import read_rows
                rows = read_rows(self.rows_path("test", n))  # test is evaluated ONCE per final configuration
                log(f"test rows of {n} already exist: reused, not re-evaluated")
            else:
                rows = self._eval("test", n, cf[n]["params"], save_flows=True)
            tests[n] = self.summarise(rows)
            log(f"TEST {n}: mean Dice {100 * tests[n]['dice']:.2f}, folding {tests[n]['fold2d']:.3f}%")
        self.q.state["final"] = {"pick1": pick1, "pick2": pick2, "best_val": best, "test": tests}
        self.q.state["timings"] = self.T.to_dict()
        self.q.save()
        write_improve_summary(self)
        return (f"pick1 {pick1} (test {100 * tests[pick1]['dice']:.2f}, fold {tests[pick1]['fold2d']:.3f}%); pick2 {pick2}; "
                f"searaft_ft test {100 * tests['searaft_ft']['dice']:.2f}")

    # ------------------------------------------------------------------ job list / ETA
    def jobs(self):
        J = []
        add = lambda key, kind, fn, deps=(), **m: J.append(Job(key, kind, fn, tuple(deps), m))  # noqa: E731
        add("ref_ft", "ref", self.job_ref)
        for m in ITER_MULTS:
            add(f"iters_x{m}", "iters", lambda m=m: self.job_iters(m), mult=m)
        b = [("ft_2.5d", "2.5d", "none", 0.0), ("ft_2.5d_B", "2.5d", "B", self.lam), ("ft_gray3_B", "gray3", "B", self.lam)]
        for name, mode, var, lam in b:
            add(name, "ft", lambda name=name, mode=mode, var=var, lam=lam: self.job_ft(name, mode, var, lam),
                variant=var)
        for ck in ("pilot_ft", "best_b"):
            for steps, lr in ((30, "1e-5"), (30, "5e-5"), (10, "best")):
                key = f"tto:{ck}:{steps}:{lr}"
                d = [] if lr in TTO_LRS else [f"tto:{ck}:30:1e-5", f"tto:{ck}:30:5e-5"]
                add(key, "tto", lambda ck=ck, steps=steps, lr=lr: self.job_tto(ck, steps, lr), d, steps=steps)
        add("final", "final", self.job_final)  # runs with whatever configurations finished
        return J

    def estimate(self, job):
        """Seconds for the FULL run from measured per-unit timings (smoke or earlier jobs). None = no data."""
        T = Timings()
        if self.smoke_T is not None:
            T.data.update(self.smoke_T.data)
        T.data.update({k: v for k, v in self.T.data.items() if v[1] > 0})
        nv, nt = len(self.full_splits["val"]), len(self.full_splits["test"])
        pu = lambda k: T.per_unit(k)  # noqa: E731

        def vol(prefix):
            ks = [k for k in T.data if k.startswith(prefix) and T.data[k][1] > 0]
            return float(np.mean([T.per_unit(k) for k in ks])) if ks else None

        hd = pu("score_hd") or 0.0
        if job.kind in ("ref", "iters"):
            v = vol("volume:searaft_ft:") if job.kind == "ref" else vol(f"volume:ft_iters{int(job.meta['mult'] * read_json_iters(self.base))}:")
            if v is None:
                v0 = vol("volume:searaft_ft:")
                v = v0 * (job.meta["mult"] if job.kind == "iters" else 1) * 0.7 if v0 else None
            return None if v is None else nv * (v + hd)
        if job.kind == "ft":
            s, ev = pu(f"ft_step_{job.meta['variant']}") or pu("ft_step_none") or pu("ft_step"), pu("ft_val_eval")
            if s is None or ev is None:
                return None
            return FT_STEPS * s + (FT_STEPS // FT_EVAL_EVERY + 1) * nv * ev + nv * (ev + hd)
        if job.kind == "tto":
            s, pr = pu("tto_step"), pu("tto_predict")
            if s is None or pr is None:
                return None
            return job.meta["steps"] * nv * s + nv * (pr + hd)
        if job.kind == "final":
            v, s, pr = vol("volume:searaft_ft:"), pu("tto_step"), pu("tto_predict")
            if v is None:
                return None
            tto = (MAX_TTO_STEPS * s + pr + hd) if s is not None and pr is not None else v + hd
            return nt * (v + hd) + 2 * nt * tto  # upper bound: both picks are 30-step TTO configurations
        return None

    # ------------------------------------------------------------------ run
    def run(self):
        a = self.a
        env = env_info(self.device)
        (self.out / "env.txt").write_text(env + "\n", encoding="utf-8")
        write_json(self.out / "config.json", {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                                              "splits": {k: len(v) for k, v in self.splits.items()}, "lambda_B": self.lam,
                                              "lambda_source": self.lam_src, "base_ckpt": self.base, "scale": self.scale,
                                              "default_recipe": DEFAULT_RECIPE})
        jobs = self.jobs()
        log(f"=== improve {'SMOKE' if a.smoke else 'FULL'}: device={self.device} ({self.label}); splits "
            f"{ {k: len(v) for k, v in self.splits.items()} }; lambda_B={self.lam:g} [{self.lam_src}]\n{env}")
        eta, unk = self.q.eta(jobs)
        self.notify(f"START {'SMOKE' if a.smoke else 'FULL'} improve: {len(jobs)} jobs, device {self.device}, ft steps {self.steps}, "
                    f"lambda_B {self.lam:g}, accum {self.accum}"
                    + (f", ETA from earlier smoke ~{fmt_secs(eta)}" if eta and not unk else ""), "START")
        try:
            res = self.q.run(jobs)
        except BaseException as e:  # noqa: BLE001
            self.notify(f"ERROR (queue aborted) {type(e).__name__}: {str(e)[:300]}", "ERROR")
            raise
        if a.smoke:
            self.smoke_report(jobs)
        bad = {k: v for k, v in res.items() if v != "done"}
        summ = f"END: {sum(v == 'done' for v in res.values())}/{len(res)} jobs done" + (f"; NOT done: {bad}" if bad else "")
        fin = self.q.state.get("final")
        if fin:
            summ += (f"\npick1 {fin['pick1']}: test Dice {100 * fin['test'][fin['pick1']]['dice']:.2f}, folding "
                     f"{fin['test'][fin['pick1']]['fold2d']:.3f}%\nsearaft_ft: test Dice {100 * fin['test']['searaft_ft']['dice']:.2f}, "
                     f"folding {fin['test']['searaft_ft']['fold2d']:.3f}%")
        log(summ)
        self.notify(summ, "END")
        return 0 if not bad else 1

    def smoke_report(self, jobs):
        T = self.T
        lines = ["MEASURED PER-UNIT TIMINGS (smoke run, this machine):"]
        for k, v in sorted(T.to_dict().items()):
            lines.append(f"  {k:<58s} {v['per_unit_s']:9.3f} s/unit (n={v['count']})")
        lines.append("ESTIMATED FULL RUN (90/10/50, from the measured timings above):")
        tot = 0.0
        for j in jobs:
            e = self.estimate(j)
            lines.append(f"  {j.key:<24s} " + (f"~{fmt_secs(e)}" if e is not None else "no timing data"))
            tot += e or 0.0
        lines.append(f"  TOTAL ~{fmt_secs(tot)}  ('final' is an upper bound: it assumes both picks are 30-step TTO configurations)")
        o = self.q.state["oom"]
        lines.append(f"  memory settings in use: accum {o['accum']}, inference batch {o['eval_bs']}, TTO micro-batch {o['micro_tto']}")
        peaks = [(n, c.get("train", {}).get("peak_mem_train_gb")) for n, c in self.q.state["configs"].items() if c.get("train")]
        peaks = [(n, m) for n, m in peaks if m is not None and m == m]
        if peaks:
            lines.append("  peak GPU memory in training: " + ", ".join(f"{n} {m:.2f} GB" for n, m in peaks))
        txt = "\n".join(lines)
        log("\n" + txt)
        (self.out / "smoke_timings.txt").write_text(txt + "\n", encoding="utf-8")
        write_json(self.out / "smoke_timings.json", T.to_dict())
        sm = Path(self.a.smoke_timings).expanduser()
        sm.parent.mkdir(parents=True, exist_ok=True)
        write_json(sm, T.to_dict())
        self.notify(f"SMOKE DONE. Full-run ETA ~{fmt_secs(tot)} (final = upper bound)\n"
                    + "\n".join(f"{j.key}: {fmt_secs(self.estimate(j))}" for j in jobs if self.estimate(j) is not None), "SMOKE DONE")


def fmt_gb(x):
    return f"{x:.2f} GB" if x == x else "n/a (CPU)"


def read_json_iters(base_name):
    """Default inference iterations of a SEA-RAFT checkpoint (from its eval config)."""
    from . import SEARAFT_DIR
    from .searaft import CHECKPOINTS
    cfg = read_json(SEARAFT_DIR / "config" / "eval" / CHECKPOINTS.get(base_name, "spring-M.json"))
    return int(cfg["iters"])
