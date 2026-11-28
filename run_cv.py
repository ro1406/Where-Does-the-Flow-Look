"""Unattended queues for the final experiments.

  --queue improve   SEA-RAFT improvement pilot on the laptop (single 90/10/50 split): inference iterations, 2.5D input,
                    variant B, test-time optimisation, final picks  -> improve_summary.md + searaft_recipe_suggested.json
  --queue main      (CV, RTX 5000)   CorrMLP x5 folds, then per fold the classical / SEA-RAFT / VoxelMorph jobs, then analysis
  --queue flowreg   (CV, RTX 4000)   FlowReg x5 folds
  --queue prepare   one-off, no GPU: folds.json + 4D cine of all 150 patients (needs --data-root unless the cache already has them)
  --queue analysis  CPU analysis of one or more run folders (--runs A B ...)

Always smoke first:  python run_cv.py --queue improve --smoke --cache <cache> --out <out_smoke> ...
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from sa.common import DEFAULT_NTFY_TOPIC  # noqa: E402


def fix_path(v):
    """A path starting with '~'. PowerShell does not expand '~' for python, and the pilot (pilot.py) did not either, so earlier outputs
    sit in a LITERAL folder named '~' under the directory the command was run from. If that folder exists here it is used (the same
    convention as the pilot); otherwise '~' is expanded to the home folder."""
    if v is None:
        return None
    p = Path(v)
    first = p.parts[0] if p.parts else ""
    if first == "~" or first.startswith("~"):
        literal = Path.cwd() / p
        if first == "~" and (Path.cwd() / "~").is_dir():
            return literal
    return p.expanduser()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", required=True, help="improve | main | flowreg | analysis (comma-separated allowed for main,flowreg,analysis)")
    ap.add_argument("--cache", type=Path, help="data cache (the pilot's cache; copy it from the RTX 5000 machine or build it from --data-root)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=None, help="ACDC root (training/, testing/); only needed to build a missing cache")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ntfy-topic", default=DEFAULT_NTFY_TOPIC)
    ap.add_argument("--label", default=None, help="machine label in ntfy messages (default: from the GPU name, e.g. RTX5000)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", dest="amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--eval-batch-size", type=int, default=8, help="slices per SEA-RAFT inference batch")
    ap.add_argument("--ft-steps", type=int, default=3000)
    ap.add_argument("--ft-eval-every", type=int, default=250)
    ap.add_argument("--smoke-timings", type=Path, default=None, help="where smoke timings are stored / read for the first ETA")
    # CV queues
    ap.add_argument("--cine-extra", type=Path, default=None, help="where the 4D cine of the patients the pilot did not need is stored (default <cache>/cine_extra)")
    ap.add_argument("--expect-total", type=int, default=150, help="number of prepared patients the cache must contain (0 = do not check; local tests)")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="restrict to these folds (default all 5; smoke = fold 0)")
    ap.add_argument("--timings-from", type=Path, nargs="*", default=None, help="state.json / smoke json files whose measured per-unit timings seed the first ETA")
    ap.add_argument("--ckpts", nargs="+", default=None)
    ap.add_argument("--scales", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--vxm-epochs", type=int, default=150)
    ap.add_argument("--vxm-lambdas", nargs="+", type=float, default=[0.01, 0.04])
    ap.add_argument("--corrmlp-epochs", type=int, default=100, help="passes over the fold's training pairs")
    ap.add_argument("--flowreg-epochs", type=int, default=100)
    ap.add_argument("--flowreg-warmup-epochs", type=int, default=2)
    ap.add_argument("--n-evals", type=int, default=20)
    ap.add_argument("--cal-scale", type=int, default=3, help="SEA-RAFT upsampling scale used for the lambda calibration (pilot's zero-shot best)")
    ap.add_argument("--folds-file", type=Path, default=None, help="folds.json (default: the code folder; local tests only)")
    ap.add_argument("--lambda-file", type=Path, default=None, help="lambda_grids.json (default: the code folder; local tests only)")
    ap.add_argument("--runs", type=Path, nargs="*", default=None, help="analysis: run folders to read (default: --out)")
    ap.add_argument("--single-split-dir", type=Path, default=None, help="analysis: baselines_timing folder for Table 1b")
    # improve queue
    ap.add_argument("--splits", type=Path, default=ROOT / "searaft_out" / "full" / "splits.json")
    ap.add_argument("--pilot-out", type=Path, default=ROOT / "searaft_out" / "full")
    ap.add_argument("--baselines-dir", type=Path, default=ROOT / "searaft_out" / "baselines_timing")
    a = ap.parse_args(argv)
    for k in ("cache", "out", "data_root", "splits", "pilot_out", "baselines_dir", "smoke_timings", "folds_file", "lambda_file", "single_split_dir"):
        v = getattr(a, k)
        if v is not None:
            setattr(a, k, fix_path(v))
    a.queues = [q.strip() for q in a.queue.split(",")]
    if a.ckpts is None:
        from sa.searaft import ALT_CKPT, DEFAULT_CKPT
        a.ckpts = [DEFAULT_CKPT, ALT_CKPT]
    if a.cine_extra is not None:
        a.cine_extra = fix_path(a.cine_extra)
    a.runs = [fix_path(x) for x in a.runs] if a.runs else None
    a.timings_from = [fix_path(x) for x in a.timings_from] if a.timings_from else None
    if a.smoke_timings is None and a.cache is not None:
        a.smoke_timings = a.cache / f"cv_smoke_timings_{a.queues[0]}.json"
    return a


def main(argv=None):
    a = parse_args(argv)
    if a.queues == ["improve"]:
        if a.cache is None:
            raise SystemExit("--cache is required")
        from sa.improve import Improve
        return Improve(a).run()
    return run_queues(a)


def run_queues(a):
    from sa.common import fmt_secs, log
    rc = 0
    for q in a.queues:
        if q in ("main", "flowreg"):
            if a.cache is None:
                raise SystemExit("--cache is required")
            from sa.cvjobs import CVRun
            run = CVRun(a, q)
            res, bad = run.run()
            rc |= bool(bad)
            head = "\n".join(run.q.summary_lines(run.jobs())[:60])
            msg = f"END {q}: {sum(v == 'done' for v in res.values())}/{len(res)} jobs done" + (f"; NOT done: {bad}" if bad else "")
            log(msg)
            run.notify(msg + "\n" + head[:1500], "END")
            if q == "main" and "analysis" not in a.queues:  # the main queue ends with the analysis over everything present
                a.queues.append("analysis")
        elif q == "prepare":
            from sa.cvjobs import CVRun
            CVRun(a, "flowreg").prepare_only()
        elif q == "analysis":
            from sa.analysis_cv import run_analysis
            run_analysis(a)
        else:
            raise SystemExit(f"unknown queue {q!r}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
