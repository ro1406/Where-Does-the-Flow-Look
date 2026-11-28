"""Explanation (XAI) study of the cardiac motion models: which image evidence does each model use to move the heart wall?

Test patients only, each with the checkpoint of the fold in which the patient was a test patient (out-of-fold). Nothing is retrained and nothing
stored by the CV is changed; all outputs go to <out>/xai (smoke: <out>/xai_smoke). The figures are rebuilt from the saved arrays by
render_xai_figures.py (so you can restyle without recomputing).

  python xai.py --smoke --cache <cache> --cv-main <out>/cv_main --cv-flowreg <out>/cv_flowreg --out <out>
  python xai.py         --cache <cache> --cv-main <out>/cv_main --cv-flowreg <out>/cv_flowreg --out <out>
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = os.environ.get("XAI_THREADS", "1")  # "1" per the study's convention; XAI_THREADS only for slow CPU-only debugging

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from sa.common import DEFAULT_NTFY_TOPIC  # noqa: E402


def fix_path(v):
    """Same convention as run_cv.py: a path starting with '~' uses a LITERAL '~' folder under the cwd if one exists (the pilot created one on the
    Windows machine), else the home folder."""
    if v is None:
        return None
    p = Path(v)
    first = p.parts[0] if p.parts else ""
    if first == "~" and (Path.cwd() / "~").is_dir():
        return Path.cwd() / p
    return p.expanduser()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="1 patient, IG 8 steps, occlusion stride 16, every view and model once, all figures; prints measured timings + ETA")
    ap.add_argument("--out", type=Path, required=True, help="<OUT>: results go to <OUT>/xai (smoke: <OUT>/xai_smoke)")
    ap.add_argument("--cv-main", type=Path, default=None, help="finished `main` CV run folder (default <out>/cv_main)")
    ap.add_argument("--cv-flowreg", type=Path, default=None, help="finished `flowreg` CV run folder (default <out>/cv_flowreg)")
    ap.add_argument("--cache", type=Path, required=True, help="the data cache of the CV (volumes/ + meta.json)")
    ap.add_argument("--skip-flowreg", action="store_true", help="leave FlowReg-1 out (no cv_flowreg folder / checkpoints available)")
    ap.add_argument("--folds-file", type=Path, default=None, help="folds.json (default: <cv-main>/folds.json, then the code folder)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ntfy-topic", default=DEFAULT_NTFY_TOPIC)
    ap.add_argument("--label", default=None, help="machine label for ntfy (default from the GPU name)")
    ap.add_argument("--fidelity-tol", type=float, default=0.002, help="max |recomputed - stored| mean Dice (fraction); stop if exceeded")
    ap.add_argument("--fidelity-tol-flowreg", type=float, default=None,
                    help="separate tolerance for FlowReg-1 only (default: --fidelity-tol). Its stored results come from another GPU/OS and its sampler injects seeded noise")
    ap.add_argument("--ig-steps", type=int, default=64)
    ap.add_argument("--no-ig-refine", action="store_true", help="do not double the IG steps (up to 256) when the completeness error is > 5%%")
    ap.add_argument("--ig-batch", type=int, default=4, help="IG interpolation points per batch (halved automatically on CUDA OOM)")
    ap.add_argument("--occ-stride", type=int, default=0, help="occlusion stride (default 4; 16 in the smoke test)")
    ap.add_argument("--occ-batch", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=8, help="slices per SEA-RAFT inference batch")
    ap.add_argument("--patients", nargs="*", default=None, help="explicit patient ids instead of the pre-registered selection (debugging)")
    a = ap.parse_args(argv)
    a.out = fix_path(a.out)
    a.cache = fix_path(a.cache)
    a.cv_main = fix_path(a.cv_main) if a.cv_main else a.out / "cv_main"
    a.cv_flowreg = fix_path(a.cv_flowreg) if a.cv_flowreg else a.out / "cv_flowreg"
    a.folds_file = fix_path(a.folds_file) if a.folds_file else None
    return a


def main(argv=None):
    a = parse_args(argv)
    from sa.xai_run import XAIRun
    XAIRun(a).run()


if __name__ == "__main__":
    main()
