"""Rules about test-time optimisation (TTO): improve picks, CV job placement, analysis with / without TTO."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sa import GROUPS  # noqa: E402


def test_improve_has_no_100_step_jobs_and_picks_ignore_more_than_30_steps():
    from sa.improve import MAX_TTO_STEPS, Improve
    imp = object.__new__(Improve)
    imp.lam = 1.0
    imp.a = type("A", (), {"smoke": False})()

    class Q:
        state = {"configs": {}}
    imp.q = Q()
    jobs = imp.jobs()
    keys = [j.key for j in jobs]
    assert not any(k.endswith(":100:best") for k in keys) and "final" in keys
    assert {k for k in keys if k.startswith("tto:pilot_ft")} == {"tto:pilot_ft:30:1e-5", "tto:pilot_ft:30:5e-5", "tto:pilot_ft:10:best"}
    assert max(j.meta.get("steps", 0) for j in jobs if j.kind == "tto") == MAX_TTO_STEPS
    v = lambda d, f: {"dice": d, "fold2d": f}  # noqa: E731
    Q.state = {"configs": {
        "searaft_ft": {"kind": "reference", "val": v(0.83, 0.9)},
        "tto_x_30_lr5e-5": {"kind": "tto", "tto_steps": 30, "val": v(0.84, 0.3)},
        "tto_x_100_lr5e-5": {"kind": "tto", "tto_steps": 100, "val": v(0.90, 0.0)},  # stale / ineligible: must be ignored
    }}
    p1, p2, best = imp.picks()
    assert p1 == "tto_x_30_lr5e-5" and best == 0.84


def test_cv_tto_job_runs_after_selection_and_validation_predictors_have_no_tto():
    import inspect

    from sa import cvjobs
    src = inspect.getsource(cvjobs.CVRun)
    assert "def job_tto_eval" in src
    # the predictor builder never enables TTO by itself
    sig = inspect.signature(cvjobs.CVRun.sr_predictor)
    assert sig.parameters["tto"].default is None
    # the only caller that passes tto= is job_tto_eval
    callers = [ln for ln in src.splitlines() if "sr_predictor(" in ln and "tto=" in ln and "def " not in ln]
    assert len(callers) == 1 and "_tto" in callers[0]


def _groups(n_per=30):
    return {f"patient{i + 1:03d}": GROUPS[i % 5] for i in range(5 * n_per)}


def test_analysis_reports_with_and_without_tto(tmp_path):
    from evaluate import write_rows
    from sa.analysis_cv import Analysis
    from sa.folds import make_folds
    F = make_folds(_groups())
    fpath = tmp_path / "folds.json"
    fpath.write_text(json.dumps(F))
    rng = np.random.RandomState(0)
    methods = {"identity": 0.6, "corrmlp": 0.83, "voxelmorph": 0.8, "searaft_zs": 0.74, "searaft_ft": 0.826, "searaft_Astar": 0.827, "searaft_Bstar": 0.83,
               "searaft_ft_tto": 0.835, "searaft_Astar_tto": 0.836, "searaft_Bstar_tto": 0.842}
    run = tmp_path / "run"
    for f in F["folds"]:
        for m, mu in methods.items():
            rows = []
            for pid in f["test"]:
                b = rng.randn() * 0.03
                rows.append({"split": "test", "method": m, "config": "c", "patient": pid, "group": F["groups"][pid], "fold": f["fold"],
                             "dice_mean": mu + b, "dice_fg": 0.9, "dice_RV": mu, "dice_Myo": mu, "dice_LV": mu, "hd95_RV": 9.0, "hd95_Myo": 5.0, "hd95_LV": 6.0,
                             "pct_nonpos_jac_2d": abs(rng.randn()) * (0.1 if m.endswith("_tto") else 0.9), "std_jac_2d": 0.3, "runtime_s": 0.2, "selected": "yes",
                             **{f"dice_mean_{p}": mu for p in ("base", "mid", "apex")}, **{f"pct_nonpos_jac_2d_{p}": 0.5 for p in ("base", "mid", "apex")}})
            write_rows(run / f"fold{f['fold']}" / "rows" / f"test_{m}.csv", rows)
    A = Analysis([run], None, tmp_path / "analysis", None, False, fpath)
    assert A.primary == "searaft_Bstar_tto"
    A.run()
    text = (tmp_path / "analysis" / "summary.md").read_text(encoding="utf-8")
    assert "SEA-RAFT ft + B* + TTO" in text and "Effect of test-time optimisation" in text
    assert "with test-time optimisation (recipe)" in text and "without test-time optimisation" in text
    assert (tmp_path / "analysis" / "stats_primary_tto.csv").exists() and (tmp_path / "analysis" / "stats_primary_no_tto.csv").exists()
    assert (tmp_path / "analysis" / "tto_effect.csv").exists()
    assert "FAILED" not in text.replace("Failed analysis sections", "")
