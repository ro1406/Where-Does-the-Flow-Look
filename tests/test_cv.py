"""Unit tests for the CV / improve additions: folds, recipe, physics losses, 2.5D inputs, stats, strain, job queue."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sa import GROUPS  # noqa: E402


# ----------------------------------------------------------------------------- folds
def _groups(n_per=30):
    return {f"patient{i + 1:03d}": GROUPS[i % 5] for i in range(5 * n_per)}


def test_folds_partition_and_balance():
    from sa.folds import make_folds, validate_folds
    F = make_folds(_groups())
    validate_folds(F)
    f0 = F["folds"][0]
    assert (len(f0["train"]), len(f0["val"]), len(f0["test"])) == (110, 10, 30)
    for g in GROUPS:
        assert sum(F["groups"][p] == g for p in f0["test"]) == 6
        assert sum(F["groups"][p] == g for p in f0["val"]) == 2
    tests = [p for f in F["folds"] for p in f["test"]]
    assert sorted(tests) == sorted(F["groups"])  # every patient is tested exactly once


def test_folds_deterministic_and_refuse_different_file(tmp_path):
    from sa.folds import FoldsError, folds_hash, load_or_create_folds, make_folds

    class C:
        def __init__(s, groups):
            s.groups = groups

        @property
        def meta(s):
            return {p: {"Group": g} for p, g in s.groups.items()}

        def vol_path(s, p):
            return tmp_path

    assert folds_hash(make_folds(_groups())) == folds_hash(make_folds(_groups()))
    path = tmp_path / "folds.json"
    F1 = load_or_create_folds(C(_groups()), path)
    assert path.exists() and F1 == load_or_create_folds(C(_groups()), path)
    other = dict(_groups())
    other["patient001"], other["patient002"] = other["patient002"], other["patient001"]
    with pytest.raises(FoldsError):
        load_or_create_folds(C(other), path)


def test_assert_no_test_guard():
    from sa.folds import FoldsError, assert_no_test
    split = {"train": ["a", "b"], "val": ["c"], "test": ["t"]}
    assert_no_test(split, ["a", "c"], "x")
    with pytest.raises(FoldsError):
        assert_no_test(split, ["a", "t"], "x")
    with pytest.raises(FoldsError):
        assert_no_test(split, ["a", "zzz"], "x")


# ----------------------------------------------------------------------------- recipe
def test_recipe_defaults_validation_and_snapshot(tmp_path):
    from sa import recipe
    p = recipe.write_default(tmp_path / "searaft_recipe.json")
    assert recipe.load(p)["input_mode"] == "gray3"
    p.write_text(json.dumps({"input_mode": "2.5d", "tto": {"enabled": True, "steps": 30, "lr": 5e-5}}))
    r = recipe.snapshot(p, tmp_path / "job")
    assert r["input_mode"] == "2.5d" and r["tto"]["enabled"] and r["loss"]["variant"] == "none"
    assert json.loads((tmp_path / "job" / "searaft_recipe.json").read_text())["input_mode"] == "2.5d"
    p.write_text(json.dumps({"input_mode": "bogus"}))
    with pytest.raises(recipe.RecipeError):
        recipe.load(p)
    p.write_text(json.dumps({"loss": {"variant": "B", "lam": 0.0}}))
    with pytest.raises(recipe.RecipeError):
        recipe.load(p)


# ----------------------------------------------------------------------------- losses
def test_phys_loss_none_equals_pilot_sequence_loss():
    from sa.losses import sequence_loss
    from sa.phys_losses import sequence_loss_phys
    torch.manual_seed(0)
    n, s = 2, 2
    img1, img2 = torch.rand(n, 1, 32 * s, 32 * s), torch.rand(n, 1, 32 * s, 32 * s)
    flows = [torch.randn(n, 2, 32 * s, 32 * s) * 0.5 for _ in range(4)]
    ref, rp = sequence_loss(flows, img1, img2, s, 0.85, 0.85, 0.15, 0.05)
    new, np_ = sequence_loss_phys(flows, img1, img2, s, 0.85, 0.85, 0.15, 0.05, variant="none")
    assert torch.allclose(ref, new, atol=1e-6)
    assert abs(rp["photo"] - np_["photo"]) < 1e-6


def test_variant_b_penalises_folds_only_and_a_penalises_area_change():
    from sa.phys_losses import jac_det, loss_A, loss_B
    z = torch.zeros(1, 2, 16, 16)
    assert float(loss_B(jac_det(z))) == 0.0 and float(loss_A(jac_det(z), torch.ones(1, 1, 16, 16))) == 0.0
    ys, xs = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
    shrink = torch.stack([-0.3 * xs, -0.3 * ys])[None]  # J = 0.49 everywhere: no fold, but area change
    assert float(loss_B(jac_det(shrink))) == 0.0
    assert float(loss_A(jac_det(shrink), torch.ones(1, 1, 16, 16))) == pytest.approx(abs(np.log(0.49)), rel=1e-4)
    fold = torch.stack([-1.2 * xs, 0 * ys])[None]  # J = -0.2 < eps
    assert float(loss_B(jac_det(fold))) == pytest.approx(0.3, rel=1e-4)
    assert float(loss_A(jac_det(fold), torch.zeros(1, 1, 16, 16))) == 0.0  # no mask -> no term


def test_jacobian_matches_numpy_metric_stencil():
    from sa.phys_losses import jac_det
    from sa.warp import jacobian_det_2d
    rng = np.random.RandomState(0)
    f = rng.randn(1, 2, 24, 24).astype(np.float32)
    ref = jacobian_det_2d(f)
    assert np.allclose(jac_det(torch.from_numpy(f)).numpy(), ref, atol=1e-5)


def test_phys_term_acts_on_the_evaluated_grid():
    """A flow upsampled by `scale` and divided back must give the same J as the original-grid flow (scale invariance)."""
    import torch.nn.functional as F

    from sa.phys_losses import jac_det, to_eval_grid
    ys, xs = torch.meshgrid(torch.arange(32.0), torch.arange(32.0), indexing="ij")
    f = torch.stack([-0.2 * xs, 0.1 * ys])[None]
    up = F.interpolate(f, scale_factor=3, mode="bilinear", align_corners=False) * 3
    back = to_eval_grid(up, 3, (32, 32))
    assert torch.allclose(jac_det(back)[:, 3:-3, 3:-3], jac_det(f)[:, 3:-3, 3:-3], atol=0.03)


def test_shift_grid():
    from sa.phys_losses import shift_grid
    g, k = shift_grid([0.1, 1, 10], 0.5)
    assert k == 0 and g == [0.1, 1, 10]
    g, k = shift_grid([0.1, 1, 10], 0.0004)  # too small: x10 until >= 0.01 -> k = 2
    assert k == 2 and g == [10, 100, 1000]
    g, k = shift_grid([0.1, 1, 10], 30.0)  # too large: /10 until <= 1 -> k = -2
    assert k == -2 and g == pytest.approx([0.001, 0.01, 0.1])


# ----------------------------------------------------------------------------- 2.5D
def test_stack_slices_edges_replicated():
    from sa.searaft_ext import stack_slices
    v = np.arange(4, dtype=np.float32)[:, None, None] * np.ones((4, 2, 2), np.float32)
    s = stack_slices(v, "2.5d")
    assert s.shape == (4, 3, 2, 2)
    assert [s[0, c, 0, 0] for c in range(3)] == [0, 0, 1] and [s[3, c, 0, 0] for c in range(3)] == [2, 3, 3]
    assert [s[2, c, 0, 0] for c in range(3)] == [1, 2, 3]
    assert stack_slices(v, "gray3").shape == (4, 1, 2, 2)


def test_pairsampler25_same_pairs_as_gray3(tmp_path):
    import finetune_physics as ftp
    from finetune_searaft import PairSampler

    class FakeCache:
        meta = {"p1": {"ED": 1, "ES": 3}, "p2": {"ED": 2, "ES": 4}}

        def load_cine(self, pid, mmap=True):
            rng = np.random.RandomState(int(pid[1:]))
            return rng.rand(5, 6, 16, 16).astype(np.float32) + 0.1

        def load(self, pid):
            raise AssertionError

    s1, s3 = PairSampler(FakeCache(), ["p1", "p2"], 3), ftp.PairSampler25(FakeCache(), ["p1", "p2"], 3)
    for _ in range(10):
        a1, b1, _ = s1.sample()
        a3, b3, _ = s3.sample()
        assert a3.shape == (3, 16, 16)
        assert np.allclose(a3[1], a1[:, :] if a1.ndim == 2 else a1) and np.allclose(b3[1], b1)  # centre channel = gray3 slice


# ----------------------------------------------------------------------------- stats
def test_holm_and_rank_biserial_and_cliff():
    from sa import stats
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert stats.rank_biserial_paired([1, 2, 3, 4]) == 1.0
    assert stats.rank_biserial_paired([-1, -2, 3]) == pytest.approx((3 - 3) / 6)
    assert stats.cliffs_delta([3, 4, 5], [0, 1, 2]) == 1.0
    assert stats.cliffs_delta([1, 2], [1, 2]) == 0.0


def test_paired_comparison_detects_shift():
    from sa import stats
    rng = np.random.RandomState(0)
    a = rng.rand(150)
    b = a - 0.05 + 0.01 * rng.randn(150)
    r = stats.paired_comparison(a, b, folds=np.arange(150) % 5, n_boot=500)
    assert r["p"] < 1e-10 and 0.04 < r["mean_diff"] < 0.06 and r["ci_lo"] < r["mean_diff"] < r["ci_hi"]
    assert set(r["per_fold_diff"]) == {0, 1, 2, 3, 4}
    assert stats.paired_comparison([1, 2, 3], [1, 2, 3])["p"] == 1.0


def test_dunn_symmetry_and_equal_groups():
    from sa import stats
    rng = np.random.RandomState(1)
    g = {k: rng.randn(30) for k in "abc"}
    g["d"] = rng.randn(30) + 3
    rows = stats.dunn(g)
    assert len(rows) == 6
    d = {(r["a"], r["b"]): r for r in rows}
    assert d[("a", "d")]["p_holm"] < 1e-6 and d[("a", "b")]["p_holm"] > 0.05
    h, p = stats.kruskal(g)
    assert p < 1e-6


# ----------------------------------------------------------------------------- strain
def _ring(h=64, c=32, r_in=8, r_out=14):
    ys, xs = np.mgrid[:h, :h]
    d = np.hypot(xs - c, ys - c)
    m = np.zeros((h, h), np.uint8)
    m[d < r_in] = 3
    m[(d >= r_in) & (d < r_out)] = 2
    return m


def test_strain_uniform_contraction_is_negative_and_matches_formula():
    from sa.strain import patient_strain
    ys, xs = np.mgrid[:64, :64].astype(float)
    lam = 0.9
    u = np.stack([(lam - 1) * (xs - 32), (lam - 1) * (ys - 32), np.zeros_like(xs)])  # F = lam * I
    flow = np.repeat(u[:, None], 3, axis=1)
    ed = np.repeat(_ring()[None], 3, axis=0)
    r = patient_strain(flow, ed)
    assert r["GCS"] == pytest.approx(0.5 * (lam ** 2 - 1), abs=1e-6) and r["GRS"] == pytest.approx(0.5 * (lam ** 2 - 1), abs=1e-6)
    assert r["GCS"] < 0 and r["n_slices"] == 3


def test_strain_radial_thickening_circumferential_shortening():
    from sa.strain import slice_strain
    ys, xs = np.mgrid[:64, :64].astype(float)
    cx = cy = 32.0
    # anisotropic F = diag(1.1, 0.9) on a thin myocardium segment on the +x axis (r = (1,0), c = (0,1))
    flow = np.stack([0.1 * (xs - cx), -0.1 * (ys - cy), np.zeros_like(xs)])
    lv = (np.hypot(xs - cx, ys - cy) < 6).astype(np.uint8)
    myo = np.zeros_like(lv)
    myo[31:33, 40:46] = 1  # pixels on the +x axis: r = (1, 0), c = (0, 1)
    grs, gcs = slice_strain(flow, lv, myo)
    assert grs == pytest.approx(0.5 * (1.1 ** 2 - 1), abs=0.01) and gcs == pytest.approx(0.5 * (0.9 ** 2 - 1), abs=0.01)


# ----------------------------------------------------------------------------- job queue
def test_jobqueue_continues_after_failure_retries_and_blocks(tmp_path):
    from sa.jobq import Job, JobQueue
    calls = {"flaky": 0, "log": []}

    def ok(name):
        def f():
            calls["log"].append(name)
            return name
        return f

    def flaky():
        calls["flaky"] += 1
        if calls["flaky"] == 1:
            raise ValueError("boom")
        return "recovered"

    def always():
        raise RuntimeError("always")

    sent = []
    q = JobQueue(tmp_path, lambda m, t="": sent.append(m))
    jobs = [Job("a", "k", ok("a")), Job("b", "k", flaky), Job("c", "k", ok("c"), ("b",)), Job("d", "k", always),
            Job("e", "k", ok("e"), ("d",)), Job("f", "k", ok("f"))]
    res = q.run(jobs)
    assert res["a"] == res["b"] == res["c"] == res["f"] == "done"  # b failed once, was retried at the end, c ran after it
    assert res["d"] == "failed" and res["e"] == "blocked"
    assert any("ERROR in b" in m for m in sent) and any("ERROR in d" in m for m in sent)
    # re-running the same queue skips finished jobs
    n = len(calls["log"])
    q2 = JobQueue(tmp_path, lambda m, t="": None)
    q2.run(jobs)
    assert len(calls["log"]) == n


def test_jobqueue_oom_hook_retries(tmp_path):
    from sa.jobq import Job, JobQueue
    state = {"n": 0}

    def f():
        state["n"] += 1
        if state["n"] < 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate")
        return "ok"

    q = JobQueue(tmp_path, lambda m, t="": None, on_oom=lambda e: True)
    assert q.run([Job("x", "k", f)])["x"] == "done" and state["n"] == 2


def test_gpu_label():
    from sa.jobq import gpu_label
    assert gpu_label("cpu") == "CPU" and gpu_label("cpu", "mine") == "mine"


# ----------------------------------------------------------------------------- analysis on fake rows (no flows / cache)
def test_analysis_tables_and_stats_on_fake_rows(tmp_path):
    from evaluate import write_rows
    from sa.analysis_cv import Analysis
    from sa.folds import make_folds
    F = make_folds(_groups())
    fpath = tmp_path / "folds.json"
    fpath.write_text(json.dumps(F))
    rng = np.random.RandomState(0)
    methods = {"identity": 0.6, "farneback": 0.79, "voxelmorph": 0.805, "corrmlp": 0.83, "flowreg_1step": 0.84, "flowreg_2steps": 0.848,
               "flowreg_10steps": 0.853, "searaft_zs": 0.74, "searaft_ft": 0.826, "searaft_Astar": 0.827, "searaft_Bstar": 0.83,
               "searaft_A_0.1": 0.827, "searaft_B_1": 0.83, "searaft_B_10": 0.82}
    run = tmp_path / "run"
    for f in F["folds"]:
        k = f["fold"]
        for m, mu in methods.items():
            rows = []
            for pid in f["test"]:
                base = rng.randn() * 0.03
                rows.append({"split": "test", "method": m, "config": "c", "patient": pid, "group": F["groups"][pid], "fold": k,
                             "dice_mean": mu + base + 0.002 * rng.randn(), "dice_fg": 0.9, "dice_RV": mu, "dice_Myo": mu - 0.05, "dice_LV": mu + 0.05,
                             "hd95_RV": 9.0, "hd95_Myo": 5.0, "hd95_LV": 6.0, "pct_nonpos_jac_2d": abs(rng.randn()) * (0.9 if "searaft" in m else 0.1),
                             "std_jac_2d": 0.3, "pct_nonpos_jac_3d": np.nan, "std_jac_3d": np.nan, "runtime_s": 0.2, "selected": "yes",
                             **{f"dice_mean_{p}": mu for p in ("base", "mid", "apex")}, **{f"pct_nonpos_jac_2d_{p}": 0.5 for p in ("base", "mid", "apex")}})
            write_rows(run / f"fold{k}" / "rows" / f"test_{m}.csv", rows)
    A = Analysis([run], None, tmp_path / "analysis", None, False, fpath)
    A.run()
    text = (tmp_path / "analysis" / "summary.md").read_text(encoding="utf-8")
    assert "Table 1" in text and "Pre-registered paired comparisons" in text and "Table 2" in text and "Table 3" in text
    assert "FAILED" not in text.replace("Failed analysis sections", "")
    assert (tmp_path / "analysis" / "fig_pareto.png").exists() and (tmp_path / "analysis" / "stats_primary.csv").exists()
    st = list(csv_rows(tmp_path / "analysis" / "stats_primary.csv"))
    assert any("SEA-RAFT ft + B* − Identity" in r[0] for r in st) and len(st) >= 2 * 11
    assert A.missing(["searaft_Bstar"]) == []


def csv_rows(p):
    import csv
    r = list(csv.reader(open(p, newline="", encoding="utf-8")))
    return r[1:]


# ----------------------------------------------------------------------------- SEA-RAFT extensions (need the downloaded weights)
def _weights():
    from sa.searaft import DEFAULT_CKPT, weight_path
    return weight_path(DEFAULT_CKPT).exists()


@pytest.mark.skipif(not _weights(), reason="SEA-RAFT weights not downloaded")
def test_ext_predictor_matches_pilot_predictor_and_tto_restores_weights():
    from sa.searaft import build_model, predict_slices
    from sa.searaft_ext import SeaRaftExt, predict_ext
    torch.manual_seed(0)
    model = build_model(device="cpu")
    rng = np.random.RandomState(0)
    a = rng.rand(2, 128, 128).astype(np.float32)
    b = np.roll(a, 2, axis=2) + 0.01 * rng.rand(2, 128, 128).astype(np.float32)
    ref = predict_slices(model, a, b, 1, None, "cpu", False, 2)
    new = predict_ext(model, a, b, 1, None, "cpu", False, 2, "gray3")
    assert np.allclose(ref, new, atol=1e-5)
    f25 = predict_ext(model, a, b, 1, None, "cpu", False, 2, "2.5d")
    assert f25.shape == ref.shape and np.isfinite(f25).all()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    pred = SeaRaftExt(model, 1, None, "gray3", "cpu", False, 2, tto={"enabled": True, "steps": 2, "lr": 1e-3}, micro_bs=2)
    flow = pred(a, b)
    assert flow.shape == (3, 2, 128, 128)
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before), "TTO must restore the weights after every pair"
    plain = SeaRaftExt(model, 1, None, "gray3", "cpu", False, 2)(a, b)
    assert not np.allclose(plain, flow, atol=1e-6), "TTO should change the prediction"
