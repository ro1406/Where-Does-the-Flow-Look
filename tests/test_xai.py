"""Unit tests of the explanation (XAI) study: geometry / target, IG completeness, occlusion, correlation hook, detach check, selection rule,
checkpoint path resolution, uncertainty conversion, slice influence and the figure renderer (from synthetic saved arrays)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sa import GROUPS, WEIGHTS_DIR, xai_core as X  # noqa: E402


# ----------------------------------------------------------------------------- synthetic anatomy
def synth_gt(Z=32, H=128, W=128, lv=(64, 64), rv=(92, 60)):
    gt = np.zeros((Z, H, W), np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    for z in range(6, 26):
        r = np.hypot(xx - lv[0], yy - lv[1])
        gt[z][(r <= 18) & (r > 11)] = 2
        gt[z][r <= 11] = 3
        gt[z][(np.hypot(xx - rv[0], yy - rv[1]) <= 9) & (r > 18)] = 1
    return gt


def test_geometry_sectors_and_slice():
    g = X.make_geometry(synth_gt())
    assert g.z == 6 + 20 // 2  # middle among the 20 LV slices (index len//2)
    assert g.rv_source == "slice" and g.rv_c[0] > g.lv_c[0]
    # the RV lies on the +x side: sector 0 (septum) is the wall on the +x side, sector 3 on the -x side
    ys, xs = np.nonzero(g.masks["sector0"])
    assert xs.mean() > g.lv_c[0] + 8
    ys, xs = np.nonzero(g.masks["sector3"])
    assert xs.mean() < g.lv_c[0] - 8
    tot = sum((g.sector_map == s).sum() for s in range(6))
    assert tot == g.masks["myo"].sum() and (g.sector_map[~g.masks["myo"]] == -1).all()
    sizes = [(g.sector_map == s).sum() for s in range(6)]
    assert max(sizes) / min(sizes) < 1.3  # six equal 60 degree sectors of a ring
    for k, (qx, qy) in g.query.items():
        assert g.masks[k][qy, qx]  # the query pixel lies inside its region


def test_geometry_rv_missing_on_slice_uses_volume():
    gt = synth_gt()
    gt[gt == 1] = 0
    gt[0, 90:95, 60:65] = 1  # RV only on an unrelated slice
    g = X.make_geometry(gt)
    assert g.rv_source == "volume"


def test_target_sign_inward_positive_and_linear():
    gt = synth_gt()
    g = X.make_geometry(gt)
    T = X.TargetSet(g)
    H = W = 128
    u = torch.from_numpy(np.stack([-g.rx, -g.ry]))[None].float() * 2.0  # 2 px towards the LV centroid everywhere
    t = T(u)[0].numpy()
    assert np.allclose(t, 2.0, atol=1e-4)  # inward = +2 px for the sector, the septum and the whole myocardium
    assert np.allclose(T(-u)[0].numpy(), -2.0, atol=1e-4)
    assert np.allclose(T(2 * u)[0].numpy(), 4.0, atol=1e-4)
    assert np.allclose(T(torch.zeros(1, 2, H, W))[0].numpy(), 0.0)


def test_gblur_and_ssim():
    x = torch.rand(2, 128, 128)
    assert torch.allclose(X.gblur(torch.ones(1, 40, 40)), torch.ones(1, 40, 40), atol=1e-5)
    d = torch.zeros(1, 64, 64)
    d[0, 32, 32] = 1
    b = X.gblur(d)
    assert abs(float(b.sum()) - 1) < 1e-4 and float(b.max()) < 0.01 and X.gblur(x).shape == x.shape
    a = np.random.RandomState(0).rand(64, 64)
    assert abs(X.ssim(a, a) - 1) < 1e-9 and X.ssim(a, np.random.RandomState(1).rand(64, 64)) < 0.5


def test_shares_and_regions():
    gt = synth_gt()
    z = 16
    reg = X.region_masks(gt[z])
    m = np.zeros((128, 128))
    m[reg["myo"]] = 1.0
    s = X.attribution_shares(m, reg)
    assert s["in_myo"] == 1.0 and s["in_band"] == 1.0 and s["outside"] == 0.0
    m2 = np.zeros((128, 128))
    m2[0, 0] = 1.0
    s2 = X.attribution_shares(m2, reg)
    assert s2["in_myo"] == 0.0 and s2["outside"] == 1.0
    assert reg["myo"].sum() < reg["band"].sum()


# ----------------------------------------------------------------------------- IG / occlusion on toy functions
def toy_fn(x):  # (B,2,H,W) -> (B,3), smooth and nonlinear
    a = (x[:, 0] * torch.sin(3 * x[:, 1])).mean((-2, -1))
    b = (x ** 2).sum((1, 2, 3)) * 1e-3
    c = torch.tanh(x[:, 0, :8, :8].sum((-2, -1)) * 0.05)
    return torch.stack([a, b, c], 1)


def test_ig_completeness_and_refinement():
    torch.manual_seed(0)
    x = torch.rand(2, 16, 16)
    r = X.ig_with_check(toy_fn, x, torch.zeros_like(x), steps=64, batch=8, n_targets=3, refine=False)
    assert (r["rel_err"] < 0.05).all() and r["finite"]
    assert r["attr"].shape == (3, 2, 16, 16)
    # a deliberately coarse integration misses the tolerance and the refinement doubles the steps
    r8 = X.ig_with_check(lambda v: toy_fn(v) + (v ** 5).sum((1, 2, 3))[:, None] * 0.05, x, torch.zeros_like(x), steps=2, batch=8, n_targets=3, refine=True, max_steps=128)
    assert (r8["rel_err"] <= r8["rel_err_first"] + 1e-9).all() and r8["n_points"] > 5 and len(r8["grid"]) == 3 and r8["steps_used"].shape == (3,)
    assert r8["rel_err"].max() < r8["rel_err_first"].max()  # the refinement helped
    assert set(r8["grid"]) <= {"uniform", "graded(p=3)"}


def test_alpha_grid_trapezoid_weights():
    for pw in (1.0, 3.0):
        a, w = X.alpha_grid(32, pw)
        assert abs(float(w.sum()) - 1.0) < 1e-6 and float(a[0]) == 0 and abs(float(a[-1]) - 1) < 1e-7
        assert abs(float((w * a ** 2).sum()) - 1 / 3) < 5e-3  # integrates alpha^2 on [0,1]
    a, _ = X.alpha_grid(8, 3.0)
    assert float(a[1]) < 1 / 8 ** 3 + 1e-9 + 1e-3  # dense near 0


def test_ig_batch_independent_of_batching():
    torch.manual_seed(1)
    x = torch.rand(2, 16, 16)
    base = torch.zeros_like(x)
    a = X.integrated_gradients(toy_fn, x, base, 16, 1)[0]
    b = X.integrated_gradients(toy_fn, x, base, 16, 17)[0]
    assert torch.allclose(a, b, atol=1e-5)


def test_occlusion_positions_cover_everything():
    pos = X.occlusion_positions(128, 128, 8, 4)
    assert len(pos) == 31 * 31
    cov = np.zeros((128, 128), int)
    for i, j in pos:
        cov[i:i + 8, j:j + 8] += 1
    assert cov.min() >= 1
    pos8 = X.occlusion_positions(128, 128, 8, 8)  # stride = patch: tiles the image exactly
    assert len(pos8) == 16 * 16
    cov = np.zeros((128, 128), int)
    for i, j in pos8:
        cov[i:i + 8, j:j + 8] += 1
    assert cov.min() == 1 and cov.max() == 1
    pos16 = X.occlusion_positions(128, 128, 8, 16)  # smoke setting: stride > patch leaves gaps, but the last patch touches the border
    assert max(i for i, _ in pos16) == 120 and max(j for _, j in pos16) == 120


def test_occlusion_finds_the_pixels_that_matter():
    x = torch.rand(2, 128, 128)
    x[:, 40:48, 70:78] += 1.0  # structure

    def fn(v):  # only depends on the 8x8 block (40:48, 70:78) of the ED frame
        return torch.stack([v[:, 0, 40:48, 70:78].mean((-2, -1)), v[:, 1, 40:48, 70:78].mean((-2, -1)) * 0, v[:, 0].mean((-2, -1)) * 0], 1)
    m, t0 = X.occlusion_map(fn, x, 8, 4, X.SIGMA_BLUR, 16)
    assert m.shape == (3, 128, 128)
    assert np.abs(m[1]).max() < 1e-6 and np.abs(m[2]).max() < 1e-6
    iy, ix = np.unravel_index(np.argmax(m[0]), m[0].shape)
    assert 36 <= iy < 52 and 66 <= ix < 82 and m[0].max() > 0  # t drops when the bright block is replaced by its blur
    assert abs(float(t0[0]) - float(fn(x[None])[0, 0])) < 1e-6


# ----------------------------------------------------------------------------- selection rule, paths, formulas
def test_select_patients_rule_and_failure_case():
    from sa.folds import make_folds
    from sa.xai_run import select_patients
    groups = {f"patient{i + 1:03d}": GROUPS[i % 5] for i in range(150)}
    F = make_folds(groups)
    rng = np.random.RandomState(0)
    rows = {"searaft_Bstar": {p: {"patient": p, "group": g, "dice_mean": float(rng.rand())} for p, g in groups.items()}}
    sel = select_patients(rows, F)
    assert [s["role"] for s in sel] == GROUPS + ["failure"]
    for s in sel[:5]:
        arr = sorted((v["dice_mean"], p) for p, v in rows["searaft_Bstar"].items() if v["group"] == s["role"])
        assert s["patient"] == arr[(len(arr) - 1) // 2][1]
        assert s["fold"] == [f["fold"] for f in F["folds"] if s["patient"] in f["test"]][0]
    worst = min(rows["searaft_Bstar"].items(), key=lambda kv: kv[1]["dice_mean"])[0]
    assert sel[5]["patient"] == worst or worst in {s["patient"] for s in sel[:5]}


def test_resolve_ckpt_handles_foreign_windows_paths(tmp_path):
    from sa.xai_run import resolve_ckpt
    run = tmp_path / "cv_main"
    (run / "fold2" / "models").mkdir(parents=True)
    f = run / "fold2" / "models" / "searaft_ft_best.pt"
    f.write_bytes(b"x")
    assert resolve_ckpt(r"C:\Users\x\GitHub\SeaRAFT-ACDC\~\searaft_out\cv_main\fold2\models\searaft_ft_best.pt", run, 2) == f
    assert resolve_ckpt(str(f), run, 2) == f
    with pytest.raises(FileNotFoundError):
        resolve_ckpt(r"D:\nowhere\missing.pt", run, 2)


def test_uncertainty_formula():
    class A:
        use_var, var_max, var_min = True, 10, 0
    info = torch.zeros(1, 4, 2, 2)
    info[0, 0] = 5.0   # logit of the large-scale component
    info[0, 1] = 0.0   # logit of the unit-scale component  -> pi = softmax([5, 0])
    info[0, 2] = 2.0   # raw_b of the large component -> log_b0 = 2
    info[0, 3] = -3.0  # raw_b of the small component -> clamped to 0 (var_min = 0): scale exactly 1
    u, alpha = X.uncertainty_from_info(info, A, scale=3)
    pi1 = float(torch.softmax(torch.tensor([5.0, 0.0]), 0)[1])
    expect = (pi1 * 1.0 + (1 - pi1) * np.exp(2.0)) / 3
    assert np.allclose(u.numpy(), expect, rtol=1e-5) and np.allclose(alpha.numpy(), pi1, rtol=1e-5)

    class B(A):
        use_var = False
    u2, _ = X.uncertainty_from_info(info, B, scale=1)
    assert np.allclose(u2.numpy(), 1.0)  # no variance modelling: both scales are 1


def test_slice_influence_zero_for_independent_slices():
    gt = synth_gt()
    g = X.make_geometry(gt)
    T = X.TargetSet(g)
    ed = np.random.RandomState(0).rand(32, 128, 128).astype(np.float32)
    es = np.random.RandomState(1).rand(32, 128, 128).astype(np.float32)

    def pred2d(a, b):  # a flow of slice z only depends on slices z of the two volumes
        f = np.zeros((3, 32, 128, 128), np.float32)
        f[0] = (b - a) * 3
        f[1] = (a - b) * 2
        return f
    infl, t0 = X.slice_influence(pred2d, ed, es, g.z, T, "cpu")
    assert infl.shape == (32, 3)
    assert np.abs(infl[np.arange(32) != g.z]).max() < 1e-6 and np.abs(infl[g.z]).max() > 1e-4

    def pred3d(a, b):  # a 3D model: the flow of slice z also depends on the neighbours
        f = np.zeros((3, 32, 128, 128), np.float32)
        s = np.roll(b, 1, 0) + b + np.roll(b, -1, 0) - 3 * a
        f[0] = s
        return f
    infl3, _ = X.slice_influence(pred3d, ed, es, g.z, T, "cpu")
    assert np.abs(infl3[g.z + 1]).max() > 1e-4 and np.abs(infl3[g.z + 5]).max() < 1e-6


# ----------------------------------------------------------------------------- SEA-RAFT hooks (need the public weights)
needs_weights = pytest.mark.skipif(not (WEIGHTS_DIR / "Tartan-C-T-TSKH-spring540x960-M" / "model.safetensors").exists(), reason="SEA-RAFT weights not available")


@pytest.fixture(scope="module")
def sr():
    from sa.searaft import build_model
    gt = synth_gt()
    g = X.make_geometry(gt)
    m = build_model(device="cpu")
    return X.SRNet(m, 1, None, "cpu", X.TargetSet(g)), g


@needs_weights
def test_raft_copy_matches_vendored_forward_and_detach_cuts_gradient(sr):
    net, g = sr
    rng = np.random.RandomState(0)
    ed = torch.from_numpy(rng.rand(1, 1, 128, 128).astype(np.float32))
    es = torch.from_numpy(np.roll(ed.numpy(), 3, axis=3) + 0.01 * rng.rand(1, 1, 128, 128).astype(np.float32))
    chk = net.detach_check(ed, es)
    assert chk["maxdiff_detach_copy"] < 1e-4 and chk["maxdiff_nodetach"] < 1e-4  # same flow as the unmodified forward
    assert chk["grad_norm_nodetach"] > 0 and abs(chk["grad_norm_nodetach"] - chk["grad_norm_detach"]) > 1e-6 * chk["grad_norm_detach"]
    # gradients reach BOTH input frames
    x = torch.cat([ed, es], 1).requires_grad_(True)
    net.target_fn(False)(x)[0, 0].backward()
    assert float(x.grad[:, 0].abs().sum()) > 0 and float(x.grad[:, 1].abs().sum()) > 0 and torch.isfinite(x.grad).all()


@needs_weights
def test_correlation_hook_reads_the_vendored_correlation_volume(sr):
    net, g = sr
    rng = np.random.RandomState(0)
    ed = rng.rand(128, 128).astype(np.float32)
    es = np.roll(ed, 4, axis=1)
    r = X.correlation_lookup(net, ed, es, {"q": (60, 70)})["q"]
    assert r["softmax"].shape == (16, 16) and abs(float(r["softmax"].sum()) - 1) < 1e-4  # scale 1: 128/8 = 16 feature cells
    assert r["softmax128"].shape == (128, 128)
    assert 0 < r["entropy"] <= np.log(256) + 1e-6 and r["dist_peak_match"] >= 0 and np.isfinite(r["peak_zscore"])
    # the recorded volume is the one the vendored forward uses: the original class is restored afterwards
    R = X._raft_mod()
    from corr import CorrBlock
    assert R.CorrBlock is CorrBlock


# ----------------------------------------------------------------------------- npz helpers + renderer on synthetic saved arrays
def _fake_xai_folder(tmp_path, with_second=True):
    from sa.xai_run import save_npz, write_csv
    root = tmp_path / "xai"
    (root / "maps").mkdir(parents=True)
    rng = np.random.RandomState(0)
    pats = [("NOR", "patient001")] + ([("MINF", "patient021"), ("failure", "patient030")] if with_second else [])
    write_csv(root / "patients.csv", [{"role": r, "patient": p, "group": r, "fold": 0} for r, p in pats])
    for role, pid in pats:
        gt = synth_gt()
        g = X.make_geometry(gt)
        img = rng.rand(128, 128).astype(np.float32)
        save_npz(root / "maps" / f"{pid}_data_ctx_na.npz", {"z": g.z, "lv_c": g.lv_c, "rv_c": g.rv_c, "query": g.query},
                 ed=img, es=img, ed_gt=gt[g.z], es_gt=gt[g.z], sector_map=g.sector_map, mask_sector3=g.masks["sector3"], mask_sector0=g.masks["sector0"],
                 mask_myo=g.masks["myo"], reg_band=g.masks["myo"], reg_outside=~g.masks["myo"])
        for m in ("zs", "ft", "Bstar", "corrmlp", "flowreg1"):
            for t in X.TARGETS:
                if m != "flowreg1":
                    save_npz(root / "maps" / f"{pid}_{m}_x1ig_{t}.npz", {"zero": {}}, ig_ed=rng.randn(128, 128), ig_es=rng.randn(128, 128), ig_ed_blur=rng.randn(128, 128), ig_es_blur=rng.randn(128, 128))
                save_npz(root / "maps" / f"{pid}_{m}_x2occ_{t}.npz", {"t_original": 1.0}, occ=rng.randn(128, 128))
                if m in ("zs", "ft", "Bstar"):
                    s = rng.rand(128, 128).astype(np.float32)
                    save_npz(root / "maps" / f"{pid}_{m}_x3corr_{t}.npz", {"query": g.query[t], "match": [g.query[t][0] + 1, g.query[t][1] + 2], "peak": [10.0, 100.0], "local_peak": [60, 60]},
                             softmax=s[:16, :16], softmax128=s, raw=s[:16, :16])
                    save_npz(root / "maps" / f"{pid}_{m}_x4iter_{t}.npz", {"query": g.query[t], "iteration_labels": ["init", "it1", "it2", "it3", "it4"]},
                             t_iter=np.linspace(0, 2, 5) + rng.rand(5) * 0.1, dice_iter=np.linspace(0.6, 0.8, 5), query_pos_iter=np.array(g.query[t]) + np.linspace(0, 3, 5)[:, None] * [1, 1],
                             u_slice_iter=np.zeros((5, 2, 128, 128)))
            if m in ("zs", "ft", "Bstar"):
                save_npz(root / "maps" / f"{pid}_{m}_x5unc_na.npz", {"spearman_volume": 0.3}, unc=rng.rand(128, 128) * 2, alpha=rng.rand(128, 128), residual=rng.rand(128, 128) * 0.3, heart_band=g.masks["myo"])
            if m in ("ft", "Bstar", "corrmlp"):
                save_npz(root / "maps" / f"{pid}_{m}_x6jac_na.npz", {"pct_folded_slice": 0.2}, det=1 + 0.3 * rng.randn(128, 128))
            if m in ("Bstar", "corrmlp", "flowreg1"):
                save_npz(root / "maps" / f"{pid}_{m}_slices_na.npz", {"z": g.z, "targets": list(X.TARGETS)}, influence=(rng.rand(32, 3) * (0 if m == "Bstar" else 1)))
        if role in ("NOR", "MINF"):
            for t in X.TARGETS:
                save_npz(root / "maps" / f"{pid}_Bstar_rand_x1ig_{t}.npz", {"spearman_abs_ed": 0.1, "spearman_abs_es": 0.2, "spearman_abs_both": 0.15, "ssim_ed": 0.3, "ssim_es": 0.2, "ssim_both": 0.25},
                         ig_ed=rng.randn(128, 128), ig_es=rng.randn(128, 128))
    it, sl = [], []
    for role, pid in pats:
        for m in ("zs", "ft", "Bstar"):
            for j in range(5):
                it.append({"patient": pid, "model": m, "target": "sector3", "iteration": j, "t_px": j * 0.5, "dice_mean": 0.6 + 0.04 * j})
        for m in ("Bstar", "corrmlp", "flowreg1"):
            for zz in range(32):
                sl.append({"patient": pid, "model": m, "target": "sector3", "dist": abs(zz - 16), "abs_delta_t": 0.0 if m == "Bstar" else float(np.exp(-abs(zz - 16) / 3))})
    write_csv(root / "iterations.csv", it)
    write_csv(root / "slice_influence.csv", sl)
    return root


def test_renderer_builds_every_figure_from_saved_arrays(tmp_path):
    import render_xai_figures as R
    root = _fake_xai_folder(tmp_path)
    done = R.render_all(root, verbose=False)
    want = {"fig_xai_main", "fig_xai_finetune", "fig_xai_sanity", "fig_xai_iterations", "fig_xai_uncertainty", "fig_xai_jacobian", "fig_xai_slices", "fig_xai_all_patients"}
    assert want <= set(done)
    for n in want:
        assert (root / "figures" / f"{n}.png").stat().st_size > 5000 and (root / "figures" / f"{n}.pdf").stat().st_size > 1000
    assert "Spearman" in (root / "figures" / "fig_xai_sanity_caption.txt").read_text()


def test_renderer_survives_a_single_patient_smoke_folder(tmp_path):
    import render_xai_figures as R
    root = _fake_xai_folder(tmp_path, with_second=False)
    done = R.render_all(root, verbose=False)
    assert "fig_xai_main" in done and "fig_xai_sanity" in done


def test_npz_roundtrip_atomic(tmp_path):
    from sa.xai_run import load_meta, load_npz, save_npz
    p = tmp_path / "a" / "x.npz"
    save_npz(p, {"k": 1, "arr": np.arange(3)}, v=np.ones((2, 2), np.float64))
    arr, meta = load_npz(p)
    assert arr["v"].dtype == np.float32 and meta["arr"] == [0, 1, 2] and load_meta(p)["k"] == 1
    assert not list(p.parent.glob("*.tmp.npz"))


@needs_weights
def test_unit_ig_writes_maps_with_per_target_refinement_metadata(sr, tmp_path):
    """Final-code path of XAIRun.unit_ig (detach check, both baselines, per-target steps/grid metadata) on a scale-1 SEA-RAFT."""
    import types

    from sa.common import Timings
    from sa.xai_run import XAIRun, load_meta, load_npz
    net, g = sr
    r = object.__new__(XAIRun)
    r.maps, r.T, r.steps, r.refine, r.device = tmp_path, Timings(), 2, False, "cpu"
    r.a = types.SimpleNamespace(ig_batch=3)
    x = torch.from_numpy(np.random.RandomState(0).rand(2, 128, 128).astype(np.float32))
    r.unit_ig("pX", "zs", net, x, g)
    for t in X.TARGETS:
        arr, m = load_npz(r.mp("pX", "zs", "x1ig", t))
        assert arr["ig_ed"].shape == (128, 128) and m["zero"]["steps_used"] == 2 and m["zero"]["grid"] == "uniform" and m["detach_check"]["maxdiff_nodetach"] < 1e-4
    assert r.T.per_unit("ig_pt:zs") is not None
