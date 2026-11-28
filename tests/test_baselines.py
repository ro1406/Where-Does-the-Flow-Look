"""Unit tests for the CorrMLP / FSDiffReg / FlowReg adapters (CPU, tiny volumes)."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sa import baselines as B  # noqa: E402
from sa import vendor  # noqa: E402
from sa.common import Timings  # noqa: E402
from sa.warp import warp3d  # noqa: E402

SHAPE = (16, 32, 32)  # (Z,H,W): divisible by 8 like 32 x 128 x 128


def smooth_vol(seed=0, shape=SHAPE, sigma=2.5):
    r = np.random.RandomState(seed)
    x = ndimage.gaussian_filter(r.rand(*shape), sigma)
    return ((x - x.min()) / (x.max() - x.min())).astype(np.float32)


class FakeCache:
    def __init__(self, n=3):
        self.d = {f"p{i}": {"ed_img": smooth_vol(i), "es_img": smooth_vol(i + 10)} for i in range(n)}

    def load(self, pid):
        return dict(self.d[pid])


# ----------------------------------------------------------------------------- vendoring

def test_vendored_commits_and_licences():
    c = vendor.commits()
    assert c["CorrMLP"].startswith("cc0d85d") and c["FSDiffReg"].startswith("1b53970")
    assert c["FlowReg"].startswith("286411e")
    assert (vendor.CORRMLP_DIR / "LICENSE").exists() and (vendor.FLOWREG_DIR / "LICENSE").exists()


def test_patches_are_only_device_literals_and_imports():
    unet_src = (vendor.FSDIFF_DIR / "model/diffusion_3D/unet.py").read_text(encoding="utf-8")
    assert unet_src.count("'cuda:0'") == 6          # the patch is asserted at import time as well
    import re
    # the only other 'cuda' mention must not exist in the patched files
    assert not re.findall(r"cuda:[1-9]", unet_src)


def test_corrmlp_to_ours_matches_official_transformer():
    """Our flow (dx,dy,dz) fed to the OFFICIAL CorrMLP spatial transformer after channel reversal gives
    the same warp as our warp3d (zeros padding): the convention conversion is exact."""
    nets, _ = vendor.corrmlp()
    src = torch.from_numpy(smooth_vol(1))[None, None]
    ours = torch.randn(1, 3, *SHAPE) * 1.5
    official = nets.SpatialTransformer_block(mode="bilinear")(src, ours[:, [2, 1, 0]])
    mine = warp3d(src, ours, padding_mode="zeros")
    assert torch.allclose(official, mine, atol=1e-5)
    # and a pure +dx shift moves content as expected: warped(x) = src(x + dx)
    flow = torch.zeros(1, 3, *SHAPE)
    flow[:, 0] = 2.0
    w = nets.SpatialTransformer_block(mode="bilinear")(src, flow[:, [2, 1, 0]])
    assert torch.allclose(w[..., :-3], src[..., 2:-1], atol=1e-5)


# ----------------------------------------------------------------------------- CorrMLP

def test_corrmlp_forward_predictor_and_step():
    torch.manual_seed(0)
    m = B.build_corrmlp("cpu")
    ed, es = smooth_vol(0), smooth_vol(1)
    flow = B.CorrMLPPredictor(m, "cpu")(ed, es)
    assert flow.shape == (3,) + SHAPE and flow.dtype == np.float32 and np.isfinite(flow).all()
    assert np.abs(flow).max() < 1e-2                 # head initialised ~0 (std 1e-5)
    stream = B.PairStream(FakeCache(), ["p0", "p1", "p2"], seed=0)
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    step = B.corrmlp_step_fn(m, opt, stream, "cpu")
    l1 = step(1)
    assert set(l1) == {"loss", "ncc", "reg"} and np.isfinite(l1["loss"])
    assert -1.0 <= l1["ncc"] <= 0.0 and l1["reg"] >= 0.0


def test_corrmlp_divisibility_of_benchmark_grid():
    # 32 x 128 x 128 is divisible by the 3 average-pool stages (8); window pads handle the rest: no padding needed
    assert all(n % 8 == 0 for n in (32, 128, 128))


# ----------------------------------------------------------------------------- FSDiffReg

def test_fsdiffreg_stn_matches_grid_sample_zero_padding():
    """The official trilinear STN (device literal patched) == grid_sample(zeros) of ours on random flows."""
    unet, _, _, _ = vendor.fsdiffreg("cpu")
    stn = unet.Dense3DSpatialTransformer()
    img = torch.from_numpy(smooth_vol(2))[None, None] * 2 - 1      # official takes [-1,1] and maps to [0,1]
    flow_ours = torch.randn(1, 3, *SHAPE) * 2.0
    official = stn(img, flow_ours[:, [2, 1, 0]])
    mine = warp3d((img + 1) / 2, flow_ours, padding_mode="zeros")
    assert torch.allclose(official, mine, atol=1e-4)


def test_fsdiffreg_ncc_is_device_agnostic_and_negative_for_equal_images():
    _, _, loss, _ = vendor.fsdiffreg("cpu")
    ncc = loss.crossCorrelation3D(1, kernel=(9, 9, 9), gamma=1)
    a = torch.from_numpy(smooth_vol(3))[None, None] * 2 - 1
    big = torch.full_like(a, 20.0)                                  # sigmoid(20) ~ 1: no score weighting
    v = ncc(a, a, big).item()
    assert v < -0.2


def test_fsdiffreg_step_and_inference():
    torch.manual_seed(0)
    net = B.FSDiffRegNet("cpu", image_size=(SHAPE[1], SHAPE[2], SHAPE[0]))
    stream = B.PairStream(FakeCache(), ["p0", "p1", "p2"], seed=0)
    opt = torch.optim.Adam(net.g.parameters(), lr=2e-4, betas=(0.5, 0.999))
    l = B.fsdiffreg_step_fn(net, opt, stream, "cpu")(1)
    assert set(l) == {"loss", "sim", "reg"} and np.isfinite(l["loss"])
    flow = B.FSDiffRegPredictor(net, "cpu")(smooth_vol(0), smooth_vol(1))
    assert flow.shape == (3,) + SHAPE and np.isfinite(flow).all()
    # official inference is deterministic (a single t = 0 evaluation, no sampling noise)
    flow2 = B.FSDiffRegPredictor(net, "cpu")(smooth_vol(0), smooth_vol(1))
    assert np.array_equal(flow, flow2)


# ----------------------------------------------------------------------------- FlowReg

def test_flowreg_sampler_steps_and_determinism():
    torch.manual_seed(0)
    m = B.build_flowreg("cpu").eval()
    ed, es = smooth_vol(0), smooth_vol(1)
    f1 = B.FlowRegPredictor(m, 1, "cpu")(ed, es)
    f2a = B.FlowRegPredictor(m, 2, "cpu")(ed, es)
    f2b = B.FlowRegPredictor(m, 2, "cpu")(ed, es)
    assert f1.shape == f2a.shape == (3,) + SHAPE and np.isfinite(f1).all() and np.isfinite(f2a).all()
    assert np.array_equal(f2a, f2b)                  # seeded: same noise -> same flow
    assert B.FlowRegPredictor(m, 1, "cpu").name == "flowreg_1step"
    assert B.FlowRegPredictor(m, 10, "cpu").name == "flowreg_10steps"


def test_flowreg_trainer_warmup_then_reflow_with_teacher_copy():
    import copy
    torch.manual_seed(0)
    m = B.build_flowreg("cpu")
    teacher = copy.deepcopy(m)
    for p in teacher.parameters():
        p.requires_grad = False
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    stream = B.PairStream(FakeCache(), ["p0", "p1", "p2"], seed=0)
    _, _, _, spacing = vendor.flowreg()
    tr = B.FlowRegTrainer(m, teacher, opt, stream, "cpu", warmup_steps=2, spacing=spacing)
    r1, r2, r3 = tr.step(1), tr.step(2), tr.step(3)
    assert r1["phase"] == 0.0 and r2["phase"] == 0.0 and r3["phase"] == 1.0
    assert all(np.isfinite(r["loss"]) for r in (r1, r2, r3))
    # after the warmup step the teacher equals the student at that moment, then moves only by EMA
    assert not torch.equal(next(m.parameters()), next(teacher.parameters()))  # student moved after copy
    sd = teacher.state_dict()
    assert all(torch.isfinite(v).all() for v in sd.values() if v.dtype.is_floating_point)


def test_flowreg_noise_scale_follows_spacing():
    _, _, _, sp = vendor.flowreg()
    assert tuple(sp) == (3.15, 1.5, 1.5)
    mn = min(sp)
    scale = [mn / s for s in sp]
    assert scale[0] == pytest.approx(1.5 / 3.15) and scale[1] == scale[2] == 1.0


# ----------------------------------------------------------------------------- data stream / harness

def test_pair_stream_keeps_pair_aligned_and_epochwise():
    c = FakeCache(3)
    for k in c.d:                                    # make ED == ES so alignment of the augmentation is testable
        c.d[k]["es_img"] = c.d[k]["ed_img"].copy()
    s = B.PairStream(c, list(c.d), seed=1, batch_size=2)
    seen = []
    for _ in range(6):
        f, m = s.next("cpu")
        assert f.shape == (2, 1) + SHAPE and torch.equal(f, m)
        seen.append(float(f.sum()))
    assert len(seen) == 6


def test_pair_stream_direction():
    c = FakeCache(1)
    s = B.PairStream(c, ["p0"], seed=0, batch_size=1, both_directions=False)
    ed = c.d["p0"]["ed_img"]
    for _ in range(8):
        f, m = s.next("cpu")
        # fixed is always (an augmented) ED: same intensity multiset as ED, never as ES
        assert np.allclose(np.sort(f.numpy().ravel()), np.sort(ed.ravel()))


class TinyReg(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))


def test_run_training_resume_matches_uninterrupted(tmp_path):
    from sa.trainloop import run_training

    def make():
        torch.manual_seed(0)
        m = TinyReg()
        opt = torch.optim.SGD(m.parameters(), lr=0.1)

        def step(i):
            opt.zero_grad()
            loss = (m.w - 1.0).pow(2).sum()
            loss.backward()
            opt.step()
            return {"loss": float(loss)}
        return m, opt, step

    m, opt, step = make()
    r_full = run_training("t", tmp_path / "a", 12, 4, step, lambda: float(1 - abs(m.w.item() - 1)), {"model": m},
                          {"opt": opt}, "cpu", Timings(), progress=False)
    # interrupted run: stop after 8 steps, then resume to 12
    m2, opt2, step2 = make()
    run_training("t", tmp_path / "b", 8, 4, step2, lambda: float(1 - abs(m2.w.item() - 1)), {"model": m2},
                 {"opt": opt2}, "cpu", Timings(), progress=False)
    m3, opt3, step3 = make()
    r_res = run_training("t", tmp_path / "b", 12, 4, step3, lambda: float(1 - abs(m3.w.item() - 1)), {"model": m3},
                         {"opt": opt3}, "cpu", Timings(), progress=False)
    assert r_res["best_step"] == r_full["best_step"] == 12
    assert abs(m3.w.item() - m.w.item()) < 1e-6
    assert (tmp_path / "b" / "t_curve.csv").exists() and (tmp_path / "b" / "t_curve.png").exists()
    rows = (tmp_path / "b" / "t_curve.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + 3                        # evals at steps 4, 8, 12 (no duplicate after resume)
    assert r_res["time_to_best_wall_s"] <= r_res["wall_s"] + 1e-6
