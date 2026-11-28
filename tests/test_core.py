import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sa.data import check_no_leakage, preprocess, resample, TARGET_SPACING  # noqa: E402
from sa.metrics import dice, dice_all, slice_positions  # noqa: E402
from sa.methods import Farneback  # noqa: E402
from sa.searaft import DEFAULT_CKPT, weight_path  # noqa: E402
from sa.warp import (flow2d_to_3d, jacobian_det_2d, jacobian_det_2d_torch, jacobian_det_3d,  # noqa: E402
                     warp2d, warp_image_np, warp_mask_np)

H = W = 64


def smooth_img(seed=0, shape=(H, W), sigma=3):
    r = np.random.RandomState(seed)
    x = ndimage.gaussian_filter(r.rand(*shape), sigma)
    return ((x - x.min()) / (x.max() - x.min())).astype(np.float32)


# ----------------------------------------------------------------------------- warping direction

@pytest.mark.parametrize("dx,dy", [(3, -2), (-5, 4), (0, 7)])
def test_shift_warps_back_exactly(dx, dy):
    """ED = img; ES = img with content moved by (dx,dy). Flow ED->ES is u=(dx,dy) everywhere,
    and warped_ES(x) = ES(x + u) must reproduce ED (interior)."""
    ed = smooth_img()
    es = np.roll(ed, (dy, dx), axis=(0, 1))  # content at (y,x) -> (y+dy, x+dx)
    flow = np.zeros((1, 2, H, W), np.float32)
    flow[:, 0], flow[:, 1] = dx, dy
    # 2D path
    w2 = warp2d(torch.from_numpy(es)[None, None], torch.from_numpy(flow))[0, 0].numpy()
    m = 10
    assert np.abs(w2 - ed)[m:-m, m:-m].max() < 1e-4
    # 3D path (the one used for scoring)
    w3 = warp_image_np(np.stack([es] * 3), flow2d_to_3d(np.repeat(flow, 3, 0)))
    assert np.abs(w3[1] - ed)[m:-m, m:-m].max() < 1e-4
    # the wrong direction must NOT work
    wrong = warp2d(torch.from_numpy(es)[None, None], -torch.from_numpy(flow))[0, 0].numpy()
    assert np.abs(wrong - ed)[m:-m, m:-m].max() > 1e-2


def test_rotation_field_warps_back():
    """ES = ED rotated by theta about the center. u(x) = R(x - c) + c - x.
    Bilinear test image is reproduced exactly by bilinear interpolation."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    f = lambda x, y: 0.2 + 0.004 * x + 0.006 * y + 1e-4 * x * y
    c = np.array([(W - 1) / 2, (H - 1) / 2])
    th = np.deg2rad(12)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    ed = f(xx, yy).astype(np.float32)
    # ES(p) = ED(R^-1 (p - c) + c)  (content rotated by +theta)
    p = np.stack([xx - c[0], yy - c[1]], -1) @ np.linalg.inv(R).T
    es = f(p[..., 0] + c[0], p[..., 1] + c[1]).astype(np.float32)
    q = np.stack([xx - c[0], yy - c[1]], -1) @ R.T
    u = np.stack([q[..., 0] + c[0] - xx, q[..., 1] + c[1] - yy])[None].astype(np.float32)
    w = warp2d(torch.from_numpy(es)[None, None], torch.from_numpy(u))[0, 0].numpy()
    rr = np.hypot(xx - c[0], yy - c[1]) < 0.45 * H
    assert np.abs(w - ed)[rr].max() < 1e-4
    wrong = warp2d(torch.from_numpy(es)[None, None], -torch.from_numpy(u))[0, 0].numpy()
    assert np.abs(wrong - ed)[rr].max() > 1e-2


def test_shifted_mask_scores_dice_one():
    lab = np.zeros((4, H, W), np.uint8)
    lab[:, 20:40, 20:30] = 1
    lab[:, 25:35, 30:40] = 2
    lab[:, 27:33, 40:45] = 3
    es = np.roll(lab, (5, -3), axis=(1, 2))
    flow = np.zeros((3, 4, H, W), np.float32)
    flow[0], flow[1] = -3, 5
    d = dice_all(warp_mask_np(es, flow), lab)
    assert d["dice_mean"] == pytest.approx(1.0)


# ----------------------------------------------------------------------------- masks

def test_identity_flow_returns_identical_mask():
    r = np.random.RandomState(1)
    lab = ndimage.median_filter(r.randint(0, 4, (6, H, W)), 5).astype(np.uint8)
    w = warp_mask_np(lab, np.zeros((3,) + lab.shape, np.float32))
    assert np.array_equal(w, lab)
    d = dice_all(w, lab)
    assert d["dice_mean"] == 1.0 and d["dice_fg"] == 1.0


def test_dice_values():
    a = np.zeros((2, 4, 4), bool); a[:, :2] = True
    b = np.zeros((2, 4, 4), bool); b[:, 1:3] = True
    assert dice(a, b) == pytest.approx(0.5)


# ----------------------------------------------------------------------------- Jacobian

def test_jacobian_identity_is_one():
    assert np.allclose(jacobian_det_2d(np.zeros((3, 2, H, W))), 1.0)
    assert np.allclose(jacobian_det_3d(np.zeros((3, 5, H, W))), 1.0)
    assert torch.allclose(jacobian_det_2d_torch(torch.zeros(2, 2, H, W)), torch.ones(2, H, W))


@pytest.mark.parametrize("a", [0.8, 1.25])
def test_jacobian_uniform_scaling(a):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    u = np.stack([(a - 1) * (xx - 30), (a - 1) * (yy - 30)])
    assert np.allclose(jacobian_det_2d(u), a * a)
    assert torch.allclose(jacobian_det_2d_torch(torch.from_numpy(u)[None]).double(),
                          torch.full((1, H, W), a * a, dtype=torch.float64), atol=1e-6)
    zz, yy3, xx3 = np.mgrid[0:8, 0:H, 0:W].astype(np.float64)
    u3 = np.stack([(a - 1) * xx3, (a - 1) * yy3, (a - 1) * zz])
    assert np.allclose(jacobian_det_3d(u3), a ** 3)


def test_folding_detected():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    u = np.stack([-2.0 * (xx - 30), np.zeros_like(xx)])  # x -> -x: det = -1
    assert (jacobian_det_2d(u) <= 0).all()


# ----------------------------------------------------------------------------- resampling

def test_resampling_roundtrip_keeps_labels():
    r = np.random.RandomState(2)
    lab = ndimage.median_filter(r.randint(0, 4, (150, 170, 9)), 7).astype(np.uint8)
    sp = np.array([1.37, 1.37, 10.0])
    res = resample(lab, sp, is_mask=True)
    back = ndimage.zoom(res, np.array(lab.shape) / np.array(res.shape), order=0)
    assert set(np.unique(res)) <= {0, 1, 2, 3}
    assert set(np.unique(back)) <= {0, 1, 2, 3}
    assert res.dtype == np.uint8
    pre = preprocess(lab, sp, is_mask=True)
    assert pre.shape == (32, 128, 128)
    assert set(np.unique(pre)) <= {0, 1, 2, 3}
    assert np.allclose(np.array(res.shape) * TARGET_SPACING, np.array(lab.shape) * sp, atol=TARGET_SPACING.max())


def test_preprocess_image_range():
    img = np.random.RandomState(3).rand(100, 120, 8) * 500
    p = preprocess(img, (1.5, 1.5, 3.15), is_mask=False)
    assert p.shape == (32, 128, 128) and p.min() >= 0 and p.max() <= 1


def test_slice_positions_orientation():
    lab = np.zeros((9, 32, 32), np.uint8)
    for z in range(9):
        r = 10 - z  # largest at z=0 -> base
        lab[z, 16 - r // 2:16 + r // 2, 16 - r // 2:16 + r // 2] = 3
    pos = slice_positions(lab)
    assert 0 in pos["base"] and 8 in pos["apex"]
    pos2 = slice_positions(lab[::-1].copy())
    assert 8 in pos2["base"] and 0 in pos2["apex"]


def test_leakage_check():
    s = {"train": ["a", "b"], "val": ["c"], "test": ["d"]}
    assert check_no_leakage(s, ["a", "b", "c"]) == []
    assert check_no_leakage(s, ["a", "d"])
    assert check_no_leakage({"train": ["d"], "val": [], "test": ["d"]})


# ----------------------------------------------------------------------------- methods

def test_farneback_recovers_shift_sign():
    ed = smooth_img(4, (96, 96), 2)
    es = np.roll(ed, (2, 3), axis=(0, 1))
    f = Farneback()(ed[None], es[None])
    assert np.median(f[0, 0, 20:-20, 20:-20]) == pytest.approx(3, abs=0.5)
    assert np.median(f[1, 0, 20:-20, 20:-20]) == pytest.approx(2, abs=0.5)


@pytest.mark.skipif(not weight_path(DEFAULT_CKPT).exists(), reason="SEA-RAFT weights not downloaded")
@pytest.mark.parametrize("scale", [1, 2])
def test_searaft_recovers_shift(scale):
    from sa.searaft import build_model, predict_slices
    model = build_model(DEFAULT_CKPT)
    ed = np.stack([smooth_img(5 + i, (128, 128), 2) for i in range(2)])
    dx, dy = -2, 3
    es = np.roll(ed, (dy, dx), axis=(1, 2))
    f = predict_slices(model, ed, es, scale=scale)
    inner = (slice(None), slice(16, -16), slice(16, -16))
    assert abs(np.median(f[:, 0][inner]) - dx) < 0.5
    assert abs(np.median(f[:, 1][inner]) - dy) < 0.5
    # and the result warps ES back onto ED
    w = warp_image_np(es, flow2d_to_3d(f))
    assert np.abs(w - ed)[inner].mean() < 0.02
