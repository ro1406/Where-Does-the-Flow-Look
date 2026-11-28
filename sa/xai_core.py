"""Explanation (XAI) library for the cardiac-motion models. Nothing here trains or changes a model, a checkpoint or a stored result.

Conventions (identical to the rest of the project)
  * volumes are (Z,H,W) in [0,1] on the 1.5 x 1.5 x 3.15 mm, 128 x 128 x 32 grid; fixed = ED, moving = ES;
  * flow u lives on the ED grid, (dx,dy,dz) in voxels, warped_ES(x) = ES(x + u(x)); 2D flows are (N,2,H,W) = (dx,dy).

Explained scalar ("target"): for a region R of the explained slice, t = -(1/|R|) sum_{x in R} u(x) . r(x), r = unit vector pointing away from the
LV-cavity centroid, u in pixels of the 128 grid. t > 0 = inward (contracting) motion. Three targets per patient: lateral free-wall sector (primary),
septal sector, whole myocardium. Every explanation method evaluates the three targets together (`fn(x) -> (B, 3)`).

The only place that differs from the stored models is `raft_core`, a copy of the SEA-RAFT forward loop WITHOUT the `.detach()` calls of the vendored
`RAFT.forward` (needed so that gradients reach the inputs through all refinement iterations); with `detach=True` it reproduces the vendored forward.
"""
import contextlib
import math
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from tqdm import tqdm

TARGETS = ("sector3", "sector0", "myo")  # primary first
N_SECTORS = 6
SIGMA_BLUR = 5.0


# ----------------------------------------------------------------------------- generic helpers
def gblur(x, sigma=SIGMA_BLUR):
    """Gaussian blur over the last two axes (reflect padding). x: torch (..., H, W) -> same shape."""
    r = int(math.ceil(3 * sigma))
    k = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-(k ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    shp = x.shape
    y = x.reshape(-1, 1, shp[-2], shp[-1])
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return y.reshape(shp)


def ssim(a, b, data_range=1.0, sigma=1.5):
    """Mean SSIM of two 2D maps (Gaussian window, standard constants)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    g = lambda z: ndimage.gaussian_filter(z, sigma, truncate=3.5, mode="reflect")  # noqa: E731
    ma, mb = g(a), g(b)
    saa, sbb, sab = g(a * a) - ma ** 2, g(b * b) - mb ** 2, g(a * b) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * sab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (saa + sbb + c2))
    return float(s.mean())


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).correlation)


def norm_for_ssim(m, pct=99.0):
    m = np.abs(np.asarray(m, np.float64))
    hi = np.percentile(m, pct)
    return np.clip(m / hi, 0, 1) if hi > 0 else np.zeros_like(m)


# ----------------------------------------------------------------------------- geometry / targets
@dataclass
class Geometry:
    z: int
    lv_c: tuple          # (x, y) LV-cavity centroid on the explained slice
    rv_c: tuple          # (x, y) RV-cavity centroid (slice, or whole volume if the slice has no RV)
    rv_source: str
    rx: np.ndarray       # (H,W) unit radial vector (x component), 0 at the centroid
    ry: np.ndarray
    sector_map: np.ndarray  # (H,W) int, -1 outside the expert ED myocardium
    masks: dict          # target name -> (H,W) bool
    query: dict          # target name -> (x, y) pixel: median position of the region, snapped into it


def make_geometry(ed_gt):
    """ed_gt (Z,H,W) expert ED labels (1 RV, 2 Myo, 3 LV). Mid-ventricular slice = the middle one among the slices containing the LV label."""
    ed_gt = np.asarray(ed_gt)
    lv_z = np.where((ed_gt == 3).any(axis=(1, 2)))[0]
    if len(lv_z) == 0:
        raise ValueError("no slice contains the expert ED LV mask")
    z = int(lv_z[len(lv_z) // 2])
    H, W = ed_gt.shape[1:]
    ys, xs = np.nonzero(ed_gt[z] == 3)
    lv_c = (float(xs.mean()), float(ys.mean()))
    ys, xs = np.nonzero(ed_gt[z] == 1)
    src = "slice"
    if len(xs) == 0:  # no RV on this slice: use the RV of the whole volume (in-plane position)
        _, ys, xs = np.nonzero(ed_gt == 1)
        src = "volume"
    if len(xs) == 0:
        raise ValueError("no RV label in the expert ED mask: cannot orient the sectors")
    rv_c = (float(xs.mean()), float(ys.mean()))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    dx, dy = xx - lv_c[0], yy - lv_c[1]
    rad = np.hypot(dx, dy)
    safe = np.where(rad > 1e-9, rad, 1.0)
    rx, ry = np.where(rad > 1e-9, dx / safe, 0.0), np.where(rad > 1e-9, dy / safe, 0.0)
    ang0 = math.atan2(rv_c[1] - lv_c[1], rv_c[0] - lv_c[0])
    theta = (np.arctan2(dy, dx) - ang0 + math.pi) % (2 * math.pi) - math.pi  # (-pi, pi], 0 = towards the RV
    sector = np.floor((theta + math.pi / N_SECTORS) / (2 * math.pi / N_SECTORS)).astype(int) % N_SECTORS  # sector s = [60s-30, 60s+30) deg
    myo = ed_gt[z] == 2
    sector_map = np.where(myo, sector, -1)
    masks = {"sector3": sector_map == 3, "sector0": sector_map == 0, "myo": myo}
    for k, m in masks.items():
        if m.sum() < 5:
            raise ValueError(f"target region '{k}' has only {int(m.sum())} pixels on slice {z}")
    query = {}
    for k, m in masks.items():
        py, px = np.nonzero(m)
        qx, qy = float(np.median(px)), float(np.median(py))
        i = int(np.argmin((px - qx) ** 2 + (py - qy) ** 2))  # a curved sector's median can lie outside it: snap to the nearest region pixel
        query[k] = (int(px[i]), int(py[i]))
    return Geometry(z, lv_c, rv_c, src, rx.astype(np.float32), ry.astype(np.float32), sector_map.astype(np.int16), masks, query)


class TargetSet:
    """t_k(u) = sum_x u(x) . w_k(x), a linear functional of the in-plane flow (u in 128-grid pixels): u (N,2,H,W) -> (N,K)."""

    def __init__(self, geom, device="cpu", names=TARGETS):
        self.names = list(names)
        w = []
        for k in self.names:
            m = geom.masks[k].astype(np.float32)
            m = m / m.sum()
            w.append(np.stack([-m * geom.rx, -m * geom.ry]))  # t = -(1/|R|) sum u.r
        self.W = torch.from_numpy(np.stack(w)).to(device)  # (K,2,H,W)

    def __call__(self, u):
        return torch.einsum("nchw,kchw->nk", u, self.W)


def region_masks(ed_gt_slice, band_px=5.0, outside_px=10.0):
    """Regions for the light quantification on the explained slice."""
    myo = ed_gt_slice == 2
    heart = ed_gt_slice > 0
    d_myo = ndimage.distance_transform_edt(~myo) if myo.any() else np.full(myo.shape, np.inf)
    d_heart = ndimage.distance_transform_edt(~heart) if heart.any() else np.full(heart.shape, np.inf)
    return {"myo": myo, "band": d_myo <= band_px, "outside": d_heart > outside_px}


def attribution_shares(m, regions):
    """Share of sum |m| inside the myocardium, inside the 5 px wall band (myocardium dilated), outside the heart (labels dilated by 10 px)."""
    a = np.abs(np.asarray(m, np.float64))
    tot = a.sum()
    if tot <= 0:
        return {k: float("nan") for k in ("in_myo", "in_band", "outside")}
    return {"in_myo": float(a[regions["myo"]].sum() / tot), "in_band": float(a[regions["band"]].sum() / tot),
            "outside": float(a[regions["outside"]].sum() / tot)}


# ----------------------------------------------------------------------------- SEA-RAFT: differentiable forward
def _raft_mod():
    from sa.searaft import _import_vendored
    _import_vendored()
    return sys.modules["raft"]


def raft_core(model, im1, im2, iters=None, detach=True):
    """Copy of the vendored RAFT.forward loop (third_party/SEA-RAFT/core/raft.py). im1, im2: (N,3,H,W) in [0,255].
    detach=True  : identical to the vendored forward (it detaches `flow_8x` and `coords2` between iterations);
    detach=False : the same arithmetic without the two `.detach()` calls, so gradients flow through every iteration.
    Returns (flow_predictions, info_predictions) at network resolution (initial prediction + one per iteration)."""
    R = _raft_mod()
    args = model.args
    iters = args.iters if iters is None else iters
    im1 = (2 * (im1 / 255.0) - 1.0).contiguous()
    im2 = (2 * (im2 / 255.0) - 1.0).contiguous()
    padder = R.InputPadder(im1.shape)
    im1, im2 = padder.pad(im1, im2)
    N, _, H, W = im1.shape
    dilation = torch.ones(N, 1, H // 8, W // 8, device=im1.device)
    cnet = model.init_conv(model.cnet(torch.cat([im1, im2], dim=1)))
    net, context = torch.split(cnet, [args.dim, args.dim], dim=1)
    flow_update = model.flow_head(net)
    weight_update = .25 * model.upsample_weight(net)
    flow_8x, info_8x = flow_update[:, :2], flow_update[:, 2:]
    flow_up, info_up = model.upsample_data(flow_8x, info_8x, weight_update)
    flows, infos = [flow_up], [info_up]
    if args.iters > 0:
        fmap1, fmap2 = model.fnet(im1), model.fnet(im2)
        corr_fn = R.CorrBlock(fmap1, fmap2, args)  # looked up at call time: a recording subclass can be patched in (see record_corr)
    for _ in range(iters):
        N, _, H, W = flow_8x.shape
        if detach:
            flow_8x = flow_8x.detach()
        coords2 = R.coords_grid(N, H, W, device=im1.device) + flow_8x
        if detach:
            coords2 = coords2.detach()
        corr = corr_fn(coords2, dilation=dilation)
        net = model.update_block(net, context, corr, flow_8x)
        flow_update = model.flow_head(net)
        weight_update = .25 * model.upsample_weight(net)
        flow_8x = flow_8x + flow_update[:, :2]
        info_8x = flow_update[:, 2:]
        flow_up, info_up = model.upsample_data(flow_8x, info_8x, weight_update)
        flows.append(flow_up)
        infos.append(info_up)
    flows = [padder.unpad(f) for f in flows]
    infos = [padder.unpad(i) for i in infos]
    return flows, infos


@contextlib.contextmanager
def record_corr():
    """Patch `raft.CorrBlock` (the class that builds the all-pairs correlation volume inside the vendored forward) by a subclass that keeps its
    instances. The vendored files are not touched; the patch is removed on exit. Usage: `with record_corr() as rec: model(...)`; rec.blocks[0]."""
    R = _raft_mod()
    orig = R.CorrBlock
    blocks = []

    class Recording(orig):
        def __init__(self, fmap1, fmap2, args):
            super().__init__(fmap1, fmap2, args)
            self.fmap1, self.fmap2 = fmap1.detach(), fmap2.detach()
            blocks.append(self)

    R.CorrBlock = Recording
    try:
        yield type("Rec", (), {"blocks": blocks})
    finally:
        R.CorrBlock = orig


def uncertainty_from_info(info, args, scale):
    """SEA-RAFT's mixture-of-Laplace head -> expected absolute deviation per pixel, in pixels of the ORIGINAL 128 grid.

    What the vendored code returns (raft.py, `info_predictions`): info (N,4,h,w) = [weight(2), raw_b(2)] with
        log_b[0] = clamp(raw_b[0], 0, var_max)  ('large' scale component),  log_b[1] = clamp(raw_b[1], var_min, 0)  ('small' component),
        mixing weights = softmax(weight over the 2 channels),  each component is a Laplace with scale b_k = exp(log_b[k]).
    The released configs use var_min = 0, so log_b[1] is clamped to 0, i.e. the small component has scale exactly 1 (= the 'first scale fixed at 1').
    The mean absolute deviation of a Laplace(b) is b, hence   E|dev| = pi_1 * 1 + pi_0 * exp(log_b[0]) = alpha + (1 - alpha) exp(beta2)
    with alpha = pi_1 (weight of the unit-scale component) and beta2 = log_b[0]. Result is in network pixels -> divided by `scale` (and the
    map is area-resized to the 128 grid). If config.use_var is false both clamps are 0 and the map is the constant 1 (reported as such)."""
    if getattr(args, "use_var", False):
        vmax, vmin = args.var_max, args.var_min
    else:
        vmax = vmin = 0
    w, raw_b = info[:, :2], info[:, 2:]
    lb0 = torch.clamp(raw_b[:, 0], min=0, max=vmax)
    lb1 = torch.clamp(raw_b[:, 1], min=vmin, max=0)
    pi = torch.softmax(w, dim=1)
    e = pi[:, 0] * torch.exp(lb0) + pi[:, 1] * torch.exp(lb1)  # (N,h,w) network px
    return e / scale, pi[:, 1]  # (expected abs deviation in 128-grid px, alpha)


class SRNet:
    """SEA-RAFT predictor of the explained function, differentiable w.r.t. the input slices. Inputs are the ORIGINAL 128 x 128 grey slices
    (N,1,H,W) in [0,1]; upsampling by `scale`, the grey -> RGB replication, the network and the flow rescaling are all inside the graph."""
    kind = "searaft"

    def __init__(self, model, scale, iters, device, targets=None):
        self.model, self.scale, self.iters, self.device, self.targets = model.eval(), int(scale), iters, device, targets
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _rgb(self, x):
        if self.scale != 1:
            x = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        return (x * 255.0).expand(-1, 3, -1, -1)

    def to128(self, f, H=128, W=128):
        if self.scale == 1:
            return f
        return F.interpolate(f, size=(H, W), mode="bilinear", align_corners=False) / self.scale

    def run(self, ed, es, detach=False, infos=False):
        """ed, es (N,1,H,W) -> list of flows (N,2,H,W) in 128-grid px, one per iteration (index 0 = initial-flow head) [, info list]."""
        fl, inf = raft_core(self.model, self._rgb(ed), self._rgb(es), self.iters, detach=detach)
        H, W = ed.shape[-2:]
        out = [self.to128(f, H, W) for f in fl]
        return (out, inf) if infos else out

    def final_flow(self, ed, es, detach=False):
        return self.run(ed, es, detach)[-1]

    def target_fn(self, detach=False):
        def fn(x):  # x (B,2,H,W) = (ED, ES) slices
            return self.targets(self.final_flow(x[:, 0:1], x[:, 1:2], detach))
        return fn

    def detach_check(self, ed, es):
        """(1) the copy of the forward with detach=True and with detach=False reproduces the UNMODIFIED vendored forward (max abs diff of every iteration's
        flow, network pixels); (2) gradient norm of the first target at the input with and without the detaches (the detaches cut the gradient)."""
        with torch.no_grad():
            ref = self.model(self._rgb(ed), self._rgb(es), iters=self.iters, test_mode=True)["flow"]
            a, _ = raft_core(self.model, self._rgb(ed), self._rgb(es), self.iters, detach=True)
            b, _ = raft_core(self.model, self._rgb(ed), self._rgb(es), self.iters, detach=False)
        res = {"maxdiff_detach_copy": max(float((r - c).abs().max()) for r, c in zip(ref, a)),
               "maxdiff_nodetach": max(float((r - c).abs().max()) for r, c in zip(ref, b))}
        for det in (True, False):
            x = torch.cat([ed, es], 1).detach().clone().requires_grad_(True)
            out = self.target_fn(det)(x)
            out[0, 0].backward()
            res["grad_norm_detach" if det else "grad_norm_nodetach"] = float(x.grad.norm())
        return res

    @torch.no_grad()
    def vendored_flows(self, ed, es):
        """Output of the UNMODIFIED vendored forward (for the detach / equivalence check), 128-grid px."""
        out = self.model(self._rgb(ed), self._rgb(es), iters=self.iters, test_mode=True)
        return [self.to128(f, ed.shape[-2], ed.shape[-1]) for f in out["flow"]]


# ----------------------------------------------------------------------------- 3D models
class Net3D:
    """CorrMLP / FlowReg-1 wrapper. `pred` is the project's own predictor (sa.baselines), used for every flow that is not differentiated."""
    def __init__(self, kind, pred, model, device, targets, z, bs=1):
        self.kind, self.pred, self.model, self.device, self.targets, self.z, self.bs = kind, pred, model, device, targets, z, bs

    def flow_np(self, ed, es):
        """(Z,H,W) numpy volumes -> (3,Z,H,W) numpy flow (the stored-result code path)."""
        return self.pred(ed, es)

    def inplane_slice(self, flow3):
        return torch.from_numpy(np.ascontiguousarray(flow3[:2, self.z])).to(self.device)

    def slice_fn(self, ed, es):
        """Explained function of ONE slice pair: x (B,2,H,W) replaces slice z of both volumes (all other slices stay original) -> (B,K)."""
        def fn(x):
            outs = []
            for b in range(x.shape[0]):
                e1, e2 = ed.copy(), es.copy()
                xb = x[b].detach().float().cpu().numpy()
                e1[self.z], e2[self.z] = xb[0], xb[1]
                u = self.inplane_slice(self.flow_np(e1, e2))[None]
                outs.append(self.targets(u)[0])
            return torch.stack(outs)
        return fn

    def vol_fn_diff(self):
        """Differentiable function of the full volumes (CorrMLP only): x (B,2,Z,H,W) -> (B,K)."""
        if self.kind != "corrmlp":
            raise NotImplementedError("gradients are only used for CorrMLP (FlowReg: occlusion + slice influence)")
        from sa.baselines import to_ours

        def fn(x):
            _, flow = self.model(x[:, 0:1], x[:, 1:2])
            return self.targets(to_ours(flow)[:, :2, self.z])
        return fn


# ----------------------------------------------------------------------------- X1 Integrated Gradients
def _cuda_oom(e):
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def alpha_grid(steps, power=1.0, device="cpu"):
    """Integration points alpha_k = (k/steps)^power (power 1 = uniform) and their trapezoidal-rule weights (non-uniform trapezoid)."""
    a = (torch.arange(steps + 1, dtype=torch.float64, device=device) / steps) ** power
    w = torch.zeros_like(a)
    d = a[1:] - a[:-1]
    w[:-1] += d / 2
    w[1:] += d / 2
    return a.float(), w.float()


def integrated_gradients(fn, x, baseline, steps=64, batch=4, n_targets=3, separate_forward=False, power=1.0, progress=None):
    """IG with the trapezoidal rule over `steps` intervals (steps + 1 evaluation points). fn: (B,*x.shape) -> (B,K); x, baseline: (*) tensors.
    Returns attr (K,*x.shape), f(x) (K,), f(baseline) (K,), grad_ok flag. All K targets share the forward pass (one backward per target), unless
    separate_forward=True (one forward + backward per target: needed with activation checkpointing, which cannot be backpropagated twice)."""
    device = x.device
    alphas, w = alpha_grid(steps, power, device)
    acc = torch.zeros((n_targets,) + tuple(x.shape), device=device, dtype=torch.float32)
    finite = True
    i = 0
    bar = tqdm(total=steps + 1, desc=progress, leave=False, disable=progress is None)
    while i < steps + 1:
        a = alphas[i:i + batch].view(-1, *([1] * x.dim()))
        wi = w[i:i + batch].view(-1, *([1] * x.dim()))
        xi = (baseline[None] + a * (x - baseline)[None]).detach().requires_grad_(True)
        try:
            out = None if separate_forward else fn(xi)
            for k in range(n_targets):
                if separate_forward:
                    out = fn(xi)
                xi.grad = None
                out[:, k].sum().backward(inputs=[xi], retain_graph=(not separate_forward and k < n_targets - 1))  # only the input gets a gradient
                g = xi.grad
                finite &= bool(torch.isfinite(g).all())
                acc[k] += (g * wi).sum(0)
        except RuntimeError as e:
            if _cuda_oom(e) and batch > 1:
                torch.cuda.empty_cache()
                batch = max(1, batch // 2)
                continue
            raise
        i += xi.shape[0]
        bar.update(xi.shape[0])
    bar.close()
    with torch.no_grad():
        fx, fb = fn(x[None])[0], fn(baseline[None])[0]
    attr = (x - baseline)[None] * acc
    return attr.detach(), fx.detach(), fb.detach(), finite


def ig_with_check(fn, x, baseline, steps=64, batch=4, n_targets=3, tol=0.05, refine=True, max_steps=256, separate_forward=False, grade_power=3.0, progress=None):
    """IG + completeness check: sum of the attributions = f(x) - f(baseline) within `tol` (relative to |f(x) - f(baseline)|).
    First attempt = the pre-registered uniform trapezoidal rule with `steps` intervals. If a target misses the tolerance and refine=True, the quadrature is
    refined (still the trapezoidal rule): the same number of intervals on a graded grid alpha_k = (k/n)^grade_power (dense near the baseline, where the
    flow networks change most as the image fades in), then n doubled up to `max_steps`; the ladder stops as soon as every target is within tolerance.
    Per target the first attempt that satisfies the tolerance is kept (else the attempt with the smallest error); `steps_used` / `grid` (arrays over targets)
    document it, `rel_err_first` is the error of the first, pre-registered attempt."""
    attempts = [(steps, 1.0)]
    if refine:
        n = steps
        attempts.append((n, grade_power))
        while n * 2 <= max_steps:
            n *= 2
            attempts.append((n, grade_power))
    runs, pts = [], 0
    for n, pw in attempts:
        attr, fx, fb, finite = integrated_gradients(fn, x, baseline, n, batch, n_targets, separate_forward, pw, None if progress is None else f"{progress} n={n}")
        pts += n + 1 + 2  # evaluation points (+ f(x), f(baseline))
        tot = attr.reshape(n_targets, -1).sum(1)
        rel = ((tot - (fx - fb)).abs() / (fx - fb).abs().clamp_min(1e-8)).cpu().numpy()
        runs.append({"attr": attr, "fx": fx.cpu().numpy(), "fb": fb.cpu().numpy(), "sum": tot.cpu().numpy(), "rel": rel, "n": n,
                     "grid": "uniform" if pw == 1.0 else f"graded(p={pw:g})", "finite": finite})
        if bool((rel <= tol).all()):
            break
    pick = []
    for k in range(n_targets):
        ok = [i for i, r in enumerate(runs) if r["rel"][k] <= tol]
        pick.append(ok[0] if ok else int(np.argmin([r["rel"][k] for r in runs])))
    attr = torch.stack([runs[pick[k]]["attr"][k] for k in range(n_targets)])
    return {"attr": attr, "fx": runs[0]["fx"], "fb": runs[0]["fb"], "sum": np.array([runs[pick[k]]["sum"][k] for k in range(n_targets)]),
            "rel_err": np.array([runs[pick[k]]["rel"][k] for k in range(n_targets)]), "rel_err_first": runs[0]["rel"],
            "steps_used": np.array([runs[pick[k]]["n"] for k in range(n_targets)]), "grid": [runs[pick[k]]["grid"] for k in range(n_targets)],
            "finite": all(r["finite"] for r in runs), "n_points": pts}


# ----------------------------------------------------------------------------- X2 occlusion
def occlusion_positions(H=128, W=128, patch=8, stride=4):
    ys = list(range(0, H - patch + 1, stride))
    xs = list(range(0, W - patch + 1, stride))
    if ys[-1] != H - patch:
        ys.append(H - patch)
    if xs[-1] != W - patch:
        xs.append(W - patch)
    return [(i, j) for i in ys for j in xs]


@torch.no_grad()
def occlusion_map(fn, x, patch=8, stride=4, sigma=SIGMA_BLUR, batch=32, n_targets=3, timings=None, tname="occ_pass", progress=None):
    """x (2,H,W) = (ED, ES) slices. Replace the pixels of BOTH frames in a patch by their Gaussian-blurred version; map value = t(original) - t(occluded),
    averaged over the overlapping patches. fn: (B,2,H,W) -> (B,K). Returns (K,H,W) numpy, t(original) (K,)."""
    _, H, W = x.shape
    blurred = gblur(x, sigma)
    pos = occlusion_positions(H, W, patch, stride)
    t0 = fn(x[None])[0]
    acc = torch.zeros(n_targets, H, W, device=x.device)
    cnt = torch.zeros(H, W, device=x.device)
    for s in tqdm(range(0, len(pos), batch), desc=progress, leave=False, disable=progress is None):
        chunk = pos[s:s + batch]
        xs = x[None].repeat(len(chunk), 1, 1, 1)
        for b, (i, j) in enumerate(chunk):
            xs[b, :, i:i + patch, j:j + patch] = blurred[:, i:i + patch, j:j + patch]
        tic = time.perf_counter()
        t = fn(xs)
        if x.device.type == "cuda":
            torch.cuda.synchronize()
        if timings is not None:
            timings.add(tname, time.perf_counter() - tic, len(chunk))
        d = t0[None] - t  # (B,K)
        for b, (i, j) in enumerate(chunk):
            acc[:, i:i + patch, j:j + patch] += d[b][:, None, None]
            cnt[i:i + patch, j:j + patch] += 1
    return (acc / cnt.clamp_min(1)).cpu().numpy(), t0.cpu().numpy()


@torch.no_grad()
def slice_influence(fn_vol_np, ed, es, z, targets, device, sigma=SIGMA_BLUR):
    """For every slice z' replace slice z' of BOTH volumes by its blurred version; record t(original) - t(modified) on slice z.
    fn_vol_np(ed, es) -> flow (3,Z,H,W) numpy. Returns (Z,K) numpy and t(original) (K,)."""
    def t_of(e1, e2):
        u = torch.from_numpy(np.ascontiguousarray(fn_vol_np(e1, e2)[:2, z]))[None].to(device)
        return targets(u)[0].cpu().numpy()
    t0 = t_of(ed, es)
    Z = ed.shape[0]
    bl1 = gblur(torch.from_numpy(ed)).numpy()
    bl2 = gblur(torch.from_numpy(es)).numpy()
    out = np.zeros((Z, len(t0)), np.float32)
    for zz in range(Z):
        e1, e2 = ed.copy(), es.copy()
        e1[zz], e2[zz] = bl1[zz], bl2[zz]
        out[zz] = t0 - t_of(e1, e2)
    return out, t0


# ----------------------------------------------------------------------------- X3 correlation lookup
@torch.no_grad()
def correlation_lookup(srnet, ed_slice, es_slice, queries):
    """Finest-level all-pairs correlation (fmap1 query x fmap2 everywhere) recorded from the UNMODIFIED vendored forward.
    queries: {target: (x, y)} on the 128-grid ED slice. Returns per target: softmax map (h2,w2) + 128-grid upsampled map + numbers."""
    ed = torch.from_numpy(ed_slice.astype(np.float32))[None, None].to(srnet.device)
    es = torch.from_numpy(es_slice.astype(np.float32))[None, None].to(srnet.device)
    s = srnet.scale
    with record_corr() as rec:
        out = srnet.model(srnet._rgb(ed), srnet._rgb(es), iters=srnet.iters, test_mode=True)
    cb = rec.blocks[0]
    c0 = cb.corr_pyramid[0]  # (N*h1*w1, 1, h2, w2): level 0 = the finest level (feature stride 8 in network pixels)
    h2, w2 = c0.shape[-2:]
    w1 = cb.fmap1.shape[-1]
    h1 = cb.fmap1.shape[-2]
    u = srnet.to128(out["flow"][-1])[0].cpu().numpy()  # (2,H,W) final flow
    res = {}
    cell = lambda f: (f + 0.5) * 8.0 / s - 0.5  # feature index -> 128-grid pixel coordinate  # noqa: E731
    gx = np.array([cell(j) for j in range(w2)])
    gy = np.array([cell(i) for i in range(h2)])
    for name, (qx, qy) in queries.items():
        fx = int(np.clip(round(((qx + 0.5) * s) / 8.0 - 0.5), 0, w1 - 1))
        fy = int(np.clip(round(((qy + 0.5) * s) / 8.0 - 0.5), 0, h1 - 1))
        row = c0[fy * w1 + fx, 0].float()  # (h2,w2) raw correlation of the query feature with every ES feature
        p = torch.softmax(row.reshape(-1), 0).reshape(h2, w2)
        pn = p.cpu().numpy().astype(np.float64)
        ent = float(-(pn * np.log(pn + 1e-30)).sum())
        iy, ix = np.unravel_index(int(np.argmax(pn)), pn.shape)
        peak = (float(gx[ix]), float(gy[iy]))
        soft = (float((pn.sum(0) * gx).sum()), float((pn.sum(1) * gy).sum()))
        match = (qx + float(u[0, qy, qx]), qy + float(u[1, qy, qx]))
        up = F.interpolate(p[None, None], size=ed.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        rn = row.cpu().numpy().astype(np.float64)
        # the raw correlations of these models span only ~[-1, 1], so the T=1 softmax is nearly flat: add temperature-free numbers
        z = (rn - rn.mean()) / (rn.std() + 1e-12)
        pz = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
        ent_z = float(-(pz * np.log(pz + 1e-30)).sum())
        # best correlation inside the window the update block actually looks at (radius args.radius feature cells around the current estimate)
        R = int(getattr(srnet.model.args, "radius", 4))
        mfx = int(np.clip(round(((match[0] + 0.5) * s) / 8.0 - 0.5), 0, w2 - 1))
        mfy = int(np.clip(round(((match[1] + 0.5) * s) / 8.0 - 0.5), 0, h2 - 1))
        y0, y1, x0, x1 = max(mfy - R, 0), min(mfy + R + 1, h2), max(mfx - R, 0), min(mfx + R + 1, w2)
        sub = rn[y0:y1, x0:x1]
        ly, lx = np.unravel_index(int(np.argmax(sub)), sub.shape)
        lpeak = (float(gx[x0 + lx]), float(gy[y0 + ly]))
        res[name] = {"softmax": pn.astype(np.float32), "softmax128": up.astype(np.float32), "raw": rn.astype(np.float32),
                     "query": (qx, qy), "feature_cell": (fx, fy), "entropy": ent, "entropy_norm": ent / math.log(pn.size),
                     "entropy_z": ent_z, "entropy_z_norm": ent_z / math.log(pn.size), "peak_zscore": float((rn.max() - rn.mean()) / (rn.std() + 1e-12)),
                     "peak": peak, "soft_peak": soft, "local_peak": lpeak, "match": match,
                     "dist_peak_match": math.hypot(peak[0] - match[0], peak[1] - match[1]),
                     "dist_softpeak_match": math.hypot(soft[0] - match[0], soft[1] - match[1]),
                     "dist_localpeak_match": math.hypot(lpeak[0] - match[0], lpeak[1] - match[1])}
    return res


# ----------------------------------------------------------------------------- helpers shared by the run script
def det_f_2d(u):
    """u (2,H,W) numpy -> det(I + grad u) (H,W), central differences (same stencil as the evaluation's folding statistic)."""
    from sa.warp import jacobian_det_2d
    return jacobian_det_2d(np.asarray(u, np.float64)[None])[0].astype(np.float32)


def photometric_residual(ed_slice, es_slice, u):
    """|ED - warped ES| on one slice; u (2,H,W) numpy."""
    from sa.warp import warp2d
    w = warp2d(torch.from_numpy(es_slice.astype(np.float32))[None, None], torch.from_numpy(np.asarray(u, np.float32))[None])[0, 0].numpy()
    return np.abs(ed_slice - w)
