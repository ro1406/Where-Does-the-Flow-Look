"""SEA-RAFT extensions (additions to sa.searaft / sa.methods, which are unchanged): 2.5D input, inference-iteration
override and unsupervised test-time optimisation (TTO).

Input modes (per slice z, both images of the pair):
  gray3 : the slice replicated into the 3 RGB channels (the pilot)
  2.5d  : channels = slices z-1, z, z+1 of the same frame, edge slices replicated
TTO: for each (ED, ES) volume pair the weights are copied, Adam runs `steps` steps on that pair ONLY (all its slices,
accumulated over micro-batches) with photometric + edge-aware smoothness + variant-B anti-folding (no masks), the flow is
predicted with the adapted weights and the weights are restored.
"""
import copy
import time

import numpy as np
import torch

from .common import Timings
from .methods import sync
from .phys_losses import sequence_loss_phys
from .searaft import forward_flows, freeze_bn, resize
from .warp import flow2d_to_3d


def stack_slices(vol, mode):
    """vol (Z,H,W) -> (Z,C,H,W) float32; C = 1 (gray3: replicated to 3 channels by the model wrapper) or 3 (2.5d)."""
    v = np.ascontiguousarray(vol, np.float32)
    if mode == "gray3":
        return v[:, None]
    if mode != "2.5d":
        raise ValueError(mode)
    p = np.concatenate([v[:1], v, v[-1:]], 0)
    return np.stack([p[:-2], p[1:-1], p[2:]], 1)


def center(x):
    """(N,C,H,W) -> (N,1,H,W): the slice itself (channel 1 of a 2.5D stack, the only channel of gray3)."""
    return x[:, 1:2] if x.shape[1] == 3 else x


@torch.no_grad()
def predict_ext(model, img1, img2, scale=1, iters=None, device="cpu", amp=False, batch_size=16, mode="gray3"):
    """img1, img2 (Z,H,W) in [0,1] -> flow (Z,2,H,W) from img1 to img2 (same resizing as sa.searaft.predict_slices)."""
    import torch.nn.functional as F
    Z, H, W = img1.shape
    a_all, b_all = stack_slices(img1, mode), stack_slices(img2, mode)
    out = np.zeros((Z, 2, H, W), np.float32)
    use_amp = amp and str(device).startswith("cuda")
    for i in range(0, Z, batch_size):
        a = resize(torch.from_numpy(a_all[i:i + batch_size]).to(device), scale)
        b = resize(torch.from_numpy(b_all[i:i + batch_size]).to(device), scale)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            f = forward_flows(model, a, b, iters)[-1]
        f = f.float()
        if scale != 1:
            f = F.interpolate(f, size=(H, W), mode="bilinear", align_corners=False) / scale
        out[i:i + batch_size] = f.cpu().numpy()
    return out


def tto_adapt(model, img1, img2, mode, scale, steps, lr, lam, lambda_smooth=0.05, device="cpu", amp=False,
              micro_bs=4, gamma=0.85, timings=None, w_charb=0.85, w_ssim=0.15):
    """Adapt `model` IN PLACE to one volume pair; returns the original state dict (the caller restores it)."""
    orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
    a_all, b_all = stack_slices(img1, mode), stack_slices(img2, mode)
    Z = a_all.shape[0]
    a_t, b_t = torch.from_numpy(a_all).to(device), torch.from_numpy(b_all).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    use_amp = amp and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for _ in range(steps):
        model.train()
        freeze_bn(model)
        sync(device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for i in range(0, Z, micro_bs):
            x1 = resize(a_t[i:i + micro_bs], scale)
            x2 = resize(b_t[i:i + micro_bs], scale)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                flows = forward_flows(model, x1, x2)
            loss, _ = sequence_loss_phys(flows, center(x1), center(x2), scale, gamma, w_charb, w_ssim, lambda_smooth,
                                         variant="B", lam=lam, region=torch.zeros(len(x1), 1, *a_all.shape[-2:], device=device))
            scaler.scale(loss * (len(x1) / Z)).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sync(device)
        if timings is not None:
            timings.add("tto_step", time.perf_counter() - t0)
    return orig


class SeaRaftExt:
    """Predictor (ED, ES) -> 3D flow (3,Z,H,W) with input mode, iteration override and optional TTO."""
    is3d = False

    def __init__(self, model, scale=3, iters=None, mode="gray3", device="cpu", amp=False, batch_size=8, name="searaft_ext",
                 tto=None, lam=1.0, lambda_smooth=0.05, micro_bs=4, timings=None):
        self.model, self.scale, self.iters, self.mode = model, scale, iters, mode
        self.device, self.amp, self.bs, self.name = device, amp, batch_size, name
        self.tto, self.lam, self.lambda_smooth, self.micro_bs = tto, lam, lambda_smooth, micro_bs
        self.timings = timings if timings is not None else Timings()

    def __call__(self, ed, es):
        orig = None
        try:
            if self.tto and self.tto.get("enabled", True) and self.tto["steps"] > 0:
                orig = tto_adapt(self.model, ed, es, self.mode, self.scale, int(self.tto["steps"]), float(self.tto["lr"]),
                                 self.lam, self.lambda_smooth, self.device, self.amp, self.micro_bs, timings=self.timings)
            self.model.eval()
            t0 = time.perf_counter()
            f = predict_ext(self.model, ed, es, self.scale, self.iters, self.device, self.amp, self.bs, self.mode)
            sync(self.device)
            self.timings.add("tto_predict" if orig is not None else "ext_predict", time.perf_counter() - t0)
        finally:
            if orig is not None:  # reset the weights for every pair
                self.model.load_state_dict(orig)
                self.model.eval()
        return flow2d_to_3d(f)


def load_model(base_name, ckpt_path, device):
    """Pretrained SEA-RAFT + (optionally) fine-tuned weights."""
    from .searaft import build_model
    m = build_model(base_name, device=device)
    if ckpt_path:
        m.load_state_dict(torch.load(ckpt_path, map_location=device))
    return m.eval()


def clone_model(model):
    return copy.deepcopy(model)
