"""Motion predictors. Each returns a 3D flow (3,Z,H,W) (dx,dy,dz) mapping ED -> ES:
warped_ES(x) = ES(x + u(x)). 2D methods run slice by slice with dz = 0."""
import cv2
import numpy as np
import torch

from .searaft import predict_slices
from .warp import flow2d_to_3d

cv2.setNumThreads(1)


class Identity:
    name = "identity"
    is3d = False

    def __call__(self, ed, es):
        return np.zeros((3,) + ed.shape, np.float32)


class Farneback:
    name = "farneback"
    is3d = False

    def __init__(self, winsize=15, poly_n=5, levels=3, iterations=5, pyr_scale=0.5):
        self.p = dict(winsize=winsize, poly_n=poly_n, levels=levels, iterations=iterations,
                      pyr_scale=pyr_scale, poly_sigma=1.1 if poly_n <= 5 else 1.5)

    def __call__(self, ed, es):
        Z = ed.shape[0]
        out = np.zeros((Z, 2) + ed.shape[1:], np.float32)
        a8 = np.clip(ed * 255, 0, 255).astype(np.uint8)
        b8 = np.clip(es * 255, 0, 255).astype(np.uint8)
        p = self.p
        for z in range(Z):
            # prev = ED, next = ES: ED(y,x) ~ ES(y + f[...,1], x + f[...,0])  -> our u directly
            f = cv2.calcOpticalFlowFarneback(a8[z], b8[z], None, p["pyr_scale"], p["levels"],
                                             p["winsize"], p["iterations"], p["poly_n"],
                                             p["poly_sigma"], 0)
            out[z] = f.transpose(2, 0, 1)
        return flow2d_to_3d(out)


class SeaRaft:
    is3d = False

    def __init__(self, model, scale=1, iters=None, device="cpu", amp=False, batch_size=16,
                 reverse=False, name="searaft_zs"):
        self.model, self.scale, self.iters = model, scale, iters
        self.device, self.amp, self.bs, self.reverse = device, amp, batch_size, reverse
        self.name = name

    def __call__(self, ed, es):
        if self.reverse:  # C2 control: ES->ED flow used exactly the same (wrong) way
            f = predict_slices(self.model, es, ed, self.scale, self.iters, self.device, self.amp, self.bs)
        else:
            f = predict_slices(self.model, ed, es, self.scale, self.iters, self.device, self.amp, self.bs)
        return flow2d_to_3d(f)


class VoxelMorphPredictor:
    name = "voxelmorph"
    is3d = True

    def __init__(self, model, device="cpu", amp=False):
        self.model, self.device, self.amp = model, device, amp

    @torch.no_grad()
    def __call__(self, ed, es):
        self.model.eval()
        f = torch.from_numpy(np.ascontiguousarray(ed, np.float32))[None, None].to(self.device)
        m = torch.from_numpy(np.ascontiguousarray(es, np.float32))[None, None].to(self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp and str(self.device).startswith("cuda")):
            u = self.model(f, m)
        return u[0].float().cpu().numpy()


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
