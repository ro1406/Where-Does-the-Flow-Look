"""Physics-inspired regularisers for the SEA-RAFT fine-tune (added ON TOP of sa.losses.sequence_loss, which is unchanged).

  variant A (soft incompressibility, region-restricted, WEAKLY SUPERVISED):
      L_A = mean over the expert-myocardium pixels of image1 of |log(max(J, 1e-3))|, 0 for pairs without a mask
  variant B (anti-folding, unsupervised, everywhere):
      L_B = mean over ALL pixels of relu(eps - J),  eps = 0.1
with J = det(I + grad u) in-plane (central finite differences, pixel units, isotropic in-plane spacing).

Both are applied inside the iteration loop with the same weights gamma^(n-1-i) as the photometric loss. J is computed on
the flow AS EVALUATED: the network flow (slices upsampled by `scale`) is resized to the original grid and divided by
`scale`, exactly as in sa.searaft.predict_slices, so the penalty acts on the quantity the folding metric measures and
the myocardium mask (original grid) needs no resampling. (The pilot's sa.losses.incompressibility divides the upsampled
flow by `scale` without resizing, which underestimates grad u by that factor; it is left untouched and unused here.)
"""
import torch
import torch.nn.functional as F

from .losses import masked_mean, photometric, smoothness_edge_aware
from .warp import jacobian_det_2d_torch

VARIANTS = ("none", "A", "B")
EPS_B = 0.1
EPS_A = 1e-3


def to_eval_grid(flow, scale, hw):
    """Network-resolution flow (N,2,sH,sW) -> original grid (N,2,H,W) in original pixels (as at inference)."""
    if scale == 1 and tuple(flow.shape[-2:]) == tuple(hw):
        return flow
    return F.interpolate(flow, size=tuple(hw), mode="bilinear", align_corners=False) / scale


def jac_det(flow):
    """(N,2,H,W) pixels -> (N,H,W) det(I + grad u); torch.gradient = central differences inside, one-sided at the border
    (the same stencil as np.gradient used by the folding metric)."""
    return jacobian_det_2d_torch(flow)


def loss_A(det, region):
    """det (N,H,W), region (N,1,H,W) {0,1}: mean |log max(J,1e-3)| over the region (0 if the batch has no mask)."""
    if region.sum() <= 0:
        return det.sum() * 0.0
    return masked_mean(torch.log(det.clamp_min(EPS_A)).abs(), region[:, 0])


def loss_B(det, eps=EPS_B):
    return F.relu(eps - det).mean()


def term(variant, flow_eval, region, eps=EPS_B):
    det = jac_det(flow_eval)
    if variant == "A":
        return loss_A(det, region)
    if variant == "B":
        return loss_B(det, eps)
    return det.sum() * 0.0


def sequence_loss_phys(flows, img1, img2, scale=1.0, gamma=0.85, w_charb=0.85, w_ssim=0.15, lambda_smooth=0.05,
                       alpha=10.0, variant="none", lam=0.0, region=None, eps_b=EPS_B, track=False):
    """Same as sa.losses.sequence_loss (photometric + edge-aware smoothness, gamma^(n-1-i) weights) plus lam * L_variant.

    img1/img2 are the upsampled network inputs (as in the pilot); `region` is the myocardium mask of image1 on the
    ORIGINAL grid (N,1,H,W), used by variant A only.
    Returns (total, parts) with parts = final-iteration photo/smooth/term plus the iteration-weighted sums used to
    calibrate lambda (wphoto, wterm)."""
    n = len(flows)
    hw = tuple(region.shape[-2:]) if region is not None else (round(flows[0].shape[-2] / scale), round(flows[0].shape[-1] / scale))
    total = 0.0
    wphoto = wterm = 0.0
    parts = {}
    for i, f in enumerate(flows):
        f = f.float()
        w = gamma ** (n - 1 - i)
        lp = photometric(img1, img2, f, w_charb, w_ssim)
        ls = smoothness_edge_aware(f / scale, img1, alpha)
        lt = torch.zeros((), device=f.device)
        if variant != "none":
            lt = term(variant, to_eval_grid(f, scale, hw), region, eps_b)
        total = total + w * (lp + lambda_smooth * ls + lam * lt)
        if track:  # calibration only (extra host syncs)
            wphoto += w * float(lp.detach())
            wterm += w * float(lt.detach())
        if i == n - 1:
            parts = {"photo": lp.item(), "smooth": ls.item(), "term": lt.item()}
    parts.update(wphoto=wphoto, wterm=wterm)
    return total, parts


def frac_with_region(region):
    """Fraction of the pairs in the batch that carry a non-empty region (variant A)."""
    return float((region.flatten(1).sum(1) > 0).float().mean())


def shift_grid(base_grid, ratio_mid, lo=0.01, hi=1.0):
    """Shift a lambda grid by powers of ten until the MIDDLE value's ratio lam*L_term/L_photo lies in [lo, hi].
    The ratio is proportional to lambda, so the number of decades follows from the measured ratio of the middle value."""
    import math
    if not (ratio_mid > 0) or not math.isfinite(ratio_mid):
        return list(base_grid), 0
    k = 0
    r = ratio_mid
    while r < lo and k < 12:
        r *= 10
        k += 1
    while r > hi and k > -12:
        r /= 10
        k -= 1
    if k == 0:
        return list(base_grid), 0
    return [float(f"{g * 10 ** k:.12g}") for g in base_grid], k
