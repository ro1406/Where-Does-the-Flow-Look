"""Unsupervised losses for SEA-RAFT fine-tuning (2D) and VoxelMorph (3D)."""
import torch
import torch.nn.functional as F

from .warp import inbounds_mask_2d, jacobian_det_2d_torch, warp2d, warp3d


def charbonnier(x, eps=1e-3):
    return torch.sqrt(x * x + eps * eps)


def ssim_map(x, y, C1=0.01 ** 2, C2=0.03 ** 2):
    """3x3 SSIM (as in Monodepth/UnFlow); inputs (N,1,H,W) in [0,1]."""
    mu_x = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
    mu_y = F.avg_pool2d(y, 3, 1, 1, count_include_pad=False)
    sx = F.avg_pool2d(x * x, 3, 1, 1, count_include_pad=False) - mu_x ** 2
    sy = F.avg_pool2d(y * y, 3, 1, 1, count_include_pad=False) - mu_y ** 2
    sxy = F.avg_pool2d(x * y, 3, 1, 1, count_include_pad=False) - mu_x * mu_y
    n = (2 * mu_x * mu_y + C1) * (2 * sxy + C2)
    d = (mu_x ** 2 + mu_y ** 2 + C1) * (sx + sy + C2)
    return torch.clamp(n / d, -1, 1)


def masked_mean(x, m):
    return (x * m).sum() / m.sum().clamp_min(1.0)


def photometric(img1, img2, flow, w_charb=0.85, w_ssim=0.15):
    """Reprojection loss: warp image2 into image1's frame; out-of-bounds pixels excluded."""
    warped = warp2d(img2, flow, padding_mode="border")
    valid = inbounds_mask_2d(flow).detach()
    l = w_charb * charbonnier(warped - img1) + w_ssim * (1 - ssim_map(warped, img1)) / 2
    return masked_mean(l, valid)


def smoothness_edge_aware(flow, img, alpha=10.0):
    """First-order edge-aware smoothness."""
    fdx = (flow[..., :, 1:] - flow[..., :, :-1]).abs()
    fdy = (flow[..., 1:, :] - flow[..., :-1, :]).abs()
    wx = torch.exp(-alpha * (img[..., :, 1:] - img[..., :, :-1]).abs())
    wy = torch.exp(-alpha * (img[..., 1:, :] - img[..., :-1, :]).abs())
    return (fdx * wx).mean() + (fdy * wy).mean()


def incompressibility(flow, region, eps=1e-3):
    """mean(|log max(det J, eps)|) over `region` (N,1,H,W) {0,1}."""
    det = jacobian_det_2d_torch(flow)[:, None]
    return masked_mean(torch.log(det.clamp_min(eps)).abs(), region)


def sequence_loss(flows, img1, img2, scale=1.0, gamma=0.85, w_charb=0.85, w_ssim=0.15,
                  lambda_smooth=0.05, alpha=10.0, lambda_inc=0.0, inc_region=None):
    """Weighted over SEA-RAFT's iterative predictions with RAFT-style decay gamma^(n-1-i).

    Flows are at network resolution (slices upsampled by `scale`); smoothness/incompressibility
    use the flow in original-pixel units (divided by scale) so lambdas do not depend on scale.
    """
    n = len(flows)
    total = 0.0
    parts = {"photo": 0.0, "smooth": 0.0, "inc": 0.0}
    for i, f in enumerate(flows):
        f = f.float()
        w = gamma ** (n - 1 - i)
        lp = photometric(img1, img2, f, w_charb, w_ssim)
        ls = smoothness_edge_aware(f / scale, img1, alpha)
        li = torch.zeros((), device=f.device)
        if lambda_inc > 0 and inc_region is not None and inc_region.sum() > 0:
            li = incompressibility(f / scale, inc_region)
        total = total + w * (lp + lambda_smooth * ls + lambda_inc * li)
        if i == n - 1:
            parts = {"photo": lp.item(), "smooth": ls.item(), "inc": li.item()}
    return total, parts


# ----------------------------------------------------------------------------- 3D (VoxelMorph)

def grad3d_l2(flow):
    dz = flow[:, :, 1:] - flow[:, :, :-1]
    dy = flow[:, :, :, 1:] - flow[:, :, :, :-1]
    dx = flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1]
    return (dz.pow(2).mean() + dy.pow(2).mean() + dx.pow(2).mean()) / 3.0


def vxm_loss(fixed, moving, flow, lam, sim="mse"):
    warped = warp3d(moving, flow)
    if sim == "mse":
        s = F.mse_loss(warped, fixed)
    else:
        s = -ncc3d(warped, fixed)
    g = grad3d_l2(flow)
    return s + lam * g, s.item(), g.item()


def ncc3d(a, b, win=9, eps=1e-5):
    k = torch.ones(1, 1, win, win, win, device=a.device, dtype=a.dtype)
    pad = win // 2
    n = win ** 3
    sa, sb = F.conv3d(a, k, padding=pad), F.conv3d(b, k, padding=pad)
    saa, sbb, sab = F.conv3d(a * a, k, padding=pad), F.conv3d(b * b, k, padding=pad), F.conv3d(a * b, k, padding=pad)
    cross = sab - sa * sb / n
    va = saa - sa * sa / n
    vb = sbb - sb * sb / n
    return (cross * cross / (va * vb + eps)).mean()
