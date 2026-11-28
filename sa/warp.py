"""Backward warping and Jacobians.

Convention (used everywhere in this project):
  * 2D flow: (..., 2, H, W), channel 0 = dx (along W / columns), channel 1 = dy (along H / rows).
  * 3D flow: (3, Z, H, W), channels (dx, dy, dz), all in voxel units.
  * Backward warp: warped(x) = src(x + u(x)).

For ED/ES scoring the flow u is predicted with image1 = ED, image2 = ES, so u maps each
ED pixel to its location in ES, and warp(ES_mask, u) lives on the ED grid.
"""
import numpy as np
import torch
import torch.nn.functional as F


def _base_grid_2d(H, W, device, dtype):
    ys, xs = torch.meshgrid(torch.arange(H, device=device, dtype=dtype),
                            torch.arange(W, device=device, dtype=dtype), indexing="ij")
    return xs, ys


def warp2d(src, flow, mode="bilinear", padding_mode="border"):
    """src (N,C,H,W), flow (N,2,H,W) in pixels -> src sampled at x + u(x)."""
    N, C, H, W = src.shape
    xs, ys = _base_grid_2d(H, W, src.device, flow.dtype)
    x = xs[None] + flow[:, 0]
    y = ys[None] + flow[:, 1]
    gx = 2.0 * x / max(W - 1, 1) - 1.0
    gy = 2.0 * y / max(H - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(src, grid.to(src.dtype), mode=mode, padding_mode=padding_mode,
                         align_corners=True)


def inbounds_mask_2d(flow):
    """(N,2,H,W) -> (N,1,H,W) float, 1 where x+u(x) lies inside the image."""
    N, _, H, W = flow.shape
    xs, ys = _base_grid_2d(H, W, flow.device, flow.dtype)
    x = xs[None] + flow[:, 0]
    y = ys[None] + flow[:, 1]
    m = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    return m[:, None].to(flow.dtype)


def warp3d(src, flow, mode="bilinear", padding_mode="border"):
    """src (N,C,Z,H,W), flow (N,3,Z,H,W) with (dx,dy,dz) voxels -> trilinear backward warp."""
    N, C, Z, H, W = src.shape
    zs, ys, xs = torch.meshgrid(torch.arange(Z, device=src.device, dtype=flow.dtype),
                                torch.arange(H, device=src.device, dtype=flow.dtype),
                                torch.arange(W, device=src.device, dtype=flow.dtype),
                                indexing="ij")
    x = xs[None] + flow[:, 0]
    y = ys[None] + flow[:, 1]
    z = zs[None] + flow[:, 2]
    grid = torch.stack([2.0 * x / max(W - 1, 1) - 1.0,
                        2.0 * y / max(H - 1, 1) - 1.0,
                        2.0 * z / max(Z - 1, 1) - 1.0], dim=-1)
    return F.grid_sample(src, grid.to(src.dtype), mode=mode, padding_mode=padding_mode,
                         align_corners=True)


def flow2d_to_3d(flow_slices):
    """(Z,2,H,W) per-slice in-plane flow -> (3,Z,H,W) with dz = 0."""
    flow_slices = np.asarray(flow_slices, dtype=np.float32)
    Z, _, H, W = flow_slices.shape
    out = np.zeros((3, Z, H, W), dtype=np.float32)
    out[0] = flow_slices[:, 0]
    out[1] = flow_slices[:, 1]
    return out


def warp_image_np(img, flow3d):
    """img (Z,H,W) float, flow3d (3,Z,H,W) -> warped (Z,H,W). Border padding."""
    s = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None, None]
    f = torch.from_numpy(np.ascontiguousarray(flow3d, dtype=np.float32))[None]
    return warp3d(s, f, padding_mode="border")[0, 0].numpy()


def warp_mask_np(mask, flow3d, n_labels=4):
    """Label map (Z,H,W) -> one-hot -> trilinear grid_sample -> argmax.

    The SAME function scores every method. For 2D methods dz = 0, so trilinear sampling at
    integer z reduces exactly to per-slice bilinear sampling. Out-of-bounds -> background.
    """
    m = torch.from_numpy(np.asarray(mask, dtype=np.int64))
    oh = F.one_hot(m, n_labels).permute(3, 0, 1, 2)[None].float()  # (1,L,Z,H,W)
    f = torch.from_numpy(np.ascontiguousarray(flow3d, dtype=np.float32))[None]
    w = warp3d(oh, f, mode="bilinear", padding_mode="zeros")
    return w[0].argmax(0).numpy().astype(np.uint8)


# ----------------------------------------------------------------------------- Jacobians

def jacobian_det_2d(flow):
    """flow (...,2,H,W) numpy -> det(I + grad u) of shape (...,H,W). Central differences."""
    flow = np.asarray(flow, dtype=np.float64)
    ux, uy = flow[..., 0, :, :], flow[..., 1, :, :]
    dux_dy, dux_dx = np.gradient(ux, axis=(-2, -1))
    duy_dy, duy_dx = np.gradient(uy, axis=(-2, -1))
    return (1 + dux_dx) * (1 + duy_dy) - dux_dy * duy_dx


def jacobian_det_3d(flow3d):
    """flow3d (3,Z,H,W) (dx,dy,dz) -> det(I + grad u) (Z,H,W)."""
    f = np.asarray(flow3d, dtype=np.float64)
    J = np.empty(f.shape[1:] + (3, 3))
    for i in range(3):  # component (x,y,z)
        dz, dy, dx = np.gradient(f[i], axis=(0, 1, 2))
        J[..., i, 0] = dx
        J[..., i, 1] = dy
        J[..., i, 2] = dz
    J += np.eye(3)
    return np.linalg.det(J)


def jacobian_det_2d_torch(flow):
    """flow (N,2,H,W) torch -> det (N,H,W). Same stencil as np.gradient (one-sided at edges)."""
    dy, dx = torch.gradient(flow, dim=(-2, -1))
    return (1 + dx[:, 0]) * (1 + dy[:, 1]) - dy[:, 0] * dx[:, 1]


def folding_stats(det):
    det = np.asarray(det)
    return {"pct_nonpos_jac": float(100.0 * np.mean(det <= 0)), "std_jac": float(np.std(det))}
