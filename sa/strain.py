"""Lagrangian in-plane strain from the ED -> ES flow on the ED grid (clinical validation 2).

u maps an ED pixel x to its position x + u(x) in ES, so F = I + grad u (derivatives w.r.t. ED coordinates), Green-Lagrange
E = 1/2 (F^T F - I). Per slice: radial unit vector r = (p - c)/|p - c| from the centroid c of the expert ED LV blood pool
(label 3) to the pixel p, circumferential c_hat = r rotated by 90 degrees; E_rr = r^T E r, E_cc = c^T E c, averaged over the
expert ED myocardium (label 2) of the slice, then over slices. Coordinates are (x = column, y = row), the flow channels are
(dx, dy, dz) and only the in-plane part is used (2D strain; in-plane spacing is isotropic, so F is dimensionless in pixels).
Expected in healthy hearts at ES: GCS < 0 (shortening), GRS > 0 (thickening).
"""
import numpy as np

from .metrics import slice_positions

MIN_PIX = 10


def strain_tensor_2d(flow3d_slice):
    """flow (3,H,W) or (2,H,W) -> E (H,W,2,2) in (x,y) coordinates and J (H,W)."""
    f = np.asarray(flow3d_slice, dtype=np.float64)
    ux, uy = f[0], f[1]
    dux_dy, dux_dx = np.gradient(ux)
    duy_dy, duy_dx = np.gradient(uy)
    F = np.empty(ux.shape + (2, 2))
    F[..., 0, 0], F[..., 0, 1] = 1 + dux_dx, dux_dy
    F[..., 1, 0], F[..., 1, 1] = duy_dx, 1 + duy_dy
    C = np.einsum("...ki,...kj->...ij", F, F)
    E = 0.5 * (C - np.eye(2))
    return E, np.linalg.det(F)


def slice_strain(flow_slice, lv_mask, myo_mask):
    """-> (GRS, GCS) of one slice or None if the slice has too little LV / myocardium."""
    if lv_mask.sum() < MIN_PIX or myo_mask.sum() < MIN_PIX:
        return None
    ys, xs = np.nonzero(lv_mask)
    cx, cy = xs.mean(), ys.mean()
    my, mx = np.nonzero(myo_mask)
    rx, ry = mx - cx, my - cy
    nrm = np.hypot(rx, ry)
    keep = nrm > 1e-6
    rx, ry, my, mx, nrm = rx[keep], ry[keep], my[keep], mx[keep], nrm[keep]
    rx, ry = rx / nrm, ry / nrm
    cx_, cy_ = -ry, rx
    E, _ = strain_tensor_2d(flow_slice)
    Em = E[my, mx]  # (n,2,2)
    r = np.stack([rx, ry], -1)
    c = np.stack([cx_, cy_], -1)
    err = np.einsum("ni,nij,nj->n", r, Em, r)
    ecc = np.einsum("ni,nij,nj->n", c, Em, c)
    return float(err.mean()), float(ecc.mean())


def patient_strain(flow3d, ed_gt):
    """Global (all valid slices) and mid-ventricular GRS / GCS at ES for one patient.
    flow3d (3,Z,H,W); ed_gt (Z,H,W) labels. -> dict."""
    per = {}
    for z in range(ed_gt.shape[0]):
        r = slice_strain(flow3d[:, z], ed_gt[z] == 3, ed_gt[z] == 2)
        if r is not None:
            per[z] = r
    out = {"n_slices": len(per), "GRS": np.nan, "GCS": np.nan, "n_mid": 0, "GRS_mid": np.nan, "GCS_mid": np.nan}
    if per:
        a = np.array(list(per.values()))
        out["GRS"], out["GCS"] = float(a[:, 0].mean()), float(a[:, 1].mean())
        mids = [z for z in slice_positions(ed_gt)["mid"] if z in per]
        if mids:
            am = np.array([per[z] for z in mids])
            out["n_mid"], out["GRS_mid"], out["GCS_mid"] = len(mids), float(am[:, 0].mean()), float(am[:, 1].mean())
    return out


def ecc_map(flow_slice):
    """(H,W) circumferential Green-Lagrange strain map of a slice needs a centroid: returns a function of (lv, myo)."""
    raise NotImplementedError


def strain_maps(flow_slice, lv_mask, myo_mask):
    """Per-pixel E_cc / E_rr maps (H,W) inside the myocardium (NaN elsewhere) for the qualitative figure."""
    ecc = np.full(lv_mask.shape, np.nan)
    err = np.full(lv_mask.shape, np.nan)
    if lv_mask.sum() < MIN_PIX or myo_mask.sum() < MIN_PIX:
        return ecc, err
    ys, xs = np.nonzero(lv_mask)
    cx, cy = xs.mean(), ys.mean()
    my, mx = np.nonzero(myo_mask)
    rx, ry = mx - cx, my - cy
    nrm = np.maximum(np.hypot(rx, ry), 1e-6)
    rx, ry = rx / nrm, ry / nrm
    E, _ = strain_tensor_2d(flow_slice)
    Em = E[my, mx]
    r, c = np.stack([rx, ry], -1), np.stack([-ry, rx], -1)
    err[my, mx] = np.einsum("ni,nij,nj->n", r, Em, r)
    ecc[my, mx] = np.einsum("ni,nij,nj->n", c, Em, c)
    return ecc, err
