"""Dice, HD95, slice-position breakdown."""
import numpy as np
from scipy import ndimage

from . import LABELS, SPACING_XY, SPACING_Z

SPACING_ZHW = (SPACING_Z, SPACING_XY, SPACING_XY)


def dice(a, b):
    a = a.astype(bool)
    b = b.astype(bool)
    s = a.sum() + b.sum()
    if s == 0:
        return np.nan
    return float(2.0 * np.logical_and(a, b).sum() / s)


def dice_all(pred, gt):
    """3D Dice per structure, mean of the three, and foreground (union of labels > 0)."""
    out = {}
    for lab, name in LABELS.items():
        out[f"dice_{name}"] = dice(pred == lab, gt == lab)
    out["dice_mean"] = float(np.nanmean([out[f"dice_{n}"] for n in LABELS.values()]))
    out["dice_fg"] = dice(pred > 0, gt > 0)
    return out


def _surface(m):
    return m & ~ndimage.binary_erosion(m, structure=np.ones((3, 3, 3)), border_value=0)


def hd95(a, b, spacing=SPACING_ZHW):
    """Symmetric 95th-percentile Hausdorff distance (mm), medpy definition."""
    a = a.astype(bool)
    b = b.astype(bool)
    if not a.any() or not b.any():
        return np.nan
    sa, sb = _surface(a), _surface(b)
    dt_b = ndimage.distance_transform_edt(~sb, sampling=spacing)
    dt_a = ndimage.distance_transform_edt(~sa, sampling=spacing)
    d_ab = dt_b[sa]
    d_ba = dt_a[sb]
    return float(max(np.percentile(d_ab, 95), np.percentile(d_ba, 95)))


def hd95_all(pred, gt):
    return {f"hd95_{name}": hd95(pred == lab, gt == lab) for lab, name in LABELS.items()}


def slice_positions(ed_mask):
    """Split the slices containing the ED heart mask into thirds: base / mid / apex.

    ACDC slice order is not guaranteed base->apex, so orientation is decided from the data:
    the end whose third has the larger mean LV+Myo area is the base.
    Returns dict name -> array of z indices.
    """
    zs = np.where((ed_mask > 0).reshape(ed_mask.shape[0], -1).any(1))[0]
    if len(zs) == 0:
        return {"base": zs, "mid": zs, "apex": zs}
    parts = np.array_split(zs, 3)
    area = lambda idx: float(np.isin(ed_mask[idx], (2, 3)).sum()) / max(len(idx), 1)
    first, mid, last = parts
    if area(first) >= area(last):
        return {"base": first, "mid": mid, "apex": last}
    return {"base": last, "mid": mid, "apex": first}


def dice_by_position(pred, gt, positions):
    out = {}
    for pos, idx in positions.items():
        if len(idx) == 0:
            out[f"dice_mean_{pos}"] = np.nan
            out[f"dice_fg_{pos}"] = np.nan
            continue
        d = dice_all(pred[idx], gt[idx])
        out[f"dice_mean_{pos}"] = d["dice_mean"]
        out[f"dice_fg_{pos}"] = d["dice_fg"]
    return out
