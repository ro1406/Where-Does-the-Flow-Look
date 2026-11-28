"""Whole-cycle volume curves (clinical validation 1).

For every cine frame t: register frame t to ED (fixed = frame t, moving = ED, i.e. predictor(frame_t, ED)), pull the
expert ED masks onto frame t's grid with the SAME warp as the scoring (sa.warp.warp_mask_np) and count LV / RV / Myo
voxels x voxel volume (1.5 x 1.5 x 3.15 mm = 0.0070875 mL). Test patients only, inference only.
The baselines were trained on ED/ES pairs only, so intermediate frames are outside their training distribution.
"""
import csv
import time
from pathlib import Path

import numpy as np

from . import SPACING_XY, SPACING_Z
from .methods import sync
from .warp import warp_mask_np

VOXEL_ML = SPACING_XY * SPACING_XY * SPACING_Z / 1000.0
CURVE_COLS = ["patient", "group", "t", "is_ed", "is_es", "LV_ml", "RV_ml", "Myo_ml", "runtime_s"]


def volumes_ml(mask):
    return {"LV": float((mask == 3).sum()) * VOXEL_ML, "RV": float((mask == 1).sum()) * VOXEL_ML,
            "Myo": float((mask == 2).sum()) * VOXEL_ML}


def pick_frames(T, ed, es, max_frames=None):
    """All frames, or (smoke) at most `max_frames` of them always including ED and ES."""
    allf = list(range(T))
    if not max_frames or max_frames >= T:
        return allf
    keep = {ed, es}
    for t in allf:
        if len(keep) >= max_frames:
            break
        keep.add(t)
    return sorted(keep)


def volume_curve(cache, pid, predictor, max_frames=None, device="cpu", timings=None, name=None):
    """-> list of row dicts (one per frame)."""
    d = cache.load(pid)
    cine = np.asarray(cache.load_cine(pid, mmap=False), np.float32)  # (T,Z,H,W)
    ed, es = d["ED"] - 1, d["ES"] - 1
    rows = []
    for t in pick_frames(cine.shape[0], ed, es, max_frames):
        sync(device)
        t0 = time.perf_counter()
        flow = predictor(cine[t], d["ed_img"])  # fixed = frame t, moving = ED: u maps frame-t pixels into ED
        sync(device)
        dt = time.perf_counter() - t0
        v = volumes_ml(warp_mask_np(d["ed_gt"], flow))
        if timings is not None:
            timings.add(f"curve_frame:{name or predictor.name}", dt)
        rows.append({"patient": pid, "group": d["Group"], "t": t, "is_ed": int(t == ed), "is_es": int(t == es),
                     "LV_ml": v["LV"], "RV_ml": v["RV"], "Myo_ml": v["Myo"], "runtime_s": dt})
    return rows


def write_curve(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CURVE_COLS + [c for c in (rows[0] if rows else {}) if c not in CURVE_COLS])
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    tmp.replace(path)


def read_curve(path):
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("t", "is_ed", "is_es"):
                r[k] = int(float(r[k]))
            for k in ("LV_ml", "RV_ml", "Myo_ml", "runtime_s"):
                r[k] = float(r[k])
            out.append(r)
    return out
