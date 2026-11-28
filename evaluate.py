"""Evaluation engine: per-patient Dice / HD95 / folding / runtime / breakdowns.

Used by pilot.py (which picks hyperparameters on val and evaluates test once). Standalone:
  python evaluate.py --cache <cache> --out <out> --split val --methods identity farneback
(SEA-RAFT / VoxelMorph standalone evaluation reads the selections pilot.py saved in <out>.)
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sa.metrics import dice_all, dice_by_position, hd95_all, slice_positions  # noqa: E402
from sa.methods import sync  # noqa: E402
from sa.warp import folding_stats, jacobian_det_2d, jacobian_det_3d, warp_mask_np  # noqa: E402

FOLDING_NOTE = ("Folding: '2d' columns = in-plane 2D Jacobian per slice for every method (same "
                "footing); '3d' columns = full 3D Jacobian, VoxelMorph only (2D methods have dz=0 "
                "and their 3D determinant equals the 2D one).")


def score(d, flow3d, is3d, with_hd=True):
    """Score one patient: warp ES mask with the flow into the ED frame, compare to ED mask."""
    warped = warp_mask_np(d["es_gt"], flow3d)
    row = dice_all(warped, d["ed_gt"])
    if with_hd:
        row.update(hd95_all(warped, d["ed_gt"]))
    pos = slice_positions(d["ed_gt"])
    row.update(dice_by_position(warped, d["ed_gt"], pos))
    det2 = jacobian_det_2d(np.transpose(flow3d[:2], (1, 0, 2, 3)))
    f2 = folding_stats(det2)
    row["pct_nonpos_jac_2d"], row["std_jac_2d"] = f2["pct_nonpos_jac"], f2["std_jac"]
    for p_, idx in pos.items():  # CV analysis: folding by slice position (additive columns; existing columns unchanged)
        row[f"pct_nonpos_jac_2d_{p_}"] = folding_stats(det2[idx])["pct_nonpos_jac"] if len(idx) else np.nan
    if is3d:
        f3 = folding_stats(jacobian_det_3d(flow3d))
        row["pct_nonpos_jac_3d"], row["std_jac_3d"] = f3["pct_nonpos_jac"], f3["std_jac"]
    else:
        row["pct_nonpos_jac_3d"], row["std_jac_3d"] = np.nan, np.nan
    return row, warped


def evaluate(cache, pids, predictor, split, config="", timings=None, with_hd=True,
             save_flows=None, save_flow_pids=(), progress=True, device="cpu", flow_only=False):
    """flow_only=True: save just the flow as float16 (+ convention string) instead of the pilot's float32 +
    images/masks bundle. Scoring is identical either way."""
    rows = []
    it = tqdm(pids, desc=f"{split}:{predictor.name}{('/' + config) if config else ''}",
              leave=False, disable=not progress)
    for pid in it:
        d = cache.load(pid)
        sync(device)
        t0 = time.perf_counter()
        flow = predictor(d["ed_img"], d["es_img"])
        sync(device)
        dt = time.perf_counter() - t0
        t1 = time.perf_counter()
        row, warped = score(d, flow, predictor.is3d, with_hd)
        if timings is not None:
            timings.add(f"volume:{predictor.name}:{config}", dt)
            timings.add("score_hd" if with_hd else "score_nohd", time.perf_counter() - t1)
        row.update({"patient": pid, "group": d["Group"], "method": predictor.name,
                    "config": config, "split": split, "runtime_s": dt})
        rows.append(row)
        if save_flows is not None and pid in save_flow_pids:
            Path(save_flows).mkdir(parents=True, exist_ok=True)
            if flow_only:
                np.savez_compressed(Path(save_flows) / f"{pid}_{predictor.name}.npz", flow=flow.astype(np.float16),
                                    convention="ED->ES flow (3,Z,H,W)=(dx,dy,dz) voxels float16; "
                                               "warped_ES(x)=ES(x+u(x)); grid 1.5x1.5x3.15mm 128x128x32")
                continue
            np.savez_compressed(Path(save_flows) / f"{pid}_{predictor.name}.npz",
                                flow=flow.astype(np.float32), ed_img=d["ed_img"], es_img=d["es_img"],
                                ed_gt=d["ed_gt"], es_gt=d["es_gt"], warped_es_gt=warped,
                                convention="flow (3,Z,H,W)=(dx,dy,dz) voxels; warped_ES(x)=ES(x+u(x))")
    return rows


def mean_metric(rows, key="dice_mean"):
    v = [r[key] for r in rows if np.isfinite(r.get(key, np.nan))]
    return float(np.mean(v)) if v else float("nan")


COLS = ["split", "method", "config", "patient", "group", "dice_RV", "dice_Myo", "dice_LV",
        "dice_mean", "dice_fg", "hd95_RV", "hd95_Myo", "hd95_LV", "dice_mean_base",
        "dice_mean_mid", "dice_mean_apex", "dice_fg_base", "dice_fg_mid", "dice_fg_apex",
        "pct_nonpos_jac_2d", "std_jac_2d", "pct_nonpos_jac_3d", "std_jac_3d", "runtime_s",
        "selected", "pct_nonpos_jac_2d_base", "pct_nonpos_jac_2d_mid", "pct_nonpos_jac_2d_apex", "fold"]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def read_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if k not in ("split", "method", "config", "patient", "group", "selected"):
                    try:
                        r[k] = float(v)
                    except (TypeError, ValueError):
                        r[k] = float("nan")
            rows.append(r)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--methods", nargs="+", default=["identity", "farneback"])
    a = ap.parse_args(argv)
    from sa.data import Cache
    from sa.methods import Farneback, Identity
    cache = Cache(a.cache)
    pids = cache.splits[a.split]
    missing = [p for p in pids if not cache.vol_path(p).exists()]
    if missing:
        sys.exit(f"{len(missing)} {a.split} patients not in cache (smoke cache?), e.g. {missing[:3]}. "
                 "Run prepare_data.py on the full dataset first.")
    rows = []
    for m in a.methods:
        pred = {"identity": Identity(), "farneback": Farneback()}[m]
        rows += evaluate(cache, pids, pred, a.split)
        print(m, f"mean Dice {100 * mean_metric([r for r in rows if r['method'] == m]):.2f}")
    write_rows(a.out / f"standalone_{a.split}.csv", rows)


if __name__ == "__main__":
    main()
