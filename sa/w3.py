"""W3 proxy check: is an unsupervised, intensity-only guess of the myocardium good enough to define the
region of a later loss term?  CPU only, no model, TRAIN + VAL ED/ES frames only (never test).

Method (per 2D slice, per frame):
  1. LV blood pool without labels: Otsu threshold (+ offset) on the slice; among the bright connected
     components (>= MIN_AREA px) the one whose NEAREST pixel is closest to the image centre; holes filled.
  2. Proxy myocardium = ring around that blob: pixels with 0 < distance-to-blob <= d (px) that are darker
     than the blood threshold.
  3. Compare with the expert Myo mask (label 2). Counts are pooled over pixels:
        precision = |P & Myo| / |P|, recall = |P & Myo| / |Myo|, Dice, and
        blood share = |P & (LV or RV labels)| / |P|.
Only slices that contain the ED heart mask are used (the same slice set as the base/mid/apex breakdown).

Grid: d in {3,5,7,9} px x threshold offset in {Otsu, Otsu-0.05, Otsu+0.05} (intensities in [0,1]).

PRE-REGISTERED RULE (fixed before any result is seen):
  best grid point = argmax of F0.5 on TRAIN (F0.5 = 1.25 P R / (0.25 P + R): precision counts twice as much
  as recall; this is our operationalisation of "precision matters more than recall").
  The proxy is USABLE iff, at that grid point on VAL, precision >= 0.70 AND blood-pool share <= 0.10.
  Otherwise the training masks are used.
"""
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage

from .metrics import slice_positions

D_GRID = (3, 5, 7, 9)
OFFSETS = (0.0, -0.05, 0.05)
MIN_AREA = 15
RULE_PRECISION, RULE_BLOOD = 0.70, 0.10
RULE_TEXT = (f"PRE-REGISTERED RULE: best grid point = max F0.5 on train (precision weighted 2x recall); the "
             f"proxy is usable iff on val precision >= {RULE_PRECISION:.2f} and blood-pool share <= "
             f"{RULE_BLOOD:.2f}; otherwise the training masks are used.")


def otsu(img, nbins=256):
    """Otsu threshold of an image in [0,1] (returns a value in [0,1])."""
    hist, edges = np.histogram(np.clip(img, 0, 1), bins=nbins, range=(0.0, 1.0))
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    w0 = np.cumsum(p)
    mu = np.cumsum(p * (np.arange(nbins) + 0.5) / nbins)
    mt = mu[-1]
    denom = w0 * (1 - w0)
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = np.where(denom > 0, (mt * w0 - mu) ** 2 / denom, 0.0)
    return float(edges[int(np.argmax(sb)) + 1])


def blood_blob(img, thr, min_area=MIN_AREA):
    """Bright component closest to the image centre (nearest pixel), holes filled. None if none."""
    mask = img > thr
    lab, n = ndimage.label(mask)
    if n == 0:
        return None
    H, W = img.shape
    yy, xx = np.mgrid[:H, :W]
    d2 = (yy - (H - 1) / 2.0) ** 2 + (xx - (W - 1) / 2.0) ** 2
    idx = np.arange(1, n + 1)
    dmin = ndimage.minimum(d2, lab, idx)
    area = ndimage.sum(mask, lab, idx)
    ok = area >= min_area
    if not ok.any():
        return None
    k = idx[ok][int(np.argmin(np.asarray(dmin)[ok]))]
    return ndimage.binary_fill_holes(lab == k)


def proxy_ring(img, blob, thr, d):
    dist = ndimage.distance_transform_edt(~blob)
    return (dist > 0) & (dist <= d) & (img < thr)


def slice_counts(img, lab, thr_offsets=OFFSETS, d_grid=D_GRID):
    """-> {(d, off): np.array([tp, n_proxy, n_myo, n_blood_in_proxy])} for one slice."""
    myo = lab == 2
    blood = (lab == 3) | (lab == 1)
    t0 = otsu(img)
    out = {}
    for off in thr_offsets:
        thr = t0 + off
        blob = blood_blob(img, thr)
        for d in d_grid:
            if blob is None:
                P = np.zeros_like(myo)
            else:
                P = proxy_ring(img, blob, thr, d)
            out[(d, off)] = np.array([(P & myo).sum(), P.sum(), myo.sum(), (P & blood).sum()], np.float64)
    return out


def metrics_from(c):
    tp, p, m, b = c
    prec = tp / p if p > 0 else float("nan")
    rec = tp / m if m > 0 else float("nan")
    dice = 2 * tp / (p + m) if (p + m) > 0 else float("nan")
    share = b / p if p > 0 else float("nan")
    f05 = (1.25 * prec * rec / (0.25 * prec + rec)) if (np.isfinite(prec) and np.isfinite(rec) and (0.25 * prec + rec) > 0) else 0.0
    return {"precision": prec, "recall": rec, "dice": dice, "blood_share": share, "f05": f05,
            "n_proxy": p, "n_myo": m}


def run(cache, train_pids, val_pids, out_dir, timings=None, progress=True):
    """Compute the full grid on train and val; returns the result dict and writes w3_proxy_grid.csv."""
    import time

    from tqdm import tqdm
    out_dir = Path(out_dir)
    acc = {}  # (split, d, off, category) -> counts
    cats_of = lambda grp, pos: ["all", f"pos:{pos}", f"group:{grp}"]  # noqa: E731
    examples = []
    for split, pids in (("train", train_pids), ("val", val_pids)):
        for pid in tqdm(pids, desc=f"w3 {split}", leave=False, disable=not progress):
            t0 = time.perf_counter()
            dd = cache.load(pid)
            positions = slice_positions(dd["ed_gt"])
            pos_of = {int(z): name for name, zs in positions.items() for z in zs}
            for frame in ("ed", "es"):
                img3, lab3 = dd[f"{frame}_img"], dd[f"{frame}_gt"]
                for z, pos in sorted(pos_of.items()):
                    cnt = slice_counts(img3[z], lab3[z])
                    for key, v in cnt.items():
                        for cat in cats_of(dd["Group"], pos):
                            k = (split, key[0], key[1], cat)
                            acc[k] = acc.get(k, 0) + v
            if len(positions["mid"]):
                zm = int(positions["mid"][len(positions["mid"]) // 2])
                examples += [(split, pid, "ed", zm), (split, pid, "es", zm)]
            if timings is not None:
                timings.add("w3_proxy_patient", time.perf_counter() - t0)
    rows = []
    for (split, d, off, cat), c in sorted(acc.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3])):
        m = metrics_from(c)
        rows.append({"split": split, "d": d, "offset": off, "category": cat, **m})
    _write_grid(out_dir / "w3_proxy_grid.csv", rows)
    verdict = decide(rows)
    verdict["examples"] = examples
    verdict["rows"] = rows
    return verdict


def decide(rows):
    train = {(r["d"], r["offset"]): r for r in rows if r["split"] == "train" and r["category"] == "all"}
    val = {(r["d"], r["offset"]): r for r in rows if r["split"] == "val" and r["category"] == "all"}
    if not train:
        return {"usable": None, "reason": "no train data", "best": None}
    best = max(train, key=lambda k: train[k]["f05"])
    v = val.get(best)
    if v is None:
        return {"usable": None, "reason": "no val data", "best": best}
    ok = bool(np.isfinite(v["precision"]) and v["precision"] >= RULE_PRECISION
              and np.isfinite(v["blood_share"]) and v["blood_share"] <= RULE_BLOOD)
    return {"usable": ok, "best": best, "train": train[best], "val": v,
            "reason": (f"best grid point (d={best[0]} px, offset={best[1]:+.2f}) chosen on train (F0.5 "
                       f"{train[best]['f05']:.3f}); val precision {v['precision']:.3f} (need >= {RULE_PRECISION}), "
                       f"val blood-pool share {v['blood_share']:.3f} (need <= {RULE_BLOOD})")}


def _write_grid(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})


def markdown(res):
    rows = res.get("rows", [])
    if not rows:
        return "W3 proxy: no result."
    fmt = lambda x: "nan" if not np.isfinite(x) else f"{x:.3f}"  # noqa: E731
    L = [RULE_TEXT, "",
         f"**Verdict: {'PROXY USABLE' if res['usable'] else ('PROXY NOT USABLE: use the training masks' if res['usable'] is False else 'INCONCLUSIVE')}**"
         f" - {res['reason']}", "",
         "Grid (all heart slices, pooled over pixels):", "",
         "| split | d (px) | thr offset | precision | recall | Dice | blood share | F0.5 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["category"] == "all":
            star = " **<- selected**" if res.get("best") == (r["d"], r["offset"]) and r["split"] in ("train", "val") else ""
            L.append(f"| {r['split']} | {r['d']} | {r['offset']:+.2f} | {fmt(r['precision'])} | {fmt(r['recall'])} | "
                     f"{fmt(r['dice'])} | {fmt(r['blood_share'])} | {fmt(r['f05'])} |{star}")
    if res.get("best") is not None:
        d, off = res["best"]
        L += ["", f"Breakdown at the selected grid point (d={d}, offset={off:+.2f}):", "",
              "| split | category | precision | recall | Dice | blood share |", "|---|---|---|---|---|---|"]
        for r in rows:
            if r["d"] == d and r["offset"] == off and r["category"] != "all":
                L.append(f"| {r['split']} | {r['category']} | {fmt(r['precision'])} | {fmt(r['recall'])} | "
                         f"{fmt(r['dice'])} | {fmt(r['blood_share'])} |")
    return "\n".join(L)


def figure(cache, res, out_path, n=6):
    """6 example overlays at the selected grid point: expert Myo contour (red) vs proxy ring (cyan fill),
    blood blob outline (yellow)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if res.get("best") is None:
        return
    d, off = res["best"]
    ex = [e for e in res["examples"] if e[0] == "val"] + [e for e in res["examples"] if e[0] != "val"]
    picks = []
    for dz in (0, -2, 2, -4, 4):  # mid slice of every patient/frame first, then neighbouring slices
        for s, pid, fr, z in ex:
            cand = (s, pid, fr, z + dz)
            if 0 <= cand[3] < 32 and cand not in picks:
                picks.append(cand)
        if len(picks) >= n:
            break
    picks = picks[:n]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.8))
    for ax, (split, pid, frame, z) in zip(axes.ravel(), picks[:n]):
        dd = cache.load(pid)
        img, lab = dd[f"{frame}_img"][z], dd[f"{frame}_gt"][z]
        thr = otsu(img) + off
        blob = blood_blob(img, thr)
        P = proxy_ring(img, blob, thr, d) if blob is not None else np.zeros_like(lab, bool)
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ov = np.zeros(img.shape + (4,))
        ov[P] = (0.1, 0.75, 0.9, 0.45)
        ax.imshow(ov)
        ax.contour(lab == 2, levels=[0.5], colors="#e03131", linewidths=1.0)
        if blob is not None:
            ax.contour(blob, levels=[0.5], colors="#f2c200", linewidths=0.8)
        m = metrics_from(slice_counts(img, lab, (off,), (d,))[(d, off)])
        ax.set_title(f"{split} {pid} {frame.upper()} z={z}\nP={m['precision']:.2f} R={m['recall']:.2f} "
                     f"blood={m['blood_share']:.2f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    fig.suptitle(f"W3 proxy myocardium (d={d}px, thr offset {off:+.2f}): expert Myo = red contour, proxy = cyan, "
                 "blood blob = yellow", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
