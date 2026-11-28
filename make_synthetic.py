"""Tiny synthetic ACDC-like dataset for local smoke tests ONLY.

Concentric shapes per slice: LV disc (3), myocardial ring (2), RV crescent (1). Over the
cardiac cycle the LV contracts (area-preserving myocardium thickens), the RV shrinks and the
heart translates slightly: a known smooth deformation between ED (frame 1) and ES.
Writes the ACDC file layout: <out>/training|testing/patientXXX/{Info.cfg, *_frameNN[_gt].nii.gz, *_4d.nii.gz}

python make_synthetic.py --out <dir> [--n-train 15 --n-test 4]
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sa import GROUPS  # noqa: E402


def render(params, c, shape, nz, rng_tex):
    """Image + label for contraction level c in [0, 1]. Arrays (x, y, z)."""
    X, Y = shape
    xs, ys = np.meshgrid(np.arange(X), np.arange(Y), indexing="ij")
    img = np.zeros((X, Y, nz), np.float32)
    lab = np.zeros((X, Y, nz), np.uint8)
    cx = X / 2 + params["shift"] * c
    cy = Y / 2 + 0.5 * params["shift"] * c
    for z in range(nz):
        a = 1.0 - 0.6 * z / max(nz - 1, 1)  # taper base -> apex
        r_lv0 = params["r_lv"] * a
        r_out0 = (params["r_lv"] + params["t_myo"]) * a
        r_lv = r_lv0 * (1 - params["contract"] * c)
        r_out = np.sqrt(r_lv ** 2 + r_out0 ** 2 - r_lv0 ** 2)  # myocardium area preserved
        r_rv = params["r_rv"] * a * (1 - 0.5 * params["contract"] * c)
        d = np.hypot(xs - cx, ys - cy)
        d_rv = np.hypot(xs - (cx - params["rv_off"] * a), ys - cy)
        L = np.zeros((X, Y), np.uint8)
        L[(d_rv < r_rv) & (d >= r_out)] = 1
        L[(d >= r_lv) & (d < r_out)] = 2
        L[d < r_lv] = 3
        lab[..., z] = L
        base = np.choose(L, [0.15, 0.75, 0.35, 0.9]).astype(np.float32)
        img[..., z] = base
    img = ndimage.gaussian_filter(img, (1.0, 1.0, 0))
    img += params["tex"]  # static smooth texture
    img += 0.02 * rng_tex.standard_normal(img.shape).astype(np.float32)
    return np.clip(img, 0, 1) * 800.0, lab


def write_patient(root, pid, group, rng):
    import nibabel as nib
    X, Y, nz, T = 176, 192, 10, 12
    sp = (1.6, 1.6, 10.0)
    params = {"r_lv": rng.uniform(13, 18), "t_myo": rng.uniform(4, 6), "r_rv": rng.uniform(17, 22),
              "rv_off": rng.uniform(18, 24), "contract": rng.uniform(0.25, 0.4),
              "shift": rng.uniform(-3, 3)}
    params["tex"] = ndimage.gaussian_filter(rng.standard_normal((X, Y, nz)), (4, 4, 0)).astype(np.float32) * 0.6
    ed, es = 1, T // 2 + 1
    d = Path(root) / pid
    d.mkdir(parents=True, exist_ok=True)
    aff = np.diag(list(sp) + [1.0])
    frames = []
    for t in range(T):
        c = 0.5 * (1 - np.cos(2 * np.pi * t / T))
        img, lab = render(params, c, (X, Y), nz, rng)
        frames.append(img)
        if t + 1 in (ed, es):
            nib.save(nib.Nifti1Image(img, aff), str(d / f"{pid}_frame{t + 1:02d}.nii.gz"))
            nib.save(nib.Nifti1Image(lab, aff), str(d / f"{pid}_frame{t + 1:02d}_gt.nii.gz"))
    cine = np.stack(frames, axis=-1)
    img4 = nib.Nifti1Image(cine, np.diag(list(sp) + [1.0]))
    img4.header.set_zooms(sp + (30.0,))
    nib.save(img4, str(d / f"{pid}_4d.nii.gz"))
    (d / "Info.cfg").write_text(f"ED: {ed}\nES: {es}\nGroup: {group}\nHeight: 175.0\n"
                                f"NbFrame: {T}\nWeight: 70.0\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-train", type=int, default=15)
    ap.add_argument("--n-test", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    make(a.out, a.n_train, a.n_test, a.seed)


def make(out, n_train=15, n_test=4, seed=0):
    rng = np.random.RandomState(seed)
    for i in range(n_train):
        write_patient(Path(out) / "training", f"patient{i + 1:03d}", GROUPS[i % 5], rng)
    for i in range(n_test):
        write_patient(Path(out) / "testing", f"patient{101 + i:03d}", GROUPS[i % 5], rng)
    print(f"synthetic dataset written to {out}: {n_train} training, {n_test} testing patients")


if __name__ == "__main__":
    main()
