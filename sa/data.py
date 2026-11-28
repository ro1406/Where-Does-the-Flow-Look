"""ACDC parsing, preprocessing to the benchmark grid, cache I/O, splits."""
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import GRID_HW, GRID_Z, GROUPS, SPACING_XY, SPACING_Z
from .common import read_json

TARGET_SPACING = np.array([SPACING_XY, SPACING_XY, SPACING_Z])  # NIfTI (x, y, z) order
TARGET_SHAPE_XYZ = (GRID_HW, GRID_HW, GRID_Z)


class LayoutError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- raw ACDC

def parse_info_cfg(path):
    info = {}
    for line in Path(path).read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    for k in ("ED", "ES", "Group"):
        if k not in info:
            raise LayoutError(f"{path}: missing key '{k}' in Info.cfg (found {sorted(info)})")
    out = {"ED": int(info["ED"]), "ES": int(info["ES"]), "Group": info["Group"]}
    for k in ("Height", "Weight", "NbFrame"):
        if k in info:
            out[k] = float(info[k])
    if out["Group"] not in GROUPS:
        raise LayoutError(f"{path}: unexpected Group '{out['Group']}' (expected {GROUPS})")
    return out


def patient_files(pdir, info):
    pid = Path(pdir).name
    f = lambda t, gt: Path(pdir) / f"{pid}_frame{t:02d}{'_gt' if gt else ''}.nii.gz"
    files = {"ed_img": f(info["ED"], False), "ed_gt": f(info["ED"], True),
             "es_img": f(info["ES"], False), "es_gt": f(info["ES"], True),
             "cine": Path(pdir) / f"{pid}_4d.nii.gz"}
    for k, p in files.items():
        if not p.exists():
            raise LayoutError(f"{pid}: expected file missing: {p}")
    return files


def list_patients(data_root, sub):
    d = Path(data_root) / sub
    if not d.is_dir():
        raise LayoutError(f"expected directory '{d}' (ACDC layout: <root>/training, <root>/testing)")
    pids = sorted(p.name for p in d.iterdir() if p.is_dir() and p.name.startswith("patient"))
    return [(pid, d / pid) for pid in pids]


def load_nifti(path):
    import nibabel as nib
    img = nib.load(str(path))
    arr = np.asarray(img.dataobj)
    spacing = np.array(img.header.get_zooms()[:3], dtype=np.float64)
    return arr, spacing


# ----------------------------------------------------------------------------- preprocessing

def resample(arr, spacing, is_mask):
    """Resample a (x,y,z) volume to the target spacing. Images trilinear, masks nearest."""
    factors = np.asarray(spacing, dtype=np.float64) / TARGET_SPACING
    if is_mask:
        return ndimage.zoom(arr.astype(np.uint8), factors, order=0, mode="nearest")
    return ndimage.zoom(arr.astype(np.float32), factors, order=1, mode="nearest")


def normalize(img, lo_pct=1.0, hi_pct=99.0):
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)


def center_crop_pad(arr, target):
    """Center crop or zero-pad each axis to `target` around the IMAGE center (documented choice)."""
    out = arr
    for ax, t in enumerate(target):
        n = out.shape[ax]
        if n > t:
            s = (n - t) // 2
            out = np.take(out, np.arange(s, s + t), axis=ax)
        elif n < t:
            before = (t - n) // 2
            pad = [(0, 0)] * out.ndim
            pad[ax] = (before, t - n - before)
            out = np.pad(out, pad, mode="constant", constant_values=0)
    return out


def preprocess(arr, spacing, is_mask):
    """(x,y,z) raw -> (Z,H,W) on the 1.5x1.5x3.15 mm, 128x128x32 grid."""
    r = resample(arr, spacing, is_mask)
    if not is_mask:
        r = normalize(r)
    r = center_crop_pad(r, TARGET_SHAPE_XYZ)
    return np.ascontiguousarray(np.transpose(r, (2, 0, 1)))


# ----------------------------------------------------------------------------- splits

def make_splits(train_patients, test_patients, groups, seed=0, n_val_per_group=2):
    """90/10 stratified by Group (2 val per group), testing/ -> test."""
    rng = np.random.RandomState(seed)
    val = []
    for g in GROUPS:
        members = sorted(p for p in train_patients if groups[p] == g)
        if len(members) < n_val_per_group:
            raise LayoutError(f"group {g} has only {len(members)} training patients")
        val += sorted(rng.choice(members, n_val_per_group, replace=False).tolist())
    train = sorted(p for p in train_patients if p not in set(val))
    return {"train": train, "val": sorted(val), "test": sorted(test_patients), "seed": seed}


def check_no_leakage(splits, cine_patients=None):
    """C4: no test patient in train/val or in the 4D fine-tuning set."""
    test = set(splits["test"])
    tv = set(splits["train"]) | set(splits["val"])
    problems = []
    if test & tv:
        problems.append(f"test patients in train/val: {sorted(test & tv)}")
    if set(splits["train"]) & set(splits["val"]):
        problems.append("train/val overlap")
    if cine_patients is not None:
        leaked = test & set(cine_patients)
        if leaked:
            problems.append(f"test patients in 4D cine set: {sorted(leaked)}")
    return problems


# ----------------------------------------------------------------------------- cache I/O

class Cache:
    def __init__(self, root):
        self.root = Path(root)
        self.vol_dir = self.root / "volumes"
        self.cine_dir = self.root / "cine"

    @property
    def splits(self):
        return read_json(self.root / "splits.json")

    @property
    def meta(self):
        return read_json(self.root / "meta.json")

    def vol_path(self, pid):
        return self.vol_dir / f"{pid}.npz"

    def cine_path(self, pid):
        return self.cine_dir / f"{pid}_4d.npy"

    def load(self, pid):
        with np.load(self.vol_path(pid)) as z:
            d = {k: z[k] for k in ("ed_img", "es_img", "ed_gt", "es_gt")}
        d.update(self.meta[pid])
        d["pid"] = pid
        return d

    def load_cine(self, pid, mmap=True):
        return np.load(self.cine_path(pid), mmap_mode="r" if mmap else None)

    def exists(self):
        return (self.root / "splits.json").exists() and (self.root / "meta.json").exists()


def subset_splits(splits, n_train, n_val, n_test):
    return {"train": splits["train"][:n_train], "val": splits["val"][:n_val],
            "test": splits["test"][:n_test], "seed": splits.get("seed")}
