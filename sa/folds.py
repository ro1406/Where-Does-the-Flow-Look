"""5-fold stratified cross-validation over ALL 150 ACDC patients (100 `training/` + 50 `testing/` of the release).

  * every fold: test = 6 patients per disease group (30), val = 2 per group (10), train = the other 22 per group (110);
  * deterministic (seed 0); `folds.json` lives in the CODE folder so both machines use identical folds and a run
    refuses to start if an existing folds.json differs from what the cache would produce;
  * `CVCache` = the pilot's cache (volumes, read-only) + a second cine directory, because the pilot only built the
    4D cine of its own train/val patients (the 50 official-test patients are now needed as train/val/test of other folds).
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import GROUPS, ROOT
from .common import log, read_json
from .data import Cache

FOLDS_FILE = ROOT / "folds.json"
N_FOLDS = 5
N_VAL_PER_GROUP = 2


class FoldsError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- folds

def make_folds(groups, n_folds=N_FOLDS, n_val_per_group=N_VAL_PER_GROUP, seed=0):
    """groups: dict patient -> group. Returns the folds dict (no timestamps: content must be reproducible)."""
    members = {g: sorted(p for p, gg in groups.items() if gg == g) for g in GROUPS}
    for g, m in members.items():
        if len(m) % n_folds:
            raise FoldsError(f"group {g} has {len(m)} patients, not divisible by {n_folds} folds")
        if len(m) // n_folds + n_val_per_group >= len(m):
            raise FoldsError(f"group {g}: too few patients ({len(m)}) for test + val + train")
    rng = np.random.RandomState(seed)
    order = {g: [members[g][i] for i in rng.permutation(len(members[g]))] for g in GROUPS}  # fixed GROUPS order
    folds = []
    for k in range(n_folds):
        tr, va, te = [], [], []
        for gi, g in enumerate(GROUPS):
            m, per = order[g], len(order[g]) // n_folds
            test_g = m[k * per:(k + 1) * per]
            rest = [p for p in m if p not in test_g]
            r2 = np.random.RandomState(seed * 100003 + 97 * k + gi)
            val_g = [rest[i] for i in sorted(r2.choice(len(rest), n_val_per_group, replace=False))]
            te += test_g
            va += val_g
            tr += [p for p in rest if p not in val_g]
        folds.append({"fold": k, "train": sorted(tr), "val": sorted(va), "test": sorted(te)})
    return {"seed": seed, "n_folds": n_folds, "n_val_per_group": n_val_per_group, "groups": dict(sorted(groups.items())),
            "folds": folds}


def validate_folds(F):
    """Raise unless the folds form a clean CV partition. Returns a short description."""
    seen = {}
    for f in F["folds"]:
        tr, va, te = set(f["train"]), set(f["val"]), set(f["test"])
        if tr & va or tr & te or va & te:
            raise FoldsError(f"fold {f['fold']}: train/val/test overlap")
        for p in te:
            if p in seen:
                raise FoldsError(f"{p} is a test patient in folds {seen[p]} and {f['fold']}")
            seen[p] = f["fold"]
        if tr | va | te != set(F["groups"]):
            raise FoldsError(f"fold {f['fold']} does not cover all patients")
        for g in GROUPS:
            n_g = sum(gg == g for gg in F["groups"].values())
            ng = {k: sum(F["groups"][p] == g for p in s) for k, s in (("test", te), ("val", va))}
            if ng["val"] != F["n_val_per_group"] or ng["test"] != n_g // F["n_folds"]:
                raise FoldsError(f"fold {f['fold']} group {g}: unbalanced {ng}")
    if set(seen) != set(F["groups"]):
        raise FoldsError("some patients are never in a test fold")
    f0 = F["folds"][0]
    return f"{len(F['groups'])} patients, {F['n_folds']} folds, train/val/test = {len(f0['train'])}/{len(f0['val'])}/{len(f0['test'])}"


def folds_hash(F):
    return hashlib.sha256(json.dumps(F, sort_keys=True).encode()).hexdigest()[:16]


def load_or_create_folds(cache, path=FOLDS_FILE, expect_total=None, seed=0):
    """Groups come from the cache meta.json (all patients with a volume). Refuses a folds.json that differs."""
    meta = cache.meta
    groups = {p: m["Group"] for p, m in meta.items() if cache.vol_path(p).exists()}
    if expect_total is not None and len(groups) != expect_total:
        raise FoldsError(f"cache has {len(groups)} prepared patients, expected {expect_total} "
                         "(run prepare_data.py on the full dataset, or use --smoke / --synthetic)")
    F = make_folds(groups, seed=seed)
    validate_folds(F)
    path = Path(path)
    if path.exists():
        old = read_json(path)
        if old != F:
            raise FoldsError(f"{path} exists but differs from the folds this cache produces (hash {folds_hash(old)} vs "
                             f"{folds_hash(F)}). Refusing to start: both machines must use identical folds. "
                             "Check that the cache has the same patients / meta.json, or delete folds.json deliberately.")
        return old
    path.write_text(json.dumps(F, indent=1, sort_keys=True), encoding="utf-8")
    log(f"wrote {path} (hash {folds_hash(F)})")
    return F


def fold_splits(F, k, smoke=False, smoke_counts=(2, 1, 2)):
    f = F["folds"][k]
    s = {"train": list(f["train"]), "val": list(f["val"]), "test": list(f["test"])}
    if smoke:
        s = {"train": s["train"][:smoke_counts[0]], "val": s["val"][:smoke_counts[1]], "test": s["test"][:smoke_counts[2]]}
    return s


def assert_no_test(split, pids, what):
    """No-leakage guard used right before every training / selection step: `pids` may only be train/val patients."""
    bad = sorted(set(pids) & set(split["test"]))
    if bad:
        raise FoldsError(f"LEAKAGE: {what} would use test patients {bad[:5]}")
    ok = set(split["train"]) | set(split["val"])
    extra = sorted(set(pids) - ok)
    if extra:
        raise FoldsError(f"LEAKAGE: {what} uses patients outside this fold's train/val: {extra[:5]}")


# ----------------------------------------------------------------------------- cache with a second cine directory

class CVCache(Cache):
    """The pilot's cache plus `extra_cine`: a directory with the 4D cine of the patients the pilot did not need."""

    def __init__(self, root, extra_cine=None):
        super().__init__(root)
        self.extra_cine = Path(extra_cine) if extra_cine else self.root / "cine_extra"

    def cine_path(self, pid):
        p = super().cine_path(pid)
        if p.exists():
            return p
        return self.extra_cine / f"{pid}_4d.npy"

    def has_cine(self, pid):
        return self.cine_path(pid).exists()


def prepare_cine_extra(cache, pids, data_root, progress=True):
    """Build the missing 4D cine (float16, same preprocessing as prepare_data.py) for `pids`; volumes are NOT touched.
    Integrity check: the ED/ES cine frames must reproduce the cache's ed_img/es_img."""
    from tqdm import tqdm

    from .data import list_patients, load_nifti, preprocess
    missing = [p for p in pids if not cache.has_cine(p)]
    if not missing:
        return 0
    if data_root is None:
        raise FoldsError(f"{len(missing)} patients have no 4D cine in the cache (e.g. {missing[:3]}) and --data-root was not "
                         "given: pass the ACDC root (containing training/ and testing/) once; it is written to cine_extra/.")
    where = {pid: d for sub in ("training", "testing") for pid, d in list_patients(data_root, sub)}
    cache.extra_cine.mkdir(parents=True, exist_ok=True)
    meta = cache.meta
    for pid in tqdm(missing, desc="prepare cine", disable=not progress):
        if pid not in where:
            raise FoldsError(f"{pid} not found under {data_root}")
        arr, sp = load_nifti(Path(where[pid]) / f"{pid}_4d.nii.gz")
        if arr.ndim != 4:
            raise FoldsError(f"{pid}: 4D file has shape {arr.shape}")
        frames = np.stack([preprocess(arr[..., t], sp, is_mask=False) for t in range(arr.shape[3])]).astype(np.float16)
        d = cache.load(pid)
        for key, t in (("ed_img", meta[pid]["ED"]), ("es_img", meta[pid]["ES"])):
            err = float(np.abs(frames[t - 1].astype(np.float32) - d[key]).max())
            if err > 5e-3:
                raise FoldsError(f"{pid}: cine frame {t} != cached {key} (max abs diff {err:.4f}): frame numbering / "
                                 "preprocessing mismatch")
        tmp = cache.extra_cine / f"{pid}_4d.tmp.npy"
        np.save(tmp, frames)
        tmp.replace(cache.extra_cine / f"{pid}_4d.npy")
    return len(missing)
