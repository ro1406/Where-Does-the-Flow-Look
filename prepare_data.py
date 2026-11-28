"""Preprocess ACDC to the FlowReg benchmark grid and write the cache.

python prepare_data.py --data-root <ACDC> --out <cache>
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sa import GROUPS  # noqa: E402
from sa.common import log, write_json  # noqa: E402
from sa.data import (LayoutError, check_no_leakage, list_patients, load_nifti, make_splits,  # noqa: E402
                     parse_info_cfg, patient_files, preprocess)


def process_patient(pid, pdir, out, with_cine, verify_cine=True):
    info = parse_info_cfg(Path(pdir) / "Info.cfg")
    files = patient_files(pdir, info)
    raw = {}
    spacing = None
    for k in ("ed_img", "ed_gt", "es_img", "es_gt"):
        arr, sp = load_nifti(files[k])
        if arr.ndim != 3:
            raise LayoutError(f"{pid}: {files[k].name} has shape {arr.shape}, expected 3D")
        raw[k] = arr
        spacing = sp if spacing is None else spacing
    for k in ("ed_gt", "es_gt"):
        labs = set(np.unique(raw[k]).astype(int).tolist())
        if labs != {0, 1, 2, 3}:
            raise LayoutError(f"{pid}: raw {k} labels {sorted(labs)} != {{0,1,2,3}}")
    vol = {k: preprocess(raw[k], spacing, is_mask=k.endswith("gt")) for k in raw}
    for k in ("ed_gt", "es_gt"):
        vol[k] = vol[k].astype(np.uint8)
        labs = set(np.unique(vol[k]).tolist())
        if labs != {0, 1, 2, 3}:
            raise LayoutError(f"{pid}: preprocessed {k} labels {sorted(labs)} != {{0,1,2,3}} "
                              "(structure lost by crop/resample?)")
    np.savez_compressed(out / "volumes" / f"{pid}.npz", **vol)

    meta = {"Group": info["Group"], "ED": info["ED"], "ES": info["ES"],
            "orig_spacing": [float(s) for s in spacing], "orig_shape": list(raw["ed_img"].shape),
            "Height": info.get("Height"), "Weight": info.get("Weight")}

    cine_arr, cine_sp = load_nifti(files["cine"])
    if cine_arr.ndim != 4:
        raise LayoutError(f"{pid}: 4D file has shape {cine_arr.shape}")
    meta["n_frames"] = int(cine_arr.shape[3])
    if verify_cine:
        # Frame numbering check: Info.cfg ED/ES are 1-based indices into the 4D sequence.
        for key, t in (("ed_img", info["ED"]), ("es_img", info["ES"])):
            if not np.allclose(cine_arr[..., t - 1], raw[key]):
                raise LayoutError(f"{pid}: 4D frame index {t - 1} != {key} file "
                                  "(1-based frame numbering assumption broken)")
    if with_cine:
        frames = [preprocess(cine_arr[..., t], cine_sp, is_mask=False)
                  for t in range(cine_arr.shape[3])]
        np.save(out / "cine" / f"{pid}_4d.npy", np.stack(frames).astype(np.float16))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-per-group", type=int, default=2)
    ap.add_argument("--expect", default="90,10,50", help="expected train,val,test counts ('' = skip)")
    ap.add_argument("--only", default="", help="comma-separated patient ids (smoke tests)")
    args = ap.parse_args(argv)
    return run(args.data_root, args.out, args.seed, args.val_per_group, args.expect,
               [p for p in args.only.split(",") if p])


def run(data_root, out, seed=0, val_per_group=2, expect="90,10,50", only=(), smoke_counts=None):
    out = Path(out)
    (out / "volumes").mkdir(parents=True, exist_ok=True)
    (out / "cine").mkdir(parents=True, exist_ok=True)
    train_all = list_patients(data_root, "training")
    test_all = list_patients(data_root, "testing")
    groups = {pid: parse_info_cfg(d / "Info.cfg")["Group"] for pid, d in train_all + test_all}
    splits = make_splits([p for p, _ in train_all], [p for p, _ in test_all], groups, seed,
                         val_per_group)
    if expect:
        e = [int(x) for x in expect.split(",")]
        got = [len(splits["train"]), len(splits["val"]), len(splits["test"])]
        if got != e:
            raise LayoutError(f"split counts {got} != expected {e}")
    cine_set = set(splits["train"]) | set(splits["val"])
    problems = check_no_leakage(splits, cine_set)
    if problems:
        raise LayoutError("; ".join(problems))
    write_json(out / "splits.json", splits)

    meta_path = out / "meta.json"
    meta = {}
    if meta_path.exists():
        from sa.common import read_json
        meta = read_json(meta_path)
    if smoke_counts:
        nt, nv, ns = smoke_counts
        only = set(splits["train"][:nt]) | set(splits["val"][:nv]) | set(splits["test"][:ns])
    todo = [(p, d) for p, d in train_all + test_all if (not only or p in only)]
    t0 = time.time()
    for pid, d in tqdm(todo, desc="prepare"):
        need_cine = pid in cine_set
        done = (out / "volumes" / f"{pid}.npz").exists() and pid in meta and \
            (not need_cine or (out / "cine" / f"{pid}_4d.npy").exists())
        if done:
            continue
        meta[pid] = process_patient(pid, d, out, with_cine=need_cine)
        meta[pid]["split"] = ("train" if pid in splits["train"] else
                              "val" if pid in splits["val"] else "test")
        write_json(meta_path, meta)
    dt = time.time() - t0
    counts = {s: len(splits[s]) for s in ("train", "val", "test")}
    by_group = {s: {g: sum(meta.get(p, {}).get("Group") == g for p in splits[s]) for g in GROUPS}
                for s in ("train", "val", "test")}
    report = {"counts": counts, "by_group": by_group, "n_processed": len(todo),
              "cine_patients": len([p for p in cine_set if (out / "cine" / f"{p}_4d.npy").exists()]),
              "seconds": dt, "labels_ok": True,
              "crop_note": "center crop/pad around the image center (FlowReg says only 'center-cropped')"}
    write_json(out / "prepare_report.json", report)
    log(f"prepare: counts {counts}, by group {by_group}, {dt:.0f}s")
    return report


if __name__ == "__main__":
    main()
