"""Orchestration of the explanation study (entry: xai.py). Test patients only, each explained with the checkpoint of the fold in which the patient
was a test patient; no model, checkpoint or stored result is changed; everything is written under <out>/xai (smoke: <out>/xai_smoke).

File layout   <xai>/maps/<patient>_<model>_<view>_<target>.npz   (float32 arrays + `meta_json`)
  models  : zs ft Bstar corrmlp flowreg1 (+ Bstar_rand = re-initialised SEA-RAFT of the sanity check, data = patient context)
  views   : x1ig x2occ x3corr x4iter x5unc x6jac slices ctx          targets: sector3 (primary) sector0 myo | na
A unit (patient, model, view) is skipped when all its files exist, so the run is resumable.
"""
import csv
import json
import math
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from . import GROUPS
from . import xai_core as X
from .common import Timings, env_info, fmt_secs, log, read_json, seed_everything, set_log_file, write_json
from .jobq import Notifier, gpu_label

MODELS = ("zs", "ft", "Bstar", "corrmlp", "flowreg1")
STORED = {"zs": "searaft_zs", "ft": "searaft_ft", "Bstar": "searaft_Bstar", "corrmlp": "corrmlp", "flowreg1": "flowreg_1step"}
SR_MODELS = ("zs", "ft", "Bstar")
LABELS = {"zs": "SEA-RAFT zero-shot", "ft": "SEA-RAFT fine-tuned", "Bstar": "SEA-RAFT ft + B*", "corrmlp": "CorrMLP", "flowreg1": "FlowReg-1"}
ROLES = list(GROUPS) + ["failure"]
FID_TOL = 0.002
DETACH_TOL = 1e-4
# Integrated gradients are NOT computed for CorrMLP: in the first GPU smoke the completeness error was ~1e19 % (numerical overflow through the 3D model).
# Its occlusion, slice influence and Jacobian views are kept. Set to True to retry (unit_ig_3d is still in the file).
CORRMLP_IG = False
IG_TOL = 0.05


# ----------------------------------------------------------------------------- files
def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_npz(path, meta=None, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    arrs = {}
    for k, v in arrays.items():
        v = np.asarray(v)
        arrs[k] = v.astype(np.float32) if v.dtype.kind == "f" else v
    np.savez_compressed(tmp, meta_json=np.array(json.dumps(meta or {}, default=_jd)), **arrs)
    tmp.replace(path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        return {k: z[k] for k in z.files if k != "meta_json"}, meta


def load_meta(path):
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["meta_json"]))


def write_csv(path, rows, cols=None):
    path = Path(path)
    if not rows:
        return
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    tmp.replace(path)


# ----------------------------------------------------------------------------- inputs: stored rows, folds, checkpoints
def read_test_rows(run):
    """{method: {patient: row}} of a CV run folder (results_test.csv, else the per-fold row files)."""
    from evaluate import read_rows
    run = Path(run)
    rows = []
    p = run / "results_test.csv"
    if p.exists():
        rows = read_rows(p)
    else:
        for q in sorted(run.glob("fold*/rows/test_*.csv")):
            rows += read_rows(q)
    out = {}
    for r in rows:
        out.setdefault(r["method"], {})[r["patient"]] = r
    return out


def load_folds(run, folds_file=None):
    from . import ROOT
    for p in (folds_file, Path(run) / "folds.json", ROOT / "folds.json"):
        if p and Path(p).exists():
            return read_json(p), Path(p)
    raise FileNotFoundError("folds.json not found (looked in --folds-file, the cv_main folder and the code folder)")


def fold_of(folds, pid):
    ks = [f["fold"] for f in folds["folds"] if pid in f["test"]]
    if len(ks) != 1:
        raise ValueError(f"{pid} is a test patient in {len(ks)} folds")
    return ks[0]


def select_patients(rows, folds, key="searaft_Bstar"):
    """Pre-registered rule. For each disease group: the test patient with the MEDIAN `searaft_Bstar` mean Dice (ascending order, element
    (n-1)//2 = the lower median for the even n = 30). Plus the patient with the LOWEST `searaft_Bstar` mean Dice overall (failure case; the next
    lowest if it is already one of the five). Returns [{role, patient, group, fold}] (roles NOR, MINF, DCM, HCM, RV, failure)."""
    r = rows[key]
    chosen = []
    for g in GROUPS:
        arr = sorted((float(v["dice_mean"]), pid) for pid, v in r.items() if v["group"] == g)
        if not arr:
            raise ValueError(f"no test rows of {key} in group {g}")
        chosen.append({"role": g, "patient": arr[(len(arr) - 1) // 2][1], "group": g})
    taken = {c["patient"] for c in chosen}
    for d, pid in sorted((float(v["dice_mean"]), pid) for pid, v in r.items()):
        if pid not in taken:
            chosen.append({"role": "failure", "patient": pid, "group": r[pid]["group"]})
            break
    for c in chosen:
        c["fold"] = fold_of(folds, c["patient"])
    return chosen


def resolve_ckpt(path_str, run_dir, k):
    """A checkpoint path from state.json may come from another machine (absolute, Windows separators, a literal '~' folder): try it as given, then
    <run>/fold<k>/models/<basename>."""
    cands = []
    if path_str:
        cands.append(Path(str(path_str)))
        base = re.split(r"[\\/]", str(path_str))[-1]
        cands.append(Path(run_dir) / f"fold{k}" / "models" / base)
    for c in cands:
        try:
            if c.exists():
                return c
        except OSError:
            pass
    raise FileNotFoundError(f"checkpoint not found; tried: {[str(c) for c in cands]}")


# ----------------------------------------------------------------------------- the run
class XAIRun:
    def __init__(self, a):
        self.a = a
        self.smoke = bool(a.smoke)
        self.out = Path(a.out).expanduser()
        self.root = self.out / ("xai_smoke" if self.smoke else "xai")
        self.maps = self.root / "maps"
        self.maps.mkdir(parents=True, exist_ok=True)
        set_log_file(self.root / "run_log.txt")
        from .common import resolve_device
        self.device = resolve_device(a.device)
        self.label = gpu_label(self.device, a.label)
        self.notify = Notifier(a.ntfy_topic, self.label, "xai" + ("-smoke" if self.smoke else ""))
        seed_everything(a.seed)
        self.cvm = Path(a.cv_main).expanduser()
        self.cvf = Path(a.cv_flowreg).expanduser() if a.cv_flowreg else None
        self.skip_flowreg = bool(a.skip_flowreg)
        from .folds import CVCache
        self.cache = CVCache(a.cache)
        self.T = Timings()
        self.steps = 8 if self.smoke else a.ig_steps
        self.refine = (not self.smoke) and not a.no_ig_refine
        self.stride = a.occ_stride if a.occ_stride else (16 if self.smoke else 4)
        self.models = [m for m in MODELS if not (m == "flowreg1" and self.skip_flowreg)]
        self.state_main = read_json(self.cvm / "state.json")
        self.flow_cache = {}
        self.fid_rows = []
        self.t_start = time.time()

    # ---- paths
    def mp(self, pid, model, view, target="na"):
        return self.maps / f"{pid}_{model}_{view}_{target}.npz"

    def done(self, pid, model, view, targets):
        return all(self.mp(pid, model, view, t).exists() for t in targets)

    @property
    def targets(self):
        return list(X.TARGETS)

    # ---- patients
    def pick_patients(self):
        rows = {**read_test_rows(self.cvm)}
        if self.cvf is not None and not self.skip_flowreg:
            for m, v in read_test_rows(self.cvf).items():
                rows.setdefault(m, v)
        self.rows = rows
        folds, fpath = load_folds(self.cvm, self.a.folds_file)
        self.folds, self.folds_path = folds, fpath
        if self.cvf is not None and (self.cvf / "folds.json").exists() and read_json(self.cvf / "folds.json") != folds:
            raise RuntimeError("folds.json of cv_flowreg differs from the one used here")
        sel = select_patients(rows, folds)
        if self.a.patients:  # debugging / tests: explicit patient ids, roles taken from their group
            sel = [{"role": rows["searaft_Bstar"][p]["group"], "patient": p, "group": rows["searaft_Bstar"][p]["group"],
                    "fold": fold_of(folds, p)} for p in self.a.patients]
        if self.smoke:
            sel = [next((s for s in sel if s["role"] == "NOR"), sel[0])]
        for s in sel:
            s["dice"] = {m: float(rows[m][s["patient"]]["dice_mean"]) for m in rows if s["patient"] in rows[m]}
        self.patients = sel
        pr = [{"role": s["role"], "patient": s["patient"], "group": s["group"], "fold": s["fold"],
               **{f"dice_{m}": s["dice"].get(m, float("nan")) for m in sorted({m for q in sel for m in q["dice"]})}} for s in sel]
        write_csv(self.root / "patients.csv", pr)
        for s in sel:
            log(f"patient {s['patient']} role {s['role']} group {s['group']} fold {s['fold']}  "
                + "  ".join(f"{LABELS[m]} {100 * s['dice'][STORED[m]]:.1f}" for m in self.models if STORED[m] in s["dice"]))
        return sel

    # ---- models
    def ckpt_info(self, k, mk):
        sel = self.state_main["folds"][str(k)]["selections"]
        zs = sel["searaft_zs"]
        if mk == "zs":
            return {"base": zs["ckpt"], "scale": int(zs["scale"]), "ckpt": None, "recipe": {"input_mode": "gray3", "iters": None}, "lam": None}
        if mk == "ft":
            e = sel["searaft_ft"]
            return {"base": zs["ckpt"], "scale": int(zs["scale"]), "ckpt": resolve_ckpt(e["ckpt"], self.cvm, k), "recipe": e["recipe"], "lam": e.get("lam")}
        if mk == "Bstar":
            b = sel["lambda_selection"]["B"]
            e = sel[b["source"]]
            return {"base": zs["ckpt"], "scale": int(zs["scale"]), "ckpt": resolve_ckpt(e["ckpt"], self.cvm, k), "recipe": e["recipe"],
                    "lam": b["lambda"], "source": b["source"]}
        if mk == "corrmlp":
            return {"ckpt": resolve_ckpt(str(self.cvm / f"fold{k}" / "models" / "corrmlp_best.pt"), self.cvm, k)}
        if mk == "flowreg1":
            return {"ckpt": resolve_ckpt(str(self.cvf / f"fold{k}" / "models" / "flowreg_best.pt"), self.cvf, k)}
        raise KeyError(mk)

    def load_model(self, k, mk, targets):
        """-> dict(pred, net, info). `pred` = the project's predictor (the stored-result code path, fp32), `net` = explanation wrapper."""
        info = self.ckpt_info(k, mk)
        if mk in SR_MODELS:
            from .searaft_ext import SeaRaftExt, load_model
            if info["recipe"]["input_mode"] != "gray3":
                raise NotImplementedError(f"{mk}: the explanation pipeline is written for the gray3 input recipe, found {info['recipe']['input_mode']}")
            model = load_model(info["base"], info["ckpt"], self.device)
            pred = SeaRaftExt(model, info["scale"], info["recipe"].get("iters"), "gray3", self.device, False, self.a.eval_batch_size, name=STORED[mk])
            return {"pred": pred, "net": X.SRNet(model, info["scale"], info["recipe"].get("iters"), self.device, targets), "info": info}
        from . import baselines as B
        if mk == "corrmlp":
            m = B.build_corrmlp(self.device, use_checkpoint=False)  # same parameters; no activation checkpointing so torch.autograd.grad works
            m.load_state_dict(torch.load(info["ckpt"], map_location=self.device))
            m.eval()
            for p_ in m.parameters():
                p_.requires_grad_(False)  # only the INPUT gradient is needed
            pred = B.CorrMLPPredictor(m, self.device)
            return {"pred": pred, "net": X.Net3D("corrmlp", pred, m, self.device, targets, None), "info": info}
        m = B.build_flowreg(self.device)
        m.load_state_dict(torch.load(info["ckpt"], map_location=self.device))
        m.eval()
        pred = B.FlowRegPredictor(m, 1, self.device, seed=self.a.seed)
        return {"pred": pred, "net": X.Net3D("flowreg1", pred, m, self.device, targets, None), "info": info}

    # ---- fidelity gate
    def fidelity(self, sel):
        """Recompute the ED->ES flow of every explained (patient, model) with the loaded checkpoint (fp32) and compare its mean Dice with the stored
        row of results_test.csv. Raises a clear error if any |difference| exceeds the tolerance."""
        from evaluate import score
        rows, bad = [], []
        for s in sel:
            pid, k = s["patient"], s["fold"]
            d = self.cache.load(pid)
            geom = X.make_geometry(d["ed_gt"])
            for mk in self.models:
                tic = time.perf_counter()
                lm = self.load_model(k, mk, None)
                pred = lm["pred"]
                flow = pred(d["ed_img"], d["es_img"])
                dice = score(d, flow, pred.is3d, with_hd=False)[0]["dice_mean"]
                stored = float(self.rows[STORED[mk]][pid]["dice_mean"])
                tol = self.a.fidelity_tol
                if mk == "flowreg1" and getattr(self.a, "fidelity_tol_flowreg", None) is not None:
                    tol = self.a.fidelity_tol_flowreg
                r = {"patient": pid, "role": s["role"], "fold": k, "model": mk, "method": STORED[mk], "stored_dice": stored, "recomputed_dice": dice,
                     "abs_diff": abs(dice - stored), "tol": tol, "ok": abs(dice - stored) <= tol, "ckpt": str(lm["info"].get("ckpt"))}
                if mk in SR_MODELS:  # the explained function (my differentiable forward, explained slice) equals the stored predictor
                    net = lm["net"]
                    with torch.no_grad():
                        e1 = torch.from_numpy(d["ed_img"][geom.z])[None, None].to(self.device)
                        e2 = torch.from_numpy(d["es_img"][geom.z])[None, None].to(self.device)
                        u = net.final_flow(e1, e2)[0].cpu().numpy()
                    r["explained_slice_maxdiff_px"] = float(np.abs(u - flow[:2, geom.z]).max())
                self.flow_cache[(pid, mk)] = flow.astype(np.float32)
                self.T.add(f"fid:{mk}", time.perf_counter() - tic)
                rows.append(r)
                if not r["ok"]:
                    bad.append(r)
                log(f"fidelity {pid} {mk}: stored {100 * stored:.2f} recomputed {100 * dice:.2f} (|d| {abs(dice - stored):.4f}) {'ok' if r['ok'] else 'MISMATCH'}")
                del lm
        self.fid_rows = rows
        write_csv(self.root / "fidelity.csv", rows)
        if bad:
            raise RuntimeError("FIDELITY CHECK FAILED (|recomputed - stored| mean Dice above its tolerance): " +
                               "; ".join(f"{b['patient']}/{b['model']} stored {b['stored_dice']:.4f} vs {b['recomputed_dice']:.4f}" for b in bad) +
                               ". The loaded checkpoint / preprocessing / recipe is not the one that produced results_test.csv. Stopping.")
        return rows

    # ---- timing helper
    def tic(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter()

    def toc(self, t0):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter() - t0

    # ---- context
    def make_context(self, pid, d, geom):
        regions = X.region_masks(d["ed_gt"][geom.z])
        save_npz(self.mp(pid, "data", "ctx"), {"z": geom.z, "lv_c": geom.lv_c, "rv_c": geom.rv_c, "rv_source": geom.rv_source, "group": d["Group"],
                                                "query": geom.query, "targets": list(X.TARGETS)},
                 ed=d["ed_img"][geom.z], es=d["es_img"][geom.z], ed_gt=d["ed_gt"][geom.z], es_gt=d["es_gt"][geom.z], sector_map=geom.sector_map,
                 mask_sector3=geom.masks["sector3"], mask_sector0=geom.masks["sector0"], mask_myo=geom.masks["myo"], rx=geom.rx, ry=geom.ry,
                 reg_band=regions["band"], reg_outside=regions["outside"], ed_gt_volume_labels_present=np.unique(d["ed_gt"]))

    # ---- units: SEA-RAFT
    def unit_ig(self, pid, mk, net, x, geom, tag="x1ig", model_name=None):
        name = model_name or mk
        if self.done(pid, name, tag, self.targets):
            return
        ed, es = x[0][None, None], x[1][None, None]
        chk = net.detach_check(ed, es)
        if chk["maxdiff_nodetach"] >= DETACH_TOL:
            raise RuntimeError(f"{pid}/{mk}: forward without detach differs from the vendored forward by {chk['maxdiff_nodetach']:.2e} (>= {DETACH_TOL})")
        log(f"{pid}/{name} detach-check: copy(detach) vs vendored {chk['maxdiff_detach_copy']:.1e}, copy(no detach) vs vendored {chk['maxdiff_nodetach']:.1e}, "
            f"grad norm {chk['grad_norm_detach']:.3g} (detached) -> {chk['grad_norm_nodetach']:.3g} (no detach)")
        fn = net.target_fn(detach=False)
        res = {}
        for bname, base in (("zero", torch.zeros_like(x)), ("blur", X.gblur(x))):
            t0 = self.tic()
            res[bname] = X.ig_with_check(fn, x, base, self.steps, self.a.ig_batch, len(self.targets), IG_TOL, self.refine, progress=f"IG {pid}/{name}/{bname}")
            self.T.add(f"ig_pt:{name}", self.toc(t0), res[bname]["n_points"])
        for ki, tn in enumerate(self.targets):
            z, b = res["zero"], res["blur"]
            az, ab = z["attr"][ki].cpu().numpy(), b["attr"][ki].cpu().numpy()
            meta = {"patient": pid, "model": name, "target": tn, "z": geom.z, "detach_check": chk,
                    "zero": {"steps_used": int(z["steps_used"][ki]), "grid": z["grid"][ki], "rel_err": float(z["rel_err"][ki]), "rel_err_first": float(z["rel_err_first"][ki]),
                             "f_x": float(z["fx"][ki]), "f_b": float(z["fb"][ki]), "sum_ig": float(z["sum"][ki]), "grad_finite": bool(z["finite"])},
                    "blur": {"steps_used": int(b["steps_used"][ki]), "grid": b["grid"][ki], "rel_err": float(b["rel_err"][ki]), "rel_err_first": float(b["rel_err_first"][ki]),
                             "f_x": float(b["fx"][ki]), "f_b": float(b["fb"][ki]), "sum_ig": float(b["sum"][ki]), "grad_finite": bool(b["finite"])},
                    "baseline_primary": "zeros (both frames)", "baseline_sensitivity": "Gaussian blur sigma 5 px (both frames)",
                    "spearman_abs_ed": X.spearman(np.abs(az[0]), np.abs(ab[0])), "spearman_abs_es": X.spearman(np.abs(az[1]), np.abs(ab[1])),
                    "spearman_signed_ed": X.spearman(az[0], ab[0]), "spearman_signed_es": X.spearman(az[1], ab[1])}
            save_npz(self.mp(pid, name, tag, tn), meta, ig_ed=az[0], ig_es=az[1], ig_ed_blur=ab[0], ig_es_blur=ab[1])
        log(f"{pid}/{name} IG done: completeness rel. error (zero baseline) " + ", ".join(f"{t} {100 * float(res['zero']['rel_err'][i]):.1f}%" for i, t in enumerate(self.targets)))

    def unit_occ(self, pid, mk, fn, x, geom, ref_t=None):
        if self.done(pid, mk, "x2occ", self.targets):
            return
        batch = self.a.occ_batch
        while True:
            try:
                m, t0 = X.occlusion_map(fn, x, 8, self.stride, X.SIGMA_BLUR, batch, len(self.targets), self.T, f"occ_pass:{mk}", f"occlusion {pid}/{mk}")
                break
            except RuntimeError as e:
                if X._cuda_oom(e) and batch > 1:
                    torch.cuda.empty_cache()
                    batch //= 2
                    continue
                raise
        for ki, tn in enumerate(self.targets):
            meta = {"patient": pid, "model": mk, "target": tn, "z": geom.z, "t_original": float(t0[ki]), "patch": 8, "stride": self.stride, "sigma": X.SIGMA_BLUR,
                    "n_positions": len(X.occlusion_positions(x.shape[1], x.shape[2], 8, self.stride)),
                    "t_check_vs_stored_flow": (None if ref_t is None else float(abs(t0[ki] - ref_t[ki])))}
            save_npz(self.mp(pid, mk, "x2occ", tn), meta, occ=m[ki])

    def unit_corr(self, pid, mk, net, d, geom):
        if self.done(pid, mk, "x3corr", self.targets):
            return
        r = X.correlation_lookup(net, d["ed_img"][geom.z], d["es_img"][geom.z], geom.query)
        for tn in self.targets:
            v = r[tn]
            meta = {k: v[k] for k in v if k not in ("softmax", "softmax128", "raw")}
            meta.update({"patient": pid, "model": mk, "target": tn, "z": geom.z})
            save_npz(self.mp(pid, mk, "x3corr", tn), meta, softmax=v["softmax"], softmax128=v["softmax128"], raw=v["raw"])

    def unit_iter(self, pid, mk, net, d, geom):
        if self.done(pid, mk, "x4iter", self.targets):
            return
        from evaluate import score
        from .warp import flow2d_to_3d
        Z = d["ed_img"].shape[0]
        n_it = None
        per_it = None
        with torch.no_grad():
            for i0 in range(0, Z, self.a.eval_batch_size):
                e1 = torch.from_numpy(np.ascontiguousarray(d["ed_img"][i0:i0 + self.a.eval_batch_size]))[:, None].to(self.device)
                e2 = torch.from_numpy(np.ascontiguousarray(d["es_img"][i0:i0 + self.a.eval_batch_size]))[:, None].to(self.device)
                fl = net.run(e1, e2)
                if per_it is None:
                    n_it = len(fl)
                    per_it = [np.zeros((Z, 2) + tuple(d["ed_img"].shape[1:]), np.float32) for _ in fl]
                for j, f in enumerate(fl):
                    per_it[j][i0:i0 + e1.shape[0]] = f.cpu().numpy()
        dice = [float(score(d, flow2d_to_3d(per_it[j]), False, with_hd=False)[0]["dice_mean"]) for j in range(n_it)]
        u_z = np.stack([per_it[j][geom.z] for j in range(n_it)])  # (n_it,2,H,W)
        tt = net.targets(torch.from_numpy(u_z).to(self.device)).cpu().numpy()  # (n_it,K)
        for ki, tn in enumerate(self.targets):
            qx, qy = geom.query[tn]
            pos = np.stack([[qx + u_z[j, 0, qy, qx], qy + u_z[j, 1, qy, qx]] for j in range(n_it)])
            meta = {"patient": pid, "model": mk, "target": tn, "z": geom.z, "query": [qx, qy], "iteration_labels": ["init"] + [f"it{j}" for j in range(1, n_it)]}
            save_npz(self.mp(pid, mk, "x4iter", tn), meta, t_iter=tt[:, ki], dice_iter=np.array(dice), query_pos_iter=pos, u_slice_iter=u_z.astype(np.float16))

    def unit_unc(self, pid, mk, net, d, geom):
        if self.done(pid, mk, "x5unc", ["na"]):
            return
        from scipy import ndimage

        from .warp import warp2d
        Z, H, W = d["ed_img"].shape
        unc = np.zeros((Z, H, W), np.float32)
        alpha = np.zeros((Z, H, W), np.float32)
        res = np.zeros((Z, H, W), np.float32)
        with torch.no_grad():
            for i0 in range(0, Z, self.a.eval_batch_size):
                sl = slice(i0, i0 + self.a.eval_batch_size)
                e1 = torch.from_numpy(np.ascontiguousarray(d["ed_img"][sl]))[:, None].to(self.device)
                e2 = torch.from_numpy(np.ascontiguousarray(d["es_img"][sl]))[:, None].to(self.device)
                fl, inf = net.run(e1, e2, infos=True)
                u, al = X.uncertainty_from_info(inf[-1], net.model.args, net.scale)
                u = torch.nn.functional.interpolate(u[:, None], size=(H, W), mode="area")[:, 0]
                al = torch.nn.functional.interpolate(al[:, None], size=(H, W), mode="area")[:, 0]
                w = warp2d(e2, fl[-1])
                unc[sl], alpha[sl], res[sl] = u.cpu().numpy(), al.cpu().numpy(), (e1 - w).abs()[:, 0].cpu().numpy()
        heart = np.stack([ndimage.distance_transform_edt(~(d["ed_gt"][z] == 2)) <= 5 if (d["ed_gt"][z] == 2).any() else np.zeros((H, W), bool) for z in range(Z)])
        z = geom.z
        meta = {"patient": pid, "model": mk, "z": z, "formula": "E|dev| = pi1*1 + pi0*exp(log_b0) (see sa.xai_core.uncertainty_from_info), 128-grid pixels",
                "use_var": bool(getattr(net.model.args, "use_var", False)), "var_max": float(net.model.args.var_max), "var_min": float(net.model.args.var_min),
                "spearman_slice": X.spearman(unc[z][heart[z]], res[z][heart[z]]), "spearman_volume": X.spearman(unc[heart], res[heart]),
                "n_pixels_slice": int(heart[z].sum()), "n_pixels_volume": int(heart.sum()),
                "unc_mean_in_heart": float(unc[heart].mean()), "unc_mean_outside": float(unc[~heart].mean()), "alpha_mean_in_heart": float(alpha[heart].mean())}
        save_npz(self.mp(pid, mk, "x5unc", "na"), meta, unc=unc[z], alpha=alpha[z], residual=res[z], heart_band=heart[z])

    def unit_jac(self, pid, mk, geom):
        if self.done(pid, mk, "x6jac", ["na"]):
            return
        fl = self.flow_cache[(pid, mk)]
        det = X.det_f_2d(fl[:2, geom.z])
        myo = geom.masks["myo"]
        save_npz(self.mp(pid, mk, "x6jac", "na"), {"patient": pid, "model": mk, "z": geom.z, "pct_folded_slice": float(100 * (det <= 0).mean()),
                                                    "n_folded_in_myo": int(((det <= 0) & myo).sum()), "det_min": float(det.min()), "det_max": float(det.max())}, det=det)

    def unit_slices(self, pid, mk, pred, d, geom, targets):
        if self.done(pid, mk, "slices", ["na"]):
            return
        infl, t0 = X.slice_influence(pred, d["ed_img"], d["es_img"], geom.z, targets, self.device)
        save_npz(self.mp(pid, mk, "slices", "na"), {"patient": pid, "model": mk, "z": geom.z, "targets": list(X.TARGETS), "t_original": t0}, influence=infl)

    def _ig_3d_run(self, net, x, separate):
        fn = net.vol_fn_diff()
        res = {}
        for bname, base in (("zero", torch.zeros_like(x)), ("blur", X.gblur(x))):
            t0 = self.tic()
            res[bname] = X.ig_with_check(fn, x, base, self.steps, 1, len(self.targets), IG_TOL, self.refine, separate_forward=separate,
                                         progress=f"IG {net.kind}/{bname}")
            self.T.add(f"ig_pt:{net.kind}", self.toc(t0), res[bname]["n_points"])
        return res

    # ---- 3D-model gradient (CorrMLP)
    def unit_ig_3d(self, pid, mk, lm, d, geom):
        if self.done(pid, mk, "x1ig", self.targets):
            return
        net = lm["net"]
        net.z = geom.z
        x = torch.from_numpy(np.stack([d["ed_img"], d["es_img"]])).to(self.device)  # (2,Z,H,W)
        res, err = None, None
        try:
            res = self._ig_3d_run(net, x, separate=False)
        except Exception as e0:  # noqa: BLE001
            err = e0
            if X._cuda_oom(e0):  # the plain backward does not fit: same weights with activation checkpointing, one forward per target
                log(f"{pid}/{mk}: CUDA OOM in the plain backward; retrying with activation checkpointing")
                try:
                    torch.cuda.empty_cache()
                    from . import baselines as B
                    m = B.build_corrmlp(self.device, use_checkpoint=True)
                    m.load_state_dict(torch.load(lm["info"]["ckpt"], map_location=self.device))
                    m.eval()
                    for p_ in m.parameters():
                        p_.requires_grad_(False)
                    net.model = m
                    res, err = self._ig_3d_run(net, x, separate=True), None
                except Exception as e1:  # noqa: BLE001
                    err = e1
        if res is None:  # gradients unavailable: recorded, the other views of this model still run
            msg = f"{type(err).__name__}: {err}"
            log(f"!!! {pid}/{mk} integrated gradients unavailable: {msg[:300]}")
            for tn in self.targets:
                save_npz(self.mp(pid, mk, "x1ig", tn), {"patient": pid, "model": mk, "target": tn, "unavailable": msg[:500]})
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
            return
        for ki, tn in enumerate(self.targets):
            z, b = res["zero"], res["blur"]
            az, ab = z["attr"][ki].cpu().numpy(), b["attr"][ki].cpu().numpy()  # (2,Z,H,W)
            zz = geom.z
            tot = np.abs(az).sum(axis=(0, 2, 3))
            meta = {"patient": pid, "model": mk, "target": tn, "z": zz,
                    "zero": {"steps_used": int(z["steps_used"][ki]), "grid": z["grid"][ki], "rel_err": float(z["rel_err"][ki]), "rel_err_first": float(z["rel_err_first"][ki]), "f_x": float(z["fx"][ki]),
                             "f_b": float(z["fb"][ki]), "sum_ig": float(z["sum"][ki]), "grad_finite": bool(z["finite"])},
                    "blur": {"steps_used": int(b["steps_used"][ki]), "grid": b["grid"][ki], "rel_err": float(b["rel_err"][ki]), "rel_err_first": float(b["rel_err_first"][ki]), "f_x": float(b["fx"][ki]),
                             "f_b": float(b["fb"][ki]), "sum_ig": float(b["sum"][ki]), "grad_finite": bool(b["finite"])},
                    "baseline_primary": "zeros (both volumes)", "baseline_sensitivity": "Gaussian blur sigma 5 px in-plane (both volumes)",
                    "grad_nonzero": bool(np.abs(az).sum() > 0),
                    "share_abs_on_explained_slice": float(tot[zz] / max(tot.sum(), 1e-30)),
                    "spearman_abs_ed": X.spearman(np.abs(az[0, zz]), np.abs(ab[0, zz])), "spearman_abs_es": X.spearman(np.abs(az[1, zz]), np.abs(ab[1, zz])),
                    "spearman_signed_ed": X.spearman(az[0, zz], ab[0, zz]), "spearman_signed_es": X.spearman(az[1, zz], ab[1, zz])}
            save_npz(self.mp(pid, mk, "x1ig", tn), meta, ig_ed=az[0, zz], ig_es=az[1, zz], ig_ed_blur=ab[0, zz], ig_es_blur=ab[1, zz], slice_abs_share=tot / max(tot.sum(), 1e-30))
        log(f"{pid}/{mk} IG done: completeness rel. error (zero baseline) " + ", ".join(f"{t} {100 * float(res['zero']['rel_err'][i]):.1f}%" for i, t in enumerate(self.targets)))

    # ---- one patient
    def run_patient(self, s):
        pid, k = s["patient"], s["fold"]
        t_pat = time.perf_counter()
        d = self.cache.load(pid)
        geom = X.make_geometry(d["ed_gt"])
        self.make_context(pid, d, geom)
        targets = X.TargetSet(geom, self.device)
        x = torch.from_numpy(np.stack([d["ed_img"][geom.z], d["es_img"][geom.z]])).to(self.device)
        for mk in self.models:
            log(f"=== {pid} ({s['role']}, fold {k}) model {mk}")
            tf = time.perf_counter()
            lm = self.load_model(k, mk, targets)
            net, pred = lm["net"], lm["pred"]
            if mk in SR_MODELS:
                ref_t = targets(torch.from_numpy(self.flow_cache[(pid, mk)][:2, geom.z])[None].to(self.device))[0].cpu().numpy()
                self.unit_ig(pid, mk, net, x, geom)
                self.unit_occ(pid, mk, net.target_fn(detach=False), x, geom, ref_t)
                tf = time.perf_counter()
                self.unit_corr(pid, mk, net, d, geom)
                self.unit_iter(pid, mk, net, d, geom)
                self.unit_unc(pid, mk, net, d, geom)
                if mk in ("ft", "Bstar"):
                    self.unit_jac(pid, mk, geom)
                if mk == "Bstar":
                    self.unit_slices(pid, mk, pred, d, geom, targets)  # SEA-RAFT reference line (zero by construction, verified numerically)
                self.T.add(f"fixed:{mk}", time.perf_counter() - tf)
            else:
                net.z = geom.z
                ref_t = targets(torch.from_numpy(self.flow_cache[(pid, mk)][:2, geom.z])[None].to(self.device))[0].cpu().numpy()
                if mk == "corrmlp" and CORRMLP_IG:
                    self.unit_ig_3d(pid, mk, lm, d, geom)
                self.unit_occ(pid, mk, net.slice_fn(d["ed_img"], d["es_img"]), x, geom, ref_t)
                tf = time.perf_counter()
                if mk == "corrmlp":
                    self.unit_jac(pid, mk, geom)
                t0 = self.tic()
                if not self.done(pid, mk, "slices", ["na"]):
                    self.unit_slices(pid, mk, pred, d, geom, targets)
                    self.T.add(f"slice_pass:{mk}", self.toc(t0), d["ed_img"].shape[0] + 1)
                self.T.add(f"fixed:{mk}", time.perf_counter() - tf)
            del lm, net, pred
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
        self.T.add("patient_wall", time.perf_counter() - t_pat)

    # ---- sanity check: model randomisation
    def sanity(self, sel):
        done = []
        for s in sel:
            if s["role"] not in ("NOR", "MINF"):
                continue
            pid, k = s["patient"], s["fold"]
            if self.done(pid, "Bstar_rand", "x1ig", self.targets):
                done.append(pid)
                continue
            if not self.done(pid, "Bstar", "x1ig", self.targets):
                continue
            d = self.cache.load(pid)
            geom = X.make_geometry(d["ed_gt"])
            targets = X.TargetSet(geom, self.device)
            info = self.ckpt_info(k, "Bstar")
            t0 = self.tic()
            from .searaft import build_model
            torch.manual_seed(0)  # fixed seed; the module's default init (weights not loaded)
            model = build_model(info["base"], device=self.device, load_weights=False)
            net = X.SRNet(model, info["scale"], info["recipe"].get("iters"), self.device, targets)
            self.T.add("rand_build", self.toc(t0))
            x = torch.from_numpy(np.stack([d["ed_img"][geom.z], d["es_img"][geom.z]])).to(self.device)
            t0 = self.tic()
            r = X.ig_with_check(net.target_fn(False), x, torch.zeros_like(x), self.steps, self.a.ig_batch, len(self.targets), IG_TOL, False)
            self.T.add("ig_pt:rand", self.toc(t0), r["n_points"])
            for ki, tn in enumerate(self.targets):
                tr, _ = load_npz(self.mp(pid, "Bstar", "x1ig", tn))
                a_ed, a_es = r["attr"][ki][0].cpu().numpy(), r["attr"][ki][1].cpu().numpy()
                m = {"patient": pid, "model": "Bstar_rand", "target": tn, "seed": 0, "init": "RAFT(args) default init, weights not loaded",
                     "completeness_rel_err": float(r["rel_err"][ki]), "f_x": float(r["fx"][ki]), "f_b": float(r["fb"][ki]), "finite": bool(r["finite"]),
                     "spearman_abs_ed": X.spearman(np.abs(tr["ig_ed"]), np.abs(a_ed)), "spearman_abs_es": X.spearman(np.abs(tr["ig_es"]), np.abs(a_es)),
                     "spearman_abs_both": X.spearman(np.abs(tr["ig_ed"]) + np.abs(tr["ig_es"]), np.abs(a_ed) + np.abs(a_es)),
                     "ssim_ed": X.ssim(X.norm_for_ssim(tr["ig_ed"]), X.norm_for_ssim(a_ed)), "ssim_es": X.ssim(X.norm_for_ssim(tr["ig_es"]), X.norm_for_ssim(a_es)),
                     "ssim_both": X.ssim(X.norm_for_ssim(np.abs(tr["ig_ed"]) + np.abs(tr["ig_es"])), X.norm_for_ssim(np.abs(a_ed) + np.abs(a_es))),
                     "ssim_note": "maps of |IG| normalised by their 99th percentile and clipped to [0,1] before SSIM"}
                save_npz(self.mp(pid, "Bstar_rand", "x1ig", tn), m, ig_ed=a_ed, ig_es=a_es)
            done.append(pid)
            log(f"sanity {pid}: Spearman |IG| trained vs random (sector3, ED) "
                f"{load_meta(self.mp(pid, 'Bstar_rand', 'x1ig', 'sector3'))['spearman_abs_ed']:.3f}")
        return done

    # ---- aggregation into the CSV outputs
    def aggregate(self):
        P = {s["patient"]: s for s in self.patients}
        ig, quant, corr, it, unc, sanity, sl = [], [], [], [], [], [], []
        for pid, s in P.items():
            cp = self.mp(pid, "data", "ctx")
            if not cp.exists():
                continue
            ctx, _ = load_npz(cp)
            regions = {"myo": ctx["mask_myo"], "band": ctx["reg_band"], "outside": ctx["reg_outside"]}
            for mk in self.models + ["Bstar_rand"]:
                for tn in self.targets:
                    f = self.mp(pid, mk, "x1ig", tn)
                    if f.exists() and not (mk == "corrmlp" and not CORRMLP_IG):  # CorrMLP IG skipped (see CORRMLP_IG); ignore stale files
                        arr, m = load_npz(f)
                        if mk == "Bstar_rand":
                            sanity.append({"patient": pid, "role": s["role"], "target": tn, **{k: v for k, v in m.items() if k in (
                                "spearman_abs_ed", "spearman_abs_es", "spearman_abs_both", "ssim_ed", "ssim_es", "ssim_both", "completeness_rel_err", "finite")}})
                            continue
                        if "unavailable" in m:
                            ig.append({"patient": pid, "role": s["role"], "model": mk, "target": tn, "unavailable": m["unavailable"]})
                            continue
                        dc = m.get("detach_check", {})
                        ig.append({"patient": pid, "role": s["role"], "model": mk, "target": tn,
                                   "steps": m["zero"]["steps_used"], "grid_zero": m["zero"].get("grid"), "rel_err_zero": m["zero"]["rel_err"], "rel_err_zero_first": m["zero"]["rel_err_first"],
                                   "complete_ok_zero": m["zero"]["rel_err"] <= IG_TOL, "f_x": m["zero"]["f_x"], "f_b_zero": m["zero"]["f_b"], "sum_ig_zero": m["zero"]["sum_ig"],
                                   "grad_finite": m["zero"]["grad_finite"], "steps_blur": m["blur"]["steps_used"], "grid_blur": m["blur"].get("grid"), "rel_err_blur": m["blur"]["rel_err"],
                                   "complete_ok_blur": m["blur"]["rel_err"] <= IG_TOL, "spearman_abs_ed_zero_vs_blur": m["spearman_abs_ed"],
                                   "spearman_abs_es_zero_vs_blur": m["spearman_abs_es"], "spearman_signed_ed_zero_vs_blur": m["spearman_signed_ed"],
                                   "spearman_signed_es_zero_vs_blur": m["spearman_signed_es"], "detach_copy_vs_vendored_maxdiff": dc.get("maxdiff_detach_copy"),
                                   "nodetach_vs_vendored_maxdiff": dc.get("maxdiff_nodetach"), "grad_norm_detached": dc.get("grad_norm_detach"),
                                   "grad_norm_not_detached": dc.get("grad_norm_nodetach"), "share_abs_on_explained_slice_3d": m.get("share_abs_on_explained_slice")})
                        for vname, mp_ in (("ig_ed", arr["ig_ed"]), ("ig_es", arr["ig_es"]), ("ig_sum", np.abs(arr["ig_ed"]) + np.abs(arr["ig_es"]))):
                            quant.append({"patient": pid, "role": s["role"], "model": mk, "view": vname, "target": tn, **X.attribution_shares(mp_, regions)})
                    f = self.mp(pid, mk, "x2occ", tn)
                    if f.exists():
                        arr, m = load_npz(f)
                        quant.append({"patient": pid, "role": s["role"], "model": mk, "view": "occlusion", "target": tn, **X.attribution_shares(arr["occ"], regions)})
                    f = self.mp(pid, mk, "x3corr", tn)
                    if f.exists():
                        m = load_meta(f)
                        corr.append({"patient": pid, "role": s["role"], "model": mk, "target": tn, **{k: m[k] for k in (
                            "entropy", "entropy_norm", "entropy_z", "entropy_z_norm", "peak_zscore", "dist_peak_match", "dist_softpeak_match", "dist_localpeak_match")},
                            "peak_x": m["peak"][0], "peak_y": m["peak"][1], "match_x": m["match"][0], "match_y": m["match"][1], "query_x": m["query"][0], "query_y": m["query"][1]})
                    f = self.mp(pid, mk, "x4iter", tn)
                    if f.exists():
                        arr, m = load_npz(f)
                        for j in range(len(arr["t_iter"])):
                            it.append({"patient": pid, "role": s["role"], "model": mk, "target": tn, "iteration": j, "label": m["iteration_labels"][j],
                                       "t_px": float(arr["t_iter"][j]), "dice_mean": float(arr["dice_iter"][j]), "pos_x": float(arr["query_pos_iter"][j, 0]),
                                       "pos_y": float(arr["query_pos_iter"][j, 1])})
                f = self.mp(pid, mk, "x5unc", "na")
                if f.exists():
                    m = load_meta(f)
                    unc.append({"patient": pid, "role": s["role"], "model": mk, **{k: m[k] for k in (
                        "spearman_slice", "spearman_volume", "n_pixels_slice", "n_pixels_volume", "unc_mean_in_heart", "unc_mean_outside", "alpha_mean_in_heart", "use_var")}})
                f = self.mp(pid, mk, "slices", "na")
                if f.exists():
                    arr, m = load_npz(f)
                    inf = arr["influence"]
                    for zz in range(inf.shape[0]):
                        for ki, tn in enumerate(self.targets):
                            sl.append({"patient": pid, "role": s["role"], "model": mk, "target": tn, "z_prime": zz, "dist": abs(zz - m["z"]),
                                       "delta_t": float(inf[zz, ki]), "abs_delta_t": float(abs(inf[zz, ki]))})
        write_csv(self.root / "ig_checks.csv", ig)
        write_csv(self.root / "quant.csv", quant)
        qm = {}
        for r in quant:
            qm.setdefault((r["model"], r["view"], r["target"]), []).append(r)
        write_csv(self.root / "quant_mean.csv", [{"model": k[0], "view": k[1], "target": k[2], "n_patients": len(v),
                                                  **{c: float(np.nanmean([r[c] for r in v])) for c in ("in_myo", "in_band", "outside")}} for k, v in qm.items()])
        write_csv(self.root / "correlation_stats.csv", corr)
        write_csv(self.root / "iterations.csv", it)
        write_csv(self.root / "uncertainty_stats.csv", unc)
        write_csv(self.root / "sanity.csv", sanity)
        write_csv(self.root / "slice_influence.csv", sl)
        self.agg = {"ig": ig, "quant": quant, "corr": corr, "iter": it, "unc": unc, "sanity": sanity, "slices": sl, "quant_mean": qm}
        return self.agg

    # ---- ETA
    def estimate_full(self, n_patients=6, n_sanity=2):
        """Seconds of the full run from the MEASURED per-unit timings (smoke): IG per interpolation point, occlusion per forward pass, slice influence
        per forward, small fixed units per (patient, model), fidelity per (patient, model), model randomisation per run.
        IG point counts of the full run (per map): no refinement = 2 baselines x 67 points; refinement ladder (uniform 64 -> graded 64 -> 128 -> 256) = 524 points
        per baseline. Returns (expected total, parts, lower bound, upper bound): expected = ladder needed for the zero baseline only (the zero baseline is the
        one that is hard for these networks), lower = no refinement anywhere, upper = ladder for both baselines."""
        T = self.T
        pu = lambda k: T.per_unit(k)  # noqa: E731
        n_occ = len(X.occlusion_positions(128, 128, 8, 4))
        base, ladder = 67, 67 + 67 + 131 + 259
        pts = {"lo": 2 * base, "exp": ladder + base, "hi": 2 * ladder}
        out = {}
        for key, npts in pts.items():
            tot, parts = 0.0, {}
            for mk in self.models:
                c = 0.0
                if pu(f"ig_pt:{mk}") is not None:
                    c += npts * pu(f"ig_pt:{mk}")
                if pu(f"occ_pass:{mk}") is not None:
                    c += n_occ * pu(f"occ_pass:{mk}")
                if pu(f"slice_pass:{mk}") is not None:
                    c += 33 * pu(f"slice_pass:{mk}")
                c += (pu(f"fixed:{mk}") or 0.0) + (pu(f"fid:{mk}") or 0.0)
                parts[mk] = c * n_patients
                tot += c * n_patients
            san = n_sanity * ((pu("rand_build") or 0.0) + (pu("ig_pt:rand") or 0.0) * base)
            parts["sanity"] = san
            out[key] = (tot + san, parts)
        return out["exp"][0], out["exp"][1], out["lo"][0], out["hi"][0]

    # ---- driver
    def run(self):
        env = env_info(self.device)
        (self.root / "env.txt").write_text(env + f"\nlabel: {self.label}\nseed: {self.a.seed}\n", encoding="utf-8")
        sel = self.pick_patients()
        ck = {}
        for s in sel:
            ck[s["patient"]] = {mk: {k: str(v) for k, v in self.ckpt_info(s["fold"], mk).items() if k in ("ckpt", "base", "scale", "lam", "source")} for mk in self.models}
        write_json(self.root / "checkpoints.json", ck)
        log("checkpoints:\n" + json.dumps(ck, indent=1))
        self.notify(f"START {'SMOKE ' if self.smoke else ''}xai: {len(sel)} patients, models {self.models}, IG steps {self.steps}, occlusion stride {self.stride}", "START")
        try:
            self.fidelity(sel)
            n = len(sel)
            bar = tqdm(enumerate(sel), total=n, desc="patients", leave=True)
            for i, s in bar:
                t0 = time.time()
                self.run_patient(s)
                el = time.time() - self.t_start
                bar.set_postfix(elapsed=fmt_secs(el), eta=fmt_secs(el / (i + 1) * (n - i - 1)))
                if not self.smoke:
                    eta = el / (i + 1) * (n - i - 1) + (self.T.per_unit("rand_build") or 0) * 2 + 60
                    self.notify(f"patient {i + 1}/{n} done ({s['patient']}, {s['role']}) in {fmt_secs(time.time() - t0)}; elapsed {fmt_secs(el)}; ETA ~{fmt_secs(eta)}", "patient done")
                log(f"patient {i + 1}/{n} done in {fmt_secs(time.time() - t0)}")
                write_json(self.root / "timings.json", self.T.to_dict())
            self.sanity(sel)
            self.aggregate()
            write_json(self.root / "timings.json", self.T.to_dict())
            fig_msg = self.render()
            from .xai_report import write_summary
            write_summary(self, sel, fig_msg)
            if self.smoke:
                msg = self.smoke_report(len(sel))
                self.notify(msg, "SMOKE DONE")
            else:
                self.notify(self.end_message(), "END")
        except Exception as e:  # noqa: BLE001
            import traceback
            log("!!! ERROR " + traceback.format_exc())
            self.notify(f"ERROR {type(e).__name__}: {str(e)[:400]}", "ERROR")
            raise

    def render(self):
        try:
            import render_xai_figures as R
            R.render_all(self.root)
            return "figures rendered"
        except Exception as e:  # noqa: BLE001
            import traceback
            log("!!! figure rendering failed: " + traceback.format_exc())
            return f"FIGURE RENDERING FAILED: {type(e).__name__}: {e}"

    def smoke_report(self, n_pat):
        tot, parts, lo, hi = self.estimate_full()
        lines = ["measured per-unit timings (this smoke run, device %s):" % self.device]
        for k in sorted(self.T.data):
            if k.startswith(("ig_pt", "occ_pass", "slice_pass", "fixed", "fid", "rand_build")):
                u = self.T.per_unit(k)
                lines.append(f"  {k:<18s} {u:9.3f} s per unit  ({self.T.data[k][1]} units)")
        lines.append("ESTIMATED FULL RUN (6 patients, occlusion 961 passes, IG 64 steps, sanity on 2 patients), from the measured units above:")
        for k, v in parts.items():
            lines.append(f"  {k:<10s} {fmt_secs(v)}")
        lines.append(f"  EXPECTED TOTAL ~{fmt_secs(tot)}  (assumes the zero-baseline IG needs the refinement ladder 64 uniform -> 64 graded -> 128 -> 256 intervals, "
                     f"the blur baseline does not; range {fmt_secs(lo)} (no refinement anywhere) .. {fmt_secs(hi)} (ladder for both baselines))")
        txt = "\n".join(lines)
        (self.root / "smoke_timings.txt").write_text(txt + "\n", encoding="utf-8")
        write_json(self.root / "smoke_timings.json", {"timings": self.T.to_dict(), "estimated_total_s": tot, "range_s": [lo, hi], "parts": parts})
        print(txt, flush=True)
        return f"SMOKE DONE ({n_pat} patient). Estimated full run ~{fmt_secs(tot)} (range {fmt_secs(lo)} - {fmt_secs(hi)})"

    def end_message(self):
        qm = self.agg["quant_mean"]
        g = lambda m, v: qm.get((m, v, "sector3"))  # noqa: E731
        def share(m, v):
            r = g(m, v)
            return "n/a" if not r else f"myo {100 * np.nanmean([x['in_myo'] for x in r]):.0f}% / band {100 * np.nanmean([x['in_band'] for x in r]):.0f}% / outside {100 * np.nanmean([x['outside'] for x in r]):.0f}%"
        san = self.agg["sanity"]
        s3 = [r for r in san if r["target"] == "sector3"]
        sn = ", ".join(f"{r['patient']}: rho {r['spearman_abs_ed']:.2f} ssim {r['ssim_ed']:.2f}" for r in s3) or "n/a"
        return (f"END xai in {fmt_secs(time.time() - self.t_start)}. |IG| shares (sector3, mean over {len({r['patient'] for r in self.agg['quant']})} patients): "
                f"Bstar {share('Bstar', 'ig_sum')} (CorrMLP IG skipped). Occlusion: Bstar {share('Bstar', 'occlusion')}; corrmlp {share('corrmlp', 'occlusion')}. "
                f"Sanity (trained vs random, ED): {sn}")
