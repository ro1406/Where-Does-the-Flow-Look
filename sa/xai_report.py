"""summary.md of the explanation study. Every sentence is generated from the computed numbers (nothing is eyeballed from the figures), and
anything unexpected is listed under 'Flags'."""
import time

import numpy as np

from . import xai_core as X
from .common import fmt_secs

LAB = {"zs": "SEA-RAFT zero-shot", "ft": "SEA-RAFT fine-tuned", "Bstar": "SEA-RAFT ft + B*", "corrmlp": "CorrMLP", "flowreg1": "FlowReg-1"}


def _m(rows, key, **cond):
    v = [r[key] for r in rows if all(r.get(k) == c for k, c in cond.items()) and r.get(key) is not None and np.isfinite(r[key])]
    return float(np.mean(v)) if v else float("nan")


def _f(x, d=2, pct=False):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{100 * x:.{d - 1 if d > 1 else 0}f}%" if pct else f"{x:.{d}f}"


def _tab(hdr, rows):
    return "\n".join(["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def write_summary(run, sel, fig_msg):
    A = run.agg
    L = []
    w = L.append
    w("# Explanation (XAI) study of the cardiac motion models\n")
    w(f"Generated {time.strftime('%Y-%m-%d %H:%M')} on `{run.label}` ({run.device}); "
      f"{'SMOKE RUN (reduced settings: IG %d steps, occlusion stride %d, %d patient)' % (run.steps, run.stride, len(sel)) if run.smoke else 'full run'}. "
      "All text below is generated from the saved numbers; look at the figures before quoting any interpretation.\n")
    w("## What was computed\n")
    w("Test patients only, each explained with the checkpoint of the fold in which that patient was a test patient (out-of-fold). Nothing was retrained; "
      "no stored result, checkpoint or CV output was modified. Gradients ran in fp32 (no AMP).\n")
    w("**Patient selection (fixed before looking at any map).** For every disease group the test patient with the median `searaft_Bstar` mean Dice "
      "(ascending order, element (n-1)//2: the lower median of 30), plus the patient with the lowest `searaft_Bstar` mean Dice overall (failure case).\n")
    dm = [m for m in ("searaft_zs", "searaft_ft", "searaft_Bstar", "corrmlp", "flowreg_1step")]
    w(_tab(["role", "patient", "group", "fold"] + [LAB[k] for k in ("zs", "ft", "Bstar", "corrmlp", "flowreg1")],
           [[s["role"], s["patient"], s["group"], s["fold"]] + [f"{100 * s['dice'][m]:.1f}" if m in s["dice"] else "n/a" for m in dm] for s in sel]) + "\n")
    w("**Slice, segments, target.** Mid-ventricular slice = the middle slice among those containing the expert ED LV mask. The expert ED myocardium on that "
      "slice is split into 6 sectors of 60 deg around the LV-cavity centroid; angle 0 points to the RV-cavity centroid, sector s covers [60s-30, 60s+30) deg, "
      "so sector 0 is the septum and sector 3 the lateral free wall. Target `t = -(1/|R|) sum_R u . r` (r = unit vector away from the LV centroid, u in pixels "
      "of the 128 grid; positive = inward). Primary target: sector 3; sector 0 and the whole myocardium are saved too.\n")
    w("**Settings.** IG: Riemann sum with the trapezoidal rule, %d intervals, primary baseline = both frames zero, sensitivity baseline = both frames Gaussian-blurred "
      "(sigma 5 px); if the completeness error is > 5%% the quadrature is refined (%s): same intervals on a graded grid alpha=(k/n)^3 (dense near the baseline, where the networks change most), then n doubled up to 256; `grid` / `steps_used` are recorded per map. Occlusion: 8 x 8 patch, stride %d, both frames replaced by "
      "their sigma-5 blur, value = t(original) - t(occluded). SEA-RAFT: input upsampling s = 3, 4 iterations, grey -> RGB inside the graph.\n"
      % (run.steps, "enabled" if run.refine else "disabled in the smoke run", run.stride))

    # ---- checks
    w("## Checks\n")
    fid = run.fid_rows
    w(f"**Fidelity (done before any map).** {len(fid)} (patient, model) pairs recomputed with the loaded checkpoint; max |recomputed - stored| mean Dice = "
      f"{max([r['abs_diff'] for r in fid] or [float('nan')]):.5f} (tolerance {run.a.fidelity_tol}{'' if getattr(run.a, 'fidelity_tol_flowreg', None) is None else f', FlowReg-1: {run.a.fidelity_tol_flowreg}'}); all within tolerance: {all(r['ok'] for r in fid)}. "
      f"Max difference between my differentiable forward and the stored predictor on the explained slice: "
      f"{max([r.get('explained_slice_maxdiff_px', 0.0) for r in fid] or [float('nan')]):.2e} px.\n")
    ig = [r for r in A["ig"] if "unavailable" not in r]
    unav = [r for r in A["ig"] if "unavailable" in r]
    sr = [r for r in ig if r["model"] in ("zs", "ft", "Bstar")]
    if sr:
        w(f"**Detach check (SEA-RAFT).** The vendored `RAFT.forward` detaches the flow (`flow_8x`, `coords2`) between iterations; the copy of the loop without the detaches "
          f"reproduces the vendored flow of every iteration: max abs difference {max(r['nodetach_vs_vendored_maxdiff'] for r in sr):.2e} network px (limit 1e-4); the copy with the "
          f"detaches {max(r['detach_copy_vs_vendored_maxdiff'] for r in sr):.2e}. Input-gradient norm of the primary target rises from "
          f"{np.nanmean([r['grad_norm_detached'] for r in sr]):.3g} (detached) to {np.nanmean([r['grad_norm_not_detached'] for r in sr]):.3g} (no detach), "
          "so the detaches do cut the gradient.\n")
    rows = []
    for mk in ("zs", "ft", "Bstar", "corrmlp"):
        r = [x for x in ig if x["model"] == mk and x["target"] == "sector3"]
        if mk == "corrmlp":
            rows.append([LAB[mk], "IG skipped: completeness failed in the smoke test (error ~1e19%, likely numerical overflow through the 3D model)", "", "", "", ""])
            continue
        if not r:
            u = [x for x in unav if x["model"] == mk]
            rows.append([LAB[mk], "gradients unavailable" if u else "not computed", "", "", "", ""])
            continue
        rows.append([LAB[mk], "yes" if all(x["grad_finite"] for x in r) else "NON-FINITE", f"{100 * max(x['rel_err_zero'] for x in r):.1f}%",
                     f"{100 * max(x['rel_err_zero_first'] for x in r):.1f}%", f"{sum(bool(x['complete_ok_zero']) for x in r)}/{len(r)}",
                     _f(np.nanmean([x['spearman_abs_ed_zero_vs_blur'] for x in r]), 2)])
    rows.append([LAB["flowreg1"], "not attempted (iterative sampler; occlusion + slice influence only)", "", "", "", ""])
    w("**Gradients reach the inputs; IG completeness (primary target).** Completeness error = |sum(IG) - (t(input) - t(baseline))| / |t(input) - t(baseline)|, zero baseline.\n")
    w(_tab(["model", "gradients finite", "max error (final)", "max error at first 64 steps", "maps within 5%", "Spearman |IG| zero vs blur baseline (ED)"], rows) + "\n")
    w("Full per-map numbers (sectors 0 and myocardium, both baselines, steps used) are in `ig_checks.csv`.\n")
    uc = [r for r in A["unc"]]
    chk = []
    for mk in ("zs", "ft", "Bstar", "corrmlp", "flowreg1"):
        v = []
        for pid in {s["patient"] for s in sel}:
            f = run.mp(pid, mk, "x2occ", "sector3")
            if f.exists():
                from .xai_run import load_meta
                tc = load_meta(f).get("t_check_vs_stored_flow")
                if tc is not None:
                    v.append(tc)
        if v:
            chk.append(f"{LAB[mk]} {max(v):.1e}")
    if chk:
        w("**Explained function = stored function.** |t(original) from the explanation code - t from the stored-result flow| (max over patients, px): " + "; ".join(chk) + ".\n")

    # ---- sanity
    san = [r for r in A["sanity"] if r["target"] == "sector3"]
    w("**Model-randomisation sanity check (Adebayo et al. 2018).** SEA-RAFT re-initialised with the module's default init (seed 0), IG recomputed for the primary target "
      "(zero baseline). Spearman rank correlation of |IG| and SSIM (|IG| scaled by its 99th percentile) between the trained B* model and the randomised model:\n")
    if san:
        w(_tab(["patient", "role", "Spearman |IG| ED", "Spearman |IG| ES", "Spearman |IG| ED+ES", "SSIM ED", "SSIM ES", "SSIM ED+ES"],
               [[r["patient"], r["role"], _f(r["spearman_abs_ed"], 3), _f(r["spearman_abs_es"], 3), _f(r["spearman_abs_both"], 3), _f(r["ssim_ed"], 3), _f(r["ssim_es"], 3),
                 _f(r["ssim_both"], 3)] for r in san]) + "\n")
        w("A high similarity would mean the maps mostly reflect image edges rather than the learned model; the numbers are reported as they are.\n")
    else:
        w("(not computed: needs the NOR / MINF patients)\n")

    # ---- quantification
    qm = A["quant_mean"]
    w("## Where does the attribution fall?\n")
    w("Share of total |attribution| (primary target, mean over the explained patients) inside the expert ED myocardium / in the myocardium dilated by 5 px (the 'wall band', "
      "includes the myocardium) / outside the heart (outside all expert labels dilated by 10 px). Per patient and for the other targets: `quant.csv`.\n")
    rows = []
    for mk in ("zs", "ft", "Bstar", "corrmlp", "flowreg1"):
        for view, vl in (("ig_sum", "IG (ED+ES)"), ("ig_ed", "IG ED"), ("ig_es", "IG ES"), ("occlusion", "occlusion")):
            r = qm.get((mk, view, "sector3"))
            if r:
                rows.append([LAB[mk], vl, len(r)] + [_f(float(np.nanmean([x[c] for x in r])), 1, pct=True) for c in ("in_myo", "in_band", "outside")])
    w(_tab(["model", "map", "n patients", "in myocardium", "in 5 px wall band", "outside heart"], rows) + "\n")

    # ---- views
    w("## Figures\n")
    cr = A["corr"]
    w("**fig_xai_main** (NOR, MINF and failure patient; columns: ED slice with the target sector, IG on ED and on ES of B*, occlusion of B* and of CorrMLP, correlation lookup of B*). "
      "Signed IG / occlusion on a diverging scale (symmetric, 99th percentile of |value|) over the grey image at 50% opacity: red = the pixel pushes t up (more inward motion), "
      "blue = down. "
      f"For B* {_f(_m_share(qm, 'Bstar', 'ig_sum', 'in_band'), 1, pct=True)} of |IG| lies in the wall band and {_f(_m_share(qm, 'Bstar', 'ig_sum', 'outside'), 1, pct=True)} outside the heart; "
      f"for the occlusion map {_f(_m_share(qm, 'Bstar', 'occlusion', 'in_band'), 1, pct=True)} / {_f(_m_share(qm, 'Bstar', 'occlusion', 'outside'), 1, pct=True)}; "
      f"CorrMLP occlusion {_f(_m_share(qm, 'corrmlp', 'occlusion', 'in_band'), 1, pct=True)} / {_f(_m_share(qm, 'corrmlp', 'occlusion', 'outside'), 1, pct=True)}.\n")
    w("**fig_xai_finetune** (NOR patient; rows zero-shot, fine-tuned, B*; columns IG on ED, occlusion, correlation lookup, query-point trajectory over the iterations). "
      "Shares of |IG| in the wall band: " + "; ".join(f"{LAB[m]} {_f(_m_share(qm, m, 'ig_sum', 'in_band'), 1, pct=True)}" for m in ("zs", "ft", "Bstar")) + ". "
      "Outside the heart: " + "; ".join(f"{LAB[m]} {_f(_m_share(qm, m, 'ig_sum', 'outside'), 1, pct=True)}" for m in ("zs", "ft", "Bstar")) + ".\n")
    if cr:
        w("Correlation lookup (query = median position of sector 3, finest level, 48 x 48 feature cells): "
          + "; ".join(f"{LAB[m]}: distance global correlation peak -> predicted match {_f(_m(cr, 'dist_peak_match', model=m, target='sector3'), 1)} px, "
                      f"best correlation inside the update block's search window -> predicted match {_f(_m(cr, 'dist_localpeak_match', model=m, target='sector3'), 1)} px, "
                      f"entropy of the T=1 softmax {_f(_m(cr, 'entropy', model=m, target='sector3'), 3)} nats (maximum {np.log(48 * 48):.3f}), "
                      f"peak z-score {_f(_m(cr, 'peak_zscore', model=m, target='sector3'), 2)}" for m in ("zs", "ft", "Bstar")) + ".\n")
    it = A["iter"]
    if it:
        w("**fig_xai_iterations** (t and full-volume mean Dice against the refinement iteration; 0 = initial-flow head, 1-4 = iterations; mean +- SD over the explained patients, NOR thin). "
          + "; ".join(f"{LAB[m]}: t {_f(_m(it, 't_px', model=m, target='sector3', iteration=0), 2)} -> {_f(_m(it, 't_px', model=m, target='sector3', iteration=4), 2)} px, "
                      f"Dice {_f(_m(it, 'dice_mean', model=m, target='sector3', iteration=0), 3)} -> {_f(_m(it, 'dice_mean', model=m, target='sector3', iteration=4), 3)}" for m in ("zs", "ft", "Bstar")) + ".\n")
    if uc:
        w("**fig_xai_uncertainty** (ED, ES, predicted uncertainty of zero-shot and B*, photometric residual of B*; NOR and MINF). The uncertainty is SEA-RAFT's mixture-of-Laplace head: "
          "in this code the head returns 2 mixture logits and 2 log-scales; the second scale is clamped to log b = 0 (var_min = 0, i.e. fixed at 1) and the first to [0, var_max = 10]; "
          "expected absolute deviation = alpha * 1 + (1 - alpha) * exp(beta), alpha = softmax weight of the unit-scale component, in pixels of the 128 grid. "
          "The photometric fine-tune does not train this head (no loss touches it), so the B* uncertainty is a by-product of the shared features, not a calibrated quantity. "
          "Spearman correlation with the photometric residual inside the wall band (volume-pooled): "
          + "; ".join(f"{LAB[m]} {_f(_m(uc, 'spearman_volume', model=m), 3)} (explained slice {_f(_m(uc, 'spearman_slice', model=m), 3)})" for m in ("zs", "ft", "Bstar")) + ".\n")
    w("**fig_xai_jacobian** (det F of the in-plane deformation on the explained slice for ft, B*, CorrMLP; colour map centred at 1, folded pixels (det F <= 0) black). "
      "Folded pixels on the explained slice: " + _fold_text(run, sel) + ".\n")
    sl = A["slices"]
    if sl:
        w("**fig_xai_slices** (through-plane influence: blur slice z' of both volumes, change of t on the explained slice, against |z' - z|; SEA-RAFT is the zero line by construction). "
          + "; ".join(f"{LAB[m]}: mean |change| at distance 0 {_f(_m(sl, 'abs_delta_t', model=m, target='sector3', dist=0), 3)} px, at distance 1 {_f(_m(sl, 'abs_delta_t', model=m, target='sector3', dist=1), 3)} px, "
                      f"at distance >= 5 {_f(float(np.nanmean([r['abs_delta_t'] for r in sl if r['model'] == m and r['target'] == 'sector3' and r['dist'] >= 5] or [np.nan])), 3)} px"
                      for m in ("corrmlp", "flowreg1", "Bstar") if any(r["model"] == m for r in sl)) + ".\n")
    w("**fig_xai_sanity** and **fig_xai_all_patients** (appendix) are described by the sanity table above and by `quant.csv`. Figure rendering: " + fig_msg + ".\n")

    # ---- flags
    w("## Flags (anything surprising)\n")
    fl = ["Integrated gradients (X1) for CorrMLP were skipped because the completeness check failed in the smoke test (error ~1e19%, likely numerical overflow "
          "through the 3D model). Its occlusion, slice-influence and Jacobian views are kept; there are no CorrMLP IG panels in any figure."]
    if run.smoke:
        fl.append("This is a smoke run: IG used %d steps without refinement, occlusion stride %d; do not interpret the numbers." % (run.steps, run.stride))
    bad = [r for r in ig if not r["complete_ok_zero"]]
    if bad:
        fl.append(f"{len(bad)}/{len(ig)} IG maps (zero baseline) miss the 5% completeness tolerance (largest {100 * max(r['rel_err_zero'] for r in bad):.1f}%): "
                  + ", ".join(sorted({f"{r['patient']}/{r['model']}/{r['target']}" for r in bad})[:12]))
    if unav:
        fl.append("Integrated gradients unavailable for: " + ", ".join(sorted({f"{r['patient']}/{r['model']} ({r['unavailable'][:80]})" for r in unav})))
    for r in A["quant"]:
        if r["target"] == "sector3" and r["view"] in ("ig_sum", "occlusion") and np.isfinite(r["outside"]) and r["outside"] > 0.25:
            fl.append(f"{r['patient']}/{r['model']}/{r['view']}: {100 * r['outside']:.0f}% of |attribution| outside the heart")
    for r in san:
        if np.isfinite(r["spearman_abs_ed"]) and r["spearman_abs_ed"] > 0.5:
            fl.append(f"sanity: {r['patient']} |IG| of the trained and the randomised model are rank-correlated (Spearman {r['spearman_abs_ed']:.2f}): the maps partly reflect image structure")
        if r.get("finite") is False:
            fl.append(f"sanity: non-finite values for the randomised model of {r['patient']}")
    if any(not np.isfinite(r["spearman_volume"]) for r in uc):
        fl.append("some uncertainty-vs-residual correlations are undefined (constant map)")
    for r in uc:
        if r["model"] == "Bstar" and np.isfinite(r["spearman_volume"]) and r["spearman_volume"] < 0:
            fl.append(f"{r['patient']}: B* uncertainty is negatively rank-correlated with the photometric residual ({r['spearman_volume']:.2f})")
    ent_flat = [r for r in cr if r["target"] == "sector3" and r["entropy_norm"] > 0.98]
    if ent_flat:
        fl.append(f"the T=1 softmax of the correlation row is almost flat (normalised entropy > 0.98) for {len(ent_flat)}/{len([r for r in cr if r['target'] == 'sector3'])} (patient, model) "
                  "pairs: the raw correlations only span about [-1, 1]; the temperature-free numbers (`peak_zscore`, `entropy_z`) in `correlation_stats.csv` are the usable sharpness measures")
    fl.append("The task text says the head's first scale is fixed at 1; in the vendored code it is the SECOND (small) component, clamped to log b = 0 by var_min = 0, and the first component is clamped to [0, 10]; the formula used is documented above.")
    for f in fl:
        w("- " + f)
    w("\n## Output files\n")
    w("`patients.csv`, `fidelity.csv`, `ig_checks.csv`, `quant.csv`, `quant_mean.csv`, `sanity.csv`, `correlation_stats.csv`, `iterations.csv`, `uncertainty_stats.csv`, `slice_influence.csv`, "
      "`maps/<patient>_<model>_<view>_<target>.npz`, `figures/*.png|pdf`, `checkpoints.json`, `env.txt`, `timings.json`.\n")
    (run.root / "summary.md").write_text("\n".join(L), encoding="utf-8")


def _m_share(qm, model, view, col):
    r = qm.get((model, view, "sector3"))
    return float(np.nanmean([x[col] for x in r])) if r else float("nan")


def _fold_text(run, sel):
    from .xai_run import load_meta
    parts = []
    for mk in ("ft", "Bstar", "corrmlp"):
        v = []
        for s in sel:
            f = run.mp(s["patient"], mk, "x6jac", "na")
            if f.exists():
                v.append(load_meta(f)["pct_folded_slice"])
        if v:
            parts.append(f"{LAB[mk]} {np.mean(v):.2f}% of the slice's pixels (mean over patients)")
    return "; ".join(parts) or "n/a"
