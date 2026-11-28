"""improve_summary.md for `--queue improve`."""
import json
from pathlib import Path

import numpy as np

from .common import fmt_secs, log
from .stats import holm, paired_comparison

REF = "searaft_ft"
REF_ROWS = ("flowreg_10steps", "flowreg_1step", "corrmlp")


def _pct(x):
    return f"{100 * x:.2f}"


def verdict(d_dice, fold_ratio):
    """Pre-stated reading rule: Dice change in points (val), folding ratio (new / old)."""
    if d_dice <= -0.005:
        return "hurt (Dice -0.5 or more)"
    if d_dice >= 0.003:
        return "helped (Dice +0.3 or more)" + ("; folding also lower" if fold_ratio <= 0.8 else "")
    if fold_ratio <= 0.8:
        return "reduced folding at equal Dice"
    return "no clear effect"


def lever_rows(cf):
    # folding ratios use a 0.01 percentage-point floor on the denominator (ratios against ~0 folding are meaningless)
    g = lambda n: cf.get(n, {}).get("val")  # noqa: E731
    out = []

    def cmp(label, new, old):
        a, b = g(new), g(old)
        if a is None or b is None:
            out.append((label, new, old, None))
        else:
            out.append((label, new, old, (a["dice"] - b["dice"], a["fold2d"] / max(b["fold2d"], 0.01), a["fold2d"] - b["fold2d"])))

    its = [n for n, c in cf.items() if c["kind"] == "iters"]
    if its:
        best = max(its, key=lambda n: cf[n]["val"]["dice"])
        cmp("more inference iterations (best of x2/x4/x8)", best, REF)
    cmp("2.5D input (ft_2.5d vs pilot ft)", "ft_2.5d", REF)
    cmp("variant B on gray3 (ft_gray3_B vs pilot ft)", "ft_gray3_B", REF)
    cmp("variant B on 2.5D (ft_2.5d_B vs ft_2.5d)", "ft_2.5d_B", "ft_2.5d")
    cmp("2.5D given B (ft_2.5d_B vs ft_gray3_B)", "ft_2.5d_B", "ft_gray3_B")
    for base in {c.get("tto_base") for c in cf.values() if c["kind"] == "tto"}:
        tt = [n for n, c in cf.items() if c.get("tto_base") == base]
        best = max(tt, key=lambda n: cf[n]["val"]["dice"])
        cmp(f"test-time optimisation on {base} (best: {best})", best, base)
    return out


def write_improve_summary(imp):
    out = Path(imp.out)
    st = imp.q.state
    cf, fin = st["configs"], st["final"]
    from evaluate import read_rows
    L = []
    w = L.append
    w("# SEA-RAFT improvement pilot (`--queue improve`)\n")
    w(f"Machine: **{imp.label}** ({'SMOKE RUN, toy sizes: numbers are not results' if imp.a.smoke else 'full run'}). Single split of the pilot "
      f"({len(imp.full_splits['train'])}/{len(imp.full_splits['val'])}/{len(imp.full_splits['test'])}); this run used "
      f"{ {k: len(v) for k, v in imp.splits.items()} }. Base: pretrained {imp.base}, scale {imp.scale}; pilot checkpoint "
      f"`{imp.pilot_ckpt.name}`. Variant-B lambda = {imp.lam:g} ({imp.lam_src}). AMP {'on' if imp.a.amp else 'off'}. "
      f"Memory settings at the end: {st['oom']}.\n")
    if st.get("ratio_B"):
        w(f"Ratio lambda*L_B / L_photometric at the start of training: {st['ratio_B']} (target 0.01-1).\n")
    w("All selection is on VAL (10 patients). Test was evaluated once, only for `searaft_ft` and the final picks.\n")
    w("## Validation results of every configuration\n")
    w("| Configuration | Kind | Val mean Dice | Δ vs pilot ft (pts) | % det J ≤ 0 (2D) | STD det J | HD95 (mm) | s / volume |")
    w("|---|---|---|---|---|---|---|---|")
    ref = cf.get(REF, {}).get("val")
    for n, c in sorted(cf.items(), key=lambda x: -x[1]["val"]["dice"]):
        v = c["val"]
        d = f"{100 * (v['dice'] - ref['dice']):+.2f}" if ref else "n/a"
        w(f"| {n} | {c['kind']} | {_pct(v['dice'])} | {d} | {v['fold2d']:.3f} | {v['std_jac']:.3f} | {v['hd95']:.2f} | {v['s_per_vol']:.2f} |")
    w("\n## Which levers helped (validation; rule: helped = Dice +0.3 pts or more, hurt = -0.5 or less, folding reduced = ratio ≤ 0.8)\n")
    w("| Lever | Compared | Δ val Dice (pts) | folding ratio | Reading |")
    w("|---|---|---|---|---|")
    for label, new, old, r in lever_rows(cf):
        if r is None:
            w(f"| {label} | {new} vs {old} | not available | | |")
        else:
            w(f"| {label} | {new} vs {old} | {100 * r[0]:+.2f} | {r[1]:.2f} | {verdict(*r[:2])} |")
    w("\nCaveat: `ft_2.5d` / `ft_gray3_B` are single training runs on this machine; the pilot's `searaft_ft` was trained on the RTX 5000 "
      "(its AMP kernels and possibly accumulation differ), so differences of a few tenths of a point are within run-to-run noise "
      "(the pilot's own val curve moves by that much between evaluations).\n")
    w("## Final picks (rule fixed in advance)\n")
    w("Only configurations with at most 30 test-time-optimisation steps are eligible (TTO steps tried: 10 and 30).\n")
    w(f"- **pick 1** (`{fin['pick1']}`): best val Dice = {_pct(fin['best_val'])}; among all configurations within 0.3 points of it, the one with the lowest 2D folding.")
    w(f"- **pick 2** (`{fin['pick2']}`): the lowest 2D folding among configurations whose val Dice is within 0.5 points of the best.")
    if fin["pick1"] == fin["pick2"]:
        w("- Both rules select the same configuration, so it is evaluated once.")
    w("")
    ref_rows = {}
    bt = Path(imp.baselines_dir) / "results_test.csv"
    if bt.exists():
        allr = read_rows(bt)
        for m in REF_ROWS:
            ref_rows[m] = sorted([r for r in allr if r["method"] == m], key=lambda r: r["patient"])
    names = ["searaft_ft"] + [n for n in dict.fromkeys([fin["pick1"], fin["pick2"]]) if n != "searaft_ft"]
    rows = {n: sorted(read_rows(imp.rows_path("test", n)), key=lambda r: r["patient"]) for n in names}
    w("## Test results (50 patients; Dice %, HD95 mm)\n")
    w("| Method | Mean Dice ± SD | Foreground | RV | Myo | LV | HD95 (mean of 3) | % det J ≤ 0 (2D) | STD det J | s / volume |")
    w("|---|---|---|---|---|---|---|---|---|---|")

    def line(name, rs, tag=""):
        a = lambda k: np.array([r[k] for r in rs], float)  # noqa: E731
        hd = np.nanmean(np.stack([a("hd95_RV"), a("hd95_Myo"), a("hd95_LV")]), 0)
        w(f"| {name}{tag} | {100 * np.nanmean(a('dice_mean')):.2f} ± {100 * np.nanstd(a('dice_mean')):.2f} | "
          f"{100 * np.nanmean(a('dice_fg')):.2f} | {100 * np.nanmean(a('dice_RV')):.2f} | {100 * np.nanmean(a('dice_Myo')):.2f} | "
          f"{100 * np.nanmean(a('dice_LV')):.2f} | {np.nanmean(hd):.2f} | {np.nanmean(a('pct_nonpos_jac_2d')):.3f} | "
          f"{np.nanmean(a('std_jac_2d')):.3f} | {np.nanmedian(a('runtime_s')):.2f} |")
    for n in names:
        line(n, rows[n], " (this run)" if n == "searaft_ft" else (" **(pick 1)**" if n == fin["pick1"] else "") +
             (" **(pick 2)**" if n == fin["pick2"] else ""))
    for m, rs in ref_rows.items():
        line(m, rs, " (reference, `baselines_timing`)")
    if not ref_rows:
        w(f"\n(reference rows missing: {bt} not found)")
    # paired tests
    w("\n## Paired Wilcoxon signed-rank on the test patients (difference = pick − reference; Holm over the listed comparisons per metric)\n")
    w("| Pick | Reference | Metric | n | Mean diff | 95% bootstrap CI | p | p (Holm) | rank-biserial r |")
    w("|---|---|---|---|---|---|---|---|---|")
    comps = []
    for n in names[1:] or names:
        for m in ("flowreg_10steps", "corrmlp"):
            if m in ref_rows:
                comps.append((n, m))
    for metric, label, scale in (("dice_mean", "mean Dice (pts)", 100.0), ("pct_nonpos_jac_2d", "% det J ≤ 0 (2D)", 1.0)):
        res = []
        for n, m in comps:
            a = {r["patient"]: r[metric] for r in rows[n]}
            b = {r["patient"]: r[metric] for r in ref_rows[m]}
            ps = sorted(set(a) & set(b))
            res.append((n, m, paired_comparison([a[p] for p in ps], [b[p] for p in ps])))
        adj = holm([r[2]["p"] for r in res])
        for (n, m, r), ph in zip(res, adj):
            w(f"| {n} | {m} | {label} | {r['n']} | {scale * r['mean_diff']:+.3f} | [{scale * r['ci_lo']:+.3f}, {scale * r['ci_hi']:+.3f}] | "
              f"{r['p']:.4f} | {ph:.4f} | {r['rank_biserial']:+.2f} |")
    if not comps:
        w("| (no picks other than searaft_ft, or reference rows missing) | | | | | | | | |")
    w("\n## Breakdown by slice position (test; mean Dice % / % det J ≤ 0 2D)\n")
    w("| Method | base Dice | mid Dice | apex Dice | base fold | mid fold | apex fold |")
    w("|---|---|---|---|---|---|---|")
    for n in names:
        a = lambda k: np.nanmean([r[k] for r in rows[n]])  # noqa: E731
        w(f"| {n} | {100 * a('dice_mean_base'):.2f} | {100 * a('dice_mean_mid'):.2f} | {100 * a('dice_mean_apex'):.2f} | "
          f"{a('pct_nonpos_jac_2d_base'):.3f} | {a('pct_nonpos_jac_2d_mid'):.3f} | {a('pct_nonpos_jac_2d_apex'):.3f} |")
    # recipe suggestion
    p1 = cf[fin["pick1"]]
    par = p1["params"]
    var = p1.get("variant") or (cf.get(p1.get("tto_base"), {}).get("variant")) or "none"
    lam = p1.get("lam") or (cf.get(p1.get("tto_base"), {}).get("lam")) or 0.0
    recipe = {"input_mode": par["mode"], "iters": par.get("iters"),
              "tto": ({"enabled": True, "steps": p1["tto_steps"], "lr": float(p1["tto_lr"])} if p1["kind"] == "tto"
                      else {"enabled": False, "steps": 30, "lr": 5e-5}),
              "loss": {"variant": var, "lam": lam}}
    (out / "searaft_recipe_suggested.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    w("\n## Suggested `searaft_recipe.json` for the CV run (derived from pick 1)\n")
    w("```json\n" + json.dumps(recipe, indent=2) + "\n```")
    w("Copy it to `<cv-out>/searaft_recipe.json` BEFORE the SEA-RAFT jobs start (`input_mode`, `iters`, `tto` apply to every SEA-RAFT "
      "fine-tune job; `loss` is the loss of the `searaft_ft` job, the A/B lambda sweeps use their own grid). If the pick uses variant B "
      "in `loss`, the CV `searaft_ft` job would itself include B; keep `loss.variant` = \"none\" if `searaft_ft` must stay the plain-recipe reference.")
    if p1["kind"] == "tto":
        w("\nNote: TTO costs seconds per volume at inference (see the s / volume column); the CV queue would pay it on every test and "
          "val evaluation of every SEA-RAFT job and on every cine frame of the volume curves.")
    w("\n## Training cost on this machine\n")
    w("| Configuration | steps | best step | train wall | peak GPU mem (GB) | batch / accum |")
    w("|---|---|---|---|---|---|")
    for n, c in cf.items():
        t = c.get("train")
        if t:
            w(f"| {n} | {t['steps']} | {t['best_step']} | {fmt_secs(t['wall_s'])} | {('%.2f' % t['peak_mem_train_gb']) if t['peak_mem_train_gb'] == t['peak_mem_train_gb'] else 'n/a'} | {t['batch_size']} / {t['accum']} |")
    w("\n## Notes and deviations\n")
    w("- Fine-tunes use the pilot recipe exactly (3000 steps, AdamW 2e-5, batch 4, 0.85 Charbonnier + 0.15 SSIM, smoothness 0.05, 4D cine of the "
      "train patients, best val checkpoint every 250 steps, step 0 = zero-shot included); only the input mode / loss term differ. "
      "If the GPU ran out of memory the effective batch of 4 was kept with gradient accumulation (see 'memory settings').")
    w("- Variant B is computed on the flow resized to the original 128x128 grid (what the folding metric sees), central differences, "
      "applied to every iteration output with the photometric loss weights.")
    w("- TTO: weights copied per volume pair, Adam on all slices of that pair (photometric + smoothness 0.05 + lambda_B * variant B, no masks), "
      "weights restored afterwards; the reported s / volume includes the optimisation.")
    w("- Smoke / full timing numbers are measured on this machine and are not comparable with the RTX 5000 table.")
    (out / "improve_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("\n" + "\n".join(L))
