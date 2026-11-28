"""Statistics for the CV analysis (pre-registered procedures): paired Wilcoxon + Holm, matched-pairs rank-biserial r,
patient-level bootstrap CIs, Mann-Whitney U with Cliff's delta, Kruskal-Wallis + Dunn (Holm). numpy/scipy only."""
import numpy as np
from scipy import stats as st

N_BOOT = 10000


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, same order as input (NaN stays NaN and does not count towards m)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok])]
    m, run = len(ok), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out


def rank_biserial_paired(d):
    """Matched-pairs rank-biserial correlation (Kerby 2014): (R+ - R-) / (R+ + R-) over non-zero differences."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d) & (d != 0)]
    if not len(d):
        return 0.0
    r = st.rankdata(np.abs(d))
    rp, rm = r[d > 0].sum(), r[d < 0].sum()
    return float((rp - rm) / (rp + rm))


def wilcoxon_paired(d):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if not len(d) or np.all(d == 0):
        return float("nan"), 1.0
    try:
        res = st.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except ValueError:
        return float("nan"), 1.0


def bootstrap_ci_mean(d, n_boot=N_BOOT, seed=0, alpha=0.05):
    """Patient-level percentile bootstrap CI of the mean paired difference."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 100 * alpha / 2)), float(np.percentile(m, 100 * (1 - alpha / 2)))


def paired_comparison(a, b, folds=None, n_boot=N_BOOT, seed=0):
    """Compare method A with B on the same patients (arrays aligned by patient). Difference = A - B."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = (a - b)[ok]
    stat, p = wilcoxon_paired(d)
    lo, hi = bootstrap_ci_mean(d, n_boot, seed)
    out = {"n": int(ok.sum()), "mean_a": float(np.mean(a[ok])) if ok.any() else np.nan,
           "mean_b": float(np.mean(b[ok])) if ok.any() else np.nan, "mean_diff": float(np.mean(d)) if len(d) else np.nan,
           "ci_lo": lo, "ci_hi": hi, "wilcoxon_W": stat, "p": p, "rank_biserial": rank_biserial_paired(d),
           "n_nonzero": int(np.sum(d != 0))}
    if folds is not None:
        f = np.asarray(folds)[ok]
        out["per_fold_diff"] = {int(k): float(np.mean(d[f == k])) for k in sorted(set(f.tolist()))}
    return out


def cliffs_delta(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not len(x) or not len(y):
        return float("nan")
    gt = (x[:, None] > y[None, :]).sum()
    lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (len(x) * len(y)))


def bootstrap_ci_median_diff(x, y, n_boot=N_BOOT, seed=0, alpha=0.05):
    """Independent-group bootstrap CI of median(x) - median(y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.RandomState(seed)
    mx = np.median(x[rng.randint(0, len(x), size=(n_boot, len(x)))], axis=1)
    my = np.median(y[rng.randint(0, len(y), size=(n_boot, len(y)))], axis=1)
    d = mx - my
    return float(np.percentile(d, 100 * alpha / 2)), float(np.percentile(d, 100 * (1 - alpha / 2)))


def mann_whitney(x, y, n_boot=N_BOOT, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return {"n_x": len(x), "n_y": len(y), "U": np.nan, "p": np.nan, "cliffs_delta": np.nan, "median_x": np.nan,
                "median_y": np.nan, "median_diff": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
    res = st.mannwhitneyu(x, y, alternative="two-sided", method="auto")
    lo, hi = bootstrap_ci_median_diff(x, y, n_boot, seed)
    return {"n_x": len(x), "n_y": len(y), "U": float(res.statistic), "p": float(res.pvalue),
            "cliffs_delta": cliffs_delta(x, y), "median_x": float(np.median(x)), "median_y": float(np.median(y)),
            "median_diff": float(np.median(x) - np.median(y)), "ci_lo": lo, "ci_hi": hi}


def kruskal(groups):
    """groups: dict name -> values. Returns H, p."""
    arrs = [np.asarray(v, float)[np.isfinite(v)] for v in groups.values() if len(v) > 0]
    arrs = [a for a in arrs if len(a)]
    if len(arrs) < 2 or sum(len(a) for a in arrs) < 3:
        return float("nan"), float("nan")
    try:
        h, p = st.kruskal(*arrs)
        return float(h), float(p)
    except ValueError:
        return float("nan"), float("nan")


def dunn(groups):
    """Dunn's post-hoc test on pooled ranks (tie-corrected), Holm-adjusted over all pairs.
    -> list of dicts {a, b, z, p, p_holm}."""
    names = [k for k, v in groups.items() if len(v)]
    vals = [np.asarray(groups[k], float) for k in names]
    allv = np.concatenate(vals)
    N = len(allv)
    ranks = st.rankdata(allv)
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum() / (12.0 * (N - 1)) if N > 1 else 0.0
    sigma2 = N * (N + 1) / 12.0 - tie
    pos, mean_r, n = 0, {}, {}
    for k, v in zip(names, vals):
        mean_r[k] = ranks[pos:pos + len(v)].mean()
        n[k] = len(v)
        pos += len(v)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            se = np.sqrt(sigma2 * (1.0 / n[a] + 1.0 / n[b]))
            z = (mean_r[a] - mean_r[b]) / se if se > 0 else 0.0
            rows.append({"a": a, "b": b, "z": float(z), "p": float(2 * st.norm.sf(abs(z)))})
    adj = holm([r["p"] for r in rows])
    for r, p in zip(rows, adj):
        r["p_holm"] = float(p)
    return rows


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan"), float("nan")
    r, p = st.spearmanr(x[ok], y[ok])
    return float(r), float(p)


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan"), float("nan")
    r, p = st.pearsonr(x[ok], y[ok])
    return float(r), float(p)


def bland_altman(pred, ref):
    """bias (pred - ref), SD of differences, 95% limits of agreement."""
    d = np.asarray(pred, float) - np.asarray(ref, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return {"n": len(d), "bias": float("nan"), "sd": float("nan"), "loa_lo": float("nan"), "loa_hi": float("nan")}
    b, s = float(d.mean()), float(d.std(ddof=1))
    return {"n": len(d), "bias": b, "sd": s, "loa_lo": b - 1.96 * s, "loa_hi": b + 1.96 * s}
