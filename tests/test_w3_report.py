"""Unit tests for the W3 myocardium-proxy check and the new-baselines report helpers."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sa import report_new as RN  # noqa: E402
from sa import w3  # noqa: E402


def phantom(H=96, r_blood=12, thick=6, bg=0.05, myo=0.3, blood=0.9, rv=True):
    """Concentric phantom: bright LV blood pool, darker myocardium ring, dark background, bright RV blob far right."""
    yy, xx = np.mgrid[:H, :H]
    d = np.hypot(yy - H / 2, xx - H / 2)
    img = np.full((H, H), bg, np.float32)
    lab = np.zeros((H, H), np.uint8)
    lab[d <= r_blood + thick] = 2
    img[d <= r_blood + thick] = myo
    lab[d <= r_blood] = 3
    img[d <= r_blood] = blood
    if rv:
        m = np.hypot(yy - H / 2, xx - (H / 2 + 34)) <= 8
        lab[m], img[m] = 1, blood
    return img, lab


def test_otsu_separates_two_modes():
    img = np.concatenate([np.full(500, 0.1), np.full(500, 0.8)]).reshape(10, 100).astype(np.float32)
    t = w3.otsu(img)
    assert 0.1 <= t <= 0.8


def test_blob_is_the_bright_component_nearest_the_centre():
    img, lab = phantom()
    thr = 0.6
    blob = w3.blood_blob(img, thr)
    assert blob is not None
    assert (blob == (lab == 3)).all()              # picks the LV disc, not the RV blob on the right


def test_blob_ignores_specks_and_handles_no_bright_pixels():
    img = np.zeros((32, 32), np.float32)
    assert w3.blood_blob(img, 0.5) is None
    img[16, 16] = 1.0                              # a 1-pixel speck: below MIN_AREA
    assert w3.blood_blob(img, 0.5) is None


def test_ring_on_phantom_has_high_precision_and_no_blood():
    img, lab = phantom()
    cnt = w3.slice_counts(img, lab, thr_offsets=(0.0,), d_grid=(3, 5))
    t0 = w3.otsu(img)
    for d in (3, 5):
        m = w3.metrics_from(cnt[(d, 0.0)])
        assert m["precision"] > 0.95 and m["blood_share"] == 0.0 and 0.3 < m["recall"] <= 1.0, (d, m)
    # a ring wider than the muscle leaks into background; dark-pixel rule keeps it OFF the blood pool, and
    # precision drops (background pixels are darker than the threshold but are not myocardium)
    wide = w3.metrics_from(w3.slice_counts(img, lab, (0.0,), (9,))[(9, 0.0)])
    assert wide["precision"] < w3.metrics_from(cnt[(5, 0.0)])["precision"]
    assert t0 > 0.05


def test_bright_myocardium_would_be_flagged_as_not_usable():
    """If the 'blood' and the muscle have the same brightness the proxy captures nothing useful."""
    img, lab = phantom(myo=0.9)
    rows = []
    for d in w3.D_GRID:
        for off in w3.OFFSETS:
            c = w3.slice_counts(img, lab, (off,), (d,))[(d, off)]
            rows.append({"split": "train", "d": d, "offset": off, "category": "all", **w3.metrics_from(c)})
            rows.append({"split": "val", "d": d, "offset": off, "category": "all", **w3.metrics_from(c)})
    res = w3.decide(rows)
    assert res["usable"] is False


def test_decide_uses_train_for_selection_and_val_for_the_rule():
    mk = lambda split, d, off, p, r, b: {"split": split, "d": d, "offset": off, "category": "all",  # noqa: E731
                                          "precision": p, "recall": r, "dice": 0.0, "blood_share": b,
                                          "f05": 1.25 * p * r / (0.25 * p + r), "n_proxy": 1, "n_myo": 1}
    rows = [mk("train", 3, 0.0, 0.9, 0.2, 0.01), mk("train", 5, 0.0, 0.85, 0.6, 0.02),   # d=5 has the best F0.5
            mk("val", 3, 0.0, 0.9, 0.2, 0.01), mk("val", 5, 0.0, 0.72, 0.5, 0.05)]
    res = w3.decide(rows)
    assert res["best"] == (5, 0.0) and res["usable"] is True
    rows[-1]["blood_share"] = 0.2                                      # val blood share too high -> not usable
    assert w3.decide(rows)["usable"] is False
    rows[-1].update(blood_share=0.05, precision=0.6)                   # val precision too low -> not usable
    assert w3.decide(rows)["usable"] is False


def test_w3_run_end_to_end_on_a_fake_cache(tmp_path):
    img, lab = phantom(H=128)
    vol_img = np.stack([img] * 6).astype(np.float32)
    vol_lab = np.stack([lab] * 6).astype(np.uint8)

    class C:
        def load(self, pid):
            return {"ed_img": vol_img, "es_img": vol_img, "ed_gt": vol_lab, "es_gt": vol_lab, "Group": "NOR"}
    res = w3.run(C(), ["a", "b"], ["c"], tmp_path, progress=False)
    assert res["usable"] is True and (tmp_path / "w3_proxy_grid.csv").exists()
    assert "PRE-REGISTERED" in w3.markdown(res) and "PROXY USABLE" in w3.markdown(res)
    w3.figure(C(), res, tmp_path / "fig.png")
    assert (tmp_path / "fig.png").exists()


# ----------------------------------------------------------------------------- report helpers

LOG = """[2026-11-20 17:43:00] --- stage voxelmorph: start
[2026-11-20 17:50:00] vxm lam0.01 epoch 150: loss 0.002 val mean Dice 82.00
[2026-11-20 17:51:00] vxm lam0.04 epoch 10: loss 0.003 val mean Dice 80.00
[2026-11-20 18:00:00] vxm lam0.04 epoch 70: loss 0.002 val mean Dice 83.14
[2026-11-20 18:10:00] vxm lam0.04 epoch 150: loss 0.002 val mean Dice 82.99
[2026-11-20 18:25:54] --- stage searaft_ft: start
[2026-11-20 18:26:04] finetune step 0 (zero-shot) val mean Dice 76.66
[2026-11-20 18:36:00] finetune step 2250: loss 0.07 val mean Dice 85.13 (best 85.13 @ 2250)
[2026-11-20 18:41:00] finetune step 3000: loss 0.07 val mean Dice 85.08 (best 85.13 @ 2250)
"""
SEL = {"voxelmorph": {"lam": 0.04, "epoch": 70}, "searaft_ft": {"best_step": 2250, "batch_size": 4}}


def test_parse_pilot_log_times():
    r = RN.parse_pilot_log(LOG, SEL, n_train=90)
    v, f = r["voxelmorph"], r["searaft_ft"]
    assert v["train_wall_s"] == 20 * 60 and v["time_to_best_s"] == 10 * 60      # from end of lam0.01 to epoch 150 / 70
    assert v["steps"] == 150 * 2 * 90
    assert f["train_wall_s"] == 15 * 60 + 6 and f["time_to_best_s"] == 10 * 60 + 6 and f["steps"] == 3000


def test_parse_pilot_log_first_lambda_uses_stage_start():
    sel = {"voxelmorph": {"lam": 0.01, "epoch": 150}, "searaft_ft": SEL["searaft_ft"]}
    assert RN.parse_pilot_log(LOG, sel)["voxelmorph"]["train_wall_s"] == 7 * 60


def test_parse_pilot_log_failure_is_reported_not_raised():
    r = RN.parse_pilot_log("garbage", SEL)
    assert "error" in r["voxelmorph"] and "error" in r["searaft_ft"]


def test_hms_and_published_reference():
    assert RN.hms(3661) == "1h01m" and RN.hms(75) == "1m15s" and RN.hms(float("nan")) == "n/a"
    assert RN.PUBLISHED["corrmlp"] == 83.88 and RN.PUBLISHED["fsdiffreg"] == 81.06 and RN.PUBLISHED["flowreg_10steps"] == 84.68


def _rows(method, dice, runtime=1.0, n=3):
    return [{"method": method, "patient": f"p{i}", "group": "NOR", "dice_mean": dice, "dice_fg": 0.9, "dice_RV": dice,
             "dice_Myo": dice, "dice_LV": dice, "hd95_RV": 5.0, "hd95_Myo": 4.0, "hd95_LV": 3.0, "pct_nonpos_jac_2d": 0.1,
             "std_jac_2d": 0.2, "pct_nonpos_jac_3d": 0.1, "std_jac_3d": 0.2, "runtime_s": runtime} for i in range(n)]


def test_cv_projection_arithmetic():
    trows = [{"method": "voxelmorph", "train_wall_s": 1000.0}, {"method": "searaft_ft", "train_wall_s": 900.0},
             {"method": "corrmlp", "train_wall_s": 10000.0, "steps": 100000}, {"method": "fsdiffreg", "train_wall_s": 5000.0},
             {"method": "flowreg", "train_wall_s": 2000.0}]
    pilot = {"test_rows": _rows("voxelmorph", .8, 0.1) + _rows("searaft_ft", .8, 0.6),
             "state": {"stages": {"identity": {"elapsed_s": 5}, "farneback": {"elapsed_s": 40}, "searaft_zs": {"elapsed_s": 70}}}}
    new = _rows("corrmlp", .8, .5) + _rows("fsdiffreg", .8, .5) + _rows("flowreg_1step", .8, .1) + \
        _rows("flowreg_2steps", .8, .2) + _rows("flowreg_10steps", .8, 1.0)
    md = RN.cv_projection(trows, pilot, new, {"corrmlp_total_steps": 100000}, score_s=1.0)
    # scale 1.2 for voxelmorph/fsdiffreg/flowreg, 1.0 for searaft_ft/corrmlp
    train = 1000 * 1.2 + 900 + 10000 + 5000 * 1.2 + 2000 * 1.2
    infer = 30 * ((0.1 + 0.6 + 0.5 + 0.5 + 0.1 + 0.2 + 1.0) + 1.0 * 7)
    a = train + infer + 115
    assert RN.hms(a) in md and RN.hms(5 * a) in md
    b = a + 6 * 900
    assert RN.hms(b) in md
    assert "Sensitivity" in md


def test_combined_table_has_published_column_and_order():
    rows = _rows("identity", .6) + _rows("voxelmorph", .8) + _rows("corrmlp", .85) + _rows("flowreg_10steps", .86)
    t = RN.combined_table(rows)
    lines = t.splitlines()
    assert lines[0].count("|") == lines[1].count("|")
    names = [l.split("|")[1].strip() for l in lines[2:]]
    assert names == ["identity", "voxelmorph", "corrmlp", "flowreg_10steps"]
    assert "*84.68*" in t and "*74.88*" in t and "reference only" in lines[0]


def test_timing_table_marks_unlogged_memory():
    tr = [{"method": "voxelmorph", "source": "pilot run_log.txt", "train_wall_s": 1200.0, "train_only_s": float("nan"),
           "time_to_best_s": 600.0, "steps": 27000, "epochs": 150, "peak_mem_gb": float("nan"), "infer_s_per_vol": 0.11,
           "gpu": "Quadro RTX 5000, 16.0 GB", "note": ""}]
    t = RN.timing_table(tr, smoke=False)
    assert "n/a (not logged)" in t and "20m00s" in t
