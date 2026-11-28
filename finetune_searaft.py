"""Short unsupervised fine-tuning of SEA-RAFT on 2D cine slice pairs.

Training pairs come from the 4D cine of TRAIN patients only: half are the patient's (ED, ES)
frames, half random frame pairs; both orders; random flips + 90-degree rotations.
Loss: photometric (0.85 Charbonnier + 0.15 (1-SSIM)/2, out-of-bounds excluded) + first-order
edge-aware smoothness, over SEA-RAFT's iterative outputs with decay gamma^(n-1-i).

Incompressibility (implemented, OFF in the pilot, --lambda-inc 0):
  --inc-mode mask        WEAKLY SUPERVISED: uses training myocardium masks as a loss region.
                         Masks exist only at ED/ES, so it applies only to pairs whose image1 is
                         an ED or ES frame of a training patient.
  --inc-mode foreground  mask-free: all pixels of image1 with intensity > --fg-thresh.

Selects the best checkpoint by val mean Dice (evaluated every --eval-every steps).

python finetune_searaft.py --cache <cache> --out <dir> --ckpt Tartan-C-T-TSKH-spring540x960-M --scale 2
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import copy
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate, mean_metric  # noqa: E402
from sa.common import Timings, log, resolve_device, seed_everything  # noqa: E402
from sa.data import Cache  # noqa: E402
from sa.losses import sequence_loss  # noqa: E402
from sa.methods import SeaRaft, sync  # noqa: E402
from sa.searaft import DEFAULT_CKPT, build_model, forward_flows, freeze_bn, resize  # noqa: E402


class PairSampler:
    def __init__(self, cache, train_pids, seed=0, p_edes=0.5, inc_mode="off", fg_thresh=0.2):
        self.rng = np.random.RandomState(seed)
        self.cache, self.pids = cache, list(train_pids)
        self.meta = cache.meta
        self.cines = {p: cache.load_cine(p, mmap=True) for p in self.pids}
        self.masks = {}
        if inc_mode == "mask":  # weakly supervised: training masks at ED/ES only
            for p in self.pids:
                d = cache.load(p)
                self.masks[p] = {self.meta[p]["ED"] - 1: d["ed_gt"], self.meta[p]["ES"] - 1: d["es_gt"]}
        self.p_edes, self.inc_mode, self.fg_thresh = p_edes, inc_mode, fg_thresh

    def sample(self):
        r = self.rng
        p = self.pids[r.randint(len(self.pids))]
        cine = self.cines[p]
        T, Z = cine.shape[:2]
        ed, es = self.meta[p]["ED"] - 1, self.meta[p]["ES"] - 1
        if r.rand() < self.p_edes:
            t1, t2 = ed, es
        else:
            t1, t2 = r.choice(T, 2, replace=False)
        if r.rand() < 0.5:
            t1, t2 = t2, t1
        nonempty = np.where(np.asarray(cine[t1].reshape(Z, -1).max(1)) > 0.05)[0]
        z = int(r.choice(nonempty)) if len(nonempty) else int(r.randint(Z))
        a = np.asarray(cine[t1, z], np.float32)
        b = np.asarray(cine[t2, z], np.float32)
        if self.inc_mode == "mask" and t1 in self.masks.get(p, {}):
            reg = (self.masks[p][t1][z] == 2).astype(np.float32)
        elif self.inc_mode == "foreground":
            reg = (a > self.fg_thresh).astype(np.float32)
        else:
            reg = np.zeros_like(a)
        k, fh, fw = r.randint(4), r.rand() < 0.5, r.rand() < 0.5
        out = []
        for v in (a, b, reg):
            if fh:
                v = v[::-1]
            if fw:
                v = v[:, ::-1]
            out.append(np.ascontiguousarray(np.rot90(v, k)))
        return out

    def batch(self, n):
        s = [self.sample() for _ in range(n)]
        return [torch.from_numpy(np.stack([x[i] for x in s]))[:, None] for i in range(3)]


def train(cache, train_pids, val_pids, out_dir, ckpt_name=DEFAULT_CKPT, scale=2, steps=3000,
          batch_size=8, lr=2e-5, eval_every=250, device="cuda", amp=True, lambda_smooth=0.05,
          w_charb=0.85, w_ssim=0.15, gamma=0.85, lambda_inc=0.0, inc_mode="off", seed=0,
          timings=None, eval_batch_size=16, progress=True):
    seed_everything(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings = timings or Timings()
    if lambda_inc > 0 and inc_mode == "mask":
        log("WARNING: incompressibility in 'mask' mode is WEAKLY SUPERVISED (uses training masks).")
    model = build_model(ckpt_name, device=device)
    sampler = PairSampler(cache, train_pids, seed, inc_mode=inc_mode if lambda_inc > 0 else "off")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    use_amp = amp and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pred = SeaRaft(model, scale, None, device, amp, eval_batch_size, name="searaft_ft")

    def val():
        model.eval()
        t0 = time.perf_counter()
        rows = evaluate(cache, val_pids, pred, "val", with_hd=False, progress=False, device=device)
        timings.add("ft_val_eval", time.perf_counter() - t0, len(val_pids))  # per patient
        return mean_metric(rows)

    hist = []
    best = {"val_dice": val(), "step": 0}
    best_state = copy.deepcopy(model.state_dict())
    log(f"finetune step 0 (zero-shot) val mean Dice {100 * best['val_dice']:.2f}")
    hist.append({"step": 0, "loss": np.nan, "photo": np.nan, "smooth": np.nan, "inc": np.nan,
                 "val_dice": best["val_dice"]})
    run = []
    from tqdm import tqdm
    bar = tqdm(range(1, steps + 1), desc="finetune", disable=not progress)
    for step in bar:
        model.train()
        freeze_bn(model)
        x1, x2, reg = (t.to(device) for t in sampler.batch(batch_size))
        x1s, x2s, regs = resize(x1, scale), resize(x2, scale), (resize(reg, scale) > 0.5).float()
        sync(device)
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            flows = forward_flows(model, x1s, x2s)
        loss, parts = sequence_loss(flows, x1s, x2s, scale, gamma, w_charb, w_ssim, lambda_smooth,
                                    lambda_inc=lambda_inc, inc_region=regs)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sync(device)
        timings.add("ft_step", time.perf_counter() - t0)
        run.append([loss.item(), parts["photo"], parts["smooth"], parts["inc"]])
        if step % eval_every == 0 or step == steps:
            m = np.mean(run, 0)
            run = []
            v = val()
            hist.append({"step": step, "loss": m[0], "photo": m[1], "smooth": m[2], "inc": m[3],
                         "val_dice": v})
            if v > best["val_dice"]:
                best = {"val_dice": v, "step": step}
                best_state = copy.deepcopy(model.state_dict())
            log(f"finetune step {step}: loss {m[0]:.4f} val mean Dice {100 * v:.2f} "
                f"(best {100 * best['val_dice']:.2f} @ {best['step']})")
            bar.set_postfix(val=f"{100 * v:.2f}")
    torch.save(best_state, out_dir / "searaft_ft_best.pt")
    hist_csv = out_dir / "finetune_curve.csv"
    with open(hist_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)
    plot_curve(hist, out_dir / "finetune_curve.png")
    return {"best_val_dice": best["val_dice"], "best_step": best["step"],
            "ckpt": str(out_dir / "searaft_ft_best.pt"), "ckpt_base": ckpt_name, "scale": scale,
            "curve": str(hist_csv)}


def plot_curve(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = [h["step"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(s[1:], [h["loss"] for h in hist[1:]], label="total")
    ax[0].plot(s[1:], [h["photo"] for h in hist[1:]], label="photometric")
    ax[0].set_xlabel("step"); ax[0].set_title("training loss (final iterate)"); ax[0].legend()
    ax[1].plot(s, [100 * h["val_dice"] for h in hist], marker="o")
    ax[1].set_xlabel("step"); ax[1].set_title("val mean Dice (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def load_finetuned(ckpt_path, base_name, device):
    m = build_model(base_name, device=device)
    m.load_state_dict(torch.load(ckpt_path, map_location=device))
    return m.eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--scale", type=int, default=2, choices=[1, 2, 3])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--lambda-smooth", type=float, default=0.05)
    ap.add_argument("--w-charb", type=float, default=0.85)
    ap.add_argument("--w-ssim", type=float, default=0.15)
    ap.add_argument("--lambda-inc", type=float, default=0.0)
    ap.add_argument("--inc-mode", default="off", choices=["off", "mask", "foreground"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-amp", action="store_true")
    a = ap.parse_args(argv)
    cache = Cache(a.cache)
    s = cache.splits
    r = train(cache, s["train"], s["val"], a.out, a.ckpt, a.scale, a.steps, a.batch_size, a.lr,
              a.eval_every, resolve_device(a.device), not a.no_amp, a.lambda_smooth, a.w_charb,
              a.w_ssim, lambda_inc=a.lambda_inc, inc_mode=a.inc_mode)
    print(r)


if __name__ == "__main__":
    main()
