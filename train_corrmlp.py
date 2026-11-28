"""CorrMLP (CVPR 2024, official repo MungoMeng/Registration-CorrMLP) on our ACDC cache, ES -> ED.

Official protocol (CorrMLP/train.py): Adam lr 1e-4, batch 1, 100 epochs x 1000 steps (= 100 000 steps),
loss = 1.0 * NCC(win 9) + 1.0 * L2 gradient penalty (voxel units), no masks. Our deviations: data cache,
splits and flip/rot90 augmentation are ours; validation Dice every 5% of training picks the checkpoint.

python train_corrmlp.py --cache <cache> --out <dir> [--steps-per-epoch 90]   # 90 = FlowReg-paper "100 passes"
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sa import baselines as B  # noqa: E402
from sa.common import Timings, resolve_device  # noqa: E402
from sa.data import Cache  # noqa: E402
from sa.trainloop import run_training  # noqa: E402


def make_eval_fn(cache, val_pids, predictor, timings, name, device):
    import time

    from evaluate import evaluate, mean_metric

    def f():
        t0 = time.perf_counter()
        rows = evaluate(cache, val_pids, predictor, "val", with_hd=False, progress=False, device=device)
        timings.add(f"{name}_val_eval", time.perf_counter() - t0, len(val_pids))
        return mean_metric(rows)
    return f


def train(cache, train_pids, val_pids, out_dir, device="cuda", seed=0, timings=None, epochs=None,
          steps_per_epoch=None, n_evals=20, max_steps=None, both_directions=False, progress=True, resume=True):
    c = B.CORRMLP_CFG
    timings = timings or Timings()
    epochs = epochs or c["epochs"]
    spe = steps_per_epoch or c["steps_per_epoch"]
    total = max_steps or epochs * spe
    if str(device).startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    model = B.build_corrmlp(device)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"], betas=c["betas"])
    stream = B.PairStream(cache, train_pids, seed, c["batch_size"], both_directions)
    pred = B.CorrMLPPredictor(model, device)
    r = run_training("corrmlp", out_dir, total, max(1, total // n_evals), B.corrmlp_step_fn(model, opt, stream, device),
                     make_eval_fn(cache, val_pids, pred, timings, "corrmlp", device), {"model": model},
                     {"opt": opt}, device, timings, seed, spe, stream=stream, resume=resume, progress=progress)
    r.update({"n_params": sum(p.numel() for p in model.parameters()), "batch_size": c["batch_size"], "lr": c["lr"],
              "epochs_cfg": epochs, "steps_per_epoch_cfg": spe})
    return r


def load(ckpt, device):
    m = B.build_corrmlp(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m.eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=B.CORRMLP_CFG["epochs"])
    ap.add_argument("--steps-per-epoch", type=int, default=B.CORRMLP_CFG["steps_per_epoch"])
    ap.add_argument("--n-evals", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    cache = Cache(a.cache)
    s = cache.splits
    print(train(cache, s["train"], s["val"], a.out, resolve_device(a.device), a.seed, None, a.epochs,
                a.steps_per_epoch, a.n_evals))


if __name__ == "__main__":
    main()
