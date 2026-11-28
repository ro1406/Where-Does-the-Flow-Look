"""FlowReg (arXiv 2603.01073, official repo mathpluscode/FlowReg) on our ACDC cache, ES -> ED.

ONE network (CorrMLP + timestep conditioning, +0.7% parameters), NO pretrained model and no separately
trained flow-matching model. Two phases in a single run (flowreg/train.py):
  warmup  (2 epochs): student predicts the DDF from noise at t = 0, loss = NCC + L2-gradient (no masks);
  reflow  (rest)    : an EMA teacher (copied from the student at the end of warmup, momentum 0.99) maps
                      noise -> DDF; the student sees t*DDF_teacher + (1-t)*noise (logit-normal t) and is
                      trained with the same registration loss. Adam lr 1e-4, grad-clip 1.0.
Paper: batch 1, 100 epochs (+ early stopping, patience 10). The repo yaml says batch 4; we follow the paper
(flag --batch-size). Inference: N-step Heun/SDE sampler with initial guess and L_reg guidance (the authors'
Sampler, unmodified); N = 1, 2, 10 are evaluated by pilot.py. The checkpoint is selected on val mean Dice of
the --select-steps (default 10) setting.

python train_flowreg.py --cache <cache> --out <dir>
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sa import baselines as B  # noqa: E402
from sa import vendor  # noqa: E402
from sa.common import Timings, resolve_device  # noqa: E402
from sa.data import Cache  # noqa: E402
from sa.trainloop import run_training  # noqa: E402
from train_corrmlp import make_eval_fn  # noqa: E402


def train(cache, train_pids, val_pids, out_dir, device="cuda", seed=0, timings=None, epochs=None,
          warmup_epochs=None, batch_size=None, n_evals=20, select_steps=10, max_steps=None, warmup_steps=None,
          both_directions=False, progress=True, resume=True):
    c = B.FLOWREG_CFG
    timings = timings or Timings()
    epochs = epochs or c["epochs"]
    bs = batch_size or c["batch_size"]
    spe = -(-len(train_pids) // bs)
    if warmup_steps is None:
        warmup_steps = (warmup_epochs if warmup_epochs is not None else c["warmup_epochs"]) * spe
    total = max_steps or epochs * spe
    if str(device).startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    model = B.build_flowreg(device)
    teacher = copy.deepcopy(model)
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"], betas=c["betas"])
    stream = B.PairStream(cache, train_pids, seed, bs, both_directions)
    _, _, _, spacing = vendor.flowreg()
    tr = B.FlowRegTrainer(model, teacher, opt, stream, device, warmup_steps, spacing)
    pred = B.FlowRegPredictor(model, select_steps, device)
    r = run_training("flowreg", out_dir, total, max(1, total // n_evals), tr.step,
                     make_eval_fn(cache, val_pids, pred, timings, "flowreg", device),
                     {"model": model, "teacher": teacher}, {"opt": opt}, device, timings, seed, spe,
                     discard=1, stream=stream, resume=resume, progress=progress,
                     sel_label=f"[val @ {select_steps} steps]")
    r.update({"n_params": sum(p.numel() for p in model.parameters()), "batch_size": bs, "lr": c["lr"],
              "epochs_cfg": epochs, "steps_per_epoch_cfg": spe, "warmup_steps": warmup_steps,
              "select_steps": select_steps})
    return r


def load(ckpt, device):
    m = B.build_flowreg(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m.eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=B.FLOWREG_CFG["epochs"])
    ap.add_argument("--warmup-epochs", type=int, default=B.FLOWREG_CFG["warmup_epochs"])
    ap.add_argument("--batch-size", type=int, default=B.FLOWREG_CFG["batch_size"])
    ap.add_argument("--select-steps", type=int, default=10)
    ap.add_argument("--n-evals", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    cache = Cache(a.cache)
    s = cache.splits
    print(train(cache, s["train"], s["val"], a.out, resolve_device(a.device), a.seed, None, a.epochs,
                a.warmup_epochs, a.batch_size, a.n_evals, a.select_steps))


if __name__ == "__main__":
    main()
