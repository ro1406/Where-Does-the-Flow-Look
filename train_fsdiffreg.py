"""FSDiffReg (MICCAI 2023, official repo xmed-lab/FSDiffReg) on our ACDC cache, ES -> ED.

Official protocol (config/train_3D.json + train.py): diffusion-guided registration with a dual-branch 3D
UNet (score branch + deformation branch); Adam lr 2e-4 betas (0.5, 0.999), batch 1, 700 epochs over the
training pairs (= 700 x N_train steps), 2000-step linear beta schedule (1e-6 .. 1e-2), loss =
noise-MSE + 20 * score-weighted NCC(9^3) + 20 * L2 gradient penalty. No masks. Inference (official): ONE
network evaluation at t = 0 (no sampling loop). Our deviations: cache/splits/augmentation are ours.

python train_fsdiffreg.py --cache <cache> --out <dir>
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
from train_corrmlp import make_eval_fn  # noqa: E402


def train(cache, train_pids, val_pids, out_dir, device="cuda", seed=0, timings=None, epochs=None,
          n_evals=20, max_steps=None, both_directions=False, progress=True, resume=True):
    c = B.FSDIFFREG_CFG
    timings = timings or Timings()
    epochs = epochs or c["epochs"]
    spe = -(-len(train_pids) // c["batch_size"])
    total = max_steps or epochs * spe
    if str(device).startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    net = B.FSDiffRegNet(device).to(device)
    opt = torch.optim.Adam(net.g.parameters(), lr=c["lr"], betas=c["betas"])  # official: all of netG
    stream = B.PairStream(cache, train_pids, seed, c["batch_size"], both_directions)
    pred = B.FSDiffRegPredictor(net, device)
    r = run_training("fsdiffreg", out_dir, total, max(1, total // n_evals), B.fsdiffreg_step_fn(net, opt, stream, device),
                     make_eval_fn(cache, val_pids, pred, timings, "fsdiffreg", device), {"model": net},
                     {"opt": opt}, device, timings, seed, spe, stream=stream, resume=resume, progress=progress)
    r.update({"n_params": sum(p.numel() for p in net.parameters()), "batch_size": c["batch_size"], "lr": c["lr"],
              "epochs_cfg": epochs, "steps_per_epoch_cfg": spe, "inference_network_evals": 1,
              "diffusion_timesteps_train": c["n_timestep"]})
    return r


def load(ckpt, device):
    net = B.FSDiffRegNet(device).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    return net.eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=B.FSDIFFREG_CFG["epochs"])
    ap.add_argument("--n-evals", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    cache = Cache(a.cache)
    s = cache.splits
    print(train(cache, s["train"], s["val"], a.out, resolve_device(a.device), a.seed, None, a.epochs, a.n_evals))


if __name__ == "__main__":
    main()
