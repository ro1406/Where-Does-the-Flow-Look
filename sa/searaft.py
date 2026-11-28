"""SEA-RAFT construction, checkpoint loading and slice-wise inference.

API verified against the vendored repo (third_party/SEA-RAFT, see VENDORED_COMMIT.txt):
  * model = RAFT(args) with args from config/eval/<dataset>-<S|M|L>.json
  * output = model(image1, image2, iters=args.iters, test_mode=True); flow = output['flow'][-1]
  * images are (N,3,H,W) RGB float in [0, 255]; the model maps them to [-1, 1] internally.
  * HF checkpoints: MemorySlices/<name>, file model.safetensors.
"""
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import SEARAFT_DIR, WEIGHTS_DIR

# name -> eval config (only architecture keys matter for inference: S vs M)
CHECKPOINTS = {
    "Tartan-C-T-TSKH-spring540x960-M": "spring-M.json",
    "Tartan-C-T-TSKH432x960-M": "sintel-M.json",
    "Tartan-C-T-TSKH-kitti432x960-M": "kitti-M.json",
    "Tartan-C-T-TSKH-spring540x960-S": "spring-S.json",
    "Tartan-C-T-TSKH432x960-S": "sintel-S.json",
}
# "M model trained on the largest mixture" (Tartan + Chairs + Things + Sintel/KITTI/HD1K + Spring)
DEFAULT_CKPT = "Tartan-C-T-TSKH-spring540x960-M"
ALT_CKPT = "Tartan-C-T-TSKH432x960-M"


def hf_repo(name):
    return f"MemorySlices/{name}"


def weight_path(name, weights_dir=WEIGHTS_DIR):
    return Path(weights_dir) / name / "model.safetensors"


def _import_vendored():
    for p in (SEARAFT_DIR / "core", SEARAFT_DIR):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import raft as raft_mod  # noqa
    import extractor as extractor_mod  # noqa
    from config.parser import json_to_args  # noqa
    return raft_mod, extractor_mod, json_to_args


def build_model(name=DEFAULT_CKPT, weights_dir=WEIGHTS_DIR, device="cpu", load_weights=True):
    raft_mod, extractor_mod, json_to_args = _import_vendored()
    cfg = SEARAFT_DIR / "config" / "eval" / CHECKPOINTS.get(name, "spring-M.json")
    args = json_to_args(str(cfg))
    # RAFT.__init__ builds ResNetFPN(init_weight=True), which downloads ImageNet ResNet weights
    # from torchvision. Those are overwritten by the checkpoint anyway, so skip the download
    # (the remote may be offline). The vendored file itself is left unmodified.
    orig = raft_mod.ResNetFPN
    raft_mod.ResNetFPN = partial(_fpn_no_download, orig)
    try:
        model = raft_mod.RAFT(args)
    finally:
        raft_mod.ResNetFPN = orig
    if load_weights:
        p = weight_path(name, weights_dir)
        if not p.exists():
            raise FileNotFoundError(f"SEA-RAFT weights not found: {p}. Run download_weights.py")
        from safetensors.torch import load_file
        sd = load_file(str(p))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # BasicBlock.downsample[1] IS bn3 (same module object); safetensors stores shared tensors
        # once, so 'downsample.1.*' is absent but loaded through 'bn3.*'. Anything else is an error.
        missing = [k for k in missing
                   if not (".downsample.1." in k and k.replace("downsample.1", "bn3") in sd)]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.ckpt_name = name
    return model.to(device).eval()


def _fpn_no_download(orig_cls, *a, **k):
    k["init_weight"] = False
    return orig_cls(*a, **k)


def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


def to_rgb255(x):
    """(N,1,H,W) or (N,H,W) in [0,1] -> (N,3,H,W) in [0,255]."""
    if x.dim() == 3:
        x = x[:, None]
    return (x * 255.0).expand(-1, 3, -1, -1)


def forward_flows(model, x1, x2, iters=None):
    """x1, x2 (N,1,h,w) in [0,1] at network resolution -> list of (N,2,h,w) flow predictions."""
    out = model(to_rgb255(x1), to_rgb255(x2), iters=iters, test_mode=True)
    return out["flow"]


def resize(x, s):
    if s == 1:
        return x
    return F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)


@torch.no_grad()
def predict_slices(model, img1, img2, scale=1, iters=None, device="cpu", amp=False, batch_size=16):
    """img1, img2 (Z,H,W) numpy in [0,1] -> flow (Z,2,H,W) numpy, flow from img1 to img2.

    Slices are upsampled by `scale`, flow is resized back and its vectors divided by `scale`.
    """
    Z, H, W = img1.shape
    out = np.zeros((Z, 2, H, W), np.float32)
    use_amp = amp and str(device).startswith("cuda")
    for i in range(0, Z, batch_size):
        a = torch.from_numpy(np.ascontiguousarray(img1[i:i + batch_size], np.float32))[:, None].to(device)
        b = torch.from_numpy(np.ascontiguousarray(img2[i:i + batch_size], np.float32))[:, None].to(device)
        a, b = resize(a, scale), resize(b, scale)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            f = forward_flows(model, a, b, iters)[-1]
        f = f.float()
        if scale != 1:
            f = F.interpolate(f, size=(H, W), mode="bilinear", align_corners=False) / scale
        out[i:i + batch_size] = f.cpu().numpy()
    return out
