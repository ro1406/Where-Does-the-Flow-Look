"""Loaders for the vendored official repos (third_party/CorrMLP, FSDiffReg, FlowReg).

The vendored folders are kept byte-identical to upstream. Their modules use top-level names that
collide with each other (`networks`, `losses`, `model`, `data`, `utils`) and a few hard-code things
that break on a CPU-only machine or on a different GPU index, so they are imported *by file path*
under unique names, and where unavoidable the source text is patched in memory at import time by a
tiny, asserted, mechanical substitution (listed in PATCHES below and reported in summary.md).

Nothing in third_party/ is ever rewritten on disk.
"""
import importlib.abc
import importlib.util
import sys
import types
from pathlib import Path

from . import ROOT

TP = ROOT / "third_party"
CORRMLP_DIR = TP / "CorrMLP"
FSDIFF_DIR = TP / "FSDiffReg"
FLOWREG_DIR = TP / "FlowReg"

# Every in-memory source patch applied to vendored code (module -> list of (old, new, expected_count)).
PATCHES = {
    "FSDiffReg model/diffusion_3D/unet.py": [
        ("'cuda:0'", "_DEVICE", 6),  # hard-coded GPU index in Dense3DSpatialTransformer (device-agnostic now)
    ],
    "FSDiffReg model/diffusion_3D/loss.py": [
        ("'cuda:0'", "_DEVICE", 1),  # hard-coded GPU index in crossCorrelation3D.__init__
    ],
    "FlowReg utils/losses.py": [
        ("from data.util import SPACING", "SPACING = _SPACING", 1),  # avoid importing the dataset package
    ],
    "FlowReg flowreg/test.py": [  # keep the authors' Sampler verbatim; stub the heavy/unused imports
        ("from data import DATASETS", "DATASETS = None", 1),
        ("from data.util import SPACING", "SPACING = _SPACING", 1),
        ("from utils.device import get_device", "get_device = None", 1),
        ("from utils.losses import NCC, Grad", "NCC, Grad = _LOSSES.NCC, _LOSSES.Grad", 1),
        ("from utils.metrics import compute_all_metrics, compute_dice, warp_segmentation",
         "compute_all_metrics = compute_dice = warp_segmentation = None", 1),
        ("from . import networks", "networks = _NETWORKS", 1),
    ],
}


class _PatchedLoader(importlib.abc.Loader):
    def __init__(self, path, patches=(), inject=None, prelude=""):
        self.path, self.patches, self.inject, self.prelude = Path(path), list(patches), inject or {}, prelude

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        src = self.path.read_text(encoding="utf-8")
        for old, new, count in self.patches:
            n = src.count(old)
            if n != count:
                raise RuntimeError(f"vendored source changed: expected {count} x {old!r} in {self.path}, found {n}. "
                                   "Re-check the patch in sa/vendor.py against the vendored commit.")
            src = src.replace(old, new)
        module.__dict__.update(self.inject)
        exec(compile(self.prelude + src, str(self.path), "exec"), module.__dict__)


def load_file(name, path, patches=(), inject=None, prelude="", package=False):
    """Import `path` as module `name` (cached in sys.modules). package=True for an __init__.py."""
    if name in sys.modules:
        return sys.modules[name]
    loader = _PatchedLoader(path, patches, inject, prelude)
    spec = importlib.util.spec_from_file_location(
        name, str(path), loader=loader,
        submodule_search_locations=[str(Path(path).parent)] if package else None)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


# ----------------------------------------------------------------------------- CorrMLP (official)

def corrmlp():
    """-> (networks, losses) modules of the official CorrMLP repo (unmodified)."""
    d = CORRMLP_DIR / "CorrMLP"
    return (load_file("vendor_corrmlp_networks", d / "networks.py"),
            load_file("vendor_corrmlp_losses", d / "losses.py"))


# ----------------------------------------------------------------------------- FSDiffReg (official)

def fsdiffreg(device="cpu"):
    """-> (unet, diffusion, loss, networks_init) of the official FSDiffReg repo; `device` replaces the
    hard-coded 'cuda:0' literals (see PATCHES)."""
    base = "vendor_fsdiffreg"
    d3 = FSDIFF_DIR / "model" / "diffusion_3D"
    prelude = f"_DEVICE = {str(device)!r}\n"
    if base not in sys.modules:
        pkg = types.ModuleType(base)
        pkg.__path__ = [str(d3)]
        sys.modules[base] = pkg
        # make `from . import loss` inside diffusion.py resolve to the patched module
    loss = load_file(f"{base}.loss", d3 / "loss.py", PATCHES["FSDiffReg model/diffusion_3D/loss.py"], prelude=prelude)
    unet = load_file(f"{base}.unet", d3 / "unet.py", PATCHES["FSDiffReg model/diffusion_3D/unet.py"], prelude=prelude)
    diff = load_file(f"{base}.diffusion", d3 / "diffusion.py")
    setattr(sys.modules[base], "loss", loss)
    setattr(sys.modules[base], "unet", unet)
    setattr(sys.modules[base], "diffusion", diff)
    init = load_file("vendor_fsdiffreg_networks", FSDIFF_DIR / "model" / "networks.py")
    set_device(device)
    return unet, diff, loss, init


def set_device(device):
    """Point the patched FSDiffReg modules at `device`."""
    for n in ("vendor_fsdiffreg.loss", "vendor_fsdiffreg.unet"):
        if n in sys.modules:
            sys.modules[n]._DEVICE = str(device)


# ----------------------------------------------------------------------------- FlowReg (official, 2026)

def flowreg():
    """-> (networks, losses, test(Sampler), SPACING) of the official FlowReg repo (2026)."""
    util = load_file("vendor_flowreg_dutil", FLOWREG_DIR / "data" / "util.py")
    spacing = util.SPACING  # (z, y, x) mm = (3.15, 1.5, 1.5)
    nets = load_file("vendor_flowreg_networks", FLOWREG_DIR / "flowreg" / "networks.py")
    losses = load_file("vendor_flowreg_losses", FLOWREG_DIR / "utils" / "losses.py",
                       PATCHES["FlowReg utils/losses.py"], inject={"_SPACING": spacing})
    test = load_file("vendor_flowreg_test", FLOWREG_DIR / "flowreg" / "test.py",
                     PATCHES["FlowReg flowreg/test.py"],
                     inject={"_SPACING": spacing, "_LOSSES": losses, "_NETWORKS": nets})
    return nets, losses, test, spacing


# ----------------------------------------------------------------------------- provenance

def commits():
    out = {}
    for name, d in (("SEA-RAFT", TP / "SEA-RAFT"), ("CorrMLP", CORRMLP_DIR), ("FSDiffReg", FSDIFF_DIR),
                    ("FlowReg", FLOWREG_DIR)):
        p = d / "VENDORED_COMMIT.txt"
        c = "unknown"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.startswith("commit"):
                    c = line.split()[1]
                    break
        out[name] = c
    return out
