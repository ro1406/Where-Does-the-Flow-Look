"""Shared library for the SEA-RAFT x ACDC pilot."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEARAFT_DIR = ROOT / "third_party" / "SEA-RAFT"
WEIGHTS_DIR = Path(os.environ.get("SEARAFT_WEIGHTS", ROOT / "weights"))  # env override: local tests only

# Benchmark grid (FlowReg, arXiv 2603.01073): 1.5 x 1.5 x 3.15 mm, 128 x 128 x 32.
SPACING_XY = 1.5
SPACING_Z = 3.15
GRID_HW = 128
GRID_Z = 32
LABELS = {1: "RV", 2: "Myo", 3: "LV"}
GROUPS = ["NOR", "MINF", "DCM", "HCM", "RV"]
