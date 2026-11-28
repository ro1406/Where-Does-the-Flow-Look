"""Download SEA-RAFT checkpoints from Hugging Face into searaft_acdc/weights/<name>/model.safetensors.

python download_weights.py                 # default + alternative M checkpoints
python download_weights.py --names Tartan-C-T-TSKH-spring540x960-M

Offline remote: run this on any machine with internet, then copy the whole weights/ folder
into searaft_acdc/weights/ on the remote.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sa import WEIGHTS_DIR  # noqa: E402
from sa.searaft import ALT_CKPT, DEFAULT_CKPT, hf_repo, weight_path  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=[DEFAULT_CKPT, ALT_CKPT])
    ap.add_argument("--out", type=Path, default=WEIGHTS_DIR)
    a = ap.parse_args(argv)
    from huggingface_hub import hf_hub_download
    for name in a.names:
        dst = weight_path(name, a.out)
        if dst.exists():
            print(f"[ok] {dst} already present")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        p = hf_hub_download(repo_id=hf_repo(name), filename="model.safetensors",
                            local_dir=str(dst.parent), token=False)  # public repo; ignore stale tokens
        print(f"[downloaded] {hf_repo(name)} -> {p} ({Path(p).stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
