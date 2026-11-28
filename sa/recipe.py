"""searaft_recipe.json: the configurable SEA-RAFT recipe of the CV queue (read by every SEA-RAFT job WHEN THE JOB STARTS).

{
  "input_mode": "gray3" | "2.5d",        gray3 = the slice in all 3 channels (pilot); 2.5d = slices z-1, z, z+1 (edges replicated)
  "iters": null | int,                   inference iterations (null = the checkpoint's default, 4)
  "tto": {"enabled": false, "steps": 30, "lr": 5e-5},   unsupervised test-time optimisation per volume pair
  "loss": {"variant": "none" | "A" | "B", "lam": 0.0}   loss of the `searaft_ft` job (the lambda sweeps A/B use their own grid)
}
Editing the file changes only jobs that have not started yet; each job copies the recipe it used into its own folder.
"""
import json
from pathlib import Path

DEFAULT_RECIPE = {"input_mode": "gray3", "iters": None, "tto": {"enabled": False, "steps": 30, "lr": 5e-5},
                  "loss": {"variant": "none", "lam": 0.0}}
RECIPE_NAME = "searaft_recipe.json"


class RecipeError(ValueError):
    pass


def validate(r):
    if r.get("input_mode") not in ("gray3", "2.5d"):
        raise RecipeError(f"input_mode must be 'gray3' or '2.5d', got {r.get('input_mode')!r}")
    it = r.get("iters")
    if it is not None and not (isinstance(it, int) and it > 0):
        raise RecipeError(f"iters must be null or a positive integer, got {it!r}")
    t = r.get("tto", {})
    if t.get("enabled") and not (int(t.get("steps", 0)) > 0 and float(t.get("lr", 0)) > 0):
        raise RecipeError(f"tto needs steps > 0 and lr > 0, got {t}")
    lo = r.get("loss", {})
    if lo.get("variant") not in ("none", "A", "B"):
        raise RecipeError(f"loss.variant must be none/A/B, got {lo.get('variant')!r}")
    if lo.get("variant") != "none" and not float(lo.get("lam", 0)) > 0:
        raise RecipeError("loss.lam must be > 0 for variant A/B")
    return r


def merged(r):
    """Fill missing keys with the defaults (so an older / partial file keeps working)."""
    out = json.loads(json.dumps(DEFAULT_RECIPE))
    for k, v in (r or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return validate(out)


def write_default(path, **overrides):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = merged(overrides)
        path.write_text(json.dumps(r, indent=2), encoding="utf-8")
    return path


def load(path):
    return merged(json.loads(Path(path).read_text(encoding="utf-8")))


def snapshot(recipe_path, job_dir):
    """Read the recipe NOW and copy it into the job's folder; returns the recipe dict the job must use."""
    r = load(recipe_path)
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / RECIPE_NAME).write_text(json.dumps(r, indent=2), encoding="utf-8")
    return r
