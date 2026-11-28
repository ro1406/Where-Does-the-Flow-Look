"""Logging, seeding, notifications, environment info, timing."""
import json
import platform
import random
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import SEARAFT_DIR

DEFAULT_NTFY_TOPIC = "tester-roro1406"

_LOG_FILE = None


def set_log_file(path):
    global _LOG_FILE
    _LOG_FILE = Path(path)
    _LOG_FILE.parent.mkdir(parents=True, exist_ok=True)


def log(*parts):
    msg = " ".join(str(p) for p in parts)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:  # e.g. Windows cp1252 console / pipe: never let a log line crash a long run
        print(line.encode("ascii", "replace").decode("ascii"), flush=True)
    if _LOG_FILE is not None:
        with open(_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ntfy(topic, msg, title=None):
    """Send a push notification. Never raises."""
    if not topic or "<" in topic or ">" in topic:
        log(f"[ntfy disabled: no topic set] {title or ''} {msg[:200]}")
        return
    try:
        import requests
        headers = {"Title": title} if title else {}
        requests.post(f"https://ntfy.sh/{topic}", data=msg.encode("utf-8"),
                      headers=headers, timeout=10)
    except Exception as e:  # network failures must never crash the run
        log(f"[ntfy failed: {type(e).__name__}: {e}]")


def vendored_commit():
    p = SEARAFT_DIR / "VENDORED_COMMIT.txt"
    if p.exists():
        for line in p.read_text().splitlines():
            if line.startswith("commit"):
                return line.split()[1]
    return "unknown"


def env_info(device="cpu"):
    lines = [f"python: {sys.version.split()[0]}", f"platform: {platform.platform()}"]
    for mod in ["numpy", "scipy", "torch", "torchvision", "cv2", "nibabel", "matplotlib",
                "huggingface_hub", "safetensors", "einops"]:
        try:
            m = __import__(mod)
            lines.append(f"{mod}: {getattr(m, '__version__', '?')}")
        except Exception as e:
            lines.append(f"{mod}: NOT AVAILABLE ({type(e).__name__})")
    try:
        import torch
        lines.append(f"cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            lines.append(f"cuda version: {torch.version.cuda}")
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                lines.append(f"gpu{i}: {p.name}, {p.total_memory / 2**30:.1f} GB")
    except Exception:
        pass
    lines.append(f"requested device: {device}")
    lines.append(f"SEA-RAFT vendored commit: {vendored_commit()}")
    try:
        from . import vendor
        for k, v in vendor.commits().items():
            if k != "SEA-RAFT":
                lines.append(f"{k} vendored commit: {v}")
    except Exception as e:  # noqa: BLE001
        lines.append(f"(vendored commits unavailable: {e})")
    return "\n".join(lines)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


class Timings:
    """Accumulates measured per-unit timings: name -> (total_seconds, count)."""

    def __init__(self):
        self.data = {}

    def add(self, name, seconds, count=1):
        t, c = self.data.get(name, (0.0, 0))
        self.data[name] = (t + seconds, c + count)

    def per_unit(self, name, default=None):
        if name not in self.data or self.data[name][1] == 0:
            return default
        t, c = self.data[name]
        return t / c

    @contextmanager
    def measure(self, name, count=1):
        t0 = time.perf_counter()
        yield
        self.add(name, time.perf_counter() - t0, count)

    def to_dict(self):
        return {k: {"total_s": t, "count": c, "per_unit_s": t / max(c, 1)}
                for k, (t, c) in self.data.items()}

    @classmethod
    def from_dict(cls, d):
        o = cls()
        for k, v in d.items():
            o.data[k] = (v["total_s"], v["count"])
        return o


def fmt_secs(s):
    if s is None or not np.isfinite(s):
        return "?"
    s = int(s)
    h, m = divmod(s, 3600)
    m, sec = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{sec:02d}s"


def format_exc(e):
    return f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"


def resolve_device(device):
    import torch
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return device
