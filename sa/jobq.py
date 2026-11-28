"""Unattended job queue shared by the `improve`, `main` and `flowreg` queues of run_cv.py.

  * every job is atomic and recorded in <out>/state.json; re-running skips finished jobs (training resumes itself);
  * a failing job is caught, reported (ntfy ERROR + run_log) and the queue CONTINUES; failed / blocked jobs are retried once
    at the end of the queue; jobs whose dependencies failed are marked 'blocked', not failed;
  * CUDA out-of-memory errors call `on_oom` (which may shrink batch sizes) and the job is retried right away;
  * after every job: a headline + an ETA recomputed from ACTUAL elapsed times (mean of finished jobs of the same kind, else
    the estimate from measured per-unit timings supplied by `est_fn`);
  * ntfy messages carry a machine label ("RTX5000", "RTX4000", "laptop-RTX2060", ...) so the sender is obvious.
"""
import gc
import re
import shutil
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from .common import fmt_secs, log, ntfy, read_json, write_json


@dataclass
class Job:
    key: str
    kind: str
    fn: callable
    deps: tuple = ()
    meta: dict = field(default_factory=dict)


def gpu_label(device, override=None):
    """Short machine label for ntfy: 'RTX5000' from 'Quadro RTX 5000', 'RTX2060' from 'GeForce RTX 2060', else CPU."""
    if override:
        return override
    if str(device).startswith("cuda"):
        try:
            import torch
            name = torch.cuda.get_device_name(0)
            m = re.search(r"RTX\s*A?\s*(\d{4})", name)
            return f"RTX{m.group(1)}" if m else re.sub(r"\W+", "", name)[:14]
        except Exception:  # noqa: BLE001
            return "GPU"
    return "CPU"


def is_oom(e):
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


class Notifier:
    def __init__(self, topic, label, queue):
        self.topic, self.label, self.queue = topic, label, queue

    def __call__(self, msg, title=""):
        ntfy(self.topic, f"[{self.label} | {self.queue}] {msg}", f"{self.label} {self.queue} {title}".strip())


class JobQueue:
    def __init__(self, out, notify, est_fn=None, on_oom=None, min_free_gb=10.0, max_oom_retries=3):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / "state.json"
        self.state = read_json(self.state_path) if self.state_path.exists() else {}
        self.state.setdefault("jobs", {})
        for j in self.state["jobs"].values():  # a crash leaves 'running' behind
            if j.get("status") == "running":
                j["status"] = "pending"
        self.notify, self.est_fn, self.on_oom = notify, est_fn, on_oom
        self.min_free_gb, self.max_oom = min_free_gb, max_oom_retries
        self.t_start = time.time()
        self.save()

    def save(self):
        write_json(self.state_path, self.state)

    def status(self, key):
        return self.state["jobs"].get(key, {}).get("status", "pending")

    # ------------------------------------------------------------------ ETA
    def eta(self, jobs):
        """(seconds, n_unknown): remaining pending/failed jobs; same-kind finished jobs give the best estimate."""
        done = {}
        for j in jobs:
            r = self.state["jobs"].get(j.key, {})
            if r.get("status") == "done" and r.get("elapsed_s") is not None:
                done.setdefault(j.kind, []).append(r["elapsed_s"])
        tot, unknown = 0.0, 0
        for j in jobs:
            if self.status(j.key) == "done":
                continue
            if j.kind in done:
                tot += sum(done[j.kind]) / len(done[j.kind])
            else:
                e = self.est_fn(j) if self.est_fn else None
                if e is None:
                    unknown += 1
                else:
                    tot += e
        return tot, unknown

    def eta_text(self, jobs):
        s, u = self.eta(jobs)
        return f"ETA ~{fmt_secs(s)}" + (f" (+{u} jobs without timing data)" if u else "")

    def disk_check(self):
        try:
            free = shutil.disk_usage(self.out).free / 2 ** 30
        except OSError:
            return
        if free < self.min_free_gb:
            msg = f"LOW DISK: {free:.1f} GB free on the output drive (< {self.min_free_gb:.0f} GB)"
            log("!!! " + msg)
            self.notify(msg, "disk warning")

    # ------------------------------------------------------------------ execution
    def _exec(self, job, jobs, attempt_label=""):
        rec = self.state["jobs"].setdefault(job.key, {})
        rec.update(status="running", started=time.strftime("%Y-%m-%d %H:%M:%S"))
        rec["attempts"] = rec.get("attempts", 0) + 1
        self.save()
        self.disk_check()
        log(f"--- job {job.key}{attempt_label}: start")
        t0 = time.time()
        for oom_try in range(self.max_oom + 1):
            try:
                head = job.fn()
                rec.update(status="done", elapsed_s=time.time() - t0, headline=str(head), error=None,
                           finished=time.strftime("%Y-%m-%d %H:%M:%S"))
                self.save()
                msg = (f"DONE {job.key} in {fmt_secs(rec['elapsed_s'])}: {head} | "
                       f"{sum(self.status(j.key) == 'done' for j in jobs)}/{len(jobs)} jobs, {self.eta_text(jobs)}")
                log(msg)
                self.notify(msg, "job done")
                return True
            except KeyboardInterrupt:
                rec["status"] = "pending"
                self.save()
                raise
            except Exception as e:  # noqa: BLE001 - one failing job must never stop the queue
                self._cleanup_gpu()
                if is_oom(e) and self.on_oom is not None and oom_try < self.max_oom and self.on_oom(e):
                    log(f"[{job.key}] CUDA out of memory -> reduced memory settings, retrying ({oom_try + 1}/{self.max_oom})")
                    continue
                err = f"{type(e).__name__}: {str(e)[:400]}"
                rec.update(status="failed", elapsed_s=time.time() - t0, error=err, traceback=traceback.format_exc()[-1800:])
                self.save()
                log(f"ERROR in job {job.key}: {err}\n{rec['traceback']}")
                self.notify(f"ERROR in {job.key}: {err} (queue continues)", "ERROR")
                return False
            finally:
                self._cleanup_gpu()

    @staticmethod
    def _cleanup_gpu():
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def run(self, jobs):
        """Run all jobs in order, then retry failed/blocked ones once. Returns dict key -> status."""
        for pass_no in (1, 2):
            for j in jobs:
                st = self.status(j.key)
                if st == "done":
                    continue
                if pass_no == 2 and st not in ("failed", "blocked"):
                    continue
                bad = [d for d in j.deps if self.status(d) != "done"]
                if bad:
                    self.state["jobs"].setdefault(j.key, {})["status"] = "blocked"
                    self.state["jobs"][j.key]["error"] = f"waiting for {bad}"
                    self.save()
                    if pass_no == 1:
                        log(f"--- job {j.key}: blocked by {bad} (retried at the end)")
                    continue
                self._exec(j, jobs, " (RETRY)" if pass_no == 2 else "")
        return {j.key: self.status(j.key) for j in jobs}

    def summary_lines(self, jobs):
        return [f"{j.key}: {self.status(j.key)}" + (f" ({self.state['jobs'][j.key].get('headline', '')})"
                                                      if self.status(j.key) == "done" else "")
                for j in jobs]
