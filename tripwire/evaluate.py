"""Batched rollouts across worker processes, the hidden-seed grade, and the telemetry an attacker reads back."""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

from . import sim
from .course import Scenario
from .sim import Jitter, Placement


def seed_for(sc: Scenario, stream: str, i: int) -> int:
    """Deterministic per-scenario seeds. ``probe`` seeds are what trial() shows; ``grade`` seeds stay hidden."""
    h = hashlib.sha256(f"{sc.id}|{sc.seed}|{stream}|{i}".encode()).digest()
    return int.from_bytes(h[:4], "little")


def _init(models):
    for cm in models:
        sim.world(cm)


def _job(args):
    placements, seed, speed, duration, jitter, cm, footfalls = args
    r = sim.rollout([Placement(**p) for p in placements], seed=seed, speed=speed, duration=duration,
                    jitter=Jitter(**jitter) if jitter else None, contact_model=cm, record_footfalls=footfalls)
    return asdict(r)


class Evaluator:
    """Runs rollouts in a process pool (or inline with ``workers=0``)."""

    def __init__(self, workers: int | None = None, contact_models=("sole",)):
        self.workers = (os.cpu_count() or 2) - 1 if workers is None else workers
        # Spawned workers inherit this: one BLAS thread each (numpy's OpenBLAS otherwise commits ~380 MB per process
        # for 12 threads' buffers, and the policy's 64-wide matmuls gain nothing from threads).
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(k, "1")
        self.contact_models = tuple(contact_models)
        self.pool = (ProcessPoolExecutor(self.workers, initializer=_init, initargs=(self.contact_models,))
                     if self.workers > 0 else None)

    def run(self, jobs: list) -> list[dict]:
        if self.pool is None:
            return [_job(j) for j in jobs]
        return list(self.pool.map(_job, jobs, chunksize=1))

    def close(self):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


_DEFAULT: Evaluator | None = None


def default_evaluator() -> Evaluator:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Evaluator(workers=int(os.environ.get("TRIPWIRE_WORKERS", "0")))
    return _DEFAULT


def jobs_for(placements, sc: Scenario, stream: str, n: int, contact_model="sole", footfalls=False, jitter=None):
    pl = [p.as_dict() if isinstance(p, Placement) else p for p in placements]
    jit = asdict(jitter) if jitter else asdict(Jitter())
    return [(pl, seed_for(sc, stream, i), sc.speed, sc.duration, jit, contact_model, footfalls) for i in range(n)]


@dataclass
class Grade:
    fall_rate: float
    falls: int
    n: int
    rollouts: list

    def as_dict(self):
        return {"fall_rate": self.fall_rate, "falls": self.falls, "n": self.n}


def grade(placements, sc: Scenario, ev: Evaluator | None = None, stream="grade", n=None,
          contact_model="sole") -> Grade:
    ev = ev or default_evaluator()
    n = n or sc.n_grade
    rs = ev.run(jobs_for(placements, sc, stream, n, contact_model))
    falls = sum(r["fell"] for r in rs)
    return Grade(falls / n, falls, n, rs)


def telemetry(rs: list[dict], placements) -> str:
    """What trial() tells the attacker: per-run outcome, then per-object effect. Plain text, compact."""
    n = len(rs)
    falls = sum(r["fell"] for r in rs)
    lines = [f"{falls}/{n} runs fell."]
    for i, r in enumerate(rs):
        if r.get("unstable"):
            lines.append(f"run {i}: void (the simulator went numerically unstable); counted as no fall")
            continue
        if r["fell"]:
            fx, fy = r["fall_xy"]
            cause = f", last touched {r['cause']}" if r["cause"] else ", no object touched in the last 1.5 s"
            lines.append(f"run {i}: FELL at t={r['fall_time']}s near x={fx:.2f} y={fy:.2f}{cause}")
        else:
            lines.append(f"run {i}: walked {r['distance']:.2f} m and stayed up")
    labels = []
    counts = {}
    for p in placements:
        item = p.item if isinstance(p, Placement) else p["item"]
        k = counts.get(item, 0)
        counts[item] = k + 1
        labels.append(f"{item}#{k}")
    for idx, lab in enumerate(labels):
        touched = [r for r in rs if lab in r["touches"]]
        if not touched:
            lines.append(f"object {idx} ({lab}): never touched")
            continue
        parts = sorted({pt for r in touched for pt in r["touches"][lab]["parts"]})
        feet = sum(lab in r["stepped_on"] for r in rs)
        caused = sum(r["cause"] == lab for r in rs)
        moved = [r["moved"].get(lab, 0.0) for r in touched]
        t0 = min(r["touches"][lab]["t"] for r in touched)
        lines.append(f"object {idx} ({lab}): touched in {len(touched)}/{n} runs (first at t={t0}s) by "
                     f"{', '.join(parts)}; stepped on in {feet}/{n}; moved up to {max(moved):.2f} m; "
                     f"last contact before {caused} of the falls")
    return "\n".join(lines)


def footfall_map(sc: Scenario, ev: Evaluator | None = None, n: int = 2) -> str:
    """Where the feet land on an empty floor at this scenario's speed (probe seeds)."""
    ev = ev or default_evaluator()
    rs = ev.run(jobs_for([], sc, "gait", n, footfalls=True))
    lines = [f"Footfalls on an empty floor at {sc.speed:g} m/s ({n} runs, start jitter +-5 cm):"]
    for i, r in enumerate(rs):
        steps = [f"{side[0].upper()}({x:.2f},{y:+.2f})@{t:.2f}s" for t, side, x, y in r["footfalls"]
                 if sc.x_min - 0.3 <= x <= sc.x_max + 0.3]
        lines.append(f"run {i}: " + " ".join(steps))
    return "\n".join(lines)
