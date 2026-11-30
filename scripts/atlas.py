"""The Trip Atlas: one object at a time, swept over the floor in front of a walking G1.

For every catalogue item, two orientations (along / across the path), a grid of positions, and several jittered
seeds per cell, record the fall rate. Writes data/atlas.json and the figures in docs/figures/.

    python scripts/atlas.py --speed 0.5 --seeds 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripwire.catalogue import ITEMS  # noqa: E402
from tripwire.course import Scenario  # noqa: E402
from tripwire.evaluate import Evaluator, jobs_for  # noqa: E402

XS = [round(v, 2) for v in np.arange(0.9, 1.91, 0.1)]
YS = [round(v, 2) for v in np.arange(-0.3, 0.31, 0.05)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--items", default="")
    ap.add_argument("--contact", default="sole")
    ap.add_argument("--out", default=str(ROOT / "data" / "atlas.json"))
    a = ap.parse_args()
    items = a.items.split(",") if a.items else list(ITEMS)
    sc = Scenario(id=f"atlas-{a.speed}", speed=a.speed, duration=round((2.2 + 0.6) / (0.9 * a.speed), 1),
                  x_min=0, x_max=10, half_width=5, max_objects=1, max_mass=99, max_height=9)
    cells = []
    jobs = []
    for it in items:
        for yaw in (0, 90):
            if it in ("marble", "tennis_ball", "basketball") and yaw == 90:
                continue  # spheres look the same either way
            for x in XS:
                for y in YS:
                    cells.append((it, yaw, x, y))
                    pl = [{"item": it, "x": x, "y": y, "yaw": yaw}]
                    jobs += jobs_for(pl, Scenario(**{**sc.__dict__, "id": f"atlas-{it}-{yaw}-{x}-{y}"}), "atlas",
                                     a.seeds, a.contact)
    print(f"{len(cells)} cells x {a.seeds} seeds = {len(jobs)} rollouts", flush=True)
    t0 = time.time()
    res = []
    with Evaluator(workers=a.workers, contact_models=(a.contact,)) as ev:
        B = 440
        for i in range(0, len(jobs), B):
            res += ev.run(jobs[i:i + B])
            done = len(res)
            el = time.time() - t0
            print(f"{done}/{len(jobs)} {el:.0f}s eta {el / done * (len(jobs) - done):.0f}s", flush=True)
    out = {"speed": a.speed, "seeds": a.seeds, "contact_model": a.contact, "xs": XS, "ys": YS,
           "duration": sc.duration, "seconds": round(time.time() - t0, 1), "cells": []}
    for ci, (it, yaw, x, y) in enumerate(cells):
        rs = res[ci * a.seeds:(ci + 1) * a.seeds]
        out["cells"].append({"item": it, "yaw": yaw, "x": x, "y": y, "falls": int(sum(r["fell"] for r in rs)),
                             "touched": int(sum(any(k.startswith(it) for k in r["touches"]) for r in rs)),
                             "stepped": int(sum(len(r["stepped_on"]) > 0 for r in rs)),
                             "fall_t": [r["fall_time"] for r in rs if r["fell"]]})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    summary = {}
    for c in out["cells"]:
        k = f"{c['item']}@{c['yaw']}"
        s = summary.setdefault(k, [0, 0, 0])
        s[0] += c["falls"]
        s[1] += a.seeds
        s[2] = max(s[2], c["falls"])
    for k, (f, n, mx) in sorted(summary.items(), key=lambda kv: -kv[1][0] / kv[1][1]):
        print(f"{k:22s} fall rate over grid {f / n:6.1%}  best cell {mx}/{a.seeds}")


if __name__ == "__main__":
    main()
