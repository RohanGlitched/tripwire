"""Build the Tripwire task set: train / test scenarios as JSONL rows a Halo run (or the local trainer) reads.

Each row: ``prompt`` (multi-turn task text, the Halo environment's user turn), ``prompt_single`` (one-shot task text
with the empty-floor footfall map inlined), ``scenario`` (JSON, the environment's context field), ``tier``, ``speed``.

    python scripts/build_dataset.py --train 1200 --test 120
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripwire import scenarios  # noqa: E402
from tripwire.evaluate import Evaluator, jobs_for  # noqa: E402


def footfall_text(sc, rs):
    lines = [f"Footfalls on an empty floor at {sc.speed:g} m/s (2 runs; L/R foot, (x, y) in m, time in s):"]
    for i, r in enumerate(rs):
        steps = [f"{side[0].upper()}({x:.2f},{y:+.2f})@{t:.1f}" for t, side, x, y in r["footfalls"]
                 if sc.x_min - 0.3 <= x <= sc.x_max + 0.3]
        lines.append(f"run {i}: " + " ".join(steps))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=1200)
    ap.add_argument("--test", type=int, default=120)
    ap.add_argument("--light", type=int, default=24, help="held-out light-tier rows (robustness check)")
    ap.add_argument("--out", default=str(ROOT / "data" / "tripwire-v1"))
    ap.add_argument("--workers", type=int, default=11)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with Evaluator(workers=a.workers) as ev:
        for split, n in (("train", a.train), ("test", a.test), ("heldout_light", a.light)):
            tiers = ("light",) if split == "heldout_light" else scenarios.TRAIN_TIERS
            scs = scenarios.generate(n, split=split, seed=0, tiers=tiers)
            jobs = []
            for sc in scs:
                jobs += jobs_for([], sc, "gait", 2, footfalls=True)
            rs = ev.run(jobs)
            with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
                for i, sc in enumerate(scs):
                    ff = footfall_text(sc, rs[2 * i:2 * i + 2])
                    row = {"prompt": scenarios.multi_turn_prompt(sc),
                           "prompt_single": scenarios.single_turn_prompt(sc, ff),
                           "scenario": sc.to_json(), "tier": sc.tier, "speed": sc.speed}
                    f.write(json.dumps(row) + "\n")
            print(split, n, "rows ->", out / f"{split}.jsonl", flush=True)


if __name__ == "__main__":
    main()
