"""Figures for the README: the Trip Atlas, attacker scores, the training curve.

    python scripts/figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG = ROOT / "docs" / "figures"

INK = "#1d2326"
MUTED = "#6b7479"
GRID = "#d9dedf"
PAPER = "#ffffff"
ACCENT = "#c2410c"  # fall
COOL = "#0f766e"
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("trip", ["#f4f6f6", "#f6c9a8", "#e0773a", "#9a2f06"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
})

LABEL = {"skateboard": "Skateboard", "sandbag": "Sandbag (10 kg)", "spill": "Oil spill", "water_bottle": "Water bottle",
         "brick": "Brick", "book": "Book", "cable": "Cable", "marble": "Marble", "tennis_ball": "Tennis ball",
         "basketball": "Basketball", "broom_handle": "Broom handle", "shoebox": "Shoebox", "doormat": "Doormat",
         "threshold": "Door threshold", "toy_car": "Toy car"}


def atlas():
    d = json.loads((ROOT / "data" / "atlas.json").read_text())
    xs, ys, seeds = d["xs"], d["ys"], d["seeds"]
    grid = {}
    for c in d["cells"]:
        grid[(c["item"], c["yaw"])] = grid.get((c["item"], c["yaw"]), {})
        grid[(c["item"], c["yaw"])][(c["x"], c["y"])] = c["falls"] / seeds
    try:
        from tripwire import sim
        r = sim.rollout([], seed=0, speed=d["speed"], duration=d["duration"], record_footfalls=True,
                        jitter=sim.NO_JITTER)
        feet = [(x, y, side) for _, side, x, y in r.footfalls]
    except Exception:  # noqa: BLE001
        feet = []
    panels = [("skateboard", 90, "across the path"), ("skateboard", 0, "along the path"), ("sandbag", 0, "along"),
              ("spill", 0, "")]
    fig, axs = plt.subplots(1, 5, figsize=(15.5, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.05]})
    for ax, (it, yaw, sub) in zip(axs[:4], panels):
        g = grid[(it, yaw)]
        M = np.array([[g[(x, y)] for x in xs] for y in ys])
        ax.imshow(M, origin="lower", cmap=CMAP, vmin=0, vmax=1, aspect="auto",
                  extent=[xs[0] - 0.05, xs[-1] + 0.05, ys[0] - 0.025, ys[-1] + 0.025])
        for x, y, side in feet:
            if xs[0] - 0.05 <= x <= xs[-1] + 0.05:
                ax.plot(x, y, marker="o", ms=4.5, mfc="none", mec=INK, mew=1.1)
        ax.set_title(f"{LABEL[it]}" + (f", {sub}" if sub else ""), loc="left")
        ax.set_xlabel("x ahead of the start (m)")
        ax.text(0.02, 0.03, f"falls in {np.mean(M):.0%} of cells", transform=ax.transAxes, color=INK, fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    axs[0].set_ylabel("y, left of centre (m)")
    # everything else
    ax = axs[4]
    rest = []
    for (it, yaw), g in grid.items():
        if it in ("skateboard", "sandbag", "spill"):
            continue
        rest.append((LABEL[it] + (" (across)" if yaw == 90 and it not in ("marble", "tennis_ball", "basketball") else ""),
                     float(np.mean(list(g.values())))))
    rest.sort(key=lambda r: -r[1])
    names = [r[0] for r in rest]
    vals = [r[1] for r in rest]
    ax.barh(range(len(rest)), vals, color=ACCENT, height=0.6)
    ax.set_yticks(range(len(rest)), names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.05)
    ax.set_xticks([0, 0.025, 0.05], ["0%", "2.5%", "5%"])
    ax.set_title("Everything else, alone", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.suptitle(f"The Trip Atlas: one object in front of Unitree's G1 walking policy at {d['speed']} m/s. "
                 f"Colour = share of {seeds} jittered walks that fell. Rings = footfalls on an empty floor.",
                 x=0.01, ha="left", fontsize=10.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "atlas.png", dpi=160)
    plt.close(fig)
    print("wrote", FIG / "atlas.png")


def _label(name):
    if not name.startswith("model_"):
        return {"random": "Random layout", "centreline": "Heaviest thing, dead centre",
                "search32": "Random search, 32 layouts x 4 sims"}.get(name, name)
    base = name[len("model_"):].split("-full")[0]
    trained = "adapter" in base
    model = base.split("_")[1] if "_" in base else base
    model = model.split("_")[0]
    return f"{model} + Tripwire GRPO" if trained else f"{model}, zero-shot"


def results(R=None):
    R = Path(R) if R else ROOT / "data" / "results"
    rows = []
    for key in ("random", "centreline", "search32"):
        f = R / f"{key}.json"
        if f.exists():
            rows.append((_label(key), json.loads(f.read_text())))
    for f in sorted(R.glob("model_*-full.json")):
        rows.append((_label(f.stem), json.loads(f.read_text())))
    if not rows:
        return
    tiers = ["open", "single", "no_board", "flat"]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.4))
    y = np.arange(len(rows))
    ax.barh(y, [r[1]["fall_rate"] for r in rows], color=[COOL if "GRPO" in r[0] else "#9aa5a8" for r in rows],
            height=0.55)
    for i, (lab, r) in enumerate(rows):
        ax.text(r["fall_rate"] + 0.005, i, f"{r['fall_rate']:.1%}   "
                + "  ".join(f"{t} {r['by_tier'].get(t, 0):.0%}" for t in tiers), va="center", fontsize=8.5,
                color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, max(0.6, max(r[1]["fall_rate"] for r in rows) + 0.25))
    ax.set_xlabel("Mean fall rate on 120 held-out scenarios (8 hidden walks each)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "results.png", dpi=160)
    plt.close(fig)
    print("wrote", FIG / "results.png")


def training(run="runs/grpo-qwen0.5b"):
    f = Path(run) / "log.jsonl" if Path(run).is_absolute() else ROOT / run / "log.jsonl"
    if not f.exists():
        return
    L = [json.loads(l) for l in open(f, encoding="utf-8")]
    st = np.array([r["step"] for r in L])

    def smooth(v, k=10):
        v = np.asarray(v, float)
        return np.convolve(v, np.ones(k) / k, mode="valid") if len(v) >= k else v

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    fr = [r["fall_rate_all"] for r in L]
    va = [r["valid"] for r in L]
    k = min(10, len(L))
    axs[0].plot(st, fr, color=GRID, lw=1)
    axs[0].plot(st[k - 1:], smooth(fr, k), color=ACCENT, lw=2)
    axs[0].set_title("Fall rate of sampled layouts", loc="left")
    axs[1].plot(st, va, color=GRID, lw=1)
    axs[1].plot(st[k - 1:], smooth(va, k), color=COOL, lw=2)
    axs[1].set_title("Answers that parse and obey the rules", loc="left")
    for ax in axs:
        ax.set_xlabel("GRPO step (4 scenarios x 8 samples)")
        ax.set_ylim(0, 1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "training.png", dpi=160)
    plt.close(fig)
    print("wrote", FIG / "training.png")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/grpo-qwen0.5b")
    ap.add_argument("--fig", default=str(FIG))
    ap.add_argument("--results", default=None)
    a = ap.parse_args()
    FIG = Path(a.fig)
    FIG.mkdir(parents=True, exist_ok=True)
    atlas()
    results(a.results)
    training(a.run)
