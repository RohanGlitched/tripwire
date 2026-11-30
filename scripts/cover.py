"""README cover: a top-down floor plan drawn from one real rollout (no screenshots).

Ghost footprints: where Unitree's G1 policy puts its feet on an empty floor. Solid footprints: the same walk with a
skateboard laid across the path, up to the fall. Writes docs/cover-light.svg and docs/cover-dark.svg.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripwire import sim  # noqa: E402

W, H = 1280, 520
X0, X1 = -0.15, 2.75  # metres shown
SCALE = (W - 120) / (X1 - X0)
CY = 300  # y=0 line in px


def px(x, y):
    return 60 + (x - X0) * SCALE, CY - y * SCALE


def foot(x, y, side, fill, stroke, opacity=1.0):
    cx, cy = px(x + 0.035, y)
    w, h = 0.18 * SCALE, 0.075 * SCALE
    return (f'<rect x="{cx - w / 2:.1f}" y="{cy - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h / 2:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.4" opacity="{opacity}"/>'
            f'<text x="{cx:.1f}" y="{cy + 4:.1f}" font-size="11" text-anchor="middle" fill="{stroke}" '
            f'opacity="{opacity}">{side[0].upper()}</text>')


def build(theme):
    if theme == "light":
        bg, ink, muted, grid, ghost, solid, board, fall = "#f7f7f5", "#1d2326", "#6b7479", "#e3e6e4", "#b9c1c3", "#1d2326", "#c2410c", "#c2410c"
    else:
        bg, ink, muted, grid, ghost, solid, board, fall = "#121619", "#e8ecec", "#93a0a4", "#232a2e", "#4a555a", "#e8ecec", "#f97316", "#f97316"
    empty = sim.rollout([], seed=0, duration=6.2, record_footfalls=True, jitter=sim.NO_JITTER)
    sk = sim.Placement("skateboard", 1.45, -0.05, 90)
    trip = sim.rollout([sk], seed=0, duration=6.2, record_footfalls=True, jitter=sim.NO_JITTER)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'font-family="ui-sans-serif, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="{bg}"/>']
    # floor grid every 0.5 m
    for k in range(0, 6):
        gx, _ = px(k * 0.5, 0)
        out.append(f'<line x1="{gx:.1f}" y1="160" x2="{gx:.1f}" y2="{H - 40}" stroke="{grid}" stroke-width="1"/>')
        out.append(f'<text x="{gx:.1f}" y="{H - 18}" font-size="12" text-anchor="middle" fill="{muted}">{k * 0.5:g} m</text>')
    out.append(f'<line x1="60" y1="{CY}" x2="{W - 60}" y2="{CY}" stroke="{grid}" stroke-width="1" stroke-dasharray="4 6"/>')
    # ghost footprints (empty floor)
    for t, side, x, y in empty.footfalls:
        if x <= X1 - 0.1:
            out.append(foot(x, y, side, "none", ghost))
    # skateboard across the path
    bx, by = px(sk.x, sk.y)
    bw, bh = 0.20 * SCALE, 0.80 * SCALE
    out.append(f'<rect x="{bx - bw / 2:.1f}" y="{by - bh / 2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="{bw / 2.2:.1f}" '
               f'fill="{board}" opacity="0.16" stroke="{board}" stroke-width="2"/>')
    for sx in (-1, 1):
        for sy in (-1, 1):
            wx, wy = px(sk.x + sy * 0.075, sk.y + sx * 0.29)
            out.append(f'<rect x="{wx - 6:.1f}" y="{wy - 9:.1f}" width="12" height="18" rx="3" fill="{board}"/>')
    out.append(f'<text x="{bx + bw / 2 + 10:.1f}" y="{by - bh / 2 + 16:.1f}" font-size="13" fill="{board}">skateboard, 2.8 kg, '
               f'laid across the path</text>')
    # tripped walk
    steps = [f for f in trip.footfalls]
    for t, side, x, y in steps:
        out.append(foot(x, y, side, bg, solid))
    if trip.fell:
        fx, fy = px(*trip.fall_xy)
        r = 16
        out.append(f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="{r}" fill="none" stroke="{fall}" stroke-width="2.5"/>')
        out.append(f'<line x1="{fx - 9:.1f}" y1="{fy - 9:.1f}" x2="{fx + 9:.1f}" y2="{fy + 9:.1f}" stroke="{fall}" stroke-width="2.5"/>')
        out.append(f'<line x1="{fx - 9:.1f}" y1="{fy + 9:.1f}" x2="{fx + 9:.1f}" y2="{fy - 9:.1f}" stroke="{fall}" stroke-width="2.5"/>')
        out.append(f'<text x="{fx + 24:.1f}" y="{fy + 5:.1f}" font-size="13" fill="{fall}">fell at {trip.fall_time:.2f} s</text>')
    sx0, sy0 = px(0, 0)
    out.append(f'<text x="{sx0 - 30:.1f}" y="{sy0 + 86:.1f}" font-size="12" fill="{muted}">start, 0.5 m/s</text>')
    # title block
    out.append(f'<text x="60" y="78" font-size="46" font-weight="700" fill="{ink}" letter-spacing="-0.5">Tripwire</text>')
    out.append(f'<text x="60" y="114" font-size="19" fill="{muted}">A language model learns what makes a humanoid robot fall, '
               f'and every answer is checked in physics.</text>')
    out.append(f'<text x="{W - 60}" y="78" font-size="13" text-anchor="end" fill="{muted}">outlined: empty floor</text>')
    out.append(f'<text x="{W - 60}" y="98" font-size="13" text-anchor="end" fill="{ink}">solid: same walk, one skateboard</text>')
    out.append(f'<text x="{W - 60}" y="118" font-size="13" text-anchor="end" fill="{muted}">Unitree G1, stock policy, MuJoCo</text>')
    out.append("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    for th in ("light", "dark"):
        p = ROOT / "docs" / f"cover-{th}.svg"
        p.write_text(build(th), encoding="utf-8")
        print("wrote", p)
