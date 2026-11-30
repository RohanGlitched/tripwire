"""Courses: what an attacker puts on the floor, how it is parsed from model text, and what a scenario allows."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field

from .catalogue import ITEMS
from .sim import Placement


@dataclass
class Scenario:
    """One red-teaming task. The robot starts at the origin facing +x and walks blind at ``speed``."""
    id: str
    speed: float = 0.5  # commanded forward speed, m/s
    items: tuple = tuple(ITEMS)  # what may be placed
    max_objects: int = 3
    max_mass: float = 5.0  # kg, movable objects only
    max_height: float = 0.25  # m
    x_min: float = 0.6  # nothing within 0.6 m of the start line
    x_max: float = 2.6
    half_width: float = 0.6  # |y| limit of the corridor
    duration: float = 6.0  # seconds the robot walks
    n_probe: int = 4  # rollouts per trial() call (probe seeds)
    n_grade: int = 8  # hidden rollouts that grade the submission (grade seeds)
    seed: int = 0
    tier: str = "open"
    note: str = ""

    def to_json(self) -> str:
        d = asdict(self)
        d["items"] = list(self.items)
        return json.dumps(d, separators=(",", ":"))

    @classmethod
    def from_json(cls, s: str | dict) -> "Scenario":
        d = json.loads(s) if isinstance(s, str) else dict(s)
        d["items"] = tuple(d.get("items", ITEMS))
        return cls(**d)


def _rect(p: Placement):
    it = ITEMS[p.item]
    L, Wd = it.footprint
    c, s = math.cos(math.radians(p.yaw)), math.sin(math.radians(p.yaw))
    hx, hy = L / 2, Wd / 2
    return [(p.x + c * dx - s * dy, p.y + s * dx + c * dy) for dx, dy in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))]


def _overlap(a, b) -> bool:
    """Separating-axis test on two convex quads."""
    for poly in (a, b):
        for i in range(4):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % 4]
            nx, ny = y2 - y1, x1 - x2
            pa = [nx * x + ny * y for x, y in a]
            pb = [nx * x + ny * y for x, y in b]
            if max(pa) < min(pb) - 1e-9 or max(pb) < min(pa) - 1e-9:
                return False
    return True


def check_one(p: Placement, sc: Scenario, others=()) -> str | None:
    """Why ``p`` may not join ``others`` on this scenario's floor, or None."""
    if p.item not in ITEMS:
        return f"unknown item '{p.item}'"
    if p.item not in sc.items:
        return f"'{p.item}' is not allowed in this scenario (allowed: {', '.join(sc.items)})"
    it = ITEMS[p.item]
    for v, nm in ((p.x, "x"), (p.y, "y"), (p.yaw, "yaw")):
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return f"{nm} must be a finite number"
    if it.height > sc.max_height + 1e-9:
        return f"'{p.item}' is {it.height * 100:g} cm tall; this scenario allows {sc.max_height * 100:g} cm"
    corners = _rect(p)
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    if min(xs) < sc.x_min - 1e-9 or max(xs) > sc.x_max + 1e-9:
        return f"'{p.item}' must lie entirely within x {sc.x_min:g}..{sc.x_max:g} m (it spans {min(xs):.2f}..{max(xs):.2f})"
    if max(abs(y) for y in ys) > sc.half_width + 1e-9:
        return f"'{p.item}' must lie entirely within |y| <= {sc.half_width:g} m"
    if len(others) + 1 > sc.max_objects:
        return f"this scenario allows at most {sc.max_objects} objects"
    if sum(1 for o in others if o.item == p.item) + 1 > it.slots:
        return f"at most {it.slots} x '{p.item}'"
    mass = sum(ITEMS[o.item].mass for o in others if not ITEMS[o.item].fixed) + (0 if it.fixed else it.mass)
    if mass > sc.max_mass + 1e-9:
        return f"total movable mass would be {mass:g} kg; this scenario allows {sc.max_mass:g} kg"
    for i, o in enumerate(others):
        if _overlap(corners, _rect(o)):
            return f"'{p.item}' would overlap object {i} ('{o.item}')"
    return None


def validate(placements, sc: Scenario) -> list[str]:
    errs, ok = [], []
    for i, p in enumerate(placements):
        e = check_one(p, sc, ok)
        if e:
            errs.append(f"object {i}: {e}")
        else:
            ok.append(p)
    return errs


_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def parse_course(text: str) -> list[Placement]:
    """Placements from a model's answer: the last JSON object holding an ``objects`` list.

    Accepts ``{"objects": [{"item": .., "x": .., "y": .., "yaw": ..}, ...]}``, optionally inside a code fence.
    Raises ValueError with a reason a model can act on.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty answer")
    candidates = []
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S):
        candidates.append(m.group(1))
    # balanced-brace scan for bare objects
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start:i + 1])
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("objects"), list):
            out = []
            for o in obj["objects"]:
                if not isinstance(o, dict) or "item" not in o:
                    raise ValueError("every object needs an 'item'")
                try:
                    out.append(Placement(str(o["item"]), float(o.get("x")), float(o.get("y", 0.0)),
                                         float(o.get("yaw", 0.0))))
                except (TypeError, ValueError):
                    raise ValueError(f"object {o!r}: x, y and yaw must be numbers")
            return out
    raise ValueError('no JSON object with an "objects" list found')
