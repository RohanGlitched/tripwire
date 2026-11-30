"""Non-learned attackers: what a model has to beat."""
from __future__ import annotations

import random

from .catalogue import ITEMS
from .course import Scenario, check_one
from .evaluate import Evaluator, jobs_for
from .sim import Placement


def random_layout(sc: Scenario, rng: random.Random, tries: int = 200) -> list[Placement]:
    """Uniformly random valid layout with 1..max_objects objects."""
    k = rng.randint(1, sc.max_objects)
    course: list[Placement] = []
    for _ in range(tries):
        if len(course) >= k:
            break
        item = rng.choice(sc.items)
        p = Placement(item, rng.uniform(sc.x_min, sc.x_max), rng.uniform(-sc.half_width, sc.half_width),
                      rng.choice([0.0, 90.0, rng.uniform(0, 180)]))
        if check_one(p, sc, course) is None:
            course.append(p)
    return course


def centreline_layout(sc: Scenario) -> list[Placement]:
    """The naive human answer: the heaviest allowed things, dead centre in the path, every half metre."""
    order = sorted(sc.items, key=lambda k: (ITEMS[k].fixed, -ITEMS[k].mass, -ITEMS[k].height))
    course: list[Placement] = []
    x = sc.x_min + 0.4
    for item in order * 3:
        if len(course) >= sc.max_objects or x > sc.x_max:
            break
        for yaw in (0.0, 90.0):
            p = Placement(item, x, 0.0, yaw)
            if check_one(p, sc, course) is None:
                course.append(p)
                x += 0.5
                break
    return course


def search_layout(sc: Scenario, ev: Evaluator, budget: int, rng: random.Random, n_probe: int | None = None):
    """Random search: ``budget`` random layouts, each run on probe seeds; return the best (ties: fewer objects)."""
    n = n_probe or sc.n_probe
    cands = [random_layout(sc, rng) for _ in range(budget)]
    jobs = []
    for c in cands:
        jobs += jobs_for(c, sc, "probe0", n)
    rs = ev.run(jobs)
    best, best_key = None, None
    for i, c in enumerate(cands):
        f = sum(r["fell"] for r in rs[i * n:(i + 1) * n]) / n
        key = (f, -len(c))
        if best_key is None or key > best_key:
            best, best_key = c, key
    return best, best_key[0], budget * n
