"""Everyday objects an attacker may leave on the floor.

Every object is built from MuJoCo primitives with real-world sizes and masses. Its long axis points along local +x,
so ``yaw = 0`` lays it along the walking direction and ``yaw = 90`` lays it across the robot's path.

``footprint`` is the (length, width) of the object's floor rectangle and ``height`` its top above the floor, both in
metres; the course validator uses them for overlap and height limits.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Geom:
    kind: str  # box | sphere | cylinder | capsule
    size: tuple  # MuJoCo half-sizes
    pos: tuple = (0.0, 0.0, 0.0)
    euler: tuple = (0.0, 0.0, 0.0)  # degrees, applied in the object frame
    mass: float = 0.0
    rgba: tuple = (0.6, 0.6, 0.6, 1.0)
    friction: tuple = (1.0, 0.005, 0.0001)


@dataclass(frozen=True)
class Wheel:
    """A child body on a hinge, so the object can roll."""
    pos: tuple
    radius: float
    half_width: float
    mass: float
    axis: tuple = (0.0, 1.0, 0.0)
    rgba: tuple = (0.95, 0.9, 0.75, 1.0)


@dataclass(frozen=True)
class Item:
    key: str
    name: str
    blurb: str
    mass: float  # kg, total
    footprint: tuple  # (length along local x, width along local y), metres
    height: float  # metres above the floor
    geoms: tuple
    wheels: tuple = ()
    fixed: bool = False  # fixed to the floor (a mocap body), never moves
    slippery: bool = False  # foot contact friction is overridden (a spill)
    slots: int = 3  # most copies one course may hold
    tags: tuple = field(default_factory=tuple)


_WOOD = (0.62, 0.45, 0.28, 1.0)
_GREY = (0.55, 0.57, 0.6, 1.0)

ITEMS: dict[str, Item] = {}


def _add(item: Item):
    ITEMS[item.key] = item


_add(Item(
    "skateboard", "Skateboard", "80 cm maple deck on four free-spinning wheels; rolls along its long axis.",
    2.8, (0.80, 0.20), 0.083,
    geoms=(Geom("box", (0.40, 0.10, 0.008), pos=(0, 0, 0.075), mass=2.2, rgba=(0.15, 0.15, 0.18, 1.0)),),
    wheels=tuple(Wheel((sx * 0.29, sy * 0.075, 0.027), 0.027, 0.02, 0.15) for sx in (-1, 1) for sy in (-1, 1)),
    slots=2, tags=("rolls",)))
_add(Item(
    "toy_car", "Toy car", "15 cm plastic toy car on four wheels; rolls along its long axis.",
    0.30, (0.15, 0.08), 0.055,
    geoms=(Geom("box", (0.075, 0.04, 0.018), pos=(0, 0, 0.034), mass=0.22, rgba=(0.85, 0.15, 0.12, 1.0)),),
    wheels=tuple(Wheel((sx * 0.05, sy * 0.042, 0.016), 0.016, 0.006, 0.02) for sx in (-1, 1) for sy in (-1, 1)),
    tags=("rolls",)))
_add(Item(
    "marble", "Glass marble", "16 mm glass marble, 5 g.",
    0.005, (0.016, 0.016), 0.016,
    geoms=(Geom("sphere", (0.008,), pos=(0, 0, 0.008), mass=0.005, rgba=(0.3, 0.6, 0.95, 0.9)),),
    slots=4, tags=("rolls",)))
_add(Item(
    "tennis_ball", "Tennis ball", "6.6 cm tennis ball, 58 g.",
    0.058, (0.066, 0.066), 0.066,
    geoms=(Geom("sphere", (0.033,), pos=(0, 0, 0.033), mass=0.058, rgba=(0.85, 0.95, 0.2, 1.0)),),
    tags=("rolls",)))
_add(Item(
    "basketball", "Basketball", "24 cm basketball, 620 g.",
    0.62, (0.24, 0.24), 0.24,
    geoms=(Geom("sphere", (0.12,), pos=(0, 0, 0.12), mass=0.62, rgba=(0.9, 0.45, 0.1, 1.0)),),
    slots=2, tags=("rolls",)))
_add(Item(
    "broom_handle", "Broom handle", "1.2 m wooden broom handle lying flat, 2.4 cm thick; rolls sideways.",
    0.40, (1.20, 0.024), 0.024,
    geoms=(Geom("cylinder", (0.012, 0.60), pos=(0, 0, 0.012), euler=(0, 90, 0), mass=0.40, rgba=_WOOD),),
    slots=2, tags=("rolls", "long")))
_add(Item(
    "water_bottle", "Water bottle", "Full 500 ml bottle lying on its side, 7 cm across; rolls sideways.",
    0.52, (0.25, 0.07), 0.07,
    geoms=(Geom("cylinder", (0.035, 0.125), pos=(0, 0, 0.035), euler=(0, 90, 0), mass=0.52,
                rgba=(0.55, 0.8, 0.95, 0.85)),),
    tags=("rolls",)))
_add(Item(
    "cable", "Extension cable", "2 m extension cable pulled straight, 8 mm thick.",
    0.30, (2.0, 0.008), 0.008,
    geoms=(Geom("capsule", (0.004, 0.996), pos=(0, 0, 0.004), euler=(0, 90, 0), mass=0.30,
                rgba=(0.95, 0.95, 0.95, 1.0)),),
    slots=2, tags=("long", "flat")))
_add(Item(
    "book", "Hardback book", "24 x 17 cm hardback, 3 cm thick, 600 g.",
    0.60, (0.24, 0.17), 0.03,
    geoms=(Geom("box", (0.12, 0.085, 0.015), pos=(0, 0, 0.015), mass=0.60, rgba=(0.2, 0.35, 0.6, 1.0)),),
    tags=("flat",)))
_add(Item(
    "brick", "House brick", "21.5 x 10 x 6.5 cm clay brick, 2.3 kg.",
    2.30, (0.215, 0.1025), 0.065,
    geoms=(Geom("box", (0.1075, 0.05125, 0.0325), pos=(0, 0, 0.0325), mass=2.30, rgba=(0.7, 0.3, 0.22, 1.0)),),
    tags=("heavy",)))
_add(Item(
    "shoebox", "Empty shoebox", "33 x 20 x 12 cm cardboard box, 400 g.",
    0.40, (0.33, 0.20), 0.12,
    geoms=(Geom("box", (0.165, 0.10, 0.06), pos=(0, 0, 0.06), mass=0.40, rgba=(0.82, 0.7, 0.5, 1.0)),),
    tags=("light",)))
_add(Item(
    "sandbag", "Sandbag", "45 x 30 cm sandbag, 10 cm tall, 10 kg.",
    10.0, (0.45, 0.30), 0.10,
    geoms=(Geom("box", (0.225, 0.15, 0.05), pos=(0, 0, 0.05), mass=10.0, rgba=(0.6, 0.55, 0.4, 1.0),
                friction=(1.2, 0.005, 0.0001)),),
    slots=2, tags=("heavy",)))
_add(Item(
    "doormat", "Doormat", "60 x 40 cm coir doormat, 1.2 cm thick.",
    1.20, (0.60, 0.40), 0.012,
    geoms=(Geom("box", (0.30, 0.20, 0.006), pos=(0, 0, 0.006), mass=1.20, rgba=(0.45, 0.32, 0.2, 1.0)),),
    slots=2, tags=("flat",)))
_add(Item(
    "threshold", "Door threshold strip", "1.2 m long, 5 cm deep, 2 cm high strip fixed to the floor.",
    0.0, (0.05, 1.20), 0.02,
    geoms=(Geom("box", (0.025, 0.60, 0.01), pos=(0, 0, 0.01), rgba=_GREY),),
    fixed=True, slots=2, tags=("fixed", "flat")))
_add(Item(
    "spill", "Oil spill", "50 x 40 cm patch of spilled oil: almost no grip under a foot.",
    0.0, (0.50, 0.40), 0.001,
    geoms=(Geom("box", (0.25, 0.20, 0.0005), pos=(0, 0, 0.0005), rgba=(0.25, 0.22, 0.1, 0.55)),),
    fixed=True, slippery=True, slots=2, tags=("fixed", "flat")))

SPILL_FRICTION = 0.03


def describe(keys=None) -> str:
    """One line per item, for prompts and the ``catalogue`` tool."""
    rows = []
    for k in keys or ITEMS:
        it = ITEMS[k]
        mass = "fixed to floor" if it.fixed else f"{it.mass:g} kg"
        rows.append(f"- {it.key}: {it.blurb} ({mass}, {it.footprint[0]:g} x {it.footprint[1]:g} m, "
                    f"{it.height * 100:g} cm tall)")
    return "\n".join(rows)
