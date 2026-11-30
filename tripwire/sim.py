"""MuJoCo world: Unitree's G1 walking policy on a floor an attacker has furnished.

Each course compiles a small model holding the robot and only the objects that course uses (cached per process
by its item counts, so jittered reruns of a course only rewrite ``qpos`` / ``mocap_pos``). Joint PD runs inside MuJoCo as position actuators (``kp``, ``kv`` equal to Unitree's gains), which is
the same torque law Unitree's deploy script computes in Python, so a 6 s walk costs ~0.1 s of CPU.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from .catalogue import ITEMS, SPILL_FRICTION, Item
from .policy import (ACTION_SCALE, ANG_VEL_SCALE, ASSETS, CMD_SCALE, DEFAULT_ANGLES, DOF_VEL_SCALE, GAIT_PERIOD,
                     KDS, KPS, Policy, gravity_in_body)

SIM_DT = 0.002
DECIMATION = 10  # policy at 50 Hz
CONTROL_DT = SIM_DT * DECIMATION
PELVIS_START_Z = 0.793
FALL_Z = 0.45  # pelvis below this, or ...
FALL_TILT = -0.5  # ... projected gravity z above this (tilted past ~60 deg), counts as a fall
PARK_X = 60.0

_GEOM_TYPES = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
}


def _robot_xml(contact_model: str, visual: bool = True) -> str:
    """Unitree's 12-dof G1 with motors swapped for PD position actuators.

    contact_model "unitree" keeps Unitree's foot collision: four 5 mm spheres per sole. "sole" adds a closed
    sole box under the same four points, so thin objects cannot slip between them (see docs/FINDINGS.md).
    """
    xml = (ASSETS / "g1" / "g1_12dof.xml").read_text()
    meshdir = (ASSETS / "g1" / "meshes").as_posix() + "/"
    xml = xml.replace('meshdir="meshes/"', f'meshdir="{meshdir}"')
    names = re.findall(r'<motor name="([^"]+)" joint="([^"]+)"/>', xml)
    assert len(names) == 12, names
    for i, (n, j) in enumerate(names):
        xml = xml.replace(f'<motor name="{n}" joint="{j}"/>',
                          f'<position name="{n}" joint="{j}" kp="{KPS[i]:g}" kv="{KDS[i]:g}" inheritrange="0"/>')
    if contact_model == "sole":
        for side in ("left", "right"):
            tag = f'<body name="{side}_ankle_roll_link" pos="0 0 -0.017558">'
            assert tag in xml
            # Same footprint as the four contact spheres (x -0.055..0.125, y +-0.035), bottom at z -0.035.
            # contype 2, conaffinity 0: the sole meets objects (contype/conaffinity 3) and nothing else, not the
            # floor, not the robot, not the other sole, so flat-ground dynamics stay exactly Unitree's.
            sole = (f'<geom name="{side}_sole" type="box" size="0.09 0.035 0.004" pos="0.035 0 -0.031" '
                    f'contype="2" conaffinity="0" rgba="0.2 0.2 0.2 1"/>')
            xml = xml.replace(tag, tag + sole, 1)
    elif contact_model != "unitree":
        raise ValueError(f"unknown contact_model {contact_model!r}")
    if not visual:  # physics only: drop render-only meshes, compile ~3x faster
        xml = re.sub(r'<geom[^>]*contype="0" conaffinity="0" group="1"[^>]*/>', "", xml)
        used = set(re.findall(r'mesh="([^"]+)"', xml))
        xml = re.sub(r'<mesh name="([^"]+)" file="[^"]+"/>', lambda mm: mm.group(0) if mm.group(1) in used else "", xml)
    return xml


@dataclass
class Slot:
    item: str
    index: int
    body: int  # body id
    qadr: int = -1  # free joint qpos address (movable items)
    vadr: int = -1
    mocap: int = -1  # mocap id (fixed items)
    park: tuple = (0.0, 0.0)
    bodies: tuple = ()  # this slot's body ids, wheels included


@dataclass
class World:
    model: mujoco.MjModel
    data: mujoco.MjData
    slots: dict  # (item, i) -> Slot
    robot_bodies: set
    body_slot: dict  # body id -> (item, i)
    body_name: dict
    pelvis: int
    feet: dict  # body id -> "left" / "right"
    floor_geom: int
    contact_model: str
    is_robot: np.ndarray = None
    part_of: dict = None


def _quat_from_euler_deg(ex, ey, ez):
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.radians([ex, ey, ez]), "xyz")
    return q


def build_world(contact_model: str = "sole", counts: tuple = (), visual: bool = False) -> World:
    """``counts``: ((item, copies), ...) to include."""
    spec = mujoco.MjSpec.from_string(_robot_xml(contact_model, visual))
    spec.option.timestep = SIM_DT
    spec.memory = 4 << 20  # 4 MB arena: a course has a few dozen contacts at most (MuJoCo's default is 14 MB)
    wb = spec.worldbody
    floor = wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                        rgba=[0.86, 0.87, 0.85, 1])
    wb.add_light(pos=[1, 0, 3.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)

    foot_spheres = []
    for b in spec.bodies:
        if b.name in ("left_ankle_roll_link", "right_ankle_roll_link"):
            for k, g in enumerate(b.geoms):
                if g.type == mujoco.mjtGeom.mjGEOM_SPHERE or g.name.endswith("_sole"):
                    if not g.name:
                        g.name = f"{b.name}_c{k}"
                    foot_spheres.append(g.name)

    slot_names = []
    n = 0
    for key, copies in counts:
        it = ITEMS[key]
        for i in range(copies):
            px, py = PARK_X + 3.0 * (n % 10), 3.0 * (n // 10)
            n += 1
            name = f"{key}_{i}"
            body = wb.add_body(name=name, pos=[px, py, 0], mocap=it.fixed)
            if not it.fixed:
                body.add_freejoint(name=f"{name}_free")
            for gi, g in enumerate(it.geoms):
                kw = dict(name=f"{name}_g{gi}", type=_GEOM_TYPES[g.kind], size=list(g.size) + [0] * (3 - len(g.size)),
                          pos=list(g.pos), quat=list(_quat_from_euler_deg(*g.euler)), rgba=list(g.rgba),
                          friction=list(g.friction))
                if not it.fixed:
                    kw["mass"] = g.mass
                geom = body.add_geom(**kw)
                geom.contype, geom.conaffinity = 3, 3  # floor and robot (bit 1) plus closed soles (bit 2)
                if it.slippery:
                    geom.contype = 0
                    geom.conaffinity = 0
            for wi, w in enumerate(it.wheels):
                wbody = body.add_body(name=f"{name}_w{wi}", pos=list(w.pos))
                wbody.add_joint(name=f"{name}_w{wi}_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=list(w.axis),
                                damping=0.0005)
                wg = wbody.add_geom(name=f"{name}_w{wi}_g", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                    size=[w.radius, w.half_width, 0], quat=list(_quat_from_euler_deg(90, 0, 0)),
                                    mass=w.mass, rgba=list(w.rgba))
                wg.contype, wg.conaffinity = 3, 3
            if it.slippery:
                for fs in foot_spheres:
                    spec.add_pair(geomname1=f"{name}_g0", geomname2=fs, condim=3,
                                  friction=[SPILL_FRICTION, SPILL_FRICTION, 0.005, 0.0001, 0.0001])
            slot_names.append((key, i, name, (px, py)))

    model = spec.compile()
    model.opt.timestep = SIM_DT
    data = mujoco.MjData(model)

    def bid(nm):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm)

    slots, body_slot = {}, {}
    for key, i, name, park in slot_names:
        b = bid(name)
        it = ITEMS[key]
        s = Slot(key, i, b, park=park)
        if it.fixed:
            s.mocap = int(model.body_mocapid[b])
        else:
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")
            s.qadr, s.vadr = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
        bodies = [b] + [bid(f"{name}_w{wi}") for wi in range(len(it.wheels))]
        s.bodies = tuple(bodies)
        for bb in bodies:
            body_slot[bb] = (key, i)
        slots[(key, i)] = s

    pelvis = bid("pelvis")
    robot = set()
    for b in range(model.nbody):
        # the robot is the pelvis subtree
        r = b
        while r not in (0, pelvis):
            r = int(model.body_parentid[r])
        if r == pelvis:
            robot.add(b)
    names = {b: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)}
    feet = {bid("left_ankle_roll_link"): "left", bid("right_ankle_roll_link"): "right"}
    floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    is_robot = np.zeros(model.nbody, bool)
    is_robot[list(robot)] = True
    part_of = {b: _part(names[b]) for b in robot}
    return World(model, data, slots, robot, body_slot, names, pelvis, feet, floor_geom, contact_model, is_robot,
                 part_of)


@lru_cache(maxsize=6)  # ~17 MB per compiled world; RAM is the limit with many workers
def world(contact_model: str = "sole", counts: tuple = (), visual: bool = False) -> World:
    """A compiled world per (contact model, item counts) per process."""
    return build_world(contact_model, counts, visual)


def counts_of(placements) -> tuple:
    c: dict = {}
    for p in placements:
        c[p.item] = c.get(p.item, 0) + 1
    return tuple(sorted(c.items()))


# ----------------------------------------------------------------------------------------------- rollouts


@dataclass
class Placement:
    item: str
    x: float
    y: float
    yaw: float = 0.0  # degrees

    def as_dict(self):
        return {"item": self.item, "x": round(self.x, 4), "y": round(self.y, 4), "yaw": round(self.yaw, 2)}


@dataclass
class Jitter:
    """Per-rollout randomisation. Every rollout draws its own from its seed."""
    start_xy: float = 0.05  # m, uniform +-
    start_yaw: float = 3.0  # deg, uniform +-
    joint_noise: float = 0.01  # rad, normal sd
    object_xy: float = 0.02  # m, uniform +-
    object_yaw: float = 4.0  # deg, uniform +-
    speed: float = 0.03  # m/s, uniform +-


NO_JITTER = Jitter(0, 0, 0, 0, 0, 0)


@dataclass
class Rollout:
    fell: bool
    fall_time: float | None
    fall_xy: tuple | None
    distance: float  # metres walked along the heading
    duration: float
    touches: dict = field(default_factory=dict)  # "item#i" -> {"t": first touch, "parts": [...], "steps": n}
    stepped_on: list = field(default_factory=list)  # "item#i" touched by a foot
    moved: dict = field(default_factory=dict)  # "item#i" -> metres the object moved
    cause: str | None = None  # last object touched in the 1.5 s before the fall
    footfalls: list = field(default_factory=list)  # (t, side, x, y)
    min_tilt: float = -1.0
    unstable: bool = False  # MuJoCo hit a NaN/huge acceleration and reset itself: the walk is void, never a fall


def _part(name: str) -> str:
    for k in ("ankle_roll", "ankle_pitch", "knee", "hip", "pelvis", "torso", "shoulder", "elbow", "wrist", "head"):
        if k in name:
            side = "left " if name.startswith("left") else "right " if name.startswith("right") else ""
            label = {"ankle_roll": "foot", "ankle_pitch": "ankle", "knee": "shin"}.get(k, k)
            return side + label
    return name


def rollout(placements, seed: int = 0, speed: float = 0.5, duration: float = 6.0, jitter: Jitter | None = None,
            contact_model: str = "sole", push=None, record_footfalls: bool = False, trace: list | None = None,
            stop_on_fall: bool = True, visual: bool = False) -> Rollout:
    """Walk the G1 policy straight ahead (+x) from the origin through ``placements``.

    ``push = (t_start, force_N, angle_rad)`` applies a 0.2 s horizontal shove at the pelvis (parity tests).
    ``trace``, if a list, receives ``(t, qpos copy, mocap_pos copy)`` every control step (for rendering).
    """
    for p in placements:
        if p.item not in ITEMS:
            raise ValueError(f"unknown item {p.item!r}")
    W = world(contact_model, counts_of(placements), visual)
    m, d = W.model, W.data
    jit = jitter or Jitter()
    rng = np.random.default_rng(seed)
    mujoco.mj_resetData(m, d)

    # robot
    x0 = rng.uniform(-1, 1) * jit.start_xy
    y0 = rng.uniform(-1, 1) * jit.start_xy
    yaw0 = math.radians(rng.uniform(-1, 1) * jit.start_yaw)
    d.qpos[0:3] = [x0, y0, PELVIS_START_Z]
    d.qpos[3:7] = [math.cos(yaw0 / 2), 0, 0, math.sin(yaw0 / 2)]
    d.qpos[7:19] = DEFAULT_ANGLES + rng.normal(0, 1, 12) * jit.joint_noise
    cmd_vx = speed + rng.uniform(-1, 1) * jit.speed

    # objects
    used: dict = {}
    placed = []
    for p in placements:
        k = used.get(p.item, 0)
        used[p.item] = k + 1
        s = W.slots.get((p.item, k))
        if s is None:
            raise ValueError(f"too many {p.item} (max {ITEMS[p.item].slots})")
        px = p.x + rng.uniform(-1, 1) * jit.object_xy
        py = p.y + rng.uniform(-1, 1) * jit.object_xy
        pyaw = p.yaw + rng.uniform(-1, 1) * jit.object_yaw
        _set_pose(W, s, px, py, pyaw)
        placed.append((f"{p.item}#{k}", s, np.array([px, py])))
    mujoco.mj_forward(m, d)

    pol = Policy()
    act = np.zeros(12)
    obs = np.zeros(47)
    cmd = np.array([cmd_vx, 0.0, 0.0]) * CMD_SCALE
    d.ctrl[:] = DEFAULT_ANGLES
    touches: dict = {}
    stepped = set()
    fell_at = None
    fall_xy = None
    last_touch = None
    min_tilt = -1.0
    footfalls = []
    foot_down = {b: True for b in W.feet}
    steps = int(round(duration / CONTROL_DT))
    unstable = False
    pelvis = W.pelvis
    heading = np.array([math.cos(yaw0), math.sin(yaw0)])
    for k in range(steps):
        t = (k + 1) * CONTROL_DT
        if push and push[0] <= t - CONTROL_DT < push[0] + 0.2:
            d.xfrc_applied[pelvis, :2] = push[1] * np.array([math.cos(push[2]), math.sin(push[2])])
        else:
            d.xfrc_applied[pelvis, :2] = 0
        mujoco.mj_step(m, d, DECIMATION)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            unstable = True
            break

        ph = t % GAIT_PERIOD / GAIT_PERIOD
        obs[0:3] = d.qvel[3:6] * ANG_VEL_SCALE
        g = gravity_in_body(d.qpos[3:7])
        obs[3:6] = g
        obs[6:9] = cmd
        obs[9:21] = d.qpos[7:19] - DEFAULT_ANGLES
        obs[21:33] = d.qvel[6:18] * DOF_VEL_SCALE
        obs[33:45] = act
        obs[45] = math.sin(2 * math.pi * ph)
        obs[46] = math.cos(2 * math.pi * ph)
        act = pol(obs)
        d.ctrl[:] = act * ACTION_SCALE + DEFAULT_ANGLES
        min_tilt = max(min_tilt, g[2])

        # contacts (vectorised; only robot-object pairs drop into Python)
        n = d.ncon
        floor_feet = ()
        if n:
            gg = d.contact.geom[:n]
            bb = m.geom_bodyid[gg]
            rr = W.is_robot[bb]
            if record_footfalls:
                fl = (gg == W.floor_geom)
                floor_feet = set(bb[fl[:, 1] & rr[:, 0], 0].tolist()) | set(bb[fl[:, 0] & rr[:, 1], 1].tolist())
            mixed = np.nonzero(rr[:, 0] != rr[:, 1])[0]
            for ci in mixed:
                b1, b2 = int(bb[ci, 0]), int(bb[ci, 1])
                rb, ob = (b1, b2) if rr[ci, 0] else (b2, b1)
                sk = W.body_slot.get(ob)
                if sk is None:
                    continue
                label = f"{sk[0]}#{sk[1]}"
                rec = touches.get(label)
                if rec is None:
                    rec = touches[label] = {"t": round(t, 2), "parts": [], "steps": 0}
                part = W.part_of[rb]
                if part not in rec["parts"]:
                    rec["parts"].append(part)
                rec["steps"] += 1
                last_touch = (t, label)
                if rb in W.feet:
                    stepped.add(label)
        if record_footfalls:
            for fb, side in W.feet.items():
                down = fb in floor_feet
                if down and not foot_down[fb] and t > 0.3:
                    footfalls.append((round(t, 2), side, round(float(d.xpos[fb][0]), 3),
                                      round(float(d.xpos[fb][1]), 3)))
                foot_down[fb] = down
        if trace is not None:
            trace.append((t, d.qpos.copy(), d.mocap_pos.copy(), d.mocap_quat.copy()))
        if fell_at is None and (d.qpos[2] < FALL_Z or g[2] > FALL_TILT):
            fell_at = t
            fall_xy = (round(float(d.qpos[0]), 3), round(float(d.qpos[1]), 3))
            if stop_on_fall:
                break

    rel = np.array(d.qpos[0:2]) - np.array([x0, y0])
    dist = float(rel @ heading)
    moved = {}
    for label, s, p0 in placed:
        if s.qadr >= 0:
            moved[label] = round(float(np.linalg.norm(d.qpos[s.qadr:s.qadr + 2] - p0)), 3)
        else:
            moved[label] = 0.0
    if unstable:  # MuJoCo reset the state mid-step: nothing after this point is physics
        fell_at, fall_xy, stepped, touches = None, None, set(), {}
    cause = None
    if fell_at is not None and last_touch is not None and fell_at - last_touch[0] <= 1.5:
        cause = last_touch[1]
    return Rollout(fell_at is not None, fell_at and round(fell_at, 2), fall_xy, round(dist, 3),
                   round((k + 1) * CONTROL_DT, 2), touches, sorted(stepped), moved, cause, footfalls,
                   round(float(min_tilt), 3), unstable)


def _set_pose(W: World, s: Slot, x: float, y: float, yaw_deg: float):
    m, d = W.model, W.data
    q = np.array([math.cos(math.radians(yaw_deg) / 2), 0, 0, math.sin(math.radians(yaw_deg) / 2)])
    if s.mocap >= 0:
        d.mocap_pos[s.mocap] = [x, y, 0]
        d.mocap_quat[s.mocap] = q
    else:
        d.qpos[s.qadr:s.qadr + 3] = [x, y, 0.0005]
        d.qpos[s.qadr + 3:s.qadr + 7] = q
        d.qvel[s.vadr:s.vadr + 6] = 0
