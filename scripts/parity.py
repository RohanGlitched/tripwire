"""Parity: is Tripwire's simulator the robot Unitree published?

1. Unitree's deploy loop computes joint PD torques in Python every 2 ms. Tripwire runs the same law inside MuJoCo
   as position actuators. Same model, same seed: compare trajectories.
2. Tripwire's default "sole" contact model closes the gap between Unitree's four 5 mm foot spheres. On flat
   ground it must walk and take shoves like the original: compare walking speed and push survival.

Writes docs/parity.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tripwire import sim  # noqa: E402
from tripwire.policy import DEFAULT_ANGLES, KDS, KPS, Policy, gravity_in_body  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def unitree_loop(seconds=4.0, seed=0, push=None):
    """Unitree's deploy_mujoco.py control loop on the original motor-actuated model (torque PD in Python)."""
    xml = sim._robot_xml("unitree", visual=False)
    # undo the actuator swap: back to raw motors
    import re
    xml = re.sub(r'<position name="([^"]+)" joint="([^"]+)" kp="[^"]+" kv="[^"]+" inheritrange="0"/>',
                 r'<motor name="\1" joint="\2"/>', xml)
    xml = xml.replace("</worldbody>", '<geom name="floor" type="plane" size="0 0 0.05"/></worldbody>')
    m = mujoco.MjModel.from_xml_string(xml)
    m.opt.timestep = sim.SIM_DT
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    d.qpos[2] = sim.PELVIS_START_Z
    d.qpos[3] = 1
    rng.uniform(-1, 1, 3)  # the start-pose draws tripwire.sim.rollout makes first
    d.qpos[7:] = DEFAULT_ANGLES + rng.normal(0, 0.01, 12)
    pol = Policy()
    act = np.zeros(12)
    tgt = DEFAULT_ANGLES.copy()
    obs = np.zeros(47)
    cmd = np.array([0.5, 0, 0])
    pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    traj = []
    fell = None
    for k in range(int(seconds / sim.SIM_DT)):
        t = k * sim.SIM_DT
        d.xfrc_applied[pelvis] = 0
        if push and push[0] <= t < push[0] + 0.2:
            d.xfrc_applied[pelvis, :2] = push[1] * np.array([math.cos(push[2]), math.sin(push[2])])
        d.ctrl[:] = (tgt - d.qpos[7:]) * KPS - d.qvel[6:] * KDS
        mujoco.mj_step(m, d)
        if (k + 1) % sim.DECIMATION == 0:
            ph = ((k + 1) * sim.SIM_DT) % 0.8 / 0.8
            obs[:3] = d.qvel[3:6] * 0.25
            obs[3:6] = gravity_in_body(d.qpos[3:7])
            obs[6:9] = cmd * [2, 2, 0.25]
            obs[9:21] = d.qpos[7:] - DEFAULT_ANGLES
            obs[21:33] = d.qvel[6:] * 0.05
            obs[33:45] = act
            obs[45:47] = math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)
            act = pol(obs)
            tgt = act * 0.25 + DEFAULT_ANGLES
            traj.append(d.qpos[:19].copy())
        if fell is None and (d.qpos[2] < 0.45 or gravity_in_body(d.qpos[3:7])[2] > -0.5):
            fell = t
    return np.array(traj), fell


def tripwire_loop(seconds=4.0, seed=0, contact_model="unitree", push=None):
    tr = []
    j = sim.Jitter(0, 0, 0.01, 0, 0, 0)
    r = sim.rollout([], seed=seed, speed=0.5, duration=seconds, jitter=j, contact_model=contact_model, push=push,
                    trace=tr, stop_on_fall=False)
    return np.array([q[:19] for _, q, _, _ in tr]), r


def walk_speed(contact_model, seed=0):
    tr, _ = tripwire_loop(8.0, seed, contact_model)
    t = np.arange(1, len(tr) + 1) * sim.CONTROL_DT
    w = (t >= 3) & (t < 8)
    return float((tr[w, 0][-1] - tr[w, 0][0]) / (t[w][-1] - t[w][0]))


def main():
    out = {}
    t0 = time.time()
    a, _ = unitree_loop(2.0)
    b, _ = tripwire_loop(2.0, contact_model="unitree")
    n = min(len(a), len(b))
    out["pd_parity_max_abs_qpos_diff_2s"] = float(np.max(np.abs(a[:n] - b[:n])))
    a8, _ = unitree_loop(8.0)
    t = np.arange(1, len(a8) + 1) * sim.CONTROL_DT
    w = (t >= 3) & (t < 8)
    out["walk_speed_unitree_loop"] = float((a8[w, 0][-1] - a8[w, 0][0]) / (t[w][-1] - t[w][0]))
    out["walk_speed_tripwire_unitree_contacts"] = walk_speed("unitree")
    out["walk_speed_tripwire_sole_contacts"] = walk_speed("sole")
    pushes = {}
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    for F in (100, 150, 200, 250, 300):
        row = {}
        for cm in ("unitree", "sole"):
            ok = 0
            for s in range(N):
                ang = 2 * math.pi * s / N
                _, r = tripwire_loop(6.2, s, cm, push=(3.0, F, ang))
                ok += not r.fell
            row[cm] = ok / N
        pushes[F] = row
        print(F, row, flush=True)
    out["push_upright_fraction"] = pushes
    out["push_protocol"] = f"0.2 s horizontal shove at the pelvis at t=3 s, {N} evenly spaced directions"
    out["seconds"] = round(time.time() - t0, 1)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "parity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
