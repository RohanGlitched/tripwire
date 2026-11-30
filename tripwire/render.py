"""Offscreen renders of a rollout: MP4 clips and still frames for the README and the report."""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from . import sim
from .sim import Placement


def _apply(W, q, mp, mq):
    W.data.qpos[:] = q
    if len(mp):
        W.data.mocap_pos[:] = mp
        W.data.mocap_quat[:] = mq
    mujoco.mj_forward(W.model, W.data)


def _camera(azimuth=125.0, elevation=-14.0, distance=2.6):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    return cam


def frames(placements, seed=0, speed=0.5, duration=6.0, width=960, height=540, every=2, azimuth=125.0,
           elevation=-14.0, distance=2.6, jitter=None, contact_model="sole", tail=1.0):
    """Rollout, then render every ``every``-th control step. Returns (list of HxWx3 uint8, Rollout)."""
    tr: list = []
    r = sim.rollout(placements, seed=seed, speed=speed, duration=duration, jitter=jitter, contact_model=contact_model,
                    trace=tr, stop_on_fall=False, visual=True)
    W = sim.world(contact_model, sim.counts_of(placements), True)
    m = W.model
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    m.vis.quality.shadowsize = 4096
    m.vis.headlight.ambient[:] = [0.35, 0.35, 0.35]
    m.vis.headlight.diffuse[:] = [0.55, 0.55, 0.55]
    out = []
    cam = _camera(azimuth, elevation, distance)
    end = len(tr)
    if r.fell and r.fall_time:
        end = min(len(tr), int((r.fall_time + tail) / sim.CONTROL_DT))
    with mujoco.Renderer(m, height, width) as rd:
        for k in range(0, end, every):
            t, q, mp, mq = tr[k]
            _apply(W, q, mp, mq)
            cam.lookat[:] = [q[0] + 0.35, q[1] * 0.5, 0.55]
            rd.update_scene(W.data, cam)
            out.append(rd.render().copy())
    return out, r


def write_mp4(path, imgs, fps=25):
    import imageio.v2 as imageio

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=8) as w:
        for im in imgs:
            w.append_data(im)


def still(placements, t, seed=0, speed=0.5, duration=6.0, width=1600, height=900, **kw):
    imgs, r = frames(placements, seed=seed, speed=speed, duration=duration, width=width, height=height, every=1,
                     **kw)
    k = min(len(imgs) - 1, max(0, int(t / sim.CONTROL_DT)))
    return imgs[k], r
