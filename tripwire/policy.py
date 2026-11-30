"""Unitree's published G1 walking policy, run in plain numpy.

The policy is `unitree_rl_gym/deploy/pre_train/g1/motion.pt` (BSD-3-Clause, see NOTICE): an LSTM (47 -> 64)
followed by Linear 64 -> 32, ELU, Linear 32 -> 12. We read the raw float32 storages out of the TorchScript
zip, so neither the simulator nor the Halo environment actors need PyTorch.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"

# Unitree's deploy constants for the 12-dof G1 (deploy/deploy_mujoco/configs/g1.yaml).
KPS = np.array([100, 100, 100, 150, 40, 40] * 2, float)
KDS = np.array([2, 2, 2, 4, 2, 2] * 2, float)
DEFAULT_ANGLES = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2, float)
ACTION_SCALE = 0.25
CMD_SCALE = np.array([2.0, 2.0, 0.25])
ANG_VEL_SCALE = 0.25
DOF_VEL_SCALE = 0.05
GAIT_PERIOD = 0.8  # seconds per gait cycle (the phase clock fed to the policy)


def _load_weights(path: Path = ASSETS / "motion_g1.pt"):
    z = zipfile.ZipFile(path)

    def t(i, shape):
        return np.frombuffer(z.read(f"policy_lstm_1/data/{i}"), "<f4").reshape(shape).astype(np.float64)

    return dict(
        W1=t(2, (32, 64)), b1=t(3, 32), W2=t(4, (12, 32)), b2=t(5, 12),
        Wih=t(6, (256, 47)), Whh=t(7, (256, 64)), bih=t(8, 256), bhh=t(9, 256),
    )


_W = None


def weights():
    global _W
    if _W is None:
        _W = _load_weights()
    return _W


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class Policy:
    """Stateful LSTM policy: call with a 47-d observation, get 12 joint actions."""

    def __init__(self):
        self.w = weights()
        self.h = np.zeros(64)
        self.c = np.zeros(64)

    def reset(self):
        self.h[:] = 0
        self.c[:] = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        w = self.w
        g = w["Wih"] @ x + w["bih"] + w["Whh"] @ self.h + w["bhh"]
        i, f, gg, o = _sig(g[:64]), _sig(g[64:128]), np.tanh(g[128:192]), _sig(g[192:])
        self.c = f * self.c + i * gg
        self.h = o * np.tanh(self.c)
        a = w["W1"] @ self.h + w["b1"]
        a = np.where(a > 0, a, np.exp(np.minimum(a, 0)) - 1)
        return w["W2"] @ a + w["b2"]


def gravity_in_body(q: np.ndarray) -> np.ndarray:
    """Projected gravity in the pelvis frame from a (w, x, y, z) quaternion. Upright gives (0, 0, -1)."""
    w, x, y, z = q
    return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)])
