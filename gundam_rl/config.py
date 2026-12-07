"""Shared RL configuration and pure-NumPy policy inference for the 1.80 m RX-78 Gundam."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SIM_DT: float = 0.004
CTRL_SUBSTEPS: int = 5
CTRL_DT: float = SIM_DT * CTRL_SUBSTEPS  # 0.02 s -> 50 Hz

# 21 physical hinge joints active in both gundam_rx78_rl_train.xml and gundam_rx78_rl_eval.xml.
RL_JOINT_NAMES: Tuple[str, ...] = (
    # Left leg (7 joints)
    "lleg_crotch_p",
    "lleg_crotch_r",
    "lleg_crotch_y",
    "lleg_knee_p",
    "lleg_knee_p2",
    "lleg_ankle_p",
    "lleg_ankle_r",
    # Right leg (7 joints)
    "rleg_crotch_p",
    "rleg_crotch_r",
    "rleg_crotch_y",
    "rleg_knee_p",
    "rleg_knee_p2",
    "rleg_ankle_p",
    "rleg_ankle_r",
    # Upper body: waist yaw + arms (7 joints)
    "torso_waist_y",
    "larm_shoulder_p",
    "larm_elbow_p",
    "larm_elbow_p2",
    "rarm_shoulder_p",
    "rarm_elbow_p",
    "rarm_elbow_p2",
)

# 17 policy actions (double-jointed knees and elbows are coupled symmetrically).
RL_ACTION_NAMES: Tuple[str, ...] = (
    "lleg_crotch_p",
    "lleg_crotch_r",
    "lleg_crotch_y",
    "lleg_knee",
    "lleg_ankle_p",
    "lleg_ankle_r",
    "rleg_crotch_p",
    "rleg_crotch_r",
    "rleg_crotch_y",
    "rleg_knee",
    "rleg_ankle_p",
    "rleg_ankle_r",
    "torso_waist_y",
    "larm_shoulder_p",
    "larm_elbow",
    "rarm_shoulder_p",
    "rarm_elbow",
)

# Map each of the 21 physical actuators to its controlling index in RL_ACTION_NAMES.
ACTION_TO_JOINT_INDICES: Tuple[int, ...] = (
    0, 1, 2, 3, 3, 4, 5,       # left leg (lleg_knee -> idx 3)
    6, 7, 8, 9, 9, 10, 11,     # right leg (rleg_knee -> idx 9)
    12,                        # torso_waist_y
    13, 14, 14,                # left arm (larm_elbow -> idx 14)
    15, 16, 16,                # right arm (rarm_elbow -> idx 16)
)

# Passively balanced athletic standing pose for 21 physical joints (rad).
# Note: knees bend +0.17 + +0.17 = +0.34 rad; hip -0.25 & ankle -0.09 balance the heavy shins upright.
Q_DEFAULT: np.ndarray = np.array(
    [
        -0.25, 0.03, 0.0, 0.17, 0.17, -0.09, -0.03,   # left leg (natural ±0.03 rad stance clearance)
        -0.25, -0.03, 0.0, 0.17, 0.17, -0.09, 0.03,   # right leg
        0.0,                                           # torso_waist_y
        0.05, -0.20, -0.20,                            # left arm
        0.05, -0.20, -0.20,                            # right arm
    ],
    dtype=np.float32,
)

# Policy action scale (rad) around Q_DEFAULT for each of the 17 actions.
ACTION_SCALE: np.ndarray = np.array(
    [
        0.60, 0.40, 0.40, 0.60, 0.50, 0.40,  # left leg
        0.60, 0.40, 0.40, 0.60, 0.50, 0.40,  # right leg
        0.20,                                # torso_waist_y
        0.40, 0.40,                          # left arm
        0.40, 0.40,                          # right arm
    ],
    dtype=np.float32,
)

# Welded poses for upper-body / skirt / hand joints frozen out of the RL XMLs.
RL_WELDED_ANGLES: Dict[str, float] = {
    "larm_shoulder_r": 0.18,
    "rarm_shoulder_r": -0.18,
    "larm_gripper": 0.85,
    "rarm_gripper": 0.85,
    "lleg_crotch_p_front_mimic": -0.20,
    "rleg_crotch_p_front_mimic": -0.20,
    "lleg_crotch_p_back_mimic": 0.15,
    "rleg_crotch_p_back_mimic": 0.15,
}

# Closed-loop RL PD parameters calibrated for the 70 kg, 1.80 m humanoid.
# Used identically in both gundam_rx78_rl_train.xml and gundam_rx78_rl_eval.xml.
RL_PD_PARAMS: Dict[str, Tuple[float, float, float, float]] = {
    # joint_group -> (armature, damping, kp, forcerange)
    "hip": (0.10, 15.0, 300.0, 300.0),
    "knee": (0.10, 12.0, 250.0, 250.0),
    "ankle": (0.05, 8.0, 120.0, 120.0),
    "waist": (0.08, 10.0, 200.0, 200.0),
    "arm": (0.04, 5.0, 80.0, 100.0),
}

# Observation layout:
#   ang_vel_local(3) + gravity_local(3) + cmd(3) + (q - q_default)(21)
#   + dq(21) + prev_action(17) + phase_sin_cos(2) = 70
OBS_DIM: int = 3 + 3 + 3 + len(RL_JOINT_NAMES) + len(RL_JOINT_NAMES) + len(RL_ACTION_NAMES) + 2
NUM_ACTIONS: int = len(RL_ACTION_NAMES)
NUM_JOINTS: int = len(RL_JOINT_NAMES)


def rl_joint_pd(jname: str) -> Tuple[float, float, float, float]:
    """Return (armature, damping, kp, forcerange) for an active RL joint."""
    if "crotch" in jname:
        return RL_PD_PARAMS["hip"]
    if "knee" in jname:
        return RL_PD_PARAMS["knee"]
    if "ankle" in jname:
        return RL_PD_PARAMS["ankle"]
    if "waist" in jname:
        return RL_PD_PARAMS["waist"]
    return RL_PD_PARAMS["arm"]


def quat_rotate_inv_np(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate a 3D world vector into the body frame defined by quaternion (w, x, y, z)."""
    w = float(quat_wxyz[0])
    q_vec = quat_wxyz[1:4]
    t = 2.0 * np.cross(q_vec, vec)
    return vec + w * t + np.cross(q_vec, t) * (-1.0) if False else (
        # Standard inverse rotation: q* v q
        vec - w * t + np.cross(q_vec, t)
    )


def pelvis_to_heading_np(vec_pelvis: np.ndarray) -> np.ndarray:
    """Map pelvis-local vector to robot heading frame (+X forward, +Y left, +Z up)."""
    return np.array([-vec_pelvis[1], vec_pelvis[0], vec_pelvis[2]], dtype=np.float32)


def compute_obs_np(
    pelvis_quat: np.ndarray,
    ang_vel_local: np.ndarray,
    cmd: np.ndarray,
    q_joints: np.ndarray,
    dq_joints: np.ndarray,
    prev_action: np.ndarray,
    phase: float,
    q_default: np.ndarray = Q_DEFAULT,
) -> np.ndarray:
    """Construct the 70-dim observation vector matching GundamWalkEnv."""
    ang_vel_heading = pelvis_to_heading_np(np.asarray(ang_vel_local, dtype=np.float32))
    grav_heading = pelvis_to_heading_np(
        quat_rotate_inv_np(pelvis_quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
    )
    phase_vec = np.array([math.sin(2.0 * math.pi * phase), math.cos(2.0 * math.pi * phase)], dtype=np.float32)
    return np.concatenate(
        [
            ang_vel_heading,
            grav_heading,
            np.asarray(cmd, dtype=np.float32),
            (np.asarray(q_joints, dtype=np.float32) - np.asarray(q_default, dtype=np.float32)),
            np.asarray(dq_joints, dtype=np.float32),
            np.asarray(prev_action, dtype=np.float32),
            phase_vec,
        ]
    ).astype(np.float32)


def action_to_ctrl_np(
    action: np.ndarray,
    q_default: np.ndarray = Q_DEFAULT,
    action_scale: np.ndarray = ACTION_SCALE,
) -> np.ndarray:
    """Map 17-dim normalized policy action in [-1, 1] to 21-dim actuator position targets."""
    act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
    scaled = act * np.asarray(action_scale, dtype=np.float32)
    return np.asarray(q_default, dtype=np.float32) + scaled[list(ACTION_TO_JOINT_INDICES)]


def _activate(x: np.ndarray, name: str) -> np.ndarray:
    if name == "swish":
        return x / (1.0 + np.exp(np.clip(-x, -80.0, 80.0)))
    if name == "tanh":
        return np.tanh(x)
    if name == "relu":
        return np.maximum(x, 0.0)
    raise ValueError(f"Unsupported activation: {name}")


class PolicyNP:
    """Pure-NumPy MLP policy loader for exported Brax PPO .npz checkpoints."""

    def __init__(self, ckpt_path: Path | str) -> None:
        data = np.load(str(ckpt_path), allow_pickle=False)
        meta = json.loads(str(data["metadata"]))
        self.metadata: Dict[str, object] = meta
        self.activation: str = str(meta.get("activation", "swish"))
        self.squash_tanh: bool = bool(meta.get("squash_tanh", True))
        self.action_dim: int = int(meta.get("action_dim", NUM_ACTIONS))
        self.obs_mean: np.ndarray = np.asarray(data["obs_mean"], dtype=np.float32)
        self.obs_std: np.ndarray = np.maximum(np.asarray(data["obs_std"], dtype=np.float32), 1e-6)
        self.q_default: np.ndarray = (
            np.asarray(meta["q_default"], dtype=np.float32) if "q_default" in meta else Q_DEFAULT
        )
        self.action_scale: np.ndarray = (
            np.asarray(meta["action_scale"], dtype=np.float32) if "action_scale" in meta else ACTION_SCALE
        )

        num_layers = int(meta["num_layers"])
        self.layers: List[Tuple[np.ndarray, np.ndarray]] = [
            (np.asarray(data[f"w_{i}"], dtype=np.float32), np.asarray(data[f"b_{i}"], dtype=np.float32))
            for i in range(num_layers)
        ]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = (np.asarray(obs, dtype=np.float32) - self.obs_mean) / self.obs_std
        for idx, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if idx < len(self.layers) - 1:
                x = _activate(x, self.activation)
        mean = x[: self.action_dim]
        return np.tanh(mean) if self.squash_tanh else mean
