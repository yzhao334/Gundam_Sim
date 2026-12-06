"""Gundam RX-78 RL configuration, pure-NumPy inference, MJX environment, and policy export."""

from gundam_rl.compat import patch_jax_for_brax
from gundam_rl.config import (
    ACTION_SCALE,
    ACTION_TO_JOINT_INDICES,
    CTRL_DT,
    CTRL_SUBSTEPS,
    OBS_DIM,
    Q_DEFAULT,
    RL_ACTION_NAMES,
    RL_JOINT_NAMES,
    RL_PD_PARAMS,
    SIM_DT,
    PolicyNP,
    action_to_ctrl_np,
    compute_obs_np,
    pelvis_to_heading_np,
)

__all__ = [
    "ACTION_SCALE",
    "ACTION_TO_JOINT_INDICES",
    "CTRL_DT",
    "CTRL_SUBSTEPS",
    "OBS_DIM",
    "PolicyNP",
    "Q_DEFAULT",
    "RL_ACTION_NAMES",
    "RL_JOINT_NAMES",
    "RL_PD_PARAMS",
    "SIM_DT",
    "action_to_ctrl_np",
    "compute_obs_np",
    "patch_jax_for_brax",
    "pelvis_to_heading_np",
]
