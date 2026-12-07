"""MuJoCo Playground (MjxEnv) velocity-tracking walking environment for the 1.80 m RX-78 Gundam."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import jax
import jax.numpy as jp

from gundam_rl.compat import patch_jax_for_brax

patch_jax_for_brax()
import mujoco
from ml_collections import config_dict
from mujoco import mjx
try:
    from mujoco_playground._src import mjx_env
except ImportError:
    try:
        from mujoco_playground.rss2025._src import mjx_env
    except ImportError as exc:
        raise ImportError(
            "mujoco_playground MJX environment module not found. "
            'Install a JAX/MJX-compatible release (`pip install "playground<1.0"`) '
            "and restart the Colab runtime."
        ) from exc

from gundam_rl.config import (
    ACTION_SCALE,
    ACTION_TO_JOINT_INDICES,
    CTRL_DT,
    NUM_ACTIONS,
    NUM_JOINTS,
    OBS_DIM,
    Q_DEFAULT,
    RL_JOINT_NAMES,
    SIM_DT,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_XML = REPO_ROOT / "models" / "gundam_rx78_rl_train.xml"


def default_config() -> config_dict.ConfigDict:
    """Default MuJoCo Playground configuration for GundamWalkEnv."""
    return config_dict.create(
        ctrl_dt=CTRL_DT,
        sim_dt=SIM_DT,
        episode_length=1000,
        action_repeat=1,
        impl="jax",
        gait_freq_hz=1.25,
        reward_config=config_dict.create(
            scales=config_dict.create(
                track_lin=4.5,
                track_ang=2.0,
                upright=-5.0,
                vz=-0.5,
                ang_xy=-0.20,
                height=-4.0,
                gait_ref=1.8,
                arm_swing=0.8,
                phase_contact=0.8,
                swing_height=2.0,
                air_time=1.0,
                foot_slip=-0.25,
                foot_sep=-3.0,
                stand_pose=-0.5,
                hip_reg=-0.15,
                hip_yaw_reg=-0.8,
                arm_reg=-0.05,
                action_rate=-0.04,
                torque=-1e-5,
                dq=-5e-4,
                alive=0.15,
            )
        ),
    )


def _pelvis_to_heading(v: jax.Array) -> jax.Array:
    """Map pelvis-local vector to robot heading frame (+X forward, +Y left, +Z up)."""
    return jp.array([-v[1], v[0], v[2]], dtype=jp.float32)


def _quat_rotate_inv(q: jax.Array, v: jax.Array) -> jax.Array:
    """Rotate 3D vector v into frame with quaternion q = (w, x, y, z)."""
    w = q[0]
    q_vec = q[1:4]
    t = 2.0 * jp.cross(q_vec, v)
    return v - w * t + jp.cross(q_vec, t)


def _quat_mul(a: jax.Array, b: jax.Array) -> jax.Array:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return jp.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=jp.float32,
    )


class GundamWalkEnv(mjx_env.MjxEnv):
    """MuJoCo Playground MjxEnv for RX-78 Gundam bipedal locomotion."""

    def __init__(
        self,
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
        xml_path: Path | str = DEFAULT_TRAIN_XML,
    ) -> None:
        super().__init__(config=config, config_overrides=config_overrides)
        self._xml_path = str(xml_path)
        self._mj_model = mujoco.MjModel.from_xml_path(self._xml_path)
        self._mj_model.opt.timestep = self._config.sim_dt
        try:
            self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
        except TypeError:
            self._mjx_model = mjx.put_model(self._mj_model)
        self._gait_freq = float(self._config.gait_freq_hz)

        # Keyframe 'home' stores the slightly bent standing configuration on z=0.
        home_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_KEY, "home")
        assert home_id >= 0, "Expected 'home' keyframe in RL XML"
        self._init_qpos = jp.asarray(self._mj_model.key_qpos[home_id], dtype=jp.float32)
        self._target_z = float(self._mj_model.key_qpos[home_id][2])

        # Verify joint / actuator ordering matches gundam_rl.config exactly.
        for idx, jn in enumerate(RL_JOINT_NAMES):
            jid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            aid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
            assert jid == idx + 1, f"Joint index mismatch for {jn}: {jid} != {idx + 1}"
            assert aid == idx, f"Actuator index mismatch for {jn}: {aid} != {idx}"

        self._q_default = jp.asarray(Q_DEFAULT, dtype=jp.float32)
        self._action_scale = jp.asarray(ACTION_SCALE, dtype=jp.float32)
        self._act_map = jp.asarray(ACTION_TO_JOINT_INDICES, dtype=jp.int32)

        self._l_foot_body = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "rx78_Null_041_link")
        self._r_foot_body = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "rx78_Null_091_link")
        self._l_foot_geom = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_GEOM, "rx78_Null_041_link_col")
        self._r_foot_geom = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_GEOM, "rx78_Null_091_link_col")
        self._l_foot_size = jp.asarray(self._mj_model.geom_size[self._l_foot_geom], dtype=jp.float32)
        self._r_foot_size = jp.asarray(self._mj_model.geom_size[self._r_foot_geom], dtype=jp.float32)

        self._hip_roll_idx = jp.array([1, 8], dtype=jp.int32)
        self._hip_yaw_idx = jp.array([2, 9], dtype=jp.int32)
        self._leg_pitch_idx = jp.array([0, 3, 4, 5, 7, 10, 11, 12], dtype=jp.int32)
        self._arm_idx = jp.array([15, 16, 17, 18, 19, 20], dtype=jp.int32)

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def action_size(self) -> int:
        return NUM_ACTIONS

    @property
    def observation_size(self) -> int:
        return OBS_DIM

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    def _sample_cmd(self, rng: jax.Array) -> jax.Array:
        k_stand, k_vx, k_vy, k_yaw = jax.random.split(rng, 4)
        is_stand = jax.random.uniform(k_stand) < 0.15
        vx = jax.random.uniform(k_vx, minval=-0.20, maxval=0.85)
        vy = jax.random.uniform(k_vy, minval=-0.20, maxval=0.20)
        vyaw = jax.random.uniform(k_yaw, minval=-0.60, maxval=0.60)
        cmd = jp.array([vx, vy, vyaw], dtype=jp.float32)
        return jp.where(is_stand, jp.zeros(3, dtype=jp.float32), cmd)

    def _get_obs(self, data: mjx.Data, info: Dict[str, Any]) -> jax.Array:
        pelvis_quat = data.qpos[3:7]
        ang_vel_heading = _pelvis_to_heading(data.qvel[3:6])
        grav_heading = _pelvis_to_heading(
            _quat_rotate_inv(pelvis_quat, jp.array([0.0, 0.0, -1.0], dtype=jp.float32))
        )
        q_rel = data.qpos[7 : 7 + NUM_JOINTS] - self._q_default
        dq = data.qvel[6 : 6 + NUM_JOINTS]
        phase = info["phase"]
        phase_vec = jp.array([jp.sin(2.0 * jp.pi * phase), jp.cos(2.0 * jp.pi * phase)], dtype=jp.float32)
        return jp.concatenate([ang_vel_heading, grav_heading, info["cmd"], q_rel, dq, info["last_act"], phase_vec])

    def _foot_min_z(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        """Exact lowest Z of any corner of each oriented foot collision box."""
        l_R = data.geom_xmat[self._l_foot_geom].reshape(3, 3)
        r_R = data.geom_xmat[self._r_foot_geom].reshape(3, 3)
        l_min_z = data.geom_xpos[self._l_foot_geom, 2] - jp.sum(jp.abs(l_R[2]) * self._l_foot_size)
        r_min_z = data.geom_xpos[self._r_foot_geom, 2] - jp.sum(jp.abs(r_R[2]) * self._r_foot_size)
        return l_min_z, r_min_z

    def _init_data(self, qpos: jax.Array, qvel: jax.Array, ctrl: jax.Array) -> mjx.Data:
        if hasattr(mjx_env, "init"):
            return mjx_env.init(self._mjx_model, qpos=qpos, qvel=qvel, ctrl=ctrl)
        try:
            data = mjx.make_data(self._mj_model, impl=self._config.impl)
        except TypeError:
            data = mjx.make_data(self._mjx_model)
        data = data.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        return mjx.forward(self._mjx_model, data)

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k_yaw, k_q, k_dq, k_cmd, k_ph = jax.random.split(rng, 6)

        qpos = self._init_qpos
        yaw = jax.random.uniform(k_yaw, minval=-jp.pi, maxval=jp.pi)
        q_yaw = jp.array([jp.cos(0.5 * yaw), 0.0, 0.0, jp.sin(0.5 * yaw)], dtype=jp.float32)
        qpos = qpos.at[3:7].set(_quat_mul(q_yaw, qpos[3:7]))
        q_noise = jax.random.uniform(k_q, shape=(NUM_JOINTS,), minval=-0.04, maxval=0.04)
        qpos = qpos.at[7 : 7 + NUM_JOINTS].set(qpos[7 : 7 + NUM_JOINTS] + q_noise)

        qvel = jp.zeros(self._mjx_model.nv, dtype=jp.float32)
        dq_noise = jax.random.uniform(k_dq, shape=(NUM_JOINTS,), minval=-0.05, maxval=0.05)
        qvel = qvel.at[6 : 6 + NUM_JOINTS].set(dq_noise)

        data = self._init_data(qpos=qpos, qvel=qvel, ctrl=qpos[7 : 7 + NUM_JOINTS])

        info: Dict[str, Any] = {
            "rng": rng,
            "cmd": self._sample_cmd(k_cmd),
            "last_act": jp.zeros(NUM_ACTIONS, dtype=jp.float32),
            "phase": jax.random.uniform(k_ph, minval=0.0, maxval=1.0),
            "feet_air_time": jp.zeros(2, dtype=jp.float32),
            "last_contacts": jp.ones(2, dtype=jp.bool_),
            "last_l_foot_xy": jp.asarray(data.xpos[self._l_foot_body, :2], dtype=jp.float32),
            "last_r_foot_xy": jp.asarray(data.xpos[self._r_foot_body, :2], dtype=jp.float32),
            "step_count": jp.array(0, dtype=jp.int32),
        }
        obs = self._get_obs(data, info)
        metrics: Dict[str, jax.Array] = {
            "reward/track_lin": jp.array(0.0, dtype=jp.float32),
            "reward/track_ang": jp.array(0.0, dtype=jp.float32),
            "reward/gait_ref": jp.array(0.0, dtype=jp.float32),
            "reward/arm_swing": jp.array(0.0, dtype=jp.float32),
            "reward/phase_contact": jp.array(0.0, dtype=jp.float32),
            "reward/swing_height": jp.array(0.0, dtype=jp.float32),
            "reward/air_time": jp.array(0.0, dtype=jp.float32),
            "reward/upright": jp.array(0.0, dtype=jp.float32),
            "pelvis_z": jp.asarray(data.qpos[2], dtype=jp.float32),
            "vx_body": jp.array(0.0, dtype=jp.float32),
        }
        return mjx_env.State(data=data, obs=obs, reward=jp.array(0.0, dtype=jp.float32), done=jp.array(0.0, dtype=jp.float32), metrics=metrics, info=info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info = dict(state.info)
        act = jp.clip(action, -1.0, 1.0)
        ctrl = self._q_default + (act * self._action_scale)[self._act_map]
        data = mjx_env.step(self._mjx_model, state.data, ctrl, self.n_substeps)

        pelvis_quat = data.qpos[3:7]
        lin_vel_heading = _pelvis_to_heading(_quat_rotate_inv(pelvis_quat, data.qvel[0:3]))
        ang_vel_heading = _pelvis_to_heading(data.qvel[3:6])
        grav_heading = _pelvis_to_heading(
            _quat_rotate_inv(pelvis_quat, jp.array([0.0, 0.0, -1.0], dtype=jp.float32))
        )

        cmd = info["cmd"]
        is_moving = jp.linalg.norm(cmd) > 0.05
        sc = self._config.reward_config.scales

        # 1. Velocity tracking in robot heading frame (+X forward, +Y left)
        lin_err = jp.sum(jp.square(lin_vel_heading[:2] - cmd[:2]))
        ang_err = jp.square(ang_vel_heading[2] - cmd[2])
        r_track_lin = sc.track_lin * jp.exp(-lin_err / 0.15)
        r_track_ang = sc.track_ang * jp.exp(-ang_err / 0.15)

        # 2. Posture (+0.01 rad slight upright trim), vertical velocity & height
        r_upright = sc.upright * (jp.square(grav_heading[0] - 0.01) + jp.square(grav_heading[1]))
        r_vz = sc.vz * jp.square(lin_vel_heading[2])
        r_ang_xy = sc.ang_xy * jp.sum(jp.square(ang_vel_heading[:2]))
        r_height = sc.height * jp.square(data.qpos[2] - self._target_z)

        # 3. Phase-guided alternating gait, linear swing clearance, air-time, foot slip & separation
        q_joints = data.qpos[7 : 7 + NUM_JOINTS]
        dq_joints = data.qvel[6 : 6 + NUM_JOINTS]
        q_diff = q_joints - self._q_default

        sin_ph = jp.sin(2.0 * jp.pi * info["phase"])
        l_swing = jp.clip(sin_ph, 0.0, 1.0)
        r_swing = jp.clip(-sin_ph, 0.0, 1.0)
        l_min_z, r_min_z = self._foot_min_z(data)
        l_con, r_con = l_min_z < 0.015, r_min_z < 0.015
        contacts = jp.array([l_con, r_con], dtype=jp.bool_)

        speed_amp = jp.clip(jp.linalg.norm(cmd) / 0.45, 0.35, 1.0)
        fwd_bias = jp.clip(cmd[0] / 0.5, -0.5, 1.0)
        dl_kp = 0.30 * speed_amp * l_swing
        dl_hp = (-0.30 * speed_amp - 0.10 * fwd_bias) * l_swing + (0.20 * fwd_bias) * r_swing
        dl_ap = -(2.0 * dl_kp + dl_hp)
        dr_kp = 0.30 * speed_amp * r_swing
        dr_hp = (-0.30 * speed_amp - 0.10 * fwd_bias) * r_swing + (0.20 * fwd_bias) * l_swing
        dr_ap = -(2.0 * dr_kp + dr_hp)
        ref_pitch_delta = jp.array(
            [dl_hp, dl_kp, dl_kp, dl_ap, dr_hp, dr_kp, dr_kp, dr_ap],
            dtype=jp.float32,
        )
        leg_pitch_err = jp.sum(jp.square(q_diff[self._leg_pitch_idx] - ref_pitch_delta))
        r_gait_ref = jp.where(
            is_moving,
            sc.gait_ref * jp.exp(-leg_pitch_err / 0.5),
            jp.array(0.0, dtype=jp.float32),
        )

        dl_sh = 0.28 * speed_amp * sin_ph
        dr_sh = -0.28 * speed_amp * sin_ph
        dl_el = -0.12 * speed_amp * r_swing
        dr_el = -0.12 * speed_amp * l_swing
        ref_arm_delta = jp.array([dl_sh, dl_el, dl_el, dr_sh, dr_el, dr_el], dtype=jp.float32)
        arm_swing_err = jp.sum(jp.square(q_diff[self._arm_idx] - ref_arm_delta))
        r_arm_swing = jp.where(
            is_moving,
            sc.arm_swing * jp.exp(-arm_swing_err / 0.4),
            jp.array(0.0, dtype=jp.float32),
        )

        l_match = jp.where(sin_ph > 0.1, (~l_con).astype(jp.float32), jp.where(sin_ph < -0.1, l_con.astype(jp.float32), 0.5))
        r_match = jp.where(sin_ph < -0.1, (~r_con).astype(jp.float32), jp.where(sin_ph > 0.1, r_con.astype(jp.float32), 0.5))
        r_phase_contact = jp.where(is_moving, sc.phase_contact * 0.5 * (l_match + r_match), jp.array(0.0, dtype=jp.float32))

        l_clear = jp.clip(l_min_z / 0.08, 0.0, 1.0)
        r_clear = jp.clip(r_min_z / 0.08, 0.0, 1.0)
        r_swing_height = jp.where(
            is_moving,
            sc.swing_height * (l_swing * l_clear + r_swing * r_clear),
            jp.array(0.0, dtype=jp.float32),
        )

        air_time = info["feet_air_time"] + self.dt
        first_contact = (air_time > 0.0) & contacts & (~info["last_contacts"])
        r_air_time = jp.sum(jp.where(first_contact, jp.clip(air_time - 0.15, -0.1, 0.4), 0.0))
        r_air_time = jp.where(is_moving, sc.air_time * r_air_time, jp.array(0.0, dtype=jp.float32))
        new_air_time = jp.where(contacts, 0.0, air_time)

        l_foot_xy = jp.asarray(data.xpos[self._l_foot_body, :2], dtype=jp.float32)
        r_foot_xy = jp.asarray(data.xpos[self._r_foot_body, :2], dtype=jp.float32)
        l_vel_sq = jp.sum(jp.square((l_foot_xy - info["last_l_foot_xy"]) / self.dt))
        r_vel_sq = jp.sum(jp.square((r_foot_xy - info["last_r_foot_xy"]) / self.dt))
        r_foot_slip = sc.foot_slip * (l_con.astype(jp.float32) * l_vel_sq + r_con.astype(jp.float32) * r_vel_sq)

        l_foot_pos = data.xpos[self._l_foot_body]
        r_foot_pos = data.xpos[self._r_foot_body]
        foot_delta_h = _pelvis_to_heading(_quat_rotate_inv(pelvis_quat, l_foot_pos - r_foot_pos))
        lat_sep = foot_delta_h[1]
        r_foot_sep = jp.where(lat_sep < 0.24, sc.foot_sep * (0.24 - lat_sep), jp.array(0.0, dtype=jp.float32))

        # 4. Stand-still & smoothness penalties
        r_stand_pose = jp.where(~is_moving, sc.stand_pose * jp.sum(jp.square(q_diff)), jp.array(0.0, dtype=jp.float32))
        r_hip_reg = sc.hip_reg * jp.sum(jp.square(q_diff[self._hip_roll_idx]))
        turn_gate = jp.exp(-jp.square(cmd[2]) / 0.04)
        l_hy, r_hy = q_diff[self._hip_yaw_idx[0]], q_diff[self._hip_yaw_idx[1]]
        toe_in_pen = jp.square(jp.maximum(0.0, -l_hy)) + jp.square(jp.maximum(0.0, r_hy))
        r_hip_yaw_reg = sc.hip_yaw_reg * turn_gate * (jp.square(l_hy) + jp.square(r_hy) + 2.0 * toe_in_pen)
        r_arm_reg = jp.where(~is_moving, sc.arm_reg * jp.sum(jp.square(q_diff[self._arm_idx])), jp.array(0.0, dtype=jp.float32))
        r_act_rate = sc.action_rate * jp.sum(jp.square(act - info["last_act"]))
        r_torque = sc.torque * jp.sum(jp.square(data.actuator_force))
        r_dq = sc.dq * jp.sum(jp.square(dq_joints))
        r_alive = jp.array(sc.alive, dtype=jp.float32)

        nan_state = ~jp.all(jp.isfinite(data.qpos)) | ~jp.all(jp.isfinite(data.qvel))
        fallen = (data.qpos[2] < 0.55) | (grav_heading[2] > -0.65) | nan_state
        done = fallen.astype(jp.float32)

        reward = (
            r_track_lin
            + r_track_ang
            + r_upright
            + r_vz
            + r_ang_xy
            + r_height
            + r_gait_ref
            + r_arm_swing
            + r_phase_contact
            + r_swing_height
            + r_air_time
            + r_foot_slip
            + r_foot_sep
            + r_stand_pose
            + r_hip_reg
            + r_hip_yaw_reg
            + r_arm_reg
            + r_act_rate
            + r_torque
            + r_dq
            + r_alive
        )
        reward = jp.where(nan_state, jp.array(0.0, dtype=jp.float32), jp.maximum(reward, -5.0))

        step_count = info["step_count"] + 1
        rng, k_cmd = jax.random.split(info["rng"])
        resample = (step_count % 250) == 0
        next_cmd = jp.where(resample, self._sample_cmd(k_cmd), cmd)
        next_phase = (info["phase"] + self._gait_freq * self.dt) % 1.0

        next_info: Dict[str, Any] = {
            **state.info,
            "rng": rng,
            "cmd": next_cmd,
            "last_act": act,
            "phase": next_phase,
            "feet_air_time": new_air_time,
            "last_contacts": contacts,
            "last_l_foot_xy": l_foot_xy,
            "last_r_foot_xy": r_foot_xy,
            "step_count": step_count,
        }
        obs = self._get_obs(data, next_info)
        metrics: Dict[str, jax.Array] = {
            **state.metrics,
            "reward/track_lin": jp.asarray(r_track_lin, dtype=jp.float32),
            "reward/track_ang": jp.asarray(r_track_ang, dtype=jp.float32),
            "reward/gait_ref": jp.asarray(r_gait_ref, dtype=jp.float32),
            "reward/arm_swing": jp.asarray(r_arm_swing, dtype=jp.float32),
            "reward/phase_contact": jp.asarray(r_phase_contact, dtype=jp.float32),
            "reward/swing_height": jp.asarray(r_swing_height, dtype=jp.float32),
            "reward/air_time": jp.asarray(r_air_time, dtype=jp.float32),
            "reward/upright": jp.asarray(r_upright, dtype=jp.float32),
            "pelvis_z": jp.asarray(data.qpos[2], dtype=jp.float32),
            "vx_body": jp.asarray(lin_vel_heading[0], dtype=jp.float32),
        }
        return state.replace(data=data, obs=obs, reward=reward, done=done, metrics=metrics, info=next_info)
