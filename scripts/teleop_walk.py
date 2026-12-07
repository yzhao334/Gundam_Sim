"""Interactive keyboard teleop & outer-loop heading-hold deploy script for the 1.80 m RX-78 Gundam."""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Force headless EGL when --headless or --record is requested.
if any(
    arg == flag or arg.startswith(flag + "=")
    for arg in sys.argv[1:]
    for flag in ("--headless", "--record")
) and not os.environ.get("MUJOCO_GL"):
    os.environ["MUJOCO_GL"] = "egl"

import imageio.v2 as imageio
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gundam_rl.config import (
    ACTION_SCALE,
    CTRL_DT,
    CTRL_SUBSTEPS,
    NUM_ACTIONS,
    Q_DEFAULT,
    RL_JOINT_NAMES,
    PolicyNP,
    action_to_ctrl_np,
    compute_obs_np,
    pelvis_to_heading_np,
    quat_rotate_inv_np,
)

EVAL_SCENE_XML = REPO_ROOT / "models" / "scene_rl_eval.xml"
FULL_EVAL_SCENE_XML = REPO_ROOT / "models" / "scene_rl_full_eval.xml"
LATEST_CKPT_PATH = REPO_ROOT / "checkpoints" / "policy_best.npz"
PRETRAINED_PATH = REPO_ROOT / "pretrained" / "gundam_v3_walk_17act.npz"

VX_RANGE = (-0.20, 0.85)
VY_RANGE = (-0.20, 0.20)
YAW_RANGE = (-0.60, 0.60)
HEAD_YAW_RANGE = (-1.57, 1.57)
HEAD_PITCH_RANGE = (-0.52, 0.52)

# GLFW special / punctuation keycodes forwarded by MuJoCo passive viewer key_callback.
GLFW_KEY_ENTER = 257
GLFW_KEY_COMMA = 44
GLFW_KEY_PERIOD = 46
GLFW_KEY_RIGHT = 262
GLFW_KEY_LEFT = 263
GLFW_KEY_DOWN = 264
GLFW_KEY_UP = 265


def wrap_angle(rad: float) -> float:
    """Wrap angle in radians into [-pi, pi]."""
    return float((rad + math.pi) % (2.0 * math.pi) - math.pi)


def pelvis_heading_yaw(xmat_flat: np.ndarray) -> float:
    """Return world heading yaw (rad, 0 = facing +X, + = CCW left) from pelvis xmat."""
    R = np.asarray(xmat_flat, dtype=np.float64).reshape(3, 3)
    fwd_world = -R[:, 1]  # pelvis -Y is robot forward (+X in heading frame)
    return float(math.atan2(fwd_world[1], fwd_world[0]))


def pelvis_pitch_and_tilt_deg(qpos_quat: np.ndarray) -> Tuple[float, float]:
    """Return (signed forward pitch deg, overall tilt deg) from pelvis quaternion."""
    grav_h = pelvis_to_heading_np(
        quat_rotate_inv_np(np.asarray(qpos_quat, dtype=np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32))
    )
    pitch_deg = float(np.degrees(np.arcsin(np.clip(grav_h[0], -1.0, 1.0))))
    _, x, y, _ = qpos_quat
    tilt_deg = float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))))
    return pitch_deg, tilt_deg


class HeadingController:
    """Outer-loop PI+D heading-hold feedback controller generating policy cmd_yaw."""

    def __init__(
        self,
        initial_yaw: float,
        enabled: bool = True,
        kp: float = 2.2,
        ki: float = 0.6,
        kd: float = 0.15,
    ) -> None:
        self.enabled = enabled
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.target_yaw = wrap_angle(initial_yaw)
        self.int_err = 0.0

    def reset(self, current_yaw: float) -> None:
        """Align target heading to current yaw and clear integrator."""
        self.target_yaw = wrap_angle(current_yaw)
        self.int_err = 0.0

    def step(self, current_yaw: float, wz: float, cmd_vx: float, cmd_vy: float, cmd_yaw_user: float, dt: float) -> Tuple[float, float]:
        """Compute outer-loop yaw command (rad/s) and current wrapped heading error (rad)."""
        if not self.enabled:
            self.target_yaw = wrap_angle(current_yaw)
            self.int_err = 0.0
            return float(np.clip(cmd_yaw_user, *YAW_RANGE)), 0.0

        if abs(cmd_yaw_user) > 1e-3:
            self.target_yaw = wrap_angle(self.target_yaw + cmd_yaw_user * dt)
            self.int_err *= 0.8
            err = wrap_angle(self.target_yaw - current_yaw)
            cmd = float(np.clip(cmd_yaw_user + 1.0 * err, *YAW_RANGE))
            return cmd, err

        err = wrap_angle(self.target_yaw - current_yaw)
        if math.hypot(cmd_vx, cmd_vy) > 0.03:
            self.int_err = float(np.clip(self.int_err + err * dt, -0.5, 0.5))
            cmd = float(np.clip(self.kp * err + self.ki * self.int_err - self.kd * wz, *YAW_RANGE))
            return cmd, err

        self.int_err *= 0.9
        cmd = float(np.clip(0.8 * err, -0.25, 0.25)) if abs(err) > 0.05 else 0.0
        return cmd, err


@dataclass
class TeleopState:
    """Thread-safe interactive velocity, mode, and optional full-DOF targets."""

    cmd_vx: float = 0.0
    cmd_vy: float = 0.0
    cmd_yaw: float = 0.0
    heading_hold: bool = True
    track_camera: bool = True
    full_dof: bool = False
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    gripper: float = 0.85
    reset_requested: bool = False
    relock_heading_requested: bool = False
    hud_dirty: bool = True
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def handle_key(self, keycode: int) -> None:
        """Handle a GLFW keycode pressed inside the MuJoCo viewer."""
        with self._lock:
            handled = True
            if keycode in (ord("W"), GLFW_KEY_UP):
                self.cmd_vx = float(np.clip(round(self.cmd_vx + 0.10, 3), *VX_RANGE))
            elif keycode in (ord("S"), GLFW_KEY_DOWN):
                self.cmd_vx = float(np.clip(round(self.cmd_vx - 0.10, 3), *VX_RANGE))
            elif keycode in (ord("A"), GLFW_KEY_COMMA):
                self.cmd_vy = float(np.clip(round(self.cmd_vy + 0.05, 3), *VY_RANGE))
            elif keycode in (ord("D"), GLFW_KEY_PERIOD):
                self.cmd_vy = float(np.clip(round(self.cmd_vy - 0.05, 3), *VY_RANGE))
            elif keycode in (ord("Q"), GLFW_KEY_LEFT):
                self.cmd_yaw = float(np.clip(round(self.cmd_yaw + 0.15, 3), *YAW_RANGE))
            elif keycode in (ord("E"), GLFW_KEY_RIGHT):
                self.cmd_yaw = float(np.clip(round(self.cmd_yaw - 0.15, 3), *YAW_RANGE))
            elif keycode in (ord("X"), GLFW_KEY_ENTER):
                self.cmd_vx = 0.0
                self.cmd_vy = 0.0
                self.cmd_yaw = 0.0
                self.relock_heading_requested = True
            elif keycode == ord("H"):
                self.heading_hold = not self.heading_hold
                if self.heading_hold:
                    self.relock_heading_requested = True
            elif keycode == ord("T"):
                self.track_camera = not self.track_camera
            elif keycode == ord("R"):
                self.reset_requested = True
            elif self.full_dof:
                if keycode == ord("J"):
                    self.head_yaw = float(np.clip(round(self.head_yaw + 0.15, 3), *HEAD_YAW_RANGE))
                elif keycode == ord("L"):
                    self.head_yaw = float(np.clip(round(self.head_yaw - 0.15, 3), *HEAD_YAW_RANGE))
                elif keycode == ord("I"):
                    self.head_pitch = float(np.clip(round(self.head_pitch + 0.10, 3), *HEAD_PITCH_RANGE))
                elif keycode == ord("K"):
                    self.head_pitch = float(np.clip(round(self.head_pitch - 0.10, 3), *HEAD_PITCH_RANGE))
                elif keycode == ord("G"):
                    self.gripper = 0.10 if self.gripper > 0.45 else 0.85
                else:
                    handled = False
            else:
                handled = False
            if handled:
                self.hud_dirty = True

    def snapshot(self) -> Tuple[float, float, float, bool, bool, float, float, float, bool, bool, bool]:
        """Atomically read targets and consume one-shot reset/relock/hud_dirty flags."""
        with self._lock:
            out = (
                self.cmd_vx,
                self.cmd_vy,
                self.cmd_yaw,
                self.heading_hold,
                self.track_camera,
                self.head_yaw,
                self.head_pitch,
                self.gripper,
                self.reset_requested,
                self.relock_heading_requested,
                self.hud_dirty,
            )
            self.reset_requested = False
            self.relock_heading_requested = False
            self.hud_dirty = False
            return out


def build_hud_texts(
    policy_label: str,
    full_dof: bool,
    heading_hold: bool,
    user_cmd: Tuple[float, float, float],
    eff_yaw_cmd: float,
    actual_vel: Tuple[float, float, float],
    yaw_deg: float,
    target_yaw_deg: float,
    yaw_err_deg: float,
    pos_xyz: np.ndarray,
    pitch_deg: float,
) -> List[Tuple[int, int, str, str]]:
    """Build native MuJoCo viewer HUD overlay tuples."""
    labels = "\n".join(
        [
            "Policy",
            "Mode / Cam",
            "Heading Hold [Shift+H]",
            "User Cmd (vx,vy,wz)",
            "Outer-Loop cmd_yaw",
            "Actual (vx,vy,wz)",
            "Heading / Target (err)",
            "Pos (x,y,z) / Pitch",
        ]
    )
    values = "\n".join(
        [
            policy_label,
            f"{'FULL-DOF' if full_dof else '17-DOF'}",
            f"{'ON' if heading_hold else 'OFF'}",
            f"({user_cmd[0]:+.2f}, {user_cmd[1]:+.2f}, {user_cmd[2]:+.2f})",
            f"{eff_yaw_cmd:+.3f} rad/s",
            f"({actual_vel[0]:+.2f}, {actual_vel[1]:+.2f}, {actual_vel[2]:+.2f})",
            f"{yaw_deg:+6.1f} / {target_yaw_deg:+6.1f} ({yaw_err_deg:+5.1f}) deg",
            f"({pos_xyz[0]:+.2f}, {pos_xyz[1]:+.2f}, {pos_xyz[2]:.2f}) m | {pitch_deg:+.1f} deg",
        ]
    )
    legend = (
        "Arrows: Fwd/Bwd & Turn | ,/.: Strafe | Enter: Stop | Shift+H: Heading | "
        "Shift+T: Cam | Shift+R: Reset (use Shift+letter to avoid MuJoCo shortcuts)"
    )
    if full_dof:
        legend += " | Shift+J/L: Head-Yaw | Shift+I/K: Head-Pitch | Shift+G: Gripper"
    return [
        (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, labels, values),
        (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, legend, ""),
    ]


def make_tracking_cam(pelvis_pos: np.ndarray, distance: float = 2.85) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [float(pelvis_pos[0]), float(pelvis_pos[1]), 0.90]
    cam.distance = distance
    cam.azimuth = 135.0
    cam.elevation = -12.0
    return cam


def save_mp4(frames: List[np.ndarray], out_path: Path, fps: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(out_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=None,
        macro_block_size=16,
        ffmpeg_params=["-crf", "24", "-preset", "medium", "-movflags", "+faststart"],
    ) as writer:
        for fr in frames:
            writer.append_data(fr)
    print(f"Saved MP4 {out_path} ({len(frames)} frames @ {fps} fps, {out_path.stat().st_size / 1024:.1f} KB)")


def run_teleop(
    policy_path: Path,
    cmd_vx: float,
    cmd_vy: float,
    cmd_yaw: float,
    heading_hold: bool,
    kp_yaw: float,
    ki_yaw: float,
    kd_yaw: float,
    full_dof: bool,
    speed: float,
    track_camera: bool,
    headless: bool,
    duration: float,
    record_path: Optional[Path],
    fps: int,
    width: int,
    height: int,
    gait_freq_hz: float = 1.25,
) -> Dict[str, float]:
    """Run interactive or headless deployment with outer-loop heading-hold control."""
    scene_xml = FULL_EVAL_SCENE_XML if full_dof else EVAL_SCENE_XML
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)

    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    assert home_id >= 0, f"Expected 'home' keyframe in {scene_xml.name}"

    rl_qpos_arr = np.asarray(
        [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in RL_JOINT_NAMES],
        dtype=np.int32,
    )
    rl_dof_arr = np.asarray(
        [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in RL_JOINT_NAMES],
        dtype=np.int32,
    )
    rl_act_arr = np.asarray(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in RL_JOINT_NAMES],
        dtype=np.int32,
    )
    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    extra_aids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        for name in ("head_neck_y", "head_neck_p", "larm_gripper", "rarm_gripper")
    }

    def apply_extra_act(name: str, val: float) -> None:
        aid = extra_aids.get(name, -1)
        if aid >= 0:
            lo, hi = model.actuator_ctrlrange[aid]
            data.ctrl[aid] = float(np.clip(val, lo, hi))

    policy = PolicyNP(policy_path)
    pol_q_default = getattr(policy, "q_default", Q_DEFAULT)
    pol_action_scale = getattr(policy, "action_scale", ACTION_SCALE)
    policy_label = f"{policy_path.name} (step={policy.metadata.get('step', '?')})"

    teleop = TeleopState(
        cmd_vx=float(np.clip(cmd_vx, *VX_RANGE)),
        cmd_vy=float(np.clip(cmd_vy, *VY_RANGE)),
        cmd_yaw=float(np.clip(cmd_yaw, *YAW_RANGE)),
        heading_hold=heading_hold,
        track_camera=track_camera,
        full_dof=full_dof,
    )

    mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)
    heading_ctrl = HeadingController(
        initial_yaw=pelvis_heading_yaw(data.xmat[pelvis_bid]),
        enabled=heading_hold,
        kp=kp_yaw,
        ki=ki_yaw,
        kd=kd_yaw,
    )

    smooth_cmd = np.array([teleop.cmd_vx, teleop.cmd_vy, teleop.cmd_yaw], dtype=np.float32)
    prev_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
    phase = 0.0

    def reset_sim() -> None:
        nonlocal prev_action, phase, smooth_cmd
        mujoco.mj_resetDataKeyframe(model, data, home_id)
        mujoco.mj_forward(model, data)
        prev_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
        phase = 0.0
        smooth_cmd = np.array([teleop.cmd_vx, teleop.cmd_vy, teleop.cmd_yaw], dtype=np.float32)
        heading_ctrl.reset(pelvis_heading_yaw(data.xmat[pelvis_bid]))

    def step_control() -> Tuple[List[Tuple[int, int, str, str]], float, float, float, float, bool]:
        nonlocal prev_action, phase, smooth_cmd
        vx_u, vy_u, yaw_u, hh_on, cam_on, hy, hp, grp, want_reset, want_relock, hud_dirty = teleop.snapshot()
        if want_reset:
            reset_sim()

        cur_yaw = pelvis_heading_yaw(data.xmat[pelvis_bid])
        heading_ctrl.enabled = hh_on
        if want_relock:
            heading_ctrl.reset(cur_yaw)

        # Smooth keyboard transitions slightly while keeping headless initial CLI cmds crisp.
        alpha = 1.0 if headless else 0.25
        target_cmd = np.array([vx_u, vy_u, yaw_u], dtype=np.float32)
        smooth_cmd = smooth_cmd + alpha * (target_cmd - smooth_cmd)

        ang_vel_h = pelvis_to_heading_np(data.qvel[3:6])
        eff_yaw, yaw_err = heading_ctrl.step(
            current_yaw=cur_yaw,
            wz=float(ang_vel_h[2]),
            cmd_vx=float(smooth_cmd[0]),
            cmd_vy=float(smooth_cmd[1]),
            cmd_yaw_user=float(smooth_cmd[2]),
            dt=CTRL_DT,
        )
        policy_cmd = np.array([smooth_cmd[0], smooth_cmd[1], eff_yaw], dtype=np.float32)

        obs = compute_obs_np(
            pelvis_quat=data.qpos[3:7],
            ang_vel_local=data.qvel[3:6],
            cmd=policy_cmd,
            q_joints=data.qpos[rl_qpos_arr],
            dq_joints=data.qvel[rl_dof_arr],
            prev_action=prev_action,
            phase=phase,
            q_default=pol_q_default,
        )
        action = np.asarray(policy(obs), dtype=np.float32)
        data.ctrl[rl_act_arr] = action_to_ctrl_np(action, q_default=pol_q_default, action_scale=pol_action_scale)
        if full_dof:
            apply_extra_act("head_neck_y", hy)
            apply_extra_act("head_neck_p", hp)
            apply_extra_act("larm_gripper", grp)
            apply_extra_act("rarm_gripper", grp)

        for _ in range(CTRL_SUBSTEPS):
            mujoco.mj_step(model, data)

        prev_action = action
        phase = (phase + gait_freq_hz * CTRL_DT) % 1.0

        v_h = pelvis_to_heading_np(quat_rotate_inv_np(data.qpos[3:7], data.qvel[0:3]))
        wz_after = float(pelvis_to_heading_np(data.qvel[3:6])[2])
        yaw_after = pelvis_heading_yaw(data.xmat[pelvis_bid])
        yaw_err_after = wrap_angle(heading_ctrl.target_yaw - yaw_after) if hh_on else 0.0
        pitch_deg, tilt_deg = pelvis_pitch_and_tilt_deg(data.qpos[3:7])

        texts = build_hud_texts(
            policy_label=policy_label,
            full_dof=full_dof,
            heading_hold=hh_on,
            user_cmd=(float(smooth_cmd[0]), float(smooth_cmd[1]), float(smooth_cmd[2])),
            eff_yaw_cmd=eff_yaw,
            actual_vel=(float(v_h[0]), float(v_h[1]), wz_after),
            yaw_deg=math.degrees(yaw_after),
            target_yaw_deg=math.degrees(heading_ctrl.target_yaw),
            yaw_err_deg=math.degrees(yaw_err_after),
            pos_xyz=data.qpos[:3],
            pitch_deg=pitch_deg,
        )
        return texts, pitch_deg, tilt_deg, math.degrees(yaw_after), math.degrees(yaw_err_after), hud_dirty

    if headless or record_path is not None:
        n_steps = int(round(duration / CTRL_DT))
        renderer = mujoco.Renderer(model, height=height, width=width) if record_path is not None else None
        frames: List[np.ndarray] = []
        frame_sim_dt = speed / max(fps, 1)
        next_frame_t = 0.0
        pitches: List[float] = []
        max_tilt = 0.0
        fell_t: Optional[float] = None
        yaw_deg = 0.0
        yaw_err_deg = 0.0

        for idx in range(n_steps):
            _, pitch_deg, tilt_deg, yaw_deg, yaw_err_deg, _ = step_control()
            assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)), "Non-finite state!"
            pitches.append(pitch_deg)
            max_tilt = max(max_tilt, tilt_deg)
            if data.qpos[2] < 0.55 and fell_t is None:
                fell_t = float(data.time)
            if renderer is not None and data.time >= next_frame_t - 1e-9:
                renderer.update_scene(data, camera=make_tracking_cam(data.qpos[:3]))
                frames.append(renderer.render())
                next_frame_t += frame_sim_dt
            if (idx + 1) % 50 == 0:
                print(
                    f"t={data.time:5.2f}s | pos=({data.qpos[0]:+.2f},{data.qpos[1]:+.2f},{data.qpos[2]:.2f}) "
                    f"| yaw={yaw_deg:+6.1f}deg (err={yaw_err_deg:+5.1f}deg) | pitch={pitch_deg:+5.1f}deg | ncon={data.ncon}"
                )

        if renderer is not None:
            renderer.close()
        if record_path is not None:
            save_mp4(frames, record_path, fps=fps)

        mean_pitch = float(np.mean(pitches)) if pitches else 0.0
        target_yaw_deg = math.degrees(heading_ctrl.target_yaw)
        print(
            f"\n=== TELEOP SUMMARY ({policy_label}, heading_hold={heading_hold}) ===\n"
            f"pos=({data.qpos[0]:+.3f},{data.qpos[1]:+.3f},{data.qpos[2]:.3f}) over {data.time:.2f}s | "
            f"yaw={yaw_deg:+.2f}deg vs target={target_yaw_deg:+.2f}deg (err={yaw_err_deg:+.2f}deg) | "
            f"mean_pitch={mean_pitch:+.2f}deg | max_tilt={max_tilt:.2f}deg | fell={fell_t}"
        )
        return {
            "x": float(data.qpos[0]),
            "y": float(data.qpos[1]),
            "z": float(data.qpos[2]),
            "yaw_deg": yaw_deg,
            "yaw_err_deg": yaw_err_deg,
            "mean_pitch": mean_pitch,
            "max_tilt": max_tilt,
            "fell": -1.0 if fell_t is None else fell_t,
        }

    if not os.environ.get("DISPLAY"):
        print("Error: No X11 DISPLAY detected for interactive viewer. Pass --headless.", file=sys.stderr)
        sys.exit(1)

    from mujoco import viewer

    print(f"Launching interactive teleop: policy={policy_label}, heading_hold={heading_hold}, full_dof={full_dof}")
    print("Controls: Arrows (Fwd/Bwd & Turn) | ,/. Strafe | Enter Stop | Shift+W/S/A/D/Q/E/X | Shift+H Heading | Shift+T Cam | Shift+R Reset")
    print("Note: use Shift + letter keys (or Arrows/,/./Enter) so MuJoCo viewer shortcuts (W/S/T/R/H/J/L/I) are not triggered.")
    if full_dof:
        print("Full-DOF: Shift+J/L head yaw | Shift+I/K head pitch | Shift+G toggle gripper")

    step_dt = CTRL_DT / max(speed, 1e-3)
    with viewer.launch_passive(model, data, key_callback=teleop.handle_key) as v:
        v.cam.lookat[:] = [0.0, 0.0, 0.90]
        v.cam.distance = 2.9
        v.cam.azimuth = 135.0
        v.cam.elevation = -12.0
        last_sim_t = float(data.time)
        next_wall_t = time.perf_counter()
        ctrl_idx = 0
        while v.is_running():
            if float(data.time) < last_sim_t - 1e-9:
                reset_sim()
            texts, _, _, _, _, hud_dirty = step_control()
            last_sim_t = float(data.time)
            with teleop._lock:
                cam_on = teleop.track_camera
            if cam_on:
                v.cam.lookat[0] = float(data.qpos[0])
                v.cam.lookat[1] = float(data.qpos[1])
            # Throttle native HUD overlay updates to ~10 Hz (or immediately on keypress) to keep viewer fast.
            if hud_dirty or (ctrl_idx % 5 == 0):
                v.set_texts(texts)
            v.sync()
            ctrl_idx += 1
            next_wall_t += step_dt
            now = time.perf_counter()
            if now - next_wall_t > 0.2:
                next_wall_t = now
            rem = next_wall_t - now
            if rem > 0:
                time.sleep(rem)
    return {}


def main() -> None:
    default_policy = str(LATEST_CKPT_PATH if LATEST_CKPT_PATH.exists() else PRETRAINED_PATH)
    parser = argparse.ArgumentParser(description="Interactive keyboard teleop + outer-loop heading hold in MuJoCo.")
    parser.add_argument("--policy", default=default_policy, help="Path to exported .npz policy.")
    parser.add_argument("--cmd-vx", type=float, default=0.0, help="Initial forward velocity in [-0.20, +0.85] m/s.")
    parser.add_argument("--cmd-vy", type=float, default=0.0, help="Initial lateral velocity in [-0.20, +0.20] m/s.")
    parser.add_argument("--cmd-yaw", type=float, default=0.0, help="Initial yaw rate in [-0.60, +0.60] rad/s.")
    parser.add_argument("--heading-hold", action=argparse.BooleanOptionalAction, default=True, help="Enable outer-loop heading feedback.")
    parser.add_argument("--kp-yaw", type=float, default=2.2, help="Outer-loop proportional yaw gain.")
    parser.add_argument("--ki-yaw", type=float, default=0.6, help="Outer-loop integral yaw gain.")
    parser.add_argument("--kd-yaw", type=float, default=0.15, help="Outer-loop yaw-rate damping gain.")
    parser.add_argument("--full-dof", action="store_true", help="Use hybrid full-DOF scene (enables head/gripper keys J/L/I/K/G).")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier.")
    parser.add_argument("--track-camera", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--headless", action="store_true", help="Run offscreen (for batch verification or MP4 recording).")
    parser.add_argument("--duration", type=float, default=10.0, help="Headless duration in seconds.")
    parser.add_argument("--record", type=Path, default=None, help="Record MP4 video to PATH.")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=576)
    args = parser.parse_args()

    run_teleop(
        policy_path=Path(args.policy),
        cmd_vx=args.cmd_vx,
        cmd_vy=args.cmd_vy,
        cmd_yaw=args.cmd_yaw,
        heading_hold=args.heading_hold,
        kp_yaw=args.kp_yaw,
        ki_yaw=args.ki_yaw,
        kd_yaw=args.kd_yaw,
        full_dof=args.full_dof,
        speed=args.speed,
        track_camera=args.track_camera,
        headless=args.headless,
        duration=args.duration,
        record_path=args.record,
        fps=args.fps,
        width=args.width,
        height=args.height,
    )


if __name__ == "__main__":
    main()
