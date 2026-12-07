"""Evaluate a trained .npz RL walking policy (or zero/random baseline) on the 1.80 m RX-78 Gundam."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import List

# Force headless EGL when --headless, --record, or --record-gif is requested.
if any(
    arg == flag or arg.startswith(flag + "=")
    for arg in sys.argv[1:]
    for flag in ("--headless", "--record", "--record-gif")
) and not os.environ.get("MUJOCO_GL"):
    os.environ["MUJOCO_GL"] = "egl"

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gundam_rl.config import (
    ACTION_SCALE,
    CTRL_DT,
    CTRL_SUBSTEPS,
    NUM_ACTIONS,
    NUM_JOINTS,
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
DEFAULT_POLICY_PATH = REPO_ROOT / "pretrained" / "gundam_v3_walk_17act.npz"
OUTPUT_DIR = REPO_ROOT / "outputs"


def pelvis_tilt_deg(data: mujoco.MjData) -> float:
    _, x, y, _ = data.qpos[3:7]
    cos_tilt = np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_tilt)))


def make_tracking_cam(pelvis_pos: np.ndarray, distance: float = 2.85) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [float(pelvis_pos[0]), float(pelvis_pos[1]), 0.90]
    cam.distance = distance
    cam.azimuth = 135.0
    cam.elevation = -12.0
    return cam


def load_policy(policy_arg: str):
    if policy_arg == "zero":
        return lambda _obs: np.zeros(NUM_ACTIONS, dtype=np.float32)
    if policy_arg == "random":
        rng = np.random.default_rng(0)
        return lambda _obs: rng.uniform(-0.25, 0.25, size=(NUM_ACTIONS,)).astype(np.float32)
    return PolicyNP(Path(policy_arg))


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


def save_gif(frames: List[np.ndarray], out_path: Path, src_fps: int, target_fps: int = 12) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stride = max(1, round(src_fps / target_fps))
    sub = frames[::stride]
    duration_ms = max(20, int(round(1000.0 * stride / src_fps)))
    pil_frames = [
        Image.fromarray(fr)
        .resize((384, 288), Image.Resampling.LANCZOS)
        .quantize(colors=64, method=Image.Quantize.MEDIANCUT)
        for fr in sub
    ]
    pil_frames[0].save(
        out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0, optimize=True
    )
    print(f"Saved GIF {out_path} ({len(pil_frames)} frames, {out_path.stat().st_size / 1024:.1f} KB)")


def evaluate(
    policy_arg: str,
    cmd_vx: float,
    cmd_vy: float,
    cmd_yaw: float,
    duration: float,
    speed: float,
    track_camera: bool,
    headless: bool,
    record_path: Path | None,
    record_gif_path: Path | None,
    fps: int,
    width: int,
    height: int,
    gait_freq_hz: float = 1.25,
    full_dof: bool = False,
    head_yaw: float | None = None,
    head_pitch: float | None = None,
    gripper: float | None = None,
) -> None:
    scene_xml = FULL_EVAL_SCENE_XML if full_dof else EVAL_SCENE_XML
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)

    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    assert home_id >= 0, f"Expected 'home' keyframe in {scene_xml.name}"

    def _set_extra_act(name: str, val: float) -> None:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid >= 0:
            lo, hi = model.actuator_ctrlrange[aid]
            data.ctrl[aid] = float(np.clip(val, lo, hi))

    def reset_to_home() -> None:
        """Reset state to the matched 'home' keyframe (preserving RL_WELDED_ANGLES) and CLI overrides."""
        mujoco.mj_resetDataKeyframe(model, data, home_id)
        if head_yaw is not None:
            _set_extra_act("head_neck_y", head_yaw)
        if head_pitch is not None:
            _set_extra_act("head_neck_p", head_pitch)
        if gripper is not None:
            _set_extra_act("larm_gripper", gripper)
            _set_extra_act("rarm_gripper", gripper)
        mujoco.mj_forward(model, data)

    reset_to_home()

    rl_qpos_idx: List[int] = []
    rl_dof_idx: List[int] = []
    rl_act_ids: List[int] = []
    for jn in RL_JOINT_NAMES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
        assert jid >= 0 and aid >= 0, f"Missing RL joint/actuator {jn} in {scene_xml.name}"
        rl_qpos_idx.append(int(model.jnt_qposadr[jid]))
        rl_dof_idx.append(int(model.jnt_dofadr[jid]))
        rl_act_ids.append(aid)
    rl_qpos_arr = np.asarray(rl_qpos_idx, dtype=np.int32)
    rl_dof_arr = np.asarray(rl_dof_idx, dtype=np.int32)
    rl_act_arr = np.asarray(rl_act_ids, dtype=np.int32)

    policy = load_policy(policy_arg)
    pol_q_default = getattr(policy, "q_default", Q_DEFAULT)
    pol_action_scale = getattr(policy, "action_scale", ACTION_SCALE)
    cmd = np.array([cmd_vx, cmd_vy, cmd_yaw], dtype=np.float32)
    prev_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
    phase = 0.0
    n_ctrl_steps = int(round(duration / CTRL_DT))

    def step_control() -> np.ndarray:
        nonlocal prev_action, phase
        obs = compute_obs_np(
            pelvis_quat=data.qpos[3:7],
            ang_vel_local=data.qvel[3:6],
            cmd=cmd,
            q_joints=data.qpos[rl_qpos_arr],
            dq_joints=data.qvel[rl_dof_arr],
            prev_action=prev_action,
            phase=phase,
            q_default=pol_q_default,
        )
        action = np.asarray(policy(obs), dtype=np.float32)
        data.ctrl[rl_act_arr] = action_to_ctrl_np(
            action, q_default=pol_q_default, action_scale=pol_action_scale
        )
        for _ in range(CTRL_SUBSTEPS):
            mujoco.mj_step(model, data)
        prev_action = action
        phase = (phase + gait_freq_hz * CTRL_DT) % 1.0
        return pelvis_to_heading_np(quat_rotate_inv_np(data.qpos[3:7], data.qvel[0:3]))

    if headless or record_path is not None or record_gif_path is not None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        recording = record_path is not None or record_gif_path is not None
        renderer = mujoco.Renderer(model, height=height, width=width)
        video_frames: List[np.ndarray] = []
        frame_sim_dt = speed / max(fps, 1)
        next_frame_t = 0.0
        x0 = float(data.qpos[0])
        max_tilt = 0.0
        preview_saved = False

        # Save initial frame preview at t=0
        renderer.update_scene(data, camera=make_tracking_cam(data.qpos[:3]))
        init_img = renderer.render()
        preview_path = OUTPUT_DIR / "rl_eval_preview.png"
        Image.fromarray(init_img).save(preview_path)
        preview_saved = True

        for step_idx in range(n_ctrl_steps):
            v_local = step_control()
            assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)), "Non-finite state!"
            max_tilt = max(max_tilt, pelvis_tilt_deg(data))

            if recording and data.time >= next_frame_t - 1e-9:
                renderer.update_scene(data, camera=make_tracking_cam(data.qpos[:3]))
                video_frames.append(renderer.render())
                next_frame_t += frame_sim_dt

            if (step_idx + 1) % 25 == 0:
                print(
                    f"t={data.time:5.2f}s | pos=({data.qpos[0]:+.3f},{data.qpos[1]:+.3f},{data.qpos[2]:.3f}) "
                    f"| v_local=({v_local[0]:+.2f},{v_local[1]:+.2f}) | tilt={pelvis_tilt_deg(data):4.1f}deg | ncon={data.ncon}"
                )

        renderer.close()
        if record_path is not None:
            if record_path.suffix.lower() == ".gif":
                save_gif(video_frames, record_path, src_fps=fps)
            else:
                save_mp4(video_frames, record_path, fps=fps)
        if record_gif_path is not None:
            save_gif(video_frames, record_gif_path, src_fps=fps)

        dx = float(data.qpos[0]) - x0
        print(
            f"\n=== RL EVAL SUMMARY ({policy_arg}) ===\n"
            f"dx={dx:+.3f} m over {data.time:.2f}s | end_z={data.qpos[2]:.3f} m | "
            f"max_tilt={max_tilt:.2f} deg | preview={preview_path.relative_to(REPO_ROOT)} (saved={preview_saved})"
        )
    else:
        if not os.environ.get("DISPLAY"):
            print(
                "Error: No X11 DISPLAY detected for interactive viewer. Pass --headless (and optionally --record).",
                file=sys.stderr,
            )
            sys.exit(1)

        from mujoco import viewer

        print(f"Running interactive policy eval: policy={policy_arg}, cmd=({cmd_vx}, {cmd_vy}, {cmd_yaw})")
        with viewer.launch_passive(model, data) as v:
            v.cam.lookat[:] = [0.0, 0.0, 0.90]
            v.cam.distance = 2.9
            v.cam.azimuth = 135.0
            v.cam.elevation = -12.0
            next_log_t = 1.0
            last_sim_t = float(data.time)
            while v.is_running():
                t0 = time.perf_counter()
                if float(data.time) < last_sim_t - 1e-9:
                    reset_to_home()
                    prev_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
                    phase = 0.0
                    next_log_t = 1.0
                v_local = step_control()
                last_sim_t = float(data.time)
                if track_camera:
                    v.cam.lookat[0] = float(data.qpos[0])
                    v.cam.lookat[1] = float(data.qpos[1])
                v.sync()
                if data.time >= next_log_t:
                    print(
                        f"t={data.time:5.2f}s | pos=({data.qpos[0]:+.3f},{data.qpos[1]:+.3f},{data.qpos[2]:.3f}) "
                        f"| v_local=({v_local[0]:+.2f},{v_local[1]:+.2f}) | tilt={pelvis_tilt_deg(data):4.1f}deg"
                    )
                    next_log_t += 1.0
                rem = (CTRL_DT / max(speed, 1e-3)) - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)


def main() -> None:
    default_policy = str(DEFAULT_POLICY_PATH) if DEFAULT_POLICY_PATH.exists() else "zero"
    parser = argparse.ArgumentParser(description="Evaluate an exported RX-78 Gundam RL policy in MuJoCo.")
    parser.add_argument("--policy", default=default_policy, help="Path to exported .npz policy, or 'zero' / 'random'.")
    parser.add_argument("--cmd-vx", type=float, default=0.5, help="Forward velocity command in [-0.20, +0.85] m/s.")
    parser.add_argument("--cmd-vy", type=float, default=0.0, help="Lateral velocity command in [-0.20, +0.20] m/s.")
    parser.add_argument("--cmd-yaw", type=float, default=0.0, help="Yaw rate command in [-0.60, +0.60] rad/s.")
    parser.add_argument("--full-dof", action="store_true", help="Use hybrid 44-DOF scene so extra actuators (head, grippers, wrists) remain manually controllable.")
    parser.add_argument("--head-yaw", type=float, default=None, help="Initial head_neck_y target (rad) with --full-dof.")
    parser.add_argument("--head-pitch", type=float, default=None, help="Initial head_neck_p target (rad) with --full-dof.")
    parser.add_argument("--gripper", type=float, default=None, help="Initial gripper target (rad) with --full-dof.")
    parser.add_argument("--duration", type=float, default=10.0, help="Headless eval duration in seconds.")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier.")
    parser.add_argument("--track-camera", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--headless", action="store_true", help="Run offscreen evaluation and save preview PNG.")
    parser.add_argument("--record", type=Path, default=None, help="Record MP4/GIF video to PATH.")
    parser.add_argument("--record-gif", type=Path, default=None, help="Also save animated GIF preview to PATH.")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=576)
    args = parser.parse_args()

    evaluate(
        policy_arg=args.policy,
        cmd_vx=args.cmd_vx,
        cmd_vy=args.cmd_vy,
        cmd_yaw=args.cmd_yaw,
        duration=args.duration,
        speed=args.speed,
        track_camera=args.track_camera,
        headless=args.headless,
        record_path=args.record,
        record_gif_path=args.record_gif,
        fps=args.fps,
        width=args.width,
        height=args.height,
        full_dof=args.full_dof,
        head_yaw=args.head_yaw,
        head_pitch=args.head_pitch,
        gripper=args.gripper,
    )


if __name__ == "__main__":
    main()
