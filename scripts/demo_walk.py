"""Interactive and headless walking visualization for the 1.80 m RX-78 Gundam MuJoCo model."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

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
SCENE_XML = REPO_ROOT / "models" / "scene.xml"
CSV_DIR = REPO_ROOT / "reference" / "gundam_robot" / "gundam_rx78_control" / "sample" / "csv"
OUTPUT_DIR = REPO_ROOT / "outputs"

CSV_MOTIONS = (
    "walk-forward",
    "step",
    "turn-left",
    "turn-right",
    "walk-backward",
    "walk-to-left",
    "walk-to-right",
)


def pelvis_tilt_deg(data: mujoco.MjData) -> float:
    """Return angle in degrees between pelvis local +Z and world +Z."""
    _, x, y, _ = data.qpos[3:7]
    cos_tilt = np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_tilt)))


def load_trajectory(
    model: mujoco.MjModel, motion: str, time_scale: float
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Load joint trajectory targets from CSV or generate a standing wave trajectory."""
    if motion == "wave":
        names = [
            "head_neck_y",
            "head_neck_p",
            "torso_waist_y",
            "larm_shoulder_p",
            "larm_shoulder_r",
            "larm_elbow_p",
            "larm_elbow_p2",
            "larm_gripper",
            "rarm_shoulder_p",
            "rarm_shoulder_r",
            "rarm_elbow_p",
            "rarm_elbow_p2",
            "rarm_gripper",
        ]
        act_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names]
        ts = np.linspace(0.0, 6.0, 121)
        q = np.zeros((len(ts), len(names)), dtype=np.float64)
        for i, t in enumerate(ts):
            s = math.sin(2.0 * math.pi * t / 3.0)
            q[i] = [
                0.35 * s,
                -0.1,
                0.1 * s,
                -1.1 + 0.25 * s,
                0.6 + 0.2 * s,
                -0.55 - 0.2 * s,
                -0.55 - 0.2 * s,
                0.15,
                -0.25,
                -0.25,
                -0.3,
                -0.3,
                0.9,
            ]
        return act_ids, ts, q

    csv_path = CSV_DIR / f"{motion}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Trajectory CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    jnames = [col.strip() for col in rows[0][1:]]
    act_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn) for jn in jnames]
    missing = [jn for jn, aid in zip(jnames, act_ids) if aid < 0]
    if missing:
        raise ValueError(f"Unknown actuators in {csv_path.name}: {missing}")

    times = np.array([float(r[0]) for r in rows[1:]], dtype=np.float64)
    q_traj = np.array([[float(x) for x in r[1:]] for r in rows[1:]], dtype=np.float64)
    ts_scaled = (times - times[0]) * time_scale
    return act_ids, ts_scaled, q_traj


def sample_trajectory(ts_scaled: np.ndarray, q_traj: np.ndarray, t: float, loop_blend: float) -> np.ndarray:
    """Linearly sample q_traj at cycle time t, with optional end-to-start loop blend."""
    total_t = float(ts_scaled[-1])
    if t <= 0.0:
        return q_traj[0]
    if t >= total_t:
        if loop_blend <= 0.0:
            return q_traj[-1]
        alpha = min(1.0, (t - total_t) / loop_blend)
        w = 0.5 * (1.0 - math.cos(math.pi * alpha))
        return (1.0 - w) * q_traj[-1] + w * q_traj[0]

    idx = int(np.searchsorted(ts_scaled, t))
    if idx == 0:
        return q_traj[0]
    t0, t1 = float(ts_scaled[idx - 1]), float(ts_scaled[idx])
    w = (t - t0) / max(t1 - t0, 1e-9)
    return (1.0 - w) * q_traj[idx - 1] + w * q_traj[idx]


def apply_ctrl(data: mujoco.MjData, act_ids: List[int], q: np.ndarray) -> None:
    for aid, val in zip(act_ids, q):
        data.ctrl[aid] = float(val)


def make_tracking_cam(pelvis_pos: np.ndarray, distance: float = 2.85) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [float(pelvis_pos[0]), float(pelvis_pos[1]), 0.90]
    cam.distance = distance
    cam.azimuth = 130.0
    cam.elevation = -12.0
    return cam


def save_gif(frames: List[np.ndarray], out_path: Path, src_fps: int, target_fps: int = 12) -> None:
    """Downsample, resize to 384x288, and save an optimized looping GIF for README previews."""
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
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Saved GIF {out_path} ({len(pil_frames)} frames @ {1000.0 / duration_ms:.1f} fps, {size_kb:.1f} KB)")


def save_mp4(frames: List[np.ndarray], out_path: Path, fps: int) -> None:
    """Encode RGB frames into an H.264 MP4 with yuv420p for broad player/browser support."""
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
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Saved MP4 {out_path} ({len(frames)} frames @ {fps} fps, {size_kb:.1f} KB)")


def run_headless(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    act_ids: List[int],
    ts_scaled: np.ndarray,
    q_traj: np.ndarray,
    motion: str,
    speed: float,
    crouch_dur: float,
    save_filmstrip: bool = True,
    record_path: Path | None = None,
    record_gif_path: Path | None = None,
    fps: int = 30,
    width: int = 768,
    height: int = 576,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dt = model.opt.timestep
    total_t = float(ts_scaled[-1])
    recording = record_path is not None or record_gif_path is not None
    stand_hold_steps = int(round(0.5 / dt)) if recording else 0
    crouch_steps = int(round(crouch_dur / dt))
    cycle_steps = int(round(total_t / dt))
    end_hold_steps = int(round(0.5 / dt)) if recording else 0
    total_steps = stand_hold_steps + crouch_steps + cycle_steps + end_hold_steps

    # Capture 5 evenly spaced snapshots: stand, crouch, mid-walk 1, mid-walk 2, end-walk
    capture_steps = {
        stand_hold_steps: ("00_stand", 0),
        stand_hold_steps + crouch_steps: ("01_crouch", 1),
        stand_hold_steps + crouch_steps + cycle_steps // 3: ("02_walk_a", 2),
        stand_hold_steps + crouch_steps + (2 * cycle_steps) // 3: ("03_walk_b", 3),
        stand_hold_steps + crouch_steps + cycle_steps: ("04_walk_end", 4),
    }

    render_w, render_h = (width, height) if recording else (720, 720)
    renderer = mujoco.Renderer(model, height=render_h, width=render_w)
    filmstrip_frames: List[np.ndarray] = []
    video_frames: List[np.ndarray] = []
    frame_sim_dt = speed / max(fps, 1)
    next_frame_t = 0.0
    max_tilt = 0.0
    x_crouch = 0.0

    for step in range(total_steps + 1):
        need_snap = save_filmstrip and (step in capture_steps)
        need_vid = recording and (data.time >= next_frame_t - 1e-9)
        if need_snap or need_vid:
            cam = make_tracking_cam(data.qpos[:3])
            renderer.update_scene(data, camera=cam)
            img = renderer.render()
            if need_vid:
                video_frames.append(img)
                next_frame_t += frame_sim_dt
            if need_snap:
                label, idx = capture_steps[step]
                filmstrip_frames.append(img)
                out_file = OUTPUT_DIR / f"walk_{idx:02d}.png"
                Image.fromarray(img).save(out_file)
                print(f"Captured {out_file.name} ({label}) at t={data.time:.2f}s, pelvis={np.round(data.qpos[:3], 3)}")

        if step < stand_hold_steps:
            q_cmd = np.zeros_like(q_traj[0])
        elif step < stand_hold_steps + crouch_steps:
            c_step = step - stand_hold_steps
            alpha = 0.5 * (1.0 - math.cos(math.pi * (c_step + 1) / max(crouch_steps, 1)))
            q_cmd = alpha * q_traj[0]
            if c_step == crouch_steps - 1:
                x_crouch = float(data.qpos[0])
        elif step < stand_hold_steps + crouch_steps + cycle_steps:
            t_cycle = (step - stand_hold_steps - crouch_steps) * dt
            q_cmd = sample_trajectory(ts_scaled, q_traj, t_cycle, loop_blend=0.0)
        else:
            q_cmd = q_traj[-1]

        apply_ctrl(data, act_ids, q_cmd)
        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)), "Non-finite simulation state!"
        max_tilt = max(max_tilt, pelvis_tilt_deg(data))

    renderer.close()

    if save_filmstrip and filmstrip_frames:
        divider = np.full((render_h, 4, 3), 30, dtype=np.uint8)
        strip_parts = []
        for i, fr in enumerate(filmstrip_frames):
            if i > 0:
                strip_parts.append(divider)
            strip_parts.append(fr)
        filmstrip = np.concatenate(strip_parts, axis=1)
        strip_path = OUTPUT_DIR / "walk_filmstrip.png"
        Image.fromarray(filmstrip).save(strip_path)
        print(f"Saved {strip_path.relative_to(REPO_ROOT)} ({filmstrip.shape[1]}x{filmstrip.shape[0]})")

    if record_path is not None:
        if record_path.suffix.lower() == ".gif":
            save_gif(video_frames, record_path, src_fps=fps)
        else:
            save_mp4(video_frames, record_path, fps=fps)
    if record_gif_path is not None:
        save_gif(video_frames, record_gif_path, src_fps=fps)

    dx = float(data.qpos[0]) - x_crouch
    dy = float(data.qpos[1])
    z_end = float(data.qpos[2])
    print(f"\n=== HEADLESS WALK SUMMARY ({motion}) ===")
    print(f"Duration: crouch={crouch_dur:.2f}s + cycle={total_t:.2f}s")
    print(f"Displacement after crouch: dx={dx:+.3f} m, dy={dy:+.3f} m, end_z={z_end:.3f} m")
    print(f"Max pelvis tilt: {max_tilt:.2f} deg, active contacts: {data.ncon}")

    assert max_tilt < 15.0, f"Excessive pelvis tilt: {max_tilt:.2f} deg"
    assert z_end > 0.60, f"Robot collapsed: z={z_end:.3f} m"
    if motion == "walk-forward":
        assert dx > 0.20, f"Expected forward displacement > 0.20 m, got {dx:.3f} m"


def run_viewer(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    act_ids: List[int],
    ts_scaled: np.ndarray,
    q_traj: np.ndarray,
    motion: str,
    speed: float,
    loop: bool,
    track_camera: bool,
    crouch_dur: float,
) -> None:
    if not os.environ.get("DISPLAY"):
        print(
            "Error: No X11 DISPLAY detected (PyPI glfw requires DISPLAY; WAYLAND_DISPLAY alone is not enough).\n"
            "Run from a desktop/X11/XWayland session to open the MuJoCo window, or pass --headless\n"
            "to verify walking and render outputs/walk_filmstrip.png.",
            file=sys.stderr,
        )
        sys.exit(1)

    from mujoco import viewer

    dt = model.opt.timestep
    steps_per_sync = 8
    burst_sim_dt = steps_per_sync * dt
    total_t = float(ts_scaled[-1])
    loop_blend = 0.30 if loop else 0.0
    cycle_period = total_t + loop_blend
    crouch_steps = int(round(crouch_dur / dt))

    print(
        f"Launching MuJoCo viewer: motion={motion}, speed={speed:.2f}x, "
        f"cycle={total_t:.2f}s, loop={loop}. Close window to exit."
    )

    with viewer.launch_passive(model, data) as v:
        v.cam.lookat[:] = [0.0, 0.0, 0.90]
        v.cam.distance = 2.9
        v.cam.azimuth = 135.0
        v.cam.elevation = -12.0

        step = 0
        next_log_t = 1.0
        x_crouch = 0.0
        crouched = False

        while v.is_running():
            t_wall_start = time.perf_counter()

            for _ in range(steps_per_sync):
                if step < crouch_steps:
                    alpha = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / max(crouch_steps, 1)))
                    q_cmd = alpha * q_traj[0]
                else:
                    if not crouched:
                        x_crouch = float(data.qpos[0])
                        crouched = True
                    t_since_crouch = (step - crouch_steps) * dt
                    t_cycle = (t_since_crouch % cycle_period) if loop else min(t_since_crouch, total_t)
                    q_cmd = sample_trajectory(ts_scaled, q_traj, t_cycle, loop_blend)

                apply_ctrl(data, act_ids, q_cmd)
                mujoco.mj_step(model, data)
                step += 1

            if track_camera:
                v.cam.lookat[0] = float(data.qpos[0])
                v.cam.lookat[1] = float(data.qpos[1])

            v.sync()

            if data.time >= next_log_t:
                dx = float(data.qpos[0]) - x_crouch if crouched else 0.0
                print(
                    f"t={data.time:5.2f}s | pelvis=({data.qpos[0]:+.3f}, {data.qpos[1]:+.3f}, {data.qpos[2]:.3f}) "
                    f"| dx={dx:+.3f}m | tilt={pelvis_tilt_deg(data):4.1f}deg | ncon={data.ncon}"
                )
                next_log_t += 1.0

            target_wall = burst_sim_dt / max(speed, 1e-3)
            rem = target_wall - (time.perf_counter() - t_wall_start)
            if rem > 0:
                time.sleep(rem)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive & headless RX-78 Gundam walking demo in MuJoCo.")
    parser.add_argument(
        "--motion",
        default="walk-forward",
        choices=[*CSV_MOTIONS, "wave"],
        help="Motion preset to play (default: walk-forward).",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Real-time playback multiplier (default: 1.0).")
    parser.add_argument(
        "--time-scale",
        type=float,
        default=0.5,
        help="CSV trajectory duration scale for the 1.80m humanoid (default: 0.5).",
    )
    parser.add_argument("--no-loop", action="store_true", help="Hold final pose after one cycle instead of looping.")
    parser.add_argument(
        "--track-camera",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Follow pelvis XY in the interactive camera (default: True).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run offscreen verification and save outputs/walk_filmstrip.png.",
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=None,
        help="Record offscreen video (.mp4 or .gif) to PATH.",
    )
    parser.add_argument(
        "--record-gif",
        type=Path,
        default=None,
        help="Also save a compact animated GIF preview to PATH.",
    )
    parser.add_argument("--fps", type=int, default=30, help="Video framerate for --record (default: 30).")
    parser.add_argument("--width", type=int, default=768, help="Video width for --record (default: 768).")
    parser.add_argument("--height", type=int, default=576, help="Video height for --record (default: 576).")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    act_ids, ts_scaled, q_traj = load_trajectory(model, args.motion, args.time_scale)
    crouch_dur = 1.5

    if args.headless or args.record is not None or args.record_gif is not None:
        run_headless(
            model,
            data,
            act_ids,
            ts_scaled,
            q_traj,
            args.motion,
            speed=args.speed,
            crouch_dur=crouch_dur,
            save_filmstrip=args.headless,
            record_path=args.record,
            record_gif_path=args.record_gif,
            fps=args.fps,
            width=args.width,
            height=args.height,
        )
    else:
        run_viewer(
            model,
            data,
            act_ids,
            ts_scaled,
            q_traj,
            args.motion,
            speed=args.speed,
            loop=not args.no_loop,
            track_camera=args.track_camera,
            crouch_dur=crouch_dur,
        )


if __name__ == "__main__":
    main()
