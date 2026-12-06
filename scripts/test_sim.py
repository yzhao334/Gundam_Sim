"""Initial MuJoCo simulation, standing stability, mimic articulation, and rendering test for RX-78 Gundam."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Auto-select headless EGL backend before importing mujoco when running headless.
if "--viewer" not in sys.argv and not os.environ.get("DISPLAY") and not os.environ.get("MUJOCO_GL"):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENE_XML = REPO_ROOT / "models" / "scene.xml"
OUTPUT_DIR = REPO_ROOT / "outputs"


def save_camera_render(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    camera: str,
    out_path: Path,
) -> None:
    renderer.update_scene(data, camera=camera)
    img = renderer.render()
    Image.fromarray(img).save(out_path)
    print(f"Saved {out_path.relative_to(REPO_ROOT)} ({img.shape[1]}x{img.shape[0]}, mean={img.mean():.1f})")


def pelvis_tilt_deg(data: mujoco.MjData) -> float:
    """Angle in degrees between pelvis local +Z axis and world +Z axis."""
    w, x, y, z = data.qpos[3:7]
    # Third column of rotation matrix R(w,x,y,z) has z-component = 1 - 2*(x^2 + y^2)
    cos_tilt = np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_tilt)))


def run_tests(launch_viewer: bool = False) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    total_mass = float(model.body_mass.sum())
    com = data.subtree_com[1]  # body 1 = pelvis (root of robot)
    head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rx78_Null_014_link")
    head_z = float(data.xpos[head_id][2])
    sole_names = [f"{s}_sole_{i}" for s in ("l", "r") for i in range(4)]
    sole_zs = [float(data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n)][2]) for n in sole_names]

    print("=== MODEL SUMMARY ===")
    print(f"nq={model.nq}, nv={model.nv}, nu={model.nu}, nbody={model.nbody}, ngeom={model.ngeom}, neq={model.neq}")
    print(f"Total robot mass: {total_mass:.2f} kg")
    print(f"Initial pelvis pos: {np.round(data.qpos[:3], 4)}, CoM: {np.round(com, 4)}, head origin Z: {head_z:.4f} m")
    print(f"Initial sole site Z range: [{min(sole_zs):.4f}, {max(sole_zs):.4f}] m, ncon={data.ncon}")

    renderer = None if launch_viewer else mujoco.Renderer(model, height=900, width=1200)
    if renderer is not None:
        for cam, fname in [
            ("front_34", "01_front_34.png"),
            ("side", "02_side.png"),
            ("back_34", "03_back_34.png"),
            ("head_closeup", "04_head_closeup.png"),
        ]:
            save_camera_render(renderer, data, cam, OUTPUT_DIR / fname)

    # 1. Standing stability test (2.0 s)
    init_z = float(data.qpos[2])
    n_stand_steps = int(round(2.0 / model.opt.timestep))
    max_tilt = 0.0
    for _ in range(n_stand_steps):
        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)), "Non-finite state!"
        max_tilt = max(max_tilt, pelvis_tilt_deg(data))

    z_drift = float(data.qpos[2]) - init_z
    end_tilt = pelvis_tilt_deg(data)
    print("\n=== 2.0s STANDING STABILITY TEST ===")
    print(f"Final pelvis pos: {np.round(data.qpos[:3], 4)} (z_drift={z_drift:+.4f} m)")
    print(f"Pelvis tilt: end={end_tilt:.2f} deg, max={max_tilt:.2f} deg, ncon={data.ncon}")
    assert abs(z_drift) < 0.05 * init_z, f"Excessive pelvis Z drift: {z_drift:.4f} m (init_z={init_z:.4f} m)"
    assert max_tilt < 10.0, f"Robot tilted too far: {max_tilt:.2f} deg"
    assert data.ncon > 0, "Expected active foot-ground contacts!"

    # 2. Articulation & mimic tracking test (1.5 s)
    targets = {
        "head_neck_y": 0.45,
        "head_neck_p": -0.15,
        "torso_waist_y": 0.12,
        "larm_shoulder_p": -0.7,
        "larm_shoulder_r": 0.45,
        "larm_elbow_p": -0.45,
        "larm_elbow_p2": -0.45,
        "larm_gripper": 0.9,
        "rarm_shoulder_p": -0.35,
        "rarm_shoulder_r": -0.35,
        "rarm_elbow_p": -0.35,
        "rarm_elbow_p2": -0.35,
        "rarm_gripper": 0.9,
    }
    act_indices = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in targets
    }
    n_pose_steps = int(round(1.5 / model.opt.timestep))
    for step in range(n_pose_steps):
        alpha = min(1.0, (step + 1) / (0.8 * n_pose_steps))
        for name, val in targets.items():
            data.ctrl[act_indices[name]] = alpha * val
        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)), "Non-finite state during pose!"

    # Verify mimic joints track their master joints accurately
    def q_joint(jname: str) -> float:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        return float(data.qpos[model.jnt_qposadr[jid]])

    mimic_checks = [
        ("larm_gripper_index0_mimic", "larm_gripper", 1.0, 0.0),
        ("larm_gripper_thumb1_mimic", "larm_gripper", 1.0, -0.785398163397),
        ("rarm_gripper_middle2_mimic", "rarm_gripper", 1.0, 0.0),
    ]
    print("\n=== 1.5s ARTICULATION & MIMIC TEST ===")
    for m_j, master_j, mult, off in mimic_checks:
        actual = q_joint(m_j)
        expected = off + mult * q_joint(master_j)
        err = abs(actual - expected)
        print(f"  {m_j}: actual={actual:.4f}, expected={expected:.4f}, err={err:.4f} rad")
        assert err < 0.08, f"Mimic tracking error too large for {m_j}: {err:.4f}"

    print(f"Final posed pelvis tilt: {pelvis_tilt_deg(data):.2f} deg, ncon={data.ncon}")
    if renderer is not None:
        save_camera_render(renderer, data, "front_34", OUTPUT_DIR / "05_posed_after_sim.png")
        renderer.close()

    if launch_viewer:
        from mujoco import viewer

        print("Opening interactive MuJoCo viewer (close window to exit)...")
        with viewer.launch_passive(model, data) as v:
            v.cam.lookat[:] = [0.0, 0.0, 0.9]
            v.cam.distance = 3.0
            v.cam.azimuth = 145.0
            v.cam.elevation = -12.0
            while v.is_running():
                t0 = time.perf_counter()
                mujoco.mj_step(model, data)
                v.sync()
                dt_rem = model.opt.timestep - (time.perf_counter() - t0)
                if dt_rem > 0:
                    time.sleep(dt_rem)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test and render the RX-78 Gundam MuJoCo model.")
    parser.add_argument("--viewer", action="store_true", help="Launch interactive MuJoCo passive viewer after tests.")
    args = parser.parse_args()
    run_tests(launch_viewer=args.viewer)
