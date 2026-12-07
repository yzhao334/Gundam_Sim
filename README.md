# gundam_sim

MuJoCo simulation of the **RX-78 Gundam** humanoid converted from the [GUNDAM GLOBAL CHALLENGE `gundam_robot`](https://github.com/gundam-global-challenge/gundam_robot) ROS URDF/Collada package and scaled down to a human-sized (`1.80 m`, `70 kg`) bipedal robot.

> *This project was created with the assistance of **Antigravity**.*

---

## Simulation Preview

| Standing Wave | Bipedal Walking (`walk-forward`) |
| :---: | :---: |
| ![RX-78 Gundam Wave Demo](docs/demo_wave.gif) | ![RX-78 Gundam Walking Demo](docs/demo_walk.gif) |
| [MP4 Video (`docs/demo_wave.mp4`)](docs/demo_wave.mp4) | [MP4 Video (`docs/demo_walk.mp4`)](docs/demo_walk.mp4) |

---

## Current Work & Key Features

1. **URDF + Collada `.dae` → Multi-Material MuJoCo MJCF (`scripts/build_mjcf.py`)**
   - Splits each Collada `.dae` mesh by `<triangles>` material group into **161 per-material `.obj` submeshes** mapped to the 8 original RX-78 materials (off-white armor, blue chest, red feet/abdomen/chin/V-fin crest, yellow eyes & gold waist/vents, dark/medium grey inner frame & hands).
   - Prunes unreferenced stray vertices in the `.dae` sources and sets `inertia="shell"` on `<mesh>` assets so thin surface submeshes compile cleanly.
   - Restores **7 visual meshes** that exist on disk in the upstream `meshes/` folder but were dropped from the upstream URDF due to an `urdfdom_py 0.4.0` single-`<visual>` serialization bug — including the **blue center chest cockpit hatch** (`rx78_object_082-lib.dae`), **bright yellow eyes** (`rx78_object_010-lib.dae`), and ankle/heel frame covers.
   - Re-roots the robot at a floating pelvis (`<freejoint name="root"/>`) with feet resting flush on `z = 0`, separating visual `.obj` meshes (`group="1"`, non-colliding) from tight AABB `<geom type="box"/>` collision proxies (`group="3"`).
   - Preserves all **77 revolute joints** (**39** independent `<position>` actuators + **38** `<equality>` mimic joint constraints for the 28 finger joints, 6 hip-skirt covers, and 4 ankle covers).

2. **Human-Scale Rescaling (`18.46 m` / `41.2 t` → `1.80 m` / `70.0 kg`)**
   - Scales lengths by `0.097503`, masses by `0.001697`, and rigid-body inertias by `mass_scale * length_scale²` (`1.6137e-05`), with recalibrated humanoid PD gains, damping, armature, and torque limits.

   | Property | Original 1:1 ROS URDF | Default Scaled MuJoCo Model |
   |---|---|---|
   | **Height (sole to head top)** | `18.46 m` | **`1.800 m`** |
   | **Overall height (sole to saber tip)** | `18.61 m` | `1.814 m` |
   | **Width (Y) × Depth (X)** | `7.70 m × 5.78 m` | `0.750 m × 0.563 m` |
   | **Total mass** | `41,238.69 kg` | **`70.00 kg`** |
   | **Effective bulk density** | `122.0 kg/m³` | `223.4 kg/m³` |

3. **Verification & Interactive Walking Visualization (`scripts/test_sim.py`, `scripts/demo_walk.py`)**
   - `scripts/test_sim.py`: Runs a `2.0 s` standing stability check, a `1.5 s` upper-body/gripper articulation + mimic tracking check, and renders multi-angle snapshots (or opens an interactive passive viewer with `--viewer`).
   - `scripts/demo_walk.py`: Smoothly crouches from standing and replays the ROS reference walking trajectories (`walk-forward`, `step`, `turn-left`, `turn-right`, `walk-backward`, `walk-to-left`, `walk-to-right`) or a standing `wave` motion in real time in the MuJoCo viewer, with offscreen `.mp4`/`.gif` recording and a 5-frame walking filmstrip under `--headless`.

---

## Repository Structure

Tracked in git:
```text
gundam_sim/
├── pyproject.toml                       # Project metadata & dependencies (mujoco, imageio, numpy, pillow)
├── uv.lock                              # Locked dependency versions
├── README.md
├── docs/
│   ├── demo_wave.gif                    # Inline README wave preview (384x288)
│   ├── demo_wave.mp4                    # H.264 wave video (768x576 @ 30 fps)
│   ├── demo_walk.gif                    # Inline README walking preview (384x288)
│   └── demo_walk.mp4                    # H.264 walking video (768x576 @ 30 fps)
├── gundam_rl/
│   ├── __init__.py                      # RL package exports
│   ├── compat.py                        # JAX >= 0.11 / Brax compatibility shim
│   ├── config.py                        # 17-action / 21-joint RL config & pure-NumPy PolicyNP
│   ├── export.py                        # Brax <-> portable .npz checkpoint export/warm-start
│   └── mjx_env.py                       # MuJoCo Playground (MjxEnv) walking environment
├── notebooks/
│   ├── train_walk_mjx.ipynb             # v3 Colab T4 PPO training notebook (from scratch)
│   └── train_walk_mjx_v4.ipynb          # v4 Colab L4 PPO training notebook (from scratch, 16384 envs on L4 / 8192 on T4)
├── pretrained/
│   └── gundam_v3_walk_17act.npz         # Included v3 walking policy (~483 KB) for instant eval & warm-start
└── scripts/
    ├── build_mjcf.py                    # Converts upstream URDF/DAE -> assets/ & models/ (open-loop + RL XMLs)
    ├── eval_policy.py                   # Pure-NumPy local evaluation (17-act RL or --full-dof manual control)
    ├── test_sim.py                      # Standing, articulation, mimic, and render checks
    └── demo_walk.py                     # Interactive, headless, and video-recording open-loop walking demo
```

Generated locally (git-ignored):
- `reference/gundam_robot/` — Upstream ROS repository (`gundam-global-challenge/gundam_robot`)
- `assets/meshes/visual/` — `161` converted `.obj` submeshes
- `models/` — Generated open-loop (`gundam_rx78.xml`, `scene.xml`) and RL (`gundam_rx78_rl_train.xml`, `scene_rl_eval.xml`, `scene_rl_full_eval.xml`) MJCFs
- `outputs/` — Rendered PNG snapshots, previews, and MP4/GIF recordings
- `checkpoints/` — Local storage for downloaded Colab `.npz` policies and `metrics.csv`

---

## Setup & Reproduction with `uv`

### 1. Install `uv` (if not already installed)
```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Clone this repo and the upstream ROS reference assets
```bash
git clone https://github.com/yzhao334/Gundam_Sim.git gundam_sim
cd gundam_sim

mkdir -p reference
git clone https://github.com/gundam-global-challenge/gundam_robot reference/gundam_robot
```

### 3. Install Python dependencies
```bash
uv sync
```

### 4. Build the MuJoCo model and `.obj` meshes
```bash
# Default: 1.80 m tall, 70.0 kg humanoid
uv run python scripts/build_mjcf.py

# Optional: customize target height (m) and mass (kg)
uv run python scripts/build_mjcf.py --target-height 1.80 --target-mass 70.0
```

---

## RL Walking Policy: Quick Local Evaluation (`scripts/eval_policy.py`)

A pre-trained **17-action closed-loop walking policy** (`pretrained/gundam_v3_walk_17act.npz`, pure NumPy — no JAX/GPU required locally) is included in the repository.

### 1. Run Immediately (Pretrained `v3` Policy)
After running `uv sync` and `uv run python scripts/build_mjcf.py`:
```bash
# Interactive 3D viewer: walk forward at 0.5 m/s (default policy = pretrained/gundam_v3_walk_17act.npz)
uv run python scripts/eval_policy.py --cmd-vx 0.5

# Stand still / walk backward / strafe left / turn while walking
uv run python scripts/eval_policy.py --cmd-vx 0.0
uv run python scripts/eval_policy.py --cmd-vx 0.5 --cmd-yaw 0.4
uv run python scripts/eval_policy.py --cmd-vx 0.0 --cmd-vy 0.15

# Evaluate a custom checkpoint downloaded from Google Drive (save into checkpoints/)
uv run python scripts/eval_policy.py --policy checkpoints/policy_best.npz --cmd-vx 0.5

# Headless MP4 recording (saved to outputs/)
uv run python scripts/eval_policy.py --headless --cmd-vx 0.5 --duration 8.0 --record outputs/rl_walk.mp4
```

### 2. Supported Velocity Command Ranges (`50 Hz` Closed-Loop Control)
Commands are specified in the **robot heading frame** (`+X` forward, `+Y` left, `+Z` CCW yaw):

| Flag | Meaning | Trained Command Range | Example |
| :--- | :--- | :---: | :--- |
| `--cmd-vx` | Forward / backward speed (`m/s`) | **`[-0.20, +0.85]`** | `--cmd-vx 0.5` |
| `--cmd-vy` | Lateral strafe speed (`m/s`, `+` left / `-` right) | **`[-0.20, +0.20]`** | `--cmd-vy 0.15` |
| `--cmd-yaw` | Turning yaw rate (`rad/s`, `+` CCW left / `-` CW right) | **`[-0.60, +0.60]`** | `--cmd-yaw 0.4` |

*(Stand still by setting `--cmd-vx 0.0 --cmd-vy 0.0 --cmd-yaw 0.0`.)*

### 3. Hybrid Full-DOF Manual Control (`--full-dof`)
To manually pose the **head, grippers, wrists, waist pitch/roll, or shoulder roll/yaw** live in MuJoCo's Control panel while the RL walking policy balances the legs beneath:
```bash
uv run python scripts/eval_policy.py --full-dof --cmd-vx 0.5
# Or initialize head look & grippers from CLI:
uv run python scripts/eval_policy.py --full-dof --cmd-vx 0.5 --head-yaw 0.5 --head-pitch -0.2 --gripper 0.2
```
*(Inactive DOFs initialize—and restore on `Backspace` reset in the viewer—to the matched reduced-model pose: `±0.18 rad` shoulder roll and `+0.85 rad` closed grippers.)*

---

## RL Walking Training Pipeline (MuJoCo Playground + Colab GPU)

Training uses **MuJoCo Playground (`MjxEnv`)**, **MJX (`impl="jax"`)**, and **Brax PPO** on Google Colab (**L4 GPU** recommended for `v4`; free **T4 GPU** for `v3`) with crash-safe **Google Drive checkpointing & auto-resume**:
- **Action / Observation Space:** `17` actions (`12` leg + `1` waist yaw + `2` shoulder pitch + `2` coupled elbow actions driving `21` active physical hinge joints with calibrated closed-loop PD gains) and `70`-dim heading-frame observations (`ang_vel`, `gravity`, `cmd`, `q_rel`, `dq`, `last_act`, `phase_sin_cos`).
- **Matched Fast Training XML (`models/gundam_rx78_rl_train.xml`):** Fuses the `61` welded rigid sub-links into the `23` movable bodies via exact Steiner's theorem, symmetrizes L/R limb and torso inertials, and uses lightweight foot box-to-box, leg, and arm self-collisions + upper-body spheres so `16384` parallel environments run efficiently on a Colab **L4 GPU** (auto-scaling to `8192` on free T4 `15 GB`).
- **Notebooks:**
  - `notebooks/train_walk_mjx.ipynb` — `v3` training from scratch on Colab T4 (`RUN_NAME = "gundam_v3_walk_17act"`).
  - `notebooks/train_walk_mjx_v4.ipynb` — `v4` from-scratch training (`RUN_NAME = "gundam_v4b_scratch_17act"`, recommended **L4 GPU** with `num_envs = 16384`, auto-scaling to `8192` on T4) with L/R symmetrized inertials, natural `±0.03 rad` stance clearance, anti-toe-in hip-yaw alignment, foot box-to-box / leg / arm self-collisions, safety foot clearance guardrail, upright posture, and contralateral arm swing. Set `TOTAL_TIMESTEPS` in Cell 3 (default `150_000_000`; raise anytime and re-run to extend training with global-step checkpoints and continuous `metrics.csv`) and use **Runtime -> Run all** with `AUTO_DISCONNECT = True` so Cell 7 releases the Colab GPU automatically via `runtime.unassign()`.

Launch `v4` directly in Colab:
`https://colab.research.google.com/github/yzhao334/Gundam_Sim/blob/main/notebooks/train_walk_mjx_v4.ipynb`

---

## Running Tests & Visualization

### Standing, Articulation & Mimic Test (`scripts/test_sim.py`)
```bash
# Headless verification + render PNGs to outputs/ (01_front_34.png .. 05_posed_after_sim.png)
uv run python scripts/test_sim.py

# Run tests and open the interactive MuJoCo viewer (requires a desktop / X11 DISPLAY)
uv run python scripts/test_sim.py --viewer
```

### Walking Simulation Demo (`scripts/demo_walk.py`)
```bash
# Interactive window: 1x real-time forward walk (default)
uv run python scripts/demo_walk.py

# Adjust playback speed, motion preset, or camera tracking
uv run python scripts/demo_walk.py --speed 2.0
uv run python scripts/demo_walk.py --motion turn-left
uv run python scripts/demo_walk.py --motion wave
uv run python scripts/demo_walk.py --no-loop --no-track-camera

# Headless verification + render outputs/walk_filmstrip.png
uv run python scripts/demo_walk.py --headless

# Record MP4 video and animated GIF previews (offscreen EGL)
uv run python scripts/demo_walk.py --headless --motion wave --speed 1.0 --record docs/demo_wave.mp4 --record-gif docs/demo_wave.gif
uv run python scripts/demo_walk.py --headless --motion walk-forward --speed 2.0 --record docs/demo_walk.mp4 --record-gif docs/demo_walk.gif
```

> **Note for Linux / SSH / Headless environments:**
> - `--headless` and `scripts/test_sim.py` (without `--viewer`) automatically select `MUJOCO_GL=egl` when `DISPLAY` is unset and run purely on CPU (falling back to Mesa software rendering if no GPU is present).
> - Interactive GUI mode (`demo_walk.py` without `--headless` or `test_sim.py --viewer`) uses PyPI `glfw`, which requires an X11/XWayland `DISPLAY` environment variable.

---

## Attribution & License Notes

- Upstream robot URDF, Collada meshes, and walking CSV trajectories come from [gundam-global-challenge/gundam_robot](https://github.com/gundam-global-challenge/gundam_robot): **© SOTSU・SUNRISE / GUNDAM GLOBAL CHALLENGE**.
- To respect the upstream *Terms of Use for Gundam Research Open Simulator* (NonCommercial, no redistribution of original/derived mesh data), `reference/`, `assets/`, `models/`, and `outputs/` are excluded from git and generated locally via `scripts/build_mjcf.py`.
- Developed with the assistance of **Antigravity**.
