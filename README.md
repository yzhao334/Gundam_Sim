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
├── pyproject.toml          # Project metadata & dependencies (mujoco, imageio, numpy, pillow)
├── uv.lock                 # Locked dependency versions
├── README.md
├── docs/
│   ├── demo_wave.gif       # Inline README wave preview (384x288)
│   ├── demo_wave.mp4       # H.264 wave video (768x576 @ 30 fps)
│   ├── demo_walk.gif       # Inline README walking preview (384x288)
│   └── demo_walk.mp4       # H.264 walking video (768x576 @ 30 fps)
└── scripts/
    ├── build_mjcf.py       # Converts upstream URDF/DAE -> assets/ & models/
    ├── test_sim.py         # Standing, articulation, mimic, and render checks
    └── demo_walk.py        # Interactive, headless, and video-recording walking demo
```

Generated locally (git-ignored):
- `reference/gundam_robot/` — Upstream ROS repository (`gundam-global-challenge/gundam_robot`)
- `assets/meshes/visual/` — `161` converted `.obj` submeshes
- `models/` — Generated `gundam_rx78.xml` and `scene.xml`
- `outputs/` — Rendered PNG snapshots and `walk_filmstrip.png`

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
