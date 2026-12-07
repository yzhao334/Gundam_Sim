"""Convert the RX-78 Gundam URDF and Collada (.dae) meshes into a multi-material MuJoCo MJCF model."""

from __future__ import annotations

import argparse
import math
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.dom import minidom

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gundam_rl.config import (
    Q_DEFAULT,
    RL_JOINT_NAMES,
    RL_WELDED_ANGLES,
    SIM_DT,
    rl_joint_pd,
)

REF_DESC_DIR = REPO_ROOT / "reference" / "gundam_robot" / "gundam_rx78_description"
URDF_PATH = REF_DESC_DIR / "urdf" / "GGC_TestModel_rx78_20170112.urdf"
MESH_SRC_DIR = REF_DESC_DIR / "meshes"

ASSETS_VIS_DIR = REPO_ROOT / "assets" / "meshes" / "visual"
MODELS_DIR = REPO_ROOT / "models"
ROBOT_XML_PATH = MODELS_DIR / "gundam_rx78.xml"
SCENE_XML_PATH = MODELS_DIR / "scene.xml"
RL_TRAIN_XML_PATH = MODELS_DIR / "gundam_rx78_rl_train.xml"
RL_EVAL_XML_PATH = MODELS_DIR / "gundam_rx78_rl_eval.xml"
RL_EVAL_SCENE_PATH = MODELS_DIR / "scene_rl_eval.xml"
RL_FULL_EVAL_XML_PATH = MODELS_DIR / "gundam_rx78_rl_full_eval.xml"
RL_FULL_EVAL_SCENE_PATH = MODELS_DIR / "scene_rl_full_eval.xml"

# Classic RX-78 Gundam material overrides tuned for MuJoCo's Phong renderer.
MATERIAL_SPECS: Dict[str, Dict[str, str]] = {
    "rx78_material_02": {"rgba": "0.06 0.06 0.06 1", "specular": "0.1", "shininess": "0.1"},
    "rx78_material_03": {"rgba": "1.0 1.0 0.0 1", "emission": "0.35", "specular": "0.3", "shininess": "0.5"},
    "rx78_material_06": {"rgba": "0.929412 0.941177 0.941177 1", "specular": "0.25", "shininess": "0.35"},
    "rx78_material_07": {"rgba": "0.392157 0.392157 0.384314 1", "specular": "0.3", "shininess": "0.4"},
    "rx78_material_08": {"rgba": "0.54902 0.54902 0.54902 1", "specular": "0.3", "shininess": "0.4"},
    "rx78_material_09": {"rgba": "0.109804 0.231373 0.509804 1", "specular": "0.25", "shininess": "0.4"},
    "rx78_material_10": {"rgba": "0.529412 0.176471 0.176471 1", "specular": "0.25", "shininess": "0.35"},
    "rx78_material_12": {"rgba": "0.823529 0.611765 0.243137 1", "specular": "0.3", "shininess": "0.4"},
}

FOOT_LINKS = {"rx78_Null_040_link", "rx78_Null_041_link", "rx78_Null_090_link", "rx78_Null_091_link"}
STRUCTURAL_COLLISION_LINKS = {
    "rx78_Null_083_link",  # pelvis
    "rx78_Null_018_link",  # waist yaw
    "rx78_Null_017_link",  # waist pitch 1
    "rx78_Null_016_link",  # torso
    "rx78_Null_013_link",  # backpack
    "rx78_Null_014_link",  # head
    # left arm
    "rx78_Null_001_link",
    "rx78_Null_002_link",
    "rx78_Null_003_link",
    "rx78_Null_066_link",
    "rx78_Null_069_link",
    # right arm
    "rx78_Null_050_link",
    "rx78_Null_051_link",
    "rx78_Null_052_link",
    "rx78_Null_053_link",
    "rx78_Null_055_link",
    # left leg
    "rx78_Null_035_link",
    "rx78_Null_036_link",
    "rx78_Null_037_link",
    "rx78_Null_038_link",
    "rx78_Null_039_link",
    "rx78_Null_040_link",
    "rx78_Null_041_link",
    # right leg
    "rx78_Null_085_link",
    "rx78_Null_086_link",
    "rx78_Null_087_link",
    "rx78_Null_088_link",
    "rx78_Null_089_link",
    "rx78_Null_090_link",
    "rx78_Null_091_link",
}

SOLE_SITE_NAMES = {
    "rx78_Null_042_link": "l_sole_0",
    "rx78_Null_043_link": "l_sole_1",
    "rx78_Null_044_link": "l_sole_2",
    "rx78_Null_045_link": "l_sole_3",
    "rx78_Null_092_link": "r_sole_0",
    "rx78_Null_093_link": "r_sole_1",
    "rx78_Null_094_link": "r_sole_2",
    "rx78_Null_095_link": "r_sole_3",
}

# Meshes generated on disk by ggc_dae_to_urdf.py (in parent link's local frame) that were dropped
# from the upstream URDF due to urdfdom_py 0.4.0's single-<visual> serialization bug.
EXTRA_VISUAL_MESHES: Dict[str, List[str]] = {
    "rx78_Null_016_link": ["rx78_object_082-lib.dae"],  # blue center chest cockpit hatch
    "rx78_Null_014_link": ["rx78_object_010-lib.dae"],  # bright yellow eyes
    "rx78_Null_038_link": ["rx78_object_031-lib.dae"],  # left lower-ankle inner frame
    "rx78_Null_088_link": ["rx78_object_088-lib.dae"],  # right lower-ankle inner frame
    "rx78_Null_040_link": ["rx78_object_033-lib.dae"],  # left heel armor cover
    "rx78_Null_090_link": ["rx78_object_090-lib.dae"],  # right heel armor cover
    "rx78_Null_089_link": ["rx78_object_096-lib.dae"],  # right ankle inner joint block
}


def parse_vec(text: Optional[str], default: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    if not text:
        return np.array(default, dtype=np.float64)
    return np.array([float(x) for x in text.split()], dtype=np.float64)


def rpy_to_mat(rpy: np.ndarray) -> np.ndarray:
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def axis_angle_to_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix for a unit axis and angle in radians."""
    if abs(angle) < 1e-12:
        return np.eye(3, dtype=np.float64)
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    kx, ky, kz = ax
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to MuJoCo quaternion (w, x, y, z)."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    return q


def origin_to_tf(origin_el: Optional[ET.Element]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if origin_el is not None:
        T[:3, 3] = parse_vec(origin_el.attrib.get("xyz"))
        T[:3, :3] = rpy_to_mat(parse_vec(origin_el.attrib.get("rpy")))
    return T


def fmt_vec(v: np.ndarray, prec: int = 6) -> str:
    return " ".join(f"{float(x):.{prec}g}" for x in v)


def lookat_xyaxes(pos: Tuple[float, float, float], target: Tuple[float, float, float]) -> str:
    """Compute MuJoCo camera xyaxes string looking from pos toward target (world +Z up)."""
    fwd = np.array(target, dtype=np.float64) - np.array(pos, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return f"{fmt_vec(right, 5)} {fmt_vec(up, 5)}"


def split_dae_to_objs(dae_path: Path, out_dir: Path) -> Tuple[List[Tuple[str, str]], np.ndarray, np.ndarray]:
    """Split a Collada .dae mesh by material into compact .obj files.

    Vertices are kept directly in their raw coordinates (which match the URDF Z-up frame)
    and unreferenced vertices are pruned so bounding boxes are exact.
    """
    tree = ET.parse(dae_path)
    root = tree.getroot()
    ns_uri = root.tag.split("}")[0][1:]
    ns = {"c": ns_uri}

    # Resolve material symbol/id -> canonical material name (e.g. rx78_material_06)
    id_to_name: Dict[str, str] = {}
    for mat in root.findall(".//c:library_materials/c:material", ns):
        mid = mat.attrib["id"]
        mname = mat.attrib.get("name", mid)
        id_to_name[mid] = mname
        id_to_name[mname] = mname

    # Resolve instance_material bindings if present
    bind_map: Dict[str, str] = {}
    for inst in root.findall(".//c:instance_material", ns):
        sym = inst.attrib.get("symbol")
        tgt = inst.attrib.get("target", "").lstrip("#")
        if sym and tgt in id_to_name:
            bind_map[sym] = id_to_name[tgt]

    mesh_el = root.find(".//c:library_geometries/c:geometry/c:mesh", ns)
    if mesh_el is None:
        raise ValueError(f"No <mesh> in {dae_path}")

    sources: Dict[str, np.ndarray] = {}
    for src in mesh_el.findall("c:source", ns):
        sid = src.attrib["id"]
        fa = src.find("c:float_array", ns)
        if fa is not None and fa.text:
            arr = np.fromstring(fa.text, sep=" ", dtype=np.float64)
            acc = src.find("c:technique_common/c:accessor", ns)
            stride = int(acc.attrib.get("stride", "3")) if acc is not None else 3
            sources[sid] = arr.reshape(-1, stride)

    # Map <vertices id="..."> -> position source id
    vert_map: Dict[str, str] = {}
    for v_el in mesh_el.findall("c:vertices", ns):
        vid = v_el.attrib["id"]
        for inp in v_el.findall("c:input", ns):
            if inp.attrib.get("semantic") == "POSITION":
                vert_map[vid] = inp.attrib["source"].lstrip("#")

    # Group triangle faces by canonical material name
    mat_faces: Dict[str, List[Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]]] = defaultdict(list)
    for tri in mesh_el.findall("c:triangles", ns):
        mat_key = tri.attrib.get("material", "rx78_material_06")
        mat_name = bind_map.get(mat_key, id_to_name.get(mat_key, mat_key))

        inputs = tri.findall("c:input", ns)
        stride = max(int(i.attrib["offset"]) for i in inputs) + 1
        v_off: Optional[int] = None
        n_off: Optional[int] = None
        v_src: Optional[str] = None
        n_src: Optional[str] = None
        for inp in inputs:
            sem = inp.attrib.get("semantic")
            off = int(inp.attrib["offset"])
            src_id = inp.attrib["source"].lstrip("#")
            if sem == "VERTEX":
                v_off = off
                v_src = vert_map[src_id]
            elif sem == "NORMAL":
                n_off = off
                n_src = src_id

        p_el = tri.find("c:p", ns)
        if p_el is None or not p_el.text or v_off is None or v_src is None:
            continue
        indices = np.fromstring(p_el.text, sep=" ", dtype=np.int64).reshape(-1, 3, stride)
        verts = sources[v_src]
        norms = sources[n_src] if (n_src is not None and n_src in sources) else None
        mat_faces[mat_name].append((verts, norms, indices))

    stem = dae_path.stem
    exported: List[Tuple[str, str]] = []
    used_pts: List[np.ndarray] = []

    for mat_name, chunks in sorted(mat_faces.items()):
        obj_name = f"{stem}__{mat_name}.obj"
        obj_path = out_dir / obj_name

        # Compactly remap only referenced vertices and normals
        v_remap: Dict[Tuple[int, int], int] = {}
        n_remap: Dict[Tuple[int, int], int] = {}
        out_verts: List[np.ndarray] = []
        out_norms: List[np.ndarray] = []
        out_tris: List[Tuple[Tuple[int, Optional[int]], ...]] = []

        for c_idx, (verts, norms, indices) in enumerate(chunks):
            # Find offsets again for this chunk
            # Note: chunk indices have shape (N_tri, 3, stride); v_off is always 0, n_off is 1 if norms is not None
            has_n = norms is not None and indices.shape[2] > 1
            for tri_idx in indices:
                face_verts = []
                for k in range(3):
                    vi = int(tri_idx[k, 0])
                    vk = (c_idx, vi)
                    if vk not in v_remap:
                        v_remap[vk] = len(out_verts) + 1
                        pt = verts[vi]
                        out_verts.append(pt)
                        used_pts.append(pt)
                    ni_out: Optional[int] = None
                    if has_n:
                        ni = int(tri_idx[k, 1])
                        nk = (c_idx, ni)
                        if nk not in n_remap:
                            n_remap[nk] = len(out_norms) + 1
                            out_norms.append(norms[ni])
                        ni_out = n_remap[nk]
                    face_verts.append((v_remap[vk], ni_out))
                out_tris.append(tuple(face_verts))

        with obj_path.open("w", encoding="utf-8") as f:
            f.write(f"# Converted from {dae_path.name} ({mat_name})\n")
            for v in out_verts:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for vn in out_norms:
                f.write(f"vn {vn[0]:.6f} {vn[1]:.6f} {vn[2]:.6f}\n")
            for fv in out_tris:
                if fv[0][1] is not None:
                    f.write(f"f {fv[0][0]}//{fv[0][1]} {fv[1][0]}//{fv[1][1]} {fv[2][0]}//{fv[2][1]}\n")
                else:
                    f.write(f"f {fv[0][0]} {fv[1][0]} {fv[2][0]}\n")

        mesh_id = f"{stem}__{mat_name}".replace("-", "_")
        exported.append((mesh_id, mat_name))

    pts_arr = np.array(used_pts, dtype=np.float64)
    return exported, pts_arr.min(axis=0), pts_arr.max(axis=0)


def joint_params(
    jname: str, is_mimic: bool, target_mass: float = 70.0, target_height: float = 1.80
) -> Tuple[float, float, float, float]:
    """Return (armature, damping, kp, forcerange) scaled for a target humanoid mass and height."""
    m_ratio = target_mass / 70.0
    l_ratio = target_height / 1.80
    arm_scale = m_ratio * (l_ratio ** 2)
    dmp_scale = m_ratio * (l_ratio ** 1.5)
    trq_scale = m_ratio * l_ratio

    if is_mimic:
        return 0.01 * arm_scale, 1.0 * dmp_scale, 0.0, 0.0
    if "crotch" in jname or "knee" in jname:
        arm, dmp, kp, fr = 0.25, 80.0, 2500.0, 600.0
    elif "ankle" in jname:
        arm, dmp, kp, fr = 0.20, 60.0, 2000.0, 500.0
    elif "waist" in jname:
        arm, dmp, kp, fr = 0.15, 50.0, 1500.0, 400.0
    elif "shoulder" in jname or "elbow" in jname:
        arm, dmp, kp, fr = 0.08, 15.0, 400.0, 200.0
    else:
        arm, dmp, kp, fr = 0.02, 3.0, 60.0, 60.0
    return arm * arm_scale, dmp * dmp_scale, kp * trq_scale, fr * trq_scale


def prettify(elem: ET.Element) -> str:
    raw = ET.tostring(elem, encoding="unicode")
    parsed = minidom.parseString(raw)
    lines = [line for line in parsed.toprettyxml(indent="  ").splitlines() if line.strip()]
    return "\n".join(lines) + "\n"


def write_scene_xml(
    out_path: Path,
    include_file: str,
    target_height: float,
    length_scale: float,
    floor_contype: str = "2",
    floor_conaffinity: str = "1",
) -> None:
    """Write a MuJoCo scene XML wrapping a robot XML with scaled lighting, floor, and cameras."""
    scene = ET.Element("mujoco", {"model": "gundam_rx78_scene"})
    ET.SubElement(scene, "include", {"file": include_file})
    ET.SubElement(scene, "statistic", {"center": f"0 0 {0.5 * target_height:.4g}", "extent": f"{1.3 * target_height:.4g}"})

    vis_el = ET.SubElement(scene, "visual")
    ET.SubElement(vis_el, "headlight", {"diffuse": "0.6 0.6 0.6", "ambient": "0.35 0.35 0.35", "specular": "0.1 0.1 0.1"})
    ET.SubElement(vis_el, "global", {"offwidth": "1280", "offheight": "960"})
    ET.SubElement(
        vis_el,
        "map",
        {"znear": "0.01", "zfar": f"{30.0 * target_height:.4g}", "shadowclip": f"{3.0 * target_height:.4g}"},
    )

    s_asset = ET.SubElement(scene, "asset")
    ET.SubElement(
        s_asset,
        "texture",
        {
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.45 0.62 0.85",
            "rgb2": "0.12 0.18 0.28",
            "width": "512",
            "height": "3072",
        },
    )
    ET.SubElement(
        s_asset,
        "texture",
        {
            "type": "2d",
            "name": "groundplane",
            "builtin": "checker",
            "mark": "edge",
            "rgb1": "0.25 0.28 0.32",
            "rgb2": "0.18 0.20 0.24",
            "markrgb": "0.75 0.78 0.82",
            "width": "300",
            "height": "300",
        },
    )
    ET.SubElement(
        s_asset,
        "material",
        {
            "name": "groundplane",
            "texture": "groundplane",
            "texuniform": "true",
            "texrepeat": "8 8",
            "reflectance": "0.15",
        },
    )

    s_wb = ET.SubElement(scene, "worldbody")
    ET.SubElement(
        s_wb,
        "light",
        {
            "pos": fmt_vec(np.array([15.0, -15.0, 30.0]) * length_scale, 4),
            "dir": "-0.4 0.4 -0.8",
            "diffuse": "0.85 0.85 0.85",
            "directional": "true",
            "castshadow": "true",
        },
    )
    ET.SubElement(
        s_wb,
        "light",
        {
            "pos": fmt_vec(np.array([-12.0, 14.0, 20.0]) * length_scale, 4),
            "dir": "0.4 -0.4 -0.6",
            "diffuse": "0.35 0.38 0.42",
            "directional": "true",
            "castshadow": "false",
        },
    )
    floor_half = max(10.0, 10.0 * target_height)
    ET.SubElement(
        s_wb,
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "size": f"{floor_half:.4g} {floor_half:.4g} 0.05",
            "material": "groundplane",
            "contype": floor_contype,
            "conaffinity": floor_conaffinity,
            "condim": "3",
            "friction": "1.0 0.005 0.0001",
        },
    )
    cameras_1to1 = [
        ("front_34", (22.0, -14.0, 10.5), (0.0, 0.0, 9.0)),
        ("front", (26.0, 0.0, 9.5), (0.0, 0.0, 9.0)),
        ("side", (0.0, -26.0, 9.5), (0.0, 0.0, 9.0)),
        ("back_34", (-22.0, 12.0, 10.5), (0.0, 0.0, 9.0)),
        ("head_closeup", (5.8, -3.4, 16.5), (0.0, 0.0, 15.6)),
    ]
    for cname, cpos_raw, ctgt_raw in cameras_1to1:
        cpos = tuple(float(x) * length_scale for x in cpos_raw)
        ctgt = tuple(float(x) * length_scale for x in ctgt_raw)
        ET.SubElement(
            s_wb,
            "camera",
            {"name": cname, "pos": fmt_vec(np.array(cpos)), "xyaxes": lookat_xyaxes(cpos, ctgt)},
        )

    out_path.write_text(prettify(scene), encoding="utf-8")


def build_rl_models(
    links: Dict[str, ET.Element],
    joints: Dict[str, ET.Element],
    children_map: Dict[str, List[Tuple[str, str]]],
    world_tfs: Dict[str, np.ndarray],
    dae_cache: Dict[str, Tuple[List[Tuple[str, str]], np.ndarray, np.ndarray]],
    all_mesh_assets: List[Tuple[str, str]],
    pelvis_pos: np.ndarray,
    pelvis_quat: np.ndarray,
    target_height: float,
    target_mass: float,
    length_scale: float,
    mass_scale: float,
    inertia_scale: float,
) -> None:
    """Build matched MJX-friendly training XML and full-visual evaluation XML with identical dynamics."""
    rl_joint_set = set(RL_JOINT_NAMES)
    l_ratio = target_height / 1.80
    scale_str = fmt_vec(np.array([length_scale, length_scale, length_scale]))

    # Precompute welded angles for all non-RL revolute joints (resolving mimics)
    welded_angles: Dict[str, float] = {}
    for jname, jel in joints.items():
        if jel.attrib["type"] != "revolute" or jname in rl_joint_set:
            continue
        if jname in RL_WELDED_ANGLES:
            welded_angles[jname] = RL_WELDED_ANGLES[jname]
        else:
            mim = jel.find("mimic")
            if mim is not None:
                master = mim.attrib["joint"]
                mult = float(mim.attrib.get("multiplier", "1.0"))
                off = float(mim.attrib.get("offset", "0.0"))
                welded_angles[jname] = off + mult * RL_WELDED_ANGLES.get(master, 0.0)
            else:
                welded_angles[jname] = 0.0

    # Re-parent heels onto foot links so heels move rigidly with ankle roll
    heel_to_foot = {
        "rx78_Null_040_link": ("rx78_Null_041_link", "lleg_ankle_r_mimic", "lleg_ankle_r"),
        "rx78_Null_090_link": ("rx78_Null_091_link", "rleg_ankle_r_mimic", "rleg_ankle_r"),
    }
    heel_rel_tfs: Dict[str, np.ndarray] = {}
    for heel_link, (foot_link, j_heel, j_foot) in heel_to_foot.items():
        T_heel = origin_to_tf(joints[j_heel].find("origin"))
        T_foot = origin_to_tf(joints[j_foot].find("origin"))
        heel_rel_tfs[heel_link] = np.linalg.inv(T_foot) @ T_heel

    # Combined heel+forefoot collision AABBs in the foot body frame
    combined_foot_bounds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for heel_link, (foot_link, _, _) in heel_to_foot.items():
        f_fname = links[foot_link].find("visual/geometry/mesh").attrib["filename"].split("/")[-1]
        h_fname = links[heel_link].find("visual/geometry/mesh").attrib["filename"].split("/")[-1]
        _, f_min, f_max = dae_cache[f_fname]
        _, h_min, h_max = dae_cache[h_fname]
        T_hf = heel_rel_tfs[heel_link]
        pts = [f_min, f_max]
        for x in (h_min[0], h_max[0]):
            for y in (h_min[1], h_max[1]):
                for z in (h_min[2], h_max[2]):
                    pts.append((T_hf @ np.array([x, y, z, 1.0]))[:3])
        arr = np.array(pts, dtype=np.float64)
        combined_foot_bounds[foot_link] = (arr.min(axis=0), arr.max(axis=0))

    # Deterministic child ordering so depth-first traversal matches RL_JOINT_NAMES exactly
    priority = {
        "lleg_crotch_p": 0,
        "rleg_crotch_p": 1,
        "larm_shoulder_p": 2,
        "rarm_shoulder_p": 3,
    }

    def ordered_children(parent_link: str) -> List[Tuple[str, str]]:
        return sorted(children_map[parent_link], key=lambda item: (priority.get(item[0], 50), item[0]))

    # Precompute L/R-symmetrized inertials for RL models so left/right legs & arms match physically.
    def _sym_eig(I_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        I_mat = 0.5 * (I_mat + I_mat.T)
        eigvals, eigvecs = np.linalg.eigh(I_mat)
        if np.linalg.det(eigvecs) < 0:
            eigvecs[:, 0] = -eigvecs[:, 0]
        return eigvecs, np.maximum(eigvals, 1e-6)

    def _raw_link_inertial(lname: str) -> Optional[Tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
        in_el = links[lname].find("inertial")
        if in_el is None:
            return None
        mval = float(in_el.find("mass").attrib["value"]) * mass_scale
        T_in = origin_to_tf(in_el.find("origin"))
        inert = in_el.find("inertia").attrib
        diag_I = np.array(
            [
                max(float(inert["ixx"]) * inertia_scale, 1e-6),
                max(float(inert["iyy"]) * inertia_scale, 1e-6),
                max(float(inert["izz"]) * inertia_scale, 1e-6),
            ],
            dtype=np.float64,
        )
        return mval, T_in[:3, 3] * length_scale, T_in[:3, :3], diag_I

    R_pelvis_ref = world_tfs["rx78_Null_083_link"][:3, :3]
    S_sagittal = np.diag([-1.0, 1.0, 1.0])  # Pelvis +X is left, -X is right
    lr_link_pairs: List[Tuple[str, str]] = [
        ("rx78_Null_048_link", "rx78_Null_081_link"),  # Fixed L/R shoulder armor
        ("rx78_Null_008_link", "rx78_Null_010_link"),  # Fixed L/R beam sabers
    ]
    for jn, jel in sorted(joints.items()):
        rn: Optional[str] = None
        if jn.startswith(("lleg_", "larm_")):
            rn = "r" + jn[1:]
        elif jn.startswith("torso_l"):
            rn = "torso_r" + jn[len("torso_l"):]
        if rn and rn in joints:
            lr_link_pairs.append((jel.find("child").attrib["link"], joints[rn].find("child").attrib["link"]))

    sym_inertials: Dict[str, Tuple[float, np.ndarray, np.ndarray, np.ndarray]] = {}
    paired_links = set()
    for ll, rl in lr_link_pairs:
        if ll in paired_links or rl in paired_links:
            continue
        raw_l, raw_r = _raw_link_inertial(ll), _raw_link_inertial(rl)
        if raw_l is None or raw_r is None:
            continue
        paired_links.update((ll, rl))
        mL, cL, RL, dL = raw_l
        mR, cR, RR, dR = raw_r
        R_p2L = R_pelvis_ref.T @ world_tfs[ll][:3, :3]
        R_p2R = R_pelvis_ref.T @ world_tfs[rl][:3, :3]
        cL_p = R_p2L @ cL
        IL_p = R_p2L @ (RL @ np.diag(dL) @ RL.T) @ R_p2L.T
        cR_mir = S_sagittal @ (R_p2R @ cR)
        IR_mir = S_sagittal @ (R_p2R @ (RR @ np.diag(dR) @ RR.T) @ R_p2R.T) @ S_sagittal
        m_avg = 0.5 * (mL + mR)
        c_avg_p = 0.5 * (cL_p + cR_mir)
        I_avg_p = 0.5 * (IL_p + IR_mir)
        vecL, valL = _sym_eig(R_p2L.T @ I_avg_p @ R_p2L)
        vecR, valR = _sym_eig(R_p2R.T @ (S_sagittal @ I_avg_p @ S_sagittal) @ R_p2R)
        sym_inertials[ll] = (m_avg, R_p2L.T @ c_avg_p, vecL, valL)
        sym_inertials[rl] = (m_avg, R_p2R.T @ (S_sagittal @ c_avg_p), vecR, valR)

    for lname in links:
        if lname in paired_links or lname not in world_tfs:
            continue
        raw = _raw_link_inertial(lname)
        if raw is None:
            continue
        mval, c_l, R_l, d_l = raw
        R_p2l = R_pelvis_ref.T @ world_tfs[lname][:3, :3]
        c_p = R_p2l @ c_l
        I_p = R_p2l @ (R_l @ np.diag(d_l) @ R_l.T) @ R_p2l.T
        c_sym_p = 0.5 * (c_p + S_sagittal @ c_p)
        I_sym_p = 0.5 * (I_p + S_sagittal @ I_p @ S_sagittal)
        vec_sym, val_sym = _sym_eig(R_p2l.T @ I_sym_p @ R_p2l)
        sym_inertials[lname] = (mval, R_p2l.T @ c_sym_p, vec_sym, val_sym)

    def extract_link_inertial(lname: str, T_in_anchor: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        sym = sym_inertials.get(lname)
        if sym is not None:
            mval, com_l, R_l, diag_I = sym
            com = T_in_anchor[:3, 3] * length_scale + T_in_anchor[:3, :3] @ com_l
            R_tot = T_in_anchor[:3, :3] @ R_l
            return mval, com, R_tot, diag_I
        return (
            0.05,
            T_in_anchor[:3, 3] * length_scale,
            T_in_anchor[:3, :3].copy(),
            np.array([1e-4, 1e-4, 1e-4], dtype=np.float64),
        )

    def combine_inertials(
        items: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray]],
    ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        total_m = sum(m for m, _, _, _ in items)
        com = sum(m * c for m, c, _, _ in items) / total_m
        I_tot = np.zeros((3, 3), dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        for m, c, R, diag_I in items:
            d = c - com
            I_body = R @ np.diag(diag_I) @ R.T
            I_tot += I_body + m * (float(np.dot(d, d)) * eye3 - np.outer(d, d))
        I_tot = 0.5 * (I_tot + I_tot.T)
        eigvals, eigvecs = np.linalg.eigh(I_tot)
        if np.linalg.det(eigvecs) < 0:
            eigvecs[:, 0] = -eigvecs[:, 0]
        eigvals = np.maximum(eigvals, 1e-6)
        return total_m, com, mat_to_quat(eigvecs), eigvals

    def set_inertial_attrs(el: ET.Element, inertial_tuple: Tuple[float, np.ndarray, np.ndarray, np.ndarray]) -> None:
        mval, com, quat, diag_I = inertial_tuple
        el.set("pos", fmt_vec(com))
        el.set("quat", fmt_vec(quat))
        el.set("mass", f"{mval:.6g}")
        el.set("diaginertia", f"{diag_I[0]:.6g} {diag_I[1]:.6g} {diag_I[2]:.6g}")

    def build_single_rl_xml(
        out_path: Path,
        include_visuals: bool,
        pelvis_z_override: Optional[float] = None,
        full_dof: bool = False,
    ) -> List[str]:
        fuse_welded = not include_visuals and not full_dof
        mj = ET.Element("mujoco", {"model": "gundam_rx78_rl_full" if full_dof else "gundam_rx78_rl"})
        comp_attrs = {"angle": "radian", "autolimits": "true"}
        if include_visuals:
            comp_attrs["meshdir"] = "../assets/meshes/visual"
        ET.SubElement(mj, "compiler", comp_attrs)
        ET.SubElement(
            mj,
            "option",
            {
                "timestep": f"{SIM_DT:.4g}",
                "integrator": "implicitfast",
                "gravity": "0 0 -9.81",
                "solver": "Newton",
                "iterations": "4",
                "ls_iterations": "6",
            },
        )
        ET.SubElement(mj, "size", {"njmax": "256", "nconmax": "96"})

        default_el = ET.SubElement(mj, "default")
        if include_visuals:
            d_vis = ET.SubElement(default_el, "default", {"class": "visual"})
            ET.SubElement(d_vis, "geom", {"type": "mesh", "contype": "0", "conaffinity": "0", "group": "1"})
        d_col = ET.SubElement(default_el, "default", {"class": "collision"})
        ET.SubElement(
            d_col,
            "geom",
            {
                "group": "3",
                "condim": "3",
                "friction": "1.0 0.005 0.0001",
                "solref": "0.02 1",
                "solimp": "0.9 0.95 0.001",
                "rgba": "0.2 0.8 0.2 0.3",
            },
        )

        if include_visuals:
            asset_el = ET.SubElement(mj, "asset")
            for mat_name, props in sorted(MATERIAL_SPECS.items()):
                attrs = {"name": mat_name}
                attrs.update(props)
                ET.SubElement(asset_el, "material", attrs)
            for mid, obj_file in sorted(all_mesh_assets):
                ET.SubElement(asset_el, "mesh", {"name": mid, "file": obj_file, "scale": scale_str, "inertia": "shell"})

        worldbody = ET.SubElement(mj, "worldbody")
        if not include_visuals:
            # Self-contained floor plane for MJX training XML
            floor_half = max(10.0, 10.0 * target_height)
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": "floor",
                    "type": "plane",
                    "size": f"{floor_half:.4g} {floor_half:.4g} 0.05",
                    "contype": "1",
                    "conaffinity": "0",
                    "condim": "3",
                    "friction": "1.0 0.005 0.0001",
                },
            )

        p_pos = pelvis_pos.copy()
        if pelvis_z_override is not None:
            p_pos[2] = pelvis_z_override

        pelvis_body = ET.SubElement(
            worldbody,
            "body",
            {"name": "pelvis", "pos": fmt_vec(p_pos), "quat": fmt_vec(pelvis_quat)},
        )
        ET.SubElement(pelvis_body, "freejoint", {"name": "root"})

        rl_joint_order: List[str] = []
        all_joint_order: List[str] = []
        actuated_specs: List[Tuple[str, float, float, bool]] = []
        mimic_specs: List[Tuple[str, str, float, float]] = []
        q_default_map = dict(zip(RL_JOINT_NAMES, [float(x) for x in Q_DEFAULT]))

        def add_rl_link_content(
            body_el: ET.Element, lname: str, defer_inertial: bool = False
        ) -> Optional[ET.Element]:
            inertial_el: Optional[ET.Element] = None
            if defer_inertial:
                inertial_el = ET.SubElement(body_el, "inertial")
            else:
                lel_in = ET.SubElement(body_el, "inertial")
                mval, com, R_tot, diag_I = extract_link_inertial(lname, np.eye(4))
                set_inertial_attrs(lel_in, (mval, com, mat_to_quat(R_tot), diag_I))

            lel = links[lname]
            vis = lel.find("visual/geometry/mesh")
            visual_files: List[str] = []
            if vis is not None:
                fname = vis.attrib["filename"].split("/")[-1]
                visual_files.append(fname)
            visual_files.extend(EXTRA_VISUAL_MESHES.get(lname, ()))

            if include_visuals:
                for fname in visual_files:
                    submeshes, _, _ = dae_cache[fname]
                    for mid, mat_name in submeshes:
                        ET.SubElement(body_el, "geom", {"class": "visual", "mesh": mid, "material": mat_name})

            # Collision geometry: matched across rl_train, rl_eval, and rl_full_eval.
            # Bitmask: floor=1, L_leg=2, R_leg=4, upper=8, L_arm=16, R_arm=32, thighs=64.
            if lname in ("rx78_Null_041_link", "rx78_Null_091_link"):
                is_left = lname == "rx78_Null_041_link"
                bb_min, bb_max = combined_foot_bounds[lname]
                center = 0.5 * (bb_min + bb_max) * length_scale
                half = np.maximum(0.5 * (bb_max - bb_min) * length_scale, 0.002)
                # Keep full length & height; inset lateral half-width slightly for clean 8 mm home gap.
                half[1] = min(float(half[1]), 0.108 * l_ratio)
                ET.SubElement(
                    body_el,
                    "geom",
                    {
                        "class": "collision",
                        "name": f"{lname}_col",
                        "type": "box",
                        "pos": fmt_vec(center),
                        "size": fmt_vec(half),
                        "contype": "2" if is_left else "4",
                        "conaffinity": "5" if is_left else "3",
                    },
                )
            elif lname in ("rx78_Null_038_link", "rx78_Null_088_link"):
                is_left = lname == "rx78_Null_038_link"
                ET.SubElement(
                    body_el,
                    "geom",
                    {
                        "class": "collision",
                        "name": "l_shin_col" if is_left else "r_shin_col",
                        "type": "capsule",
                        "fromto": fmt_vec(np.array([0.0, -0.02, -0.05, 0.0, -0.02, -0.50]) * l_ratio),
                        "size": f"{0.085 * l_ratio:.6g}",
                        "contype": "2" if is_left else "4",
                        "conaffinity": "5" if is_left else "3",
                    },
                )
            elif lname in ("rx78_Null_036_link", "rx78_Null_086_link"):
                is_left = lname == "rx78_Null_036_link"
                ET.SubElement(
                    body_el,
                    "geom",
                    {
                        "class": "collision",
                        "name": "l_thigh_col" if is_left else "r_thigh_col",
                        "type": "capsule",
                        "fromto": fmt_vec(np.array([0.0, 0.0, -0.04, 0.0, 0.0, -0.24]) * l_ratio),
                        "size": f"{0.072 * l_ratio:.6g}",
                        "contype": "66" if is_left else "68",
                        "conaffinity": "5" if is_left else "3",
                    },
                )
            elif lname == "rx78_Null_083_link":
                ET.SubElement(
                    body_el,
                    "geom",
                    {
                        "class": "collision",
                        "name": "pelvis_col",
                        "type": "sphere",
                        "pos": fmt_vec(np.array([0.0, -0.013, -0.05]) * l_ratio),
                        "size": f"{0.14 * l_ratio:.6g}",
                        "contype": "8",
                        "conaffinity": "1",
                    },
                )
            elif lname == "rx78_Null_018_link":
                ET.SubElement(
                    body_el,
                    "geom",
                    {
                        "class": "collision",
                        "name": "torso_col",
                        "type": "sphere",
                        "pos": fmt_vec(np.array([0.0, -0.01, 0.271]) * l_ratio),
                        "size": f"{0.16 * l_ratio:.6g}",
                        "contype": "8",
                        "conaffinity": "1",
                    },
                )
                ET.SubElement(
                    body_el,
                    "geom",
                    {
                        "class": "collision",
                        "name": "head_col",
                        "type": "sphere",
                        "pos": fmt_vec(np.array([0.0, 0.023, 0.493]) * l_ratio),
                        "size": f"{0.105 * l_ratio:.6g}",
                        "contype": "8",
                        "conaffinity": "1",
                    },
                )
            else:
                arm_caps = {
                    "rx78_Null_066_link": ("l_forearm_col", [-0.01, 0.0, -0.05, -0.02, 0.0, -0.32], 0.058, "16", "105"),
                    "rx78_Null_053_link": ("r_forearm_col", [0.01, 0.0, -0.05, 0.02, 0.0, -0.32], 0.058, "32", "89"),
                }
                if full_dof:
                    arm_caps["rx78_Null_002_link"] = ("l_upper_arm_col", [0.024, 0.0, 0.085, 0.0, 0.0, -0.134], 0.060, "16", "41")
                    arm_caps["rx78_Null_051_link"] = ("r_upper_arm_col", [-0.024, 0.0, 0.085, 0.0, 0.0, -0.134], 0.060, "32", "25")
                else:
                    arm_caps["rx78_Null_004_link"] = ("l_upper_arm_col", [0.11, 0.0, 0.03, 0.125, 0.0, -0.19], 0.060, "16", "41")
                    arm_caps["rx78_Null_049_link"] = ("r_upper_arm_col", [-0.11, 0.0, 0.03, -0.125, 0.0, -0.19], 0.060, "32", "25")
                if lname in arm_caps:
                    cap_name, cap_ft, cap_r, cap_ct, cap_ca = arm_caps[lname]
                    ET.SubElement(
                        body_el,
                        "geom",
                        {
                            "class": "collision",
                            "name": cap_name,
                            "type": "capsule",
                            "fromto": fmt_vec(np.array(cap_ft) * l_ratio),
                            "size": f"{cap_r * l_ratio:.6g}",
                            "contype": cap_ct,
                            "conaffinity": cap_ca,
                        },
                    )

            return inertial_el

        def emit_rl_subtree(
            parent_body: ET.Element,
            parent_link: str,
            prefix_tf: Optional[np.ndarray] = None,
            anchor_inertials: Optional[List[Tuple[float, np.ndarray, np.ndarray, np.ndarray]]] = None,
        ) -> None:
            for jname, child in ordered_children(parent_link):
                # Heels are re-parented rigidly under their corresponding foot link in fixed-17-act mode
                if not full_dof and child in heel_to_foot:
                    continue

                jel = joints[jname]
                jtype = jel.attrib["type"]
                T_rel = origin_to_tf(jel.find("origin"))
                if prefix_tf is not None:
                    T_rel = prefix_tf @ T_rel

                if child in SOLE_SITE_NAMES:
                    ET.SubElement(
                        parent_body,
                        "site",
                        {
                            "name": SOLE_SITE_NAMES[child],
                            "pos": fmt_vec(T_rel[:3, 3] * length_scale),
                            "size": f"{0.008 * l_ratio:.4g}",
                            "rgba": "1 0.2 0.2 0.8",
                        },
                    )
                    continue

                c_el = links[child]
                has_content = (
                    c_el.find("inertial") is not None
                    or c_el.find("visual") is not None
                    or len(children_map[child]) > 0
                )
                if not has_content:
                    continue

                if jtype == "fixed" and c_el.find("inertial") is None and c_el.find("visual") is None:
                    emit_rl_subtree(parent_body, child, T_rel, anchor_inertials)
                    continue

                is_rl_active = jtype == "revolute" and jname in rl_joint_set
                emit_joint = is_rl_active or (full_dof and jtype == "revolute")
                if not full_dof and jtype == "revolute" and not is_rl_active:
                    q_weld = welded_angles[jname]
                    axis = parse_vec(jel.find("axis").attrib.get("xyz"), (1.0, 0.0, 0.0))
                    T_rel = T_rel.copy()
                    T_rel[:3, :3] = T_rel[:3, :3] @ axis_angle_to_mat(axis, q_weld)

                if fuse_welded and not emit_joint:
                    assert anchor_inertials is not None
                    anchor_inertials.append(extract_link_inertial(child, T_rel))
                    emit_rl_subtree(parent_body, child, prefix_tf=T_rel, anchor_inertials=anchor_inertials)
                    continue

                child_body = ET.SubElement(
                    parent_body,
                    "body",
                    {
                        "name": child,
                        "pos": fmt_vec(T_rel[:3, 3] * length_scale),
                        "quat": fmt_vec(mat_to_quat(T_rel[:3, :3])),
                    },
                )
                child_inertials: Optional[List[Tuple[float, np.ndarray, np.ndarray, np.ndarray]]] = None
                child_inertial_el: Optional[ET.Element] = None
                if fuse_welded:
                    child_inertials = [extract_link_inertial(child, np.eye(4))]
                    child_inertial_el = add_rl_link_content(child_body, child, defer_inertial=True)
                else:
                    add_rl_link_content(child_body, child, defer_inertial=False)

                if child == "rx78_Null_016_link":
                    ET.SubElement(
                        child_body,
                        "site",
                        {"name": "torso_imu", "pos": f"0 0 {0.7 * length_scale:.6g}", "size": f"{0.015 * l_ratio:.4g}"},
                    )

                if emit_joint:
                    axis = parse_vec(jel.find("axis").attrib.get("xyz"), (1.0, 0.0, 0.0))
                    lim = jel.find("limit")
                    lo = float(lim.attrib["lower"])
                    hi = float(lim.attrib["upper"])
                    mim = jel.find("mimic")
                    is_mimic = mim is not None
                    if is_rl_active:
                        arm, dmp, _, _ = rl_joint_pd(jname)
                        rl_joint_order.append(jname)
                    else:
                        arm, dmp, _, _ = joint_params(jname, is_mimic, target_mass, target_height)
                    ET.SubElement(
                        child_body,
                        "joint",
                        {
                            "name": jname,
                            "type": "hinge",
                            "axis": fmt_vec(axis),
                            "limited": "true",
                            "range": f"{lo:.6g} {hi:.6g}",
                            "armature": f"{arm:.6g}",
                            "damping": f"{dmp:.6g}",
                        },
                    )
                    all_joint_order.append(jname)
                    if is_mimic:
                        master = mim.attrib["joint"]
                        mult = float(mim.attrib.get("multiplier", "1.0"))
                        offset = float(mim.attrib.get("offset", "0.0"))
                        mimic_specs.append((jname, master, mult, offset))
                    else:
                        actuated_specs.append((jname, lo, hi, is_rl_active))

                emit_rl_subtree(child_body, child, anchor_inertials=child_inertials)

                # Attach re-parented heel rigidly inside its foot body when not full_dof
                if not full_dof:
                    for heel_link, (foot_link, _, _) in heel_to_foot.items():
                        if child == foot_link:
                            T_hf = heel_rel_tfs[heel_link]
                            if fuse_welded:
                                assert child_inertials is not None
                                child_inertials.append(extract_link_inertial(heel_link, T_hf))
                            else:
                                heel_body = ET.SubElement(
                                    child_body,
                                    "body",
                                    {
                                        "name": heel_link,
                                        "pos": fmt_vec(T_hf[:3, 3] * length_scale),
                                        "quat": fmt_vec(mat_to_quat(T_hf[:3, :3])),
                                    },
                                )
                                add_rl_link_content(heel_body, heel_link, defer_inertial=False)

                if fuse_welded:
                    assert child_inertial_el is not None and child_inertials is not None
                    set_inertial_attrs(child_inertial_el, combine_inertials(child_inertials))

        if fuse_welded:
            pelvis_inertials = [extract_link_inertial("rx78_Null_083_link", np.eye(4))]
            pelvis_inertial_el = add_rl_link_content(pelvis_body, "rx78_Null_083_link", defer_inertial=True)
            emit_rl_subtree(pelvis_body, "rx78_Null_083_link", anchor_inertials=pelvis_inertials)
            assert pelvis_inertial_el is not None
            set_inertial_attrs(pelvis_inertial_el, combine_inertials(pelvis_inertials))
        else:
            add_rl_link_content(pelvis_body, "rx78_Null_083_link", defer_inertial=False)
            emit_rl_subtree(pelvis_body, "rx78_Null_083_link")

        # Attach upper body (torso_waist_y) after legs so joint_order matches RL_JOINT_NAMES
        T_waist_from_pelvis = np.linalg.inv(world_tfs["rx78_Null_083_link"]) @ world_tfs["rx78_Null_018_link"]
        waist_jel = joints["torso_waist_y"]
        waist_body = ET.SubElement(
            pelvis_body,
            "body",
            {
                "name": "rx78_Null_018_link",
                "pos": fmt_vec(T_waist_from_pelvis[:3, 3] * length_scale),
                "quat": fmt_vec(mat_to_quat(T_waist_from_pelvis[:3, :3])),
            },
        )
        waist_inertials: Optional[List[Tuple[float, np.ndarray, np.ndarray, np.ndarray]]] = None
        waist_inertial_el: Optional[ET.Element] = None
        if fuse_welded:
            waist_inertials = [extract_link_inertial("rx78_Null_018_link", np.eye(4))]
            waist_inertial_el = add_rl_link_content(waist_body, "rx78_Null_018_link", defer_inertial=True)
        else:
            add_rl_link_content(waist_body, "rx78_Null_018_link", defer_inertial=False)
        w_lim = waist_jel.find("limit")
        w_lo, w_hi = float(w_lim.attrib["lower"]), float(w_lim.attrib["upper"])
        w_arm, w_dmp, _, _ = rl_joint_pd("torso_waist_y")
        ET.SubElement(
            waist_body,
            "joint",
            {
                "name": "torso_waist_y",
                "type": "hinge",
                "axis": fmt_vec(parse_vec(waist_jel.find("axis").attrib.get("xyz"), (0.0, 0.0, 1.0))),
                "limited": "true",
                "range": f"{w_lo:.6g} {w_hi:.6g}",
                "armature": f"{w_arm:.6g}",
                "damping": f"{w_dmp:.6g}",
            },
        )
        rl_joint_order.append("torso_waist_y")
        all_joint_order.append("torso_waist_y")
        actuated_specs.append(("torso_waist_y", w_lo, w_hi, True))
        emit_rl_subtree(waist_body, "rx78_Null_018_link", anchor_inertials=waist_inertials)
        if fuse_welded:
            assert waist_inertial_el is not None and waist_inertials is not None
            set_inertial_attrs(waist_inertial_el, combine_inertials(waist_inertials))

        assert rl_joint_order == list(RL_JOINT_NAMES), f"RL joint order mismatch:\n{rl_joint_order}\nvs\n{list(RL_JOINT_NAMES)}"

        if full_dof and mimic_specs:
            eq_el = ET.SubElement(mj, "equality")
            for mimic_j, master_j, mult, offset in mimic_specs:
                ET.SubElement(
                    eq_el,
                    "joint",
                    {
                        "joint1": mimic_j,
                        "joint2": master_j,
                        "polycoef": f"{offset:.6g} {mult:.6g} 0 0 0",
                        "solref": "0.005 1",
                        "solimp": "0.95 0.99 0.001",
                    },
                )

        act_el = ET.SubElement(mj, "actuator")
        for jn, lo, hi, is_rl in actuated_specs:
            if is_rl:
                _, _, kp, frange = rl_joint_pd(jn)
            else:
                _, _, kp, frange = joint_params(jn, False, target_mass, target_height)
            ET.SubElement(
                act_el,
                "position",
                {
                    "name": jn,
                    "joint": jn,
                    "kp": f"{kp:.6g}",
                    "ctrlrange": f"{lo:.6g} {hi:.6g}",
                    "ctrllimited": "true",
                    "forcerange": f"{-frange:.6g} {frange:.6g}",
                    "forcelimited": "true",
                },
            )

        mimic_map_rl = {mj_name: (master, mult, off) for mj_name, master, mult, off in mimic_specs}
        base_angles: Dict[str, float] = {}
        for jn in all_joint_order:
            if jn in q_default_map:
                base_angles[jn] = q_default_map[jn]
            elif jn not in mimic_map_rl:
                base_angles[jn] = float(welded_angles.get(jn, 0.0))
        q_joints_home = [
            mimic_map_rl[jn][2] + mimic_map_rl[jn][1] * base_angles[mimic_map_rl[jn][0]]
            if jn in mimic_map_rl
            else base_angles[jn]
            for jn in all_joint_order
        ]
        ctrl_home = [base_angles[jn] for jn, _, _, _ in actuated_specs]

        qpos_home = list(p_pos) + list(pelvis_quat) + q_joints_home
        kf_el = ET.SubElement(mj, "keyframe")
        ET.SubElement(
            kf_el,
            "key",
            {
                "name": "home",
                "qpos": " ".join(f"{x:.6g}" for x in qpos_home),
                "ctrl": " ".join(f"{x:.6g}" for x in ctrl_home),
            },
        )
        out_path.write_text(prettify(mj), encoding="utf-8")
        return rl_joint_order

    # Pass 1: build train XML, measure exact foot sole bottom at Q_DEFAULT via MuJoCo FK, then emit final pair
    build_single_rl_xml(RL_TRAIN_XML_PATH, include_visuals=False)
    m_tmp = mujoco.MjModel.from_xml_path(str(RL_TRAIN_XML_PATH))
    d_tmp = mujoco.MjData(m_tmp)
    home_id = mujoco.mj_name2id(m_tmp, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(m_tmp, d_tmp, home_id)
    mujoco.mj_forward(m_tmp, d_tmp)

    min_foot_z = float("inf")
    for gname in ("rx78_Null_041_link_col", "rx78_Null_091_link_col"):
        gid = mujoco.mj_name2id(m_tmp, mujoco.mjtObj.mjOBJ_GEOM, gname)
        gpos = d_tmp.geom_xpos[gid]
        gmat = d_tmp.geom_xmat[gid].reshape(3, 3)
        gsize = m_tmp.geom_size[gid]
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    corner = gpos + gmat @ np.array([sx * gsize[0], sy * gsize[1], sz * gsize[2]])
                    min_foot_z = min(min_foot_z, float(corner[2]))

    home_pelvis_z = float(pelvis_pos[2] - min_foot_z)
    build_single_rl_xml(RL_TRAIN_XML_PATH, include_visuals=False, pelvis_z_override=home_pelvis_z)
    build_single_rl_xml(RL_EVAL_XML_PATH, include_visuals=True, pelvis_z_override=home_pelvis_z)
    build_single_rl_xml(RL_FULL_EVAL_XML_PATH, include_visuals=True, pelvis_z_override=home_pelvis_z, full_dof=True)
    write_scene_xml(
        RL_EVAL_SCENE_PATH,
        include_file=RL_EVAL_XML_PATH.name,
        target_height=target_height,
        length_scale=length_scale,
        floor_contype="1",
        floor_conaffinity="0",
    )
    write_scene_xml(
        RL_FULL_EVAL_SCENE_PATH,
        include_file=RL_FULL_EVAL_XML_PATH.name,
        target_height=target_height,
        length_scale=length_scale,
        floor_contype="1",
        floor_conaffinity="0",
    )
    print(f"RL home pelvis Z at Q_DEFAULT: {home_pelvis_z:.4f} m (min_foot_z adjusted by {-min_foot_z:+.4f} m)")
    print(f"Wrote {RL_TRAIN_XML_PATH}, {RL_EVAL_XML_PATH}, {RL_EVAL_SCENE_PATH}, {RL_FULL_EVAL_XML_PATH}, and {RL_FULL_EVAL_SCENE_PATH}")


def build(target_height: float = 1.80, target_mass: float = 70.0, rl_only: bool = False) -> None:
    ASSETS_VIS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    urdf_root = ET.parse(URDF_PATH).getroot()
    links = {el.attrib["name"]: el for el in urdf_root.findall("link")}
    joints = {el.attrib["name"]: el for el in urdf_root.findall("joint")}
    children_map: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for jname, jel in joints.items():
        parent = jel.find("parent").attrib["link"]
        child = jel.find("child").attrib["link"]
        children_map[parent].append((jname, child))

    # 1. Convert all referenced DAE meshes (plus upstream-dropped extra visuals) to per-material OBJ files
    dae_cache: Dict[str, Tuple[List[Tuple[str, str]], np.ndarray, np.ndarray]] = {}
    all_mesh_assets: List[Tuple[str, str]] = []
    seen_mesh_ids = set()

    def ensure_dae_cached(fname: str) -> None:
        if fname in dae_cache:
            return
        submeshes, bb_min, bb_max = split_dae_to_objs(MESH_SRC_DIR / fname, ASSETS_VIS_DIR)
        dae_cache[fname] = (submeshes, bb_min, bb_max)
        for mid, _ in submeshes:
            if mid not in seen_mesh_ids:
                seen_mesh_ids.add(mid)
                stem_name = f"{Path(fname).stem}__{mid.split('__', 1)[1]}.obj"
                all_mesh_assets.append((mid, stem_name))

    for lel in links.values():
        vis = lel.find("visual")
        if vis is None:
            continue
        mesh_el = vis.find("geometry/mesh")
        if mesh_el is None:
            continue
        ensure_dae_cached(mesh_el.attrib["filename"].split("/")[-1])

    for extra_list in EXTRA_VISUAL_MESHES.values():
        for fname in extra_list:
            ensure_dae_cached(fname)

    # 2. Compute world poses at q=0 to find exact foot bottom Z for flush floor placement
    world_tfs: Dict[str, np.ndarray] = {}

    def compute_fk(lname: str, T_world: np.ndarray) -> None:
        world_tfs[lname] = T_world
        for jname, child in children_map[lname]:
            T_rel = origin_to_tf(joints[jname].find("origin"))
            compute_fk(child, T_world @ T_rel)

    compute_fk("base_link", np.eye(4, dtype=np.float64))

    foot_bottom_z = float("inf")
    head_top_z = float("-inf")
    g_min = np.full(3, float("inf"))
    g_max = np.full(3, float("-inf"))

    for ln, lel in links.items():
        T_ln = world_tfs.get(ln)
        if T_ln is None:
            continue
        files: List[str] = []
        vis = lel.find("visual/geometry/mesh")
        if vis is not None:
            files.append(vis.attrib["filename"].split("/")[-1])
        files.extend(EXTRA_VISUAL_MESHES.get(ln, ()))
        for fname in files:
            _, bb_min, bb_max = dae_cache[fname]
            for x in (bb_min[0], bb_max[0]):
                for y in (bb_min[1], bb_max[1]):
                    for z in (bb_min[2], bb_max[2]):
                        wp = (T_ln @ np.array([x, y, z, 1.0]))[:3]
                        g_min = np.minimum(g_min, wp)
                        g_max = np.maximum(g_max, wp)
                        if ln in FOOT_LINKS:
                            foot_bottom_z = min(foot_bottom_z, float(wp[2]))
                        if ln == "rx78_Null_014_link":
                            head_top_z = max(head_top_z, float(wp[2]))

    urdf_height = head_top_z - foot_bottom_z
    urdf_total_mass = sum(
        float(lel.find("inertial/mass").attrib["value"])
        for lel in links.values()
        if lel.find("inertial") is not None
    )
    length_scale = target_height / urdf_height
    mass_scale = target_mass / urdf_total_mass
    inertia_scale = mass_scale * (length_scale ** 2)
    l_ratio = target_height / 1.80

    # Pelvis initial world pose: same orientation as URDF rx78_Null_083_link, shifted & scaled so feet touch z=0
    T_pelvis = world_tfs["rx78_Null_083_link"].copy()
    T_pelvis[2, 3] -= foot_bottom_z
    pelvis_pos = T_pelvis[:3, 3] * length_scale
    pelvis_quat = mat_to_quat(T_pelvis[:3, :3])

    # 3. Build MJCF XML tree
    mj = ET.Element("mujoco", {"model": "gundam_rx78"})
    ET.SubElement(mj, "compiler", {"angle": "radian", "meshdir": "../assets/meshes/visual", "autolimits": "true"})
    ET.SubElement(
        mj,
        "option",
        {"timestep": "0.002", "integrator": "implicitfast", "gravity": "0 0 -9.81", "iterations": "80"},
    )
    ET.SubElement(mj, "size", {"njmax": "1000", "nconmax": "400"})

    # Defaults
    default_el = ET.SubElement(mj, "default")
    d_vis = ET.SubElement(default_el, "default", {"class": "visual"})
    ET.SubElement(d_vis, "geom", {"type": "mesh", "contype": "0", "conaffinity": "0", "group": "1"})
    d_col = ET.SubElement(default_el, "default", {"class": "collision"})
    ET.SubElement(
        d_col,
        "geom",
        {
            "group": "3",
            "contype": "1",
            "conaffinity": "2",
            "condim": "3",
            "friction": "1.0 0.005 0.0001",
            "solref": "0.02 1",
            "solimp": "0.9 0.95 0.001",
            "rgba": "0.2 0.8 0.2 0.3",
        },
    )

    # Assets
    asset_el = ET.SubElement(mj, "asset")
    for mat_name, props in sorted(MATERIAL_SPECS.items()):
        attrs = {"name": mat_name}
        attrs.update(props)
        ET.SubElement(asset_el, "material", attrs)
    scale_str = fmt_vec(np.array([length_scale, length_scale, length_scale]))
    for mid, obj_file in sorted(all_mesh_assets):
        ET.SubElement(asset_el, "mesh", {"name": mid, "file": obj_file, "scale": scale_str, "inertia": "shell"})

    worldbody = ET.SubElement(mj, "worldbody")
    pelvis_body = ET.SubElement(
        worldbody,
        "body",
        {"name": "pelvis", "pos": fmt_vec(pelvis_pos), "quat": fmt_vec(pelvis_quat)},
    )
    ET.SubElement(pelvis_body, "freejoint", {"name": "root"})

    mimic_specs: List[Tuple[str, str, float, float]] = []
    actuated_joints: List[Tuple[str, float, float]] = []
    joint_order: List[str] = []

    def add_link_content(body_el: ET.Element, lname: str) -> None:
        lel = links[lname]
        in_el = lel.find("inertial")
        if in_el is not None:
            mval = float(in_el.find("mass").attrib["value"]) * mass_scale
            T_in = origin_to_tf(in_el.find("origin"))
            inert = in_el.find("inertia").attrib
            ixx = max(float(inert["ixx"]) * inertia_scale, 1e-6)
            iyy = max(float(inert["iyy"]) * inertia_scale, 1e-6)
            izz = max(float(inert["izz"]) * inertia_scale, 1e-6)
            ET.SubElement(
                body_el,
                "inertial",
                {
                    "pos": fmt_vec(T_in[:3, 3] * length_scale),
                    "quat": fmt_vec(mat_to_quat(T_in[:3, :3])),
                    "mass": f"{mval:.6g}",
                    "diaginertia": f"{ixx:.6g} {iyy:.6g} {izz:.6g}",
                },
            )
        else:
            # Dummy minimal inertial if a non-skipped body lacks one
            ET.SubElement(body_el, "inertial", {"pos": "0 0 0", "mass": "0.05", "diaginertia": "1e-4 1e-4 1e-4"})

        vis = lel.find("visual/geometry/mesh")
        visual_files: List[str] = []
        primary_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if vis is not None:
            fname = vis.attrib["filename"].split("/")[-1]
            visual_files.append(fname)
            _, bb_min, bb_max = dae_cache[fname]
            primary_bounds = (bb_min, bb_max)
        visual_files.extend(EXTRA_VISUAL_MESHES.get(lname, ()))

        for fname in visual_files:
            submeshes, _, _ = dae_cache[fname]
            for mid, mat_name in submeshes:
                ET.SubElement(
                    body_el,
                    "geom",
                    {"class": "visual", "mesh": mid, "material": mat_name},
                )

        if primary_bounds is not None and lname in STRUCTURAL_COLLISION_LINKS:
            bb_min, bb_max = primary_bounds
            center = 0.5 * (bb_min + bb_max) * length_scale
            half = 0.5 * (bb_max - bb_min) * length_scale
            if lname not in FOOT_LINKS:
                # Slightly inset non-foot boxes to avoid exaggerated edge catches
                half = half * 0.9
            half = np.maximum(half, 0.002)
            ET.SubElement(
                body_el,
                "geom",
                {
                    "class": "collision",
                    "name": f"{lname}_col",
                    "type": "box",
                    "pos": fmt_vec(center),
                    "size": fmt_vec(half),
                },
            )

    def emit_subtree(parent_body: ET.Element, parent_link: str, prefix_tf: Optional[np.ndarray] = None) -> None:
        for jname, child in children_map[parent_link]:
            jel = joints[jname]
            jtype = jel.attrib["type"]
            T_rel = origin_to_tf(jel.find("origin"))
            if prefix_tf is not None:
                T_rel = prefix_tf @ T_rel

            # Sole frame markers become sites on the parent foot body
            if child in SOLE_SITE_NAMES:
                ET.SubElement(
                    parent_body,
                    "site",
                    {
                        "name": SOLE_SITE_NAMES[child],
                        "pos": fmt_vec(T_rel[:3, 3] * length_scale),
                        "size": f"{0.008 * l_ratio:.4g}",
                        "rgba": "1 0.2 0.2 0.8",
                    },
                )
                continue

            # Skip empty terminal fixed links (e.g. rx78_Null_065_link, rx78_Null_082_link)
            c_el = links[child]
            has_content = (
                c_el.find("inertial") is not None
                or c_el.find("visual") is not None
                or len(children_map[child]) > 0
            )
            if not has_content:
                continue

            # Flatten massless fixed pass-through links (e.g. beam saber mount chains)
            if jtype == "fixed" and c_el.find("inertial") is None and c_el.find("visual") is None:
                emit_subtree(parent_body, child, T_rel)
                continue

            child_body = ET.SubElement(
                parent_body,
                "body",
                {
                    "name": child,
                    "pos": fmt_vec(T_rel[:3, 3] * length_scale),
                    "quat": fmt_vec(mat_to_quat(T_rel[:3, :3])),
                },
            )
            add_link_content(child_body, child)

            if child == "rx78_Null_016_link":
                ET.SubElement(
                    child_body,
                    "site",
                    {"name": "torso_imu", "pos": f"0 0 {0.7 * length_scale:.6g}", "size": f"{0.015 * l_ratio:.4g}"},
                )

            if jtype == "revolute":
                axis = parse_vec(jel.find("axis").attrib.get("xyz"), (1.0, 0.0, 0.0))
                lim = jel.find("limit")
                lo = float(lim.attrib["lower"])
                hi = float(lim.attrib["upper"])
                mim = jel.find("mimic")
                is_mimic = mim is not None
                armature, damping, _, _ = joint_params(jname, is_mimic, target_mass, target_height)

                ET.SubElement(
                    child_body,
                    "joint",
                    {
                        "name": jname,
                        "type": "hinge",
                        "axis": fmt_vec(axis),
                        "limited": "true",
                        "range": f"{lo:.6g} {hi:.6g}",
                        "armature": f"{armature:.6g}",
                        "damping": f"{damping:.6g}",
                    },
                )
                joint_order.append(jname)
                if is_mimic:
                    master = mim.attrib["joint"]
                    mult = float(mim.attrib.get("multiplier", "1.0"))
                    offset = float(mim.attrib.get("offset", "0.0"))
                    mimic_specs.append((jname, master, mult, offset))
                else:
                    actuated_joints.append((jname, lo, hi))

            emit_subtree(child_body, child)

    # Populate pelvis content and its leg/skirt children
    add_link_content(pelvis_body, "rx78_Null_083_link")
    emit_subtree(pelvis_body, "rx78_Null_083_link")

    # Attach upper body (torso_waist_y) directly to pelvis using T_083^{-1} * T_base_to_waist
    T_waist_from_pelvis = np.linalg.inv(world_tfs["rx78_Null_083_link"]) @ world_tfs["rx78_Null_018_link"]
    waist_jel = joints["torso_waist_y"]
    waist_body = ET.SubElement(
        pelvis_body,
        "body",
        {
            "name": "rx78_Null_018_link",
            "pos": fmt_vec(T_waist_from_pelvis[:3, 3] * length_scale),
            "quat": fmt_vec(mat_to_quat(T_waist_from_pelvis[:3, :3])),
        },
    )
    add_link_content(waist_body, "rx78_Null_018_link")
    w_lim = waist_jel.find("limit")
    w_lo, w_hi = float(w_lim.attrib["lower"]), float(w_lim.attrib["upper"])
    w_arm, w_dmp, _, _ = joint_params("torso_waist_y", False, target_mass, target_height)
    ET.SubElement(
        waist_body,
        "joint",
        {
            "name": "torso_waist_y",
            "type": "hinge",
            "axis": fmt_vec(parse_vec(waist_jel.find("axis").attrib.get("xyz"), (0.0, 0.0, 1.0))),
            "limited": "true",
            "range": f"{w_lo:.6g} {w_hi:.6g}",
            "armature": f"{w_arm:.6g}",
            "damping": f"{w_dmp:.6g}",
        },
    )
    joint_order.append("torso_waist_y")
    actuated_joints.append(("torso_waist_y", w_lo, w_hi))
    emit_subtree(waist_body, "rx78_Null_018_link")

    # Mimic constraints
    eq_el = ET.SubElement(mj, "equality")
    for mimic_j, master_j, mult, offset in mimic_specs:
        ET.SubElement(
            eq_el,
            "joint",
            {
                "joint1": mimic_j,
                "joint2": master_j,
                "polycoef": f"{offset:.6g} {mult:.6g} 0 0 0",
                "solref": "0.005 1",
                "solimp": "0.95 0.99 0.001",
            },
        )

    # Actuators for all 39 independent joints
    act_el = ET.SubElement(mj, "actuator")
    for jname, lo, hi in actuated_joints:
        _, _, kp, frange = joint_params(jname, False, target_mass, target_height)
        ET.SubElement(
            act_el,
            "position",
            {
                "name": jname,
                "joint": jname,
                "kp": f"{kp:.6g}",
                "ctrlrange": f"{lo:.6g} {hi:.6g}",
                "ctrllimited": "true",
                "forcerange": f"{-frange:.6g} {frange:.6g}",
                "forcelimited": "true",
            },
        )

    # Sensors
    sens_el = ET.SubElement(mj, "sensor")
    ET.SubElement(sens_el, "framequat", {"name": "torso_quat", "objtype": "site", "objname": "torso_imu"})
    ET.SubElement(sens_el, "gyro", {"name": "torso_gyro", "site": "torso_imu"})
    ET.SubElement(sens_el, "accelerometer", {"name": "torso_acc", "site": "torso_imu"})

    # Standing keyframe (compute mimic angles cleanly so equality constraints start satisfied)
    mimic_map = {m: (master, mult, off) for m, master, mult, off in mimic_specs}
    qpos_joints = []
    for jn in joint_order:
        if jn in mimic_map:
            _, mult, off = mimic_map[jn]
            qpos_joints.append(off + mult * 0.0)
        else:
            qpos_joints.append(0.0)

    qpos_vals = list(pelvis_pos) + list(pelvis_quat) + qpos_joints
    ctrl_vals = [0.0] * len(actuated_joints)
    kf_el = ET.SubElement(mj, "keyframe")
    ET.SubElement(
        kf_el,
        "key",
        {
            "name": "stand",
            "qpos": " ".join(f"{x:.6g}" for x in qpos_vals),
            "ctrl": " ".join(f"{x:.6g}" for x in ctrl_vals),
        },
    )

    if not rl_only:
        ROBOT_XML_PATH.write_text(prettify(mj), encoding="utf-8")
        write_scene_xml(
            SCENE_XML_PATH,
            include_file=ROBOT_XML_PATH.name,
            target_height=target_height,
            length_scale=length_scale,
        )

    build_rl_models(
        links=links,
        joints=joints,
        children_map=children_map,
        world_tfs=world_tfs,
        dae_cache=dae_cache,
        all_mesh_assets=all_mesh_assets,
        pelvis_pos=pelvis_pos,
        pelvis_quat=pelvis_quat,
        target_height=target_height,
        target_mass=target_mass,
        length_scale=length_scale,
        mass_scale=mass_scale,
        inertia_scale=inertia_scale,
    )

    # Summary of original vs scaled physical properties
    orig_dims = g_max - g_min
    eff_density = 122.0 * mass_scale / (length_scale ** 3)
    print(f"Exported {len(all_mesh_assets)} per-material OBJ submeshes to {ASSETS_VIS_DIR}")
    print(
        f"1:1 URDF -> height(head)={urdf_height:.4f} m, overall={orig_dims[2]:.4f} m, "
        f"width={orig_dims[1]:.4f} m, depth={orig_dims[0]:.4f} m, mass={urdf_total_mass:.2f} kg (rho=122 kg/m^3)"
    )
    print(
        f"Scaled   -> length_scale={length_scale:.6f}, mass_scale={mass_scale:.6f}, "
        f"inertia_scale={inertia_scale:.6e}, eff_rho={eff_density:.1f} kg/m^3"
    )
    print(
        f"Human    -> height(head)={target_height:.3f} m, overall={orig_dims[2]*length_scale:.3f} m, "
        f"width={orig_dims[1]*length_scale:.3f} m, depth={orig_dims[0]*length_scale:.3f} m, "
        f"mass={target_mass:.2f} kg, pelvis_z={pelvis_pos[2]:.4f} m"
    )
    if not rl_only:
        print(f"Open-loop joints: {len(joint_order)} total ({len(actuated_joints)} actuated, {len(mimic_specs)} mimic)")
        print(f"Wrote {ROBOT_XML_PATH} and {SCENE_XML_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build scaled RX-78 Gundam MuJoCo MJCF models.")
    parser.add_argument("--target-height", type=float, default=1.80, help="Target foot-to-head height in meters.")
    parser.add_argument("--target-mass", type=float, default=70.0, help="Target total robot mass in kg.")
    parser.add_argument("--rl-only", action="store_true", help="Only regenerate the RL train/eval XMLs.")
    args = parser.parse_args()
    build(target_height=args.target_height, target_mass=args.target_mass, rl_only=args.rl_only)
