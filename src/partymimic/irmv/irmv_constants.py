"""IRMV asset adapter; run tools/irmv/prepare_training.py with real parameters first.

Use --wm_mirror 0 until full physical symmetry is validated. The default G1 mirror
sign heuristic is unsuitable for these joint names/axes. Initially use
--interface joint --obs_err none for initial verification. The neck is fixed at
zero in the training assets; the torso supplies the rigid head orientation.
"""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from partymimic.motion import load_npz
from partymimic.robot import RobotSpec

REPO = Path(__file__).resolve().parents[3]
ASSET = Path(os.environ.get("IRMV_ASSET_DIR", str(REPO / "assets/irmv_humanoid"))).resolve()
MJCF_PATH = ASSET / "mjcf/irmv_humanoid_train.xml"
RESOLVED = ASSET / "config/resolved_parameters.json"
if not MJCF_PATH.is_file() or not RESOLVED.is_file():
    raise RuntimeError(
        "IRMV hardware parameters are missing. Fill assets/irmv_humanoid/config/robot_parameters.yaml "
        "and run python tools/irmv/prepare_training.py. No motor/limit defaults were invented."
    )
META = json.loads((ASSET / "config/robot_metadata.json").read_text())
CONFIG = json.loads(RESOLVED.read_text())
UPPER_BODY_SOURCE = ASSET / "config/upper_body_reference.json"
if (
    UPPER_BODY_SOURCE.is_file()
    and CONFIG.get("upper_body_source_sha256")
    != hashlib.sha256(UPPER_BODY_SOURCE.read_bytes()).hexdigest()
):
    raise RuntimeError(
        "IRMV upper-body reference changed; rerun python tools/irmv/prepare_training.py"
    )
TRAINING_SOURCE = ASSET / "provenance/irmv_v3.py"
if (
    TRAINING_SOURCE.is_file()
    and CONFIG.get("training_source_sha256")
    != hashlib.sha256(TRAINING_SOURCE.read_bytes()).hexdigest()
):
    raise RuntimeError(
        "IRMV actuator reference changed; rerun python tools/irmv/prepare_training.py"
    )
if (
    CONFIG.get("source_sha256")
    != hashlib.sha256((ASSET / "provenance/original.urdf").read_bytes()).hexdigest()
):
    raise RuntimeError(
        "IRMV source URDF changed; rerun python tools/irmv/prepare_training.py"
    )
if (
    CONFIG.get("parameter_sha256")
    != hashlib.sha256((ASSET / "config/robot_parameters.yaml").read_bytes()).hexdigest()
):
    raise RuntimeError(
        "IRMV parameters changed; rerun python tools/irmv/prepare_training.py"
    )
PARAMS = CONFIG["parameters"]
ALIGNMENT = ASSET / "config/description_alignment.json"
if ALIGNMENT.is_file() and CONFIG.get("description_alignment_sha256") != hashlib.sha256(ALIGNMENT.read_bytes()).hexdigest():
    raise RuntimeError("IRMV description alignment changed; rerun tools/irmv/prepare_training.py")
HAND_REPLACEMENT = ASSET / "config/hand_replacement.json"
if HAND_REPLACEMENT.is_file():
    if CONFIG.get("hand_replacement_sha256") != hashlib.sha256(HAND_REPLACEMENT.read_bytes()).hexdigest():
        raise RuntimeError("IRMV hand replacement changed; rerun tools/irmv/prepare_training.py")
    for source in json.loads(HAND_REPLACEMENT.read_text())["source_files"]:
        if hashlib.sha256((ASSET / source["path"]).read_bytes()).hexdigest() != source["sha256"]:
            raise RuntimeError(f"IRMV hand donor source changed: {source['path']}")
JOINT_NAMES = tuple(CONFIG["joint_names"])
MODEL = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
assert tuple(MODEL.joint(i).name for i in range(1, MODEL.njnt)) == JOINT_NAMES


def get_spec():
    spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    return spec


def get_robot_cfg():
    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(name,),
            stiffness=p["stiffness"],
            damping=p["damping"],
            effort_limit=p["effort"],
            armature=p["armature"],
        )
        for name, p in PARAMS.items()
    )
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, CONFIG["initial_root_height_m"]),
            joint_pos={n: PARAMS[n]["default_pos"] for n in JOINT_NAMES},
            joint_vel={".*": 0.0},
        ),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=actuators, soft_joint_pos_limit_factor=0.9
        ),
    )


def load_motion(path):
    with np.load(path, allow_pickle=False) as clip:
        if (
            "joint_names" not in clip
            or tuple(clip["joint_names"].tolist()) != JOINT_NAMES
        ):
            raise ValueError(
                f"{path}: joint_names must match IRMV metadata exactly; retarget motions to IRMV first"
            )
        q, p, r = clip["joint_pos"], clip["body_pos_w"], clip["body_quat_w"]
        if q.ndim != 2 or q.shape[1] != len(JOINT_NAMES) or len(q) < 2:
            raise ValueError(
                f"{path}: joint_pos must have shape [T>=2,{len(JOINT_NAMES)}]"
            )
        if p.ndim != 3 or p.shape[0] != len(q) or p.shape[1] < 1 or p.shape[2] != 3:
            raise ValueError(
                f"{path}: body_pos_w must have shape [T,B>=1,3], root first"
            )
        if r.shape != (*p.shape[:2], 4) or not np.allclose(
            np.linalg.norm(r, axis=-1), 1, atol=1e-3
        ):
            raise ValueError(
                f"{path}: body_quat_w must be unit wxyz quaternions [T,B,4]"
            )
        fps = np.asarray(clip["fps"])
        if (
            fps.size != 1
            or not np.isfinite(fps).all()
            or float(fps.reshape(-1)[0]) <= 0
        ):
            raise ValueError(f"{path}: fps must be a positive finite scalar")
        if not all(np.isfinite(x).all() for x in (q, p, r)):
            raise ValueError(f"{path}: nonfinite motion values")
    return load_npz(path)


SPEC = RobotSpec(
    name="irmv",
    mjcf_path=str(MJCF_PATH),
    joint_names=JOINT_NAMES,
    tracked_bodies=tuple(CONFIG["tracked_bodies"]),
    default_joint_pos={n: PARAMS[n]["default_pos"] for n in JOINT_NAMES},
    action_scale={
        n: 0.25 * PARAMS[n]["effort"] / PARAMS[n]["stiffness"] for n in JOINT_NAMES
    },
    com_body="torso_link",
    com_range=((0.0, 0.0),) * 3,
    robot_cfg=get_robot_cfg,
    motion_dir=str(REPO / "data/irmv_motions"),
    motion_glob="*.npz",
    load_motion=load_motion,
)
