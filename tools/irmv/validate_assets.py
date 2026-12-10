"""Check portable paths, source dynamics, joint order and independent URDF/MJCF FK."""

from __future__ import annotations

import json
import argparse
import hashlib
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from prepare_training import resolve_parameters
from training_reference import apply_urdf_limits, load_reference
from hand_overlay import load_hand_replacement, replace_inertial

BUNDLE = Path(__file__).resolve().parents[2]
ASSET = BUNDLE / "assets/irmv_humanoid"


def main():
    global ASSET
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, default=ASSET)
    parser.add_argument("--out", type=Path, default=BUNDLE / "reports/validation.json")
    args = parser.parse_args()
    ASSET = args.asset_dir.resolve()
    meta = json.loads((ASSET / "config/robot_metadata.json").read_text())
    root_body = meta["root_body"]
    names = meta["joint_names"]
    original = ET.parse(ASSET / "provenance/original.urdf").getroot()
    assert (
        hashlib.sha256((ASSET / "provenance/original.urdf").read_bytes()).hexdigest()
        == meta["authoritative_urdf_sha256"]
    )
    mapping = meta["source_link_to_body"]
    source_links = {
        mapping[link.get("name")]: link for link in original.findall("link")
    }
    hand_replacement = load_hand_replacement(ASSET)
    if hand_replacement is not None:
        for name, body in hand_replacement["bodies"].items():
            replace_inertial(source_links[name], body)
    main_urdf = ET.parse(ASSET / "urdf/irmv_humanoid.urdf").getroot()
    joints = main_urdf.findall("joint")
    assert [j.get("name") for j in joints] == names
    assert len(names) == len(set(names)) == 27
    assert len(source_links) == 28
    source_joints = {j.get("name"): j for j in original.findall("joint")}
    reference = load_reference(ASSET)
    effective = ET.parse(ASSET / "provenance/original.urdf").getroot()
    apply_urdf_limits(effective, reference)
    effective_joints = {j.get("name"): j for j in effective.findall("joint")}
    config = yaml.safe_load((ASSET / "config/robot_parameters.yaml").read_text())
    for joint in joints:
        source = source_joints[joint.get("name")]
        for tag in ("origin", "axis"):
            assert source.find(tag).attrib == joint.find(tag).attrib
        for tag in ("parent", "child"):
            assert mapping[source.find(tag).get("link")] == joint.find(tag).get("link")
    for urdf_path in sorted((ASSET / "urdf").glob("*.urdf")):
        root = ET.parse(urdf_path).getroot()
        for joint in root.findall("joint"):
            source = effective_joints[joint.get("name")]
            if joint.get("type") == "fixed":
                assert joint.get("name") in config.get("fixed_joints", {})
                assert joint.find("limit") is None and joint.find("axis") is None
                assert joint.find("origin").attrib == source.find("origin").attrib
                continue
            if not urdf_path.stem.endswith("_train"):
                assert joint.get("type") == source.get("type")
                actual, expected = joint.find("limit"), source.find("limit")
                limits = dict(expected.attrib) if expected is not None else {}
                limits.update(
                    {
                        k: str(v)
                        for k, v in reference["joints"]
                        .get(joint.get("name"), {})
                        .items()
                        if k in ("lower", "upper", "effort", "velocity")
                    }
                )
                assert (actual is None) == (not limits)
                if limits:
                    assert actual.attrib == limits
            for tag in ("axis", "origin"):
                assert joint.find(tag).attrib == source.find(tag).attrib
        for mesh in root.findall(".//mesh"):
            filename = mesh.get("filename")
            assert "://" not in filename and not Path(filename).is_absolute()
            resolved = (urdf_path.parent / filename).resolve()
            assert resolved.is_relative_to(ASSET.resolve()) and resolved.is_file(), (
                filename
            )
        for link in root.findall("link"):
            assert ET.canonicalize(ET.tostring(link.find("inertial"), encoding="unicode"), strip_text=True) == ET.canonicalize(
                ET.tostring(source_links[link.get("name")].find("inertial"), encoding="unicode"), strip_text=True)
    total_mass = 0.0
    for link in main_urdf.findall("link"):
        inertia = link.find("inertial/inertia").attrib

        def get(key):
            return float(inertia[key])

        matrix = np.array(
            [
                [get("ixx"), get("ixy"), get("ixz")],
                [get("ixy"), get("iyy"), get("iyz")],
                [get("ixz"), get("iyz"), get("izz")],
            ]
        )
        eigen = np.linalg.eigvalsh(matrix)
        assert eigen[0] > 0 and eigen[-1] <= eigen[:2].sum() + 1e-10
        mass = float(link.find("inertial/mass").get("value"))
        assert mass > 0
        total_mass += mass
    collision_triangles = 0
    collision_paths = {
        (ASSET / "urdf" / mesh.get("filename")).resolve()
        for mesh in main_urdf.findall("link/collision/geometry/mesh")
    }
    for path in sorted(collision_paths):
        raw = path.read_bytes()
        triangles = struct.unpack_from("<I", raw, 80)[0]
        assert len(raw) == 84 + triangles * 50
        collision_triangles += triangles

    def reference_fk(q, p, quat):
        positions = {root_body: p}
        rotations = {root_body: Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()}
        for joint, angle in zip(joints, q):
            parent, child = [joint.find(k).get("link") for k in ("parent", "child")]
            origin = joint.find("origin")
            xyz = np.fromstring(origin.get("xyz"), sep=" ")
            rpy = np.fromstring(origin.get("rpy"), sep=" ")
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            axis /= np.linalg.norm(axis)
            positions[child] = positions[parent] + rotations[parent] @ xyz
            rotations[child] = (
                rotations[parent]
                @ Rotation.from_euler("xyz", rpy).as_matrix()
                @ Rotation.from_rotvec(axis * angle).as_matrix()
            )
        return positions, rotations

    rng = np.random.default_rng(3011)
    results = {}
    for kind in ("", "_primitive"):
        path = ASSET / f"mjcf/irmv_humanoid{kind}.xml"
        m = mujoco.MjModel.from_xml_path(str(path.resolve()))
        assert (m.nq, m.nv, m.njnt, m.nbody, m.nu) == (34, 33, 28, 29, 0)
        assert [m.joint(i).name for i in range(1, m.njnt)] == names
        for name in names:
            source = effective_joints[name]
            idx = m.joint(name).id
            axis = np.fromstring(source.find("axis").get("xyz"), sep=" ")
            assert np.allclose(m.jnt_axis[idx], axis / np.linalg.norm(axis))
            ref = reference["joints"].get(name, {})
            if "armature" in ref:
                assert np.isclose(m.dof_armature[m.jnt_dofadr[idx]], ref["armature"])
            if source.get("type") == "revolute":
                limit = source.find("limit")
                assert m.jnt_limited[idx]
                assert np.allclose(
                    m.jnt_range[idx], [float(limit.get(k)) for k in ("lower", "upper")]
                )
            else:
                assert not m.jnt_limited[idx]
        assert np.isclose(m.body_mass.sum(), total_mass, atol=1e-8)
        assert all(m.body(n).id > 0 for n in meta["tracked_bodies"])
        d = mujoco.MjData(m)
        max_position, max_rotation = 0.0, 0.0
        for _ in range(16):
            q = rng.uniform(-0.3, 0.3, 27)
            p = rng.uniform(-0.5, 0.5, 3)
            xyzw = Rotation.from_rotvec(rng.uniform(-0.5, 0.5, 3)).as_quat()
            quat = xyzw[[3, 0, 1, 2]]
            d.qpos[:] = np.concatenate([p, quat, q])
            mujoco.mj_forward(m, d)
            positions, rotations = reference_fk(q, p, quat)
            for name in source_links:
                idx = m.body(name).id
                max_position = max(
                    max_position, float(np.max(np.abs(d.xpos[idx] - positions[name])))
                )
                max_rotation = max(
                    max_rotation,
                    float(np.max(np.abs(d.xmat[idx].reshape(3, 3) - rotations[name]))),
                )
                assert np.allclose(
                    m.body_ipos[idx],
                    np.fromstring(
                        source_links[name].find("inertial/origin").get("xyz"), sep=" "
                    ),
                )
        assert max_position < 1e-10 and max_rotation < 1e-10
        # Inspect neutral-pose self contacts with the documented ankle assembly exclusions.
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        contacts = []
        for c in d.contact:
            if c.dist < -1e-5:
                contacts.append(
                    dict(
                        bodies=[m.body(m.geom_bodyid[g]).name for g in c.geom],
                        penetration_m=float(-c.dist),
                    )
                )
        if not kind:
            assert not contacts, (
                "Unexpected neutral-pose self collision in the primary model"
            )
        # Also compile both portable URDF variants with MuJoCo's URDF importer.
        urdf_model = mujoco.MjModel.from_xml_path(
            str((ASSET / f"urdf/irmv_humanoid{kind}.urdf").resolve())
        )
        assert urdf_model.njnt == 27 and np.isclose(
            urdf_model.body_mass.sum(), total_mass
        )
        results[kind or "convex"] = dict(
            nq=m.nq,
            nv=m.nv,
            joints=m.njnt,
            bodies=m.nbody,
            geoms=m.ngeom,
            fk_samples=16,
            max_fk_position_error_m=max_position,
            max_fk_rotation_element_error=max_rotation,
            neutral_self_penetrations=contacts,
            urdf_import="PASS",
        )
    training_path = ASSET / "mjcf/irmv_humanoid_train.xml"
    if training_path.is_file():
        resolved = json.loads((ASSET / "config/resolved_parameters.json").read_text())
        active = resolved["joint_names"]
        tm = mujoco.MjModel.from_xml_path(str(training_path.resolve()))
        td = mujoco.MjData(tm)
        assert (tm.nq, tm.nv, tm.nu) == (len(active) + 7, len(active) + 6, len(active))
        assert np.isclose(tm.body_mass.sum(), total_mass)
        assert [tm.joint(i).name for i in range(1, tm.njnt)] == active
        for name, angle in resolved["fixed_joints"].items():
            assert name not in active and angle == 0
        max_error = 0.0
        for _ in range(16):
            q = rng.uniform(-0.3, 0.3, len(active))
            all_q = np.array(
                [q[active.index(n)] if n in active else 0.0 for n in names]
            )
            p = np.array([0, 0, 0.75])
            quat = np.array([1.0, 0, 0, 0])
            td.qpos[:] = np.concatenate([p, quat, q])
            mujoco.mj_forward(tm, td)
            positions, rotations = reference_fk(all_q, p, quat)
            for name in source_links:
                idx = tm.body(name).id
                max_error = max(
                    max_error,
                    float(np.abs(td.xpos[idx] - positions[name]).max()),
                    float(np.abs(td.xmat[idx].reshape(3, 3) - rotations[name]).max()),
                )
        assert max_error < 1e-10
        assert all(
            tm.body_jntnum[tm.body(name).id] > 0 for name in resolved["tracked_bodies"]
        )
        for i, name in enumerate(active):
            row = resolved["parameters"][name]
            joint = tm.joint(name).id
            dof = tm.jnt_dofadr[joint]
            assert tm.dof_damping[dof] == tm.dof_frictionloss[dof] == 0
            assert np.isclose(tm.dof_armature[dof], row["armature"])
            assert np.isclose(tm.actuator_gainprm[i, 0], row["stiffness"])
            assert np.isclose(tm.actuator_biasprm[i, 2], -row["damping"])
        results["training"] = dict(
            nq=tm.nq,
            nv=tm.nv,
            actuators=tm.nu,
            fixed_joints=resolved["fixed_joints"],
            mass_kg=float(tm.body_mass.sum()),
            max_fk_error=max_error,
            tracked_bodies=resolved["tracked_bodies"],
        )
    _, _, errors = resolve_parameters(ASSET)
    revision_path = ASSET / "config/source_revision.json"
    revision = json.loads(revision_path.read_text()) if revision_path.is_file() else None
    report = dict(
        asset_validation="PASS",
        authoritative_urdf=meta["authoritative_urdf"],
        authoritative_urdf_sha256=meta["authoritative_urdf_sha256"],
        training_source=reference.get("source"),
        training_source_sha256=reference.get("source_sha256"),
        total_mass_kg=total_mass,
        collision_triangles=collision_triangles,
        models=results,
        training_parameters="PENDING" if errors or (revision and revision.get("limits_status") != "confirmed") else "COMPLETE",
        parameter_issues=len(errors),
        mjlab_training="NOT RUN by this CPU asset validator",
        motion_retargeting="NOT RUN by this asset validator",
        source_revision=revision,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
