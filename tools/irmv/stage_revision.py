"""Stage the December CAD revision without changing the active robot or training.

Merge contract confirmed by the user: keep previous axes except the forearms;
rename forearm_roll to forearm_pitch; inherit previous limits except explicit
latest waist/red-marked overrides. A missing limit table leaves a provisional
geometry review, never a retargeting approval or a training-ready model.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "raw_v2_g1hands_mounted_ankle_kd1_s0_20261202"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def renamed(name):
    return name.replace("forearm_roll", "forearm_pitch")


def number_array(element, key):
    return np.fromstring(element.get(key), sep=" ")


def inertia(link):
    node = link.find("inertial")
    tensor = node.find("inertia")
    a = {k: float(v) for k, v in tensor.attrib.items()}
    matrix = np.array([[a["ixx"], a["ixy"], a["ixz"]],
                       [a["ixy"], a["iyy"], a["iyz"]],
                       [a["ixz"], a["iyz"], a["izz"]]])
    return {"mass_kg": float(node.find("mass").get("value")),
            "com_m": number_array(node.find("origin"), "xyz").tolist(),
            "tensor_kg_m2": matrix.tolist()}


def spreadsheet(path):
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as book:
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            strings = ["".join(s.itertext()) for s in ET.fromstring(
                book.read("xl/sharedStrings.xml")).findall("s:si", ns)]
        cells = {}
        for c in ET.fromstring(book.read("xl/worksheets/sheet1.xml")).findall(".//s:c", ns):
            v = c.find("s:v", ns)
            value = v.text if v is not None else "".join(c.itertext())
            cells[c.get("r")] = strings[int(value)] if c.get("t") == "s" else value
    return cells


def compare_trees(source, other):
    rows = [(p.relative_to(source), p) for p in sorted(source.rglob("*")) if p.is_file()]
    missing, different = [], []
    for rel, path in rows:
        q = other / rel
        if not q.is_file():
            missing.append(str(rel))
        elif sha(path) != sha(q):
            different.append(str(rel))
    return {"files": len(rows), "missing": missing, "different": different,
            "identical": not missing and not different}


def mount_candidate(package, baseline, output):
    old = json.loads((baseline / "config/g1_hand_mount.json").read_text())
    candidate = copy.deepcopy(old)
    candidate["description"] = "Preserve the previous G1 palm orientation and translate the assembly to the new IRMV mounting face; no extra 90-degree hand roll."
    candidate["orientation_source"] = "Previous donor-hand orientation, matching the palms-facing-each-other zero pose of the supplied CAD. Mount-center displacement alone does not determine rotation."
    candidate["target_face"] = {"source_mesh": "visual/Humanoid_{side}_forearm_pitch.stl",
        "normal": [1, 0, 0], "points": {"left": [0.066, 0.033, 0], "right": [0.066, -0.033, 0]}}
    measurements = []
    for side in ("left", "right"):
        mesh = trimesh.load(package / f"meshes/Humanoid_{side}_forearm_pitch.stl", force="mesh")
        mask = np.max(np.abs(mesh.triangles[:, :, 0] - 0.066), axis=1) < 3e-6
        plane = mesh.triangles[mask]
        if len(plane) < 4:
            raise ValueError(f"No measurable output plane for {side}")
        center = np.average(plane.mean(axis=1), axis=0, weights=mesh.area_faces[mask])
        old_center = np.array([0.066, 0, -0.033])
        target_center = np.array(candidate["target_face"]["points"][side])
        assert np.max(np.abs(target_center - center)) < 3e-6
        shift = target_center - old_center
        rpy = old["sides"][side]["rpy"]
        translation = np.asarray(old["sides"][side]["translation"]) + shift
        candidate["sides"][side] = {"rpy": rpy, "translation": translation.tolist()}
        donor = trimesh.load(baseline / f"meshes/visual/g1_{side}_hand_assembly.stl", force="mesh")
        donor.apply_translation(shift)
        donor.export(output / f"g1_{side}_candidate.stl")
        measurements.append({"side": side, "cad_mount_center_m": center.tolist(),
            "cad_mount_bounds_m": [plane.reshape(-1, 3).min(axis=0).tolist(), plane.reshape(-1, 3).max(axis=0).tolist()],
            "plane_triangles": int(mask.sum()), "plane_area_m2": float(mesh.area_faces[mask].sum()),
            "candidate_mount": candidate["sides"][side],
            "old_mount_center_error_m": float(np.linalg.norm(old_center - center)),
            "candidate_mount_center_error_m": float(np.linalg.norm(old_center + shift - center)),
            "orientation_changed_from_previous": False,
            "status": "Mount center aligned with the previous palm orientation preserved; collision, inertia and physical interface compatibility require separate checks"})
    return candidate, measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--baseline-asset", type=Path, default=ROOT / f"logs/irmv_general_wbc/{RUN_ID}/inputs/asset_snapshot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hands", choices=("original", "g1"), default="original",
                        help="Keep incoming CAD hands by default; G1 donor mounting requires an explicit choice")
    parser.add_argument("--limits", type=Path, help='Latest overrides: {"units":"deg" or "rad","joints":{"torso_yaw":{"lower":...,"upper":...}}}')
    args = parser.parse_args()
    package, baseline, out = args.package.resolve(), args.baseline_asset.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    asset = out / "candidate_asset"
    if asset.exists():
        raise RuntimeError("Candidate already exists; select a fresh output directory")
    for folder in ("config", "provenance"):
        (asset / folder).mkdir(parents=True)
    new_path = package / "urdf" / (package.name + ".urdf")
    old_path = baseline / "provenance/original.urdf"
    raw, prior = ET.parse(new_path).getroot(), ET.parse(old_path).getroot()
    effective = copy.deepcopy(raw)
    old_joints = {renamed(j.get("name")): j for j in prior.findall("joint")}
    old_params = yaml.safe_load((baseline / "config/robot_parameters.yaml").read_text())
    params = copy.deepcopy(old_params)
    params["joints"] = {renamed(n): v for n, v in params["joints"].items()}
    overrides = {}
    if args.limits:
        limits = json.loads(args.limits.read_text())
        if limits["units"] not in ("deg", "rad"):
            raise ValueError("Specify deg or rad for latest limits")
        factor = np.pi / 180 if limits["units"] == "deg" else 1.0
        if "torso_yaw" not in limits["joints"]:
            raise ValueError("The latest waist limit must be explicitly supplied")
        for name, row in limits["joints"].items():
            if name not in params["joints"]:
                raise ValueError(f"Unknown limit joint {name}")
            lower, upper = (float(row[k]) * factor for k in ("lower", "upper"))
            if not np.isfinite([lower, upper]).all() or lower >= upper:
                raise ValueError(f"Invalid limits for {name}")
            overrides[name] = {"lower": lower, "upper": upper}
            params["joints"][name].update(overrides[name])
        shutil.copy2(args.limits, asset / "provenance/latest_limit_overrides.json")
    rows = []
    for joint in effective.findall("joint"):
        name = joint.get("name")
        old = old_joints[name]
        source_axis = number_array(joint.find("axis"), "xyz")
        old_axis = number_array(old.find("axis"), "xyz")
        forearm = "forearm_" in name
        if not forearm:
            joint.find("axis").attrib = dict(old.find("axis").attrib)
        joint.set("type", "revolute")
        limit = joint.find("limit")
        if limit is None:
            limit = ET.SubElement(joint, "limit")
        limit.attrib = {k: str(params["joints"][name][k]) for k in ("lower", "upper", "effort", "velocity")}
        rows.append({"joint": name, "previous_joint": old.get("name"),
            "old_axis": old_axis.tolist(), "raw_new_axis": source_axis.tolist(),
            "effective_axis": number_array(joint.find("axis"), "xyz").tolist(),
            "raw_axis_changed": not np.allclose(old_axis, source_axis, atol=1e-10),
            "raw_axis_opposite": bool(np.allclose(old_axis, -source_axis, atol=1e-10)),
            "axis_source": "new CAD forearm" if forearm else "previous trained axes; explicit user instruction",
            "old_origin": old.find("origin").attrib,
            "new_origin": joint.find("origin").attrib,
            "limits": {k: params["joints"][name][k] for k in ("lower", "upper")},
            "limit_source": "latest explicit override" if name in overrides else "inherited previous training configuration",
            "limits_status": "confirmed" if args.limits else "provisional; latest red-marked/waist table missing"})
    upper = json.loads((baseline / "config/upper_body_reference.json").read_text())
    upper["joint_names"] = [renamed(n) for n in upper["joint_names"]]
    for name, row in overrides.items():
        if name in upper["joint_names"]:
            upper.setdefault("joint_overrides", {}).setdefault(name, {}).setdefault("parameters", {}).update(row)
    write(asset / "config/upper_body_reference.json", upper)
    (asset / "config/robot_parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    shutil.copy2(baseline / "provenance/irmv_v3.py", asset / "provenance/irmv_v3.py")
    shutil.copy2(new_path, asset / "provenance" / ("supplied_" + package.name + ".urdf"))
    shutil.copy2(old_path, asset / "provenance/previous_trained_source.urdf")
    shutil.copy2(package / "excel/mass_properties_of_links.xlsx", asset / "provenance/mass_properties_of_links.xlsx")
    ET.indent(effective, space="  ")
    ET.ElementTree(effective).write(out / "reviewed_source.urdf", encoding="utf-8", xml_declaration=True)
    measurements = []
    if args.hands == "g1":
        mount, measurements = mount_candidate(package, baseline, out)
        write(asset / "config/g1_hand_mount.json", mount)
    cells = spreadsheet(package / "excel/mass_properties_of_links.xlsx")
    raw_links = {l.get("name"): l for l in raw.findall("link")}
    changed_inertials, excel_checks = [], []
    for old_link in prior.findall("link"):
        name = renamed(old_link.get("name"))
        a, b = inertia(old_link), inertia(raw_links[name])
        if a != b:
            changed_inertials.append({"link": name, "old": a, "new": b})
    for cell, name in cells.items():
        if not cell.endswith("2") or name not in raw_links:
            continue
        col = cell[:-1]
        props = inertia(raw_links[name])
        expected = [props["mass_kg"], *props["com_m"], *np.array(props["tensor_kg_m2"])[[0,0,0,1,1,2],[0,1,2,1,2,2]]]
        actual = [float(cells[f"{col}{n}"]) for n in range(3,13)]
        error = float(np.max(np.abs(np.asarray(expected) - actual)))
        excel_checks.append({"link": name, "max_absolute_rounded_difference": error})
    assert len(excel_checks) == 28 and max(r["max_absolute_rounded_difference"] for r in excel_checks) < 1e-8
    report = {"status": "READY_FOR_ASSET_VALIDATION" if args.limits else "AWAITING_LATEST_LIMIT_TABLE",
        "training_authorized": False, "retargeting_approval": "required after review; user instruction 2026-12-08",
        "source_package": str(package), "raw_urdf_sha256": sha(new_path),
        "raw_joint_count": len(raw.findall("joint")), "raw_limit_tags": len(raw.findall("joint/limit")),
        "limits_status": "confirmed" if args.limits else "pending_latest_table",
        "hand_configuration": "original_incoming_cad" if args.hands == "original" else "g1_donor_candidate",
        "latest_limit_source": json.loads(args.limits.read_text()) if args.limits else None,
        "latest_limit_overrides": overrides, "joint_merge": rows,
        "baseline_run": RUN_ID,
        "current_asset_vs_frozen_run": compare_trees(baseline, ROOT / "assets/irmv_humanoid"),
        "pico_asset_vs_frozen_run": compare_trees(baseline, ROOT.parent / "pico_irmv_sim2sim/artifacts/robot"),
        "raw_mass_kg": sum(inertia(l)["mass_kg"] for l in raw.findall("link")),
        "previous_raw_mass_kg": sum(inertia(l)["mass_kg"] for l in prior.findall("link")),
        "changed_inertials": changed_inertials, "spreadsheet_inertial_checks": excel_checks,
        "g1_mount_assessment": measurements,
        "hand_recommendation": ("Use the original incoming CAD meshes and inertial data without G1 replacement; keep the 25-DOF contract and original rigid finger geometry."
                                if args.hands == "original" else
                                "Explicit G1 donor candidate; preserve palm orientation, validate mounting, and retain donor-only inertia."),
        "limits_note": "Latest waist/red-marked limits take precedence. Without the missing table inherited limits are only geometry-review placeholders.",
        "next_steps": ["apply latest waist/red-marked limits", "validate full new model and contact geometry", "retarget all 40 original motions into a new directory", "produce review videos and diagnostics", "obtain user retargeting approval", "fresh training, evaluation, Pico rebuild, repository pushes and new weight release"]}
    write(out / "source_audit.json", report)
    write(asset / "config/source_revision.json", {k: report[k] for k in
        ("status", "limits_status", "hand_configuration", "raw_urdf_sha256", "baseline_run", "training_authorized", "retargeting_approval")})
    lines = ["# IRMV 2026-12-07 本体更新核对", "", f"状态：{report['status']}。训练须先经过用户对新版 retargeting 的明确审批。", "",
        f"原始 URDF 有 27 个 continuous 关节、{report['raw_limit_tags']} 个 limit；表格只有质量/质心/惯量，28 个连杆与 URDF 一致。",
        f"当前训练资产与历史冻结输入一致：{report['current_asset_vs_frozen_run']['identical']}；Pico 资产与历史冻结输入一致：{report['pico_asset_vs_frozen_run']['identical']}。",
        f"新原始质量 {report['raw_mass_kg']:.6f} kg，之前 {report['previous_raw_mass_kg']:.6f} kg；详见 source_audit.json 的逐连杆惯量对比。", "",
        "## 已确认的合并规则", "", "- forearm_roll → forearm_pitch；使用新前臂 origin/axis 和配套网格。",
        "- 除前臂外保留旧训练轴方向。",
        "- 最新腰部与标红限位覆盖旧值；其余限位、PD、armature、零位固定颈部沿用之前确认配置。",
        "- 新版 retargeting 交用户审批，审批通过才启动训练。", "",
        "## 手部配置", "", report["hand_recommendation"],
        *( ["使用 incoming 原始手部网格、质量、质心和惯量，不安装 G1 手。"] if args.hands == "original" else [
            "旧安装面在 [0.066, 0, -0.033] m，新左/右安装面在 [0.066, ±0.033, 0] m。",
            "保持原 G1 手的安装朝向，仅平移到新安装中心；实体螺栓孔和适配件没有制造验证。"] ), "",
        "## 限位来源", "", ("新版红色限位已由独立图片及用户右侧确认补齐，见 latest_limit_overrides.json。"
            if args.limits else "当前 ZIP 未包含新版腰部及标红关节限位表。不得以临时继承值作为最终 retargeting 输入。"), "",
        "逐关节详情、原始/有效轴、限位来源、质量变化和文件哈希见 source_audit.json。"]
    (out / "README.zh-CN.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": report["status"], "out": str(out), "candidate_asset": str(asset)}, indent=2))


if __name__ == "__main__":
    main()
