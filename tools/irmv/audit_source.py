"""Report authoritative URDF changes and unresolved training parameters."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml

from prepare_training import FIELDS, resolve_parameters
from training_reference import apply_urdf_limits, load_reference

BUNDLE = Path(__file__).resolve().parents[2]
ASSET = BUNDLE / "assets/irmv_humanoid"


def canonical(element):
    if element is None:
        return None
    return (element.tag, element.attrib, [canonical(child) for child in element])


def main():
    source_path = ASSET / "provenance/original.urdf"
    root = ET.parse(source_path).getroot()
    legacy = ET.parse(ASSET / "provenance/legacy_v1_1.urdf").getroot()
    old_joints = {j.get("name"): j for j in legacy.findall("joint")}
    old_links = {link.get("name"): link for link in legacy.findall("link")}
    config = yaml.safe_load((ASSET / "config/robot_parameters.yaml").read_text())
    reference = load_reference(ASSET)
    apply_urdf_limits(root, reference)
    changed, missing, zero_effort = {}, {}, []
    for joint in root.findall("joint"):
        name = joint.get("name")
        old = old_joints[name]
        changes = {}
        if joint.get("type") != old.get("type"):
            changes["type"] = {"old": old.get("type"), "new": joint.get("type")}
        for tag in ("axis", "origin", "parent", "child", "limit", "dynamics"):
            if canonical(joint.find(tag)) != canonical(old.find(tag)):
                changes[tag] = {
                    "old": None if old.find(tag) is None else old.find(tag).attrib,
                    "new": None if joint.find(tag) is None else joint.find(tag).attrib,
                }
        changed[name] = changes
        row = {**config["defaults"], **config["joints"][name]}
        missing[name] = [key for key in FIELDS if row.get(key) is None]
        limit = joint.find("limit")
        if (
            limit is not None
            and limit.get("effort") is not None
            and float(limit.get("effort")) == 0
        ):
            zero_effort.append(name)
    changed_inertials = [
        link.get("name")
        for link in root.findall("link")
        if canonical(link.find("inertial"))
        != canonical(old_links[link.get("name")].find("inertial"))
    ]
    model = mujoco.MjModel.from_xml_path(
        str((ASSET / "mjcf/irmv_humanoid.xml").resolve())
    )
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mirror = np.diag([1.0, -1.0, 1.0])
    signs, mismatches = {}, []
    for name in old_joints:
        partner = (
            name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        )
        a = -mirror @ data.xaxis[model.joint(name).id]
        b = data.xaxis[model.joint(partner).id]
        if np.allclose(a, b, atol=1e-6):
            signs[name] = 1
        elif np.allclose(a, -b, atol=1e-6):
            signs[name] = -1
        else:
            mismatches.append(name)
    _, _, errors = resolve_parameters()
    report = dict(
        source="irmv_v3_2611.urdf",
        source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
        joint_types=dict(Counter(j.get("type") for j in root.findall("joint"))),
        axis_changes=sum("axis" in c for c in changed.values()),
        joint_changes=changed,
        changed_inertial_links=changed_inertials,
        missing_parameters_by_joint=missing,
        missing_counts=dict(
            Counter(key for fields in missing.values() for key in fields)
        ),
        source_zero_effort_joints=zero_effort,
        zero_effort_joints=[
            name for name, row in config["joints"].items() if row.get("effort") == 0
        ],
        training_reference=reference,
        training_issues=errors,
        axis_mirror_signs=signs,
        axis_mirror_mismatches=mismatches,
        mirror_note="Axes admit mirror signs; full dynamics/geometry symmetry is not validated. Keep augmentation off.",
        geometry_note="v3 geometry not supplied; retained simplified v1.1 meshes, compatibility unverified",
    )
    (BUNDLE / "reports/urdf_update_audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# v3 URDF 更新及缺失项",
        "",
        "来源：`irmv_v3_2611.urdf`，叠加用户指定的腰部有限位模式和执行器参数。原始源文件保持不变。",
        "",
        f"当前 27 个关节均为 revolute（26 个来自源文件，腰部由用户补充），已同步 {report['axis_changes']} 个轴方向变化及 {len(changed_inertials)} 个连杆惯性信息变化。",
        "",
        "## 仍需补齐或确认",
        "",
        "- `torso_yaw` 已由 continuous 改为 revolute，用户指定范围为 -90° 至 +90°（±π/2 rad），armature 改为 8520 的 0.125579552 kg·m²。腰部 Kp=70、Kd=2，effort=50 Nm、velocity=30 rad/s。",
        "- 原始 URDF 的四个踝关节 effort=0，已依据用户提供的 `irmv_v3.py` 显式主动执行器配置更新为 50 Nm；脚本同时提供 12 个下肢关节的 30 rad/s 速度上限。",
        "- 其余 22 个关节的 effort=50 Nm 已同步；这里只确认来源值，不代表硬件实测。",
        "- 下肢 12 关节的 Kp/Kd、armature 已从脚本导入。hip_pitch=-0.3、knee=0.6、ankle_pitch=-0.3 的默认角度和 0.75 m 初始基座高度也已导入；其余下肢关节依据 Isaac Lab 零初始化行为明确设为 0。旧训练站姿尚未通过当前全身模型的闭环站立验证。",
        "- 颈和双臂 14 关节使用 6020 armature=0.0358060596 kg·m²；腰部使用 8520。全身原始 27 关节的 Kp/Kd、effort、velocity 和 armature 已齐全。PartyMimic 训练将颈部 yaw/pitch 在零位固定，保留头部质量/几何，实际策略使用 25 关节。",
        "- 全部默认角度已齐全：上半身均为 0；左右 hip_roll、hip_yaw、ankle_roll 按 Isaac Lab 实际默认行为设为 0。全部关节 passive_damping/frictionloss 已按用户要求设为 0，参数表无缺失项。",
        "- 最新 v3 网格未提供，沿用旧简化网格。新 URDF 的质量/惯量已经更新；几何是否匹配仍需核对。",
        "- IRMV 动作重定向及 mjlab 训练尚未验证。",
        "",
        "## 方向检查",
        "",
        "按世界坐标轴检查，当前所有关节轴都可计算左右镜像符号；此前认为倾斜髋轴本身不满足镜像的判断不正确，已修正说明。",
        "继续关闭镜像增强，直到完整几何、惯性与角度范围的对称性也完成验证；不要套用默认 G1 符号。",
        "",
        "## 参数缺失统计",
        "",
        "| 字段 | 缺少关节数 |",
        "| --- | ---: |",
    ]
    lines.extend(
        f"| `{key}` | {count} |" for key, count in report["missing_counts"].items()
    )
    lines.extend(
        [
            "",
            "## 当前关节轴与角度范围",
            "",
            "角度列为源文件 rad 值换算成度后的显示值；effort 列显示叠加旧训练配置后的当前值。URDF/MJCF 中保留源 rad 数值。",
            "",
            "| 关节 | 轴 xyz | 下限 ° | 上限 ° | effort Nm |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for joint in root.findall("joint"):
        limit = joint.find("limit")
        lo, hi, effort = "连续", "连续", "未提供"
        if limit is not None:
            lo, hi = [
                f"{np.degrees(float(limit.get(k))):.3f}" for k in ("lower", "upper")
            ]
            effort = limit.get("effort", "未提供")
        if joint.get("name") in reference["joints"]:
            effort = str(reference["joints"][joint.get("name")]["effort"])
        axis = " ".join(
            f"{v:.6g}" for v in np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        )
        lines.append(f"| `{joint.get('name')}` | `{axis}` | {lo} | {hi} | {effort} |")
    (BUNDLE / "reports/urdf_update_audit.zh-CN.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "joint_types",
                    "axis_changes",
                    "changed_inertial_links",
                    "missing_counts",
                    "zero_effort_joints",
                    "axis_mirror_mismatches",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
