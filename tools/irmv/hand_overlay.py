"""Apply a source-backed rigid hand assembly without changing IRMV joint frames."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def fmt(values):
    return " ".join(f"{x:.15g}" for x in values)


def load_hand_replacement(asset):
    path = Path(asset) / "config/hand_replacement.json"
    if not path.is_file():
        return None
    config = json.loads(path.read_text())
    assert config["kind"] in ("g1_rubber_hand_assembly", "irmv_connector_g1_rubber_hand")
    for row in config["source_files"]:
        source = Path(asset) / row["path"]
        assert hashlib.sha256(source.read_bytes()).hexdigest() == row["sha256"], source
    return config


def replace_inertial(link, body):
    old = link.find("inertial")
    if old is not None:
        link.remove(old)
    link.insert(0, ET.fromstring(body["inertial_urdf_xml"]))


def apply_hand_overlay(asset):
    asset = Path(asset)
    config = load_hand_replacement(asset)
    if config is None:
        return
    # build_assets regenerates the original collision files. Restore donor hulls
    # from the separately named donor visuals every time the overlay is applied.
    import trimesh

    for name, body in config["bodies"].items():
        mesh = trimesh.load(asset / "meshes" / body["visual_mesh"], force="mesh")
        mesh.convex_hull.export(asset / f"meshes/collision/{name}.stl")
    for suffix in ("", "_primitive"):
        path = asset / f"urdf/irmv_humanoid{suffix}.urdf"
        root = ET.parse(path).getroot()
        for name, body in config["bodies"].items():
            link = root.find(f"link[@name='{name}']")
            replace_inertial(link, body)
            for geom in list(link.findall("visual")) + list(link.findall("collision")):
                link.remove(geom)
            components = body.get("visual_components", [{"mesh": body["visual_mesh"], "xyz": [0, 0, 0], "rpy": [0, 0, 0]}])
            for component in components:
                visual = ET.SubElement(link, "visual")
                ET.SubElement(visual, "origin", xyz=fmt(component["xyz"]), rpy=fmt(component["rpy"]))
                ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename="../meshes/" + component["mesh"])
            collision = ET.SubElement(link, "collision")
            lo, hi = np.array(body["bounds"])
            ET.SubElement(collision, "origin", xyz=fmt((lo+hi)/2) if suffix else "0 0 0", rpy="0 0 0")
            geometry = ET.SubElement(collision, "geometry")
            if suffix:
                ET.SubElement(geometry, "box", size=fmt(hi-lo))
            else:
                ET.SubElement(geometry, "mesh", filename="../meshes/collision/" + name + ".stl")
        ET.indent(root, space="  ")
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
        path = asset / f"mjcf/irmv_humanoid{suffix}.xml"
        root = ET.parse(path).getroot()
        for name, body in config["bodies"].items():
            root.find(f"asset/mesh[@name='{name}_visual']").set("file", body["visual_mesh"])
            node = root.find(f".//body[@name='{name}']")
            inertial = node.find("inertial")
            inertial.attrib.clear()
            inertial.attrib.update(pos=body["com"], mass=str(body["mass"]), fullinertia=body["fullinertia"])
            if suffix:
                lo, hi = np.array(body["bounds"])
                node.find(f"geom[@name='{name}_collision']").attrib.update(pos=fmt((lo+hi)/2), size=fmt((hi-lo)/2))
        ET.indent(root, space="  ")
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    path = asset / "config/robot_metadata.json"
    meta = json.loads(path.read_text())
    meta["hand_replacement"] = dict(kind=config["kind"], source="config/hand_replacement.json",
                                    active_joints_added=0, joint_frames_changed=False)
    path.write_text(json.dumps(meta, indent=2) + "\n")
