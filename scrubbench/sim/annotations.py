"""Extra per-camera ground truth from Replicator: depth, instance masks, 2D boxes and human skeleton keypoints.

Enable with ``--annotators depth,instance,bbox2d,skeleton`` (collect.py) or ``annotators: [...]`` in a dev job.
RGB always comes from the camera's own annotator in SimWorld; these run on the same render products.

Semantic labels (``class`` = instrument / person / robot / furniture, ``name`` = the prim's own name) are applied by
``label_scene`` so masks and boxes carry names, not only ids.
"""

import numpy as np

KINDS = {
    "depth": "distance_to_image_plane",
    "instance": "instance_segmentation_fast",
    "bbox2d": "bounding_box_2d_tight_fast",
    "skeleton": "skeleton_data",
}
# Joints kept from human skeletons (2D, pixel coordinates): enough for hand / arm / head tracking.
KEYPOINTS = ("Head", "Spine02", "R_Clavicle", "R_Upperarm", "R_Forearm", "R_Hand", "R_Index1", "R_Thumb1",
             "L_Upperarm", "L_Forearm", "L_Hand", "Hip")


def label_scene(stage, robot_path, instrument_root, humans_root="/World/Humans"):
    """Attach class/name semantics to instruments, people, the robot and the theatre furniture."""
    import omni.replicator.core as rep

    def lab(path, cls, name):
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsValid():
            rep.functional.modify.semantics([prim], {"class": cls, "name": name}, mode="replace")

    inst = stage.GetPrimAtPath(instrument_root)
    if inst:
        for c in inst.GetChildren():
            lab(str(c.GetPath()), "instrument", c.GetName())
    hum = stage.GetPrimAtPath(humans_root)
    if hum:
        for c in hum.GetChildren():
            lab(str(c.GetPath()), "person", c.GetName())
    lab(robot_path, "robot", robot_path.rsplit("/", 1)[-1])
    for name in ("instrument_table", "tool_rack"):
        lab(f"/World/Theatre/{name}", "furniture", name)
    props = stage.GetPrimAtPath("/World/Props")
    if props:
        for c in props.GetChildren():
            lab(str(c.GetPath()), "furniture", c.GetName())


class Annotators:
    def __init__(self, render_products, kinds):
        import omni.replicator.core as rep

        bad = set(kinds) - set(KINDS)
        if bad:
            raise ValueError(f"unknown annotators {sorted(bad)}; choose from {sorted(KINDS)}")
        self.kinds = list(kinds)
        self.ann = {}
        for cam, rp in render_products.items():
            for k in self.kinds:
                a = rep.AnnotatorRegistry.get_annotator(KINDS[k], init_params={"semanticTypes": ["class", "name"]}
                                                        if k in ("instance", "bbox2d") else None)
                a.attach([rp])
                self.ann[(cam, k)] = a

    def fetch(self):
        """{camera: {kind: data}}: depth float32 m, instance uint32 ids + id->label map, bbox2d rows, skeleton 2D."""
        out = {}
        for (cam, k), a in self.ann.items():
            d = a.get_data()
            out.setdefault(cam, {})[k] = _convert(k, d)
        return out


def _labels(info, key):
    m = (info or {}).get(key) or {}
    return {int(i): v for i, v in m.items()} if isinstance(m, dict) else {}


def _convert(kind, d):
    if d is None:
        return None
    if kind == "depth":
        x = np.asarray(d, np.float32)
        return None if x.size == 0 else np.nan_to_num(x, posinf=0.0)
    if kind == "instance":
        data = np.asarray(d.get("data") if isinstance(d, dict) else d)
        info = d.get("info", {}) if isinstance(d, dict) else {}
        return {"ids": data.astype(np.uint32) if data.size else None, "labels": _labels(info, "idToLabels"),
                "semantics": _labels(info, "idToSemantics")}
    if kind == "bbox2d":
        data = np.asarray(d.get("data") if isinstance(d, dict) else d)
        info = d.get("info", {}) if isinstance(d, dict) else {}
        labels = _labels(info, "idToLabels")
        prims = list(info.get("primPaths", []))
        rows = []
        for i, r in enumerate(data.tolist() if data.size else []):
            sid, x0, y0, x1, y1, occ = r
            rows.append({"label": labels.get(int(sid), {}), "prim": prims[i] if i < len(prims) else "",
                         "xyxy": [int(x0), int(y0), int(x1), int(y1)], "occlusion": float(occ)})
        return rows
    if kind == "skeleton":
        raw = d.get("skeleton_data") if isinstance(d, dict) else None
        if not raw:
            return []
        s = eval(raw, {"array": np.array, "float32": np.float32, "int32": np.int32, "uint32": np.uint32, "nan": np.nan})
        return skeleton_keypoints(s)
    return d


def skeleton_keypoints(s, keep=KEYPOINTS):
    """Per skeleton: path and {joint: [u, v]} for the joints in ``keep`` (pixel coordinates)."""
    out = []
    joints_all = s.get("skeletonJoints", [])
    t2d = np.asarray(s.get("translations2d", []), float).reshape(-1, 2)
    sizes = list(s.get("translations2dSizes", []))
    paths = list(s.get("skelPath", []))
    start = 0
    for k, n in enumerate(sizes):
        names = joints_all[k] if k < len(joints_all) else []
        if isinstance(names, str):
            names = eval(names)
        names = [str(j).split("/")[-1] for j in names]
        pts = t2d[start:start + n]
        start += n
        out.append({"skeleton": paths[k] if k < len(paths) else "",
                    "joints": {j: [round(float(p[0]), 1), round(float(p[1]), 1)] for j, p in zip(names, pts) if j in keep}})
    return out
