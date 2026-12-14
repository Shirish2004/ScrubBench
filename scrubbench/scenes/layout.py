import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from scrubbench import paths
from scrubbench.utils.se3 import make_T, quat_wxyz_to_mat, rot_z

LAYOUTS = Path(__file__).parent / "layouts"


@lru_cache(maxsize=1)
def wardzero_catalog():
    return json.loads((paths.wardzero_objects() / "catalog.json").read_text())


@lru_cache(maxsize=1)
def wardzero_placements():
    return yaml.safe_load((paths.wardzero_objects() / "placements.yaml").read_text())


def pose_T(pos, yaw=0.0):
    return make_T(rot_z(yaw), pos)


@dataclass
class Instrument:
    name: str
    length: float
    grasp_site: float
    grasp_range: tuple
    width: float
    thickness: float
    mass: float


class Layout:
    def __init__(self, name="theatre_piper"):
        self.name = name
        self.cfg = yaml.safe_load((LAYOUTS / f"{name}.yaml").read_text())
        self.cat = wardzero_catalog()
        self.placements = wardzero_placements()

    def object_T(self, name):
        o = self.cfg["objects"][name]
        if o.get("wardzero"):
            wp = self.cat["world_poses"][name]
            return make_T(quat_wxyz_to_mat(np.array(wp["quat"])), wp["pos"])
        T = pose_T(o["pos"], o.get("yaw", 0.0))
        if "parent" in o:
            T = self.object_T(o["parent"]) @ T
        return T

    @property
    def robot_T(self):
        r = self.cfg["robot"]
        return pose_T(r["pos"], r["yaw"])

    def rack_slots(self):
        return dict(self.placements["rack_slots"])

    def slot_T(self, instrument):
        s = self.cat["rack"]["slots"][instrument]
        return self.object_T("tool_rack") @ make_T(p=s["instrument_pos"])

    def instrument(self, name):
        i = self.cat["instruments"][name]
        return Instrument(name=name, length=i["size_xyz_m"][2], grasp_site=i["grasp"]["site"][2],
                          grasp_range=tuple(i["grasp"]["z_range"]), width=i["size_xyz_m"][0],
                          thickness=i["size_xyz_m"][1], mass=i["mass_kg"])

    def instruments(self):
        return list(self.cat["labels"])

    def surgeon_hand_T(self):
        site = self.cat["furniture"]["surgeon"]["sites"]["surgeon_hand"]
        return self.object_T("surgeon") @ make_T(quat_wxyz_to_mat(np.array(site["quat"], float)), site["pos"])

    def station_top(self):
        st = self.cfg["station"]
        return np.array([st["pos"][0], st["pos"][1], st["top"]])

    def mayo_region(self, side="centre"):
        off = self.cfg["station"]["variants"]["mayo_tray"]["regions"][side]
        return self.station_top() + np.array([off[0], off[1], 0.0])

    def sharps_opening(self):
        sc = self.cfg["station"]["variants"]["sharps_container"]
        return self.station_top() + np.array([0.0, 0.0, sc["height"]])

    def basket(self, instrument):
        cls = self.cfg["basket_class"][instrument]
        off = self.cfg["station"]["variants"]["cleaning_baskets"][cls]["offset"]
        return self.station_top() + np.array([off[0], off[1], 0.0]), cls

    def no_go(self):
        return [(np.array(z["min"]), np.array(z["max"]), z["name"]) for z in self.cfg["sterile_no_go"]]

    def receiving_T(self):
        T = self.surgeon_hand_T().copy()
        T[:3, 3] += np.asarray(self.cfg["receiver"].get("extend", [0, 0, 0]), float)
        return T

    def receiver_finger_dir(self):
        f = self.object_T("surgeon")[:3, 0].copy()
        f[2] = 0.0
        return f / np.linalg.norm(f)

    def receiver_body(self):
        return self.object_T("surgeon")[:3, 3] + np.array([0.0, 0.0, 1.1])
