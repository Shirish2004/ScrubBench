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
    def __init__(self, name="theatre_piper", station=None):
        self.name = name
        self.station = station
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
    def embodiment(self):
        return self.cfg["robot"].get("embodiment", "piper")

    @property
    def robot_T(self):
        r = self.cfg["robot"]
        return pose_T(r["pos"], r["yaw"])

    def rack_slots(self):
        return dict(self.placements["rack_slots"])

    def extras(self):
        """Procedural instruments present at the current station (all of them if no station is set)."""
        ex = self.cfg.get("extra_instruments", {})
        return {k: v for k, v in ex.items() if self.station is None or self.station in v.get("stations", [self.station])}

    def _extra_catalogue(self, name):
        from scrubbench.scenes import catalogue

        e = self.extras()[name]
        return catalogue.entry(e["builder"], e.get("params", {}))

    def slot_T(self, instrument):
        if instrument in self.extras():
            h = self.extras()[instrument]["holder"]
            T = self.object_T(h.get("parent", "instrument_table")) @ make_T(p=h["pos"])
            return T @ make_T(p=[0, 0, h.get("params", {}).get("base", 0.006)])
        s = self.cat["rack"]["slots"][instrument]
        return self.object_T("tool_rack") @ make_T(p=s["instrument_pos"])

    def instrument(self, name):
        i = self._extra_catalogue(name) if name in self.extras() else self.cat["instruments"][name]
        return Instrument(name=name, length=i["size_xyz_m"][2], grasp_site=i["grasp"]["site"][2],
                          grasp_range=tuple(i["grasp"]["z_range"]), width=i["size_xyz_m"][0],
                          thickness=i["size_xyz_m"][1], mass=i["mass_kg"])

    def instruments(self):
        return list(self.cat["labels"]) + [n for n in self.extras() if n not in self.cat["labels"]]

    def surgeon_hand_T(self):
        site = self.cat["furniture"]["surgeon"]["sites"]["surgeon_hand"]
        return self.object_T("surgeon") @ make_T(quat_wxyz_to_mat(np.array(site["quat"], float)), site["pos"])

    def station_top(self):
        st = self.cfg["station"]
        return np.array([st["pos"][0], st["pos"][1], st["top"]])

    def mayo_region(self, side="centre"):
        off = self.cfg["station"]["variants"]["mayo_tray"]["regions"][side]
        return self.station_top() + np.array([off[0], off[1], 0.0])

    @property
    def variant(self):
        """Station variant built on the stand: the part of the station name before '+' (mayo_tray+pool -> mayo_tray)."""
        return (self.station or "mayo_tray").split("+")[0]

    def container(self):
        """(centre at the stand top, half size xy, height, opening point) of the station's open container
        (sharps container or basin)."""
        v = self.variant if self.variant in ("sharps_container", "basin") else "sharps_container"
        c = self.cfg["station"]["variants"][v]
        top = self.station_top()
        return top, np.asarray(c["outer"], float) / 2, float(c["height"]), top + np.array([0.0, 0.0, c["height"]])

    def sharps_opening(self):
        sc = self.cfg["station"]["variants"]["sharps_container"]
        return self.station_top() + np.array([0.0, 0.0, sc["height"]])

    def basket(self, instrument):
        cls = self.cfg["basket_class"][instrument]
        off = self.cfg["station"]["variants"]["cleaning_baskets"][cls]["offset"]
        return self.station_top() + np.array([off[0], off[1], 0.0]), cls

    def no_go(self):
        return [(np.array(z["min"]), np.array(z["max"]), z["name"]) for z in self.cfg["sterile_no_go"]]

    def _surgeon_frame(self):
        """(position, forward, right) of the surgeon in the layout, horizontal unit vectors."""
        h = self.cfg.get("humans", {}).get("surgeon")
        if not h:
            return None
        a = np.radians(h.get("heading_deg", 0.0))
        fwd = np.array([np.cos(a), np.sin(a), 0.0])
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        return np.asarray(h["pos"], float), fwd, right

    def receiving_T(self):
        """Where the surgeon's open palm waits for an instrument. With ``receive`` on the surgeon (forward, right,
        height): beside the body, elbow bent, forearm forward, as a surgeon holds the hand out to the scrub nurse
        at their side without looking away from the field. Otherwise the WardZero hand site (+ ``extend``)."""
        h = self.cfg.get("humans", {}).get("surgeon", {})
        if "receive" in h:
            pos, fwd, right = self._surgeon_frame()
            r = h["receive"]
            T = np.eye(4)
            T[:3, 3] = pos + r["forward"] * fwd + r["right"] * right
            T[2, 3] = r["height"]
            return T
        T = self.surgeon_hand_T().copy()
        T[:3, 3] += np.asarray(self.cfg["receiver"].get("extend", [0, 0, 0]), float)
        return T

    def receiver_hand_dir(self):
        """Direction the surgeon's fingers point when receiving: forward, turned a little outward."""
        fr = self._surgeon_frame()
        if fr is None:
            return self.receiver_finger_dir()
        _, fwd, right = fr
        out = np.radians(self.cfg["humans"]["surgeon"].get("receive", {}).get("outward_deg", 15.0))
        d = np.cos(out) * fwd + np.sin(out) * right
        return d / np.linalg.norm(d)

    def receiver_finger_dir(self):
        """Direction from the handle to the working end of a presented instrument. With ``receive``: diagonally
        across the open palm, ``instrument_diag_deg`` from the surgeon's forward direction toward the scrub-nurse
        (robot) side, the way instruments are slapped into the hand; the working end points forward, away from
        the surgeon, and the robot works on its own side of the hand. Otherwise along the WardZero hand site."""
        fr = self._surgeon_frame()
        rc = self.cfg["humans"].get("surgeon", {}).get("receive")
        if fr is not None and rc:
            _, fwd, right = fr
            a = np.radians(rc.get("instrument_diag_deg", 28.0))
            f = np.cos(a) * fwd + np.sin(a) * right
            return f / np.linalg.norm(f)
        f = self.object_T("surgeon")[:3, 0].copy()
        f[2] = 0.0
        return f / np.linalg.norm(f)

    def receiver_body(self):
        return self.object_T("surgeon")[:3, 3] + np.array([0.0, 0.0, 1.1])
