"""Embodiment specs: one YAML per robot under scrubbench/embodiments/configs/.

The spec is everything the simulator, oracles, recorder and exporter need to know about a
robot, so adding a fixed-base arm needs no Python: write the YAML, convert the URDF to USD,
and point a scene layout at it. ``check()`` reports what else a spec still needs.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from scrubbench import paths

CONFIGS = Path(__file__).parent / "configs"
KINDS = ("arm", "dual_arm", "humanoid", "mobile_manipulator")
CONTROLLERS = {"arm": ("joint_position",), "dual_arm": ("joint_position",),
               "humanoid": ("kinematic_base", "policy"), "mobile_manipulator": ("kinematic_base", "joint_position")}


@dataclass
class EmbodimentSpec:
    name: str
    kind: str
    asset: str
    display_name: str = ""
    robot_type: str = ""
    urdf: str = ""
    geometry_root: str = "Geometry"
    mount: dict = field(default_factory=lambda: {"type": "none"})
    arm: dict = field(default_factory=dict)
    gripper: dict = field(default_factory=dict)
    base: dict = field(default_factory=dict)
    control: dict = field(default_factory=lambda: {"type": "joint_position", "hz": 20})
    wrist_link: str = ""
    notes: str = ""
    source_file: str = ""

    # ---- derived quantities -------------------------------------------------------------
    @property
    def home(self):
        return np.asarray(self.arm.get("home", []), float)

    @property
    def arm_joints(self):
        return list(self.arm.get("joints", []))

    @property
    def base_joints(self):
        """Virtual planar joints (x, y, yaw) of a mobile base driven in joint space; empty for a fixed base."""
        return list(self.base.get("joints", []))

    @property
    def gripper_joints(self):
        return list(self.gripper.get("joints", []))

    @property
    def state_names(self):
        return self.arm_joints + (["gripper_opening"] if self.gripper_joints else [])

    def asset_path(self):
        if self.asset.startswith("isaac:"):
            return paths.isaac_assets() / "Isaac" / self.asset[len("isaac:"):]
        p = Path(self.asset)
        return p if p.is_absolute() else paths.ASSETS / p

    def urdf_path(self):
        if not self.urdf:
            return None
        p = Path(self.urdf)
        return p if p.is_absolute() else paths.ASSETS / p

    def _parents(self):
        if "_parent_of" not in self.__dict__:
            from scrubbench.embodiments.kinematics import parse_urdf_joints

            self.__dict__["_parent_of"] = parse_urdf_joints(self.urdf_path())[2]
        return self.__dict__["_parent_of"]

    def link_path(self, link):
        """Path of a URDF link relative to the robot prim, following the importer's nesting."""
        explicit = self.__dict__.get("links", {}) or {}
        if link in explicit:
            return explicit[link]
        parent_of = self._parents()
        chain = [link]
        while chain[-1] in parent_of:
            chain.append(parent_of[chain[-1]])
        return "/".join([self.geometry_root] + list(reversed(chain)))

    def kinematics(self):
        from scrubbench.embodiments.kinematics import SerialChain

        k = self.arm["kinematics"]
        kin = SerialChain.from_urdf(self.urdf_path(), k["base_link"], k["tip_link"], tcp=k.get("tcp", [0, 0, 0]))
        for j, (lo, hi) in (self.arm.get("limits") or {}).items():   # the simulated asset's limits, when tighter
            i = kin.names.index(j)
            kin.lower[i], kin.upper[i] = max(kin.lower[i], lo), min(kin.upper[i], hi)
        return kin

    def finger_targets(self, opening):
        if not self.gripper_joints:
            return np.zeros(0)
        o = float(np.clip(opening, 0.0, 1.0))
        op, cl = np.asarray(self.gripper["open"], float), np.asarray(self.gripper["closed"], float)
        return cl + o * (op - cl)

    def opening_from(self, q_fingers):
        op, cl = np.asarray(self.gripper["open"], float), np.asarray(self.gripper["closed"], float)
        return float(np.mean((np.asarray(q_fingers, float) - cl) / (op - cl)))

    def drive_arrays(self):
        a, g = self.arm.get("drive", {}), self.gripper.get("drive", {})
        na, ng = len(self.arm_joints), len(self.gripper_joints)
        kp = [a.get("stiffness", 800.0)] * na + [g.get("stiffness", 2e4)] * ng
        kd = [a.get("damping", 80.0)] * na + [g.get("damping", 400.0)] * ng
        fmax = [a.get("max_effort", 100.0)] * na + [g.get("max_effort", 40.0)] * ng
        return np.array(kp), np.array(kd), np.array(fmax)

    # ---- validation ---------------------------------------------------------------------
    def check(self):
        """(errors, todo): errors stop the spec from loading; todo lists the remaining work."""
        err, todo = [], []
        if self.kind not in KINDS:
            err.append(f"kind {self.kind!r} not in {KINDS}")
        ctrl = self.control.get("type", "")
        if self.kind in CONTROLLERS and ctrl not in CONTROLLERS[self.kind]:
            err.append(f"control.type {ctrl!r} not supported for kind {self.kind}: use one of {CONTROLLERS[self.kind]}")
        if not self.asset_path().exists():
            todo.append(f"convert the robot to USD and save it at assets/{self.asset} "
                        f"(scrubbench convert-urdf --urdf <file> --out assets/{Path(self.asset).parent})")
        arm_like = self.kind in ("arm", "dual_arm") or (self.kind == "mobile_manipulator" and self.arm.get("kinematics"))
        if arm_like:
            if not self.arm_joints:
                err.append("arm.joints is empty")
            if len(self.home) != len(self.arm_joints):
                err.append(f"arm.home has {len(self.home)} values for {len(self.arm_joints)} joints")
            if not self.urdf_path() or not self.urdf_path().exists():
                todo.append(f"add the URDF at assets/{self.urdf} (needed for IK and link paths)")
            elif "kinematics" in self.arm:
                try:
                    kin = self.kinematics()
                    if kin.names != self.arm_joints:
                        err.append(f"URDF chain {kin.names} != arm.joints {self.arm_joints}")
                except ValueError as exc:
                    err.append(str(exc))
            if self.gripper and len(self.gripper.get("open", [])) != len(self.gripper_joints):
                err.append("gripper.open needs one value per gripper joint")
            if not self.gripper:
                todo.append("no gripper: grasping oracles (pick_from_rack, present) cannot run")
        if self.kind == "dual_arm":
            todo.append("dual_arm: Skills in oracles/tasks.py drive one arm; add a second Motion and arm selection")
        if self.kind in ("humanoid", "mobile_manipulator"):
            if not self.base:
                err.append(f"{self.kind} needs a base section (root link, height, speeds)")
            elif self.base.get("root_link") not in (self.__dict__.get("links") or {}) and not self.urdf:
                err.append("base.root_link must be listed under links (or give a urdf)")
            if ctrl == "policy" and not self.base.get("policy"):
                todo.append("control.type policy needs base.policy (a .pt/.onnx locomotion policy)")
            if self.kind == "humanoid":
                todo.append("whole-body reaching (arm IK) is not written for humanoids yet: tasks use named poses "
                        "(base.poses) and the tray carry in scrubbench/embodiments/humanoid.py")
        return err, todo


def _load_file(f):
    raw = yaml.safe_load(Path(f).read_text())
    links = raw.pop("links", None)
    s = EmbodimentSpec(**raw, source_file=str(f))
    if links:
        s.__dict__["links"] = links
    return s


@lru_cache(maxsize=None)
def load(name):
    f = Path(name)
    if not f.suffix:
        f = CONFIGS / f"{name}.yaml"
    if not f.exists():
        raise KeyError(f"unknown embodiment {name}; known: {', '.join(names())}")
    s = _load_file(f)
    errors, _ = s.check()
    if errors:
        raise ValueError(f"embodiment {s.name}: " + "; ".join(errors))
    return s


def names():
    return sorted(p.stem for p in CONFIGS.glob("*.yaml"))


def all_specs():
    out = []
    for n in names():
        try:
            out.append(load(n))
        except ValueError:
            out.append(_load_file(CONFIGS / f"{n}.yaml"))
    return out
