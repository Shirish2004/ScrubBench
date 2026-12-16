"""Isaac Sim world for humanoid / mobile embodiments (``kind: humanoid``): kinematic base, gait, carried objects."""

import math

import numpy as np

from scrubbench import paths
from scrubbench.embodiments import spec as emb_spec
from scrubbench.embodiments.humanoid import KinematicBase
from scrubbench.log import log
from scrubbench.scenes import stage_builder
from scrubbench.scenes.layout import Layout
from scrubbench.sim.governor import GpuGovernor
from scrubbench.utils.se3 import make_T, mat_to_quat_wxyz, quat_wxyz_to_mat


class HumanoidWorld:
    def __init__(self, app, layout="theatre_g1", cameras=("scene", "head"), physics_hz=120, control_hz=20,
                 rebuild=False, governor=True, station="mayo_tray", annotators=()):
        import isaacsim.core.experimental.utils.app as app_utils
        import isaacsim.core.experimental.utils.stage as stage_utils
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager

        self.app, self.SM = app, SimulationManager
        self.layout = Layout(layout, station=station)
        self.emb = emb_spec.load(self.layout.embodiment)
        self.control_hz, self.physics_hz = control_hz, physics_hz
        self.substeps = max(1, physics_hz // control_hz)
        stage_path = paths.build_dir() / "stages" / f"{layout}__{station}.usda"
        if rebuild or not stage_path.exists():
            stage_builder.build(layout, stage_path, station=station)
        log("start", f"opening stage {stage_path.name}")
        stage_utils.open_stage(str(stage_path))
        self.stage = stage_utils.get_current_stage()
        for _ in range(10):
            app.update()
        self.robot_path = stage_builder.robot_prim(self.emb.name)
        self._no_gravity()
        SimulationManager.setup_simulation(dt=1.0 / physics_hz)
        self._add_link_cameras()
        app_utils.play()
        app.update()
        self.robot = Articulation(self.robot_path)
        self.joint_names = list(self.robot.dof_names)
        kp, kd, fmax = (self.emb.base.get("drive", {}).get(k, d) for k, d in
                        (("stiffness", 400.0), ("damping", 40.0), ("max_effort", 200.0)))
        n = self.robot.num_dofs
        self.robot.set_dof_gains(stiffnesses=np.full((1, n), kp), dampings=np.full((1, n), kd))
        self.robot.set_dof_max_efforts(np.full((1, n), fmax))
        x, y, yaw = self.layout.cfg["waypoints"].get("start", [*self.layout.cfg["robot"]["pos"][:2],
                                                              self.layout.cfg["robot"].get("yaw", 0.0)])
        self.base = KinematicBase(self.emb, self.joint_names, x, y, yaw, hz=control_hz)
        from scrubbench.humans.walker import WalkerSet

        self.walkers = WalkerSet(self.stage, self.layout.cfg.get("humans"), stage_builder.HUMANS_ROOT)
        self.carry_links = {l: RigidPrim(f"{self.robot_path}/{self.emb.link_path(l)}")
                            for l in self.emb.base.get("carry_links", [])}
        self.carry = {n: RigidPrim(f"{stage_builder.CARRY_ROOT}/{n}") for n in self.layout.cfg.get("carry_objects", {})}
        self.attached = {}
        self.cams = {}
        self._setup_cameras(cameras)
        self.annotators = None
        if annotators:
            from scrubbench.sim import annotations

            annotations.label_scene(self.stage, self.robot_path, stage_builder.CARRY_ROOT, stage_builder.HUMANS_ROOT)
            self.annotators = annotations.Annotators({k: rp for k, (rp, _) in self.cams.items()}, annotators)
        self.governor = GpuGovernor(enabled=governor)
        self.reset_base(x, y, yaw)
        log("done", f"humanoid world ready: {self.emb.name}, {n} joints, cameras {list(self.cams)}")

    # ---- setup --------------------------------------------------------------------------------
    def _no_gravity(self):
        """The base is teleported along its path, so gravity on the links only fights the drives."""
        from pxr import Sdf, Usd, UsdPhysics

        for p in Usd.PrimRange(self.stage.GetPrimAtPath(self.robot_path)):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                p.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)

    def link_cam_path(self, name):
        c = self.layout.cfg["cameras"][name]
        return f"{self.robot_path}/{self.emb.link_path(c['link'])}/{name}_cam"

    def _add_link_cameras(self):
        from pxr import Gf, UsdGeom

        for name, c in self.layout.cfg["cameras"].items():
            if "link" not in c:
                continue
            cam = UsdGeom.Camera.Define(self.stage, self.link_cam_path(name))
            w, h = c["resolution"]
            ap = 20.955
            cam.CreateHorizontalApertureAttr(ap)
            cam.CreateVerticalApertureAttr(ap * h / w)
            cam.CreateFocalLengthAttr(ap / (2 * math.tan(math.radians(c["fov_deg"]) / 2)))
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 30.0))
            eye = Gf.Vec3d(*c["offset"])
            m = Gf.Matrix4d().SetLookAt(eye, eye + Gf.Vec3d(*c["look"]), Gf.Vec3d(*c["up"])).GetInverse()
            x = UsdGeom.Xformable(cam)
            x.ClearXformOpOrder()
            x.AddTransformOp().Set(m)

    def _setup_cameras(self, names):
        import omni.replicator.core as rep

        for name in names:
            c = self.layout.cfg["cameras"][name]
            path = self.link_cam_path(name) if "link" in c else f"/World/Cameras/{name}"
            rp = rep.create.render_product(path, tuple(c["resolution"]))
            ann = rep.AnnotatorRegistry.get_annotator("rgb")
            ann.attach([rp])
            self.cams[name] = (rp, ann)
        for _ in range(4):
            self.app.update()

    # ---- state ------------------------------------------------------------------------------
    def q(self):
        return np.asarray(self.robot.get_dof_positions().numpy()[0], float)

    def base_pose(self):
        return np.array([self.base.x, self.base.y, self.base.yaw])

    def link_T(self, link):
        p, q = self.carry_links[link].get_world_poses()
        return make_T(quat_wxyz_to_mat(np.asarray(q.numpy()[0], float)), np.asarray(p.numpy()[0], float))

    def hands_mid_T(self):
        """Frame between the carry links: origin at their midpoint, x along the robot heading, z up."""
        ps = [self.link_T(l)[:3, 3] for l in self.carry_links]
        c = np.mean(ps, axis=0)
        yaw = self.base.yaw
        R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        return make_T(R, c)

    def object_T(self, name):
        p, q = self.carry[name].get_world_poses()
        return make_T(quat_wxyz_to_mat(np.asarray(q.numpy()[0], float)), np.asarray(p.numpy()[0], float))

    def set_object_T(self, name, T):
        q = mat_to_quat_wxyz(T[:3, :3])
        self.carry[name].set_world_poses(positions=np.asarray(T[:3, 3])[None], orientations=q[None])
        self.carry[name].set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))

    # ---- carrying ---------------------------------------------------------------------------
    def attach(self, name):
        self.attached[name] = np.linalg.inv(self.hands_mid_T()) @ self.object_T(name)

    def detach(self, name):
        self.attached.pop(name, None)

    # ---- stepping ---------------------------------------------------------------------------
    def reset_base(self, x, y, yaw, pose="stand"):
        b = self.base
        b.x, b.y, b.yaw, b.v, b.w, b.phase, b.goal = x, y, yaw, 0.0, 0.0, 0.0, None
        b.backing = None
        b.pose_to, b.blend = pose, 1.0
        b.__dict__.pop("_from_vec", None)
        self._teleport_root()
        q = b.targets()
        self.robot.set_dof_positions(q[None])
        self.robot.set_dof_velocities(np.zeros((1, len(q))))
        self.robot.set_dof_position_targets(q[None])

    def _teleport_root(self):
        p, q = self.base.pose()
        self.robot.set_world_poses(positions=p[None], orientations=q[None])
        self.robot.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))

    def _hold(self):
        if self.attached:
            M = self.hands_mid_T()
            for n, rel in self.attached.items():
                self.set_object_T(n, M @ rel)
        for n, T in getattr(self, "pinned", {}).items():      # held by a person
            self.set_object_T(n, T)

    def pin(self, name, T):
        self.__dict__.setdefault("pinned", {})[name] = np.asarray(T, float).copy()

    def unpin(self, name=None):
        p = self.__dict__.setdefault("pinned", {})
        p.clear() if name is None else p.pop(name, None)

    # ---- people -----------------------------------------------------------------------------
    def _session(self, fn):
        layer = self.stage.GetEditTarget()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        try:
            return fn()
        finally:
            self.stage.SetEditTarget(layer)

    def human_rig(self, role):
        """Skeleton rig of a person in the layout (posed in the session layer), or None if there is none."""
        from scrubbench.humans.character import CharacterRig

        rigs = self.__dict__.setdefault("human_rigs", {})
        if role not in rigs:
            path = f"{stage_builder.HUMANS_ROOT}/{role}"
            if not self.stage.GetPrimAtPath(path).IsValid():
                return None
            rigs[role] = self._session(lambda: CharacterRig(self.stage, path))
            self.human_rest(role)
        return rigs[role]

    def human_rest(self, role):
        rig = self.human_rig(role)
        if rig is not None:
            pose = self.layout.cfg["humans"][role].get("pose", "idle")
            self._session(lambda: rig.pose(pose if pose != "reach_receiver" else "hands_on_field"))

    def human_reach(self, role, side, palm, hand_dir, closure=0.2):
        """Put the person's palm of ``side`` at ``palm`` (palm up, fingers along ``hand_dir``); returns the palm."""
        from scrubbench.humans.character import PALM_FROM_WRIST

        rig = self.human_rig(role)
        h = np.asarray(hand_dir, float)
        h = h / np.linalg.norm(h)

        def go():
            rig.reach(side, np.asarray(palm, float) - PALM_FROM_WRIST * h, hand_dir_world=h,
                      palm_normal_world=[0.0, 0.0, 1.0], closure=closure)
            return rig.palm_world(side)

        return self._session(go)

    def human_palm(self, role, side):
        rig = self.human_rig(role)
        return None if rig is None else rig.palm_world(side)

    def step(self, targets=None):
        """One control step: the base controller has already advanced; apply its pose and the joint targets."""
        q = self.base.targets() if targets is None else np.asarray(targets, float)
        self.robot.set_dof_position_targets(q[None])
        for _ in range(self.substeps - 1):
            self._teleport_root()
            self._hold()
            self.SM.step(steps=1)
        self._teleport_root()
        self._hold()
        self.app.update()
        self.governor.throttle()
        return q

    def images(self):
        out = {}
        for name, (_, ann) in self.cams.items():
            d = ann.get_data()
            out[name] = None if d is None or getattr(d, "size", 0) == 0 else np.asarray(d)[..., :3].copy()
        return out

    def annotations(self):
        return self.annotators.fetch() if self.annotators else {}

    def close(self):
        import omni.timeline

        omni.timeline.get_timeline_interface().stop()
        anns = [a for _, a in self.cams.values()] + (list(self.annotators.ann.values()) if self.annotators else [])
        for a in anns:
            try:
                a.detach()
            except Exception:
                pass
        for rp, _ in self.cams.values():
            try:
                rp.destroy()
            except Exception:
                pass
        self.cams = {}
        for _ in range(3):
            self.app.update()
        self.governor.close()
