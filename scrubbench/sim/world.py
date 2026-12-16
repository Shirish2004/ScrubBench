import math

import numpy as np

from scrubbench import paths
from scrubbench.embodiments import spec as emb_spec
from scrubbench.log import log
from scrubbench.scenes import stage_builder
from scrubbench.scenes.layout import Layout
from scrubbench.sim.governor import GpuGovernor
from scrubbench.utils.se3 import make_T, mat_to_quat_wxyz, quat_wxyz_to_mat



class SimWorld:
    def __init__(self, app, layout="theatre_piper", cameras=("scene", "wrist"), physics_hz=120, control_hz=20,
                 rebuild=False, with_room=True, governor=True, station="mayo_tray", annotators=()):
        import isaacsim.core.experimental.utils.app as app_utils
        import isaacsim.core.experimental.utils.stage as stage_utils
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager

        self.app, self.SM = app, SimulationManager
        self.layout = Layout(layout, station=station)
        self.emb = emb_spec.load(self.layout.embodiment)
        self.kin = self.emb.kinematics()
        self.control_hz, self.physics_hz = control_hz, physics_hz
        self.substeps = max(1, physics_hz // control_hz)
        stage_path = paths.build_dir() / "stages" / f"{layout}__{station}{'' if with_room else '_bare'}.usda"
        if rebuild or not stage_path.exists():
            stage_builder.build(layout, stage_path, with_room=with_room, station=station)
        log("start", f"opening stage {stage_path.name}")
        stage_utils.open_stage(str(stage_path))
        self.stage = stage_utils.get_current_stage()
        for _ in range(10):
            app.update()
        SimulationManager.setup_simulation(dt=1.0 / physics_hz)
        self._add_wrist_camera()
        self._add_human_rigs()
        self._add_walkers()
        app_utils.play()
        app.update()
        self.robot_path = stage_builder.robot_prim(self.emb.name)
        self.arm = Articulation(self.robot_path)
        emb = self.emb
        self.arm_idx = [self.arm.dof_names.index(n) for n in emb.arm_joints]
        self.finger_idx = [self.arm.dof_names.index(n) for n in emb.gripper_joints]
        kp, kd, fmax = emb.drive_arrays()
        order = self.arm_idx + self.finger_idx
        gains = np.zeros((3, self.arm.num_dofs))
        gains[0, order], gains[1, order], gains[2, order] = kp, kd, fmax
        self.arm.set_dof_gains(stiffnesses=gains[0][None], dampings=gains[1][None])
        self.arm.set_dof_max_efforts(gains[2][None])
        self.names = self.layout.instruments()
        self.bodies = {n: RigidPrim(f"{stage_builder.INSTRUMENT_ROOT}/{n}") for n in self.names}
        self.finger_bodies = [RigidPrim(f"{self.robot_path}/{emb.link_path(f)}") for f in emb.gripper.get("finger_links", [])]
        # mobile base driven through virtual planar joints (x, y, yaw); the arm chain starts at the arm mount
        self.base_idx = [self.arm.dof_names.index(n) for n in emb.base_joints]
        if self.base_idx:
            d = emb.base.get("drive", {})
            gains[0, self.base_idx] = d.get("stiffness", 1e6)
            gains[1, self.base_idx] = d.get("damping", 1e4)
            gains[2, self.base_idx] = d.get("max_effort", 1e5)
            self.arm.set_dof_gains(stiffnesses=gains[0][None], dampings=gains[1][None])
            self.arm.set_dof_max_efforts(gains[2][None])
        self.mount_T = make_T(p=emb.base.get("arm_mount", [0.0, 0.0, 0.0])) if self.base_idx else np.eye(4)
        self.base_q = np.zeros(3)
        self.base_T = self.layout.robot_T @ self.mount_T
        self.base_inv = np.linalg.inv(self.base_T)
        self.cams = {}
        self._setup_cameras(cameras)
        self.annotators = None
        if annotators:
            from scrubbench.sim import annotations

            annotations.label_scene(self.stage, self.robot_path, stage_builder.INSTRUMENT_ROOT, stage_builder.HUMANS_ROOT)
            self.annotators = annotations.Annotators({n: rp for n, (rp, _) in self.cams.items()}, annotators)
            for _ in range(4):
                self.app.update()
        self.governor = GpuGovernor(enabled=governor)
        self.home = emb.home
        self.q_target = np.zeros(self.arm.num_dofs)
        self.reset_robot(self.home, 1.0)
        log("done", f"world ready: {len(self.names)} instruments, cameras {list(self.cams)}")

    def _add_wrist_camera(self):
        from pxr import Gf, UsdGeom

        c = self.layout.cfg["cameras"]["wrist"]
        path = self.wrist_cam_path()
        cam = UsdGeom.Camera.Define(self.stage, path)
        w, h = c["resolution"]
        ap = 20.955
        cam.CreateHorizontalApertureAttr(ap)
        cam.CreateVerticalApertureAttr(ap * h / w)
        cam.CreateFocalLengthAttr(ap / (2 * math.tan(math.radians(c["fov_deg"]) / 2)))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
        eye = Gf.Vec3d(*c["offset"])
        m = Gf.Matrix4d().SetLookAt(eye, eye + Gf.Vec3d(*c["look"]), Gf.Vec3d(*c["up"])).GetInverse()
        x = UsdGeom.Xformable(cam)
        x.ClearXformOpOrder()
        x.AddTransformOp().Set(m)

    def wrist_cam_path(self):
        link = self.layout.cfg["cameras"]["wrist"].get("link", self.emb.wrist_link)
        return f"{stage_builder.robot_prim(self.emb.name)}/{self.emb.link_path(link)}/wrist_cam"

    def _add_human_rigs(self):
        """Rigs for people whose arm follows the receiver (pose: reach_receiver); posed in the session layer."""
        from scrubbench.humans.character import CharacterRig

        self.human_rigs = {}
        layer = self.stage.GetEditTarget()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        try:
            for role, h in self.layout.cfg.get("humans", {}).items():
                path = f"{stage_builder.HUMANS_ROOT}/{role}"
                if h.get("pose") == "reach_receiver" and self.stage.GetPrimAtPath(path).IsValid():
                    rig = CharacterRig(self.stage, path)
                    rig.pose("reach_receiver")
                    self.human_rigs[role] = (rig, float(h.get("wrist_back", 0.06)))
                    self.human_cross_deg = float(h.get("receive_cross_deg", 90.0))
                    self.human_palm_drop = float(h.get("palm_below_handle", 0.016))
        finally:
            self.stage.SetEditTarget(layer)

    def _add_walkers(self):
        """People with a ``walk:`` route (circulating nurse ...): they walk it when a task makes them move."""
        from scrubbench.humans.walker import WalkerSet

        self.walkers = WalkerSet(self.stage, self.layout.cfg.get("humans"), stage_builder.HUMANS_ROOT)

    def people_now(self):
        """Layout ``humans`` with the walkers at their current positions (for collision worlds)."""
        ppl = dict(self.layout.cfg.get("humans") or {})
        if getattr(self, "walkers", None):
            ppl.update(self.walkers.people_cfg())
        return ppl

    def human_field_palm(self, role="surgeon", side="right"):
        """Palm of the person's hand in their resting pose (e.g. hands on the operative field)."""
        if role not in self.human_rigs:
            return None
        rig, _ = self.human_rigs[role]
        layer = self.stage.GetEditTarget()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        try:
            rig.pose("hands_on_field")
            return rig.palm_world(side)
        finally:
            self.stage.SetEditTarget(layer)

    def set_human_reach(self, palm, finger_dir=None, closure=0.0, role="surgeon", extend=1.0):
        """Drive the person's right arm so the palm is at ``palm``: palm up, fingers along the forearm (forward,
        a little outward), no wrist twist; ``closure`` 0 open .. 1 gripping. While reaching out (``extend`` < 1)
        the hand turns from the field pose (palm down) to palm up. Returns the palm actually reached."""
        if role not in self.human_rigs:
            return None
        from scrubbench.humans.character import PALM_FROM_WRIST

        rig, _ = self.human_rigs[role]
        layer = self.stage.GetEditTarget()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        try:
            h = self.layout.receiver_hand_dir()
            e = float(np.clip(extend, 0.0, 1.0))
            # supinate during the reach: palm down on the field -> palm up when receiving
            side = np.cross([0.0, 0.0, 1.0], h)
            ang = np.pi * (1.0 - e)
            n = np.cos(ang) * np.array([0.0, 0.0, 1.0]) + np.sin(ang) * side
            p = np.asarray(palm, float)
            pole = -side * 0.6 + np.array([0.0, 0.0, -1.0])       # elbow down and slightly out
            rig.reach("right", p - PALM_FROM_WRIST * h, pole_world=pole, hand_dir_world=h,
                      palm_normal_world=n, closure=0.12 + 0.88 * float(closure))
            return rig.palm_world("right")
        finally:
            self.stage.SetEditTarget(layer)

    def _setup_cameras(self, names):
        import omni.replicator.core as rep

        for name in names:
            c = self.layout.cfg["cameras"][name]
            path = self.wrist_cam_path() if "link" in c else f"/World/Cameras/{name}"
            rp = rep.create.render_product(path, tuple(c["resolution"]))
            ann = rep.AnnotatorRegistry.get_annotator("rgb")
            ann.attach([rp])
            self.cams[name] = (rp, ann)
        for _ in range(4):
            self.app.update()

    def enable_randomization(self, cfg=None):
        """Domain randomisation (sim/randomize.py) applied by ``randomize(rng)`` at every episode reset."""
        from scrubbench.sim.randomize import Randomizer

        fixed = {n: f"/World/Cameras/{n}" for n in self.cams if "link" not in self.layout.cfg["cameras"][n]}
        self.randomizer = Randomizer(self.stage, fixed, cfg if isinstance(cfg, dict) else None)

    def randomize(self, rng):
        r = getattr(self, "randomizer", None)
        return r.apply(rng) if r is not None else None

    def images(self):
        out = {}
        for name, (_, ann) in self.cams.items():
            d = ann.get_data()
            out[name] = None if d is None or getattr(d, "size", 0) == 0 else np.asarray(d)[..., :3].copy()
        return out

    def annotations(self):
        return self.annotators.fetch() if self.annotators else {}

    def human_arm_segments(self, role="surgeon", side="right"):
        """World (shoulder, elbow, wrist) of a rigged person's arm as currently posed (for collision avoidance)."""
        if role not in getattr(self, "human_rigs", {}):
            return None
        from scrubbench.humans.character import ARMS

        rig, _ = self.human_rigs[role]
        G = rig.sk.globals()
        pts = [(rig.world_T @ np.append(G[rig.sk.index(j)][:3, 3], 1.0))[:3] for j in ARMS[side][1:]]
        return pts

    def human_palms(self):
        """World palm position of every rigged person (privileged; for hand-marker ground truth)."""
        return {r: rig.palm_world("right") for r, (rig, _) in getattr(self, "human_rigs", {}).items()}

    def q(self):
        return np.asarray(self.arm.get_dof_positions().numpy()[0], float)

    def q_arm(self):
        return self.q()[self.arm_idx]

    def gripper_opening(self):
        return self.emb.opening_from(self.q()[self.finger_idx])

    def tcp_T(self, q_arm=None):
        return self.base_T @ self.kin.fk(self.q_arm() if q_arm is None else q_arm)

    # ---- mobile base ------------------------------------------------------------------------
    def planar_T(self, bq):
        """World pose of base_link for base joint values (x, y, yaw) relative to the robot prim."""
        c, s_ = math.cos(bq[2]), math.sin(bq[2])
        return self.layout.robot_T @ make_T(np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]]), [bq[0], bq[1], 0.0])

    def base_pose(self):
        """World (x, y, heading) of base_link as simulated."""
        T = self.planar_T(self.q()[self.base_idx] if self.base_idx else np.zeros(3))
        return np.array([T[0, 3], T[1, 3], math.atan2(T[1, 0], T[0, 0])])

    def world_to_base_q(self, x, y, yaw):
        """Base joint values that put base_link at world (x, y, heading)."""
        R0 = self.layout.robot_T
        d = np.linalg.inv(R0) @ np.array([x, y, R0[2, 3], 1.0])
        yaw0 = math.atan2(R0[1, 0], R0[0, 0])
        return np.array([d[0], d[1], (yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi])

    def set_base_target(self, bq):
        self.base_q = np.asarray(bq, float).copy()
        self.q_target[self.base_idx] = self.base_q
        self.arm.set_dof_position_targets(self.q_target[None])

    def sync_base(self):
        """Arm chain base from the simulated base pose (call once parked, before planning arm motions)."""
        if self.base_idx:
            self.base_T = self.planar_T(self.q()[self.base_idx]) @ self.mount_T
            self.base_inv = np.linalg.inv(self.base_T)
        return self.base_T

    def reset_base(self, bq=(0.0, 0.0, 0.0)):
        if not self.base_idx:
            return
        self.set_base_target(bq)
        q = self.q()
        q[self.base_idx] = self.base_q
        self.arm.set_dof_positions(q[None])
        self.arm.set_dof_velocities(np.zeros((1, self.arm.num_dofs)))
        self.base_T = self.planar_T(self.base_q) @ self.mount_T
        self.base_inv = np.linalg.inv(self.base_T)

    def set_targets(self, q_arm, opening):
        order = self.q_target.copy()
        order[self.arm_idx] = np.asarray(q_arm, float)
        order[self.finger_idx] = self.emb.finger_targets(opening)
        self.q_target = order
        self.arm.set_dof_position_targets(order[None])

    def reset_robot(self, q_arm, opening):
        self.set_targets(q_arm, opening)
        self.arm.set_dof_positions(self.q_target[None])
        self.arm.set_dof_velocities(np.zeros((1, self.arm.num_dofs)))

    def step(self, hold=None):
        for _ in range(self.substeps - 1):
            if hold:
                self._apply_holds(hold)
            self.SM.step(steps=1)
        if hold:
            self._apply_holds(hold)
        self.app.update()
        self.governor.throttle()

    def _apply_holds(self, hold):
        for name, T in hold.items():
            self.set_instrument_pose(name, T)

    def instrument_T(self, name):
        p, q = self.bodies[name].get_world_poses()
        return make_T(quat_wxyz_to_mat(np.asarray(q.numpy()[0], float)), np.asarray(p.numpy()[0], float))

    def instruments_T(self):
        return {n: self.instrument_T(n) for n in self.names}

    def set_instrument_pose(self, name, T, zero_vel=True):
        q = mat_to_quat_wxyz(T[:3, :3])
        self.bodies[name].set_world_poses(positions=np.asarray(T[:3, 3])[None], orientations=q[None])
        if zero_vel:
            self.bodies[name].set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))

    def finger_positions(self):
        return [np.asarray(b.get_world_poses()[0].numpy()[0], float) for b in self.finger_bodies]

    def settle(self, n=30):
        for _ in range(n):
            self.step()

    def close(self):
        """Release render products before another stage is opened (a stale one deadlocks the next open_stage)."""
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
