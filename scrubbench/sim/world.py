import math

import numpy as np

from scrubbench import paths
from scrubbench.embodiments.piper import ARM_DOFS, FINGER_DOFS, HOME, PiperKinematics, finger_targets
from scrubbench.log import log
from scrubbench.scenes import stage_builder
from scrubbench.scenes.layout import Layout
from scrubbench.sim.governor import GpuGovernor
from scrubbench.utils.se3 import make_T, mat_to_quat_wxyz, quat_wxyz_to_mat

LINK6 = "Geometry/dummy_link/base_link/link1/link2/link3/link4/link5/link6"
FINGERS = (f"{LINK6}/gripper_base/link7", f"{LINK6}/gripper_base/link8")
GLOVE = "/World/Receiver/glove"


class SimWorld:
    def __init__(self, app, layout="theatre_piper", cameras=("scene", "wrist"), physics_hz=120, control_hz=20,
                 rebuild=False, with_room=True, governor=True, station="mayo_tray"):
        import isaacsim.core.experimental.utils.app as app_utils
        import isaacsim.core.experimental.utils.stage as stage_utils
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager

        self.app, self.SM = app, SimulationManager
        self.layout = Layout(layout)
        self.kin = PiperKinematics()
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
        self._add_glove()
        app_utils.play()
        app.update()
        self.robot_path = stage_builder.ROBOT_PRIM
        self.arm = Articulation(self.robot_path)
        self.arm_idx = [self.arm.dof_names.index(n) for n in ARM_DOFS]
        self.finger_idx = [self.arm.dof_names.index(n) for n in FINGER_DOFS]
        self.arm.set_dof_gains(stiffnesses=np.array([[800.0] * 6 + [20000.0, 20000.0]]),
                               dampings=np.array([[80.0] * 6 + [400.0, 400.0]]))
        self.arm.set_dof_max_efforts(np.array([[100.0] * 6 + [40.0, 40.0]]))
        self.names = self.layout.instruments()
        self.bodies = {n: RigidPrim(f"{stage_builder.INSTRUMENT_ROOT}/{n}") for n in self.names}
        self.finger_bodies = [RigidPrim(f"{self.robot_path}/{f}") for f in FINGERS]
        self.base_T = self.layout.robot_T
        self.base_inv = np.linalg.inv(self.base_T)
        self.cams = {}
        self._setup_cameras(cameras)
        self.governor = GpuGovernor(enabled=governor)
        self.q_target = np.concatenate([HOME, finger_targets(1.0)])
        self.reset_robot(HOME, 1.0)
        log("done", f"world ready: {len(self.names)} instruments, cameras {list(self.cams)}")

    def _add_wrist_camera(self):
        from pxr import Gf, UsdGeom

        c = self.layout.cfg["cameras"]["wrist"]
        path = f"{stage_builder.ROBOT_PRIM}/{LINK6}/wrist_cam"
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

    def _add_glove(self):
        from pxr import Gf, Sdf, UsdGeom, UsdShade

        mat = UsdShade.Material.Define(self.stage, "/World/Looks/glove")
        sh = UsdShade.Shader.Define(self.stage, "/World/Looks/glove/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.35, 0.55, 0.85))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        root = UsdGeom.Xform.Define(self.stage, GLOVE)
        root.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)

        def capsule(path, h, r, pos):
            c = UsdGeom.Capsule.Define(self.stage, path)
            c.CreateHeightAttr(h)
            c.CreateRadiusAttr(r)
            c.CreateAxisAttr("X")
            c.AddTranslateOp().Set(Gf.Vec3d(*pos))
            UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)

        palm = UsdGeom.Cube.Define(self.stage, f"{GLOVE}/palm")
        palm.CreateSizeAttr(1.0)
        palm.AddTranslateOp().Set(Gf.Vec3d(-0.045, 0, -0.012))
        palm.AddScaleOp().Set(Gf.Vec3f(0.08, 0.085, 0.022))
        UsdShade.MaterialBindingAPI.Apply(palm.GetPrim()).Bind(mat)
        self.glove_fingers = []
        for i, y in enumerate((-0.03, -0.01, 0.01, 0.03)):
            piv = UsdGeom.Xform.Define(self.stage, f"{GLOVE}/f{i}")
            piv.AddTranslateOp().Set(Gf.Vec3d(0.0, y, -0.012))
            op = piv.AddRotateYOp()
            capsule(f"{GLOVE}/f{i}/seg", 0.04, 0.0085, (0.028, 0, 0))
            self.glove_fingers.append(op)
        piv = UsdGeom.Xform.Define(self.stage, f"{GLOVE}/thumb")
        piv.AddTranslateOp().Set(Gf.Vec3d(-0.05, 0.05, -0.005))
        piv.AddRotateZOp().Set(40.0)
        op = piv.AddRotateYOp()
        capsule(f"{GLOVE}/thumb/seg", 0.035, 0.009, (0.025, 0, 0))
        self.glove_fingers.append(op)
        self.glove_xf = root

    def set_glove(self, T, closure):
        from pxr import Gf

        q = mat_to_quat_wxyz(T[:3, :3])
        ops = self.glove_xf.GetOrderedXformOps()
        ops[0].Set(Gf.Vec3d(*map(float, T[:3, 3])))
        ops[1].Set(Gf.Quatd(float(q[0]), *map(float, q[1:])))
        for op in self.glove_fingers:
            op.Set(-85.0 * float(closure))

    def _setup_cameras(self, names):
        import omni.replicator.core as rep

        for name in names:
            c = self.layout.cfg["cameras"][name]
            path = f"{self.robot_path}/{LINK6}/wrist_cam" if "link" in c else f"/World/Cameras/{name}"
            rp = rep.create.render_product(path, tuple(c["resolution"]))
            ann = rep.AnnotatorRegistry.get_annotator("rgb")
            ann.attach([rp])
            self.cams[name] = (rp, ann)
        for _ in range(4):
            self.app.update()

    def images(self):
        out = {}
        for name, (_, ann) in self.cams.items():
            d = ann.get_data()
            out[name] = None if d is None or getattr(d, "size", 0) == 0 else np.asarray(d)[..., :3].copy()
        return out

    def q(self):
        return np.asarray(self.arm.get_dof_positions().numpy()[0], float)

    def q_arm(self):
        return self.q()[self.arm_idx]

    def gripper_opening(self):
        q = self.q()[self.finger_idx]
        return float(np.mean(q) / 0.035)

    def tcp_T(self, q_arm=None):
        return self.base_T @ self.kin.fk(self.q_arm() if q_arm is None else q_arm)

    def set_targets(self, q_arm, opening):
        tgt = np.concatenate([np.asarray(q_arm, float), finger_targets(opening)])
        order = np.zeros(self.arm.num_dofs)
        order[self.arm_idx] = tgt[:6]
        order[self.finger_idx] = tgt[6:]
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
        self.governor.close()
