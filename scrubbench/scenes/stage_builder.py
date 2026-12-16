import math
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from scrubbench import paths
from scrubbench.embodiments import spec as emb_spec
from scrubbench.scenes.layout import Layout
from scrubbench.utils.se3 import mat_to_quat_wxyz

WING_OFFSET = (17.93, -4.45, 0.0)
WARDZERO_LAYERS = {"or_suite": "or_suite.usd", "dressing_theatre": "dressing_theatre.usd",
                   "wing_shell": "wing_shell.usd", "lighting": "lighting.usd"}
ROBOT_PRIM = "/World/Robot/piper"


def robot_prim(embodiment):
    return f"/World/Robot/{embodiment}"
INSTRUMENT_ROOT = "/World/Theatre/Instruments"


def _xform(stage, path, T=None, pos=None, yaw=0.0):
    x = UsdGeom.Xform.Define(stage, path)
    if T is not None:
        q = mat_to_quat_wxyz(T[:3, :3])
        pos = T[:3, 3]
    else:
        q = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, pos)))
    x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(q[0]), *map(float, q[1:])))
    return x


def _material(stage, path, rgb, metallic=0.0, roughness=0.5):
    m = UsdShade.Material.Define(stage, path)
    s = UsdShade.Shader.Define(stage, path + "/Shader")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def _box(stage, path, center, size, mat=None, collide=True, visible=True):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    c.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    if not visible:
        c.CreateVisibilityAttr("invisible")
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    return c


def _open_box(stage, root, center, outer, height, wall, mat, opening=None):
    cx, cy, cz = center
    lx, ly = outer
    _box(stage, f"{root}/bottom", (cx, cy, cz + wall / 2), (lx, ly, wall), mat)
    _box(stage, f"{root}/wall_n", (cx, cy + ly / 2 - wall / 2, cz + height / 2), (lx, wall, height), mat)
    _box(stage, f"{root}/wall_s", (cx, cy - ly / 2 + wall / 2, cz + height / 2), (lx, wall, height), mat)
    _box(stage, f"{root}/wall_e", (cx + lx / 2 - wall / 2, cy, cz + height / 2), (wall, ly, height), mat)
    _box(stage, f"{root}/wall_w", (cx - lx / 2 + wall / 2, cy, cz + height / 2), (wall, ly, height), mat)
    if opening is not None:
        ox, oy = opening
        top = cz + height + wall / 2
        _box(stage, f"{root}/lid_n", (cx, cy + (oy / 2 + ly / 2) / 2, top), (lx, ly / 2 - oy / 2, wall), mat)
        _box(stage, f"{root}/lid_s", (cx, cy - (oy / 2 + ly / 2) / 2, top), (lx, ly / 2 - oy / 2, wall), mat)
        _box(stage, f"{root}/lid_e", (cx + (ox / 2 + lx / 2) / 2, cy, top), (lx / 2 - ox / 2, oy, wall), mat)
        _box(stage, f"{root}/lid_w", (cx - (ox / 2 + lx / 2) / 2, cy, top), (lx / 2 - ox / 2, oy, wall), mat)


def _camera(stage, path, pos, target, fov_deg, resolution, up=(0, 0, 1)):
    cam = UsdGeom.Camera.Define(stage, path)
    w, h = resolution
    aperture_h = 20.955
    focal = aperture_h / (2 * math.tan(math.radians(fov_deg) / 2))
    cam.CreateHorizontalApertureAttr(aperture_h)
    cam.CreateVerticalApertureAttr(aperture_h * h / w)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 60.0))
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pos), Gf.Vec3d(*target), Gf.Vec3d(*up)).GetInverse()
    UsdGeom.Xformable(cam).AddTransformOp().Set(m)
    return cam


HUMANS_ROOT = "/World/Humans"
CARRY_ROOT = "/World/Carry"


def human_T(h):
    """World transform of a person's root: heading (facing direction) and an optional roll for lying down."""
    from scrubbench.utils.se3 import axis_angle, make_T

    R = axis_angle([0, 0, 1], math.radians(h.get("heading_deg", 0.0) + 90.0)) @ axis_angle([1, 0, 0], math.radians(h.get("roll_deg", 0.0)))
    return make_T(R, h["pos"])


def _humans(stage, lay, out):
    from scrubbench.humans.character import CharacterRig

    people = paths.isaac_assets() / "Isaac" / "People" / "Characters"
    for role, h in lay.cfg.get("humans", {}).items():
        asset = Path(h["character"]) if Path(h["character"]).is_absolute() else people / h["character"]
        if not asset.exists():
            print(f"[stage_builder] skipping {role}: {asset} not found (download the Isaac People pack)")
            continue
        root = f"{HUMANS_ROOT}/{role}"
        _xform(stage, root, T=human_T(h))
        stage.DefinePrim(f"{root}/character").GetReferences().AddReference(str(asset))
        stage.GetPrimAtPath(root).SetCustomDataByKey("scrubbench:role", role)
        if h.get("attire"):
            from scrubbench.humans import attire

            attire.apply(stage, f"{root}/character", asset, h["attire"])
        CharacterRig(stage, root).pose(h.get("pose", "idle"))


def _extras(stage, lay, mats, out):
    """Procedural instruments (syringe, ...) in their holders, and static equipment."""
    from scrubbench.scenes import props

    if not lay.extras() and not lay.cfg.get("equipment") and not lay.cfg.get("carry_objects"):
        return
    pm = props.materials(stage, _material)
    pm["steel"] = mats["steel"]
    for name, e in lay.extras().items():
        h = e["holder"]
        props.build_holder(stage, f"/World/Props/holder_{name}", pm, **h.get("params", {}))
        hT = lay.object_T(h.get("parent", "instrument_table")) @ _T(h["pos"], h.get("yaw", 0.0))
        _set_pose(stage, f"/World/Props/holder_{name}", hT)
        path = f"{INSTRUMENT_ROOT}/{name}"
        props.BUILDERS[e["builder"]](stage, path, pm, **e.get("params", {}))
        _set_pose(stage, path, lay.slot_T(name))
        prim = stage.GetPrimAtPath(path)
        prim.SetCustomDataByKey("scrubbench:type", "instrument")
        prim.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(24)
        prim.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
        _instrument_physics(stage, path, lay.instrument(name).mass if name in lay.instruments() else None)
    for name, e in lay.cfg.get("equipment", {}).items():
        path = f"/World/Props/{name}"
        props.BUILDERS[e["builder"]](stage, path, pm, **e.get("params", {}))
        _set_pose(stage, path, _T(e["pos"], e.get("yaw", 0.0)))
    for name, e in lay.cfg.get("carry_objects", {}).items():      # rigid objects a mobile robot picks up
        path = f"{CARRY_ROOT}/{name}"
        props.BUILDERS[e["builder"]](stage, path, pm, **e.get("params", {}))
        _set_pose(stage, path, _T(e["pos"], e.get("yaw", 0.0)))
        prim = stage.GetPrimAtPath(path)
        prim.SetCustomDataByKey("scrubbench:type", "carry_object")
        prim.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)


INSTRUMENT_PHYSICS = {"static_friction": 0.45, "dynamic_friction": 0.35, "restitution": 0.0,
                      "linear_damping": 0.4, "angular_damping": 1.5}


def _instrument_physics(stage, path, mass_kg):
    """Physics for a hand-held instrument: catalogue mass, stainless-steel friction with no bounce, and a little
    damping so a released instrument settles in the palm or tray instead of skidding or spinning away.
    (Plain attributes rather than PhysxSchema so the stage also builds outside Isaac.)"""
    from pxr import UsdShade

    k = INSTRUMENT_PHYSICS
    F, B, Tk = Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Bool, Sdf.ValueTypeNames.Token
    prim = stage.GetPrimAtPath(path)
    if mass_kg:
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass_kg))
    prim.AddAppliedSchema("PhysxRigidBodyAPI")
    prim.CreateAttribute("physxRigidBody:linearDamping", F).Set(k["linear_damping"])
    prim.CreateAttribute("physxRigidBody:angularDamping", F).Set(k["angular_damping"])
    mp = "/World/PhysicsMaterials/instrument_steel"
    if not stage.GetPrimAtPath(mp):
        m = UsdShade.Material.Define(stage, mp)
        pm = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
        pm.CreateStaticFrictionAttr(k["static_friction"])
        pm.CreateDynamicFrictionAttr(k["dynamic_friction"])
        pm.CreateRestitutionAttr(k["restitution"])
        m.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
        m.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Tk).Set("average")
        m.GetPrim().CreateAttribute("physxMaterial:restitutionCombineMode", Tk).Set("min")
    mat = UsdShade.Material(stage.GetPrimAtPath(mp))
    for c in Usd.PrimRange(prim):
        if c.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(c).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _T(pos, yaw=0.0):
    from scrubbench.utils.se3 import make_T, rot_z

    return make_T(rot_z(yaw), pos)


def _set_pose(stage, path, T):
    x = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    q = mat_to_quat_wxyz(T[:3, :3])
    x.ClearXformOpOrder()
    x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "pose").Set(Gf.Vec3d(*map(float, T[:3, 3])))
    x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "pose").Set(Gf.Quatd(float(q[0]), *map(float, q[1:])))


def _mount(cfg, lay):
    """Robot mount: the layout's robot.pedestal overrides the embodiment's mount."""
    m = dict(emb_spec.load(lay.embodiment).mount or {})
    m.update(cfg["robot"].get("pedestal", {}))
    m.setdefault("size", [0.22, 0.22])
    m.setdefault("colour", [0.75, 0.77, 0.8])
    return m


def build(layout_name="theatre_piper", out=None, with_room=True, station=None):
    lay = Layout(layout_name, station=station or "mayo_tray")
    cfg = lay.cfg
    out = Path(out or paths.build_dir() / "stages" / f"{layout_name}.usda")
    out.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(out)) if not out.exists() else Sdf.Layer.FindOrOpen(str(out))
    layer.Clear()
    wz_usd = paths.wardzero() / "hospital-sim-env" / "isaac" / "usd"
    if with_room:
        for name in cfg.get("wardzero_layers", []):
            f = wz_usd / WARDZERO_LAYERS[name]
            if f.exists():
                layer.subLayerPaths.append(os.path.relpath(f, out.parent))
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    if with_room:
        wing = stage.OverridePrim("/World/Wing")
        UsdGeom.Xformable(wing).ClearXformOpOrder()
        UsdGeom.Xformable(wing).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "wing").Set(Gf.Vec3d(*WING_OFFSET))
        for prop in lay.placements.get("remove_scene_props", []) + cfg.get("hide_props", []):
            stage.OverridePrim(f"/World/Wing/ORSuite/Props/{prop}").SetActive(False)

    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)

    mats = {
        "steel": _material(stage, "/World/Looks/steel", (0.72, 0.74, 0.76), 0.8, 0.3),
        "pedestal": _material(stage, "/World/Looks/pedestal", tuple(_mount(cfg, lay)["colour"]), 0.2, 0.5),
        "sharps": _material(stage, "/World/Looks/sharps", (0.85, 0.75, 0.1), 0.0, 0.6),
        "sharps_lid": _material(stage, "/World/Looks/sharps_lid", (0.75, 0.1, 0.1), 0.0, 0.6),
        "basket_sharp": _material(stage, "/World/Looks/basket_sharp", (0.2, 0.35, 0.75), 0.3, 0.5),
        "basket_blunt": _material(stage, "/World/Looks/basket_blunt", (0.2, 0.6, 0.35), 0.3, 0.5),
        "drape": _material(stage, "/World/Looks/drape", (0.15, 0.4, 0.55), 0.0, 0.9),
    }
    tb = cfg["theatre_bounds"]
    cx, cy = (tb[0][0] + tb[1][0]) / 2, (tb[0][1] + tb[1][1]) / 2
    _box(stage, "/World/Ground", (cx, cy, -0.05), (tb[1][0] - tb[0][0], tb[1][1] - tb[0][1], 0.1), visible=not with_room)

    for name in ("instrument_table", "tool_rack", "surgeon"):
        x = _xform(stage, f"/World/Theatre/{name}", T=lay.object_T(name))
        x.GetPrim().GetReferences().AddReference(os.path.relpath(paths.wardzero_objects() / "usd" / f"{name}.usd", out.parent))

    surgeon_usd = Usd.Stage.Open(str(paths.wardzero_objects() / "usd" / "surgeon.usd"))
    for prim in surgeon_usd.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            rel = str(prim.GetPath()).replace("/surgeon", "/World/Theatre/surgeon", 1)
            UsdPhysics.CollisionAPI.Apply(stage.OverridePrim(rel)).CreateCollisionEnabledAttr(False)
    UsdGeom.Scope.Define(stage, INSTRUMENT_ROOT)
    for name in lay.cat["labels"]:
        x = _xform(stage, f"{INSTRUMENT_ROOT}/{name}", T=lay.slot_T(name))
        x.GetPrim().GetReferences().AddReference(os.path.relpath(paths.wardzero_objects() / "usd" / f"{name}.usd", out.parent))
        x.GetPrim().SetCustomDataByKey("scrubbench:type", "instrument")
        rb = x.GetPrim()
        rb.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(24)
        rb.CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(4)
        rb.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(0.5)
        rb.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
        _instrument_physics(stage, f"{INSTRUMENT_ROOT}/{name}", lay.instrument(name).mass if name in lay.instruments() else None)

    r = cfg["robot"]
    emb = emb_spec.load(lay.embodiment)
    rp = robot_prim(emb.name)
    ped = _mount(cfg, lay)
    if ped.get("type", "pedestal") == "pedestal" and r["pos"][2] > 0:
        _box(stage, "/World/Robot/pedestal", (r["pos"][0], r["pos"][1], r["pos"][2] / 2), (ped["size"][0], ped["size"][1], r["pos"][2]), mats["pedestal"])
    x = _xform(stage, rp, pos=r["pos"], yaw=r["yaw"])
    x.GetPrim().GetReferences().AddReference(os.path.relpath(emb.asset_path(), out.parent))
    if emb.base_joints:
        # the asset pins its root body to the world with a body0-less fixed joint whose frame is in world
        # coordinates: move that anchor to the robot's pose in the layout, or the robot snaps to the origin
        for p in Usd.PrimRange(stage.GetPrimAtPath(rp)):
            if p.IsA(UsdPhysics.FixedJoint) and not UsdPhysics.Joint(p).GetBody0Rel().GetTargets():
                j = UsdPhysics.Joint(stage.OverridePrim(p.GetPath()))
                j.CreateLocalPos0Attr().Set(Gf.Vec3f(*map(float, r["pos"])))
                j.CreateLocalRot0Attr().Set(Gf.Quatf(math.cos(r["yaw"] / 2), 0.0, 0.0, math.sin(r["yaw"] / 2)))
    if emb.arm.get("kinematics"):
        sol = emb.arm.get("solver", {})
        root_link = stage.OverridePrim(f"{rp}/{emb.link_path(emb.arm['kinematics']['base_link'])}")
        root_link.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(sol.get("position_iterations", 32))
        root_link.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(sol.get("velocity_iterations", 4))
    if emb.gripper.get("finger_links"):
        fr = emb.gripper.get("pad_friction", {"static": 1.6, "dynamic": 1.4})
        grip = UsdShade.Material.Define(stage, "/World/Looks/finger_pad")
        pm = UsdPhysics.MaterialAPI.Apply(grip.GetPrim())
        pm.CreateStaticFrictionAttr(fr["static"])
        pm.CreateDynamicFrictionAttr(fr["dynamic"])
        pm.CreateRestitutionAttr(0.0)
        for f in emb.gripper["finger_links"]:
            fp = stage.OverridePrim(f"{rp}/{emb.link_path(f)}")
            UsdShade.MaterialBindingAPI.Apply(fp).Bind(grip, UsdShade.Tokens.strongerThanDescendants, "physics")

    st = cfg["station"]
    sx, sy, top = st["pos"][0], st["pos"][1], st["top"]
    variant = (station or "mayo_tray").split("+")[0]
    v = st["variants"][variant]
    if variant == "basin":
        _box(stage, "/World/Props/station_stand", (sx, sy, (top - 0.02) / 2), (*st["stand"], top - 0.02), mats["steel"])
        _open_box(stage, "/World/Props/basin", (sx, sy, top - 0.006), v["outer"], v["height"], 0.005, mats["steel"])
    elif variant == "sharps_container":
        h = v["height"]
        _box(stage, "/World/Props/station_stand", (sx, sy, (top) / 2), (*st["stand"], top), mats["steel"])
        _open_box(stage, "/World/Props/sharps_container", (sx, sy, top), v["outer"], h, 0.006, mats["sharps"], opening=v["opening"])
    elif variant != "basin":
        _box(stage, "/World/Props/station_stand", (sx, sy, (top - 0.02) / 2), (*st["stand"], top - 0.02), mats["steel"])
    if variant == "mayo_tray":
        _open_box(stage, "/World/Props/mayo_tray", (sx, sy, top - 0.006), v["size"], 0.02, 0.006, mats["steel"])
        _box(stage, "/World/Props/mayo_tray/drape", (sx, sy, top + 0.0005), (v["size"][0] - 0.02, v["size"][1] - 0.02, 0.001), mats["drape"], collide=False)
    if variant == "cleaning_baskets":
        span = max(abs(v[k]["offset"][0]) + v[k]["size"][0] / 2 for k in ("sharp", "blunt")) * 2 + 0.02
        depth = max(v[k]["size"][1] for k in ("sharp", "blunt")) + 0.02
        _box(stage, "/World/Props/basket_shelf", (sx, sy, top - 0.016), (span, depth, 0.008), mats["steel"])
        for k in ("sharp", "blunt"):
            b = v[k]
            _open_box(stage, f"/World/Props/basket_{k}", (sx + b["offset"][0], sy + b["offset"][1], top - 0.006), b["size"], 0.05, 0.005, mats[f"basket_{k}"])

    _extras(stage, lay, mats, out)
    _humans(stage, lay, out)
    for name in cfg.get("hide_objects", []):
        UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/Theatre/{name}")).MakeInvisible()

    for name, c in cfg["cameras"].items():
        if "link" in c:
            continue
        _camera(stage, f"/World/Cameras/{name}", c["pos"], c["target"], c["fov_deg"], c["resolution"])

    key = UsdLux.SphereLight.Define(stage, "/World/Lights/task_light")
    key.CreateIntensityAttr(60000.0)
    key.CreateRadiusAttr(0.15)
    UsdGeom.Xformable(key).AddTranslateOp().Set(Gf.Vec3d(23.9, -18.3, 2.6))
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/dome")
    dome.CreateIntensityAttr(250.0 if with_room else 1500.0)
    layer.Save()
    return out


if __name__ == "__main__":
    print(build())
