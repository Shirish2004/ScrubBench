import math
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from scrubbench import paths
from scrubbench.scenes.layout import Layout
from scrubbench.utils.se3 import mat_to_quat_wxyz

WING_OFFSET = (17.93, -4.45, 0.0)
WARDZERO_LAYERS = {"or_suite": "or_suite.usd", "dressing_theatre": "dressing_theatre.usd",
                   "wing_shell": "wing_shell.usd", "lighting": "lighting.usd"}
ROBOT_PRIM = "/World/Robot/piper"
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


def build(layout_name="theatre_piper", out=None, with_room=True, station=None):
    lay = Layout(layout_name)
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
        "pedestal": _material(stage, "/World/Looks/pedestal", tuple(cfg["robot"]["pedestal"]["colour"]), 0.2, 0.5),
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
    for name in lay.instruments():
        x = _xform(stage, f"{INSTRUMENT_ROOT}/{name}", T=lay.slot_T(name))
        x.GetPrim().GetReferences().AddReference(os.path.relpath(paths.wardzero_objects() / "usd" / f"{name}.usd", out.parent))
        x.GetPrim().SetCustomDataByKey("scrubbench:type", "instrument")
        rb = x.GetPrim()
        rb.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(24)
        rb.CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(4)
        rb.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(0.5)
        rb.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)

    r = cfg["robot"]
    ped = r["pedestal"]
    _box(stage, "/World/Robot/pedestal", (r["pos"][0], r["pos"][1], r["pos"][2] / 2), (ped["size"][0], ped["size"][1], r["pos"][2]), mats["pedestal"])
    x = _xform(stage, ROBOT_PRIM, pos=r["pos"], yaw=r["yaw"])
    x.GetPrim().GetReferences().AddReference(os.path.relpath(paths.ASSETS / "robots" / "piper" / "piper_scrubbench.usda", out.parent))
    root_link = stage.OverridePrim(ROBOT_PRIM + "/Geometry/dummy_link/base_link")
    root_link.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(32)
    root_link.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(4)
    grip = UsdShade.Material.Define(stage, "/World/Looks/finger_pad")
    pm = UsdPhysics.MaterialAPI.Apply(grip.GetPrim())
    pm.CreateStaticFrictionAttr(1.6)
    pm.CreateDynamicFrictionAttr(1.4)
    pm.CreateRestitutionAttr(0.0)
    finger_root = ROBOT_PRIM + "/Geometry/dummy_link/base_link/link1/link2/link3/link4/link5/link6/gripper_base"
    for f in ("link7", "link8"):
        fp = stage.OverridePrim(f"{finger_root}/{f}")
        UsdShade.MaterialBindingAPI.Apply(fp).Bind(grip, UsdShade.Tokens.strongerThanDescendants, "physics")

    st = cfg["station"]
    sx, sy, top = st["pos"][0], st["pos"][1], st["top"]
    variant = station or "mayo_tray"
    v = st["variants"][variant]
    if variant == "sharps_container":
        h = v["height"]
        _box(stage, "/World/Props/station_stand", (sx, sy, (top) / 2), (*st["stand"], top), mats["steel"])
        _open_box(stage, "/World/Props/sharps_container", (sx, sy, top), v["outer"], h, 0.006, mats["sharps"], opening=v["opening"])
    else:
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
