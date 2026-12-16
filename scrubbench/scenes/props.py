"""Procedural props: instruments and equipment that are not in the WardZero catalogue.

A layout lists them under ``extra_instruments`` (graspable rigid bodies with a holder they rest
in) or ``equipment`` (static set dressing). Each entry names a builder here plus its parameters.
Instruments follow the WardZero frame convention: origin at the bottom of the bounding box,
+Z along the length, the handle (the end the receiver takes) at the top.

To add a builder: write ``def build_<name>(stage, path, mats, **params) -> dict`` that authors the
prims under ``path`` and returns the catalogue entry (size_xyz_m, mass_kg, grasp z_range/site).
"""

from pxr import Gf, UsdGeom, UsdPhysics, UsdShade


def _cyl(stage, path, r, h, z0, mat, collide=True):
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(r)
    c.CreateHeightAttr(h)
    c.CreateAxisAttr("Z")
    c.AddTranslateOp().Set(Gf.Vec3d(0, 0, z0 + h / 2))
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(c.GetPrim())
    return c


def _cube(stage, path, size, z0, mat, collide=True, xy=(0.0, 0.0)):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(xy[0], xy[1], z0 + size[2] / 2))
    c.AddScaleOp().Set(Gf.Vec3f(*size))
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c


def _rigid(stage, path, mass, friction=(0.9, 0.8)):
    prim = stage.GetPrimAtPath(path)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
    pm = UsdShade.Material.Define(stage, f"{path}/Looks/PhysicsMaterial")
    api = UsdPhysics.MaterialAPI.Apply(pm.GetPrim())
    api.CreateStaticFrictionAttr(friction[0])
    api.CreateDynamicFrictionAttr(friction[1])
    api.CreateRestitutionAttr(0.0)
    for p in prim.GetAllChildren():
        if p.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(pm, UsdShade.Tokens.strongerThanDescendants, "physics")


def build_syringe(stage, path, mats, cap_len=0.028, barrel_len=0.085, barrel_r=0.0085, plunger_len=0.042,
                  mass=0.022, friction=(1.0, 0.9)):
    """10 ml syringe, capped needle down, plunger up. Collisions are boxes so the gripper gets flat contacts."""
    UsdGeom.Xform.Define(stage, path)
    z = 0.0
    _cyl(stage, f"{path}/visual_cap", 0.0045, cap_len, z, mats["syringe_cap"], collide=False)
    _cube(stage, f"{path}/col_cap", (0.009, 0.009, cap_len), z, None).CreateVisibilityAttr("invisible")
    z += cap_len
    _cyl(stage, f"{path}/visual_barrel", barrel_r, barrel_len, z, mats["syringe_barrel"], collide=False)
    _cube(stage, f"{path}/col_barrel", (2 * barrel_r, 2 * barrel_r, barrel_len), z, None).CreateVisibilityAttr("invisible")
    for i, frac in enumerate((0.25, 0.5, 0.75)):
        _cyl(stage, f"{path}/mark{i}", barrel_r + 0.0003, 0.0008, z + frac * barrel_len, mats["syringe_mark"], collide=False)
    z += barrel_len
    _cube(stage, f"{path}/flange", (0.032, 0.012, 0.003), z, mats["syringe_barrel"])
    z += 0.003
    _cyl(stage, f"{path}/visual_plunger", 0.004, plunger_len, z, mats["syringe_plunger"], collide=False)
    _cube(stage, f"{path}/col_plunger", (0.008, 0.008, plunger_len), z, None).CreateVisibilityAttr("invisible")
    z += plunger_len
    _cyl(stage, f"{path}/thumb_pad", 0.011, 0.003, z, mats["syringe_plunger"])
    _rigid(stage, path, mass, friction)
    from scrubbench.scenes.catalogue import syringe

    return syringe(cap_len, barrel_len, barrel_r, plunger_len, mass)


def build_holder(stage, path, mats, inner=(0.022, 0.022), height=0.04, wall=0.003, base=0.006):
    """Square cup an instrument stands in: a base plate and four walls."""
    UsdGeom.Xform.Define(stage, path)
    lx, ly = inner[0] + 2 * wall, inner[1] + 2 * wall
    _cube(stage, f"{path}/base", (lx + 0.02, ly + 0.02, base), 0.0, mats["steel"])
    for name, size, xy in (("n", (lx, wall, height), (0, ly / 2 - wall / 2)), ("s", (lx, wall, height), (0, -ly / 2 + wall / 2)),
                           ("e", (wall, ly, height), (lx / 2 - wall / 2, 0)), ("w", (wall, ly, height), (-lx / 2 + wall / 2, 0))):
        _cube(stage, f"{path}/wall_{name}", size, base, mats["steel"], xy=xy)
    return {"rest_z": base}


def build_box_equipment(stage, path, mats, size=(0.5, 0.5, 1.2), colour_key="equipment", screen=None):
    """Static box stand-in for large equipment (anaesthesia machine, ultrasound cart) with an optional screen."""
    UsdGeom.Xform.Define(stage, path)
    _cube(stage, f"{path}/body", size, 0.0, mats.get(colour_key, mats["steel"]))
    if screen:
        _cube(stage, f"{path}/screen", (0.02, screen[0], screen[1]), size[2] + 0.02, mats["screen"],
              xy=(size[0] / 2 - 0.01, 0.0))
    return {}


def build_instrument_tray(stage, path, mats, size=(0.40, 0.28), wall=0.03, thickness=0.006, handle=0.035,
                          mass=1.2, friction=(0.9, 0.8)):
    """Steel instrument tray with a rim and a handle tab at each short end (+-X). Origin at the bottom centre."""
    UsdGeom.Xform.Define(stage, path)
    lx, ly = size
    m = mats["steel"]
    _cube(stage, f"{path}/floor", (lx, ly, thickness), 0.0, m)
    for name, sz, xy in (("rim_n", (lx, 0.004, wall), (0, ly / 2 - 0.002)), ("rim_s", (lx, 0.004, wall), (0, -ly / 2 + 0.002)),
                         ("rim_e", (0.004, ly, wall), (lx / 2 - 0.002, 0)), ("rim_w", (0.004, ly, wall), (-lx / 2 + 0.002, 0))):
        _cube(stage, f"{path}/{name}", sz, thickness, m, xy=xy)
    for name, x in (("handle_e", lx / 2 + handle / 2), ("handle_w", -lx / 2 - handle / 2)):
        _cube(stage, f"{path}/{name}", (handle, 0.12, 0.004), wall + thickness - 0.004, m, xy=(x, 0))
    for i, (x, y) in enumerate(((-0.1, -0.05), (0.0, 0.05), (0.1, -0.03))):     # wrapped instrument packs
        _cube(stage, f"{path}/pack{i}", (0.09, 0.05, 0.02), thickness, mats["drape"], collide=False, xy=(x, y))
    _rigid(stage, path, mass, friction)
    return {"size_xyz_m": [lx + 2 * handle, ly, wall + thickness], "mass_kg": mass, "handle_offset": lx / 2 + handle / 2}


def build_portable_device(stage, path, mats, size=(0.36, 0.24, 0.15), handle=0.035, handle_z=0.065, mass=3.5,
                          friction=(0.9, 0.8)):
    """Portable medical unit (laptop-style point-of-care ultrasound / monitor in its carry case): a housing with a
    dark screen panel and keypad on top and a carry handle on each short side (+-X), at ``handle_z`` above the
    bottom. Origin at the bottom centre. Same handle convention as the instrument tray."""
    UsdGeom.Xform.Define(stage, path)
    lx, ly, lz = size
    _cube(stage, f"{path}/housing", (lx, ly, lz), 0.0, mats["equipment"])
    _cube(stage, f"{path}/bumper", (lx + 0.01, ly + 0.01, 0.02), 0.0, mats["screen"])
    _cube(stage, f"{path}/screen", (lx * 0.55, ly * 0.70, 0.004), lz, mats["screen"], collide=False, xy=(-lx * 0.15, 0))
    _cube(stage, f"{path}/keypad", (lx * 0.22, ly * 0.60, 0.004), lz, mats["keypad"], collide=False, xy=(lx * 0.30, 0))
    for name, sg in (("handle_e", 1.0), ("handle_w", -1.0)):
        _cube(stage, f"{path}/{name}", (handle, 0.12, 0.012), handle_z, mats["screen"], xy=(sg * (lx / 2 + handle / 2), 0))
        for k, y in enumerate((-0.055, 0.055)):     # posts joining the grip bar to the housing
            _cube(stage, f"{path}/{name}_post{k}", (handle, 0.01, 0.03), handle_z - 0.009, mats["screen"],
                  xy=(sg * (lx / 2 + handle / 2), y))
    _rigid(stage, path, mass, friction)
    return {"size_xyz_m": [lx + 2 * handle, ly, lz], "mass_kg": mass, "handle_offset": lx / 2 + handle / 2}


def build_side_table(stage, path, mats, top=(0.60, 0.45), height=0.85, leg=0.03):
    """Static stainless side table: top plate and four legs. Origin on the floor below the centre."""
    UsdGeom.Xform.Define(stage, path)
    lx, ly = top
    _cube(stage, f"{path}/top", (lx, ly, 0.02), height - 0.02, mats["steel"])
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        _cube(stage, f"{path}/leg{i}", (leg, leg, height - 0.02), 0.0, mats["steel"],
              xy=(sx * (lx / 2 - leg), sy * (ly / 2 - leg)))
    return {"top_z": height}


BUILDERS = {"syringe": build_syringe, "holder": build_holder, "box_equipment": build_box_equipment,
            "instrument_tray": build_instrument_tray, "side_table": build_side_table,
            "portable_device": build_portable_device}

COLOURS = {"syringe_barrel": ((0.92, 0.95, 0.97), 0.0, 0.15), "syringe_plunger": ((0.95, 0.95, 0.95), 0.0, 0.5),
           "syringe_cap": ((0.95, 0.55, 0.1), 0.0, 0.5), "syringe_mark": ((0.05, 0.05, 0.05), 0.0, 0.6),
           "equipment": ((0.82, 0.84, 0.86), 0.2, 0.5), "screen": ((0.02, 0.05, 0.08), 0.0, 0.2),
           "drape": ((0.15, 0.4, 0.55), 0.0, 0.9), "keypad": ((0.25, 0.45, 0.70), 0.1, 0.4)}


def materials(stage, make):
    return {k: make(stage, f"/World/Looks/{k}", rgb, m, r) for k, (rgb, m, r) in COLOURS.items()}
