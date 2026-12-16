"""Domain randomisation for synthetic data generation: per-episode variation of what the cameras see,
seeded so every episode is reproducible.

Randomised (each can be switched off in the ``dr`` dict):

* ``lights``: intensity scale and colour temperature of every UsdLux light (theatre lamps, room lights);
* ``cameras``: small position / aim jitter of the fixed cameras (scene, overview): the wrist camera is left alone;
* ``materials``: tint of the drape, sharps bin and basket materials and of the robot pedestal;

The applied values are returned and stored in the episode's meta.json (``domain_randomization``).
Use ``collect.py --dr`` or ``"dr": true`` in a dev job; ``--dr-strength`` scales every range (default 1).
"""

import numpy as np

DEFAULT = {"lights": True, "cameras": True, "materials": True, "strength": 1.0}
TINTABLE = ("/World/Looks/drape", "/World/Looks/pedestal", "/World/Looks/basket_sharp", "/World/Looks/basket_blunt")


def _kelvin_rgb(k):
    """Approximate RGB of a black body at k kelvin (Tanner Helland's fit), 0..1."""
    t = k / 100.0
    r = 1.0 if t <= 66 else np.clip(1.292936 * (t - 60) ** -0.1332047, 0, 1)
    g = np.clip(0.3900816 * np.log(t) - 0.6318414, 0, 1) if t <= 66 else np.clip(1.1298909 * (t - 60) ** -0.0755148, 0, 1)
    b = 1.0 if t >= 66 else (0.0 if t <= 19 else np.clip(0.5432068 * np.log(t - 10) - 1.1962541, 0, 1))
    return np.array([r, g, b], float)


class Randomizer:
    def __init__(self, stage, cams=None, cfg=None):
        from pxr import UsdLux

        self.stage = stage
        self.cfg = {**DEFAULT, **(cfg or {})}
        self.cams = cams or {}
        self._base = {}
        for prim in stage.Traverse():
            if prim.HasAPI(UsdLux.LightAPI) or prim.IsA(UsdLux.BoundableLightBase) or prim.IsA(UsdLux.NonboundableLightBase):
                L = UsdLux.LightAPI(prim)
                self._base[("light", str(prim.GetPath()))] = (L.GetIntensityAttr().Get() or 1.0,
                                                              tuple(L.GetColorAttr().Get() or (1, 1, 1)))
        for path in TINTABLE:
            sh = stage.GetPrimAtPath(path + "/Shader")
            if sh and sh.GetAttribute("inputs:diffuseColor"):
                self._base[("mat", path)] = tuple(sh.GetAttribute("inputs:diffuseColor").Get())
        for name, path in self.cams.items():
            from pxr import UsdGeom

            xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            self._base[("cam", name)] = np.array(xf.ComputeLocalToWorldTransform(0)).T

    def apply(self, rng):
        from pxr import Gf, UsdGeom, UsdLux

        c, s = self.cfg, float(self.cfg["strength"])
        out = {}
        if c["lights"]:
            scale = float(np.exp(rng.normal(0, 0.25 * s)))
            kelvin = float(np.clip(rng.normal(5200, 900 * s), 3000, 7500))
            tint = _kelvin_rgb(kelvin) / _kelvin_rgb(6500)
            n = 0
            for (kind, path), base in self._base.items():
                if kind != "light":
                    continue
                L = UsdLux.LightAPI(self.stage.GetPrimAtPath(path))
                L.GetIntensityAttr().Set(float(base[0]) * scale * float(np.exp(rng.normal(0, 0.08 * s))))
                L.GetColorAttr().Set(Gf.Vec3f(*np.clip(np.asarray(base[1]) * tint / tint.max(), 0, 1)))
                n += 1
            out["lights"] = {"count": n, "intensity_scale": round(scale, 3), "kelvin": round(kelvin)}
        if c["materials"]:
            out["materials"] = {}
            for (kind, path), base in self._base.items():
                if kind != "mat":
                    continue
                col = np.clip(np.asarray(base) * np.exp(rng.normal(0, 0.15 * s, 3)), 0, 1)
                self.stage.GetPrimAtPath(path + "/Shader").GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(*col))
                out["materials"][path.rsplit("/", 1)[-1]] = np.round(col, 3).tolist()
        if c["cameras"]:
            from scrubbench.utils.se3 import axis_angle

            out["cameras"] = {}
            for (kind, name), T0 in self._base.items():
                if kind != "cam":
                    continue
                dp = rng.normal(0, 0.03 * s, 3)
                ax = rng.normal(0, 1, 3)
                ang = float(np.radians(rng.normal(0, 1.5 * s)))
                T = T0.copy()
                T[:3, 3] += dp
                T[:3, :3] = axis_angle(ax / np.linalg.norm(ax), ang) @ T[:3, :3]
                xf = UsdGeom.Xformable(self.stage.GetPrimAtPath(self.cams[name]))
                xf.ClearXformOpOrder()
                xf.AddTransformOp().Set(Gf.Matrix4d(*T.T.ravel().tolist()))
                out["cameras"][name] = {"offset_m": np.round(dp, 4).tolist(), "rot_deg": round(np.degrees(ang), 2)}
        return out

    def restore(self):
        from pxr import Gf, UsdGeom, UsdLux

        for (kind, key), base in self._base.items():
            if kind == "light":
                L = UsdLux.LightAPI(self.stage.GetPrimAtPath(key))
                L.GetIntensityAttr().Set(float(base[0]))
                L.GetColorAttr().Set(Gf.Vec3f(*base[1]))
            elif kind == "mat":
                self.stage.GetPrimAtPath(key + "/Shader").GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(*base))
            elif kind == "cam":
                xf = UsdGeom.Xformable(self.stage.GetPrimAtPath(self.cams[key]))
                xf.ClearXformOpOrder()
                xf.AddTransformOp().Set(Gf.Matrix4d(*base.T.ravel().tolist()))
