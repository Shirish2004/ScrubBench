"""Theatre attire for Isaac People characters: sterile gowns, scrub caps, masks and gloves.

The medical characters in the Isaac People pack wear a lab coat or grey scrubs. Surgical staff wear a
green (or blue) gown, a cap that covers the hair, a mask over nose and mouth, and gloves. This module
repaints the character's base-colour texture so the existing skinned meshes carry that attire, and
returns USD overrides (new texture, hidden accessories) for the stage builder to apply.

Regions are found from the meshes themselves, so they follow the skinning:
  * garments: every UV triangle of a garment mesh (labcoat -> gown, scrubs, sneakers -> shoe covers);
  * gloves:   skin triangles whose dominant joint is a hand or finger joint;
  * cap:      skin triangles bound to the head above the brow, or behind the ears (hair, bun);
  * mask:     skin triangles bound to the head/jaw in front of the ears, between chin and nose bridge.

The repainted textures are cached in assets/humans/attire/.
"""

from pathlib import Path

import numpy as np

from scrubbench import paths

OUT = paths.ASSETS / "humans" / "attire"

# Linear-ish sRGB colours of real theatre attire.
SURGICAL_GREEN = (64, 140, 112)
CEIL_BLUE = (84, 136, 178)
MASK_BLUE = (150, 196, 222)
GLOVE = (226, 214, 180)          # latex
GLOVE_BLUE = (120, 160, 220)     # nitrile
GOWN_BLUE = (150, 190, 220)      # patient gown

# attire name -> what to paint. Keys of "garments" are substrings of the garment mesh names.
ATTIRE = {
    "surgeon": {"garments": {"labcoat": SURGICAL_GREEN, "scrubs": SURGICAL_GREEN, "sneakers": (170, 196, 186)},
                "cap": SURGICAL_GREEN, "mask": MASK_BLUE, "gloves": GLOVE, "hide": ["stethoscope", "idbadge"]},
    "scrub_nurse": {"garments": {"labcoat": SURGICAL_GREEN, "scrubs": SURGICAL_GREEN, "sneakers": (170, 196, 186)},
                    "cap": SURGICAL_GREEN, "mask": MASK_BLUE, "gloves": GLOVE, "hide": ["stethoscope", "idbadge"]},
    "anaesthetist": {"garments": {"labcoat": CEIL_BLUE, "scrubs": CEIL_BLUE, "sneakers": (170, 186, 200)},
                     "cap": CEIL_BLUE, "mask": MASK_BLUE, "gloves": GLOVE_BLUE, "hide": ["labcoat", "idbadge"]},
    # not scrubbed in: navy scrubs, cap and mask, no sterile gown or gloves
    "circulating_nurse": {"garments": {"labcoat": (38, 52, 92), "scrubs": (38, 52, 92), "sneakers": (200, 205, 210)},
                          "cap": (38, 52, 92), "mask": MASK_BLUE, "hide": ["labcoat", "stethoscope", "idbadge"]},
    "patient": {"garments": {"shoes": (200, 210, 215), "": GOWN_BLUE},   # shoes -> grip socks
                "hide": ["idbadge", "stethoscope", "glasses", "bag"]},
}
HAND_JOINTS = ("Hand", "Thumb", "Index", "Mid", "Ring", "Pinky")
HEAD_JOINTS = ("Head", "FacialBone", "JawRoot", "UpperJaw", "Teeth", "Tongue", "Eye")
SKIN_TAG = "organic"


# ---- image io (cv2 in the pixi env, PIL inside Isaac Sim) ------------------------------------
def _read(path):
    try:
        import cv2

        im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        return im[..., [2, 1, 0] + ([3] if im.shape[2] == 4 else [])]
    except ImportError:
        from PIL import Image

        return np.array(Image.open(path))


def _write(path, im):
    """Write via a temporary file and rename, so a renderer never sees a half-written texture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    try:
        import cv2

        cv2.imwrite(str(tmp), im[..., [2, 1, 0] + ([3] if im.shape[2] == 4 else [])])
    except ImportError:
        from PIL import Image

        Image.fromarray(im).save(tmp)
    tmp.replace(path)


# ---- uv rasterisation ------------------------------------------------------------------------
def _raster(mask, tris_uv):
    """Fill UV triangles (N,3,2 in [0,1]) into a boolean mask, with one texel of padding."""
    H, W = mask.shape
    P = np.stack([tris_uv[..., 0] * W, (1.0 - tris_uv[..., 1]) * H], -1)
    for t in P:
        x0, y0 = np.floor(t.min(0)).astype(int) - 1
        x1, y1 = np.ceil(t.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        (ax, ay), (bx, by), (cx, cy) = t
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-9:
            continue
        l1 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / d
        l2 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / d
        pad = 1.5 / max(np.ptp(t[:, 0]), np.ptp(t[:, 1]), 1.0)
        inside = (l1 >= -pad) & (l2 >= -pad) & (1 - l1 - l2 >= -pad)
        mask[y0:y1 + 1, x0:x1 + 1] |= inside


def _mesh_tris(mesh):
    """Per-triangle point indices and UVs of a (triangulated by fan) UsdGeom.Mesh."""
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    from pxr import UsdGeom

    pvs = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvars()
    pv = next(p for p in pvs if p.GetTypeName().role == "TextureCoordinate" or p.GetPrimvarName().startswith("st"))
    uv = np.asarray(pv.Get(), float)
    uvi = np.asarray(pv.GetIndices()) if pv.IsIndexed() else None
    interp = pv.GetInterpolation()
    tri_p, tri_uv = [], []
    o = 0
    for c in counts:
        for k in range(1, c - 1):
            corners = [o, o + k, o + k + 1]
            tri_p.append(idx[corners])
            if interp == "faceVarying":
                u = uvi[corners] if uvi is not None else np.asarray(corners)
            else:
                u = uvi[idx[corners]] if uvi is not None else idx[corners]
            tri_uv.append(uv[u])
        o += c
    return np.asarray(tri_p), np.asarray(tri_uv)


def _recolour(img, mask, rgb, keep_shading=0.55):
    """Replace the colour inside mask, keeping the fabric's folds (luminance) as shading."""
    rgb3 = img[..., :3].astype(float)
    lum = rgb3 @ np.array([0.299, 0.587, 0.114]) / 255.0
    ref = np.median(lum[mask]) if mask.any() else 0.5
    shade = np.clip((1 - keep_shading) + keep_shading * lum / max(ref, 1e-3), 0.35, 1.35)
    new = np.clip(np.asarray(rgb, float)[None, None, :] * shade[..., None], 0, 255)
    rgb3[mask] = new[mask]
    img[..., :3] = rgb3.astype(np.uint8)


# ---- character analysis -------------------------------------------------------------------------
def _character(asset):
    from pxr import Usd, UsdGeom, UsdShade, UsdSkel

    stage = Usd.Stage.Open(str(asset))
    skel = next(p for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton))
    joints = [str(j).split("/")[-1] for j in UsdSkel.Skeleton(skel).GetJointsAttr().Get()]
    meshes = []
    for p in stage.Traverse():
        if not p.IsA(UsdGeom.Mesh):
            continue
        mat = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
        tex = None
        if mat:
            for s in Usd.PrimRange(mat.GetPrim()):
                a = s.GetAttribute("inputs:diffuse_texture")
                if a and a.Get():
                    tex = (s.GetPath(), a.Get().resolvedPath or str(Path(asset).parent / a.Get().path))
        meshes.append((p, mat, tex))
    return stage, joints, meshes


def _dominant_joint(mesh, joints):
    from pxr import UsdSkel

    b = UsdSkel.BindingAPI(mesh.GetPrim())
    ji = np.asarray(b.GetJointIndicesPrimvar().Get())
    jw = np.asarray(b.GetJointWeightsPrimvar().Get())
    n = b.GetJointIndicesPrimvar().GetElementSize()
    ji, jw = ji.reshape(-1, n), jw.reshape(-1, n)
    local = b.GetJointsAttr().Get()
    names = [str(j).split("/")[-1] for j in local] if local else joints
    return np.asarray([names[i] for i in ji[np.arange(len(ji)), jw.argmax(1)]])


def attire_texture(asset, attire):
    """Repaint the base-colour texture of ``asset`` for ``attire``; returns (texture path, overrides).

    overrides: {"texture_shaders": [shader paths in the character], "hide": [mesh paths]}, both relative to
    the character's default prim so they can be applied under any reference."""
    from pxr import UsdGeom

    spec = ATTIRE[attire]
    asset = Path(asset)
    stage, joints, meshes = _character(asset)
    root = stage.GetDefaultPrim().GetPath()
    textures = {t[1] for _, _, t in meshes if t}
    if len(textures) != 1:
        raise RuntimeError(f"{asset.name}: expected one shared base-colour texture, found {len(textures)}")
    src = Path(textures.pop())
    out = OUT / f"{asset.stem}__{attire}_BaseColor.png"
    rel = lambda p: str(p.MakeRelativePath(root))  # noqa: E731
    hide = [rel(p.GetPath()) for p, _, _ in meshes
            if any(h in p.GetName().lower() for h in spec.get("hide", []))]
    shaders = sorted({rel(t[0]) for _, _, t in meshes if t})
    over = {"texture_shaders": shaders, "hide": hide}
    if out.exists() and out.stat().st_mtime >= Path(__file__).stat().st_mtime:
        return out, over

    img = _read(src).copy()
    H, W = img.shape[:2]
    for p, _, _ in meshes:
        name = p.GetName().lower()
        if any(h in name for h in spec.get("hide", [])):
            continue
        mesh = UsdGeom.Mesh(p)
        tri_p, tri_uv = _mesh_tris(mesh)
        if SKIN_TAG not in name:
            for key, rgb in spec["garments"].items():
                if key in name and ("organic" not in name):
                    m = np.zeros((H, W), bool)
                    _raster(m, tri_uv)
                    _recolour(img, m, rgb)
                    break
            continue
        # skin: gloves, cap, mask from skinning and rest-pose geometry
        dom = _dominant_joint(mesh, joints)
        pts = np.asarray(mesh.GetPointsAttr().Get(), float)
        head = np.array([any(d.startswith(h) for h in HEAD_JOINTS) for d in dom])
        hand = np.array([any(d.startswith(h) or d[2:].startswith(h) for h in HAND_JOINTS) for d in dom])
        tri_dom_head = head[tri_p].sum(1) >= 2
        tri_dom_hand = hand[tri_p].sum(1) >= 2
        c = pts[tri_p].mean(1)
        hp = pts[head]
        z_lo, z_hi = hp[:, 2].min(), hp[:, 2].max()
        y_front, y_back = hp[:, 1].min(), hp[:, 1].max()          # the character faces -Y
        zh = (c[:, 2] - z_lo) / max(z_hi - z_lo, 1e-6)
        yf = (c[:, 1] - y_front) / max(y_back - y_front, 1e-6)
        eye = [i for i, j in enumerate(joints) if j.endswith("_Eye")]
        if spec.get("cap"):
            cap = tri_dom_head & ((zh > 0.70) | ((yf > 0.55) & (zh > 0.25)))
            m = np.zeros((H, W), bool)
            _raster(m, tri_uv[cap])
            _recolour(img, m, spec["cap"], keep_shading=0.35)
        if spec.get("mask"):
            mask = tri_dom_head & (zh > 0.12) & (zh < 0.52) & (yf < 0.42)
            m = np.zeros((H, W), bool)
            _raster(m, tri_uv[mask])
            _recolour(img, m, spec["mask"], keep_shading=0.25)
        if spec.get("gloves"):
            m = np.zeros((H, W), bool)
            _raster(m, tri_uv[tri_dom_hand])
            _recolour(img, m, spec["gloves"], keep_shading=0.4)
        del eye
    _write(out, img)
    return out, over


def apply(stage, character_root, asset, attire):
    """Point the character's shaders at the repainted texture and hide accessories, under a reference."""
    from pxr import Sdf, UsdGeom

    tex, over = attire_texture(asset, attire)
    for s in over["texture_shaders"]:
        prim = stage.OverridePrim(f"{character_root}/{s}")
        prim.CreateAttribute("inputs:diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex)))
    for h in over["hide"]:
        UsdGeom.Imageable(stage.OverridePrim(f"{character_root}/{h}")).MakeInvisible()
    return tex
