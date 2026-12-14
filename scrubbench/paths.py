import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SCRUBBENCH_ROOT", PACKAGE.parent)).resolve()
SPECS = PACKAGE / "tasks" / "specs"
ASSETS = ROOT / "assets"


def _first(env, *candidates):
    if os.environ.get(env):
        return Path(os.environ[env]).expanduser().resolve()
    for c in candidates:
        c = Path(c).expanduser()
        if c.exists() and any(c.iterdir()):
            return c.resolve()
    return Path(candidates[0]).expanduser()


def wardzero():
    return _first("WARDZERO_ROOT", ROOT / "third_party" / "WardZero", ROOT.parent / "WardZero")


def mantf_g1_hospital():
    return _first("MANTF_G1_ROOT", ROOT / "third_party" / "mantf-g1-hospital", ROOT.parent / "mantf-g1-hospital")


def i4h_workflows():
    return _first("I4H_WORKFLOWS_ROOT", ROOT / "third_party" / "i4h-workflows", "~/i4h-workflows")


def isaac_sim():
    return _first("ISAAC_DIR", "~/isaacsim")


def isaac_assets():
    return _first("ISAAC_ASSET_ROOT", "~/isaacsim_assets/Assets/Isaac/6.0")


def data_root():
    return _first("SCRUBBENCH_DATA", ROOT / "data")


def build_dir():
    p = ROOT / "build"
    p.mkdir(exist_ok=True)
    return p


def wardzero_objects():
    return wardzero() / "hospital-sim-env" / "objects"
