"""URDF -> USD with the Isaac Sim 6.2 URDF importer (the conversion used for assets/robots/piper).

    scrubbench convert-urdf --urdf path/robot.urdf --out assets/robots/<name> [--floating-base] [--robot-type Humanoid]
"""
import argparse
import shutil
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--urdf", required=True)
p.add_argument("--out", required=True, help="folder that receives <name>.usda and payloads/")
p.add_argument("--floating-base", action="store_true", help="humanoids and mobile bases (default: fixed base)")
p.add_argument("--robot-type", default="Manipulator")
p.add_argument("--merge-fixed-joints", action="store_true")
a, _ = p.parse_known_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
from isaacsim.core.experimental.utils.app import enable_extension

for e in ("isaacsim.asset.importer.urdf", "isaacsim.robot.schema"):
    enable_extension(e)
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

out = Path(a.out).resolve()
tmp = out.parent / f".{out.name}_import"
cfg = URDFImporterConfig(urdf_path=str(Path(a.urdf).resolve()), usd_path=str(tmp), fix_base=not a.floating_base,
                         merge_fixed_joints=a.merge_fixed_joints, robot_type=a.robot_type,
                         joint_drive_type="force", joint_target_type="position")
res = Path(URDFImporter(cfg).import_urdf())
out.mkdir(parents=True, exist_ok=True)
for f in res.parent.iterdir():
    dest = out / f.name
    if dest.exists():
        shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
    shutil.move(str(f), dest)
(out / "urdf").mkdir(exist_ok=True)
shutil.copy(a.urdf, out / "urdf" / Path(a.urdf).name)
shutil.rmtree(tmp, ignore_errors=True)
print(f"wrote {out / res.name}; set asset: and urdf: in the robot config to these files")
app.close()
