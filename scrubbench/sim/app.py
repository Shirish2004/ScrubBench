import os

from scrubbench import paths
from scrubbench.log import log


def launch(gui=False, live=False, width=1600, height=900):
    from isaacsim import SimulationApp

    assets = str(paths.isaac_assets())
    cfg = {"headless": not gui, "width": width, "height": height, "renderer": "RaytracedLighting",
           "extra_args": [f"--/persistent/isaac/asset_root/default={assets}",
                          f"--/persistent/isaac/asset_root/cloud={assets}",
                          "--/app/extensions/fsWatcherEnabled=0"]}
    app = SimulationApp(cfg)
    from isaacsim.core.experimental.utils.app import enable_extension

    for ext in ("isaacsim.core.simulation_manager", "omni.physics.tensors", "omni.physx.fabric"):
        try:
            enable_extension(ext)
        except Exception as exc:
            log("warn", f"cannot enable {ext}: {exc}")
    if live:
        enable_extension("isaacsim.code_editor.python_server")
        log("done", "live python server on 127.0.0.1:8226")
    try:
        version = open(os.path.join(paths.isaac_sim(), "VERSION")).read().strip()
    except OSError:
        version = "?"
    log("done", f"Isaac Sim {version} ({'gui' if gui else 'headless'})")
    return app, version
