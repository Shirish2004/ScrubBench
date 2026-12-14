import argparse
import sys

from isaacsim import SimulationApp

p = argparse.ArgumentParser()
p.add_argument("--gui", action="store_true")
p.add_argument("--steps", type=int, default=240)
a, _ = p.parse_known_args()
app = SimulationApp({"headless": not a.gui})

import numpy as np
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import DomeLight, GroundPlane
from isaacsim.core.experimental.prims import Articulation
from isaacsim.core.simulation_manager import SimulationManager

from scrubbench import paths

SimulationManager.setup_simulation(dt=1.0 / 120.0)
stage_utils.create_new_stage()
GroundPlane("/World/Ground")
DomeLight("/World/Dome").set_intensities(1500)
stage_utils.add_reference_to_stage(usd_path=str(paths.ASSETS / "robots/piper/piper_scrubbench.usda"), path="/World/piper")
app.update()
app_utils.play()
app.update()
arm = Articulation("/World/piper")
print("DOFS", arm.dof_names, arm.num_dofs, flush=True)
lim = arm.get_dof_limits()
print("LIMITS", [np.asarray(x.numpy()).round(3).tolist() for x in lim], flush=True)
from isaacsim.core.experimental.prims import RigidPrim
from scrubbench.embodiments.piper import PiperKinematics
arm.set_dof_gains(stiffnesses=np.array([[400.0] * 6 + [4000.0, 4000.0]]), dampings=np.array([[40.0] * 6 + [120.0, 120.0]]))
kin = PiperKinematics()
link6 = RigidPrim("/World/piper/Geometry/dummy_link/base_link/link1/link2/link3/link4/link5/link6")
for qt in ([0.3, 0.8, -0.8, 0.2, 0.3, 0.4], [-0.5, 1.2, -1.5, -0.4, -0.6, 1.0]):
    tgt = np.array([qt + [0.03, -0.03]])
    for i in range(a.steps):
        arm.set_dof_position_targets(tgt)
        app.update()
    q = arm.get_dof_positions().numpy()[0]
    _, T6 = kin.chain(q[:6])
    pos, quat = link6.get_world_poses()
    print("Q", np.round(q, 4).tolist(), flush=True)
    print("FK_LINK6", np.round(T6[:3, 3], 4).tolist(), "ISAAC_LINK6", np.round(pos.numpy()[0], 4).tolist(), np.round(quat.numpy()[0], 4).tolist(), flush=True)
    from scrubbench.utils.se3 import mat_to_quat_wxyz
    print("FK_QUAT", np.round(mat_to_quat_wxyz(T6[:3,:3]), 4).tolist(), flush=True)
poses = arm.get_world_poses()
print("ROOT", np.round(poses[0].numpy(), 3).tolist(), flush=True)
app.close()
