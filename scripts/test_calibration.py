"""Hand-eye calibration test in simulation: the true camera mount differs from the configured guess."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from domino import calibration as C, geometry as g  # noqa: E402
from domino.backends.sim import SimRobot  # noqa: E402
from domino.config import Config  # noqa: E402
from domino.executor import Executor  # noqa: E402

if __name__ == "__main__":
    cfg = Config.load(calib=None)
    worst = 0.0
    for case, (rot_deg, shift) in enumerate([((2.0, -1.5, 3.0), (0.004, -0.005, 0.003)),
                                              ((-4.0, 5.0, -8.0), (-0.012, 0.010, -0.008)),
                                              ((3.0, 3.0, 95.0), (0.03, 0.02, 0.01))]):
        T_true = cfg.T_flange_cam.copy()
        T_true[:3, :3] = T_true[:3, :3] @ g.rotvec_to_R(np.radians(rot_deg))
        T_true[:3, 3] += shift
        sim = SimRobot(cfg, [], T_flange_cam=T_true, tag={"id": 7, "size": 0.10, "xy": [0.56, 0.12], "yaw": 0.4})
        ex = Executor(cfg, sim, log=lambda m: None)
        t0 = time.time()
        res = C.run_handeye(ex, log=print, tag_size=None if case else 0.10)
        X = res["X"]
        dp = np.linalg.norm(X[:3, 3] - T_true[:3, 3]) * 1000
        da = np.degrees(g.rot_angle(X[:3, :3], T_true[:3, :3]))
        print(f"case {case}: translation error {dp:.2f} mm, rotation error {da:.3f} deg, tag size {res['tag']['size'] * 1000:.2f} mm, "
              f"table z {res['table_z'] * 1000:.2f} mm, {time.time() - t0:.1f} s wall, robot time {ex.robot_time:.0f} s\n")
        worst = max(worst, dp)
        sim.close()
    sys.exit(0 if worst < 2.5 else 1)
