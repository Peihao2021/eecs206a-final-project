"""./run.sh --selftest : is this machine ready?  Checks the environment and runs one simulated build."""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    t0 = time.time()
    from domino import scene as S
    gl = S.setup_gl()
    import cv2
    import mujoco
    import numpy as np

    from domino import assembly as A, generator as Gn, simsetup
    from domino.backends.ros import ros_available
    from domino.backends.sim import SimRobot
    from domino.config import Config, robot_name
    from domino.executor import Executor
    from domino.kinematics import UR

    print(f"python {sys.version.split()[0]} | mujoco {mujoco.__version__} | numpy {np.__version__} | opencv {cv2.__version__}")
    print(f"OpenGL backend: {gl}   ROS 2: {'found' if ros_available() else 'not found (simulation only)'}   "
          f"robot name: {robot_name()}   DISPLAY={os.environ.get('DISPLAY', '')}")
    ok = True
    if gl == "disabled":
        print("FAIL  no offscreen OpenGL (tried egl, glfw, osmesa) -> no simulated camera / video. "
              "Install libegl1 / libgl1 or run inside a desktop session.")
        return 1
    cfg = Config.load()
    ur = UR.from_config(cfg)
    q = cfg.seed_q
    sols = ur.ik(ur.fk(q), seed=q)
    good = bool(sols) and np.abs(sols[0] - q).max() < 1e-6
    print(f"{'ok  ' if good else 'FAIL'}  closed-form IK round trip")
    ok &= good
    s = Gn.preset("gate", cfg)
    verdict = Gn.check(s, cfg)
    print(f"{'ok  ' if verdict['ok'] else 'FAIL'}  assembly planner + physics check on preset 'gate' "
          f"(order {[p['block'] for p in verdict['plan'] or []]})")
    ok &= verdict["ok"]
    target_kinds = [b.kind or cfg.default_kind for b in s.blocks]
    kinds = simsetup.supply_kinds(cfg, min(sum(cfg.inventory.values()), 6), 1, target_kinds)
    sim = SimRobot(cfg, simsetup.random_supply(cfg, len(kinds), 1, kinds=kinds), block_kinds=kinds)
    ex = Executor(cfg, sim, log=lambda m: None, verify=True)
    rep = ex.run(s)
    sim.wait(0.5)
    errs = simsetup.placement_errors(A.target_poses(s, cfg), sim.block_poses(), target_kinds, kinds)
    sim.close()
    good = rep.ok and all(e["ok"] for e in errs)
    worst = max((e["pos_mm"] if e["pos_mm"] is not None else float("inf")) for e in errs)
    print(f"{'ok  ' if good else 'FAIL'}  full simulated build (scan -> plan -> upright / knock-down / side pick -> place): "
          f"{len(errs)} blocks, worst error {worst:.2f} mm, robot time {rep.robot_time:.0f} s {rep.error}")
    ok &= good
    print(f"\n{'ALL GOOD' if ok else 'SOMETHING FAILED'}  ({time.time() - t0:.1f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
