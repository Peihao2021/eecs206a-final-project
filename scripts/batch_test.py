"""Regression / robustness sweep in simulation (many structures x supply layouts, in parallel).

    python scripts/batch_test.py                 # all presets + 16 random structures, perfect calibration
    python scripts/batch_test.py --stress        # + residual calibration errors and noisier depth

--stress makes the robot's *belief* differ from the simulated truth the way a real setup does after
calibration: camera mount off by ~1.5 mm / 0.3 deg, gripper 1 mm longer/shorter than believed,
3x depth noise.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def one(job):
    kind, name, seed, stress = job
    import numpy as np

    from domino import assembly as A, generator as Gn, geometry as g, simsetup
    from domino.backends.sim import SimRobot
    from domino.config import Config
    from domino.executor import Executor
    t0 = time.time()
    try:
        cfg = Config.load(calib=None)
        s = Gn.preset(name, cfg) if kind == "preset" else Gn.random_structure(cfg, None, seed)
        truth = cfg
        T_cam = None
        if stress:
            rng = np.random.default_rng(1000 + seed)
            T_cam = cfg.T_flange_cam.copy()
            T_cam[:3, :3] = T_cam[:3, :3] @ g.rotvec_to_R(np.radians(rng.normal(0, 0.2, 3)))
            T_cam[:3, 3] += rng.normal(0, 0.0009, 3)
            truth = cfg.copy({"gripper": {"tcp_z_trim": float(rng.uniform(-0.001, 0.001))},
                              "perception": {"depth_noise": cfg["perception"]["depth_noise"] * 3, "edge_dropout": 2},
                              "block": {"friction": float(rng.uniform(0.3, 0.55))}})
        supply = simsetup.random_supply(truth, 10, seed * 7 + 1)
        sim = SimRobot(truth, supply, T_flange_cam=T_cam)
        log = []
        ex = Executor(cfg, sim, log=log.append)
        rep = ex.run(s)
        sim.wait(0.5)
        errs = simsetup.placement_errors(A.target_poses(s, truth), sim.block_poses()) if rep.ok else []
        sim.close()
        ok = rep.ok and all(e["ok"] for e in errs)
        worst = max((e["pos_mm"] for e in errs), default=0.0)
        err = rep.error or ("" if ok else f"misplaced: {[(e['block'], round(e['pos_mm'], 1)) for e in errs if not e['ok']]}")
        return dict(name=f"{name if kind == 'preset' else 'random'}#{seed}", n=len(s.blocks), ok=ok, worst=worst,
                    err=err, robot=rep.robot_time, wall=time.time() - t0,
                    orients="".join(b.orient[0] for b in s.blocks))
    except Exception as e:  # noqa: BLE001
        import traceback
        return dict(name=f"{name}#{seed}", n=0, ok=False, worst=0, err=f"EXC {e!r} {traceback.format_exc()[-300:]}",
                    robot=0, wall=time.time() - t0, orients="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--random", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=2, help="supply layouts per preset")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    from domino import generator as Gn
    jobs = [("preset", n, sd, a.stress) for n in Gn.PRESETS for sd in range(a.seeds)]
    jobs += [("random", "random", 100 + k, a.stress) for k in range(a.random)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(one, jobs))
    res.sort(key=lambda r: (r["ok"], r["name"]))
    for r in res:
        print(f"{'ok  ' if r['ok'] else 'FAIL'} {r['name']:18s} n={r['n']:2d} [{r['orients']:10s}] worst {r['worst']:5.2f} mm  "
              f"robot {r['robot']:4.0f}s  {r['err'][:150]}")
    n_ok = sum(r["ok"] for r in res)
    print(f"\n{n_ok}/{len(res)} succeeded  ({'stress' if a.stress else 'nominal'})  wall {time.time() - t0:.0f}s")
    sys.exit(0 if n_ok == len(res) else 1)
