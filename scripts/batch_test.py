"""Regression / robustness sweep in simulation (many structures x supply layouts, in parallel).

    python scripts/batch_test.py                 # all presets + 16 random structures, perfect calibration
    python scripts/batch_test.py --stress        # + residual calibration errors and noisier depth

--stress makes the robot's *belief* differ from the simulated truth the way a real setup does after
calibration: camera mount off by ~0.9 mm / 0.17 deg (about twice the aim error that
scripts/test_calibration.py measures after the spin-checked calibration), gripper 1 mm longer/shorter
than believed, 3x depth noise, and a table that is tilted 0.2-0.9 deg with respect to the robot base.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _parse(sets):
    """['motion.place_drop=0.002', ...] -> nested override dict"""
    out = {}
    for item in sets or []:
        key, val = item.split("=", 1)
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass
        d = out
        parts = key.split(".")
        for k in parts[:-1]:
            d = d.setdefault(k, {})
        d[parts[-1]] = val
    return out


def one(job):
    kind, name, seed, stress, over = job
    import numpy as np

    from domino import assembly as A, generator as Gn, geometry as g, simsetup
    from domino.backends.sim import SimRobot
    from domino.config import Config
    from domino.executor import Executor
    t0 = time.time()
    try:
        cfg = Config.load(calib=None, overrides=over)
        s = Gn.preset(name, cfg) if kind == "preset" else Gn.random_structure(cfg, None, seed)
        truth = cfg
        T_cam = None
        plane = None
        if stress:
            parts = ("cam", "trim", "noise", "friction", "tilt") if stress is True else tuple(stress)
            rng = np.random.default_rng(1000 + seed)
            # always draw every random number so that each factor is identical across ablations
            r_rot, r_tr = rng.normal(0, 0.1, 3), rng.normal(0, 0.0005, 3)
            r_trim, r_mu = float(rng.uniform(-0.001, 0.001)), float(rng.uniform(0.3, 0.55))
            r_tilt, r_dir = float(rng.uniform(0.2, 0.9)), float(rng.uniform(0, 2 * np.pi))
            if "cam" in parts:
                T_cam = cfg.T_flange_cam.copy()
                T_cam[:3, :3] = T_cam[:3, :3] @ g.rotvec_to_R(np.radians(r_rot))
                T_cam[:3, 3] += r_tr
            ov = {}
            if "trim" in parts:
                ov["gripper"] = {"tcp_z_trim": r_trim}
            if "noise" in parts:
                ov["perception"] = {"depth_noise": cfg["perception"]["depth_noise"] * 3, "edge_dropout": 2}
            if "friction" in parts:
                ov["block"] = {"friction": r_mu}
            truth = cfg.copy(ov)
            if "tilt" in parts:
                plane = simsetup.tilted_table(truth, r_tilt, r_dir)
        target_kinds = [b.kind or cfg.default_kind for b in s.blocks]
        if over.get("_stock_pose") == "design":
            # every block already rests as in the structure, laid out in rows by hand, one spare of each sort
            stock = simsetup.design_stock(truth, s.blocks)
            kinds = [kind for kind, _ in stock]
            supply = simsetup.design_supply(truth, stock, seed * 7 + 1, plane=plane)
        else:
            kinds = simsetup.supply_kinds(truth, sum(truth.inventory.values()), seed * 7 + 1, target_kinds)
            orients = simsetup.supply_orients(len(kinds), seed * 7 + 1, over.get("_stock_pose", "upright"))
            supply = simsetup.random_supply(truth, len(kinds), seed * 7 + 1, plane=plane, kinds=kinds, orients=orients)
        sim = SimRobot(truth, supply, T_flange_cam=T_cam, table_plane=plane, block_kinds=kinds)
        log = []
        ex = Executor(cfg, sim, log=log.append, verify=bool(over.get("_verify")))
        try:
            start = sim.d.time
            rep = ex.run(s)
            elapsed = sim.d.time - start
            sim.wait(0.5)
            errs = simsetup.placement_errors(A.target_poses(s, truth, simsetup.true_build_frame(truth, plane)),
                                             sim.block_poses(), target_kinds, kinds)
        finally:
            sim.close()
        ok = rep.ok and all(e["ok"] for e in errs)
        worst = max((e["pos_mm"] for e in errs if e["pos_mm"] is not None), default=0.0)
        bad = [f"#{e['block']} missing material" if e["pos_mm"] is None
               else f"#{e['block']} {e['pos_mm']:.2f} mm / {e['ang_deg']:.2f} deg" for e in errs if not e["ok"]]
        err = rep.error or ", ".join(bad)
        return dict(name=f"{name if kind == 'preset' else 'random'}#{seed}", n=len(s.blocks), ok=ok, worst=worst,
                    err=err, robot=rep.robot_time, elapsed=elapsed, wall=time.time() - t0,
                    orients="".join(b.orient[0] for b in s.blocks))
    except Exception as e:  # noqa: BLE001
        import traceback
        return dict(name=f"{name}#{seed}", n=0, ok=False, worst=0, err=f"EXC {e!r} {traceback.format_exc()[-300:]}",
                    robot=0, elapsed=0, wall=time.time() - t0, orients="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stress", nargs="?", const="all", default=None,
                    help="'all' (default) or a comma list out of cam,trim,noise,friction,tilt")
    ap.add_argument("--preset", action="append", help="run only these presets (repeatable)")
    ap.add_argument("--random", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=2, help="supply layouts per preset")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--set", action="append", help="config override, e.g. --set motion.place_drop=0.002")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--verify", action="store_true", help="check every block after placing it (as on the real robot)")
    ap.add_argument("--stock-pose", choices=("mixed", "upright", "side", "flat", "design"), default="upright",
                    help="'design': each block already rests as in the structure (use with --set 'motion.routes=[\"same\"]')")
    a = ap.parse_args()
    from domino import generator as Gn
    over = _parse(a.set)
    over["_stock_pose"] = a.stock_pose
    if a.verify:
        over["_verify"] = True
    stress = None if a.stress is None else True if a.stress == "all" else a.stress.split(",")
    from domino.config import Config
    available = Gn.presets(Config.load(calib=None, overrides=over))
    presets = a.preset or list(available)
    if any(n not in available for n in presets):
        ap.error(f"available presets: {', '.join(available)}")
    jobs = [("preset", n, sd, stress, over) for n in presets for sd in range(a.seeds)]
    jobs += [("random", "random", 100 + k, stress, over) for k in range(a.random)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(one, jobs))
    res.sort(key=lambda r: (r["ok"], r["name"]))
    for r in res:
        if a.quiet and r["ok"]:
            continue
        print(f"{'ok  ' if r['ok'] else 'FAIL'} {r['name']:18s} n={r['n']:2d} [{r['orients']:10s}] worst {r['worst']:5.2f} mm  "
              f"motion {r['robot']:5.1f}s  sim elapsed {r['elapsed']:5.1f}s  {r['err'][:150]}")
    n_ok = sum(r["ok"] for r in res)
    print(f"\n{n_ok}/{len(res)} succeeded  ({'stress' if a.stress else 'nominal'})  wall {time.time() - t0:.0f}s")
    sys.exit(0 if n_ok == len(res) else 1)
