"""MuJoCo/RGB-D regression for every stable stock and target orientation, and arbitrary-yaw mixed stock."""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from domino import assembly, geometry as g, simsetup, structure
from domino.backends.sim import SimRobot
from domino.config import Config
from domino.executor import Executor


ORIENTS = ("upright", "side", "flat")


def run(cfg, design, poses, kinds, verbose=False, measure_turn=False):
    sim = SimRobot(cfg, poses, block_kinds=kinds)
    try:
        logs = []
        def log(line):
            logs.append(line)
            if verbose:
                print(line, flush=True)
        ex = Executor(cfg, sim, log=log, verify=True)
        rotations = []
        if measure_turn:
            grip = sim.set_gripper
            picked = None
            def track(closed):
                nonlocal picked
                R = ex.world.fk(sim.get_q())[:3, :3].copy()
                if closed:
                    picked = R
                elif picked is not None:
                    rotations.append(np.degrees(g.rot_angle(picked, R)))
                    picked = None
                grip(closed)
            sim.set_gripper = track
        report = ex.run(design)
        sim.wait(0.5)
        errors = simsetup.placement_errors(assembly.target_poses(design, cfg), sim.block_poses(),
                                            [b.kind for b in design.blocks], kinds)
        msg = f"{report.error or 'ok'}, {report.robot_time:.1f} s, truth {errors}"
        assert report.ok and all(e["ok"] for e in errors), msg + "\n" + "\n".join(logs[-12:])
        if measure_turn:
            assert rotations and max(rotations) >= 87, (rotations, logs)
            msg += f", held TCP rotation {max(rotations):.1f} deg"
        return msg, logs
    finally:
        sim.close()


def crowded(cfg, seed, verbose):
    kinds = simsetup.supply_kinds(cfg, sum(cfg.inventory.values()), seed, ["thin", "thick", "thin"])
    design = structure.make([("upright", 90, -50, 0), ("upright", 90, 50, 0),
                             ("side", 0, -50, 0)], cfg, kinds=["thin", "thick", "thin"])
    poses = simsetup.random_supply(cfg, len(kinds), seed, ["flat"] * len(kinds), kinds=kinds)
    msg, logs = run(cfg, design, poses, kinds, verbose)
    assert any("staging supply" in line for line in logs)
    print(f"15 flat parts at arbitrary headings, two uprights and elevated side: {msg}", flush=True)

    # Two touching thin flat faces form a 50 x 50 mm contour. The separated material
    # can still be taken, while the joined silhouette must remain unavailable as stock.
    centre = np.array(cfg["workspace"]["supply"]["center"])
    poses = [g.block_pose("flat", 0, centre + [0, dy], cfg.table_z, cfg.dims_for("thin"))
             for dy in (-0.0125, 0.0125)]
    safe = g.block_pose("side", 0.65, centre + [0.093, 0], cfg.table_z, cfg.dims_for("thick"))
    sim = SimRobot(cfg, poses + [safe], block_kinds=["thin", "thin", "thick"])
    try:
        ex = Executor(cfg, sim, log=print if verbose else lambda _: None, verify=True)
        target = structure.make([("upright", 90, 0, 0)], cfg, kinds=["thick"])
        report = ex.run(target)
        assert report.ok and ex._unidentified and len(ex.supply) == 1, (report.error, ex.supply)
        actual = sim.block_poses()
        assert all(np.linalg.norm(actual[i][:3, 3] - poses[i][:3, 3]) < 0.001 for i in (0, 1))
        assert simsetup.placement_errors(assembly.target_poses(target, cfg), [actual[2]])[0]["ok"]
    finally:
        sim.close()
    print("Merged stock remained an occupied obstacle while the separate thick block was picked.", flush=True)


def blocked_turn(cfg):
    # Seed 100 ends with two uprights on a pair of stacked flat bearings.
    # The last thin block fits, but every tilted release intersects its thick neighbour.
    design = structure.make([("upright", 0, 40, 10), ("flat", 0, -60, 0), ("flat", 0, -60, 0),
                             ("upright", 90, -45, 0), ("upright", 0, -80, 0)], cfg,
                            kinds=["thick", "thin", "thin", "thick", "thin"])
    built = assembly.target_poses(design, cfg)[:4]
    kinds = [b.kind for b in design.blocks[:4]]
    sim = SimRobot(cfg, built, block_kinds=kinds)
    try:
        ex = Executor(cfg, sim)
        step, = assembly.plan_assembly(design, cfg, ex.gw, placed=set(range(4)))
        for i, (pose, kind) in enumerate(zip(built, kinds)):
            ex.slot_of[i] = i
            ex.world.set_block(i, pose, kind)
        assert not ex._place_options(step, "flat"), "obstructed tilted releases reached the full motion planner"
        assert ex._place_options(step, "upright"), "staging and re-grasping from above should be available"
        # If the thick neighbour is still on the supply tray, direct turning is feasible again.
        del ex.slot_of[3]
        ex.world.set_block(3, None)
        assert ex._place_options(step, "flat"), "an unobstructed turning grasp was discarded"
    finally:
        sim.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=("thin", "thick"))
    ap.add_argument("--source", choices=ORIENTS)
    ap.add_argument("--target", choices=ORIENTS)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--mixed-only", action="store_true")
    ap.add_argument("--crowded-only", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
    if args.crowded_only:
        blocked_turn(cfg)
        crowded(cfg, args.seed, args.verbose)
        return
    if not args.mixed_only:
        for k, source, target in itertools.product([args.kind] if args.kind else cfg.block_kinds,
                                                    [args.source] if args.source else ORIENTS,
                                                    [args.target] if args.target else ORIENTS):
            design = structure.make([(target, 90, 0, 0)], cfg, kinds=[k])
            pose = simsetup.random_supply(cfg, 1, args.seed, [source], kinds=[k])
            print(f"{k} {source} -> {target}", flush=True)
            msg, logs = run(cfg, design, pose, [k], args.verbose,
                            measure_turn=target == "upright" and source != target)
            if source != target and target == "upright":
                assert any("grasp 'turn'" in line or "staging supply" in line for line in logs)
            if {source, target} == {"flat", "side"}:
                assert any("staging supply" in line for line in logs)
            print(msg, flush=True)
    if not any((args.source, args.kind, args.target)):
        kinds = ["thin", "thin", "thick", "thick", "thin", "thick"]
        sources = ["flat", "side", "upright", "side", "upright", "flat"]
        design = structure.make([("upright", 90, -50, 0), ("upright", 90, 50, 0),
                                 ("flat", 90, -50, 0), ("flat", 90, 50, 0)],
                                cfg, kinds=["thin", "thick", "thin", "thick"])
        poses = simsetup.random_supply(cfg, len(kinds), args.seed, sources, kinds=kinds)
        msg, _ = run(cfg, design, poses, kinds, args.verbose)
        print(f"6 mixed arbitrary-yaw parts, 4-block structure: {msg}", flush=True)
        if not args.mixed_only:
            blocked_turn(cfg)
            crowded(cfg, args.seed, args.verbose)
            # Three touching supports under a pyramid must be filled from the centre
            # so small deliberate release gaps do not accumulate in one direction.
            from batch_test import one
            result = one(("preset", "pyramid", 1, True, {"block_set": "mixed", "_stock_pose": "mixed", "_verify": True}))
            assert result["ok"], result
            print(f"15-part pyramid, residual calibration and depth stress: {result['worst']:.2f} mm worst", flush=True)


if __name__ == "__main__":
    main()
