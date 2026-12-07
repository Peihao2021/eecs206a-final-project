"""MuJoCo/RGB-D regression for every stable stock and target orientation, and arbitrary-yaw mixed stock."""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from domino import assembly, generator, geometry as g, grasps, simsetup, structure
from domino.backends.sim import SimRobot
from domino.config import Config
from domino.executor import Executor
from domino.perception import Plane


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


def far_upright(cfg, verbose):
    # One measured gray post at the far side of the Baymax supply tray. Keep the
    # field joint window, hand-eye mount and tool length; the top pinch has no IK.
    cfg = cfg.copy({
        "workspace": {"table_z": -.2126, "supply": {"center": [.329, .794], "yaw_deg": -180},
                      "build": {"center": [-.017, .846], "yaw_deg": -179}},
        "robot": {"seed_q": [271.073, -115.499, -80.983, -74.332, 90.728, -179.574]},
        "camera": {"width": 1280, "height": 720, "fx": 923.54, "fy": 923.88, "cx": 634.35, "cy": 366.29,
                   "mount": {"xyz": [-.02824, .13369, .02073], "rpy": [-.00308, -.00695, -.00715]}},
        "gripper": {"closing_axis_deg": 90, "tcp_z_trim": .02209},
        "motion": {"guarded_place": True},
    })
    plane = Plane(np.array([.00540, .03101, .99950]), .18831)
    material = cfg.for_kind("thick")
    xy, heading = [.35345, .88842], np.radians(106.3)
    src = g.block_pose_on(plane.frame(xy, heading), "upright", material.dims)
    design = structure.make([("upright", 0, 0, 0)], cfg, kinds=["thick"])
    sim = SimRobot(cfg, [src], block_kinds=["thick"], table_plane=plane)
    try:
        logs = []
        ex = Executor(cfg, sim, log=logs.append, verify=True)
        top = grasps.grasps_for_target(material, "upright")
        assert not any(ex.world.ik(src @ gr.T_block_tcp) for gr in top if grasps.pick_ok(src, gr))
        ex.set_speed(.30)
        report = ex.run(design)
        sim.wait(.5)
        truth = assembly.target_poses(design, cfg, simsetup.true_build_frame(cfg, plane))
        errors = simsetup.placement_errors(truth, sim.block_poses())
        if verbose:
            print("\n".join(logs))
        assert report.ok and errors[0]["ok"] and any("'angled_upright'" in line for line in logs), (report.error, logs, errors)
        # Moving the same post beyond even the pitched IK envelope must still be rejected.
        far = g.block_pose_on(plane.frame([.55, 1.04], heading), "upright", material.dims)
        assert not any(ex.world.ik(far @ gr.T_block_tcp) for gr in grasps.angled_upright_grasps(material)
                       if grasps.pick_ok(far, gr))
        print(f"Far upright stock placed with a pitched wrist, {errors[0]['pos_mm']:.2f} mm centre error.", flush=True)
    finally:
        sim.close()

    # The same tray with six measured upright posts. A high pinch on the first
    # thick turnover lets it pivot in the jaws and hit the table before touch-down.
    plane = Plane(np.array([.00470661, .03116418, .9995032]), .18845611)
    stock = [("thick", .376655, .716809, .092531), ("thick", .375337, .799197, 1.716061),
             ("thin", .262820, .875662, 1.756834), ("thick", .353348, .888574, 1.869896),
             ("thin", .289663, .789580, 1.808472), ("thin", .281816, .691427, -1.616882)]
    design = structure.make([("flat", 0, 80, 20), ("upright", 0, 70, -20),
                             ("flat", 90, 80, 20), ("upright", 90, 82.5, 7.5),
                             ("flat", 0, -20, 0), ("upright", 90, -20, 0)], cfg,
                            kinds=["thick", "thin", "thick", "thick", "thin", "thin"])
    worst = upright_field_rollout(cfg, design, stock, plane, .30, verbose)
    print(f"Six upright field poses, guarded turnovers on table and stack: {worst:.2f} mm worst.")

    # Vary the yaw and centre of the lab stock to reproduce the reported final
    # side pick. With only three thick posts, the two uprights consume the inner
    # posts and the crest must be built using the one at the far edge of the tray.
    plane = Plane(np.array([.00471763, .03181255, .99948272]), .18786037)
    stock = [("thin", .21839, .80594, -.24763), ("thin", .24879, .69506, 1.28117),
             ("thin", .34694, .83058, 1.43604), ("thin", .34476, .74757, 2.69148),
             ("thin", .30794, .77139, 1.08804), ("thin", .29023, .89272, .58743),
             ("thick", .39015, .70801, 3.03874), ("thick", .41305, .78305, .57633),
             ("thick", .41989, .91065, .66771)]
    design = generator.preset("gate", cfg)
    worst = upright_field_rollout(cfg.copy({"motion": {"guarded_place": False}}), design, stock, plane, .60, verbose)
    print(f"Four-block Gate with only one outer thick post left for its crest: {worst:.2f} mm worst.")

    # Two near posts are straightforward upright picks. Four other thin posts
    # sit near the outer edge and have to supply two more uprights and the lintel.
    stock = [("thin", .245, .687, -2.60344), ("thin", .273, .758, -1.65367),
             ("thin", .356, .926, 1.89296), ("thin", .420, .928, .51624),
             ("thin", .453, .869, -2.55016), ("thin", .465, .946, -.42018),
             ("thick", .220, .835, -.13162), ("thick", .244, .920, -2.13792),
             ("thick", .368, .755, 1.47389)]
    worst = upright_field_rollout(cfg, generator.preset("pillars", cfg), stock, plane, .60, verbose)
    print(f"Seven-block Stonehenge with four thin posts near the tray edge: {worst:.2f} mm worst.")


def upright_field_rollout(cfg, design, stock, plane, speed, verbose):
    poses = [g.block_pose_on(plane.frame([x, y], angle), "upright", cfg.dims_for(kind)) for kind, x, y, angle in stock]
    kinds = [r[0] for r in stock]
    sim = SimRobot(cfg, poses, block_kinds=kinds, table_plane=plane)
    try:
        ex = Executor(cfg, sim, log=print if verbose else lambda _: None, verify=True)
        ex.set_speed(speed)
        report = ex.run(design)
        sim.wait(.6)
        truth = assembly.target_poses(design, cfg, simsetup.true_build_frame(cfg, plane))
        errors = simsetup.placement_errors(truth, sim.block_poses(), [b.kind for b in design.blocks], kinds)
        assert report.ok and all(e["ok"] for e in errors), (report.error, errors)
        return max(e["pos_mm"] for e in errors)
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
    ap.add_argument("--reach-only", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
    if args.reach_only:
        far_upright(cfg, args.verbose)
        return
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
            far_upright(cfg, args.verbose)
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
