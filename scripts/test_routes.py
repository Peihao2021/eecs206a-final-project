"""Permitted pick routes (motion.routes): the executor takes each block by the first permitted route in a
fixed order and never by another one.

    .venv/bin/python scripts/test_routes.py

    direct     stock laid out as the design needs it, routes [same]: only top-down picks, nothing is knocked or turned
    short      routes [same] but every block stands: the run stops before the first pick and says what to put down
    knock      routes [same, knock], every block stands: lying targets come from a knock-down, never from a turn
    all        nothing configured: every route stays available, as before
    angled     routes [same], the only post stands where no top-down pick reaches: it is left alone (all routes: angled pick)
    far        routes [same], the only lying block is out of reach: the run stops before the first pick and names it;
               no standing block is knocked or turned instead
    staging    routes [same, knock], the only standing block is beyond top-down reach: it is not carried off with a pitched wrist
"""
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("DOMINO_BLOCKS", "mixed")

from domino import assembly as A, generator as Gn, geometry as g, simsetup, structure as St  # noqa: E402
from domino.backends.sim import SimRobot  # noqa: E402
from domino.config import Config  # noqa: E402
from domino.executor import ROUTES, Executor, SupplyBlock, TaskError  # noqa: E402


def build(preset: str, routes, stock_pose: str, seed: int = 1):
    over = {"motion": {"routes": routes}} if routes else {}
    cfg = Config.load(calib=None, overrides=over)
    s = Gn.preset(preset, cfg)
    targets = [b.kind or cfg.default_kind for b in s.blocks]
    if stock_pose == "design":
        stock = simsetup.design_stock(cfg, s.blocks)
        kinds = [kind for kind, _ in stock]
        supply = simsetup.design_supply(cfg, stock, seed)
    else:
        kinds = simsetup.supply_kinds(cfg, sum(cfg.inventory.values()), seed, targets)
        supply = simsetup.random_supply(cfg, len(kinds), seed, kinds=kinds, orients=[stock_pose] * len(kinds))
    sim = SimRobot(cfg, supply, block_kinds=kinds)
    closes = []
    set_gripper = sim.set_gripper
    sim.set_gripper = lambda closed, *a, **k: (closes.append(closed), set_gripper(closed, *a, **k))[1]
    log = []
    ex = Executor(cfg, sim, log=log.append, verify=True)
    try:
        rep = ex.run(s)
        sim.wait(0.5)
        errs = simsetup.placement_errors(A.target_poses(s, cfg), sim.block_poses(), targets, kinds)
    finally:
        sim.close()
    grasps = Counter(line.split("grasp '")[1].split("'")[0] for line in log if "plan: supply" in line)
    return rep, errs, grasps, log, sum(closes)


# The Baymax station of 7 Dec: table 213 mm below the base, supply area 0.63-1.10 m from the base.
LAB = {"workspace": {"table_z": -.2126, "supply": {"center": [.329, .794], "yaw_deg": -180},
                     "build": {"center": [-.017, .846], "yaw_deg": -179}},
       "robot": {"seed_q": [271.073, -115.499, -80.983, -74.332, 90.728, -179.574]},
       "camera": {"width": 1280, "height": 720, "fx": 923.54, "fy": 923.88, "cx": 634.35, "cy": 366.29,
                  "mount": {"xyz": [-.02824, .13369, .02073], "rpy": [-.00308, -.00695, -.00715]}},
       "gripper": {"closing_axis_deg": 90, "tcp_z_trim": .02209}}


def lab_scene(design, kinds, stock, routes):
    """``stock``: (kind, resting pose, x, y, heading in degrees) in the Baymax geometry."""
    cfg = Config.load(calib=None, overrides={**LAB, "motion": {"routes": routes}} if routes else LAB)
    s = St.make(design, cfg, "routes", kinds=kinds)
    supply = [g.block_pose(orient, np.radians(yaw), (x, y), cfg.table_z, cfg.dims_for(kind))
              for kind, orient, x, y, yaw in stock]
    sim = SimRobot(cfg, supply, block_kinds=[item[0] for item in stock])
    closes = []
    set_gripper = sim.set_gripper
    sim.set_gripper = lambda closed, *a, **k: (closes.append(closed), set_gripper(closed, *a, **k))[1]
    log = []
    ex = Executor(cfg, sim, log=log.append, verify=True)
    try:
        rep = ex.run(s)
    finally:
        sim.close()
    grasps = Counter(line.split("grasp '")[1].split("'")[0] for line in log if "plan: supply" in line)
    return rep, grasps, log, sum(closes)


def test_shortfall_matching():
    cfg = Config.load(calib=None)
    ex = Executor.__new__(Executor)
    ex.mo = dict(cfg["motion"], routes=["same"])
    ex.supply = [SupplyBlock(i, orient, None, kind=kind) for i, (kind, orient) in enumerate(
        [("thick", "upright"), ("thick", "upright"), ("thin", "upright"), ("thin", "flat")])]
    assert ex.stock_shortfall(Counter({("thick", "upright"): 2, ("thin", "flat"): 1})) is None
    message = ex.stock_shortfall(Counter({("thick", "upright"): 2, ("thin", "flat"): 2}))
    assert message and "1 more thin lying flat" in message, message
    # a knock-down may turn the standing thin block into the second lying one, a thick one cannot stand in for it
    ex.mo["routes"] = ["same", "knock"]
    assert ex.stock_shortfall(Counter({("thick", "upright"): 2, ("thin", "flat"): 2})) is None
    assert "thin lying flat" in ex.stock_shortfall(Counter({("thin", "flat"): 3}))
    # a standing block needed as a post is not spent on a lying target
    assert "1 more thin" in ex.stock_shortfall(Counter({("thin", "upright"): 1, ("thin", "flat"): 2}))
    ex.mo["routes"] = list(ROUTES)
    assert ex.stock_shortfall(Counter({("thin", "flat"): 2})) is None
    ex.mo["routes"] = ["same", "sideways"]
    try:
        ex.stock_shortfall(Counter())
    except TaskError as e:
        assert "sideways" in str(e)
    else:
        raise AssertionError("an unknown route name must be refused")
    print("ok   stock is matched to the design by the permitted routes only")


def main() -> int:
    ok = True
    test_shortfall_matching()

    rep, errs, grasps, log, closes = build("capped_bridge", ["same"], "design")
    good = rep.ok and all(e["ok"] for e in errs) and set(grasps) <= {"top_W", "top_T", "flat"} and not any("knock" in l for l in log)
    print(f"{'ok  ' if good else 'FAIL'} direct: 6 blocks with grasps {dict(grasps)}, worst "
          f"{max(e['pos_mm'] for e in errs):.2f} mm {rep.error}")
    ok &= good

    rep, errs, grasps, log, closes = build("bridge", ["same"], "upright")
    good = (not rep.ok and "does not match the design" in rep.error and "1 more thin lying flat" in rep.error
            and closes == 0 and not grasps)
    print(f"{'ok  ' if good else 'FAIL'} short: stopped before the first pick ({closes} grips): {rep.error[:150]}")
    ok &= good

    rep, errs, grasps, log, closes = build("bridge", ["same", "knock"], "upright")
    good = (rep.ok and all(e["ok"] for e in errs) and "turn" not in grasps and "angled_upright" not in grasps
            and any("knocking supply" in l for l in log))
    print(f"{'ok  ' if good else 'FAIL'} knock: lying target from a knock-down, grasps {dict(grasps)} {rep.error}")
    ok &= good

    rep, errs, grasps, log, closes = build("bridge", None, "upright")
    good = rep.ok and all(e["ok"] for e in errs)
    print(f"{'ok  ' if good else 'FAIL'} all: every route available, grasps {dict(grasps)} {rep.error}")
    ok &= good
    # A post at the far side of the supply area: no top-down pick reaches it, a pitched wrist does.
    far_post = [("thick", "upright", .353, .888, 106.3)]
    rep, grasps, log, closes = lab_scene([("upright", 0, 0, 0)], ["thick"], far_post, ["same"])
    rep_all, grasps_all, _, _ = lab_scene([("upright", 0, 0, 0)], ["thick"], far_post, None)
    good = not rep.ok and closes == 0 and not grasps and rep_all.ok and "angled_upright" in grasps_all
    print(f"{'ok  ' if good else 'FAIL'} angled: far post left alone with [same] ({closes} grips, grasps {dict(grasps)}); "
          f"all routes: {dict(grasps_all)} {rep_all.error}")
    ok &= good

    # The stock matches the design, but the only lying block is out of reach: say so before the first pick and
    # never convert a standing one instead.
    stock = [("thick", "upright", .409, .649, 90), ("thick", "upright", .249, .649, 90),
             ("thin", "upright", .409, .729, 90), ("thin", "upright", .249, .729, 90), ("thin", "flat", .329, .889, 0)]
    bridge = [("upright", 90, -20, 0), ("upright", 90, 20, 0), ("flat", 0, 0, 0)]
    kinds = ["thick", "thick", "thin"]
    rep, grasps, log, closes = lab_scene(bridge, kinds, stock, ["same"])
    rep_knock, grasps_knock, log_knock, _ = lab_scene(bridge, kinds, stock, ["same", "knock"])
    good = (not rep.ok and "out of reach where it lies" in rep.error and "thin lying flat" in rep.error
            and closes == 0 and not grasps and not any("knock" in l or "staging" in l for l in log)
            and rep_knock.ok and any("knocking supply" in l for l in log_knock))
    print(f"{'ok  ' if good else 'FAIL'} far: unreachable lying block named before the first pick with [same] ({closes} grips): "
          f"...{rep.error[-150:]}; [same, knock]: {dict(grasps_knock)} {rep_knock.error}")
    ok &= good
    # A knock-down may first carry the standing block to a free patch, but only with a permitted (top-down) pick.
    stock = [("thick", "upright", .409, .649, 90), ("thick", "upright", .249, .649, 90), ("thin", "upright", .353, .888, 106.3)]
    rep, grasps, log, closes = lab_scene(bridge, kinds, stock, ["same", "knock"])
    rep_all, _, log_all, _ = lab_scene(bridge, kinds, stock, ["same", "knock", "angled"])
    good = (not rep.ok and "partial build: 2/3" in rep.error and closes == 2 and not any("staging supply" in l for l in log)
            and rep_all.ok and any("staging supply" in l for l in log_all))
    print(f"{'ok  ' if good else 'FAIL'} staging: far standing block left alone with [same, knock] ({closes} grips): {rep.error[:80]}; "
          f"with angled permitted: {'built' if rep_all.ok else rep_all.error[:60]}")
    ok &= good
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
