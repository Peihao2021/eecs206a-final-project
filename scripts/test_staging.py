"""Check a proposed staging corridor against rendered depth before moving a block there."""
import sys
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from domino import assembly, geometry as g, grasps, perception as pc, planner as P, simsetup, structure
from domino.backends.sim import SimRobot
from domino.config import Config
from domino.executor import Executor, NoPickPlan, SupplyBlock, TaskError


def narrow_tray():
    # This calibrated tray has neither room for the old bidirectional test nor
    # the required gap for the shared strip. It does have a clear one-way patch.
    centre = np.array([.50, -.11])
    cfg = Config.load(calib=None, overrides={"block_set": "mixed", "motion": {"knock_mode": "staging"},
                      "workspace": {"supply": {"size": [.20, .18], "center": centre.tolist(), "yaw_deg": 0},
                                    "build": {"center": [.50, .15]}}})
    dims = cfg.dims_for("thick")
    source = g.block_pose("upright", .28, centre + [.073, -.058], cfg.table_z, dims)
    design = structure.make([("flat", 0, 0, 0)], cfg, kinds=["thick"])
    sim = SimRobot(cfg, [source], block_kinds=["thick"])
    try:
        ex = Executor(cfg, sim, log=lambda _: None, verify=True)
        assert ex.staging_spot() is None
        camera = ex.look
        visits = []
        def look(xy, h, yaw=None, label=""):
            frame, T = camera(xy, h, yaw, label)
            visits.append(label)
            if label == "re-detect" and visits.count(label) == 1:
                frame.depth.fill(0)  # a missed landing is recovered from one other wrist position
            return frame, T
        ex.look = look
        report = ex.run(design)
        errors = simsetup.placement_errors(assembly.target_poses(design, cfg), sim.block_poses())
        assert report.ok and len(report.steps) == 1 and errors[0]["ok"], (report.error, errors)
        assert visits.count("inspect staging area") == 1 and visits.count("re-detect") == 2, visits

        with patch.object(ex, "_staging_cloud", return_value=np.empty((0, 3))) as blind:
            assert not list(ex._observed_staging_sites("thick", knock=True))
            assert 1 <= blind.call_count <= 3
        # Missing follow-up grasps must prevent a push before any motion.
        step, = assembly.plan_assembly(design, cfg, ex.gw)
        sb = SupplyBlock(0, "upright", source, kind="thick")
        predicted = g.block_pose("flat", .28, centre, cfg.table_z, dims)
        with patch.object(ex, "plan_knock", return_value=([], predicted)), patch.object(ex, "_place_options", return_value=[]):
            with np.testing.assert_raises(P.PlanError):
                ex._knock(step, sb, np.array([0., 1.]), execute=False)

        # A corrected RGB-D outline cannot by itself identify a post-push block.
        dt = pc.Detection("flat", centre, .28, dims[2], (.05, .025), 1., predicted, "thick", "rgb+depth")
        ex.supply = [sb]
        with patch.object(ex.world, "ik", return_value=[]), patch.object(ex, "_staging_cloud") as views:
            with np.testing.assert_raises_regex(NoPickPlan, "out of reach"):
                ex._stage(step)
            views.assert_not_called()
        frame, T = camera(centre, .32, None, "test")
        with patch.object(ex, "look", return_value=(frame, T)), patch.object(pc, "detect_blocks",
                          return_value=([dt], frame.color, None, {"warnings": []})):
            with np.testing.assert_raises(TaskError):
                ex.redetect(sb, predicted, centre - [.03, 0])
        print(f"Narrow tray: confirmed the landing in two views, one staging view, {errors[0]['pos_mm']:.2f} mm error.")
    finally:
        sim.close()


def inplace_knock():
    cfg = Config.load(calib=None, overrides={"block_set": "mixed", "motion": {"knock_mode": "inplace"}})
    xy = cfg["workspace"]["supply"]["center"]
    pose = g.block_pose("upright", .28, xy, cfg.table_z, cfg.dims_for("thick"))
    sim = SimRobot(cfg, [pose], block_kinds=["thick"])
    try:
        ex = Executor(cfg, sim, log=lambda _: None, verify=True)
        design = structure.make([("flat", 0, 0, 0)], cfg, kinds=["thick"])
        with patch.object(ex, "look", wraps=ex.look) as looks:
            report = ex.run(design)
        visits = [call.args[-1] for call in looks.call_args_list]
        assert report.ok and "inspect staging area" not in visits, (report.error, visits)
        assert visits.index("close-up") < visits.index("re-detect") and visits.count("re-detect") == 1, visits
        assert simsetup.placement_errors(assembly.target_poses(design, cfg), sim.block_poses())[0]["ok"]
        print("In-place knock-down checked the selected supply block before pushing; clear landing took one view.")
    finally:
        sim.close()


def route_diagnostics():
    cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
    xy = np.array(cfg["workspace"]["supply"]["center"])
    pose = g.block_pose("upright", 0, xy, cfg.table_z, cfg.dims_for("thick"))
    sim = SimRobot(cfg, [pose], block_kinds=["thick"])
    try:
        messages = []
        ex = Executor(cfg, sim, log=messages.append)
        source = SupplyBlock(0, "upright", pose, kind="thick", refined=True)
        ex.supply = [source]
        ex.world.set_block(source.idx, source.T, source.kind)
        design = structure.make([("upright", 0, 0, 0)], cfg, kinds=["thick"])
        step, = assembly.plan_assembly(design, cfg, ex.gw)

        with patch.object(ex, "do_pick_place", side_effect=[NoPickPlan("top approach obstructed"),
                          NoPickPlan("angled pick out of reach")]), patch.object(ex, "_stage",
                          side_effect=NoPickPlan("no observed patch")):
            with np.testing.assert_raises_regex(NoPickPlan, "direct upright to upright: top approach obstructed"
                    ".*angled upright pick: angled pick out of reach.*stage upright to upright: no observed patch"):
                ex._do_step(step)
        messages.clear()
        with patch.object(ex, "do_pick_place", side_effect=[NoPickPlan("top approach obstructed"), source]):
            assert ex._do_step(step) is source
            assert any("direct upright to upright: top approach obstructed" in s for s in messages)
        with patch.object(ex, "do_pick_place", side_effect=TaskError("interrupted motion")) as picks:
            with np.testing.assert_raises_regex(TaskError, "interrupted motion"):
                ex._do_step(step)
            assert picks.call_count == 1
        with patch.object(grasps, "pick_ok", return_value=False), patch.object(ex, "_staging_cloud") as views:
            with np.testing.assert_raises_regex(NoPickPlan, "no staging grasp fits the observed resting pose: #0"):
                ex._stage(step)
            views.assert_not_called()

        sites = [(xy, np.array([1., 0.]), [], True), (xy + [.02, 0.], np.array([1., 0.]), [], True)]
        def try_stage(q, sb, grasp, place, target, *args):
            if np.allclose(target[:2, 3], xy):
                raise P.PlanError("pick: pose out of reach")
            return [], q

        with patch.object(ex, "_observed_staging_sites", return_value=sites), patch.object(ex, "plan_cycle",
                          side_effect=try_stage), patch.object(ex, "_staged_followup",
                          side_effect=P.PlanError("re-grasp at patch: pick: pose out of reach")), patch.object(ex, "run_actions") as motion:
            with np.testing.assert_raises_regex(NoPickPlan, "supply to staging patch: supply #0.*pick: pose out of reach"
                    ".*staging patch to target: supply #0.*re-grasp at patch: pick: pose out of reach"):
                ex._stage(step)
            motion.assert_not_called()

        flat_design = structure.make([("flat", 0, 0, 0)], cfg, kinds=["thick"])
        flat, = assembly.plan_assembly(flat_design, cfg, ex.gw)
        with patch.object(ex, "do_pick_place", side_effect=NoPickPlan("turning grasp unreachable")), patch.object(
                ex, "_plan_supply_knock", side_effect=P.PlanError("push corridor obstructed")), patch.object(
                ex, "_stage", side_effect=NoPickPlan("no observed patch with room")):
            with np.testing.assert_raises_regex(NoPickPlan, "direct upright to flat: turning grasp unreachable"
                    ".*in-place knock-down: supply #0: push corridor obstructed.*stage for knock-down: no observed patch"):
                ex._do_step(flat)

        print("Route diagnostics retain direct, angled, knock-down and both staging legs.")
    finally:
        sim.close()


def turn_without_push_corridor():
    cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
    source = g.block_pose("side", .28, cfg["workspace"]["supply"]["center"], cfg.table_z, cfg.dims_for("thick"))
    sim = SimRobot(cfg, [source], block_kinds=["thick"])
    try:
        ex = Executor(cfg, sim, log=lambda _: None, verify=True)
        site = ex.staging_spot()
        xy, u, v = site
        square = ex._staging_bounds("thick", False)[0]
        observe = ex._staging_cloud
        def only_turn_square(origin):
            cloud = observe(origin)
            off = cloud[:, :2] - xy
            return cloud[(abs(off @ u) <= square + .001) & (abs(off @ v) <= square + .001)]

        design = structure.make([("flat", 0, 0, 0)], cfg, kinds=["thick"])
        with patch.object(ex, "_staging_sites", return_value=[site]), patch.object(ex, "_staging_cloud",
                          side_effect=only_turn_square) as views, patch.object(ex, "_knock",
                          side_effect=AssertionError("push without observed corridor")) as push:
            report = ex.run(design)
            assert report.ok, report.error
            assert simsetup.placement_errors(assembly.target_poses(design, cfg), sim.block_poses())[0]["ok"]
            assert views.call_count == 1, views.call_count
            step, = assembly.plan_assembly(design, cfg, ex.gw)
            upright = SupplyBlock(0, "upright", g.block_pose("upright", 0, xy, cfg.table_z, cfg.dims_for("thick")), kind="thick")
            with patch.object(ex, "_place_options", return_value=[]):
                with np.testing.assert_raises(P.PlanError):
                    ex._staged_followup(step, upright, ex.q(), (), turn_clear=True)
            push.assert_not_called()
        push_size = ex._staging_bounds("thick", True)
        # A wider turn footprint (e.g. larger block) may be unknown beyond a clear one-way push lane.
        wide_turn = (push_size[0] + .020,) * 3
        cloud = observe(xy)
        off = cloud[:, :2] - xy
        lane = cloud[(abs(off @ u) <= push_size[0] + .001) & (off @ v > -push_size[1] - .001)
                     & (off @ v < push_size[2] + .001)]
        with patch.object(ex, "_staging_sites", return_value=[site]), patch.object(ex, "_staging_cloud",
                          return_value=lane) as views, patch.object(ex, "_staging_bounds",
                          side_effect=lambda kind, knock: push_size if knock else wide_turn):
            _, _, dirs, turn_clear = next(ex._observed_staging_sites("thick", knock=True, allow_turn=True))
            assert len(dirs) == 1 and np.allclose(dirs[0], v) and not turn_clear
            assert views.call_count == 1
            with patch.object(ex, "_place_options", side_effect=AssertionError("turn without observed square")), patch.object(
                    ex, "_knock", return_value=([], None)) as push:
                selected = ex._staged_followup(step, upright, ex.q(), dirs, turn_clear=turn_clear)
                assert np.allclose(selected, v) and push.call_count == 1
        print("Side stock reached a flat target from a depth-verified re-grasp square in one staging view, without a push.")
    finally:
        sim.close()


def main():
    cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
    original = g.block_pose("flat", 0, cfg["workspace"]["supply"]["center"], cfg.table_z, cfg.dims_for("thin"))
    sim = SimRobot(cfg, [original], block_kinds=["thin"])
    try:
        ex = Executor(cfg, sim, log=lambda msg: None)
        xy, u, v = ex.staging_spot()
        assert len(ex._staging_surface(xy, u, (v, -v))) == 2, "empty, visible table should allow either push"
        # A thin flat block has just 10 mm of height. The planner has never seen this block.
        blocker = g.block_pose("flat", 0, xy, cfg.table_z, cfg.dims_for("thin"))
        sim.sc.set_block(sim.d, 0, blocker)
        sim.wait(0.3)
        assert not ex._staging_surface(xy, u, (v, -v)), "an occupied corridor was accepted"
        sim.sc.set_block(sim.d, 0, original)
        sim.wait(0.3)
        capture = sim.capture

        def missing():
            frame = capture()
            frame.depth.fill(0)
            return frame

        sim.capture = missing
        assert not ex._staging_surface(xy, u, (v, -v)), "missing depth was accepted as clear table"
        print("Staging checks passed for visible, occupied and unobserved table.")
    finally:
        sim.close()


if __name__ == "__main__":
    route_diagnostics()
    main()
    narrow_tray()
    inplace_knock()
    turn_without_push_corridor()
