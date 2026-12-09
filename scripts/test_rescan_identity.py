"""A supply re-scan keeps stock identified by the closer views; planning failures name every candidate."""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from domino import assembly, geometry as g, perception as pc, planner as P, structure
from domino.backends.base import RobotBackend
from domino.backends.sim import SimRobot
from domino.config import Config
from domino.executor import Executor, NoPickPlan, PlanBudget, SupplyBlock


class Planned(BaseException):
    """Stops the run at the first planned stock motion, before anything moves."""


def thin_upright_missed_by_rescan(gone: bool):
    """Closer views identify a thin upright; the ~48 cm re-scan then has no usable depth on its top.
    It stays a thin upright with its true footprint and can be knocked over (after a close-up).
    If instead its site reads as bare table, the track is removed and nothing is left there."""
    # Without refine_before_pick a kept block must still get its close-up before a pick.
    cfg = Config.load(calib=None, overrides={"block_set": "mixed", "perception": {"refine_before_pick": False}})
    centre = np.array(cfg["workspace"]["supply"]["center"])
    sites = [centre + [0.0, 0.06], centre + [-0.08, -0.08], centre + [0.08, -0.10]]
    rest = [("thin", "upright", 0.3), ("thick", "upright", 1.2), ("thick", "flat", 0.4)]
    poses = [g.block_pose(o, yaw, xy, cfg.table_z, cfg.dims_for(k)) for (k, o, yaw), xy in zip(rest, sites)]
    sim = SimRobot(cfg, poses, block_kinds=[k for k, _, _ in rest])
    try:
        messages, views = [], []
        ex = Executor(cfg, sim, log=messages.append)
        camera = ex.look

        def look(xy, height, axis=None, label=""):
            frame, T = camera(xy, height, axis, label)
            views.append(label)
            if label == "re-scan supply" and not gone:
                # The overview loses the narrow top: invalid depth there, as in the lab bundle.
                points, pixels = pc.deproject(frame.depth, frame.K)
                world = points @ T[:3, :3].T + T[:3, 3]
                hidden = pixels[(np.linalg.norm(world[:, :2] - sites[0], axis=1) < 0.03)
                                & (world[:, 2] > cfg.table_z + 0.003)]
                frame.depth[hidden[:, 0], hidden[:, 1]] = 0
            return frame, T

        ex.look = look
        ex.scan(check_build=False)
        assert "scan supply closer 1/2" in views, views
        thin = [s for s in ex.supply if s.kind == "thin"]
        assert len(thin) == 1 and thin[0].orient == "upright", ex.supply
        sb = thin[0]
        assert np.linalg.norm(sb.T[:2, 3] - sites[0]) < 0.004
        if gone:
            sim.sc.park_block(sim.d, 0)
            sim.mj.mj_forward(sim.m, sim.d)
        messages.clear()
        ex.refresh_supply()
        if gone:
            assert all(s is not sb for s in ex.supply), ex.supply
            assert sb.idx not in ex.world.block_T and not ex._unidentified, (ex.world.block_T.keys(), ex._unidentified)
            assert any("1 block(s) were not where they had been left" in m and "gone from its site" in m
                       for m in messages), messages
            print("re-scan: a thin upright whose site reads as bare table is removed")
            return
        # Kept with identity, pose and true footprint; never an untyped (inflated) obstacle.
        assert any(s is sb for s in ex.supply) and (sb.kind, sb.orient) == ("thin", "upright"), ex.supply
        assert sb.stale and not sb.refined and sb.idx not in ex._unidentified and not ex._unidentified
        assert ex.world.block_kinds[sb.idx] == "thin"
        assert np.allclose(ex.world.block_dims(sb.idx), cfg.dims_for("thin"))
        assert np.linalg.norm(ex.world.block_T[sb.idx][:2, 3] - sites[0]) < 0.004
        assert not any("were not where they had been left" in m for m in messages), messages
        assert any("kept 1 identified block(s)" in m and f"#{sb.idx} thin upright" in m for m in messages), messages

        # A flat thin target: the only thin stock is the kept upright. It must be knocked over
        # (in place or after staging), and only after a fresh close-up of it.
        design = structure.make([("flat", 0, 0, 0)], cfg, kinds=["thin"])
        step, = assembly.plan_assembly(design, cfg, ex.gw)
        views.clear()

        def planned_knock(block, acts, T_pred):
            raise Planned(("knock", block.idx))

        def planned_stage(acts, block, snap):
            ex._restore(snap)
            raise Planned(("stage", block.idx))

        with patch.object(ex, "_execute_knock", side_effect=planned_knock), \
                patch.object(ex, "_run_stock_actions", side_effect=planned_stage):
            try:
                ex.do_flat(step)
                raise AssertionError("no knock-down or staging plan for the kept thin upright")
            except Planned as done:
                route, slot = done.args[0]
        assert slot == sb.idx and "close-up" in views and sb.refined and not sb.stale, (route, slot, views)
        print(f"re-scan: a thin upright the overview missed stays usable stock ({route} planned after a close-up)")
    finally:
        sim.close()


def every_candidate_reason():
    """do_flat names each knock candidate's own failure, and a budget stop reports what it rejected."""
    cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
    ex = Executor(cfg, RobotBackend(), log=lambda _: None)
    centre = np.array(cfg["workspace"]["supply"]["center"])
    dims = cfg.dims_for("thin")
    ex.supply = [SupplyBlock(i, "upright", g.block_pose("upright", 0.2, centre + [0.06 * i, 0], cfg.table_z, dims),
                             kind="thin", refined=True) for i in range(3)]
    for sb in ex.supply:
        ex.world.set_block(sb.idx, sb.T, sb.kind)
    design = structure.make([("flat", 0, 0, 0)], cfg, kinds=["thin"])
    step, = assembly.plan_assembly(design, cfg, ex.gw)
    reasons = {0: "no free space around the supply blocks to knock one over",
               1: "re-grasp after landing: fingers hit block 2",
               2: "no free space around the supply blocks to knock one over"}

    def knock(step_, sb, mid):
        raise P.PlanError(reasons[sb.idx])

    with patch.object(ex, "_plan_supply_knock", side_effect=knock), \
            patch.object(ex, "_stage", side_effect=NoPickPlan("no observed patch")):
        try:
            ex.do_flat(step)
            raise AssertionError("expected NoPickPlan")
        except NoPickPlan as e:
            text = str(e)
    assert "in-place knock-down: supply #0, #2: no free space around the supply blocks" in text, text
    assert "#1: re-grasp after landing: fingers hit block 2" in text, text
    assert "stage for knock-down: no observed patch" in text, text

    # Staging stopped by the plan budget: the rejections collected so far, most frequent first, with counts.
    xy = centre + [0.0, 0.12]
    sites = [(xy, np.array([1., 0.]), [], True), (xy + [0.03, 0.], np.array([1., 0.]), [], True)]
    ticks = iter(range(1000))

    def tick():
        if next(ticks) >= 12:
            raise PlanBudget("no plan found within 60 s of planning without robot motion")

    def cycle(q, sb, grasp, place, target, *args):
        raise P.PlanError(f"place: fingers hit block {9 if sb.idx else 7}")

    with patch.object(ex, "_plan_tick", side_effect=tick), \
            patch.object(ex, "_observed_staging_sites", return_value=sites), \
            patch.object(ex, "plan_cycle", side_effect=cycle), \
            patch.object(ex.world, "ik", return_value=[np.zeros(6)]), \
            patch.object(ex, "q", return_value=np.zeros(6)):
        try:
            ex._stage(step)
            raise AssertionError("expected PlanBudget")
        except PlanBudget as e:
            text = str(e)
    assert text.startswith("no plan found within 60 s") and "rejections before the budget ran out: " in text, text
    counts = [int(part.split("x ", 1)[0]) for part in text.split("ran out: ", 1)[1].split("; ")]
    assert counts == sorted(counts, reverse=True) and sum(counts) >= 2, text
    assert "supply to staging patch: place: fingers hit block" in text, text
    print("planning failures list every candidate; a budget stop reports its counted rejections")


if __name__ == "__main__":
    every_candidate_reason()
    thin_upright_missed_by_rescan(gone=True)
    thin_upright_missed_by_rescan(gone=False)
    print("OK")
