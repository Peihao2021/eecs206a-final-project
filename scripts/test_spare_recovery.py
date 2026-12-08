"""A permanently bad supply part must yield to a spare, or leave independent work available."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domino import geometry as g
from domino.backends.base import RobotError, Stopped
from domino.backends.sim import SimRobot
from domino.config import Config
from domino.executor import Executor, NoPickPlan, TaskError
from domino.structure import Block, Structure


def exercise(fault, feedback=True, retries=2):
    cfg = Config.load(calib=None, overrides={"block_set": "mixed", "sim": {"gripper_feedback": feedback},
                                             "motion": {"step_retries": retries}})
    base = np.array(cfg["workspace"]["supply"]["center"])
    sites = base + [[-.065, .040], [.055, .050], [0, -.065], [-.070, -.065]]
    kinds = ["thick", "thick", "thin", "thin"]
    poses = [g.block_pose("flat", .15, xy, cfg.table_z, cfg.dims_for(k)) for k, xy in zip(kinds, sites)]
    design = Structure([Block("flat", 0, 65, 0, 10, kind="thick"), Block("flat", 0, -65, 0, 5, kind="thin"),
                        Block("flat", 0, 65, 0, 25, kind="thin")])
    sim = SimRobot(cfg, poses, block_kinds=kinds)
    try:
        lines, picks, views = [], [], []
        ex = Executor(cfg, sim, log=lines.append, verify=True)
        grip, holding, do_step, look = sim.set_gripper, sim.holding, ex._do_step, ex.look
        empty = False
        execute = sim.execute

        def hide_block(i):
            lost = sim.block_pose(i).copy()
            lost[0, 3] += .75
            sim.sc.set_block(sim.d, i, lost)
            sim.mj.mj_forward(sim.m, sim.d)

        def move(traj):
            nonlocal empty
            execute(traj)
            if fault == "lost-on-carry" and traj.label == "carry":
                hide_block(picks[-1])
                empty = True

        def set_gripper(closed):
            nonlocal empty
            empty = False
            if closed and not sim.gripper_closed:
                tcp = sim.sc.tcp_pose(sim.d)[:2, 3]
                i = int(np.argmin(np.linalg.norm(sites - tcp, axis=1)))
                if np.linalg.norm(sites[i] - tcp) < .025:
                    picks.append(i)
                    if kinds[i] == "thick" and (fault in ("all-empty", "blocked-exit", "lost-source") or
                                                (fault == "one-empty" and i == picks[0])):
                        # A worn part/jaw fails to engage on every visit to this source.
                        # Leave the physical fingers open so the part remains where it was observed.
                        sim.gripper_closed = True
                        empty = True
                        if fault == "lost-source":
                            hide_block(i)
                        if fault == "blocked-exit":
                            ex.world.violation = lambda *args, **kwargs: "camera bracket hits neighbouring block"
                        return
                    if fault == "stop":
                        sim.stop_event.set()
                        raise Stopped()
                    if fault == "controller":
                        raise RobotError("controller interrupted pick")
                    if fault == "hold":
                        sim.release_hold = "release withheld during pick"
                        raise RobotError(sim.release_hold)
            return grip(closed)

        def observe(xy, height, axis=None, label=""):
            views.append(label)
            return look(xy, height, axis, label)

        def place(step):
            if fault == "unknown-grip" and step.block == 0:
                sim.gripper_closed = None
                raise TaskError("handling interrupted with unknown jaw state")
            if fault == "no-route" and step.block == 0:
                raise NoPickPlan("no collision-free source for target")
            return do_step(step)

        sim.set_gripper, sim.execute = set_gripper, move
        sim.holding = lambda: (False if feedback else None) if empty else holding()
        ex._do_step, ex.look = place, observe
        report = ex.run(design, final_verify=False)
        if fault == "one-empty":
            assert report.ok, (report.error, picks, lines[-20:])
            assert {picks[0], picks[1]} == {0, 1}, picks
            assert views.count("look between the areas") == int(not feedback), views
        elif fault in ("all-empty", "no-route"):
            by_block = {s["block"]: s for s in report.steps}
            assert not report.ok and set(ex.slot_of) == {1}, (report.error, picks, report.steps, lines[-15:])
            assert by_block[0]["placed"] is False and by_block[2]["state"] == "skipped", report.steps
            if fault == "all-empty":
                assert len(picks) == retries + 2 and picks[0] != picks[1], picks
            assert views.count("look between the areas") == (retries + 1 if fault == "all-empty" and not feedback else 0), views
        elif fault in ("lost-source", "lost-on-carry"):
            # A block that is not found again does not end the run: the spare is tried, then independent steps.
            by_block = {s["block"]: s for s in report.steps}
            assert not report.ok and "partial build" in report.error and len(picks) > 1, (report.error, picks)
            assert by_block[0]["placed"] is False and set(ex.slot_of) <= {1}, report.steps
        else:
            assert not report.ok and len(picks) == int(fault != "unknown-grip") and "re-scan supply" not in views
            if fault in ("hold", "unknown-grip"):
                assert sim.release_hold and sim.release_hold in report.error, report.error
                old_views = list(views)
                retry = ex.run(design, final_verify=False)
                assert not retry.ok and sim.release_hold in retry.error and old_views == views
            if fault == "blocked-exit":
                assert "could not retreat safely" in report.error, report.error
        print(f"{fault}, jaw feedback={feedback}: picks {picks}, placed {sorted(ex.slot_of)}", flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    for case in (("one-empty", True), ("one-empty", False), ("all-empty", True, 1), ("all-empty", False, 1), ("no-route", True, 0),
                 ("stop",), ("hold",), ("controller",), ("unknown-grip",), ("blocked-exit",), ("lost-source", False), ("lost-on-carry", True)):
        exercise(*case)
