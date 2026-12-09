"""Real-robot fallbacks ask the operator instead of stopping or leaving a site empty.

1. Not enough stock in the right pose: before any motion the operator lays a block out and the scan is repeated.
2. A step no route can do: the operator puts the block at its target by hand; the wrist check confirms it.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from domino import assembly, geometry as g, simsetup, structure  # noqa: E402
from domino.backends.sim import SimRobot  # noqa: E402
from domino.config import Config  # noqa: E402
from domino.executor import Executor, NoPickPlan  # noqa: E402


def run(answer, *, force_no_route=False, lay_out=False, orients=("upright",) * 3):
    cfg = Config.load(calib=None)
    design = structure.make([("flat", 0, 0, 0)], cfg, kinds=["thin"])
    target = assembly.target_poses(design, cfg)[0]
    kinds = ["thin"] * 3
    sim = SimRobot(cfg, simsetup.random_supply(cfg, 3, 5, orients=list(orients), kinds=kinds), block_kinds=kinds)
    questions = []
    try:
        ex = Executor(cfg, sim, log=lambda _: None, verify=True)
        ex.mo = dict(ex.mo, routes=["same"])
        if force_no_route:
            def no_route(step):
                raise NoPickPlan("forced: no route")
            ex._do_step = no_route

        def ask(question):
            questions.append(question)
            if lay_out:      # lay supply block 0 flat where it stands
                T = sim.block_pose(0)
                sim.sc.set_block(sim.d, 0, g.make_T(np.eye(3), [T[0, 3], T[1, 3], cfg.table_z + cfg.dims_for("thin")[2] / 2]))
            if answer == "placed":   # put supply block 0 at the target by hand
                sim.sc.set_block(sim.d, 0, target)
            sim.mj.mj_forward(sim.m, sim.d)
            sim.wait(0.3)
            return answer

        ex.ask = ask
        report = ex.run(design)
    finally:
        sim.close()
    return report, questions


report, questions = run("retry", lay_out=True)
assert questions and questions[0]["title"] == "More stock is needed", questions
assert report.ok, report.error
report, questions = run("stop")
assert questions and not report.ok
report, questions = run("placed", force_no_route=True, orients=("flat",) * 3)
assert any(o["value"] == "placed" for o in questions[0]["options"]), questions
assert report.ok, report.error
report, questions = run("skip", force_no_route=True, orients=("flat",) * 3)
assert questions and not report.ok
print("ok   missing stock and a step with no route ask the operator; laid-out stock and a hand-placed block are used")
