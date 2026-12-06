"""Check a proposed staging corridor against rendered depth before moving a block there."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from domino import geometry as g
from domino.backends.sim import SimRobot
from domino.config import Config
from domino.executor import Executor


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
    main()
