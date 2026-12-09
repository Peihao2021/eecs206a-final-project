"""Lab 12/9: a shifted post on a lintel whose top reads 2.6 mm low must still be re-picked and corrected.

The measured pose used to copy the low reading, which sank the post into its lintel in the planning world;
the lift of the repair then stopped at "held block penetrates block N" and the post was left in place.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402

from domino import assembly as A, simsetup, structure, executor as EX, perception as pc  # noqa: E402
from domino.backends.sim import SimRobot  # noqa: E402
from domino.config import Config  # noqa: E402

DZ_MM, SHIFT_MM = -2.6, 6.0
cfg = Config.load(calib=None)
design = structure.make([("upright", 90, -15, 0), ("upright", 90, 15, 0), ("flat", 0, 0, 0),
                         ("upright", 90, 0, 0), ("flat", 0, 0, 0)], cfg,
                        kinds=["thick", "thick", "thin", "thick", "thin"])
targets = A.target_poses(design, cfg)
T3 = targets[3]
kinds = ["thick", "thick", "thick", "thin", "thin", "thin"]
sim = SimRobot(cfg, simsetup.random_supply(cfg, len(kinds), 3, kinds=kinds), block_kinds=kinds)
st = {"held": None, "shifted": False}
lines = []


def log(m):
    lines.append(m)
    pass


orig_grip = sim.set_gripper


def set_gripper(closed):
    tcp = sim.sc.tcp_pose(sim.d)
    if closed and not sim.gripper_closed:
        i = min(range(sim.n), key=lambda k: np.linalg.norm(sim.block_pose(k)[:3, 3] - tcp[:3, 3]))
        st["held"] = i if np.linalg.norm(sim.block_pose(i)[:3, 3] - tcp[:3, 3]) < 0.04 else None
        return orig_grip(closed)
    was = st["held"] if (not closed and sim.gripper_closed) else None
    orig_grip(closed)
    st["held"] = None
    if was is None or st["shifted"]:
        return
    T = sim.block_pose(was).copy()
    if np.linalg.norm(T[:3, 3] - T3[:3, 3]) < 0.006:       # #3 released on the lintel: drag it sideways
        st["shifted"] = True
        T[:3, 3] += cfg.T_base_build[:3, 1] * SHIFT_MM / 1000
        sim.sc.set_block(sim.d, was, T)
        sim.mj.mj_forward(sim.m, sim.d)
        sim.wait(0.3)
        log(f"[repro] dragged block #3 (sim {was}) {SHIFT_MM} mm; sim pose z {sim.block_pose(was)[2, 3]:.4f} "
            f"target z {T3[2, 3]:.4f}")


sim.set_gripper = set_gripper

orig_measure = pc.measure_structure


def measure_structure(frame, Tbc, cfg_, T_base_build, boxes, *a, **k):
    res = orig_measure(frame, Tbc, cfg_, T_base_build, boxes, *a, **k)
    for r, (lo, hi) in zip(res["blocks"], boxes):
        if abs(hi[2] - 110.0) < 0.5:
            log(f"[repro] measure #3: status {r.get('status')} offset {r.get('offset_mm')} dz {r.get('top_dz_mm')}")
        if abs(hi[2] - 110.0) < 0.5 and "top_dz_mm" in r and r.get("status") == "shifted":
            r["top_dz_mm"] = DZ_MM   # the lab read -2 mm
    return res


EX.pc.measure_structure = measure_structure


ex = EX.Executor(cfg, sim, log=log, verify=True)
try:
    rep = ex.run(design)
finally:
    sim.close()
assert st["shifted"], "the fault was not injected"
assert not any("penetrates" in m for m in lines), [m for m in lines if "penetrates" in m]
assert rep.ok, rep.error
step3 = next(s for s in rep.steps if s["block"] == 3)
assert step3["attempts"] == 2, step3
print("ok   shifted upper post with a low top reading is re-picked and corrected")
