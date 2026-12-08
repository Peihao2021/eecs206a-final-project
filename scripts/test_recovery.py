"""Recovery test in simulation: finish when the parts are accounted for and stop on an unresolved loss.

    sticky   one finger pad sticks: every block released from above is dragged 6 mm along the closing axis
    miss     the legacy 4 cm perturbation pushes the part against its neighbour; without jaw
             feedback both disappear into an unidentified depth region and further picks are withheld
    miss-clear  the same 4 cm miss towards open space; the measured displaced part is accounted for
    drop     the first block is lost on the way and lies between the two areas
    topple   the first block falls over when it is released
    resume   the run is stopped after two blocks; a second run has to continue from what stands

Each fault is run with and without gripper feedback (without it only the camera check after the
placement can notice that something went wrong).

    .venv/bin/python scripts/test_recovery.py [fault ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from domino import assembly as A, generator as Gn, geometry as g, simsetup  # noqa: E402
from domino.backends.sim import SimRobot  # noqa: E402
from domino.config import Config  # noqa: E402
from domino.executor import Executor  # noqa: E402

FAULTS = ("sticky", "miss", "miss-clear", "drop", "topple", "resume")


def run_case(fault: str, feedback: bool, verbose: bool) -> bool:
    cfg = Config.load(calib=None, overrides={"sim": {"gripper_feedback": feedback}})
    s = Gn.preset("gate" if fault == "sticky" else "bridge", cfg)
    target_kinds = [b.kind or cfg.default_kind for b in s.blocks]
    kinds = simsetup.supply_kinds(cfg, sum(cfg.inventory.values()), 3, target_kinds)
    sim = SimRobot(cfg, simsetup.random_supply(cfg, len(kinds), 3, kinds=kinds), block_kinds=kinds)
    log = print if verbose else (lambda m: None)
    st = {"held": None, "T0": None, "pending": fault, "released": 0, "picks": 0}
    bc = np.array(cfg["workspace"]["build"]["center"])

    def teleport(i, T):
        sim.sc.set_block(sim.d, i, T)
        sim.mj.mj_forward(sim.m, sim.d)
        sim.wait(0.3)

    def between():
        tcp = sim.sc.tcp_pose(sim.d)
        i = min(range(sim.n), key=lambda k: np.linalg.norm(sim.block_pose(k)[:3, 3] - tcp[:3, 3]))
        return i if np.linalg.norm(sim.block_pose(i)[:3, 3] - tcp[:3, 3]) < 0.04 else None

    orig_grip, orig_exec = sim.set_gripper, sim.execute

    def set_gripper(closed):
        tcp = sim.sc.tcp_pose(sim.d)
        if closed and not sim.gripper_closed:                                    # a pick, if a block is between the fingers
            i = between()
            if i is not None:
                st["picks"] += 1
            if i is not None and st["pending"] in ("miss", "miss-clear"):
                st["pending"] = None
                T = sim.block_pose(i).copy()
                offset = tcp[:3, 0] * .04
                if fault == "miss-clear":
                    other_xy = [sim.block_pose(j)[:2, 3] for j in range(sim.n) if j != i]
                    offsets = [.04 * np.array([np.cos(a), np.sin(a), 0]) for a in np.arange(0, 2*np.pi, np.pi/8)]
                    offset = max(offsets, key=lambda v: min(np.linalg.norm(T[:2, 3] + v[:2] - p) for p in other_xy))
                T[:3, 3] += offset
                teleport(i, T)
                i = None
            st["held"] = i
            st["T0"] = None if i is None else sim.block_pose(i).copy()
            return orig_grip(closed)
        was = st["held"] if (not closed and sim.gripper_closed) else None
        orig_grip(closed)
        if was is None:
            return
        st["held"] = None
        T = sim.block_pose(was).copy()
        if np.linalg.norm(T[:2, 3] - bc) > 0.13:
            return
        st["released"] += 1
        dims = cfg.dims_for(kinds[was])
        low = T[2, 3] - (np.abs(T[:3, :3]) @ (dims / 2))[2] < 0.004               # stands on the table
        if fault == "sticky" and abs(tcp[2, 2]) > 0.95:
            T[:3, 3] += tcp[:3, 1] * 0.006                                       # dragged along by one finger
            teleport(was, T)
        elif st["pending"] == "topple" and low:
            st["pending"] = None
            teleport(was, g.block_pose_on(g.make_T(g.rot_z(0.4), [T[0, 3] + 0.02, T[1, 3] + 0.03, 0.0]), "flat", dims))
        elif st["pending"] == "resume" and st["released"] == 2:
            st["pending"] = None
            sim.stop_event.set()                                                 # "somebody pressed Stop"

    def execute(traj):
        orig_exec(traj)
        if st["pending"] == "drop" and traj.label == "carry" and st["held"] is not None:
            st["pending"] = None
            mid = (bc + np.array(cfg["workspace"]["supply"]["center"])) / 2
            dims = cfg.dims_for(kinds[st["held"]])
            teleport(st["held"], g.block_pose_on(g.make_T(g.rot_z(1.0), [mid[0] + 0.01, mid[1], 0.0]), "flat", dims))
            st["held"] = None

    sim.set_gripper, sim.execute = set_gripper, execute
    ex = Executor(cfg, sim, log=log, verify=True)
    rep = ex.run(s)
    if fault == "miss" and not feedback:
        protected = (not rep.ok and st["picks"] == 1 and bool(ex._unidentified)
                     and "unidentified stock" in rep.error and len(rep.steps) == 1
                     and rep.steps[0].get("state") == "unconfirmed")
        print(f"{'ok  ' if protected else 'FAIL'} legacy crowded miss, feedback off: {rep.error}, {st['picks']} pick(s)")
        sim.close()
        return protected
    if fault == "resume":
        assert not rep.ok and "stopped" in rep.error, rep.error
        sim.stop_event.clear()
        ex = Executor(cfg, sim, log=log, verify=True)
        rep = ex.run(s)
    sim.wait(0.5)
    errs = simsetup.placement_errors(A.target_poses(s, cfg), sim.block_poses(), target_kinds, kinds) if rep.ok else []
    ok = rep.ok and all(e["ok"] for e in errs)
    print(f"{'ok  ' if ok else 'FAIL'} {fault:7s} gripper feedback {'on ' if feedback else 'off'}: "
          f"{'built, worst error %.1f mm' % max(e['pos_mm'] for e in errs) if rep.ok else rep.error[:150]}, robot time {rep.robot_time:.0f} s")
    sim.close()
    return ok


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a in FAULTS] or FAULTS
    verbose = "-v" in sys.argv
    ok = True
    for f in names:
        for fb in (True, False):
            ok &= run_case(f, fb, verbose)
    sys.exit(0 if ok else 1)
