"""Real RGB-D rendering and contact physics regression tests for mixed stock and bounded repairs.

    .venv/bin/python scripts/test_mixed_execution.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from domino import assembly, geometry, simsetup, structure
from domino.backends.sim import SimRobot
from domino.config import Config
from domino.executor import Executor


def exercise(name, design, cfg, poses, kinds, prepare=None):
    sim = SimRobot(cfg, poses, block_kinds=kinds)
    try:
        ex = Executor(cfg, sim, log=print if "-v" in sys.argv else lambda _: None, verify=True)
        if prepare:
            prepare(sim, ex)
        labels = []
        execute = sim.execute

        def record(traj):
            labels.append(traj.label)
            execute(traj)

        sim.execute = record
        report = ex.run(design)
        if report.ok:
            assert labels[-1] == "home" and labels.count("home") == 1, labels
        sim.wait(0.5)
        target_kinds = [b.kind for b in design.blocks]
        errors = simsetup.placement_errors(assembly.target_poses(design, cfg), sim.block_poses(), target_kinds, kinds)
        print(f"{name}: completed {len(report.steps)} steps, time {report.robot_time:.1f}s, {report.error or 'ok'}")
        return report, errors
    finally:
        sim.close()


def test_fallen_thin_post(cfg):
    design = structure.make([("upright", 90, 0, 0)], cfg, kinds=["thin"])
    target = assembly.target_poses(design, cfg)[0]
    fallen = geometry.block_pose("flat", 0.35, target[:2, 3] + [.017, .012],
                                 cfg.table_z, cfg.dims_for("thin"))
    stock = simsetup.random_supply(cfg, 2, 7, kinds=["thin", "thin"])

    for resume, spare in ((False, True), (True, True), (True, False)):
        poses = [fallen if resume else stock[0]] + ([stock[1]] if spare else [])
        repair_closes = []

        def observe(sim, ex):
            toggle, move = sim.set_gripper, sim.execute
            fallen_seen = resume

            def grip(closed):
                if closed and fallen_seen:
                    repair_closes.append(sim.sc.tcp_pose(sim.d).copy())
                toggle(closed)

            def execute(traj):
                nonlocal fallen_seen
                move(traj)
                if traj.label == "retreat" and not fallen_seen:
                    part = min(range(sim.n), key=lambda i: np.linalg.norm(sim.block_pose(i)[:2, 3] - target[:2, 3]))
                    assert np.linalg.norm(sim.block_pose(part)[:2, 3] - target[:2, 3]) < .01
                    sim.sc.set_block(sim.d, part, fallen)
                    sim.mj.mj_forward(sim.m, sim.d)
                    sim.wait(.3)
                    fallen_seen = True

            sim.set_gripper, sim.execute = grip, execute

        report, errors = exercise(f"fallen thin post (resume={resume}, spare={spare})", design, cfg, poses,
                                  ["thin"] * len(poses), observe)
        assert report.ok == spare, report.error
        assert len(repair_closes) == (2 if spare else 1), repair_closes
        assert np.linalg.norm(repair_closes[0][:2, 3] - fallen[:2, 3]) < .008
        assert all(tcp[2, 2] < -.99 for tcp in repair_closes), repair_closes
        if spare:
            assert errors[0]["ok"]
        else:
            assert report.steps[0]["state"] == "unconfirmed", report.steps


def test_toppled_row(cfg):
    """The third post falls and takes the first two with it; one ends up leaning on another. The
    build area is surveyed again, loose blocks are moved away (the leaning one first) and all
    three posts are rebuilt instead of stopping on an unidentified placement."""
    design = structure.make([("upright", 90, -60, 0), ("upright", 90, 0, 0), ("upright", 90, 60, 0)],
                            cfg, kinds=["thin"] * 3)
    targets = assembly.target_poses(design, cfg)
    dims = cfg.dims_for("thin")
    L, _, thickness = dims
    Rb = cfg.T_base_build[:3, :3]
    yaw = np.arctan2(Rb[1, 0], Rb[0, 0])
    lying = [geometry.block_pose("flat", yaw, T[:2, 3] + Rb[:2, 1] * 0.02, cfg.table_z, dims) for T in targets]
    lying[0] = geometry.block_pose("flat", yaw, targets[0][:2, 3] + Rb[:2, 1] * 0.02 - Rb[:2, 0] * 0.01,
                                   cfg.table_z, dims)
    # The last one rests with one end on the end of the middle one (about 11.5 degrees).
    ex, ez = Rb[:, 0], Rb[:, 2]
    inner = lying[1][:3, 3] - ez * thickness / 2 + ex * (L / 2 - 0.003) + ez * thickness
    tilt = np.arcsin(thickness / L)
    u = -ex
    outer = inner - (u * np.cos(tilt) + ez * np.sin(tilt)) * L
    lean = geometry.block_pose("flat", yaw, (outer + u * L / 2)[:2], cfg.table_z, dims)
    k = np.cross(u, ez)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(tilt) * K + (1 - np.cos(tilt)) * K @ K
    lean[:3, :3] = R @ lean[:3, :3]
    lean[:3, 3] = outer + R @ (lean[:3, 3] - outer)
    lying[2] = lean
    stock = simsetup.random_supply(cfg, 6, 7, kinds=["thin"] * 6)

    def topple(sim, ex):
        move = sim.execute
        retreats = 0

        def execute(traj):
            nonlocal retreats
            move(traj)
            if traj.label != "retreat":
                return
            retreats += 1
            if retreats == 3:
                for T, pose in zip(targets, lying):
                    i = min(range(sim.n), key=lambda j: np.linalg.norm(sim.block_pose(j)[:2, 3] - T[:2, 3]))
                    assert np.linalg.norm(sim.block_pose(i)[:2, 3] - T[:2, 3]) < .012
                    sim.sc.set_block(sim.d, i, pose)
                sim.mj.mj_forward(sim.m, sim.d)
                sim.wait(.8)
                assert sum(sim.block_pose(i)[2, 3] - cfg.table_z > thickness * .8 for i in range(sim.n)
                           if np.linalg.norm(sim.block_pose(i)[:2, 3] - targets[1][:2, 3]) < .1) == 1

        sim.execute = execute

    report, errors = exercise("toppled row with a leaning block", design, cfg, stock, ["thin"] * 6, topple)
    assert report.ok, report.error
    assert [s["state"] for s in report.steps if "state" in s] == ["disturbed"], report.steps
    assert all(e["ok"] for e in errors), errors


def main():
    cfg = Config.load(calib=None, overrides={"block_set": "mixed", "motion": {"step_retries": 1}})
    test_fallen_thin_post(cfg)
    test_toppled_row(cfg)
    # Two upright sources near the lab arm's outer reach. The far one can
    # turn into the flat base. Keep the near one for a top-down pick of the post.
    outer = cfg.copy({
        "robot": {"seed_q": [271, -115.5, -81, -74.3, 90.7, -179.6]},
        "gripper": {"tcp_z_trim": .022, "closing_axis_deg": 90},
        "camera": {"mount": {"xyz": [-.028, .134, .021]}},
        "workspace": {"table_z": -.215, "build": {"center": [-.017, .846], "yaw_deg": -179},
                      "supply": {"center": [.329, .794], "yaw_deg": -180}},
    })
    stack = structure.make([("flat", 0, 0, 0), ("upright", 90, 0, 0)], outer, kinds=["thick"] * 2)
    near, far = (.375, .719), (.354, .889)
    stock = [geometry.block_pose("upright", 1.58, p, outer.table_z, outer.dims_for("thick")) for p in (near, far)]
    closes = []

    def record_closes(sim, ex):
        toggle = sim.set_gripper
        def set_gripper(closed):
            if closed:
                closes.append(ex.world.fk(sim.get_q())[:2, 3].copy())
            toggle(closed)
        sim.set_gripper = set_gripper

    rep, errors = exercise("reserve the last top-down pick", stack, outer, stock, ["thick"] * 2, record_closes)
    assert rep.ok and all(e["ok"] for e in errors), (rep.error, errors)
    assert len(closes) == 2 and np.all(np.linalg.norm(closes - np.array([far, near]), axis=1) < .010), closes

    floor = structure.make([("upright", 90, -50, 0), ("side", 0, 50, 0)], cfg, kinds=["thin", "thick"])
    # Correct reuse requires distinguishing 50 mm-high uprights by their 10 vs 20 mm footprint.
    targets = assembly.target_poses(floor, cfg)
    kinds = ["thin", "thick"]
    supply = simsetup.random_supply(cfg, 2, 9, kinds=kinds)
    rep, errors = exercise("wrong material at an existing target", floor, cfg, [supply[0], targets[0]], kinds)
    assert rep.ok and all(e["ok"] for e in errors), (rep.error, errors)
    # Use a fresh, already side-lying block when no upright of the requested thickness remains.
    side = structure.make([("side", 0, 0, 0)], cfg, kinds=["thin"])
    rep, errors = exercise("pick a side-lying thin block", side, cfg,
                           simsetup.random_supply(cfg, 1, 8, orients=["side"], kinds=["thin"]), ["thin"])
    assert rep.ok and all(e["ok"] for e in errors), (rep.error, errors)

    rep, _ = exercise("missing requested material", side, cfg, [supply[1]], ["thick"])
    assert not rep.ok and not rep.steps and "usable thin" in rep.error

    def blind(sim, ex):
        original = sim.capture

        def capture():
            frame = original()
            if sim._sub == "checking the placement":
                frame.depth.fill(0.0)
            return frame

        sim.capture = capture

    # Blind release views alone never authorise touching the block again ...
    rep, _ = exercise("depth lost after release", side, cfg.copy({"motion": {"build_resurveys": 0}}),
                      simsetup.random_supply(cfg, 1, 8, orients=["side"], kinds=["thin"]), ["thin"], blind)
    assert not rep.ok and "two depth views" in rep.error, rep.error
    # ... but a fresh survey of both areas finds the block standing at its target.
    rep, errors = exercise("depth lost after release, surveyed again", side, cfg,
                           simsetup.random_supply(cfg, 1, 8, orients=["side"], kinds=["thin"]), ["thin"], blind)
    assert rep.ok and [s["state"] for s in rep.steps] == ["disturbed"] and errors[0]["ok"], (rep.error, rep.steps)

    floor = structure.make([("upright", 90, -50, 0), ("upright", 90, 50, 0)], cfg, kinds=kinds)
    first = assembly.plan_assembly(floor, cfg)[0].block
    aim = assembly.target_poses(floor, cfg)[first][:2, 3]

    def late_slide(sim, ex):
        original = sim.execute
        retreats = 0

        def execute(traj):
            nonlocal retreats
            original(traj)
            if traj.label != "retreat":
                return
            retreats += 1
            if retreats == 2:
                i = min(range(sim.n), key=lambda k: np.linalg.norm(sim.block_pose(k)[:2, 3] - aim))
                T = sim.block_pose(i)
                T[:2, 3] += [0.011, 0]
                sim.sc.set_block(sim.d, i, T)
                sim.mj.mj_forward(sim.m, sim.d)
                sim.wait(0.2)

        sim.execute = execute

    rep, errors = exercise("earlier unloaded block moved during the next placement", floor, cfg, supply, kinds, late_slide)
    assert rep.ok and all(e["ok"] for e in errors), (rep.error, errors)
    assert rep.final_repairs == [first], rep.final_repairs

    # Force one upright back to the same erroneous position on every release. The repaired position
    # is known, but the error cannot be removed. The independent branch must still be completed.
    kinds = ["thick", "thick", "thin", "thin"]
    supply = simsetup.random_supply(cfg, 4, 9, kinds=kinds)
    floor = structure.make([("upright", 90, -50, 0), ("upright", 90, 50, 0),
                            ("flat", 90, -50, 0), ("flat", 90, 50, 0)], cfg, kinds=kinds)
    order = assembly.plan_assembly(floor, cfg)
    problem = order[0].block
    targets = assembly.target_poses(floor, cfg)
    aim = targets[problem][:2, 3]

    def sticky(sim, ex):
        original = sim.execute

        def execute(traj):
            original(traj)
            if traj.label != "retreat" or np.linalg.norm(sim.sc.tcp_pose(sim.d)[:2, 3] - aim) > 0.025:
                return
            i = min(range(sim.n), key=lambda k: np.linalg.norm(sim.block_pose(k)[:2, 3] - aim))
            T = sim.block_pose(i)
            T[:2, 3] = aim + [0.014, 0.0]
            sim.sc.set_block(sim.d, i, T)
            sim.mj.mj_forward(sim.m, sim.d)
            sim.wait(0.25)

        sim.execute = execute

    rep, errors = exercise("persistent slip with independent branch", floor, cfg, supply, kinds, sticky)
    assert not rep.ok and "partial build" in rep.error, rep.error
    failed = next(step for step in rep.steps if step.get("state") == "failed")
    assert failed["block"] == problem and failed["attempts"] == 2, rep.steps
    assert any(step.get("state") == "skipped" for step in rep.steps), rep.steps
    assert errors[1 - problem]["ok"] and errors[3 - problem]["ok"], errors

    # A well-centred release can still have an unacceptable heading. A single correction should suffice.
    flat = structure.make([("flat", 0, 0, 0)], cfg, kinds=["thin"])
    target = assembly.target_poses(flat, cfg)[0]
    poses = simsetup.random_supply(cfg, 1, 9, orients=["flat"], kinds=["thin"])

    def turn_once(sim, ex):
        original = sim.execute
        pending = True

        def execute(traj):
            nonlocal pending
            original(traj)
            if not pending or traj.label != "retreat":
                return
            pose = sim.block_pose(0).copy()
            if np.linalg.norm(pose[:2, 3] - target[:2, 3]) < 0.008:
                pose[:3, :3] = geometry.rot_z(np.radians(9)) @ target[:3, :3]
                sim.sc.set_block(sim.d, 0, pose)
                sim.mj.mj_forward(sim.m, sim.d)
                sim.wait(0.25)
                pending = False

        sim.execute = execute

    rep, errors = exercise("9-degree release rotation", flat, cfg, poses, ["thin"], turn_once)
    assert rep.ok and rep.steps[0]["attempts"] == 2 and errors[0]["ok"], (rep, errors)


if __name__ == "__main__":
    main()
