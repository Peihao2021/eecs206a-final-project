"""Verify actual hand height before release, guarded contact failures and scoped placement trims.

    .venv/bin/python scripts/test_release_height.py
    .venv/bin/python scripts/test_release_height.py --sim
"""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from domino import assembly, generator, geometry, simsetup, structure
from domino.backends.base import RobotBackend, RobotError, Stopped
from domino.planner import PlanError
from domino.backends.ros import RosRobot
from domino.config import Config
from domino.executor import Action, Executor, GraspError


class FixtureWrist(RobotBackend):
    def __init__(self, z=.100):
        super().__init__()
        self.z = z
        self.contact_z = None
        self.toggles = []

    def get_q(self):
        return np.array([0., 0., self.z, 0., 0., 0.])

    def execute_guarded(self, traj, force):
        if self.contact_z is not None:
            self.z = self.contact_z
            return self.get_q()
        return None

    def set_gripper(self, closed):
        self.check_release_hold()
        self.toggles.append(closed)
        self.gripper_closed = closed

    def has_force(self):
        return True


class ReleaseHeight(unittest.TestCase):
    def setUp(self):
        self.cfg = Config.load(calib=None, overrides={"motion": {"guarded_place": True,
                                                                 "release_trim_table": -.003,
                                                                 "release_trim_stack": .002}})
        self.robot = FixtureWrist()
        self.events = []
        self.ex = Executor(self.cfg, self.robot, log=lambda _: None, on_event=self.events.append)
        self.ex.world.fk = lambda q: geometry.make_T(p=q[:3])
        self.touch = Action("touch", SimpleNamespace(duration=.2, label="lower"), force=6., z_ref=.1,
                            miss="no confirmed support contact")
        self.release = Action("grip", closed=False, z_ref=.101)
        self.robot.gripper_closed = True

    def assert_withheld(self, actions, message):
        with self.assertRaisesRegex(RobotError, message):
            self.ex.run_actions(actions)
        self.assertEqual(self.robot.toggles, [])
        self.assertTrue(self.robot.gripper_closed)
        self.assertTrue(self.robot.release_hold)
        self.assertFalse(self.events)
        with self.assertRaises(RobotError):
            self.robot.set_gripper(False)

    def test_open_loop_measured_endpoint_is_above_support(self):
        self.robot.z = .116
        self.assert_withheld([self.release], "15.0 mm")

    def test_invalid_endpoint_is_withheld(self):
        self.robot.z = np.nan
        self.assert_withheld([self.release], "invalid joint feedback")

    def test_fast_approach_hit_does_not_release_early(self):
        self.touch.on_hit = "hold"
        self.robot.contact_z = .120
        self.assert_withheld([self.touch, self.release], "20.0 mm")

    def test_slow_search_requires_contact_in_window(self):
        self.assert_withheld([self.touch, self.release], "no confirmed support")

    def test_false_slow_contact_well_above_support(self):
        self.robot.contact_z = .113
        self.assert_withheld([self.touch, self.release], "outside the contact search")

    def test_guarded_release_checks_settled_pose_after_touch(self):
        self.robot.contact_z = .1015
        self.touch.backoff = .0007
        self.ex._nudge_up = lambda dz, checks: setattr(self.robot, "z", self.robot.z + .012)
        self.assert_withheld([self.touch, self.release], "intended opening height")

    def test_confirmed_contact_reports_pose_before_opening(self):
        self.robot.contact_z = .1015
        self.touch.backoff = .0007
        self.ex._nudge_up = lambda dz, checks: setattr(self.robot, "z", self.robot.z + dz)
        self.ex.run_actions([self.touch, self.release])
        self.assertEqual(self.robot.toggles, [False])
        event, = self.events
        self.assertEqual(event["type"], "release_height")
        self.assertAlmostEqual(event["planned_z_mm"], 101.)
        self.assertAlmostEqual(event["contact_z_mm"], 101.5)
        self.assertAlmostEqual(event["expected_open_z_mm"], 102.2)
        self.assertAlmostEqual(event["measured_z_mm"], 102.2)

    def test_open_loop_reports_height_and_no_contact(self):
        self.robot.z = .1004
        self.release.release_site = 0
        self.ex.run_actions([self.release])
        self.assertEqual(self.robot.toggles, [False])
        event, = self.events
        self.assertAlmostEqual(event["measured_z_mm"], 100.4)
        self.assertAlmostEqual(event["expected_open_z_mm"], 101.)
        self.assertEqual(event["release_site"], 0)
        self.assertIsNone(event["contact_z_mm"])

    def test_failed_open_does_not_publish_a_successful_release(self):
        def failed_toggle(_):
            raise RobotError("gripper toggle unconfirmed")
        self.robot.set_gripper = failed_toggle
        with self.assertRaisesRegex(RobotError, "gripper toggle unconfirmed"):
            self.ex.run_actions([self.release])
        self.assertTrue(self.robot.release_hold)
        self.assertEqual(self.events, [])

    def test_ros_holds_motion_and_automatic_open_until_operator_confirms_open(self):
        robot = RosRobot(self.cfg)
        robot.release_hold = "release withheld"
        robot.gripper_closed = True
        requests = []
        robot.req = lambda op, **kw: (requests.append(op), [])
        with self.assertRaisesRegex(RobotError, "release withheld"):
            robot.execute(None)
        with self.assertRaisesRegex(RobotError, "release withheld"):
            robot.set_gripper(False)
        self.assertEqual(requests, [])
        robot.confirm_gripper_state(True)
        self.assertTrue(robot.release_hold)
        robot.confirm_gripper_state(False)
        self.assertIsNone(robot.release_hold)
        self.assertFalse(robot.gripper_closed)

    def test_grasp_above_expected_height_never_closes(self):
        self.robot.z = .114
        self.robot.gripper_closed = False
        with self.assertRaisesRegex(GraspError, "grasp height"):
            self.ex.run_actions([Action("grip", closed=True, z_ref=.1)])
        self.assertEqual(self.robot.toggles, [])

    def test_requested_force_mode_never_moves_without_sensor(self):
        self.robot.has_force = lambda: False
        report = self.ex.run(structure.make([("flat", 0, 0, 0)], self.cfg))
        self.assertFalse(report.ok)
        self.assertIn("no fresh wrist force", report.error)
        self.assertEqual(self.robot.toggles, [])

    def test_trim_applies_only_to_final_TCP_and_not_to_design_or_staging(self):
        target = geometry.make_T(p=[.5, .19, .04])
        dims = self.cfg.dims
        for supports, guard, site, expected in [((), True, 0, -.003), ((), False, 0, -.001),
                                                 ((), False, None, 0.), ((3,), True, 4, .002)]:
            with self.subTest(supports=supports, guard=guard, site=site):
                resting, shift, gap = self.ex._release_geometry(target, dims, supports, False, np.zeros(3), guard, site)
                np.testing.assert_array_equal(resting, target)
                self.assertAlmostEqual(shift[2], 0. if guard else expected)
                self.assertAlmostEqual(gap, expected)

    def test_guarded_lintel_probe_clears_offset_posts_and_retains_original_grasps(self):
        cfg = Config.load(calib=None, overrides={"block_set": "mixed", "motion": {
            "guarded_place": True, "release_trim_stack": -.0005}})
        ex = Executor(cfg, self.robot, log=lambda _: None)
        design = generator.preset("pillars", cfg)
        steps = assembly.plan_assembly(design, cfg)
        beam = next(s for s in steps if s.supports and s.kind == "thick")
        options = ex._place_options(beam, "flat")
        raised, raised_T, _ = options[0]
        normal, normal_T, _ = next(o for o in options if "tip_lift" not in o[0].params)
        self.assertEqual(len(options), 2 * len(beam.options))
        self.assertAlmostEqual(raised_T[2, 3] - normal_T[2, 3], .003)
        np.testing.assert_allclose(raised_T @ raised.T_tcp_block, normal_T @ normal.T_tcp_block, atol=1e-12)

        # A 2 mm sideways bearing error is within the placement tolerance.
        # At the full guarded depth a standard fingertip overlaps that post.
        targets = assembly.target_poses(design, cfg)
        posts = [targets[s].copy() for s in beam.supports]
        for post in posts:
            post[:3, 3] += .002 * normal_T[:3, 1]
        ex.gw.set_blocks(posts, kinds=["thin"] * len(posts))
        for gr, T, collision in [(normal, normal_T, True), (raised, raised_T, False)]:
            low = T.copy()
            low[2, 3] -= ex.mo["place_drop"] + ex.mo["place_search"] + .0005
            reason = ex.gw.violation(low, gr.width, soft=tuple(range(len(posts))), table_clearance=0.)
            self.assertEqual(reason is not None, collision, reason)

        def ordinary(step):
            self.assertTrue(all("tip_lift" not in gr.params for gr, _, _ in ex._place_options(step, "flat")))
        ordinary(next(s for s in steps if s.orient == "flat" and s.kind == "thin"))
        ordinary(assembly.Step(beam.block, beam.orient, beam.T_target, beam.options, kind=beam.kind))
        cfg["motion"]["release_trim_stack"] = .002
        ordinary(beam)
        cfg["motion"]["release_trim_stack"] = -.0005
        ex._guard_on = False
        ordinary(beam)

    def test_guarded_turn_uses_checked_stroke_or_restores_original_plan(self):
        cases = [
            ("positive first", (0,), [.002, .004], 1, 0),
            ("positive alternate", (0,), [0., "unreachable", .004], 3, 2),
            ("no guarded stroke", (0,), [None, .004], 1, 0),
            ("table placement", (), [0., .004], 1, 0),
            ("bounded fallback", (0,), [0.] * 25, 17, 0),
        ]
        step = SimpleNamespace(block=3, T_target=np.eye(4), slide=None)
        source_pose = geometry.make_T(p=[.3, -.1, .08])
        for name, supports, depths, expected_calls, chosen in cases:
            with self.subTest(name=name):
                self.ex.world.set_block(0, source_pose)
                before = self.ex._snapshot()
                options = [(SimpleNamespace(kind="turn"), geometry.make_T(p=[.45, .1, .2 + i / 1000]), .003)
                           for i in range(len(depths))]
                attempts = []
                def trial(q, sb, grasp, place, *args, **kwargs):
                    np.testing.assert_equal(self.ex.world.block_T[0], source_pose)
                    i = len(attempts)
                    attempts.append(grasp)
                    self.ex.world.set_block(0, place)
                    self.ex._pick_fc = (i + 1) * .001
                    self.ex._bias_used[:] = i + 1
                    if depths[i] == "unreachable":
                        raise PlanError("blocked support approach")
                    return [Action("touch", miss="withhold release on no contact", search_depth=depths[i])], q
                with patch.object(self.ex, "plan_cycle", side_effect=trial):
                    gr, T, acts = self.ex._pick_cycle(step, object(), self.robot.get_q(), supports, None,
                                                       (.006,), options[0], iter(options[1:]), before)
                self.assertEqual(len(attempts), expected_calls)
                self.assertIs(gr, options[chosen][0])
                np.testing.assert_equal(T, options[chosen][1])
                np.testing.assert_equal(self.ex.world.block_T[0], T)
                self.assertEqual(self.ex._pick_fc, (chosen + 1) * .001)
                np.testing.assert_equal(self.ex._bias_used, np.full(2, chosen + 1))
                self.assertEqual(acts[0].search_depth, depths[chosen])
                self.assertTrue(acts[0].miss)

    def test_stop_during_guarded_turn_selection(self):
        self.robot.stop_event.set()
        option = (SimpleNamespace(kind="turn"), np.eye(4), .003)
        step = SimpleNamespace(block=3, T_target=np.eye(4), slide=None)
        with patch.object(self.ex, "plan_cycle", return_value=([Action("touch", search_depth=0.)], None)) as plan:
            with self.assertRaises(Stopped):
                self.ex._pick_cycle(step, object(), self.robot.get_q(), (0,), None, (.006,), option,
                                    iter([option]), self.ex._snapshot())
        self.assertEqual(plan.call_count, 1)
        self.assertFalse(self.robot.toggles)

    def test_expired_grasp_comparison_keeps_checked_contact_plan(self):
        option = (SimpleNamespace(kind="turn"), np.eye(4), .003)
        checked = [Action("touch", miss="withhold release on no contact", search_depth=0.)]
        step = SimpleNamespace(block=3, T_target=np.eye(4), slide=None)
        with patch.object(self.ex, "plan_cycle", return_value=(checked, None)) as plan, patch(
                "domino.executor.time.monotonic", side_effect=[10., 12.]):
            _, _, actions = self.ex._pick_cycle(step, object(), self.robot.get_q(), (0,), None,
                                                (.006,), option, iter([option]), self.ex._snapshot())
        self.assertIs(actions, checked)
        self.assertEqual(plan.call_count, 1)


def fault_rollouts():
    from domino.backends.sim import SimRobot
    for fault in ("endpoint high", "early force", "no contact"):
        cfg = Config.load(calib=None, overrides={"block_set": "thin", "motion": {"guarded_place": fault != "endpoint high"}})
        design = structure.make([("flat", 0, 0, 0)], cfg)
        supply = simsetup.random_supply(cfg, 1, 7, ["flat"])
        sim = SimRobot(cfg, supply)
        moves = []
        try:
            execute, guarded = sim.execute, sim.execute_guarded

            def move(traj):
                moves.append(traj.label)
                # A controller acknowledges "set down" after the preceding 15 mm hover.
                if fault == "endpoint high" and traj.label == "set down":
                    return
                execute(traj)

            def contact(traj, force):
                moves.append(traj.label)
                if fault == "early force" and traj.label == "set down":
                    return sim.get_q()
                if fault == "no contact" and traj.label == "touch down":
                    execute(traj)
                    return None
                return guarded(traj, force)

            sim.execute, sim.execute_guarded = move, contact
            report = Executor(cfg, sim, log=lambda _: None, verify=True).run(design)
            assert not report.ok and sim.release_hold and sim.gripper_closed, (fault, report.error)
            assert "retreat" not in moves, (fault, moves)
            held = sim.holding()
            assert held, (fault, held, report.error)
            retry = Executor(cfg, sim, log=lambda _: None).run(design)
            assert not retry.ok and sim.gripper_closed and "confirm the fingers are open" in retry.error
            print(f"{fault}: closed gripper retained block, repeat Execute withheld. {report.error}")
        finally:
            sim.close()


if __name__ == "__main__":
    simulate = "--sim" in sys.argv
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ReleaseHeight)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    if simulate:
        fault_rollouts()
        from scripts.test_reprinted_blocks import build
        # A thin post stands on the table, a grey beam spans two posts, and a flat
        # cap bears on both beams. Extreme settings exercise fingertip-limited probes.
        for guard in (False, True):
            for sign in (-1, 1):
                cfg = Config.load(calib=None, overrides={"block_set": "mixed", "motion": {
                    "guarded_place": guard, "release_trim_table": sign * .003, "release_trim_stack": sign * .002}})
                print(f"Release trims (mm) {cfg.release_trim_mm}, wrist guard {guard}", flush=True)
                build(cfg, (11, 22), 21, False)
