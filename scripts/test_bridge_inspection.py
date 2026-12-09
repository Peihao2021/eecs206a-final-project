"""Ray-cast a pair of gray lintels on four thin posts, with controlled wrist-depth errors."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from domino import assembly, generator, geometry, perception
from domino.config import Config
from domino.executor import BoundedPlacement, Executor, SupplyBlock, UncertainPlacement
from test_mixed_perception import painted, render


class BridgeInspection(unittest.TestCase):
    def setUp(self):
        self.cfg = Config.load(calib=None, overrides={"block_set": "mixed", "workspace": {
            "build": {"center": [0.50, 0.0], "yaw_deg": 0}}})
        self.design = generator.preset("pillars", self.cfg)
        self.ex = Executor(self.cfg, Mock(), log=lambda _: None)
        self.targets = assembly.target_poses(self.design, self.cfg)
        self.events = []
        self.ex.on_event = self.events.append
        self.plane = perception.Plane.level(self.cfg.table_z)
        self.ex.table_build = self.plane

    def check(self, block, observations, *, placed=None, fixed_camera=False):
        ids = list(range(block + 1)) if placed is None else placed
        for i in ids:
            b, T = self.design.blocks[i], self.targets[i]
            self.ex.slot_of[i] = i
            self.ex.world.set_block(i, T, b.kind)
            self.ex.supply.append(SupplyBlock(i, b.orient, T.copy(), used=True, kind=b.kind))
        b = self.design.blocks[block]
        step = assembly.Step(block, b.orient, self.targets[block],
                             supports=[j for j, _ in self.design.supporters(block, self.cfg)], kind=b.kind)
        self.ex._learn_release = Mock()
        self.views = []
        def look(xy, h, yaw, label):
            obs = observations[len(self.views)]          # None: the view has no depth at all
            dx, dy, dz, tilt, *heading = obs or (0, 0, 0, 0)
            if fixed_camera:
                xy = self.cfg["workspace"]["build"]["center"]
            camera = geometry.make_T(np.diag([1, -1, -1]), [*xy, h])
            tops = []
            for i in ids:
                b = self.design.blocks[i]
                xy = self.targets[i][:2, 3].copy()
                w, s = geometry.block_footprint(b.orient, self.cfg.dims_for(b.kind))
                z = b.hi(self.cfg)[2] / 1000
                if i == block:
                    xy += [dx, dy]
                    z += dz
                yaw = b.yaw + (heading[0] if i == block and heading else 0)
                tops.append((xy, np.radians(yaw), z, w, s))
            frame = render(self.cfg, camera, self.plane, tops)
            if tilt:
                top = tops[ids.index(block)]
                # Rotate this depth plane about its centre; the projected edge mask is unchanged.
                px = np.indices(frame.depth.shape)[1]
                ray_x = (px - frame.K[0, 2]) / frame.K[0, 0]
                mask = abs(frame.depth - (h - top[2])) < 0.0001
                world_x = camera[0, 3] + ray_x * frame.depth
                mask &= abs(world_x - top[0][0]) < top[3] / 2 + 0.001
                slope = np.tan(np.radians(tilt))
                frame.depth[mask] = (h - top[2] - slope * (camera[0, 3] - top[0][0])) / (1 + slope * ray_x[mask])
            if obs is None:
                frame.depth[:] = 0.0
            self.views.append(camera[:2, 3])
            return frame, camera
        self.ex.look = look
        return self.ex.check_placed(self.design, step, ids)

    def states(self):
        return [v["state"] for v in next(e for e in self.events if e["type"] == "placement_check")["views"]]

    def test_good_beams_and_crown_use_one_view(self):
        for i in (2, 5, 6):
            with self.subTest(i=i):
                self.setUp()
                self.assertEqual(self.check(i, [(0, 0, 0, 0)]), "ok")
                self.assertEqual(self.states(), ["ok"])
                self.ex._learn_release.assert_not_called()
                self.assertAlmostEqual(self.ex.support_height_error[i], 0, delta=0.001)

    def test_one_false_shift_on_correct_beam_does_not_move_it(self):
        result = self.check(5, [(0, 0.008, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)])
        self.assertEqual(result, "ok")
        self.assertEqual(self.states(), ["shifted", "ok", "ok"])
        check = self.ex._latest_verification["blocks"][5]
        self.assertEqual(check["decision_view"], 2)
        self.assertLess(np.linalg.norm(check["views"][check["decision_view"]]["offset_mm"]), 1)
        self.assertEqual(self.ex.slot_of[5], 5)
        self.ex._learn_release.assert_not_called()
        self.assertGreater(min(np.linalg.norm(a - b) for i, a in enumerate(self.views) for b in self.views[:i]), 0.03)

    def test_two_views_confirm_true_slip(self):
        result = self.check(5, [(0, 0.009, 0, 0), (0, 0.010, 0, 0)])
        self.assertTrue(result.startswith("ended up"), result)
        self.assertEqual(self.states(), ["shifted", "shifted"])
        self.assertNotIn(5, self.ex.slot_of)
        self.ex._learn_release.assert_called_once()
        sb = next(s for s in self.ex.supply if s.idx == 5)
        self.assertEqual(sb.support_slots, (3, 4))
        np.testing.assert_allclose(sb.T[:2, 3], self.targets[5][:2, 3] + [0, 0.010], atol=0.001)

    def test_three_disagreeing_edges_keep_building_by_default(self):
        self.assertEqual(self.check(5, [(0, 0.009, 0, 0), (0, -0.009, 0, 0), (0.009, 0, 0, 0)]), "ok")
        self.assertIn(5, self.ex.slot_of)
        self.ex._learn_release.assert_not_called()

    def test_three_disagreeing_edges_preserve_occupied_volume(self):
        self.ex.mo = dict(self.ex.mo, strict_checks=True)
        with self.assertRaises(BoundedPlacement):
            self.check(5, [(0, 0.009, 0, 0), (0, -0.009, 0, 0), (0.009, 0, 0, 0)])
        self.assertEqual(self.states(), ["shifted"] * 3)
        self.assertNotIn("decision_view", self.ex._latest_verification["blocks"][5])
        self.assertIn(5, self.ex.slot_of)
        self.assertIsNone(self.ex.world.block_kinds[5])
        self.ex._learn_release.assert_not_called()

    def test_replayed_pose_cannot_authorize_regrasp(self):
        # Neither a repair nor "assume it stands where released": every view puts it 8 mm off.
        for strict in (False, True):
            with self.subTest(strict=strict):
                self.setUp()
                self.ex.mo = dict(self.ex.mo, strict_checks=strict)
                with self.assertRaises(UncertainPlacement):
                    self.check(5, [(0, 0.008, 0, 0)] * 3, fixed_camera=True)
                self.ex._learn_release.assert_not_called()

    def test_raised_or_tilted_top_in_any_view_is_not_assumed_in_place(self):
        # The first view has no depth; another one measures the lintel 6 mm high or tilted.
        for second in ((0, 0, 0.006, 0), (0, 0, 0, 8)):
            with self.subTest(second=second):
                self.setUp()
                with self.assertRaises(UncertainPlacement):
                    self.check(5, [None, second, None])

    def test_lone_shifted_view_is_not_assumed_in_place(self):
        with self.assertRaises(UncertainPlacement):
            self.check(5, [None, (0, 0.008, 0, 0), None])

    def test_small_top_reading_keeps_building_either_sign(self):
        # A 1.6 mm reading asks for confirmation; the side views lose depth.
        for dz in (0.0016, -0.0016):
            with self.subTest(dz=dz):
                self.setUp()
                self.assertEqual(self.check(5, [(0, 0, dz, 0), None, None]), "ok")
                self.assertIn(5, self.ex.slot_of)

    def test_raised_or_tilted_lintel_blocks_next_support(self):
        for dz, tilt in [(0.007, 0), (0, 8)]:
            with self.subTest(dz=dz, tilt=tilt):
                self.setUp()
                with self.assertRaises(BoundedPlacement):
                    self.check(5, [(0, 0, dz, tilt)] * 3)
                self.assertEqual(self.states(), ["height", "height"])
                report = self.ex._latest_verification["blocks"][5]
                self.assertAlmostEqual(report["top_dz_mm"], dz * 1000, delta=0.6)
                self.assertAlmostEqual(report["top_tilt_deg"], tilt, delta=0.6)
                self.assertNotIn(5, self.ex.support_height_error)
                self.assertIn(5, self.ex.slot_of)

    def test_table_post_needs_correct_measured_height_after_depth_dropout(self):
        from domino import structure
        design = structure.make([("upright", 0, 0, 0)], self.cfg, kinds=["thin"])
        target = assembly.target_poses(design, self.cfg)[0]
        camera = geometry.make_T(np.diag([1, -1, -1]), [*target[:2, 3], self.cfg.table_z + .42])
        step = assembly.Step(0, "upright", target, supports=[], kind="thin")
        sb = SupplyBlock(0, "upright", target, used=True, kind="thin")
        boxes = [(design.blocks[0].lo(self.cfg), design.blocks[0].hi(self.cfg))]
        for height, dropout, surface, decision in [
                (.050, "none", "ok", "ok"), (.050, "sparse", "unknown", "ok"),
                (.038, "none", "height", "height"), (.038, "sparse", "unknown", "height"),
                (.041, "rim", "unknown", "height"), (.041, "one side", "missing", "height"),
                (0, "none", "missing", "absent")]:
            with self.subTest(height=height, dropout=dropout):
                tops = [(target[:2, 3], 0, height, .025, .010)] if height else []
                frame = render(self.cfg, camera, self.plane, tops)
                points, pixels = perception.deproject(frame.depth, frame.K)
                world = points @ camera[:3, :3].T + camera[:3, 3]
                is_top = world[:, 2] > self.cfg.table_z + .02
                dx, dy = (world[:, :2] - target[:2, 3]).T
                v, u = pixels.T
                if dropout == "sparse":
                    lost = (v % 3 != 0) | (u % 3 != 0)
                elif dropout == "rim":
                    lost = (abs(dx) <= .011) & (abs(dy) <= .0035)
                elif dropout == "one side":
                    lost = (dx > 0) & (abs(dy) <= .003)
                if dropout != "none":
                    frame.depth[v[is_top & lost], u[is_top & lost]] = 0
                _, seen = self.ex._observe_release(frame, camera, boxes, 0, step, sb)
                self.assertEqual(seen["surface"]["status"], surface)
                self.assertEqual(seen["state"], decision)
                if decision == "height":
                    self.assertAlmostEqual(seen["surface"]["top_dz_mm"], height * 1000 - 50, delta=.5)

    def test_colour_vote_cannot_certify_a_post_with_an_unknown_surface(self):
        from domino import structure
        design = structure.make([("upright", 0, 0, 0)], self.cfg, kinds=["thin"])
        target = assembly.target_poses(design, self.cfg)[0]
        xy = target[:2, 3]
        cam = geometry.make_T(np.diag([1, -1, -1]), [*xy, self.cfg.table_z + .42])
        # The centre footprint is 15 mm across and both stock types fit the depth.
        tops = [(xy + [-.06, -.035], .2, .05, .025, .010), (xy + [-.06, .035], -.4, .05, .025, .010),
                (xy + [.06, -.035], .6, .05, .025, .020), (xy + [.06, .035], 1.1, .05, .025, .020),
                (xy, 0, .05, .025, .015)]
        brown, grey = (150, 90, 55), (105, 108, 112)
        frame, world, pixels = painted(self.cfg, cam, self.plane, tops, [brown, brown, grey, grey, brown])
        dx, dy = (world[:, :2] - xy).T
        rim_hole = (world[:, 2] > self.cfg.table_z + .03) & (abs(dx) < .011) & (abs(dy) < .0035)
        v, u = pixels[rim_hole].T
        frame.depth[v, u] = 0
        step = assembly.Step(0, "upright", target, supports=[], kind="thin")
        boxes = [(design.blocks[0].lo(self.cfg), design.blocks[0].hi(self.cfg))]
        _, seen = self.ex._observe_release(frame, cam, boxes, 0, step, SupplyBlock(0, "upright", target, kind="thin"))
        detections = next(e["detections"] for e in self.events if e["type"] == "detect")
        at_target = [d for d in detections if np.linalg.norm(np.array([d["x"], d["y"]]) - xy) < .015]
        self.assertEqual([(d["kind"], d["outline_source"]) for d in at_target], [("thin", "depth+colour")])
        self.assertEqual(seen["surface"]["status"], "unknown")
        self.assertEqual(seen["state"], "unknown")

    def test_height_compensation_requires_consistency_between_views(self):
        self.assertEqual(self.check(5, [(0, 0, 0.003, 0), (0, 0, 0.003, 0)]), "ok")
        self.assertAlmostEqual(self.ex.support_height_error[5], 0.003, delta=0.0005)
        self.setUp()
        self.assertEqual(self.check(5, [(0, 0, -0.003, 0), (0, 0, 0.003, 0)]), "ok")
        self.assertNotIn(5, self.ex.support_height_error)

    def test_resume_protects_abnormal_beam_under_an_existing_crown(self):
        camera = geometry.make_T(np.diag([1, -1, -1]), [0.50, 0, 0.42])
        for height in (0.0, 0.008):
            with self.subTest(height=height):
                self.setUp()
                tops = []
                for i, b in enumerate(self.design.blocks):
                    w, s = geometry.block_footprint(b.orient, self.cfg.dims_for(b.kind))
                    z = b.hi(self.cfg)[2] / 1000 + (height if i == 2 else 0)
                    tops.append((self.targets[i][:2, 3], np.radians(b.yaw), z, w, s))
                frame = render(self.cfg, camera, self.plane, tops)
                self.ex._build_view = frame, camera, []
                ids = self.ex._adopt_existing(self.design)
                self.assertEqual(ids, set(range(7)))
                if height:
                    self.assertIn(2, self.ex.unconfirmed_existing)
                    self.assertIn(6, self.ex.unconfirmed_existing)
                    self.assertIsNone(self.ex.world.block_kinds[self.ex.slot_of[2]])
                else:
                    self.assertFalse(self.ex.unconfirmed_existing)

    def test_elevated_load_bearing_post_must_stop_turning(self):
        from domino import structure
        for readings, settled in [([4.5, 5.0], True), ([4.5, 7.5, 12.5], False)]:
            with self.subTest(readings=readings):
                self.setUp()
                self.design = structure.make([("flat", 0, 0, 0), ("upright", 90, 0, 0), ("flat", 0, 0, 0)],
                                             self.cfg, kinds=["thin"] * 3)
                self.targets = assembly.target_poses(self.design, self.cfg)
                frames = [(0, 0, 0, 0, a) for a in readings]
                if settled:
                    self.assertEqual(self.check(1, frames), "ok")
                    self.assertEqual(len(self.views), 2)
                else:
                    with self.assertRaises(BoundedPlacement):
                        self.check(1, frames)
                    self.assertIn(1, self.ex.slot_of)
                    self.assertEqual(len(self.views), 3)

    def test_operator_decides_an_undecidable_post(self):
        from domino import structure
        for answer in ("continue", "stop"):
            with self.subTest(answer=answer):
                self.setUp()
                self.design = structure.make([("flat", 0, 0, 0), ("upright", 90, 0, 0), ("flat", 0, 0, 0)],
                                             self.cfg, kinds=["thin"] * 3)
                self.targets = assembly.target_poses(self.design, self.cfg)
                self.ex.ask = Mock(return_value=answer)
                frames = [(0, 0, 0, 0, a) for a in [4.5, 7.5, 12.5]]
                if answer == "continue":
                    self.assertEqual(self.check(1, frames), "ok")
                else:
                    with self.assertRaises(BoundedPlacement):
                        self.check(1, frames)
                self.assertIn(1, self.ex.slot_of)
                self.ex.ask.assert_called_once()
                question = self.ex.ask.call_args[0][0]
                self.assertEqual([o["value"] for o in question["options"]], ["continue", "stop"])
                self.assertIn("block #1", question["title"])
                self.assertIn("on block #0", question["text"])

    def test_visible_ends_identify_rotated_support_under_a_cap(self):
        from domino import structure
        self.design = structure.make([("flat", 90, 0, 0), ("upright", 90, 0, 2.5), ("flat", 0, 0, 0)],
                                     self.cfg, kinds=["thin"] * 3)
        boxes = [(b.lo(self.cfg), b.hi(self.cfg)) for b in self.design.blocks]
        def observe(xy, heading):
            camera = geometry.make_T(np.diag([1, -1, -1]), [*xy, 0.4])
            tops = []
            for i, b in enumerate(self.design.blocks):
                w, s = geometry.block_footprint(b.orient, self.cfg.dims_for(b.kind))
                pos = self.cfg.T_base_build[:2, 3] + np.array([b.x, b.y]) / 1000
                tops.append((pos, np.radians(b.yaw + (heading if i == 0 else 0)),
                             boxes[i][1][2] / 1000, w, s))
            return render(self.cfg, camera, self.plane, tops), camera
        centre = self.cfg["workspace"]["build"]["center"]
        for subsequent in ([11, 11], [0, 0]):
            frame, camera = observe(centre, 11)
            result = perception.measure_structure(frame, camera, self.cfg, self.cfg.T_base_build, boxes)
            for i, r in enumerate(result["blocks"]):
                r["block"] = i
            self.assertEqual(result["blocks"][0]["status"], "shifted")
            self.assertEqual(result["blocks"][0]["outline"], "visible corners")
            self.assertAlmostEqual(result["blocks"][0]["yaw_error_deg"], 11, delta=1.5)
            self.assertFalse(result["blocks"][1]["pose_verified"])
            angles = iter(subsequent)
            self.ex.look = lambda xy, *_: observe(xy, next(angles))
            if subsequent[0]:
                with self.assertRaisesRegex(UncertainPlacement, "loaded"):
                    self.ex._confirm_loaded_outlines(self.design, result)
                self.assertEqual(result["blocks"][0]["status"], "shifted")
            else:
                self.ex._confirm_loaded_outlines(self.design, result)
                self.assertTrue(result["ok"])
    def test_final_check_keeps_loaded_beam(self):
        from domino.executor import Report
        result = {"blocks": [{"block": 5, "status": "shifted", "offset_mm": [9, 0]}]}
        self.ex.check_placed = Mock()
        self.ex.do_pick_place = Mock()
        self.ex._repair_final_shift(self.design, Report(verify=result))
        self.ex.check_placed.assert_not_called()
        self.ex.do_pick_place.assert_not_called()



class BridgeExecution(unittest.TestCase):
    def run_with_depth_fault(self, bad_height):
        from domino import simsetup
        from domino.backends.sim import SimRobot

        cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
        design = generator.preset("pillars", cfg)
        materials = [b.kind for b in design.blocks]
        kinds = simsetup.supply_kinds(cfg, 11, 70, materials)
        stock = simsetup.random_supply(cfg, len(kinds), 70, kinds=kinds, orients=["flat"] * len(kinds))
        targets = assembly.target_poses(design, cfg)
        order = assembly.plan_assembly(design, cfg)
        first_beam = next(step.block for step in order if design.blocks[step.block].kind == "thick")
        second_beam = 5 if first_beam == 2 else 2
        sim = SimRobot(cfg, stock, block_kinds=kinds)
        try:
            events = []
            ex = Executor(cfg, sim, verify=True, log=lambda _: None, on_event=events.append)
            capture = sim.capture
            bad_views = 0
            def fault_in_one_beam():
                nonlocal bad_views
                if (sim._sub != "checking the placement" or f"block #{first_beam} ->" not in ex._label
                        or not bad_height and bad_views):
                    return capture()
                # Corrupt only the RGB-D observation. The physical contacts and ground truth stay intact.
                body = min(range(sim.n), key=lambda k: np.linalg.norm(sim.block_pose(k)[:3, 3] - targets[first_beam][:3, 3]))
                original = sim.block_pose(body).copy()
                pose = original.copy()
                if bad_height:
                    pose[2, 3] += 0.008
                else:
                    pose[:3, 3] += cfg.T_base_build[:3, 1] * 0.009
                sim.sc.set_block(sim.d, body, pose)
                sim.mj.mj_forward(sim.m, sim.d)
                try:
                    bad_views += 1
                    return capture()
                finally:
                    sim.sc.set_block(sim.d, body, original)
                    sim.mj.mj_forward(sim.m, sim.d)
            sim.capture = fault_in_one_beam
            report = ex.run(design)
            sim.wait(0.4)
            errors = simsetup.placement_errors(targets, sim.block_poses(), materials, kinds)
            steps = {s["block"]: s for s in report.steps}
            self.assertEqual(steps[second_beam]["attempts"], 1)
            self.assertTrue(errors[second_beam]["ok"])
            self.assertTrue(errors[first_beam]["ok"])
            checks = [e for e in events if e["type"] == "placement_check" and e["block"] == first_beam]
            self.assertEqual(len(checks), 1)
            if bad_height:
                self.assertFalse(report.ok)
                self.assertIn("partial build", report.error)
                self.assertEqual(steps[first_beam]["state"], "unconfirmed")
                self.assertEqual(steps[6]["state"], "skipped")
                self.assertEqual(checks[0]["decision"], "height")
                self.assertEqual(bad_views, 2)
            else:
                self.assertTrue(report.ok, report.error)
                self.assertTrue(all(e["ok"] for e in errors), errors)
                self.assertEqual([v["state"] for v in checks[0]["views"]], ["shifted", "ok", "ok"])
                self.assertTrue(all(step["attempts"] == 1 for step in report.steps))
        finally:
            sim.close()

    def test_physics_build_rejects_one_corrupt_beam_frame(self):
        self.run_with_depth_fault(False)

    def test_confirmed_height_discrepancy_preserves_beam_and_finishes_independent_side(self):
        self.run_with_depth_fault(True)

    def resumed_beam(self, persistent):
        from domino import simsetup
        from domino.backends.sim import SimRobot
        cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
        design = generator.preset("pillars", cfg)
        targets = assembly.target_poses(design, cfg)
        materials = [b.kind for b in design.blocks]
        # The existing left beam and its two pillars are already standing. A partial run does
        # not need the crown in supply when its known abnormal support has been reserved.
        kinds = materials[:6] if persistent else materials
        stock = targets[:3] + simsetup.random_supply(
            cfg, len(kinds) - 3, 70, kinds=kinds[3:], orients=["flat"] * (len(kinds) - 3))
        sim = SimRobot(cfg, stock, block_kinds=kinds)
        try:
            ex = Executor(cfg, sim, verify=True, log=lambda _: None)
            look = ex.look
            count = 0
            def inspect(xy, height, yaw=None, label="look"):
                nonlocal count
                frame, camera = look(xy, height, yaw, label)
                if label not in ("scan build area", "check from the other side") or ex._label != "Scanning the supply area":
                    return frame, camera
                if count and not persistent:
                    return frame, camera
                original = sim.block_pose(2).copy()
                fake = original.copy()
                if persistent:
                    fake[2, 3] += 0.008
                else:
                    fake[:3, 3] += cfg.T_base_build[:3, 1] * 0.009
                sim.sc.set_block(sim.d, 2, fake)
                sim.mj.mj_forward(sim.m, sim.d)
                try:
                    count += 1
                    return sim.capture(), camera
                finally:
                    sim.sc.set_block(sim.d, 2, original)
                    sim.mj.mj_forward(sim.m, sim.d)
            ex.look = inspect
            rep = ex.run(design)
            steps = {s["block"]: s for s in rep.steps}
            self.assertEqual(steps[5]["attempts"], 1, (rep.error, steps))
            self.assertEqual(count, 2 if persistent else 1)
            if persistent:
                self.assertIn("partial build", rep.error)
                self.assertIn(2, ex.unconfirmed_existing)
                self.assertEqual(steps[2]["attempts"], 0)
                self.assertEqual(steps[6]["state"], "skipped")
                self.assertEqual(ex.inventory["by_kind"]["thin"]["needed"], 2)
            else:
                self.assertTrue(rep.ok, rep.error)
                self.assertEqual(set(steps), {3, 4, 5, 6})
                self.assertFalse(ex.unconfirmed_existing)
            sim.wait(0.3)
            e = simsetup.placement_errors(targets[:len(kinds)], sim.block_poses(), kinds, kinds)
            self.assertTrue(all(m["ok"] for m in e), e)
        finally:
            sim.close()

    def test_resume_one_bad_depth_image_keeps_true_beam_and_completes(self):
        self.resumed_beam(False)

    def test_resume_persistent_height_reserves_beam_and_builds_other_side(self):
        self.resumed_beam(True)

    def test_scanned_twin_explains_unconfirmed_existing_site(self):
        from unittest.mock import patch
        from fastapi import HTTPException
        from domino import server
        cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
        s = generator.preset("pillars", cfg)
        with patch.object(server.ST, "cfg", cfg), patch.object(server.ST, "scan", {"unconfirmed_existing": {2: "height"}}):
            with self.assertRaises(HTTPException) as caught:
                server.api_sim_start({"structure": s.to_json(), "source": "scan"})
        self.assertEqual(caught.exception.status_code, 409)
        self.assertIn("#2", caught.exception.detail)


if __name__ == "__main__":
    unittest.main()
