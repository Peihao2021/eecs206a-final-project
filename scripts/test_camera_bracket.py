"""Offline clearance regressions for the long wrist camera mount, including close-contact motion."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from domino import geometry as g
from domino.config import Config
from domino.world import GripperWorld, PlanningWorld


def test_mount_prior():
    with patch.object(Config, "read_calibration", return_value={}):
        baymax = Config.load("baymax")
        np.testing.assert_allclose(baymax.T_flange_cam[:3, 3], [-.028, .134, .021])
        assert Config.load(calib=None).T_flange_cam[1, 3] < 0
        manual = Config.load("baymax", overrides={"camera": {"mount": {"xyz": [.1, 0, .02]}}})
        np.testing.assert_allclose(manual.T_flange_cam[:3, 3], [.1, 0, .02])
    measured = g.make_T(g.rot_z(.12), [.02, -.11, .03])
    file = {"config": {"camera": {"mount": {"matrix": measured.tolist()}}}}
    with patch.object(Config, "read_calibration", return_value=file):
        np.testing.assert_allclose(Config.load("baymax").T_flange_cam, measured)


def test_arm_clearance():
    cfg = Config.load(calib=None)
    world = PlanningWorld(cfg, 1)
    assert world.violation(world.seed) is None
    boom = world.m.geom("camera_bracket").id
    wrist2 = [pair for pair in world.self_pairs if boom in pair and
              any(world.m.body(world.m.geom_bodyid[gid]).name == "wrist_2_link" for gid in pair)]
    assert len(wrist2) == 2, "both moving wrist-2 collision capsules must be paired with the bracket"
    checked = {world.m.body(world.m.geom_bodyid[gid]).name for pair in world.self_pairs
               if boom in pair for gid in pair}
    assert {"finger_l", "finger_r", "wrist_2_link", "forearm_link"} <= checked
    assert "wrist_3_link" not in checked and "hande" not in checked

    cases = [
        ("near forearm_link", [.376977, -2.225821, 2.299955, .989044, -1.322058, -5.161477]),
        ("near wrist_1_link", [-2.061873, -1.529418, .22381, -3.805341, -1.991676, -4.001082]),
        ("hit the table", [-1.451034, -1.289382, 2.591811, -2.882702, -.539042, -5.513478]),
    ]
    for expected, q in cases:
        assert world.violation(q, clearance=0, finger_clearance=0) == f"camera bracket {expected}"
        lens = world.m.geom("camera_housing").id
        assert world._dist(lens, world.table_gid, .2) >= world.camera_clearance
        for a, b in world.self_pairs:
            if lens in (a, b):
                assert world._dist(a, b, .2) >= world.camera_clearance


def test_mount_on_the_other_side_of_the_flange():
    # Alternate mounting transforms exercise adjacent moving bodies that the old collision exclusions hid.
    cfg = Config.load(calib=None, overrides={"camera": {"mount": {"xyz": [-.12, 0, -.09]}}})
    w = PlanningWorld(cfg, 1)
    assert w.violation(w.seed) == "camera housing near wrist_2_link"
    cfg = cfg.copy({"camera": {"mount": {"xyz": [0, .020, .124]}}})
    w = PlanningWorld(cfg, 1)
    assert w.violation(w.seed) == "camera housing near finger_l"
    gw = GripperWorld(cfg, 1)
    assert gw.violation(w.fk(w.seed), w.open_width) == "camera housing near the fingers"


def test_target_and_held_clearance():
    cfg = Config.load(calib=None, overrides={"camera": {"mount": {"xyz": [-.028, .134, .021]}},
                                              "gripper": {"closing_axis_deg": 90, "tcp_z_trim": .022}})
    world = PlanningWorld(cfg, 1)
    gripper = GripperWorld(cfg, 1)
    q = world.seed
    tcp = world.fk(q)
    assert world.violation(q) is None
    assert gripper.violation(tcp, world.open_width) is None
    for name in ("camera_housing", "camera_bracket"):
        arm_id, grip_id = world.m.geom(name).id, gripper.m.geom(name).id
        np.testing.assert_allclose(world.d.geom_xpos[arm_id], gripper.d.geom_xpos[grip_id], atol=1e-9)
        np.testing.assert_allclose(world.d.geom_xmat[arm_id], gripper.d.geom_xmat[grip_id], atol=1e-9)

    beam = world.m.geom("camera_bracket").id
    R = world.d.geom_xmat[beam].reshape(3, 3)
    centre = world.d.geom_xpos[beam] - .016 * R[:, 0]
    block_half_z = cfg.dims_for("thin")[2] / 2
    for clearance in (.006, .014):
        # Physical surfaces are separated in both cases. Only the nearer target infringes the mount clearance.
        dz = world.m.geom_size[beam, 2] + block_half_z + clearance
        target = g.make_T(R, centre + dz * R[:, 2])
        world.set_block(0, target, "thin")
        gripper.set_blocks([target], ["thin"])
        params = dict(ignore=(0,), soft=(0, "table"), clearance=0, finger_clearance=0)
        expected = "camera bracket hit block 0" if clearance < world.camera_clearance else None
        assert world.violation(q, **params) == expected, (clearance, world.violation(q, **params))
        assert gripper.violation(tcp, world.open_width, **params) == expected
        world.attach(0, g.inv_T(tcp) @ target)
        held = world.violation(q, held_ignore=(0,), held_table=False, **params)
        assert held == ("held block hits the camera bracket" if expected else None)
        world.detach(target)


if __name__ == "__main__":
    test_mount_prior()
    test_arm_clearance()
    test_mount_on_the_other_side_of_the_flange()
    test_target_and_held_clearance()
    print("ok   camera mount prior, self/table clearance, protected grasp target and held-block clearance")
