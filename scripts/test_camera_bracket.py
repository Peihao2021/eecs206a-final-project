"""Offline clearance regressions for the long wrist camera mount, including close-contact motion."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from domino import geometry as g
from domino.config import Config
from domino import scene as S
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


MOUNT = ("camera_bracket", "camera_bracket_holder")


def _min_dist(world, q, geoms, body):
    world.sc.set_arm(world.d, q)
    world.mj.mj_kinematics(world.m, world.d)
    m = world.m
    return min(world._dist(m.geom(name).id, gid, .3) for name in geoms for gid in range(m.ngeom)
               if m.body(m.geom_bodyid[gid]).name == body and m.geom_contype[gid])


def test_arm_clearance():
    cfg = Config.load(calib=None)
    world = PlanningWorld(cfg, 1)
    assert world.violation(world.seed) is None
    for name in MOUNT:
        part = world.m.geom(name).id
        assert world.sc.geom_kind[part] == S.K_CAMERA
        wrist2 = [pair for pair in world.self_pairs if part in pair and
                  any(world.m.body(world.m.geom_bodyid[gid]).name == "wrist_2_link" for gid in pair)]
        assert len(wrist2) == 2, "both moving wrist-2 collision capsules must be paired with the mount"
        checked = {world.m.body(world.m.geom_bodyid[gid]).name for pair in world.self_pairs
                   if part in pair for gid in pair}
        assert {"finger_l", "finger_r", "wrist_1_link", "wrist_2_link", "forearm_link"} <= checked
        assert "wrist_3_link" not in checked and "hande" not in checked
    # Only the clamp's fixed fit on the tool-coaxial wrist-2 capsule is exempt from the link clearance.
    relaxed = [p for p, c in zip(world.self_pairs, world.self_clearances)
               if (world.sc.geom_kind[p] == S.K_CAMERA).any() and c < world.camera_clearance]
    assert relaxed and all({world.m.body(world.m.geom_bodyid[gid]).name for gid in p} == {"wrist_2_link", "wrist_camera"}
                           for p in relaxed)

    cases = [
        ("forearm_link", [.376977, -2.225821, 2.299955, .989044, -1.322058, -5.161477]),
        ("wrist_1_link", [-2.061873, -1.529418, .22381, -3.805341, -1.991676, -4.001082]),
        ("table", [-1.451034, -1.289382, 2.591811, -2.882702, -.539042, -5.513478]),
    ]
    for body, q in cases:
        v = world.violation(q, clearance=0, finger_clearance=0)
        assert v is not None and v.startswith("camera bracket"), v
        if body == "table":
            assert v.endswith("hit the table"), v
        else:
            assert _min_dist(world, q, MOUNT, body) < world.camera_clearance, (body, v)


def test_pitched_wrist_hits_wrist_1():
    """The lab collision: pitching wrist 2 (a turn / angled pick) swings the holder onto wrist 1."""
    with patch.object(Config, "read_calibration", return_value={}):
        cfg = Config.load("baymax")
    world = PlanningWorld(cfg, 1)
    assert world.violation(world.seed) is None
    for deg in (-10, -20):           # ordinary wrist motion stays clear
        assert world.violation(world.seed + np.radians([0, 0, 0, 0, deg, 0]), clearance=0) is None
    q = world.seed + np.radians([0, 0, 0, 0, -25, 0])
    assert world.violation(q, clearance=0, finger_clearance=0) == "camera bracket holder near wrist_1_link"
    assert 0 < _min_dist(world, q, ("camera_bracket_holder",), "wrist_1_link") < world.camera_clearance
    # The old 10 mm link margin let this pose through.
    loose = PlanningWorld(cfg.copy({"camera": {"bracket": {"clearance": .010}}}), 1)
    assert loose.violation(q, clearance=0, finger_clearance=0) is None
    # The holder wraps the calibrated camera and hangs ~30 mm below the collar plate (toward the tool).
    m, d = world.m, world.d
    world.sc.set_arm(d, world.seed)
    world.mj.mj_kinematics(m, d)
    T_fl = world.fk(world.seed) @ g.inv_T(cfg.T_flange_tcp)
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])

    def corners(name):
        gid = m.geom(name).id
        return d.geom_xpos[gid] + (signs * m.geom_size[gid]) @ d.geom_xmat[gid].reshape(3, 3).T

    holder = m.geom("camera_bracket_holder").id
    inside = (corners("camera_housing") - d.geom_xpos[holder]) @ d.geom_xmat[holder].reshape(3, 3)
    assert (np.abs(inside) <= m.geom_size[holder] + 1e-9).all()
    flange = (corners("camera_bracket_holder") - T_fl[:3, 3]) @ T_fl[:3, :3]
    assert .030 <= flange[:, 2].max() <= .040
    assert np.linalg.norm(flange[:, :2], axis=1).max() >= cfg["camera"]["bracket"]["outer_radius"]


def test_mount_on_the_other_side_of_the_flange():
    # Alternate mounting transforms exercise adjacent moving bodies that the old collision exclusions hid.
    cfg = Config.load(calib=None, overrides={"camera": {"mount": {"xyz": [-.12, 0, -.09]}}})
    w = PlanningWorld(cfg, 1)
    assert w.violation(w.seed) == "camera housing near wrist_2_link"
    cfg = cfg.copy({"camera": {"mount": {"xyz": [0, .020, .124]}}})
    w = PlanningWorld(cfg, 1)
    # (the holder model stretches from the collar plate down to a camera this far out, so it reports first)
    assert w.violation(w.seed).startswith("camera ")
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
    for name in ("camera_housing", "camera_bracket", "camera_bracket_holder"):
        arm_id, grip_id = world.m.geom(name).id, gripper.m.geom(name).id
        np.testing.assert_allclose(world.d.geom_xpos[arm_id], gripper.d.geom_xpos[grip_id], atol=1e-9)
        np.testing.assert_allclose(world.d.geom_xmat[arm_id], gripper.d.geom_xmat[grip_id], atol=1e-9)

    beam = world.m.geom("camera_bracket").id
    R = world.d.geom_xmat[beam].reshape(3, 3)
    centre = world.d.geom_xpos[beam] - .035 * R[:, 0]      # under the plate, clear of the holder
    R_block = R @ g.rot_z(np.pi / 2)                          # long side across the plate
    block_half_z = cfg.dims_for("thin")[2] / 2
    for clearance in (.006, .020):
        # Physical surfaces are separated in both cases. Only the nearer target infringes the mount clearance.
        dz = world.m.geom_size[beam, 2] + block_half_z + clearance
        target = g.make_T(R_block, centre + dz * R[:, 2])
        world.set_block(0, target, "thin")
        gripper.set_blocks([target], ["thin"])
        params = dict(ignore=(0,), soft=(0, "table"), clearance=0, finger_clearance=0)
        expected = "camera bracket hit block 0" if clearance < world.camera_scene_clearance else None
        assert world.violation(q, **params) == expected, (clearance, world.violation(q, **params))
        assert gripper.violation(tcp, world.open_width, **params) == expected
        world.attach(0, g.inv_T(tcp) @ target)
        held = world.violation(q, held_ignore=(0,), held_table=False, **params)
        assert held == ("held block hits the camera bracket" if expected else None)
        world.detach(target)


if __name__ == "__main__":
    test_mount_prior()
    test_arm_clearance()
    test_pitched_wrist_hits_wrist_1()
    test_mount_on_the_other_side_of_the_flange()
    test_target_and_held_clearance()
    print("ok   camera mount prior, self/table clearance, protected grasp target and held-block clearance")
