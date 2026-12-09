"""MuJoCo models: UR7e + Robotiq Hand-E + wrist RGB-D camera + table + domino blocks.

The same builder produces
  * the physics world used for simulation rollouts (``mode='sim'``),
  * the planning world used for collision checking by the motion planner for BOTH the simulated
    and the real robot (``mode='plan'``), and
  * a tiny free-flying-gripper world for fast grasp/placement feasibility checks (``mode='gripper'``).

World frame == ROS ``base_link`` of the robot.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import geometry as g
from .config import ASSETS_DIR, RUNS_DIR, Config

ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]

# geom kinds used by the collision checker
K_OTHER, K_ARM, K_GRIPPER, K_FINGER, K_CAMERA, K_TABLE, K_BLOCK = range(7)

_GL_READY = False


def setup_gl() -> str:
    """Pick a working offscreen GL backend BEFORE mujoco is imported (egl -> glfw -> osmesa)."""
    global _GL_READY
    if _GL_READY or os.environ.get("MUJOCO_GL"):
        _GL_READY = True
        return os.environ.get("MUJOCO_GL", "")
    import subprocess
    import sys
    probe = ("import mujoco;m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=\"1\"/></worldbody></mujoco>');"
             "r=mujoco.Renderer(m,32,32);d=mujoco.MjData(m);mujoco.mj_forward(m,d);r.update_scene(d);r.render();print('GLOK')")
    order = ["egl", "glfw", "osmesa"] if os.environ.get("DISPLAY") else ["egl", "osmesa"]
    for backend in order:
        env = dict(os.environ, MUJOCO_GL=backend)
        if backend != "glfw":
            env["PYOPENGL_PLATFORM"] = backend
        try:
            out = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, timeout=40)
            if b"GLOK" in out.stdout:
                os.environ["MUJOCO_GL"] = backend
                if backend != "glfw":
                    os.environ["PYOPENGL_PLATFORM"] = backend
                _GL_READY = True
                return backend
        except Exception:
            pass
    os.environ["MUJOCO_GL"] = "disabled"
    _GL_READY = True
    return "disabled"


def gl_available() -> bool:
    return setup_gl() not in ("disabled",)


def _mj():
    setup_gl()
    import mujoco
    return mujoco


# ----------------------------------------------------------------------------- gripper
def add_hande(mj, spec, parent, cfg: Config, pos, quat, physics: bool, prefix: str = ""):
    """Hand-E from primitives (dimensions: config `gripper`, taken from the manufacturer's drawing).
    Local frame: z = approach (out of the flange), y = finger closing axis, origin on the flange.
    Fingers are two coupled slide joints; each is a straight tip section plus a base that leans outwards."""
    gr = cfg["gripper"]
    rb, lb = gr["body_radius"], gr["body_length"] + gr.get("tcp_z_trim", 0.0)
    lf, tf, wf = gr["finger_length"], gr["finger_thickness"], gr["finger_width"]
    stroke = (gr["open_width"] - gr["closed_width"]) / 2
    G = mj.mjtGeom
    hand = parent.add_body(name=prefix + "hande", pos=pos, quat=quat)
    hand.gravcomp = 1.0
    vis = dict(contype=0, conaffinity=0, group=2, density=0)
    col = dict(contype=3, conaffinity=3, group=3, rgba=[0.2, 0.6, 0.9, 0.25])
    # visual shell
    hand.add_geom(type=G.mjGEOM_CYLINDER, size=[rb, 0.008, 0], pos=[0, 0, 0.008], rgba=[0.62, 0.64, 0.67, 1], **vis)
    hand.add_geom(type=G.mjGEOM_CYLINDER, size=[rb, (lb * 0.52 - 0.016) / 2, 0], pos=[0, 0, 0.016 + (lb * 0.52 - 0.016) / 2],
                  rgba=[0.07, 0.08, 0.10, 1], **vis)
    hand.add_geom(type=G.mjGEOM_CYLINDER, size=[rb * 0.80, lb * 0.12, 0], pos=[0, 0, lb * 0.64], rgba=[0.09, 0.10, 0.13, 1], **vis)
    hand.add_geom(type=G.mjGEOM_BOX, size=[rb * 0.72, rb, lb * 0.12], pos=[0, 0, lb * 0.88], rgba=[0.07, 0.08, 0.10, 1], **vis)
    hand.add_geom(type=G.mjGEOM_BOX, size=[0.006, 0.002, 0.003], pos=[rb * 0.99, 0, lb * 0.22], rgba=[0.1, 0.45, 1.0, 1], **vis)
    # collision: disc approximated by 3 boxes over the full body length (boxes have analytic distance)
    c45 = rb / np.sqrt(2)
    for hx, hy in ((rb, rb * 0.414), (rb * 0.414, rb), (c45, c45)):
        hand.add_geom(type=G.mjGEOM_BOX, size=[hx, hy, lb / 2], pos=[0, 0, lb / 2], mass=0.3, **col)
    hand.add_site(name=prefix + "tcp", pos=[0, 0, lb + lf], size=[0.002, 0.002, 0.002], group=4)
    flat = float(np.clip(gr.get("finger_flat", lf), 0.004, lf))
    flare = float(gr.get("finger_flare", 0.0))
    hr, wr = float(gr.get("rack_height", 0.0)), float(gr.get("rack_width", wf))
    if hr > 0:                              # the slides the fingers are bolted to, on top of the body
        hand.add_geom(type=G.mjGEOM_BOX, size=[wr / 2, rb, hr / 2], pos=[0, 0, lb + hr / 2], mass=0.02, **col)
        hand.add_geom(type=G.mjGEOM_BOX, size=[wr / 2, rb, hr / 2], pos=[0, 0, lb + hr / 2], rgba=[0.55, 0.57, 0.60, 1], **vis)

    for name, sgn in (("finger_l", +1.0), ("finger_r", -1.0)):
        y0 = sgn * (gr["open_width"] / 2 + tf / 2)
        f = hand.add_body(name=prefix + name, pos=[0, y0, lb + lf / 2])
        f.gravcomp = 1.0
        f.add_joint(name=prefix + name, type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, -sgn, 0], range=[0, stroke + 1e-4],
                    damping=8.0, armature=0.02, frictionloss=0.2)
        con = dict(friction=[0.9, 0.01, 0.0002], condim=4, priority=1, solref=[0.003, 1],
                   solimp=[0.95, 0.995, 0.0005, 0.5, 2], contype=3, conaffinity=3, group=2)
        # straight tip section: the gripping face
        f.add_geom(name=prefix + name + "_pad", type=G.mjGEOM_BOX, size=[wf / 2, tf / 2, flat / 2],
                   pos=[0, 0, lf / 2 - flat / 2], mass=0.03, rgba=[0.72, 0.74, 0.77, 1], **con)
        if lf - flat > 1e-4:
            # base section: inner face set back (it never touches the block), outer face further out
            tb = tf + max(flare - 0.002, 0.0)
            f.add_geom(name=prefix + name + "_base", type=G.mjGEOM_BOX, size=[wf / 2, tb / 2, (lf - flat) / 2],
                       pos=[0, sgn * (0.002 + (tb - tf) / 2), -lf / 2 + (lf - flat) / 2], mass=0.02,
                       rgba=[0.66, 0.68, 0.71, 1], **con)
    if physics:
        t = spec.add_tendon(name=prefix + "grip")
        t.wrap_joint(prefix + "finger_l", 0.5)
        t.wrap_joint(prefix + "finger_r", 0.5)
        eq = spec.add_equality(name=prefix + "finger_sync", type=mj.mjtEq.mjEQ_JOINT, name1=prefix + "finger_l",
                               name2=prefix + "finger_r", objtype=mj.mjtObj.mjOBJ_JOINT)
        eq.data[:5] = [0, 1, 0, 0, 0]
        eq.solref = [0.004, 1]
        kp = 10000.0
        a = spec.add_actuator(name=prefix + "gripper", trntype=mj.mjtTrn.mjTRN_TENDON, target=prefix + "grip")
        a.gaintype = mj.mjtGain.mjGAIN_FIXED
        a.biastype = mj.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = kp
        a.biasprm[:3] = [0, -kp, -120.0]
        a.ctrlrange = [0, stroke]
        a.ctrllimited = True
        a.forcerange = [-gr["sim_force"], gr["sim_force"]]
        a.forcelimited = True
    return hand


def _camera_quat(R_opt: np.ndarray) -> np.ndarray:
    """MuJoCo camera looks along -z with +y up; OpenCV optical frame is z forward, y down."""
    return g.quat_from_R(R_opt @ np.diag([1.0, -1.0, -1.0]))


def sim_intrinsics(cfg: Config) -> tuple[np.ndarray, float]:
    """Calibrated optical intrinsics and vertical field of view of the rendered wrist camera."""
    K = cfg.K
    top = (K[1, 2] + 0.5) / K[1, 1]
    bottom = (cfg["camera"]["height"] - K[1, 2] - 0.5) / K[1, 1]
    return K, float(np.degrees(np.arctan(top) + np.arctan(bottom)))


def make_tag_png(tag_id: int = 7, dictionary: str = "DICT_5X5_250", px: int = 600) -> Path:
    import cv2
    import tempfile
    out = RUNS_DIR / "tmp" / f"tag_{dictionary}_{tag_id}_{px}.png"
    if out.is_file():
        return out
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    img = cv2.aruco.generateImageMarker(d, tag_id, px - 2 * (px // 8))
    img = cv2.copyMakeBorder(img, px // 8, px // 8, px // 8, px // 8, cv2.BORDER_CONSTANT, value=255)
    out.parent.mkdir(parents=True, exist_ok=True)
    success, png = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    if not success:
        raise RuntimeError("could not encode simulated marker texture")
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as temp:
        temp.write(png.tobytes())
    Path(temp.name).replace(out)
    return out


# ----------------------------------------------------------------------------- full scene
def _add_wrist_camera(mj, parent, cfg, T_parent_flange, T_fc):
    """Build the camera mount in the same frame as hand-eye calibration.

    The printed mount is a thin plate clamped on the collar between wrist 3 and the Hand-E. It runs out
    sideways in the flange plane (curved in plan view, so its envelope is wider than the plate) to a box that
    wraps the camera and hangs a few cm toward the tool. Geoms (all collision group 3, kind camera):
      camera_housing         the lens body around the calibrated optical frame
      camera_bracket         the plate, from the collar to the outer face of the holder
      camera_bracket_holder  the box around the camera at the outer end
    """
    T_parent_cam = T_parent_flange @ T_fc
    cam = parent.add_body(name="wrist_camera", pos=T_parent_cam[:3, 3], quat=g.quat_from_R(T_parent_cam[:3, :3]))
    cam.gravcomp = 1.0
    bracket = cfg["camera"]["bracket"]
    allowance = bracket["lens_to_center_allowance"]
    housing_half = np.array([0.045 + allowance, 0.0125, 0.0125])
    housing_pos = np.array([0.0, 0.0, -0.014])
    cam.add_geom(name="camera_shell", type=mj.mjtGeom.mjGEOM_BOX, size=[0.045, 0.0125, 0.0125],
                 pos=housing_pos, rgba=[0.75, 0.76, 0.78, 1], mass=0.07, contype=0, conaffinity=0, group=2)
    cam.add_geom(name="camera_housing", type=mj.mjtGeom.mjGEOM_BOX, size=housing_half,
                 pos=housing_pos, rgba=[0.75, 0.76, 0.78, 1], mass=0, contype=3, conaffinity=3, group=3)

    # Mount frame: radial `outward` toward the calibrated camera, `tangent` across it, flange z toward the tool.
    back = T_fc[:3, 3] + T_fc[:3, :3] @ housing_pos
    lateral = np.linalg.norm(back[:2])
    outward = np.r_[back[:2] / lateral, 0.0] if lateral > 1e-6 else np.array([0.0, 1.0, 0.0])
    tangent = np.array([-outward[1], outward[0], 0.0])
    R_mount = np.column_stack([outward, tangent, [0.0, 0.0, 1.0]])
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    corners = (T_fc[:3, :3] @ (housing_pos + signs * housing_half).T).T + T_fc[:3, 3]
    lo, hi = (corners @ R_mount).min(axis=0), (corners @ R_mount).max(axis=0)

    def box(name, a, b, rgba):
        """Box spanning mount coordinates a..b (radial, tangential, flange z)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        T_cam_box = g.inv_T(T_fc) @ g.make_T(R_mount, R_mount @ ((a + b) / 2))
        cam.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX, size=(b - a) / 2,
                     pos=T_cam_box[:3, 3], quat=g.quat_from_R(T_cam_box[:3, :3]),
                     rgba=rgba, mass=0, contype=3, conaffinity=3, group=3)

    # Holder: encloses the housing (with its allowance), reaches the configured outside radius and hangs
    # from the plate top down to holder_bottom (flange z).
    margin = 0.003
    r_out = max(bracket["outer_radius"], hi[0] + margin)
    r_in = min(lo[0] - margin, r_out - bracket["holder_depth"])
    t_mid = (lo[1] + hi[1]) / 2
    t_half = max((hi[1] - lo[1]) / 2 + margin, bracket["holder_width"] / 2)
    plate_top = bracket["plate_z"] - bracket["thickness"] / 2
    box("camera_bracket_holder", [r_in, t_mid - t_half, min(plate_top, lo[2] - margin)],
        [r_out, t_mid + t_half, max(bracket["holder_bottom"], hi[2] + margin)], [0.14, 0.14, 0.15, 1])
    # Plate: flat in the flange plane from the collar to the outer face; `width` covers its sideways bow.
    root = cfg["gripper"]["body_radius"]
    box("camera_bracket", [root, t_mid - bracket["width"] / 2, plate_top],
        [r_out, t_mid + bracket["width"] / 2, plate_top + bracket["thickness"]], [0.14, 0.14, 0.15, 1])
    return cam


def build(cfg: Config, n_blocks: int = 10, mode: str = "sim", T_flange_cam: np.ndarray | None = None,
          tag: dict | None = None, block_kinds: list[str] | None = None, corner_tag: dict | None = None) -> "Scene":
    """mode: 'sim' (physics + visuals) | 'plan' (collision checking only) | 'gripper' (free gripper)."""
    mj = _mj()
    G = mj.mjtGeom
    physics = mode == "sim"
    if block_kinds is not None and len(block_kinds) != n_blocks:
        raise ValueError("one kind is required for every block")
    tz = cfg.table_z
    T_fc = cfg.T_flange_cam if T_flange_cam is None else T_flange_cam

    if mode == "gripper":
        spec = mj.MjSpec()
        w = spec.worldbody
        mocap = w.add_body(name="gripper_mocap", mocap=True)
        add_hande(mj, spec, mocap, cfg, [0, 0, -cfg.tcp_length], [1, 0, 0, 0], physics=False)
        _add_wrist_camera(mj, mocap, cfg, g.inv_T(cfg.T_flange_tcp), T_fc)
        w.add_geom(name="table", type=G.mjGEOM_BOX, size=[2, 2, 0.05], pos=[0, 0, tz - 0.05])
    else:
        spec = mj.MjSpec.from_file(str(ASSETS_DIR / "universal_robots_ur5e" / "ur5e.xml"))
        spec.modelname = "ur7e_hande_domino"
        for coll in (spec.keys, spec.lights, spec.actuators):
            for item in list(coll):
                spec.delete(item)
        w = spec.worldbody
        # --- exact UR7e DH geometry; world == ROS base_link (menagerie world == controller base)
        d, a = cfg["robot"]["dh"]["d"], cfg["robot"]["dh"]["a"]
        spec.body("base").quat = [1, 0, 0, 0]
        spec.body("shoulder_link").pos = [0, 0, d[0]]
        spec.body("forearm_link").pos = [0, -0.131, -a[1]]
        spec.body("wrist_1_link").pos = [0, 0, -a[2]]
        spec.body("wrist_2_link").pos = [0, d[3] - 0.138 + 0.131, 0]
        spec.body("wrist_3_link").pos = [0, 0, d[4]]
        spec.site("attachment_site").pos = [0, d[5], 0]
        for b in spec.bodies:
            if b.name and b.name != "world":
                b.gravcomp = 1.0
        # collision filtering: the shoulder housing must not collide with the table it sits next to
        for b in spec.bodies:
            for gm in b.geoms:
                if gm.contype or gm.conaffinity:
                    if gm.type == G.mjGEOM_CYLINDER:          # flange puck -> capsule (analytic distances)
                        gm.type = G.mjGEOM_CAPSULE
                    bits = 2 if b.name == "shoulder_link" else 3
                    gm.contype, gm.conaffinity = bits, bits
        w3 = spec.body("wrist_3_link")
        q_flange = np.array([-1.0, 1.0, 0, 0]) / np.sqrt(2)      # attachment_site == DH flange frame
        R_flange = g.R_from_quat(q_flange)
        T_ft = cfg.T_flange_tcp
        hand_quat = g.quat_from_R(R_flange @ T_ft[:3, :3])
        add_hande(mj, spec, w3, cfg, [0, d[5], 0], hand_quat, physics=physics)
        # --- wrist camera (true mount in sim may differ from the configured guess)
        cam_body = _add_wrist_camera(mj, w3, cfg, g.make_T(R_flange, [0, d[5], 0]), T_fc)
        K = cfg.K
        width, height = cfg["camera"]["width"], cfg["camera"]["height"]
        # MuJoCo takes the principal offset from the centre of the raster, in the
        # opposite direction to the optical image coordinates. Sensor units cancel
        # when the focal length and the principal offset are both supplied in pixels.
        cam_body.add_camera(name="wrist", pos=[0, 0, 0], quat=_camera_quat(np.eye(3)),
                            resolution=[width, height], sensor_size=[width / height, 1],
                            focal_pixel=[K[0, 0], K[1, 1]],
                            principal_pixel=[(width - 1) / 2 - K[0, 2], (height - 1) / 2 - K[1, 2]])
        spec.add_exclude(bodyname1="wrist_camera", bodyname2="hande")
        # the wrist-2 housing capsule is coaxial with the tool and overlaps the flange by design
        spec.add_exclude(bodyname1="wrist_2_link", bodyname2="hande")
        # --- table (collision): large slab whose top is at table_z
        w.add_geom(name="table", type=G.mjGEOM_BOX, size=[1.5, 1.5, 0.05], pos=[0.0, 0.0, tz - 0.05],
                   friction=[cfg["block"]["friction"], 0.005, 0.0001], rgba=[0.80, 0.69, 0.52, 1],
                   contype=1, conaffinity=1, group=3 if physics else 0)
        if physics:
            # joint servos: stiff PD with velocity feed-forward (two actuators per joint)
            for i, jn in enumerate(ARM_JOINTS):
                big = i < 3
                kp, kv, fr = (12000.0, 900.0, 150.0) if big else (3500.0, 140.0, 28.0)
                ap = spec.add_actuator(name=f"pos_{i}", trntype=mj.mjtTrn.mjTRN_JOINT, target=jn)
                ap.gaintype, ap.biastype = mj.mjtGain.mjGAIN_FIXED, mj.mjtBias.mjBIAS_AFFINE
                ap.gainprm[0] = kp
                ap.biasprm[:3] = [0, -kp, 0]
                ap.forcerange, ap.forcelimited = [-fr, fr], True
                av = spec.add_actuator(name=f"vel_{i}", trntype=mj.mjtTrn.mjTRN_JOINT, target=jn)
                av.gaintype, av.biastype = mj.mjtGain.mjGAIN_FIXED, mj.mjtBias.mjBIAS_AFFINE
                av.gainprm[0] = kv
                av.biasprm[:3] = [0, 0, -kv]
                av.forcerange, av.forcelimited = [-fr, fr], True
            _add_visuals(mj, spec, cfg)
            for name, marker in (("tag", tag), ("corner_tag", corner_tag)):
                if marker is None:
                    continue
                png = make_tag_png(marker.get("id", 7), marker.get("dictionary", "DICT_5X5_250"))
                spec.add_texture(name=f"{name}_tex", type=mj.mjtTexture.mjTEXTURE_2D, file=str(png))
                m = spec.add_material(name=f"{name}_mat", texrepeat=[1, 1], texuniform=False, specular=0.0, shininess=0.0)
                m.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = f"{name}_tex"
                half = marker["size"] / 0.75 / 2       # the png has a white border of 1/8 on each side
                # a sheet of paper (0.15 mm); purely visual, so "touching the tag" means touching the table
                w.add_geom(name=name, type=G.mjGEOM_BOX, size=[half, half, 0.000075],
                           pos=[marker["xy"][0], marker["xy"][1], tz + 0.000075], quat=g.quat_from_R(g.rot_z(marker.get("yaw", 0.0))),
                           material=f"{name}_mat", contype=0, conaffinity=0, group=1)

    # --- blocks
    for i in range(n_blocks):
        kind = block_kinds[i] if block_kinds is not None else cfg.default_kind
        material = cfg.block_spec(kind)
        dims = cfg.dims_for(kind)
        b = w.add_body(name=f"block_{i}", pos=[3.0 + 0.12 * i, 3.0, 0.5])
        b.add_freejoint(name=f"block_{i}_j")
        b.add_geom(name=f"block_{i}_geom", type=G.mjGEOM_BOX, size=dims / 2, mass=material["mass"],
                   rgba=[*material["color"], 1], friction=[material["friction"], 0.004, 0.0001], condim=4,
                   solref=[0.003, 1], solimp=[0.95, 0.995, 0.0005, 0.5, 2], contype=1, conaffinity=1,
                   group=2 if physics else 0)

    o = spec.option
    o.timestep = cfg["sim"]["timestep"]
    o.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    o.cone = mj.mjtCone.mjCONE_ELLIPTIC
    o.impratio = 10
    o.noslip_iterations = 3 if physics else 0
    model = spec.compile()
    return Scene(model, cfg, n_blocks, mode)


def _add_visuals(mj, spec, cfg: Config):
    G = mj.mjtGeom
    w = spec.worldbody
    tz = cfg.table_z
    ws = cfg["workspace"]
    vis = spec.visual
    vis.global_.offwidth, vis.global_.offheight = 1920, 1200
    vis.quality.shadowsize = 4096
    vis.quality.offsamples = 4
    vis.headlight.ambient[:] = [0.30, 0.30, 0.30]
    vis.headlight.diffuse[:] = [0.22, 0.22, 0.22]
    vis.headlight.specular[:] = [0.05, 0.05, 0.05]
    vis.map.znear = 0.005
    vis.rgba.haze[:] = [0.92, 0.94, 0.96, 1]
    spec.add_texture(name="sky", type=mj.mjtTexture.mjTEXTURE_SKYBOX, builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.90, 0.93, 0.97], rgb2=[0.62, 0.68, 0.76], width=256, height=1536)
    spec.add_texture(name="floor_tex", type=mj.mjtTexture.mjTEXTURE_2D, builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.58, 0.59, 0.61], rgb2=[0.53, 0.54, 0.56], width=256, height=256)
    m = spec.add_material(name="floor_mat", texrepeat=[6, 6], texuniform=True, reflectance=0.03)
    m.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
    spec.add_material(name="wood", rgba=[0.72, 0.60, 0.44, 1], specular=0.05, shininess=0.1)
    spec.add_material(name="dark", rgba=[0.10, 0.10, 0.11, 1], specular=0.3, shininess=0.4)
    spec.add_material(name="zone_build", rgba=[0.16, 0.17, 0.19, 1], specular=0.0, shininess=0.0)
    spec.add_material(name="zone_supply", rgba=[0.33, 0.42, 0.55, 1], specular=0.0, shininess=0.0)
    floor_z = min(tz - 0.72, -0.72)
    w.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[5, 5, 0.1], pos=[0, 0, floor_z], material="floor_mat",
               contype=0, conaffinity=0, group=1)
    # table top slab + legs (visual only; the collision slab is the 'table' geom)
    bc, sc = np.array(ws["build"]["center"]), np.array(ws["supply"]["center"])
    mid = (bc + sc) / 2
    tx0, tx1 = min(0.12, mid[0] - 0.55), mid[0] + 0.42
    ty = max(abs(bc[1] - mid[1]), abs(sc[1] - mid[1])) + 0.45
    w.add_geom(name="table_top", type=G.mjGEOM_BOX, size=[(tx1 - tx0) / 2, ty, 0.015],
               pos=[(tx0 + tx1) / 2, mid[1], tz - 0.0152], material="wood", contype=0, conaffinity=0, group=1)
    for sx in (tx0 + 0.05, tx1 - 0.05):
        for sy in (mid[1] - ty + 0.05, mid[1] + ty - 0.05):
            h = tz - 0.03 - floor_z
            w.add_geom(type=G.mjGEOM_BOX, size=[0.02, 0.02, h / 2], pos=[sx, sy, floor_z + h / 2],
                       material="dark", contype=0, conaffinity=0, group=1)
    # robot pedestal
    h = -floor_z
    w.add_geom(name="pedestal", type=G.mjGEOM_CYLINDER, size=[0.085, h / 2, 0], pos=[0, 0, -h / 2 - 0.001],
               material="dark", contype=0, conaffinity=0, group=1)
    # zone markings: thin mats flush with the table top
    b, s = ws["build"], ws["supply"]
    w.add_geom(name="build_mat", type=G.mjGEOM_BOX, size=[b["size"][0] / 2, b["size"][1] / 2, 0.0003],
               pos=[b["center"][0], b["center"][1], tz - 0.0002], quat=g.quat_from_R(g.rot_z(np.radians(b["yaw_deg"]))),
               material="zone_build", contype=0, conaffinity=0, group=1)
    yaw = g.rot_z(np.radians(s.get("yaw_deg", 0.0)))
    for dx, dy, hx, hy in ((0, 1, s["size"][0] / 2, 0.002), (0, -1, s["size"][0] / 2, 0.002),
                           (1, 0, 0.002, s["size"][1] / 2), (-1, 0, 0.002, s["size"][1] / 2)):
        xy = np.array(s["center"]) + yaw[:2, :2] @ (np.array([dx, dy]) * s["size"] / 2)
        w.add_geom(type=G.mjGEOM_BOX, size=[hx, hy, 0.0003],
                   pos=[*xy, tz - 0.0002], quat=g.quat_from_R(yaw),
                   material="zone_supply", contype=0, conaffinity=0, group=1)
    # lights
    key = np.array([mid[0] + 0.5, mid[1] - 0.9, tz + 1.7])
    kd = np.array([mid[0], mid[1], tz]) - key
    w.add_light(name="key", pos=key, dir=kd / np.linalg.norm(kd), castshadow=True, diffuse=[0.52, 0.52, 0.50],
                specular=[0.1, 0.1, 0.1], cutoff=50, exponent=1)
    w.add_light(name="fill", pos=[mid[0] - 0.6, mid[1] + 1.2, tz + 1.5], dir=[0.4, -0.7, -1.0], castshadow=False,
                diffuse=[0.20, 0.21, 0.23], specular=[0, 0, 0])
    # video cameras
    def add_cam(name, pos, target, fovy):
        pos, target = np.asarray(pos, float), np.asarray(target, float)
        z = pos - target
        z /= np.linalg.norm(z)
        x = np.cross([0, 0, 1.0], z)
        x /= np.linalg.norm(x)
        w.add_camera(name=name, pos=pos, quat=g.quat_from_R(np.column_stack([x, np.cross(z, x), z])), fovy=fovy)

    c3 = np.array([mid[0], mid[1], tz])
    span = float(np.linalg.norm(bc - sc))
    add_cam("overview", c3 + [0.78 + 0.5 * span, -0.25 * span, 0.62 + 0.3 * span], c3 + [-0.10, 0, 0.10], 40)
    add_cam("build", [bc[0] + 0.40, bc[1] + 0.30, tz + 0.27], [bc[0], bc[1], tz + 0.045], 34)
    add_cam("supply", [sc[0] + 0.48, sc[1] - 0.34, tz + 0.36], [sc[0], sc[1], tz + 0.03], 38)
    add_cam("top", [mid[0], mid[1], tz + 1.25], [mid[0] + 1e-4, mid[1], tz], 40)


# ----------------------------------------------------------------------------- handles
class Scene:
    """Compiled model + the indices everybody needs."""

    def __init__(self, model, cfg: Config, n_blocks: int, mode: str):
        mj = _mj()
        self.mj = mj
        self.model = model
        self.cfg = cfg
        self.mode = mode
        self.n_blocks = n_blocks
        m = model
        if mode != "gripper":
            self.arm_qadr = np.array([m.joint(n).qposadr[0] for n in ARM_JOINTS])
            self.arm_dadr = np.array([m.joint(n).dofadr[0] for n in ARM_JOINTS])
            self.joint_lo = np.array([m.joint(n).range[0] for n in ARM_JOINTS])
            self.joint_hi = np.array([m.joint(n).range[1] for n in ARM_JOINTS])
            self.cam_id = m.camera("wrist").id
        else:
            self.mocap_id = m.body("gripper_mocap").mocapid[0]
        self.finger_qadr = np.array([m.joint("finger_l").qposadr[0], m.joint("finger_r").qposadr[0]])
        self.finger_dadr = np.array([m.joint("finger_l").dofadr[0], m.joint("finger_r").dofadr[0]])
        self.tcp_sid = m.site("tcp").id
        self.block_bid = np.array([m.body(f"block_{i}").id for i in range(n_blocks)], int)
        self.block_qadr = np.array([m.jnt_qposadr[m.body_jntadr[b]] for b in self.block_bid], int)
        self.block_dadr = np.array([m.jnt_dofadr[m.body_jntadr[b]] for b in self.block_bid], int)
        self.block_gid = np.array([m.geom(f"block_{i}_geom").id for i in range(n_blocks)], int)
        if mode == "sim":
            self.act_pos = np.array([m.actuator(f"pos_{i}").id for i in range(6)])
            self.act_vel = np.array([m.actuator(f"vel_{i}").id for i in range(6)])
            self.act_grip = m.actuator("gripper").id
        self.stroke = (cfg["gripper"]["open_width"] - cfg["gripper"]["closed_width"]) / 2
        # geom classification for the collision checker
        kind = np.zeros(m.ngeom, int)
        gblock = -np.ones(m.ngeom, int)
        hand_bodies = {m.body("hande").id}
        finger_bodies = {m.body("finger_l").id, m.body("finger_r").id}
        cam_bodies = {m.body("wrist_camera").id}
        for gi in range(m.ngeom):
            if not (m.geom_contype[gi] or m.geom_conaffinity[gi]):
                continue
            bid = m.geom_bodyid[gi]
            name = m.geom(gi).name
            if name == "table":
                kind[gi] = K_TABLE
            elif bid in self.block_bid:
                kind[gi] = K_BLOCK
                gblock[gi] = int(np.where(self.block_bid == bid)[0][0])
            elif bid in finger_bodies:
                kind[gi] = K_FINGER
            elif bid in hand_bodies:
                kind[gi] = K_GRIPPER
            elif bid in cam_bodies:
                kind[gi] = K_CAMERA
            elif bid != 0:
                kind[gi] = K_ARM
        self.geom_kind = kind
        self.geom_block = gblock

    def new_data(self):
        d = self.mj.MjData(self.model)
        return d

    # ------------------------------------------------------------------ state helpers
    def set_arm(self, data, q):
        data.qpos[self.arm_qadr] = q

    def get_arm(self, data) -> np.ndarray:
        return data.qpos[self.arm_qadr].copy()

    def set_opening(self, data, width: float):
        """Finger gap [m] -> finger joint positions."""
        q = np.clip((self.cfg["gripper"]["open_width"] - width) / 2, 0, self.stroke)
        data.qpos[self.finger_qadr] = q

    def get_opening(self, data) -> float:
        return float(self.cfg["gripper"]["open_width"] - data.qpos[self.finger_qadr].sum())

    def set_block(self, data, i: int, T: np.ndarray):
        a = self.block_qadr[i]
        data.qpos[a:a + 3] = T[:3, 3]
        data.qpos[a + 3:a + 7] = g.quat_from_R(T[:3, :3])
        d = self.block_dadr[i]
        data.qvel[d:d + 6] = 0

    def park_block(self, data, i: int):
        a = self.block_qadr[i]
        data.qpos[a:a + 3] = [3.0 + 0.12 * i, 3.0, 0.5]
        data.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        d = self.block_dadr[i]
        data.qvel[d:d + 6] = 0

    def get_block(self, data, i: int) -> np.ndarray:
        a = self.block_qadr[i]
        return g.make_T(g.R_from_quat(data.qpos[a + 3:a + 7]), data.qpos[a:a + 3])

    def tcp_pose(self, data) -> np.ndarray:
        return g.make_T(data.site_xmat[self.tcp_sid].reshape(3, 3), data.site_xpos[self.tcp_sid])

    def set_gripper_pose(self, data, T_tcp: np.ndarray):
        """'gripper' mode only: place the free-flying gripper so that its TCP is at T_tcp."""
        T = T_tcp.copy()
        data.mocap_pos[self.mocap_id] = T[:3, 3]
        data.mocap_quat[self.mocap_id] = g.quat_from_R(T[:3, :3])
