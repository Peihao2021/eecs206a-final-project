# Domino Builder

Design a 3D structure of domino blocks in the browser, check that it can be built, rehearse it in a
MuJoCo digital twin, then build it with a UR7e arm, a Robotiq Hand-E gripper and a wrist-mounted
RealSense RGB-D camera. The simulator and the real robot run the same planning and execution code.

EECS 206A, Fall 2026, Team 24 · Project website: https://peihao.li/eecs206a-final-project/

```
design (drag & drop, presets, random, LLM agent)
  -> buildability check: build order, gripper clearance, physics with ±2.5 mm placement error
  -> simulation in MuJoCo
  -> real robot: scan the table -> detect blocks -> plan -> pick -> place -> check every block with the wrist camera
```

The robot side uses no MoveIt: closed-form IK, collision checking, RRT-Connect, Cartesian moves, time
scaling, depth-based block detection and hand-eye calibration are all in this repository.

## Requirements

- Linux with Python 3.10+. On the first run `./run.sh` creates `.venv` and installs `requirements.txt`
  (about a minute; it fetches `uv` if `python3-venv` is missing).
- Simulation needs nothing else. Rendering is headless (EGL or OSMesa).
- Real robot: the EECS 106A lab station with ROS 2, `ur7e_utils` and `realsense2_camera`. The app does
  not import ROS itself; it starts `bridge/ros2_bridge.py` with the system's ROS Python.

## Quick start

```bash
git clone https://github.com/Peihao2021/eecs206a-final-project.git
cd eecs206a-final-project
./run.sh --selftest    # environment check + one simulated build
./run.sh               # web app
```

A healthy self-test ends like this:

```
ok    closed-form IK round trip
ok    assembly planner + physics check on preset 'gate' (order [1, 0, 2, 3])
ok    full simulated build (scan -> plan -> upright / knock-down / side pick -> place): 4 blocks, worst error 0.89 mm, robot time 59 s
ALL GOOD  (8.1 s)
```

`./run.sh` prints `Domino assembly UI: http://localhost:<port>` and opens a browser. Use `PORT=8000 ./run.sh`
for a fixed port, `--host 0.0.0.0` to reach it from the network and `--no-browser` to skip the browser.
On a remote machine: `PORT=8000 ./run.sh` there and `ssh -L 8000:localhost:8000 user@host` here.

## Using the web app

**1 Design.** Choose the blocks on the table: `thin` (50×25×10 mm), `thick` (50×25×20 mm) or `mixed`
(then *Material for the next block* sets each block's kind). Pick Upright, On edge or Flat (`U`/`S`/`F`)
and click on the plate or on top of a block. Drag to move, `R` rotates, `Del` deletes, `Ctrl+Z` undoes.
You can also load a preset (Bridge, Gate, Double bridge, Capped double bridge, Pyramid, ...), generate a
random structure, or describe one in a sentence with *Agent design* (needs an OpenAI key). The side panel
shows live whether the structure is **Buildable**, the build order, the grasp for each block and the stock
needed for direct picks. Designs are saved and loaded as JSON.

**2 Simulate.** Pick how the stock starts on the table (*As in the design, in rows* lays out exactly what
the structure needs plus one spare of each kind) and the allowed pick routes, then *Run simulation and
record video*. You see the rollout live in 3D with a step log (scan, plan, pick, place, check). At the end
the page lists each block's placement error, normally a few millimetres or less, and offers the video
(`runs/<job>/rollout.mp4`).

**3 Real robot.** See below.

### Pick routes

| Route | What the arm does |
|---|---|
| `same` (Direct) | The block already rests as it will in the structure: pick from above, place from above. |
| `knock` | Push a standing block over with the wrist vertical, then pick it lying flat. |
| `turn` | Pinch it with a tilted wrist and turn it 90° on the way; also stands fallen posts back up. |
| `regrasp`, `angled` | Set down and re-grasp on the table, or angled picks. Simulate tab only. |

The real-robot page offers *Direct only* (default), *Direct, or knock* and *Direct, knock, or turn*. Before
the arm moves, the scan checks that the blocks on the table can supply the design with the chosen routes
and otherwise says what to put down (for example `put down 1 more thin lying flat`).

## Running on the real robot

Three terminals on the lab machine, each after `distrobox enter ros2`:

```bash
ros2 run ur7e_utils enable_comms                                      # robot driver
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true   # wrist camera
cd eecs206a-final-project && git pull && PORT=8000 ./run.sh           # this app
```

Open the **3 Real robot** tab and work from top to bottom. Results are stored per robot in
`calibration/<robot>.json` (name from `EE106_UR_ROBOT_NAME` or `DOMINO_ROBOT`), so steps 2–6 are done once
per station and only repeated when the camera, fingers or work areas change.

| Step | What to do | Expected result |
|---|---|---|
| 1 Connect | *Connect* | Status ticks turn green, the camera image appears, the log shows `FK vs TF ... mm`. |
| 2 Observe pose | `ros2 run ur7e_utils tuck`, gripper pointing down 35–45 cm above the table, *Save current pose*. Jog buttons (or W/S/A/D/R/F/Q/E) adjust it if the camera does not see the whole table. | The camera image covers the supply and build areas. |
| 3 Gripper | Make the open/closed pill match the real fingers, answer *Side by side* or *One behind the other*. | Tick turns green. |
| 4 Camera calibration | Lay the ArUco print (black square 150 mm) flat on the empty table under the camera, enter the side (or leave blank), *Calibrate camera*. | About 16 views, then `✓ corner error median ... px` and the result is saved. On failure the message says why (marker moved, too few views, typed side far off). |
| 5 Fingertip touch-off | *Auto touch* (wrist force sensor), or *Approach only* + manual steps + *Set*. | Gripper length saved. After a recalibration the log says `fingertip touch-off carried over` and this step is skipped. |
| 6 Work areas | *Edit areas on camera image*, drag the supply and build rectangles, *Save areas*. | Both rectangles drawn on the camera image. |
| 7 Build | Remove the marker, choose pick routes and speed (default 60 %), then *① Scan the table*, optionally *② Simulate with the scanned blocks*, then *③ EXECUTE ON THE ROBOT*. | See below. |

During a build the log shows each step. After every release the wrist camera checks the block: a block more
than 5 mm or 7° off is picked again, a fallen post is stood back up or replaced, and when the camera cannot
decide, the page asks the operator. The result lists every block's measured offset and the time per step.
**■ STOP** (top right) is always available. After a protective stop run `ros2 run ur7e_utils reset_state`
and press *Execute* again: blocks already in place are recognised and the build continues.
*Pack latest task (ZIP)* exports the images, poses and decisions of the last job for debugging.

**Laying out the blocks.** Put each block in the supply area the way it will rest in the structure
(standing, lying flat or on edge); with *Direct only* every block is then one pick and one place. A lying
target can also come from a standing block with *Direct, or knock* (about 8 s more per block). The position
in the supply area does not matter, only the kind and the pose. Use rows of at most 4 blocks about 8 cm
apart with at least 2 cm between blocks, in the half of the supply area nearest the robot (top-down picks
reach about 0.9 m from the base), and add one spare of each kind and pose. Keep the build plate empty.

**Speed.** The speed slider on the teach pendant multiplies the web page's speed; set it to 100 %. In the
twin, the 6-block *Capped double bridge* with direct picks takes about 80 s of robot motion at 60 %.

## Command-line tools

```bash
# one simulated build, optionally with a video
.venv/bin/python scripts/sim_run.py --preset capped_bridge --block-set mixed --video runs/capped_bridge.mp4
```

Prints the step log, then one line per block (`block 0: pos 0.23 mm  ang 0.04 deg  OK`) and a summary
(`[capped_bridge] ok=True ... robot_time=82s`). Use `--json design.json` for a saved design and
`--stock-pose upright|side|flat|mixed` for the starting poses.

```bash
# all presets + 16 random designs in parallel; --stress adds calibration error, depth noise, friction and table tilt
.venv/bin/python scripts/batch_test.py --verify
.venv/bin/python scripts/batch_test.py --verify --stress --stock-pose design --set 'motion.routes=["same"]'
```

Prints one line per build (`ok   bridge#0  n= 3 [uuf] worst 1.20 mm  motion 43.1s`) and ends with
`N/M succeeded`.

**Real-robot code path without hardware.** `scripts/fake_lab.py` serves the MuJoCo twin behind the same
ROS 2 topics as the lab station (with a perturbed camera mount, gripper length and table height). Run it
with a Python that has `rclpy`, `mujoco` and `opencv`:

```bash
python scripts/fake_lab.py --rate 4                 # terminal 1: fake lab station
python bridge/ros2_bridge.py --port 5761            # terminal 2: bridge
.venv/bin/python scripts/test_fake_lab.py gate      # terminal 3: clicks through the Real robot tab end to end
```

## Tests

```bash
for t in scripts/test_*.py; do .venv/bin/python "$t" || echo "FAILED: $t"; done
```

Each test prints `PASS`/`OK` lines and exits non-zero on failure. `test_ros_timeouts.py` and
`test_fake_lab.py` need ROS 2 (see above). Extra modes: `test_calibration.py --api-state | --table-check |
--auto-touch`, `test_mixed_perception.py --sim`, `test_release_height.py --sim`.

## Configuration

- `config/default.yaml` holds every parameter (blocks, gripper, camera, workspace, motion, perception).
  Put overrides in `config/local.yaml` (same structure, only the keys you change; not committed).
- Useful keys: `motion.routes`, `motion.speed`, `motion.strict_checks` (false: keep building when a check
  cannot decide), `motion.ask_operator`, `block_sets.thin.mass` / `block_sets.thick.mass`.
- Environment variables: `DOMINO_BLOCKS=thin|thick|mixed` fixes the block set, `EE106_UR_ROBOT_NAME` or
  `DOMINO_ROBOT` selects the calibration file, `OPENAI_API_KEY` (or a `.env` file, or the key field in the
  page) enables *Agent design*, `DOMINO_LLM_MODEL` picks its model, `DOMINO_BRIDGE_PYTHON` the Python that
  runs the ROS bridge.

## Repository layout

| Path | Contents |
|---|---|
| `run.sh` | Setup and launcher |
| `domino/server.py`, `web/` | FastAPI server and the three.js web page |
| `domino/structure.py`, `assembly.py`, `generator.py` | Design rules, build order and stability check, presets / random / LLM designs |
| `domino/kinematics.py`, `world.py`, `planner.py`, `grasps.py` | UR7e IK, collision world, motion planning, grasp families |
| `domino/perception.py`, `placement_model.py` | Block detection from depth + RGB, placement check by rendering the build |
| `domino/calibration.py`, `corner_marker.py` | Hand-eye calibration, touch-off, optional build-plate marker |
| `domino/executor.py` | Scan, plan, pick, place, check and repair (shared by simulation and robot) |
| `domino/backends/` | `sim.py` MuJoCo twin, `ros.py` real robot via `bridge/ros2_bridge.py` |
| `domino/recorder.py` | Lab session recording and ZIP export |
| `config/`, `assets/` | Parameters, block meshes and the UR5e/UR7e model |
| `scripts/` | Self-test, command-line runs, batch tests, unit and end-to-end tests |
