# Domino Builder — UR7e + Hand-E 搭 3D 多米诺结构

EECS 106A/206A Final Project。网页上设计结构 → MuJoCo 仿真 rollout → 真机 UR7e 执行，三者用同一套代码。执行层全是传统方法：解析 IK、碰撞检测、RRT-Connect、笛卡尔直线、时间参数化。

```
设计（拖拽/随机/Agent）→ 规则 + 装配顺序 + 物理稳定性校验 → 仿真 rollout → 真机执行
腕部 RGB-D 扫描 → 高度图检测积木 → 选料 → 近距离复看 → 顶抓 / 侧抓翻转 / 推倒再抓 → 放置
```

## 运行

```bash
git clone https://github.com/Peihao2021/eecs206a-final-project.git && cd eecs206a-final-project
./run.sh            # 首次自动建 .venv 装依赖，然后打开 http://localhost:8000
```

只需 Python 3.10+。远程机器：`ssh -L 8000:localhost:8000 user@host`。换端口：`PORT=8010 ./run.sh`。

## 网页

**1 Design**
- 最上方开关选积木：`thick` 50×25×20 mm 深灰、最多 5 块（默认）；`thin` 50×25×10 mm 白色、最多 10 块。
- 点 `Upright / On edge / Flat`（`U / S / F`）后在底板或积木顶面点击放置；拖动移动，`R` 旋转，`Del` 删除，`Ctrl+Z` 撤销。
- 也可以点预设、`🎲 Random`，或输入一句话让 `✨ Agent` 设计（OpenAI key 填在输入框，或写进 `.env`）。
- 右侧实时给出是否 **Buildable**、搭建顺序、每块的抓法。规则：轴对齐、放在桌面或积木顶面、每一步都物理稳定（含 ±2.5 mm 放偏）、夹爪（张开 50 mm，松手时全开）放得进去。

**2 Simulate**：`▶ Run simulation`，实时看 rollout，结束后可回放 mp4（`runs/<时间>_sim/rollout.mp4`）。

**3 Real robot**：见下。

三种目标朝向的取料方式（供料区的积木都竖着放）：

| 目标 | 做法 |
|---|---|
| Upright 竖直 | 正上方顶抓 → 放 |
| On edge 侧立 | 侧面斜抓 → 手腕翻转 90° → 放 |
| Flat 平躺 | 用合拢的手指推倒（太挤时先搬到两区之间的空地）→ 重新定位 → 贴桌面夹起 → 放 |

## 真机流程

准备：tag 平放在桌上并量好黑色方块边长（实验室那张 150 mm）；积木竖放在供料区，间隔 ≥ 6 cm；搭建区清空；两区中心相距约 38 cm，中间留约 10 cm 空桌面。

三个终端（都先 `distrobox enter ros2`）：

```bash
ros2 run ur7e_utils enable_comms                                         # A：机器人
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true      # B：相机
cd eecs206a-final-project && git pull && ./run.sh                        # C：本项目
```

浏览器 `http://localhost:8000` → **3 Real robot**，从上到下做。标定存在 `calibration/<机器人名>.json`，同一台机器人不用重做。

| 步骤 | 操作 |
|---|---|
| **1 Connect** | 点 `Connect`，状态全 ✓，左侧出现相机画面。 |
| **2 Observe pose** | `ros2 run ur7e_utils tuck`，夹爪朝正下方、离桌面 35–45 cm → `Save current pose`。 |
| **3 Gripper** | pill 与真实夹爪开合状态一致（不一致就点 pill）。看着夹爪回答手指方向：`Side by side`（一左一右）或 `One behind the other`（一近一远）。 |
| **4 Camera calibration** | tag 放在相机正下方 35–45 cm，填边长 → `Calibrate camera`。机械臂自动走约 30 个视角（2–3 分钟），同时校正深度比例。结果应为 reprojection < 1 px、spread < 1.5 mm。 |
| **5 Fingertip touch-off** | `① Approach` → `② Auto touch`（腕部力传感器感到桌面即停）。没有力信号就展开 *Manual*：垫一张纸逐步下降到刚好压住 → `Set`。每次做完第 4 步都要重做。 |
| **6 Work areas** | 选 `build plate` / `supply area`，在相机画面上点击它的中心。 |
| **7 Build** | 拿走 tag → `① Scan the table` → `② Simulate with the scanned blocks` → 调速度（先用 20–30%）→ `③ EXECUTE ON THE ROBOT`。右上角 **■ STOP** 随时可停。 |
| **Lab data** | `📦 Pack lab data`：把本次所有相机帧（彩色 + 深度）、日志、标定打包成 `runs/lab_data_<时间>.zip`。 |

换结构只需重做第 7 步。保护性停止后 `ros2 run ur7e_utils reset_state`，然后直接再点 Execute：已经搭好的积木会被认出来，从断的地方继续。

放完检查（默认勾选 `check every block…`）：每放一块，相机看一眼搭建区，日志写出这块离目标差多少（`check: block #1 is 2.3 mm / 1 deg from its target`）。偏出 5 mm / 12°、倒了或不见了，会自动重做这一步（最多再试 2 次）：偏了的原地重新抓放，倒在搭建区的先搬回供料区，掉在两区之间的会被找回来用。松手时积木被手指带偏的量会被学习并反向补偿。

放置高度：默认在积木底面离支撑面 1 mm 处松手。勾选 `set blocks down by feel` 后改为慢速下探，腕部力传感器感到接触即停、回退 0.7 mm 再松手。

改参数：新建 `config/local.yaml`，只写要覆盖的项（结构同 `config/default.yaml`）。

## 代码结构

| 文件 | 内容 |
|---|---|
| `domino/structure.py` | 结构表示与设计规则 |
| `domino/assembly.py` | 装配顺序搜索（DFS）、夹爪可达性、分阶段物理稳定性 |
| `domino/grasps.py` | 积木坐标系下的抓取族 `top_T / top_W / side / flat / edge` |
| `domino/kinematics.py` | UR7e 解析正/逆运动学 |
| `domino/world.py` | 规划世界与碰撞检测 |
| `domino/planner.py` | 关节空间规划（直线 → RRT-Connect）、笛卡尔直线、时间参数化 |
| `domino/perception.py` | 深度 → 桌面平面 → 俯视高度图 → 按高度分层 → 已知尺寸矩形拟合 → 积木位姿 |
| `domino/executor.py` | 任务执行器（仿真与真机共用） |
| `domino/calibration.py` | 手眼标定、tag 尺寸自检、深度比例校正、指尖触碰 |
| `domino/backends/` | `sim.py` MuJoCo 孪生；`ros.py` + `bridge/ros2_bridge.py` 真机（主程序不依赖 ROS） |
| `domino/recorder.py` | 真机会话记录与打包 |
| `domino/generator.py` | 预设、随机生成、LLM Agent |
| `domino/server.py` + `web/` | FastAPI 服务 + three.js 网页 |

## 测试

```bash
.venv/bin/python scripts/sim_run.py --preset bridge --video runs/bridge.mp4   # 单次仿真（--block-set thin 换薄积木）
.venv/bin/python scripts/batch_test.py                # 预设 + 随机结构
.venv/bin/python scripts/batch_test.py --stress       # 加入标定残差、深度噪声、摩擦变化、桌面倾斜
.venv/bin/python scripts/test_calibration.py          # 标定全流程
.venv/bin/python scripts/test_planner.py              # RRT 绕障
.venv/bin/python scripts/test_recovery.py             # 故障注入：粘指、抓空、途中掉落、放倒、中断后续建
# 真机链路端到端（无需硬件）：MuJoCo 包装成实验室的 ROS 2 接口
python scripts/fake_lab.py --rate 4                   # 需要带 rclpy 的 Python
python bridge/ros2_bridge.py --port 5761
.venv/bin/python scripts/test_fake_lab.py gate
```
