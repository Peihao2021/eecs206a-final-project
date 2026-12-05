# Domino Builder — UR7e + Robotiq Hand-E 自动搭建 3D 多米诺结构

EECS 106A/206A Final Project。网页上拖拽（或随机 / Agent 生成）一个积木结构 → 同一套「感知-规划-执行」代码先在 MuJoCo 里做 rollout → 再在真机 UR7e 上执行。执行层全部是传统方法（解析 IK、碰撞检测、RRT-Connect、笛卡尔直线、时间参数化），没有 learning，也没有 code-as-policy。

```
 网页设计器 ──► 规则校验 + 装配顺序搜索 + 物理稳定性 ──► MuJoCo rollout（视频）──► 真机执行
 (拖拽/随机/Agent)        (夹爪可达性)                    │  同一个 Executor  │
                                                        ▼                   ▼
                          腕部 RGB-D 扫描 → 高度图检测积木 → 选料 → 顶抓 / 侧抓翻转 / 推倒再抓 → 放置 → 复检
```

积木尺寸来自 `assets/domino.stl`：**50 × 25 × 10 mm**，最多 10 块。

---

## 0. 一分钟上手（任何电脑，纯仿真）

```bash
git clone https://github.com/Peihao2021/eecs206a-final-project.git
cd eecs206a-final-project
./run.sh                 # 第一次会自动建 .venv 并装依赖（约 1 分钟），然后打开 http://localhost:8000
./run.sh --selftest      # 可选：30 秒自检（环境 + 一次完整的仿真搭建）
```

- 只需要 Python 3.10+ 和网络（装包）。不需要 ROS、不需要 GPU（有 EGL/桌面即可渲染）。
- 远程机器上跑：`ssh -L 8000:localhost:8000 user@host` 后本地浏览器开 `http://localhost:8000`；或 `./run.sh --host 0.0.0.0`。
- 端口被占用：`PORT=8010 ./run.sh`。

## 1. 网页怎么用

| 页签 | 做什么 |
|---|---|
| **1 Design** | 点 `Upright / On edge / Flat`（快捷键 `U / S / F`）后在底板或积木顶面上点击放置；拖动积木移动；`R` 旋转 90°，`Del` 删除，`Ctrl+Z` 撤销。右侧实时显示是否 **Buildable**、搭建顺序和每块用哪种抓法。也可以点预设、`🎲 Random`、或输入一句话让 `✨ Agent` 设计。 |
| **2 Simulate** | `▶ Run simulation`：左侧实时看 rollout，结束后变成可回放的 mp4（保存在 `runs/<时间>_sim/rollout.mp4`），右侧给出每块的放置误差。 |
| **3 Real robot** | 连接、标定（每台机器人做一次）、扫描、数字孪生仿真、真机执行。见第 3 节。 |

设计规则（服务器会校验，不满足会用红色标出并说明原因）：

1. 最多 10 块；轴对齐；所有面落在 2.5 mm 栅格上（拖拽时自动吸附 5 mm 栅格和邻居的边/中心）。
2. 每块必须放在桌面上或其它积木的顶面上，重心（含它承载的积木）必须落在支撑范围内；并且**每一步中间状态**都要通过物理仿真稳定性检查。
3. 夹爪约束（Hand-E 只有开/合，张开 50 mm，松开时手指会完全张开）：
   - 平躺块只能夹 25 mm 宽度方向 → 两条长边外侧各要留约 29 mm（同高度没有邻居）；首尾相接没问题。
   - 竖直块可夹 10 mm 或 25 mm 方向，至少一个方向两侧没有等高的邻居。
   - 侧立块只能夹 10 mm 方向 → 两个大面外侧各要留约 36 mm。
   - 不能把积木塞到已经放好的积木下面，也不能塞进两侧都贴死的缝里。

三种目标朝向对应三种取料方式（假设供料区的积木都是**竖着**放的）：

| 目标朝向 | 取料方式 |
|---|---|
| Upright 竖直 | 正上方顶抓 → 直接放 |
| On edge 侧立 | 从侧面斜着抓 → 手腕翻转 90° → 放 |
| Flat 平躺 | 用闭合的手指把积木推倒 → 相机重新定位 → 贴着桌面夹起 → 放 |

`✨ Agent design` 需要 OpenAI key：在输入框里粘贴（只存在服务器内存里），或把 `.env.example` 复制成 `.env` 填入（`.env` 已被 git 忽略，**不要提交 key**）。

## 2. 真机前的准备

- 机器人已上电、E-stop 松开；RealSense 插好；夹爪装好。
- 一张 **ArUco / AprilTag**（实验室桌上那张大的就行，任意字典），平放在桌面上。
- 10 块积木**竖着**放在桌子一侧（供料区），彼此间隔 **≥ 6 cm**，随便什么朝向；另一侧留空作为搭建区。两个区域中心相距约 35 cm。
- 一张纸（做指尖触碰标定用）、一把尺子（量夹爪手指尺寸，只需一次）。

## 3. 真机流程

开三个终端（都先 `distrobox enter ros2`）：

```bash
# 终端 A：机器人驱动（实验室标准流程）
ros2 run ur7e_utils enable_comms

# 终端 B：腕部相机（必须带对齐深度）
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true

# 终端 C：本项目
cd eecs206a-final-project && ./run.sh
```

浏览器打开 `http://localhost:8000` → **3 Real robot**，从上到下依次做。每一步完成后标题前的圆点会变绿；标定结果保存在 `calibration/<机器人名>.json`（机器人名取自 `EE106_UR_ROBOT_NAME`），**同一台机器人以后不用重做**。

| 步骤 | 操作 | 通过标准 |
|---|---|---|
| **1 Connect** | 点 `Connect` | 6 个状态全是 ✓（joint states / trajectory controller / robot program / colour / aligned depth / gripper service）。左侧出现相机实时画面。底部日志里 `kinematics check vs TF` 应 < 3 mm（> 6 mm 会拒绝运动：说明 DH 参数和这台机器人不符，改 `config/local.yaml` 的 `robot.dh`）。 |
| **2 Gripper** | ① 看一眼真实夹爪是开还是合，如果和网页上的 pill 不一致就点 pill 改过来（实验室夹爪只有 toggle，软件需要知道初始状态）。② 展开 *Finger geometry*，用尺子量：张开时两指内侧间距、手指厚度（开合方向）、手指宽度、手指伸出夹爪本体的长度，填入并 Save。③ 点 `Check finger direction`，机器人会原地转手腕；按提示回答 Yes / No（No 会把开合轴转 90°，再点一次确认）。 | pill 与实际一致；回答 Yes 后圆点变绿。 |
| **3 Observe pose** | 终端里 `ros2 run ur7e_utils tuck`（或 freedrive）让夹爪朝正下方、离桌面约 35 cm、位于供料区和搭建区中间上方 → 点 `Save current pose`。 | 相机画面能同时看到两个区域的大部分。 |
| **4 Camera calibration** | 把 tag 平放在相机正下方（画面里被绿色框出）→ 点 `Calibrate camera`。机械臂自动走约 20 个视角（≈1 分钟），**手放在 E-stop 上**。tag 边长留空会用深度自动量；知道准确值就填。 | 日志里 reprojection RMS < 1 px、spread < 2 mm。完成后画面上会出现绿色 build / 蓝色 supply 两个框。 |
| **5 Fingertip touch-off** | 夹爪下方桌面清空 → `Approach`（指尖停在桌面上方约 4–5 cm）→ 垫一张纸，用 `↓5 / ↓1 / ↓0.2` 一点点往下，直到纸刚好被指尖压住抽不动 → `Set`。 | 显示的 gripper length 合理（约 150–165 mm）。这一步决定能不能夹起 10 mm 厚的平躺块，请认真做。 |
| **6 Work areas** | 选 `build plate` 或 `supply area`，在相机画面上点击想要的中心位置；框会跟着动。有 “out of reach” 警告就往机器人方向挪一点。 | 供料区的框罩住所有积木；搭建区的框里是空桌面；两框不重叠。 |
| **7 Build** | ① `Scan the table`：机械臂去看供料区和搭建区，画面上给每块积木画框，右侧显示找到几块。② `Simulate with the scanned blocks`：用真实扫描到的积木位置做数字孪生 rollout，看视频确认。③ 调速度（第一次建议 20–30%）→ `EXECUTE ON THE ROBOT`。 | 仿真成功后 Execute 才会放行。执行中右上角红色 **■ STOP** 随时可停（取消当前轨迹，机械臂保持不动）。 |

之后每次换结构只需要：Design 页改结构 → Robot 页第 7 步 ①②③。

### 安全

- 任何时候**手都在 E-stop 上**；网页 STOP 只是软件取消轨迹，不能代替 E-stop。
- 第一次在某台机器人上跑，用 20% 速度并先搭一个 3 块的 Bridge。
- 规划时只知道桌面和积木，不知道桌上其它东西、墙、显示器；请清空工作区。规划器把关节限制在 observe pose 附近的窗口内，不会绕到背后去。
- 急停 / 保护性停止后：`ros2 run ur7e_utils reset_state`，然后网页上重新 `Scan`。

### 常见问题

| 现象 | 处理 |
|---|---|
| Connect 报 *ROS 2 bridge exited* | 这个终端里没 source ROS（要在 distrobox 里跑 `./run.sh`）。日志在 `runs/bridge.log`。 |
| `trajectory controller` ✗ / `robot program` ✗ | 终端 A 的 `enable_comms` 没在跑，或急停后没 `reset_state`。 |
| `aligned depth` 显示 *depth (not aligned)* | 相机没带 `align_depth.enable:=true`。能用（会自己做配准），但建议重启相机。 |
| Scan 说找到的积木数量不对 / *blocks touching* | 积木靠太近或倒了；拉开到 ≥ 6 cm、全部竖直；确认供料区的框罩住了它们。 |
| *the build area is not empty* | 搭建区里有东西（包括上一次搭的结构、tag 垫高的板子），清掉。 |
| *no free space to knock a block over* | 需要平躺块时要有约 13 × 8 cm 的空地让积木倒下，把供料区的积木再摆稀一点。 |
| 夹平躺块时指尖蹭桌面 / 夹不到 | 重做第 5 步 touch-off；或在 `config/local.yaml` 里把 `motion.flat_tip_clearance` 调大一点（默认 0.0025）。 |
| 抓取方向差了 90° | 第 2 步的 `Check finger direction` 没做或答错了，重做。 |
| 机械臂说 *not where the plan starts* | 有人动过机械臂；重新 Scan。 |
| 想改默认参数 | 新建 `config/local.yaml`，只写要覆盖的项（结构同 `config/default.yaml`）。 |

## 4. 代码结构（写报告用）

| 文件 | 内容 |
|---|---|
| `domino/structure.py` | 结构表示 + 设计规则（栅格、支撑、重心稳定性） |
| `domino/assembly.py` | 装配顺序搜索（DFS + 记忆化，约束：先支撑后被支撑、上方无遮挡、手指闭合/**全开**/撤离都不碰已放积木）+ 分阶段物理稳定性校验 |
| `domino/grasps.py` | 在积木坐标系里定义的抓取族：`top_T / top_W / side / flat / edge`，同一个抓取同时给出取料位姿和（按盒子对称性）放置位姿 |
| `domino/kinematics.py` | UR7e 解析正/逆运动学（8 组解），与 `base_link → wrist_3_link` 的 TF 一致 |
| `domino/world.py` | 规划世界（机器人对场景的 belief）+ 碰撞检测（包围球粗筛 + `mj_geomDistance` 精确距离） |
| `domino/planner.py` | 关节空间规划（直线优先，失败则 RRT-Connect + shortcut）、笛卡尔直线、速度/加速度/TCP 限速的时间参数化 |
| `domino/perception.py` | 深度 → base 系点云 → 桌面平面 → 1 mm 俯视高度图 → 按高度分层（50/25/10 mm）→ 连通域 + PCA 矩形 → 积木位姿；搭建区高度图复检 |
| `domino/executor.py` | 任务执行器（仿真和真机**同一份代码**）：扫描、选料、顶抓 / 侧抓翻转 / 推倒-重检测-夹取、贴邻滑入放置、复检 |
| `domino/calibration.py` | 全自动手眼标定（腕部小幅试探 → 球冠多视角 → AX=XB + 重投影 LM 优化）、桌面平面、指尖触碰、工作区 |
| `domino/backends/sim.py` | MuJoCo 物理孪生：UR7e + Hand-E + 带噪声的腕部 RGB-D |
| `domino/backends/ros.py` + `bridge/ros2_bridge.py` | 真机后端：bridge 用系统 Python + rclpy 对接 `/joint_states`、`/scaled_joint_trajectory_controller/follow_joint_trajectory`、`/toggle_gripper`、RealSense 话题；主程序通过本机 socket 与它通信，所以主程序完全不依赖 ROS |
| `domino/generator.py` | 预设、规则化随机生成、LLM Agent（生成结果同样要过规则/装配/物理校验，不通过会把错误反馈给模型重试） |
| `domino/server.py` + `web/` | FastAPI 服务 + three.js 网页 |

## 5. 测试脚本

```bash
.venv/bin/python scripts/sim_run.py --preset temple --video runs/temple.mp4   # 单次仿真
.venv/bin/python scripts/batch_test.py                # 全部预设 + 16 个随机结构（标称）
.venv/bin/python scripts/batch_test.py --stress       # 带标定残差 / 3 倍深度噪声 / 摩擦变化
.venv/bin/python scripts/test_calibration.py          # 仿真里的手眼标定（相机真实安装位姿与初值不同）
# 真机链路的端到端测试（不需要硬件）：假实验室把 MuJoCo 包装成和实验室一样的 ROS 2 接口
python scripts/fake_lab.py --rate 4                   # 需要带 rclpy 的 Python
python bridge/ros2_bridge.py --port 5761
.venv/bin/python scripts/test_fake_lab.py gate
```

## 6. 当前验证状态（如实说明）

- 仿真：全部 8 个预设 × 2 种供料摆放 + 16 个随机结构，32/32 成功，放置误差 ≤ 1.6 mm；带标定残差和 3 倍深度噪声的压力测试 29/32。
- 真机链路：在「假实验室」（MuJoCo + 与实验室同名的 ROS 2 话题 / action / service）上，经网页 API 完整走通 连接 → 手眼标定 → 触碰标定 → 工作区 → 扫描 → 数字孪生仿真 → 执行。
- **尚未在真实 UR7e 上运行过**。真机上最可能需要现场调整的是：夹爪手指的真实尺寸、`/toggle_gripper` 的初始开合状态、RealSense 的话题名/分辨率、以及推倒积木后的落点。
