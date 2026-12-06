# Domino Builder — UR7e + Hand-E 自动搭建 3D 多米诺结构

EECS 106A/206A Final Project。网页上拖拽（或随机 / Agent 生成）一个积木结构 → 同一套「感知-规划-执行」代码先在 MuJoCo 里做 rollout → 再在真机 UR7e 上执行。执行层全部是传统方法（解析 IK、碰撞检测、RRT-Connect、笛卡尔直线、时间参数化），没有 learning，也没有 code-as-policy。

```
 网页设计器 ──► 规则校验 + 装配顺序搜索 + 物理稳定性 ──► MuJoCo rollout（视频）──► 真机执行
 (拖拽/随机/Agent)        (夹爪可达性)                    │  同一个 Executor  │
                                                        ▼                   ▼
              腕部 RGB-D 扫描 → 高度图检测积木 → 选料 → 近距离复看 → 顶抓 / 侧抓翻转 / 推倒再抓 → 放置 → 复检
```

两种积木，在网页 **1 Design** 页最上方的开关切换（选择保存在 `config/local.yaml`）：**thick** 50 × 25 × 20 mm 深灰色、最多 5 块（`assets/thick_domino.stl`，默认）；**thin** 50 × 25 × 10 mm 白色、最多 10 块（`assets/domino.stl`）。夹爪是 Hand-E（标准铝手指，尺寸取自厂家图纸：法兰到指尖 146 mm，行程 50 mm，手指厚 8.2 mm、宽 24 mm），只用实验室提供的 `/toggle_gripper` 开/合。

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
| **3 Real robot** | 连接、标定（每台机器人做一次）、扫描、数字孪生仿真、真机执行、打包现场数据。见第 3 节。 |

设计规则（服务器会校验，不满足会用红色标出并说明原因）：

1. 最多 10 块；轴对齐；所有面落在 2.5 mm 栅格上（拖拽时自动吸附 5 mm 栅格和邻居的边/中心）。
2. 每块必须放在桌面上或其它积木的顶面上，重心（含它承载的积木）必须落在支撑范围内；**每一步中间状态**都要通过物理仿真稳定性检查，而且每块被故意放偏 ±2.5 mm 后仍然要稳（真机做不到比这更准，太“悬”的设计会被拒绝）。
3. 夹爪约束（只有开/合，张开 50 mm，松开时手指会完全张开）：
   - 平躺块只能夹 25 mm 宽度方向 → 两条长边外侧各要留约 23 mm（同高度没有邻居）；首尾相接没问题。
   - 竖直块可夹 10 mm 或 25 mm 方向，至少一个方向两侧没有等高的邻居。
   - 侧立块只能夹 10 mm 方向 → 两个大面外侧各要留约 30 mm。
   - 不能把积木塞到已经放好的积木下面；夹在两块之间的缝至少要有 6 mm 余量（贴着其中一块时 9 mm）。

三种目标朝向对应三种取料方式（假设供料区的积木都是**竖着**放的）：

| 目标朝向 | 取料方式 |
|---|---|
| Upright 竖直 | 正上方顶抓（优先夹 25 mm 方向，放下时更不容易倒）→ 直接放 |
| On edge 侧立 | 从侧面斜着抓 → 手腕翻转 90° → 放 |
| Flat 平躺 | 用闭合的手指把积木推倒（周围太挤时先把它搬到两个区域之间的空地再推）→ 相机重新定位 → 贴着桌面夹起 → 放 |

`✨ Agent design` 需要 OpenAI key：在输入框里粘贴（只存在服务器内存里），或把 `.env.example` 复制成 `.env` 填入（`.env` 已被 git 忽略，**不要提交 key**）。

## 2. 真机前的准备

- 机器人已上电、E-stop 松开；RealSense 插好；夹爪装好。
- 一张 **ArUco / AprilTag**，平放在桌面上，**用尺子量一下黑色方块的边长**（实验室那张是 150 mm）。
- 10 块积木**竖着**放在桌子一侧（供料区），彼此间隔 **≥ 6 cm**，随便什么朝向；另一侧留空作为搭建区。两个区域中心相距约 **38 cm**，**中间那条约 10 cm 宽的桌面要空着**（平躺块在这里被推倒）。
- 手动触碰标定才需要一张纸（有腕部力传感器信号时是全自动的）。

## 3. 真机流程

开三个终端（都先 `distrobox enter ros2`）：

```bash
# 终端 A：机器人驱动（实验室标准流程）
ros2 run ur7e_utils enable_comms

# 终端 B：腕部相机（必须带对齐深度）
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true

# 终端 C：本项目
cd eecs206a-final-project && git pull && ./run.sh
```

浏览器打开 `http://localhost:8000` → **3 Real robot**，从上到下依次做。每一步完成后标题前的圆点会变绿（黄色 = 还要做）；标定结果保存在 `calibration/<机器人名>.json`（机器人名取自 `EE106_UR_ROBOT_NAME`），同一台机器人、相机没被碰过的话以后不用重做。**这一版的标定比上一版多了内容，旧的标定文件请重做第 3、4、5 步。**

| 步骤 | 操作 | 通过标准 |
|---|---|---|
| **1 Connect** | 点 `Connect` | 状态全是 ✓。左侧出现相机实时画面。底部日志里 `kinematics check vs TF` 应 < 1 mm（> 6 mm 会拒绝运动）。 |
| **2 Observe pose** | 终端里 `ros2 run ur7e_utils tuck`（或 freedrive）让夹爪朝正下方、离桌面 35–45 cm、位于桌面中间上方 → `Save current pose`。 | 圆点变绿。之后所有动作都从这个姿态出发。 |
| **3 Gripper** | ① 看一眼真实夹爪是开还是合，和网页上的 pill 不一致就点 pill 改过来（夹爪只有 toggle，软件需要知道初始状态）。② **手指方向：机械臂不动**，就在 observe pose 看着夹爪回答一个问题——两根手指相对机器人底座是 `Side by side`（一左一右，离底座一样远）还是 `One behind the other`（一根离底座近、一根远）。 | 下方显示 `saved: the fingers close along the flange x/y axis`。答错的后果是抓取方向差 90°，所以请看清楚再点。 |
| **4 Camera calibration** | tag 平放在相机正下方 **35–45 cm** 处（画面里被绿色框出），填 tag 边长（mm）→ `Calibrate camera`。机械臂自动走约 30 个视角（2–3 分钟），**手放在 E-stop 上**。腕部最多转 ±90°，注意相机线别被拉到。 | 面板上显示 `✓ reprojection … px, spread … mm`（好的结果 < 1 px、< 1.5 mm）。同时会报告：tag 尺寸自检（用机械臂自己的位移当尺子）、**深度图比例误差并自动修正**、spin check、以及“同一点用深度和用 tag 两种方法量出的桌面高度”（应相差 < 3 mm）。 |
| **5 Fingertip touch-off** | 夹爪下方桌面清空（tag 留着也行）→ `① Approach`（相机先量这一点的桌面，再把合拢的指尖停到上方约 5 cm）→ `② Auto touch`（以 5 mm/s 下探，腕部力传感器感到桌面就停，再慢速复测一次）。没有力信号时展开 *Manual*：垫一张纸，用 `↓` 一点点往下直到纸刚好被压住 → `Set`。 | 显示 `gripper length ≈ 146 mm`（加上相机支架垫板的厚度）。**每次重做第 4 步之后都要重做这一步**：它把“指尖高度”和“深度相机认为的桌面高度”对齐，积木才能被轻轻放下而不是掉下去。 |
| **6 Work areas** | 选 `build plate` 或 `supply area`，在相机画面上点击想要的中心位置；框会跟着动。有 “out of reach” 警告就往机器人方向挪一点。 | 供料区的框罩住所有积木；搭建区的框里是空桌面；两框之间留出约 10 cm 空桌面。 |
| **7 Build** | 拿走 tag。① `Scan the table`：机械臂去看供料区和搭建区，画面上给每块积木画框（**黄色叉 = 看到了但没被当成积木，旁边写着原因**）。② `Simulate with the scanned blocks`：用真实扫描到的积木位置做数字孪生 rollout。③ 调速度（第一次建议 20–30%）→ `EXECUTE ON THE ROBOT`。 | 仿真成功后 Execute 才会放行。执行中每抓一块之前，相机会先移到它正上方近距离再看一眼。右上角红色 **■ STOP** 随时可停。 |
| **Lab data** | 做完（不管成功还是失败）点 `📦 Pack lab data (zip)`。 | 生成 `runs/lab_data_<时间>.zip`：这次连接以来相机拍的每一帧（彩色 + 深度原始值）、检测叠加图、全部日志、标定文件。**把这个 zip 带回来**，离线就能复现现场看到的东西。 |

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
| 标定后显示 `⚠ loose` | tag 没放平 / 标定中被碰动；相机支架螺丝松；起始时 tag 离相机太远（> 50 cm）。处理后重做第 4、5 步。 |
| 深度和 tag 量出的高度差很多 | 这一版会自己修正深度比例（日志里 `depth check … correcting it`）。修正后仍差 > 4 mm 会有 WARNING：检查 tag 是否平、边长是否填对。 |
| Scan 找到的积木数量不对 | 看画面上的黄色叉和日志里 `blob(s) seen but not accepted`：`too big / merged` = 两块靠太近；`too small / not solid` = 这块的深度不完整（反光、太靠画面边缘）；`cut off` = 只看到一部分。拉开到 ≥ 6 cm、全部竖直、框罩住它们。检测只用深度，不依赖颜色。 |
| *the build area is not empty* | 搭建区里有东西（包括上一次搭的结构、tag），清掉。 |
| *no room for a knock-down spot* / *the table between … is not empty* | 两个区域之间要留出约 10 cm 的空桌面。 |
| 松手时积木被带倒 / 掉下去 | 先确认第 5 步是在第 4 步**之后**做的；速度降到 20–30%；还不行就在 `config/local.yaml` 里把 `motion.place_drop`（松手高度，默认 0.001）调小。把数据包带回来。 |
| 夹平躺块时指尖蹭桌面 / 夹不到 | 重做第 5 步；或把 `motion.flat_tip_clearance` 调大一点（默认 0.0025）。 |
| 抓取方向差了 90° | 第 3 步的手指方向答反了，重新点另一个答案。 |
| `Auto touch` 报 *no contact* / *not confirmed* | 没有改动任何东西，可以重试；或用 *Manual*。 |
| 机械臂说 *not where the plan starts* | 有人动过机械臂；重新 Scan。 |
| 想改默认参数 | 新建 `config/local.yaml`，只写要覆盖的项（结构同 `config/default.yaml`）。 |

## 4. 代码结构（写报告用）

| 文件 | 内容 |
|---|---|
| `domino/structure.py` | 结构表示 + 设计规则（栅格、支撑、重心稳定性） |
| `domino/assembly.py` | 装配顺序搜索（DFS + 记忆化，约束：先支撑后被支撑、上方无遮挡、手指闭合/**全开**/撤离都不碰已放积木、缝隙余量）+ 分阶段物理稳定性校验（含 ±2.5 mm 故意放偏） |
| `domino/grasps.py` | 在积木坐标系里定义的抓取族：`top_T / top_W / side / flat / edge`，同一个抓取同时给出取料位姿和（按盒子对称性）放置位姿 |
| `domino/kinematics.py` | UR7e 解析正/逆运动学（8 组解），与 `base_link → wrist_3_link` 的 TF 一致 |
| `domino/world.py` | 规划世界（机器人对场景的 belief）+ 碰撞检测（包围球粗筛 + `mj_geomDistance` 精确距离），桌面可以是倾斜平面 |
| `domino/planner.py` | 关节空间规划（直线优先，失败则 RRT-Connect + shortcut）、笛卡尔直线、速度/加速度/TCP 限速的时间参数化 |
| `domino/perception.py` | 深度 → base 系点云 → 桌面平面 → 1 mm 俯视高度图 → 按高度分层（50/25/10 mm）→ 连通域 → **已知尺寸矩形的轮廓拟合** → 积木位姿；被拒绝的团块带原因；搭建区高度图复检 |
| `domino/executor.py` | 任务执行器（仿真和真机**同一份代码**）：扫描、选料、抓前近距离复看、顶抓 / 侧抓翻转 / 推倒-重检测-夹取、贴邻滑入放置、复检 |
| `domino/calibration.py` | 全自动相机标定（腕部小幅试探 → 多距离球冠视角 → AX=XB + 重投影 LM → tag 尺寸自检 → spin check 消除侧向误差 → 深度比例拟合）、桌面平面、力控/手动指尖触碰、工作区 |
| `domino/backends/sim.py` | MuJoCo 物理孪生：UR7e + Hand-E + 腕部 RGB-D（带双目深度相机的边缘膨胀、遮挡阴影、噪声） |
| `domino/backends/ros.py` + `bridge/ros2_bridge.py` | 真机后端：bridge 用系统 Python + rclpy 对接 `/joint_states`、`/scaled_joint_trajectory_controller/follow_joint_trajectory`、`/toggle_gripper`、RealSense 话题、腕部力传感器；主程序通过本机 socket 与它通信，所以主程序完全不依赖 ROS |
| `domino/recorder.py` | 真机会话记录（每一帧 RGB-D、叠加图、日志）和一键打包 |
| `domino/generator.py` | 预设、规则化随机生成、LLM Agent（生成结果同样要过规则/装配/物理校验，不通过会把错误反馈给模型重试） |
| `domino/server.py` + `web/` | FastAPI 服务 + three.js 网页 |

## 5. 测试脚本

```bash
.venv/bin/python scripts/sim_run.py --preset temple --video runs/temple.mp4   # 单次仿真
.venv/bin/python scripts/batch_test.py --seeds 4 --random 24                  # 预设 + 随机结构（标称）
.venv/bin/python scripts/batch_test.py --stress --seeds 8 --random 60         # 带标定残差 / 3 倍深度噪声 / 摩擦变化 / 桌面倾斜
.venv/bin/python scripts/test_calibration.py          # 标定全流程：相机装歪、关节零偏、连杆误差、深度比例错、tag 尺寸填错
# 真机链路的端到端测试（不需要硬件）：假实验室把 MuJoCo 包装成和实验室一样的 ROS 2 接口
python scripts/fake_lab.py --rate 4                   # 需要带 rclpy 的 Python
python bridge/ros2_bridge.py --port 5761
.venv/bin/python scripts/test_fake_lab.py temple
```

## 6. 当前验证状态（如实说明）

- **仿真（标称）**：8 个预设 × 4 种供料摆放 + 24 个随机结构，56/56 成功。
- **仿真（压力）**：机器人“以为的”和仿真里“真实的”不一样——相机安装残差、夹爪长度 ±1 mm、3 倍深度噪声、摩擦 0.3–0.55、桌面相对底座倾斜 0.2–0.9°——124/124 成功。
- **标定**：`test_calibration.py` 的 7 种情况（包括相机偏离工具轴 14 cm、深度读数短 4 %、tag 尺寸填错 4 %、关节零偏 + 连杆误差）标定后“相机看到的积木位置 → 指尖实际到达的位置”误差：水平 ≤ 1.4 mm，高度 ≤ 0.8 mm。
- **真机链路**：在「假实验室」上经网页 API 完整走通 连接 → observe pose → 手指方向 → 相机标定 → 力控触碰 → 工作区 → 扫描 → 数字孪生仿真 → 执行 → 打包数据。假实验室故意做得和现场一样不理想：相机离工具轴 14 cm、深度短 4 %、桌面倾斜 0.5°、夹爪比标称长 4 mm、手指方向和默认值差 90°。
- **真实 UR7e**：12 月 4 日用上一版在真机上跑过一次，暴露的问题（标定步骤顺序、深度与 tag 高度差 2 cm、积木识别不全、松手时积木倒、平躺块报错）是这一版修改的依据。**这一版本身还没有在真机上跑过**，力控触碰、近距离复看、深度比例修正都只在仿真和假实验室里验证过。第一次上真机请用 20–30% 速度、从 3 块的 Bridge 开始，并把 `Pack lab data` 的 zip 带回来。
