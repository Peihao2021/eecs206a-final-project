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
- 顶部选择桌上的库存。`thick` 为 50×25×20 mm 深灰色，最多 5 块（默认）。`thin` 为 50×25×10 mm 白色，最多 10 块。`mixed` 同时使用这两份库存。
- 在 `mixed` 模式，用 *Material for the next block* 选择下一块的厚度，再点姿态并放置。厚度跟随这块积木一起拖动、旋转、撤销和导出。预设、随机生成和 Agent 也逐块指定材料。新 JSON 的 `blocks[].kind` 为 `thin` 或 `thick`。旧 JSON 缺此字段时使用当前单材料模式的厚度，混合模式按厚块解释。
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

准备：tag 平放在桌上并量好黑色方块边长（实验室那张 150 mm）；积木竖放在供料区，间隔 ≥ 6 cm；搭建区清空；默认供料区 320 × 380 mm，搭建板 240 × 200 mm。扫描视点按区域尺寸与相机内参计算，使竖立积木的顶部也在画面内。已标定的台架保留保存过的中心和尺寸，若看到旧尺寸，可在 *Work areas* 点击 *Use default supply size*。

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
| **4 Camera calibration** | tag 平放在相机正下方 35–45 cm，尽量露出四个角，填边长 → `Calibrate camera`。机械臂从多个角度和距离观测，校正腕部相机位姿和深度，再用独立桌面深度帧复核高度。界面显示重投影误差和跨视角位置离散度，超过 1.5 px 或 2.5 mm 会要求重做。 |
| **5 Fingertip touch-off** | `① Approach` → `② Auto touch`（腕部力传感器感到桌面即停）。没有力信号就展开 *Manual*：垫一张纸逐步下降到刚好压住 → `Set`。每次做完第 4 步都要重做。 |
| **6 Work areas** | 选 `build plate` / `supply area`，在相机画面上点击它的中心。 |
| **7 Build** | 拿走 tag → `① Scan the table` → `② Simulate with the scanned blocks` → 调速度（先用 20–30%）→ `③ EXECUTE ON THE ROBOT`。右上角 **■ STOP** 随时可停。 |
| **Lab data** | `📦 Pack lab data`：把本次所有相机帧（彩色 + 深度）、日志、标定打包成 `runs/lab_data_<时间>.zip`。 |

换结构只需重做第 7 步。保护性停止后 `ros2 run ur7e_utils reset_state`，然后直接再点 Execute：已经搭好的积木会被认出来，从断的地方继续。

默认在积木底面离支撑面 1 mm 处松手。勾选 `set blocks down by feel` 后，腕部慢速下探，力传感器感到接触后回退 0.7 mm 再松手。

### 抓取、松手与纠偏

腕部 RGB-D 在供料扫描、抓前近看、推倒后定位和放后核对时都会采集深度。混合库存按实测顶高与长短边辨别厚薄。竖放的两款都是 50 mm 高，识别依赖顶面宽度。远景中遇到孤立但厚度不明确的轮廓，会对准它近看一次，每次扫描最多补拍三处。近看仍有歧义时，保留占用区域并排除该候选。真机在腕部静止时采集对齐的彩色与深度图，对多帧深度取中位数。要让相机测出的中心对准实际指尖，需要完成手眼标定和指尖触桌。相机支架或手指更换后应重做对应步骤。

执行器从当前关节位置规划到下一观察点或抓取点。推倒后在落点附近看清积木再夹取。自由空间和离开障碍后的部分可以加速，接近桌面、松手和发生接触后的动作保持低速。每步开启视觉核对时，最后一块的核对帧可用于整体验收。

默认勾选 `check every block…`。每次释放后用深度核对偏移和转角，日志记录如 `check: block #1 is 2.3 mm / 1 deg from its target`。超过 5 mm 或 7° 时，按实测位姿重新规划抓放。同款材料与抓姿观测到的松手偏差用于补偿后续目标。默认每步允许额外两次尝试。持续偏移且仍能定位的积木会作为障碍保留，跳过依赖它的块，继续独立部分。整体验收若发现先前摆好的块被后续动作带偏，可额外修一次暴露且未承重的块。看不清目标、缺料或无法核实接触状态时，界面给出原因。重新执行会先扫描已经搭好的部分。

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
.venv/bin/python scripts/sim_run.py --preset bridge --video runs/bridge.mp4   # 单次仿真（--block-set mixed 换混合库存）
.venv/bin/python scripts/batch_test.py                # 预设 + 随机结构
.venv/bin/python scripts/batch_test.py --stress       # 加入标定残差、深度噪声、摩擦变化、桌面倾斜
.venv/bin/python scripts/test_calibration.py          # 标定全流程与指尖对准精度
.venv/bin/python scripts/test_calibration.py --api-state  # 重标定失败后旧执行资格会失效
.venv/bin/python scripts/test_planner.py --seeds 6    # RRT 避障，复核轨迹点和插值中点
.venv/bin/python scripts/test_mixed_design.py          # 库存、布局、物理稳定性与离线 Agent
.venv/bin/python scripts/test_mixed_perception.py --sim # 深度分类、斜桌、遮挡与 36 个渲染姿态
.venv/bin/python scripts/test_supply_reobserve.py      # 模糊目标近拍、邻块排除与补拍次数上限
.venv/bin/python scripts/test_mixed_execution.py       # 错料、深度丢失、持续滑移与部分完成
.venv/bin/python scripts/test_staging.py               # 满库存时暂存位置的深度与后续抓取检查
DOMINO_BLOCKS=mixed .venv/bin/python scripts/test_recovery.py
DOMINO_BLOCKS=mixed .venv/bin/python scripts/batch_test.py --stress --verify --seeds 2 --random 3 --workers 4
# 对照相同结构和种子下紧凑观察与提前结束静止等待的耗时，第二次在同一命令后加
# --set motion.compact_build_views=false --set motion.adaptive_camera_settle=false
DOMINO_BLOCKS=mixed .venv/bin/python scripts/batch_test.py --preset bridge --preset gate --verify --seeds 3 --random 0
# 真机链路端到端（无需硬件）：MuJoCo 包装成实验室的 ROS 2 接口
python scripts/fake_lab.py --rate 4                   # 需要带 rclpy 的 Python
python bridge/ros2_bridge.py --port 5761
.venv/bin/python scripts/test_fake_lab.py gate
```

本次以逐块视觉核对、匹配材料后的 MuJoCo 真值作为搭建回归标准。最终真值要求中心误差小于 6 mm、转角小于 8°。视觉纠偏使用 5 mm、7° 两道更早的阈值。

| 实验 | 结果 |
|---|---|
| 混合供料，12 个预设各换两次供料布局，加 3 个随机设计 | 常规 27/27，最大中心误差 4.76 mm。加入相机残差、指尖长度误差、深度噪声、摩擦变化与斜桌后 27/27，最大 5.23 mm。 |
| 单材料兼容性 | 薄块 10/10、厚块 9/9。 |
| ROS 2 模拟台架端到端 | 两组满库存台架均完成手眼标定、指尖触桌、扫描 15 块、数字孪生和 4 块混搭执行。两组最终最大中心误差分别为 0.68 mm、2.27 mm，第二组的近拍补回一块远景难以判定的薄料。 |
| 抓取定位与标定 | 36 个混合姿态分类正确，平面定位误差平均 0.55 mm、最大 0.99 mm。7 个标定场景的 35 个指尖对准点，最大水平误差 0.98 mm、垂向误差 0.70 mm。 |
| 故障恢复 | 粘指、抓空、搬运中掉落、放倒、中断续建，分别开关夹爪反馈，混合库存 10/10。另测试持续 14 mm 滑移时跳过依赖、完成独立分支，以及先前放好的块被碰偏后再次纠正。 |
| 混合满库存的速度对照 | 桥和门各 3 个配对布局。启用紧凑观察和按关节反馈提前结束静止等待，平均模拟耗时从 59.74 s 降至 57.20 s；最大位置误差分别为 1.25 mm 和 1.27 mm。 |
| 与修改前的厚块流程对照 | 固定旧供料区尺寸、5 块厚料和逐块核对，桥和门各用种子 1、3、7。平均模拟耗时 63.38 s → 58.93 s（缩短 7.0%），两版均 6/6 完成。 |

上述精度和耗时来自模拟。Agent 的材料选择和错误重试使用离线模型响应测试。真实 UR7e 的定位精度与节拍需在安装好的相机和夹爪上测量。
