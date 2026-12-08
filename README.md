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
- 顶部选择桌上的库存。`thick` 为 50×25×20 mm 深灰色，最多 5 块。`thin` 为 50×25×10 mm 咖啡色（Anycubic Bronze），实测每块 15.47 g，最多 10 块。当前实验台使用 `mixed` 同时识别两种积木。
- 在 `mixed` 模式，用 *Material for the next block* 选择下一块的厚度，再点姿态并放置。厚度跟随这块积木一起拖动、旋转、撤销和导出。预设、随机生成和 Agent 也逐块指定材料。新 JSON 的 `blocks[].kind` 为 `thin` 或 `thick`。旧 JSON 缺此字段时使用当前单材料模式的厚度，混合模式按厚块解释。
- 点 `Upright / On edge / Flat`（`U / S / F`）后在底板或积木顶面点击放置；拖动移动，`R` 旋转，`Del` 删除，`Ctrl+Z` 撤销。
- 也可以点预设、`🎲 Random`，或输入一句话让 `✨ Agent` 设计（OpenAI key 填在输入框，或写进 `.env`）。
- 右侧实时给出是否 **Buildable**、搭建顺序、每块的抓法。规则：轴对齐、放在桌面或积木顶面、每一步都物理稳定（含 ±2.5 mm 放偏）、夹爪（张开 50 mm，松手时全开）放得进去。

**2 Simulate**：`▶ Run simulation`，实时看 rollout，结束后可回放 mp4（`runs/<时间>_sim/rollout.mp4`）。

**3 Real robot**：见下。

供料区可同时有竖立、平躺、长边侧立的薄块和厚块，每块的平面朝向可以不同。扫描后机械臂按材料、实测姿态和手指间隙选料。同姿态可直接搬运；平躺放成立柱时，从 25 mm 宽的一侧夹取，搬运途中翻转 90°。平躺与长边侧立互换时，可以在深度确认的空桌面立起、松手、换抓再放。仿真页面的 *Starting poses* 可选择混合起始姿态或全部按指定姿态供料。使用真实扫描时直接复现桌上的位姿。

## 真机流程

准备：把主标记平放在桌上，量好黑色方块边长（实验室那张 150 mm）。把积木散放在供料区，留出手指能进入的间隙和一小块可用于换抓的空桌面。完全盖住的块或粘成一团的轮廓无法可靠计入库存。默认供料区 320 × 380 mm，搭建板 240 × 200 mm。已标定的台架保留保存过的中心和尺寸，若看到旧尺寸，可在工作区编辑器中点击 *Use default supply size* 后保存。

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
| **2 Observe pose** | `ros2 run ur7e_utils tuck`，夹爪朝正下方、离桌面 35–45 cm → `Save current pose`。相机拍不全桌面时，展开 *Move the arm from here…*：`Point camera down` 先把相机转成朝正下方，再用按钮或勾选 keyboard 后按键微调（W/S/A/D 沿画面上下左右，R/F 升降，Q/E 转动画面，Esc 停止）。每步都做碰撞检查、慢速执行，指尖离桌面至少 12 cm，调到画面最好时再保存。 |
| **3 Gripper** | pill 与真实夹爪开合状态一致（不一致就点 pill）。看着夹爪回答手指方向：`Side by side`（一左一右）或 `One behind the other`（一近一远）。 |
| **4 Camera calibration** | 将纸标平贴在搭建台面上，放在相机正下方 35–45 cm，露出四个角和纸外至少三侧桌面。量黑色正方形的边长，按实测毫米数填写（可填小数）→ `Calibrate camera`。机械臂从多个距离测量相机位姿和深度。最后用新画面核对桌面与标记，允许高度差 ±4 mm。证据不足时最多额外换两处视角，可靠的高度差会显示在按钮下方。失败后即可用 `Pack latest task (ZIP)` 导出这次校准的深度帧和判定。 |
| **5 Fingertip touch-off** | 点 `Auto touch` 自动接近桌面并用腕力确认两次接触。手动测量时点 `Approach only`，在 *Manual* 中逐步下降到刚好压住薄纸，再点 `Set`。每次做完第 4 步都要重做。 |
| **6 Work areas** | 点 `Edit areas on camera image`，在当前相机快照中拖框平移，拖 `+X` 圆柄绕中心旋转。点空桌面可把选中框的中心移过去并保留角度。也可以按毫米和角度输入 Base X、Base Y、Yaw，用 ±5° 微调。`Save areas` 保存，`Cancel` 放弃。 |
| **7 Build** | 拿走 150 mm 主标记，保留已登记的小角标 → 选真机速度（默认 30%）、腕力和逐块核对 → `① Scan the table` → `② Simulate with the scanned blocks` → `③ EXECUTE ON THE ROBOT`。右上角 **■ STOP** 随时可停。 |
| **Lab data** | 扫描、模拟或搭建失败后点 `Pack latest task (ZIP)` 导出最近任务。分析多次尝试或指尖触碰时点 `Pack current session (ZIP)` 导出当前录制会话。 |

换结构只需重做第 7 步。保护性停止后 `ros2 run ur7e_utils reset_state`，然后直接再点 Execute：已经搭好的积木会被认出来，从断的地方继续。

10 分钟演示可以提前完成第 1–6 步。相机安装、指尖、支撑面、搭建框和角标固定关系仍有效时，演示当天沿用保存的标定。第 7 步先选好真机速度（例如 30%）、腕力和逐块核对，再点 ① 扫描和 ② 模拟。第 ② 步按这些设置运行完整物理和腕部检测，只显示检测进度和最终结构照片；需要完整多视角录像时可从 Simulate 页运行。若演示规则允许，也可以在计时开始前完成 ①② 并保持桌面布置。执行时会重新扫描实际桌面。

真机执行结果显示从开始到结束的实际秒数、腕部为拍摄而移动和采图的总耗时，以及专门前往角标的次数。逐块列表显示该步的实际耗时。Lab Data 的 `sessions/.../index.jsonl` 保存 `job_timing`（扫描、孪生和执行各自的实际耗时）、`camera_view_time`（拍摄用途、转位、静止等待和采图）、`trajectory_time`（轨迹计划秒数与含控制器等待的实际秒数）和 `twin_rendering`（OpenGL 渲染器及录像设置）。转位轨迹已经包含在相机用时中，只应按一种口径求和。

第 7 步展开 *Adjust release height (mm)*，在 *On the table* 和 *On blocks* 分别设桌面和上层的松手高度微调。负值降低，正值升高，桌面范围 ±3 mm，上层 ±2 mm。开启腕力时，微调移动低速探测支撑面的高度窗口，开爪高度由实际接触点决定。保存后沿用本次库存扫描，需重跑第 ② 步模拟。重做第 5 步指尖触桌后，两项微调归零。开环放置一般预留 1 mm，负微调最多抵消规划留出的间隙。

勾选 *set blocks down by feel* 后，腕部低速寻找支撑，确认接触后默认回退 0.7 mm，再核对关节反馈算出的指尖高度，最后开爪。如果提前碰到障碍、探到限位仍无接触或实际指尖高度异常，会保持夹持并报告原因。界面和 Lab Data 记录允许开爪时的预期、实测指尖 Z 及腕力接触 Z。若现场可见积木从 10–20 mm 高处掉下，先复核第 5 步、支撑面和块在指间的位置；指尖 Z 不能单独测出积木底面的实际间隙。

### 抓取、松手与纠偏

**用固定角标复核自定义搭建区。** 完成手眼标定和指尖触桌后，在第 6 步的工作区编辑器把搭建框调到实际要搭的位置和朝向，点 *Save areas*。把 ID 23 平贴在附近，保持与搭建支撑面等高，贴牢并留出可见的白边。展开 *Build plate corner marker*，保留默认的 *Track the saved build area*。在 *Measured black edge [mm]* 填实测黑边长度。当前实验台默认 47 mm，打印模板的标称边长是 50 mm。选择离标记最近的角，点 *Register marker for saved area*。该角只决定第一次拍摄的位置。腕部用两个视角测量标记与已保存搭建框的相对位姿，因此纸标可以斜放，两边间距也可以不同。初始框的准确度取决于你在编辑器中的对齐，数字孪生和后续复核使用同一份登记结果。[打印 ID 23 角标](web/corner-marker-23.pdf)

使用按已知尺寸安装的角标夹具时，可选 *Locate a plate from an aligned corner*。这一模式沿用原有几何关系，印出的 +X、+Y 与设计轴同向，最近两条黑边到相邻板边的延长线各留 5 mm，腕部据此确定搭建框。旧版已登记的角标继续按原有关系复核。

角标登记后，搭建开始和每块放下后都复核。放后深度图里看得清角标时可以复用该帧。空板上经两次独立观测确认的小幅平移／偏航，可修正本次搭建的参考坐标。板上已有块时冻结坐标，确认漂移超出容差会暂停并报告。暂时看不见角标时继续使用原参考，并检查积木本身的深度。界面显示角标偏移、偏航和复核状态。积木的深度和轮廓用于测量单块放置误差。修改搭建框、重做手眼标定、换纸标或单独挪动纸标后，均需重新登记。

供料区总览和抓前近拍都会从对齐的 RGB 图中找顶面长短边，再用深度核对顶高和四周落差。腕部按实测尺寸区分厚薄。两款竖放时都是 50 mm 高，因此必须量到能区分厚薄的顶面宽度。库存不足时，腕部近拍供料区。深度轮廓缺边时，同时检查局部彩色轮廓、已知积木尺寸、实测顶面与周围桌面的深度。换视角再次得到一致结果，才把找回的块加入库存。颜色按局部对比度判断。只有部分深度证据的候选会保留为避障区域。真机在腕部静止时采集对齐的彩色与深度图，对多帧深度取中位数。相机支架或手指更换后应重做对应的手眼标定或指尖触桌。

执行器从当前关节位置规划到下一观察点或抓取点。推倒后在落点附近看清积木再夹取。自由空间和离开障碍后的部分可以加速，接近桌面、松手和发生接触后的动作保持低速。每步开启视觉核对时，最后一块的核对帧可用于整体验收。

点击 `Scan the table` 后，`Twin snapshot` 显示给模拟使用的库存。点击执行时再次扫描，`Execution scan` 显示本次各材料可用数、尚需数量及起始姿态。若总览少料，腕部在供料区分区近看，对新增候选换位确认。数量够但现有积木都抓不到时，只要夹爪仍空且本次尝试未移动积木，默认再扫一次供料区，优先近看最多两个可能有合适姿态的分区。新候选通过换位确认和抓取可达性检查后重新规划。如果仍然缺少可行抓法，会记录该目标、跳过依赖它的步骤，继续搭建独立部分。设为设计已完成的块计入 `already placed`，其余身份不明的区域作为避障体积保留。

默认勾选 `check every block…`。每次释放后检查顶面位置、偏航和高度。首次观察到偏移超过 5 mm 或 7° 时，机械臂横向移动腕部复核。两处相机位置对同一块的位姿给出一致结果，才授权重抓。补偿只用于这块积木在原位以相同抓法重试，台面上的水平修正最多 6 mm，支撑上的最多 3 mm。每步默认允许额外两次尝试。顶面倾斜或读数矛盾、但占用区域已能确定时，保留障碍并继续独立部分。最终验收发现已摆好的块滑移时，可额外修一次暴露且未承重的块。

放横梁时使用这根梁下方各支撑的已测顶面高度。支撑读数齐全、相对设计的偏差彼此相差至多 2 mm，且最高支撑经换位复测仍偏离至少 1.5 mm 时，才微调松手高度，改变量最多 2 mm。角标用于定位整板。开启腕力放置后，最后下降阶段还有接触反馈。平夹厚横梁时，若低抓位限制了探测距离，规划器会优先尝试把指尖沿侧面上移 3 mm，并对整条抓放轨迹重新检查碰撞。真机界面显示最近一次放置判定，各视角的位姿与顶面证据也保存在 Lab Data 中。

开环摆放的常规松手间隙为 1 mm。细柱竖放在高层且单块支撑能完整托住柱脚、四周都有定位误差的余量时，`motion.upper_upright_drop` 允许把松手间隙增加到 3 mm，以减少指尖把扭矩传给下面的积木。承重件露出的四角可用于复核转动。被上层盖住的姿态在最终结果中单独标记。

超时消息会标出操作阶段。若夹爪切换的结果未知，观察实际开合，再用 `I see open fingers` 或 `I see closed fingers` 登记。若需要复核一次真机故障，保存该次 Lab Data，其中有原始深度帧、相机关节位置、供料计数和放置判定。

真机运行结束后，展开 *Wrist measurements at last check* 可逐块查看腕部相机实际量到的水平偏差和偏航。有桌面深度参照且能拟合顶面时，还会显示顶面高度差和倾角。被上层完全挡住的块会列出编号。只看得到部分顶面时，结果会提示哪些块只核对了高度。

参数覆盖写在 `config/local.yaml`，结构同 `config/default.yaml`，只需写要改的项。重新打印后，分别称一块薄料和一块厚料。在 `block_sets.thin.mass` 和 `block_sets.thick.mass` 填各自的单块质量，单位为 kg（称得的克数除以 1000），然后重启服务。默认值分别为 0.01547 和 0.022 kg。设计校验和数字孪生使用这两个质量。腕部相机按尺寸和深度识别厚薄。如果重印也改变了外形，需要同步核对这两款的 `L`、`W`、`T`（米）。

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
.venv/bin/python scripts/test_observe_jog.py          # 网页微调观察位姿：方向、原地转动、离桌下限与按键防排队
.venv/bin/python scripts/test_calibration.py --table-check  # 150 mm 标记的深度、纸边、遮挡与高度差
.venv/bin/python scripts/test_calibration.py --api-state  # 重标定失败后旧执行资格会失效
.venv/bin/python scripts/test_planner.py --seeds 6    # RRT 避障，复核轨迹点和插值中点
.venv/bin/python scripts/test_mixed_design.py          # 库存、布局、物理稳定性与离线 Agent
.venv/bin/python scripts/test_mixed_perception.py --sim # 深度分类、斜桌、遮挡与 36 个渲染姿态
.venv/bin/python scripts/test_supply_reobserve.py      # 模糊目标近拍、邻块排除与补拍次数上限
.venv/bin/python scripts/test_stock_orientation.py     # 两种材料的起始/目标姿态转换
.venv/bin/python scripts/test_corner_marker.py         # 四个角、倾斜桌面、错误 ID、时间戳和漂移
.venv/bin/python scripts/test_corner_execution.py      # 已登记角标的完整搭建及异常复核
.venv/bin/python scripts/test_workspace_editor.py      # 投影、角度保持、版本冲突及登记失效
DOMINO_BLOCKS=mixed .venv/bin/python scripts/batch_test.py --stock-pose mixed --verify --stress --seeds 2 --random 3 --workers 4
.venv/bin/python scripts/test_mixed_execution.py       # 错料、深度丢失、持续滑移与部分完成
.venv/bin/python scripts/test_bridge_inspection.py     # 双横梁假偏移、真实滑移、倾斜和独立视角
.venv/bin/python scripts/test_release_feedback.py      # 同一块补偿、局部支撑高度和库存口径
.venv/bin/python scripts/test_release_height.py --sim  # 提前接触、未触及支撑、轨迹提前结束
.venv/bin/python scripts/test_release_settings.py      # 高度微调保存、触桌重置、失败后保留夹持
.venv/bin/python scripts/test_reprinted_blocks.py      # 全平躺供料，改变仿真实体重量，控制器沿用配置值
python3 scripts/test_ros_timeouts.py                   # 用装有 rclpy 的 ROS Python 测延迟、取消和未知夹爪状态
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

搭建回归以匹配材料后的 MuJoCo 真值验收，要求最终中心误差小于 6 mm、转角小于 8°。视觉纠偏使用 5 mm、7° 两道更早的阈值。

重打印实验使用相同外形和摩擦的积木，控制器沿用薄 11 g、厚 22 g。六场七块双桥实验包含全平躺的标准块、薄厚同时加重到 1.5 倍和 2 倍，以及两款加重比例不同的情况。42 块都一次放成，最大中心误差 1.15 mm、最大姿态误差 0.30°。另一项三层偏心结构试验中，按薄 22 g、厚 27.5 g 计算的支撑余量只有 0.56 mm，低于设计要求的 1 mm，设计器会指出具体支撑块。

16 组全平躺供料共 176 块（119 薄、57 厚）。旧版在其中一组把隔着约 5 mm 桌面的两块薄料连成一个轮廓。使用缝里实际测到的桌面深度分割后，176 块的材料和姿态都识别正确，最大水平定位误差 1.10 mm。去掉同一帧缝内的有效深度后，这个区域保留为未知障碍。两块真的接触时也保留为障碍。

自拼图形用浏览器在画布上逐块摆出 3 薄 2 厚，包含交叉叠放、竖立和侧立。导出再导入同一份 JSON 后，网页模拟的最大中心误差为 0.83 mm。在 ROS 2 模拟台用同一设计、11 块全平躺库存和加重的实体模型（薄 22 g、厚 33 g）走完整真机软件流程，扫描逐块匹配 11/11，五块一次搭完，最大真值中心误差 1.50 mm、姿态误差 0.15°。

一项五块自定义结构压力测试中，最后一根薄柱旁边已经有一根厚柱。根据厚柱的实测位姿，128 种从平躺直接翻起的抓法都能闭爪，但在目标处张爪会碰柱。现在选料前先检查张开的夹爪，排除这些抓法后在暂放区把薄柱立起，再从顶部抓取。相同布局的模拟运动时间从 93.5 s 降到 85.3 s，最大中心误差均为 1.67 mm。全平躺库存的 12 个预设和 3 个随机压力场景使用相同种子、3 个并行进程，两版都通过 15/15。本机运行整套测试的实际耗时从 292 s 降到 45 s。

**双横梁现场问题回归。** `pillars` 用四根薄柱、两根厚梁和一块薄顶板。对摆正的横梁只污染首次腕部深度图，让它看起来横移了 9 mm，七块均一次放好。持续注入 8 mm 顶面高度异常时，机械臂保留该梁，完成另一侧并跳过顶板。用 11 块料、相同布局种子 70 配对测试，正常搭建的模拟运动时间取整后，全竖立供料从 99 秒变为 100 秒，混合供料两版均为 96 秒，全平躺供料均为 103 秒。另在相机偏差、深度噪声、桌面倾斜和摩擦扰动下跑了 12 个预设与 3 个随机设计，15/15 达到真值验收要求。

ROS 2 模拟台架上也运行了相同的七块设计。11 块混合厚薄的供料全部平躺，关闭腕力放置，完成标定、两次扫描、数字孪生、执行和数据打包。最终最大真值中心误差 1.48 mm。15 块全部平躺的台架重复实验也完成，最大中心误差 1.55 mm。

另一座九块高塔在压力测试中出现了延迟滑转。机械臂已经去取下一块时，下面的薄柱仍在转动。重放该次仿真的深度帧能从仍露出的横梁四角量出 8.73° 偏航。采用有足够支撑余量时的 3 mm 开环松手机制后，同一塔换四组供料和标定残差均通过 MuJoCo 真值验收，最大中心误差分别为 1.67、1.91、1.92 和 1.86 mm。

**乱序供料与角标。** 薄、厚两种材料各跑 3 种起始姿态 × 3 种目标姿态，再换三组位置和朝向，54/54 全部通过。15 块满库存乱序供料的常规批测 27/27，最大中心误差 3.03 mm；压力批测 27/27，最大 4.36 mm。角标测试把空板平移 3.3 mm，测得 3.42 mm。放过第一块后移动角标会停止本次搭建；遮挡则记录观测缺失，并继续独立核对积木。三块桥的配对实验中，未使用角标、角标清晰、角标全程遮挡的模拟耗时分别为 47.20 s、48.17 s、54.97 s。

两次隔离的 ROS 2 模拟台架运行均完成了主标记标定、触桌、角标登记、扫描、数字孪生和四块搭建。15 块乱序供料时最终最大中心误差为 1.43 mm；15 块全部平躺时搭出了两根立柱、一块平梁和一块侧立块，最终最大中心误差为 1.64 mm。两组都在四次放置后确认了角标。

**原竖立供料基准。**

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
