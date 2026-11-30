# MicroFly

MicroFly 用连续深度视觉学习沿固定航向绕障、回轴。一次预测给出两条未来 2 秒的轨迹。任务从起点出发后保持同一个世界航向，模型在每次观测时接收这个航向在当前机体系的表达，以及相对原轴线的有符号横向偏差。

## 模型

| 环节 | 输入与输出 |
| --- | --- |
| 连续视觉 | 160 × 128、15 Hz 的深度图驱动冻结的 FlyVis 光流电路。视网膜读出保留空间信息，送入可训练的视觉与状态融合层。 |
| 轨迹生成 | 输入机体系速度、加速度、期望速度、机体系航向与横向偏差。每个头输出中点、自由末点、末速度和末加速度，用两段五次多项式解出完整 P/V/A。 |
| 候选评分 | 两条候选投影到任务高度，各取 17 个位置样本。评分头结合归一化路径与同一曝光的视觉特征，执行偏好分较高的一条。 |

网络结构分别在 [视觉编码器](models/microfly_flyvis) 和 [固定航向双轨迹模型](models/microfly_fixed_axis)。[模型参数](configs/models/fixed-axis-dual-trajectory.toml) 定义完整结构。[仿真执行器](tools/simulation/guidance.py) 实现轨迹接续与航向参考。

## 数据与训练

1. **采集专家数据。** 在由圆柱、方柱、墙段和开口组成的微元场景中，专家用 GCOPTER/MINCO 规划连续路线。从多个起点、多个方向访问可行分支，沿路线每 0.10 m 提议一个状态，对齐相机曝光并切出未来 2 秒。每个观察保留一条或两条可行路线。批量渲染地面和障碍的深度，再计算 FlyVis 特征。具有相同观测历史的分支复用前缀。[采集配置](configs/fixed-axis-perturbed-production.toml) · [采集入口](tools/local_scenario_expert/fixed_axis_production.py)
2. **预训练轨迹生成器。** 从官方 FlyVis 权重和随机初始化的导航参数起步。按完整 2 秒匹配专家，位置和速度误差使用带下限的时间衰减，半衰期 0.5 秒。加速度接受全段弱监督。直飞或自然回轴可通行时，两头学习同一解。受阻时按观测已有的一解或两解匹配。此阶段冻结评分头。[轨迹训练配置](configs/training/trajectory.toml)
3. **单训评分头。** 冻结第 43 轮生成器，使用地图真值对同一观察的两条候选比较净空。训练相对偏好，保留近似平局。取评分第 23 轮的模型作为初始闭环策略 M0。[评分配置](configs/training/scoring.toml) · [监督实现](tools/local_scenario_expert/visual_preference_training.py)
4. **循环 DAgger。** 每轮由上一轮策略闭环访问状态，专家补标 2,000 个新观察，四个速度区间各 500 个。冻结 M0 的评分头，用累计的 DAgger 数据和随机抽取的原专家数据微调轨迹生成器。每轮 5 个 epoch，每个 epoch 共 20,000 个观察。从 M1 到 M6，累计 DAgger 观察从 2,000 增至 12,000，原专家观察从 18,000 降至 8,000。[循环配置](configs/fixed-axis-dagger-cycles.toml) · [轮次交接](tools/expert_posttraining/rolling_dagger/cycles.py)

正式预训练配额为 **200,000 个训练观察，另有 20,000 个独立测试观察**。训练中单障碍、连续障碍和穿隙分别取 20,000、40,000、40,000 个，绕后回轴取 40,000 个，空场直飞和可见障碍直飞分别取 25,000、35,000 个。速度覆盖 0.5–3.5 m/s，起始高度为 0.5–1.5 m。原始状态占 40%，仅估计输入扰动、仅物理扰动和综合扰动各占 20%。物理状态改变后，专家从新状态重新规划。

## 复现

在仓库根目录使用 Python 3.11 或 3.12。训练参考配置使用 PyTorch MPS，连续视觉缓存使用 CPU。官方上下游版本、传感器标定和系统依赖的准备方式见 [环境与资产](docs/setup.md)。

```bash
python -m pip install -e '.[training,simulation,test]'
python -m pytest -q tests/models tools/local_scenario_expert tools/expert_posttraining/rolling_dagger
```

准备好连接组、专家规划器和扰动标定后，以同一条命令完成专家采集、渲染、特征缓存和两个监督阶段。只准备训练集和缓存时加 `--prepare-training-data`。实际采到的地图编号会写入 `outputs/fixed-axis-expert/trajectory.toml` 和 `scoring.toml`。

```bash
python -m tools.local_scenario_expert.fixed_axis_production \
  --config configs/fixed-axis-perturbed-production.toml
```

评分第 23 轮生成后，运行 DAgger。默认读取本次生成的 M0 与专家训练配置，每轮使用上一轮刚保存的模型采集。历史 M1–M6 的采集使用 VINS-Fusion；这里发布的仿真配置采用 OpenVINS。

```bash
python -m tools.expert_posttraining.rolling_dagger.cycles \
  --config configs/fixed-axis-dagger-cycles.toml
```

## 闭环仿真

Gazebo 生成双目图像和 IMU，OpenVINS 估计运动，PX4 SITL 融合视觉水平位置、速度、航向与气压高度。策略使用曝光时的深度和 PX4 状态。每次预测 2 秒，执行 1 秒后切换，预测交接延迟下限为 15 ms。巡航保持任务高度，执行层向 PX4 发送水平 P/V/A 与航向参考。[仿真配置](configs/simulation/m6-openvins.toml) · [OpenVINS 标定](configs/simulation/openvins) · [PX4 机体参数](configs/simulation/px4-airframe.sh)

以下命令从固定种子重建 4 张地图、4 个方向和 4 档速度的 64 个工况，再查看一个工况的启动参数。去掉 `--print-command` 即启动该仿真。

```bash
python -m tools.simulation.prepare_episodes \
  --collection outputs/fixed-axis-expert/train/dataset/collection.toml \
  --output outputs/fixed-axis-simulation
python -m tools.simulation.openvins map-68-se-0p5 outputs/simulation/map-68-se-0p5 --print-command
```

独立调用模型时，`load_profile` 读取结构配置，`build_model(profile, graph, checkpoint)` 严格加载本地权重。权重、观测数据、日志和运行结果由使用者单独准备或生成。[模型加载接口](models/microfly_fixed_axis/loading.py) · [第三方来源](THIRD_PARTY_NOTICES.md)
