# MicroFly

MicroFly 用连续深度图预测四旋翼的避障轨迹。每趟任务用起点和固定世界航向定义一条轴线。即使绕过的障碍已经离开视野，模型仍能根据带符号的横向偏差判断回轴方向。

冻结的 FlyVis 电路以 15 Hz 编码深度图。导航网络融合视觉特征、机体系速度与加速度、机体系下的任务航向、期望速度和横向偏差，一次输出两条末点自由的 2 秒轨迹。每条轨迹由两段五次多项式给出位置、速度和加速度（P/V/A）。评分头比较两条候选，给出相对偏好。[视觉编码器](models/microfly_flyvis) · [双轨迹模型](models/microfly_fixed_axis) · [模型配置](configs/models/fixed-axis-dual-trajectory.toml)

## 安装

在 Python 3.11 或 3.12 的虚拟环境中，从仓库根目录安装依赖。连接组、GCOPTER/MINCO 专家规划器、传感器标定，以及 Gazebo、PX4 SITL 和 OpenVINS 的准备步骤见环境说明。[环境与资产](docs/setup.md) · [第三方来源与许可](THIRD_PARTY_NOTICES.md)

```bash
python -m pip install -e '.[training,simulation]'
```

## 准备专家数据与预训练

在由圆柱、方柱和墙段构成的微元场景中，改变起点、穿越方向和速度，沿专家路线的可行分支递归访问状态。每前进 0.10 m 提议一个观察位置，对齐相机曝光，截取未来 2 秒的专家 P/V/A。每个观察保留一条或两条可行轨迹。训练集包含 20 万个观察，覆盖 0.5–3.5 m/s 的直飞、绕障和回轴。采集完成后，批量渲染带噪声的深度图并缓存 FlyVis 特征。分叉前的视觉历史只计算一次。[采集配置与配额](configs/fixed-axis-perturbed-production.toml) · [标签切分](tools/local_scenario_expert/cut_fixed_axis_labels.py)

1. **训练轨迹生成器。** 冻结 FlyVis 电路和评分头，从随机初始化的导航参数开始，按完整轨迹匹配专家。位置和速度误差按 0.5 秒半衰期加权，加速度使用全段弱监督。[轨迹训练配置](configs/training/trajectory.toml)
2. **单独训练评分头。** 冻结第 43 轮轨迹生成器，用地图真值比较同一观察下两条候选的净空，学习相对偏好。评分阶段第 23 轮的模型作为 DAgger 起始策略 M0。[评分训练配置](configs/training/scoring.toml)

准备好环境和标定文件后，下面的命令依次完成采集、渲染、特征缓存和两个监督训练阶段。只准备训练数据时可加上 `--prepare-training-data`。

```bash
python -m tools.local_scenario_expert.fixed_axis_production \
  --config configs/fixed-axis-perturbed-production.toml
```

## DAgger 微调

用上一轮策略闭环飞行，让专家为实际访问的状态补标。每轮新增 2,000 个观察，与历轮 DAgger 数据一起保留，再从原专家集随机抽样，补足每个 epoch 的 20,000 个观察。冻结评分头，每轮微调轨迹生成器 5 个 epoch。六轮后得到 M6。[循环配置](configs/fixed-axis-dagger-cycles.toml) · [初始策略配置](configs/simulation/dagger-reference.json)

```bash
python -m tools.expert_posttraining.rolling_dagger.cycles \
  --config configs/fixed-axis-dagger-cycles.toml
```

## 闭环仿真

Gazebo 提供相机与 IMU 观测，OpenVINS 估计运动，模型用曝光时刻的深度和 PX4 融合状态预测。所有速度档都按 **1 Hz** 正常换轨，由模型偏好选轨。周期内以 **15 Hz** 检查当前深度帧。如果在下次正常换轨前会遇到已测障碍，就提前预测两条新候选。从当前帧检查通过的候选中，结合模型偏好、位置接续和切线方向选择。两条候选都受阻时，继续执行当前参考，在下一帧重新检查。新轨迹接管时重新计时，执行层以 **30 Hz** 向 PX4 发送任务高度上的水平 P/V/A 和航向参考。[运行配置](configs/simulation/m6-openvins.toml) · [提前换轨](tools/simulation/depth_handoff.py) · [执行控制](tools/simulation/guidance.py)

用训练生成的采集配置准备场景，再选择一个工况和新的输出目录。使用其他权重或场景清单时，可通过 `--profile` 指定运行配置。

```bash
python -m tools.simulation.prepare_episodes \
  --collection outputs/fixed-axis-expert/train/dataset/collection.toml \
  --output outputs/fixed-axis-simulation
python -m tools.simulation.openvins map-65-se-0p5 outputs/simulation/example
```
