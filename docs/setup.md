# 环境与外部资产

以下路径均相对仓库根目录。正式配置把生成内容写入 `outputs/`，外部依赖放入 `third_party/`，原始标定数据放入 `data/`。Python 安装步骤见 [项目说明](../README.md)。

## FlyVis 视觉初始化

1. 安装仓库固定版本的 FlyVis，并按其官方说明下载预训练包。将解压后的 `results/flow/0000/000/` 放入 `assets/flyvis-optic-flow-official/`，其中应包含 `best_chkpt` 和 `_meta.yaml`。[官方来源与下载标识](../assets/flyvis-optic-flow-official/download.json) · [网络版本](../configs/upstreams.json)
2. 用下面的命令导出连接组，填入官方光流电路的突触与神经元参数，再建立训练和特征缓存共用的视觉初始化文件。这个文件只保存冻结电路张量与物理配置，导航权重在预训练时随机初始化。

```bash
python -m pip install -e '.[flyvis,training]'
microfly-export-connectome --config configs/flyvis_network.json \
  --sources configs/upstreams.json --output assets/connectome.pt
python -m tools.flyvis_cache import-pretrained \
  --model-dir assets/flyvis-optic-flow-official/results/flow/0000/000 \
  --reference-graph assets/connectome.pt \
  --output assets/flyvis-optic-flow-official/connectome-optic-flow.pt
python -m tools.flyvis_cache.prepare_initialization \
  --profile configs/models/fixed-axis-dual-trajectory.toml \
  --visual-config configs/models/flyvis-fixed-axis.toml \
  --output assets/flyvis-optic-flow-official/frozen-initialization.pt
```

## 专家路线与传感器标定

需要 CMake、C++17、Eigen3 与 pybind11。检出 [固定版本的 GCOPTER](../configs/upstreams.json) 到 `third_party/gcopter`，从仓库根目录构建 Python 绑定。该绑定提供正式教师使用的水平 MINCO 求解。

```bash
cmake -S runtime/gazebo-minco/integrations/gcopter -B build/gcopter \
  -DGCOPTER_SOURCE_DIR="$PWD/third_party/gcopter" \
  -DPython_EXECUTABLE="$(command -v python)" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build/gcopter --parallel
```

采集器还读取两项与环境有关的统计量。复现原始标定需要对应的原始记录。使用自己的传感器时，可以从自己的记录生成这两项。

| 输入 | 生成办法 |
| --- | --- |
| `data/calibration/residuals.npz` | 从按速度分档的外部视觉闭环记录中提取同一时刻的带符号定位、速度与跟踪误差。下面的命令生成残差库。 |
| `assets/sensors/d430/field-hole-spectrum.npy` | 对与模型同分辨率的原始深度帧取零值掩码，调用 `radial_spectrum(mask)`，用 `numpy.save` 写入这个路径。该数组表示缺测的空间尺度分布。 |

```bash
python -m tools.local_scenario_expert.calibrate_perturbations \
  --groups /path/to/external-vision-simulation-logs \
  --centers 0.5 1.0 1.5 2.0 2.5 3.0 3.5 --quantile 0.95 --output data/calibration
```

专家采集按 [微元场景配置](../configs/fixed-axis-perturbed-production.toml) 应用扰动与相机转动约束。缩放和安装外参来自 [相机配置](../assets/models/fastlab_micro_d430/camera.json)。缺测频谱的计算与解析深度渲染见 [深度几何模块](../tools/local_scenario_expert/depth_geometry.py)。大规模采集请将各模板的 `dataset.storage_mount` 指向包含输出目录的存储根目录，并保留配置的空闲空间。

## Gazebo、PX4 与 OpenVINS

- 安装 Gazebo Harmonic、gz-sim8、gz-transport13、gz-msgs10 及对应的 Python 绑定。构建真值插件时运行 `cmake -S runtime/gazebo-minco/integrations/gazebo -B build/gazebo`，再运行 `cmake --build build/gazebo --parallel` 和 `cmake --install build/gazebo --prefix runtime/gazebo-minco`。
- 准备 PX4 v1.17.0 的 SITL 构建和 Gazebo 模型，填入 [Gazebo 配置](../configs/simulation/gazebo.json) 的 `px4_build`、`px4_models`、`truth_plugin`、`gazebo` 与 `px4_binary`。参考配置使用 macOS；配置好本机 Ruby、Gazebo 命令和动态库后，运行 `python runtime/px4-sitl-macos/dispatch.py --prepare`。其他平台可直接配置自己的启动器和共享库。环境变量覆盖在 [Gazebo 环境配置](../configs/simulation/gazebo-macos-env.json)。
- 准备 ROS Noetic 与 OpenVINS v2.7 容器，确保容器内 `roscore`、Python ROS 消息包以及 `ov_msckf/run_subscribe_msckf` 可用，并使 OpenVINS 的共享库对加载器可见。[桥接配置](../configs/simulation/openvins/bridge.json) 指定容器内的可执行文件路径、双目和 IMU 话题。把本机镜像标签填入 [仿真策略配置](../configs/simulation/m6-openvins.toml) 的 `simulation.odometry_image`。
- 运行地点、相机噪声种子和速度档位在 [验证工况配置](../configs/simulation/evaluation-seeds.json)。运行命令见 [闭环仿真](../README.md#闭环仿真)。
