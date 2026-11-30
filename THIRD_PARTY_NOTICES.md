# 第三方来源

- FlyVis 提供连接组和光流视觉初始化。Copyright © 2023 Janne K. Lappalainen, Fabian D. Tschopp, Mason McGill, Jakob H. Macke, Srinivas C. Turaga。[FlyVis 项目](https://github.com/TuragaLab/flyvis) · [MIT 许可](LICENSES/FlyVis-MIT.txt)
- GCOPTER 提供安全走廊与 MINCO 求解器。Copyright © 2021 Zhepei Wang and Fei Gao。构建时读取用户检出的 MIT 许可上游头文件。[GCOPTER](https://github.com/ZJU-FAST-Lab/GCOPTER) · [C++ 绑定](runtime/gazebo-minco/integrations/gcopter)
- 仿真使用外部 Gazebo Harmonic、PX4 SITL 和 OpenVINS。Gazebo 传感器版本及时间戳修复提交记录在 [上游版本表](configs/upstreams.json)。[Gazebo](https://github.com/gazebosim/gz-sensors) · [PX4](https://github.com/PX4/PX4-Autopilot) · [OpenVINS](https://github.com/rpng/open_vins)
- 林地仿真使用 Poly Haven 的 CC0 纹理。来源与素材标识随资源保存。[树皮与地面](assets/worlds/forest/bark-sources.json) · [纹理来源](assets/worlds/forest/d430-forest-sources.json)
- 机体外形依据 Fast-Lab 公开的机械参考装配图，按仿真轴距缩放，物理包络与惯量由机体配置定义。[机械参考来源](https://zenodo.org/records/5804079) · [机体与相机配置](assets/models/fastlab_micro_d430)
