"""公开接口延迟加载；板端部署工具不会因导入包而加载训练依赖。"""

from importlib import import_module

__all__ = [
    "CameraConfig", "VisionConfig",
    "CircuitConfig", "CircuitState", "ConnectomeAsset", "FlyVisTrajectoryPlanner",
    "FusionConfig", "PlannerConfig", "RetinaConfig", "TrajectoryConfig", "TrajectoryPrediction",
]


def __getattr__(name):
    modules = {
        "config": ("CameraConfig", "VisionConfig"),
        "planner": ("CircuitConfig", "CircuitState", "ConnectomeAsset", "FlyVisTrajectoryPlanner",
                    "FusionConfig", "PlannerConfig", "RetinaConfig", "TrajectoryConfig", "TrajectoryPrediction"),
    }
    for module, names in modules.items():
        if name in names:
            value = getattr(import_module(f".{module}", __name__), name)
            globals()[name] = value
            return value
    raise AttributeError(name)
