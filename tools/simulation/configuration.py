"""Shared OpenVINS and Gazebo settings for evaluation and on-policy collection."""
import json
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/simulation"
DEFAULT_PROFILE = CONFIG / "m6-openvins.toml"


def read_profile(path=DEFAULT_PROFILE):
    return tomllib.loads(Path(path).read_text())


def handoff_arguments(simulation):
    policy = simulation.get("depth_handoff")
    if policy is None:
        policy = read_profile()["simulation"]["depth_handoff"]
    return [
        "--depth-handoff", str(policy["execution_s"]), str(policy["position_weight"]),
        str(policy["direction_weight"]), str(policy["overlap_s"]),
    ]


def runtime_arguments(settings):
    return [
        "--vins-runtime-template", str((ROOT / settings["odometry_template"]).resolve(strict=True)),
        "--sitl-airframe", str((ROOT / settings["airframe"]).resolve(strict=True)),
        "--vins-image", settings["odometry_image"],
        "--prediction-delay-ms", str(settings["prediction_delay_ms"]),
    ]


def host_environment(settings):
    return json.loads((ROOT / settings["environment"]).read_text())


def gazebo_settings():
    settings = json.loads((CONFIG / "gazebo.json").read_text())
    for key in ("vehicle_sdf", "vehicle_asset", "airframe", "world_template", "archive", "experiment",
                "px4_binary", "px4_build", "px4_models", "truth_plugin", "gazebo", "python_site", "limits_config"):
        settings[key] = str(ROOT / settings[key])
    settings["resource_paths"] = [str(ROOT / path) for path in settings["resource_paths"]]
    return settings
