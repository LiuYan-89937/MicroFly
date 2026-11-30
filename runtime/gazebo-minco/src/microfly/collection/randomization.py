"""任务级机体随机化；保存独立模型，不修改上游机型文件。"""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
import random
import xml.etree.ElementTree as ET

from ..artifacts import atomic_write, save_json, sha256_file, file_identity
from ..training.experiment import DynamicsRandomization
from .sdf import SdfDocument
from .vehicle import camera_asset, vehicle_asset


@dataclass(frozen=True)
class TaskDynamics:
    mass_scale: float
    thrust_coefficient_scale: float
    motor_time_constant_scale: float

    def __post_init__(self) -> None:
        if any(not isfinite(value) or value <= 0 for value in asdict(self).values()):
            raise ValueError("任务动力学倍率须为正有限值。")

    @classmethod
    def sample(cls, config: DynamicsRandomization, rng: random.Random) -> "TaskDynamics":
        return cls(rng.uniform(*config.mass_scale_range), rng.uniform(*config.thrust_coefficient_scale_range),
                   rng.uniform(*config.motor_time_constant_scale_range))


def randomized_model(document: SdfDocument, scales: TaskDynamics, *, model_name: str) -> ET.Element:
    """惯量随质量同比变化；各电机推力系数、上升/下降时间常数使用任务内固定倍率。"""
    xml = ET.fromstring(document.expanded_xml())
    model = xml.find("model")
    if model is None or xml.find("world") is not None:
        raise ValueError("随机化对象必须是独立组合机体。")
    model.set("name", model_name)
    for inertial in model.findall(".//link/inertial"):
        for element in [inertial.find("mass"), *inertial.findall("inertia/*")]:
            if element is None:
                raise ValueError("机体惯性参数须在展开资产中完整提供。")
            element.text = repr(float(element.text) * scales.mass_scale)
    for plugin in model.findall(".//plugin"):
        if plugin.get("name") == "gz::sim::systems::MulticopterMotorModel":
            for tag, factor in (("motorConstant", scales.thrust_coefficient_scale),
                                ("timeConstantUp", scales.motor_time_constant_scale),
                                ("timeConstantDown", scales.motor_time_constant_scale)):
                element = plugin.find(tag)
                if element is None:
                    raise ValueError(f"电机缺少显式参数 {tag}。")
                element.text = repr(float(element.text) * factor)
    return xml


def save_task_vehicle(
    xml: ET.Element, document: SdfDocument, scales: TaskDynamics, output: Path, *,
    model_name: str, body_frame: str, sensor_name: str,
) -> dict:
    """写入最终资产后统一提取物理参数，随机化和任务装配共用这一步。"""
    output.mkdir(parents=True, exist_ok=False)
    sdf_path = output / "model.sdf"
    atomic_write(sdf_path, lambda stream: stream.write(ET.tostring(xml, encoding="utf-8", xml_declaration=True)))
    # 重新解析最终文件，再提取专家使用的参数，避免名义倍率与实际任务模型脱节。
    task_document = SdfDocument(sdf_path, document.resource_paths, module_name=document.sdf.__name__,
                               record_source_digests=document.record_source_digests)
    vehicle = vehicle_asset(task_document, body_frame)
    camera = camera_asset(task_document, body_frame, sensor_name)
    identity_key = 'model_sdf_sha256' if document.record_source_digests else 'model_sdf_metadata'
    metadata = {"schema_version": 1, "task_id": model_name, "scales": asdict(scales), "base": document.provenance(),
                identity_key: file_identity(sdf_path, record_digest=document.record_source_digests),
                "vehicle_provenance": vehicle["provenance"]}
    save_json(output / "vehicle.json", vehicle)
    save_json(output / "camera.json", camera)
    save_json(output / "randomization.json", metadata)
    return {"model_path": str(sdf_path),
            ('model_sha256' if document.record_source_digests else 'model_metadata'): metadata[identity_key],
            "mass_kg": vehicle["mass_kg"], "maximum_thrust_n": vehicle["maximum_thrust_n"],
            "scales": asdict(scales)}


def write_task_vehicle(
    document: SdfDocument, scales: TaskDynamics, output: Path, *, model_name: str, body_frame: str, sensor_name: str,
) -> dict:
    xml = randomized_model(document, scales, model_name=model_name)
    return save_task_vehicle(xml, document, scales, output, model_name=model_name,
                             body_frame=body_frame, sensor_name=sensor_name)
