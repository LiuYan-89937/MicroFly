"""One Gazebo forest and clock, with independently sensed and controlled training aircraft."""
from contextlib import ExitStack, contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np

from microfly.artifacts import save_json


def load(path):
    return json.loads(path.read_text())


def set_sdf(element, key, value):
    child = element.find(key)
    if child is None:
        child = ET.SubElement(element, key)
    child.text = str(value)


def contact_layer(collision, mask):
    surface = collision.find("surface")
    if surface is None:
        surface = ET.SubElement(collision, "surface")
    contact = surface.find("contact")
    if contact is None:
        contact = ET.SubElement(surface, "contact")
    set_sdf(contact, "category_bitmask", mask)
    set_sdf(contact, "collide_bitmask", mask)


def isolate_vehicle(source, layer_mask, vehicle, sensor_plan):
    """Render the single-agent forest; retain every body, collider, motor and sensor."""
    # Ogre2's depth pass can render peers even when its camera mask excludes them.
    for link in source.findall(".//link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    for collision in source.findall(".//collision"):
        contact_layer(collision, layer_mask)
    stereo = {s.findtext("topic"): s for s in source.findall(".//sensor[@type='camera']")}
    topics = []
    for topic in sensor_plan["image_topics"]:
        camera = stereo[topic]
        scoped = f"/{vehicle}{topic}"
        set_sdf(camera, "topic", scoped)
        set_sdf(camera.find("camera"), "camera_info_topic", scoped + "/camera_info")
        topics.append(scoped)
    sensor_plan["image_topics"] = topics
    prefix, model_sensor = sensor_plan["imu_topic"].split("/model/")
    _, sensor = model_sensor.split("/", 1)
    sensor_plan["imu_topic"] = f"{prefix}/model/{vehicle}/{sensor}"


@contextmanager
def locked_clock(directory):
    with (directory / "clock.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def teacher_pause(live, membership):
    if membership is None:
        live.control(paused=True)
        try:
            yield
        finally:
            live.control(paused=False)
        return
    directory = Path(membership["directory"])
    lease = directory / f"pause-{membership['instance']}"
    with locked_clock(directory):
        if not any(directory.glob("pause-*")):
            live.control(paused=True)
        lease.touch(exist_ok=False)
    try:
        yield
    finally:
        with locked_clock(directory):
            lease.unlink()
            if not any(directory.glob("pause-*")):
                live.control(paused=False)


class WorldConnection:
    def __init__(self, directory, slot, timeout, period):
        (directory / f"ready-{slot}").touch(exist_ok=False)
        online = directory / "online.json"
        deadline = time.monotonic() + timeout
        while not online.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("The shared Gazebo world did not start.")
            time.sleep(period)
        self.pid = load(online)["gazebo_pid"]

    def poll(self):
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return 1
        return None


class FleetWorld:
    """Coordinator owns the server. Each flight worker owns only its PX4 and VINS."""
    def __init__(self, directory, members, rig, environment):
        self.directory, self.members, self.rig = directory, members, rig
        directory.mkdir(parents=True, exist_ok=False)
        self.partition = f"microfly_fleet_{os.getpid()}_{directory.name}"
        self.environment = {**environment, "GZ_PARTITION": self.partition,
                            "GZ_SIM_RESOURCE_PATH": os.pathsep.join(rig["resource_paths"])}
        self.layers = {slot: 1 << index for index, slot in enumerate(members)}
        save_json(directory / "fleet.json", dict(partition=self.partition, layers=self.layers,
                  flights={k: str(v) for k, v in members.items()}), sync=False)
        self.stack = ExitStack()
        self.server = None
        self.running_slots = set(members)

    def start_if_ready(self):
        if self.server is not None:
            return
        if not all((self.directory / f"ready-{s}").exists() for s in self.members):
            return
        from microfly_archive.collection.batch_runtime import Processes
        first, *rest = self.members.values()
        tree = ET.parse(first / "session/world.sdf")
        world = tree.find("world")
        geometry = load(first / "scene.json")["geometry"]
        for folder in rest:
            other = load(folder / "scene.json")["geometry"]
            if [g["kind"] for g in other] != [g["kind"] for g in geometry]:
                raise ValueError("Aircraft in one world have different static geometry.")
            for key in ("pose", "dimensions"):
                np.testing.assert_allclose([v for g in other for v in np.ravel(g[key])],
                                           [v for g in geometry for v in np.ravel(g[key])], atol=1e-10, rtol=0.)
            (vehicle,) = ET.parse(folder / "session/world.sdf").findall("world/include")
            world.append(vehicle)
        self.world_name = world.get("name")
        # Give every static solid explicit contact with every member, independently of
        # the physics backend's default category bits or the PX4 instance numbers.
        all_layers = sum(self.layers.values())
        for collision in world.findall("model//collision"):
            contact_layer(collision, all_layers)
        path = self.directory / "world.sdf"
        tree.write(path, encoding="utf-8", xml_declaration=True)
        processes = Processes(environment=self.environment, poll_s=float(world.findtext("physics/max_step_size")),
                              stop_timeout_s=self.rig["process_stop_timeout_s"])
        self.server = self.stack.enter_context(processes.start(
            [self.rig["gazebo"], "sim", "-r", "-s", "--headless-rendering", path],
            self.directory / "gazebo.log", stop_signal=signal.SIGTERM))
        save_json(self.directory / "online.json", dict(gazebo_pid=self.server.pid), sync=False)

    def service(self, suffix, request_type, request):
        timeout = self.rig["process_stop_timeout_s"]
        command = [self.rig["gazebo"], "service", "-s", f"/world/{self.world_name}/{suffix}",
                   "--reqtype", f"gz.msgs.{request_type}", "--reptype", "gz.msgs.Boolean",
                   "--timeout", str(round(1000 * timeout)), "--req", request]
        reply = subprocess.run(command, env={**os.environ, **self.environment}, timeout=2*timeout,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if reply.returncode or "data: true" not in reply.stdout:
            raise RuntimeError(f"Gazebo failed to {suffix}: {reply.stdout.strip()}")

    def retire(self, slot):
        self.running_slots.discard(slot)
        if not self.running_slots or not self.server or self.server.poll() is not None:
            return
        with locked_clock(self.directory):
            lease = self.directory / f"pause-{slot}"
            if lease.exists():
                lease.unlink()
                if not any(self.directory.glob("pause-*")):
                    self.service("control", "WorldControl", "pause: false")
        session = load(self.members[slot] / "session/session.json")
        self.service("remove", "Entity", f'name: "{session["task_id"]}", type: MODEL')

    def close(self):
        self.stack.close()
