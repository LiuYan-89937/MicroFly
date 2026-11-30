"""常驻 PX4/Gazebo：进程属于整个训练运行，机体状态属于一次飞行。"""

from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import signal
import subprocess
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from scipy.spatial.transform import Rotation

from ..artifacts import save_json
from .live_simulation import LiveSimulation
from .px4 import PX4FlightLink, PX4StartupError
from .session import read_session


class PersistentSimulation:
    def __init__(self, config, experiment, processes, session_folder, scene, task, *, on_phase=None, gazebo=None):
        self.config, self.settings = config, config['simulation']
        self.experiment, self.processes = experiment, processes
        self.session_folder = session_folder
        self.session = read_session(session_folder)
        self.scene = scene
        self.directory = Path(config.get('simulation_directory', Path(config['output']) / 'simulator'))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stack, self.process_stack = ExitStack(), ExitStack()
        self.started_flight = False
        self.owns_world = gazebo is None
        self.environment = {
            'PX4_SYS_AUTOSTART': str(config['px4_autostart']), 'PX4_GZ_STANDALONE': '1',
            'PX4_GZ_WORLD': scene['world'], 'PX4_GZ_MODEL_NAME': task['task_id'],
            'GZ_SIM_RESOURCE_PATH': ':'.join(config['resources']),
        }
        if 'ports' in config:
            startup = self.directory / 'startup'
            startup.mkdir(exist_ok=True)
            port = config['ports']
            (startup / 'px4-rc.mavlink').write_text(
                '#!/bin/sh\n'
                f"mavlink start -x -u {port['local']} -o {port['remote']} "
                f"-r {config['mavlink_rate_bps']} -f -m onboard\n")
            self.environment['PATH'] = str(startup) + ':' + processes.environment['PATH']
        command = [*config['gazebo_command'], 'sim', '-r', '-s']
        if self.settings['headless_rendering']:
            command += ['--headless-rendering']
        command += [str(session_folder / 'world.sdf')]
        px4_work = Path(config.get('px4_work_directory', self.directory / 'px4'))
        px4_work.mkdir(exist_ok=True)
        px4_command = [config['px4_binary'], '-i', str(self.settings['px4_instance']),
                       '-d', '-w', str(px4_work), config['px4_romfs']]
        if config.get('px4_startup_script'):
            px4_command += ['-s', config['px4_startup_script']]
        try:
            self.gazebo = gazebo if gazebo is not None else self.process_stack.enter_context(processes.start(
                command, self.directory / 'gazebo.log', environment=self.environment, stop_signal=signal.SIGTERM))
            self.px4 = self.process_stack.enter_context(processes.start(px4_command,
                self.directory / 'px4.log', environment=self.environment))
            if config.get('gui', False):
                gui_command = [*config['gazebo_command'], 'sim', '-g']
                if config.get('gui_render_engine'):
                    gui_command.extend(['--render-engine-gui', config['gui_render_engine']])
                if config.get('gui_render_api_backend'):
                    gui_command.extend(['--render-engine-gui-api-backend', config['gui_render_api_backend']])
                self.process_stack.enter_context(processes.start(gui_command,
                    self.directory / 'gui.log', environment=self.environment))
            self.live = LiveSimulation({**config, 'world_name': scene['world']}, self.session, experiment,
                                       on_phase=on_phase)
            self.stack.callback(self.live.close)
            args = SimpleNamespace(**{k: config[k] for k in ('endpoint', 'transport_module',
                'messages_module', 'source_system', 'target_system', 'heartbeat_period_s')},
                wall_timeout_s=config['timeout_s'], startup_timeout_s=config.get('startup_timeout_s'),
                process_health_check=self.check_processes)
            self.link = PX4FlightLink(args, experiment, self.session, on_phase=on_phase)
            self.stack.callback(self.link.close)
            self.record('start')
        except BaseException:
            self.close()
            raise

    def check_processes(self):
        for name, process in (('PX4', self.px4), ('Gazebo', self.gazebo)):
            code = process.poll()
            if code is not None:
                raise PX4StartupError(f'{name} 进程已退出，退出码 {code}；请查看本次会话日志。')

    def record(self, event, **values):
        record = {'event': event, 'time_unix_s': time.time(),
                  'gazebo_pid': self.gazebo.pid, 'px4_pid': self.px4.pid, **values}
        with (self.directory / 'lifecycle.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        return record

    def message_type(self, module, name):
        return getattr(importlib.import_module(self.config['messages_module'] + '.' + module + '_pb2'), name)

    def request(self, service, message):
        result = self.live.requests.request(service, message, self.live.boolean_type)
        if not result.data:
            raise RuntimeError(f'仿真未接受请求：{service}')

    def module(self, name, action):
        """使用 PX4 自带的 daemon CLI 重置模块，主进程及 MAVLink 链路不重启。"""
        command = [str(Path(self.config['px4_binary']).with_name('px4-' + name)),
                   '--instance', str(self.settings['px4_instance']), action]
        deadline = time.monotonic() + self.config['timeout_s']
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                env={**self.processes.environment, **self.environment}) as process:
            try:
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f'PX4 模块命令超时：{name} {action}')
                    # PX4 模块退出也需要推进仿真时钟，不能在暂停时阻塞等待。
                    self.live.advance()
            except BaseException:
                process.kill()
                process.wait()
                raise
            output = process.stdout.read().decode(errors='replace')
            self.record('px4_module', module=name, action=action, output=output,
                        returncode=process.returncode)
            if process.returncode:
                raise RuntimeError(f'PX4 {name} {action} 失败：{output}')

    def replace_scene(self, scene, world_path):
        """地图变化时仅替换场景实体；保留飞机、传感器和世界系统。"""
        if scene['map_id'] == self.scene['map_id']:
            return
        prefix = '/world/' + self.settings['world_name']
        entity = self.message_type('entity', 'Entity')
        for item in self.scene['geometry']:
            self.request(prefix + '/remove', entity(name=item['name'], type=entity.MODEL))
        self.live.advance()
        factories = self.message_type('entity_factory_v', 'EntityFactory_V')()
        for model in ET.parse(world_path).getroot().findall('world/model'):
            root = ET.Element('sdf', version='1.9')
            root.append(model)
            factories.data.add(sdf=ET.tostring(root, encoding='unicode'), allow_renaming=False)
        self.request(prefix + '/create_multiple', factories)
        self.live.advance()
        self.scene = scene
        self.record('replace_scene', map_id=scene['map_id'], obstacle_count=scene['obstacle_count'])

    def begin(self, scene, task, folder, yaw, spawn_height_m):
        for name, process in (('Gazebo', self.gazebo), ('PX4', self.px4)):
            if process.poll() is not None:
                raise RuntimeError(f'{name} 已退出，检查 simulator 中的日志。')
        began = time.monotonic()
        if self.started_flight:
            if not self.owns_world:
                raise RuntimeError('Only the shared world owner can reset its entities.')
            previous_time = self.live.last_image_ns / 1e9
            self.link.disarm_for_reset(self.live.advance)
            self.module('ekf2', 'stop')
            self.replace_scene(scene, folder.parent / 'world.sdf')
            pose = self.message_type('pose', 'Pose')(name=task['task_id'])
            pose.position.x, pose.position.y = task['start_world_enu_m'][:2]
            pose.position.z = spawn_height_m
            q = Rotation.from_euler('z', yaw).as_quat()
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q
            self.request('/model/' + task['task_id'] + '/reset', pose)
            _, reset_time, state = self.live.advance()
            self.module('ekf2', 'start')
            self.link.clear_episode()
            self.live.clear_episode()
            self.record('reset', previous_simulation_time_s=previous_time, simulation_time_s=reset_time,
                        position_world_enu_m=state['position'].tolist(), velocity_mps=state['velocity'].tolist(),
                        elapsed_s=time.monotonic() - began)
        self.started_flight = True
        if self.owns_world:
            self.live.control(paused=False)
        save_json(folder / 'simulator.json', self.record('begin_flight',
            folder=str(folder.relative_to(Path(self.config['output']))),
            session=str(self.session_folder), start=task['start_world_enu_m']))

    def close(self):
        # 先结束发布端，再取消订阅，避免接收线程与底层退订同时操作套接字。
        # 即使通信库在释放时崩溃，PX4/Gazebo 也已经退出，不会占住下一次采集实例。
        try:
            self.process_stack.close()
        finally:
            self.stack.close()
