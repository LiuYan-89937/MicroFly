"""Start the same local ROS/VINS bridge for simulation or sensor playback."""

import json
from pathlib import Path
import shutil
import subprocess


class VinsBridgeContainer:
    def __init__(self, *, image, template, runtime, name):
        self.image = image
        self.template = Path(template)
        self.runtime = Path(runtime)
        self.name = name
        self.running = False

    def __enter__(self):
        self.runtime.mkdir(exist_ok=False)
        for name in ('fast_drone_250.yaml', 'left.yaml', 'right.yaml', 'provenance.json', 'bridge.json'):
            shutil.copy2(self.template / name, self.runtime / name)
        output = self.runtime / 'vins_output'
        output.mkdir()
        self.config = json.loads((self.runtime / 'bridge.json').read_text())
        for name in self.config.get('estimator_files', []):
            if Path(name).name != name or (self.runtime / name).exists():
                raise ValueError(f'Invalid additional estimator configuration name: {name!r}')
            shutil.copy2(self.template / name, self.runtime / name)
        bridge = Path(__file__).resolve().parent / 'baselines' / 'vins_bridge.py'
        port = self.config['port']
        command = [
            'docker', 'run', '--detach', '--rm', '--name', self.name,
            '--publish', f'127.0.0.1::{port}',
            '--mount', f'type=bind,src={self.runtime},dst=/runtime',
            '--mount', f'type=bind,src={output},dst=/vins_output',
            '--mount', f'type=bind,src={bridge},dst=/bridge.py,readonly',
            '--entrypoint', '/bin/bash', self.image, '-lc',
            'source /opt/ros/noetic/setup.bash'
            ' && exec python3 /bridge.py --config /runtime/bridge.json',
        ]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        self.running = True
        try:
            address = subprocess.check_output(['docker', 'port', self.name, f'{port}/tcp'], text=True)
            self.port = int(address.strip().rsplit(':', 1)[1])
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        if self.running:
            with (self.runtime.parent / 'vins-container.log').open('w') as log:
                subprocess.run(['docker', 'logs', self.name], stdout=log, stderr=subprocess.STDOUT)
            subprocess.run(['docker', 'stop', self.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.running = False

    def __exit__(self, *_):
        self.close()
