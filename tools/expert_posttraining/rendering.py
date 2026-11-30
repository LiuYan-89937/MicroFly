"""Render committed expert histories with the project's calibrated Gazebo camera."""
import json
from collections import defaultdict
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import tomllib

import numpy as np
import torch

from microfly.artifacts import atomic_write, save_json
from microfly.primitive.gazebo import GazeboDepthRenderer, camera_world, write_scene_world
from tools.expert_posttraining.configuration import collection_camera, load, require_storage


def camera_observations(path, config, runtime):
    """Shared calibration, resize, and temporal noise for expert depth sources."""
    from microfly_flyvis.config import load_config
    from tools.base_online_finetune.cpu_pipeline import DepthDecoder
    from tools.base_online_finetune.depth_observations import DepthObservationStreams

    torch.set_num_threads(config['rendering']['cpu_threads_per_worker'])
    model = load_config(Path(runtime['paths']['model_config']))
    camera, indoor = collection_camera(model, config)
    noise_path = (path.parent/config['dataset']['noise_source']).resolve()
    noise = tomllib.loads(noise_path.read_text())['depth_observations']
    for key in ('profile', 'spectrum'):
        noise[key] = str((noise_path.parent/noise[key]).resolve(strict=True))
    if indoor is not None:
        noise['indoor_visibility'] = indoor
    if 'noise_strength_range' in config['rendering']:
        noise['strength_range'] = config['rendering']['noise_strength_range']
    disturbances = DepthObservationStreams(noise, camera, (model.height, model.width))
    decoder = DepthDecoder(camera, model.height, model.width, sys.byteorder)
    return model, camera, disturbances, decoder


@contextmanager
def map_camera(config_path, scene_id, initializing, execution, work_directory):
    """One calibrated Gazebo session per map, shared by observation layouts."""
    path, config, runtime, output, _, _ = load(config_path)
    model, camera, disturbances, decoder = camera_observations(path, config, runtime)
    directory = output/'maps'/scene_id
    attempt = work_directory/'render-attempts'/str(time.time_ns())
    attempt.mkdir(parents=True)
    os.environ['GZ_PARTITION'] = f'expert_data_{os.getpid()}_{attempt.name}'
    world = attempt/'world.sdf'; rig = attempt/'camera.sdf'
    ground = config['maps']['wall_thickness_m'] if config['rendering'].get('ground_at_lower_bound') else None
    scene = json.loads((directory/'scene.json').read_text())
    if 'room_padding_m' in config.get('scene_modules', {}) and 'enclosure' not in scene:
        raise ValueError(f'Expected an indoor teacher scene and room bounds for {scene_id}.')
    write_scene_world((path.parent/config['world_template']).resolve(), world, scene_id.replace('-', '_'),
                      scene, ground_thickness_m=ground,
                      render_enclosure=config['rendering'].get('render_enclosure', True))
    name = camera_world(world, rig, camera, period_s=model.sample_period_s,
                        model='collection_camera', depth_topic='/microfly/depth',
                        real_time_factor=execution.get('real_time_factor'))
    renderer = process = None
    render = config['rendering']
    try:
        with (attempt/'gazebo.log').open('wb') as log:
            with initializing:
                if (output/'STOP').exists():
                    raise InterruptedError('Render stopped during camera startup')
                process = subprocess.Popen([*execution.get('render_command', render['command']), str(rig)], stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                renderer = GazeboDepthRenderer(transport_module=render['transport_module'], messages_module=render['messages_module'],
                    world=name, model='collection_camera', topic='/microfly/depth', timeout_s=render['timeout_s'], period_s=model.sample_period_s)
                renderer.wait_ready(companion=process)
                renderer.check_camera(camera)
            yield model, camera, disturbances, decoder, renderer, process
    finally:
        if renderer is not None:
            renderer.close()
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=render['timeout_s'])
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL); process.wait()


def render_map(config_path, job, initializing, execution):
    path, config, runtime, output, _, _ = load(config_path)
    if (output/'STOP').exists():
        return
    directory = output/'maps'/job['id']
    files = job.get('record_files')
    if files is None:
        manifest = json.loads((output/'manifest.json').read_text())
        files = [row['file'] for row in manifest['sequences'] if row['scene_id'] == job['id']]
    records = [output/file for file in files]
    remaining = [record for record in records if not (record.parent/'observations.json').exists()]
    if not remaining:
        return
    render = config['rendering']
    with map_camera(path, job['id'], initializing, execution, directory) as session:
        model, camera, disturbances, decoder, renderer, process = session
        for record_path in remaining:
            if (output/'STOP').exists():
                return
            require_storage(config, output)
            record = json.loads(record_path.read_text())
            with np.load(record_path.parent/record['state_file']) as data:
                states = {key: data[key] for key in data.files}
            observed = np.empty((record['frames'], 1, model.height, model.width), dtype=np.float32)
            clean = np.empty_like(observed) if execution.get('store_clean_depth', False) else None
            metadata = disturbances.reset(0, record['noise_seed'])
            previous = None
            timings = defaultdict(float)
            began = time.monotonic()
            for frame, (stamp, position, rotation) in enumerate(zip(states['time_s'], states['position_world_m'], states['world_from_body'], strict=True)):
                if (output/'STOP').exists():
                    return
                message, actual = renderer.render(position, rotation, timings=timings)
                if previous is not None and abs((actual-previous)-model.sample_period_s) > 2e-9:
                    raise ValueError('Gazebo frame clock no longer matches expert physical time.')
                previous = actual
                decoded = time.perf_counter()
                raw, _ = decoder.decode(message)
                if clean is not None:
                    clean[frame, 0] = raw.numpy()[0]
                distorted = time.perf_counter()
                observed[frame, 0] = disturbances.streams[0].apply(raw.numpy()[0], float(stamp))[0]
                timings['decode'] += distorted-decoded
                timings['noise'] += time.perf_counter()-distorted
                if frame % render['status_interval_frames'] == 0:
                    published = time.perf_counter()
                    save_json(directory/'rendering-status.json', dict(status='rendering', id=record['id'],
                        frame=frame, frames=record['frames'], frames_done=frame+1,
                        elapsed_s=time.monotonic()-began, timings_s=dict(timings),
                        pid=os.getpid(), gazebo_pid=process.pid, unix_s=time.time()))
                    timings['status_write'] += time.perf_counter()-published
            written = time.perf_counter()
            depth_arrays = dict(depth_m=observed)
            if clean is not None:
                depth_arrays['clean_depth_m'] = clean
            atomic_write(record_path.parent/record['depth_file'], lambda stream: np.savez_compressed(stream, **depth_arrays))
            timings['compress_write'] += time.perf_counter()-written
            save_json(record_path.parent/'observations.json', dict(status='complete', frames=record['frames'],
                shape=list(observed.shape), dtype=str(observed.dtype), renderer='Gazebo calibrated optical depth',
                noise=metadata, elapsed_s=time.monotonic()-began, timings_s=dict(timings),
                execution=dict(workers=execution.get('render_workers', render['workers']),
                               real_time_factor=execution.get('real_time_factor')),
                camera=camera, sample_period_s=model.sample_period_s, valid_fraction=float((observed > 0).mean())))
        save_json(directory/'rendering-status.json', dict(status='complete', routes=len(records), unix_s=time.time()))
