"""Run a fixed-axis scene with Gazebo, PX4 SITL and selectable EKF localization."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import signal
import tempfile
import time
import tomllib
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

from tools.simulation.configuration import CONFIG, ROOT, gazebo_settings, read_profile



def read(p):
    return json.loads(p.read_text())


def save(p, value):
    p.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sdf_with_resources(path):
    """Resolve local SDF meshes and textures before copying nodes into the run directory."""
    tree = ET.parse(path)
    for tag in ('uri', 'albedo_map'):
        for element in tree.iter(tag):
            if element.text and '://' not in element.text:
                element.text = str((path.parent / element.text).resolve(strict=True))
    return tree


def scene_obstacles(case):
    """Normalize legacy axis-relative pillars and explicit world-frame solids."""
    from microfly.primitive.linear_maps import append_object

    scene = case['scene']
    if 'geometry' in scene:
        return scene['geometry']
    params = case['map_parameters']
    basis = np.array(params['basis'])
    origin = np.array(params['start_xy_world_m'])
    obstacles = []
    for pole in scene['cylinders']:
        xy = origin + basis @ pole['xy_m']
        append_object(obstacles, dict(kind='pillar', values=[pole['radius_m'], pole['height_m']]), xy, 0.)
    return obstacles


def build_world(folder, case, timing, *, flow_plugin=None):
    from microfly.primitive.gazebo import write_scene_world
    from microfly_archive.artifacts import file_identity
    from tools.primitive_control.forest_approach import extend_textured_floor

    template = CONFIG / 'forest-world.sdf'
    template_world = sdf_with_resources(template).find('world')
    floor = template_world.find("model[@name='obstacle_0']")
    materials = [m.find('.//visual/material') for m in template_world.findall('model')
                 if m.find('.//collision/geometry/cylinder') is not None]
    ground_geometry = read(CONFIG / 'ground.json')
    approach = case['map_parameters'].get('outside_approach')
    if approach is not None:
        extend_textured_floor(floor, ground_geometry, approach['ground_tile_rings'])
    geometry = [ground_geometry, *scene_obstacles(case)]
    sx, sy, sz = case['map_parameters']['size_m']
    scene = dict(schema='collision_scene_v1', scene_id=0, world=template_world.get('name'),
                 geometry=geometry, lower_m=[-sx/2,-sy/2,0], upper_m=[sx/2,sy/2,sz],
                 enforce_bounds=False)
    path = folder / 'world.sdf'
    write_scene_world(template, path, scene['world'], scene, render_enclosure=False)
    tree = ET.parse(path)
    world = tree.find('world')
    if flow_plugin is not None:
        ET.SubElement(world, 'plugin', filename=str(flow_plugin), name='custom::OpticalFlowSystem')
    ground, *models = world.findall('model')
    world.remove(ground)
    world.insert(list(world).index(models[0]) if models else len(world), floor)
    for i, model in enumerate(models):
        model.find('.//visual').append(deepcopy(materials[i % len(materials)]))
    physics = world.find('physics')
    step_limit=min(float(physics.findtext('max_step_size')),timing.maximum_camera_jitter_s)
    step=timing.sample_period_s / math.ceil(timing.sample_period_s/step_limit)
    physics.find('max_step_size').text=repr(step)
    physics.find('real_time_factor').text = '1'
    physics.find('real_time_update_rate').text = str(1 / step)
    tree.write(path, encoding='utf-8')
    scene['world_metadata'] = file_identity(path, record_digest=False)
    return scene


def add_flow_sensors(source, models, world, vehicle_id):
    """Mount the stock sensor models while preserving the vehicle's rigid-body inertia."""
    body = source.find(".//link[@name='base_link']")
    # SDFormat accepts the Gazebo extension "gz:type" without a namespace
    # declaration. Supply that namespace when reading it as standard XML.
    gazebo_namespace = 'http://gazebosim.org/schema'
    ET.register_namespace('gz', gazebo_namespace)
    document = (models / 'optical_flow/model.sdf').read_text().strip()
    if document.startswith('<?xml'):
        document = document.split('?>', 1)[1]
    optical = ET.fromstring(f'<models xmlns:gz="{gazebo_namespace}">{document}</models>')
    flow_camera = optical.find(".//sensor[@name='flow_camera']")
    flow = optical.find(".//sensor[@name='optical_flow']")
    # The PX4 bridge subscribes to the canonical Gazebo sensor topics.
    prefix = f'/world/{world}/model/{vehicle_id}/link'
    mounted = ((flow_camera, 'flow_link/sensor/flow_camera/image'),
               (flow, 'flow_link/sensor/optical_flow/optical_flow'))
    for sensor, suffix in mounted:
        sensor.find('gz_frame_id').text = 'base_link'
        ET.SubElement(sensor, 'topic').text = f'{prefix}/{suffix}'
        body.append(sensor)

    # The native 1.17 bridge reads the rangefinder's mounting orientation from
    # its own link. Preserve both rotations in the upstream model. Transfer
    # inertia at the original COM; the stock rangefinder inertia is isotropic.
    rig = ET.parse(models / 'x500_flow/model.sdf')
    mount = rig.find(".//link[@name='lidar_sensor_link']")
    body_com = body.findtext('inertial/pose').split()[:3]
    mount_pose = mount.find('pose')
    mount_pose.text = ' '.join(body_com + mount_pose.text.split()[3:])
    for tag in ('mass', 'inertia/ixx', 'inertia/iyy', 'inertia/izz'):
        original = body.find(f'inertial/{tag}')
        original.text = repr(float(original.text) - float(mount.findtext(f'inertial/{tag}')))
    model = source.find('model')
    model.append(mount)
    model.append(rig.find(".//joint[@name='lidar_sensor_joint']"))


def assemble_rig(folder, sim, camera, runtime, scene, task, launch, yaw, *, layer_mask=None, vins_sensor=None,
                 downward_flow=False):
    from microfly.primitive.gazebo import camera_world
    from microfly_archive.collection.session import assemble
    source = sdf_with_resources(Path(sim['vehicle_sdf']))
    if downward_flow:
        add_flow_sensors(source, Path(sim['px4_models']), scene['world'], task['task_id'])
    sensor = source.find(".//sensor[@name='D430']")
    with tempfile.TemporaryDirectory() as temp:
        rig = Path(temp) / 'calibrated-camera.sdf'
        camera_world(Path(sim['world_template']), rig, camera, period_s=1/camera['sample_rate_hz'], model='calibration', depth_topic='/microfly_sequence/depth')
        calibrated = ET.parse(rig).find(".//model[@name='calibration']/link/sensor")
        for tag in ('pose', 'camera'):
            sensor.remove(sensor.find(tag))
            sensor.append(calibrated.find(tag))
    prefix = '/microfly_sequence'
    if layer_mask is not None:
        from tools.expert_posttraining.rolling_dagger.shared_world import isolate_vehicle
        isolate_vehicle(source, layer_mask, task['task_id'], vins_sensor)
        prefix = '/' + task['task_id'] + prefix
    vehicle = folder / 'vehicle.sdf'
    source.write(vehicle, encoding='utf-8')
    save(folder/'scene.json',scene)
    save(folder/'tasks.json',[task])
    topics = {n+'_topic': prefix + '/' + n for n in ('depth','camera_info','odometry','acceleration')}
    assemble(SimpleNamespace(tasks=folder/'tasks.json',task_id=task['task_id'], scene=folder/'scene.json',world=folder/'world.sdf',
        experiment=Path(sim['experiment']),settings=Path(runtime['paths']['model_config']),sdf=vehicle,
        resources=list(map(Path,sim['resource_paths'])),sdf_module='sdformat14',body_frame='base_link',sensor='base_link::D430',
        spawn_pose=[*map(float,launch),0.,0.,yaw],truth_plugin=Path(sim['truth_plugin']),output=folder/'session',
        record_source_digests=False,episode_reset_plugin=None,**topics))
    effective = read(folder/'session/vehicle/camera.json')
    for name in ('width','height','fx','fy','cx','cy'):
        np.testing.assert_allclose(effective['camera'][name],camera['camera'][name])
    np.testing.assert_allclose(effective['body_from_optical'],camera['body_from_optical'], atol=1e-7)
    return effective


def main():
    # External-vision ODOMETRY is a MAVLink 2 message; select the wire format before importing pymavlink.
    os.environ['MAVLINK20']='1'
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Policy checkpoint for this episode')
    parser.add_argument('--training-collection', type=Path, required=True, help='Collection configuration paired with the checkpoint')
    parser.add_argument('--control-attitude-config', type=Path,
                        help='TOML file providing the attitude settings used during flight')
    parser.add_argument('--horizontal-only', action='store_true', help='Follow the selected horizontal P/V/A at the mission altitude')
    parser.add_argument('--localization', choices=['external_vision', 'gps', 'gazebo_odometry', 'optical_flow'],
                        default='external_vision', help='PX4 EKF aiding source. Gazebo odometry is an ideal external pose for simulation.')
    parser.add_argument('--no-vins', action='store_true', help='Use native IMU and GPS without external odometry.')
    parser.add_argument('--flow-plugin', type=Path, help='PX4 Gazebo optical flow system plugin for the downward flow camera')
    parser.add_argument('--gps-horizontal-baro', action='store_true',
                        help='Use GPS horizontal position and 3D velocity with the calibrated barometric height reference.')
    parser.add_argument('--cross-track-source', choices=('px4-position', 'integrated-velocity'),
                        help='Compare fixed-axis position projection and timestamped PX4 horizontal velocity integration.')
    parser.add_argument('--vins-runtime-template', type=Path, help='VINS runtime configuration directory for this evaluation')
    parser.add_argument('--vins-image', help='ROS stereo-inertial estimator image for external-vision evaluation')
    parser.add_argument('--record-vins-requests', action='store_true', help='Save the sensor batches delivered to VINS')
    parser.add_argument('--record-policy-depth', action='store_true',
                        help='Save the takeoff camera and every subsequent model exposure with its timestamp')
    parser.add_argument('--evaluation-visibility', type=Path,
                        help='Use an indoor D430 visibility calibration for this evaluation')
    parser.add_argument('--sitl-airframe', type=Path, help='PX4 SITL airframe parameters for this evaluation')
    parser.add_argument('--prediction-delay-ms', type=float, help='Minimum simulated time from prediction request to handoff')
    parser.add_argument('--reverse-risk-selection', action='store_true',
                        help='Choose the other candidate at each evaluation handoff')
    parser.add_argument('--depth-handoff', nargs=4, type=float,
                        metavar=('EXECUTION_S', 'POSITION_WEIGHT', 'DIRECTION_WEIGHT', 'OVERLAP_S'),
                        help='Use current-frame early replacement with the registered handoff settings')
    parser.add_argument('--map-contact', choices=('shadow', 'replace'),
                        help='Audit both candidate clearances, optionally replacing a unique colliding choice.')
    episodes = parser.add_mutually_exclusive_group(required=True)
    episodes.add_argument('--training-episode', type=Path, help='Independent DAgger map, continuous speed and calibrated schedule')
    episodes.add_argument('--evaluation-episode', type=Path, help='Explicit evaluation geometry, speed and schedule')
    parser.add_argument('--sitl-instance', type=int, choices=range(10), help='Instance with its own PX4, external-vision link and VINS container')
    parser.add_argument('--rolling-dagger', action='store_true', help='Queue synchronized expert queries from a continuous SITL flight')
    parser.add_argument('--temporary-px4-log', action='store_true', help='Keep SITL ULog in the temporary PX4 work directory for this run')
    parser.add_argument('--shared-world', type=Path, help='Gazebo forest managed by the multi-aircraft collection coordinator')
    args=parser.parse_args()
    handoff_cost = None
    if args.depth_handoff is not None:
        execution_s, position_weight, direction_weight, overlap_s = args.depth_handoff
        if not math.isfinite(execution_s) or execution_s <= 0:
            parser.error('The nominal execution interval must be positive and finite.')
        if (not args.evaluation_episode or not args.horizontal_only or
                args.reverse_risk_selection or args.map_contact == 'replace'):
            parser.error('Depth-triggered handoff uses a level checkpoint evaluation and fixed request delay.')
        from tools.simulation.handoff_selection import HandoffCost
        handoff_cost = HandoffCost(position_weight, direction_weight, overlap_s)
    if args.gps_horizontal_baro and args.localization != 'gps':
        parser.error('--gps-horizontal-baro requires GPS localization.')
    if (args.localization == 'optical_flow') != (args.flow_plugin is not None):
        parser.error('Optical-flow localization requires its Gazebo system plugin.')
    if args.localization in ('gazebo_odometry', 'optical_flow'):
        args.no_vins = True
    if args.no_vins and (args.localization == 'external_vision' or args.record_vins_requests or args.vins_runtime_template or args.vins_image):
        parser.error('A VINS-free flight requires a native aiding source and does not use VINS recordings or a VINS template.')
    if args.cross_track_source and not args.evaluation_episode:
        parser.error('Cross-track evaluation uses an explicit episode and the checkpoint policy.')
    if args.shared_world and (args.sitl_instance is None or not args.rolling_dagger):
        parser.error('A shared world requires a named SITL instance and a DAgger training episode.')
    if args.prediction_delay_ms is not None and (not math.isfinite(args.prediction_delay_ms) or args.prediction_delay_ms < 0):
        parser.error('The prediction delay must be finite and nonnegative.')
    if args.rolling_dagger and (not args.training_episode or args.localization != 'external_vision'
                                or not args.horizontal_only or args.prediction_delay_ms is None):
        parser.error('Rolling DAgger requires a training map, VINS, horizontal PVA, and a checkpoint with explicit delay.')
    if args.training_episode and not args.rolling_dagger:
        parser.error('Training episodes require --rolling-dagger.')
    if args.reverse_risk_selection and not args.evaluation_episode:
        parser.error('Inverse-risk selection requires an explicit evaluation episode.')
    if args.evaluation_visibility and not args.evaluation_episode:
        parser.error('Alternative sensor visibility requires an evaluation episode.')
    if args.map_contact and (not args.evaluation_episode or not args.horizontal_only or
                             args.reverse_risk_selection):
        parser.error('Map comparison uses a horizontal evaluation episode and the checkpoint policy.')
    folder=args.folder.resolve();folder.mkdir(parents=True,exist_ok=False)
    from tools.expert_posttraining.configuration import load
    sim = gazebo_settings()
    template = read(CONFIG / 'flight.json')
    defaults = read_profile()['simulation']
    airframe = args.sitl_airframe or ROOT / defaults['airframe']
    sim['airframe'] = str(airframe.resolve(strict=True))
    if not args.no_vins:
        camera_config = args.vins_runtime_template or ROOT / defaults['odometry_template']
        template['vins']['runtime_template'] = str(camera_config.resolve(strict=True))
    template['vins']['image'] = args.vins_image or defaults['odometry_image']
    template['vins']['record_sensor_requests'] = args.record_vins_requests
    checkpoint = args.checkpoint.resolve(strict=True)
    training_collection = args.training_collection.resolve(strict=True)
    source, data, runtime, *_=load(training_collection)
    attitude = data['attitude']
    if args.control_attitude_config is not None:
        attitude = tomllib.loads(args.control_attitude_config.read_text())['attitude']
    from tools.expert_posttraining.rendering import camera_observations
    from microfly_archive.collection.batch_runtime import Processes
    from microfly_archive.collection.persistent_simulation import PersistentSimulation
    from microfly_archive.training.experiment import TrajectoryExperimentConfig
    from tools.simulation.px4_runtime import prepare_runtime
    from tools.primitive_control.vins_model_runtime import GnssModelRuntime,NativeModelRuntime,VinsModelRuntime,VinsPX4Control
    from tools.simulation.flight import Policy, execute
    sensor_data = data
    if args.evaluation_visibility:
        sensor_data = dict(data, rendering={**data['rendering'],
                           'indoor_visibility': str(args.evaluation_visibility.resolve(strict=True))})
    cfg,camera,noise,decoder=camera_observations(source,sensor_data,runtime)
    episode = args.training_episode or args.evaluation_episode
    entry = read(episode)
    if entry['split'] != ('dagger_train' if args.training_episode else 'evaluation'):
        raise ValueError('The episode split does not match the requested rollout.')
    speed, frequency, seed = entry['speed_mps'], entry['frequency_hz'], entry['noise_seed']
    if handoff_cost is not None:
        frequency = 1. / execution_s
    case=entry['case'];params=case['map_parameters']
    direction=np.r_[np.asarray(params['basis'])[:,0],0.]; yaw=math.atan2(direction[1],direction[0]); radius=params['body_radius_m']
    origin=np.r_[params['start_xy_world_m'],case['start'][2]];goal=np.r_[params['finish_xy_world_m'],origin[2]]
    noise.settings=dict(noise.settings,clean_probability=0.); noise_meta=noise.reset(0,seed)
    inputs=(noise.streams[0],decoder,data,checkpoint,origin,direction,speed)
    map_contact = None
    if args.map_contact:
        from tools.simulation.map_contact_selection import MapContactSelection
        map_contact = MapContactSelection(scene_obstacles(case), radius, origin[2], args.map_contact)
    policy=Policy(cfg,*inputs,reverse_risk=args.reverse_risk_selection,map_contact=map_contact,
                  height_world_m=float(origin[2]) if args.horizontal_only else None)
    ramp=policy.horizon; warmup=data['dataset']['history_s'];launch=origin-direction*speed*(ramp/2+warmup);launch[2]=radius
    physics=TrajectoryExperimentConfig.load(Path(sim['experiment']))
    flow_plugin = args.flow_plugin.resolve(strict=True) if args.flow_plugin else None
    scene=build_world(folder,case,physics.timing,flow_plugin=flow_plugin)
    shared_slot = args.sitl_instance if args.shared_world else None
    fleet = read(args.shared_world/'fleet.json') if args.shared_world else None
    layer_mask = fleet['layers'][str(shared_slot)] if fleet else None
    vehicle_id = 'microfly_sequence_vehicle' if shared_slot is None else f'microfly_sequence_vehicle_{shared_slot}'
    task=dict(task_id=vehicle_id,scene_id=0,start_world_enu_m=launch.tolist(),goal_world_enu_m=goal.tolist(),desired_speed_mps=speed,dynamics=dict(mass_scale=1.,thrust_coefficient_scale=1.,motor_time_constant_scale=1.))
    native_camera=assemble_rig(folder,sim,camera,runtime,scene,task,launch,yaw,layer_mask=layer_mask,
                               vins_sensor=template['vins']['plan']['sensor'],downward_flow=flow_plugin is not None)
    gps = args.localization == 'gps'
    if gps:
        from tools.primitive_control.px4_geodetic_alignment import WorldGeoreference
        WorldGeoreference.from_sdf(folder/'world.sdf')
    romfs=prepare_runtime({**sim,'odometry_tracking':None,'tracking':template['px4_tracking'],
                           'localization_source':args.localization,'gps_horizontal_baro':args.gps_horizontal_baro,
                           'publish_gazebo_odometry':False},folder)
    instance=template['px4_instance'] if args.sitl_instance is None else args.sitl_instance
    if instance != template['px4_instance']:
        odometry=template['vins']['plan']['visual_odometry']
        endpoint, base_port=odometry['endpoint'].rsplit(':',1)
        port=int(base_port)+instance-template['px4_instance']
        odometry['endpoint']=f'{endpoint}:{port}'
        odometry['timesync_request']['target_system']=instance+1
        template['vins']['instance_id']=instance
        template['vins']['plan']['px4_instance']=instance
        startup=romfs/'etc/init.d-posix/px4-rc.mavlink'
        command='mavlink start -x -u $udp_gcs_port_local '
        source=startup.read_text()
        if source.count(command)!=1:
            raise ValueError('Expected one GCS link in the PX4 SITL startup script')
        startup.write_text(source.replace(command,command+f'-o {port} '))
    period=physics.timing.sample_period_s
    partition = fleet['partition'] if fleet else f'microfly_epoch20_{os.getpid()}'
    environment={'GZ_PARTITION':partition,'PATH':str(Path(sim['px4_binary']).parent)+os.pathsep+os.environ['PATH']}; os.environ.update(environment)
    delay_ms = defaults['prediction_delay_ms'] if args.prediction_delay_ms is None else args.prediction_delay_ms
    options = dict(
        map_number=entry['number'], map=params, noise=noise_meta, reference=None, speed_mps=speed,
        axis=direction.tolist(), origin=origin.tolist(), goal=goal.tolist(), launch=launch.tolist(),
        hz=frequency, delay_s=delay_ms / 1000, delay_origin='request', visual_s=cfg.sample_period_s,
        horizon_s=policy.horizon, control_period_s=period, runup_s=ramp, cruise_warmup_s=warmup,
        real_time_factor=1., checkpoint=str(checkpoint), training_collection=str(training_collection),
        vins_image=template['vins']['image'], camera=native_camera['camera'],
        time_limit_s=2*np.linalg.norm(goal-origin)/speed+2*policy.horizon,
    )
    options['cruise_altitude_reference_m']=float(origin[2]) if args.horizontal_only else None
    options['localization_source'] = args.localization
    options['vins_enabled'] = not args.no_vins
    options['gps_horizontal_baro'] = args.gps_horizontal_baro
    if args.no_vins:
        options.pop('vins_image')
    else:
        options['vins_runtime_template'] = template['vins']['runtime_template']
    if args.cross_track_source:
        options['cross_track_source'] = args.cross_track_source
    options['sitl_airframe'] = sim['airframe']
    ned_aligned = gps or args.localization == 'gazebo_odometry'
    options['local_frame'] = ('geographic_ned_launch_origin' if ned_aligned else
                              'heading_aligned_at_launch' if args.no_vins else 'vision_heading_aligned_at_launch')
    if flow_plugin:
        options['flow_plugin'] = str(flow_plugin)
    options['selection'] = 'inverse_predicted_collision_risk' if args.reverse_risk_selection else policy.selection_policy
    if args.map_contact:
        options['map_contact'] = args.map_contact
        if args.map_contact == 'replace':
            options['selection'] = 'map_replace_only_unique_collision'
    options['control_attitude'] = attitude
    depth_handoff = None
    if handoff_cost is not None:
        from dataclasses import asdict
        from tools.simulation.depth_handoff import DepthHandoff
        if policy.selection_policy != 'maximum_relative_preference' or execution_s + cfg.sample_period_s + delay_ms/1000 >= policy.horizon:
            parser.error('Use a visual-preference model with enough horizon for a fresh exposure at the nominal handoff.')
        settings = dict(body_radius_m=radius, margin_m=data['dataset']['minimum_body_clearance_m'],
                        command_period_s=period, execution_s=execution_s)
        depth_handoff = DepthHandoff(native_camera, decoder.rows, decoder.columns, norm_eps=cfg.norm_eps,
                                     cost=handoff_cost, **settings)
        options['depth_early_handoff'] = settings
        options['handoff_cost'] = asdict(handoff_cost)
        options['selection'] = 'visual_preference_with_handoff_cost_on_early_replacement_only'
    if episode:
        options.update(record_training_inputs=bool(args.training_episode and not args.rolling_dagger),episode=str(episode.resolve()),
                       split=entry['split'],noise_seed=seed,cadence_anchor_mps=entry['cadence_anchor_mps'])
    if args.rolling_dagger:
        options['dagger'] = entry['dagger']
        template['vins']['image_transport'] = entry['dagger'].get('vins_image_transport', 'json')
    if args.shared_world:
        options['shared_world'] = dict(directory=str(args.shared_world), partition=partition, instance=instance, layer_mask=layer_mask,
                                       model=vehicle_id, sensor=template['vins']['plan']['sensor'])
    if args.evaluation_visibility:
        options['evaluation_visibility'] = str(args.evaluation_visibility.resolve())
    if args.record_policy_depth:
        options['record_policy_depth'] = True
    options['checkpoint_epoch'] = policy.checkpoint_epoch
    stop_timeout = sim.get('process_stop_timeout_s', sim['sensor_timeout_s'])
    if not math.isfinite(stop_timeout) or stop_timeout <= 0:
        raise ValueError('Simulator process shutdown timeout must be finite and positive.')
    options['process_stop_timeout_s'] = stop_timeout
    save(folder/'conditions.json',options)
    with tempfile.TemporaryDirectory(prefix='microfly-fixed-axis-sitl-') as tmp:
        if not args.temporary_px4_log:
            log_root = folder / 'px4-flight-logs'
            log_root.mkdir()
            (Path(tmp) / 'log').symlink_to(log_root, target_is_directory=True)
        engine=dict(output=str(folder),simulation=dict(world_name=scene['world'],headless_rendering=True,px4_instance=instance),resources=sim['resource_paths'],gazebo_command=[sim['gazebo']],px4_autostart=4002,px4_binary=sim['px4_binary'],px4_romfs=str(romfs/'etc'),px4_work_directory=tmp, endpoint=f'udpin:127.0.0.1:{14540+instance}',transport_module='gz.transport13',messages_module='gz.msgs10',body_frame='base_link',source_system=sim['source_system'],target_system=instance+1,heartbeat_period_s=sim['heartbeat_period_s'],timeout_s=sim['sensor_timeout_s'],startup_timeout_s=sim['startup_timeout_s'],environment=environment)
        # A depth-triggered decision uses the same exposure-time state and sensor noise with or without a recording.
        exposure_aligned = args.record_policy_depth or depth_handoff is not None
        if exposure_aligned or args.rolling_dagger:
            engine['sensor_buffer_s'] = max(data['dataset']['history_s'], cfg.sample_period_s)
        if exposure_aligned and not args.rolling_dagger:
            # PX4FlightLink and VINS own the motion streams. The sensor buffer supplies depth.
            engine['sensor_subscriptions'] = ('depth', 'camera_info')
        processes = Processes(environment=environment, poll_s=period, stop_timeout_s=stop_timeout)
        vins = simulation = velocity_integral = None
        def phase(name): print(name,flush=True)
        try:
            gazebo = None
            if args.shared_world:
                from tools.expert_posttraining.rolling_dagger.shared_world import WorldConnection
                gazebo = WorldConnection(args.shared_world, instance, sim['startup_timeout_s'], period)
            phase('Launching Gazebo and PX4'); simulation=PersistentSimulation(engine,physics,processes,folder/'session',scene,task,on_phase=phase,gazebo=gazebo)
            deadline=time.monotonic()+sim['startup_timeout_s']
            while '/world/'+scene['world']+'/control' not in simulation.live.node.service_list():
                simulation.check_processes()
                if time.monotonic()>deadline:raise TimeoutError('Gazebo world service')
                time.sleep(period)
            simulation.begin(scene,task,folder,yaw,radius)
            exposure_telemetry=None
            if exposure_aligned:
                from tools.simulation.exposure_telemetry import ExposureTelemetry
                exposure_telemetry=ExposureTelemetry(simulation.link,engine['sensor_buffer_s']+template['maximum_observation_lag_s'])
            runtime_type = VinsModelRuntime
            if args.no_vins:
                template['vins']['native_source'] = args.localization
                runtime_type = GnssModelRuntime if gps else NativeModelRuntime
            phase(f'Starting native {args.localization} and IMU' if args.no_vins else 'Starting real stereo VINS and PX4 time synchronization')
            vins=runtime_type(template['vins'],simulation,sim,physics,folder)
            vins.start()
            save(folder/(f'{args.localization}-preflight.json' if args.no_vins else 'vins-preflight.json'),vins.diagnostics)
            if args.cross_track_source:
                from tools.simulation.exposure_telemetry import HorizontalVelocityIntegral
                velocity_integral=HorizontalVelocityIntegral(simulation.link)
            hover=dict(template['vins']['plan']['hover']);hover.pop('flight',None); hover['height_above_launch_m']=origin[2]-radius
            if exposure_aligned:
                from tools.simulation.takeoff_depth import TakeoffDepth
                depth_folder = folder if args.record_policy_depth else None
                with TakeoffDepth(depth_folder, simulation.live, policy, cfg.sample_period_s,
                                  vins.clock.now_ns()) as recording:
                    takeoff = vins.takeoff(hover)
                options['last_takeoff_depth_ns'] = recording.last_stamp_ns
            else:
                takeoff=vins.takeoff(hover)
            if gps and not args.no_vins:
                takeoff['localization'] = 'Gazebo GNSS through PX4 EKF; external vision is only logged'
            save(folder/'takeoff.json',{k:v for k,v in takeoff.items() if k not in ('samples','hover_samples','takeoff_samples')})
            control=VinsPX4Control(simulation.link,vins.background,launch_world=launch,launch_local=takeoff['local_launch_ned_m'],launch_yaw_world=yaw,launch_yaw_px4=takeoff['yaw_ned_rad'],gravity_mps2=policy.gravity,maximum_lag_s=template['maximum_observation_lag_s'],georeferenced_ned=ned_aligned,exposure_telemetry=exposure_telemetry)
            integrated_cross = None
            if velocity_integral is not None:
                left_world = np.array([-direction[1], direction[0], 0.])
                left_ne = (control.local_from_world @ left_world)[:2]
                integrated_cross = velocity_integral.lateral_from_launch(takeoff['local_launch_time_boot_ms'], left_ne)
            simulation.live.check_camera(native_camera)
            phase('Starting moving warmup and closed-loop flight');execute(folder,policy,simulation,vins,control,options,scene,sim,instance,attitude,integrated_cross=integrated_cross,depth_handoff=depth_handoff)
        finally:
            with ExitStack() as cleanup:
                if args.rolling_dagger:
                    # An overlapping supervisor stop must allow all owned subprocesses to exit.
                    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
                    cleanup.callback(signal.signal, signal.SIGINT, previous)
                if simulation is not None:
                    cleanup.callback(simulation.close)
                if vins is not None:
                    cleanup.callback(vins.close)
                if velocity_integral is not None:
                    cleanup.callback(velocity_integral.close)


if __name__=='__main__':main()
