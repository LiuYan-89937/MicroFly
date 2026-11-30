"""Bounded local-scene collection; physical histories and route visits, no training."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import time
import numpy as np
import psutil
import torch
from microfly.artifacts import save_json
from microfly.geometry import AnalyticDistanceField
from microfly.primitive.linear_maps import append_object
from microfly.planner.route import evaluate_route
from tools.expert_posttraining.configuration import load, require_storage
from tools.expert_posttraining.planning import quality_data, prepend_history
from tools.expert_posttraining.route_pool import plan_pool
from tools.expert_behavior_pilot.labels import measure_pool
from tools.expert_behavior_pilot.states import minimum_clearance
from tools.multimodal_navigation.attitude import trajectory_attitude
from .geometry import segment_intersects, footprint_radius, footprint_clearance
from tools.expert_posttraining.clearance import endpoint_center_bounds, sampling_body_clearance
from .observation import solve_observation
from .crossing import crossing_endpoints
from .planar_modules import indoor_bounds, planar_centers, planar_proposals


class SceneSamplingExhausted(RuntimeError):
    """A sampled map could not satisfy the configured placements or task distribution."""


class ScenePlacementExhausted(SceneSamplingExhausted):
    """A sampled layout could not satisfy the configured spacing budget."""


def create_scene(config, index):
    c=config['local_collection'];rng=np.random.default_rng([c['seed'],index]);geometry=[]
    count=int(rng.integers(c['obstacle_count'][0],c['obstacle_count'][1]+1))
    modules=config.get('scene_modules')
    kinds=[('pillar','block','wall')[(index+obstacle)%3] for obstacle in range(count)]
    planar = bool(modules and modules.get('layout') == 'planar')
    if planar:
        centers = planar_centers(modules, config['pilot']['state_trials'], rng)
        if centers is None:
            raise ScenePlacementExhausted(f"Planar module placement exhausted: seed={c['seed']}, index={index}")
        rng.shuffle(kinds)
    elif modules:
        centers=np.column_stack((
            (np.arange(modules['count'])-(modules['count']-1)/2)*modules['center_spacing_m'],
            rng.uniform(-modules['lateral_jitter_m'],modules['lateral_jitter_m'],modules['count'])))
    else:
        centers=np.zeros((1,2))
    for obstacle,kind in enumerate(kinds):
        if kind=='pillar':
            radius=rng.uniform(*c['cylinder_diameter_m'])/2;item=dict(kind='pillar',values=[radius,c['obstacle_height_m']])
        else:
            dims=(rng.uniform(*c['box_side_m'],size=2) if kind=='block' else np.array([rng.uniform(*c['wall_length_m']),rng.uniform(*c['wall_thickness_m'])]))
            radius=np.linalg.norm(dims)/2;item=dict(kind='block',values=[*dims,c['obstacle_height_m']])
        for _ in range(config['pilot']['state_trials']):
            extent=modules['half_extent_m'] if modules else c['layout_half_extent_m']
            xy=centers[obstacle%len(centers)]+rng.uniform(-extent,extent,size=2)
            candidate=[];append_object(candidate,item,xy,rng.uniform(-np.pi,np.pi))
            if all(footprint_clearance(candidate[0],g)>=c['minimum_surface_gap_m'] for g in geometry):break
        else:
            raise ScenePlacementExhausted(
                f"Scene spacing budget exhausted: seed={c['seed']}, index={index}, "
                f"placed={len(geometry)}/{count}, trials={config['pilot']['state_trials']}, "
                f"minimum_surface_gap_m={c['minimum_surface_gap_m']}")
        if modules:candidate[0]['module_index']=obstacle%len(centers)
        if planar:candidate[0]['source_kind']=kind
        geometry.extend(candidate)
    extent=c['world_half_extent_m']
    scene = dict(schema='collision_scene_v1', scene_id=f'local-{index:03d}', family='local',
                 lower_m=[-extent, -extent, 0.], upper_m=[extent, extent, c['obstacle_height_m']],
                 geometry=geometry, sampling=dict(spacing='exact upright circle/rectangle surface distance',
                     obstacle_count=count, module_centers_m=centers.tolist() if modules else None))
    if modules and 'room_padding_m' in modules:
        scene.update(indoor_bounds(scene, config, rng))
    return scene


def original_proposals(config, scene, speed, avoid, radius, rng):
    c=config['local_collection'];p=config['pilot'];height=c['height_m']
    centers=np.array([np.array(g['pose'])[:2,3] for g in scene['geometry']])
    center=centers.mean(axis=0) if len(centers) else np.zeros(2)
    reach=max((np.linalg.norm(x-center)+footprint_radius(g) for x,g in zip(centers,scene['geometry'])), default=0.)
    if c.get('goal_sampling')=='module_free_space' and len(centers):
        module=int(rng.integers(config['scene_modules']['count']))
        center=np.array(scene['sampling']['module_centers_m'][module])
        reach=max(np.linalg.norm(x-center)+footprint_radius(g) for x,g in zip(centers,scene['geometry']) if g['module_index']==module)
    distance=reach+p['minimum_endpoint_clearance_m']+max(speed*p['reaction_time_s'],speed**2/(2*p['braking_acceleration_mps2']))
    for _ in range(p['state_trials']):
        angle=rng.uniform(-np.pi,np.pi);f=np.array([np.cos(angle),np.sin(angle)])
        end_angle=angle+rng.uniform(-c['endpoint_heading_offset_deg'],c['endpoint_heading_offset_deg'])*np.pi/180
        start=np.r_[center-f*distance,height];goal=np.r_[center+np.array([np.cos(end_angle),np.sin(end_angle)])*(distance+p['minimum_after_obstacle_m']),height]
        goal_sampling=c.get('goal_sampling','opposite_side')
        metadata = None
        if goal_sampling == 'obstacle_group_crossing':
            proposed = crossing_endpoints(scene, config['crossing'], p, height, speed, rng)
            if proposed is None:continue
            start, goal, metadata = proposed
            f=(goal-start)[:2]/np.linalg.norm((goal-start)[:2])
        elif goal_sampling in ('scene_free_space','module_free_space'):
            extent=(config['scene_modules']['half_extent_m'] if goal_sampling=='module_free_space' else c['layout_half_extent_m'])*c['goal_layout_scale']
            goal=np.r_[center+rng.uniform(-extent,extent,size=2),height]
        elif goal_sampling!='opposite_side':
            raise ValueError(f'Unknown goal sampling policy: {goal_sampling}')
        if not avoid:
            offset=np.r_[-f[1],f[0],0.]*(reach+radius+config['dataset']['minimum_body_clearance_m']);start+=offset;goal+=offset
            if metadata is not None:metadata=dict(policy='offset_straight', source_policy=metadata['policy'])
        yield start,goal,metadata


def sample_task(config, scene, field, speed, avoid, radius, rng, minimum_clearance_m=None, *, request=None,
                prepare_start=None):
    c=config['local_collection']
    samples=config['dataset']['trajectory_sample_count']
    clearance = config['dataset']['minimum_body_clearance_m'] if minimum_clearance_m is None else minimum_clearance_m
    center_bounds = None
    if c.get('goal_sampling') == 'planar_passage':
        center_bounds = endpoint_center_bounds(scene, config, radius + clearance)
        proposals = planar_proposals(config, scene, speed, avoid, radius+clearance, rng, request)
    else:
        if request is not None:
            raise ValueError('Explicit planar roots require planar_passage sampling')
        proposals = original_proposals(config, scene, speed, avoid, radius, rng)
    for start,goal,metadata in proposals:
        direction=(goal-start)/np.linalg.norm(goal-start)
        line=start+np.linspace(0,1,samples)[:,None]*(goal-start)
        intersects=segment_intersects(scene,start,goal)
        if intersects!=avoid:continue
        velocity_angle=np.arctan2(direction[1],direction[0])
        if rng.random()<c['lateral_probability']:velocity_angle+=rng.uniform(-c['lateral_heading_deg'],c['lateral_heading_deg'])*np.pi/180
        velocity=speed*rng.uniform(*c['initial_speed_fraction'])*np.array([np.cos(velocity_angle),np.sin(velocity_angle),0.])
        past=start+np.linspace(-c['history_s'],0,samples)[:,None]*velocity
        if minimum_clearance(field,np.vstack([past,goal]),radius)<clearance:continue
        if center_bounds is not None:
            endpoints = np.stack((start, goal))
            if np.any(endpoints < center_bounds[0]) or np.any(endpoints > center_bounds[1]):
                continue
        if not avoid and minimum_clearance(field,line,radius)<clearance:continue
        task = dict(start=start.tolist(), goal=goal.tolist(), velocity=velocity.tolist(), acceleration=[0.,0.,0.],
                    direction=direction.tolist(), speed=float(speed), horizon_s=config['dataset']['horizon_s'],
                    sampling=metadata)
        if prepare_start is None or prepare_start(task):
            return task
    return None


def collect_task(config_path, index):
    path,config,runtime,output,*_=load(config_path)
    from tools.teacher_training.reconstruction import ReconstructionQuality
    torch.set_num_threads(1);c=config['local_collection'];rng=np.random.default_rng([c['seed'],index]);scene_index=index//c['tasks_per_scene']
    source=output/'maps'/f'local-{scene_index:03d}'/'scene.json';scene=json.loads(source.read_text());field=AnalyticDistanceField(scene['geometry'],scene['lower_m'],scene['upper_m'],enforce_bounds=True)
    quality=ReconstructionQuality({'sequence_config':(path.parent/config['dataset']['sequence']).resolve()},runtime,2)
    avoid=index<round(c['tasks']*c['avoid_fraction']);speed=float(rng.uniform(*config['quota']['speed_bands_mps'][0]));folder=output/'tasks'/f'{index:04d}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'report.json').exists():
        saved=json.loads((folder/'report.json').read_text())
        if saved['status']=='complete':return saved
    report=dict(id=index,scene=scene_index,category='avoid' if avoid else 'straight',speed_mps=speed,status='planning',observations=[],attempts=[]);started=time.monotonic()
    for attempt in range(c['max_attempts']):
        if (output/'STOP').exists():report['status']='paused';break
        task=sample_task(config,scene,field,speed,avoid,quality.radius,rng,sampling_body_clearance(path,config,quality.radius))
        if task is None:report['attempts'].append(dict(attempt=attempt,status='state_unavailable'));continue
        run=folder/f'attempt-{attempt:02d}';run.mkdir(exist_ok=True)
        if not (run/'scene.json').exists():(run/'scene.json').symlink_to(source)
        data=quality_data({'id':scene['scene_id']},run,1,config['dataset']['trajectory_sample_count'])
        candidates,attempts=plan_pool(path,config,source,task,run,scene_index,index*c['max_attempts']+attempt,['grid_shortest']+['rrt']*config['pilot']['rrt_attempts'],config['pilot']['sample_period_s'],quality.envelope.dynamics['speed_limit_mps'])
        selected,measured=measure_pool(candidates,task,quality,data,config)
        # Retain every physically usable, non-backtracking route; no geometric prefix dedup.
        selected=[i for i,m in enumerate(measured) if not set(m['rejection_reasons'])-{'duplicate_geometry'}]
        save_json(run/'pool.json',dict(task=task,candidates=candidates,measurements=measured,selected=selected,attempts=attempts));report['attempts'].append(dict(attempt=attempt,routes=len(selected)))
        if not selected:continue
        report['task']=task;report['route_file']=str(run/'pool.json');visual_period=1/c['visual_hz']
        # A reference visits states; every visited state gets a fresh multi-solution query.
        for branch,i in enumerate(selected[:c['reference_routes_per_task']]):
            route=candidates[i];history=prepend_history(route,c['history_s']);route_dir=run/f'branch-{branch:02d}';route_dir.mkdir(exist_ok=True);save_json(route_dir/'history-route.json',history)
            times=np.arange(0,history['duration_s'],visual_period);states=evaluate_route(history['coefficients'],history['durations_s'],times)
            rotations,_,_=trajectory_attitude(states,times,task['goal'],config['attitude'],quality.envelope.dynamics['gravity_mps2'],1e-8)
            np.savez_compressed(route_dir/'visual-states.npz',time_s=times,position_world_m=states['position'],world_from_body=rotations)
            earliest=c['history_s'];latest=history['duration_s']-config['dataset']['duration_range_s'][0]
            frames=np.unique(np.rint(np.arange(earliest,latest,c['visit_period_s'])/visual_period).astype(int))
            eligible_count=len(frames)
            limit=c.get('preview_states_per_route')
            if limit and len(frames)>limit:
                frames=frames[np.rint(np.linspace(0,len(frames)-1,limit)).astype(int)]
            save_json(route_dir/'visits.json',dict(eligible_count=eligible_count,selected_frames=frames.tolist(),preview_states_per_route=limit))
            for visit,frame in enumerate(frames):
                if (output/'STOP').exists():
                    report['status']='paused';save_json(folder/'report.json',report);return report
                begin=float(times[frame]);available=history['duration_s']-begin
                if available<config['dataset']['duration_range_s'][0]:continue
                duration=float(rng.uniform(config['dataset']['duration_range_s'][0],min(available,config['dataset']['duration_range_s'][1])))
                current=dict(task,start=states['position'][frame].tolist(),velocity=states['velocity'][frame].tolist(),acceleration=states['acceleration'][frame].tolist(),horizon_s=duration)
                delta=np.array(task['goal'])-states['position'][frame];current['direction']=(delta/np.linalg.norm(delta)).tolist()
                observation=route_dir/f'frame-{frame:05d}';observation.mkdir(exist_ok=True)
                _,labels,_=solve_observation(path,config,source,scene,current,observation,quality,
                    (index*c['max_attempts']+attempt)*len(times)+int(frame),scene_index)
                if not labels:continue
                record=dict(id=str(observation.relative_to(output)),kind=report['category'],directory=str(observation),scene_file=str(source),task=current,history_route_file=str(route_dir/'history-route.json'),visual_states_file=str(route_dir/'visual-states.npz'),frame_index=int(frame),history_start_frame=int(frame-round(c['history_s']/visual_period)),observation_time_s=begin,label_count=len(labels),branch=branch,task_id=index,sample_period_s=visual_period,noise_seed=int(rng.integers(0,2**31-1)),label_source='fresh_planning_same_state_and_history')
                save_json(observation/'record.json',record);report['observations'].append(record)
                save_json(folder/'report.json',dict(report,elapsed_s=time.monotonic()-started))
                print(json.dumps(dict(task=index,visit=visit,labels=len(labels))),flush=True)
        if report['observations']:report['status']='complete';break
    if report['status']=='planning':report['status']='no_valid_labels'
    report['elapsed_s']=time.monotonic()-started;save_json(folder/'report.json',report);return report


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);args=ap.parse_args();path,config,_,out,*_=load(args.config);c=config['local_collection'];require_storage(config,out);out.mkdir(exist_ok=True)
    save_json(out/'configuration.json',config)
    for index in range((c['tasks']+c['tasks_per_scene']-1)//c['tasks_per_scene']):
        dest=out/'maps'/f'local-{index:03d}';dest.mkdir(parents=True,exist_ok=True)
        if not (dest/'scene.json').exists():save_json(dest/'scene.json',create_scene(config,index))
    summary=dict(status='collecting',training_started=False,target_tasks=c['tasks'],label_contract='fresh multi-solution planning at every visited state',tasks=[],observations=[],benchmarks=[])
    chunks=np.array_split(np.arange(c['tasks']),len(c['worker_stages']))
    for workers,ids in zip(c['worker_stages'],chunks):
        started=time.monotonic();samples=[];completed=[]
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            pending={pool.submit(collect_task,path,int(i)):int(i) for i in ids}
            while pending:
                for f in list(pending):
                    if f.done():
                        task=f.result();completed.append(task);summary['tasks'].append({k:v for k,v in task.items() if k!='observations'});summary['observations'].extend(task['observations']);pending.pop(f);save_json(out/'report.json',summary);print(json.dumps(dict(task=task['id'],status=task['status'],observations=len(task['observations']),workers=workers)),flush=True)
                samples.append(dict(cpu_percent=psutil.cpu_percent(interval=None),memory_used_gib=psutil.virtual_memory().used/2**30,memory_available_gib=psutil.virtual_memory().available/2**30));time.sleep(c['monitor_period_s'])
        elapsed=time.monotonic()-started;summary['benchmarks'].append(dict(workers=workers,tasks=len(ids),elapsed_s=elapsed,observations=sum(len(t['observations']) for t in completed),cpu_peak_percent=max(s['cpu_percent'] for s in samples),cpu_mean_percent=float(np.mean([s['cpu_percent'] for s in samples])),available_memory_min_gib=min(s['memory_available_gib'] for s in samples)));save_json(out/'report.json',summary)
    summary['status']='complete';save_json(out/'report.json',summary)

if __name__=='__main__':main()
