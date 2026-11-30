"""Keep sensing, inference and the MAVLink setpoint stream on independent clocks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from pymavlink import mavutil
from scipy.spatial import cKDTree
from microfly_archive.collection.primitives import Primitive
from tools.simulation.guidance import ExposureSchedule, RollingGuidance, next_tick
from tools.primitive_control.vins_model_runtime import StateTimeMismatch
from tools.primitive_control.forest_approach import ForestBoundary


def write_row(f, obj):
    f.write(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')


def clock(vins):
    return vins.clock.now_ns()*1e-9


def fresh_depth(live, previous):
    # Read native exposure timestamps. Ground truth is independent of sensor availability.
    with live.condition:
        data=live.buffers['depth']
        if not data:return None
        latest=next(reversed(data))
        if latest<=previous:return None
        message=data[latest];data.clear()
        for key in ('odometry','acceleration'):
            history=live.buffers[key]
            if len(history)>2:
                last=next(reversed(history));value=history[last];history.clear();history[last]=value
    return latest,message


class ObstacleClearance:
    """Exact nearest-solid clearance at a sampled vehicle position."""

    def __init__(self, shapes, radius):
        self.primitives = [Primitive(str(i), shape['kind'], tuple(shape['dimensions']), np.asarray(shape['pose']))
                           for i, shape in enumerate(shapes)]
        self.radius = radius
        self.centers = np.array([solid.pose[:3, 3] for solid in self.primitives]).reshape(-1, 3)
        self.index = cKDTree(self.centers)
        self.largest_extent = max((np.linalg.norm(solid.bounding_corners() - solid.pose[:3, 3], axis=1).max()
                                   for solid in self.primitives), default=0.)

    def nearest(self, point):
        if not self.primitives:
            return None, None
        _, first = self.index.query(point)
        nearest = int(first)
        distance = float(self.primitives[nearest].distance(point))
        # A circumscribing sphere bounds each solid's signed distance from below.
        # Only centers within this radius can improve the current exact value.
        search_radius = np.nextafter(distance + self.largest_extent, np.inf)
        for item in self.index.query_ball_point(point, search_radius):
            if item == first:
                continue
            value = float(self.primitives[item].distance(point))
            if (value, item) < (distance, nearest):
                distance, nearest = value, item
        return nearest, distance - self.radius


def fly(folder,policy,sim,vins,control,config,scene,rig,instance,attitude,*,integrated_cross=None,depth_handoff=None):
    capture = None
    if 'dagger' in config:
        from tools.expert_posttraining.rolling_dagger.capture import Capture
        capture = Capture(folder, config, scene, policy)
    direction=np.array(config['axis']);basis=np.array(config['map']['basis']);origin=np.array(config['origin']);endpoint=np.array(config['goal']);start=np.array(config['launch']);start[2]=origin[2]
    left=np.array([-direction[1],direction[0]])
    radius=config['map']['body_radius_m']
    boundary = ForestBoundary(config['map'])
    # The world has a dedicated floor at geometry[0], checked separately below.
    shapes=scene['geometry'][1:]
    obstacle_types=[shape.get('source_kind', shape['kind']) for shape in shapes]
    only_pillars=all(shape['kind']=='cylinder' for shape in shapes)
    clearance=ObstacleClearance(shapes,radius)
    headway=float(np.linalg.norm(endpoint-origin)); speed=config['speed_mps'];dt=config['control_period_s'];visual_dt=config['visual_s'];plan_dt=1/config['hz'];delay=config['delay_s'];sim_step=sim.session['physics_step_s'];ramp=config['runup_s'];warm=config['cruise_warmup_s']
    t0=clock(vins);virtual_start=t0+ramp+warm;time0=time.monotonic(); v0=clock(vins); last_wall_clock=time.monotonic();next_command=t0
    schedule=ExposureSchedule(virtual_start,visual_dt,plan_dt,sim_step/2)
    guidance=RollingGuidance(start,direction,speed,ramp,t0,attitude,config.get('cruise_altitude_reference_m'),delay)
    frame_id=0;last_exposure=config.get('last_takeoff_depth_ns',-1);pending=None;reference_id=0;plan_count=0;accepted=0;skipped=0;previous_truth=None;previous_cmd=None;status='running';details={};last_report=-10;listeners=[]
    last_activation = None
    def read_flags(logname):
        file=stack.enter_context((folder/logname).open('w'))
        listeners.append(subprocess.Popen([str(Path(rig['px4_binary']).with_name('px4-listener')),'--instance',str(instance),'estimator_status_flags','1'],stdout=file,stderr=subprocess.STDOUT))
    def predict(observation,state,depth,cross_inputs,earliest_handoff,trigger,review):
        override = ({'cross_track_m': cross_inputs['cross_track_input_m']}
                    if config.get('cross_track_source') == 'integrated-velocity' else {})
        if review is not None:
            override.update(early_review=review, handoff_s=earliest_handoff)
        ref,info=policy.infer(observation,state,depth_frame=depth,**override)
        if trigger is not None:
            info['handoff_trigger']=trigger
        info.update(cross_inputs)
        info['model_ready_sim']=clock(vins)
        return ref,info
    with ExitStack() as stack:
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=1)); sensors=stack.enter_context((folder/'observations.jsonl').open('w',buffering=1)); commands=stack.enter_context((folder/'commands.jsonl').open('w',buffering=1));plans=stack.enter_context((folder/'plans.jsonl').open('w',buffering=1));accepts=stack.enter_context((folder/'handoffs.jsonl').open('w',buffering=1))
        record_inputs=config.get('record_training_inputs',False)
        record_depth=record_inputs or config.get('record_policy_depth',False)
        depth_stream=stack.enter_context((folder/'policy-depth.npyseq').open('wb')) if record_depth else None
        raw_depth_stream=stack.enter_context((folder/'sensor-depth.npyseq').open('wb')) if config.get('record_policy_depth') else None
        cache_stream=stack.enter_context((folder/'policy-visual.npyseq').open('wb')) if record_inputs else None
        board_trace=config.get('board_latency_ms')
        read_flags('fusion-flight-start.txt')
        while True:
            now=clock(vins)
            if now>v0:v0=now;last_wall_clock=time.monotonic()
            if time.monotonic()-last_wall_clock>rig['sensor_timeout_s']:raise TimeoutError('Gazebo clock stopped')
            sim.check_processes();vins.vision_messages();sim.link.poll(check_truth_freshness=False)
            hb=sim.link.messages.get('HEARTBEAT')
            if hb is not None and mavutil.mode_string_v10(hb)!='OFFBOARD':
                status='px4_left_offboard';details={'mode':mavutil.mode_string_v10(hb)};break
            image = (capture.image(sim.live, last_exposure) if capture else
                     fresh_depth(sim.live, last_exposure))
            if image is not None:
                last_exposure,message,*truth=image;stamp=last_exposure/1e9
                process,do_plan=schedule.observe(stamp) if stamp>=t0-sim_step else (False,False)
                if process:
                    inspect_depth = depth_handoff is not None and stamp >= virtual_start and pending is None
                    if do_plan and pending is not None:skipped+=1;do_plan=False
                    received=clock(vins);began=time.perf_counter()
                    try:
                        snapshot=control.state(stamp,pair_raw_imu=True) if do_plan or not capture else None
                    except StateTimeMismatch:
                        if not capture:
                            raise
                        capture.counts['unpaired_decisions'] += 1
                        snapshot=None;do_plan=False
                    visual,measured,depth=policy.observe(message,stamp,do_plan or inspect_depth)
                    trigger=review=None
                    if inspect_depth:
                        trigger,review=depth_handoff.request(snapshot,depth,guidance.reference,last_activation,
                                                             max(received,stamp)+guidance.latency)
                    if depth_handoff is not None:
                        do_plan=trigger is not None
                    perception_ms=(time.perf_counter()-began)*1000
                    if snapshot is None:
                        frame_id += 1
                        continue
                    observation=dict(t=stamp,start=t0,measured=measured,ekf=snapshot.position_world.tolist(),v=snapshot.velocity_world.tolist(),a=snapshot.acceleration_world.tolist(),yaw=float(math.atan2(snapshot.world_from_body[1,0],snapshot.world_from_body[0,0])),timing=control.last_timing,visual_ms=perception_ms)
                    cross_inputs = {}
                    if integrated_cross is not None:
                        projection = float((snapshot.position_world[:2] - origin[:2]) @ left)
                        integral = integrated_cross(control.last_timing['px4_local_s'])
                        value = integral if config['cross_track_source'] == 'integrated-velocity' else projection
                        cross_inputs = dict(cross_track_position_m=projection, cross_track_integral_m=integral,
                                            cross_track_input_m=value, cross_track_source=config['cross_track_source'])
                        observation.update(cross_inputs)
                    if do_plan:
                        plan_count+=1
                        requested=received if board_trace or config.get('delay_origin')=='request' else clock(vins)
                        visited = (snapshot, truth[0], visual, depth, requested, plan_count) if capture else None
                        future=pool.submit(predict,visual,snapshot,depth,cross_inputs,
                                           max(stamp,requested)+guidance.latency,trigger,review)
                        pending=(plan_count,stamp,requested,perception_ms,future,visited)
                    if record_depth:
                        observation.update(frame=frame_id,received=received,depth_offset=depth_stream.tell(),
                                           world_from_body=snapshot.world_from_body.tolist())
                        np.save(depth_stream,depth,allow_pickle=False)
                        if raw_depth_stream is not None:
                            raw,_=policy.decoder.decode(message)
                            observation['sensor_depth_offset']=raw_depth_stream.tell()
                            np.save(raw_depth_stream,raw[0].numpy(),allow_pickle=False)
                        if do_plan:
                            observation['plan']=plan_count
                        if do_plan and record_inputs:
                            observation['visual_offset']=cache_stream.tell()
                            for feature in visual:
                                np.save(cache_stream,np.asarray(feature),allow_pickle=False)
                    write_row(sensors,observation);frame_id+=1
            now=clock(vins);switched=False
            if pending is not None:
                number,stamp,requested,visual_ms,future,visited=pending
                delay_anchor=max(stamp,requested) if config.get('delay_origin')=='request' else stamp
                target_delay_ms=board_trace[(number-1)%len(board_trace)] if board_trace else None
                ready_time=(requested+target_delay_ms/1000) if board_trace else (delay_anchor+guidance.latency)
                if future.done() and now>=ready_time:
                    reference,detail=future.result()
                    if capture:
                        reference=capture.handoff(reference,detail,visited,visual_ms,sim.live)
                        if reference is None:
                            status='expert_recovery_unavailable';details={'decision': number};break
                        now=clock(vins)
                        last_wall_clock=time.monotonic()
                        detail['command_source']=capture.source
                    pending=None
                    switched = detail.get('early_replacement_available', True)
                    if switched:
                        previous_reference_id = reference_id
                        active=guidance.activate(reference,now)
                        reference_id=number;accepted+=1;last_activation=now
                    if depth_handoff is not None:
                        detail.update(applied_to_control=switched, active_reference_id=reference_id)
                    if switched and guidance.height is not None:
                        count=len(detail['paths'][detail['selected']])
                        sample_times=active.start.time_s+np.linspace(0.,active.duration,count)
                        detail['commanded_path']=active.positions(sample_times).tolist()
                    if board_trace:
                        detail.update(board_sample=(number-1)%len(board_trace),board_target_ms=target_delay_ms)
                    write_row(plans,dict(id=number,exposure=stamp,requested=requested,visual_ms=visual_ms,origin=reference.start.position_world.tolist(),**detail))
            if now>=next_command or switched:
                reference=guidance.reference
                if capture and reference is not None and now>=reference.start.time_s+reference.duration:
                    p,_,_=reference.evaluate(reference.start.time_s+reference.duration)
                    v=a=np.zeros(3);yaw=guidance.heading.heading;yaw_rate=0.
                else:
                    p,v,a,yaw,yaw_rate=guidance.sample(now)
                control.setpoint(p,v,a,yaw,yaw_rate=yaw_rate);applied=clock(vins)
                if switched:
                    reason = {'trigger':detail['handoff_trigger']} if depth_handoff is not None else {}
                    write_row(accepts,dict(id=reference_id,exposure=stamp,requested=requested,applied=applied,latency_ms=(applied-stamp)*1000,old_reference=previous_reference_id,**reason))
                if now>=next_command:next_command=next_tick(now,t0,dt)
                truth_t,truth_p,truth_v=sim.link.truth_state();xy=(truth_p[:2]-origin[:2])@basis
                nearest,gap=clearance.nearest(truth_p)
                kind=obstacle_types[nearest] if nearest is not None else None
                loc=sim.link.messages['LOCAL_POSITION_NED'];estimate=control.launch_world+control.local_from_world.T@(np.array([loc.x,loc.y,loc.z])-control.launch_local)
                obstacle=dict(obstacle_index=nearest,obstacle_type=kind,obstacle_clearance=gap)
                if only_pillars:
                    obstacle.update(pole_index=nearest,pole_clearance=gap)
                write_row(commands,dict(t=now,wall_s=time.monotonic()-time0,applied=applied,t_mission=now-virtual_start,ref=reference_id,p=p.tolist(),v=v.tolist(),a=a.tolist(),yaw=yaw,yaw_rate=yaw_rate,truth_t=truth_t,truth=truth_p.tolist(),truth_v=truth_v.tolist(),ekf_t=loc.time_boot_ms/1000,ekf=estimate.tolist(),s=float(xy[0]),cross=float(xy[1]),**obstacle))
                if truth_t>=virtual_start:
                    if gap is not None and gap<=0:
                        status='pillar_envelope_contact' if only_pillars else 'obstacle_envelope_contact'
                        details={'obstacle_index':nearest,'obstacle_type':kind,'clearance_m':gap}
                        if only_pillars:
                            details['pole_index']=nearest
                    elif truth_p[2]<=radius:status='ground_envelope_contact'
                    elif boundary.left(truth_p[:2], truth_t):status='left_map'
                    elif xy[0]>=headway:status='crossed_finish_plane' if boundary.entry_time is not None else 'left_map'
                    elif now-virtual_start>=config['time_limit_s']:status='mission_timeout'
                previous_truth=truth_p;previous_cmd=now
                if status!='running':break
                if now-virtual_start>=last_report+10:
                    last_report=now-virtual_start
                    print(f'Flight t={last_report:.1f} s, station={xy[0]:.2f} m, cross={xy[1]:.2f} m, plans={accepted}',flush=True)
            time.sleep(min(.002,sim_step/2))
        read_flags('fusion-flight-end.txt')
        for process in listeners:
            try:process.wait(timeout=2)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        result=dict(status=status,details=details,mission_start_sim=virtual_start,startup_done_sim=t0,finish_sim=now,wall_elapsed_s=time.monotonic()-time0,plans_requested=plan_count,plans_activated=accepted,skipped_busy=skipped,visual_frames=frame_id,vins_messages=vins.vision_messages(),timesync=vins.vision_timesync)
        if boundary.approach is not None:
            result['forest_entry_sim'] = boundary.entry_time
        if capture:
            result['dagger'] = dict(capture.counts, teacher_wait_wall_s=capture.teacher_wait_s)
        (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
