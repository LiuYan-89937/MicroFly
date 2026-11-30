"""Disarmed-to-hover control using PX4 local estimates and streaming VINS odometry."""
import json
import time
import numpy as np
from pymavlink import mavutil


def hover(simulation, sender, plan, period_s, trace):
    """Fly the configured local hover; Gazebo truth is recorded only for evaluation."""
    link=simulation.link
    mav=mavutil.mavlink
    previous_health=link.args.process_health_check
    def health():
        previous_health()
        if sender is not None:
            sender.check()
    link.args.process_health_check=health
    link.wait(lambda: 'HEARTBEAT' in link.messages and (sender is None or sender.check()>0),
              stage='hover.telemetry',timeout_s=plan['startup_timeout_s'])
    link.command(mav.MAV_CMD_SET_MESSAGE_INTERVAL,mav.MAVLINK_MSG_ID_LOCAL_POSITION_NED,period_s*1e6)
    link.command(mav.MAV_CMD_SET_MESSAGE_INTERVAL,mav.MAVLINK_MSG_ID_ESTIMATOR_STATUS,period_s*1e6)
    required=(mav.ESTIMATOR_ATTITUDE|mav.ESTIMATOR_VELOCITY_HORIZ|
              mav.ESTIMATOR_POS_HORIZ_REL|mav.ESTIMATOR_POS_VERT_ABS)
    link.wait(lambda: (status:=link.messages.get('ESTIMATOR_STATUS')) is not None and
              status.flags&required==required and 'LOCAL_POSITION_NED' in link.messages,
              stage='vins.ekf_ready',timeout_s=plan['startup_timeout_s'])
    local=link.messages['LOCAL_POSITION_NED']
    launch_time_boot_ms=int(local.time_boot_ms)
    start=np.array([local.x,local.y,local.z],dtype=float)
    target=start+np.array([0.,0.,-plan['height_above_launch_m']])
    link.wait(lambda: 'ATTITUDE' in link.messages,stage='vins.attitude_ready',timeout_s=plan['startup_timeout_s'])
    yaw=float(link.messages['ATTITUDE'].yaw)
    mask=mav.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE
    if plan['command_mode']=='position_only':
        mask|=(mav.POSITION_TARGET_TYPEMASK_VX_IGNORE|mav.POSITION_TARGET_TYPEMASK_VY_IGNORE|
               mav.POSITION_TARGET_TYPEMASK_VZ_IGNORE|mav.POSITION_TARGET_TYPEMASK_AX_IGNORE|
               mav.POSITION_TARGET_TYPEMASK_AY_IGNORE|mav.POSITION_TARGET_TYPEMASK_AZ_IGNORE)
    elif plan['command_mode']!='pva_zero':
        raise ValueError('Unknown hover command mode.')
    def send(position):
        local=link.messages['LOCAL_POSITION_NED']
        link.link.mav.set_position_target_local_ned_send(
            local.time_boot_ms,link.args.target_system,mav.MAV_COMP_ID_AUTOPILOT1,
            mav.MAV_FRAME_LOCAL_NED,mask,*position,0.,0.,0.,0.,0.,0.,yaw,0.)
        truth_stamp,truth_position,truth_velocity=link.truth_state()
        trace.write(json.dumps({'px4_local_boot_ms':local.time_boot_ms,'gazebo_time_s':truth_stamp,
            'target_px4_ned_m':position.tolist(),'ekf_ned_m':[local.x,local.y,local.z],
            'ekf_velocity_ned_mps':[local.vx,local.vy,local.vz],
            'truth_position_m':truth_position.tolist(),'truth_velocity_mps':truth_velocity.tolist(),
            'type_mask':mask})+'\n')
    start_wall=time.monotonic()
    link.wait(lambda: time.monotonic()-start_wall>period_s,lambda:send(start),stage='vins.offboard_stream')
    link.command(mav.MAV_CMD_DO_SET_MODE,*mavutil.px4_map['OFFBOARD'],periodic=lambda:send(start))
    link.messages.pop('HEARTBEAT',None)
    link.wait(lambda:(hb:=link.messages.get('HEARTBEAT')) is not None and
              hb.system_status==mav.MAV_STATE_STANDBY,lambda:send(start),stage='vins.standby')
    link.command(mav.MAV_CMD_COMPONENT_ARM_DISARM,1,periodic=lambda:send(target))
    held_since=None
    def arrived():
        nonlocal held_since
        local=link.messages['LOCAL_POSITION_NED']
        position=np.array([local.x,local.y,local.z]);velocity=np.array([local.vx,local.vy,local.vz])
        valid=(np.linalg.norm(target-position)<=plan['arrival_position_tolerance_m'] and
               np.linalg.norm(velocity)<=plan['arrival_speed_tolerance_mps'])
        stamp=local.time_boot_ms/1000.
        if not valid:held_since=None;return False
        if held_since is None:held_since=stamp
        return stamp-held_since>=plan['arrival_hold_s']
    link.wait(arrived,lambda:send(target),stage='vins.takeoff',timeout_s=plan['takeoff_timeout_s'])
    start_time=None;last_stamp=None;records=[]
    while True:
        health();link.poll()
        hb=link.messages.get('HEARTBEAT')
        if hb is not None and mavutil.mode_string_v10(hb)!='OFFBOARD':
            raise RuntimeError(f'PX4 left OFFBOARD during VINS hover: {mavutil.mode_string_v10(hb)}')
        local=link.messages['LOCAL_POSITION_NED'];stamp=local.time_boot_ms/1000.
        if start_time is None:start_time=stamp
        if last_stamp is None or stamp>last_stamp:
            send(target)
            truth_stamp,position,velocity=link.truth_state()
            records.append({'time_s':stamp-start_time,'px4_local_boot_ms':local.time_boot_ms,
                'gazebo_time_s':truth_stamp,'truth_position_m':position.tolist(),
                'truth_velocity_mps':velocity.tolist(),'ekf_ned_m':[local.x,local.y,local.z],
                'ekf_velocity_ned_mps':[local.vx,local.vy,local.vz],
                'target_px4_ned_m':target.tolist(),'type_mask':mask,'yaw_ned_rad':yaw})
            last_stamp=stamp
        if stamp-start_time>=plan['duration_s']:break
        time.sleep(period_s)
    result={'status':'completed','localization':('VINS-Fusion through PX4 EKF, GPS disabled' if sender is not None
                                                else 'Gazebo GNSS through PX4 EKF, VINS disabled'),
            'control_feedback':'PX4 LOCAL_POSITION_NED only; Gazebo truth for evaluation only',
            'local_launch_ned_m':start.tolist(),'local_launch_time_boot_ms':launch_time_boot_ms,'target_px4_ned_m':target.tolist(),
            'yaw_ned_rad':yaw,'type_mask':mask,'vins_messages_sent':sender.check() if sender is not None else 0,'samples':records}
    if 'flight' not in plan:
        return result

    flight=plan['flight']
    link.messages.pop('PARAM_VALUE',None)
    link.link.mav.param_set_send(link.args.target_system,mav.MAV_COMP_ID_AUTOPILOT1,
        b'MPC_XY_VEL_MAX',flight['speed_limit_mps'],mav.MAV_PARAM_TYPE_REAL32)
    link.wait(lambda:(value:=link.messages.get('PARAM_VALUE')) is not None and
              value.param_id=='MPC_XY_VEL_MAX' and np.isclose(value.param_value,flight['speed_limit_mps']),
              lambda:send(target),stage='vins.flight_speed_limit')
    # Align a prescribed world displacement to the PX4 local heading once,
    # using the declared launch yaw and PX4 attitude, not Gazebo truth.
    world_yaw_ned=np.pi/2-float(flight['launch_yaw_world_rad'])
    offset=yaw-world_yaw_ned
    c,s=np.cos(offset),np.sin(offset)
    delta=np.asarray(flight['world_delta_enu_m'],dtype=float)
    world_ned=np.array([delta[1],delta[0],-delta[2]])
    local_delta=np.array([c*world_ned[0]-s*world_ned[1],s*world_ned[0]+c*world_ned[1],world_ned[2]])
    flight_target=target+local_delta
    result['hover_samples']=records
    result['target_px4_ned_m']=flight_target.tolist()
    result['world_delta_enu_m']=delta.tolist()
    result['world_to_px4_heading_offset_rad']=float(offset)
    records=[];start_time=None;last_stamp=None
    while True:
        health();link.poll()
        hb=link.messages.get('HEARTBEAT')
        if hb is not None and mavutil.mode_string_v10(hb)!='OFFBOARD':
            raise RuntimeError(f'PX4 left OFFBOARD during VINS flight: {mavutil.mode_string_v10(hb)}')
        local=link.messages['LOCAL_POSITION_NED'];stamp=local.time_boot_ms/1000.
        if start_time is None:start_time=stamp
        if last_stamp is None or stamp>last_stamp:
            send(flight_target)
            truth_stamp,position,truth_velocity=link.truth_state()
            records.append({'time_s':stamp-start_time,'px4_local_boot_ms':local.time_boot_ms,
                'gazebo_time_s':truth_stamp,'truth_position_m':position.tolist(),
                'truth_velocity_mps':truth_velocity.tolist(),'ekf_ned_m':[local.x,local.y,local.z],
                'ekf_velocity_ned_mps':[local.vx,local.vy,local.vz],
                'target_px4_ned_m':flight_target.tolist(),'type_mask':mask,'yaw_ned_rad':yaw})
            last_stamp=stamp
        current=np.array([local.x,local.y,local.z])
        if np.linalg.norm(flight_target-current)<=flight['arrival_radius_m']:
            result['status']='arrived';break
        if stamp-start_time>=flight['maximum_simulation_time_s']:
            result['status']='timeout';break
        time.sleep(period_s)
    result['samples']=records
    result['vins_messages_sent']=sender.check() if sender is not None else 0
    return result
