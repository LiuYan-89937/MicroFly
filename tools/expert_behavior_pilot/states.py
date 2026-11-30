"""Behavior-stratified moving observation states in unchanged full forest maps."""
from collections import Counter
import time
import numpy as np
import torch
from microfly.planner.route import evaluate_route
from microfly.planner.trajectory import restrict_polynomial


def cut_route(route, begin, end):
    durations=np.asarray(route['durations_s']);ends=durations.cumsum();starts=np.r_[0.,ends[:-1]]
    if not 0<=begin<end<=ends[-1]:raise ValueError('Slice exceeds expert domain')
    coefficients=[];ds=[]
    for i in np.flatnonzero((ends>begin)&(starts<end)):
        left,right=max(begin,starts[i]),min(end,ends[i])
        c=restrict_polynomial(torch.tensor(route['coefficients'][i],dtype=torch.float64),
            (left-starts[i])/durations[i],min(1.,(right-starts[i])/durations[i]))
        coefficients.append(c.numpy().tolist());ds.append(float(right-left))
    states=evaluate_route(route['coefficients'],durations,np.array([begin,end]))
    return dict(route,coefficients=coefficients,durations_s=ds,duration_s=float(np.cumsum(ds)[-1]),
        initial_pva=np.stack([states[k][0] for k in ('position','velocity','acceleration')],axis=1).tolist(),
        terminal_pva=np.stack([states[k][1] for k in ('position','velocity','acceleration')],axis=1).tolist())


def minimum_clearance(field, points, radius):
    return float(field(torch.tensor(np.asarray(points))).min())-radius


def sample_task(scene,field,kind,speed,horizon,config,radius,rng,diagnostics=None):
    began=time.monotonic();rejected=Counter();trials=0
    diagnostics = diagnostics if diagnostics is not None else {}
    def finish():
        diagnostics.update(trials=trials,rejections=dict(rejected),elapsed_s=time.monotonic()-began)
    cfg=config['pilot'];low=np.array(scene['lower_m']);high=np.array(scene['upper_m'])
    cylinders=[g for g in scene['geometry'] if g['kind']=='cylinder']
    samples=config['dataset']['trajectory_sample_count'];history=config['dataset']['history_s']
    required=config['dataset']['minimum_body_clearance_m']
    for _ in range(cfg['state_trials']):
        trials+=1
        yaw=rng.uniform(-np.pi,np.pi);direction=np.array([np.cos(yaw),np.sin(yaw),0.]);left=np.array([-direction[1],direction[0],0.])
        height=rng.uniform(*config['sampling']['height_m']);obstacle=None
        if kind in ('avoid','visible_straight'):
            obstacle=cylinders[int(rng.integers(len(cylinders)))];center=np.array(obstacle['pose'])[:3,3].copy();center[2]=height
            distance=obstacle['dimensions'][0]+max(cfg['minimum_endpoint_clearance_m'],radius+required+max(speed*cfg['reaction_time_s'],speed**2/(2*cfg['braking_acceleration_mps2'])))
            offset=(rng.uniform(*cfg['lateral_radius_fraction'])*obstacle['dimensions'][0] if kind=='avoid' else
                    rng.choice([-1,1])*(obstacle['dimensions'][0]+radius+required+rng.uniform(*cfg['straight_lateral_margin_m'])))
            start=center-direction*distance+left*offset
        else:
            start=rng.uniform(low,high);start[2]=height;distance=0.
        length=distance+max(cfg['minimum_after_obstacle_m'],speed*cfg['future_route_time_s'])
        goal=start+direction*length
        past=start+np.linspace(-history,0,samples)[:,None]*speed*direction
        if kind=='avoid':
            times=np.linspace(0,config['dataset']['duration_range_s'][1],samples)
            future=start+times[:,None]*speed*direction
            unsafe=np.flatnonzero(field(torch.tensor(future)).numpy()-radius<required)
            if not len(unsafe):
                rejected['no_obstacle_within_maximum_horizon']+=1;continue
            earliest=max(config['dataset']['duration_range_s'][0],float(times[unsafe[0]]))
            if earliest>=config['dataset']['duration_range_s'][1]:
                rejected['no_remaining_horizon_interval']+=1;continue
            horizon=float(rng.uniform(earliest,config['dataset']['duration_range_s'][1]))
        region_low=low.copy();region_high=high.copy()
        margin=config['route_planning'].get('route_boundary_margin_m',0.)
        region_low[:2]+=margin;region_high[:2]-=margin
        region_high[2]=min(region_high[2],config['route_planning'].get('route_max_height_m',region_high[2]))
        if np.any(np.stack([start,goal])<region_low) or np.any(np.stack([start,goal])>region_high):
            rejected['outside_planning_region']+=1;continue
        if minimum_clearance(field,goal[None],radius)<cfg['minimum_endpoint_clearance_m']-radius:
            rejected['expert_endpoint_clearance']+=1;continue
        if minimum_clearance(field,past,radius)<cfg['minimum_endpoint_clearance_m']-radius:
            rejected['start_or_visual_history_clearance']+=1;continue
        ray=start+np.linspace(0,speed*horizon,samples)[:,None]*direction
        ray_clearance=minimum_clearance(field,ray,radius)
        if kind=='avoid' and ray_clearance>=required:
            rejected['no_obstacle_within_label_horizon']+=1;continue
        if kind!='avoid':
            line=start+np.linspace(0,length,samples)[:,None]*direction
            if minimum_clearance(field,line,radius)<required:
                rejected['straight_corridor_blocked']+=1;continue
        finish()
        return dict(start=start.tolist(),goal=goal.tolist(),velocity=(speed*direction).tolist(),acceleration=[0.,0.,0.],
            direction=direction.tolist(),speed=float(speed),horizon_s=float(horizon),ray_clearance_m=ray_clearance,
            obstacle_center=center.tolist() if obstacle else None,obstacle_radius=obstacle['dimensions'][0] if obstacle else None)
    finish()
    return None
