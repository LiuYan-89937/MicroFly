"""Exact expert prefixes, existing free-endpoint decoder and shared physics admission."""
import numpy as np
import torch
from microfly.planner.route import evaluate_route
from microfly.planner.piecewise import two_piece_minimum_jerk,PiecewiseQuintic
from tools.expert_posttraining.route_selection import select_candidates
from .states import cut_route


def measure_pool(candidates,task,quality,data,config):
    rows=[]
    for candidate in candidates:
        ds=np.asarray(candidate['durations_s']);c=torch.tensor(candidate['coefficients'],dtype=torch.float64)
        m=quality.measure(data,[0],c,torch.tensor(ds),np.zeros(len(ds),dtype=int))
        row={k:float(v[0]) for k,v in m.items()}
        for kind,key,unit in [('position','start','m'),('velocity','velocity','mps'),('acceleration','acceleration','mps2')]:
            row[f'start_{kind}_error_{unit}']=float(np.linalg.norm(np.array(candidate[kind][0])-task[key]))
        row['geometric_dynamic_pass']=bool(row['clearance_bound_m']>=config['dataset']['minimum_body_clearance_m'] and row['dynamics_loss']<=config['expert']['maximum_dynamics_loss'])
        rows.append(row)
    direction = task['direction'] if config.get('fixed_axis', {}).get('limit_axis_backtrack') else None
    selected=select_candidates(candidates,rows,config['quality'],intent_direction=direction,task=task)
    return selected,rows


def build_labels(candidates,selected,task,quality,data,config):
    duration=task['horizon_s'];count=config['dataset']['trajectory_sample_count'];labels=[];rejected=[]
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64)
    for index in selected:
        route=candidates[index]
        if route['duration_s']<duration:
            rejected.append(dict(index=index,reason='insufficient_future'));continue
        times=np.linspace(0,duration,count);truth=evaluate_route(route['coefficients'],route['durations_s'],times)
        middle=evaluate_route(route['coefficients'],route['durations_s'],np.array([duration/2]))['position'][0]
        p,v,a=(truth[k] for k in ('position','velocity','acceleration'))
        coefficients=two_piece_minimum_jerk(tensor(p[0]),tensor(v[0]),tensor(a[0]),tensor(middle),tensor(p[-1]),tensor(v[-1]),tensor(a[-1]),tensor(duration))
        decoded=PiecewiseQuintic(coefficients,tensor(duration)).sample_uniform(count)
        errors=[float(np.sqrt(np.mean(np.sum((getattr(decoded,k).numpy()-truth[k])**2,axis=-1)))) for k in ('position','velocity','acceleration')]
        measured=quality.measure(data,[0],coefficients,tensor([duration/2,duration/2]),np.zeros(2,dtype=int))
        measured={k:float(x[0]) for k,x in measured.items()}
        reasons=[]
        if config['route_planning'].get('motion_space') == 'horizontal':
            # A task-level invariant, also checked after the two-quintic decoder.
            vertical = coefficients[..., 2].numpy()
            bound = (np.abs(vertical[:,0]-task['start'][2]) + np.abs(vertical[:,1:]).sum(axis=1)).max()
            if bound > config['quality']['boundary_position_tolerance_m']:
                reasons.append('decoded_horizontal_height')
        if measured['clearance_bound_m']<config['dataset']['minimum_body_clearance_m']:reasons.append('decoded_clearance')
        if measured['dynamics_loss']>config['expert']['maximum_dynamics_loss']:reasons.append('decoded_dynamics')
        if any(x>limit for x,limit in zip(errors,config['expert']['maximum_fit_rmse'])):reasons.append('representation_fit')
        if reasons:
            rejected.append(dict(index=index,reason=reasons,quality=measured,rmse=errors));continue
        labels.append(dict(candidate_index=index,duration_s=duration,coefficients_world=coefficients.tolist(),
            time_s=times.tolist(),position=decoded.position.tolist(),velocity=decoded.velocity.tolist(),acceleration=decoded.acceleration.tolist(),
            original_prefix=cut_route(route,0,duration),rmse=errors,quality=measured))
    return labels,rejected
