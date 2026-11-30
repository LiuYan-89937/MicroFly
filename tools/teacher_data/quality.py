"""Shared trajectory and vehicle checks for the new representation, without inference."""
from functools import lru_cache
import json
import math
from pathlib import Path
import tomllib

import numpy as np
import torch

from microfly.geometry import AnalyticDistanceField
from microfly.planner.trajectory import polynomial_interval_bounds
from tools.base_online_finetune.vehicle_envelope import VehicleEnvelope


class LabelQuality:
    def __init__(self, settings, runtime, piece_count=2):
        self.settings=settings
        self.dynamics=tomllib.loads(Path(runtime['simulator']['limits_config']).read_text())['dynamics']
        self.dynamics['horizontal_acceleration_limit_mps2']=min(self.dynamics['horizontal_acceleration_limit_mps2'],
            self.dynamics['gravity_mps2']*math.tan(math.radians(self.dynamics['tilt_limit_deg'])))
        self.vehicle=json.loads(Path(runtime['simulator']['vehicle_asset']).read_text())
        root=Path(__file__).resolve().parents[2]
        randomization=tomllib.loads((root/'configs'/settings['physics']['randomization_config']).resolve().read_text())['randomization']
        self.intervals=settings['loss']['interval_count']//piece_count
        self.envelope=VehicleEnvelope(self.vehicle,self.dynamics,randomization,settings['physics'],self.intervals)
        self.profile=dict(mass_kg=self.vehicle['mass_kg'],maximum_thrust_n=self.vehicle['maximum_thrust_n'],
            motor_time_up_s=max(m['time_constant_up_s'] for m in self.vehicle['motors']),
            motor_time_down_s=max(m['time_constant_down_s'] for m in self.vehicle['motors']))
        self.radius=self.vehicle['envelope']['radius_m']

    @lru_cache(maxsize=1)
    def field(self, path):
        scene=json.loads(Path(path).read_text())
        return AnalyticDistanceField(scene['geometry'],scene['lower_m'],scene['upper_m'],
                                     enforce_bounds=self.settings['maps']['enforce_bounds'])

    @torch.no_grad()
    def measure(self, data, indices, labels):
        c=torch.tensor(labels['world_coefficients'],dtype=torch.float64)
        duration=torch.tensor(labels['duration_s'],dtype=torch.float64)
        centers,radii=polynomial_interval_bounds(c,self.intervals)
        clearance=np.empty(len(indices),dtype=np.float64)
        endpoint_clearance=np.empty(len(indices),dtype=np.float64)
        for scene_id in dict.fromkeys(data.routes[int(data.data['route_index'][i])]['scene_id'] for i in indices):
            selected=np.asarray([j for j,i in enumerate(indices) if data.routes[int(data.data['route_index'][i])]['scene_id']==scene_id])
            field=self.field(data.manifest['scene_sources'][scene_id]['file'])
            bound=field(centers[selected])-radii[selected]-self.radius
            clearance[selected]=bound.flatten(1).amin(1).numpy()
            endpoints=c[selected,-1].sum(-2)
            endpoint_clearance[selected]=(field(endpoints)-self.radius).numpy()
        violations,_=self.envelope.evaluate(c.reshape(-1,1,6,3),duration.repeat_interleave(2)/2,
                                           [self.profile]*(len(indices)*2))
        constraint_peak=torch.stack([v.reshape(-1,2).amax(-1) for v in violations.values()]).sum(0).numpy()
        rotations=np.asarray(data.data['world_from_body'][indices])
        velocity=np.einsum('bij,bj->bi',rotations,labels['terminal_velocity_mps'])
        acceleration=np.einsum('bij,bj->bi',rotations,labels['terminal_acceleration_mps2'])
        low,high=self.dynamics['vertical_acceleration_range_mps2']
        representable=(np.linalg.norm(velocity,axis=-1)<self.dynamics['speed_limit_mps'])&(
            np.linalg.norm(acceleration[:,:2],axis=-1)<self.dynamics['horizontal_acceleration_limit_mps2'])&(
            acceleration[:,2]>low)&(acceleration[:,2]<high)
        return dict(reconstruction_clearance_lower_bound_m=clearance,endpoint_clearance_m=endpoint_clearance,
            reconstruction_dynamics_loss=constraint_peak,reconstruction_dynamics_valid=constraint_peak==0,
            endpoint_motion_representable=representable)
