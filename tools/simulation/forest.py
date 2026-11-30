"""Construct the registered forest geometry for on-policy collection and evaluation."""
import json

import numpy as np

from microfly.primitive.forest_sampling import separated_pillars
from .configuration import CONFIG


SETTINGS = json.loads((CONFIG / "forest.json").read_text())
ROUTES = {heading: tuple(np.array(point) for point in ends) for heading, ends in SETTINGS["headings"].items()}


class OccupiedEndpoint(ValueError):
    pass


def make_case(map_seed, world_start, world_end, flight_id):
    length = float(np.linalg.norm(world_end-world_start))
    forward = (world_end-world_start)/length
    basis = np.column_stack((forward,[-forward[1],forward[0]]))
    size = np.asarray(SETTINGS["size_m"])
    xy, radii, metadata = separated_pillars(size[:2], [SETTINGS["density_per_m2"]]*2, SETTINGS["pillar_radius_m"],
                SETTINGS["pillar_surface_gap_m"], np.random.default_rng(map_seed))
    xy_local = (xy - world_start)@basis
    height = SETTINGS["obstacle_height_m"]
    geometry = [dict(xy_m=point.tolist(),radius_m=float(radius),height_m=float(height))
                for point,radius in zip(xy_local,radii)]
    boundary_xy = np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*size[:2]/2
    local_boundary = (boundary_xy - world_start)@basis
    metadata.update(map_seed=map_seed, size_m=size.tolist(), start_xy_world_m=world_start.tolist(),
                    finish_xy_world_m=world_end.tolist(), basis=basis.tolist(),
                    local_map_corners=local_boundary.tolist(), body_radius_m=SETTINGS["body_radius_m"])
    assert len(geometry)/(size[0]*size[1])== SETTINGS["density_per_m2"]
    speed=SETTINGS["reference_speed_mps"]
    body_radius=metadata["body_radius_m"]
    history_s=SETTINGS["warmup_s"]
    x,y=xy_local.T
    warmup_clearance=np.min(np.hypot(x-np.clip(x,-history_s*speed,0.),y)-radii-body_radius)
    endpoint_clearance=np.min(np.hypot(x-length,y)-radii-body_radius)
    if min(warmup_clearance,endpoint_clearance)<=0.:
        raise OccupiedEndpoint(f"Map {map_seed}: an endpoint or its moving warmup overlaps a pillar.")
    metadata.update(warmup_body_clearance_m=float(warmup_clearance),
                    goal_planar_body_clearance_m=float(endpoint_clearance))
    blocks=(x>0)&(x<length)&(np.abs(y)<=radii+body_radius)
    metadata["straight_body_conflicts"]=[dict(index=int(i),station_m=float(x[i]), lateral_m=float(y[i]),
                      radius_m=float(radii[i])) for i in np.flatnonzero(blocks)[np.argsort(x[blocks])]]
    case=dict(id=flight_id, family="forest", group="nominal",source_split="fresh_map",map="forest_100m_004",
        start_original=[*world_start.tolist(),SETTINGS["start_m"][2]],direction_original=[*forward.tolist(),0.],
        start=SETTINGS["start_m"],speed=speed,velocity=[speed,0.,0.],acceleration=[0.,0.,0.],
        original_finish_x_m=length,finish_x_m=length,opening=None,shapes=[],
        scene=dict(floor_z_m=0.,wall_x_m=None,boxes=[],cylinders=geometry),
        map_bounds_m=[[local_boundary[:,0].min(),local_boundary[:,1].min(),0.],
                      [local_boundary[:,0].max(),local_boundary[:,1].max(),size[2]]],
        seeds=[SETTINGS["noise_seed"]],map_parameters=metadata)
    return case


def world_pillars(case):
    info=case["map_parameters"]
    local=np.asarray([shape["xy_m"] for shape in case["scene"]["cylinders"]])
    return (local@np.asarray(info["basis"]).T + info["start_xy_world_m"])


def warmup_gap(case, upstream_distance):
    cylinders = case['scene']['cylinders']
    x,y = np.asarray([c['xy_m'] for c in cylinders]).T
    r = np.asarray([c['radius_m'] for c in cylinders])
    return float(np.min(np.hypot(x-np.clip(x,-upstream_distance,0.),y)-r-case['map_parameters']['body_radius_m']))
