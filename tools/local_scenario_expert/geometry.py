"""Exact segment classification for the supported cylinder/box scenes."""
import numpy as np
from microfly.primitive.linear_maps import segment_distance


def footprint_radius(obstacle):
    """Circumscribed horizontal radius of an upright local-scene obstacle."""
    if obstacle['kind'] == 'cylinder':
        return float(obstacle['dimensions'][0])
    if obstacle['kind'] == 'box':
        return float(np.linalg.norm(obstacle['dimensions'][:2]) / 2)
    raise ValueError(f"Unsupported obstacle {obstacle['kind']}")


def footprint_clearance(first, second):
    """Exact surface distance for the upright circle/rectangle scene footprints."""
    a, b = np.asarray(first['pose']), np.asarray(second['pose'])
    circle_a, circle_b = first['kind']=='cylinder', second['kind']=='cylinder'
    if circle_a and circle_b:
        return float(np.linalg.norm(a[:2,3]-b[:2,3])-first['dimensions'][0]-second['dimensions'][0])
    if circle_a or circle_b:
        circle, box = (first, second) if circle_a else (second, first)
        cp, bp = np.asarray(circle['pose']), np.asarray(box['pose'])
        local = (cp[:2,3]-bp[:2,3])@bp[:2,:2]
        delta = np.abs(local)-np.asarray(box['dimensions'][:2])/2
        sdf = np.linalg.norm(np.maximum(delta,0))+min(float(delta.max()),0.)
        return float(sdf-circle['dimensions'][0])
    def corners(obstacle):
        pose = np.asarray(obstacle['pose'])
        xy = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*np.asarray(obstacle['dimensions'][:2])/2
        return xy@pose[:2,:2].T+pose[:2,3]
    def contains(obstacle, points):
        pose = np.asarray(obstacle['pose'])
        local = (points-pose[:2,3])@pose[:2,:2]
        return bool(np.any(np.all(np.abs(local)<=np.asarray(obstacle['dimensions'][:2])/2,axis=1)))
    ca, cb = corners(first), corners(second)
    if contains(first, cb) or contains(second, ca):
        return 0.
    return min(segment_distance(x,y,u,v) for x,y in zip(ca,np.roll(ca,-1,axis=0))
               for u,v in zip(cb,np.roll(cb,-1,axis=0)))


def obstacle_line_interval(obstacle, origin, direction):
    """Entry/exit parameters for an infinite line through an oriented solid."""
    pose = np.asarray(obstacle['pose'])
    point = (np.asarray(origin)-pose[:3, 3])@pose[:3, :3]
    vector = np.asarray(direction)@pose[:3, :3]
    low, high = -np.inf, np.inf
    if obstacle['kind'] == 'cylinder':
        radius, height = obstacle['dimensions']
        a = vector[:2]@vector[:2]
        b = point[:2]@vector[:2]
        c = point[:2]@point[:2]-radius**2
        if a == 0:
            if c > 0:
                return None
        else:
            discriminant = b*b-a*c
            if discriminant < 0:
                return None
            low, high = (-b-np.sqrt(discriminant))/a, (-b+np.sqrt(discriminant))/a
        slabs = [(2, height/2)]
    elif obstacle['kind'] == 'box':
        slabs = enumerate(np.asarray(obstacle['dimensions'])/2)
    else:
        raise ValueError(f"Unsupported obstacle {obstacle['kind']}")
    for axis, half in slabs:
        if vector[axis] == 0:
            if abs(point[axis]) > half:
                return None
        else:
            first, last = sorted(((-half-point[axis])/vector[axis], (half-point[axis])/vector[axis]))
            low, high = max(low, first), min(high, last)
        if low > high:
            return None
    return float(low), float(high)


def segment_intersects(scene, start, end):
    for obstacle in scene['geometry']:
        interval = obstacle_line_interval(obstacle, start, np.asarray(end)-start)
        if interval is not None and max(0., interval[0]) <= min(1., interval[1]):
            return True
    return False
