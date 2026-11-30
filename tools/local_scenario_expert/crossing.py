"""Short-ended crossing tasks centered on an obstacle group."""
import numpy as np
from .geometry import obstacle_line_interval, footprint_radius


def crossing_endpoints(scene, settings, pilot, height, speed, rng):
    geometry = scene['geometry']
    center = np.mean([np.asarray(g['pose'])[:2, 3] for g in geometry], axis=0)
    angle = rng.uniform(-np.pi, np.pi)
    forward = np.array([np.cos(angle), np.sin(angle), 0.])
    lateral = np.array([-forward[1], forward[0], 0.])
    # Translate the crossing line within the group; do not force every task
    # through exactly the same center or the same obstacle.
    lateral_extent = max(abs((np.asarray(g['pose'])[:2, 3]-center)@lateral[:2])
                         + footprint_radius(g) for g in geometry)
    offset = rng.uniform(*settings['lateral_extent_fraction'])*lateral_extent
    origin = np.r_[center, height]+offset*lateral
    intersections = [(i, obstacle_line_interval(g, origin, forward)) for i, g in enumerate(geometry)]
    intersections = [(i, bounds) for i, bounds in intersections if bounds is not None]
    if not intersections or len(intersections) < settings.get('minimum_crossed_obstacles', 1):
        return None
    entry = min(bounds[0] for _, bounds in intersections)
    exit_ = max(bounds[1] for _, bounds in intersections)
    approach = pilot['minimum_endpoint_clearance_m'] + max(
        speed*pilot['reaction_time_s'], speed**2/(2*pilot['braking_acceleration_mps2']))
    departure = float(rng.uniform(*settings['after_obstacle_m']))
    start = origin+(entry-approach)*forward
    goal = origin+(exit_+departure)*forward
    return start, goal, dict(policy='obstacle_group_crossing', heading_deg=float(np.rad2deg(angle)),
        crossed_obstacle_indices=[i for i, _ in intersections], approach_distance_m=float(approach),
        after_last_obstacle_m=departure, lateral_offset_m=float(offset))
