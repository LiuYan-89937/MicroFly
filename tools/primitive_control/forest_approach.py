"""Entry geometry for fixed-heading forest evaluations with an external takeoff runway."""
from copy import deepcopy

import numpy as np


def plan_outside_entry(map_parameters, speed, horizon, execution_period, history):
    """Place the first model request upstream of the entry face on the original axis."""
    half_size = np.asarray(map_parameters["size_m"][:2]) / 2
    origin = np.asarray(map_parameters["start_xy_world_m"])
    forward = np.asarray(map_parameters["basis"])[:, 0]
    if np.any(np.abs(origin) >= half_size):
        raise ValueError("The reference forest route must start inside its obstacle region.")
    outward = -np.sign(forward)
    distances = np.full(2, np.inf)
    np.divide(outward * half_size - origin, -forward, out=distances, where=forward != 0)
    face_axis = int(np.argmin(distances))
    edge = origin - forward * distances[face_axis]
    # The extra execution period covers the first exposure, inference and handoff.
    handoff_distance = speed * (horizon + execution_period)
    runup_distance = speed * (horizon / 2 + history)
    handoff = edge - forward * handoff_distance
    launch = handoff - forward * runup_distance
    tile_size = 2 * half_size
    rings = int(np.ceil(np.max((np.abs(launch) + map_parameters["body_radius_m"] - half_size) / tile_size)))
    return dict(entry_face_axis=face_axis, entry_face_sign=int(outward[face_axis]),
                entry_xy_m=edge.tolist(), nominal_model_start_xy_m=handoff.tolist(),
                launch_xy_m=launch.tolist(), minimum_buffer_m=float(speed * horizon),
                model_to_entry_m=float(handoff_distance), launch_to_entry_m=float(handoff_distance + runup_distance),
                warmup_distance_m=float(runup_distance), ground_tile_rings=rings)


class ForestBoundary:
    """Allow approach through the designated entry face; record the first inside truth sample."""
    def __init__(self, params):
        self.half_size = np.asarray(params["size_m"][:2]) / 2
        self.approach = params.get("outside_approach")
        self.entry_time = None

    def left(self, xy, stamp):
        if np.all(np.abs(xy) < self.half_size):
            if self.entry_time is None:
                self.entry_time = float(stamp)
            return False
        if self.approach is None or self.entry_time is not None:
            return True
        axis = self.approach["entry_face_axis"]
        return self.approach["entry_face_sign"] * xy[axis] < self.half_size[axis]


def extend_textured_floor(floor_model, floor_geometry, rings):
    """Keep the original mesh, UVs and central tile. One continuous box supports all tiles."""
    if not rings:
        return
    link = floor_model.find("link")
    collision_size = link.find("collision/geometry/box/size")
    size = np.array(floor_geometry["dimensions"], dtype=float)
    np.testing.assert_allclose(np.fromstring(collision_size.text, sep=" "), size)
    visual = link.find("visual")
    pose = np.fromstring(visual.findtext("pose"), sep=" ")
    for i in range(-rings, rings + 1):
        for j in range(-rings, rings + 1):
            if i or j:
                tile = deepcopy(visual)
                tile.set("name", f"ground_tile_{i}_{j}")
                translated = pose.copy()
                translated[:2] += size[:2] * (i, j)
                tile.find("pose").text = " ".join(map(str, translated))
                link.append(tile)
    size[:2] *= 2 * rings + 1
    collision_size.text = " ".join(map(str, size))
    floor_geometry["dimensions"] = size.tolist()
