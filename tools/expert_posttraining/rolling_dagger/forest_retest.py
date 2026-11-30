"""Construct the start state and safety buffer of a forest simulation case."""
import math
import numpy as np
from tools.primitive_control.forest_approach import plan_outside_entry


def make_exterior_episode(record, horizon, execution_period, history):
    from tools.simulation.forest import make_case
    from tools.simulation.forest import world_pillars
    from tools.simulation.forest import warmup_gap

    old = record["case"]
    params = old["map_parameters"]
    speed = record["speed_mps"]
    approach = plan_outside_entry(params, speed, horizon, execution_period, history)
    case = make_case(params["map_seed"], np.asarray(approach["nominal_model_start_xy_m"]),
                     np.asarray(params["finish_xy_world_m"]), old["id"])
    case.update(map=old["map"], seeds=old["seeds"], speed=old["speed"],
                velocity=old["velocity"], acceleration=old["acceleration"])
    np.testing.assert_allclose(case["direction_original"], old["direction_original"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(world_pillars(case), world_pillars(old), atol=1e-12, rtol=0)
    def dimensions(c):
        return [(p["radius_m"], p["height_m"]) for p in c["scene"]["cylinders"]]
    np.testing.assert_equal(dimensions(case), dimensions(old))
    info = case["map_parameters"]
    gap = warmup_gap(case, approach["warmup_distance_m"])
    if gap <= 0:
        raise ValueError(f"Warm-up crosses a pillar in {old['id']}")
    body = info["body_radius_m"]

    def first_contact(obstacle):
        projection = math.sqrt(max(0., (obstacle["radius_m"] + body)**2 - obstacle["lateral_m"]**2))
        return obstacle["station_m"] - projection

    first = min(info["straight_body_conflicts"], key=first_contact)
    approach.update(first_obstacle_index=first["index"], first_body_contact_station_m=first_contact(first),
                    first_body_clear_station_m=first["station_m"] + first["radius_m"] + body)
    if approach["first_body_contact_station_m"] < approach["minimum_buffer_m"]:
        raise ValueError(f"The first pillar encroaches on the two-second runway in {old['id']}")
    info.update(warmup_body_clearance_m=gap, outside_approach=approach)
    return {**record, "case": case}
