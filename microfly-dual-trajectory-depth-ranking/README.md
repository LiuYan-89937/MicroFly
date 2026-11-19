# MicroFly: FlyVis Dual-Trajectory Planning with Depth Ranking

This version predicts two free-endpoint trajectories per guidance direction and ranks paths using recent depth observations. The reference checkpoint comes from supervised epoch 40, at update 37,520.

## Data preparation

- Sample avoidance and straight-flight routes, including straight passages with visible obstacles and open-space cruise. Visit distinct states along each route and generate one or two feasible 2 s expert trajectories per state. Keep both when they are valid and sufficiently distinct.
- Record the real observation time, state, body orientation, intended direction, desired speed, and each expert's future PVA. Use the task direction in the observation body frame as the navigation condition. Evaluate labels with vehicle clearance and dynamics constraints.
- Render a continuous depth stream for each route. Apply spatially and temporally correlated depth distortion and missing returns. Preserve the visual state along shared prefixes until trajectories diverge. The run used 120,000 training observations, with 88,212 carrying two valid experts, and a separate 20,000-observation validation run.

## Training

Freeze the pretrained optic-flow FlyVis circuit. Train readout, fusion, the two twelve-dimensional trajectory heads, and the separate score head. With two valid expert curves, use minimum-cost one-to-one PVA matching. With one valid expert curve, supervise the closest predicted candidate. Normalize position, velocity, and acceleration errors by `v_d T`, `v_d`, and `v_d/T`, respectively.

Use PVA weights of 1.0, 1.6, and 0.05, a dynamics weight of 0.1, and a score weight of 0.2. Train the score head against detached geometric clearance loss. This run used AdamW, batch size 128, learning rate `1e-4`, and weight decay `1e-4`.

## Reference inference

Install from this directory with `python -m pip install -e .`. Supply a schema-v2 FlyVis asset (`connectome-optic-flow.pt`) and the navigation checkpoint (`epoch-0040.pt`). The checkpoint contains a PyTorch state dict under `model`.

```python
from microfly_depth_ranking import build_model, load_profile

profile = load_profile("configs/model.toml")
model = build_model(profile, "connectome-optic-flow.pt", "epoch-0040.pt")
```

1. Advance the FlyVis state at 15 Hz with measured optical-axis depth in metres. Use nearest-exact sampling to resize to `[1, 1, 128, 160]`, zero for invalid depth, and the actual elapsed time between depth observations. Retain the recurrent state between frames and reuse the latest visual tokens for every direction in a planning request.
2. At a planning request, form the bearing from the observation position to the task goal. Probe five directions by rotating that bearing about the world vertical, from minus one horizontal camera field of view to plus one. For each direction, pass its body-frame unit vector, the measured body-frame velocity and gravity-compensated acceleration, the desired speed, and the body-to-world rotation to `model.predict_encoded`. Each call returns two free-endpoint 2 s trajectories.
3. Project valid depth to world coordinates using each frame's synchronized pose. Keep depth snapshots taken at planning requests over the latest 4 s. Compare both curves from every direction, for ten curves in total when the point cloud contains observations. Sample each complete curve at 129 equally spaced times. At each sample the observed clearance is the nearest measured-point distance minus the vehicle radius. Rank by the mean squared shortfall below 0.5 m, then by the reduction in distance to the task goal at the curve endpoint. Across directions use the smaller bearing deviation as the final tie-break. Within one direction use the learned risk only if both depth cost and progress tie. With an empty point cloud, retain the lowest learned-risk curve per direction and compare their progress and bearing deviation.
4. Bind the winning curve to its observation pose and evaluate world-frame PVA. The reference execution requests a new prediction at half of the 2 s horizon and continues tracking the active reference while inference runs. The reference VINS/PX4 simulation used a 1.5 m/s desired speed and a 2 m arrival radius, with an estimated state for planning and simulated ground truth for evaluation.

The `[planning]` and `[execution]` tables in `configs/model.toml` contain the reference search settings and handoff fraction. Instantiate the selector once per route so its depth history persists. Its `rays` argument is an `[H, W, 3]` array of optical rays `[(u - cx) / fx, (v - cy) / fy, 1]`, using the native pixel coordinates selected by the same nearest-exact resize as the depth image.

```python
import numpy as np
import torch

from microfly_depth_ranking.planning.direction_search import ForecastDirectionGoal
from microfly_depth_ranking.trajectory.reference import PiecewiseReference

selector = ForecastDirectionGoal(
    camera, rays, radius_m=profile["vehicle_radius_m"], **profile["planning"]
)

@torch.inference_mode()
def plan(state, depth_m, tokens, goal_world, desired_speed_mps):
    rotation = state.world_from_body
    velocity = torch.tensor(rotation.T @ state.velocity_world, dtype=torch.float32)[None]
    acceleration = torch.tensor(rotation.T @ state.acceleration_world, dtype=torch.float32)[None]
    world_from_body = torch.tensor(rotation, dtype=torch.float32)[None]
    desired_speed = torch.tensor([[desired_speed_mps]], dtype=torch.float32)

    def predict(offset_world):
        direction = rotation.T @ offset_world
        direction /= np.linalg.norm(direction)
        return model.predict_encoded(
            tokens, velocity=velocity, acceleration=acceleration,
            goal_relative=torch.tensor(direction, dtype=torch.float32)[None],
            desired_speed=desired_speed, world_from_body=world_from_body,
        ).select(0)

    _, forecast, diagnostics = selector.pick(
        state.time_s, depth_m[0, 0].numpy(), state.position_world,
        rotation, goal_world, predict,
    )
    curve = forecast.select(diagnostics["selected_candidate"])
    return PiecewiseReference(state, curve.coefficients.numpy(), curve.horizon_s.item())
```

Here `camera` is the parsed calibration JSON, `depth_m` is the synchronized CPU depth tensor, and `state` is a `FlightState`. On each visual update, under `torch.inference_mode()`, run `tokens, visual_state = model.flyvis(depth_m, visual_state, elapsed_s)` with `visual_state` initially `None` and `elapsed_s` a one-element tensor of elapsed seconds. Call `plan` with the latest tokens and their matching depth and state when a prediction is due and the goal is outside the arrival radius. The 0.5 m reserve defines a ranking cost, so a gap smaller than that value can still be selected.

The package includes the model and algorithm references. Exact training reproduction also requires the original expert routes and observations. The reference policy accepts a caller-provided synchronized state, which can come from a visual-inertial estimator or a simulator.
