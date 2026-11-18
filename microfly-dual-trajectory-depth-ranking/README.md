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

1. Advance FlyVis at 15 Hz with measured depth. The input is optical-axis depth in metres with shape `[B, 1, 128, 160]`, zero for invalid depth, and actual frame intervals in seconds. Resize with nearest-exact sampling.
2. At a planning request, encode the current depth once with `model.flyvis`. Reuse the resulting tokens in `model.predict_encoded` inside the `ForecastDirectionGoal` callback. For each tested world direction, supply its body-frame unit vector, measured body-frame velocity and gravity-compensated acceleration, desired speed, and body-to-world rotation. Choose that direction's lowest learned-risk candidate.
3. Compare the selected candidates for five directions using up to 4 s of previous depth at planning times. The geometric cost is the mean squared shortfall below 0.5 m of observed clearance over 129 points. Break ties by greater progress toward the goal and then smaller heading deviation.
4. Bind the selected two-segment curve to its observation pose with `trajectory.reference.PiecewiseReference`. Evaluate world-frame PVA and request a new prediction once the 2 s reference has reached its halfway time.

The package includes the model and algorithm references. Exact training reproduction also requires the original expert routes and observations. The reference policy accepts a caller-provided synchronized state, which can come from a visual-inertial estimator or a simulator.
