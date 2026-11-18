# MicroFly: FlyVis Single-Trajectory Planning with Depth Waypoints

This version uses a depth-selected local waypoint as the endpoint of one variable-duration trajectory. The reference checkpoint was saved at fine-tuning update 420.

## Data preparation

- Generate collision-checked expert routes and synchronized depth sequences. The supervised base used 100,000 training observations and 20,000 held-out observations from disjoint scenes.
- For each observation, record position, velocity, acceleration, body orientation, and actual depth timestamps. Sample a 1–3 s future interval from the expert curve, limited by the remaining route time. Store the local endpoint, terminal velocity and acceleration, duration, and 129 uniformly spaced positions for supervision. Transform the labels to the body frame at the observation time.
- Run the frozen FlyVis circuit from the start of each route. Share the visual state across label observations along that route.

## Training

Freeze the pretrained optic-flow FlyVis circuit. Train the readout, condition fusion, and ten-dimensional trajectory head using whole-curve position, terminal velocity, terminal acceleration, and duration losses with equal weights. The supervised base used AdamW, batch size 32, and a learning rate of `1e-4`.

Initialize geometric fine-tuning from the epoch-77 supervised checkpoint. Use a sliding sequence of two predictions and condition the next prediction on the previously accepted reference. The fine-tuning weights were 0.4 for collision, 1.0 for dynamics, 0.4 for instantaneous speed, and `1e-4` for smoothness. The reference-preference term was calibrated separately. Fine-tuning used AdamW at `5e-5`.

## Reference inference

Install from this directory with `python -m pip install -e .`. Supply a schema-v2 FlyVis asset (`connectome-optic-flow.pt`) and the navigation checkpoint (`update-00000420.pt`). The checkpoint contains a PyTorch state dict under `model`.

```python
from microfly_depth_waypoints import build_model, load_profile

profile = load_profile("configs/model.toml")
model = build_model(profile, "connectome-optic-flow.pt", "update-00000420.pt")
```

1. Update FlyVis with the measured depth stream at roughly 30 Hz. The reference input is optical-axis depth in metres with shape `[B, 1, 128, 160]`, zero for invalid depth, and actual frame intervals in seconds. Resize with nearest-exact sampling.
2. On a planning request, use `DepthObservationHistory` and `DepthWindowGoal.evidence.planning_depth` to fill eligible holes from synchronized observations over 0.8 s. Then call `DepthWindowGoal.observe_depth` to select a local waypoint. The model consumes measured depth.
3. Pass body-frame velocity, gravity-compensated acceleration, local waypoint offset, desired speed, body-to-world rotation, and the prior accepted reference from `models.preference.reference_input` to `model.step`. Use `torch.inference_mode()` and retain the returned visual state.
4. The predicted trajectory has two quintic segments and a 1–3 s total duration. Bind its seconds-based `coefficients` to the observation pose with `trajectory.reference.PiecewiseReference`. Its `evaluate` method returns world-frame PVA. Use `trajectory.schedule` to replan at 80% of the arc at 0.5 m/s, interpolating to 50% at 4 m/s.

The package includes the model and algorithm references. Exact training reproduction also requires the original expert routes and observations. The published interface leaves sensor ingestion and flight-control integration to the caller.
