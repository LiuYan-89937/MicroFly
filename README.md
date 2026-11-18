# MicroFly

Two versions of MicroFly for depth-based local trajectory planning. Both use the FlyVis visual encoder and return continuous position, velocity, and acceleration (PVA) references.

| Version | Planning output | Reference execution |
| --- | --- | --- |
| [FlyVis Single-Trajectory Planning with Depth Waypoints](microfly-single-trajectory-depth-waypoints/README.md) | One trajectory through a selected depth waypoint | Replan by executed arc length |
| [FlyVis Dual-Trajectory Planning with Depth Ranking](microfly-dual-trajectory-depth-ranking/README.md) | Two free-endpoint candidates per direction, with depth-based ranking across five directions | Replan at half of the 2 s horizon |

Each directory has its own Python package, reference configuration, and notes on data preparation, training, and inference. Install either package independently with Python 3.11 or newer. The reference implementations accept depth frames and synchronized vehicle states, so readers can supply their own simulator, state estimator, and controller.

To reproduce the trained outputs, supply the v2 FlyVis optic-flow connectome and the matching navigation checkpoint listed in each directory.
