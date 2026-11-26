---
name: motion-planning
description: Inspect simulated MuJoCo robot kinematics, check collision clearance, and plan joint or object trajectories.
---

Adapted from Google DeepMind Robotics v0.1.13. Use [motion_planner.py](scripts/motion_planner.py) with the project's MuJoCo Python environment. The script provides robot/model discovery, inverse kinematics, collision queries, trajectory planning, and camera projection. Consult the function signatures and docstrings before calling the helpers. Evaluate chosen paths in the actual simulation and report named collisions or planning failures. The packaged [SO-101 example](../so101-demo/SKILL.md) shows how to capture, plan and verify a manipulation task.
