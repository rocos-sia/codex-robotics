---
name: pick-and-place
description: Plan and verify simulated grasping and placement with a MuJoCo gripper.
---

Adapted from Google DeepMind Robotics v0.1.13. Use [grasp_helpers.py](scripts/grasp_helpers.py) for grasp verification, closing and wrist yaw. Refer to [grasp modes](references/grasp_modes.md) for different object geometries. Localize the target before planning, check the approach and retreat, and verify the result with simulated contact and final object pose. See [the SO-101 example](../so101-demo/SKILL.md) for a complete reference.
