---
name: rgb-object-localization
description: Locate objects in MuJoCo camera images using segmentation and calibrated ray-plane or multi-view geometry.
---

Adapted from Google DeepMind Robotics v0.1.13. Use the current Codex session's image tool for semantic identification. Use [rgb_localization.py](scripts/rgb_localization.py) with OpenCV and calibrated camera intrinsics/extrinsics for metric coordinates. Use the visible surface height for ray-plane intersection, with OpenCV camera axes. If the target is occluded or the mask cannot be resolved, report that result and obtain a better observation before continuing.
