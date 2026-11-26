"""Estimate a tabletop cube pose from a calibrated simulated wrist RGB-D frame."""

import cv2
import numpy as np


def camera_calibration(model, data, camera_name, width, height):
    camera = model.camera(camera_name)
    focal = .5 * height / np.tan(np.deg2rad(float(camera.fovy[0])) / 2)
    transform = np.eye(4)
    transform[:3, :3] = data.cam_xmat[camera.id].reshape(3, 3) @ np.diag([1, -1, -1])
    transform[:3, 3] = data.cam_xpos[camera.id]
    intrinsics = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    return intrinsics, transform


def color_mask(image, target):
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    color = (hue < 9) | (hue > 171) if target == "red" else (hue > 101) & (hue < 135)
    return color & (saturation > 120) & (value > 100)


def tabletop_cube_pose(image, depth, target, intrinsics, world_from_camera, cube_size):
    """Fit the visible top face in world coordinates; yaw is modulo 90 degrees."""
    rows, cols = np.nonzero(color_mask(image, target) & np.isfinite(depth))
    if len(rows) < 60:
        return None

    z = depth[rows, cols]
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    points = np.column_stack(((cols + .5 - cx) * z / fx, (rows + .5 - cy) * z / fy, z))
    world = points @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]
    top = world[np.abs(world[:, 2] - cube_size) < .0012]
    if len(top) < 60:
        return None

    (x, y), sides, angle_deg = cv2.minAreaRect(top[:, :2].astype(np.float32))
    if min(sides) < .75 * cube_size or max(sides) > 1.25 * cube_size:
        return None
    return {
        "center_xyz_m": [x, y, float(np.median(top[:, 2]) - cube_size / 2)],
        "yaw_rad_mod_quarter_turn": float(np.deg2rad((angle_deg + 45) % 90 - 45)),
        "top_pixels": len(top),
    }
