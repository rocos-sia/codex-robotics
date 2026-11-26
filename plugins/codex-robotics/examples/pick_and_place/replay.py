"""Replay a recorded grasp trajectory with the interactive MuJoCo viewer."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

from live_preview import preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--once", action="store_true", help="Close the window after one replay")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.run_dir / "scene.xml"))
    with np.load(args.run_dir / "trajectory.npz", allow_pickle=False) as trajectory:
        frames = trajectory["state"]
        state_type = int(trajectory["state_type"])
        interval = float(trajectory["timestep"])
    if frames.ndim != 2 or not len(frames):
        parser.error("This run has no recorded trajectory")
    if frames.shape[1] != mujoco.mj_stateSize(model, state_type) or interval <= 0:
        parser.error("Trajectory does not match this model")

    with preview(model, "mujoco", interval=interval, title="Grasp replay") as emit:
        while True:
            for frame in frames:
                if not emit(frame, state_type):
                    return
            if args.once:
                return


if __name__ == "__main__":
    main()
