---
name: so101-demo
description: Run the packaged MuJoCo SO-101 or Franka Panda example that picks a colored cube and places it in a bin. Supports local wrist visual servoing, camera inspection, replay, and moving the barrier.
---

Read the [setup skill](../setup/SKILL.md) if the project is new. Resolve the bundled [demo.py](../../examples/pick_and_place/demo.py) from this skill. Run it from the user's project directory using the same Python environment as setup.

For a normal chat request:

1. Run `demo.py capture --seed 0 --query "which cube is red?"`, adapting the question to the user's target. Pass `--robot panda` if the user selects Franka Panda. Use `--robot so101` for SO-101, which is also the default. Read the printed run path and inspect its `observation.png` with the image tool.
2. Run `demo.py answer RUN_DIR --target red` (or `blue`, `not-found`, or `uncertain` according to the actual image). The command checks the observation and writes the structured response.
3. Run `demo.py execute RUN_DIR --video`, dropping `--video` if the optional video dependency is unavailable. Report the status, measured contacts and final result, plus paths to the images and replay.
4. For closed-loop alignment, add `--servo` to execute or run. Add `--target-shift-mm 8` to demonstrate a target that slides during the approach. Report measured alignment error, pose, and the grasp result from the run.
5. When the user asks for real-time 3D preview, add `--live` to execute or run to open the local interactive MuJoCo window while the controller runs. Use `--live studio` only in a Studio-enabled Python environment. Use [replay.py](../../examples/pick_and_place/replay.py) for interactive playback of a completed run.
6. To move the barrier, run capture again with `--barrier-y METERS`, so the new run has its own configuration, image and result.

For automation, run `demo.py vision RUN_DIR` in place of the human-assisted answer step. That command invokes Codex CLI; run it only if CLI vision was requested. Use the local `--target` option on `run` when the user already names a color and only needs the simulation.
