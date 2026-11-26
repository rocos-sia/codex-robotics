---
name: setup
description: Check local Codex Robotics dependencies and prepare the pinned SO-101 or Franka Panda model.
---

Use the current user project as the working directory and the plugin installation as the source of bundled scripts. Reuse the current project's virtual environment when the pinned dependencies are available. With uv, run `UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --project PLUGIN_ROOT --locked --extra video`, replacing `PLUGIN_ROOT` with the directory containing the installed plugin's `pyproject.toml`. This writes the virtual environment into the project. Run [doctor.py](../../scripts/doctor.py) with that Python. Add `--fetch-model` when preparing the pinned assets for the first time and `--robot panda` when the user selects Franka Panda.

Report missing dependencies and the check results. Continue with [so101-demo](../so101-demo/SKILL.md) for the grab-and-place workflow.
