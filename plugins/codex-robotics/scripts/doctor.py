"""Check the installed Robotics plugin and optionally prepare the bundled model."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from model_assets import PLUGIN, ensure_model, model_path, model_ready


def main() -> int:
    actuator_counts = {"so101": 6, "panda": 8}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--fetch-model", action="store_true")
    parser.add_argument("--robot", choices=actuator_counts, default="so101")
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")

    broken = []
    for skill in (PLUGIN / "skills").glob("*/SKILL.md"):
        for link in re.findall(r"\]\(([^()]+)\)", skill.read_text()):
            path = link.split("#")[0]
            if path and "://" not in path and not (skill.parent / path).exists():
                broken.append(str(skill.relative_to(PLUGIN)) + " -> " + path)
    checks = {"robot": args.robot, "python": sys.version.split()[0], "broken_skill_links": broken}
    try:
        import cv2
        import mujoco
        import numpy
        import PIL

        checks["dependencies"] = {
            "mujoco": mujoco.__version__, "numpy": numpy.__version__,
            "opencv": cv2.__version__, "pillow": PIL.__version__,
        }
        scene = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>")
        with mujoco.Renderer(scene, height=64, width=64) as renderer:
            renderer.update_scene(mujoco.MjData(scene))
            checks["offscreen"] = list(renderer.render().shape)
    except Exception as error:
        checks["render_error"] = str(error)

    try:
        workspace = args.workspace.resolve()
        path = ensure_model(workspace, args.robot) if args.fetch_model else model_path(workspace, args.robot)
        checks["model"] = str(path) if model_ready(path) else "missing; rerun with --fetch-model"
        if model_ready(path):
            import mujoco

            checks["model_actuators"] = mujoco.MjModel.from_xml_path(str(path)).nu
    except Exception as error:
        checks["model_error"] = str(error)

    codex = shutil.which("codex")
    if codex:
        help_text = subprocess.run([codex, "exec", "--help"], capture_output=True, text=True,
                                   timeout=10, check=True).stdout
        checks["codex_cli_vision"] = "--image" in help_text and "--output-schema" in help_text
    else:
        checks["codex_cli_vision"] = False
    checks["video"] = importlib.util.find_spec("imageio_ffmpeg") is not None
    checks["display_configured"] = bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
    checks["mujoco_studio"] = (
        "dependencies" in checks and importlib.util.find_spec("mujoco.studio") is not None
    )
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return int(bool(broken or "render_error" in checks or checks.get("model_actuators") != actuator_counts[args.robot]))


if __name__ == "__main__":
    raise SystemExit(main())
