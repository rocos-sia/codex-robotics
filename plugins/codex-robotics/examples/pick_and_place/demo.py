"""Capture, run and replay a physical SO-101 pick-and-place simulation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from uuid import uuid4
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np
from PIL import Image

PLUGIN = Path(__file__).resolve().parents[2]
for directory in (
    PLUGIN / "scripts",
    PLUGIN / "skills/motion-planning/scripts",
    PLUGIN / "skills/rgb-object-localization/scripts",
):
    sys.path.insert(0, str(directory))

from live_preview import preview
from model_assets import ensure_model
from motion_planner import resample_waypoints_cosine
from rgb_localization import ray_plane_contour_pose

WIDTH, HEIGHT = 640, 480
HOME = np.array([0, -.6, .5, .7, 0.])
PARK = np.array([1.25, -.6, .5, .7, 0.])
OPEN, CLOSED = .45, -.07
HOVER_Z, GRASP_Z, PLACE_Z = .066, .027, .043
CUBE_HALF = .014
TARGETS = ("red", "blue", "not-found", "uncertain")


def write_json(path, content):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(content, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text())


def render(renderer, model, data, camera):
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=camera)
    return renderer.render()


def build_scene(workspace, run_dir, seed, barrier_y):
    xml = ensure_model(workspace)
    scene = ET.parse(Path(__file__).with_name("scene.xml"))
    root = scene.getroot()
    root.find("include").set("file", os.path.relpath(xml, run_dir))
    root.insert(1, ET.Element("compiler", meshdir=os.path.relpath(xml.parent / "assets", run_dir)))
    world = root.find("worldbody")
    world.find("geom[@name='barrier']").set("pos", f".216 {barrier_y:.6f} .013")
    rng = np.random.default_rng(seed)
    for color, xy in (("red", [.213, .065]), ("blue", [.170, .060])):
        x, y = xy + rng.uniform(-.0012, .0012, size=2)
        body = world.find(f"body[@name='{color}_cube']")
        body.set("pos", f"{x:.6f} {y:.6f} .016")
    scene.write(run_dir / "scene.xml", encoding="unicode")


def initial_state(model):
    data = mujoco.MjData(model)
    data.qpos[:6] = [*PARK, OPEN]
    data.ctrl[:] = data.qpos[:6]
    for _ in range(80):
        mujoco.mj_step(model, data)
    return data


def capture(workspace, seed, barrier_y, query):
    run_dir = workspace / "runs" / uuid4().hex[:12]
    run_dir.mkdir(parents=True)
    build_scene(workspace, run_dir, seed, barrier_y)
    model = mujoco.MjModel.from_xml_path(str(run_dir / "scene.xml"))
    data = initial_state(model)
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        Image.fromarray(render(renderer, model, data, "overhead")).save(run_dir / "observation.png")
    image_id = hashlib.sha256((run_dir / "observation.png").read_bytes()).hexdigest()
    camera = model.camera("overhead")
    focal = .5 * HEIGHT / np.tan(np.deg2rad(float(camera.fovy[0])) / 2)
    transform = np.eye(4)
    transform[:3, :3] = data.cam_xmat[camera.id].reshape(3, 3) @ np.diag([1, -1, -1])
    transform[:3, 3] = data.cam_xpos[camera.id]
    write_json(run_dir / "request.json", {
        "request_id": run_dir.name,
        "image_id": image_id,
        "image": "observation.png",
        "width": WIDTH,
        "height": HEIGHT,
        "query": query,
        "seed": seed,
        "barrier_y_m": barrier_y,
        "mujoco_version": mujoco.__version__,
        "simulation_time_s": data.time,
        "joint_positions": data.qpos[:6].tolist(),
        "camera": "overhead",
        "intrinsics": [[focal, 0, WIDTH / 2], [0, focal, HEIGHT / 2], [0, 0, 1]],
        "world_from_camera": transform.tolist(),
        "scene_sha256": hashlib.sha256((run_dir / "scene.xml").read_bytes()).hexdigest(),
    })
    return run_dir


def record_answer(run_dir, target, backend):
    request = read_json(run_dir / "request.json")
    write_json(run_dir / "response.json", {
        "request_id": request["request_id"], "image_id": request["image_id"],
        "target": target, "backend": backend,
    })


def pick_location(run_dir, request, target):
    if target not in ("red", "blue"):
        raise ValueError(f"Vision returned {target}; capture a new observation to retry")
    image = np.array(Image.open(run_dir / "observation.png").convert("RGB"))
    rgb = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(rgb)
    color = (hue < 9) | (hue > 171) if target == "red" else (hue > 101) & (hue < 135)
    mask = np.uint8(color & (saturation > 120) & (value > 100)) * 255
    pose = ray_plane_contour_pose(mask, np.array(request["intrinsics"]),
                                  np.array(request["world_from_camera"]), 2 * CUBE_HALF)
    if pose is None:
        raise ValueError(f"No {target} target found in the calibrated overhead image")
    return np.array([pose["x_m"], pose["y_m"], GRASP_Z])


class RobotSimulation:
    def __init__(self, model, emit=None):
        self.model = model
        self.emit = emit
        self.data = initial_state(model)
        self.ik = mujoco.MjData(model)
        self.site = model.site("gripperframe").id
        self.contacts = set()
        self.unexpected = set()
        self.frames = []
        self.phase = "initial"
        self.step_count = 0
        self.state_type = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state_size = mujoco.mj_stateSize(model, self.state_type)
        self.arm_bodies = {model.body("shoulder").id}
        for body in range(model.nbody):
            if model.body_parentid[body] in self.arm_bodies:
                self.arm_bodies.add(body)
        self.jaw_bodies = {model.body(name).id for name in ("gripper", "moving_jaw_so101_v1")}
        self.cubes = {"red_cube", "blue_cube"}
        self.target_geom = None
        self.within_joint_limits = True

    def solve(self, center, q):
        jacobian = np.zeros((3, self.model.nv))
        rotation_jacobian = np.zeros_like(jacobian)
        down = np.array([0, 0, -1])
        for _ in range(150):
            self.ik.qpos[:5] = q
            mujoco.mj_forward(self.model, self.ik)
            axes = self.ik.site_xmat[self.site].reshape(3, 3)
            offset = axes[:, 2] * .001
            forward = axes[:, 0].copy()
            mujoco.mj_jacSite(self.model, self.ik, jacobian, rotation_jacobian, self.site)
            error = np.r_[center - self.ik.site_xpos[self.site] - offset, .12 * (down - forward)]
            if np.linalg.norm(error) < .0004:
                return q
            angular = rotation_jacobian[:, :5].T
            jac = np.vstack([jacobian[:, :5] + np.cross(angular, offset).T,
                             .12 * np.cross(angular, forward).T])
            delta = np.linalg.solve(jac.T @ jac + np.eye(5) * .00006, jac.T @ error)
            bounds = self.model.jnt_range[:5]
            q = np.clip(q + np.clip(delta, -.15, .15), bounds[:, 0] + .005, bounds[:, 1] - .005)
        raise ValueError(f"IK has no solution for {np.round(center, 4).tolist()}")

    def step(self, q, grip, steps):
        self.data.ctrl[:] = [*q, grip]
        bounds = self.model.jnt_range[:6]
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)
            self.step_count += 1
            if self.within_joint_limits:
                joints = self.data.qpos[:6]
                self.within_joint_limits = bool(np.all(
                    (joints >= bounds[:, 0] - .001) & (joints <= bounds[:, 1] + .001)
                ))
            for contact in self.data.contact:
                self.classify_contact(*contact.geom)
            if self.step_count % 8 == 0:
                snapshot = np.empty(self.state_size)
                mujoco.mj_getState(self.model, self.data, snapshot, self.state_type)
                self.frames.append(snapshot)
                if self.emit is not None:
                    self.emit(snapshot, self.state_type)

    def classify_contact(self, first, second):
        model = self.model
        a, b = model.geom(int(first)), model.geom(int(second))
        an, bn = a.name or f"geom#{a.id}", b.name or f"geom#{b.id}"
        ab, bb = model.geom_bodyid[[first, second]]
        pair = f"{an} ↔ {bn}"
        if an in self.cubes or bn in self.cubes or "barrier" in (an, bn):
            self.contacts.add(pair)
        # Table, bin and barrier contacts with moving robot links are forbidden.
        for body, other in ((ab, bn), (bb, an)):
            if body in self.arm_bodies and (
                other in ("table", "barrier") or other.startswith("bin_")
            ):
                self.unexpected.add(f"{self.phase}: {pair}")
        if "barrier" in (an, bn) and (an in self.cubes or bn in self.cubes):
            self.unexpected.add(f"{self.phase}: {pair}")
        if an in self.cubes and bn in self.cubes:
            self.unexpected.add(f"{self.phase}: {pair}")
        for body, other in ((ab, bn), (bb, an)):
            if other in self.cubes and body in self.arm_bodies and (
                body not in self.jaw_bodies or other != self.target_geom
            ):
                self.unexpected.add(f"{self.phase}: {pair}")

    def move(self, phase, start, end, grip):
        self.phase = phase
        q = self.data.ctrl[:5].copy()
        waypoints = [q]
        for point in np.linspace(start, end, 13)[1:]:
            q = self.solve(point, q)
            waypoints.append(q)
        samples = resample_waypoints_cosine(np.array(waypoints), max_joint_vel_rad_s=1.7,
                                            max_joint_acc_rad_s2=8, control_dt_s=.015)
        for q in samples[1:]:
            self.step(q, grip, 3)
        self.step(waypoints[-1], grip, 60)

    def run(self, target, pickup):
        self.target_geom = f"{target}_cube"
        cube = self.data.body(self.target_geom)
        # The asymmetric stock jaw needs a small calibrated lateral approach offset.
        grasp_point = pickup + np.array([0, .002, 0])
        start = grasp_point.copy()
        start[2] = HOVER_Z
        goal = self.data.body("bin").xpos.copy()
        above = goal.copy()
        above[2] = HOVER_Z
        place = goal.copy()
        place[2] = PLACE_Z
        # The initial simulation state is a key pose over the selected cube.
        q = self.solve(start, HOME.copy())
        self.data.qpos[:6] = [*q, OPEN]
        self.data.qvel[:] = 0
        self.step(q, OPEN, 80)
        self.move("descend", start, grasp_point, OPEN)
        self.phase = "close"
        self.step(self.data.ctrl[:5].copy(), CLOSED, 65)
        self.move("lift", grasp_point, start, CLOSED)
        lifted_z = float(cube.xpos[2])
        grasped = lifted_z >= .04
        if grasped:
            self.move("transfer", start, above, CLOSED)
            self.move("lower", above, place, CLOSED)
            self.phase = "release"
            self.step(self.data.ctrl[:5].copy(), OPEN, 100)
            self.move("retreat", place, above, OPEN)
        mujoco.mj_forward(self.model, self.data)
        final = cube.xpos.copy()
        bin_width = abs(float(self.model.geom("bin_east").pos[0])) - self.model.geom("bin_east").size[0]
        bin_length = abs(float(self.model.geom("bin_north").pos[1])) - self.model.geom("bin_north").size[1]
        cube_extent = np.abs(cube.xmat.reshape(3, 3)) @ self.model.geom(f"{target}_cube").size
        bin_floor = self.model.geom("bin_floor")
        floor_height = goal[2] + bin_floor.pos[2] + bin_floor.size[2]
        inside = bool(
            np.all(np.abs(final[:2] - goal[:2]) + cube_extent[:2] <= [bin_width, bin_length])
            and abs(final[2] - cube_extent[2] - floor_height) < .002
        )
        released = not any(
            (self.model.geom(int(a)).name == f"{target}_cube" and self.model.geom_bodyid[b] in self.jaw_bodies)
            or (self.model.geom(int(b)).name == f"{target}_cube" and self.model.geom_bodyid[a] in self.jaw_bodies)
            for a, b in (contact.geom for contact in self.data.contact)
        )
        cube_dof = self.model.jnt_dofadr[self.model.body(f"{target}_cube").jntadr[0]]
        settled_speed = float(np.linalg.norm(self.data.qvel[cube_dof:cube_dof + 3]))
        success = (grasped and inside and released and settled_speed < .01
                   and self.within_joint_limits and not self.unexpected)
        return {
            "status": "success" if success else "failed",
            "target": target,
            "grasped": grasped, "lifted_height_m": lifted_z,
            "inside_bin": inside, "released": released, "within_joint_limits": self.within_joint_limits,
            "settled_speed_m_s": settled_speed,
            "localized_pick_xyz_m": pickup.tolist(), "final_xyz_m": final.tolist(),
            "goal_error_xy_m": float(np.linalg.norm(final[:2] - goal[:2])),
            "simulated_seconds": float(self.data.time),
            "observed_contacts": sorted(self.contacts), "unexpected_contacts": sorted(self.unexpected),
        }


def save_outputs(sim, run_dir, video):
    np.savez_compressed(run_dir / "trajectory.npz", state=np.array(sim.frames),
                        timestep=sim.model.opt.timestep * 8, state_type=int(sim.state_type))
    with mujoco.Renderer(sim.model, height=HEIGHT, width=WIDTH) as renderer:
        Image.fromarray(render(renderer, sim.model, sim.data, "overview")).save(run_dir / "result.png")
        if video and sim.frames:
            import imageio_ffmpeg

            writer = imageio_ffmpeg.write_frames(
                str(run_dir / "replay.mp4"), (WIDTH, HEIGHT),
                fps=1 / (sim.model.opt.timestep * 8), macro_block_size=1,
            )
            writer.send(None)
            replay = mujoco.MjData(sim.model)
            try:
                for frame in sim.frames:
                    mujoco.mj_setState(sim.model, replay, frame, sim.state_type)
                    writer.send(render(renderer, sim.model, replay, "overview"))
            finally:
                writer.close()


def execute(run_dir, video, live):
    request = read_json(run_dir / "request.json")
    answer = read_json(run_dir / "response.json")
    for key in ("request_id", "image_id"):
        if request[key] != answer[key]:
            raise ValueError(f"Stale observation response: mismatched {key}")
    for path, expected in (("observation.png", request["image_id"]), ("scene.xml", request["scene_sha256"])):
        if hashlib.sha256((run_dir / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path} changed; capture a new observation")
    target = answer["target"]
    model = mujoco.MjModel.from_xml_path(str(run_dir / "scene.xml"))
    try:
        location = pick_location(run_dir, request, target)
    except (OSError, ValueError) as error:
        result = {"status": "failed", "reason": str(error)}
        sim = RobotSimulation(model)
    else:
        with preview(model, live) as emit:
            sim = RobotSimulation(model, emit)
            try:
                result = sim.run(target, location)
            except (ValueError, np.linalg.LinAlgError) as error:
                result = {"status": "failed", "reason": str(error)}
    result.update({"vision_backend": answer["backend"], "run_dir": str(run_dir)})
    write_json(run_dir / "result.json", result)
    save_outputs(sim, run_dir, video)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("capture", "run"):
        cmd = actions.add_parser(action)
        cmd.add_argument("--workspace", type=Path, default=Path.cwd())
        cmd.add_argument("--seed", type=int, default=0)
        cmd.add_argument("--barrier-y", type=float, default=0)
        cmd.add_argument("--query", default="Which cube is red?")
        if action == "run":
            cmd.add_argument("--target", choices=TARGETS[:2], default="red")
            cmd.add_argument("--video", action="store_true")
            cmd.add_argument("--live", nargs="?", const="mujoco", choices=("mujoco", "studio"),
                             help="Open a realtime local 3D viewer while the controller runs")
    for action in ("answer", "vision", "execute"):
        cmd = actions.add_parser(action)
        cmd.add_argument("run_dir", type=Path)
        if action == "answer":
            cmd.add_argument("--target", choices=TARGETS, required=True)
        if action == "execute":
            cmd.add_argument("--video", action="store_true")
            cmd.add_argument("--live", nargs="?", const="mujoco", choices=("mujoco", "studio"),
                             help="Open a realtime local 3D viewer while the controller runs")
        if action == "vision":
            cmd.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    try:
        if args.action in ("capture", "run"):
            if not -.025 <= args.barrier_y <= .025:
                parser.error("--barrier-y must be between -0.025 and 0.025 m")
            run_dir = capture(args.workspace.resolve(), args.seed, args.barrier_y, args.query)
            if args.action == "capture":
                print(run_dir)
                return 0
            record_answer(run_dir, args.target, "explicit-target")
        else:
            run_dir = args.run_dir.resolve()
        if args.action == "answer":
            record_answer(run_dir, args.target, "codex-session")
            return 0
        if args.action == "vision":
            from codex_vision import resolve_target

            target = resolve_target(run_dir, args.timeout)
            record_answer(run_dir, target, "codex-cli")
            print(target)
            return 0
        result = execute(run_dir, args.video, args.live)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(result["status"] != "success")
    except (KeyError, OSError, ValueError, RuntimeError) as error:
        print(f"Robotics: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
