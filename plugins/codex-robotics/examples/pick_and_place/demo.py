"""Capture, run and replay a physics-based pick-and-place simulation."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from uuid import uuid4
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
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
from robots import ROBOTS, RobotJoints
from wrist_vision import camera_calibration, color_mask, tabletop_cube_pose

WIDTH, HEIGHT = 640, 480
CUBE_HALF = .014
TARGETS = ("red", "blue", "not-found", "uncertain")
REPLAY_INTERVAL_S = .04
SERVO_INTERVAL_S = .08
WRIST_WIDTH, WRIST_HEIGHT = 320, 240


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


def build_scene(workspace, run_dir, seed, barrier_y, robot_key):
    xml = ensure_model(workspace, robot_key)
    scene = ET.parse(Path(__file__).with_name("scene.xml"))
    root = scene.getroot()
    world = root.find("worldbody")
    root.set("model", f"{ROBOTS[robot_key].name} pick and place")
    if robot_key == "panda":
        robot_xml = ET.parse(xml).getroot()
        # The position-controlled Panda compensates gravity on its moving links.
        for link in robot_xml.find(".//body[@name='link1']").iter("body"):
            link.set("gravcomp", "1")
        hand = robot_xml.find(".//body[@name='hand']")
        ET.SubElement(hand, "site", name="gripperframe", pos="0 0 .102",
                      xyaxes="0 0 1 1 0 0", size=".001", rgba="0 0 0 0")
        ET.SubElement(hand, "camera", name="wrist_cam", pos=".075 0 .025",
                      xyaxes="0 1 0 .78 0 .62", fovy="63")
        root.remove(root.find("include"))
        for index, element in enumerate(robot_xml):
            root.insert(index, element)
        world.find("camera[@name='overhead']").set("pos", ".455 0 .76")
        overview = world.find("camera[@name='overview']")
        overview.set("pos", "1.05 -.79 .65")
        overview.set("xyaxes", ".72 .69 0 -.214 .223 .951")
        overview.set("fovy", "44")
        world.find("body[@name='bin']").set("pos", ".46 -.105 0")
        world.find("geom[@name='barrier']").set("pos", f".46 {barrier_y:.6f} .013")
        ET.SubElement(root, "statistic", center=".35 0 .23", extent="1.10")
        targets = (("red", [.46, .103]), ("blue", [.398, .125]))
    else:
        root.find("include").set("file", os.path.relpath(xml, run_dir))
        world.find("geom[@name='barrier']").set("pos", f".216 {barrier_y:.6f} .013")
        ET.SubElement(root, "statistic", center=".18 0 .06", extent=".65")
        targets = (("red", [.213, .065]), ("blue", [.170, .060]))
    ET.SubElement(root, "compiler", meshdir=os.path.relpath(xml.parent / "assets", run_dir))
    rng = np.random.default_rng(seed)
    for color, xy in targets:
        x, y = xy + rng.uniform(-.0012, .0012, size=2)
        body = world.find(f"body[@name='{color}_cube']")
        body.set("pos", f"{x:.6f} {y:.6f} .016")
    scene.write(run_dir / "scene.xml", encoding="unicode")


def steps_for(model, seconds):
    return max(1, round(seconds / model.opt.timestep))


def initial_state(model, robot, joints):
    data = mujoco.MjData(model)
    joints.initialize(data, robot.park, robot)
    for _ in range(steps_for(model, .4)):
        mujoco.mj_step(model, data)
    return data


def capture(workspace, seed, barrier_y, query, robot_key):
    run_dir = workspace / "runs" / uuid4().hex[:12]
    run_dir.mkdir(parents=True)
    build_scene(workspace, run_dir, seed, barrier_y, robot_key)
    model = mujoco.MjModel.from_xml_path(str(run_dir / "scene.xml"))
    joints = RobotJoints(model, ROBOTS[robot_key])
    data = initial_state(model, ROBOTS[robot_key], joints)
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        Image.fromarray(render(renderer, model, data, "overhead")).save(run_dir / "observation.png")
    image_id = hashlib.sha256((run_dir / "observation.png").read_bytes()).hexdigest()
    intrinsics, transform = camera_calibration(model, data, "overhead", WIDTH, HEIGHT)
    write_json(run_dir / "request.json", {
        "request_id": run_dir.name,
        "image_id": image_id,
        "image": "observation.png",
        "width": WIDTH,
        "height": HEIGHT,
        "query": query,
        "seed": seed,
        "robot": robot_key,
        "barrier_y_m": barrier_y,
        "mujoco_version": mujoco.__version__,
        "simulation_time_s": data.time,
        "joint_positions": data.qpos[joints.qpos].tolist(),
        "camera": "overhead",
        "intrinsics": intrinsics.tolist(),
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


def pick_location(run_dir, request, target, robot):
    if target not in ("red", "blue"):
        raise ValueError(f"Vision returned {target}; capture a new observation to retry")
    image = np.array(Image.open(run_dir / "observation.png").convert("RGB"))
    mask = color_mask(image, target).astype(np.uint8) * 255
    pose = ray_plane_contour_pose(mask, np.array(request["intrinsics"]),
                                  np.array(request["world_from_camera"]), 2 * CUBE_HALF)
    if pose is None:
        raise ValueError(f"No {target} target found in the calibrated overhead image")
    return np.array([pose["x_m"], pose["y_m"], robot.grasp_z])


class RobotSimulation:
    def __init__(self, model, robot, emit=None):
        self.model = model
        self.emit = emit
        self.robot = robot
        self.joints = RobotJoints(model, robot)
        self.data = initial_state(model, robot, self.joints)
        self.replay_stride = steps_for(model, REPLAY_INTERVAL_S)
        self.ik = mujoco.MjData(model)
        self.site = model.site("gripperframe").id
        self.contacts = set()
        self.unexpected = set()
        self.frames = []
        self.servo_trace = []
        self.wrist_image = None
        self.phase = "initial"
        self.step_count = 0
        self.state_type = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state_size = mujoco.mj_stateSize(model, self.state_type)
        self.arm_bodies = {model.body(robot.first_moving_link).id}
        for body in range(model.nbody):
            if model.body_parentid[body] in self.arm_bodies:
                self.arm_bodies.add(body)
        self.jaw_bodies = {model.body(name).id for name in robot.fingertips}
        self.cubes = {"red_cube", "blue_cube"}
        self.target_geom = None
        self.within_joint_limits = True

    def solve(self, center, q):
        jacobian = np.zeros((3, self.model.nv))
        rotation_jacobian = np.zeros_like(jacobian)
        down = np.array([0, 0, -1])
        for _ in range(150):
            self.ik.qpos[self.joints.arm_qpos] = q
            mujoco.mj_forward(self.model, self.ik)
            axes = self.ik.site_xmat[self.site].reshape(3, 3)
            offset = axes[:, 2] * self.robot.site_offset_m
            forward = axes[:, 0].copy()
            mujoco.mj_jacSite(self.model, self.ik, jacobian, rotation_jacobian, self.site)
            error = np.r_[center - self.ik.site_xpos[self.site] - offset, .12 * (down - forward)]
            if np.linalg.norm(error) < .0004:
                return q
            angular = rotation_jacobian[:, self.joints.arm_dofs].T
            jac = np.vstack([jacobian[:, self.joints.arm_dofs] + np.cross(angular, offset).T,
                             .12 * np.cross(angular, forward).T])
            delta = np.linalg.solve(jac.T @ jac + np.eye(self.joints.count) * .00006, jac.T @ error)
            bounds = self.joints.arm_bounds
            q = np.clip(q + np.clip(delta, -.15, .15), bounds[:, 0] + .005, bounds[:, 1] - .005)
        raise ValueError(f"IK has no solution for {np.round(center, 4).tolist()}")

    def step(self, q, grip, steps, before_step=None):
        self.joints.command(self.data, q, grip)
        bounds = self.joints.bounds
        for _ in range(steps):
            if before_step is not None:
                before_step()
            mujoco.mj_step(self.model, self.data)
            self.step_count += 1
            if self.within_joint_limits:
                joints = self.data.qpos[self.joints.qpos]
                self.within_joint_limits = bool(np.all(
                    (joints >= bounds[:, 0] - .001) & (joints <= bounds[:, 1] + .001)
                ))
            for contact in self.data.contact:
                self.classify_contact(*contact.geom)
            if self.step_count % self.replay_stride == 0:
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
        q = self.data.ctrl[self.joints.arm_ctrl].copy()
        waypoints = [q]
        for point in np.linspace(start, end, 13)[1:]:
            q = self.solve(point, q)
            waypoints.append(q)
        steps = steps_for(self.model, .015)
        samples = resample_waypoints_cosine(np.array(waypoints), max_joint_vel_rad_s=1.7,
                                            max_joint_acc_rad_s2=8, control_dt_s=steps * self.model.opt.timestep)
        for q in samples[1:]:
            self.step(q, grip, steps)
        self.step(waypoints[-1], grip, steps_for(self.model, .3))

    def servo_pick(self, renderer, target, initial, shift_m):
        self.phase = "visual-servo"
        dt = self.model.opt.timestep
        sample_steps = max(1, round(SERVO_INTERVAL_S / dt))
        period = sample_steps * dt
        start_time = self.data.time
        last_shift = 0.0
        missed = 0
        cube_joint = self.model.body(self.target_geom).jntadr[0]
        cube_y = self.model.jnt_qposadr[cube_joint] + 1

        def perturb_scene():
            # A simulation-only test stimulus; the controller only receives images.
            nonlocal last_shift
            progress = np.clip((self.data.time - start_time - .12) / .24, 0, 1)
            displacement = shift_m * float(progress)
            self.data.qpos[cube_y] += displacement - last_shift
            last_shift = displacement

        perturb = perturb_scene if shift_m else None
        max_samples = int(np.ceil((self.robot.hover_z - self.robot.grasp_z) / .001)) + 20
        for _ in range(max_samples):
            began = perf_counter()
            self.wrist_image = render(renderer, self.model, self.data, "wrist_cam")
            renderer.enable_depth_rendering()
            try:
                depth = renderer.render()
            finally:
                renderer.disable_depth_rendering()
            intrinsics, transform = camera_calibration(
                self.model, self.data, "wrist_cam", WRIST_WIDTH, WRIST_HEIGHT
            )
            pose = tabletop_cube_pose(
                self.wrist_image, depth, target, intrinsics, transform, 2 * CUBE_HALF
            )
            sample = {"time_s": float(self.data.time), "target_pose": pose}
            self.servo_trace.append(sample)
            q = self.data.ctrl[self.joints.arm_ctrl].copy()
            if pose is None:
                sample["processing_ms"] = (perf_counter() - began) * 1000
                missed += 1
                if missed >= 3:
                    raise ValueError("Wrist camera lost the target; stopped before closing the gripper")
                self.step(q, self.robot.open_control, sample_steps, perturb)
                continue

            missed = 0
            axes = self.data.site_xmat[self.site].reshape(3, 3)
            center = self.data.site_xpos[self.site] + axes[:, 2] * self.robot.site_offset_m
            goal = np.array([*pose["center_xyz_m"][:2], self.robot.grasp_z]) + self.robot.grasp_offset
            xy_error = goal[:2] - center[:2]
            error = float(np.linalg.norm(xy_error))
            sample["gripper_xyz_m"] = center.tolist()
            sample["xy_error_m"] = error
            if error <= .0013 and abs(center[2] - self.robot.grasp_z) <= .0012:
                sample["processing_ms"] = (perf_counter() - began) * 1000
                return goal, {
                    "status": "converged",
                    "camera": "wrist_cam",
                    "sample_period_s": period,
                    "frames": len(self.servo_trace),
                    "initial_overhead_xy_m": initial[:2].tolist(),
                    "final_target_pose": pose,
                    "final_xy_error_m": error,
                    "simulated_target_shift_y_m": shift_m,
                }

            correction = xy_error * .65
            correction *= min(1., .0025 / max(float(np.linalg.norm(correction)), 1e-9))
            waypoint = center.copy()
            waypoint[:2] += correction
            if error <= .003:
                waypoint[2] = max(self.robot.grasp_z, center[2] - .002)
            requested = self.solve(waypoint, self.data.qpos[self.joints.arm_qpos].copy())
            q += np.clip(requested - q, -1.7 * period, 1.7 * period)
            sample["processing_ms"] = (perf_counter() - began) * 1000
            self.step(q, self.robot.open_control, sample_steps, perturb)
        raise ValueError("Wrist visual servo exceeded its correction budget before grasping")

    def run(self, target, pickup, renderer=None, shift_m=0.):
        robot = self.robot
        self.target_geom = f"{target}_cube"
        cube = self.data.body(self.target_geom)
        # Use the selected gripper's calibrated approach offset.
        grasp_point = pickup + robot.grasp_offset
        start = grasp_point.copy()
        start[2] = robot.hover_z
        goal = self.data.body("bin").xpos.copy()
        above = goal.copy()
        above[2] = robot.hover_z
        place = goal.copy()
        place[2] = robot.place_z
        # The initial simulation state is a key pose over the selected cube.
        q = self.solve(start, np.array(robot.home))
        self.joints.initialize(self.data, q, robot)
        self.data.qvel[:] = 0
        self.step(q, robot.open_control, steps_for(self.model, .4))
        servo = None
        if renderer is None:
            self.move("descend", start, grasp_point, robot.open_control)
        else:
            grasp_point, servo = self.servo_pick(renderer, target, pickup, shift_m)
            start = grasp_point.copy()
            start[2] = robot.hover_z
        self.phase = "close"
        self.step(self.data.ctrl[self.joints.arm_ctrl].copy(), robot.closed_control, steps_for(self.model, .325))
        self.move("lift", grasp_point, start, robot.closed_control)
        lifted_z = float(cube.xpos[2])
        grasped = lifted_z >= .04
        if grasped:
            self.move("transfer", start, above, robot.closed_control)
            self.move("lower", above, place, robot.closed_control)
            self.phase = "release"
            self.step(self.data.ctrl[self.joints.arm_ctrl].copy(), robot.open_control, steps_for(self.model, .5))
            self.move("retreat", place, above, robot.open_control)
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
            **({"visual_servo": servo} if servo is not None else {}),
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
                        timestep=sim.model.opt.timestep * sim.replay_stride, state_type=int(sim.state_type))
    with mujoco.Renderer(sim.model, height=HEIGHT, width=WIDTH) as renderer:
        Image.fromarray(render(renderer, sim.model, sim.data, "overview")).save(run_dir / "result.png")
        if video and sim.frames:
            import imageio_ffmpeg

            writer = imageio_ffmpeg.write_frames(
                str(run_dir / "replay.mp4"), (WIDTH, HEIGHT),
                fps=1 / (sim.model.opt.timestep * sim.replay_stride), macro_block_size=1,
            )
            writer.send(None)
            replay = mujoco.MjData(sim.model)
            try:
                for frame in sim.frames:
                    mujoco.mj_setState(sim.model, replay, frame, sim.state_type)
                    writer.send(render(renderer, sim.model, replay, "overview"))
            finally:
                writer.close()


def execute(run_dir, video, live, servo=False, shift_m=0.):
    request = read_json(run_dir / "request.json")
    answer = read_json(run_dir / "response.json")
    robot_key = request.get("robot", "so101")
    robot = ROBOTS[robot_key]
    for key in ("request_id", "image_id"):
        if request[key] != answer[key]:
            raise ValueError(f"Stale observation response: mismatched {key}")
    for path, expected in (("observation.png", request["image_id"]), ("scene.xml", request["scene_sha256"])):
        if hashlib.sha256((run_dir / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path} changed; capture a new observation")
    target = answer["target"]
    model = mujoco.MjModel.from_xml_path(str(run_dir / "scene.xml"))
    try:
        location = pick_location(run_dir, request, target, robot)
    except (OSError, ValueError) as error:
        result = {"status": "failed", "reason": str(error)}
        sim = RobotSimulation(model, robot)
    else:
        with ExitStack() as resources:
            renderer = None
            if servo:
                renderer = resources.enter_context(
                    mujoco.Renderer(model, width=WRIST_WIDTH, height=WRIST_HEIGHT)
                )
            emit = resources.enter_context(preview(model, live, interval=REPLAY_INTERVAL_S, title=robot.name))
            sim = RobotSimulation(model, robot, emit)
            try:
                result = sim.run(target, location, renderer, shift_m)
            except (ValueError, np.linalg.LinAlgError) as error:
                result = {"status": "failed", "reason": str(error)}
    if servo and sim.servo_trace:
        result.setdefault("visual_servo", {
            "status": "stopped",
            "camera": "wrist_cam",
            "frames": len(sim.servo_trace),
        })
        write_json(run_dir / "servo_trace.json", sim.servo_trace)
        Image.fromarray(sim.wrist_image).save(run_dir / "servo_wrist.png")
    result.update({"robot": robot_key, "vision_backend": answer["backend"], "run_dir": str(run_dir)})
    write_json(run_dir / "result.json", result)
    save_outputs(sim, run_dir, video)
    return result


def execution_options(parser):
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--live", nargs="?", const="mujoco", choices=("mujoco", "studio"),
                        help="Open a realtime local 3D viewer while the controller runs")
    parser.add_argument("--servo", action="store_true",
                        help="Use fresh wrist RGB-D frames to align while descending")
    parser.add_argument("--target-shift-mm", type=float, default=0.,
                        help="Simulation test: slide the target along world Y during alignment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("capture", "run"):
        cmd = actions.add_parser(action)
        cmd.add_argument("--workspace", type=Path, default=Path.cwd())
        cmd.add_argument("--seed", type=int, default=0)
        cmd.add_argument("--robot", choices=ROBOTS, default="so101")
        cmd.add_argument("--barrier-y", type=float, default=0)
        cmd.add_argument("--query", default="Which cube is red?")
        if action == "run":
            cmd.add_argument("--target", choices=TARGETS[:2], default="red")
            execution_options(cmd)
    for action in ("answer", "vision", "execute"):
        cmd = actions.add_parser(action)
        cmd.add_argument("run_dir", type=Path)
        if action == "answer":
            cmd.add_argument("--target", choices=TARGETS, required=True)
        if action == "execute":
            execution_options(cmd)
        if action == "vision":
            cmd.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    if args.action in ("run", "execute"):
        if not -12 <= args.target_shift_mm <= 12:
            parser.error("--target-shift-mm must be between -12 and 12")
        if args.target_shift_mm and not args.servo:
            parser.error("--target-shift-mm requires --servo")
    try:
        if args.action in ("capture", "run"):
            if not -.025 <= args.barrier_y <= .025:
                parser.error("--barrier-y must be between -0.025 and 0.025 m")
            run_dir = capture(args.workspace.resolve(), args.seed, args.barrier_y, args.query, args.robot)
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
        result = execute(run_dir, args.video, args.live, args.servo, args.target_shift_mm / 1000)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(result["status"] != "success")
    except (KeyError, OSError, ValueError, RuntimeError) as error:
        print(f"Robotics: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
