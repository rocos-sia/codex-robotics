"""Check the normal simulation entry points without a Codex login or desktop."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

DEMO = Path(__file__).resolve().parents[1] / "plugins/codex-robotics/examples/pick_and_place/demo.py"


class PickAndPlaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.workspace = Path(cls.temp.name)

    def run_demo(self, *args, expected_exit=0):
        result = subprocess.run(
            [sys.executable, str(DEMO), *map(str, args)], cwd=self.workspace,
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, expected_exit, result.stdout + result.stderr)
        return result

    def test_fixed_red_layouts(self):
        for seed in range(10):
            with self.subTest(seed=seed):
                result = json.loads(self.run_demo("run", "--seed", seed, "--target", "red").stdout)
                self.assertEqual(result["status"], "success")
                self.assertGreater(result["lifted_height_m"], .04)
                self.assertIn("bin_floor ↔ red_cube", result["observed_contacts"])
                self.assertEqual(result["unexpected_contacts"], [])
                run_dir = Path(result["run_dir"])
                self.assertTrue((run_dir / "result.png").is_file())
                with np.load(run_dir / "trajectory.npz", allow_pickle=False) as trajectory:
                    self.assertGreater(len(trajectory["state"]), 10)
                    self.assertEqual(float(trajectory["timestep"]), .04)

    def test_session_answer_and_moved_barrier(self):
        run_dir = Path(self.run_demo("capture", "--barrier-y", ".0125").stdout.strip())
        self.run_demo("answer", run_dir, "--target", "red")
        output = json.loads(self.run_demo("execute", run_dir).stdout)
        self.assertEqual(output["vision_backend"], "codex-session")
        self.assertEqual(output["status"], "success")
        self.assertEqual(json.loads((run_dir / "request.json").read_text())["barrier_y_m"], .0125)

    def test_so101_wrist_servo_tracks_displaced_target(self):
        self.check_displaced_target("so101", 6)

    def test_panda_wrist_servo_tracks_displaced_target(self):
        self.check_displaced_target("panda", 9)

    def check_displaced_target(self, robot, joint_count):
        run_dir = Path(self.run_demo("capture", "--robot", robot).stdout.strip())
        request = json.loads((run_dir / "request.json").read_text())
        self.assertEqual(len(request["joint_positions"]), joint_count)
        self.run_demo("answer", run_dir, "--target", "red")
        result = json.loads(self.run_demo("execute", run_dir, "--servo",
                                          "--target-shift-mm", "8").stdout)
        self.assertEqual(result["robot"], robot)
        self.assertTrue(result["inside_bin"])
        self.assertEqual(result["unexpected_contacts"], [])
        tracking = result["visual_servo"]
        self.assertEqual(tracking["status"], "converged")
        self.assertLess(tracking["final_xy_error_m"], .0013)
        samples = json.loads((run_dir / "servo_trace.json").read_text())
        self.assertGreater(len(samples), 10)
        first = samples[0]["target_pose"]["center_xyz_m"][1]
        last = samples[-1]["target_pose"]["center_xyz_m"][1]
        self.assertAlmostEqual(last - first, .008, delta=.002)
        self.assertAlmostEqual(samples[1]["time_s"] - samples[0]["time_s"], .08)
        self.assertTrue((run_dir / "servo_wrist.png").is_file())

    def test_reject_modified_observation(self):
        run_dir = Path(self.run_demo("capture").stdout.strip())
        self.run_demo("answer", run_dir, "--target", "red")
        (run_dir / "observation.png").write_bytes(b"invalid image")
        result = self.run_demo("execute", run_dir, expected_exit=2)
        self.assertIn("capture a new observation", result.stderr)

    def test_target_not_found(self):
        run_dir = Path(self.run_demo("capture", "--query", "Which cube is green?").stdout.strip())
        self.run_demo("answer", run_dir, "--target", "not-found")
        result = self.run_demo("execute", run_dir, expected_exit=1)
        self.assertIn("not-found", json.loads(result.stdout)["reason"])


if __name__ == "__main__":
    unittest.main()
