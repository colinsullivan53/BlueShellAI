import csv
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import train
from evaluate import checkpoints


class FakeEnv:
    n_actions = len(train.ACTIONS)

    def __init__(self, *args, **kwargs):
        self.obs = [0.0] * train.OBS_SIZE

    def reset(self):
        return self.obs[:]

    def step(self, action):
        return self.obs[:], 1.0, False, {
            "why": None, "progress": 0.1, "speed": 1, "offroad": False,
            "airborne": False, "wrong_way": False, "drift_state": 0,
            "mt_boost": 0, "mushroom_boost": 0,
        }

    def close(self):
        pass


class TrainingOutputsTest(unittest.TestCase):
    def test_partial_stats_and_final_checkpoint(self):
        with tempfile.TemporaryDirectory() as run:
            argv = ["train.py", "unused-game", "unused-state", "--steps", "6", "--envs", "1",
                    "--replay-size", "10", "--save-every", "20", "--out", run]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(train, "MKWiiEnv", FakeEnv), \
                 mock.patch.object(train, "LEARNING_STARTS", 2), mock.patch.object(train, "STATS_EVERY", 100), \
                 mock.patch.object(train, "write_config"):
                train.main()
            self.assertTrue(os.path.isfile(os.path.join(run, "latest.pt")))
            self.assertEqual([step for step, _ in checkpoints(run, 1)], [6])
            with open(os.path.join(run, "train_stats.csv"), newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 1)
            self.assertEqual(int(rows[0]["step"]), 6)
            self.assertGreater(int(rows[0]["updates"]), 0)
            self.assertTrue(rows[0]["loss"])

    def test_time_limit_saves_final_checkpoint_and_stats(self):
        with tempfile.TemporaryDirectory() as run:
            argv = ["train.py", "unused-game", "unused-state", "--steps", "100", "--envs", "1",
                    "--replay-size", "10", "--save-every", "20", "--max-seconds", "3", "--out", run]
            clock = iter([0, 0, 1, 2, 3])  # initial time, then before each iteration
            output = io.StringIO()
            with mock.patch.object(sys, "argv", argv), mock.patch.object(train, "MKWiiEnv", FakeEnv), \
                 mock.patch.object(train, "training_clock", side_effect=lambda: next(clock)), \
                 mock.patch.object(train, "LEARNING_STARTS", 1), mock.patch.object(train, "STATS_EVERY", 100), \
                 mock.patch.object(train, "write_config"), mock.patch("sys.stdout", output):
                train.main()
            self.assertIn("Training time limit reached", output.getvalue())
            self.assertTrue(os.path.isfile(os.path.join(run, "latest.pt")))
            self.assertEqual([step for step, _ in checkpoints(run, 1)], [3])
            with open(os.path.join(run, "train_stats.csv"), newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 1)
            self.assertEqual(int(rows[0]["step"]), 3)
            self.assertGreater(int(rows[0]["updates"]), 0)

    def test_time_limit_before_first_step_is_an_error(self):
        with tempfile.TemporaryDirectory() as run:
            argv = ["train.py", "unused-game", "unused-state", "--steps", "5", "--envs", "1",
                    "--replay-size", "10", "--max-seconds", "1", "--out", run]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(train, "MKWiiEnv", FakeEnv), \
                 mock.patch.object(train, "training_clock", side_effect=[0, 2]), \
                 mock.patch.object(train, "LEARNING_STARTS", 1), mock.patch.object(train, "write_config"):
                with self.assertRaisesRegex(RuntimeError, "before completing any steps"):
                    train.main()
            self.assertEqual(checkpoints(run, 1), [])


if __name__ == "__main__":
    unittest.main()