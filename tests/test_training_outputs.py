import csv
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


if __name__ == "__main__":
    unittest.main()