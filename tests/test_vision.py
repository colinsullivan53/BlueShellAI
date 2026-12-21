import os
import collections
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from PIL import Image

from blueshell.config import OBSERVATIONS
from blueshell.vision import (CLASSES, ScreenshotCapture, VISUAL_OBSERVATIONS,
                              YOLOVision, load_run_vision, observations)
from train import OBS_SIZE, QNetwork, ReplayBuffer, train_step


class VisualFeaturesTest(unittest.TestCase):
    def test_features_use_best_detection_and_pixels(self):
        boxes = mock.Mock()
        boxes.__len__ = mock.Mock(return_value=3)
        boxes.cls = torch.tensor([2, 2, 7])
        boxes.conf = torch.tensor([0.3, 0.9, 0.6])
        boxes.xywhn = torch.tensor([[0.1, 0.2, 0.3, 0.4],
                                    [0.4, 0.5, 0.6, 0.7],
                                    [0.2, 0.3, 0.4, 0.5]])
        vision = YOLOVision.__new__(YOLOVision)
        import threading
        vision.lock = threading.Lock()
        vision.device = "cpu"
        vision.model = mock.Mock()
        vision.model.predict.return_value = [mock.Mock(boxes=boxes)]
        features = vision.encode(Image.new("RGB", (40, 30), (255, 255, 255)))
        self.assertEqual(len(features), len(VISUAL_OBSERVATIONS))
        np.testing.assert_allclose(features[:48], 1)
        car = 48 + CLASSES.index(2) * 5
        np.testing.assert_allclose(features[car:car + 5], [0.9, 0.4, 0.5, 0.6, 0.7])
        np.testing.assert_allclose(features[48:53], 0)  # no person detected

    def test_schema_network_and_legacy_compatibility(self):
        self.assertEqual(observations(), OBSERVATIONS)
        visual_size = len(observations(True))
        self.assertEqual(QNetwork()(torch.zeros(2, OBS_SIZE)).shape, (2, 13))
        self.assertEqual(QNetwork(visual_size)(torch.zeros(2, visual_size)).shape, (2, 13))
        self.assertEqual(ReplayBuffer(3, visual_size).obs.shape, (3, visual_size))
        self.assertIsNone(load_run_vision(".", {"observations": OBSERVATIONS}))
        with self.assertRaises(ValueError):
            load_run_vision(".", {"observations": OBSERVATIONS, "vision": {"type": "yolo11"}})

    def test_capture_replaces_stale_image_and_retries_partial_png(self):
        with tempfile.TemporaryDirectory() as directory:
            shots = os.path.join(directory, "ScreenShots", "RMCE01")
            os.makedirs(shots)
            path = os.path.join(shots, "bsl_frame.png")
            Image.new("RGB", (2, 2), "red").save(path)
            dolphin = mock.Mock()
            dolphin.exe = "dolphin-emu-nogui"
            dolphin.video = "Vulkan"
            dolphin.user_dir = directory
            dolphin.proc.poll.return_value = None
            def advance(frames, capture):
                self.assertEqual((frames, capture), (4, True))
                self.assertFalse(os.path.exists(path))
                Image.new("RGB", (2, 2), "blue").save(path)
            dolphin.pad.advance.side_effect = advance
            real_open = Image.open
            attempts = iter((False, True))
            def open_after_partial(filename):
                if not next(attempts):
                    raise SyntaxError("partial")
                return real_open(filename)
            with mock.patch("PIL.Image.open", side_effect=open_after_partial):
                image = ScreenshotCapture(dolphin).capture(4)
            self.assertEqual(image.getpixel((0, 0)), (0, 0, 255))

    def test_visual_replay_updates_double_dqn(self):
        torch.manual_seed(7)
        size = len(observations(True))
        replay = ReplayBuffer(8, size)
        for i in range(8):
            obs = np.full(size, i / 8, dtype=np.float32)
            steps = collections.deque([(obs, i % 13, 1.0)])
            replay.add(steps, obs + 0.1, race_over=False)
        q1, q2 = QNetwork(size), QNetwork(size)
        q2.load_state_dict(q1.state_dict())
        optimizer = torch.optim.Adam(q1.parameters(), lr=1e-3)
        before = q1.shared[0].weight.detach().clone()
        stats = train_step(q1, q2, optimizer, replay)
        self.assertTrue(all(np.isfinite(value) for value in stats))
        self.assertFalse(torch.equal(before, q1.shared[0].weight))


if __name__ == "__main__":
    unittest.main()