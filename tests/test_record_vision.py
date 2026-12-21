import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from record_vision import RecordingVision, VideoWriter, comparison_frame


class RecordVisionTest(unittest.TestCase):
    def test_exact_features_are_used_and_passed_through(self):
        features = [i / 47 for i in range(48)] + [0.0] * 30
        features[48 + 2 * 5:48 + 3 * 5] = [0.9, 0.5, 0.5, 0.5, 0.5]
        original = Image.new("RGB", (480, 360), "blue")
        vision = mock.Mock()
        vision.encode.return_value = features
        writer = mock.Mock()
        returned = RecordingVision(vision, writer).encode(original)
        self.assertIs(returned, features)
        vision.encode.assert_called_once_with(original)
        writer.write.assert_called_once()
        panel = comparison_frame(original, features)
        self.assertEqual(panel.size, (960, 400))
        self.assertEqual(panel.getpixel((10, 50)), (0, 0, 255))
        self.assertEqual(panel.getpixel((120, 40 + 90)), (0, 255, 0))
        self.assertEqual(panel.getpixel((480 + 5, 45)), (0, 0, 0))
        self.assertEqual(panel.getpixel((480 + 479, 399)), (255, 255, 255))
        self.assertEqual(panel.getpixel((0, 0)), (255, 255, 255))
        header = np.asarray(panel.crop((0, 0, 960, 40)))
        self.assertTrue(np.any(np.all(header < 200, axis=2)))
        panel.close()

    def test_rejects_wrong_feature_shape(self):
        with self.assertRaisesRegex(ValueError, "feature size"):
            comparison_frame(Image.new("RGB", (10, 10)), [0.0] * 77)

    def test_saves_first_frame_then_representative_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.png"
            vision = mock.Mock()
            vision.encode.return_value = [0.0] * 78
            recorder = RecordingVision(vision, mock.Mock(), path, example_frame=2)
            recorder.encode(Image.new("RGB", (480, 360), "red"))
            with Image.open(path) as image:
                self.assertEqual(image.getpixel((300, 200)), (255, 0, 0))
            recorder.encode(Image.new("RGB", (480, 360), "green"))
            with Image.open(path) as image:
                self.assertEqual(image.getpixel((300, 200)), (255, 0, 0))
            recorder.encode(Image.new("RGB", (480, 360), "blue"))
            with Image.open(path) as image:
                self.assertEqual(image.getpixel((300, 200)), (0, 0, 255))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg unavailable")
    def test_mp4_encoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.mp4"
            writer = VideoWriter(path, 15)
            frame = comparison_frame(Image.new("RGB", (320, 240)), np.zeros(78))
            writer.write(frame)
            writer.write(frame)
            frame.close()
            writer.close()
            probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                    "-show_entries", "stream=width,height,nb_frames,r_frame_rate",
                                    "-of", "default=noprint_wrappers=1", str(path)],
                                   check=True, capture_output=True, text=True).stdout
            self.assertIn("width=960", probe)
            self.assertIn("height=400", probe)
            self.assertIn("nb_frames=2", probe)
            self.assertIn("r_frame_rate=15/1", probe)


if __name__ == "__main__":
    unittest.main()