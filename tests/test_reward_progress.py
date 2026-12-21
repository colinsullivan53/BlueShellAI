import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

try:
    from plots.plot_reward_progress import load_points, plot_points
except ModuleNotFoundError as exc:
    if exc.name != "matplotlib":
        raise
    load_points = plot_points = None


@unittest.skipIf(load_points is None, "matplotlib is not installed")
class RewardProgressTest(unittest.TestCase):
    def test_filters_checkpoint_and_plots_every_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.csv"
            with path.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["step", "track", "episode", "progress_laps", "return", "why"])
                writer.writerows([[50000, "luigi_circuit", 0, 0.5, 10, "stuck"],
                                  [50000, "luigi_circuit", 1, 0.5, 10, "stuck"],
                                  [50000, "mario_circuit", 0, 3, 300, "finished"],
                                  [100000, "mario_circuit", 0, 1, 50, "timeout"]])
            points = load_points(path, 50000)
            self.assertEqual(len(points["luigi_circuit"]), 2)
            self.assertEqual(points["mario_circuit"], [(3, 300, "finished")])
            output = Path(tmp) / "plots" / "scatter.png"
            plot_points(points, 50000, output)
            with Image.open(output) as image:
                image.verify()
            with self.assertRaisesRegex(ValueError, "no evaluation rows"):
                load_points(path, 123)

    def test_rejects_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.csv"
            path.write_text("step,track,episode,progress_laps,return,why\n50000,track,0,nan,1,error\n")
            with self.assertRaisesRegex(ValueError, "finite"):
                load_points(path, 50000)


if __name__ == "__main__":
    unittest.main()