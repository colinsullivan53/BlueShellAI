import csv
import os
import tempfile
import unittest

from PIL import Image

try:
    from plots.plot_experiment import evaluation_figure, evaluation_series, training_figures
except ModuleNotFoundError as exc:
    if exc.name != "matplotlib":
        raise
    evaluation_figure = evaluation_series = training_figures = None


@unittest.skipIf(evaluation_series is None, "matplotlib is not installed")
class ExperimentPlotsTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"step": "100", "track": "luigi_circuit", "trained_on": "1", "why": "finished",
             "progress_laps": "3", "finish_time_s": "120", "return": "25", "mean_speed": "80", "offroad_frac": "0.1"},
            {"step": "100", "track": "luigi_circuit", "trained_on": "1", "why": "timeout",
             "progress_laps": "2", "finish_time_s": "", "return": "10", "mean_speed": "60", "offroad_frac": "0.2"},
            {"step": "100", "track": "mario_circuit", "trained_on": "0", "why": "error",
             "progress_laps": "1", "finish_time_s": "", "return": "5", "mean_speed": "40", "offroad_frac": "0.3"},
        ]

    def test_seen_unseen_rates_and_finish_only_times(self):
        progress = evaluation_series(self.rows, "progress_laps")
        self.assertEqual(progress["luigi_circuit"]["points"], [(100.0, 2.5)])
        self.assertTrue(progress["luigi_circuit"]["trained"])
        self.assertFalse(progress["mario_circuit"]["trained"])
        self.assertEqual(evaluation_series(self.rows, "finish_rate")["luigi_circuit"]["points"], [(100.0, 0.5)])
        self.assertEqual(evaluation_series(self.rows, "error_rate")["mario_circuit"]["points"], [(100.0, 1.0)])
        self.assertEqual(evaluation_series(self.rows, "finish_time_s")["luigi_circuit"]["points"], [(100.0, 120.0)])
        self.assertEqual(evaluation_series(self.rows, "finish_time_s")["mario_circuit"]["points"], [])

    def test_plots_with_synthetic_data_and_missing_logs(self):
        with tempfile.TemporaryDirectory() as path:
            with open(os.path.join(path, "eval.csv"), "w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=self.rows[0].keys())
                writer.writeheader()
                writer.writerows(self.rows)
            training_figures(path, path)
            evaluation_figure(path, path)
            for name in ("training_loss.png", "training_episodes.png", "generalization.png"):
                with Image.open(os.path.join(path, name)) as image:
                    image.verify()


if __name__ == "__main__":
    unittest.main()