import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

try:
    from plots.plot_trace_comparison import load_trace, plot_traces
except ModuleNotFoundError as exc:
    if exc.name != "matplotlib":
        raise
    load_trace = plot_traces = None


@unittest.skipIf(load_trace is None, "matplotlib is not installed")
class TraceComparisonTest(unittest.TestCase):
    def test_plot_uses_common_speed_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / "first.json", Path(tmp) / "second.json"]
            for path, speeds in zip(paths, [[-3, 10], [50, 115]]):
                path.write_text(json.dumps({"why": "stuck", "progress": 0.1, "return": 1,
                                            "trace": [{"pos": [i, 0, i], "speed": speed}
                                                      for i, speed in enumerate(speeds)]}))
            traces = [load_trace(path) for path in paths]
            output = Path(tmp) / "plot.png"
            from plots import plot_trace_comparison as module
            real_norm = module.Normalize
            with mock.patch.object(module, "Normalize", wraps=real_norm) as normalize:
                plot_traces(traces, output)
            normalize.assert_called_once_with(vmin=-3.0, vmax=115.0)
            with Image.open(output) as image:
                image.verify()

    def test_rejects_empty_and_nonfinite_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            path.write_text('{"trace": []}')
            with self.assertRaisesRegex(ValueError, "empty"):
                load_trace(path)
            path.write_text('{"trace": [{"pos": [0, 0, 0], "speed": NaN}]}')
            with self.assertRaisesRegex(ValueError, "invalid"):
                load_trace(path)


if __name__ == "__main__":
    unittest.main()