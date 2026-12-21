import base64
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import urlopen

from PIL import Image

from visual_monitor import make_handler, read_frame


class VisualMonitorTest(unittest.TestCase):
    def test_decodes_same_grayscale_pixels_as_agent(self):
        with tempfile.TemporaryDirectory() as user_dir:
            shots = os.path.join(user_dir, "ScreenShots", "RMCE01")
            os.makedirs(shots)
            path = os.path.join(shots, "bsl_frame.png")
            image = Image.new("RGB", (40, 30), (200, 70, 30))
            image.save(path)
            data = read_frame(user_dir)
            with Image.open(io.BytesIO(base64.b64decode(data["pixels"]))) as pixels:
                self.assertEqual(pixels.size, (8, 6))
                self.assertEqual(pixels.tobytes(), image.convert("L").resize((8, 6)).tobytes())
            self.assertEqual(read_frame(user_dir, data["version"]), {"version": data["version"]})

    def test_http_waits_for_complete_frame(self):
        with tempfile.TemporaryDirectory() as user_dir:
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(user_dir))
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                with urlopen(url) as response:
                    self.assertIn(b"Visual training monitor", response.read())
                with self.assertRaises(HTTPError) as error:
                    urlopen(url + "/frame")
                self.assertEqual(error.exception.code, 503)
                shots = os.path.join(user_dir, "ScreenShots", "RMCE01")
                os.makedirs(shots)
                path = os.path.join(shots, "bsl_frame.png")
                with open(path, "wb") as f:
                    f.write(b"incomplete PNG")
                with self.assertRaises(HTTPError) as error:
                    urlopen(url + "/frame")
                self.assertEqual(error.exception.code, 503)
                Image.new("RGB", (10, 10), "blue").save(path)
                with urlopen(url + "/frame") as response:
                    result = json.load(response)
                self.assertIn("frame", result)
                self.assertIn("pixels", result)
            finally:
                server.shutdown()
                thread.join()
                server.server_close()


if __name__ == "__main__":
    unittest.main()