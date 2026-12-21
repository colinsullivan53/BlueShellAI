"""View the latest visual-training screenshot without changing the training process."""
import argparse
import base64
import glob
import io
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from PIL import Image, UnidentifiedImageError

from blueshell.dolphin import default_user_dir


PAGE = b"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BlueShell | Visual monitor</title><style>
* { box-sizing: border-box; } body { margin: 0; background: #0b101b; color: #eaf0fa; font: 15px system-ui, sans-serif; }
main { max-width: 1200px; margin: auto; padding: 38px 24px; } header { display: flex; justify-content: space-between; gap: 20px; align-items: center; flex-wrap: wrap; margin-bottom: 32px; }
.brand { color: #7fb1ff; font-weight: 750; letter-spacing: .14em; font-size: 12px; } h1 { font-size: clamp(26px, 4vw, 36px); letter-spacing: -.03em; margin: 8px 0 0; }
.badge { border: 1px solid #2b3c58; color: #b6c8e5; border-radius: 999px; padding: 9px 14px; font-size: 13px; }
.grid { display: grid; grid-template-columns: minmax(0, 2fr) minmax(240px, 1fr); gap: 20px; }
.panel { background: #141d2c; border: 1px solid #29364a; border-radius: 16px; overflow: hidden; }
.panel h2 { font-size: 15px; margin: 0; padding: 18px 20px; } .viewport { display: grid; place-items: center; aspect-ratio: 4 / 3; background: #080c13; position: relative; }
.viewport img { width: 100%; height: 100%; object-fit: contain; } .pixel img { image-rendering: pixelated; width: min(80%, 320px); height: auto; }
.placeholder { position: absolute; text-align: center; padding: 20px; color: #8290a7; } .panel p { color: #a7b5ca; line-height: 1.55; margin: 0; padding: 16px 20px 20px; font-size: 13px; }
footer { color: #8393a9; margin-top: 20px; line-height: 1.6; font-size: 13px; } code { color: #b9d1ff; }
@media (max-width: 740px) { .grid { grid-template-columns: 1fr; } main { padding: 24px 16px; } }
</style></head><body><main><header><div><div class="brand">BLUESHELL AI</div><h1>Visual training monitor</h1></div><div class="badge" id="status" role="status">Waiting for a frame</div></header>
<div class="grid"><section class="panel"><h2>Rendered source frame</h2><div class="viewport"><span class="placeholder" id="waiting">Start training with --vision to receive frames.</span><img id="frame" alt="Latest rendered Mario Kart frame" hidden></div><p>The latest captured screenshot supplied to the visual encoder. Preview may skip frames.</p></section>
<section class="panel"><h2>DQN pixel input</h2><div class="viewport pixel"><span class="placeholder" id="waiting-pixels">Waiting for a frame</span><img id="pixels" alt="Eight by six grayscale visual observation" hidden></div><p>The actual 8 &times; 6 grayscale pixel features, enlarged for display.</p></section></div>
<footer>YOLO also extracts object-detection features from the source image; detections are not shown here. Images are captured asynchronously and may lag game state. This monitor does not alter training.</footer>
</main><script>
let lastVersion = '', lastUpdate = 0;
async function update() {
  try {
    const response = await fetch('/frame?version=' + encodeURIComponent(lastVersion), {cache: 'no-store'});
    if (response.ok) {
      const data = await response.json();
      if (data.version !== lastVersion) {
        lastVersion = data.version; lastUpdate = Date.now() - Math.max(0, data.age * 1000);
        for (const [id, value] of [['frame', data.frame], ['pixels', data.pixels]]) {
          const image = document.getElementById(id); image.src = 'data:image/png;base64,' + value; image.hidden = false;
        }
        document.getElementById('waiting').hidden = true; document.getElementById('waiting-pixels').hidden = true;
      }
    }
  } catch (e) { /* Keep the last complete frame if the server is temporarily unreachable. */ }
  document.getElementById('status').textContent = !lastUpdate ? 'Waiting for a frame' :
    Date.now() - lastUpdate < 5000 ? 'Receiving frames' : 'No recent frames \\u2014 showing last frame';
  setTimeout(update, 300);
}
update();
</script></body></html>"""


def read_frame(user_dir, known_version=""):
    """Return a complete screenshot and the exact 8x6 pixel input, or None while writing."""
    pattern = os.path.join(user_dir, "ScreenShots", "*", "bsl_frame.png")
    # There is normally one game ID. Prefer the most recently modified if there are more.
    candidates = []
    for path in glob.glob(pattern):
        try:
            stat = os.stat(path)
            candidates.append((stat.st_mtime_ns, stat.st_size, path))
        except FileNotFoundError:
            pass
    if not candidates:
        return None
    latest, size, path = max(candidates)
    if known_version and known_version == f"{latest}-{size}":
        return {"version": known_version}
    try:
        with open(path, "rb") as f:
            before = os.fstat(f.fileno())
            data = f.read()
            after = os.fstat(f.fileno())
        if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
            return None
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            pixels = image.convert("RGB").convert("L").resize((8, 6))
        output = io.BytesIO()
        pixels.save(output, format="PNG")
        return {"version": f"{after.st_mtime_ns}-{after.st_size}",
            "age": max(0, time.time() - after.st_mtime),
                "frame": base64.b64encode(data).decode("ascii"),
                "pixels": base64.b64encode(output.getvalue()).decode("ascii")}
    except (OSError, EOFError, SyntaxError, UnidentifiedImageError):
        return None


def make_handler(user_dir):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            path = url.path
            if path == "/":
                status, content_type, body = 200, "text/html; charset=utf-8", PAGE
            elif path == "/frame":
                version = parse_qs(url.query).get("version", [""])[0]
                frame = read_frame(user_dir, version)
                status = 200 if frame else 503
                content_type = "application/json"
                body = json.dumps(frame or {"error": "waiting for a complete frame"}).encode()
            else:
                self.send_error(404)
                return
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass  # The browser polls frequently.

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Preview screenshots produced by visual training")
    parser.add_argument("--env", type=int, default=0, help="training environment index (default: 0)")
    parser.add_argument("--user-dir", help="exact Dolphin user directory (overrides --env)")
    parser.add_argument("--port", type=int, default=8765, help="local HTTP port (default: 8765)")
    args = parser.parse_args()
    if args.env < 0:
        parser.error("--env must be non-negative")
    user_dir = os.path.abspath(os.path.expanduser(args.user_dir or f"{default_user_dir()}-train{args.env}"))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(user_dir))
    print(f"Monitoring {user_dir}", flush=True)
    print(f"Open http://127.0.0.1:{server.server_port}/ (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()