"""Optional, compact visual observations from rendered Dolphin screenshots."""
import glob
import hashlib
import os
import threading
import time

import numpy as np

from blueshell.config import OBSERVATIONS

# COCO classes: pretrained detections are experimental on Mario Kart imagery.
CLASSES = (0, 1, 2, 3, 5, 7)  # person, bicycle, car, motorcycle, bus, truck
VISUAL_OBSERVATIONS = (
    [f"pixel_gray_{y}_{x}" for y in range(6) for x in range(8)]
    + [f"yolo_c{cls}_{part}" for cls in CLASSES
       for part in ("confidence", "x", "y", "width", "height")]
)


def observations(visual=False):
    return OBSERVATIONS + VISUAL_OBSERVATIONS if visual else OBSERVATIONS


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_run_vision(run_dir, run_config, device="cpu"):
    """Recreate exactly the visual feature schema and weights saved with a run."""
    settings = run_config.get("vision")
    names = observations(bool(settings))
    if run_config.get("observations") != names:
        raise ValueError("Run observation schema does not match this version of BlueShell")
    if not settings:
        return None
    if settings.get("type") != "yolo11" or settings.get("imgsz") != 320:
        raise ValueError("Unsupported visual feature configuration")
    path = os.path.join(run_dir, settings["weights"])
    if file_sha256(path) != settings.get("sha256"):
        raise ValueError("YOLO weights do not match the saved run configuration")
    return YOLOVision(path, device)


class YOLOVision:
    """Frozen YOLO detections plus low-resolution pixels; safe to share across threads."""

    def __init__(self, weights, device="cpu"):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Visual observations require ultralytics and pillow; "
                               "install the optional vision dependencies") from exc
        self.model = YOLO(weights)
        self.device = device
        self.lock = threading.Lock()

    def encode(self, image):
        # A small grayscale image retains track information even when COCO finds nothing.
        pixels = np.asarray(image.convert("L").resize((8, 6)), dtype=np.float32).reshape(-1) / 255.0
        with self.lock:
            result = self.model.predict(image, imgsz=320, conf=0.1, device=self.device, verbose=False)[0]
        features = np.zeros((len(CLASSES), 5), dtype=np.float32)
        boxes = result.boxes
        if boxes is not None and len(boxes):
            classes = boxes.cls.cpu().numpy().astype(int)
            confidences = boxes.conf.cpu().numpy()
            coords = boxes.xywhn.cpu().numpy()
            for i, cls in enumerate(CLASSES):
                matches = np.flatnonzero(classes == cls)
                if matches.size:
                    best = matches[np.argmax(confidences[matches])]
                    features[i] = [confidences[best], *coords[best]]
        return np.concatenate((pixels, features.reshape(-1))).tolist()


class ScreenshotCapture:
    """Wait for a fully written screenshot from the patched Dolphin control pipe."""

    def __init__(self, dolphin, timeout=15):
        if os.name == "nt" or "nogui" not in os.path.basename(dolphin.exe):
            raise ValueError("Visual observations require the patched Linux dolphin-emu-nogui")
        if dolphin.video.lower() == "null":
            raise ValueError("The Null backend cannot render screenshots; use Vulkan")
        self.dolphin = dolphin
        self.timeout = timeout
        self.pattern = os.path.join(dolphin.user_dir, "ScreenShots", "*", "bsl_frame.png")

    def capture(self, frames):
        from PIL import Image, UnidentifiedImageError

        if frames < 2:
            raise ValueError("Visual capture requires frame_skip >= 2")
        for path in glob.glob(self.pattern):
            os.remove(path)
        self.dolphin.pad.advance(frames, capture=True)
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            for path in glob.glob(self.pattern):
                try:
                    with Image.open(path) as image:
                        image.load()
                        return image.convert("RGB")
                except (OSError, EOFError, SyntaxError, UnidentifiedImageError):
                    pass  # Dolphin may still be writing the PNG.
            if self.dolphin.proc.poll() is not None:
                raise RuntimeError(f"Dolphin exited while capturing a frame; see {self.dolphin.log_path}")
            time.sleep(0.01)
        raise RuntimeError("Dolphin did not write a screenshot. Rebuild the patched headless Dolphin "
                           "and check Vulkan/GPU support; "
                           f"see {self.dolphin.log_path}")