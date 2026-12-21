#!/usr/bin/env python3
"""Record one greedy Luigi Circuit episode alongside the visual inputs it uses."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

from blueshell.dolphin import default_user_dir
from blueshell.game import MKWiiEnv
from blueshell.vision import CLASSES, file_sha256, load_run_vision, observations
from evaluate import load_act
from play import run_episode

ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / "runs/luigi-vision-20261221-140824-2146817"
CLASS_NAMES = ("person", "bicycle", "car", "motorcycle", "bus", "truck")
PANEL_SIZE = (480, 360)
VIDEO_SIZE = (960, 400)


def comparison_frame(image, features):
    """Draw the same RGB image and exact visual features returned to the policy."""
    values = np.asarray(features, dtype=np.float32)
    if values.shape != (48 + len(CLASSES) * 5,):
        raise ValueError("unexpected visual feature size")
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    width, height = annotated.size
    found = 0
    for name, (confidence, x, y, w, h) in zip(CLASS_NAMES, values[48:].reshape(-1, 5)):
        if confidence <= 0:
            continue
        found += 1
        xy = (max(0, int((x - w / 2) * width)), max(0, int((y - h / 2) * height)),
              min(width - 1, int((x + w / 2) * width)), min(height - 1, int((y + h / 2) * height)))
        draw.rectangle(xy, outline="lime", width=3)
        draw.text((xy[0] + 2, xy[1] + 2), f"{name} {confidence:.2f}", fill="black", stroke_width=2, stroke_fill="white")
    if not found:
        draw.text((8, 8), "No retained detections", fill="black", stroke_width=2, stroke_fill="white")

    gray = Image.fromarray(np.rint(np.clip(values[:48], 0, 1).reshape(6, 8) * 255).astype(np.uint8))
    gray = gray.resize(PANEL_SIZE, resample=Image.Resampling.NEAREST).convert("RGB")
    result = Image.new("RGB", VIDEO_SIZE, "white")
    for index, panel in enumerate((annotated, gray)):
        result.paste(ImageOps.contain(panel.convert("RGB"), PANEL_SIZE),
                     (index * PANEL_SIZE[0], 40))
    titles = ("YOLO: retained policy detections", "POLICY INPUT: grayscale 8 x 6")
    label = ImageDraw.Draw(result)
    for index, title in enumerate(titles):
        label.text((index * PANEL_SIZE[0] + 8, 12), title, fill="black")
    return result


class VideoWriter:
    def __init__(self, path, fps):
        executable = shutil.which("ffmpeg")
        if not executable:
            raise RuntimeError("ffmpeg is required to record MP4 video")
        self.stderr = tempfile.TemporaryFile(mode="w+")
        try:
            self.process = subprocess.Popen(
                [executable, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{VIDEO_SIZE[0]}x{VIDEO_SIZE[1]}", "-r", str(fps), "-i", "-", "-an",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE, stderr=self.stderr)
        except BaseException:
            self.stderr.close()
            raise
        self.frames = 0

    def write(self, image):
        self.process.stdin.write(image.tobytes())
        self.frames += 1

    def close(self):
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            code = self.process.wait()
            self.stderr.seek(0)
            error = self.stderr.read().strip()
            if code:
                raise RuntimeError(f"ffmpeg exited with status {code}: {error}")
            if not self.frames:
                raise RuntimeError("no video frames were recorded")
        finally:
            self.stderr.close()


class RecordingVision:
    """Record each image and the exact features from its one detector inference."""
    def __init__(self, vision, writer, example_path=None, example_frame=150):
        self.vision = vision
        self.writer = writer
        self.example_path = example_path
        self.example_frame = example_frame
        self.frame_index = 0

    def encode(self, image):
        features = self.vision.encode(image)
        frame = comparison_frame(image, features)
        try:
            self.writer.write(frame)
            if self.example_path is not None and self.frame_index in (0, self.example_frame):
                frame.save(self.example_path)
            self.frame_index += 1
        finally:
            frame.close()
        return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, help="run containing config and detector weights")
    parser.add_argument("--weights", type=Path, help="DQN checkpoint (default: RUN_DIR/latest.pt)")
    parser.add_argument("--game", type=Path, default=ROOT / "RMCE01.wbfs")
    parser.add_argument("--state", type=Path, default=ROOT / "track_files/luigi_circuit/go/RMCE01.s01")
    parser.add_argument("--out", type=Path, help="new output directory (must not already exist)")
    parser.add_argument("--vision-device", default="cpu")
    parser.add_argument("--max-frames", type=int, default=60 * 180)
    args = parser.parse_args()
    if args.max_frames < 1:
        parser.error("--max-frames must be positive")
    run_dir = args.run_dir.resolve()
    weights = (args.weights or run_dir / "latest.pt").resolve()
    with (run_dir / "config.json").open() as source:
        config = json.load(source)
    if not config.get("vision"):
        parser.error("the selected run must have a visual model and detector configuration")
    if not weights.is_file() or not args.game.is_file() or not args.state.is_file():
        parser.error("checkpoint, game image, and save state must exist")
    if not shutil.which("ffmpeg"):
        parser.error("ffmpeg is required to record MP4 video")
    out = args.out or run_dir / "recordings" / datetime.now().strftime("luigi-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    # Snapshot the checkpoint so concurrent publication of latest.pt cannot change provenance.
    snapshot = out / "policy.pt"
    shutil.copyfile(weights, snapshot)
    torch.set_num_threads(2)
    vision = load_run_vision(str(run_dir), config, args.vision_device)
    act = load_act(str(snapshot), len(observations(True)))
    # Agent steps normally advance four 60 Hz frames; video contains one sampled image per decision.
    frame_skip = 4
    fps = 60 / frame_skip
    writer = VideoWriter(out / "comparison.mp4", fps)
    env = None
    try:
        env = MKWiiEnv(str(args.game), save_state=str(args.state), speed=0,
                       user_dir=f"{default_user_dir()}-record-{os.getpid()}",
                       video=config["vision"]["backend"],
                       vision=RecordingVision(vision, writer, out / "comparison_example.png"),
                       frame_skip=frame_skip, max_frames=args.max_frames)
        result = run_episode(env, act)
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            if sys.exc_info()[0] is None:
                writer.close()
            else:
                try:
                    writer.close()
                except Exception as exc:
                    print(f"Video finalization also failed: {exc}", file=sys.stderr)
    result.update({"checkpoint_source": str(weights), "checkpoint_snapshot": snapshot.name,
                   "checkpoint_sha256": file_sha256(snapshot), "run_dir": str(run_dir),
                   "vision_weights_sha256": config["vision"]["sha256"], "state": str(args.state),
                   "fps": fps, "video_frames": writer.frames, "frame_skip": frame_skip,
                   "video_note": "One screenshot per policy observation, including reset; approximately one-frame image lag; no audio."})
    with (out / "summary.json").open("w") as target:
        json.dump(result, target, indent=2)
    print(f"{result['why']}: progress {result['progress']:.3f} laps, reward {result['return']:.3f}, "
          f"finish {result['finish_time']}; video: {out / 'comparison.mp4'}", flush=True)


if __name__ == "__main__":
    main()