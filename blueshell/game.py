import math
import time

from blueshell.dolphin import Dolphin
from blueshell.mkwii import MKWii
from blueshell.track import Track
from blueshell import config

class MKWiiEnv:
    n_actions = len(config.ACTIONS)

    # def __init__(self, iso, frame_skip=4, max_frames=60 * 180, stuck_frames=180, **dolphin_kwargs):
    # track_csv: track checkpoint CSV; by default tracks/<track>.csv for the save state's track
    def __init__(self, iso, frame_skip=4, max_frames=60 * 180, stuck_frames=180, track_csv=None,
                 vision=None, **dolphin_kwargs):
        self.frame_skip = frame_skip
        self.max_frames = max_frames
        self.stuck_frames = stuck_frames    # quit after frames without progress
        self.vision = vision
        if vision is not None and frame_skip < 2:
            raise ValueError("Visual observations require frame_skip >= 2")
        if track_csv:
            self.track = Track(track_csv)
        elif dolphin_kwargs.get("save_state"):
            self.track = Track.for_save_state(dolphin_kwargs["save_state"])
        else:
            raise ValueError("MKWiiEnv needs save_state or track_csv to load the track checkpoints")

        self.dolphin = Dolphin(iso, **dolphin_kwargs).start()
        self.pad = self.dolphin.pad
        self.capture = None
        if vision is not None:
            from blueshell.vision import ScreenshotCapture
            try:
                self.capture = ScreenshotCapture(self.dolphin)
            except Exception:
                self.dolphin.stop()
                raise
        self.game = MKWii(self.dolphin.memory)
        self.pad.read_frame = self.game.frame    

        self.held = set()
        self.last = None
        self.start_frame = None
        self.progress_frame = None

        try:
            self._wait_for_race()
            self.pad.pause()
        except BaseException:
            self.dolphin.stop()
            raise

    def _wait_for_race(self, timeout=60.0): 
        deadline = time.time() + timeout
        first_frame = None

        while time.time() < deadline:
            state = self.game.state()
            if state is not None:
                if first_frame is None:
                    first_frame = state["frame"]
                elif state["frame"] > first_frame + 10:
                    return
            time.sleep(0.05)

        raise RuntimeError("game never reached a running race (is the save state at a race?)")

    # turn raw state into agent state
    def _observe(self, state):
        # [-1, 1]
        x, y, z = state["pos"]
        vx, vy, vz = state["vel"]
        fx, fy, fz = state["facing"]

        # velocity relative to the kart: along its (ground-flattened) facing, and sideways to it
        norm = math.hypot(fx, fz) or 1.0
        v_forward = (vx * fx + vz * fz) / norm
        v_side = (vx * fz - vz * fx) / norm

        # distance + angle to the next few track checkpoints, from the CSV and the game's checkpoint id
        track_features = []
        for distance, angle in self.track.lookahead(state["checkpoint"], x, z, fx, fz, config.TRACK_LOOKAHEAD):
            track_features += [distance / config.CHECKPOINT_DIST_SCALE, angle / math.pi]   # angle in [-1, 1], + = left

        return [
            state["speed"] / 100,
            # state["completion"] % 1.0,   # old: lap_frac; a given value is a different place on each track
            # x / 10000,                   # old: absolute world position/velocity/facing
            # y / 10000,
            # z / 10000,
            # vx / 100,
            # vy / 100,
            # vz / 100,
            # fx,
            # fy,
            # fz,
            v_forward / 100,
            v_side / 100,
            vy / 100,
            float(state["offroad"]),
            float(state["airborne"]),
            state["drift_state"] / 2,
            state["mt_charge"] / 270,
            min(state["mt_boost"], 60) / 60,
            min(state["mushroom_boost"], 90) / 90,
            float(state["wrong_way"]),
            max(state["item_count"], 0) / 3,
        ] + track_features

    def _reward(self, progress, finish_time, state):
        reward = progress * config.REWARD_PER_LAP - config.STEP_PENALTY
        reward -= config.WRONG_WAY_PENALTY * state["wrong_way"]
        if state ["mt_boost"] > 0 and self.last["mt_boost"] == 0:
            reward += config.MT_BONUS 
        if finish_time is not None:
            reward += max(0, config.FINISH_PAR - finish_time)
        return reward

    def _apply(self, action):
        buttons, stick_x = config.ACTIONS[action]

        for button in self.held - buttons:
            self.pad.release(button)
        for button in buttons - self.held:
            self.pad.press(button)
        self.held = set(buttons)

        self.pad.stick(stick_x, 0.0)
        self.pad.flush()

    def _release_everything(self):
        for button in list(self.held):
            self.pad.release(button)
        self.held = set()
        self.pad.stick(0, 0)
        self.pad.flush()

    def _observation_with_image(self, state, image):
        obs = self._observe(state)
        if image is not None:
            try:
                obs += self.vision.encode(image)
            finally:
                image.close()
        return obs

    def step(self, action):
        self._apply(action)
        if self.capture:
            image = self.capture.capture(self.frame_skip)
        else:
            self.pad.advance(self.frame_skip)
            image = None

        state = self.game.state()
        if state is None:
            obs = self._observation_with_image(self.last, image)
            return obs, 0.0, True, {"error": "left race", "why": "error", "progress": 0.0}

        progress = state["completion_max"] - self.last["completion_max"]   # laps
        if progress > 0 or state["stage"] < 2:   
            self.progress_frame = state["frame"]

        frames_without_progress = state["frame"] - self.progress_frame
        frames_this_episode = state["frame"] - self.start_frame

        if state["finished"]:
            why = "finished"
        elif frames_without_progress > self.stuck_frames:
            why = "stuck"
        elif frames_this_episode > self.max_frames:
            why = "timeout"
        else:
            why = None

        if why == "finished":
            state["finish_time"] = self.game.finish_time()
        reward = self._reward(progress, state.get("finish_time"), state)

        self.last = state
        done = why is not None
        info = dict(state)
        info["why"] = why
        info["progress"] = progress
        return self._observation_with_image(state, image), reward, done, info

    def reset(self):
        self._release_everything()
        self.pad.load_state()

        # A screenshot requires a further frame boundary to flush the GPU readback.
        image = self.capture.capture(2) if self.capture else None

        state = self.game.state()
        if state is None:
            if image is not None:
                image.close()
            raise RuntimeError("reset: not in a race after loading the save state")

        self.start_frame = state["frame"]
        self.progress_frame = state["frame"]
        self.last = state
        return self._observation_with_image(state, image)

    def close(self):
        self.dolphin.stop()
