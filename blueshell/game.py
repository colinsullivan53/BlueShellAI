import math
import os
import random
import shutil
import time

from blueshell.dolphin import Dolphin
from blueshell.mkwii import MKWii
from blueshell.track import Track
from blueshell import config

class MKWiiEnv:
    n_actions = len(config.ACTIONS)

    # def __init__(self, iso, frame_skip=4, max_frames=60 * 180, stuck_frames=180, **dolphin_kwargs):
    # track_csv: track racing line CSV; by default tracks/<track>.csv for the save state's track
    # save_state: one save state, or a list (one per track) to play a random one of them each episode
    #   (a list needs the Linux pipe pad: the Windows pad can only load slot 1)
    # max_frames: episode time limit; 300 s because harder tracks take 190-255 s to finish
    def __init__(self, iso, frame_skip=4, max_frames=60 * 300, stuck_frames=180, track_csv=None, **dolphin_kwargs):
        self.frame_skip = frame_skip
        self.max_frames = max_frames
        self.stuck_frames = stuck_frames    # quit after frames without progress
        save_states = dolphin_kwargs.get("save_state") or []
        if isinstance(save_states, str):
            save_states = [save_states]
        if track_csv:
            self.tracks = [Track(track_csv)]
        elif save_states:
            self.tracks = [Track.for_save_state(state) for state in save_states]
        else:
            raise ValueError("MKWiiEnv needs save_state or track_csv to load the track racing line")
        self.track = self.tracks[0]   # the track being played this episode

        # Dolphin copies the first save state into slot 1; the others go in slots 2, 3, ...
        dolphin_kwargs["save_state"] = save_states[0] if save_states else None
        self.dolphin = Dolphin(iso, **dolphin_kwargs).start()
        for slot, state in enumerate(save_states[1:], start=2):
            game_id = os.path.splitext(os.path.basename(state))[0]   # RMCE01.s01 -> RMCE01
            shutil.copyfile(state, os.path.join(self.dolphin.user_dir, "StateSaves", f"{game_id}.s{slot:02d}"))

        self.pad = self.dolphin.pad
        self.game = MKWii(self.dolphin.memory)
        self.pad.read_frame = self.game.frame    

        self.held = set()
        self.last = None
        self.start_frame = None
        self.progress_frame = None

        self._wait_for_race()
        self.pad.pause()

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

        # angles to the racing line at fixed distances ahead, and how far the kart is to the side of it
        angles, offset = self.track.lookahead(state["pos"], fx, fz, config.LOOKAHEAD_DISTANCES)
        track_features = [angle / math.pi for angle in angles]   # [-1, 1], + = left
        track_features.append(max(-1.0, min(1.0, offset / config.OFFSET_SCALE)))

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

    def step(self, action):
        self._apply(action)
        self.pad.advance(self.frame_skip)

        state = self.game.state()
        if state is None:
            return self._observe(self.last), 0.0, True, {"error": "left race", "why": "error", "progress": 0.0}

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
        return self._observe(state), reward, done, info

    def reset(self):
        self._release_everything()
        # this episode's track: slot k holds the save state of self.tracks[k - 1]
        slot = random.randint(1, len(self.tracks))
        self.track = self.tracks[slot - 1]
        self.pad.load_state(slot)
        self.track.reset()   # the kart jumped back to the start: find it on the racing line again

        state = self.game.state()
        if state is None:
            raise RuntimeError("reset: not in a race after loading the save state")

        self.start_frame = state["frame"]
        self.progress_frame = state["frame"]
        self.last = state
        return self._observe(state)

    def close(self):
        self.dolphin.stop()
