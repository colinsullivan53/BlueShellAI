# Double DQN (dueling, n-step) on Luigi Circuit time trial, N_ENVS Dolphins in parallel
# python3 train.py GAME STATE [--steps N] [--out DIR] [--seed S]
# (old usage line) # python3 agent.py GAME STATE
#
# Files written to --out:
#   config.json      everything needed to reproduce / label the run (hyperparameters, actions,
#                    observations, reward constants, seed, git commit, host)
#   log.csv          one row per finished training episode (see EPISODE_COLUMNS below)
#   train_stats.csv  one row every STATS_EVERY gradient updates (see STATS_COLUMNS below)
#   model_<step>.pt  checkpoints every SAVE_EVERY steps (evaluate them with evaluate.py)
#   latest.pt        most recent weights
import argparse
import collections
import concurrent.futures
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from blueshell import config
from blueshell.config import ACTIONS, OBSERVATIONS
from blueshell.dolphin import default_user_dir
from blueshell.game import MKWiiEnv

N_ENVS = 3                     # Dolphins running at once
TOTAL_STEPS = 3_000_000        # ~9 hours
GAMMA = 0.99
N_STEP = 3
BATCH_SIZE = 256
LEARNING_RATE = 1e-4
REPLAY_SIZE = 500_000
LEARNING_STARTS = 10_000
TARGET_UPDATE_EVERY = 2_000
EPSILON_END = 0.05
EPSILON_DECAY_STEPS = 500_000
SAVE_EVERY = 50_000
STATS_EVERY = 1_000            # gradient updates averaged into each train_stats.csv row

OBS_SIZE = len(OBSERVATIONS)
N_ACTIONS = len(ACTIONS)
RANDOM_ACTIONS = [i for i, (buttons, _) in enumerate(ACTIONS) if "L" not in buttons] 
training_clock = time.monotonic


def action_name(index):
    # readable column name for an action, e.g. ({"A", "R"}, -1.0) -> "act_AR_-1.0"
    buttons, stick_x = ACTIONS[index]
    return f"act_{''.join(sorted(buttons)) or 'none'}_{stick_x:+.1f}"


# ---- log.csv: one row per training episode -------------------------------------------------
EPISODE_COLUMNS = [
    "step",            # total env steps (all Dolphins combined) when the episode ended
    "wall_time_s",     # seconds since training started
    "episode",         # episode number, counting all Dolphins
    "env_id",          # which Dolphin (0..N_ENVS-1) played the episode
    "why",             # how it ended: finished / stuck / timeout / error
    "progress_laps",   # laps of track covered (3.0 = full race)
    "return",          # undiscounted sum of rewards: what the agent is optimising
    "length_steps",    # agent steps in the episode (each step = frame_skip game frames)
    "finish_time_s",   # in-game race time if it finished, else empty
    "lap1_s", "lap2_s", "lap3_s",   # time of each completed lap (not cumulative), else empty
    "mean_speed",      # average kart speed (game units, ~80-90 is full speed on road)
    "max_speed",       # top speed reached (above normal max = boosting)
    "offroad_frac",    # fraction of steps on grass/dirt
    "airborne_frac",   # fraction of steps with no wheel on the ground
    "wrong_way_frac",  # fraction of steps with the game's wrong-way flag set
    "drift_frac",      # fraction of steps spent drifting (drift_state > 0)
    "mini_turbos",     # mini-turbo boosts fired (shows whether it learned drift boosting)
    "mushrooms_used",  # mushroom boosts used (time trial gives 3)
    "epsilon",         # exploration rate at the end of the episode
] + [action_name(a) for a in range(N_ACTIONS)]  # fraction of steps each action was chosen

# ---- train_stats.csv: one row per STATS_EVERY gradient updates ------------------------------
STATS_COLUMNS = [
    "step",            # total env steps at the time of the row
    "wall_time_s",     # seconds since training started
    "updates",         # gradient updates done so far
    "episodes",        # episodes finished so far
    "epsilon",         # current exploration rate
    "loss",            # mean Huber (smooth L1) TD loss over the window
    "td_error",        # mean |Q(s,a) - target| over the window
    "mean_q",          # mean of max_a Q(s,a) on sampled batches: value estimate, should rise then level off
    "max_q",           # largest Q value seen in the window: watch for divergence
    "grad_norm",       # mean gradient norm before clipping (clip is 10.0)
    "replay_size",     # transitions stored in the replay buffer
    "steps_per_s",     # env steps per second over the window (throughput)
]


class QNetwork(nn.Module):
    def __init__(self, obs_size=OBS_SIZE):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_size, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.value = nn.Linear(256, 1)
        self.advantage = nn.Linear(256, N_ACTIONS)

    def forward(self, obs):
        features = self.shared(obs)
        value = self.value(features)
        advantage = self.advantage(features)
        # dueling: Q = V + A - mean(A)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class ReplayBuffer:
    # fixed-size arrays, oldest entries overwritten first
    def __init__(self, size, obs_size=OBS_SIZE):
        self.size = size
        self.obs = np.zeros((size, obs_size), dtype=np.float32)
        self.action = np.zeros(size, dtype=np.int64)
        self.reward = np.zeros(size, dtype=np.float32)       # n-step sum
        self.next_obs = np.zeros((size, obs_size), dtype=np.float32)
        self.discount = np.zeros(size, dtype=np.float32)    # GAMMA^k, 0 if race ended
        self.position = 0
        self.count = 0

    def add(self, recent_steps, next_obs, race_over):
        # pops the oldest of recent_steps as one n-step transition
        reward_sum = 0.0
        discount = 1.0
        for _, _, reward in recent_steps:
            reward_sum += discount * reward
            discount *= GAMMA

        obs, action, _ = recent_steps.popleft()
        self.obs[self.position] = obs
        self.action[self.position] = action
        self.reward[self.position] = reward_sum
        self.next_obs[self.position] = next_obs
        self.discount[self.position] = 0.0 if race_over else discount

        self.position = (self.position + 1) % self.size
        self.count = min(self.count + 1, self.size)

    def sample(self, batch_size):
        batch = np.random.randint(0, self.count, batch_size)
        return (
            torch.from_numpy(self.obs[batch]),
            torch.from_numpy(self.action[batch]),
            torch.from_numpy(self.reward[batch]),
            torch.from_numpy(self.next_obs[batch]),
            torch.from_numpy(self.discount[batch]),
        )


class EpisodeStats:
    # running totals for one Dolphin's current episode, turned into a log.csv row when it ends
    def __init__(self):
        self.total_reward = 0.0
        self.length = 0
        self.progress = 0.0
        self.speed_sum = 0.0
        self.max_speed = 0.0
        self.offroad = 0
        self.airborne = 0
        self.wrong_way = 0
        self.drifting = 0
        self.mini_turbos = 0
        self.mushrooms = 0
        self.action_counts = [0] * N_ACTIONS
        self.last_mt_boost = 0
        self.last_mushroom_boost = 0

    def update(self, action, reward, info):
        self.total_reward += reward
        self.length += 1
        self.progress += info["progress"]
        self.action_counts[action] += 1
        if info["why"] == "error":      # left the race: no kart state in info
            return

        self.speed_sum += info["speed"]
        self.max_speed = max(self.max_speed, info["speed"])
        self.offroad += info["offroad"]
        self.airborne += info["airborne"]
        self.wrong_way += info["wrong_way"]
        self.drifting += info["drift_state"] > 0
        # boost timers count down each frame, so a jump up means a new boost started
        if info["mt_boost"] > self.last_mt_boost:
            self.mini_turbos += 1
        if info["mushroom_boost"] > self.last_mushroom_boost:
            self.mushrooms += 1
        self.last_mt_boost = info["mt_boost"]
        self.last_mushroom_boost = info["mushroom_boost"]

    def row(self, lap_times, finish_time):
        n = max(self.length, 1)
        laps = (lap_times + [None] * 3)[:3]
        return {
            "progress_laps": round(self.progress, 4),
            "return": round(self.total_reward, 3),
            "length_steps": self.length,
            "finish_time_s": finish_time,
            "lap1_s": laps[0], "lap2_s": laps[1], "lap3_s": laps[2],
            "mean_speed": round(self.speed_sum / n, 3),
            "max_speed": round(self.max_speed, 3),
            "offroad_frac": round(self.offroad / n, 4),
            "airborne_frac": round(self.airborne / n, 4),
            "wrong_way_frac": round(self.wrong_way / n, 4),
            "drift_frac": round(self.drifting / n, 4),
            "mini_turbos": self.mini_turbos,
            "mushrooms_used": self.mushrooms,
            **{action_name(a): round(self.action_counts[a] / n, 4) for a in range(N_ACTIONS)},
        }


class CsvLog:
    # appends dict rows to a CSV, writing the header first if the file is new or empty
    def __init__(self, path, columns):
        self.columns = columns
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        self.file = open(path, "a")
        if new:
            self.file.write(",".join(columns) + "\n")

    def write(self, row):
        cells = ["" if row.get(c) is None else str(row[c]) for c in self.columns]
        self.file.write(",".join(cells) + "\n")
        self.file.flush()

    def close(self):
        self.file.close()


def lap_times(splits):
    # game gives cumulative split times (end of lap 1, 2, 3); convert to per-lap durations
    return [round(b - a, 3) for a, b in zip([0.0] + splits, splits)]


def git_info():
    # commit hash, and whether tracked files had uncommitted changes when the run started
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def write_config(path, args, env, obs_names=OBSERVATIONS, vision_config=None):
    # snapshot of everything that defines this run, so plots can be labelled and runs compared
    run_config = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "game": args.game,
        "save_state": args.state,
        "seed": args.seed,
        "initial_weights": os.path.abspath(args.init_weights) if args.init_weights else None,
        "latest_weights": os.path.abspath(args.latest_weights) if args.latest_weights else None,
        "total_steps": args.steps,
        "max_seconds": args.max_seconds,
        "hyperparameters": {
            "N_ENVS": args.envs, "GAMMA": GAMMA, "N_STEP": N_STEP, "BATCH_SIZE": BATCH_SIZE,
            "LEARNING_RATE": LEARNING_RATE, "REPLAY_SIZE": args.replay_size,
            "LEARNING_STARTS": LEARNING_STARTS, "TARGET_UPDATE_EVERY": TARGET_UPDATE_EVERY,
            "EPSILON_END": EPSILON_END, "EPSILON_DECAY_STEPS": EPSILON_DECAY_STEPS,
            "SAVE_EVERY": args.save_every, "STATS_EVERY": STATS_EVERY,
        },
        "network": str(QNetwork(len(obs_names))),
        "environment": {
            "frame_skip": env.frame_skip, "max_frames": env.max_frames, "stuck_frames": env.stuck_frames,
            # track observations: which checkpoint CSV, how many checkpoints ahead, distance scale
            "track_csv": os.path.relpath(env.track.path), "TRACK_LOOKAHEAD": config.TRACK_LOOKAHEAD,
            "CHECKPOINT_DIST_SCALE": config.CHECKPOINT_DIST_SCALE,
        },
        "reward": {
            "REWARD_PER_LAP": config.REWARD_PER_LAP, "STEP_PENALTY": config.STEP_PENALTY,
            "FINISH_PAR": config.FINISH_PAR, "WRONG_WAY_PENALTY": config.WRONG_WAY_PENALTY,
        },
        "actions": [{"name": action_name(a), "buttons": sorted(b), "stick_x": x}
                    for a, (b, x) in enumerate(ACTIONS)],
        "observations": obs_names,
        "vision": vision_config,
        "git": git_info(),
        "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "torch": torch.__version__,
    }
    with open(path, "w") as config_file:
        json.dump(run_config, config_file, indent=1)


def choose_actions(q1, observations, epsilon):
    # epsilon-greedy
    with torch.no_grad():
        q_values = q1(torch.tensor(np.array(observations), dtype=torch.float32))

    actions = []
    for i in range(len(observations)):
        if random.random() < epsilon:
            actions.append(random.choice(RANDOM_ACTIONS))
        else:
            actions.append(int(q_values[i].argmax()))
    return actions


def train_step(q1, q2, optimizer, replay):
    # one gradient update; returns (loss, mean |td error|, mean max-Q, max Q, grad norm) for logging
    obs, action, reward, next_obs, discount = replay.sample(BATCH_SIZE)

    # q_taken = q1(obs).gather(1, action.unsqueeze(1)).squeeze(1)   # old: Q values not kept for logging
    q_all = q1(obs)
    q_taken = q_all.gather(1, action.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        # double DQN: q1 picks next action, q2 picks next q
        next_action = q1(next_obs).argmax(dim=1, keepdim=True)
        next_q = q2(next_obs).gather(1, next_action).squeeze(1)
        q_goal = reward + discount * next_q

    loss = F.smooth_l1_loss(q_taken, q_goal)
    optimizer.zero_grad()
    loss.backward()
    # nn.utils.clip_grad_norm_(q1.parameters(), 10.0)   # old: norm not kept for logging
    grad_norm = nn.utils.clip_grad_norm_(q1.parameters(), 10.0)   # norm before clipping
    optimizer.step()

    with torch.no_grad():
        best_q = q_all.max(dim=1).values
        return (loss.item(), (q_taken - q_goal).abs().mean().item(),
                best_q.mean().item(), best_q.max().item(), grad_norm.item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("game")
    parser.add_argument("state")
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="stop training after this many seconds (checked between iterations)")
    parser.add_argument("--envs", type=int, default=N_ENVS, help="number of parallel Dolphin instances")
    parser.add_argument("--replay-size", type=int, default=REPLAY_SIZE, help="replay buffer capacity")
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY, help="save numbered checkpoints every N steps")
    parser.add_argument("--out", default=os.path.join("runs", time.strftime("%Y%m%d-%H%M")))
    parser.add_argument("--init-weights", help="initialize the Q-network from a saved state_dict")
    parser.add_argument("--latest-weights", help="atomically publish each latest checkpoint to this path")
    parser.add_argument("--seed", type=int, default=0,
                        help="seeds python/numpy/torch (network init, exploration, replay sampling); "
                             "the emulators' timing still varies, so runs are not bit-identical")
    parser.add_argument("--vision", action="store_true", help="append rendered pixels and pretrained YOLO detections")
    parser.add_argument("--yolo-weights", default="yolo11n.pt", help="pretrained Ultralytics YOLO weights")
    parser.add_argument("--vision-device", default="cpu", help="YOLO inference device, e.g. cpu or 0")
    parser.add_argument("--vision-backend", default="Vulkan", help="rendering backend for headless vision")
    args = parser.parse_args()
    clock_start = training_clock()
    if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds <= 0):
        parser.error("--max-seconds must be a positive finite number")
    if args.envs < 1 or args.save_every < 1 or args.replay_size < LEARNING_STARTS:
        parser.error(f"--envs and --save-every must be positive and --replay-size must be at least {LEARNING_STARTS}")
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(2)   # leave cores for Dolphin

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    vision = None
    vision_config = None
    obs_names = OBSERVATIONS
    if args.vision:
        from blueshell.vision import YOLOVision, file_sha256, observations as observation_names
        vision = YOLOVision(args.yolo_weights, args.vision_device)
        source = os.path.abspath(vision.model.ckpt_path)
        saved = os.path.abspath(os.path.join(args.out, "vision_yolo.pt"))
        if source != saved:
            shutil.copyfile(source, saved)
        vision_config = {"type": "yolo11", "weights": "vision_yolo.pt", "sha256": file_sha256(saved),
                         "device": args.vision_device, "backend": args.vision_backend, "imgsz": 320,
                         "capture_lag_frames_approx": 1,
                         "ultralytics_version": importlib.metadata.version("ultralytics")}
        obs_names = observation_names(True)

    q1 = QNetwork(len(obs_names))
    if args.init_weights:
        q1.load_state_dict(torch.load(args.init_weights, map_location="cpu", weights_only=True))
        print(f"Initialized Q-network weights from {args.init_weights}; optimizer, replay, and step count start fresh.",
              flush=True)
    q2 = QNetwork(len(obs_names))
    q2.load_state_dict(q1.state_dict())
    optimizer = torch.optim.Adam(q1.parameters(), lr=LEARNING_RATE)
    replay = ReplayBuffer(args.replay_size, len(obs_names))

    envs = []
    for i in range(args.envs):
        print(f"starting Dolphin {i}...", flush=True)
        try:
            envs.append(MKWiiEnv(args.game, save_state=args.state, speed=0,
                                 video=args.vision_backend if vision else "Null", vision=vision,
                                 user_dir=f"{default_user_dir()}-train{i}"))
        except BaseException:
            for env in envs:
                env.close()
            raise
    write_config(os.path.join(args.out, "config.json"), args, envs[0], obs_names, vision_config)

    pool = concurrent.futures.ThreadPoolExecutor(args.envs)
    try:
        observations = [env.reset() for env in envs]
    except BaseException:
        pool.shutdown(wait=True)
        for env in envs:
            env.close()
        raise
    recent_steps = [collections.deque() for _ in envs]   # (obs, action, reward)
    # episode_progress = [0.0] * N_ENVS   # old: now EpisodeStats.progress
    episode_stats = [EpisodeStats() for _ in envs]

    steps = 0
    updates = 0
    episodes = 0
    next_save = args.save_every
    start_time = time.time()
    # log = open(os.path.join(args.out, "log.csv"), "a")   # old: headerless 6-column log, replaced by CsvLog
    episode_log = CsvLog(os.path.join(args.out, "log.csv"), EPISODE_COLUMNS)
    stats_log = CsvLog(os.path.join(args.out, "train_stats.csv"), STATS_COLUMNS)
    window = []                                   # train_step results since the last stats row
    window_start = (time.time(), 0)               # (time, steps) at the start of the window

    def save(name):
        path = os.path.join(args.out, name)
        temporary_path = f"{path}.{os.getpid()}.tmp"
        try:
            torch.save(q1.state_dict(), temporary_path)
            os.replace(temporary_path, path)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

        if name == "latest.pt" and args.latest_weights and steps > 0:
            latest_path = os.path.abspath(args.latest_weights)
            if latest_path != os.path.abspath(path):
                os.makedirs(os.path.dirname(latest_path), exist_ok=True)
                publish_path = f"{latest_path}.{os.getpid()}.tmp"
                try:
                    shutil.copyfile(path, publish_path)
                    os.replace(publish_path, latest_path)
                finally:
                    if os.path.exists(publish_path):
                        os.remove(publish_path)

    def flush_stats():
        nonlocal window_start
        if not window:
            return
        loss, td_error, mean_q, _, grad_norm = np.mean(window, axis=0)
        now = time.time()
        stats_log.write({
            "step": steps, "wall_time_s": round(now - start_time, 1), "updates": updates,
            "episodes": episodes, "epsilon": round(max(EPSILON_END, 1.0 - steps / EPSILON_DECAY_STEPS), 4),
            "loss": round(loss, 5), "td_error": round(td_error, 5),
            "mean_q": round(mean_q, 4), "max_q": round(max(w[3] for w in window), 4),
            "grad_norm": round(grad_norm, 4), "replay_size": replay.count,
            "steps_per_s": round((steps - window_start[1]) / max(now - window_start[0], 1e-9), 1),
        })
        window.clear()
        window_start = (now, steps)

    try:
        while steps < args.steps:
            if args.max_seconds is not None and training_clock() - clock_start >= args.max_seconds:
                print(f"Training time limit reached ({args.max_seconds:g} seconds).", flush=True)
                break
            epsilon = max(EPSILON_END, 1.0 - steps / EPSILON_DECAY_STEPS)
            actions = choose_actions(q1, observations, epsilon)
            results = list(pool.map(lambda env, action: env.step(action), envs, actions))
            steps += args.envs

            for i, (next_obs, reward, done, info) in enumerate(results):
                recent_steps[i].append((observations[i], actions[i], reward))
                # episode_progress[i] += info["progress"]   # old: now tracked inside EpisodeStats
                episode_stats[i].update(actions[i], reward, info)

                # timeout isn't terminal, keep bootstrapping
                race_over = info["why"] in ("finished", "stuck", "error")
                if len(recent_steps[i]) == N_STEP:
                    replay.add(recent_steps[i], next_obs, race_over)

                if done:
                    while recent_steps[i]:
                        replay.add(recent_steps[i], next_obs, race_over)

                    episodes += 1
                    finish = info.get("finish_time")
                    row = episode_stats[i].row(lap_times(envs[i].game.lap_splits()), finish)
                    row.update(step=steps, wall_time_s=round(time.time() - start_time, 1), episode=episodes,
                               env_id=i, why=info["why"], epsilon=round(epsilon, 4))
                    episode_log.write(row)
                    # old print and log row:
                    # print(f"step {steps:>9,}  episode {episodes:>5}  progress {episode_progress[i]:.3f} laps  "
                    #       f"{info['why']:<8} finish {finish}  epsilon {epsilon:.2f}  "
                    #       f"{steps / (time.time() - start_time):.0f} steps/s", flush=True)
                    # log.write(f"{steps},{episodes},{episode_progress[i]:.4f},{info['why']},{finish},{epsilon:.3f}\n")
                    # log.flush()
                    print(f"step {steps:>9,}  episode {episodes:>5}  progress {row['progress_laps']:.3f} laps  "
                          f"return {row['return']:>8.1f}  {info['why']:<8} finish {finish}  epsilon {epsilon:.2f}  "
                          f"{steps / (time.time() - start_time):.0f} steps/s", flush=True)

                    next_obs = envs[i].reset()
                    # episode_progress[i] = 0.0   # old
                    episode_stats[i] = EpisodeStats()

                observations[i] = next_obs

            if replay.count >= LEARNING_STARTS:
                # train_step(q1, q2, optimizer, replay)   # old: result not logged
                window.append(train_step(q1, q2, optimizer, replay))
                updates += 1
                if updates % TARGET_UPDATE_EVERY == 0:
                    q2.load_state_dict(q1.state_dict())

                if len(window) == STATS_EVERY:
                    flush_stats()

            if steps >= next_save:
                save(f"model_{steps}.pt")
                save("latest.pt")
                print(f"saved model_{steps}.pt", flush=True)
                next_save = (steps // args.save_every + 1) * args.save_every

    except KeyboardInterrupt:
        print("Training Manually Ended", flush=True)
        raise
    finally:
        flush_stats()
        save("latest.pt")
        if steps > 0:
            save(f"model_{steps}.pt")
        pool.shutdown(wait=True)
        for env in envs:
            env.close()
        # log.close()   # old
        episode_log.close()
        stats_log.close()
        print(f"done: {steps:,} steps, {episodes} episodes. Models in {args.out}/", flush=True)
    if steps == 0 and args.steps > 0:
        raise RuntimeError("Training ended before completing any steps; no numbered checkpoint was produced")

if __name__ == "__main__":
    main()
