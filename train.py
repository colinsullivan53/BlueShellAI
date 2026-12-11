# Double DQN (dueling, n-step) on Luigi Circuit time trial, N_ENVS Dolphins in parallel
# python3 agent.py GAME STATE
import argparse
import collections
import concurrent.futures
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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

OBS_SIZE = len(OBSERVATIONS)
N_ACTIONS = len(ACTIONS)
RANDOM_ACTIONS = [i for i, (buttons, _) in enumerate(ACTIONS) if "L" not in buttons] 


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(OBS_SIZE, 256),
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
    def __init__(self, size):
        self.size = size
        self.obs = np.zeros((size, OBS_SIZE), dtype=np.float32)
        self.action = np.zeros(size, dtype=np.int64)
        self.reward = np.zeros(size, dtype=np.float32)       # n-step sum
        self.next_obs = np.zeros((size, OBS_SIZE), dtype=np.float32)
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
    obs, action, reward, next_obs, discount = replay.sample(BATCH_SIZE)

    q_taken = q1(obs).gather(1, action.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        # double DQN: q1 picks next action, q2 picks next q
        next_action = q1(next_obs).argmax(dim=1, keepdim=True)
        next_q = q2(next_obs).gather(1, next_action).squeeze(1)
        q_goal = reward + discount * next_q

    loss = F.smooth_l1_loss(q_taken, q_goal)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q1.parameters(), 10.0)
    optimizer.step()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("game")
    parser.add_argument("state")
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--out", default=os.path.join("runs", time.strftime("%Y%m%d-%H%M")))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(2)   # leave cores for Dolphin

    q1 = QNetwork()
    q2 = QNetwork()
    q2.load_state_dict(q1.state_dict())
    optimizer = torch.optim.Adam(q1.parameters(), lr=LEARNING_RATE)
    replay = ReplayBuffer(REPLAY_SIZE)

    
    envs = []
    for i in range(N_ENVS):
        print(f"starting Dolphin {i}...", flush=True)
        envs.append(MKWiiEnv(args.game, save_state=args.state, speed=0, user_dir=f"{default_user_dir()}-train{i}"))
    pool = concurrent.futures.ThreadPoolExecutor(N_ENVS)
    observations = [env.reset() for env in envs]
    recent_steps = [collections.deque() for _ in envs]   # (obs, action, reward)
    episode_progress = [0.0] * N_ENVS

    steps = 0
    updates = 0
    episodes = 0
    next_save = SAVE_EVERY
    start_time = time.time()
    log = open(os.path.join(args.out, "log.csv"), "a")

    def save(name):
        torch.save(q1.state_dict(), os.path.join(args.out, name))

    try:
        while steps < args.steps:
            epsilon = max(EPSILON_END, 1.0 - steps / EPSILON_DECAY_STEPS)
            actions = choose_actions(q1, observations, epsilon)
            results = list(pool.map(lambda env, action: env.step(action), envs, actions))
            steps += N_ENVS

            for i, (next_obs, reward, done, info) in enumerate(results):
                recent_steps[i].append((observations[i], actions[i], reward))
                episode_progress[i] += info["progress"]

                # timeout isn't terminal, keep bootstrapping
                race_over = info["why"] in ("finished", "stuck", "error")
                if len(recent_steps[i]) == N_STEP:
                    replay.add(recent_steps[i], next_obs, race_over)

                if done:
                    while recent_steps[i]:
                        replay.add(recent_steps[i], next_obs, race_over)

                    episodes += 1
                    finish = info.get("finish_time")
                    print(f"step {steps:>9,}  episode {episodes:>5}  progress {episode_progress[i]:.3f} laps  "
                          f"{info['why']:<8} finish {finish}  epsilon {epsilon:.2f}  "
                          f"{steps / (time.time() - start_time):.0f} steps/s", flush=True)
                    log.write(f"{steps},{episodes},{episode_progress[i]:.4f},{info['why']},{finish},{epsilon:.3f}\n")
                    log.flush()

                    next_obs = envs[i].reset()
                    episode_progress[i] = 0.0

                observations[i] = next_obs

            if replay.count >= LEARNING_STARTS:
                train_step(q1, q2, optimizer, replay)
                updates += 1
                if updates % TARGET_UPDATE_EVERY == 0:
                    q2.load_state_dict(q1.state_dict())

            if steps >= next_save:
                save(f"model_{next_save}.pt")
                save("latest.pt")
                print(f"saved model_{next_save}.pt", flush=True)
                next_save += SAVE_EVERY

    except KeyboardInterrupt:
        print("Training Manually Ended", flush=True)
    finally:
        save("latest.pt")
        for env in envs:
            env.close()
        log.close()
        print(f"done: {steps:,} steps, {episodes} episodes. Models in {args.out}/", flush=True)


if __name__ == "__main__":
    main()
