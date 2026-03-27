"""
╔══════════════════════════════════════════════════════════════╗
║   RL Maze Explorer — DQN + PER + Curriculum Learning         ║
║   절차적 미로 생성 환경에서 DQN 에이전트가 점점 어려운       ║
║   미로를 학습하는 강화학습 프로젝트                           ║
╚══════════════════════════════════════════════════════════════╝

Features:
  • Custom Gym-like maze environment with procedural generation (DFS)
  • Dueling Double DQN + Prioritized Experience Replay
  • Curriculum Learning: 5×5 → 7×7 → 9×9 → 11×11
  • Comprehensive visualization: reward curves, success rates,
    solved maze paths, value function heatmaps
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from collections import deque
import random
import os
import time

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ════════════════════════════════════════════════════════════════
#  1. Procedural Maze Environment
# ════════════════════════════════════════════════════════════════

class MazeEnv:
    """
    Grid-based maze environment with procedural generation.

    Maze is generated using recursive backtracking (randomized DFS).
    Observation: flattened grid with walls(1), paths(0), agent(2), goal(3).
    Actions: 0=up, 1=down, 2=left, 3=right
    """

    WALL = 1
    PATH = 0
    AGENT = 2
    GOAL = 3

    ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # U, D, L, R
    ACTION_NAMES = ['↑', '↓', '←', '→']

    def __init__(self, size=7, goal_reward=10.0):
        assert size % 2 == 1 and size >= 5, "Maze size must be odd and >= 5"
        self.size = size
        self.goal_reward = goal_reward
        self.maze = None
        self.agent_pos = None
        self.goal_pos = None
        self.start_pos = None
        self.max_steps = size * size * 3
        self.steps = 0
        self.action_space_n = 4
        self.obs_dim = size * size

    def _generate_maze(self):
        maze = np.ones((self.size, self.size), dtype=np.int32)
        stack = [(1, 1)]
        maze[1, 1] = self.PATH
        directions = [(0, 2), (0, -2), (2, 0), (-2, 0)]

        while stack:
            cy, cx = stack[-1]
            random.shuffle(directions)
            carved = False
            for dy, dx in directions:
                ny, nx = cy + dy, cx + dx
                if (0 < ny < self.size - 1 and 0 < nx < self.size - 1
                        and maze[ny, nx] == self.WALL):
                    maze[cy + dy // 2, cx + dx // 2] = self.PATH
                    maze[ny, nx] = self.PATH
                    stack.append((ny, nx))
                    carved = True
                    break
            if not carved:
                stack.pop()
        return maze

    def _find_goal(self):
        visited = set()
        queue = deque([(self.start_pos[0], self.start_pos[1], 0)])
        visited.add((self.start_pos[0], self.start_pos[1]))
        furthest = self.start_pos[:]
        max_dist = 0
        while queue:
            r, c, d = queue.popleft()
            if d > max_dist:
                max_dist = d
                furthest = [r, c]
            for dy, dx in self.ACTIONS:
                nr, nc = r + dy, c + dx
                if (0 <= nr < self.size and 0 <= nc < self.size
                        and (nr, nc) not in visited
                        and self.maze[nr, nc] == self.PATH):
                    visited.add((nr, nc))
                    queue.append((nr, nc, d + 1))
        return furthest

    def reset(self):
        self.maze = self._generate_maze()
        self.start_pos = [1, 1]
        self.agent_pos = self.start_pos[:]
        self.goal_pos = self._find_goal()
        self.steps = 0
        return self._get_obs()

    def _get_obs(self):
        obs = self.maze.copy().astype(np.float32)
        obs[self.agent_pos[0], self.agent_pos[1]] = self.AGENT
        obs[self.goal_pos[0], self.goal_pos[1]] = self.GOAL
        return obs.flatten() / 3.0

    def _manhattan(self):
        return abs(self.agent_pos[0] - self.goal_pos[0]) + \
               abs(self.agent_pos[1] - self.goal_pos[1])

    def step(self, action):
        self.steps += 1
        prev_dist = self._manhattan()
        dy, dx = self.ACTIONS[action]
        ny, nx = self.agent_pos[0] + dy, self.agent_pos[1] + dx

        wall_hit = False
        if (0 <= ny < self.size and 0 <= nx < self.size
                and self.maze[ny, nx] != self.WALL):
            self.agent_pos = [ny, nx]
        else:
            wall_hit = True

        done = False
        if self.agent_pos == self.goal_pos:
            reward = self.goal_reward
            done = True
        elif wall_hit:
            reward = -0.2
        else:
            new_dist = self._manhattan()
            reward = -0.05 + 0.1 * (prev_dist - new_dist)

        if self.steps >= self.max_steps:
            done = True

        info = {'success': self.agent_pos == self.goal_pos, 'steps': self.steps}
        return self._get_obs(), reward, done, info


# ════════════════════════════════════════════════════════════════
#  2. Dueling DQN + Prioritized Experience Replay
# ════════════════════════════════════════════════════════════════

class SumTree:
    """Binary tree for efficient prioritized sampling."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = [None] * capacity
        self.write_idx = 0
        self.size = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1
        if left >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, priority, data):
        idx = self.write_idx + self.capacity - 1
        self.data[self.write_idx] = data
        self.update(idx, priority)
        self.write_idx = (self.write_idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def update(self, idx, priority):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]


class PrioritizedReplayBuffer:
    """Prioritized Experience Replay with SumTree."""

    def __init__(self, capacity=200000, alpha=0.6):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.max_priority = 1.0
        self.min_priority = 1e-6

    def store(self, obs, action, reward, next_obs, done):
        transition = (obs, action, reward, next_obs, done)
        priority = self.max_priority ** self.alpha
        self.tree.add(priority, transition)

    def sample(self, batch_size, beta=0.4):
        batch = []
        indices = []
        priorities = []
        segment = self.tree.total() / batch_size

        for i in range(batch_size):
            lo = segment * i
            hi = segment * (i + 1)
            s = random.uniform(lo, hi)
            idx, priority, data = self.tree.get(s)
            if data is None:
                # Fallback: resample
                s = random.uniform(0, self.tree.total())
                idx, priority, data = self.tree.get(s)
            batch.append(data)
            indices.append(idx)
            priorities.append(priority)

        # Importance sampling weights
        total = self.tree.total()
        n = self.tree.size
        probs = np.array(priorities, dtype=np.float64) / total
        probs = np.clip(probs, 1e-10, None)
        weights = (n * probs) ** (-beta)
        weights /= weights.max()

        obs_b = np.array([t[0] for t in batch], dtype=np.float32)
        act_b = np.array([t[1] for t in batch], dtype=np.int64)
        rew_b = np.array([t[2] for t in batch], dtype=np.float32)
        next_b = np.array([t[3] for t in batch], dtype=np.float32)
        done_b = np.array([t[4] for t in batch], dtype=np.float32)

        return (torch.FloatTensor(obs_b), torch.LongTensor(act_b),
                torch.FloatTensor(rew_b), torch.FloatTensor(next_b),
                torch.FloatTensor(done_b), indices,
                torch.FloatTensor(weights.astype(np.float32)))

    def update_priorities(self, indices, td_errors):
        for idx, td in zip(indices, td_errors):
            priority = (abs(td) + self.min_priority) ** self.alpha
            self.max_priority = max(self.max_priority, priority)
            self.tree.update(idx, priority)

    def __len__(self):
        return self.tree.size


class DuelingDQN(nn.Module):
    """Dueling DQN: V(s) + A(s,a) decomposition."""

    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        # Value stream
        self.value_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        # Advantage stream
        self.advantage_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, act_dim),
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, x):
        feat = self.backbone(x)
        value = self.value_head(feat)
        advantage = self.advantage_head(feat)
        # Q = V + (A - mean(A))
        q = value + advantage - advantage.mean(dim=-1, keepdim=True)
        return q


class DQNTrainer:
    """Double Dueling DQN with PER."""

    def __init__(self, obs_dim, act_dim, lr=1e-4, gamma=0.99,
                 eps_start=1.0, eps_end=0.05, eps_decay_steps=50000,
                 target_update_freq=1000, batch_size=128, hidden=256,
                 buffer_capacity=200000, train_start=1000):
        self.model = DuelingDQN(obs_dim, act_dim, hidden=hidden)
        self.target = DuelingDQN(obs_dim, act_dim, hidden=hidden)
        self.target.load_state_dict(self.model.state_dict())
        self.target.eval()

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)
        self.buffer = PrioritizedReplayBuffer(capacity=buffer_capacity)

        self.act_dim = act_dim
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.target_update_freq = target_update_freq
        self.batch_size = batch_size
        self.train_start = train_start
        self.update_count = 0

    def get_epsilon(self, step):
        frac = min(step / max(self.eps_decay_steps, 1), 1.0)
        return self.eps_start + (self.eps_end - self.eps_start) * frac

    def select_action(self, obs_t, epsilon):
        if random.random() < epsilon:
            return random.randrange(self.act_dim)
        with torch.no_grad():
            q = self.model(obs_t)
            return q.argmax(-1).item()

    def update(self, beta=0.4):
        if len(self.buffer) < self.train_start:
            return None

        obs, actions, rewards, next_obs, dones, indices, weights = \
            self.buffer.sample(self.batch_size, beta)

        # Current Q
        q_values = self.model(obs)
        q_current = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Double DQN: select action with online, evaluate with target
        with torch.no_grad():
            next_actions = self.model(next_obs).argmax(1)
            q_next = self.target(next_obs).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            q_target = rewards + self.gamma * q_next * (1.0 - dones)

        td_errors = (q_current - q_target).detach().cpu().numpy()

        # Weighted MSE loss
        loss = (weights * (q_current - q_target).pow(2)).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.optimizer.step()

        # Update priorities
        self.buffer.update_priorities(indices, td_errors)

        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self.target.load_state_dict(self.model.state_dict())

        return loss.item()


# ════════════════════════════════════════════════════════════════
#  3. Training Loop with Curriculum Learning
# ════════════════════════════════════════════════════════════════

def train_curriculum(curriculum=[5, 7, 9, 11], episodes_per_level=2000,
                     gamma=0.99):
    """Train DQN agent through progressively harder mazes."""

    max_size = max(curriculum)
    obs_dim = max_size * max_size
    act_dim = 4

    trainer = DQNTrainer(obs_dim, act_dim, lr=1e-4, gamma=gamma, hidden=256,
                         eps_decay_steps=50000, batch_size=128,
                         buffer_capacity=200000, train_start=1000)

    history = {
        'rewards': {}, 'successes': {}, 'entropies': {},
        'solve_demos': {}, 'value_maps': {},
        'policy_maps': {},
    }

    total_steps = 0
    t_start = time.time()
    beta_start = 0.4
    beta_end = 1.0

    for level_idx, maze_size in enumerate(curriculum):
        print(f"\n{'━' * 60}")
        print(f"  🏗️  Curriculum Level {level_idx + 1}/{len(curriculum)}: "
              f"{maze_size}×{maze_size}")
        print(f"{'━' * 60}")

        env = MazeEnv(size=maze_size, goal_reward=10.0 + maze_size)
        ep_rewards = []
        ep_successes = []
        level_step = 0

        for ep in range(episodes_per_level):
            obs = env.reset()
            padded = _pad_obs(obs, obs_dim)

            ep_reward = 0
            done = False

            while not done:
                epsilon = trainer.get_epsilon(level_step)
                obs_t = torch.FloatTensor(padded).unsqueeze(0)
                action = trainer.select_action(obs_t, epsilon)

                next_obs, reward, done, info = env.step(action)
                next_padded = _pad_obs(next_obs, obs_dim)

                trainer.buffer.store(padded, action, reward, next_padded, float(done))

                # Beta annealing for IS correction
                total_level_steps = episodes_per_level * maze_size * maze_size * 3
                beta = min(beta_end, beta_start + (beta_end - beta_start) * level_step / total_level_steps)

                # Train every 4 steps
                if level_step % 4 == 0:
                    trainer.update(beta=beta)

                padded = next_padded
                ep_reward += reward
                level_step += 1
                total_steps += 1

            ep_rewards.append(ep_reward)
            ep_successes.append(float(info.get('success', False)))

            # Logging
            if (ep + 1) % 50 == 0:
                r50 = np.mean(ep_rewards[-50:])
                s50 = np.mean(ep_successes[-50:]) * 100
                eps = trainer.get_epsilon(level_step)
                elapsed = time.time() - t_start
                print(f"  Episode {ep+1:4d}/{episodes_per_level} │ "
                      f"Reward: {r50:7.2f} │ Success: {s50:5.1f}% │ "
                      f"ε: {eps:.3f} │ Steps: {total_steps:,} │ Time: {elapsed:.0f}s")

        history['rewards'][maze_size] = ep_rewards
        history['successes'][maze_size] = ep_successes
        history['entropies'][maze_size] = [0.0] * len(ep_rewards)  # placeholder

        # Collect demo solve + value map + policy map
        history['solve_demos'][maze_size] = _run_demo(trainer.model, maze_size, obs_dim)
        history['value_maps'][maze_size] = _compute_value_map(trainer.model, maze_size, obs_dim)
        history['policy_maps'][maze_size] = _compute_policy_map(trainer.model, maze_size, obs_dim)

    elapsed = time.time() - t_start
    print(f"\n✅ Training complete! Total steps: {total_steps:,} | Time: {elapsed:.1f}s")

    return history, curriculum, trainer


def _pad_obs(obs, target_dim):
    padded = np.zeros(target_dim, dtype=np.float32)
    padded[:len(obs)] = obs
    return padded


def _run_demo(model, maze_size, obs_dim, max_attempts=5):
    """Run greedy demo on a fresh maze."""
    for _ in range(max_attempts):
        env = MazeEnv(size=maze_size)
        obs = env.reset()
        padded = _pad_obs(obs, obs_dim)
        path = [env.agent_pos[:]]
        done = False

        while not done:
            obs_t = torch.FloatTensor(padded).unsqueeze(0)
            with torch.no_grad():
                q = model(obs_t)
                action = q.argmax(-1).item()
            obs, _, done, info = env.step(action)
            padded = _pad_obs(obs, obs_dim)
            path.append(env.agent_pos[:])

        if info.get('success', False):
            return env.maze.copy(), path, env.start_pos[:], env.goal_pos[:], True

    return env.maze.copy(), path, env.start_pos[:], env.goal_pos[:], False


def _compute_value_map(model, maze_size, obs_dim):
    """Compute max Q(s,a) as V(s) for each cell."""
    env = MazeEnv(size=maze_size)
    env.reset()
    maze = env.maze.copy()
    goal = env.goal_pos[:]

    vmap = np.full((maze_size, maze_size), np.nan)
    for r in range(maze_size):
        for c in range(maze_size):
            if maze[r, c] != MazeEnv.WALL:
                fake_obs = maze.copy().astype(np.float32)
                fake_obs[r, c] = MazeEnv.AGENT
                fake_obs[goal[0], goal[1]] = MazeEnv.GOAL
                flat = (fake_obs / 3.0).flatten()
                padded = _pad_obs(flat, obs_dim)
                with torch.no_grad():
                    q = model(torch.FloatTensor(padded).unsqueeze(0))
                vmap[r, c] = q.max(-1).values.item()

    return maze, vmap, goal


def _compute_policy_map(model, maze_size, obs_dim):
    """Compute argmax Q(s,a) as policy for each cell."""
    env = MazeEnv(size=maze_size)
    env.reset()
    maze = env.maze.copy()
    goal = env.goal_pos[:]

    policy = np.full((maze_size, maze_size), -1, dtype=np.int32)
    for r in range(maze_size):
        for c in range(maze_size):
            if maze[r, c] != MazeEnv.WALL:
                fake_obs = maze.copy().astype(np.float32)
                fake_obs[r, c] = MazeEnv.AGENT
                fake_obs[goal[0], goal[1]] = MazeEnv.GOAL
                flat = (fake_obs / 3.0).flatten()
                padded = _pad_obs(flat, obs_dim)
                with torch.no_grad():
                    q = model(torch.FloatTensor(padded).unsqueeze(0))
                policy[r, c] = q.argmax(-1).item()

    return maze, policy, goal


# ════════════════════════════════════════════════════════════════
#  4. Visualization
# ════════════════════════════════════════════════════════════════

PALETTE = {
    'bg': '#0F0F1A',
    'wall': '#1A1A2E',
    'path': '#E8E8F0',
    'accent': ['#00D2FF', '#00E676', '#FF9100', '#FF4081'],
    'start': '#00E676',
    'goal': '#FFD600',
    'grid': '#2A2A40',
    'text': '#E0E0E0',
}


def visualize(history, curriculum, output_dir='results', filename='dqn_maze_rl_results_v1.png'):
    """Generate training visualizations."""
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=(22, 28), facecolor=PALETTE['bg'])
    fig.suptitle('🧩  RL Maze Explorer  —  Dueling DQN + PER + Curriculum',
                 fontsize=24, fontweight='bold', color='white', y=0.985)

    gs = fig.add_gridspec(5, 4, hspace=0.35, wspace=0.3,
                          left=0.06, right=0.96, top=0.96, bottom=0.03)

    _plot_reward_curve(fig.add_subplot(gs[0, :2], facecolor=PALETTE['bg']),
                       history, curriculum)
    _plot_success_curve(fig.add_subplot(gs[0, 2:], facecolor=PALETTE['bg']),
                        history, curriculum)

    for i, size in enumerate(curriculum):
        ax = fig.add_subplot(gs[1, i], facecolor=PALETTE['bg'])
        _plot_maze_solution(ax, history['solve_demos'][size], size, i)

    for i, size in enumerate(curriculum):
        ax = fig.add_subplot(gs[2, i], facecolor=PALETTE['bg'])
        _plot_value_map(ax, history['value_maps'][size], size, i)

    for i, size in enumerate(curriculum):
        ax = fig.add_subplot(gs[3, i], facecolor=PALETTE['bg'])
        _plot_policy_map(ax, history['policy_maps'][size], size, i)

    ax_sum = fig.add_subplot(gs[4, :], facecolor=PALETTE['bg'])
    _plot_summary(ax_sum, history, curriculum)

    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"\n📊 Visualization saved → {filepath}")
    return filepath


def _style_ax(ax, title):
    ax.set_title(title, fontsize=13, fontweight='bold', color='white', pad=8)
    ax.tick_params(colors=PALETTE['text'], labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(PALETTE['grid'])


def _plot_reward_curve(ax, history, curriculum):
    _style_ax(ax, '📈 Episode Reward (Smoothed)')
    offset = 0
    for i, size in enumerate(curriculum):
        r = history['rewards'][size]
        smoothed = np.convolve(r, np.ones(25) / 25, mode='valid')
        x = np.arange(len(smoothed)) + offset
        ax.plot(x, smoothed, color=PALETTE['accent'][i],
                linewidth=2, label=f'{size}×{size}')
        ax.fill_between(x, smoothed, alpha=0.08, color=PALETTE['accent'][i])
        if i > 0:
            ax.axvline(offset, color=PALETTE['grid'], ls='--', alpha=0.6)
        offset += len(r)
    ax.set_xlabel('Episode', color=PALETTE['text'], fontsize=10)
    ax.set_ylabel('Reward', color=PALETTE['text'], fontsize=10)
    ax.legend(title='Maze Size', fontsize=9, title_fontsize=9,
              facecolor=PALETTE['wall'], edgecolor=PALETTE['grid'],
              labelcolor='white')
    ax.set_facecolor(PALETTE['bg'])
    ax.grid(True, alpha=0.15, color=PALETTE['grid'])


def _plot_success_curve(ax, history, curriculum):
    _style_ax(ax, '🎯 Maze Solving Success Rate')
    offset = 0
    for i, size in enumerate(curriculum):
        s = np.array(history['successes'][size]) * 100
        smoothed = np.convolve(s, np.ones(30) / 30, mode='valid')
        x = np.arange(len(smoothed)) + offset
        ax.plot(x, smoothed, color=PALETTE['accent'][i],
                linewidth=2, label=f'{size}×{size}')
        ax.fill_between(x, smoothed, alpha=0.08, color=PALETTE['accent'][i])
        if i > 0:
            ax.axvline(offset, color=PALETTE['grid'], ls='--', alpha=0.6)
        offset += len(history['successes'][size])
    ax.set_xlabel('Episode', color=PALETTE['text'], fontsize=10)
    ax.set_ylabel('Success %', color=PALETTE['text'], fontsize=10)
    ax.set_ylim(-5, 105)
    ax.legend(title='Maze Size', fontsize=9, title_fontsize=9,
              facecolor=PALETTE['wall'], edgecolor=PALETTE['grid'],
              labelcolor='white')
    ax.set_facecolor(PALETTE['bg'])
    ax.grid(True, alpha=0.15, color=PALETTE['grid'])


def _plot_maze_solution(ax, demo_data, size, idx):
    maze, path, start, goal, solved = demo_data
    img = np.zeros((size, size, 3))
    for r in range(size):
        for c in range(size):
            if maze[r, c] == MazeEnv.WALL:
                img[r, c] = mcolors.to_rgb(PALETTE['wall'])
            else:
                img[r, c] = [0.12, 0.12, 0.18]
    ax.imshow(img, interpolation='nearest')

    if len(path) > 1:
        color = PALETTE['accent'][idx]
        pa = np.array(path)
        for j in range(len(pa) - 1):
            alpha = 0.3 + 0.7 * j / len(pa)
            ax.plot([pa[j, 1], pa[j+1, 1]], [pa[j, 0], pa[j+1, 0]],
                   '-', color=color, linewidth=2.5, alpha=alpha)

    ax.plot(start[1], start[0], 'o', color=PALETTE['start'],
           markersize=10, zorder=5, markeredgecolor='white', markeredgewidth=1)
    ax.plot(goal[1], goal[0], '*', color=PALETTE['goal'],
           markersize=14, zorder=5, markeredgecolor='white', markeredgewidth=0.5)

    status = '✅ Solved' if solved else '❌ Failed'
    steps = len(path) - 1
    ax.set_title(f'{size}×{size}  {status}  ({steps} steps)',
                fontsize=11, fontweight='bold', color='white', pad=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _plot_value_map(ax, vmap_data, size, idx):
    maze, vmap, goal = vmap_data
    masked = np.ma.masked_where(np.isnan(vmap), vmap)
    cmap = plt.cm.magma.copy()
    cmap.set_bad(color=PALETTE['wall'])
    im = ax.imshow(masked, cmap=cmap, interpolation='nearest')
    ax.plot(goal[1], goal[0], '*', color=PALETTE['goal'],
           markersize=12, zorder=5, markeredgecolor='white', markeredgewidth=0.5)
    ax.set_title(f'{size}×{size}  V(s) Heatmap',
                fontsize=11, fontweight='bold', color='white', pad=6)
    ax.set_xticks([])
    ax.set_yticks([])
    cb = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.ax.tick_params(colors=PALETTE['text'], labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _plot_policy_map(ax, policy_data, size, idx):
    maze, policy, goal = policy_data
    img = np.zeros((size, size, 3))
    for r in range(size):
        for c in range(size):
            if maze[r, c] == MazeEnv.WALL:
                img[r, c] = mcolors.to_rgb(PALETTE['wall'])
            else:
                img[r, c] = [0.12, 0.12, 0.18]
    ax.imshow(img, interpolation='nearest')

    arrow_symbols = ['↑', '↓', '←', '→']
    for r in range(size):
        for c in range(size):
            if policy[r, c] >= 0:
                a = policy[r, c]
                ax.annotate(arrow_symbols[a], (c, r),
                           color=PALETTE['accent'][idx],
                           fontsize=max(6, 14 - size),
                           ha='center', va='center', fontweight='bold')

    ax.plot(goal[1], goal[0], '*', color=PALETTE['goal'],
           markersize=12, zorder=5, markeredgecolor='white', markeredgewidth=0.5)
    ax.set_title(f'{size}×{size}  Greedy Policy',
                fontsize=11, fontweight='bold', color='white', pad=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _plot_summary(ax, history, curriculum):
    ax.axis('off')
    lines = ["  📊  Training Summary\n"]
    for size in curriculum:
        sr = np.mean(history['successes'][size][-50:]) * 100
        rw = np.mean(history['rewards'][size][-50:])
        _, _, _, _, solved = history['solve_demos'][size]
        demo = '✅' if solved else '❌'
        lines.append(f"    {size}×{size} Maze  │  Success: {sr:5.1f}%  │  "
                     f"Avg Reward: {rw:7.2f}  │  Demo: {demo}")

    lines.append(f"\n  🔧  Dueling Double DQN + PER (lr=1e-4, γ=0.99) · "
                f"MLP (256h, ReLU) · Curriculum: " +
                " → ".join(f"{s}×{s}" for s in curriculum))

    text = "\n".join(lines)
    ax.text(0.05, 0.5, text, transform=ax.transAxes, fontsize=12,
           fontfamily='monospace', va='center', color='white',
           bbox=dict(boxstyle='round,pad=0.8', facecolor=PALETTE['wall'],
                    edgecolor=PALETTE['grid'], linewidth=1.5))


# ════════════════════════════════════════════════════════════════
#  5. Main
# ════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   🚀 RL Maze Explorer — DQN + PER + Curriculum          ║")
    print("╚══════════════════════════════════════════════════════════╝")

    OUTPUT_DIR = 'results'

    history, curriculum, trainer = train_curriculum(
        curriculum=[5, 7, 9, 11],
        episodes_per_level=2000,
    )

    viz_path = visualize(history, curriculum, output_dir=OUTPUT_DIR)

    # Save model
    model_path = os.path.join(OUTPUT_DIR, 'dqn_maze_model_v1.pt')
    torch.save(trainer.model.state_dict(), model_path)
    print(f"💾 Model saved → {model_path}")

    print("\n🎉 Done! Check 'results/' for outputs.")
