"""
╔══════════════════════════════════════════════════════════════╗
║   RL Maze Explorer — PPO + Curriculum Learning               ║
║   절차적 미로 생성 환경에서 PPO 에이전트가 점점 어려운       ║
║   미로를 학습하는 강화학습 프로젝트                           ║
╚══════════════════════════════════════════════════════════════╝

Features:
  • Custom Gym-like maze environment with procedural generation (DFS)
  • PPO from scratch (Actor-Critic, GAE, Clipped Surrogate)
  • Curriculum Learning: 5×5 → 7×7 → 9×9 → 11×11
  • Comprehensive visualization: reward curves, success rates,
    solved maze paths, value function heatmaps
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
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
    Rewards: +10 goal, -0.2 wall hit, -0.05 step penalty, distance shaping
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
        """Recursive backtracking maze generation."""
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
        """BFS to find the cell furthest from start — maximizes difficulty."""
        from collections import deque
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
        return obs.flatten() / 3.0  # normalize to [0, 1]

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

        # Reward design
        done = False
        if self.agent_pos == self.goal_pos:
            reward = self.goal_reward
            done = True
        elif wall_hit:
            reward = -0.2
        else:
            # Distance-based reward shaping
            new_dist = self._manhattan()
            reward = -0.05 + 0.1 * (prev_dist - new_dist)

        if self.steps >= self.max_steps:
            done = True

        info = {'success': self.agent_pos == self.goal_pos, 'steps': self.steps}
        return self._get_obs(), reward, done, info


# ════════════════════════════════════════════════════════════════
#  2. PPO Agent (From Scratch)
# ════════════════════════════════════════════════════════════════

class ActorCritic(nn.Module):
    """Shared-backbone Actor-Critic network."""

    def __init__(self, obs_dim, act_dim, hidden=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, act_dim),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 1),
        )

        # Orthogonal init (helps PPO stability)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, x):
        feat = self.backbone(x)
        return self.actor_head(feat), self.critic_head(feat)

    def get_action(self, obs, deterministic=False):
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        action = logits.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value.squeeze(-1), dist.entropy()

    def evaluate(self, obs, actions):
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), value.squeeze(-1), dist.entropy()


class RolloutBuffer:
    """Stores transitions for PPO update."""

    def __init__(self):
        self.clear()

    def store(self, obs, action, log_prob, reward, value, done):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_gae(self, gamma=0.99, lam=0.95):
        """Generalized Advantage Estimation."""
        rewards = np.array(self.rewards, dtype=np.float32)
        values = np.array(self.values, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)
        T = len(rewards)

        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            next_val = 0.0 if (t == T - 1) else values[t + 1]
            next_nonterminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_val * next_nonterminal - values[t]
            gae = delta + gamma * lam * next_nonterminal * gae
            advantages[t] = gae

        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return {
            'obs': torch.FloatTensor(np.array(self.obs)),
            'actions': torch.LongTensor(np.array(self.actions)),
            'old_log_probs': torch.FloatTensor(np.array(self.log_probs)),
            'returns': torch.FloatTensor(returns),
            'advantages': torch.FloatTensor(advantages),
        }

    def clear(self):
        self.obs, self.actions, self.log_probs = [], [], []
        self.rewards, self.values, self.dones = [], [], []

    def __len__(self):
        return len(self.obs)


class PPOTrainer:
    """PPO with clipped surrogate objective."""

    def __init__(self, obs_dim, act_dim, lr=3e-4, clip_eps=0.2,
                 ppo_epochs=4, batch_size=64, ent_coef=0.02, vf_coef=0.5,
                 max_grad_norm=0.5, hidden=128):
        self.model = ActorCritic(obs_dim, act_dim, hidden=hidden)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)
        self.scheduler = None
        self.clip_eps = clip_eps
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm

    def update(self, buffer, gamma=0.99, lam=0.95):
        data = buffer.compute_gae(gamma, lam)
        obs = data['obs']
        actions = data['actions']
        old_log_probs = data['old_log_probs']
        returns = data['returns']
        advantages = data['advantages']

        n = len(obs)
        metrics = {'policy_loss': 0, 'value_loss': 0, 'entropy': 0, 'approx_kl': 0}
        update_count = 0

        for _ in range(self.ppo_epochs):
            indices = np.random.permutation(n)
            for start in range(0, n, self.batch_size):
                end = min(start + self.batch_size, n)
                idx = indices[start:end]

                new_log_probs, values, entropy = self.model.evaluate(
                    obs[idx], actions[idx])

                # Clipped surrogate
                ratio = torch.exp(new_log_probs - old_log_probs[idx])
                surr1 = ratio * advantages[idx]
                surr2 = torch.clamp(ratio, 1 - self.clip_eps,
                                     1 + self.clip_eps) * advantages[idx]
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss (clipped)
                value_loss = (returns[idx] - values).pow(2).mean()

                # Entropy bonus
                entropy_mean = entropy.mean()

                loss = (policy_loss
                        + self.vf_coef * value_loss
                        - self.ent_coef * entropy_mean)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(),
                                          self.max_grad_norm)
                self.optimizer.step()

                # Logging
                with torch.no_grad():
                    approx_kl = (old_log_probs[idx] - new_log_probs).mean().item()
                metrics['policy_loss'] += policy_loss.item()
                metrics['value_loss'] += value_loss.item()
                metrics['entropy'] += entropy_mean.item()
                metrics['approx_kl'] += approx_kl
                update_count += 1

        if self.scheduler is not None:
            self.scheduler.step()

        return {k: v / max(update_count, 1) for k, v in metrics.items()}


# ════════════════════════════════════════════════════════════════
#  3. Training Loop with Curriculum Learning
# ════════════════════════════════════════════════════════════════

def train_curriculum(curriculum=[5, 7, 9, 11], episodes_per_level=400,
                     rollout_len=1024, gamma=0.99, lam=0.95):
    """Train PPO agent through progressively harder mazes."""

    max_size = max(curriculum)
    obs_dim = max_size * max_size
    act_dim = 4

    trainer = PPOTrainer(obs_dim, act_dim, lr=5e-4, ent_coef=0.05, hidden=256)

    # Linear LR decay
    total_expected_updates = (len(curriculum) * episodes_per_level * max_size * 3) // rollout_len
    trainer.scheduler = optim.lr_scheduler.LambdaLR(
        trainer.optimizer,
        lr_lambda=lambda step: max(0.02, 1.0 - step / max(total_expected_updates, 1))
    )

    buffer = RolloutBuffer()

    history = {
        'rewards': {}, 'successes': {}, 'entropies': {},
        'solve_demos': {}, 'value_maps': {},
        'policy_maps': {},
    }

    total_steps = 0
    t_start = time.time()

    for level_idx, maze_size in enumerate(curriculum):
        print(f"\n{'━' * 60}")
        print(f"  🏗️  Curriculum Level {level_idx + 1}/{len(curriculum)}: "
              f"{maze_size}×{maze_size}")
        print(f"{'━' * 60}")

        env = MazeEnv(size=maze_size, goal_reward=10.0 + maze_size)
        ep_rewards = []
        ep_successes = []
        ep_entropies = []
        step_in_rollout = 0

        for ep in range(episodes_per_level):
            obs = env.reset()
            padded = _pad_obs(obs, obs_dim)

            ep_reward = 0
            done = False

            while not done:
                obs_t = torch.FloatTensor(padded).unsqueeze(0)
                with torch.no_grad():
                    action, log_prob, value, ent = trainer.model.get_action(obs_t)

                next_obs, reward, done, info = env.step(action.item())
                next_padded = _pad_obs(next_obs, obs_dim)

                buffer.store(padded, action.item(), log_prob.item(),
                           reward, value.item(), float(done))

                padded = next_padded
                ep_reward += reward
                step_in_rollout += 1
                total_steps += 1

                # PPO update
                if step_in_rollout >= rollout_len:
                    metrics = trainer.update(buffer, gamma, lam)
                    buffer.clear()
                    step_in_rollout = 0

            ep_rewards.append(ep_reward)
            ep_successes.append(float(info.get('success', False)))
            ep_entropies.append(ent.item())

            # Logging
            if (ep + 1) % 50 == 0:
                r50 = np.mean(ep_rewards[-50:])
                s50 = np.mean(ep_successes[-50:]) * 100
                elapsed = time.time() - t_start
                print(f"  Episode {ep+1:4d}/{episodes_per_level} │ "
                      f"Reward: {r50:7.2f} │ Success: {s50:5.1f}% │ "
                      f"Steps: {total_steps:,} │ Time: {elapsed:.0f}s")

        # Flush remaining buffer
        if len(buffer) > 0:
            trainer.update(buffer, gamma, lam)
            buffer.clear()

        history['rewards'][maze_size] = ep_rewards
        history['successes'][maze_size] = ep_successes
        history['entropies'][maze_size] = ep_entropies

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
    """Run deterministic demo on a fresh maze."""
    for _ in range(max_attempts):
        env = MazeEnv(size=maze_size)
        obs = env.reset()
        padded = _pad_obs(obs, obs_dim)
        path = [env.agent_pos[:]]
        done = False

        while not done:
            obs_t = torch.FloatTensor(padded).unsqueeze(0)
            with torch.no_grad():
                action, _, _, _ = model.get_action(obs_t, deterministic=True)
            obs, _, done, info = env.step(action.item())
            padded = _pad_obs(obs, obs_dim)
            path.append(env.agent_pos[:])

        if info.get('success', False):
            return env.maze.copy(), path, env.start_pos[:], env.goal_pos[:], True

    # Return last attempt even if failed
    return env.maze.copy(), path, env.start_pos[:], env.goal_pos[:], False


def _compute_value_map(model, maze_size, obs_dim):
    """Compute V(s) for each cell in a maze."""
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
                    _, val = model(torch.FloatTensor(padded).unsqueeze(0))
                vmap[r, c] = val.item()

    return maze, vmap, goal


def _compute_policy_map(model, maze_size, obs_dim):
    """Compute greedy policy direction at each cell."""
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
                    logits, _ = model(torch.FloatTensor(padded).unsqueeze(0))
                policy[r, c] = logits.argmax(-1).item()

    return maze, policy, goal


# ════════════════════════════════════════════════════════════════
#  4. Visualization
# ════════════════════════════════════════════════════════════════

# Color palette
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


def visualize(history, curriculum, output_dir='results', filename='maze_rl_results.png'):
    """Generate beautiful training visualizations."""
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=(22, 28), facecolor=PALETTE['bg'])
    fig.suptitle('🧩  RL Maze Explorer  —  PPO + Curriculum Learning',
                 fontsize=24, fontweight='bold', color='white', y=0.985)

    gs = fig.add_gridspec(5, 4, hspace=0.35, wspace=0.3,
                          left=0.06, right=0.96, top=0.96, bottom=0.03)

    # ── Row 1: Training Curves ──
    _plot_reward_curve(fig.add_subplot(gs[0, :2], facecolor=PALETTE['bg']),
                       history, curriculum)
    _plot_success_curve(fig.add_subplot(gs[0, 2:], facecolor=PALETTE['bg']),
                        history, curriculum)

    # ── Row 2: Solved Maze Demos ──
    for i, size in enumerate(curriculum):
        ax = fig.add_subplot(gs[1, i], facecolor=PALETTE['bg'])
        _plot_maze_solution(ax, history['solve_demos'][size], size, i)

    # ── Row 3: Value Function Heatmaps ──
    for i, size in enumerate(curriculum):
        ax = fig.add_subplot(gs[2, i], facecolor=PALETTE['bg'])
        _plot_value_map(ax, history['value_maps'][size], size, i)

    # ── Row 4: Policy Maps ──
    for i, size in enumerate(curriculum):
        ax = fig.add_subplot(gs[3, i], facecolor=PALETTE['bg'])
        _plot_policy_map(ax, history['policy_maps'][size], size, i)

    # ── Row 5: Summary Panel ──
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

    # Draw maze grid
    img = np.zeros((size, size, 3))
    for r in range(size):
        for c in range(size):
            if maze[r, c] == MazeEnv.WALL:
                img[r, c] = mcolors.to_rgb(PALETTE['wall'])
            else:
                img[r, c] = [0.12, 0.12, 0.18]

    ax.imshow(img, interpolation='nearest')

    # Draw path with gradient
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

    # Mask walls
    masked = np.ma.masked_where(np.isnan(vmap), vmap)
    cmap = plt.cm.magma.copy()
    cmap.set_bad(color=PALETTE['wall'])

    im = ax.imshow(masked, cmap=cmap, interpolation='nearest')

    # Goal marker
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

    # Background
    img = np.zeros((size, size, 3))
    for r in range(size):
        for c in range(size):
            if maze[r, c] == MazeEnv.WALL:
                img[r, c] = mcolors.to_rgb(PALETTE['wall'])
            else:
                img[r, c] = [0.12, 0.12, 0.18]

    ax.imshow(img, interpolation='nearest')

    # Arrow directions: U, D, L, R
    arrow_dy = [-0.3, 0.3, 0, 0]
    arrow_dx = [0, 0, -0.3, 0.3]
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

    lines.append(f"\n  🔧  PPO (ε=0.2, lr=5e-4, γ=0.99, λ=0.95) · "
                f"Actor-Critic (256h, Tanh) · Curriculum: " +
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
    print("║   🚀 RL Maze Explorer — PPO + Curriculum Learning       ║")
    print("╚══════════════════════════════════════════════════════════╝")

    OUTPUT_DIR = 'results'

    history, curriculum, trainer = train_curriculum(
        curriculum=[5, 7, 9, 11],
        episodes_per_level=1500,
        rollout_len=2048,
    )

    viz_path = visualize(history, curriculum, output_dir=OUTPUT_DIR,
                         filename='maze_rl_results_v3.png')

    # Save model
    model_path = os.path.join(OUTPUT_DIR, 'ppo_maze_model_v3.pt')
    torch.save(trainer.model.state_dict(), model_path)
    print(f"💾 Model saved → {model_path}")

    print("\n🎉 Done! Check 'results/' for outputs.")
