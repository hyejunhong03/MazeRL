"""
╔══════════════════════════════════════════════════════════════╗
║   RL Maze Explorer — PPO + LSTM + Curriculum Learning        ║
║   절차적 미로 생성 환경에서 PPO+LSTM 에이전트가 점점 어려운  ║
║   미로를 학습하는 강화학습 프로젝트                           ║
╚══════════════════════════════════════════════════════════════╝

Features:
  • Custom Gym-like maze environment with procedural generation (DFS)
  • PPO + LSTM (Actor-Critic with recurrent memory)
  • Curriculum Learning: 5×5 → 7×7 → 9×9 → 11×11
  • LSTM enables agent to remember visited paths, avoiding loops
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
    WALL = 1
    PATH = 0
    AGENT = 2
    GOAL = 3
    ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    ACTION_NAMES = ['↑', '↓', '←', '→']

    def __init__(self, size=7, goal_reward=10.0):
        assert size % 2 == 1 and size >= 5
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
#  2. PPO + LSTM Agent
# ════════════════════════════════════════════════════════════════

class ActorCriticLSTM(nn.Module):
    """Actor-Critic with LSTM memory."""

    def __init__(self, obs_dim, act_dim, enc_hidden=256, lstm_hidden=128):
        super().__init__()
        self.lstm_hidden = lstm_hidden

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, enc_hidden), nn.Tanh(),
            nn.Linear(enc_hidden, enc_hidden), nn.Tanh(),
        )
        self.lstm = nn.LSTM(enc_hidden, lstm_hidden, batch_first=True)

        self.actor_head = nn.Linear(lstm_hidden, act_dim)
        self.critic_head = nn.Linear(lstm_hidden, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        # Smaller init for LSTM
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(param, gain=1.0)
            elif 'bias' in name:
                nn.init.zeros_(param)

    def init_hidden(self, batch_size=1):
        return (torch.zeros(1, batch_size, self.lstm_hidden),
                torch.zeros(1, batch_size, self.lstm_hidden))

    def forward_seq(self, obs_seq, hidden, dones=None):
        """Forward pass on a sequence. obs_seq: (batch, seq_len, obs_dim)"""
        batch, seq_len, _ = obs_seq.shape
        feat = self.encoder(obs_seq)  # (batch, seq_len, enc_hidden)

        # If dones provided, reset hidden at done steps
        if dones is not None:
            outputs = []
            h, c = hidden
            for t in range(seq_len):
                # Reset hidden where done at previous step
                if t > 0:
                    done_mask = dones[:, t - 1].unsqueeze(0).unsqueeze(-1)  # (1, batch, 1)
                    h = h * (1.0 - done_mask)
                    c = c * (1.0 - done_mask)
                out, (h, c) = self.lstm(feat[:, t:t+1, :], (h, c))
                outputs.append(out)
            lstm_out = torch.cat(outputs, dim=1)  # (batch, seq_len, lstm_hidden)
            hidden = (h, c)
        else:
            lstm_out, hidden = self.lstm(feat, hidden)

        logits = self.actor_head(lstm_out)
        values = self.critic_head(lstm_out).squeeze(-1)
        return logits, values, hidden

    def get_action(self, obs, hidden):
        """Single step action selection. obs: (1, obs_dim)"""
        obs = obs.unsqueeze(1)  # (1, 1, obs_dim)
        logits, values, hidden = self.forward_seq(obs, hidden)
        logits = logits.squeeze(1)  # (1, act_dim)
        values = values.squeeze(1)  # (1,)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), values, dist.entropy(), hidden

    def get_action_deterministic(self, obs, hidden):
        obs = obs.unsqueeze(1)
        logits, values, hidden = self.forward_seq(obs, hidden)
        logits = logits.squeeze(1)
        action = logits.argmax(-1)
        return action, hidden


class SequenceRolloutBuffer:
    """Stores transitions preserving sequence order for LSTM training."""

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
            'dones': torch.FloatTensor(np.array(self.dones)),
        }

    def clear(self):
        self.obs, self.actions, self.log_probs = [], [], []
        self.rewards, self.values, self.dones = [], [], []

    def __len__(self):
        return len(self.obs)


class PPOLSTMTrainer:
    """PPO with LSTM using truncated BPTT."""

    def __init__(self, obs_dim, act_dim, lr=5e-4, clip_eps=0.2,
                 ppo_epochs=4, ent_coef=0.05, vf_coef=0.5,
                 max_grad_norm=0.5, seq_len=32,
                 enc_hidden=256, lstm_hidden=128):
        self.model = ActorCriticLSTM(obs_dim, act_dim,
                                      enc_hidden=enc_hidden,
                                      lstm_hidden=lstm_hidden)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)
        self.scheduler = None
        self.clip_eps = clip_eps
        self.ppo_epochs = ppo_epochs
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.seq_len = seq_len

    def update(self, buffer, gamma=0.99, lam=0.95):
        data = buffer.compute_gae(gamma, lam)
        obs = data['obs']           # (T, obs_dim)
        actions = data['actions']    # (T,)
        old_log_probs = data['old_log_probs']  # (T,)
        returns = data['returns']    # (T,)
        advantages = data['advantages']  # (T,)
        dones = data['dones']        # (T,)

        T = len(obs)
        metrics = {'policy_loss': 0, 'value_loss': 0, 'entropy': 0}
        update_count = 0

        for _ in range(self.ppo_epochs):
            hidden = self.model.init_hidden(batch_size=1)

            for start in range(0, T, self.seq_len):
                end = min(start + self.seq_len, T)
                sl = slice(start, end)
                chunk_len = end - start

                obs_chunk = obs[sl].unsqueeze(0)      # (1, chunk_len, obs_dim)
                act_chunk = actions[sl]                # (chunk_len,)
                old_lp_chunk = old_log_probs[sl]       # (chunk_len,)
                ret_chunk = returns[sl]                # (chunk_len,)
                adv_chunk = advantages[sl]             # (chunk_len,)
                done_chunk = dones[sl].unsqueeze(0)    # (1, chunk_len)

                logits, values, new_hidden = self.model.forward_seq(
                    obs_chunk, hidden, dones=done_chunk)

                logits = logits.squeeze(0)   # (chunk_len, act_dim)
                values = values.squeeze(0)   # (chunk_len,)

                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(act_chunk)
                entropy = dist.entropy().mean()

                # PPO clipped loss
                ratio = torch.exp(new_log_probs - old_lp_chunk)
                surr1 = ratio * adv_chunk
                surr2 = torch.clamp(ratio, 1 - self.clip_eps,
                                     1 + self.clip_eps) * adv_chunk
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = (ret_chunk - values).pow(2).mean()

                loss = (policy_loss
                        + self.vf_coef * value_loss
                        - self.ent_coef * entropy)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(),
                                          self.max_grad_norm)
                self.optimizer.step()

                # Detach hidden for next chunk (truncated BPTT)
                hidden = (new_hidden[0].detach(), new_hidden[1].detach())

                metrics['policy_loss'] += policy_loss.item()
                metrics['value_loss'] += value_loss.item()
                metrics['entropy'] += entropy.item()
                update_count += 1

        if self.scheduler is not None:
            self.scheduler.step()

        return {k: v / max(update_count, 1) for k, v in metrics.items()}


# ════════════════════════════════════════════════════════════════
#  3. Training Loop with Curriculum Learning
# ════════════════════════════════════════════════════════════════

def train_curriculum(curriculum=[5, 7, 9, 11], episodes_per_level=1500,
                     rollout_len=2048, gamma=0.99, lam=0.95):
    max_size = max(curriculum)
    obs_dim = max_size * max_size
    act_dim = 4

    trainer = PPOLSTMTrainer(obs_dim, act_dim, lr=5e-4, ent_coef=0.05,
                              enc_hidden=256, lstm_hidden=128, seq_len=32)

    total_expected_updates = (len(curriculum) * episodes_per_level * max_size * 3) // rollout_len
    trainer.scheduler = optim.lr_scheduler.LambdaLR(
        trainer.optimizer,
        lr_lambda=lambda step: max(0.02, 1.0 - step / max(total_expected_updates, 1))
    )

    buffer = SequenceRolloutBuffer()

    history = {
        'rewards': {}, 'successes': {}, 'entropies': {},
        'solve_demos': {}, 'value_maps': {}, 'policy_maps': {},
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
            hidden = trainer.model.init_hidden(batch_size=1)

            ep_reward = 0
            done = False
            last_ent = 0.0

            while not done:
                obs_t = torch.FloatTensor(padded).unsqueeze(0)
                with torch.no_grad():
                    action, log_prob, value, ent, hidden = \
                        trainer.model.get_action(obs_t, hidden)

                next_obs, reward, done, info = env.step(action.item())
                next_padded = _pad_obs(next_obs, obs_dim)

                buffer.store(padded, action.item(), log_prob.item(),
                           reward, value.item(), float(done))

                padded = next_padded
                ep_reward += reward
                last_ent = ent.item()
                step_in_rollout += 1
                total_steps += 1

                if step_in_rollout >= rollout_len:
                    trainer.update(buffer, gamma, lam)
                    buffer.clear()
                    step_in_rollout = 0

            ep_rewards.append(ep_reward)
            ep_successes.append(float(info.get('success', False)))
            ep_entropies.append(last_ent)

            if (ep + 1) % 50 == 0:
                r50 = np.mean(ep_rewards[-50:])
                s50 = np.mean(ep_successes[-50:]) * 100
                elapsed = time.time() - t_start
                print(f"  Episode {ep+1:4d}/{episodes_per_level} │ "
                      f"Reward: {r50:7.2f} │ Success: {s50:5.1f}% │ "
                      f"Steps: {total_steps:,} │ Time: {elapsed:.0f}s")

        if len(buffer) > 0:
            trainer.update(buffer, gamma, lam)
            buffer.clear()

        history['rewards'][maze_size] = ep_rewards
        history['successes'][maze_size] = ep_successes
        history['entropies'][maze_size] = ep_entropies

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
    for _ in range(max_attempts):
        env = MazeEnv(size=maze_size)
        obs = env.reset()
        padded = _pad_obs(obs, obs_dim)
        hidden = model.init_hidden(batch_size=1)
        path = [env.agent_pos[:]]
        done = False

        while not done:
            obs_t = torch.FloatTensor(padded).unsqueeze(0)
            with torch.no_grad():
                action, hidden = model.get_action_deterministic(obs_t, hidden)
            obs, _, done, info = env.step(action.item())
            padded = _pad_obs(obs, obs_dim)
            path.append(env.agent_pos[:])

        if info.get('success', False):
            return env.maze.copy(), path, env.start_pos[:], env.goal_pos[:], True

    return env.maze.copy(), path, env.start_pos[:], env.goal_pos[:], False


def _compute_value_map(model, maze_size, obs_dim):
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
                obs_t = torch.FloatTensor(padded).unsqueeze(0)
                hidden = model.init_hidden(batch_size=1)
                with torch.no_grad():
                    _, values, _ = model.forward_seq(
                        obs_t.unsqueeze(1), hidden)
                vmap[r, c] = values.item()

    return maze, vmap, goal


def _compute_policy_map(model, maze_size, obs_dim):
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
                obs_t = torch.FloatTensor(padded).unsqueeze(0)
                hidden = model.init_hidden(batch_size=1)
                with torch.no_grad():
                    logits, _, _ = model.forward_seq(
                        obs_t.unsqueeze(1), hidden)
                policy[r, c] = logits.argmax(-1).item()

    return maze, policy, goal


# ════════════════════════════════════════════════════════════════
#  4. Visualization
# ════════════════════════════════════════════════════════════════

PALETTE = {
    'bg': '#0F0F1A', 'wall': '#1A1A2E', 'path': '#E8E8F0',
    'accent': ['#00D2FF', '#00E676', '#FF9100', '#FF4081'],
    'start': '#00E676', 'goal': '#FFD600',
    'grid': '#2A2A40', 'text': '#E0E0E0',
}


def visualize(history, curriculum, output_dir='results',
              filename='ppo_lstm_maze_results_v2.png'):
    os.makedirs(output_dir, exist_ok=True)
    fig = plt.figure(figsize=(22, 28), facecolor=PALETTE['bg'])
    fig.suptitle('🧩  RL Maze Explorer  —  PPO + LSTM + Curriculum',
                 fontsize=24, fontweight='bold', color='white', y=0.985)
    gs = fig.add_gridspec(5, 4, hspace=0.35, wspace=0.3,
                          left=0.06, right=0.96, top=0.96, bottom=0.03)

    _plot_reward_curve(fig.add_subplot(gs[0, :2], facecolor=PALETTE['bg']),
                       history, curriculum)
    _plot_success_curve(fig.add_subplot(gs[0, 2:], facecolor=PALETTE['bg']),
                        history, curriculum)
    for i, size in enumerate(curriculum):
        _plot_maze_solution(fig.add_subplot(gs[1, i], facecolor=PALETTE['bg']),
                            history['solve_demos'][size], size, i)
    for i, size in enumerate(curriculum):
        _plot_value_map(fig.add_subplot(gs[2, i], facecolor=PALETTE['bg']),
                        history['value_maps'][size], size, i)
    for i, size in enumerate(curriculum):
        _plot_policy_map(fig.add_subplot(gs[3, i], facecolor=PALETTE['bg']),
                         history['policy_maps'][size], size, i)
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
        ax.plot(x, smoothed, color=PALETTE['accent'][i], linewidth=2, label=f'{size}×{size}')
        ax.fill_between(x, smoothed, alpha=0.08, color=PALETTE['accent'][i])
        if i > 0: ax.axvline(offset, color=PALETTE['grid'], ls='--', alpha=0.6)
        offset += len(r)
    ax.set_xlabel('Episode', color=PALETTE['text'], fontsize=10)
    ax.set_ylabel('Reward', color=PALETTE['text'], fontsize=10)
    ax.legend(title='Maze Size', fontsize=9, title_fontsize=9,
              facecolor=PALETTE['wall'], edgecolor=PALETTE['grid'], labelcolor='white')
    ax.set_facecolor(PALETTE['bg'])
    ax.grid(True, alpha=0.15, color=PALETTE['grid'])


def _plot_success_curve(ax, history, curriculum):
    _style_ax(ax, '🎯 Maze Solving Success Rate')
    offset = 0
    for i, size in enumerate(curriculum):
        s = np.array(history['successes'][size]) * 100
        smoothed = np.convolve(s, np.ones(30) / 30, mode='valid')
        x = np.arange(len(smoothed)) + offset
        ax.plot(x, smoothed, color=PALETTE['accent'][i], linewidth=2, label=f'{size}×{size}')
        ax.fill_between(x, smoothed, alpha=0.08, color=PALETTE['accent'][i])
        if i > 0: ax.axvline(offset, color=PALETTE['grid'], ls='--', alpha=0.6)
        offset += len(history['successes'][size])
    ax.set_xlabel('Episode', color=PALETTE['text'], fontsize=10)
    ax.set_ylabel('Success %', color=PALETTE['text'], fontsize=10)
    ax.set_ylim(-5, 105)
    ax.legend(title='Maze Size', fontsize=9, title_fontsize=9,
              facecolor=PALETTE['wall'], edgecolor=PALETTE['grid'], labelcolor='white')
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
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)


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
    ax.set_xticks([]); ax.set_yticks([])
    cb = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.ax.tick_params(colors=PALETTE['text'], labelsize=8)
    for spine in ax.spines.values(): spine.set_visible(False)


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
                ax.annotate(arrow_symbols[policy[r, c]], (c, r),
                           color=PALETTE['accent'][idx],
                           fontsize=max(6, 14 - size),
                           ha='center', va='center', fontweight='bold')
    ax.plot(goal[1], goal[0], '*', color=PALETTE['goal'],
           markersize=12, zorder=5, markeredgecolor='white', markeredgewidth=0.5)
    ax.set_title(f'{size}×{size}  Greedy Policy',
                fontsize=11, fontweight='bold', color='white', pad=6)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)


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
    lines.append(f"\n  🔧  PPO+LSTM (lr=5e-4, γ=0.99, λ=0.95) · "
                f"Encoder(256h) + LSTM(128h) · Curriculum: " +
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
    print("║   🚀 RL Maze Explorer — PPO + LSTM + Curriculum         ║")
    print("╚══════════════════════════════════════════════════════════╝")

    OUTPUT_DIR = 'results'

    history, curriculum, trainer = train_curriculum(
        curriculum=[5, 7, 9, 11],
        episodes_per_level=3000,
        rollout_len=2048,
    )

    viz_path = visualize(history, curriculum, output_dir=OUTPUT_DIR)

    model_path = os.path.join(OUTPUT_DIR, 'ppo_lstm_maze_model_v2.pt')
    torch.save(trainer.model.state_dict(), model_path)
    print(f"💾 Model saved → {model_path}")

    print("\n🎉 Done! Check 'results/' for outputs.")
