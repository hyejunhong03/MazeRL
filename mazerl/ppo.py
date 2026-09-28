"""
PPO from scratch (Actor-Critic, GAE, clipped surrogate) and the curriculum
training loop used by the main experiment (PPO v3 configuration).
"""

import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from .env import MazeEnv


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


def pad_obs(obs, target_dim):
    padded = np.zeros(target_dim, dtype=np.float32)
    padded[:len(obs)] = obs
    return padded


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_curriculum(curriculum=[5, 7, 9, 11], episodes_per_level=400,
                     rollout_len=1024, gamma=0.99, lam=0.95, seed=42,
                     loop_prob=0.0, on_level_end=None, log_every=50):
    """
    Train PPO agent through progressively harder mazes.

    `on_level_end(maze_size, model, obs_dim)` is called after each level and
    its return value is stored in history['level_extras'][maze_size]; the main
    script uses it to collect demo solves, value maps and policy maps.
    """
    set_seed(seed)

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
        'rewards': {}, 'successes': {}, 'entropies': {}, 'level_extras': {},
    }

    total_steps = 0
    t_start = time.time()

    for level_idx, maze_size in enumerate(curriculum):
        print(f"\n{'━' * 60}")
        print(f"  🏗️  Curriculum Level {level_idx + 1}/{len(curriculum)}: "
              f"{maze_size}×{maze_size}")
        print(f"{'━' * 60}")

        env = MazeEnv(size=maze_size, goal_reward=10.0 + maze_size,
                      loop_prob=loop_prob)
        ep_rewards = []
        ep_successes = []
        ep_entropies = []
        step_in_rollout = 0

        for ep in range(episodes_per_level):
            obs = env.reset()
            padded = pad_obs(obs, obs_dim)

            ep_reward = 0
            done = False

            while not done:
                obs_t = torch.FloatTensor(padded).unsqueeze(0)
                with torch.no_grad():
                    action, log_prob, value, ent = trainer.model.get_action(obs_t)

                next_obs, reward, done, info = env.step(action.item())
                next_padded = pad_obs(next_obs, obs_dim)

                buffer.store(padded, action.item(), log_prob.item(),
                           reward, value.item(), float(done))

                padded = next_padded
                ep_reward += reward
                step_in_rollout += 1
                total_steps += 1

                # PPO update
                if step_in_rollout >= rollout_len:
                    trainer.update(buffer, gamma, lam)
                    buffer.clear()
                    step_in_rollout = 0

            ep_rewards.append(ep_reward)
            ep_successes.append(float(info.get('success', False)))
            ep_entropies.append(ent.item())

            # Logging
            if (ep + 1) % log_every == 0:
                r50 = np.mean(ep_rewards[-50:])
                s50 = np.mean(ep_successes[-50:]) * 100
                elapsed = time.time() - t_start
                print(f"  Episode {ep+1:4d}/{episodes_per_level} │ "
                      f"Reward: {r50:7.2f} │ Success: {s50:5.1f}% │ "
                      f"Steps: {total_steps:,} │ Time: {elapsed:.0f}s",
                      flush=True)

        # Flush remaining buffer
        if len(buffer) > 0:
            trainer.update(buffer, gamma, lam)
            buffer.clear()

        history['rewards'][maze_size] = ep_rewards
        history['successes'][maze_size] = ep_successes
        history['entropies'][maze_size] = ep_entropies

        if on_level_end is not None:
            history['level_extras'][maze_size] = on_level_end(
                maze_size, trainer.model, obs_dim)

    elapsed = time.time() - t_start
    print(f"\n✅ Training complete! Total steps: {total_steps:,} | Time: {elapsed:.1f}s")
    history['total_steps'] = total_steps
    history['wall_time'] = elapsed

    return history, curriculum, trainer
