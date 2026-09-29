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
    """
    Shared-backbone Actor-Critic network.

    separate_critic=True gives the critic its own MLP on the raw observation,
    so value-loss gradients never reach the actor's backbone (used when
    fine-tuning a pretrained actor). `critic_head` then holds that whole MLP.
    """

    def __init__(self, obs_dim, act_dim, hidden=128, separate_critic=False):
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
        self.separate_critic = separate_critic
        if separate_critic:
            self.critic_head = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden // 2),
                nn.Tanh(),
                nn.Linear(hidden // 2, 1),
            )
        else:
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
        value = self.critic_head(x if self.separate_critic else feat)
        return self.actor_head(feat), value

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
    """
    PPO with clipped surrogate objective.

    Fine-tuning extras (both off by default):
      ref_model / kl_coef — add kl_coef · KL(π_ref ‖ π) on each minibatch,
                            keeping the policy close to a frozen reference
                            (the BC policy it was initialised from)
      update(critic_only=True) — fit only the critic head (backbone and actor
                            untouched), used to warm up a fresh critic on top
                            of a pretrained actor before policy updates start
    """

    def __init__(self, obs_dim, act_dim, lr=3e-4, clip_eps=0.2,
                 ppo_epochs=4, batch_size=64, ent_coef=0.02, vf_coef=0.5,
                 max_grad_norm=0.5, hidden=128, ref_model=None, kl_coef=0.0,
                 separate_critic=False):
        self.model = ActorCritic(obs_dim, act_dim, hidden=hidden,
                                 separate_critic=separate_critic)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.model.critic_head.parameters(),
                                           lr=lr, eps=1e-5)
        self.ref_model = ref_model
        self.kl_coef = kl_coef
        self.scheduler = None
        self.clip_eps = clip_eps
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm

    def update(self, buffer, gamma=0.99, lam=0.95, critic_only=False):
        data = buffer.compute_gae(gamma, lam)
        obs = data['obs']
        actions = data['actions']
        old_log_probs = data['old_log_probs']
        returns = data['returns']
        advantages = data['advantages']

        n = len(obs)
        metrics = {'policy_loss': 0, 'value_loss': 0, 'entropy': 0,
                   'approx_kl': 0, 'ref_kl': 0}
        update_count = 0

        for _ in range(self.ppo_epochs):
            indices = np.random.permutation(n)
            for start in range(0, n, self.batch_size):
                end = min(start + self.batch_size, n)
                idx = indices[start:end]

                logits, values = self.model(obs[idx])
                values = values.squeeze(-1)
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(actions[idx])
                entropy = dist.entropy()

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

                if critic_only:
                    self.model.zero_grad()
                    (self.vf_coef * value_loss).backward()
                    nn.utils.clip_grad_norm_(self.model.critic_head.parameters(),
                                              self.max_grad_norm)
                    self.critic_optimizer.step()
                    ref_kl = torch.zeros(())
                else:
                    loss = (policy_loss
                            + self.vf_coef * value_loss
                            - self.ent_coef * entropy_mean)

                    ref_kl = torch.zeros(())
                    if self.ref_model is not None:
                        with torch.no_grad():
                            ref_logp = torch.log_softmax(self.ref_model(obs[idx])[0], -1)
                        ref_kl = (ref_logp.exp()
                                  * (ref_logp - torch.log_softmax(logits, -1))).sum(-1).mean()
                        loss = loss + self.kl_coef * ref_kl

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
                metrics['ref_kl'] += ref_kl.item()
                update_count += 1

        if self.scheduler is not None and not critic_only:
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
                     loop_prob=0.0, on_level_end=None, log_every=50,
                     obs_model=None):
    """
    Train PPO agent through progressively harder mazes.

    `on_level_end(maze_size, model, obs_dim)` is called after each level and
    its return value is stored in history['level_extras'][maze_size]; the main
    script uses it to collect demo solves, value maps and policy maps.

    `obs_model` (see mazerl.partial) replaces the env's full observation with
    the agent's own, e.g. a local view or a remembered map.
    """
    set_seed(seed)

    max_size = max(curriculum)
    obs_dim = obs_model.dim if obs_model is not None else max_size * max_size
    act_dim = 4

    def observe(env, raw):
        return obs_model.obs(env) if obs_model is not None else pad_obs(raw, obs_dim)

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
            if obs_model is not None:
                obs_model.reset(env)
            padded = observe(env, obs)

            ep_reward = 0
            done = False

            while not done:
                obs_t = torch.FloatTensor(padded).unsqueeze(0)
                with torch.no_grad():
                    action, log_prob, value, ent = trainer.model.get_action(obs_t)

                next_obs, reward, done, info = env.step(action.item())
                next_padded = observe(env, next_obs)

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


def train_mixed(trainer, sizes=(5, 7, 9, 11), total_steps=1_000_000,
                rollout_len=2048, gamma=0.99, lam=0.95, critic_warmup_steps=0,
                rng=None, eval_every=None, eval_fn=None, log_every=100_000,
                shaping_coef=0.1):
    """
    PPO on a stream of mazes whose size is drawn uniformly per episode (no
    curriculum), for a fixed number of environment steps.

    The first `critic_warmup_steps` steps only fit the critic head. LR decays
    linearly (floor 0.02) over the policy-update phase. `eval_fn(model)` is
    called at step 0 and every `eval_every` steps; its outputs form the curve.
    """
    rng = rng if rng is not None else random.Random(0)
    obs_dim = trainer.model.backbone[0].in_features
    envs = {s: MazeEnv(size=s, goal_reward=10.0 + s, rng=rng,
                       shaping_coef=shaping_coef) for s in sizes}

    n_updates = max((total_steps - critic_warmup_steps) // rollout_len, 1)
    trainer.scheduler = optim.lr_scheduler.LambdaLR(
        trainer.optimizer, lr_lambda=lambda u: max(0.02, 1.0 - u / n_updates))

    buffer = RolloutBuffer()
    history = {'curve': [], 'episodes': []}  # episodes: (step, size, success)
    if eval_fn is not None:
        history['curve'].append({'step': 0, **eval_fn(trainer.model)})
    next_eval = eval_every
    next_log = log_every
    steps = 0
    t_start = time.time()

    while steps < total_steps:
        size = rng.choice(list(sizes))
        env = envs[size]
        padded = pad_obs(env.reset(), obs_dim)
        done = False
        while not done:
            with torch.no_grad():
                action, log_prob, value, _ = trainer.model.get_action(
                    torch.as_tensor(padded).unsqueeze(0))
            next_obs, reward, done, info = env.step(action.item())
            buffer.store(padded, action.item(), log_prob.item(), reward,
                         value.item(), float(done))
            padded = pad_obs(next_obs, obs_dim)
            steps += 1

            if len(buffer) >= rollout_len:
                trainer.update(buffer, gamma, lam,
                               critic_only=steps <= critic_warmup_steps)
                buffer.clear()
        history['episodes'].append((steps, size, bool(info['success'])))

        if log_every and steps >= next_log:
            recent = history['episodes'][-400:]
            by_size = {s: np.mean([e[2] for e in recent if e[1] == s] or [np.nan])
                       for s in sizes}
            print(f"  step {steps:>9,} │ train success " +
                  " ".join(f"{s}:{v*100:5.1f}%" for s, v in by_size.items()) +
                  f" │ {time.time() - t_start:.0f}s", flush=True)
            next_log += log_every
        if eval_fn is not None and steps >= next_eval:
            history['curve'].append({'step': steps, **eval_fn(trainer.model)})
            next_eval += eval_every

    if eval_fn is not None and history['curve'][-1]['step'] != steps:
        history['curve'].append({'step': steps, **eval_fn(trainer.model)})
    history['wall_time'] = time.time() - t_start
    return history
