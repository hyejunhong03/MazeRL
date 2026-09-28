"""
Imitation learning from a BFS expert: dataset collection, Behavior Cloning
and DAgger.

Labels are *sets* of optimal actions (a 4-way boolean mask), because in mazes
with loops several moves can be equally short. The BC loss maximises the total
probability the policy puts on the optimal set:

    loss = -log Σ_{a ∈ optimal} π(a | s)

In perfect mazes the set always has exactly one action, and this reduces to
ordinary cross-entropy.

The policy network is the same ActorCritic used by PPO, so a BC/DAgger
checkpoint can initialise PPO directly (stage 2). Only the backbone and the
actor head receive gradients here; the critic head is left untouched.
"""

import numpy as np
import torch
import torch.nn.functional as F

from .env import MazeEnv, bfs_distances
from .ppo import pad_obs


def optimal_action_mask(dist, pos):
    """Actions that move one step closer to the goal (dist = BFS from goal)."""
    r, c = pos
    mask = np.zeros(4, dtype=bool)
    for a, (dy, dx) in enumerate(MazeEnv.ACTIONS):
        d = dist[r + dy, c + dx]
        if d >= 0 and d == dist[r, c] - 1:
            mask[a] = True
    return mask


class Dataset:
    """Growing (obs, optimal-action mask) store."""

    def __init__(self, obs_dim):
        self.obs_dim = obs_dim
        self.obs, self.mask = [], []

    def add(self, obs, mask):
        self.obs.append(pad_obs(obs, self.obs_dim))
        self.mask.append(mask)

    def __len__(self):
        return len(self.obs)

    def tensors(self):
        return (torch.as_tensor(np.array(self.obs)),
                torch.as_tensor(np.array(self.mask)))


def collect_expert_demos(dataset, sizes, n_per_size, rng, loop_prob=0.0):
    """Roll out the expert from start to goal and record every state."""
    for size in sizes:
        env = MazeEnv(size=size, loop_prob=loop_prob, rng=rng)
        for _ in range(n_per_size):
            obs = env.reset()
            dist = bfs_distances(env.maze, env.goal_pos)
            done = False
            while not done:
                mask = optimal_action_mask(dist, env.agent_pos)
                dataset.add(obs, mask)
                obs, _, done, _ = env.step(int(np.argmax(mask)))
    return dataset


def bc_loss(logits, mask):
    log_probs = F.log_softmax(logits, dim=-1)
    return -torch.logsumexp(log_probs.masked_fill(~mask, float('-inf')), dim=-1).mean()


def train_bc(model, dataset, epochs, batch_size=256, lr=3e-4, optimizer=None,
             gen=None):
    """Supervised training on the dataset; returns (optimizer, per-epoch loss, acc)."""
    X, M = dataset.tensors()
    params = list(model.backbone.parameters()) + list(model.actor_head.parameters())
    if optimizer is None:
        optimizer = torch.optim.Adam(params, lr=lr)
    model.train()
    losses, accs = [], []
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=gen)
        tot_loss, tot_acc = 0.0, 0.0
        for start in range(0, len(X), batch_size):
            idx = perm[start:start + batch_size]
            logits, _ = model(X[idx])
            loss = bc_loss(logits, M[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            with torch.no_grad():
                pred = logits.argmax(-1)
                acc = M[idx][torch.arange(len(idx)), pred].float().mean()
            tot_loss += loss.item() * len(idx)
            tot_acc += acc.item() * len(idx)
        losses.append(tot_loss / len(X))
        accs.append(tot_acc / len(X))
    model.eval()
    return optimizer, losses, accs


@torch.no_grad()
def collect_dagger_states(dataset, model, sizes, n_per_size, rng, beta,
                          loop_prob=0.0, max_visits=3):
    """
    Run a β-mixture of expert and greedy learner; label every visited state
    with the expert's optimal actions.

    A greedy learner in a deterministic maze loops forever once it revisits a
    state, so an episode ends when any state is visited `max_visits` times
    (those looping states are exactly the ones that need labels). Each state
    is added at most once per episode. Returns the learner's success rate
    during collection.
    """
    obs_dim = dataset.obs_dim
    successes = []
    for size in sizes:
        env = MazeEnv(size=size, loop_prob=loop_prob, rng=rng)
        for _ in range(n_per_size):
            obs = env.reset()
            dist = bfs_distances(env.maze, env.goal_pos)
            visits = {}
            done = False
            info = {'success': False}
            while not done:
                key = tuple(env.agent_pos)
                visits[key] = visits.get(key, 0) + 1
                if visits[key] > max_visits:
                    break
                mask = optimal_action_mask(dist, env.agent_pos)
                if visits[key] == 1:
                    dataset.add(obs, mask)
                if rng.random() < beta:
                    action = int(np.argmax(mask))
                else:
                    x = torch.as_tensor(pad_obs(obs, obs_dim)).unsqueeze(0)
                    action = int(model(x)[0].argmax(-1).item())
                obs, _, done, info = env.step(action)
            successes.append(info['success'])
    return float(np.mean(successes))
