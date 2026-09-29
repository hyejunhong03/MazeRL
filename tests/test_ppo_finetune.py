import copy

import numpy as np
import torch

from mazerl.ppo import PPOTrainer, RolloutBuffer


def _buffer(n=128, obs_dim=121, seed=0):
    rng = np.random.default_rng(seed)
    buf = RolloutBuffer()
    for t in range(n):
        buf.store(rng.random(obs_dim).astype(np.float32), int(rng.integers(4)),
                  -1.386, float(rng.normal()), 0.0, float(t % 16 == 15))
    return buf


def test_critic_only_update_leaves_policy_unchanged():
    torch.manual_seed(0)
    trainer = PPOTrainer(121, 4, hidden=64)
    before = copy.deepcopy(trainer.model.state_dict())
    trainer.update(_buffer(), critic_only=True)
    after = trainer.model.state_dict()
    for k in before:
        changed = not torch.equal(before[k], after[k])
        assert changed == k.startswith('critic_head'), k


def test_separate_critic_value_loss_does_not_touch_backbone():
    torch.manual_seed(0)
    trainer = PPOTrainer(121, 4, hidden=64, separate_critic=True)
    x = torch.rand(8, 121)
    _, value = trainer.model(x)
    value.sum().backward()
    assert all(p.grad is None for p in trainer.model.backbone.parameters())
    assert all(p.grad is None for p in trainer.model.actor_head.parameters())


def test_ref_kl_is_zero_when_policy_equals_reference():
    torch.manual_seed(0)
    trainer = PPOTrainer(121, 4, hidden=64, kl_coef=1.0)
    trainer.ref_model = copy.deepcopy(trainer.model)
    trainer.ppo_epochs = 1
    trainer.batch_size = 1024  # a single minibatch → KL measured before any step
    metrics = trainer.update(_buffer())
    assert abs(metrics['ref_kl']) < 1e-6
