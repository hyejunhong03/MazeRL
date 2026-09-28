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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os

from mazerl.env import MazeEnv
from mazerl.ppo import pad_obs as _pad_obs, train_curriculum


# ════════════════════════════════════════════════════════════════
#  1–3. Environment, PPO agent, curriculum loop → see mazerl/
#       Below: per-level diagnostics collected after each level
# ════════════════════════════════════════════════════════════════

def collect_level_extras(maze_size, model, obs_dim):
    return {
        'solve_demo': _run_demo(model, maze_size, obs_dim),
        'value_map': _compute_value_map(model, maze_size, obs_dim),
        'policy_map': _compute_policy_map(model, maze_size, obs_dim),
    }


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
        seed=42,
        on_level_end=collect_level_extras,
    )
    for key, src in [('solve_demos', 'solve_demo'), ('value_maps', 'value_map'),
                     ('policy_maps', 'policy_map')]:
        history[key] = {s: ex[src] for s, ex in history['level_extras'].items()}

    viz_path = visualize(history, curriculum, output_dir=OUTPUT_DIR,
                         filename='maze_rl_results_v3.png')

    # Save model
    model_path = os.path.join(OUTPUT_DIR, 'ppo_maze_model_v3.pt')
    torch.save(trainer.model.state_dict(), model_path)
    print(f"💾 Model saved → {model_path}")

    print("\n🎉 Done! Check 'results/' for outputs.")
