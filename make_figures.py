"""
Regenerate every README figure and GIF from the results in runs/.

    python3 make_figures.py            # all figures + GIFs → figures/
    python3 make_figures.py --no-gif

Numbers are read from runs/<name>_seed{0,1,2}/eval_*.json (mean ± std over
seeds) and curve.json, so re-running after new experiments updates the plots.
GIF rollouts load runs/*/model.pt and replay mazes from the fixed test sets.
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from evaluate import get_test_set
from mazerl.env import MazeEnv
from mazerl.evaluation import ModelPolicy
from mazerl.partial import MapMemory, PartialPolicy, make_obs_model
from mazerl.ppo import ActorCritic

OUT = 'figures'
SEEDS = '[012]'

# Reference palette (dataviz skill, light mode) — categorical slots in fixed order
SURFACE, INK, INK2, MUTED = '#fcfcfb', '#0b0b0b', '#52514e', '#898781'
GRID, AXIS = '#e1e0d9', '#c3c2b7'
S1, S2, S3, S4 = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
    'savefig.facecolor': SURFACE, 'text.color': INK,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'axes.linewidth': 1,
    'xtick.color': MUTED, 'ytick.color': INK2, 'xtick.labelcolor': MUTED,
    'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.titlecolor': INK, 'axes.titlepad': 10,
    'legend.frameon': False, 'legend.fontsize': 9,
})


# ── data ────────────────────────────────────────────────────────

def agg(run, test='perfect', size=11, metric='success'):
    """Mean and std (in %) of one metric over seeds."""
    files = sorted(glob.glob(f'runs/{run}_seed{SEEDS}/eval_{test}.json'))
    if not files:
        raise FileNotFoundError(f'no results for {run} / {test}')
    vals = [json.load(open(f))['results'][str(size)][metric] for f in files]
    return 100 * np.mean(vals), 100 * np.std(vals)


def curves(run, key, size):
    """Validation curve (steps, mean %, std %) over seeds from curve.json."""
    data = [json.load(open(f))['curve']
            for f in sorted(glob.glob(f'runs/{run}_seed{SEEDS}/curve.json'))]
    steps = np.array([p['step'] for p in data[0]])
    vals = np.array([[p[key][str(size)] for p in c] for c in data]) * 100
    return steps, vals.mean(0), vals.std(0)


# ── drawing helpers ─────────────────────────────────────────────

def style(ax, xlabel=None):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)


def hbar(ax, y, value, height, color):
    """Horizontal bar: square at the baseline, 4px-rounded data end.

    Call after the axis limits are final and the canvas has been drawn once,
    so the pixel → data conversion is right.
    """
    if value <= 0:
        return
    rx = min(4 * np.diff(ax.get_xlim())[0] / ax.bbox.width, value / 2)
    ry = min(4 * abs(np.diff(ax.get_ylim())[0]) / ax.bbox.height, height / 2)
    y0, y1 = y - height / 2, y + height / 2
    verts = [(0, y0), (value - rx, y0), (value, y0), (value, y0 + ry),
             (value, y1 - ry), (value, y1), (value - rx, y1), (0, y1), (0, y0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor='none',
                           zorder=2))


def legend_below(ax, handles, labels, ncol=1, y=-0.2):
    ax.legend(handles, labels, loc='upper left', bbox_to_anchor=(0, y), ncol=ncol,
              borderaxespad=0, handlelength=1.4)


def pct(v):
    return f'{v:.0f}%'


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.25)
    plt.close(fig)
    print('wrote', path)


# ── figures ─────────────────────────────────────────────────────

def fig_headline():
    rows = [  # label, run, test set
        ('PPO (scalar input)', 'ppo', 'perfect'),
        ('PPO (one-hot input)', 'po_fullmap_ppo', 'perfect'),
        ('PPO (local 5×5 view)', 'po_local_ppo', 'perfect'),
        ('BC → PPO fine-tune (stabilised)', 'ft_bc2000_warmup_kl_sep', 'perfect'),
        ('DAgger (scalar, 347k labels)', 'dagger', 'perfect'),
        ('BC (scalar, 4k demos/size)', 'demo_n4000', 'perfect'),
        ('BC (scalar, 16k demos/size)', 'demo_n16000', 'perfect'),
        ('BC (one-hot, 4k demos/size)', 'po_fullmap_privileged_fixedstart', 'perfect'),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ys = np.arange(len(rows))[::-1]
    for y, (label, run, test) in zip(ys, rows):
        g, gs = agg(run, test)
        s, ss = agg(run, test + '_sampled')
        ax.plot([g, s], [y, y], color=AXIS, linewidth=2, zorder=1,
                solid_capstyle='round')
        ax.errorbar(g, y, xerr=gs, fmt='none', ecolor=S1, elinewidth=1, zorder=2)
        ax.errorbar(s, y, xerr=ss, fmt='none', ecolor=S2, elinewidth=1, zorder=2)
        ax.scatter([g], [y], s=64, color=S1, edgecolors=SURFACE, linewidths=2,
                   zorder=3, label='greedy (argmax)' if y == ys[0] else None)
        ax.scatter([s], [y], s=64, color=S2, edgecolors=SURFACE, linewidths=2,
                   zorder=3, label='sampled' if y == ys[0] else None)
        ax.text(max(g + gs, s + ss) + 2.5, y, f'{g:.0f}% / {s:.0f}%',
                va='center', color=INK2, fontsize=9)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(-3, 115)
    ax.set_xticks(range(0, 101, 25), [f'{t}%' for t in range(0, 101, 25)])
    style(ax, 'success rate on 200 unseen 11×11 mazes')
    ax.set_title('Imitation beats RL; input encoding matters more than 4× data')
    handles, labels = ax.get_legend_handles_labels()
    legend_below(ax, handles, labels, ncol=2, y=-0.16)
    ax.text(0, -0.27, 'Labels: greedy / sampled. Mean ± std over 3 seeds, '
            'fixed test set, corner start.', transform=ax.transAxes, color=MUTED,
            fontsize=8)
    save(fig, 'headline.png')


def fig_demo_scaling():
    ns = [250, 500, 1000, 2000, 4000, 8000, 16000]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for test, color, label in [('perfect', S1, 'greedy'),
                               ('perfect_sampled', S2, 'sampled')]:
        m, s = np.array([agg(f'demo_n{n}', test) for n in ns]).T
        ax.fill_between(ns, m - s, m + s, color=color, alpha=0.1, linewidth=0)
        ax.plot(ns, m, color=color, linewidth=2, solid_capstyle='round',
                solid_joinstyle='round', label=f'scalar input, {label}')
        ax.scatter(ns, m, s=36, color=color, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.text(ns[-1] * 1.12, m[-1], f'{label} {pct(m[-1])}', va='center',
                color=INK2, fontsize=9)
    g, gs = agg('po_fullmap_privileged_fixedstart', 'perfect')
    ax.errorbar(4000, g, yerr=gs, fmt='none', ecolor=S3, elinewidth=1, zorder=3)
    ax.scatter([4000], [g], s=90, marker='D', color=S3, edgecolors=SURFACE,
               linewidths=2, zorder=4, label='one-hot input, greedy')
    ax.text(4000 / 1.18, g, f'one-hot input, 4k demos: {pct(g)}', ha='right',
            va='center', color=INK2, fontsize=9)
    ax.set_xscale('log', base=2)
    ax.set_xticks(ns, [f'{n:,}' for n in ns])
    ax.set_xlim(200, 30000)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 25), [f'{t}%' for t in range(0, 101, 25)])
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(axis='y', color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', colors=MUTED)
    ax.set_xlabel('expert demonstrations per maze size (log scale)')
    ax.set_ylabel('11×11 success rate')
    ax.set_title('More demos help steadily; the encoding helps more')
    ax.legend(loc='lower right')
    save(fig, 'demo_scaling.png')


def fig_demo_quality():
    rows = [  # label, run, group
        ('clean expert', 'demo_n2000', 0),
        ('random slips ε=0.1  (7.5% wrong labels)', 'demo_noisy_eps0.1', 1),
        ('random slips ε=0.3  (22.5% wrong)', 'demo_noisy_eps0.3', 1),
        ('detour habit  (9.7% wrong)', 'demo_detour', 1),
        ('random slips ε=0.1, relabelled (DART)', 'demo_dart_eps0.1', 2),
        ('random slips ε=0.3, relabelled (DART)', 'demo_dart_eps0.3', 2),
        ('detour habit, relabelled', 'demo_detour_expertlabel', 2),
    ]
    groups = [(S1, 'clean expert demos'),
              (S2, 'teleop-style: the executed action is the label'),
              (S3, 'same states, expert action as the label')]
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ys = np.arange(len(rows))[::-1]
    ax.set_xlim(0, 112)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    fig.canvas.draw()
    for y, (label, run, grp) in zip(ys, rows):
        m, s = agg(run, 'perfect', size=9)
        hbar(ax, y, m, 0.56, groups[grp][0])
        ax.errorbar(m, y, xerr=s, fmt='none', ecolor=INK2, elinewidth=1, zorder=3)
        ax.text(m + s + 2, y, pct(m), va='center', color=INK2, fontsize=9)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xticks(range(0, 101, 25), [f'{t}%' for t in range(0, 101, 25)])
    style(ax, '9×9 success rate (greedy), 2,000 demos per size')
    ax.set_title('A systematic habit hurts far more than random slips')
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in groups]
    legend_below(ax, handles, [t for _, t in groups], y=-0.17)
    save(fig, 'demo_quality.png')


def fig_finetune():
    variants = [('naive', 'ft_bc1000_naive', S1),
                ('critic warm-up', 'ft_bc1000_warmup', S2),
                ('warm-up + KL', 'ft_bc1000_warmup_kl', S3),
                ('separate critic + warm-up + KL', 'ft_bc1000_warmup_kl_sep', S4)]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    panels = [('val_greedy', 9, '9×9, greedy'), ('val_sampled', 11, '11×11, sampled')]
    for ax, (key, size, title) in zip(axes, panels):
        start = None
        for label, run, color in variants:
            x, m, s = curves(run, key, size)
            start = m[0]
            ax.fill_between(x / 1e6, m - s, m + s, color=color, alpha=0.1, linewidth=0)
            ax.plot(x / 1e6, m, color=color, linewidth=2, label=label,
                    solid_capstyle='round', solid_joinstyle='round')
        ax.axhline(start, color=MUTED, linewidth=1, zorder=0)
        ax.text(1.015, start, 'BC\nstart', ha='left', va='center', color=MUTED,
                fontsize=8, transform=ax.get_yaxis_transform())
        ax.axvspan(0, 0.1, color=GRID, alpha=0.5, linewidth=0, zorder=0)
        ax.text(0.05, 103, 'critic\nwarm-up', ha='center', va='top', color=MUTED,
                fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 105)
        ax.set_xlabel('environment steps (millions)')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.grid(axis='y', color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED)
    axes[0].set_yticks(range(0, 101, 25), [f'{t}%' for t in range(0, 101, 25)])
    axes[0].set_ylabel('validation success')
    fig.suptitle('PPO fine-tuning erases a BC policy unless both safeguards are on',
                 x=0.06, ha='left', fontweight='bold', fontsize=12, y=1.08)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper left', ncol=4,
               bbox_to_anchor=(0.055, 1.02))
    fig.text(0.06, -0.08, 'Starting from BC with 1,000 demos/size. Shaded: ± std over 3 '
             'seeds. Grey band: only the critic is trained.\nLeft panel: "critic '
             'warm-up" sits under "warm-up + KL" at 0% after 0.2M steps.',
             color=MUTED, fontsize=8)
    save(fig, 'finetune_curves.png')


def fig_partial():
    rows = [  # label, privileged run, optimistic run
        ('full maze, scalar input', 'po_full_privileged', None),
        ('full maze, one-hot input', 'po_fullmap_privileged', None),
        ('local 5×5 view, no memory', 'po_local_privileged', 'po_local_optimistic'),
        ('remembered map, 5×5 view', 'po_map_privileged', 'po_map_optimistic'),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    ys = np.arange(len(rows))[::-1] * 1.0
    h = 0.34
    ax.set_xlim(0, 105)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    fig.canvas.draw()
    for y, (label, priv, opt) in zip(ys, rows):
        for run, color, dy in [(priv, S1, h / 2 + 0.02), (opt, S2, -h / 2 - 0.02)]:
            if run is None:
                continue
            m, s = agg(run, 'perfect_rs')
            yy = y + (dy if opt is not None else 0)
            hbar(ax, yy, m, h, color)
            ax.text(m + 2, yy, pct(m), va='center', color=INK2, fontsize=9)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xticks(range(0, 101, 25), [f'{t}%' for t in range(0, 101, 25)])
    style(ax, '11×11 success rate (greedy), random start positions')
    ax.set_title('Partial observation: a memory map + the all-knowing teacher wins')
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (S1, S2)]
    legend_below(ax, handles, ['imitating the privileged teacher (sees the whole maze)',
                               'imitating the optimistic teacher (sees only the map)'],
                 y=-0.2)
    save(fig, 'partial_observation.png')


# ── GIFs ────────────────────────────────────────────────────────

MAZE_WALL, MAZE_FREE, FOG = '#3a3a37', '#f0efec', '#b9b8b0'


def rollout(policy, size, maze, start, goal, record_memory=False):
    env = MazeEnv(size=size)
    obs = env.reset(maze=maze, start=start, goal=goal)
    policy.reset(env)
    frames = [(tuple(env.agent_pos), None)]
    done = False
    while not done:
        obs, _, done, info = env.step(policy.act(obs, env))
        mem = None
        if record_memory:
            mem = policy.obs_model.free[:size, :size] + policy.obs_model.wall[:size, :size]
        frames.append((tuple(env.agent_pos), mem))
    return frames, info['success']


def load(run, obs_kind=None, seed=0):
    dim = make_obs_model(obs_kind).dim if obs_kind else 121
    model = ActorCritic(dim, 4, hidden=256)
    model.load_state_dict(torch.load(f'runs/{run}_seed{seed}/model.pt', map_location='cpu'))
    return model


def draw_maze(ax, maze, known=None):
    rgb = np.where(maze[..., None] == MazeEnv.WALL,
                   matplotlib.colors.to_rgb(MAZE_WALL),
                   matplotlib.colors.to_rgb(MAZE_FREE))
    if known is not None:
        rgb = np.where(known[..., None] > 0, rgb, matplotlib.colors.to_rgb(FOG))
    ax.imshow(rgb, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def gif_compare(max_frames=120):
    """Same unseen 11×11 maze: PPO (sampled) vs BC with one-hot input (greedy)."""
    test = get_test_set('perfect')
    idx = next(i for i, ep in enumerate(test[11])
               if rollout(PartialPolicy(load('po_fullmap_privileged_fixedstart', 'fullmap'),
                                        make_obs_model('fullmap')), 11, *ep[:3])[1])
    maze, start, goal, _ = test[11][idx]
    ppo = ModelPolicy(load('ppo'), 121, sample=True, seed=1)
    bc = PartialPolicy(load('po_fullmap_privileged_fixedstart', 'fullmap'),
                       make_obs_model('fullmap'))
    runs = [('PPO (sampled)', rollout(ppo, 11, maze, start, goal)),
            ('BC, one-hot input', rollout(bc, 11, maze, start, goal))]
    n = min(max(len(f) for _, (f, _) in runs), max_frames)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6))
    arts = []
    for ax, (title, (frames, ok)) in zip(axes, runs):
        draw_maze(ax, maze)
        ax.scatter([goal[1]], [goal[0]], marker='*', s=260, color=S4, edgecolors=INK,
                   linewidths=0.8, zorder=3)
        trail, = ax.plot([], [], color=S1, linewidth=2, alpha=0.45,
                         solid_capstyle='round', solid_joinstyle='round')
        dot = ax.scatter([], [], s=110, color=S1, edgecolors=SURFACE, linewidths=2, zorder=4)
        label = ax.set_title(title, fontsize=9, loc='center')
        arts.append((frames, ok, trail, dot, label, title))
    fig.suptitle('Same unseen 11×11 maze', fontweight='bold', fontsize=11, y=1.0)

    def update(t):
        for frames, ok, trail, dot, label, title in arts:
            k = min(t, len(frames) - 1)
            path = np.array([p for p, _ in frames[:k + 1]])
            trail.set_data(path[:, 1], path[:, 0])
            dot.set_offsets([[path[-1, 1], path[-1, 0]]])
            if k == len(frames) - 1:
                label.set_text(f"{title}\n{'solved' if ok else 'gave up'} in {k} steps")
            elif t >= n - 1:  # clip ends before this episode does
                label.set_text(f'{title}\nnot solved by step {k} (limit 363)')
            else:
                label.set_text(f'{title}\nstep {k}')
        return []

    anim = FuncAnimation(fig, update, frames=n + 12, interval=90)
    os.makedirs(OUT, exist_ok=True)
    anim.save(os.path.join(OUT, 'rollout_compare.gif'), writer=PillowWriter(fps=11))
    plt.close(fig)
    print('wrote', os.path.join(OUT, 'rollout_compare.gif'))


def gif_partial():
    """Map student exploring from a random start; unseen cells stay fogged."""
    test = get_test_set('perfect_rs')
    model = load('po_map_privileged', 'map')
    chosen = None
    for maze, start, goal, shortest in test[11]:
        policy = PartialPolicy(model, MapMemory())
        frames, ok = rollout(policy, 11, maze, start, goal, record_memory=True)
        if ok and len(frames) - 1 > shortest + 4:  # a run that has to backtrack
            chosen = (maze, start, goal, frames)
            break
    maze, start, goal, frames = chosen
    fig, ax = plt.subplots(figsize=(3.6, 3.9))
    draw_maze(ax, maze, frames[1][1])
    img = ax.images[0]
    ax.scatter([goal[1]], [goal[0]], marker='*', s=260, color=S4, edgecolors=INK,
               linewidths=0.8, zorder=3)
    trail, = ax.plot([], [], color=S1, linewidth=2, alpha=0.45,
                     solid_capstyle='round', solid_joinstyle='round')
    dot = ax.scatter([], [], s=110, color=S1, edgecolors=SURFACE, linewidths=2, zorder=4)
    title = ax.set_title('', fontsize=9, loc='center')
    fig.suptitle('Partial view (5×5) + remembered map', fontweight='bold',
                 fontsize=10, y=0.98)

    def update(t):
        k = min(t, len(frames) - 1)
        known = frames[max(k, 1)][1]
        rgb = np.where(maze[..., None] == MazeEnv.WALL,
                       matplotlib.colors.to_rgb(MAZE_WALL),
                       matplotlib.colors.to_rgb(MAZE_FREE))
        img.set_data(np.where(known[..., None] > 0, rgb, matplotlib.colors.to_rgb(FOG)))
        path = np.array([p for p, _ in frames[:k + 1]])
        trail.set_data(path[:, 1], path[:, 0])
        dot.set_offsets([[path[-1, 1], path[-1, 0]]])
        title.set_text('grey = never seen · reached the goal' if k == len(frames) - 1
                       else f'grey = never seen · step {k}')
        return []

    anim = FuncAnimation(fig, update, frames=len(frames) + 12, interval=110)
    anim.save(os.path.join(OUT, 'partial_explore.gif'), writer=PillowWriter(fps=9))
    plt.close(fig)
    print('wrote', os.path.join(OUT, 'partial_explore.gif'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-gif', action='store_true')
    args = ap.parse_args()
    fig_headline()
    fig_demo_scaling()
    fig_demo_quality()
    fig_finetune()
    fig_partial()
    if not args.no_gif:
        gif_compare()
        gif_partial()


if __name__ == '__main__':
    main()
