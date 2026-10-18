"""Preview the full hybrid observation: actor image + vector, critic image + vector."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from swarm_pettingzoo_env import SwarmParallelEnv
from swarm_image_obs_v2 import (
    render_actor_image_v2, render_critic_image_v2,
    ACTOR_NAMES_V2, CRITIC_NAMES_V2,
)
from train_and_compare import CURRICULUM_STAGES, _stage_env_kwargs

ACTOR_VEC_NAMES = [
    "unc", "goal_dist", "goal_align", "nbr_align", "goal_vs_nbr",
    "in_swarm", "swarm_mean_align", "frames_norm", "n_nbrs_norm", "progress",
]
CRITIC_FEAT_NAMES = [
    "pos_x", "pos_y", "unc", "goal_dist", "goal_align",
    "mode", "swarm_align", "frames", "n_nbrs", "progress",
]


def main():
    stage = CURRICULUM_STAGES[0]
    kwargs = _stage_env_kwargs(stage, 42)
    kwargs['obs_kind'] = 'hybrid'
    kwargs['img_actor_size'] = 128
    kwargs['img_critic_size'] = 128
    kwargs['dt'] = 1.0
    kwargs['sense_radius'] = 50.0
    env = SwarmParallelEnv(**kwargs)
    env.reset()

    for step in range(100):
        actions = {agent: 0 for agent in env.agents}
        if not actions:
            print("Agents reached goal early at step", step)
            break
        env.step(actions)

    pos = env.sim.get_pos(true=False)
    sense = env.sim.sense_radius
    best_i, best_count = 0, -1
    for i in range(env.sim.N):
        count = sum(1 for j in range(env.sim.N)
                    if j != i and np.linalg.norm(pos[i] - pos[j]) <= sense)
        if count > best_count:
            best_count, best_i = count, i
    print(f"Robot {best_i} has {best_count} neighbors within {sense} m")
    print(f"Episode landmark count: {len(env.sim.landmarks)}")

    a_img = render_actor_image_v2(env.sim, best_i, size=128)
    c_img = render_critic_image_v2(env.sim, size=128)
    a_vec = env._get_vec_obs(best_i)
    c_vec = env._get_vec_state().reshape(env.n_robots, 10)

    print("actor image :", a_img.shape, "nonzero/ch:",
          [int((a_img[k] > 0).sum()) for k in range(a_img.shape[0])])
    print("critic image:", c_img.shape, "nonzero/ch:",
          [int((c_img[k] > 0).sum()) for k in range(c_img.shape[0])])

    fig = plt.figure(figsize=(17, 13))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 0.8],
                          hspace=0.28, wspace=0.20)

    for k in range(4):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(a_img[k], cmap='gray', vmin=0, vmax=255)
        ax.set_title(ACTOR_NAMES_V2[k], fontsize=9)
        ax.axis('off')
    fig.text(0.09, 0.90, "ACTOR image  (4, 128, 128)", fontsize=12,
             weight='bold')

    for k in range(3):
        ax = fig.add_subplot(gs[1, k])
        ax.imshow(c_img[k], cmap='gray', vmin=0, vmax=255)
        ax.set_title(CRITIC_NAMES_V2[k], fontsize=9)
        ax.axis('off')
    fig.text(0.09, 0.60, "CRITIC image  (3, 128, 128)", fontsize=12,
             weight='bold')

    ax = fig.add_subplot(gs[1, 3])
    im = ax.imshow(c_vec, cmap='viridis', aspect='auto', vmin=-1, vmax=1)
    ax.set_xticks(range(10))
    ax.set_xticklabels(CRITIC_FEAT_NAMES, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(env.n_robots))
    ax.set_yticklabels([f"r{i}" for i in range(env.n_robots)], fontsize=6)
    ax.set_title(f"CRITIC vector: exact {env.n_robots}x10 "
                 f"({env.n_robots*10}-D)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04)

    ax = fig.add_subplot(gs[2, :2])
    ax.bar(range(10), a_vec, color='steelblue')
    ax.set_xticks(range(10))
    ax.set_xticklabels(ACTOR_VEC_NAMES, rotation=45, ha='right', fontsize=8)
    ax.axhline(0, color='k', lw=0.6)
    ax.grid(axis='y', alpha=0.3)
    ax.set_title(f"ACTOR vector: 10-D local (robot {best_i})", fontsize=10)

    ax = fig.add_subplot(gs[2, 2:])
    ax.axis('off')
    ax.text(0.0, 1.0,
            "HYBRID wiring\n"
            "  actor  = NatureEncoder(4ch img) -> 256\n"
            "           MLP(10-D vec)          ->  64\n"
            "           cat -> 320 -> Linear -> 2 logits\n"
            "  critic = NatureEncoder(3ch img) -> 256\n"
            "           MLP(120-D state)       ->  64\n"
            "           cat -> 320 -> Linear -> V\n\n"
            "B.ch2 intensity legend\n"
            "  255  neighbour position (brightest, never\n"
            "       erased by a ray crossing it)\n"
            "  150  that neighbour's goal bearing\n"
            "   90  my own goal bearing, from centre\n\n"
            "No heading tick: the ego crop is already\n"
            "rotated heading-up, so up IS the heading.",
            fontsize=9.5, va='top', family='monospace')

    fig.suptitle("Hybrid observation: actor (local, ego) vs critic "
                 "(global, privileged)", fontsize=14)
    out = "network_inputs_v2.png"
    fig.savefig(out, bbox_inches='tight', dpi=125)
    print("Saved to", out)


if __name__ == '__main__':
    main()
