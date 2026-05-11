import torch
import random
from typing import List


def calc_per_sample_gradients(agent, obs, actions, advantages, param_refs):
    T, E = advantages.shape
    per_sample_grads = [[None for _ in range(E)] for _ in range(T)]

    for t in range(T):
        for e in range(E):
            agent.zero_grad()
            obs_te = obs[t, e].unsqueeze(0)
            act_te = actions[t, e].unsqueeze(0)
            adv_te = advantages[t, e]

            _, logprob, _, _ = agent.get_action_and_value(obs_te, act_te)
            loss = -(logprob * adv_te)

            grads = torch.autograd.grad(
                loss, param_refs, retain_graph=True, allow_unused=True
            )
            flat_grad = torch.cat([
                g.flatten() if g is not None else torch.zeros_like(p.flatten())
                for g, p in zip(grads, param_refs)
            ])
            per_sample_grads[t][e] = flat_grad.detach().cpu()

    return per_sample_grads


def separate_trajectories(dones, per_sample_grads):
    """
    Splits per-sample gradients into per-episode trajectories using done flags.

    Args:
        dones: [T+1, E] tensor
        per_sample_grads: [T][E] list of flat gradient tensors

    Returns:
        List of trajectories, each a list of gradient tensors
    """
    num_steps = dones.shape[0] - 1
    num_envs = dones.shape[1]
    trajectories = []

    for env_id in range(num_envs):
        grad_list = []
        for step in range(num_steps):
            grad_list.append(per_sample_grads[step][env_id])
            if dones[step + 1, env_id]:
                trajectories.append(grad_list)
                grad_list = []
        if len(grad_list) > 0:
            trajectories.append(grad_list)

    return trajectories


def global_mean(trajectories: List[List[torch.Tensor]]) -> torch.Tensor:
    grads = [g for traj in trajectories for g in traj]
    return torch.stack(grads, dim=0).mean(dim=0)


def pearson_corr(a, b, g_bar, eps=1e-8):
    """Cosine similarity of centered gradient vectors."""
    a_c = a - g_bar
    b_c = b - g_bar
    return torch.dot(a_c, b_c) / (a_c.norm() * b_c.norm() + eps)


def within_traj_correlations(trajectories, g_bar, k_steps=1):
    """
    Pearson correlation between gradients at time t and t+k within the same trajectory.
    """
    sims = []
    for traj in trajectories:
        for t in range(len(traj) - k_steps):
            sims.append(pearson_corr(traj[t], traj[t + k_steps], g_bar).item())
    return sims


def across_traj_correlations(trajectories, g_bar, num_samples=1000):
    """
    Pearson correlation between gradients sampled from different trajectories.
    """
    sims = []
    traj_grads = [list(traj) for traj in trajectories]
    num_trajs = len(traj_grads)

    for _ in range(num_samples):
        i, j = random.sample(range(num_trajs), 2)
        g1 = random.choice(traj_grads[i])
        g2 = random.choice(traj_grads[j])
        sims.append(pearson_corr(g1, g2, g_bar).item())

    return sims
